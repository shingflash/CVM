# -*- coding: utf-8 -*-
"""R1-CV 归纳复制任务: 检验连续向量 token 是否真的被当作 token 序列处理.

序列长度 W=8: 随机位置 p1 in 0..5 放 z_a, p1+1 放 z_b, 最后位置 7 再放 z_a,
其余位置填随机块向量. 目标: 预测 z_b (找出末尾 z_a 上一次出现的位置并复制其后继).
训练/验证用不相交的 chunk 向量池 (train 段 0..1919 / val 段 1920..2399),
因此验证考察的是"学到归纳操作"而不是记住向量.
对照: copy_last / mean / MLP(无 R1) / R1-CV(LoRA).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r1_cv import (OUT, DEV, MODEL_DIR, SEED, build_chunks, encode_chunks,
                   wrap_lora, R1CV, retrieve_metrics)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

W_IN = 8


def gen_examples(z, pool, n, rng, h):
    X = torch.empty(n, W_IN, h)
    Y = torch.empty(n, h)
    for i in range(n):
        p1 = int(rng.randint(0, 6))  # 0..5, p1+1 <= 6
        while True:
            a, b = rng.choice(pool), rng.choice(pool)
            if a != b:
                break
        fillers = rng.choice(pool, size=W_IN)
        fillers = np.array([f for f in fillers if f != a and f != b] or [pool[0]])
        fill = rng.choice(fillers, size=W_IN, replace=True)
        for k in range(W_IN):
            if k == p1 or k == W_IN - 1:
                X[i, k] = z[a]
            elif k == p1 + 1:
                X[i, k] = z[b]
            else:
                X[i, k] = z[int(fill[k])]
        Y[i] = z[b]
    return X, Y


def eval_model(model, X, Y, bank, texts, true_idx, rng, n_eval=400):
    model.eval()
    with torch.no_grad():
        zhat = model(X[:n_eval].to(DEV)).cpu()
    Yv = Y[:n_eval]
    m = retrieve_metrics(zhat, Yv, bank, texts, None, true_idx[:n_eval])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lora", type=int, default=1)
    ap.add_argument("--n_eval", type=int, default=500)
    ap.add_argument("--tag", default="ind")
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(SEED)
    rng = np.random.RandomState(SEED)

    print("building chunks...", flush=True)
    tok, chunks, texts = build_chunks(12, 2400)
    n = len(chunks)
    n_train = int(n * 0.8)
    print("loading R1...", flush=True)
    backbone = AutoModel.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                         device_map=DEV, use_kernels=False)
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.eval()
    z_raw = encode_chunks(backbone, chunks)
    mu = z_raw[:n_train].mean(0, keepdim=True)
    z = F.normalize(z_raw - mu, dim=-1)
    h = backbone.config.hidden_size
    emb_std = float(backbone.get_input_embeddings().weight.float().std())
    in_scale = emb_std / float(z.std())
    print(f"encoded {n} chunks {time.time()-t0:.0f}s", flush=True)

    pool_tr = np.arange(0, n_train)
    pool_va = np.arange(n_train, n)
    Xtr, Ytr = gen_examples(z, pool_tr, args.n_train, rng, h)
    Xva, Yva = gen_examples(z, pool_va, args.n_eval, rng, h)
    true_idx = torch.from_numpy(np.array([int((z - Yva[i]).abs().mean(-1).argmin()) for i in range(args.n_eval)]))
    print(f"gen data done train={len(Xtr)} eval={args.n_eval} {time.time()-t0:.0f}s", flush=True)

    bank = z
    res = {"n_chunks": n, "W_in": W_IN, "runs": {}}

    # baselines
    zcopy = Xva[:, -1]
    zmean = Xva.mean(1)
    for name, zhat in [("copy_last", zcopy), ("mean_past", zmean), ("zero_const", torch.zeros_like(Yva))]:
        m = retrieve_metrics(zhat, Yva, bank, texts, None, true_idx)
        res["runs"][name] = m
        print(f"BASE {name}: cos={m['cos']:.4f} top1={m['top1']:.4f} top5={m['top5']:.4f} "
              f"text1={m['text_match1']:.4f} rank_med={m['median_rank']:.0f}", flush=True)

    # MLP baseline (no R1)
    torch.manual_seed(SEED)
    mlp = nn.Sequential(nn.Linear(W_IN * h, 1024), nn.GELU(), nn.Linear(1024, h)).to(DEV)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-2)
    rr = np.random.RandomState(SEED + 3)
    best, bestst = None, None
    for ep in range(20):
        mlp.train()
        perm = torch.from_numpy(rr.permutation(len(Xtr)))
        for s in range(0, len(Xtr), args.bs):
            j = perm[s:s + args.bs]
            opt.zero_grad()
            zhat = F.normalize(mlp(Xtr[j].reshape(len(j), -1).to(DEV)), dim=-1)
            loss = F.mse_loss(zhat, Ytr[j].to(DEV))
            loss.backward()
            opt.step()
        mlp.eval()
        with torch.no_grad():
            zhat = F.normalize(mlp(Xva.reshape(len(Xva), -1).to(DEV)), dim=-1)
            va = float(F.mse_loss(zhat, Yva.to(DEV)))
        if best is None or va < best:
            best = va
            bestst = {k: v.detach().clone() for k, v in mlp.state_dict().items()}
    mlp.load_state_dict(bestst)
    mlp.eval()
    with torch.no_grad():
        zhat = F.normalize(mlp(Xva.reshape(len(Xva), -1).to(DEV)), dim=-1).cpu()
    m = retrieve_metrics(zhat, Yva, bank, texts, None, true_idx)
    res["runs"]["mlp"] = m
    print(f"BASE mlp: cos={m['cos']:.4f} top1={m['top1']:.4f} top5={m['top5']:.4f} "
          f"text1={m['text_match1']:.4f} rank_med={m['median_rank']:.0f}", flush=True)

    if True:
        if args.lora:
            n_lora = wrap_lora(backbone, r=16, alpha=32)
            print(f"wrapped LoRA {n_lora}", flush=True)
        torch.manual_seed(SEED)
        model = R1CV(backbone, h, in_scale).to(DEV)
        lora_params = [p for nm, p in model.named_parameters() if "backbone" in nm and p.requires_grad]
        io_params = [p for nm, p in model.named_parameters() if "backbone" not in nm and p.requires_grad]
        groups = [{"params": io_params, "lr": 1e-3}]
        if lora_params:
            groups.append({"params": lora_params, "lr": 5e-4})
        opt = torch.optim.AdamW(groups, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        rr = np.random.RandomState(SEED + 7)
        best = None
        best_state = None
        t1 = time.time()
        for ep in range(args.epochs):
            model.train()
            perm = torch.from_numpy(rr.permutation(len(Xtr)))
            tot = 0.0
            for s in range(0, len(Xtr), args.bs):
                j = perm[s:s + args.bs]
                opt.zero_grad()
                zhat = model(Xtr[j].to(DEV))
                loss = F.mse_loss(zhat, Ytr[j].to(DEV))
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * len(j)
            sched.step()
            model.eval()
            with torch.no_grad():
                zhat = model(Xva[:200].to(DEV))
                va = float(F.mse_loss(zhat, Yva[:200].to(DEV)))
                cos = float((zhat * Yva[:200].to(DEV)).sum(-1).mean())
            if best is None or va < best - 1e-6:
                best = va
                best_state = {nm: p.detach().clone() for nm, p in model.state_dict().items()
                              if (("backbone" in nm and p.requires_grad) or "backbone" not in nm)}
            print(f"[induction] ep {ep+1}/{args.epochs} train_mse {tot/len(Xtr):.4f} val_mse {va:.4f} "
                  f"cos {cos:.4f} {time.time()-t1:.0f}s", flush=True)
        if best_state:
            model.load_state_dict(best_state, strict=False)
        m = eval_model(model, Xva, Yva, bank, texts, true_idx, rng, args.n_eval)
        key = "r1cv" if args.lora else "r1_frozen"
        res["runs"][key] = m
        print(f"RUN {key}_induction: cos={m['cos']:.4f} top1={m['top1']:.4f} top5={m['top5']:.4f} "
              f"text1={m['text_match1']:.4f} rank_med={m['median_rank']:.0f}", flush=True)
        st = {nm: p.detach().cpu() for nm, p in model.state_dict().items()
              if ("backbone" not in nm or "A" in nm or "B" in nm) and "base" not in nm}
        torch.save(st, os.path.join(OUT, f"r1cv_induction_adapters_{args.tag}.pt"))

    res["elapsed_s"] = time.time() - t0
    with open(os.path.join(OUT, f"induction_results_{args.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("done", res["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
