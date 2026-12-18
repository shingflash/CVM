# -*- coding: utf-8 -*-
"""R1-CV: 把 DeepSeek-R1-Distill-Qwen-1.5B 变成连续向量模型.

流程:
  1. 语料 (lconv_messages.jsonl 中文聊天) -> Qwen tokenizer 切成 K=12 token 的块
  2. 冻结 R1 (AutoModel) 编码每块 -> 最后一层最后位置 hidden (1536 维)
  3. 去均值 + 单位化 -> 连续 token z in R^1536
  4. R1-CV: 过去 W 个 z (连续 token 序列) -> R1 主干 (LoRA 微调) + 输入/输出适配器
     -> 预测下一个连续 token z_hat (单位向量, 无 softmax 词表)
  5. 解码: z_hat 在 chunk bank 里最近邻检索 -> 文本块 (无参数解码器)
  6. 基线: copy(last)/mean/MLP(无 R1)/R1-frozen(无 LoRA)
任务: 给定过去 W 个块, 预测下一个块 (向量与文本).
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
from transformers import AutoModel, AutoTokenizer

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

MODEL_DIR = r"D:\models\DeepSeek-R1-Distill-Qwen-1.5B"
CORPUS = r"C:\Users\25713\data\dsh_sdk_home\storages\dsh-compat\lconv_messages.jsonl"
OUT = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\r1_cv"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

K = 12
W = 6
N_CHUNKS = 2400
TRAIN_FRAC = 0.8
SEED = 0


# ---------------- 语料与 chunk 编码 ----------------
def build_chunks(k=K, n_chunks=N_CHUNKS, max_msgs=4000):
    msgs = []
    with open(CORPUS, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("role") not in ("user", "assistant"):
                continue
            c = (d.get("content") or "").strip()
            if 15 <= len(c) <= 300:
                msgs.append(c)
            if len(msgs) >= max_msgs:
                break
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    text = "\n".join(msgs)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    n = min(n_chunks, len(ids) // k)
    chunks = [ids[i * k:(i + 1) * k] for i in range(n)]
    texts = [tok.decode(c) for c in chunks]
    return tok, chunks, texts


@torch.no_grad()
def encode_chunks(backbone, chunks, bs=256):
    backbone.eval()
    zs = []
    for i in range(0, len(chunks), bs):
        b = chunks[i:i + bs]
        ids = torch.tensor(b, device=DEV)
        out = backbone(input_ids=ids, use_cache=False)
        zs.append(out.last_hidden_state[:, -1].float().cpu())
    return torch.cat(zs)


def make_windows(z, lo, hi):
    X = torch.stack([z[i - W:i] for i in range(lo, hi)])
    Y = z[lo:hi].clone()
    return X, Y


# ---------------- LoRA ----------------
class LoRALinear(nn.Module):
    def __init__(self, base, r=16, alpha=32):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        self.scaling = alpha / r

    def forward(self, x):
        out = self.base(x)
        xf = x.float()
        lora = (xf @ self.A.T) @ self.B.T * self.scaling
        return out + lora.to(out.dtype)


def wrap_lora(backbone, r=16, alpha=32, targets=("q_proj", "k_proj", "v_proj", "o_proj")):
    n = 0
    for name, mod in list(backbone.named_modules()):
        if isinstance(mod, nn.Linear) and name.split(".")[-1] in targets:
            parent = backbone.get_submodule(name.rsplit(".", 1)[0])
            setattr(parent, name.rsplit(".", 1)[-1], LoRALinear(mod, r, alpha))
            n += 1
    return n


# ---------------- R1-CV 模型 ----------------
class R1CV(nn.Module):
    def __init__(self, backbone, h, in_scale):
        super().__init__()
        self.backbone = backbone
        self.in_proj = nn.Linear(h, h, bias=False)
        nn.init.eye_(self.in_proj.weight)
        with torch.no_grad():
            self.in_proj.weight.mul_(in_scale)
        self.out_ln = nn.LayerNorm(h)
        self.out_proj = nn.Linear(h, h)

    def forward(self, z):
        emb = self.in_proj(z).to(torch.bfloat16)
        out = self.backbone(inputs_embeds=emb, use_cache=False)
        h = out.last_hidden_state[:, -1].float()
        return F.normalize(self.out_proj(self.out_ln(h)), dim=-1)


def train_r1cv(backbone, Xtr, Ytr, Xva, Yva, epochs, bs, lr_lora, lr_io, in_scale,
               seed=SEED, tag="r1cv"):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed + 7)
    h = backbone.config.hidden_size
    model = R1CV(backbone, h, in_scale).to(DEV)
    lora_params = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    io_params = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    print(f"[{tag}] trainable lora={sum(p.numel() for p in lora_params)} io={sum(p.numel() for p in io_params)}", flush=True)
    groups = [{"params": io_params, "lr": lr_io}]
    if lora_params:
        groups.append({"params": lora_params, "lr": lr_lora})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    best = None
    best_state = None
    Xva_g = Xva.to(DEV)
    Yva_g = Yva.to(DEV)
    n_steps = 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.from_numpy(rng.permutation(len(Xtr)))
        tot = 0.0
        for s in range(0, len(Xtr), bs):
            j = perm[s:s + bs]
            opt.zero_grad()
            zhat = model(Xtr[j].to(DEV))
            loss = F.mse_loss(zhat, Ytr[j].to(DEV))
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(j)
            n_steps += 1
        sched.step()
        model.eval()
        with torch.no_grad():
            zhat = model(Xva_g)
            va = float(F.mse_loss(zhat, Yva_g))
            cos = float((zhat * Yva_g).sum(-1).mean())
        if best is None or va < best - 1e-6:
            best = va
            best_state = {n: p.detach().clone() for n, p in model.state_dict().items()
                          if (("backbone" in n and p.requires_grad) or "backbone" not in n)}
        if ep == 0 or (ep + 1) % 5 == 0 or ep == epochs - 1:
            print(f"[{tag}] ep {ep+1}/{epochs} train_mse {tot/len(Xtr):.4f} val_mse {va:.4f} cos {cos:.4f} "
                  f"lr {opt.param_groups[0]['lr']:.2e} steps {n_steps} {time.time()-t0:.0f}s", flush=True)
    if best_state:
        model.load_state_dict(best_state, strict=False)
    model.eval()
    return model, best, n_steps


def retrieve_metrics(zhat, Yva, bank, texts, traj_idx, true_idx):
    """zhat, Yva: (Nval,h); bank: (N,h) all chunk vectors; true_idx: global chunk index of target."""
    zhat = zhat.float()
    Yva = Yva.float()
    cos = (zhat * Yva).sum(-1)
    mse = ((zhat - Yva) ** 2).mean().item()
    sim = zhat @ bank.T  # (Nval, Nbank)
    # rank of true target under cosine
    true_sim = sim.gather(1, true_idx[:, None]).squeeze(1)
    rank = (sim > true_sim[:, None]).sum(1).float() + 1.0
    pred = sim.argmax(1)
    top1 = (pred == true_idx).float().mean().item()
    top5 = (sim.topk(min(5, sim.shape[1]), dim=1).indices == true_idx[:, None]).any(1).float().mean().item()
    text1 = float(np.mean([texts[p] == texts[t] for p, t in zip(pred.tolist(), true_idx.tolist())]))
    return {
        "cos": float(cos.mean()), "cos_std": float(cos.std()),
        "mse": float(mse),
        "top1": float(top1), "top5": float(top5), "text_match1": float(text1),
        "median_rank": float(rank.median()), "mean_rank": float(rank.mean()),
        "chance_top1": 1.0 / sim.shape[1],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=N_CHUNKS)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--frozen-epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lora", type=int, default=1)
    ap.add_argument("--tag", default="r1cv")
    ap.add_argument("--skip-frozen", action="store_true")
    ap.add_argument("--skip-mlp", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    t_all = time.time()

    print("building chunks...", flush=True)
    tok, chunks, texts = build_chunks(K, args.chunks)
    n = len(chunks)
    n_train = int(n * TRAIN_FRAC)
    print(f"chunks={n} train_chunks={n_train} val_chunks={n-n_train} K={K} W={W}", flush=True)

    print("loading R1...", flush=True)
    backbone = AutoModel.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                         device_map=DEV, use_kernels=False)
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.eval()
    h = backbone.config.hidden_size
    emb_std = float(backbone.get_input_embeddings().weight.float().std())
    print(f"R1 loaded hidden={h} emb_std={emb_std:.4f} {time.time()-t_all:.0f}s", flush=True)

    print("encoding chunks...", flush=True)
    z_raw = encode_chunks(backbone, chunks)
    print(f"encoded z shape={tuple(z_raw.shape)} {time.time()-t_all:.0f}s", flush=True)
    mu = z_raw[:n_train].mean(0, keepdim=True)
    z = z_raw - mu
    z = F.normalize(z, dim=-1)
    z_std = float(z.std())
    in_scale = emb_std / z_std if z_std > 0 else 1.0
    print(f"z_std={z_std:.4f} in_scale={in_scale:.4f}", flush=True)

    Xtr, Ytr = make_windows(z, W, n_train)
    Xva, Yva = make_windows(z, n_train, n)
    true_idx = torch.arange(n_train, n)
    print(f"windows train={len(Xtr)} val={len(Xva)}", flush=True)
    bank = z  # all chunk vectors as retrieval bank

    res = {"n_chunks": n, "n_train": n_train, "K": K, "W": W, "hidden": h,
           "trainable": {}, "runs": {}}

    # ---- baselines without R1 ----
    zcopy = Xva[:, -1]
    zmean = Xva.mean(1)
    zconst = torch.zeros_like(Yva)
    for name, zhat in [("copy_last", zcopy), ("mean_past", zmean), ("zero_const", zconst)]:
        m = retrieve_metrics(zhat, Yva, bank, texts, None, true_idx)
        res["runs"][name] = m
        print(f"BASE {name}: cos={m['cos']:.4f} mse={m['mse']:.4f} top1={m['top1']:.4f} "
              f"top5={m['top5']:.4f} text1={m['text_match1']:.4f} rank_med={m['median_rank']:.0f}", flush=True)

    if not args.skip_mlp:
        torch.manual_seed(SEED)
        mlp = nn.Sequential(nn.Linear(W * h, 1024), nn.GELU(), nn.Linear(1024, h)).to(DEV)
        opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-2)
        rng = np.random.RandomState(SEED + 3)
        best, bestst = None, None
        mlp_ep = 20
        for ep in range(mlp_ep):
            mlp.train()
            perm = torch.from_numpy(rng.permutation(len(Xtr)))
            for s in range(0, len(Xtr), 64):
                j = perm[s:s + 64]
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
        print(f"BASE mlp: cos={m['cos']:.4f} mse={m['mse']:.4f} top1={m['top1']:.4f} top5={m['top5']:.4f} "
              f"text1={m['text_match1']:.4f} rank_med={m['median_rank']:.0f}", flush=True)

    # ---- R1 frozen (adapter+head only, no LoRA) ----
    if not args.skip_frozen:
        model_f, best_f, steps_f = train_r1cv(backbone, Xtr, Ytr, Xva, Yva, args.frozen_epochs,
                                              args.bs, 0.0, 1e-3, in_scale, tag="r1-frozen")
        with torch.no_grad():
            zhat = model_f(Xva.to(DEV)).cpu()
        m = retrieve_metrics(zhat, Yva, bank, texts, None, true_idx)
        m["steps"] = steps_f
        m["trainable"] = {"io": int(sum(p.numel() for n_, p in model_f.named_parameters()
                                        if "backbone" not in n_ and p.requires_grad))}
        res["runs"]["r1_frozen"] = m
        print(f"RUN r1_frozen: cos={m['cos']:.4f} mse={m['mse']:.4f} top1={m['top1']:.4f} "
              f"top5={m['top5']:.4f} text1={m['text_match1']:.4f} rank_med={m['median_rank']:.0f}", flush=True)

    # ---- R1-CV with LoRA ----
    if args.lora:
        n_lora = wrap_lora(backbone, r=16, alpha=32)
        print(f"wrapped LoRA modules: {n_lora}", flush=True)
        model_c, best_c, steps_c = train_r1cv(backbone, Xtr, Ytr, Xva, Yva, args.epochs,
                                              args.bs, 3e-4, 1e-3, in_scale, tag="r1cv")
        with torch.no_grad():
            zhat = model_c(Xva.to(DEV)).cpu()
        m = retrieve_metrics(zhat, Yva, bank, texts, None, true_idx)
        m["steps"] = steps_c
        m["trainable"] = {
            "lora": int(sum(p.numel() for n_, p in model_c.named_parameters()
                            if "backbone" in n_ and p.requires_grad)),
            "io": int(sum(p.numel() for n_, p in model_c.named_parameters()
                          if "backbone" not in n_ and p.requires_grad)),
        }
        res["runs"]["r1cv"] = m
        print(f"RUN r1cv: cos={m['cos']:.4f} mse={m['mse']:.4f} top1={m['top1']:.4f} "
              f"top5={m['top5']:.4f} text1={m['text_match1']:.4f} rank_med={m['median_rank']:.0f}", flush=True)
        # save adapters
        st = {k: v for k, v in model_c.state_dict().items()
              if "backbone" not in k or "A" in k or "B" in k}
        st = {k: v.detach().cpu() for k, v in st.items() if "base" not in k}
        torch.save(st, os.path.join(OUT, f"r1cv_adapters_{args.tag}.pt"))
        # examples
        sim = zhat @ bank.T
        pred = sim.argmax(1)
        ex = []
        for j in range(min(8, len(pred))):
            ti = int(pred[j])
            tgt = int(true_idx[j])
            ex.append({"target": texts[tgt][:60], "retrieved": texts[ti][:60],
                       "sim_target": float(sim[j, tgt]), "sim_retrieved": float(sim[j, ti])})
        res["examples"] = ex
        for e in ex:
            print(f"  EX tgt={e['target']!r} | pred={e['retrieved']!r} sim_t={e['sim_target']:.3f} sim_p={e['sim_retrieved']:.3f}", flush=True)

    res["elapsed_s"] = time.time() - t_all
    with open(os.path.join(OUT, f"r1_cv_results_{args.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump({"texts": texts, "ids": chunks}, f, ensure_ascii=False)
    print("done", res["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
