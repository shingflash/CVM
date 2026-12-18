# -*- coding: utf-8 -*-
"""R1-CV 接回物理闭环: 动作-状态连续 token -> R1-CV 预测下一状态.

设计:
  - 连续 token 词表 (45 个): 40 个 (亮度桶 d, 动作 A) 组合帧 token + 5 个 动作 token,
    每个 = 冻结 R1 对短文本的 last hidden, 去物理 token 均值 mu 后 L2 归一化.
  - 输入序列: 过去 W=30 帧的帧 token, 之后交替 [动作 token a_{W+k}, 帧 token f_{W+k}].
  - 监督: 在每个动作 token 位置, R1-CV 输出 zhat 预测下一帧 token f(bucket(Y), a).
  - 训练: 轨迹内 teacher-forcing (一次前向监督 15 个未来帧 token), 损失 MSE(zhat, target).
  - 评测: 自回归 rollout 15 步: 预测 bucket -> 桶中心亮度 -> 追加预测帧 token -> 下一步.
    R² 对比 latent_r1 的 ridge/latent 基线; 另报 teacher-forced 一步 bucket 准确率.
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

D = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
OUT = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\latent_r1\results"
MODEL_DIR = r"D:\models\DeepSeek-R1-Distill-Qwen-1.5B"
ROUNDS = {
    "orig": "selfex_cam_1930",
    "orig2": "selfex_cam_r2_orig",
    "dist": "selfex_cam_r3_dist",
    "close": "selfex_cam_r4_close",
    "far": "selfex_cam_r5_far",
}
W, H, N_ACT, N_BINS = 30, 15, 5, 8
DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_FRAME_TOK = N_BINS * N_ACT
N_TOK = N_FRAME_TOK + N_ACT


def load_round(name):
    fr = np.load(os.path.join(D, name + "_frames.npy"))
    fts = np.load(os.path.join(D, name + "_fts.npy"))
    ds = np.load(os.path.join(D, name + "_dataset.npz"))
    g = fr.astype(np.float32).mean(axis=3)
    return {"name": name, "fts": fts, "act": ds["act"].astype(np.int64), "g": g}


def segments(mask, min_len=40):
    segs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > min_len:
                segs.append((start, i))
            start = None
    if start is not None and len(mask) - start > min_len:
        segs.append((start, len(mask)))
    return segs


def windows(segs, b, act):
    xs, ys = [], []
    eye = np.eye(N_ACT, dtype=np.float32)
    for a, z in segs:
        n = z - a - W - H + 1
        if n <= 0:
            continue
        idx = np.arange(n)[:, None] + np.arange(W + H)[None, :] + a
        seq = np.zeros((n, W + H, 1 + N_ACT), np.float32)
        seq[:, :W, 0] = b[idx[:, :W]]
        seq[:, :W, 1:] = eye[act[idx[:, :W]]]
        seq[:, W:, 1:] = eye[act[idx[:, W:]]]
        xs.append(seq)
        ys.append(b[idx[:, W:W + H]])
    return np.concatenate(xs, 0), np.concatenate(ys, 0)


def r2(p, y):
    return float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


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


class R1CVSeq(nn.Module):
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
        hh = out.last_hidden_state.float()
        return F.normalize(self.out_proj(self.out_ln(hh)), dim=-1)


@torch.no_grad()
def encode_prompts(backbone, tok, texts):
    emb = backbone.get_input_embeddings()
    outs = []
    for t in texts:
        ids = tok(t, add_special_tokens=False, return_tensors="pt").input_ids.to(DEV)
        o = backbone(input_ids=ids, use_cache=False)
        outs.append(o.last_hidden_state[0, -1].float().cpu())
    return torch.stack(outs, 0)


def build_bank(backbone, tok, texts):
    raw = encode_prompts(backbone, tok, texts)
    mu = raw.mean(0, keepdim=True)
    z = F.normalize(raw - mu, dim=-1)
    return z, mu, raw


def make_seq_idx(X, Y, edges):
    """返回 (N, W+2H) token 词表下标 与 监督位置布尔 (W+2H,)."""
    N = len(X)
    b_past = np.clip(np.searchsorted(edges, X[:, :W, 0], side="right"), 0, N_BINS - 1)
    a_past = X[:, :W, 1:].argmax(-1)
    a_fut = X[:, W:, 1:].argmax(-1)
    b_fut = np.clip(np.searchsorted(edges, Y, side="right"), 0, N_BINS - 1)
    L = W + 2 * H
    idx = np.zeros((N, L), np.int64)
    idx[:, :W] = b_past * N_ACT + a_past
    sup = np.zeros((L,), bool)
    tgt = np.zeros((N, H), np.int64)
    for k in range(H):
        pa = W + 2 * k
        pf = W + 2 * k + 1
        idx[:, pa] = N_FRAME_TOK + a_fut[:, k]
        idx[:, pf] = b_fut[:, k] * N_ACT + a_fut[:, k]
        tgt[:, k] = idx[:, pf]
        sup[pa] = True
    return idx, sup, a_fut, tgt


def train_one(backbone_cls, bank, idx_tr, sup, tgt_tr, idx_va, tgt_va, edges,
              epochs, bs, lr_lora, lr_io, in_scale, seed, tag, use_lora=True,
              bs_eval=64):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed + 7)
    backbone = backbone_cls()
    h = backbone.config.hidden_size
    if use_lora:
        n_lora = wrap_lora(backbone, r=16, alpha=32)
        print(f"[{tag}] LoRA wrapped {n_lora}", flush=True)
    model = R1CVSeq(backbone, h, in_scale).to(DEV)
    lora_params = [p for n, p in model.named_parameters()
                   if "backbone" in n and p.requires_grad and ("A" in n.split(".")[-1] or "B" in n.split(".")[-1])]
    lora_params = [p for p in lora_params if p.requires_grad]
    io_params = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    print(f"[{tag}] trainable lora={sum(p.numel() for p in lora_params)} io={sum(p.numel() for p in io_params)}", flush=True)
    groups = [{"params": io_params, "lr": lr_io}]
    if lora_params:
        groups.append({"params": lora_params, "lr": lr_lora})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    bank_g = bank.to(DEV)
    sup_pos = torch.from_numpy(np.where(sup)[0]).to(DEV)
    sup_mask = torch.from_numpy(sup).to(DEV)

    def forward_batch(idx_b):
        z = bank_g[torch.from_numpy(idx_b).to(DEV)]
        out = model(z)
        return out[:, sup_mask, :]

    best, best_state = None, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(idx_tr))
        tot = 0.0
        for s in range(0, len(idx_tr), bs):
            j = perm[s:s + bs]
            opt.zero_grad()
            zhat = forward_batch(idx_tr[j])
            loss = F.mse_loss(zhat, bank_g[torch.from_numpy(tgt_tr[j]).to(DEV)])
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(j)
        sched.step()
        model.eval()
        with torch.no_grad():
            va_mse = 0.0
            for s in range(0, len(idx_va), bs_eval):
                j = np.arange(s, min(s + bs_eval, len(idx_va)))
                zhat = forward_batch(idx_va[j])
                va_mse += float(F.mse_loss(zhat, bank_g[torch.from_numpy(tgt_va[j]).to(DEV)])) * len(j)
            va_mse /= len(idx_va)
        if best is None or va_mse < best - 1e-7:
            best = va_mse
            best_state = {n: p.detach().clone() for n, p in model.state_dict().items()
                          if (("backbone" in n and "A" in n.split(".")[-1] or "backbone" in n and "B" in n.split(".")[-1])
                              or "backbone" not in n)}
        print(f"[{tag}] ep {ep+1}/{epochs} train_mse {tot/len(idx_tr):.4f} val_mse {va_mse:.4f} "
              f"best {best:.4f} {time.time()-t0:.0f}s", flush=True)
    if best_state:
        model.load_state_dict(best_state, strict=False)
    model.eval()
    return model, best


@torch.no_grad()
def rollout(model, bank, X, edges, centers, bs=64):
    """自回归 rollout H 步: 预测 bucket -> 桶中心亮度."""
    N = len(X)
    a_fut = X[:, W:, 1:].argmax(-1)  # (N,H)
    b_past = np.clip(np.searchsorted(edges, X[:, :W, 0], side="right"), 0, N_BINS - 1)
    a_past = X[:, :W, 1:].argmax(-1)
    idx_past = b_past * N_ACT + a_past
    pred_b = np.zeros((N, H), np.int64)
    bank_g = bank.to(DEV)
    for s in range(0, N, bs):
        e = min(s + bs, N)
        n = e - s
        # 初始序列: 过去帧 token (n,W)
        seq = bank_g[torch.from_numpy(idx_past[s:e]).to(DEV)]  # (n,W,h)
        for k in range(H):
            act_k = torch.from_numpy(a_fut[s:e, k]).to(DEV)  # (n,)
            a_tok = bank_g[N_FRAME_TOK + act_k].unsqueeze(1)  # (n,1,h)
            seq = torch.cat([seq, a_tok], dim=1)
            out = model(seq)  # (n, L, h)
            zhat = out[:, -1, :]  # (n,h)
            # 候选: 8 个 bucket × 当前动作
            cand_idx = (torch.arange(N_BINS, device=DEV)[None, :] * N_ACT + act_k[:, None])  # (n,8)
            cand = bank_g[cand_idx]  # (n,8,h)
            sim = (zhat.unsqueeze(1) * cand).sum(-1)  # (n,8)
            pb = sim.argmax(-1)  # (n,)
            pred_b[s:e, k] = pb.cpu().numpy()
            f_tok_idx = pb * N_ACT + act_k
            f_tok = bank_g[f_tok_idx].unsqueeze(1)
            seq = torch.cat([seq, f_tok], dim=1)
    pred_val = centers[pred_b]  # (N,H)
    return pred_b, pred_val


def derive_centers(b_norm_valid, edges):
    """每个 bucket 的归一化亮度中心 = 该桶内训练帧亮度均值."""
    centers = np.zeros(N_BINS, np.float32)
    for j in range(N_BINS):
        lo = -1e9 if j == 0 else edges[j - 1]
        hi = 1e9 if j == N_BINS - 1 else edges[j]
        m = (b_norm_valid >= lo) & (b_norm_valid < hi)
        centers[j] = float(b_norm_valid[m].mean()) if m.any() else 0.5 * (lo + hi if j not in (0, N_BINS - 1) else 0)
    return centers


def bucket_acc(pred_b, Y, edges):
    tb = np.clip(np.searchsorted(edges, Y, side="right"), 0, N_BINS - 1)
    return float((pred_b == tb).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr_lora", type=float, default=3e-4)
    ap.add_argument("--lr_io", type=float, default=1e-3)
    ap.add_argument("--mode", default="full", choices=["full", "sample", "all"])
    ap.add_argument("--no_lora", action="store_true")
    ap.add_argument("--sizes", default="250,500,1000")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()

    roi = np.abs(np.load(os.path.join(D, ROUNDS["orig"] + "_corr_map.npy"))) > 0.8
    raw = {}
    for tag, name in ROUNDS.items():
        r = load_round(name)
        r["b"] = r["g"][:, roi].mean(axis=1).astype(np.float32)
        r["segs"] = segments(r["act"] >= 0)
        raw[tag] = r
    mu = float(raw["orig"]["b"][raw["orig"]["act"] >= 0].mean())
    sd = float(raw["orig"]["b"][raw["orig"]["act"] >= 0].std())
    data = {}
    for tag in ROUNDS:
        r = raw[tag]
        b = (r["b"] - mu) / sd
        X, Y = windows(r["segs"], b, r["act"])
        data[tag] = {"X": X, "Y": Y.astype(np.float32), "b": b}
    edges = np.quantile(data["orig"]["b"][raw["orig"]["act"] >= 0],
                        np.linspace(1, N_BINS - 1, N_BINS - 1) / N_BINS)
    centers = derive_centers(data["orig"]["b"][raw["orig"]["act"] >= 0], edges)
    print("ROI", int(roi.sum()), "mu/sd", mu, sd, "edges", edges, "centers", centers, flush=True)
    for tag in ROUNDS:
        print("windows", tag, data[tag]["X"].shape, data[tag]["Y"].shape, flush=True)

    # 文本 prompt: 40 帧 token + 5 动作 token = 45
    letters = "ABCDE"
    texts = []
    for d in range(N_BINS):
        for a in range(N_ACT):
            texts.append(f"亮度档{d}，动作{letters[a]}。")
    for a in range(N_ACT):
        texts.append(f"动作{letters[a]}。")

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    backbone_ref = AutoModel.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                             device_map=DEV, use_kernels=False)
    backbone_ref.eval()
    backbone_ref.requires_grad_(False)
    hdim = backbone_ref.config.hidden_size
    emb_std = float(backbone_ref.get_input_embeddings().weight.float().std())
    bank, mu_tok, raw_tok = build_bank(backbone_ref, tok, texts)
    z_std = float(bank.std())
    in_scale = emb_std / z_std if z_std > 0 else 1.0
    # token 区分度 sanity
    sim = bank @ bank.T
    off = sim - torch.eye(N_TOK) * 10
    print(f"token bank {tuple(bank.shape)} z_std {z_std:.4f} in_scale {in_scale:.4f} "
          f"max_offdiag_cos {float(off.max()):.3f}", flush=True)
    print("top-3 most similar pairs:",
          [(int(i), int(j), round(float(sim[i, j]), 3))
           for i in range(N_TOK) for j in range(N_TOK) if i < j and sim[i, j] > 0.99][:5], flush=True)
    del backbone_ref
    torch.cuda.empty_cache()

    # 数据切分与序列
    idxs = {}
    for tag in ROUNDS:
        idx, sup, a_fut, tgt = make_seq_idx(data[tag]["X"], data[tag]["Y"], edges)
        idxs[tag] = {"idx": idx, "a_fut": a_fut, "tgt": tgt}
    sup = make_seq_idx(data["orig"]["X"], data["orig"]["Y"], edges)[1]
    k = int(len(data["orig"]["X"]) * 0.8)
    print("train/val split", k, len(data["orig"]["X"]) - k, flush=True)

    # token 化目标真实 bucket 中心作为 R² 上限参考
    ceil = {}
    for tag in ["orig2", "dist", "far", "close"]:
        Y = data[tag]["Y"]
        tb = np.clip(np.searchsorted(edges, Y, side="right"), 0, N_BINS - 1)
        ceil[tag] = r2(centers[tb], Y)
    print("bucket-center ceiling R2", ceil, flush=True)

    res = {"config": {"W": W, "H": H, "N_TOK": N_TOK, "hidden": hdim, "epochs": args.epochs,
                      "bs": args.bs, "lr_lora": args.lr_lora, "lr_io": args.lr_io,
                      "lora": not args.no_lora, "mu": mu, "sd": sd,
                      "bucket_edges": [float(x) for x in edges],
                      "bucket_centers": [float(x) for x in centers],
                      "ceiling_r2": ceil, "use_lora": not args.no_lora},
           "full": {}, "sample_efficiency": {}, "teacher_forced": {}}

    # 构建模型的工厂
    def make_backbone():
        b = AutoModel.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                      device_map=DEV, use_kernels=False)
        for p in b.parameters():
            p.requires_grad_(False)
        b.eval()
        return b

    orig_idx = idxs["orig"]["idx"]
    orig_tgt = idxs["orig"]["tgt"]
    sub_sizes = [int(s) for s in args.sizes.split(",") if s.strip()]

    def run_job(n_train, tag, save_name=None):
        if n_train == k:
            sub = np.arange(k)
        else:
            sub = np.random.RandomState(0).permutation(k)[:n_train]
        tr_idx = orig_idx[sub]
        tr_tgt = orig_tgt[sub]
        va_idx = idxs["orig"]["idx"][k:]
        va_tgt = idxs["orig"]["tgt"][k:]
        print(f"\n=== [{tag}] n_train={len(sub)} epochs={args.epochs} use_lora={not args.no_lora} ===", flush=True)
        model, best = train_one(make_backbone, bank, tr_idx, sup, tr_tgt, va_idx, va_tgt, edges,
                                args.epochs, args.bs, args.lr_lora, args.lr_io, in_scale,
                                seed=0, tag=tag, use_lora=not args.no_lora)
        out = {"n_train": int(len(sub)), "val_tf_mse": float(best)}
        # teacher-forced 一步 bucket 准确率 (orig val + 测试轮)
        bank_g = bank.to(DEV)
        with torch.no_grad():
            tf_acc = {}
            for tg in ["val", "orig2", "dist", "far", "close"]:
                if tg == "val":
                    ix, tt = idxs["orig"]["idx"][k:], idxs["orig"]["tgt"][k:]
                else:
                    ix, tt = idxs[tg]["idx"], idxs[tg]["tgt"]
                z = bank_g[torch.from_numpy(ix).to(DEV)]
                correct = 0
                tot = 0
                for s in range(0, len(ix), 64):
                    e = min(s + 64, len(ix))
                    out_m = model(z[s:e])
                    zhat = out_m[:, sup, :]  # (n,H,h)
                    # 解码: 每个 (n,k) 与 8 个 bucket×动作 候选比较
                    a_fut_ = idxs[tg]["a_fut"][s:e] if tg != "val" else idxs["orig"]["a_fut"][k:][s:e]
                    tg_tg = tt[s:e]
                    for kk in range(H):
                        act_k = torch.from_numpy(a_fut_[:, kk]).to(DEV)
                        cand_idx = (torch.arange(N_BINS, device=DEV)[None, :] * N_ACT + act_k[:, None])
                        cand = bank_g[cand_idx]
                        sim = (zhat[:, kk, :].unsqueeze(1) * cand).sum(-1)
                        pb = sim.argmax(-1).cpu().numpy()
                        tb = (tg_tg[:, kk] // N_ACT)
                        correct += int((pb == tb).sum())
                        tot += len(pb)
                tf_acc[tg] = correct / tot
        out["tf_bucket_acc"] = tf_acc
        print(f"[{tag}] tf_bucket_acc {tf_acc}", flush=True)
        # rollout 评测
        ro = {}
        for tg in ["val", "orig2", "dist", "far", "close"]:
            if tg == "val":
                Xe, Ye = data["orig"]["X"][k:], data["orig"]["Y"][k:]
                ae = idxs["orig"]["a_fut"][k:]
            else:
                Xe, Ye = data[tg]["X"], data[tg]["Y"]
                ae = idxs[tg]["a_fut"]
            # rollout 需要 X 中的未来动作; 用原始 X 即可
            pb, pv = rollout(model, bank, Xe, edges, centers)
            ent = {"r2": r2(pv, Ye), "bucket_acc": bucket_acc(pb, Ye, edges),
                   "per_step_r2": [r2(pv[:, j], Ye[:, j]) for j in range(H)]}
            ro[tg] = ent
            print(f"[{tag}] rollout {tg}: r2 {ent['r2']:.4f} bacc {ent['bucket_acc']:.4f} "
                  f"step0 {ent['per_step_r2'][0]:.4f} step14 {ent['per_step_r2'][-1]:.4f}", flush=True)
        out["rollout"] = ro
        if save_name:
            st = {n: p.detach().cpu() for n, p in model.state_dict().items()
                  if "backbone" not in n or ("A" in n.split(".")[-1] or "B" in n.split(".")[-1])}
            st = {n: v for n, v in st.items() if "base" not in n}
            torch.save(st, os.path.join(OUT, save_name))
        del model
        torch.cuda.empty_cache()
        return out

    if args.mode in ("full", "all"):
        res["full"] = run_job(k, "r1cv_full", save_name="r1cv_phys_adapters.pt")
    if args.mode in ("sample", "all"):
        for n in sub_sizes:
            res["sample_efficiency"][str(n)] = run_job(n, f"r1cv_n{n}", save_name=f"r1cv_phys_n{n}.pt")

    # 基线: no-LoRA (只训 io adapters) full, 仅 all 模式
    if args.mode == "all":
        args.no_lora = True
        res["frozen_no_lora"] = run_job(k, "r1cv_frozen", save_name=None)
        args.no_lora = False

    res["elapsed_s"] = time.time() - t0
    out_path = os.path.join(OUT, "r1cv_phys_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("saved", out_path, "elapsed", res["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
