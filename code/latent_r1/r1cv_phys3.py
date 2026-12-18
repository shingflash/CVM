# -*- coding: utf-8 -*-
"""R1-CV 物理闭环 v3: 域适应归一化 + scheduled sampling.

在 v2 (whiten/分桶) 基础上增加:
  - --norm none|round_z|per_action_z: 测试时对每轮亮度做归一化(域适应/基线校正)
  - --ss p: 训练时 scheduled sampling, 按线性 schedule 以概率 p 用模型自己的预测帧 token
    替换未来帧 token 输入(单次 teacher-forced forward 近似, 第二轮 forward 用混合输入)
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
W, H, N_ACT = 30, 15, 5
DEV = "cuda" if torch.cuda.is_available() else "cpu"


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
    outs = []
    for t in texts:
        ids = tok(t, add_special_tokens=False, return_tensors="pt").input_ids.to(DEV)
        o = backbone(input_ids=ids, use_cache=False)
        outs.append(o.last_hidden_state[0, -1].float().cpu())
    return torch.stack(outs, 0)


def build_bank(backbone, tok, texts, whiten):
    raw = encode_prompts(backbone, tok, texts)
    mu = raw.mean(0, keepdim=True)
    sd = raw.std(0, keepdim=True).clamp_min(1e-6)
    if whiten:
        z = F.normalize((raw - mu) / sd, dim=-1)
    else:
        z = F.normalize(raw - mu, dim=-1)
    return z, mu, sd


def make_seq_idx(X, Y, edges, nbins):
    N_FRAME_TOK = nbins * N_ACT
    N = len(X)
    b_past = np.clip(np.searchsorted(edges, X[:, :W, 0], side="right"), 0, nbins - 1)
    a_past = X[:, :W, 1:].argmax(-1)
    a_fut = X[:, W:, 1:].argmax(-1)
    b_fut = np.clip(np.searchsorted(edges, Y, side="right"), 0, nbins - 1)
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


def train_one(backbone_cls, bank, idx_tr, sup, tgt_tr, idx_va, tgt_va,
              epochs, bs, lr_lora, lr_io, in_scale, seed, tag, use_lora=True,
              bs_eval=64, ss_max=0.0, nbins=8):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed + 7)
    backbone = backbone_cls()
    h = backbone.config.hidden_size
    if use_lora:
        n_lora = wrap_lora(backbone, r=16, alpha=32)
        print(f"[{tag}] LoRA wrapped {n_lora}", flush=True)
    model = R1CVSeq(backbone, h, in_scale).to(DEV)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    io_names = [n for n, _ in model.named_parameters() if "backbone" not in n]
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" in n]
    io_params = [p for n, p in model.named_parameters() if n in io_names]
    print(f"[{tag}] trainable lora={sum(p.numel() for p in lora_params)} io={sum(p.numel() for p in io_params)}", flush=True)
    groups = [{"params": io_params, "lr": lr_io}]
    if lora_params:
        groups.append({"params": lora_params, "lr": lr_lora})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    bank_g = bank.to(DEV)
    sup_mask = torch.from_numpy(sup).to(DEV)
    N_FRAME_TOK = nbins * N_ACT
    bins_ar = torch.arange(nbins, device=DEV)

    def forward_batch(idx_b):
        z = bank_g[torch.from_numpy(idx_b).to(DEV)]
        out = model(z)
        return out[:, sup_mask, :]

    best, best_state = None, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        p_ss = float(ss_max) * (ep / max(1, epochs - 1)) if ss_max > 0 else 0.0
        perm = rng.permutation(len(idx_tr))
        tot = 0.0
        for s in range(0, len(idx_tr), bs):
            j = perm[s:s + bs]
            opt.zero_grad()
            idx_b = torch.from_numpy(idx_tr[j]).to(DEV)
            tgt_b = torch.from_numpy(tgt_tr[j]).to(DEV)
            emb_in = bank_g[idx_b]
            if p_ss > 0:
                with torch.no_grad():
                    zhat0 = model(emb_in)[:, sup_mask, :]
                    a_fut = tgt_b % N_ACT
                    cand_idx = bins_ar[None, None, :] * N_ACT + a_fut[:, :, None]
                    cand = bank_g[cand_idx]
                    sim = torch.einsum("bkh,bknh->bkn", zhat0, cand)
                    pb = sim.argmax(-1)
                    pred_id = pb * N_ACT + a_fut
                    mask = torch.rand(len(j), H, device=DEV) < p_ss
                    emb_mix = emb_in.clone()
                    for kk in range(H):
                        pos = W + 2 * kk + 1
                        mk = mask[:, kk]
                        if bool(mk.any()):
                            emb_mix[mk, pos] = bank_g[pred_id[mk, kk]]
                zhat = model(emb_mix)[:, sup_mask, :]
            else:
                zhat = model(emb_in)[:, sup_mask, :]
            loss = F.mse_loss(zhat, bank_g[tgt_b])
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
                          if ("backbone" not in n) or ("A" in n.split(".")[-1]) or ("B" in n.split(".")[-1])}
        print(f"[{tag}] ep {ep+1}/{epochs} p_ss {p_ss:.3f} train_mse {tot/len(idx_tr):.4f} val_mse {va_mse:.4f} "
              f"best {best:.4f} {time.time()-t0:.0f}s", flush=True)
    if best_state:
        model.load_state_dict(best_state, strict=False)
    model.eval()
    return model, best


@torch.no_grad()
def rollout(model, bank, X, edges, centers, nbins, bs=64):
    N_FRAME_TOK = nbins * N_ACT
    N = len(X)
    a_fut = X[:, W:, 1:].argmax(-1)
    b_past = np.clip(np.searchsorted(edges, X[:, :W, 0], side="right"), 0, nbins - 1)
    a_past = X[:, :W, 1:].argmax(-1)
    idx_past = b_past * N_ACT + a_past
    pred_b = np.zeros((N, H), np.int64)
    bank_g = bank.to(DEV)
    for s in range(0, N, bs):
        e = min(s + bs, N)
        seq = bank_g[torch.from_numpy(idx_past[s:e]).to(DEV)]
        for k in range(H):
            act_k = torch.from_numpy(a_fut[s:e, k]).to(DEV)
            a_tok = bank_g[N_FRAME_TOK + act_k].unsqueeze(1)
            seq = torch.cat([seq, a_tok], dim=1)
            out = model(seq)
            zhat = out[:, -1, :]
            cand_idx = (torch.arange(nbins, device=DEV)[None, :] * N_ACT + act_k[:, None])
            cand = bank_g[cand_idx]
            sim = (zhat.unsqueeze(1) * cand).sum(-1)
            pb = sim.argmax(-1)
            pred_b[s:e, k] = pb.cpu().numpy()
            f_tok_idx = pb * N_ACT + act_k
            f_tok = bank_g[f_tok_idx].unsqueeze(1)
            seq = torch.cat([seq, f_tok], dim=1)
    return pred_b, centers[pred_b]


def derive_centers(b_norm_valid, edges, nbins):
    centers = np.zeros(nbins, np.float32)
    for j in range(nbins):
        lo = -1e9 if j == 0 else edges[j - 1]
        hi = 1e9 if j == nbins - 1 else edges[j]
        m = (b_norm_valid >= lo) & (b_norm_valid < hi)
        if m.any():
            centers[j] = float(b_norm_valid[m].mean())
        else:
            centers[j] = 0.5 * (lo + hi) if j not in (0, nbins - 1) else (lo if j == 0 else hi)
    return centers


def bucket_acc(pred_b, Y, edges, nbins):
    tb = np.clip(np.searchsorted(edges, Y, side="right"), 0, nbins - 1)
    return float((pred_b == tb).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr_lora", type=float, default=3e-4)
    ap.add_argument("--lr_io", type=float, default=1e-3)
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--whiten", action="store_true")
    ap.add_argument("--no_lora", action="store_true")
    ap.add_argument("--mode", default="full", choices=["full", "sample", "all"])
    ap.add_argument("--sizes", default="250,500,1000")
    ap.add_argument("--eval_sets", default="val,orig2,dist,close,far")
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--norm", default="none", choices=["none", "round_z", "per_action_z"])
    ap.add_argument("--ss", type=float, default=0.0)
    args = ap.parse_args()
    nbins = args.bins
    N_FRAME_TOK = nbins * N_ACT
    N_TOK = N_FRAME_TOK + N_ACT
    eval_sets = [s.strip() for s in args.eval_sets.split(",") if s.strip()]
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
    data_global = {}
    for tag in ROUNDS:
        r = raw[tag]
        b = (r["b"] - mu) / sd
        X, Y = windows(r["segs"], b, r["act"])
        data_global[tag] = {"X": X, "Y": Y.astype(np.float32), "b": b}

    def calibrate(tag):
        r = raw[tag]
        act = r["act"]
        b_raw = r["b"]
        st = {}
        if args.norm == "none":
            b = (b_raw - mu) / sd
        elif args.norm == "round_z":
            v = b_raw[act >= 0]
            mm, ss = float(v.mean()), float(v.std())
            st = {"mean": mm, "std": ss}
            b = (b_raw - mm) / ss
        elif args.norm == "per_action_z":
            b = b_raw.copy()
            for a in range(N_ACT):
                mask = act == a
                if mask.any():
                    mm, ss = float(b_raw[mask].mean()), (float(b_raw[mask].std()) or 1.0)
                    st[a] = (mm, ss)
                    b[mask] = (b_raw[mask] - mm) / ss
            b[act < 0] = 0.0
        return b.astype(np.float32), st

    data = {}
    stats = {}
    for tag in ROUNDS:
        b, st = calibrate(tag)
        stats[tag] = st
        X, Y = windows(raw[tag]["segs"], b, raw[tag]["act"])
        data[tag] = {"X": X, "Y": Y.astype(np.float32), "b": b}
    edges = np.quantile(data["orig"]["b"][raw["orig"]["act"] >= 0],
                        np.linspace(1, nbins - 1, nbins - 1) / nbins)
    centers = derive_centers(data["orig"]["b"][raw["orig"]["act"] >= 0], edges, nbins)
    print("ROI", int(roi.sum()), "mu/sd", mu, sd, "bins", nbins, "whiten", args.whiten,
          "norm", args.norm, "ss", args.ss, flush=True)
    print("edges", edges, "centers", centers, flush=True)
    for tag in ROUNDS:
        print("windows", tag, data[tag]["X"].shape, data[tag]["Y"].shape, flush=True)

    def to_global(tag, pv):
        """把校准空间 (N,H) 预测映射回全局归一化空间."""
        if args.norm == "none":
            return pv
        t = "orig" if tag == "val" else tag
        a_fut = data_global[t]["X"][:, W:, 1:].argmax(-1)
        if args.norm == "round_z":
            mm, ss = stats[t]["mean"], stats[t]["std"]
            return ((pv * ss + mm) - mu) / sd
        s_a = np.array([stats[t][a][1] for a in range(N_ACT)], np.float32)
        m_a = np.array([stats[t][a][0] for a in range(N_ACT)], np.float32)
        return ((pv * s_a[a_fut] + m_a[a_fut]) - mu) / sd

    def global_target(tag):
        t = "orig" if tag == "val" else tag
        if tag == "val":
            kk = int(len(data_global["orig"]["X"]) * 0.8)
            return data_global["orig"]["Y"][kk:]
        return data_global[t]["Y"]

    letters = "ABCDE"
    texts = []
    for d in range(nbins):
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
    bank, mu_tok, sd_tok = build_bank(backbone_ref, tok, texts, args.whiten)
    z_std = float(bank.std())
    in_scale = emb_std / z_std if z_std > 0 else 1.0
    sim = bank @ bank.T
    off = sim - torch.eye(N_TOK) * 10
    print(f"token bank {tuple(bank.shape)} z_std {z_std:.4f} in_scale {in_scale:.4f} "
          f"max_offdiag_cos {float(off.max()):.3f} mean_offdiag {float((sim.sum()-N_TOK)/(N_TOK*(N_TOK-1))):.3f}", flush=True)
    del backbone_ref
    torch.cuda.empty_cache()

    idxs = {}
    for tag in ROUNDS:
        idx, sup, a_fut, tgt = make_seq_idx(data[tag]["X"], data[tag]["Y"], edges, nbins)
        idxs[tag] = {"idx": idx, "a_fut": a_fut, "tgt": tgt}
    sup = make_seq_idx(data["orig"]["X"], data["orig"]["Y"], edges, nbins)[1]
    k = int(len(data["orig"]["X"]) * 0.8)
    print("train/val split", k, len(data["orig"]["X"]) - k, flush=True)

    ceil = {}
    ceil_global = {}
    for tag in ["orig2", "dist", "far", "close"]:
        Y = data[tag]["Y"]
        tb = np.clip(np.searchsorted(edges, Y, side="right"), 0, nbins - 1)
        ceil[tag] = r2(centers[tb], Y)
        ceil_global[tag] = r2(to_global(tag, centers[tb]), global_target(tag))
    print("bucket-center ceiling R2", ceil, "global", ceil_global, flush=True)

    res = {"config": {"W": W, "H": H, "bins": nbins, "N_TOK": N_TOK, "hidden": hdim, "epochs": args.epochs,
                      "bs": args.bs, "lr_lora": args.lr_lora, "lr_io": args.lr_io, "whiten": args.whiten,
                      "lora": not args.no_lora, "mu": mu, "sd": sd,
                      "bucket_edges": [float(x) for x in edges],
                      "bucket_centers": [float(x) for x in centers],
                      "ceiling_r2": ceil, "ceiling_r2_global": ceil_global,
                      "norm": args.norm, "ss": args.ss, "eval_sets": eval_sets},
           "full": {}, "sample_efficiency": {}, "teacher_forced": {}}

    def make_backbone():
        b = AutoModel.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                      device_map=DEV, use_kernels=False)
        for p in b.parameters():
            p.requires_grad_(False)
        b.eval()
        return b

    orig_idx = idxs["orig"]["idx"]
    orig_tgt = idxs["orig"]["tgt"]

    def run_job(n_train, tag, save_name=None):
        if n_train == k:
            sub = np.arange(k)
        else:
            sub = np.random.RandomState(0).permutation(k)[:n_train]
        tr_idx = orig_idx[sub]
        tr_tgt = orig_tgt[sub]
        va_idx = idxs["orig"]["idx"][k:]
        va_tgt = idxs["orig"]["tgt"][k:]
        print(f"\n=== [{tag}] n_train={len(sub)} epochs={args.epochs} whiten={args.whiten} bins={nbins} ===", flush=True)
        model, best = train_one(make_backbone, bank, tr_idx, sup, tr_tgt, va_idx, va_tgt,
                                args.epochs, args.bs, args.lr_lora, args.lr_io, in_scale,
                                seed=0, tag=tag, use_lora=not args.no_lora,
                                ss_max=args.ss, nbins=nbins)
        out = {"n_train": int(len(sub)), "val_tf_mse": float(best)}
        bank_g = bank.to(DEV)
        with torch.no_grad():
            tf_acc = {}
            for tg in eval_sets:
                if tg == "val":
                    ix, tt = idxs["orig"]["idx"][k:], idxs["orig"]["tgt"][k:]
                    af = idxs["orig"]["a_fut"][k:]
                else:
                    ix, tt = idxs[tg]["idx"], idxs[tg]["tgt"]
                    af = idxs[tg]["a_fut"]
                z = bank_g[torch.from_numpy(ix).to(DEV)]
                correct, tot = 0, 0
                for s in range(0, len(ix), 64):
                    e = min(s + 64, len(ix))
                    out_m = model(z[s:e])
                    zhat = out_m[:, sup, :]
                    for kk in range(H):
                        act_k = torch.from_numpy(af[s:e, kk]).to(DEV)
                        cand_idx = (torch.arange(nbins, device=DEV)[None, :] * N_ACT + act_k[:, None])
                        cand = bank_g[cand_idx]
                        sim2 = (zhat[:, kk, :].unsqueeze(1) * cand).sum(-1)
                        pb = sim2.argmax(-1).cpu().numpy()
                        tb = (tt[s:e, kk] // N_ACT)
                        correct += int((pb == tb).sum())
                        tot += len(pb)
                tf_acc[tg] = correct / tot
        out["tf_bucket_acc"] = tf_acc
        print(f"[{tag}] tf_bucket_acc {tf_acc}", flush=True)
        ro = {}
        for tg in eval_sets:
            if tg == "val":
                Xe, Ye = data["orig"]["X"][k:], data["orig"]["Y"][k:]
            else:
                Xe, Ye = data[tg]["X"], data[tg]["Y"]
            pb, pv = rollout(model, bank, Xe, edges, centers, nbins)
            pv_g = to_global(tg, pv)
            Yg = global_target(tg)
            ent = {"r2": r2(pv, Ye), "r2_global": r2(pv_g, Yg),
                   "bucket_acc": bucket_acc(pb, Ye, edges, nbins),
                   "per_step_r2": [r2(pv[:, j], Ye[:, j]) for j in range(H)],
                   "per_step_r2_global": [r2(pv_g[:, j], Yg[:, j]) for j in range(H)]}
            ro[tg] = ent
            print(f"[{tag}] rollout {tg}: r2 {ent['r2']:.4f} r2_global {ent['r2_global']:.4f} "
                  f"bacc {ent['bucket_acc']:.4f} "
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
        res["full"] = run_job(k, "r1cv_" + args.tag,
                              save_name=("r1cv_phys_" + args.tag + ".pt") if args.save else None)
    if args.mode in ("sample", "all"):
        if args.mode == "sample":
            res.pop("full", None)
        for n in [int(s) for s in args.sizes.split(",") if s.strip()]:
            res["sample_efficiency"][str(n)] = run_job(n, f"r1cv_{args.tag}_n{n}",
                                                       save_name=f"r1cv_phys_{args.tag}_n{n}.pt" if args.save else None)
    if args.mode == "all":
        args.no_lora = True
        res["frozen_no_lora"] = run_job(k, "r1cv_" + args.tag + "_frozen", save_name=None)
        args.no_lora = False

    res["elapsed_s"] = time.time() - t0
    out_path = os.path.join(OUT, f"r1cv_phys3_{args.tag}_b{nbins}_{'w' if args.whiten else 'n'}_"
                                  f"{args.norm}_ss{args.ss:g}_{args.mode}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("saved", out_path, "elapsed", res["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
