# -*- coding: utf-8 -*-
"""加载 R1-CV 适配器，比较:
  - snapped rollout: 每步把预测向量吸附到最近的 bank token 再喂回
  - free rollout: 每步把预测向量 zhat 直接连续喂回 (真正的连续向量闭环)
  - linear readout: 用 bank token 拟合 z -> 亮度中心 的线性解码，替代桶 argmax
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r1cv_phys2 as m

MODEL_DIR = m.MODEL_DIR
D = m.D
OUT = m.OUT


def load_model(adapter_path, use_lora=True):
    backbone = AutoModel.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                         device_map=m.DEV, use_kernels=False)
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.eval()
    if use_lora:
        m.wrap_lora(backbone, r=16, alpha=32)
    # in_scale 与训练一致
    emb_std = float(backbone.get_input_embeddings().weight.float().std())
    return backbone, emb_std


@torch.no_grad()
def rollout_snap(model, bank, X, edges, centers, nbins, wlin, bs=64):
    N_FRAME_TOK = nbins * m.N_ACT
    W, H, N_ACT = m.W, m.H, m.N_ACT
    N = len(X)
    a_fut = X[:, W:, 1:].argmax(-1)
    b_past = np.clip(np.searchsorted(edges, X[:, :W, 0], side="right"), 0, nbins - 1)
    a_past = X[:, :W, 1:].argmax(-1)
    idx_past = b_past * N_ACT + a_past
    pred_b = np.zeros((N, H), np.int64)
    pred_lin = np.zeros((N, H), np.float32)
    bank_g = bank.to(m.DEV)
    for s in range(0, N, bs):
        e = min(s + bs, N)
        seq = bank_g[torch.from_numpy(idx_past[s:e]).to(m.DEV)]
        for k in range(H):
            act_k = torch.from_numpy(a_fut[s:e, k]).to(m.DEV)
            a_tok = bank_g[N_FRAME_TOK + act_k].unsqueeze(1)
            seq = torch.cat([seq, a_tok], dim=1)
            out = model(seq)
            zhat = out[:, -1, :]
            pred_lin[s:e, k] = (zhat @ wlin).cpu().numpy()
            cand_idx = (torch.arange(nbins, device=m.DEV)[None, :] * N_ACT + act_k[:, None])
            cand = bank_g[cand_idx]
            sim = (zhat.unsqueeze(1) * cand).sum(-1)
            pb = sim.argmax(-1)
            pred_b[s:e, k] = pb.cpu().numpy()
            f_tok_idx = pb * N_ACT + act_k
            seq = torch.cat([seq, bank_g[f_tok_idx].unsqueeze(1)], dim=1)
    return pred_b, centers[pred_b], pred_lin


@torch.no_grad()
def rollout_free(model, bank, X, edges, centers, nbins, wlin, bs=64):
    N_FRAME_TOK = nbins * m.N_ACT
    W, H, N_ACT = m.W, m.H, m.N_ACT
    N = len(X)
    a_fut = X[:, W:, 1:].argmax(-1)
    b_past = np.clip(np.searchsorted(edges, X[:, :W, 0], side="right"), 0, nbins - 1)
    a_past = X[:, :W, 1:].argmax(-1)
    idx_past = b_past * N_ACT + a_past
    pred_b = np.zeros((N, H), np.int64)
    pred_lin = np.zeros((N, H), np.float32)
    bank_g = bank.to(m.DEV)
    for s in range(0, N, bs):
        e = min(s + bs, N)
        seq = bank_g[torch.from_numpy(idx_past[s:e]).to(m.DEV)]
        for k in range(H):
            act_k = torch.from_numpy(a_fut[s:e, k]).to(m.DEV)
            a_tok = bank_g[N_FRAME_TOK + act_k].unsqueeze(1)
            seq = torch.cat([seq, a_tok], dim=1)
            out = model(seq)
            zhat = out[:, -1, :]  # unit norm
            pred_lin[s:e, k] = (zhat @ wlin).cpu().numpy()
            cand_idx = (torch.arange(nbins, device=m.DEV)[None, :] * N_ACT + act_k[:, None])
            cand = bank_g[cand_idx]
            sim = (zhat.unsqueeze(1) * cand).sum(-1)
            pred_b[s:e, k] = sim.argmax(-1).cpu().numpy()
            seq = torch.cat([seq, zhat.unsqueeze(1)], dim=1)  # 连续喂回
    return pred_b, centers[pred_b], pred_lin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--bins", type=int, default=16)
    ap.add_argument("--whiten", action="store_true")
    ap.add_argument("--eval_sets", default="val,orig2,dist")
    ap.add_argument("--tag", default="free")
    args = ap.parse_args()
    nbins = args.bins
    eval_sets = [s.strip() for s in args.eval_sets.split(",") if s.strip()]
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True

    roi = np.abs(np.load(os.path.join(D, m.ROUNDS["orig"] + "_corr_map.npy"))) > 0.8
    raw = {}
    for tag, name in m.ROUNDS.items():
        r = m.load_round(name)
        r["b"] = r["g"][:, roi].mean(axis=1).astype(np.float32)
        r["segs"] = m.segments(r["act"] >= 0)
        raw[tag] = r
    mu = float(raw["orig"]["b"][raw["orig"]["act"] >= 0].mean())
    sd = float(raw["orig"]["b"][raw["orig"]["act"] >= 0].std())
    data = {}
    for tag in m.ROUNDS:
        r = raw[tag]
        b = (r["b"] - mu) / sd
        X, Y = m.windows(r["segs"], b, r["act"])
        data[tag] = {"X": X, "Y": Y.astype(np.float32), "b": b}
    edges = np.quantile(data["orig"]["b"][raw["orig"]["act"] >= 0],
                        np.linspace(1, nbins - 1, nbins - 1) / nbins)
    centers = m.derive_centers(data["orig"]["b"][raw["orig"]["act"] >= 0], edges, nbins)
    k = int(len(data["orig"]["X"]) * 0.8)

    letters = "ABCDE"
    texts = []
    for d in range(nbins):
        for a in range(m.N_ACT):
            texts.append(f"亮度档{d}，动作{letters[a]}。")
    for a in range(m.N_ACT):
        texts.append(f"动作{letters[a]}。")

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    backbone, emb_std = load_model(args.adapter)
    # 重新建 bank（不需要梯度）
    bank, mu_tok, sd_tok = m.build_bank(backbone, tok, texts, args.whiten)
    model = m.R1CVSeq(backbone, backbone.config.hidden_size, 1.0).to(m.DEV)
    st = torch.load(args.adapter, map_location="cpu")
    missing, unexpected = model.load_state_dict(st, strict=False)
    print("load adapter: missing", len(missing), "unexpected", len(unexpected), flush=True)
    z_std = float(bank.std())
    in_scale = emb_std / z_std
    model.in_proj.weight.data = model.in_proj.weight.data * in_scale if not any("in_proj" in k2 for k2 in st) else model.in_proj.weight.data
    # 若 state 已包含 in_proj 则不缩放；先检查
    print("has_in_proj_in_state", any("in_proj" in k2 for k2 in st), flush=True)
    # 若 state 不含 in_proj，重新加载初始缩放（正常不会出现）
    if not any("in_proj" in k2 for k2 in st):
        with torch.no_grad():
            model.in_proj.weight.mul_(in_scale)
            model.load_state_dict({k2: v for k2, v in st.items() if "in_proj" not in k2}, strict=False)
    model.eval()

    # 线性读出 w: bank token -> 亮度中心
    Zb = bank[:nbins * m.N_ACT].float().numpy()
    yb = np.repeat(centers, m.N_ACT)
    A = np.concatenate([Zb, np.ones((len(Zb), 1), np.float32)], 1)
    sol, *_ = np.linalg.lstsq(A, yb, rcond=None)
    w = torch.from_numpy(sol[:-1]).to(m.DEV)
    b = float(sol[-1])
    wlin = w
    pred_bank = A @ sol
    print("linear readout bank fit R2", m.r2(pred_bank.astype(np.float32), yb), "bias", b, flush=True)

    sup = m.make_seq_idx(data["orig"]["X"], data["orig"]["Y"], edges, nbins)[1]
    res = {"adapter": args.adapter, "bins": nbins, "whiten": args.whiten, "eval_sets": eval_sets}
    for tg in eval_sets:
        if tg == "val":
            Xe, Ye = data["orig"]["X"][k:], data["orig"]["Y"][k:]
        else:
            Xe, Ye = data[tg]["X"], data[tg]["Y"]
        ent = {}
        for mode, fn in [("snap", rollout_snap), ("free", rollout_free)]:
            pb, pv, plin = fn(model, bank, Xe, edges, centers, nbins, wlin)
            ent[mode] = {
                "r2_grid": m.r2(pv, Ye),
                "r2_linear": m.r2(plin, Ye),
                "bucket_acc": m.bucket_acc(pb, Ye, edges, nbins),
                "per_step_r2_grid": [m.r2(pv[:, j], Ye[:, j]) for j in range(m.H)],
                "per_step_r2_linear": [m.r2(plin[:, j], Ye[:, j]) for j in range(m.H)],
            }
            print(f"[{tg}] {mode}: r2_grid {ent[mode]['r2_grid']:.4f} r2_linear {ent[mode]['r2_linear']:.4f} "
                  f"bacc {ent[mode]['bucket_acc']:.4f}", flush=True)
        res[tg] = ent
    res["elapsed_s"] = time.time() - t0
    p = os.path.join(OUT, f"eval_free_rollout_{args.tag}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("saved", p, "elapsed", res["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
