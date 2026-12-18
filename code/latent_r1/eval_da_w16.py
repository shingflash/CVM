# -*- coding: utf-8 -*-
"""在已训好的 w16 适配器上，快速评测测试时域适应归一化（none / round_z / per_action_z）。"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_free_rollout as efr
import r1cv_phys2 as m

MODEL_DIR = m.MODEL_DIR
D = m.D
OUT = m.OUT


def get_round_raw():
    roi = np.abs(np.load(os.path.join(D, m.ROUNDS["orig"] + "_corr_map.npy"))) > 0.8
    raw = {}
    for tag, name in m.ROUNDS.items():
        r = m.load_round(name)
        r["b"] = r["g"][:, roi].mean(axis=1).astype(np.float32)
        r["segs"] = m.segments(r["act"] >= 0)
        raw[tag] = r
    mu = float(raw["orig"]["b"][raw["orig"]["act"] >= 0].mean())
    sd = float(raw["orig"]["b"][raw["orig"]["act"] >= 0].std())
    return raw, mu, sd


def calibrate(raw, tag, mode, mu, sd):
    r = raw[tag]
    act = r["act"]
    b_raw = r["b"]
    st = {}
    if mode == "none":
        b = (b_raw - mu) / sd
    elif mode == "round_z":
        v = b_raw[act >= 0]
        mm, ss = float(v.mean()), float(v.std())
        st = {"mode": "round_z", "mean": mm, "std": ss}
        b = (b_raw - mm) / ss
    elif mode == "per_action_z":
        b = b_raw.copy()
        for a in range(m.N_ACT):
            mask = act == a
            if mask.any():
                mm, ss = float(b_raw[mask].mean()), (float(b_raw[mask].std()) or 1.0)
                st[int(a)] = (mm, ss)
                b[mask] = (b_raw[mask] - mm) / ss
        st["mode"] = "per_action_z"
    else:
        raise ValueError(mode)
    return b.astype(np.float32), st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=os.path.join(OUT, "r1cv_phys_w16.pt"))
    ap.add_argument("--bins", type=int, default=16)
    ap.add_argument("--whiten", action="store_true", default=True)
    ap.add_argument("--modes", default="none,round_z,per_action_z")
    ap.add_argument("--eval_sets", default="orig2,dist,far,close")
    ap.add_argument("--tag", default="da_w16")
    ap.add_argument("--rollout_modes", default="snap")
    ap.add_argument("--n_eval", type=int, default=600)
    ap.add_argument("--bs", type=int, default=128)
    args = ap.parse_args()
    modes = [s.strip() for s in args.modes.split(",")]
    eval_sets = [s.strip() for s in args.eval_sets.split(",")]
    rollout_modes = [s.strip() for s in args.rollout_modes.split(",")]
    nbins = args.bins
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()

    raw, mu, sd = get_round_raw()
    # 原始全局归一化数据（用于全局 R2 对照）
    data_global = {}
    for tag in m.ROUNDS:
        r = raw[tag]
        b = (r["b"] - mu) / sd
        X, Y = m.windows(r["segs"], b, r["act"])
        data_global[tag] = {"X": X, "Y": Y.astype(np.float32), "b": b}

    letters = "ABCDE"
    texts = []
    for d in range(nbins):
        for a in range(m.N_ACT):
            texts.append(f"亮度档{d}，动作{letters[a]}。")
    for a in range(m.N_ACT):
        texts.append(f"动作{letters[a]}。")

    tok = efr.AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    backbone, emb_std = efr.load_model(args.adapter)
    bank, mu_tok, sd_tok = m.build_bank(backbone, tok, texts, args.whiten)
    model = m.R1CVSeq(backbone, backbone.config.hidden_size, 1.0).to(m.DEV)
    st = torch.load(args.adapter, map_location="cpu")
    missing, unexpected = model.load_state_dict(st, strict=False)
    z_std = float(bank.std())
    in_scale = emb_std / z_std
    if not any("in_proj" in k2 for k2 in st):
        with torch.no_grad():
            model.in_proj.weight.mul_(in_scale)
    model.eval()
    print("adapter", args.adapter, "missing", len(missing), "unexpected", len(unexpected), flush=True)

    # 线性读出：按 orig transformed 的 centers
    res = {"adapter": args.adapter, "bins": nbins, "modes": {}}
    for mode in modes:
        data = {}
        stats = {}
        for tag in m.ROUNDS:
            r = raw[tag]
            b, stt = calibrate(raw, tag, mode, mu, sd)
            stats[tag] = stt
            X, Y = m.windows(r["segs"], b, r["act"])
            data[tag] = {"X": X, "Y": Y.astype(np.float32), "b": b}
        bo = data["orig"]["b"][raw["orig"]["act"] >= 0]
        edges = np.quantile(bo, np.linspace(1, nbins - 1, nbins - 1) / nbins)
        centers = m.derive_centers(bo, edges, nbins)
        Zb = bank[:nbins * m.N_ACT].float().numpy()
        yb = np.repeat(centers, m.N_ACT)
        A = np.concatenate([Zb, np.ones((len(Zb), 1), np.float32)], 1)
        sol, *_ = np.linalg.lstsq(A, yb, rcond=None)
        wlin = torch.from_numpy(sol[:-1]).to(m.DEV)

        out = {"stats": stats, "eval": {}}
        for tg in eval_sets:
            Xe, Ye = data[tg]["X"], data[tg]["Y"]
            if tg == "val":
                k = int(len(data["orig"]["X"]) * 0.8)
                Xe, Ye = data["orig"]["X"][k:], data["orig"]["Y"][k:]
            if args.n_eval > 0 and len(Xe) > args.n_eval:
                sel = np.linspace(0, len(Xe) - 1, args.n_eval).astype(np.int64)
                Xe, Ye = Xe[sel], Ye[sel]
            ent = {}
            for rmode in rollout_modes:
                fn = efr.rollout_snap if rmode == "snap" else efr.rollout_free
                pb, pv, plin = fn(model, bank, Xe, edges, centers, nbins, wlin, bs=args.bs)
                e = {"r2_grid": m.r2(pv, Ye), "r2_linear": m.r2(plin, Ye),
                     "bacc": m.bucket_acc(pb, Ye, edges, nbins)}
                # 还原到全局归一化空间的 R2
                if mode == "per_action_z" and tg != "val":
                    a_fut = Xe[:, m.W:, 1:].argmax(-1)
                    stt = stats[tg]
                    s_a = np.array([stt[a][1] for a in range(m.N_ACT)], np.float32)
                    m_a = np.array([stt[a][0] for a in range(m.N_ACT)], np.float32)
                    def back(p):
                        return (p * s_a[a_fut] + m_a[a_fut] - mu) / sd
                    Yg = data_global[tg]["Y"]
                    e["r2_grid_global"] = m.r2(back(pv), Yg)
                    e["r2_linear_global"] = m.r2(back(plin), Yg)
                    e["bacc_global"] = m.bucket_acc(
                        np.clip(np.searchsorted(edges, back(pv), side="right"), 0, nbins - 1), Yg,
                        edges, nbins)
                ent[rmode] = e
                print(f"[{mode}][{tg}] {rmode}: r2_grid {e['r2_grid']:.4f} r2_lin {e['r2_linear']:.4f} "
                      f"bacc {e['bacc']:.4f}"
                      + (f" g_r2 {e['r2_grid_global']:.4f}" if "r2_grid_global" in e else ""), flush=True)
            out["eval"][tg] = ent
        res["modes"][mode] = out
    res["elapsed_s"] = time.time() - t0
    p = os.path.join(OUT, f"eval_da_{args.tag}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("saved", p, flush=True)


if __name__ == "__main__":
    main()
