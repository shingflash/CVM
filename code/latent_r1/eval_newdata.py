# -*- coding: utf-8 -*-
"""在 2026-12-18 新采的 5 轮同机位独立数据上评测旧模型（跨轮/域适应）。

评测:
  - ridge_window 基线（用旧 orig 训练；分别看 none/round_z/early_z 校准）
  - R1-CV 适配器（w16 / da_ss05）snap + free rollout
模式:
  none      : 用旧 orig 的 mu/sd 直接归一化（不校准，预期崩）
  round_z   : 测试轮自身全部 P 帧的均值/方差做 z 归一化（整轮离线统计，oracle）
  early_zK  : 只用该轮最早 K 个 P 帧做 z 校准（可在线部署）
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_free_rollout as efr
import r1cv_phys2 as m

D = m.D
OUT = m.OUT

NEW_ROUNDS = [
    "selfex_cam_1218_orig",
    "selfex_cam_1218_r2_orig",
    "selfex_cam_1218_r3_orig",
    "selfex_cam_1218_r4_orig",
    "selfex_cam_1218_r5_orig",
]


def ridge_fit(Xtr, Ytr, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0)):
    k = int(len(Xtr) * 0.8)
    A = np.concatenate([Xtr, np.ones((len(Xtr), 1))], 1).astype(np.float64)
    best = None
    for al in alphas:
        w = np.linalg.solve(A[:k].T @ A[:k] + al * np.eye(A.shape[1]), A[:k].T @ Ytr[:k])
        mv = float(((A[k:] @ w - Ytr[k:]) ** 2).mean())
        if best is None or mv < best[0]:
            best = (mv, al)
    al = best[1]
    w = np.linalg.solve(A.T @ A + al * np.eye(A.shape[1]), A.T @ Ytr)
    return w, al


def ridge_pred(w, X):
    A = np.concatenate([X, np.ones((len(X), 1))], 1).astype(np.float64)
    return (A @ w).astype(np.float32)


def load_raw():
    roi = np.abs(np.load(os.path.join(D, m.ROUNDS["orig"] + "_corr_map.npy"))) > 0.8
    raw = {}
    for tag, name in m.ROUNDS.items():
        r = m.load_round(name)
        r["b"] = r["g"][:, roi].mean(axis=1).astype(np.float32)
        r["segs"] = m.segments(r["act"] >= 0)
        raw[tag] = r
    for i, name in enumerate(NEW_ROUNDS):
        r = m.load_round(name)
        r["b"] = r["g"][:, roi].mean(axis=1).astype(np.float32)
        r["segs"] = m.segments(r["act"] >= 0)
        raw[f"new{i+1}"] = r
    return raw, roi


def stats_corr(act, b):
    msk = act >= 0
    c = float(np.corrcoef(b[msk], act[msk])[0, 1])
    lv = [float(b[act == a].mean()) if (act == a).any() else None for a in range(m.N_ACT)]
    return c, lv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", default="w16,da_ss05")
    ap.add_argument("--modes", default="none,round_z,early_z100,early_z300")
    ap.add_argument("--bins", type=int, default=16)
    ap.add_argument("--n_eval", type=int, default=200)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--tag", default="new1218")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()

    raw, roi = load_raw()
    mu = float(raw["orig"]["b"][raw["orig"]["act"] >= 0].mean())
    sd = float(raw["orig"]["b"][raw["orig"]["act"] >= 0].std())
    print("ROI px", int(roi.sum()), "orig mu/sd", mu, sd, flush=True)

    res = {"roi_px": int(roi.sum()), "mu": mu, "sd": sd, "rounds": {}, "adapters": {}}
    for tag, r in raw.items():
        if tag == "orig":
            continue
        c, lv = stats_corr(r["act"], r["b"])
        segs = [(a, z) for a, z in r["segs"]]
        res["rounds"][tag] = {"corr_old_roi": c, "level_means": lv,
                              "segs": segs,
                              "act_frac": float((r["act"] >= 0).mean())}
        print(f"{tag}: corr {c:.3f} levels {[round(x,2) for x in lv]} segs {segs}", flush=True)

    def calib(tag, mode):
        r = raw[tag]
        act = r["act"]
        b_raw = r["b"]
        if mode == "none":
            return ((b_raw - mu) / sd).astype(np.float32), {"mean": mu, "std": sd, "n": 0}
        if mode == "round_z":
            v = b_raw[act >= 0]
            mm, ss = float(v.mean()), float(v.std())
            return ((b_raw - mm) / ss).astype(np.float32), {"mean": mm, "std": ss, "n": int(len(v))}
        if mode.startswith("early_z"):
            K = int(mode.replace("early_z", ""))
            v = b_raw[act >= 0][:K]
            mm, ss = float(v.mean()), float(v.std() or 1.0)
            return ((b_raw - mm) / ss).astype(np.float32), {"mean": mm, "std": ss, "n": int(len(v)), "K": K}
        raise ValueError(mode)

    # -------- ridge on old orig -> new rounds --------
    for mode in args.modes.split(","):
        b_orig, st_orig = calib("orig", "none" if mode == "none" else "round_z")
        Xo, Yo = m.windows(raw["orig"]["segs"], b_orig, raw["orig"]["act"])
        w, al = ridge_fit(Xo.reshape(len(Xo), -1), Yo)
        ridge_res = {"alpha": al, "eval": {}}
        for tag in raw:
            if not tag.startswith("new"):
                continue
            b, st = calib(tag, mode)
            Xt, Yt = m.windows(raw[tag]["segs"], b, raw[tag]["act"])
            Yhat = ridge_pred(w, Xt.reshape(len(Xt), -1))
            ridge_res["eval"][tag] = {"r2": m.r2(Yhat, Yt), "n_windows": int(len(Xt))}
            print(f"[ridge][{mode}][{tag}] r2 {ridge_res['eval'][tag]['r2']:.4f} n {len(Xt)}", flush=True)
        res.setdefault("ridge", {})[mode] = ridge_res

    # -------- R1-CV adapters --------
    letters = "ABCDE"
    texts = []
    for d in range(args.bins):
        for a in range(m.N_ACT):
            texts.append(f"亮度档{d}，动作{letters[a]}。")
    for a in range(m.N_ACT):
        texts.append(f"动作{letters[a]}。")
    tok = efr.AutoTokenizer.from_pretrained(m.MODEL_DIR, local_files_only=True)

    for aname in args.adapters.split(","):
        adapter = os.path.join(OUT, f"r1cv_phys_{aname}.pt")
        print("=== adapter", aname, adapter, flush=True)
        backbone, emb_std = efr.load_model(adapter)
        bank, mu_tok, sd_tok = m.build_bank(backbone, tok, texts, True)
        model = m.R1CVSeq(backbone, backbone.config.hidden_size, 1.0).to(m.DEV)
        st = torch.load(adapter, map_location="cpu")
        missing, unexpected = model.load_state_dict(st, strict=False)
        print("missing", len(missing), "unexpected", len(unexpected), flush=True)
        model.eval()
        ares = {}
        for mode in args.modes.split(","):
            data_orig_b, _ = calib("orig", "none" if mode == "none" else "round_z")
            bo = data_orig_b[raw["orig"]["act"] >= 0]
            edges = np.quantile(bo, np.linspace(1, args.bins - 1, args.bins - 1) / args.bins)
            centers = m.derive_centers(bo, edges, args.bins)
            Zb = bank[:args.bins * m.N_ACT].float().numpy()
            yb = np.repeat(centers, m.N_ACT)
            A = np.concatenate([Zb, np.ones((len(Zb), 1), np.float32)], 1)
            sol, *_ = np.linalg.lstsq(A, yb, rcond=None)
            wlin = torch.from_numpy(sol[:-1]).to(m.DEV)
            mres = {}
            for tag in raw:
                if not tag.startswith("new"):
                    continue
                b, stt = calib(tag, mode)
                Xt, Yt = m.windows(raw[tag]["segs"], b, raw[tag]["act"])
                if args.n_eval > 0 and len(Xt) > args.n_eval:
                    sel = np.linspace(0, len(Xt) - 1, args.n_eval).astype(np.int64)
                    Xt, Yt = Xt[sel], Yt[sel]
                ent = {}
                for rmode, fn in [("snap", efr.rollout_snap), ("free", efr.rollout_free)]:
                    pb, pv, plin = fn(model, bank, Xt, edges, centers, args.bins, wlin, bs=args.bs)
                    ent[rmode] = {"r2_grid": m.r2(pv, Yt), "r2_linear": m.r2(plin, Yt),
                                  "bacc": m.bucket_acc(pb, Yt, edges, args.bins)}
                    print(f"[{aname}][{mode}][{tag}] {rmode}: grid {ent[rmode]['r2_grid']:.4f} "
                          f"lin {ent[rmode]['r2_linear']:.4f} bacc {ent[rmode]['bacc']:.4f}", flush=True)
                ent["stats"] = stt
                ent["n_windows_full"] = int(len(m.windows(raw[tag]["segs"], b, raw[tag]["act"])[0]))
                mres[tag] = ent
            ares[mode] = mres
        res["adapters"][aname] = ares

    res["elapsed_s"] = time.time() - t0
    p = os.path.join(OUT, f"eval_newdata_{args.tag}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("saved", p, "elapsed", res["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
