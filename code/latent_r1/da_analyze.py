# -*- coding: utf-8 -*-
"""分析各轮亮度漂移并测试闭式基线（ridge_window）下的域适应/基线校正效果."""
import json
import os
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

D = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
ROUNDS = {
    "orig": "selfex_cam_1930",
    "orig2": "selfex_cam_r2_orig",
    "dist": "selfex_cam_r3_dist",
    "close": "selfex_cam_r4_close",
    "far": "selfex_cam_r5_far",
}
W, H, N_ACT = 30, 15, 5


def load_round(name):
    fr = np.load(os.path.join(D, name + "_frames.npy"))
    ds = np.load(os.path.join(D, name + "_dataset.npz"))
    g = fr.astype(np.float32).mean(axis=3)
    return {"fts": np.load(os.path.join(D, name + "_fts.npy")),
            "act": ds["act"].astype(np.int64), "g": g}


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


def ridge(Xtr, Ytr, Xte, Yte, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0)):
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
    B = np.concatenate([Xte, np.ones((len(Xte), 1))], 1).astype(np.float64)
    p = (B @ w).astype(np.float32)
    return {"alpha": al, "mse": float(((p - Yte) ** 2).mean()), "r2": r2(p, Yte)}
    return best[1]


def flat(X):
    return X.reshape(len(X), -1)


def main():
    torch_not_used = True  # noqa
    roi = np.abs(np.load(os.path.join(D, ROUNDS["orig"] + "_corr_map.npy"))) > 0.8
    raw = {}
    for tag, name in ROUNDS.items():
        r = load_round(name)
        r["b_raw"] = r["g"][:, roi].mean(axis=1).astype(np.float32)
        r["segs"] = segments(r["act"] >= 0)
        raw[tag] = r
    mu = float(raw["orig"]["b_raw"][raw["orig"]["act"] >= 0].mean())
    sd = float(raw["orig"]["b_raw"][raw["orig"]["act"] >= 0].std())
    print(f"ROI {int(roi.sum())} orig mu {mu:.4f} sd {sd:.4f}", flush=True)
    for tag in ROUNDS:
        r = raw[tag]
        v = r["b_raw"][r["act"] >= 0]
        per = {int(a): (float(r["b_raw"][r["act"] == a].mean()), float(r["b_raw"][r["act"] == a].std()))
               for a in range(N_ACT)}
        print(f"[{tag}] n_act={len(v)} b mean={v.mean():.4f} sd={v.std():.4f} "
              f"q={np.round(np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95]), 3)} "
              f"per_action={ {k: (round(a, 3), round(b, 3)) for k, (a, b) in per.items()} }", flush=True)

    # ---------- base data (global orig normalization, same as reference) ----------
    data = {}
    for tag in ROUNDS:
        r = raw[tag]
        b = (r["b_raw"] - mu) / sd
        X, Y = windows(r["segs"], b, r["act"])
        data[tag] = {"X": X, "Y": Y.astype(np.float32), "b": b, "segs": r["segs"]}

    def eval_ridge(name, Xtr, Ytr, Xte, Yte, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0)):
        # train/test split: first 80% orig windows used for train in reference; ridge internally splits 80/20
        res = ridge(flat(Xtr), Ytr, flat(Xte), Yte, alphas)
        return res

    results = {}

    # 0) reference global
    print("\n=== global normalization (reference) ===", flush=True)
    out = {}
    Xtr, Ytr = data["orig"]["X"], data["orig"]["Y"]
    for tag in ["orig2", "dist", "far", "close"]:
        r = eval_ridge(tag, Xtr, Ytr, data[tag]["X"], data[tag]["Y"])
        out[tag] = r
        print(tag, r, flush=True)
    results["global"] = out

    # 1) per-round z-score (unsupervised, from round's active frames)
    print("\n=== per-round z-score ===", flush=True)
    rstats = {}
    for tag in ROUNDS:
        v = raw[tag]["b_raw"][raw[tag]["act"] >= 0]
        rstats[tag] = (float(v.mean()), float(v.std()))
    dz = {}
    for tag in ROUNDS:
        m, s = rstats[tag]
        b = (raw[tag]["b_raw"] - m) / s
        X, Y = windows(raw[tag]["segs"], b, raw[tag]["act"])
        dz[tag] = {"X": X, "Y": Y.astype(np.float32)}
    out = {}
    for tag in ["orig2", "dist", "far", "close"]:
        r = eval_ridge(tag, dz["orig"]["X"], dz["orig"]["Y"], dz[tag]["X"], dz[tag]["Y"])
        out[tag] = r
        print(tag, r, flush=True)
    results["round_z"] = out

    # 2) per-round per-action z-score (test-time adaptation using known actions)
    print("\n=== per-round per-action z-score ===", flush=True)
    dpa = {}
    pstats = {}
    for tag in ROUNDS:
        r = raw[tag]
        st = {}
        for a in range(N_ACT):
            m = r["act"] == a
            ms = float(r["b_raw"][m].mean()) if m.any() else mu
            ss = float(r["b_raw"][m].std()) if m.any() else sd
            st[a] = (ms, ss)
        pstats[tag] = st
        b = np.zeros_like(r["b_raw"])
        act = r["act"]
        for a in range(N_ACT):
            m = act == a
            if m.any():
                b[m] = (r["b_raw"][m] - st[a][0]) / st[a][1]
        b[act < 0] = np.nan
        # windows() expects valid values only in segments (act>=0), replace nan with 0 safe
        b_safe = np.nan_to_num(b, nan=0.0)
        X, Y = windows(r["segs"], b_safe, r["act"])
        dpa[tag] = {"X": X, "Y": Y.astype(np.float32)}
    out = {}
    for tag in ["orig2", "dist", "far", "close"]:
        r = eval_ridge(tag, dpa["orig"]["X"], dpa["orig"]["Y"], dpa[tag]["X"], dpa[tag]["Y"])
        # reconstruct to global-normalized scale and compute R2 there
        # refit to get preds
        A = np.concatenate([flat(dpa["orig"]["X"]), np.ones((len(dpa["orig"]["X"]), 1))], 1).astype(np.float64)
        B = np.concatenate([flat(dpa[tag]["X"]), np.ones((len(dpa[tag]["X"]), 1))], 1).astype(np.float64)
        w = np.linalg.solve(A.T @ A + r["alpha"] * np.eye(A.shape[1]), A.T @ dpa["orig"]["Y"])
        pstd = (B @ w).astype(np.float32)
        # map back: pred_global = pstd * s_{future action} + m_{future action}
        Xte = data[tag]["X"]
        a_fut = Xte[:, W:, 1:].argmax(-1)
        pg = np.zeros_like(pstd)
        for a in range(N_ACT):
            mm = a_fut == a
            if mm.any():
                pg[mm] = pstd[mm] * pstats[tag][a][1] + pstats[tag][a][0]
        # also reconstruct true Y_global = data[tag]["Y"] * sd + mu
        yg = data[tag]["Y"] * sd + mu
        print(tag, "stdspace", r, "globalR2", r2(pg, yg), flush=True)
        out[tag] = {"std": r, "global_r2": r2(pg, yg)}
    results["per_action_z"] = out

    # 3) per-window baseline subtraction (subtract mean of last K input frames, K=5, from Y)
    print("\n=== window baseline subtraction K=5 ===", flush=True)
    for K in [5, 10, 30]:
        dw = {}
        for tag in ROUNDS:
            r = raw[tag]
            b = (r["b_raw"] - mu) / sd
            X, Y = windows(r["segs"], b, r["act"])
            base = X[:, W - K:W, 0].mean(axis=1, keepdims=True)
            X2 = X.copy()
            X2[:, :, 0] = X2[:, :, 0] - base
            Y2 = Y - base
            dw[tag] = {"X": X2, "Y": Y2.astype(np.float32), "base": base}
        out = {}
        for tag in ["orig2", "dist", "far", "close"]:
            res = eval_ridge(tag, dw["orig"]["X"], dw["orig"]["Y"], dw[tag]["X"], dw[tag]["Y"])
            # reconstruct preds and add baseline
            A = np.concatenate([flat(dw["orig"]["X"]), np.ones((len(dw["orig"]["X"]), 1))], 1).astype(np.float64)
            B = np.concatenate([flat(dw[tag]["X"]), np.ones((len(dw[tag]["X"]), 1))], 1).astype(np.float64)
            w = np.linalg.solve(A.T @ A + res["alpha"] * np.eye(A.shape[1]), A.T @ dw["orig"]["Y"])
            p = (B @ w).astype(np.float32) + dw[tag]["base"]
            yg = data[tag]["Y"]
            out[tag] = {"r2_delta": res["r2"], "r2_global": r2(p, yg)}
            print(f"K={K} {tag} deltaR2 {res['r2']:.4f} globalR2 {r2(p, yg):.4f}", flush=True)
        results[f"window_base_K{K}"] = out

    # 4) round_z + window baseline
    print("\n=== per-round z + window baseline K=5 ===", flush=True)
    dw = {}
    for tag in ROUNDS:
        m, s = rstats[tag]
        b = (raw[tag]["b_raw"] - m) / s
        X, Y = windows(raw[tag]["segs"], b, raw[tag]["act"])
        base = X[:, W - 5:W, 0].mean(axis=1, keepdims=True)
        X2 = X.copy(); X2[:, :, 0] -= base
        Y2 = Y - base
        dw[tag] = {"X": X2, "Y": Y2.astype(np.float32), "base": base}
    out = {}
    for tag in ["orig2", "dist", "far", "close"]:
        res = eval_ridge(tag, dw["orig"]["X"], dw["orig"]["Y"], dw[tag]["X"], dw[tag]["Y"])
        A = np.concatenate([flat(dw["orig"]["X"]), np.ones((len(dw["orig"]["X"]), 1))], 1).astype(np.float64)
        B = np.concatenate([flat(dw[tag]["X"]), np.ones((len(dw[tag]["X"]), 1))], 1).astype(np.float64)
        w = np.linalg.solve(A.T @ A + res["alpha"] * np.eye(A.shape[1]), A.T @ dw["orig"]["Y"])
        pstd = (B @ w).astype(np.float32) + dw[tag]["base"]
        m, s = rstats[tag]
        pg = pstd * s + m
        yg = data[tag]["Y"] * sd + mu
        print(tag, "delta", res["r2"], "globalR2", r2(pg, yg))
        out[tag] = {"r2_delta": res["r2"], "global_r2": r2(pg, yg)}
    results["round_z_window_base"] = out

    # 5) per-action z + window baseline
    print("\n=== per-action z + window baseline K=5 ===", flush=True)
    dw = {}
    for tag in ROUNDS:
        r = raw[tag]
        m, s = rstats[tag]
        b = (r["b_raw"] - mu) / sd
        X, Y = windows(r["segs"], b, r["act"])
        base = X[:, W - 5:W, 0].mean(axis=1, keepdims=True)
        # per-action residual after removing baseline? not straightforward; skip
    results["note"] = "per-action with window baseline not run"

    with open(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\latent_r1\results\da_analyze.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("saved da_analyze.json", flush=True)


if __name__ == "__main__":
    main()
