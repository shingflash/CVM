# -*- coding: utf-8 -*-
"""Minimal frame-invariance / SE(2) viewpoint augmentation experiment (P1 #6).

Data: existing camera closed-loop traces (10 rounds). Train on orig rounds only
(old_orig + old_r2_orig), test out-of-domain on old_dist/old_close/old_far.
Variants (same TokenModel float d=8, 2 seeds):
  abs          : early_z100 normalized absolute brightness trace (C2 contract)
  abs_aug      : abs + SE(2) viewpoint-augmented traces (rotation/scale/translation
                 applied to source RGB frames before ROI mean; projection-level proxy
                 for camera SE(3); not a full 3D-equivariant network)
  rel          : relative-to-last-observed brightness (anchor = last observed frame,
                 scale = std of observed W frames); predicts future delta
  rel_aug      : rel + same augmented traces
Frame-invariant metric: skill = 1 - MSE(pred, y) / MSE(anchor, y), where anchor
repeats the last observed brightness (affine gain/offset invariant within a window).
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import cv2
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import c2_camera as C  # noqa: E402

D = C.D
W, H, N_ACT = C.W, C.H, C.N_ACT
SRC = [("old_orig", "selfex_cam_1930"), ("old_r2_orig", "selfex_cam_r2_orig")]
TARGETS = [("old_dist", "selfex_cam_r3_dist", "dist"),
           ("old_close", "selfex_cam_r4_close", "close"),
           ("old_far", "selfex_cam_r5_far", "far")]
CFG = C.CONFIGS["cont_float"]


def raw_windows_from_trace(b, act):
    b = b.astype(np.float32)
    act = act.astype(np.int64)
    mask = act >= 0
    segs = C.m.segments(mask)
    X, Y = C.m.windows(segs, b, act)
    return X.astype(np.float32), Y.astype(np.float32)


def early_stats(b, act, K=100):
    v = b.astype(np.float32)[act >= 0][:K]
    mu = float(v.mean()); sd = float(v.std() or 1.0)
    return mu, sd


def make_abs(rawX, rawY, mu, sd):
    X = rawX.copy(); Y = rawY.copy()
    X[:, :W, 0] = (X[:, :W, 0] - mu) / sd
    Y = (Y - mu) / sd
    return X, Y.astype(np.float32)


def make_rel(rawX, rawY):
    anchor = rawX[:, W - 1, 0].copy()
    scale = rawX[:, :W, 0].std(axis=1) + 1e-3
    X = rawX.copy()
    X[:, :W, 0] = (X[:, :W, 0] - anchor[:, None]) / scale[:, None]
    Y = (rawY - anchor[:, None]) / scale[:, None]
    return X.astype(np.float32), Y.astype(np.float32), anchor, scale


def aug_transforms():
    cx, cy = 80.0, 60.0
    out = []
    for ang in (-6.0, 6.0):
        M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        out.append((f"rot{ang:+.0f}", M))
    for sc in (0.92, 1.08):
        M = cv2.getRotationMatrix2D((cx, cy), 0.0, sc)
        out.append((f"scale{sc:.2f}", M))
    for dx, dy in ((8.0, 0.0), (0.0, 6.0)):
        M = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
        out.append((f"shift{dx:+.0f}_{dy:+.0f}", M))
    return out


def make_aug_traces(name, log=print):
    cache_path = os.path.join(D, f"frame_inv_aug_{name}.npz")
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        act = z["act"].astype(np.int64)
        out = [(k, z[k], act) for k in z.files if k != "act"]
        log(f"aug {name}: loaded cached {len(out)} views")
        return out
    corr = np.load(os.path.join(D, name + "_corr_map.npy"))
    roi = np.abs(corr) > 0.8
    fr = np.load(os.path.join(D, name + "_frames.npy"), mmap_mode="r")
    ds = np.load(os.path.join(D, name + "_dataset.npz"))
    act = ds["act"].astype(np.int64)
    trs = aug_transforms()
    bs = {tag: np.zeros(len(fr), np.float32) for tag, _ in trs}
    t0 = time.time()
    for i in range(len(fr)):
        g = fr[i].astype(np.float32).mean(axis=2)
        for tag, M in trs:
            w = cv2.warpAffine(g, M, (g.shape[1], g.shape[0]), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            bs[tag][i] = float(w[roi].mean())
    log(f"aug {name}: {len(fr)} frames x {len(trs)} views in {time.time()-t0:.1f}s")
    np.savez(cache_path, act=act, **{tag: bs[tag] for tag, _ in trs})
    return [(tag, bs[tag], act) for tag, _ in trs]


def prep_pool(keys, mode="abs"):
    """Return dict with train/val lists and per-trace metadata."""
    cache = np.load(C.CACHE)
    out = {"train": [], "val": [], "meta": []}
    for key, name in SRC:
        rawX, rawY = raw_windows_from_trace(cache[key + "_b"], cache[key + "_act"])
        mu, sd = early_stats(cache[key + "_b"], cache[key + "_act"])
        if mode == "abs":
            X, Y = make_abs(rawX, rawY, mu, sd)
            anchor = rawX[:, W - 1, 0]; scale = np.ones(len(X))
        else:
            X, Y, anchor, scale = make_rel(rawX, rawY)
        ntr = int(0.85 * len(X))
        out["train"].append((X[:ntr], Y[:ntr]))
        out["val"].append((X[ntr:], Y[ntr:]))
        out["meta"].append(dict(key=key, n=len(X), ntr=ntr, kind="orig"))
        if key in keys:
            for tag, b, act in make_aug_traces(name):
                rawXa, rawYa = raw_windows_from_trace(b, act)
                mua, sda = early_stats(b, act)
                if mode == "abs":
                    Xa, Ya = make_abs(rawXa, rawYa, mua, sda)
                else:
                    Xa, Ya, _, _ = make_rel(rawXa, rawYa)
                ntr2 = int(0.85 * len(Xa))
                out["train"].append((Xa[:ntr2], Ya[:ntr2]))
                out["val"].append((Xa[ntr2:], Ya[ntr2:]))
                out["meta"].append(dict(key=key + ":" + tag, n=len(Xa), ntr=ntr2, kind="aug"))
    out["train"] = (np.concatenate([z[0] for z in out["train"]], 0),
                    np.concatenate([z[1] for z in out["train"]], 0))
    out["val"] = (np.concatenate([z[0] for z in out["val"]], 0),
                  np.concatenate([z[1] for z in out["val"]], 0))
    return out


def eval_target(key, name, cond, mode):
    cache = np.load(C.CACHE)
    rawX, rawY = raw_windows_from_trace(cache[key + "_b"], cache[key + "_act"])
    mu, sd = early_stats(cache[key + "_b"], cache[key + "_act"])
    anchor = rawX[:, W - 1, 0]
    if mode == "abs":
        Xt, Yt = make_abs(rawX, rawY, mu, sd)
    else:
        Xt, Yt, anchor, scale = make_rel(rawX, rawY)
    return dict(key=key, name=name, cond=cond, X=Xt, Y=Yt, rawY=rawY, anchor=anchor,
                mu=mu, sd=sd, scale=(scale if mode != "abs" else np.ones(len(Xt), np.float32)))


def metrics_for(pred, Y, rawY, anchor, scale, mode, mu, sd):
    pred = np.asarray(pred, np.float32)
    if mode == "abs":
        raw_pred = pred * sd + mu
    else:
        raw_pred = anchor[:, None] + scale[:, None] * pred
    denom = np.mean((anchor[:, None] - rawY) ** 2)
    skill = float(1 - np.mean((raw_pred - rawY) ** 2) / max(denom, 1e-12))
    return dict(skill=skill, r2_norm=float(C.r2(pred, Y)),
                mse_norm=float(np.mean((pred - Y) ** 2)),
                mse_raw=float(np.mean((raw_pred - rawY) ** 2)),
                persistence_mse_raw=float(denom))


def run_variant(variant, seeds, max_epochs, patience, log=print):
    mode = "rel" if variant.startswith("rel") else "abs"
    aug = variant.endswith("_aug")
    t0 = time.time()
    pool = prep_pool(keys=(set(k for k, _ in SRC) if aug else set()), mode=mode)
    Xtr, Ytr = pool["train"]; Xva, Yva = pool["val"]
    log(f"[{variant}] train {Xtr.shape} val {Xva.shape} traces {len(pool['meta'])}")
    res = {"variant": variant, "mode": mode, "aug": bool(aug), "seeds": seeds,
           "n_train": int(len(Xtr)), "n_val": int(len(Xva)),
           "n_params": None, "targets": [], "models": []}
    # precompute targets with their own representation
    tds = [eval_target(k, n, c, mode) for k, n, c in TARGETS]
    for seed in seeds:
        model, nparams, best_va, best_ep = C.train_neural(
            CFG, Xtr, Ytr, Xva, Yva, seed, max_epochs, patience)
        if res["n_params"] is None:
            res["n_params"] = int(nparams)
        for td in tds:
            pred, mse_n, r2n = C.eval_model(
                model, torch.from_numpy(td["X"]).to(C.DEV),
                torch.from_numpy(td["Y"]).to(C.DEV))
            m = metrics_for(pred.cpu().numpy(), td["Y"], td["rawY"],
                            td["anchor"], td["scale"], mode, td["mu"], td["sd"])
            rec = dict(seed=seed, key=td["key"], cond=td["cond"], **m)
            res["targets"].append(rec)
            log(f"  {variant} seed{seed} {td['key']}: skill={m['skill']:.4f} "
                f"r2_norm={m['r2_norm']:.4f} mse_norm={m['mse_norm']:.4f} best_ep={best_ep}")
        res["models"].append(dict(seed=seed, best_val_mse=float(best_va), best_epoch=int(best_ep)))
    res["elapsed_s"] = time.time() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="abs,rel,abs_aug,rel_aug")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--max_epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "results_frame_inv.json"))
    args = ap.parse_args()
    # run on CPU by default to avoid GPU contention with C2 job
    C.DEV = "cuda" if (torch.cuda.is_available() and os.environ.get("FRAME_INV_GPU") == "1") else "cpu"
    print("DEV", C.DEV, flush=True)
    allres = {"note": "minimal trace-level reference-frame test; SE(2) image augmentation is a proxy, not full SE(3) equivariance",
              "src": SRC, "targets": [t[0] for t in TARGETS],
              "epochs": args.max_epochs, "patience": args.patience,
              "variants": {}}
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for v in [x.strip() for x in args.variants.split(",") if x.strip()]:
        allres["variants"][v] = run_variant(v, seeds, args.max_epochs, args.patience)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(allres, f, ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
