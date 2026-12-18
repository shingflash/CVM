# -*- coding: utf-8 -*-
"""C2: camera closed-loop tokenization comparison (10 rounds, LOO, action ablations).

Five groups asked by A review:
  1. continuous float token: encoder -> one d=8 float vector token -> head
  2. continuous quantized B bit: tanh latent d=8 uniformly quantized to b=1/2/4 bit/dim
     (B=8/16/32 bit/token) with straight-through
  3. discrete VQ same B bit: residual VQ K=256, M=1/2/4 codebooks -> 8/16/32 bit
  4. discrete super-token same token count: single VQ token with K=256 (B=8; identical
     to VQ M=1) or K=65536 (B=16); B=32 needs 2^32-entry codebook (infeasible)
  5. ridge_window: closed-form linear baseline on the flattened 270-dim window
Plus persistence / ridge_action closed-form baselines.

Input window X: W=30 past frames (normalized ROI brightness + action one-hot) and H=15
future action one-hot = (45,6) flattened 270.  Target Y: H=15 future normalized brightness.
Normalization: per-round z-score on P frames (round_z, transductive/oracle; R^2 is affine
invariant within a single test round) or early_z100 (causal: first 100 P frames of each
round only, deployable online calibration).

LOO: for each of 10 rounds, test on that round, train on the other 9 (per-round temporal
85/15 train/val split for early stopping / ridge alpha); fold "old_dist" is the cross-
distance (dist) condition.  Action ablations:
  future    : normal future-action-conditioned input
  no_action : all action channels zeroed
  shuffle   : future action trajectories permuted across windows (past actions kept)
"""
from __future__ import annotations
import argparse
import copy
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "latent_r1"))
import r1cv_phys2 as m  # noqa: E402

D = m.D
W, H, N_ACT = m.W, m.H, m.N_ACT
IN_DIM = (W + H) * (1 + N_ACT)  # 270
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HERE = os.path.join(ROOT, "c2")
CACHE = os.path.join(D, "c2_roi_b_cache.npz")
OUT_DEFAULT = os.path.join(HERE, "results_c2_camera.json")

ROUNDS10 = [
    ("old_orig", "selfex_cam_1930", "orig"),
    ("old_r2_orig", "selfex_cam_r2_orig", "orig"),
    ("old_dist", "selfex_cam_r3_dist", "dist"),
    ("old_close", "selfex_cam_r4_close", "close"),
    ("old_far", "selfex_cam_r5_far", "far"),
    ("new_orig", "selfex_cam_1218_orig", "orig"),
    ("new_r2_orig", "selfex_cam_1218_r2_orig", "orig"),
    ("new_r3_orig", "selfex_cam_1218_r3_orig", "orig"),
    ("new_r4_orig", "selfex_cam_1218_r4_orig", "orig"),
    ("new_r5_orig", "selfex_cam_1218_r5_orig", "orig"),
]

# config name -> dict(model kind, bits/token, qparams)
CONFIGS = {
    "cont_float": dict(kind="float", bits=256, tokens=1, note="d=8 float32 upper bound 256 bit/token"),
    "cont_quant_b8": dict(kind="quant", b=1, bits=8, tokens=1),
    "cont_quant_b16": dict(kind="quant", b=2, bits=16, tokens=1),
    "cont_quant_b32": dict(kind="quant", b=4, bits=32, tokens=1),
    "discrete_vq_b8": dict(kind="vq", K=256, M=1, bits=8, tokens=1),
    "discrete_vq_b16": dict(kind="vq", K=256, M=2, bits=16, tokens=2),
    "discrete_vq_b32": dict(kind="vq", K=256, M=4, bits=32, tokens=4),
    "discrete_super_b16": dict(kind="vq", K=65536, M=1, bits=16, tokens=1),
    "ridge_window": dict(kind="ridge", bits=8640, tokens=0, note="270 dims x float32 upper bound"),
}


def build_cache(force=False):
    if os.path.exists(CACHE) and not force:
        return np.load(CACHE)
    corr = np.load(os.path.join(D, "selfex_cam_1930_corr_map.npy"))
    roi = np.abs(corr) > 0.8
    arrays = {}
    for key, name, _cond in ROUNDS10:
        fr = np.load(os.path.join(D, name + "_frames.npy"))
        g = fr.astype(np.float32).mean(axis=3)
        b = g[:, roi].mean(axis=1).astype(np.float32)
        ds = np.load(os.path.join(D, name + "_dataset.npz"))
        act = ds["act"].astype(np.int64)
        arrays[key + "_b"] = b
        arrays[key + "_act"] = act
        print("cached", key, name, b.shape, "P frames", int((act >= 0).sum()), flush=True)
        del fr, g
    np.savez(CACHE, **arrays)
    print("wrote cache", CACHE, flush=True)
    return np.load(CACHE)


def round_windows(cache, key, name):
    """Return X (N,45,6), Y (N,15) for one round under round_z normalization."""
    b = cache[key + "_b"].astype(np.float32)
    act = cache[key + "_act"].astype(np.int64)
    mask = act >= 0
    mu = float(b[mask].mean())
    sd = float(b[mask].std() or 1.0)
    bn = ((b - mu) / sd).astype(np.float32)
    segs = m.segments(mask)
    X, Y = m.windows(segs, bn, act)
    return X.astype(np.float32), Y.astype(np.float32), mu, sd


def round_windows_early(cache, key, name, K=100):
    """Return X,Y normalized with mu/sd from the first K P frames (early_z100)."""
    b = cache[key + "_b"].astype(np.float32)
    act = cache[key + "_act"].astype(np.int64)
    mask = act >= 0
    v = b[mask][:K]
    mu = float(v.mean())
    sd = float(v.std() or 1.0)
    bn = ((b - mu) / sd).astype(np.float32)
    segs = m.segments(mask)
    X, Y = m.windows(segs, bn, act)
    return X.astype(np.float32), Y.astype(np.float32), mu, sd


def apply_action(X, mode, rng):
    if mode == "future":
        return X
    X = X.copy()
    if mode == "no_action":
        X[:, :, 1:] = 0.0
        return X
    if mode == "shuffle":
        fut = X[:, W:, 1:].copy()
        perm = rng.permutation(len(X))
        X[:, W:, 1:] = fut[perm]
        return X
    raise ValueError(mode)


def r2(p, y):
    return float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def fit_ridge(Xtr, Ytr, Xva, Yva, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0)):
    A = np.concatenate([Xtr, np.ones((len(Xtr), 1), np.float64)], 1).astype(np.float64)
    Av = np.concatenate([Xva, np.ones((len(Xva), 1), np.float64)], 1).astype(np.float64)
    Ytr = Ytr.astype(np.float64)
    best = None
    AtA = A.T @ A
    AtY = A.T @ Ytr
    for al in alphas:
        w = np.linalg.solve(AtA + al * np.eye(A.shape[1]), AtY)
        mv = float(((Av @ w - Yva) ** 2).mean())
        if best is None or mv < best[0]:
            best = (mv, al, w)
    return best[1], best[2]


def ridge_pred(w, X):
    A = np.concatenate([X, np.ones((len(X), 1), np.float64)], 1).astype(np.float64)
    return (A @ w).astype(np.float32)


class Enc(nn.Module):
    def __init__(self, d=8, hidden=256, in_dim=IN_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, d))

    def forward(self, x):
        return self.net(x.view(len(x), -1))


class Head(nn.Module):
    def __init__(self, d=8, hidden=256, out_dim=H):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, z):
        return self.net(z)


class VQ(nn.Module):
    """Residual VQ, same formulation as audio_wave/wave_exp.VQ."""
    def __init__(self, d, K, M, seed=0):
        super().__init__()
        self.K, self.M = K, M
        g = torch.Generator(device="cpu").manual_seed(1234 + seed)
        self.cb = nn.Parameter(torch.randn(M, K, d, generator=g) * 0.1)

    def forward(self, z):
        res = z
        qs, idxs = [], []
        for mi in range(self.M):
            c = self.cb[mi]
            d2 = -2 * res @ c.T + (c * c).sum(1)[None, :]
            idx = d2.argmin(1)
            q = c[idx]
            res = res - q
            qs.append(q)
            idxs.append(idx)
        zq = sum(qs)
        code_loss = F.mse_loss(z.detach(), zq)
        commit = F.mse_loss(z, zq.detach())
        zq_st = z + (zq - z).detach()
        return zq_st, torch.stack(idxs, 1), code_loss, commit


class TokenModel(nn.Module):
    def __init__(self, cfg, seed=0):
        super().__init__()
        self.kind = cfg["kind"]
        self.b = cfg.get("b", 0)
        self.d = 8
        self.enc = Enc(self.d)
        self.head = Head(self.d)
        self.vq = VQ(self.d, cfg["K"], cfg["M"], seed) if self.kind == "vq" else None

    def forward(self, x):
        z = self.enc(x)
        if self.kind == "float":
            return self.head(z), None
        if self.kind == "quant":
            L = float(2 ** self.b - 1)
            z = torch.tanh(z)
            q = torch.round((z + 1.0) * 0.5 * L)
            zq = 2.0 * q / L - 1.0
            zst = z + (zq - z).detach()
            return self.head(zst), None
        if self.kind == "vq":
            zq, idx, cl, cm = self.vq(z)
            return self.head(zq), (cl, cm, idx)
        raise ValueError(self.kind)


def eval_model(model, X, Y, bs=2048):
    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            p, _ = model(X[s:s + bs])
            preds.append(p)
    pred = torch.cat(preds, 0)
    return pred, float(F.mse_loss(pred, Y).item()), r2(pred.cpu().numpy(), Y.cpu().numpy())


def train_neural(cfg, Xtr, Ytr, Xva, Yva, seed, max_epochs, patience, batch=256, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = TokenModel(cfg, seed=seed).to(DEV)
    nparams = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr = torch.from_numpy(Xtr).to(DEV)
    Ytr = torch.from_numpy(Ytr).to(DEV)
    Xva = torch.from_numpy(Xva).to(DEV)
    Yva = torch.from_numpy(Yva).to(DEV)
    best_state = copy.deepcopy(model.state_dict())
    best_va = float("inf")
    best_ep = 0
    wait = 0
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=DEV)
        for s in range(0, len(Xtr), batch):
            j = perm[s:s + batch]
            pred, aux = model(Xtr[j])
            loss = F.mse_loss(pred, Ytr[j])
            if aux is not None:
                cl, cm, _idx = aux
                loss = loss + 0.25 * (cl + cm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv, auxv = model(Xva)
            va = float(F.mse_loss(pv, Yva).item())
            if auxv is not None:
                va += 0.0  # val selection on reconstruction prediction MSE only
        if va < best_va - 1e-9:
            best_va = va
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, nparams, best_va, best_ep


def run_one(cfg_name, cfg, action, seed, fold_idx, rounds, max_epochs, patience):
    t0 = time.time()
    test_key = rounds[fold_idx][0]
    rng = np.random.RandomState(1000 + fold_idx * 37 + {"future": 0, "no_action": 1, "shuffle": 2}[action])
    # test windows
    Xte, Yte = rounds[fold_idx][3], rounds[fold_idx][4]
    Xte = apply_action(Xte, action, rng)
    if cfg["kind"] == "ridge":
        Xtrs, Ytrs, Xvas, Yvas = [], [], [], []
        for fi, rr in enumerate(rounds):
            if fi == fold_idx:
                continue
            X = apply_action(rr[3], action, rng)
            Y = rr[4]
            ntr = int(0.85 * len(X))
            Xtrs.append(X[:ntr]); Ytrs.append(Y[:ntr])
            Xvas.append(X[ntr:]); Yvas.append(Y[ntr:])
        Xtr = np.concatenate(Xtrs, 0); Ytr = np.concatenate(Ytrs, 0)
        Xva = np.concatenate(Xvas, 0); Yva = np.concatenate(Yvas, 0)
        alpha, w = fit_ridge(Xtr.reshape(len(Xtr), -1), Ytr, Xva.reshape(len(Xva), -1), Yva)
        pred = ridge_pred(w, Xte.reshape(len(Xte), -1))
        mse = float(((pred - Yte) ** 2).mean())
        ent = dict(group=cfg_name, kind="ridge", bits=cfg["bits"], tokens=cfg["tokens"],
                   action=action, seed=None, fold=fold_idx, test_round=test_key,
                   test_condition=rounds[fold_idx][2], r2=r2(pred, Yte), mse=mse,
                   params=int(w.size), best_epoch=None, val_mse=None,
                   alpha=float(alpha), elapsed_s=time.time() - t0)
        return ent
    Xtrs, Ytrs, Xvas, Yvas = [], [], [], []
    for fi, rr in enumerate(rounds):
        if fi == fold_idx:
            continue
        X = apply_action(rr[3], action, rng)
        Y = rr[4]
        ntr = int(0.85 * len(X))
        Xtrs.append(X[:ntr]); Ytrs.append(Y[:ntr])
        Xvas.append(X[ntr:]); Yvas.append(Y[ntr:])
    Xtr = np.concatenate(Xtrs, 0); Ytr = np.concatenate(Ytrs, 0)
    Xva = np.concatenate(Xvas, 0); Yva = np.concatenate(Yvas, 0)
    model, nparams, best_va, best_ep = train_neural(cfg, Xtr, Ytr, Xva, Yva, seed,
                                                    max_epochs, patience)
    pred, mse, r2v = eval_model(model, torch.from_numpy(Xte).to(DEV), torch.from_numpy(Yte).to(DEV))
    usage = None
    if cfg["kind"] == "vq":
        model.eval()
        counts = []
        with torch.no_grad():
            idxs = []
            for s in range(0, len(Xte), 2048):
                p, aux = model(torch.from_numpy(Xte[s:s + 2048]).to(DEV))
                idxs.append(aux[2].cpu().numpy())
            allidx = np.concatenate(idxs, 0)
            for mi in range(cfg["M"]):
                counts.append(int(len(np.unique(allidx[:, mi]))))
        usage = counts
    ent = dict(group=cfg_name, kind=cfg["kind"], bits=cfg["bits"], tokens=cfg["tokens"],
               action=action, seed=seed, fold=fold_idx, test_round=test_key,
               test_condition=rounds[fold_idx][2], r2=r2v, mse=mse, params=nparams,
               best_epoch=best_ep, val_mse=best_va, code_usage_nonzero=usage,
               elapsed_s=time.time() - t0)
    return ent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(CONFIGS.keys()))
    ap.add_argument("--actions", default="future,no_action,shuffle")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--folds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--max_epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--norm", default="round_z", choices=["round_z", "early_z100"])
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--build_cache_only", action="store_true")
    args = ap.parse_args()
    cache = build_cache(False)
    if args.build_cache_only:
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    print("device", DEV, "cache", CACHE, flush=True)
    rounds = []
    for key, name, cond in ROUNDS10:
        if args.norm == "early_z100":
            X, Y, mu, sd = round_windows_early(cache, key, name, 100)
        else:
            X, Y, mu, sd = round_windows(cache, key, name)
        rounds.append((key, name, cond, X, Y))
        print(f"windows {key}: X {X.shape} Y {Y.shape} mu {mu:.2f} sd {sd:.2f}", flush=True)
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    actions = [a.strip() for a in args.actions.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    folds = [int(f) for f in args.folds.split(",") if f.strip()]
    res = {"config": {"W": W, "H": H, "N_ACT": N_ACT, "in_dim": IN_DIM, "device": DEV,
                      "rounds": [(k, n, c) for k, n, c in ROUNDS10],
                      "configs": {k: CONFIGS[k] for k in configs},
                      "actions": actions, "seeds": seeds, "folds": folds,
                      "max_epochs": args.max_epochs, "patience": args.patience,
                      "norm": args.norm,
                      "note": (f"{args.norm} per round; LOO; old_dist is dist cross-distance fold")},
           "runs": []}
    if os.path.exists(args.out):
        try:
            old = json.load(open(args.out, encoding="utf-8"))
            if not args.force:
                res["runs"] = old.get("runs", [])
                print("loaded existing runs", len(res["runs"]), flush=True)
        except Exception as e:
            print("warn old json unreadable:", e, flush=True)
    done = {}
    for r in res["runs"]:
        key = (r["group"], r["action"], r.get("seed"), r["fold"])
        done[key] = r
    total = 0
    for cname in configs:
        if cname not in CONFIGS:
            raise SystemExit(f"unknown config {cname}")
        cfg = CONFIGS[cname]
        for action in actions:
            for fold_idx in folds:
                seed_list = seeds if cfg["kind"] != "ridge" else [None]
                for seed in seed_list:
                    key = (cname, action, seed, fold_idx)
                    if key in done and not args.force:
                        print("skip existing", key, flush=True)
                        continue
                    ent = run_one(cname, cfg, action, seed if seed is not None else 0,
                                  fold_idx, rounds, args.max_epochs, args.patience)
                    if seed is None:
                        ent["seed"] = None
                    res["runs"].append(ent)
                    done[key] = ent
                    with open(args.out, "w", encoding="utf-8") as f:
                        json.dump(res, f, ensure_ascii=False, indent=1)
                    print(f"[{cname}][{action}][seed={seed}][fold={fold_idx} {ent['test_round']}] "
                          f"r2={ent['r2']:.4f} mse={ent['mse']:.5f} params={ent['params']} "
                          f"ep={ent.get('best_epoch')} usage={ent.get('code_usage_nonzero')} "
                          f"{ent['elapsed_s']:.1f}s", flush=True)
                    total += 1
    print("done runs", total, "total file runs", len(res["runs"]), "out", args.out, flush=True)


if __name__ == "__main__":
    main()
