# -*- coding: utf-8 -*-
"""C4 cross-domain predictability: expanded C3 settings + preregistered metrics.

Pre-registration: paper/C4_PREREG.md (frozen before C3 results).
Operationalization notes (documented in report):
- d=16 is infeasible under the frozen C3 raw-feature interface: V/A raw dims=8,
  M raw dims=10; PCA cannot produce 16 independent token dims. Settings use d=4/8;
  d=16 is reported as infeasible rather than fabricated.
- probe_frac is target probe-train fraction of total tokens; probe_val=0.10 and
  test=0.15 stay fixed; pretrain_frac = 0.75 - probe_frac, so probe_frac=0.15
  exactly reproduces C3 split 60/15/10/15.
- src_frac is fraction of the canonical source pretrain segment (first 60% tokens).
- Tokenizers (first 60% per domain, PCA dmax=8) are frozen canonical tokens from C3.
"""
from __future__ import annotations
import argparse
import itertools
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "c3"))
sys.path.insert(0, os.path.join(ROOT, "model"))
import c3_transfer as c3  # noqa: E402

L = 30
DOMAINS = ["V", "M", "A"]
DEFAULT_SETTINGS = [
    # (d, src_frac, probe_frac)
    (8, 1.0, 0.15),   # baseline C3 split (60/15/10/15)
    (4, 0.25, 0.05),
    (4, 0.5, 0.30),
    (4, 1.0, 0.15),
    (8, 0.25, 0.30),
    (8, 0.5, 0.05),
]
METRICS = [
    "CKA_lin", "CKA_top8", "CKA_raw",
    "ER_S", "ER_T", "SR_S", "SR_T",
    "slope_S", "slope_T", "abs_dslope",
    "MI_KSG", "MI_keep_S", "MI_keep_T", "cos_mean_tokens",
]
TRIVIAL = ["target_data_volume", "source_data_volume", "CKA_raw", "cos_mean_tokens",
           "ER_T", "SR_T", "slope_T", "MI_keep_T"]


# ---------------- metrics ----------------
def _center(x):
    return x - x.mean(0, keepdims=True)


def cka_lin(X, Y):
    Xc = _center(np.asarray(X, dtype=np.float64))
    Yc = _center(np.asarray(Y, dtype=np.float64))
    if len(Xc) == 0 or len(Yc) == 0:
        return 0.0
    num = np.sum((Xc.T @ Yc) ** 2)
    a = np.sum((Xc.T @ Xc) ** 2)
    b = np.sum((Yc.T @ Yc) ** 2)
    if a <= 0 or b <= 0:
        return 0.0
    return float(num / math.sqrt(a * b))


def _topk_scores(X, k=8):
    Xc = _center(np.asarray(X, dtype=np.float64))
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(k, U.shape[1])
    return U[:, :k] * S[:k]


def cka_top8(X, Y):
    return cka_lin(_topk_scores(X, 8), _topk_scores(Y, 8))


def spectral_stats(H):
    Hc = _center(np.asarray(H, dtype=np.float64))
    s = np.linalg.svd(Hc, compute_uv=False)
    lam = s ** 2
    tot = float(lam.sum())
    if tot <= 0:
        return 0.0, 0.0, 0.0
    p = lam / tot
    nz = p[p > 0]
    er = float(np.exp(-np.sum(nz * np.log(nz))))
    sr = float(tot / lam[0]) if lam[0] > 0 else 0.0
    nz_s = s[s > 1e-9]
    k = min(32, len(nz_s))
    if k >= 2:
        idx = np.arange(1, k + 1, dtype=np.float64)
        slope = float(np.polyfit(np.log(idx), np.log(nz_s[:k]), 1)[0])
    else:
        slope = 0.0
    return er, sr, slope


def _digamma(x):
    try:
        from scipy.special import digamma
        return digamma(x)
    except Exception:
        x = np.asarray(x, dtype=np.float64)
        out = np.zeros_like(x)
        for i, v in enumerate(x.ravel()):
            a = float(v)
            r = 0.0
            while a < 6:
                r -= 1.0 / a
                a += 1.0
            out.ravel()[i] = r + math.log(a) - 0.5 / a - 1.0 / (12 * a * a) + 1.0 / (120 * a ** 4)
        return out


def _pairwise_cheb(X):
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        D[i] = np.max(np.abs(X - X[i]), axis=1)
    return D


def ksg_mi(X, Y, k=5):
    """KSG estimator for paired (X_i, Y_i), nats. X/Y may be 1D or 2D."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]
    n = min(len(X), len(Y))
    X, Y = X[:n], Y[:n]
    if n <= k + 1:
        return 0.0
    dx = _pairwise_cheb(X)
    dy = _pairwise_cheb(Y)
    dz = np.maximum(dx, dy)
    # exclude self
    for mat in (dx, dy, dz):
        np.fill_diagonal(mat, np.inf)
    eps = np.partition(dz, k - 1, axis=1)[:, k - 1]
    small = 1e-12
    nx = np.sum(dx < eps[:, None] - small, axis=1)
    ny = np.sum(dy < eps[:, None] - small, axis=1)
    I = _digamma(k) + _digamma(n) - np.mean(_digamma(nx + 1) + _digamma(ny + 1))
    return float(I)


def pc1(H):
    Hc = _center(np.asarray(H, dtype=np.float64))
    U, S, Vt = np.linalg.svd(Hc, full_matrices=False)
    if S.size == 0 or S[0] <= 0:
        return np.zeros(len(Hc))
    return U[:, 0] * S[0]


def _sub_idx(n, maxn=512):
    if n <= maxn:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, maxn).round().astype(int))


def _cos(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0


def metric_block(Hs, Ht, rawS, rawT, keep_xs, keep_xt, mean_s, mean_t):
    """Hs/Ht: hidden (>= n samples with same order after subsampling by caller)."""
    er_s, sr_s, sl_s = spectral_stats(Hs)
    er_t, sr_t, sl_t = spectral_stats(Ht)
    m = {
        "CKA_lin": cka_lin(Hs, Ht),
        "CKA_top8": cka_top8(Hs, Ht),
        "CKA_raw": cka_lin(rawS.reshape(len(rawS), -1), rawT.reshape(len(rawT), -1)),
        "ER_S": er_s, "ER_T": er_t, "SR_S": sr_s, "SR_T": sr_t,
        "slope_S": sl_s, "slope_T": sl_t, "abs_dslope": abs(sl_s - sl_t),
        "MI_keep_S": ksg_mi(keep_xs, pc1(Hs)[:, None], 5),
        "MI_keep_T": ksg_mi(keep_xt, pc1(Ht)[:, None], 5),
        "cos_mean_tokens": _cos(mean_s, mean_t),
    }
    # quantile-aligned PC1 pairing, n = min(len)
    n = min(len(Hs), len(Ht))
    xs = np.sort(pc1(Hs))[:n]
    xt = np.sort(pc1(Ht))[:n]
    m["MI_KSG"] = ksg_mi(xs[:, None], xt[:, None], 5)
    return m


# ---------------- tCN model (parameterized d) ----------------
class CausalBlock(nn.Module):
    def __init__(self, cin, cout, kernel=3, dilation=1):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, kernel, dilation=dilation)

    def forward(self, x):
        return F.relu(self.conv(F.pad(x, (self.pad, 0)))[..., :x.shape[-1]])


class SharedTCN(nn.Module):
    def __init__(self, d=8, hidden=64, dilations=(1, 2, 4)):
        super().__init__()
        layers, cin = [], d
        for dil in dilations:
            layers.append(CausalBlock(cin, hidden, 3, dil))
            cin = hidden
        self.layers = nn.ModuleList(layers)
        self.hidden = hidden

    def forward(self, x):
        h = x.transpose(1, 2)
        for lay in self.layers:
            h = lay(h)
        return h[:, :, -1]


class Net(nn.Module):
    def __init__(self, d=8, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.backbone = SharedTCN(d=d)
        self.head = nn.Linear(64, d)

    def forward(self, x):
        return self.head(self.backbone(x))


def train_backbone(Xtr, Ytr, Xva, Yva, d, seed, epochs, patience, dev, batch=128, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    net = Net(d=d, seed=seed).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    xtr = torch.from_numpy(Xtr).to(dev)
    ytr = torch.from_numpy(Ytr).to(dev)
    xva = torch.from_numpy(Xva).to(dev)
    yva = torch.from_numpy(Yva).to(dev)
    best = None
    best_va = float("inf")
    best_ep = 0
    wait = 0
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(len(xtr), device=dev)
        for s in range(0, len(xtr), batch):
            idx = perm[s:s + batch]
            loss = F.mse_loss(net(xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            va = float(F.mse_loss(net(xva), yva).item())
        if va < best_va - 1e-9:
            best_va = va
            best_ep = ep
            best = {k: v.detach().clone() for k, v in net.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best is not None:
        net.load_state_dict(best)
    return net, best_ep, best_va


def extract(net, X, dev, bs=1024):
    out = []
    net.eval()
    with torch.no_grad():
        for s in range(0, len(X), bs):
            xb = torch.from_numpy(X[s:s + bs]).to(dev)
            out.append(net.backbone(xb).cpu().numpy())
    return np.concatenate(out, 0)


def ridge_probe(Htr, Ytr, Hva, Yva, Hte, Yte,
                alphas=(0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)):
    Htr = Htr.astype(np.float64); Ytr = Ytr.astype(np.float64)
    Hva = Hva.astype(np.float64); Yva = Yva.astype(np.float64)
    Hte = Hte.astype(np.float64); Yte = Yte.astype(np.float64)
    mh = Htr.mean(0); my = Ytr.mean(0)
    Xc = Htr - mh; Yc = Ytr - my
    G = Xc.T @ Xc; B = Xc.T @ Yc
    best = None
    for a in alphas:
        w = np.linalg.solve(G + a * np.eye(G.shape[0]), B)
        pv = (Hva - mh) @ w + my
        mv = float(((pv - Yva) ** 2).mean())
        if best is None or mv < best[0]:
            best = (mv, a, w)
    _, a, w = best
    pt = (Hte - mh) @ w + my
    se = ((pt - Yte) ** 2).mean(1)
    return float(se.mean()), se, float(a)


def make_windows(tokens, idx0, idx1):
    seg = tokens[idx0:idx1]
    n = len(seg) - L
    if n <= 0:
        return None
    X = np.stack([seg[i:i + L] for i in range(n)], 0).astype(np.float32)
    Y = seg[L:].astype(np.float32)
    return X, Y


def fit_tokenizer_d(feat, n_pre, dmax=8):
    mu = feat[:n_pre].mean(0)
    sd = feat[:n_pre].std(0) + 1e-6
    fz = (feat - mu) / sd
    c = fz[:n_pre].mean(0)
    Xc = fz[:n_pre] - c
    _, sv, vt = np.linalg.svd(Xc, full_matrices=False)
    comp = vt[:min(dmax, vt.shape[0])]
    z = (fz - c) @ comp.T
    zm = z[:n_pre].mean(0)
    zs = z[:n_pre].std(0) + 1e-6
    z = (z - zm) / zs
    var = (sv ** 2)[:len(comp)] / (sv ** 2).sum()
    return z.astype(np.float32), {
        "raw_dim": int(feat.shape[1]), "n_tokens": int(len(z)),
        "pca_dims": int(len(comp)),
        "pca_explained_variance_ratio": [float(v) for v in var],
    }


def split_target(n, probe_frac):
    pre = 0.75 - probe_frac
    a = int(pre * n)
    b = a + int(probe_frac * n)
    c = b + int(0.10 * n)
    return a, b, c, n


def rankdata(a):
    a = np.asarray(a)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    ranks[order] = np.arange(1, len(a) + 1, dtype=np.float64)
    # average ties
    vals = a[order]
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return ranks


def corr(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    return corr(rankdata(a), rankdata(b))


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, idx in enumerate(order[::-1], 1):
        val = p[idx] * n / (n - rank + 1)
        prev = min(prev, val)
        q[idx] = min(1.0, prev)
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default="",
                    help="semicolon list d,src_frac,probe_frac; default = design incl baseline")
    ap.add_argument("--pairs", default="all", help="all or e.g. V->V,M->V,V->M")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--max_points", type=int, default=0, help="debug/limit point records")
    ap.add_argument("--out", default=os.path.join(ROOT, "c3", "results_c4_prediction.json"))
    ap.add_argument("--expanded_out", default=os.path.join(ROOT, "c3", "results_c3_expanded.json"))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--perm", type=int, default=10000)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    dev = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.settings.strip():
        settings = []
        for tok in args.settings.split(";"):
            tok = tok.strip()
            if not tok:
                continue
            d, s, p = [float(x) for x in tok.split(",")]
            settings.append((int(d), s, p))
    else:
        settings = list(DEFAULT_SETTINGS)
    pairs = []
    if args.pairs.strip() == "all":
        pairs = [(S, T) for S in DOMAINS for T in DOMAINS]
    else:
        for tok in args.pairs.split(","):
            a, b = tok.split("->")
            pairs.append((a.strip(), b.strip()))

    print("C4 device", dev, "settings", settings, "pairs", len(pairs), "seeds", seeds, flush=True)
    raw = {
        "V": c3.vision_raw_features(),
        "M": c3.mechanics_raw_features(),
        "A": c3.audio_raw_features(),
    }
    tokens = {}
    tok_info = {}
    for k, feat in raw.items():
        n_pre = int(0.60 * len(feat))
        tokens[k], tok_info[k] = fit_tokenizer_d(feat, n_pre, dmax=8)
        tok_info[k]["n_pre"] = n_pre
        print("token", k, tok_info[k]["n_tokens"], "pca dims", tok_info[k]["pca_dims"], flush=True)

    # scratch nets per (d,seed) shared across targets (same as C3: one init net per seed)
    points = []
    for (d, src_frac, probe_frac) in settings:
        if d > 8:
            print("skip setting d=", d, "(raw feature/PCA dimension limit; see report)", flush=True)
            continue
        # target splits/windows for this probe_frac
        tw = {}
        for T in DOMAINS:
            tok = tokens[T]
            a, b, c, n = split_target(len(tok), probe_frac)
            tokd = tok[:, :d]
            wp_pre = make_windows(tokd, 0, a)
            wp_tr = make_windows(tokd, a, b)
            wp_va = make_windows(tokd, b, c)
            wp_te = make_windows(tokd, c, n)
            if wp_tr is None or wp_te is None:
                tw[T] = None
                print("target infeasible", T, "probe", probe_frac, "a,b,c,d", a, b, c, n, "tokens", len(tok), flush=True)
                continue
            tw[T] = dict(pre=wp_pre, tr=wp_tr, va=wp_va, te=wp_te, a=a, b=b, c=c, n=n)
        for seed in seeds:
            # scratch MSE per target, using Net(d,seed)
            scratch_mse = {}
            for T in DOMAINS:
                if tw[T] is None:
                    continue
                net = Net(d=d, seed=seed).to(dev)
                w = tw[T]
                Htr = extract(net, w["tr"][0], dev); Hva = extract(net, w["va"][0], dev)
                Hte = extract(net, w["te"][0], dev)
                mse, se, alpha = ridge_probe(Htr, w["tr"][1], Hva, w["va"][1], Hte, w["te"][1])
                scratch_mse[T] = mse
            # source backbones for each domain
            for S in DOMAINS:
                tok = tokens[S][:, :d]
                a_full = int(0.60 * len(tok))
                n_src = max(L + 2, int(src_frac * a_full))
                sseg = tok[:n_src]
                # split source windows 90/10
                ws = make_windows(sseg, 0, len(sseg))
                if ws is None:
                    continue
                Xs, Ys = ws
                ntr = int(0.9 * len(Xs))
                net_real, ep, va = train_backbone(
                    Xs[:ntr], Ys[:ntr], Xs[ntr:], Ys[ntr:], d, seed,
                    args.epochs, args.patience, dev)
                # source hidden/raw windows for metrics (all source pretrain windows used)
                sidx = _sub_idx(len(Xs))
                Hs_all = extract(net_real, Xs, dev)
                Hs = Hs_all[sidx]
                rawS = Xs[sidx]
                keep_xs = np.stack([Xs[sidx].mean(axis=(1, 2)), Xs[sidx].std(axis=(1, 2))], 1)
                for T in DOMAINS:
                    if (S, T) not in pairs:
                        continue
                    if tw[T] is None:
                        continue
                    w = tw[T]
                    Htr = extract(net_real, w["tr"][0], dev)
                    Hva = extract(net_real, w["va"][0], dev)
                    Hte = extract(net_real, w["te"][0], dev)
                    mse, se, alpha = ridge_probe(Htr, w["tr"][1], Hva, w["va"][1], Hte, w["te"][1])
                    G = 1.0 - mse / scratch_mse[T] if scratch_mse[T] > 0 else float("nan")
                    # target pretrain hidden/raw for metrics (same source backbone)
                    tpre = w["pre"]
                    Ht_all = extract(net_real, tpre[0], dev)
                    tidx = _sub_idx(len(tpre[0]))
                    # equal n = min for CKA/raw comparisons
                    n_common = min(len(sidx), len(tidx))
                    s_idx_c = sidx[np.linspace(0, len(sidx) - 1, n_common).round().astype(int)] if len(sidx) > n_common else sidx
                    t_idx_c = tidx[np.linspace(0, len(tidx) - 1, n_common).round().astype(int)] if len(tidx) > n_common else tidx
                    Hs_c = Hs_all[s_idx_c]
                    Ht_c = Ht_all[t_idx_c]
                    rawS_c = Xs[s_idx_c]
                    rawT_c = tpre[0][t_idx_c]
                    keep_xs_c = np.stack([rawS_c.mean(axis=(1, 2)), rawS_c.std(axis=(1, 2))], 1)
                    keep_xt_c = np.stack([rawT_c.mean(axis=(1, 2)), rawT_c.std(axis=(1, 2))], 1)
                    mean_s = tokens[S][:, :d].mean(0)
                    mean_t = tokens[T][:, :d].mean(0)
                    mb = metric_block(Hs_c, Ht_c, rawS_c, rawT_c, keep_xs_c, keep_xt_c, mean_s, mean_t)
                    rec = {
                        "pair": f"{S}->{T}", "source": S, "target": T,
                        "d": d, "src_frac": src_frac, "probe_frac": probe_frac, "seed": seed,
                        "epochs": args.epochs, "src_ep": ep,
                        "mse_real": float(mse), "mse_scratch": float(scratch_mse[T]),
                        "G": float(G), "alpha": float(alpha),
                        "n_test_windows": int(len(w["te"][0])),
                        "n_probe_train_windows": int(len(w["tr"][0])),
                        "n_source_windows": int(len(Xs)),
                        "n_target_pretrain_tokens": int(w["a"]),
                        "n_source_pretrain_tokens": int(n_src),
                        "target_data_volume": int(w["n"]),
                        "source_data_volume": int(n_src),
                        "metrics": mb,
                    }
                    points.append(rec)
                    print(f"[{S}->{T}] d={d} src={src_frac} probe={probe_frac} seed={seed} "
                          f"G={G:+.4f} nte={len(w['te'][0])} CKA={mb['CKA_lin']:.3f} MI={mb['MI_KSG']:.2f}", flush=True)
                    if args.max_points and len(points) >= args.max_points:
                        break
                if args.max_points and len(points) >= args.max_points:
                    break
            if args.max_points and len(points) >= args.max_points:
                break
        if args.max_points and len(points) >= args.max_points:
            break

    # ---------------- stats ----------------
    n = len(points)
    if n == 0:
        raise SystemExit("no points produced")
    G = np.array([p["G"] for p in points], dtype=np.float64)
    pair_arr = np.array([p["pair"] for p in points])
    setting_arr = np.array([f"{p['d']}/{p['src_frac']}/{p['probe_frac']}" for p in points])
    cluster_key = np.array([f"{p['pair']}|{p['d']}/{p['src_frac']}/{p['probe_frac']}" for p in points])
    metric_values = {}
    for name in METRICS + [t for t in TRIVIAL if t not in METRICS]:
        if name in TRIVIAL and name not in METRICS:
            vals = []
            for p in points:
                if name == "target_data_volume":
                    vals.append(p["target_data_volume"])
                elif name == "source_data_volume":
                    vals.append(p["source_data_volume"])
                else:
                    vals.append(0.0)
            metric_values[name] = np.array(vals, dtype=np.float64)
        else:
            metric_values[name] = np.array([p["metrics"][name] for p in points], dtype=np.float64)
    stats = {}
    # pair-cluster permutation preserving pair grouping
    perm = max(1, args.perm)
    base_ranksG = rankdata(G)
    for name, vals in metric_values.items():
        rho = spearman(vals, G)
        r = corr(vals, G)
        # cluster bootstrap
        clusters = sorted(set(cluster_key))
        rng = np.random.RandomState(2026)
        boots = []
        for _ in range(max(1, args.boot)):
            chosen = rng.choice(clusters, len(clusters), replace=True)
            idx = np.concatenate([np.where(cluster_key == c)[0] for c in chosen])
            boots.append(spearman(vals[idx], G[idx]))
        ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        # permutation within pair groups (shuffle G within each pair)
        rng2 = np.random.RandomState(777)
        group_idx = {}
        for i, p in enumerate(pair_arr):
            group_idx.setdefault(str(p), []).append(i)
        ge = abs(rho)
        cnt = 0
        rv = rankdata(vals)
        for _ in range(perm):
            gperm = G.copy()
            for idxs in group_idx.values():
                gperm[idxs] = G[rng2.permutation(idxs)]
            rp = corr(rv, rankdata(gperm))
            if abs(rp) >= ge - 1e-12:
                cnt += 1
        pval = (cnt + 1) / (perm + 1)
        stats[name] = {"spearman": float(rho), "pearson": float(r), "boot_ci95": ci,
                       "perm_p": float(pval), "is_trivial_baseline": name in TRIVIAL}
    # BH q
    names = list(stats.keys())
    qvals = bh_fdr([stats[k]["perm_p"] for k in names])
    for k, q in zip(names, qvals):
        stats[k]["bh_q"] = float(q)
    # leave-one-pair-out direction
    leave_out = {}
    pairs_u = sorted(set(pair_arr))
    top_third = np.argsort(np.argsort(G)) >= (1 - 1 / 3) * n
    for name in METRICS + TRIVIAL:
        vals = metric_values[name]
        dir_hit = 0; total = 0; rhos = []
        for hold in pairs_u:
            tr = pair_arr != hold
            te = ~tr
            if tr.sum() < 3 or te.sum() < 3:
                continue
            rho_tr = spearman(vals[tr], G[tr])
            rho_te = spearman(vals[te], G[te])
            if abs(rho_tr) > 1e-12:
                if np.sign(rho_tr) == np.sign(rho_te):
                    dir_hit += 1
                total += 1
            rhos.append(float(rho_te))
        top_idx = np.argsort(vals)[-max(1, int(math.ceil(n / 3))):]
        leave_out[name] = {
            "loo_sign_hit": f"{dir_hit}/{total}" if total else "0/0",
            "loo_rho_min": float(min(rhos)) if rhos else None,
            "loo_rho_max": float(max(rhos)) if rhos else None,
            "top_third_G_positive_rate": float(np.mean(G[top_idx] > 0)),
        }
    # sanity: random Gaussian features + random G across same cluster structure
    rng = np.random.RandomState(42)
    san = {}
    rand_metrics = {k: rng.randn(n) for k in ["CKA_lin", "ER_S", "slope_T", "MI_KSG"]}
    for k, v in rand_metrics.items():
        san[k] = {"spearman_with_G_random_features": float(spearman(v, G))}
    san["same_domain_mean_G"] = float(np.mean([g for g, p in zip(G, pair_arr) if p.split("->")[0] == p.split("->")[1]]))
    san["cross_domain_mean_G"] = float(np.mean([g for g, p in zip(G, pair_arr) if p.split("->")[0] != p.split("->")[1]]))
    san["n_points"] = int(n)
    san["n_pairs"] = len(pairs_u)
    san["n_settings"] = len(set(setting_arr))
    san["n_setting_seed"] = len(set(zip(setting_arr, [p["seed"] for p in points])))
    san["note"] = "d=16 infeasible under frozen C3 raw dims (8/8/10); reported as limitation"
    out = {
        "protocol": "paper/C4_PREREG.md (frozen before C3); expanded C3 settings",
        "operationalization": {
            "d_supported": [4, 8], "d_infeasible": [16],
            "d16_note": "V/A raw feature dim=8, M=10; PCA cannot create independent 16-d token; d=16 omitted, not fabricated",
            "probe_frac_definition": "fraction of total target tokens for probe-train; probe_val=0.10, test=0.15 fixed; pretrain_frac=0.75-probe_frac (probe=.15 reproduces C3 60/15/10/15)",
            "src_frac_definition": "fraction of source canonical 60% pretrain token segment",
            "tokenizers": "frozen canonical per-domain first-60% PCA dmax=8 tokens from C3",
        },
        "settings_planned": settings,
        "pairs": [f"{S}->{T}" for S, T in pairs],
        "seeds": seeds,
        "n_points": n,
        "points": points,
        "stats": stats,
        "leave_one_pair_out": leave_out,
        "trivial_baselines": TRIVIAL,
        "sanity_checks": san,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    exp = {
        "protocol": "expanded C3 settings for C4 (same G formula as C3)",
        "settings_planned": settings,
        "n_points": n,
        "points": [{"pair": p["pair"], "d": p["d"], "src_frac": p["src_frac"],
                    "probe_frac": p["probe_frac"], "seed": p["seed"],
                    "G": p["G"], "mse_real": p["mse_real"],
                    "mse_scratch": p["mse_scratch"], "n_test_windows": p["n_test_windows"]} for p in points],
    }
    with open(args.expanded_out, "w", encoding="utf-8") as f:
        json.dump(exp, f, ensure_ascii=False, indent=1)
    print("wrote", args.out, args.expanded_out, "n_points", n, flush=True)
    # print compact stats
    for k in METRICS + TRIVIAL:
        st = stats[k]
        print(f"{k:20s} rho={st['spearman']:+.3f} r={st['pearson']:+.3f} "
              f"CI={st['boot_ci95'][0]:+.3f}..{st['boot_ci95'][1]:+.3f} p={st['perm_p']:.4g} q={st['bh_q']:.4g} "
              f"loo_hit={leave_out[k]['loo_sign_hit']} top3_pos={leave_out[k]['top_third_G_positive_rate']:.2f}", flush=True)


if __name__ == "__main__":
    main()
