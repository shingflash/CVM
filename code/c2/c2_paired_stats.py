# -*- coding: utf-8 -*-
"""Paired per-fold stats + honest uncertainty for C2 camera results."""
from __future__ import annotations
import json, os, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_c2_camera_early_z100.json")
OUT = os.path.join(HERE, "c2_paired_stats.json")
GROUPS = [
    "cont_float",
    "cont_quant_b8", "cont_quant_b16", "cont_quant_b32",
    "discrete_vq_b8", "discrete_vq_b16", "discrete_vq_b32",
    "discrete_super_b16", "ridge_window",
]
PAIRS = [
    ("cont_quant_b8", "discrete_vq_b8"),
    ("cont_quant_b16", "discrete_vq_b16"),
    ("cont_quant_b32", "discrete_vq_b32"),
    ("cont_quant_b16", "discrete_super_b16"),
    ("cont_float", "ridge_window"),
    ("cont_quant_b16", "ridge_window"),
    ("cont_float", "cont_quant_b16"),
    ("discrete_super_b16", "discrete_vq_b16"),
]


def fold_means(runs, action="future"):
    """(group,fold) -> mean over seeds, and per-seed means."""
    by = {}
    for r in runs:
        if r["action"] != action:
            continue
        by.setdefault(r["group"], {}).setdefault(r["fold"], []).append(r["r2"])
    out = {}
    for g in GROUPS:
        if g not in by:
            continue
        fm = []
        for f in sorted(by[g]):
            v = by[g][f]
            fm.append(dict(fold=f, mean=float(np.mean(v)), std_seed=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, v=[float(x) for x in v]))
        out[g] = fm
    return out


def sign_test(pos, neg):
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    p = 2.0 * stats.binom.cdf(k, n, 0.5)
    return float(min(1.0, p))


def main():
    runs = json.load(open(RES, encoding="utf-8"))["runs"]
    fm = fold_means(runs, "future")
    group_stats = {}
    for g, rows in fm.items():
        vals = [r["mean"] for r in rows]
        seed_means = []
        # per seed fold-mean (balanced folds)
        by_seed = {}
        for r in rows:
            for s, v in enumerate(r["v"]):
                by_seed.setdefault(s, []).append(v)
        seed_means = [float(np.mean(v)) for v in by_seed.values()]
        group_stats[g] = dict(
            n_folds=len(rows),
            fold_means=[float(x) for x in vals],
            mean=float(np.mean(vals)),
            cross_fold_sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            seed_means=seed_means,
            std_seed_foldmeans=float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0,
            min=float(np.min(vals)), max=float(np.max(vals)),
        )
        print(f"{g:20s} mean={group_stats[g]['mean']:.4f} cross_fold_sd={group_stats[g]['cross_fold_sd']:.4f} seed_foldmean_sd={group_stats[g]['std_seed_foldmeans']:.4f} folds={len(vals)}")

    paired = []
    for a, b in PAIRS:
        if a not in fm or b not in fm:
            continue
        ma = {r["fold"]: r["mean"] for r in fm[a]}
        mb = {r["fold"]: r["mean"] for r in fm[b]}
        folds = sorted(set(ma) & set(mb))
        diffs = [ma[f] - mb[f] for f in folds]
        n = len(diffs)
        mean = float(np.mean(diffs))
        sd = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
        se = sd / np.sqrt(n) if n else float("nan")
        if n > 1 and se > 0:
            tstat = mean / se
            p_t = float(2 * stats.t.sf(abs(tstat), n - 1))
        else:
            tstat = None; p_t = None
        pos = sum(1 for x in diffs if x > 0); neg = sum(1 for x in diffs if x < 0); zero = n - pos - neg
        rec = dict(a=a, b=b, diffs=[float(x) for x in diffs], mean_diff=mean, fold_sd=sd,
                   t=tstat, p_t=p_t, n_pos=pos, n_neg=neg, n_zero=zero,
                   p_sign=sign_test(pos, neg), folds=folds)
        paired.append(rec)
        print(f"{a} - {b}: mean={mean:+.4f} fold_sd={sd:.4f} n_pos={pos}/{n} p_t={p_t} p_sign={rec['p_sign']:.4f}")
    out = dict(results_file=RES, n_runs=len(runs), groups=group_stats, paired=paired,
               notes=[
                   "mean/std/sign stats use per-fold means over seeds (balanced seeds=3, folds up to 10); fold is the LOO test-round axis.",
                   "std(seed) (within-fold, 3 seeds) is much smaller than cross-fold sd and must not be presented as window/bootstrap uncertainty.",
                   "n=3 sign test minimum two-sided p=0.25; only descriptive.",
               ])
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
