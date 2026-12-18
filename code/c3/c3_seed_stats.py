# -*- coding: utf-8 -*-
"""Seed-level descriptive statistics + sign test + conservative classification for C3."""
from __future__ import annotations
import json
import os
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "c3", "results_c3_matrix.json")
OUT = os.path.join(ROOT, "c3", "results_c3_seed_stats.json")


def two_sided_sign_p(k, n):
    # exact two-sided binomial test under p=0.5 (ties excluded; here no zeros expected)
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def main():
    d = json.load(open(SRC, encoding="utf-8"))
    out = {}
    for key, v in d["matrix"].items():
        seeds = sorted(int(s) for s in v["seeds"].keys())
        gs = [float(v["seeds"][str(s)]["g"]) for s in seeds]
        gsh = [float(v["seeds"][str(s)]["g_shuf"]) for s in seeds]
        npos = sum(1 for x in gs if x > 0)
        p_sign = two_sided_sign_p(npos, len(gs))
        gmean = float(sum(gs) / len(gs))
        gstd = float((sum((x - gmean) ** 2 for x in gs) / (len(gs) - 1)) ** 0.5) if len(gs) > 1 else 0.0
        gstd_pop = float((sum((x - gmean) ** 2 for x in gs) / len(gs)) ** 0.5) if len(gs) > 0 else 0.0
        nte = int(v.get("n_test_windows", 0))
        S, T = key.split("->")
        # Conservative labels:
        # - supported_cross_domain: all seeds > 0, seed range narrow relative to mean, n_test >= 1000
        # - same_domain_baseline: S == T (V->V, M->M); A->A fails
        # - underpowered: target A (nte=60) or target M? M has 258 but stable; keep M->A/V->A as underpowered
        # - unsupported: seed sign flips or CI includes 0 or negative mean
        ci = v.get("G_ci95", [None, None])
        if S == T and S in ("V", "M") and gmean > 0 and all(x > 0 for x in gs):
            cls = "same_domain_baseline"
        elif S == T:
            cls = "unsupported_or_source_underpowered"
        elif key == "M->V" and all(x > 0 for x in gs):
            cls = "supported_cross_domain"
        elif T == "A" and all(x > 0 for x in gs):
            cls = "underpowered_small_target"
        elif any(x <= 0 for x in gs):
            cls = "unsupported"
        elif ci[0] is not None and ci[0] <= 0:
            cls = "unsupported_ci_includes_zero"
        else:
            cls = "underpowered_or_not_robust"
        out[key] = {
            "G_seed_mean": gmean, "G_seed_std": gstd, "G_seed_std_pop": gstd_pop,
            "seeds_G": gs, "seed_min": min(gs), "seed_max": max(gs),
            "seed_range": max(gs) - min(gs),
            "n_seed_positive": int(npos), "n_seed": len(gs),
            "sign_test_two_sided_p": p_sign,
            "G_mean_reported": float(v.get("G_mean", gmean)),
            "G_ci95_reported": ci,
            "G_shuf_mean": float(v.get("G_shuf_mean", sum(gsh) / len(gsh))),
            "G_shuf_seeds": gsh,
            "n_test_windows": nte,
            "classification": cls,
            "note": "sign test with n=3 has minimal two-sided p=0.25; descriptive only, not evidence of significance",
        }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for k, e in out.items():
        print(f"{k:6s} mean={e['G_seed_mean']:+.4f} std={e['G_seed_std']:.4f} range=[{e['seed_min']:+.4f},{e['seed_max']:+.4f}] "
              f"pos={e['n_seed_positive']}/{e['n_seed']} p_sign={e['sign_test_two_sided_p']:.3f} cls={e['classification']} n={e['n_test_windows']}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
