# -*- coding: utf-8 -*-
"""Summarize C2 camera LOO results + closed-form baselines (persistence, ridge_action)."""
from __future__ import annotations
import json
import os
import sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c2_camera as cc

HERE = os.path.join(ROOT, "c2")
RES = os.path.join(HERE, "results_c2_camera.json")
RES_CAUSAL = os.path.join(HERE, "results_c2_camera_early_z100.json")
PAIR_JSON = os.path.join(HERE, "c2_paired_stats.json")
OUT_JSON = os.path.join(HERE, "summary_c2_camera.json")
OUT_MD = os.path.join(HERE, "C2_CAMERA_REPORT.md")

GROUP_ORDER = [
    "cont_float",
    "cont_quant_b8", "cont_quant_b16", "cont_quant_b32",
    "discrete_vq_b8", "discrete_vq_b16", "discrete_vq_b32",
    "discrete_super_b16", "ridge_window",
]
COND_ORIG = {"old_orig", "old_r2_orig", "new_orig", "new_r2_orig", "new_r3_orig", "new_r4_orig", "new_r5_orig"}


def r2m(p, y):
    return float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def baselines():
    cache = cc.build_cache(False)
    rounds = []
    for key, name, cond in cc.ROUNDS10:
        X, Y, mu, sd = cc.round_windows(cache, key, name)
        rounds.append((key, name, cond, X, Y))
    # persistence
    pers = []
    for key, name, cond, X, Y in rounds:
        last = np.repeat(X[:, cc.W - 1:cc.W, 0], cc.H, axis=1)
        pers.append(dict(test_round=key, condition=cond, r2=r2m(last, Y), mse=float(((last - Y) ** 2).mean())))
    # ridge_action LOO (future action only; 75-dim one-hot)
    ra = []
    for fi, (key, name, cond, Xte, Yte) in enumerate(rounds):
        Xtrs, Ytrs, Xvas, Yvas = [], [], [], []
        for fj, (k2, n2, c2, X2, Y2) in enumerate(rounds):
            if fj == fi:
                continue
            fa = X2[:, cc.W:, 1:].reshape(len(X2), -1).astype(np.float64)
            Y2 = Y2.astype(np.float64)
            ntr = int(0.85 * len(X2))
            Xtrs.append(fa[:ntr]); Ytrs.append(Y2[:ntr])
            Xvas.append(fa[ntr:]); Yvas.append(Y2[ntr:])
        Xtr = np.concatenate(Xtrs, 0); Ytr = np.concatenate(Ytrs, 0)
        Xva = np.concatenate(Xvas, 0); Yva = np.concatenate(Yvas, 0)
        alpha, w = cc.fit_ridge(Xtr, Ytr, Xva, Yva)
        pred = cc.ridge_pred(w, Xte[:, cc.W:, 1:].reshape(len(Xte), -1))
        ra.append(dict(test_round=key, condition=cond, r2=r2m(pred, Yte), mse=float(((pred - Yte) ** 2).mean()), alpha=float(alpha)))
    return pers, ra


def windows_early(cache, key, name, K=100):
    b = cache[key + "_b"].astype(np.float32)
    act = cache[key + "_act"].astype(np.int64)
    mask = act >= 0
    v = b[mask][:K]
    mu = float(v.mean())
    sd = float(v.std() or 1.0)
    bn = ((b - mu) / sd).astype(np.float32)
    segs = cc.m.segments(mask)
    X, Y = cc.m.windows(segs, bn, act)
    return X.astype(np.float32), Y.astype(np.float32), mu, sd


def baselines_early(K=100):
    cache = cc.build_cache(False)
    rounds = []
    for key, name, cond in cc.ROUNDS10:
        X, Y, mu, sd = windows_early(cache, key, name, K)
        rounds.append((key, name, cond, X, Y))
    pers = []
    for key, name, cond, X, Y in rounds:
        last = np.repeat(X[:, cc.W - 1:cc.W, 0], cc.H, axis=1)
        pers.append(dict(test_round=key, condition=cond, r2=r2m(last, Y), mse=float(((last - Y) ** 2).mean())))
    ra = []
    for fi, (key, name, cond, Xte, Yte) in enumerate(rounds):
        Xtrs, Ytrs, Xvas, Yvas = [], [], [], []
        for fj, (k2, n2, c2, X2, Y2) in enumerate(rounds):
            if fj == fi:
                continue
            fa = X2[:, cc.W:, 1:].reshape(len(X2), -1).astype(np.float64)
            Y2 = Y2.astype(np.float64)
            ntr = int(0.85 * len(X2))
            Xtrs.append(fa[:ntr]); Ytrs.append(Y2[:ntr])
            Xvas.append(fa[ntr:]); Yvas.append(Y2[ntr:])
        Xtr = np.concatenate(Xtrs, 0); Ytr = np.concatenate(Ytrs, 0)
        Xva = np.concatenate(Xvas, 0); Yva = np.concatenate(Yvas, 0)
        alpha, w = cc.fit_ridge(Xtr, Ytr, Xva, Yva)
        pred = cc.ridge_pred(w, Xte[:, cc.W:, 1:].reshape(len(Xte), -1))
        ra.append(dict(test_round=key, condition=cond, r2=r2m(pred, Yte), mse=float(((pred - Yte) ** 2).mean()), alpha=float(alpha)))
    rw = {}
    for action in ["future", "no_action", "shuffle"]:
        lst = []
        for fi in range(len(rounds)):
            lst.append(cc.run_one("ridge_window", cc.CONFIGS["ridge_window"], action, 0, fi, rounds, 60, 8))
        rw[action] = lst
    return pers, ra, rw


def summarize_runs(runs, key_meta):
    # group -> action -> seed -> {fold: r2}
    by = {}
    for r in runs:
        g = r["group"]; a = r["action"]; s = r["seed"]
        by.setdefault(g, {}).setdefault(a, {}).setdefault(s, {})[r["fold"]] = r
    out = {}
    for g in GROUP_ORDER:
        if g not in by:
            continue
        out[g] = {}
        for a in ["future", "no_action", "shuffle"]:
            if a not in by[g]:
                continue
            seeds = by[g][a]
            per_seed = {}
            seed_means = []
            for s, folds in sorted(seeds.items(), key=lambda kv: -1 if kv[0] is None else kv[0]):
                vals = [folds[f]["r2"] for f in sorted(folds)]
                m = float(np.mean(vals))
                seed_means.append(m)
                def sub(flag):
                    xs = [folds[f]["r2"] for f in sorted(folds) if flag(folds[f])]
                    return float(np.mean(xs)) if xs else None
                per_seed[str(s)] = dict(
                    mean=float(np.mean(vals)), std_fold=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    min=float(np.min(vals)), max=float(np.max(vals)),
                    orig_mean=sub(lambda r: r["test_round"] in COND_ORIG),
                    old_orig=folds.get(0, {}).get("r2"),
                    old_dist=folds.get(2, {}).get("r2"),
                    old_close=folds.get(3, {}).get("r2"),
                    old_far=folds.get(4, {}).get("r2"),
                    new_mean=(float(np.mean([folds[f]["r2"] for f in range(5, 10)])) if all(f in folds for f in range(5, 10)) else None),
                    n_folds=len(vals),
                )
            mean = float(np.mean(seed_means))
            std = float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0
            r0 = next(iter(next(iter(seeds.values())).values()))
            out[g][a] = dict(mean=mean, std_seed=std, seeds=per_seed,
                             params=r0.get("params"),
                             bits=r0.get("bits"),
                             tokens=r0.get("tokens"))
    return out


def fold_stats(runs, group, action="future"):
    """Mean over seeds per fold, then cross-fold mean/sd (fold = LOO test round)."""
    by = {}
    for r in runs:
        if r["group"] == group and r["action"] == action:
            by.setdefault(r["fold"], []).append(r["r2"])
    if not by:
        return None
    vals = [float(np.mean(v)) for v in by.values()]
    return dict(mean=float(np.mean(vals)),
                cross_fold_sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                min=float(min(vals)), max=float(max(vals)), n_folds=len(vals))


def main():
    res = json.load(open(RES, encoding="utf-8"))
    runs = res["runs"]
    summary = summarize_runs(runs, res.get("config", {}))
    causal_res = None
    summary_c = {}
    c_runs = []
    if os.path.exists(RES_CAUSAL):
        causal_res = json.load(open(RES_CAUSAL, encoding="utf-8"))
        c_runs = causal_res["runs"]
        summary_c = summarize_runs(c_runs, causal_res.get("config", {}))
    paired = None
    if os.path.exists(PAIR_JSON):
        paired = json.load(open(PAIR_JSON, encoding="utf-8"))
    pers, ra = baselines()
    pers_e, ra_e, rw_e = baselines_early(100)
    for tag, lst in [("persistence", pers), ("ridge_action", ra)]:
        vals = [x["r2"] for x in lst]
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1))
        print(tag, "mean", mean, "std", std, "per-fold", [round(v, 4) for v in vals], flush=True)
    for action, lst in rw_e.items():
        vals = [x["r2"] for x in lst]
        print("ridge_window_early_z100", action, "mean", float(np.mean(vals)), "std", float(np.std(vals, ddof=1)), flush=True)
    out = {
        "n_runs": len(runs),
        "config": res.get("config", {}),
        "summary": summary,
        "causal": {
            "results_file": RES_CAUSAL if causal_res is not None else None,
            "n_runs": len(c_runs),
            "config": causal_res.get("config", {}) if causal_res is not None else None,
            "summary": summary_c,
            "fold_stats": {g: fold_stats(c_runs, g) for g in GROUP_ORDER} if c_runs else {},
        },
        "paired_stats": paired,
        "baselines": {"persistence": pers, "ridge_action": ra,
                      "persistence_mean": float(np.mean([x["r2"] for x in pers])),
                      "ridge_action_mean": float(np.mean([x["r2"] for x in ra]))},
        "baselines_early_z100": {"K": 100, "persistence": pers_e, "ridge_action": ra_e,
                                 "ridge_window": rw_e,
                                 "gap_note": "early_z100 is causal (first 100 P frames); NN rows in 'causal' use the same causal normalization; 'summary' is oracle round_z"},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    lines = []
    lines.append("# C2 相机闭环：等 token 预算 / LOO / 动作消融\n")
    lines.append(f"- oracle runs: {len(runs)}（round_z，transductive/oracle，作上界）；causal runs: {len(c_runs)}（early_z100：240 个 NN runs（8 组 × 3 seeds × 10 折）+ 10 个确定性 ridge_window folds；每轮最早 100 个 P 帧估 mu/sd，可在线部署）；W=30 H=15；test = leave-one-round-out over 10 rounds；old_dist = 跨机位 dist 轮。")
    lines.append("- 数值为 test R²（所有窗口）；每组给出 3 个 seed 的 seed-mean 的均值±标准差；ridge 为确定性闭式解。")
    lines.append("- 主张口径：连续 token 只是「可替代离散 token 做闭环预测（压缩比/样本效率优势）」的候选，闭式 ridge_window 仍更高；不写「优于离散」。")
    lines.append("- 不确定性口径：cross-fold sd 是每折先对 3 seeds 取均值后跨 10 折的标准差；std(seed) 是 seed 间标准差（量级很小），不能当作跨折/窗口不确定度。")
    lines.append("- 基线 persistence (重复最后观测帧) 10 轮 mean = %.4f (std %.4f); ridge_action (未来动作 one-hot 75 维) 10 轮 LOO mean = %.4f (std %.4f)。\n" % (
        out["baselines"]["persistence_mean"], float(np.std([x["r2"] for x in pers], ddof=1)),
        out["baselines"]["ridge_action_mean"], float(np.std([x["r2"] for x in ra], ddof=1))))

    def f(x):
        return "—" if x is None else f"{x:.4f}"

    def emit_table(summary_dict, runs_subset, title):
        lines.append(title + "\n")
        lines.append("| group | bits/token | tokens | params | mean R² | cross-fold sd | std(seed) | old_dist | orig fold mean | old_close | old_far | new5 mean |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for g in GROUP_ORDER:
            if g not in summary_dict or "future" not in summary_dict[g]:
                continue
            e = summary_dict[g]["future"]
            seeds = e["seeds"]
            keys = list(seeds.keys())
            def avg_field(field):
                vals = [seeds[k][field] for k in keys if seeds[k][field] is not None]
                return float(np.mean(vals)) if vals else None
            fs = fold_stats(runs_subset, g)
            lines.append(f"| {g} | {e['bits']} | {e['tokens']} | {e['params']} | {e['mean']:.4f} | {f(fs['cross_fold_sd'] if fs else None)} | {e['std_seed']:.4f} | {f(avg_field('old_dist'))} | {f(avg_field('orig_mean'))} | {f(avg_field('old_close'))} | {f(avg_field('old_far'))} | {f(avg_field('new_mean'))} |")

    if causal_res is not None:
        emit_table(summary_c, c_runs, "## 主表：因果校准（early_z100；NN 与闭式基线同口径）")
        lines.append("")
        lines.append("注：NN 主表 = 8 组 × 3 seeds × 10 折 LOO（240 runs），ridge_window 为确定性闭式基线 10 折（共 250 runs）；`discrete_super_b16` 是 K=65536 码本、601,879 参数（同 16 bit、更高参数量，**不是等容量基线**）；ridge_window 是非 token 闭式基线。")
    else:
        lines.append("## 主表：因果校准（early_z100）\n")
        lines.append("**需补实验**：`results_c2_camera_early_z100.json` 尚未生成。")

    if paired is not None:
        lines.append("\n## 配对折统计与 B=8/32 等比特对照（paired fold stats）\n")
        lines.append("每条先按折（LOO test round）对 3 个 seed 取均值，再跨 10 折配对；`fold_sd` 是配对折差的标准差，n_pos/n 是 10 折中 (A - B) 为正的折数；p_t 为配对 t 检验双侧 p（仅描述 10 折，不作总体推断）。")
        lines.append("")
        lines.append("| A - B | mean diff | fold sd | n_pos / n | p_t | 说明 |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for r in paired.get("paired", []):
            a, b = r.get("a"), r.get("b")
            n = len(r.get("diffs", []))
            lines.append(f"| {a} - {b} | {r['mean_diff']:+.4f} | {r['fold_sd']:.4f} | {r['n_pos']} / {n} | {f(r.get('p_t'))} | 配对折均值（seed 先平均） |")
        lines.append("")
        lines.append("等比特对照：B=8 看 `cont_quant_b8 - discrete_vq_b8`，B=16 看 `cont_quant_b16 - discrete_vq_b16`，B=32 看 `cont_quant_b32 - discrete_vq_b32`；`discrete_super_b16` 为同 16 bit、更高参数基线（K=65536）。")

    emit_table(summary, runs, "## oracle 上界（round_z，transductive；仅作上界）")
    lines.append("\n## 因果校准基线（early_z100；每轮只用最早 100 个 P 帧估计 mu/sd，可在线部署）\n")
    lines.append("| group | action | mean R² | std(fold) | old_dist | orig fold mean | old_close | old_far | new5 mean |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    def add_early_row(name, action, lst):
        vals = [x["r2"] for x in lst]
        def cond_of(x):
            return x.get("condition") or x.get("test_condition")
        def fm(fn):
            xs = [x["r2"] for x in lst if fn(x)]
            return float(np.mean(xs)) if xs else None
        def g(x):
            return "—" if x is None else f"{x:.4f}"
        old_dist = fm(lambda x: x["test_round"] == "old_dist")
        orig = fm(lambda x: cond_of(x) == "orig")
        close = fm(lambda x: x["test_round"] == "old_close")
        far = fm(lambda x: x["test_round"] == "old_far")
        new5 = fm(lambda x: x["test_round"].startswith("new"))
        lines.append(f"| {name} | {action} | {float(np.mean(vals)):.4f} | {float(np.std(vals, ddof=1)):.4f} | {g(old_dist)} | {g(orig)} | {g(close)} | {g(far)} | {g(new5)} |")
    add_early_row("persistence", "future", pers_e)
    add_early_row("ridge_action", "future", ra_e)
    for action in ["future", "no_action", "shuffle"]:
        add_early_row("ridge_window", action, rw_e[action])
    lines.append("\n## 动作消融（12 组：5 模型组 × 3 动作）\n")
    lines.append("（本节为 oracle round_z 口径；early_z100 的 NN 只跑了 future 主表，no_action/shuffle 因果版 **需补实验**。）")
    lines.append("| group | future mean | no_action mean | shuffle mean | no_action seed std | shuffle seed std |")
    lines.append("|---|---|---|---|---|---|")
    for g in GROUP_ORDER:
        if g not in summary:
            continue
        def get(a):
            return summary[g].get(a, {}).get("mean")
        def gets(a):
            return summary[g].get(a, {}).get("std_seed")
        lines.append(f"| {g} | {f(get('future'))} | {f(get('no_action'))} | {f(get('shuffle'))} | {f(gets('no_action'))} | {f(gets('shuffle'))} |")
    detail_runs = c_runs if c_runs else runs
    detail_label = "因果 early_z100" if c_runs else "oracle round_z"
    lines.append(f"\n## 每折明细（future，seed-mean；{detail_label}）\n")
    lines.append("| group | " + " | ".join(k for k, _, _ in cc.ROUNDS10) + " |")
    lines.append("|---" * 11 + "|")
    by = {}
    for r in detail_runs:
        if r["action"] != "future":
            continue
        by.setdefault((r["group"], r["fold"]), []).append(r["r2"])
    for g in GROUP_ORDER:
        row = []
        for fi, (k, _, _) in enumerate(cc.ROUNDS10):
            vals = by.get((g, fi), [])
            row.append(f"{np.mean(vals):.4f}" if vals else "—")
        lines.append(f"| {g} | " + " | ".join(row) + " |")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", OUT_JSON, OUT_MD, flush=True)


if __name__ == "__main__":
    main()
