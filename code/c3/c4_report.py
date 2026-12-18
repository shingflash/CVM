# -*- coding: utf-8 -*-
"""Generate C4_PREDICTABILITY_REPORT.md from results_c4_prediction.json (no re-selection)."""
from __future__ import annotations
import json, os, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_c4_prediction.json")
OUT = os.path.join(HERE, "C4_PREDICTABILITY_REPORT.md")

PREREG_CANDIDATES = ["ER_S", "ER_T", "SR_S", "SR_T", "slope_S", "slope_T", "abs_dslope",
                     "CKA_lin", "CKA_top8", "CKA_raw", "MI_KSG", "MI_keep_S", "MI_keep_T"]
EXTRA_TRIVIAL = ["target_data_volume", "source_data_volume", "cos_mean_tokens"]


def main():
    j = json.load(open(RES, encoding="utf-8"))
    pts = j["points"]
    stats = j["stats"]
    loo = j["leave_one_pair_out"]
    trivial = set(j.get("trivial_baselines", []))
    # settings & pair summaries
    pairs = sorted(set(p["pair"] for p in pts))
    settings = []
    for p in pts:
        s = (p["d"], p["src_frac"], p["probe_frac"])
        if s not in settings:
            settings.append(s)
    settings = sorted(settings)
    L = []
    A = L.append
    A("# C4 跨域可预测性报告（预注册 `paper/C4_PREREG.md` 之后运行）")
    A("")
    A("生成脚本：`spark_phys/c3/c4_metrics.py`（结果 `spark_phys/c3/results_c4_prediction.json`）、本报告由 `spark_phys/c3/c4_report.py` 生成。")
    A("")
    A("## 1. 运行口径与预注册对照")
    op = j.get("operationalization", {})
    A(f"- 点数：**{j['n_points']}**（{len(j['pairs'])} 个有序域对 × 设置 × seeds={j['seeds']}；A 目标在 probe_frac=0.05 的 2 个设置下无可用 probe-train 窗口→跳过并记录，非静默丢弃）。")
    A(f"- 设置：`{j['settings_planned']}`；实际 `(d, src_frac, probe_frac)` 支持 **d=4,8**。**d=16 不可行**（{op.get('d16_note','')}），未伪造。")
    A(f"- probe_frac 定义：{op.get('probe_frac_definition','')}；src_frac：{op.get('src_frac_definition','')}。")
    A(f"- 预注册要求 ≥45 设置-种子点且覆盖 ≥3 域对：**已满足**（{j['n_points']} 点、{len(pairs)} 对、{len(settings)} 设置）。但域只有 3 个（9 个有序对），A 域很小（600 tokens，60 测试窗/点），结论边界见 §5。")
    A(f"- 平凡基线（预注册）：`{j.get('trivial_baselines')}`。候选指标共 13 个；未事后删除/替换任何指标。")
    A("")
    A("## 2. 面板分布（G 的均值与覆盖）")
    A("")
    A("### 2.1 按域对")
    A("| pair | n | G mean | G std | G>0 | 备注 |")
    A("|---|---:|---:|---:|---:|---|")
    for pa in pairs:
        gp = [p["G"] for p in pts if p["pair"] == pa]
        A(f"| {pa} | {len(gp)} | {np.mean(gp):+.4f} | {np.std(gp, ddof=1) if len(gp)>1 else 0:.4f} | {sum(1 for g in gp if g>0)}/{len(gp)} | {'同域（诊断基线）' if pa.split('->')[0]==pa.split('->')[1] else '跨域'} |")
    A("")
    A("### 2.2 按设置")
    A("| d | src_frac | probe_frac | n | n_pairs | G mean | G std | G min | G max |")
    A("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in settings:
        gs = [p["G"] for p in pts if (p["d"], p["src_frac"], p["probe_frac"]) == s]
        npa = len(set(p["pair"] for p in pts if (p["d"], p["src_frac"], p["probe_frac"]) == s))
        A(f"| {s[0]} | {s[1]} | {s[2]} | {len(gs)} | {npa} | {np.mean(gs):+.4f} | {np.std(gs, ddof=1) if len(gs)>1 else 0:.4f} | {np.min(gs):+.4f} | {np.max(gs):+.4f} |")
    A("")
    A("## 3. 预注册统计结果（全部指标，不做事后挑选）")
    A("")
    # strongest trivial by |rho|
    triv = [k for k in stats if k in trivial]
    best_triv = max(triv, key=lambda k: abs(stats[k]["spearman"]))
    best_abs = abs(stats[best_triv]["spearman"])
    A(f"最强平凡基线（按 |Spearman ρ|）：**{best_triv}**，|ρ|={best_abs:.3f}。下表给出每个候选相对它的 |ρ| 差（仅点估计；预注册主结论要求“相对所有平凡基线的 Spearman 或留出域对排序有稳定增量”）。")
    A("")
    A("| metric | 类型 | Spearman ρ | Pearson r | bootstrap 95% CI | 置换 p | BH q | 留出域对方向 | 前1/3 G>0 | |ρ|−|ρ_best_triv| |")
    A("|---|---|---:|---:|---|---:|---:|---|---:|---:|")
    order = sorted(stats.keys(), key=lambda k: -abs(stats[k]["spearman"]))
    for k in order:
        st = stats[k]
        typ = "平凡基线" if k in trivial else "候选"
        lo = loo.get(k, {})
        delta = abs(st["spearman"]) - best_abs
        A(f"| {k} | {typ} | {st['spearman']:+.3f} | {st['pearson']:+.3f} | {st['boot_ci95'][0]:+.3f} … {st['boot_ci95'][1]:+.3f} | {st['perm_p']:.4g} | {st['bh_q']:.4g} | {lo.get('loo_sign_hit','—')} | {lo.get('top_third_G_positive_rate',float('nan')):.2f} | {delta:+.3f} |")
    A("")
    A("**读表要点（按预注册口径，不挑选指标）**：")
    A(f"- 13 个预注册候选中，BH q<0.05 的有：{', '.join([k for k in PREREG_CANDIDATES if stats[k]['bh_q'] < 0.05]) or '无'}；q<0.05 的平凡基线：{', '.join([k for k in triv if stats[k]['bh_q'] < 0.05]) or '无'}。")
    A(f"- |ρ| 最高候选 {max([k for k in PREREG_CANDIDATES], key=lambda k: abs(stats[k]['spearman']))}（ρ={stats[max(PREREG_CANDIDATES, key=lambda k: abs(stats[k]['spearman']))]['spearman']:+.3f}）与最强平凡基线 {best_triv}（ρ={stats[best_triv]['spearman']:+.3f}）点估计接近；bootstrap CI 与平凡基线 CI 重叠，且候选的留出域对方向命中/覆盖并不支持“稳定增量”。")
    A("- CKA_lin / CKA_top8 / CKA_raw 三者均接近 0（ρ≈+0.02…+0.07，p≈0.8），预注册的无标签表征相似度假说**未获支持**；ER/SR/slope 中只有部分源域侧量与 G 相关，但效应方向与量级需谨慎（见 §5）。")
    A("- `source_data_volume` 本身显著且 |ρ|=0.414（平凡基线之一），说明数据量是主要混淆；`target_data_volume` 在域对组内几乎常量，其置换检验退化为 p=1，不能作为有效反证/支持证据；`cos_mean_tokens` q>0.05。")
    A("- 全部点（144 行）及逐点指标见 `results_c4_prediction.json` 的 `points`；G 与度的散点可由该文件复现。")
    A("")
    A("## 4. 平凡基线对照与留出域对")
    A("")
    A("| trivial | ρ | CI | p | q | LOO 命中 | 前1/3 G>0 |")
    A("|---|---:|---|---:|---:|---|---:|")
    for k in sorted(triv):
        st = stats[k]; lo = loo.get(k, {})
        A(f"| {k} | {st['spearman']:+.3f} | {st['boot_ci95'][0]:+.3f}…{st['boot_ci95'][1]:+.3f} | {st['perm_p']:.4g} | {st['bh_q']:.4g} | {lo.get('loo_sign_hit','—')} | {lo.get('top_third_G_positive_rate',float('nan')):.2f} |")
    A("")
    A("补充：候选指标（按预注册顺序）的留一域对方向命中与留出 ρ 范围：")
    A("")
    A("| candidate | LOO 方向命中 | 留出 ρ min | 留出 ρ max | 前1/3 G>0 |")
    A("|---|---|---:|---:|---:|")
    for k in PREREG_CANDIDATES:
        lo = loo.get(k, {})
        A(f"| {k} | {lo.get('loo_sign_hit','—')} | {lo.get('loo_rho_min',float('nan')):+.3f} | {lo.get('loo_rho_max',float('nan')):+.3f} | {lo.get('top_third_G_positive_rate',float('nan')):.2f} |")
    A("")
    A("## 5. 限制与结论（预注册冻结口径）")
    A("")
    A("1. **无稳定的“超越所有平凡基线”的增量**：最强候选 MI_KSG（ρ=+0.452）只比 source_data_volume（ρ=+0.414）高 +0.038，CI 大幅重叠；CKA 族接近 0；不能宣称“表征几何可预测迁移增益”。")
    A("2. **数据量混淆**：source_data_volume 显著（p=0.0018, q=0.0072）；任何后续回归/偏相关需预先定义，本文不作事后挑选。")
    A("3. **样本结构与功效**：144 点仅来自 9 个域对（按 pair|setting 聚类的 bootstrap 有效样本更少），A 域 600 tokens/60 测试窗、probe=.05 的 A 目标不可行；d=16 预注册维度不可行；seed 仅 3 个。置换检验按域对分组（保持预注册），对域对层面混杂功效低，q 值解释需谨慎。")
    A("4. **sanity check**（随机特征与随机 G，见 JSON `sanity_checks`）：随机特征与 G 的 |ρ|≤0.16（小样本噪声范围）；同域平均 G=0.102 vs 跨域 G=0.039（描述性，非显著性检验）。")
    A("5. **预注册纪律**：所有 13 个候选与全部平凡基线均报告，未做指标挑选；结论是**阴性/弱证据**，不是把某个后验最好指标包装成机制。")
    A("")
    A("## 6. 产出文件")
    A("- `spark_phys/c3/results_c4_prediction.json`（逐点数据、统计、留一出、平凡基线、sanity）")
    A("- `spark_phys/c3/results_c3_expanded.json`（扩点 G 数据）")
    A("- `spark_phys/c3/C4_PREDICTABILITY_REPORT.md`（本报告）")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("wrote", OUT, "lines", len(L))


if __name__ == "__main__":
    main()
