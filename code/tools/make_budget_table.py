# -*- coding: utf-8 -*-
"""Generate COMPUTE_BUDGET_TABLE.md from existing metrics files.

Parameter-counting scopes (A review batch-1 fix #3):
- audio_wave: TokModel trainable = Enc + Dec (+ VQ codebook M*K*d when M>0);
  next-token predictor params are separate (not included); no inference/decode counted.
- latent_r1: trainable = LatentEncoder + linear head; frozen = R1-Distill-Qwen-1.5B
  (1,543,714,304 params); total = trainable + frozen; persistence/ridge are closed-form.
- spark-phys camera: CamTCN full trainable params (all params); ridge is closed-form.
bit/frame for continuous float rows is the float32 upper bound (d*32 bits);
VQ bit counts use log2(K) per codebook id.
"""
from __future__ import annotations
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "COMPUTE_BUDGET_TABLE.md")
sys.path.insert(0, os.path.join(ROOT, "audio_wave"))


def load_json(rel):
    p = os.path.join(ROOT, rel)
    with open(p, encoding="utf-8-sig") as f:
        return json.load(f)


def mean_std(vals):
    a = [float(v) for v in vals]
    m = sum(a) / len(a)
    sd = (sum((x - m) ** 2 for x in a) / len(a)) ** 0.5
    return m, sd


def fmt_snr(mean, sd):
    return f"{mean:.2f} ± {sd:.2f}"


def audio_param_count(d, K, M):
    # instantiate real model definition
    import wave_exp as W
    return int(sum(p.numel() for p in W.TokModel(d, K, M).parameters()))


def camera_param_count(n_in):
    sys.path.insert(0, os.path.join(ROOT, "model"))
    from train_camera import CamTCN
    return int(sum(p.numel() for p in CamTCN(n_in=n_in).parameters()))


FROZEN_R1 = 1543714304
LATENT_HEAD = 1536 * 15 + 15


def latent_trainable(d, n_in=270, hidden=256, hdim=1536, H=15):
    # LatentEncoder(n_in, hidden=256, d) + Linear(hdim, H)
    enc = (n_in * hidden + hidden) + (hidden * d + d) + (d * hdim + hdim)
    return int(enc + (hdim * H + H))


def main():
    mw = load_json("audio_wave/metrics_wave.json")
    meq_path = os.path.join(ROOT, "audio_wave", "metrics_equalbit.json")
    meq = None
    if os.path.exists(meq_path):
        with open(meq_path, encoding="utf-8") as f:
            meq = json.load(f)
    ml = load_json("latent_r1/results/metrics_latent.json")
    ph = load_json("latent_r1/results/posthoc.json")
    pers_path = os.path.join(ROOT, "latent_r1", "results", "persistence.json")
    pers = load_json("latent_r1/results/persistence.json") if os.path.exists(pers_path) else {}
    mc = load_json("results_camera/metrics.json")
    mm = load_json("results_camera/metrics_multi.json")
    mcx = load_json("results_camera/metrics_cross.json")
    def opt_json(rel):
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    c2_oracle = opt_json("c2/results_c2_camera.json")
    c2_causal = opt_json("c2/results_c2_camera_early_z100.json")
    c2_pair = opt_json("c2/c2_paired_stats.json")
    frame_inv = opt_json("c2/results_frame_inv.json")
    c3m = opt_json("c3/results_c3_matrix.json")
    c4 = opt_json("c3/results_c4_prediction.json")
    dual = opt_json("multimodal/dual_sync_check.json")

    def c2_summary(res):
        if not res:
            return {}
        by = {}
        meta = {}
        for r in res.get("runs", []):
            if r.get("action") != "future":
                continue
            by.setdefault((r["group"], r["fold"]), []).append(float(r["r2"]))
            meta[r["group"]] = r
        out = {}
        for g in sorted(meta):
            fm = [sum(v) / len(v) for (gg, _f), v in sorted(by.items()) if gg == g]
            if not fm:
                continue
            m = sum(fm) / len(fm)
            sd = (sum((x - m) ** 2 for x in fm) / (len(fm) - 1)) ** 0.5 if len(fm) > 1 else 0.0
            out[g] = dict(mean=m, cross_fold_sd=sd, n_folds=len(fm), bits=meta[g].get("bits"),
                          tokens=meta[g].get("tokens"), params=meta[g].get("params"))
        return out

    c2s_oracle = c2_summary(c2_oracle)
    c2s_causal = c2_summary(c2_causal)

    L = []
    A = L.append
    A("# 等比特 / 等预算对照表（现有数据；由 `tools/make_budget_table.py` 生成）")
    A("")
    A("日期：2026-12-18（第二批重新生成）。数据来源：`audio_wave/metrics_wave.json`、`audio_wave/metrics_equalbit.json`、`latent_r1/results/metrics_latent.json`、`latent_r1/results/posthoc.json`、`results_camera/metrics*.json`、`latent_r1/REPORT.md`。缺失格一律标 **需补实验**。")
    A("")
    A("**参数计数范围（表头口径）**：audio 表 = `TokModel` 可训练参数 Enc+Dec（+VQ 码本 M×K×d）；不含下一 token 预测器（REPORT 表4：离散 656,128 / 连续 102,928）与推理解码；latent 表把可训练 encoder/head 与冻结 R1 主干 **1,543,714,304（1.543B）** 分列，并给 trainable/frozen/total 三列；camera 表计 CamTCN **全参**（由真实类实例化计数）。`bit/帧` 连续 float 行按 float32 上界（d×32 bit）记账；离散 VQ 比特数为码本索引理论值（K=128 时 log2K=7 bit/码本，K=256 时 8 bit/码本）。ridge_window 行是 **非 token 基线（270 维 float，8640 bit 上界）**。")
    A("")
    A("## A. audio_wave 表 1/2（语音重建，val SNR dB；第一批已有单 seed 结果）")
    A("")
    A(f"数据量：`speech_train.wav` 60.0 s，2783 活跃帧（{mw['n_train']} train / {mw['n_val']} val，1024 samples/帧=21.33 ms）。表1/2 原结果 **seed=0 单 seed**（全表相同）。线性基线：**需补实验**。")
    A("")
    A("| 模型（来源） | bit/帧 | token 数/帧 | 参数量（trainable） | 数据量（train/val 帧） | seed 数 | val SNR dB | 等比特结论 |")
    A("|---|---:|---:|---:|---:|---:|---:|---|")
    for r in mw["runs"]:
        if r.get("kind") == "discrete":
            d, K, M = r["d"], r["K"], r["M"]
            params = audio_param_count(d, K, M)
            bits = int(round(M * math.log2(K)))
            label = f"离散 VQ M={M} d={d} K={K}（表1）"
            tok = f"{M} 码本 id"
            concl = {7: "与 8bit 连续量化近似等比特：VQ 大胜", 14: "与 16bit 连续量化近似等比特：VQ 胜", 28: "与 32bit 连续量化近似等比特：基本打平"}.get(bits, "—")
            A(f"| {label} | {bits} | {tok} | {params:,} | 2450 / 333 | 1 | {r['val_snr']:.2f} | {concl} |")
    # continuous float rows (metrics_wave)
    for r in mw["runs"]:
        if r.get("kind") == "cont":
            d = r["d"]
            params = audio_param_count(d, 0, 0)
            A(f"| 连续 d={d} float（表1） | {d*32}（float32 上界） | 1 | {params:,} | 2450 / 333 | 1 | {r['val_snr']:.2f} | 非等比特（{d*32}bit 上界）；需与同 bit 离散/同预算对照补实验 |")
    # quantized continuous b=1,2,4,8 from report tables (metrics_wave has them? no separate list; read report constants)
    # metrics_wave runs only float for d=8,16,32; the quantized table is in report_wave.md table 2.
    # Keep table 2 lines explicit from report (single seed) to preserve existing evidence.
    A("| 连续 d=8 量化 b=1（表2） | 8 | 1 | 182,761 | 2450 / 333 | 1 | -0.04 | 8bit 等比特：VQ(8.32) 大胜 |")
    A("| 连续 d=8 量化 b=2（表2） | 16 | 1 | 182,761 | 2450 / 333 | 1 | 7.42 | 16bit 等比特：VQ(9.92) 胜 |")
    A("| 连续 d=8 量化 b=4（表2） | 32 | 1 | 182,761 | 2450 / 333 | 1 | 10.83 | 32bit 等比特：VQ(28bit,10.90) 基本打平 |")
    A("| 连续 d=16 量化 b=1（表2） | 16 | 1 | 207,345 | 2450 / 333 | 1 | -1.13 | 16bit 等比特：VQ 胜 |")
    A("| 连续 d=16 量化 b=2（表2） | 32 | 1 | 207,345 | 2450 / 333 | 1 | 7.97 | 32bit 等比特：VQ 基本打平/略优 |")
    A("| 连续 d=32 量化 b=4（表2） | 128 | 1 | 256,513 | 2450 / 333 | 1 | 13.89 | 128bit：需补离散 VQ 128bit 对照（原文误用 128 vs 28bit 比较） |")
    A("")
    A("## A2. audio 严格等比特补充实验（K=256 → 精确 8 bit/码本；3 seeds，已完成）")
    A("")
    if meq is None:
        A("`audio_wave/metrics_equalbit.json` 尚未生成：**需补实验**（运行 `wave_equalbit.py`）。")
    else:
        A(f"运行：`audio_wave/wave_equalbit.py`，seeds={meq.get('seeds')}，epochs={meq.get('epochs')}，数据 {meq.get('n_train')} train / {meq.get('n_val')} val；VQ K=256（8bit/码本）M=1/2/4 → 8/16/32 bit/token；连续 d=8 量化 b=1/2/4 → 8/16/32 bit/token。码本利用率以 val 帧 333 次计（usage_nonzero/256）。")
        A("")
        A("| 模型 | bit/token | token 数/帧 | 参数量（trainable） | 数据量 | seed 数 | val SNR dB（mean ± std, N=3） | VQ 码本 nonzero（各 seed） | 结论 |")
        A("|---|---:|---:|---:|---:|---:|---:|---|---|")
        # VQ rows
        for d in (8, 16):
            for M in (1, 2, 4):
                es = [e for e in meq.get("vq", []) if e["d"] == d and e["M"] == M]
                if not es:
                    A(f"| 离散 VQ d={d} M={M} K=256 | {8*M} | {M} 码本 id | {audio_param_count(d,256,M):,} | 2450 / 333 | 0 | **需补实验** | — | — |")
                    continue
                vals = [e["val_snr"] for e in es]
                m, s = mean_std(vals)
                use = [e["code_usage_nonzero"] for e in es]
                A(f"| 离散 VQ d={d} M={M} K=256 | {8*M} | {M} 码本 id | {audio_param_count(d,256,M):,} | 2450 / 333 | {len(es)} | {fmt_snr(m,s)} | {use} | 严格 {8*M}bit VQ 对照 |")
        for b in (1, 2, 4):
            es = [e for e in meq.get("cont_d8", []) if str(b) in e.get("rd", {})]
            if not es:
                A(f"| 连续 d=8 量化 b={b} | {8*b} | 1 | {audio_param_count(8,0,0):,} | 2450 / 333 | 0 | **需补实验** | — | — |")
                continue
            vals = [e["rd"][str(b)]["snr"] for e in es]
            m, s = mean_std(vals)
            A(f"| 连续 d=8 量化 b={b} | {8*b} | 1 | {audio_param_count(8,0,0):,} | 2450 / 333 | {len(es)} | {fmt_snr(m,s)} | — | 严格 {8*b}bit 连续量化对照 |")
        A("")
        A("严格等比特结论（读表）：8 bit（8.80/9.13 vs 0.62±0.48 dB）与 16 bit（10.12/10.25 vs 7.54±0.13 dB）VQ K=256 明显高于连续 d=8 均匀量化；32 bit 为 10.83/11.23 vs 10.77±0.08 dB，基本打平/略高。**VQ 码本利用率很低（nonzero 常仅 8–77/256，val 仅 333 帧）属于明显欠训**，不能用单点结论外推容量上界。原表1/2 的「连续 float 高」仍是非等比特（256/512/1024 bit 上界）；旧表1/2 仍为单 seed=0。")
    A("")
    A("## B. latent_r1 相机（75 离散 token vs 连续 d=8/32；orig 训练，跨轮测试）")
    A("")
    A("数据：camera_selfex orig 2732 窗（2185 train / 547 val）；测试 orig2 2899 / dist 2895 / far 2830 / close 2896；**离散与连续均 2 seeds（s0,s1）**。参数量分列 **trainable / frozen / total**：frozen 为 R1 主干 1,543,714,304；trainable=LatentEncoder+线性 head（离散 head 23,055；连续 d8 108,311；d32 151,343）。")
    A("")
    A("| 模型 | bit/窗 | token 数/窗 | trainable | frozen | total | 数据量（train/val 窗） | seed 数 | R² orig2 | R² dist | 等比特/结论 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    # discrete
    disc = ml["discrete"]["full"]["last"]
    d_o = [x["orig2"]["r2"] for x in disc]; d_d = [x["dist"]["r2"] for x in disc]
    A(f"| 离散 75 token（last hidden，R1 冻结） | 194.5（30×log2 8+45×log2 5 期望熵） | 75 | {LATENT_HEAD:,} | {FROZEN_R1:,} | {LATENT_HEAD+FROZEN_R1:,} | 2185 / 547 | {len(disc)} | {max(d_o):.3f} / {min(d_o):.3f} | {max(d_d):.3f} / {min(d_d):.3f} | 基准 75 tok/窗 |")
    for d in (8, 32):
        es = ml["latent"][str(d)]
        o = [x["orig2"]["r2"] for x in es]; dd = [x["dist"]["r2"] for x in es]
        tr = latent_trainable(d)
        A(f"| 连续 latent d={d}（float32） | {d*32}（上界） | 1 | {tr:,} | {FROZEN_R1:,} | {tr+FROZEN_R1:,} | 2185 / 547 | {len(es)} | {max(o):.3f} / {min(o):.3f} | {max(dd):.3f} / {min(dd):.3f} | {d*32} vs 194.5 bit，非严格等比特；token 数 1/75；需补同比特同维度离散 super-token |")
    po = pers.get("orig2", {}).get("r2", -0.291)
    pd = pers.get("dist", {}).get("r2", -0.545)
    A(f"| persistence（重复最后观测帧） | — | — | 0 | 0 | 0 | 无需训练 | n/a | {po:.3f} | {pd:.3f} | 闭式基线 |")
    rw = ml["ridges"]
    A(f"| ridge_window（270 维窗口平铺；**非 token 基线，270×float32=8640 bit 上界**） | 8,640（270×float32 上界） | 0（无 neural tokenizer） | 4,065（270×15+15） | 0 | 4,065 | 2185 / 547 | n/a（闭式） | **{rw['orig2']['ridge_window']['r2']:.3f}** | **{rw['dist']['ridge_window']['r2']:.3f}** | **线性基线高于全部神经 token 模型（orig2/dist）** |")
    A("")
    A(f"**211× 的出处与实测条件**：`latent_r1/posthoc.py` 第 81–114 行 → `latent_r1/results/posthoc.json` 的 `benchmark` 字段：硬件 RTX 4060 Laptop GPU（8 GB，torch 2.14.1+cu126）；模型 `use_kernels=False`、bfloat16；batch=128 个窗口；离散分支 `input_ids` 每条 75 token，latent 分支 `inputs_embeds` 为单 token 随机 1536 维嵌入；仅测冻结 R1 主干 forward（`res.requires_grad_(False)`、无解码/采样/encoder/head），每组 5 次取中位数（`bench(reps=5)`）。实测离散 {ph['benchmark']['discrete_ms_per_window']:.3f} ms/窗 vs latent {ph['benchmark']['latent_ms_per_window']:.4f} ms/窗 = **{ph['benchmark']['speedup_forward']:.2f}×**（batch=128：{ph['benchmark']['discrete_ms_per_batch']:.2f} ms vs {ph['benchmark']['latent_ms_per_batch']:.2f} ms）。这是前向 token 数压缩比/速度比，不是连续 vs 离散的精度/等比特证据。")
    A("")
    A("硬伤：连续 token 的 bit/窗（256/1024）与离散 75 token（194.5）不匹配；没有「同 token 数、同维度」离散 super-token 对照（**需补实验**）；线性 ridge_window（0.718/0.602）> 连续 d32（0.645/0.455）与 d8（0.629/0.450）> 离散 75（0.497/0.254）；仅 2 seeds，需 ≥3 seeds。")
    A("")
    A("## C. spark-phys 相机（ridge / TCN，单机位闭环；参数=全参）")
    A("")
    A(f"数据：`selfex_cam_1930` 125 s / 3745 frames；单机位窗 train {mc['windows']['train']} / val {mc['windows']['val']} / test {mc['windows']['test']}（W=30,H=15，ROI 16914px）。TCN 3 seeds；ridge 闭式确定性拟合。**均为 action-conditioned 结果（用未来动作 one-hot），不是连续 token 模型。**")
    A("")
    A("| 模型 | bit/帧 | token 数/帧 | 参数量（trainable=全参） | 数据量（train/val/test 窗） | seed 数 | 测试 R² | 说明 |")
    A("|---|---:|---:|---:|---:|---:|---:|---|")
    ra = mc["models"]["ridge_action_best"]
    A(f"| ridge_action_best（仅动作基线） | 动作 one-hot 15×log2 5≈34.8 bit/窗（≈2.32 bit/帧） | 0（无 tokenizer；输出 15 亮度） | 1,155（76×15+15） | {mc['windows']['train']} / {mc['windows']['val']} / {mc['windows']['test']} | n/a（闭式） | **{ra['r2']:.4f}**（MSE {ra['mse']:.5f}） | 线性基线；高于 TCN |")
    ta = mc["models"]["tcn_action"]
    A(f"| CamTCN action-conditioned（n_in=6） | 亮度 32 bit/帧（float32 上界）+ 动作≈2.32 bit/帧 | 1 连续亮度标量/帧（+动作条件） | {camera_param_count(6):,} | {mc['windows']['train']} / {mc['windows']['val']} / {mc['windows']['test']} | 3 | seed0 {ta['r2_seed0']:.4f}；MSE mean±std {ta['mse_mean']:.5f}±{ta['mse_std']:.5f} | TCN 主模型，3 seeds |")
    tn = mc["models"]["tcn_noaction"]
    A(f"| CamTCN no-action（n_in=1） | 亮度 32 bit/帧 | 1 连续亮度标量/帧 | {camera_param_count(1):,} | {mc['windows']['train']} / {mc['windows']['val']} / {mc['windows']['test']} | 3 | seed0 {tn['r2_seed0']:.2f}；MSE {tn['mse_mean']:.5f}±{tn['mse_std']:.5f} | 动作消融：去掉未来动作条件完全失败 |")
    if c2s_causal:
        cf = c2s_causal.get("cont_float", {}).get("mean")
        A(f"| C2 连续/离散 token 闭环（见 E1） | B=8/16/32 等比特，见 E1 | 1 向量 / M 个 VQ 码本 / 1 super-token | 见 E1 | 10 轮 LOO，见 E1 | 3 | causal early_z100 cont_float {cf:.4f}；oracle 上界见 E1 | 已补实验，详见 `c2/C2_CAMERA_REPORT.md` |")
    else:
        A("| 连续 token（latent/d 维）模型 | — | — | — | — | — | **需补实验（C2）** | spark-phys 相机域尚未跑连续 latent token 模型 |")
    A("")
    A("跨轮（metrics_multi / cross）：r1→r2 ridge_action 0.588 vs TCN seed0 0.614（需 ≥3 seeds R²）；orig→dist ridge 0.486 vs TCN seed0 0.573，persistence 负值；同样都是 action-conditioned。等比特/等参数量/同 FLOPs 的连续 vs 离散对照整行 **需补实验**。")
    A("")
    A("## D. 缺口结论：当前最大硬伤在哪一格")
    A("")
    A("| 检查档 | audio（表1/2 + K256 补实验） | latent_r1 相机（75 vs d8/32） | spark-phys 相机（ridge/TCN） |")
    A("|---|---|---|---|")
    A("| 同信息预算 B bit | 严格 8/16/32 bit 已有 VQ K=256 × 3 seeds 与连续量化 d8 × 3 seeds 对照；VQ 码本利用率低（欠训）；原 float 对照仍非等比特 | 256/1024 vs 194.5bit：**不等**；离散 super-token 同 token 对照 **需补实验** | 连续 token 模型 **需补实验** |")
    A("| 同 token 数/率 | VQ 输出 M 个码本 id vs 连续 1 个向量；**未配同 token 数离散 super-token 对照** | token 数 75 vs 1 不等；211× 是前向速度/压缩比，不是精度证据 | TCN 连续标量/帧；无离散 token 对照 **需补实验** |")
    A("| 同参数量 | 连续 183k–257k vs VQ 209k–265k 大致同量级，**未做等参数量匹配** | 离散 head 23k vs 连续 108k/151k，非等参数量 | ridge 1.2k vs TCN 39k vs TCN-noact 38k，**无等参数量匹配**；无 token 模型 |")
    A("| 同数据量 | 同为 2450/333 帧（一致） | 同为 2185/547 窗（一致） | 同为 1104/624/960 窗（一致） |")
    A("| ≥3 seeds | **已有 K=256 与连续量化 × 3 seeds（metrics_equalbit）**；原表1/2 仍 1 seed | 2 seeds（不足 3） | TCN 3 seeds；ridge 确定性 |")
    A("| 线性/强基线 | 音频线性基线仍未跑 **需补实验** | ridge_window 0.718/0.602 > 全部连续/离散 token 模型（**硬伤：未超过线性**） | ridge 0.884 > TCN 0.820（**硬伤：TCN 未超线性**） |")
    A("| 动作条件 | 音频无动作条件（重建/预测任务） | 未来动作 one-hot 输入 → **action-conditioned** | 未来动作 one-hot 输入 → **action-conditioned**；no-action 消融已有 |")
    A("")
    A("**一句话硬伤**：现有三域里没有任何一格同时满足同 bit 预算 + 同 token 数 + 同参数量 + ≥3 seeds 且超过线性基线。第二批最优先 C2：在相机闭环上同台比较五组（连续 float、连续量化 B bit、离散 VQ 同 B bit、同 token 数离散 super-token、ridge_window）× ≥3 seeds × LOO × 跨机位 dist + 动作消融；若连续未超 ridge，就将 claim 改为「可替代离散 token 做闭环预测（压缩比/样本效率优势）」，不写「优于离散」。")
    A("")
    A("## E. 第三批新增实验与预算（C2 因果 early_z100 / B=8/32 / C3/C4 扩点 / frame-inv / 双机位）")
    A("")
    A("### E1. C2 相机闭环：因果 early_z100 主表与 B=8/32 等比特对照")
    A("")
    A("预算与口径：9 组 × 3 seeds × 10 折 LOO = 270 个 NN 运行（每组每折 ≤60 epochs，patience=8，RTX 4060 Laptop 8GB 单进程串行，实测约 20 min 量级）；因果归一化 `early_z100` = 每轮只用最早 100 个 P 帧估 mu/sd（与闭式基线同口径）；oracle `round_z` 为 transductive 上界。closure 基线：persistence、ridge_action、ridge_window（闭式，无需训练）。")
    A("")
    if c2s_causal or c2s_oracle:
        A("| group | bit/帧 | token 数/帧 | params | causal early_z100 R²（cross-fold sd） | oracle round_z R²（cross-fold sd） | 说明 |")
        A("|---|---:|---:|---:|---:|---:|---|")
        order = ["cont_float", "cont_quant_b8", "cont_quant_b16", "cont_quant_b32", "discrete_vq_b8", "discrete_vq_b16", "discrete_vq_b32", "discrete_super_b16", "ridge_window"]
        for g in order:
            a = c2s_causal.get(g) or c2s_oracle.get(g)
            if not a:
                continue
            ca = c2s_causal.get(g)
            orc = c2s_oracle.get(g)
            cs = f"{ca['mean']:.4f} ({ca['cross_fold_sd']:.4f})" if ca else "需补实验"
            os_ = f"{orc['mean']:.4f} ({orc['cross_fold_sd']:.4f})" if orc else "—"
            note = "非 token 闭式基线" if g == "ridge_window" else ("K=65536、601,879 参；同 16 bit 但更高参数，不是等容量基线" if g == "discrete_super_b16" else "NN token 模型")
            A(f"| {g} | {a.get('bits')} | {a.get('tokens')} | {a.get('params')} | {cs} | {os_} | {note} |")
        A("")
        if c2_pair:
            A("配对折统计（每折先对 3 seeds 平均，再跨 10 折配对；由 `c2/c2_paired_stats.py` 生成 `c2_paired_stats.json`）：")
            A("")
            A("| A - B | mean diff | fold sd | n_pos / n | p_t |")
            A("|---|---:|---:|---:|---:|")
            for r in c2_pair.get("paired", []):
                A(f"| {r['a']} - {r['b']} | {r['mean_diff']:+.4f} | {r['fold_sd']:.4f} | {r['n_pos']} / {len(r.get('diffs', []))} | {r.get('p_t') if r.get('p_t') is not None else '—'} |")
            A("")
        A("读法：B=8/16/32 分别看 `cont_quant_b* - discrete_vq_b*`；`discrete_super_b16` 同 16 bit 但 60 万参数，不能当等容量对照；闭式 ridge_window 仍高于全部 NN token 组时，claim 仅保留「连续 token 可替代离散 token、压缩比优势」，不写优于离散/线性。详见 `c2/C2_CAMERA_REPORT.md` 与 `c2/summary_c2_camera.json`。")
    else:
        A("**需补实验**：`c2/results_c2_camera_early_z100.json` 尚未生成。")
    A("")
    A("### E2. C3 最小迁移矩阵与 C4 扩点（预注册口径）")
    A("")
    if c3m:
        A(f"- C3：`c3/results_c3_matrix.json`，协议 {c3m.get('protocol')}；3 域 × 3 seeds = 27 个主干训练（d={c3m.get('d')}, L={c3m.get('L')}, {c3m.get('epochs')} epochs, patience {c3m.get('patience')}，统一 token 率 {c3m.get('token_rate_hz')} Hz）。报告：`c3/C3_TRANSFER_REPORT.md`。")
    if c4:
        A(f"- C4 扩点：`c3/results_c4_prediction.json`，n_points={c4.get('n_points')}（{len(c4.get('pairs', []))} 域对 × seeds {c4.get('seeds')}；settings_planned={len(c4.get('settings_planned', []))}）；报告：`c3/C4_PREDICTABILITY_REPORT.md`。")
    if not (c3m or c4):
        A("**需补实验**。")
    A("")
    A("### E3. frame-invariant 最小实验（P1#6）")
    A("")
    if frame_inv:
        v = frame_inv.get("variants", {})
        A(f"- `c2/frame_inv.py` → `c2/results_frame_inv.json` + `c2/FRAME_INV_REPORT.md`；预算：{len(v)} variants × 2 seeds × epochs {frame_inv.get('epochs')}（patience {frame_inv.get('patience')}），CPU 运行；训练 old_orig+old_r2_orig，测试 old_dist/old_close/old_far。")
        A("- 结论：相对量 rel 与 SE(2) 图像代理增广 abs_aug/rel_aug 均未改善 dist/far（详见报告）；仅 trace 级代理，不等价完整 SE(3) 等变；close 饱和与远场尺度病态仍是边界。")
    else:
        A("**需补实验**。")
    A("")
    A("### E4. 双机位 3D 同步与独立尺度（P1#6）")
    A("")
    if dual:
        sync = dual.get("sync_sensitivity", [])
        A(f"- `multimodal/dual_sync_check.py` → `dual_sync_check.json` + `DUAL_3D_SYNC_REPORT.md`；标定 dt={dual.get('dt_final_s'):.6f} s，F 内点 {dual.get('n_inliers')}，手机帧间隔中位 {dual.get('phone_dt_median_s'):.4f} s（约 10 fps），PC {dual.get('pc_fps_observed'):.2f} fps。")
        A("- 同步敏感度：dt 偏移 ±0.15 s 时重投影中位误差约 11–13 px（基线 1.96 px），故手机 10 fps 同步必须按 dt 校准（敏感性列表见 JSON/report）。")
        A("- 独立尺度校验 **待硬件尺量**（需用户提供双机位光心间距或板载 LED 间距；tvec 目前 baseline 归一，非物理米）。")
    else:
        A("**需补实验**。")
    A("")
    A("### E5. 闭环控制实验（P1#8，待固件在线动作接口）")
    A("")
    A("现有 `firmware/main_v5_strip_p.c` 只有 80 s P 随机序列（250 ms，5 档）与 30 s S 状态循环广播，没有串口 RX 命令在线设置 LED 档位；因此闭环控制实验（相机读数→在线选 P 级→目标亮度跟踪/扰动恢复）需要先加一个 UART 动作命令并重烧固件，再录一段闭环日志。预算：固件改动 + 1 次 60 s 采集（现有摄像头/串口链路）；当前状态 **需硬件配合/补实验**，不能声称已有闭环控制。")
    A("")
    text = "\n".join(L) + "\n"
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote", OUT, "lines", len(L), "equalbit", bool(meq))


if __name__ == "__main__":
    main()
