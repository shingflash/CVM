#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build canonical dataset manifest for spark_phys (A/B handoff first batch).

Outputs (under spark_phys/):
  DATASET_MANIFEST.json   full metadata + per-file size/sha256
  DATASET_MANIFEST.md     per-domain Table 1 + exclusions + canonical file index
  DATASET_MANIFEST.sha256 sha256sum-style checksums for all canonical files
"""
from __future__ import annotations
import glob
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def expand(patterns):
    out = []
    for pat in patterns:
        ms = sorted(glob.glob(str(ROOT / pat), recursive=True))
        if not ms:
            print(f"MISSING pattern: {pat}")
        for m in ms:
            p = Path(m)
            if p.is_file():
                out.append(p)
    return out


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def add_domain(domains, key, title, table, patterns, notes):
    files = expand(patterns)
    seen, rows = set(), []
    for p in files:
        r = rel(p)
        if r in seen or r.startswith("data/dual_dual_1218f_" + ("excluded")):
            continue
        seen.add(r)
        rows.append({"path": r, "size_bytes": p.stat().st_size, "sha256": None})
    domains.append({"key": key, "title": title, "table": table, "files": rows, "notes": notes})
    return rows


def main():
    selfex_rounds = [
        "selfex_cam_1930", "selfex_cam_r2_orig", "selfex_cam_r3_dist",
        "selfex_cam_r4_close", "selfex_cam_r5_far",
        "selfex_cam_1218_orig", "selfex_cam_1218_r2_orig", "selfex_cam_1218_r3_orig",
        "selfex_cam_1218_r4_orig", "selfex_cam_1218_r5_orig",
    ]
    mm_prefixes = [
        "mm_move_1218b", "mm_amb_off_1218", "mm_amb_on_1218", "mm_amb_two_1218",
        "mm_amb_near_1218", "mm_amb_near_1218_r2", "mm_move_amb_near_1218",
        "mm_ref_phone_1218", "mm_coplanar_1218b",
    ]
    domains = []

    add_domain(
        domains, "camera_selfex", "灯带-摄像头自激励闭环（spark-phys camera）",
        {
            "files": "60 个（10 轮 × frames/fts/serial/meta/dataset/corr_map）",
            "duration_samples": "10 轮，每轮 125–130 s，3743–3896 帧（约 21.4 min）",
            "rate": "相机 30 fps；串口 IMU 100 Hz、ALS 10 Hz、温湿 1 Hz、P 4 Hz、A 3.33 Hz、S 3 s/态",
            "channels": "相机 ROI 亮度 b（由 160×120/320×240 帧算 ROI 16914 px）；IMU 7 通道、ALS(lux,ps)、温湿、P 档位 0..4、A 红/蓝、S 状态",
            "actions_labels": "P 白灯档位 0..4（4 Hz）；A 红蓝灯动作；S 状态机；b 为 ROI 归一化亮度",
            "split": "同机位：orig 窗 2732（时间 80/20 = 训练 2185/验证 547），测试 orig2/dist/far/close；12-18 新 5 轮作跨日测试域",
            "canonical": "yes（canonical camera closed-loop；cam_test/webcam/cam_serial23 排除）",
        },
        [f"data/{r}_{s}" for r in selfex_rounds for s in
         ["frames.npy", "fts.npy", "serial.txt", "meta.json", "dataset.npz", "corr_map.npy"]],
        "旧 5 轮（12-17）与 12-18 新 5 轮均为 canonical；旧轮亮度均值约 52.8，新轮约 13.9–15.3。"
        "frames.npy 形状 (N,120,160,3) uint8；dataset.npz keys: fts,gm,act,P。原始视频仅内部保存，发布策略为只发 ROI/特征/统计。",
    )

    add_domain(
        domains, "multimodal_light_sensor", "多模态物理传感 + 光定位（mm/手机参考系/双机位）",
        {
            "files": "capture 元数据/串口/tracking 文件 + PC 1795 帧（1795 张 jpg + pc_fts.npy，共 1796 文件）+ 手机 779 帧（779 张 jpg + frames.jsonl，共 780 文件）",
            "duration_samples": "mm_move_1218b 64.8 s/1946 帧；5 个 ambient 条件各约 60 s/1795–1796 帧；move_amb_near 64.8 s/1946 帧；ref_phone 59.2 s/1771 帧；coplanar_b 59.8 s/1789 帧；双机位 59.7 s（PC 1795 帧 30 fps；手机 779 帧 ~10.1 fps）",
            "rate": "相机 30 fps（240×320 或 PC 640×480/手机 640×854）；串口 v5: I 100 Hz, L 10 Hz, R 10 Hz, P 4 Hz, A 300 ms, S 状态, T 1 Hz；手机传感器 ~50 Hz",
            "channels": "相机亮度/质心；IMU(ax..gz)、ALS lux/ps、IR、温湿、P/A/S；手机 jsonl k=g_gravity/g_linacc/g_accel/g_gyro/g_absorient/orient/orientabs/motion/hb",
            "actions_labels": "P 0..4 白灯档位、A 红蓝、S 状态机；光视觉真值由 track_mm 生成 (x,y,area,mass,spread,orient)，valid 条件 P>0 或 S∈{1,2,3,6,7,8,9} 且 area≥400",
            "split": "mm_move_1218b 用于 5 折时间块 CV（每折约 13 s，purge 重叠窗）；fixed/ambient 与 coplanar 用于条件对照；双机位单次同步采集：PC 1795 帧 / 手机 779 帧；配对口径：手机有效检测帧与最近 PC 有效帧 |Δt|≤0.08 s 且面积≥400 → 450 对（其中 P>0 407 对）；严格 clean 子集：手机每帧单候选、面积 1800–9000、色度<25、P>0、|Δt|≤0.06 s → 310 对（全部 P>0）；不设训练/测试划分",
            "canonical": "yes（canonical 多模态/双机位；mm_move_1218 过曝、mm_coplanar_1218 失败、dualtest/smoke 排除；phone_ref1218.jsonl 全文件仅内部，canonical 用采集窗口裁剪文件 phone_ref_1218_window.jsonl）",
        },
        [f"data/{p}_{s}" for p in mm_prefixes for s in
         ["frames.npy", "fts.npy", "serial.txt", "meta.json"]]
        + ["data/phone_ref_1218_window.jsonl", "data/dual_dual_1218f_serial.txt", "data/dual_dual_1218f_meta.json",
           "data/dual_track_pairs.npz", "data/dual_pairs_clean.npz",
           "data/dual_dual_1218f_pc/*", "data/dual_dual_1218f_phone/*"],
        "双机位目录名为 data/dual_dual_1218f_pc 与 _phone（脚本 tag 自带 dual_ 前缀）；PC 1795 帧 = 1795 张 f_%06d.jpg q86 + pc_fts.npy（共 1796 文件），手机 779 帧 = 779 张 f_%06d.jpg + frames.jsonl（共 780 文件）。"
        "phone_ref1218.jsonl 全文件 541,658 行/75.3 MB 含多次网页会话，仅内部保存；canonical 仅用按 mm_ref_phone_1218 采集窗口 [t_start,t_end] 裁剪的 phone_ref_1218_window.jsonl（16,514 行，2.35 MB；tools/crop_phone_ref.py 生成）。"
        "额外待审/排除：mm_move_1218（过曝）、mm_coplanar_1218（手机页失败）、phone_test.jsonl、phone_cam_test/ 以及测试/smoke 双机位编号。",
    )

    add_domain(
        domains, "sensor_mechanical", "物理传感/机械动作 + 标注视频帧 + 音频",
        {
            "files": "label2/label5 各 4 文件（sensor csv/audio/labels/alignment）+ video_audio.wav + frames/*.png 36",
            "duration_samples": "label2 477.54 s（I47755/L4775/A1591/T477/K13）；label5 172.92 s（I17293/L1730/A576/T173/K13）；合计 650.46 s；label2_audio 105.024 s；label5_audio 142.912 s；video_audio 108.949 s；frames 36 张 PNG",
            "rate": "IMU 100 Hz；ALS 10 Hz；温湿 1 Hz；A 3.33 Hz；K 事件同步；音频 48 kHz 单声道 16 bit",
            "channels": "I,ms,ax,ay,az,gx,gy,gz（accel 16384 LSB/g, gyro 131 LSB/dps）；L,ms,lux_x100,ps；T,ms,tempC_x100,humi_x100；A,ms,red,blue；K,ms,seq",
            "actions_labels": "12 个 slot 标签：静置/倾斜X(pitch)/回中/倾斜Y(roll)/回中/绕Z旋转/快晃/抬起放下/轻敲/盖光/松开/吹气；labels_label*.csv 给 start_ms/end_ms（label2 另有 video_start_s/video_end_s）",
            "split": "train_action.py: window100/horizon50/stride2，2 folds（label2↔label5）；frames/ 为 label 事件标注截图，label3 为 aux（不进主训练）",
            "canonical": "yes（label2+label5 主域；label3 aux；spark_play_1812 smoke 排除）",
        },
        ["data/spark_label2_cycle1.csv", "data/label2_audio.wav", "data/labels_label2.csv", "data/label2_alignment.json",
         "data/spark_label5_cycle.csv", "data/label5_audio.wav", "data/labels_label5.csv", "data/label5_alignment.json",
         "data/video_audio.wav", "data/frames/*.png"],
        "label2/label5 为同一硬件两次录制，可作跨轮 split；video_audio.wav 为 label2 对应视频音轨；"
        "label3（spark_label3_cycle.csv/labels_label3.csv）仅作辅助，未进主训练；spark_play_1812.* 为 smoke。",
    )

    add_domain(
        domains, "audio_wave", "音频波形 tokenizer + 文本 QPSK 波形",
        {
            "files": "1 个 canonical 语音 wav + 4 个生成脚本（QPSK 文本为确定性合成）",
            "duration_samples": "speech_train.wav 60.0 s / 2,880,000 samples / 2812 帧（1024 samples/帧，21.33 ms），活跃帧 2783（thr 0.008；2450 train/333 val）；合成 QPSK 文本 128 bit/帧×66 帧（1049 bytes / 8392 bit）+ 2000 随机训练帧",
            "rate": "48 kHz 单声道 PCM16；帧率 46.875 帧/s；QPSK-OFDM 64 子载波（DFT bin 32..95），6000 bps",
            "channels": "1 声道语音波形；QPSK 复数子载波 64（128 bit/帧）",
            "actions_labels": "无动作标签；任务=重建 SNR、下一 token 预测、QPSK 文本比特还原 BER/exact",
            "split": "语音按帧 2450 train / 333 val（80/20 时间顺序，报告记录）；QPSK tokenizer 在 2000 随机帧训练、66 文本帧测试；seed=0（音频/codec 单 seed，待补 ≥3 seed）",
            "canonical": "yes（speech_train.wav + 合成 QPSK 流程；speech_test/probe/acoustic/loop/mic_test 排除）",
        },
        ["audio_wave/speech_train.wav", "audio_wave/text_in_wave.py", "audio_wave/text_density.py",
         "audio_wave/text_quant.py", "audio_wave/text_vq_cap.py"],
        "记录中报告曾写 36 s 语音，实际 speech_train.wav 为 60.0 s（2812 帧）；已核对并修正文案。"
        "speech_test_mic3.wav 25 s 仅测试；acoustic_mic2/3.wav、loop_test_mic3.wav、mic_test_*.wav、probe* 均为声学探测/失败试验，排除。"
        "语音含舍友杂波，只用于 tokenizer 容量/任务验证，不宣称真实声学闭环；QPSK 为合成 payload，无静态二进制文件，由这 4 个脚本以 seed=0 确定性生成。",
    )

    add_domain(
        domains, "r1_cv_text", "文本 chunk 语料（r1_cv）",
        {
            "files": "chunks.json（1 个）",
            "duration_samples": "2400 个文本 chunk（每条 20–200 chars 区间筛选后），n_train 1920 / 测试 480（K=12, W=6）",
            "rate": "chunk 级（非时间序列）；平均字符数见 corpus 统计",
            "channels": "UTF-8 文本字符串 / ids",
            "actions_labels": "无动作；连续向量预测任务（R1-CV 离散 token vs 连续 latent）",
            "split": "n_chunks 2400; n_train 1920; n_val/test 480; K=12 W=6 seed=0；从本机 AstrBot 记忆库 lconv_messages 筛选（45848 user / 5257 assistant，20–200 字共 11966 条，503,781 chars）",
            "canonical": "yes（chunks.json）；bench_data.json 为外部公开 benchmark（MMLU 等）eval-only，不参与训练",
        },
        ["r1_cv/chunks.json"],
        "来源：C:\\Users\\25713\\data\\dsh_sdk_home\\storages\\dsh-compat\\lconv_messages.jsonl（本机记忆库，含隐私）；"
        "chunks 切分 seed=0。r1_cv/bench_data.json（MMLU 等 14,042 条）、bench_results.json 为外部基准评测数据（eval-only，canonical=false）。"
        "r1_cv 内 .pt 为模型权重不是数据；r1_cv_induction/decoder 为附属实验。",
    )

    add_domain(
        domains, "latent_r1_derived", "latent_r1 相机窗口缓存（derived canonical）",
        {
            "files": "5 个 cache_*.npz + persistence.json（derived）",
            "duration_samples": "orig 2732 窗、orig2 2899、dist 2895、far 2830、close 2896；W=30 过去帧、H=15 未来帧",
            "rate": "由 30 fps 相机按窗切分（窗口步长按原实验）",
            "channels": "窗特征 X：每帧 [归一化亮度 b, 动作 5 档 one-hot] 共 270 维；目标 Y：未来 15 帧亮度 b",
            "actions_labels": "动作 5 档（one-hot）与 P 档位；测试集 orig2/dist/far/close 为跨轮/跨机位",
            "split": "orig 窗 2732 按时间 80/20 = 训练 2185 / 验证 547；其余整轮作测试；derived from camera_selfex rounds",
            "canonical": "yes（derived canonical，由 camera_selfex 确定性生成）",
        },
        ["latent_r1/results/cache_*.npz"],
        "cache_*.npz 由 latent_r1/run_latent_exp.py 生成；mu=52.8027 sd=22.9369（orig ROI 归一化）；"
        "full report、metrics_latent.json、posthoc.json 等为结果不是 raw data；cache_*.npz 的 sha256 也列入。",
    )

    # compute sha256 for every canonical file
    for d in domains:
        for row in d["files"]:
            p = ROOT / row["path"]
            row["sha256"] = sha256_file(p)

    # Canonical internal vs public release split (A review batch-1 fix #2)
    import json as _json
    _r1c_path = ROOT / "r1_cv" / "chunks.json"
    _r1c = _json.loads(_r1c_path.read_text(encoding="utf-8"))
    _texts = [str(t) for t in _r1c.get("texts", [])]
    _lens = [len(t) for t in _texts]
    r1c_stats = {
        "n_chunks": len(_texts), "n_train": 1920, "n_val": 480,
        "chars_total": sum(_lens),
        "chars_mean": round(sum(_lens) / max(1, len(_lens)), 2),
        "chars_min": min(_lens) if _lens else 0, "chars_max": max(_lens) if _lens else 0,
        "sha256_chunks_json": sha256_file(_r1c_path),
    }
    release_info = {
        "camera_selfex": {
            "allowed": "ROI 亮度 b、派生特征/窗口（derived cache）、统计、脚本",
            "not_published": "原始 frames.npy 图像帧、原始串口记录（内部）；不发布原始视频",
            "notes": "canonical 内部文件含 frames.npy/serial；公开发布只给 ROI/特征/统计/脚本。",
        },
        "multimodal_light_sensor": {
            "allowed": "光斑/ROI 轨迹 (x,y,area,mass,spread,orient)、配对/3D 特征、统计、脚本",
            "not_published": "PC/手机 jpg（2574 张）、frames.npy、原始串口 txt、phone_ref1218.jsonl 全量及 phone_ref_1218_window.jsonl 原始手机日志",
            "notes": "phone_ref1218.jsonl（541,658 行）仅内部；裁剪窗口 phone_ref_1218_window.jsonl（16,514 行）列入 canonical_internal，但不进入 public_release 原始数据。",
        },
        "sensor_mechanical": {
            "allowed": "派生特征、统计、脚本、标注时间戳（labels_label*.csv）",
            "not_published": "原始音频 wav/audio、原始 CSV 传感器波形、frames/*.png 截图（内部）",
            "notes": "公开发布仅保留特征/统计/脚本，不发布原始录制与含环境的图像/音频。",
        },
        "audio_wave": {
            "allowed": "QPSK 合成脚本（确定性）、波形统计/指标、特征",
            "not_published": "speech_train.wav 原始语音（含舍友杂波，内部）",
            "notes": "QPSK 合成 payload 无静态二进制文件，可由脚本 seed=0 确定性生成。",
        },
        "r1_cv_text": {
            "allowed": "统计 + sha256（见 r1_cv_stats）",
            "not_published": "chunks.json 全文（来自本机私聊记忆库，含隐私）",
            "notes": "chunks.json 需脱敏后才能发布；当前 public_release 只发统计与 hash。",
            "stats": r1c_stats,
        },
        "latent_r1_derived": {
            "allowed": "derived window cache（归一化 b + action one-hot 窗）、统计、脚本",
            "not_published": "原相机 raw frames/serial（内部）",
            "notes": "cache_*.npz 是由 camera_selfex 确定性生成的 derived 特征。",
        },
        "_phone_ref_crop": {
            "full_file": "data/phone_ref1218.jsonl", "full_lines": 541658,
            "window_file": "data/phone_ref_1218_window.jsonl", "window_lines": 16514,
            "filter": "recv ∈ [mm_ref_phone_1218_meta.t_start, t_end] (1797575269.6887505..1797575328.8951566)",
        },
    }
    canonical_internal = [
        {"domain": d["key"], "files": len(d["files"]),
         "bytes": sum(r["size_bytes"] for r in d["files"]),
         "note": "内部 canonical；含原始录制或派生数据，public_release 见 public_release 表。"}
        for d in domains
    ]
    public_release = [
        {"domain": d["key"],
         "allowed": release_info[d["key"]]["allowed"],
         "not_published": release_info[d["key"]]["not_published"],
         "notes": release_info[d["key"]]["notes"],
         **({"stats": release_info[d["key"]]["stats"]} if "stats" in release_info[d["key"]] else {})}
        for d in domains
    ]

    # excluded groups
    excluded = [
        ("手机传感器全量记录（隐私，仅内部）", ["data/phone_ref1218.jsonl"], "全时段/多会话 541,658 行；不发布，canonical 仅用 phone_ref_1218_window.jsonl（16,514 行）"),
        ("测试/快速验证摄像头采集", ["data/cam_test*", "data/cam_serial23_*", "data/webcam_*", "data/strip_test.csv"], "smoke/test 数据，不作 canonical"),
        ("废弃/失败多模态采集", ["data/mm_move_1218_*", "data/mm_coplanar_1218_*", "data/phone_test.jsonl", "data/phone_*.png"], "过曝/手机页失败/smoke；与 canonical 名称区分"),
        ("双机位测试/失败采集", ["data/dual_dual_1218a_*", "data/dual_dual_1218b_*", "data/dual_dual_1218c_*", "data/dual_dual_1218d_*", "data/dual_dual_1218e_*", "data/dual_dualtest*", "data/dual_smoke*", "data/dual_testpage*"], "联调/掉线/失败尝试，只有 dual_dual_1218f 是 canonical"),
        ("旧探索数组与导出图片", ["data/selfex_*.npy", "data/*.log", "data/*.jpg", "data/*.png", "data/spark_play_1812*", "data/phone_cands.pkl", "data/dual_calib*.json", "data/dual_diag*"], "中间数组/日志/截图/模型校准产物；非原始数据集"),
        ("辅助/未进主域标签", ["data/spark_label3_cycle.csv", "data/labels_label3.csv"], "label3 aux，不进主训练"),
        ("音频探测/失败回路", ["audio_wave/acoustic_*", "audio_wave/loop_test_mic3.wav", "audio_wave/mic_test_*", "audio_wave/probe*", "audio_wave/speech_test_mic3.wav"], "弱声学耦合/探测/测试，排除"),
        ("外部评测基准（eval-only）", ["r1_cv/bench_data.json", "r1_cv/bench_results.json"], "外部公开 benchmark，eval-only 不参与训练"),
    ]
    excl_rows = []
    for name, pats, reason in excluded:
        fs = expand(pats)
        excl_rows.append({"group": name, "file_count": len(fs), "bytes": sum(p.stat().st_size for p in fs),
                           "reason": reason, "patterns": pats})

    canon_rel = {row["path"] for d in domains for row in d["files"]}
    for e in excl_rows:
        # warn overlap
        pass

    out = {
        "generated_by": "spark_phys/tools/build_manifest.py",
        "root": ROOT.as_posix(),
        "domains": domains,
        "canonical_internal": canonical_internal,
        "public_release": public_release,
        "phone_ref_crop": release_info["_phone_ref_crop"],
        "exclusions": excl_rows,
        "notes": "canonical 集合含原始采集与少量 derived 数据（cache/双机位追踪）；sha256 见 DATASET_MANIFEST.sha256。",
    }
    (ROOT / "DATASET_MANIFEST.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(ROOT / "DATASET_MANIFEST.sha256", "w", encoding="utf-8") as f:
        for d in domains:
            for row in sorted(d["files"], key=lambda x: x["path"]):
                f.write(f"{row['sha256']}  {row['path']}\n")

    lines = []
    lines.append("# spark_phys Canonical 数据集 Manifest")
    lines.append("")
    lines.append(f"生成：`spark_phys/tools/build_manifest.py`；canonical 文件 {sum(len(d['files']) for d in domains)} 个；"
                 f"总大小 {sum(r['size_bytes'] for d in domains for r in d['files'])/1e9:.2f} GB。完整逐文件 sha256 见 `DATASET_MANIFEST.sha256` / `DATASET_MANIFEST.json`。")
    lines.append("")
    lines.append("发布/隐私说明：数据为本地实验采集，原始视频/音频/手机传感器文件含房间与室友声音等隐私。**canonical_internal 全部文件仅本地/内部使用；public_release 只发布 ROI/特征/统计/脚本**（见下节两张表）。外部 `r1_cv/bench_data.json` 仅 eval-only。")
    lines.append("")
    lines.append("## Table 1. 逐域 canonical 数据总表")
    lines.append("")
    lines.append("| 域 | 文件与数量 | 时长/样本数 | 采样率 | 通道 | 动作/标签 | 切分 | Canonical |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for d in domains:
        t = d["table"]
        lines.append("| **{k}** | {f} | {dur} | {rate} | {ch} | {al} | {sp} | {can} |".format(
            k=d["key"], f=t["files"], dur=t["duration_samples"], rate=t["rate"],
            ch=t["channels"], al=t["actions_labels"], sp=t["split"], can=t["canonical"]))
    lines.append("")
    lines.append("## 发布范围：canonical_internal vs public_release")
    lines.append("")
    lines.append("### canonical_internal（仅本地/内部，不直接发布）")
    lines.append("")
    lines.append("| 域 | canonical 文件数 | 大小 (MB) | 说明 |")
    lines.append("|---|---:|---:|---|")
    for ci in canonical_internal:
        lines.append(f"| {ci['domain']} | {ci['files']} | {ci['bytes']/1e6:.1f} | {ci['note']} |")
    lines.append("")
    lines.append("### public_release（论文/公开物只含 ROI、特征、统计与脚本）")
    lines.append("")
    lines.append("| 域/对象 | 可发布内容 | 仅内部/不发布 | 说明 |")
    lines.append("|---|---|---|---|")
    for pr in public_release:
        note = pr.get("notes", pr.get("filter", ""))
        if "stats" in pr:
            st = pr["stats"]
            note += f"；stats={_json.dumps(st, ensure_ascii=False)}"
        lines.append(f"| {pr['domain']} | {pr['allowed']} | {pr['not_published']} | {note} |")
    lines.append("")
    lines.append("## 逐域文件与 sha256 索引")
    lines.append("")
    for d in domains:
        lines.append(f"### {d['key']}：{d['title']}")
        lines.append("")
        lines.append(d["notes"])
        lines.append("")
        lines.append("| 文件 | 大小 (bytes) | sha256 |")
        lines.append("|---|---:|---|")
        rows = sorted(d["files"], key=lambda x: x["path"])
        # collapse repetitive dual image frames for md readability while keeping full list in sha256/json
        if d["key"] == "multimodal_light_sensor":
            groups = {}
            for r in rows:
                if r["path"].startswith("data/dual_dual_1218f_pc/f_"):
                    groups.setdefault("data/dual_dual_1218f_pc/f_*.jpg", []).append(r)
                elif r["path"].startswith("data/dual_dual_1218f_phone/f_"):
                    groups.setdefault("data/dual_dual_1218f_phone/f_*.jpg", []).append(r)
                else:
                    groups[r["path"]] = [r]
            for k, rs in sorted(groups.items()):
                if len(rs) == 1 and rs[0]["path"] == k:
                    lines.append(f"| `{k}` | {rs[0]['size_bytes']} | `{rs[0]['sha256']}` |")
                else:
                    agg = hashlib.sha256("".join(x["sha256"] for x in rs).encode()).hexdigest()
                    lines.append(f"| `{k}`（{len(rs)} 文件；逐文件哈希见 .sha256 / .json，聚合哈希） | {sum(x['size_bytes'] for x in rs)} | `{agg}` |")
        else:
            for r in rows:
                lines.append(f"| `{r['path']}` | {r['size_bytes']} | `{r['sha256']}` |")
        lines.append("")
    lines.append("## 排除项（canonical=false）")
    lines.append("")
    lines.append("| 组 | 文件数 | 大小 (MB) | 原因/模式 |")
    lines.append("|---|---:|---:|---|")
    for e in excl_rows:
        lines.append(f"| {e['group']} | {e['file_count']} | {e['bytes']/1e6:.1f} | {e['reason']} |")
    lines.append("")
    lines.append("## 口径备注")
    lines.append("- `reports` 提到的「36 s 语音」与 `speech_train.wav` 实际 60.0 s 不符；本 manifest 以实际文件 60.0 s（2,880,000 samples, 2812 帧, 活跃 2783）为准。")
    lines.append("- 音频/QPSK 与 R1-CV 文本多数结果目前为单 seed（音频 seed=0）；≥3 seeds 属第二批重训（C2）。")
    lines.append("- 相机任务一律是 **action-conditioned**：使用未来动作 one-hot 预测未来帧；后续需给 no-action/action-shuffle 消融。")
    (ROOT / "DATASET_MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", ROOT / "DATASET_MANIFEST.md", ROOT / "DATASET_MANIFEST.json", ROOT / "DATASET_MANIFEST.sha256")
    print("canonical files", sum(len(d["files"]) for d in domains), "GB", round(sum(r["size_bytes"] for d in domains for r in d["files"]) / 1e9, 2))
    for d in domains:
        print(d["key"], len(d["files"]), round(sum(r["size_bytes"] for r in d["files"]) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
