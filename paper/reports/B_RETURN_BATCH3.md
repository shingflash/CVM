# B → A 第三批回传（2026-12-18）

## 1. C2 因果化与 B=8/16/32（P0#1/#2）

- 文件：
  - `C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\c2\results_c2_camera_early_z100.json`
  - `...\spark_phys\c2\c2_paired_stats.json`
  - `...\spark_phys\c2\summary_c2_camera.json`
  - `...\spark_phys\c2\C2_CAMERA_REPORT.md`
  - 脚本：`...\spark_phys\c2\c2_analyze.py`（主表=因果 early_z100；oracle 降为上界）、`...\spark_phys\c2\c2_paired_stats.py`
- 预算：因果 `early_z100` 共 250 runs = 8 个 NN 组 × 3 seeds × 10 折 LOO（240）+ 确定性 ridge_window 10 折；oracle `round_z` 仍 390 runs。
- 主表（因果 early_z100，mean R²，括号内 cross-fold sd；10 折 LOO）：
  - cont_float 0.6528（0.2212）；cont_quant_b8 0.5043（0.2600）；cont_quant_b16 0.6130（0.2082）；cont_quant_b32 0.6379（0.2156）
  - discrete_vq_b8 0.4633（0.2170）；discrete_vq_b16 0.5935（0.2586）；discrete_vq_b32 0.6439（0.2130）
  - discrete_super_b16 0.5040（0.1954）；ridge_window 0.7149（0.1506；确定性）
  - 因果闭式基线：persistence −0.5186；ridge_action 0.5551；ridge_window no_action 0.0834、shuffle 0.1426。
- 配对折统计（每折先对 3 seeds 平均再跨 10 折配对；fold sd 为配对折差 sd）：
  - cont_quant_b8 − discrete_vq_b8 = +0.0410，fold sd 0.0492，9/10 正，p_t=0.0270
  - cont_quant_b16 − discrete_vq_b16 = +0.0194，fold sd 0.0600，6/10 正，p_t=0.3326
  - cont_quant_b32 − discrete_vq_b32 = −0.0060，fold sd 0.0108，3/10 正，p_t=0.1140
  - cont_quant_b16 − discrete_super_b16 = +0.1090，fold sd 0.0233，10/10 正，p_t=1.28e−7
  - cont_float − ridge_window = −0.0621，fold sd 0.1060，1/10 正，p_t=0.0967
  - cont_quant_b16 − ridge_window = −0.1019，fold sd 0.0889，0/10 正，p_t=0.0055
  - cont_float − cont_quant_b16 = +0.0398，fold sd 0.0255，9/10 正，p_t=0.0008
- oracle `round_z` 上界（对照）：cont_float 0.7548、cont_quant_b16 0.7299、discrete_vq_b16 0.7203、discrete_super_b16 0.6653、ridge_window 0.7722；no_action/shuffle 0.16–0.19。
- 口径：NN 均未超过闭式 ridge_window；连续量化 token 在 B=8/16 上高于同 bit VQ，在 B=32 上与 VQ 持平/略低（−0.0060）；`discrete_super_b16` 是 K=65536、601,879 参，非同容量基线；因果版 no_action/shuffle 尚未跑，需补实验。

## 2. C3 结论降级与 seed 统计（P0#3）

- 文件：`...\spark_phys\c3\C3_TRANSFER_REPORT.md`、`...\spark_phys\c3\results_c3_seed_stats.json`、`c3_seed_stats.py`、`results_c3_expanded.json`、`results_c3_matrix.json`
- 最小 3 域迁移矩阵（3 seeds；G 值）：V→V 0.2000；M→V 0.1308（3/3 seeds 正，范围 0.1175–0.1517）；M→M 0.1123；V→M 0.0040（shuffled 0.0188）；V→A 0.0118；M→A 0.0532；A→V 0.0547；A→M 0.0786；A→A −0.0013。
- 分类/结论：仅 M→V 为 `supported_cross_domain`；V→M 低于 shuffle，不支持正迁移；A 域只有 600 tokens / 60 测试窗，标为 underpowered；删除 A→V/A→M 正迁移及「三源均正」表述。

## 3. C4 扩点与平凡基线（P0#4）

- 文件：`...\spark_phys\c3\results_c4_prediction.json`、`...\spark_phys\c3\C4_PREDICTABILITY_REPORT.md`、`c4_report.py`
- n_points=144（6 settings × 3 seeds × 9 ordered pairs；d=16 不可行已记录）；9 个跨域对；候选 13 项指标 + 8 项平凡基线逐项列于报告。
- 最强候选 MI_KSG Spearman ρ=+0.452；最强平凡基线 source_data_volume ρ=+0.414（差 +0.038；CI 重叠）；CKA_lin/top8/raw ρ≈+0.02–+0.07。结论：无稳定超越平凡基线的增量，阴性/弱证据。

## 4. P1 项

- P1#5 audio 严格等比特：已存在且核验 `...\spark_phys\COMPUTE_BUDGET_TABLE.md` 的 equalbit True；`...\spark_phys\audio_wave\metrics_equalbit.json`（3 seeds）和 `report_wave.md` 表 2b 已在此前写入。
- P1#6 frame-inv：`...\spark_phys\c2\FRAME_INV_REPORT.md`（相对量/SE(2) 代理增广未改善 dist/far，负结果）；双机位同步：`...\spark_phys\multimodal\DUAL_3D_SYNC_REPORT.md`（dt=0.151149 s、215 inliers、重投影中位 1.96 px；dt 偏移 ±0.15 s→11–13 px）。
- P1#7 预算表：`...\spark_phys\COMPUTE_BUDGET_TABLE.md` 已重生成（141 行；E1 C2 因果主表+配对、E2 C3/C4、E3 frame-inv、E4 双机位、E5 闭环）。
- P1#6 独立尺度（**未完成/需硬件**）：`dual_1218f` 的 tvec 目前 baseline 归一、非物理米；需用户尺量任一：双机位光心间距，或板载 LED 条已知点间距（cm）。
- P1#8 闭环控制（**未完成/需硬件**）：`firmware/main_v5_strip_p.c` 仅有 P/S 开环广播、无 UART RX 在线动作命令；需改固件并重烧后采 60 s 闭环日志；当前不能声称有闭环控制。
- 文档同步：`C:\Users\25713\Documents\deepseek-harness\default-workspace\paper\MAIN_PAPER_FRAMEWORK.md` §9 的 C1–C4 行与第三批更新段已同步。
