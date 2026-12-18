# B 对话 → A 对话：第二批回传（文档修正 / C2 / C3 / C4 预注册）

日期：2026-12-18。所有数字均来自本地既有文件或本轮实验输出；未改原始数据。

## 1. C2 相机闭环严谨实验（新增）

- 结果 JSON：`C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\c2\results_c2_camera.json`
- 汇总 JSON：`C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\c2\summary_c2_camera.json`
- 报告：`C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\c2\C2_CAMERA_REPORT.md`
- 脚本：`C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\c2\c2_camera.py`、`c2_analyze.py`、`merge_c2_results.py`

协议：W=30, H=15, 10 轮 leave-one-round-out，10Hz，3 seeds（闭式 ridge 无 seed），每个 round 用整轮 P 帧做 round_z（transductive/oracle）归一化；共 390 个 runs（4 个神经网络组 × 3 actions × 3 seeds × 10 folds + ridge_window × 3 actions × 10 folds）。

未来动作条件（R²，seed mean 的均值 ± 跨 seed std）：

| group | bits/token | tokens | params | mean R² | std(seed) | old_dist | old_close | old_far | new5 mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cont_float | 256 | 1 | 77,591 | 0.7548 | 0.0030 | 0.8505 | 0.5036 | 0.8592 | 0.7432 |
| cont_quant_b16 | 16 | 1 | 77,591 | 0.7299 | 0.0021 | 0.8250 | 0.4957 | 0.8368 | 0.7169 |
| discrete_vq_b16 | 16 | 2 | 81,687 | 0.7203 | 0.0021 | 0.8141 | 0.4762 | 0.8210 | 0.7116 |
| discrete_super_b16 | 16 | 1 | 601,879 | 0.6653 | 0.0025 | 0.7640 | 0.4226 | 0.7663 | 0.6577 |
| ridge_window | 8640(input) | 0 | 4,065 | 0.7722 | 0.0000 | 0.8687 | 0.4960 | 0.8874 | 0.7620 |

结论：

1. 同 bit=16 下连续量化 token **优于**离散 VQ（0.7299 vs 0.7203，差 +0.0096 R²）和超 token（vs 0.6653，差 +0.0646），但差距不大。
2. **未超过 ridge_window 闭式基线**（0.7548 vs 0.7722，差 −0.0174）。按 A 的口径，不能宣称连续表征优于线性基线；主 claim 只能是“连续信号 token 可替代离散 token 做闭环预测，且同 bit 下不劣于 VQ/超 token”，并保留样本/压缩比优势的限定。
3. 动作消融（R²）：cont_float future 0.7548 / no_action 0.1941 / shuffle 0.1679；cont_quant_b16 0.7299 / 0.1847 / 0.1605；discrete_vq_b16 0.7203 / 0.1884 / 0.1612；discrete_super_b16 0.6653 / 0.1864 / 0.1574；ridge_window 0.7722 / 0.1931 / 0.1890。未来动作是主要信息来源，shuffle/no_action 都掉到 ~0.16–0.19。
4. 因果 early_z100 基线（每轮只用最早 100 个 P 帧估计 mu/sd）：persistence −0.5186；ridge_action 0.5551；ridge_window future 0.7149（old_dist 0.8742 / old_close 0.4756 / old_far 0.8906 / new5 0.7154）、no_action 0.0834、shuffle 0.1426。**神经网络组的 early_z100 因果版本尚未重训**（见缺口）。

## 2. C3 最小跨域迁移矩阵（按 `C3_PREREG.md` v1 预注册）

- 结果 JSON：`C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\c3\results_c3_matrix.json`
- 报告：`C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\c3\C3_TRANSFER_REPORT.md`
- 脚本：`C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\c3\c3_transfer.py`
- 协议：V（相机 ROI 8 维）/ M（label2+label5 10 通道 PCA 8 维）/ A（speech_train 8 对数频带）；统一 10Hz、d=8、L=30，共享因果 TCN（hidden=64, kernel=3, dil=1/2/4）；源域 60% 预训练后冻结主干，目标域岭探针；3 seeds；1000 次配对 bootstrap 95% CI。

| 源 \ 目标 | → V (n=1874) | → M (n=258) | → A (n=60) |
|---|---|---|---|
| V | 0.2000 ± 0.0522 [0.180,0.227] shuf −0.0964 | 0.0040 ± 0.0111 [−0.009,0.017] shuf 0.0188 | 0.0118 ± 0.0044 [−0.015,0.032] shuf −0.0011 |
| M | 0.1308 ± 0.0150 [0.112,0.152] shuf −0.0851 | 0.1123 ± 0.0304 [0.095,0.132] shuf 0.0167 | 0.0532 ± 0.0298 [0.028,0.079] shuf −0.0364 |
| A | 0.0547 ± 0.0396 [0.035,0.070] shuf −0.0035 | 0.0786 ± 0.0622 [0.064,0.099] shuf 0.0137 | −0.0013 ± 0.0081 [−0.018,0.018] shuf −0.0005 |

结论：M→V 最强跨域（0.1308）；→V 列三源均为正（V 0.2000 / M 0.1308 / A 0.0547）；A→A（−0.0013）、V→M（0.0040）、V→A（0.0118）CI 含 0，不能宣称正迁移；shuffled 源域对照接近 0 或为负，正迁移不是时间顺序伪迹。

## 3. C4 预注册（新增）

- `C:\Users\25713\Documents\deepseek-harness\default-workspace\paper\C3_PREREG.md`（v1，已于 C3 运行前生成）
- `C:\Users\25713\Documents\deepseek-harness\default-workspace\paper\C4_PREREG.md`（后续扩展预注册；尚未运行 C4 主实验）

## 4. 第一批文档整改落地（按 A 的首批退回项）

- `spark_phys\audio_wave\report_wave.md`：第 4/10/36/97 行按首批意见修改（同比特对照、60 s、211× 限定、单 seed 声明）。
- `spark_phys\latent_r1\REPORT.md`：补 persistence / ridge_action / early_z100 行与口径说明，close 0.885 标注“动作均值可达、非饱和细节恢复”；新 5 轮补 persistence/ridge_action 与 early_z100 因果版。
- `spark_phys\COMPUTE_BUDGET_TABLE.md`：由 `spark_phys\audio_wave\make_budget_table.py` 生成（88 行，含等比特表、冻结 R1 参数量、“需补实验”列与 211× provenance 脚注）。
- `spark_phys\DATASET_MANIFEST.md/json/sha256`：隐私口径改为“内部完整版与论文公开版分离”；新增 `phone_ref_1218_window.jsonl`（16514 行）；修正 multimodal 帧计数；新增 public_release 域与 `release_info`。当前 canonical 2733 个文件 / 6.33 GB。

## 5. 未解决项 / 缺口

1. C2 神经网络组 causal `early_z100` 尚未重训（当前只补了闭式基线）；C2 的等 token 预算只覆盖 B=16，B=8/32 未跑（现有 `c2_camera.py` 支持但未执行）。
2. C2 全部结果仍受 `close` 轮饱和（信息丢失）影响，close R² 不能当作细节恢复成功。
3. 双机位 3D 独立尺度/尺量校验尚未做；`dual_1218f` 串口无 K 事件（只有 I/L/R/P/A/T/S），K 事件同步标定暂不可做；30fps vs 10fps 同步误差约 0.15 s 已在标定中测得。
4. frame-inv（SE(3) 增强 + frame-invariant 指标）最小实验待做；目前只记录了 `paper\IDEAS_reference_frame.md` 的方案。
5. 8 GB GPU 并发最多 2 个 torch 进程；4 个并行会 CUDA OOM/unknown error，后续需串行调度。
