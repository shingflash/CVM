# C3 最小跨域迁移管线：预注册协议（v1）

> 冻结日期：2026-12-18。本文件在运行任何 C3 结果之前写定。对象：视觉（V）、力学（M）、音频（A）三域。
> 目的：用最小、可复现的统一接口给出 3×3 迁移矩阵 G(S→T)，并同表报告随机初始化/打乱源域对照、负迁移与 CI。论文定位仍为 small-scale single-hardware prototype，不称 foundation model。

## 1. 统一接口（写死）

- token 率：**10 Hz**（每 token 覆盖 100 ms 原始信号）。
- token 维度：**d = 8**，实数连续向量 `z_t ∈ R^8`。
- 历史窗口：**L = 30 tokens**（3.0 s）；任务：由 `z_{t-29:t}` 预测下一 token `z_{t+1}`（自监督下一 token 预测）。
- 统一 token 化：每个域先把 100 ms 原始块变成固定维特征 `f_t`，再对该域**预训练段**（时间前 60%）拟合通道 z-score + PCA（保留 8 维，各主成分按预训练段方差归一化）。词化器不学习、不接触测试段；三个域最终都输出 `T×8` 的连续 token 序列。
- 共享主干：**因果 TCN**，输入 8 维 token，3 层 Conv1d（hidden=64，kernel=3，dilation=1/2/4，左 padding 因果），ReLU，取最后时间步 64 维；预训练头 `Linear(64→8)` 预测下一 token，与主干联合训练。主干结构/学习率/预算对三域和对所有 S→T 一致。
- 预训练：源域 S 的预训练段（前 60% token）上训练主干+头，最多 60 epoch、Adam lr=1e-3、batch 128、val 取预训练段最后 10% 窗口做 early stop（patience 8）。3 seeds（0/1/2）。
- 探针：冻结预训练主干，在目标域 T 上提特征 `h_t = Backbone(z_{t-29:t})`。目标域按时间切为：**60% 预训练段 / 15% 探针训练 / 10% 探针验证 / 15% 测试**。探针为闭式岭回归 `h_t → z_{t+1}`，α∈{0.01,0.1,1,10,100,1000,10000} 在探针验证段选，测试段报 MSE。每个源-目标对与种子共享同一目标切分与窗口索引。
- 对照：
  - `scratch(T, seed)`：同结构随机初始化主干，冻结后在同一目标探针训练/验证/测试段做同一岭探针。
  - `random_src`：与 scratch 等价的随机初始化对照（同 seed），用来锚定 `MSE_scratch`。
  - `shuffled_S`：源域 token 序列按时间随机置乱后再构建窗口，其他训练预算不变，再做同目标探针。
- 迁移增益：`G(S→T) = 1 − MSE_{S→T} / MSE_scratch(T)`，MSE 为目标域测试段下一 token 预测 MSE（token 已按预训练段归一化；所有域同一口径）。对角线 `S=T` 定义为：源域预训练段先用 T 自己的 60% 段预训练主干，再在 T 的探针段做同口径探针（不接触测试段）。报告 `G` 带符号，负值即负迁移。

## 2. 三域数据与特征（canonical）

- **V 视觉**：`spark_phys/data/selfex_cam_{1930,r2_orig,r3_dist,r4_close,r5_far,1218_orig,1218_r2_orig,1218_r3_orig,1218_r4_orig,1218_r5_orig}_frames.npy`（10 轮，160×120 RGB @30fps）与各轮 `_dataset.npz` 的 P 帧。固定 ROI：`selfex_cam_1930_corr_map.npy` 中 |corr|>0.8（ROI=16914 px，固定 ROI，跨轮不重选）。每个 100 ms token 块取 3 帧（30fps→10Hz），8 维原始特征：`[ROI 块均值, 块内时间标准差, 上/下/左/右半 ROI 均值(4), 末帧−首帧差, 块内空间标准差]`。10 轮按时间顺序拼接成长流（轮间不重叠），再按 60/15/10/15 切分。
- **M 力学**：`spark_phys/data/spark_label2_cycle1.csv` + `spark_label5_cycle.csv` 的传感器流（含 I 六轴 IMU、L 光感 lux/ps、T 温湿，CSV 已有 10 通道统一采样到 100Hz，`train_action.read_cycle` 口径）。每 100 ms 块取 10 个采样点均值 → 10 维原始特征，PCA→8 维 token。两轮按 label2→label5 顺序拼接成长流（缺口保留原时间轴，不插值补造）。
- **A 音频**：`spark_phys/audio_wave/speech_train.wav`（canonical 60 s 单声道 48 kHz 语音，唯一 canonical 音频文件；`speech_test.wav` 不存在，旧 QPSK 合成文件为早期探索不进矩阵）。每 100 ms 块（4800 采样，Hann 窗）取 8 个对数等距频带（80–16000 Hz）的 log 能量（log1p）→ 8 维原始特征，再 PCA→8 维 token。
- 所有原始特征在各自域预训练段（前 60%）上做通道 z-score，再拟合 PCA(8) 并把主成分缩放到单位方差；同一变换应用到探针/测试段。不把测试段任何统计量用于训练或选模。

## 3. 矩阵与统计

- 输出 3×3 `G(S→T)`，行列均为 V/M/A；同时给 `G_shuffled(S→T)`。
- 每个格子报告：3 seeds 的 mean±std（对每 seed 用同 seed scratch 计算 G 后取均值），以及 1000 次对目标测试窗口的配对 bootstrap 95% CI（同一重采样索引用于 S→T 与 scratch，按窗口块 bootstrap）。
- 负迁移如实标注；若 `mean(G_shuffled) ≈ 0` 而 `G` 稳定为正，才把差异归因于源域时序结构。
- 预先停用结论口径：本最小管线只回答「3 域是否存在正迁移、哪一列（目标域）最强、是否有负迁移」；不宣称五域/foundation。C4 的可预测性度量（CKA/有效秩/谱衰减/MI）另行在 `paper/C4_PREREG.md` 冻结，且在 C3 结果产生前不计算。

## 4. 预期输出文件

- `spark_phys/c3/c3_transfer.py`（本协议实现）
- `spark_phys/c3/results_c3_matrix.json`（逐 seed 结果、G 矩阵、shuffled 对照、窗口索引）
- `spark_phys/c3/C3_TRANSFER_REPORT.md`（矩阵表 + CI + 负迁移 + 限制）
