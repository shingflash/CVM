# Frame-invariant 最小实验报告（P1 #6）

目标：在现有 camera 闭环 trace 数据上检验「参考系不变表征 + SE(2) 视角增强」能否改善对未见视角条件（dist / close / far）的泛化；与 C2 的 per-round oracle 问题分开归因——本实验所有方法统一使用 causal early_z100（每轮最早 100 个 P 帧估 mu/sd），不使用任何 test 轮全量统计。

脚本：`spark_phys/c2/frame_inv.py`；结果：`spark_phys/c2/results_frame_inv.json`。

设置：
- 训练域：`old_orig` + `old_r2_orig`（orig 条件，2 轮）；测试域：`old_dist`、`old_close`、`old_far`（各 1 轮，未见条件）。
- 模型：与 C2 `cont_float` 相同的 TokenModel（in_dim=270, hidden=256, d=8, 单 token, 77,591 参数）；seeds 0/1；max_epochs=60, patience=8, batch=256, lr=1e-3；CPU 训练。
- 变体：`abs` = early_z100 绝对亮度 trace；`rel` = 以窗口最后观测帧为锚点、观测窗 std 归一，预测未来相对变化；`abs_aug`/`rel_aug` = 对源轮 RGB 帧施加 SE(2) 视角代理增强（±6° 旋转、0.92/1.08 尺度、±8/6px 平移，共 6 个视图，先 warp 再按 ROI 求均值）后加入训练；**这是投影级增强，不是完整 SE(3) 等变网络**。
- 指标：`skill = 1 - MSE(pred, y) / MSE(anchor, y)`（anchor 为重复最后观测亮度的 persistence；对窗口亮度仿射增益/偏移不变）；`r2_norm` 为各自表示空间里的标准 R²。

## 结果（seeds 0/1 均值 ± 标准差）

| 变体 | 训练窗数 | 参数量 | old_dist skill / r2_norm | old_close skill / r2_norm | old_far skill / r2_norm |
|---|---:|---:|---|---|---|
| abs | 4786 | 77,591 | 0.8692 ± 0.0025 / 0.7979 ± 0.0038 | 0.6073 ± 0.0046 / 0.4081 ± 0.0070 | 0.8818 ± 0.0013 / 0.8187 ± 0.0020 |
| rel | 4786 | 77,591 | 0.7929 ± 0.0029 / 0.5479 ± 0.0120 | 0.3909 ± 0.0166 / -0.0546 ± 0.0000 | 0.8219 ± 0.0045 / 0.0797 ± 0.0014 |
| abs_aug | 33502 | 77,591 | 0.8515 ± 0.0018 / 0.7705 ± 0.0028 | 0.6102 ± 0.0054 / 0.4125 ± 0.0081 | 0.8743 ± 0.0010 / 0.8073 ± 0.0015 |
| rel_aug | 33502 | 77,591 | 0.7669 ± 0.0074 / 0.5364 ± 0.0012 | 0.2669 ± 0.0176 / -0.0546 ± 0.0000 | 0.7962 ± 0.0027 / 0.0809 ± 0.0025 |

## 结论（负结果，诚实口径）
- 在这个最小 trace-level 版本中，`rel`（最后观测锚定+窗口归一）没有改善 dist/far 泛化，反而低于 `abs`：dist skill 0.793 vs 0.869、far 0.822 vs 0.882；close 0.391 vs 0.607（close 亮度多处饱和，窗口 scale 接近 0 导致相对表示数值病态，r2_norm 不可用）。
- `abs_aug`（SE(2) 视角代理增强）同样没有改善：dist 0.852 vs 0.869、far 0.874 vs 0.882、close 0.610 vs 0.607（基本持平/略差）；`rel_aug` 进一步低于 `rel`。
- 因此，**仅靠 trace 级锚点归一 + 投影级增强不足以解决跨视角/距离泛化**；本实验不支持「参考系不变表征能改善 dist/far」的假设。这与 C2 的 oracle 问题分开：本实验所有方法均为 causal early_z100，无 oracle 泄漏。
- 限制：我们只有 1D ROI 亮度 trace，无法做真正 SE(3) 等变网络/3D 姿态增强；SE(2) warp 是投影近似，且 warp 后 ROI 均值会受 ROI 位置/遮挡改变，可能引入噪声。真正的 SE(3) 等变需图像级 3D 位姿/几何注释或双机位 3D 轨迹，留作后续。
- 现有双机位/双视角数据支持另一条路径（时间同步+外参标定、重投影误差 1.96px），见 `spark_phys/multimodal/DUAL_3D_SYNC_REPORT.md`。
