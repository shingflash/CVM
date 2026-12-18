# C2 相机闭环：等 token 预算 / LOO / 动作消融

- oracle runs: 390（round_z，transductive/oracle，作上界）；causal runs: 250（early_z100：240 个 NN runs（8 组 × 3 seeds × 10 折）+ 10 个确定性 ridge_window folds；每轮最早 100 个 P 帧估 mu/sd，可在线部署）；W=30 H=15；test = leave-one-round-out over 10 rounds；old_dist = 跨机位 dist 轮。
- 数值为 test R²（所有窗口）；每组给出 3 个 seed 的 seed-mean 的均值±标准差；ridge 为确定性闭式解。
- 主张口径：连续 token 只是「可替代离散 token 做闭环预测（压缩比/样本效率优势）」的候选，闭式 ridge_window 仍更高；不写「优于离散」。
- 不确定性口径：cross-fold sd 是每折先对 3 seeds 取均值后跨 10 折的标准差；std(seed) 是 seed 间标准差（量级很小），不能当作跨折/窗口不确定度。
- 基线 persistence (重复最后观测帧) 10 轮 mean = -0.5186 (std 0.0885); ridge_action (未来动作 one-hot 75 维) 10 轮 LOO mean = 0.7378 (std 0.1343)。

## 主表：因果校准（early_z100；NN 与闭式基线同口径）

| group | bits/token | tokens | params | mean R² | cross-fold sd | std(seed) | old_dist | orig fold mean | old_close | old_far | new5 mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cont_float | 256 | 1 | 77591 | 0.6528 | 0.2212 | 0.0126 | 0.7881 | 0.6334 | 0.4508 | 0.8549 | 0.7005 |
| cont_quant_b8 | 8 | 1 | 77591 | 0.5043 | 0.2600 | 0.0024 | 0.6590 | 0.4798 | 0.3175 | 0.7087 | 0.5689 |
| cont_quant_b16 | 16 | 1 | 77591 | 0.6130 | 0.2082 | 0.0031 | 0.7395 | 0.6020 | 0.3695 | 0.8063 | 0.6630 |
| cont_quant_b32 | 32 | 1 | 77591 | 0.6379 | 0.2156 | 0.0114 | 0.7792 | 0.6213 | 0.4204 | 0.8306 | 0.6880 |
| discrete_vq_b8 | 8 | 1 | 79639 | 0.4633 | 0.2170 | 0.0193 | 0.5622 | 0.4418 | 0.2985 | 0.6798 | 0.5182 |
| discrete_vq_b16 | 16 | 2 | 81687 | 0.5935 | 0.2586 | 0.0170 | 0.7541 | 0.5741 | 0.3707 | 0.7917 | 0.6614 |
| discrete_vq_b32 | 32 | 4 | 85783 | 0.6439 | 0.2130 | 0.0089 | 0.7807 | 0.6304 | 0.4109 | 0.8347 | 0.6922 |
| discrete_super_b16 | 16 | 1 | 601879 | 0.5040 | 0.1954 | 0.0142 | 0.6487 | 0.4910 | 0.3016 | 0.6523 | 0.5482 |
| ridge_window | 8640 | 0 | 4065 | 0.7149 | 0.1506 | 0.0000 | 0.8742 | 0.7012 | 0.4756 | 0.8906 | 0.7154 |

注：NN 主表 = 8 组 × 3 seeds × 10 折 LOO（240 runs），ridge_window 为确定性闭式基线 10 折（共 250 runs）；`discrete_super_b16` 是 K=65536 码本、601,879 参数（同 16 bit、更高参数量，**不是等容量基线**）；ridge_window 是非 token 闭式基线。

## 配对折统计与 B=8/32 等比特对照（paired fold stats）

每条先按折（LOO test round）对 3 个 seed 取均值，再跨 10 折配对；`fold_sd` 是配对折差的标准差，n_pos/n 是 10 折中 (A - B) 为正的折数；p_t 为配对 t 检验双侧 p（仅描述 10 折，不作总体推断）。

| A - B | mean diff | fold sd | n_pos / n | p_t | 说明 |
|---|---:|---:|---:|---:|---|
| cont_quant_b8 - discrete_vq_b8 | +0.0410 | 0.0492 | 9 / 10 | 0.0270 | 配对折均值（seed 先平均） |
| cont_quant_b16 - discrete_vq_b16 | +0.0194 | 0.0600 | 6 / 10 | 0.3326 | 配对折均值（seed 先平均） |
| cont_quant_b32 - discrete_vq_b32 | -0.0060 | 0.0108 | 3 / 10 | 0.1140 | 配对折均值（seed 先平均） |
| cont_quant_b16 - discrete_super_b16 | +0.1090 | 0.0233 | 10 / 10 | 0.0000 | 配对折均值（seed 先平均） |
| cont_float - ridge_window | -0.0621 | 0.1060 | 1 / 10 | 0.0967 | 配对折均值（seed 先平均） |
| cont_quant_b16 - ridge_window | -0.1019 | 0.0889 | 0 / 10 | 0.0055 | 配对折均值（seed 先平均） |
| cont_float - cont_quant_b16 | +0.0398 | 0.0255 | 9 / 10 | 0.0008 | 配对折均值（seed 先平均） |
| discrete_super_b16 - discrete_vq_b16 | -0.0896 | 0.0673 | 1 / 10 | 0.0023 | 配对折均值（seed 先平均） |

等比特对照：B=8 看 `cont_quant_b8 - discrete_vq_b8`，B=16 看 `cont_quant_b16 - discrete_vq_b16`，B=32 看 `cont_quant_b32 - discrete_vq_b32`；`discrete_super_b16` 为同 16 bit、更高参数基线（K=65536）。
## oracle 上界（round_z，transductive；仅作上界）

| group | bits/token | tokens | params | mean R² | cross-fold sd | std(seed) | old_dist | orig fold mean | old_close | old_far | new5 mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cont_float | 256 | 1 | 77591 | 0.7548 | 0.1025 | 0.0030 | 0.8505 | 0.7621 | 0.5036 | 0.8592 | 0.7432 |
| cont_quant_b16 | 16 | 1 | 77591 | 0.7299 | 0.0982 | 0.0021 | 0.8250 | 0.7345 | 0.4957 | 0.8368 | 0.7169 |
| discrete_vq_b16 | 16 | 2 | 81687 | 0.7203 | 0.1000 | 0.0021 | 0.8141 | 0.7274 | 0.4762 | 0.8210 | 0.7116 |
| discrete_super_b16 | 16 | 1 | 601879 | 0.6653 | 0.0992 | 0.0025 | 0.7640 | 0.6715 | 0.4226 | 0.7663 | 0.6577 |
| ridge_window | 8640 | 0 | 4065 | 0.7722 | 0.1119 | 0.0000 | 0.8687 | 0.7815 | 0.4960 | 0.8874 | 0.7620 |

## 因果校准基线（early_z100；每轮只用最早 100 个 P 帧估计 mu/sd，可在线部署）

| group | action | mean R² | std(fold) | old_dist | orig fold mean | old_close | old_far | new5 mean |
|---|---|---|---|---|---|---|---|---|
| persistence | future | -0.5186 | 0.0885 | -0.5452 | -0.5143 | -0.5070 | -0.5335 | -0.5363 |
| ridge_action | future | 0.5551 | 0.4189 | 0.8155 | 0.4942 | 0.3825 | 0.8930 | 0.6357 |
| ridge_window | future | 0.7149 | 0.1506 | 0.8742 | 0.7012 | 0.4756 | 0.8906 | 0.7154 |
| ridge_window | no_action | 0.0834 | 0.1757 | 0.1506 | 0.0562 | 0.1255 | 0.1641 | 0.1385 |
| ridge_window | shuffle | 0.1426 | 0.0643 | 0.1845 | 0.1342 | 0.1128 | 0.1901 | 0.1593 |

## 动作消融（12 组：5 模型组 × 3 动作）

（本节为 oracle round_z 口径；early_z100 的 NN 只跑了 future 主表，no_action/shuffle 因果版 **需补实验**。）
| group | future mean | no_action mean | shuffle mean | no_action seed std | shuffle seed std |
|---|---|---|---|---|---|
| cont_float | 0.7548 | 0.1941 | 0.1679 | 0.0024 | 0.0044 |
| cont_quant_b16 | 0.7299 | 0.1847 | 0.1605 | 0.0007 | 0.0017 |
| discrete_vq_b16 | 0.7203 | 0.1884 | 0.1612 | 0.0036 | 0.0039 |
| discrete_super_b16 | 0.6653 | 0.1864 | 0.1574 | 0.0011 | 0.0039 |
| ridge_window | 0.7722 | 0.1931 | 0.1890 | 0.0000 | 0.0000 |

## 每折明细（future，seed-mean；因果 early_z100）

| group | old_orig | old_r2_orig | old_dist | old_close | old_far | new_orig | new_r2_orig | new_r3_orig | new_r4_orig | new_r5_orig |
|---|---|---|---|---|---|---|---|---|---|---|
| cont_float | 0.8228 | 0.1086 | 0.7881 | 0.4508 | 0.8549 | 0.6870 | 0.7177 | 0.6602 | 0.7428 | 0.6948 |
| cont_quant_b8 | 0.6809 | -0.1672 | 0.6590 | 0.3175 | 0.7087 | 0.5445 | 0.5685 | 0.5325 | 0.6185 | 0.5808 |
| cont_quant_b16 | 0.7714 | 0.1280 | 0.7395 | 0.3695 | 0.8063 | 0.6335 | 0.6819 | 0.6280 | 0.7093 | 0.6622 |
| cont_quant_b32 | 0.7932 | 0.1161 | 0.7792 | 0.4204 | 0.8306 | 0.6611 | 0.7050 | 0.6509 | 0.7377 | 0.6851 |
| discrete_vq_b8 | 0.5912 | -0.0895 | 0.5622 | 0.2985 | 0.6798 | 0.5066 | 0.4939 | 0.4987 | 0.5591 | 0.5326 |
| discrete_vq_b16 | 0.7725 | -0.0607 | 0.7541 | 0.3707 | 0.7917 | 0.6417 | 0.6794 | 0.6215 | 0.7040 | 0.6605 |
| discrete_vq_b32 | 0.8135 | 0.1386 | 0.7807 | 0.4109 | 0.8347 | 0.6763 | 0.7086 | 0.6612 | 0.7320 | 0.6827 |
| discrete_super_b16 | 0.6613 | 0.0346 | 0.6487 | 0.3016 | 0.6523 | 0.5297 | 0.5774 | 0.5009 | 0.5871 | 0.5460 |
| ridge_window | 0.8690 | 0.4625 | 0.8742 | 0.4756 | 0.8906 | 0.7349 | 0.7086 | 0.6732 | 0.7449 | 0.7157 |
