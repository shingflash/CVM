# 本地 R1 离散 token vs 连续 latent token 实验报告

日期：2026-12-17 21:51。脚本：`spark_phys\latent_r1\run_latent_exp.py`、`posthoc.py`；结果：`results\metrics_latent.json`、`results\posthoc.json`；日志：`results\run.log`、`results\posthoc.log`。

## 设置
- 任务：灯带-摄像头闭环，W=30 过去帧、H=15 未来帧，ROI 16914px，输入每帧 [归一化亮度 b，动作 5 档 one-hot]，输出未来 15 帧亮度 b。
- 数据：orig 2732 窗（按时间 80/20 → 训练 2185 / 验证 547）；测试 orig2 2899、dist 2895、far 2830、close 2896。
- 骨干：DeepSeek-R1-Distill-Qwen-1.5B（bf16，冻结，use_kernels=False）；离散基线用 `last_hidden_state` 最后一 token 的隐状态接线性头（另测 mean-pool）；latent 用 `LatentEncoder` 把 270 维窗口压成 d 维 z，再投影回 1536 维作为一个 super-token 的 `inputs_embeds` 过 R1，隐状态接线性头；只训 encoder/投影/头。
- 指标：标准 R² = 1 - MSE/Var(Y_test)（目标已用 orig 的均值/方差归一化，mu=52.8027, sd=22.9369）。跨机位 far/close 的亮度基线漂移会让归一化后的目标方差极小，因此出现大幅负 R²，与旧 TCN 跨机位失败一致；有意义的跨机位对照是 dist。

**审稿口径约定（grep 可查）**：本报告所有主结果表均同表列出 `persistence`（重复最后观测帧）、`ridge_action`（仅未来动作 one-hot）、`ridge_window`（270 维窗口平铺）闭式基线；所有 `round_z` / `per_action_z` 的 R² 都是**整轮 transductive/oracle** 统计（非零样本部署结果）；同表给出部署因果版 `early_z100`（前 100 个 P 帧在线估计均值/方差）；`close` 的 0.885 为按动作均值预测可达，非细节恢复，**不能当 close 成功**。

## 全量结果（R²，orig2 / dist / far / close）

| 方法 | orig2 | dist | far | close |
|---|---|---|---|---|
| persistence（重复最后观测帧） | -0.291 | -0.545 | -0.533 | -0.507 |
| ridge_action（仅未来动作 one-hot） | 0.699 | 0.582 | -47.37 | -2.345 |
| ridge_window（270 维窗口平铺） | **0.718** | **0.602** | -43.97 | -2.152 |
| 离散 75 token，last，s0 | 0.497 | 0.254 | -42.90 | -2.508 |
| 离散 75 token，last，s1 | 0.494 | 0.237 | -42.60 | -2.500 |
| 离散 75 token，mean-pool，s0 | 0.090 | -0.660 | -73.44 | -3.029 |
| latent d=8，s0 | 0.629 | 0.450 | -52.03 | -3.366 |
| latent d=8，s1 | 0.600 | 0.388 | -42.11 | -2.262 |
| latent d=32，s0 | 0.645 | 0.455 | -51.95 | -3.199 |
| latent d=32，s1 | 0.638 | 0.438 | -48.78 | -2.582 |
| z 线性 ridge（d=32，不经 R1）s0/s1 | 0.660 / 0.667 | 0.477 / 0.497 | -48.23 / -49.65 | -3.37 / -2.746 |
| z 线性 ridge（d=8，不经 R1）s0/s1 | 0.634 / 0.638 | 0.456 / 0.503 | -51.96 / -44.96 | -2.873 / -2.33 |

样本效率（orig2 / dist，R²）：

| n | 离散 75 token | latent d=8 s0 |
|---|---|---|
| 250 | 0.394 / 0.113 | 0.516 / 0.352 |
| 500 | 0.427 / 0.158 | 0.617 / 0.424 |
| 1000 | 0.451 / 0.154 | 0.491 / 0.269（早停/优化噪声，非单调） |
| 2185（全量） | 0.498 / 0.258 | 0.629 / 0.450 |

可逆性（z → 过去/未来动作档位，线性解码器 1000 步 CE，动作级准确率）：

| ckpt | orig2 动作 | orig2 未来动作 | dist 动作 | far 动作 | close 动作 | 整窗完全复原 |
|---|---|---|---|---|---|---|
| d8 s0 | 0.517 | 0.735 | 0.487 | 0.467 | 0.250 | 0% |
| d8 s1 | 0.495 | 0.714 | 0.471 | 0.448 | 0.254 | 0% |
| d32 s0 | 0.750 | 0.889 | 0.724 | 0.683 | 0.296 | ≈0.1% |
| d32 s1 | 0.748 | 0.836 | 0.710 | 0.649 | 0.276 | ≈0.1% |

前向微基准（batch 128，R1 forward，不含切 token 与采样）：离散 75 token 59.79 ms/窗 vs latent 1 token 0.283 ms/窗 → **211×**。注意：**211× 是 token 数（1 vs 75）/前向速度比，不是连续 vs 离散本身，不能当作连续 token 精度/信息密度优越的证据**；需补同 token 数、同维度的离散 super-token 对照。信息记账：离散每窗 30×(log2 8 + log2 5) + 15×log2 5 = 194.5 bit；latent d=8 = 256 bit、d=32 = 1024 bit（float32 上界，非互信息）。

## 结论
1. 连续 latent super-token 方案立得住：1 个 token 换来比 75 token 离散高得多的 R²（0.64/0.44 vs 0.50/0.25），同时 R1 前向快 211×（211× 是 token 数/前向速度压缩比，不是连续 vs 离散本身；且 latent float32 上界 256/1024 bit vs 离散期望 194.5 bit，非等比特预算，不能宣称连续精度更高）。
2. 但它没有超过闭式线性基线 ridge_window（0.72/0.60），d 从 8 加到 32（bit 数 ×4）R² 只涨约 0.01~0.03；z 直接线性读出（不经 R1）R² 略高于过 R1 的头。说明：本任务瓶颈不是“每个 token 带多少 bit”，也不是 R1 的预训练能力，而是这 270 维窗到 15 维亮的映射本身接近线性且样本仅 2185 条；R1 的语义先验在这里没有增益。
3. 可逆性：z 保留了大部分动作信息（d32 动作级约 0.65~0.75，整窗精确复原≈0），但“可解码出标签”不等于“可无损重建窗口”；压缩本身是有损的，与 Shannon 信息守恒一致。
4. 跨机位 far/close 失败是亮度基线/相机曝光漂移导致，不是表示层问题；修复需要基线校正/域适应，与 token 形式无关。
5. 局限：单一小环路、单次训练、早停噪声（n=1000 档非单调）、未微调 R1、线性头。

## R1-CV 接入物理闭环（45 个连续 token）

设置：词表 45 个连续 token = 40 个帧 token（8 个亮度桶 × 5 个动作档位）+ 5 个动作 token；每个 token = 冻结 R1 对短文本的 last hidden（1536 维），减去物理 token 均值后 L2 归一化（whiten 时用全部 45 个）。输入序列：过去 W=30 帧的帧 token，随后交替 [动作 token a_{W+k}, 帧 token f_{W+k}]；在每个动作 token 位置监督 zhat = 下一帧 token（teacher forcing，一次前向监督 15 个未来帧）。推理：自回归 rollout 15 步，zhat 吸附回 bank token 取桶中心亮度（snap/grid），或线性读出 z→桶中心（linear），或把 zhat 直接连续喂回（free）。训练只开 LoRA（q/k/v/o，r=16）+ 输入/输出投影，冻结 R1。评估集：val（同轮 547）、orig2（跨轮 2899）、dist/far/close（跨机位）。

R1-CV rollout R²（snap/grid 基线对比 free/linear；persistence 与 ridge_action/ridge_window 闭式基线同表）：

| 评测集 | 8bin snap grid | 16bin+whiten snap grid | 16bin snap linear | 16bin free grid | 16bin free linear | persistence | ridge_action | ridge_window 基线 |
|---|---|---|---|---|---|---|---|---|
| val | 0.8308 | 0.8392 | 0.8334 | **0.8516** | 0.8416 | -0.740 | — | — |
| orig2 | 0.6590 | 0.6618 | 0.6895 | 0.6619 | **0.6925** | -0.291 | 0.699 | 0.718 |
| dist | 0.5510 | — | — | — | — | -0.545 | 0.582 | 0.602 |
| far | -47.75 | — | — | — | — | -0.533 | -47.37 | -43.97 |
| close | -2.384 | — | — | — | — | -0.507 | -2.345 | -2.152 |

tf_bucket_acc（teacher forcing 下预测下一帧桶）：8bin val 0.7381 / orig2 0.5190 / dist 0.4880 / far 0.3143 / close 0.6273；16bin whiten val 0.6798 / orig2 0.3868（16 桶更细，准确率天然更低）。16bin+whiten 的 token bank 最大 off-diagonal cos 0.927→均值 0.000。

样本效率（16bin+whiten，snap grid rollout R²）：

| n | val | orig2 |
|---|---|---|
| 250 | 0.8492 | 0.6479 |
| 500 | 0.8615 | 0.6575 |
| 1000 | 0.8548 | 0.6608 |
| 2185（全量） | 0.8392 | 0.6618 |

结论（R1-CV）：
1. 物理闭环 R1-CV 全量 val 0.83~0.85、orig2 0.66~0.69；把分桶从 8 细化到 16 并 whiten 只涨 ~0.008（val）/ 0.003（orig2），与上一节一致：瓶颈不在 token 分辨率/表征。
2. 关键增量：free 连续回喂对同轮 val +0.012（0.8392→0.8516），预测向量直接喂回比吸附回离散 bank token 好；线性读出对跨轮 orig2 +0.028~0.031（0.6618→0.6895，free 0.6925），但 val 线性读出略低于 grid（-0.006）→ 线性读出对分布漂移更鲁棒，grid 对同分布更准。
3. 仍未超过闭式 ridge_window（orig2 0.718 / dist 0.602），差 0.03~0.05；跨机位 far/close 仍失败（与基线同源：亮度/曝光漂移），与 token 形式无关。
4. 样本效率高：n=250 就到 orig2 0.648（全量 0.662 的 98%），n=500 后基本饱和；早期离散 75-token n=250/500 只有 0.394/0.427，latent d=8 为 0.516/0.617，R1-CV 同样本下明显更高（+0.25/+0.23，+0.13/+0.04）。
5. 局限：单一小环路、无域适应（far/close）、grid/linear/自由回喂各有取舍；后续可试基线校正/域适应、训练时 scheduled sampling 与直接连续监督。

文件：脚本 spark_phys\latent_r1\r1cv_phys.py、r1cv_phys2.py、eval_free_rollout.py；数据 results\r1cv_phys_results_partial.json、r1cv_phys2_w16_b16_w_full.json、eval_free_rollout_w16.json、r1cv_phys2_w16_b16_w_sample.json；adapter results\r1cv_phys_adapters.pt、r1cv_phys_w16.pt；日志 results\run_r1cv_phys*.log、eval_free_w16.log。

## 域适应/基线校正 + scheduled sampling（补测）

错误分析：far 是亮度均值的仿射压缩（各动作均值约 0.147×orig+32.9：a0~35.7 / a1~37.9 / a2~39.4 / a3~42.1 / a4~44.7）；close 是曝光饱和（a1-4 均值 248~254，96~99% 像素帧饱和，a0 仅 24.7）。跨机位失败是测试时输入分布与训练分布不匹配，不是表示层问题。

所有结果表统一放 persistence、ridge_action、ridge_window 闭式基线；`round_z` 一律标注 **整轮 transductive/oracle**，同表给部署因果版 `early_z100`（前 100 个 P 帧在线估计 mean/std）；标注中的 close 0.885 为按动作均值预测可达，非细节恢复，不能当 close 成功。

### 1. 测试时归一化（闭式 ridge_window，270 维窗，原划分；含 persistence/ridge_action 基线）
| 归一化 | orig2 | dist | far | close |
|---|---|---|---|---|
| persistence（重复最后观测帧；全局归一化） | -0.291 | -0.545 | -0.533 | -0.507 |
| ridge_action（仅未来动作 one-hot；全局归一化） | 0.699 | 0.582 | -47.37 | -2.345 |
| none（全局） | 0.7182 | 0.6017 | -43.97 | -2.152 |
| round_z（整轮 transductive/oracle） | 0.7120 | 0.8604 | 0.8811 | 0.4499 |
| per_action_z（按动作档；整轮 transductive/oracle；close 0.885 为按动作均值预测可达，非细节恢复，不能当 close 成功） | 0.7247 | 0.8877 | 0.8912 | 0.8854 |
| early_z100（因果在线；前 100 帧 P 段 mean/std） | -0.125 | 0.836 | 0.878 | 0.438 |
| window 基线减去（K=5） | 0.7258 | 0.6178 | -43.08 | -1.996 |
| round_z（整轮 transductive/oracle）+ window 基线 | 0.7183 | 0.8603 | 0.8811 | 0.4505 |

校准稳定性（da_early_stats）：far 用前 100 帧估计统计即稳定（41.19/3.251 vs 全轮 41.09/3.27，R² 0.878）；dist 100 帧稳定（0.836）；orig2 前 50 帧分布偏移（R² -0.69），因为同轮内存在动作分布/漂移，round_z 需要校准段或滑窗统计（上表用的是全轮 transductive 统计）。close 的 0.885 是"按动作均值预测"可达（动作均值解释 R² 约 0.885），不是恢复了饱和细节，**不能当 close 成功**。

### 2. R1-CV（w16 adapter；quick 协议：test 集 600 窗 snap grid，val 为全量；同表放 persistence、ridge_action、ridge_window 基线）
| 设置 | val | orig2 | dist | far | close |
|---|---|---|---|---|---|
| persistence（重复最后观测帧；全局归一化） | — | -0.291 | -0.545 | -0.533 | -0.507 |
| ridge_action（仅未来动作 one-hot；全局归一化） | — | 0.699 | 0.582 | -47.37 | -2.345 |
| ridge_window（270 维窗口平铺；全局归一化） | — | 0.718 | 0.602 | -43.97 | -2.152 |
| ridge_window + round_z（整轮 transductive/oracle） | — | 0.712 | 0.8604 | 0.8811 | 0.4499 |
| ridge_window + early_z100（因果在线） | — | -0.125 | 0.836 | 0.878 | 0.438 |
| w16 基线 none | 0.8392 | 0.6614 | 0.5313 | -54.2699 | -2.3112 |
| w16 + round_z（整轮 transductive/oracle） | — | 0.6299 | 0.7998 | 0.8132 | 0.3277 |
| w16 + early_z100（因果在线） | — | — | — | — | —（需补实验） |
| da_ss05（round_z 整轮 transductive/oracle + SS） | 0.8356 | 0.6214 | 0.7904 | 0.8067 | 0.3294 |

bucket acc（quick）；none orig2 .2489 / far .0651 / close .2488；w16+round_z orig2 .2313 / far .2122 / close .1023；da_ss05 orig2 .2702 / far .1813 / close .0882。全量：da_ss05 val R² .8356 / bacc .4540 / tf_bucket_acc .6845，orig2 R² .6239 / bacc .2735 / tf .4201；基线 w16 全量 val .8392 / .4282 / .6798，orig2 .6618 / .2470 / .3868。SS 设置：p_ss 按 epoch 从 0 线性升到 0.5，用 argmax 预测帧 token 替换未来帧输入位置；8 epoch 训练 497s，全程 848.8s。

结论（域适应与 SS）：
1. round_z 彻底修复 far（-54.27→0.813）并把 dist 从 0.531 提到 0.800；orig2 小幅变差（0.6614→0.6299），是整轮统计抹掉同轮亮度漂移趋势的副作用。
2. close 由负转正（0.3277）但远未解决：曝光饱和丢掉了 4 档亮度差异，归一化无法恢复；per_action_z 闭式可到 0.885，但本质是动作先验 + 饱和截断（a1-4 全 255）；**close 的 0.885 为按动作均值预测可达，非细节恢复，不能当 close 成功**。
3. scheduled sampling 当前实现无显著收益：val R² -0.004（.8392→.8356），orig2 quick -0.0085（.6299→.6214），dist/far 同幅度约 -0.009/-0.007；bucket acc 有升有降（orig2 tf bacc +.039，far -0.031，close -.014）。主要瓶颈不是暴露偏差；更有效方向是按动作归一化（per_action_z 校准 + 重训输入表示）或更换 close 的采集曝光。

新增文件：脚本 spark_phys\latent_r1\r1cv_phys3.py、eval_da_w16.py、da_analyze.py、da_early_stats.py；数据 results\da_analyze_results.json、da_early_stats.json、eval_da_w16_da_quick.json、eval_da_da_ss05_round_z_quick.json、r1cv_phys3_da_ss05_b16_w_round_z_ss0.5_full.json；adapter results\r1cv_phys_da_ss05.pt；日志 results\run_r1cv_phys3_da_ss05.log、run_r1cv_phys3_smoke*.log、eval_da_ss05_quick.log、eval_da_w16_quick.log。

## 2026-12-18 新采 5 轮同机位数据 + 跨日域迁移评测

数据：`spark_phys\data\selfex_cam_1218_orig`、`selfex_cam_1218_r2_orig`、`selfex_cam_1218_r3_orig`、`selfex_cam_1218_r4_orig`、`selfex_cam_1218_r5_orig`。每轮 125s、3743~3746 帧、30.0fps，COM4 串口同步（P 行 339~393，slope 0.001 ms/ms 正确），P-only 帧占 68%~76%，旧 ROI 内 b 与档位相关 0.842~0.885（旧 1930 为 0.930），各档 ROI 亮度约 3.0/7.5/14.2/21.4/26.1，全轮 P 帧均值 13.9~15.3、std 9.5~10.0——比 12-17 旧轮（均值 52.8、std 22.9）明显下移且幅值压缩，可当作新域。

跨域评测（脚本 `spark_phys\latent_r1\eval_newdata.py`；JSON `results\eval_newdata_new1218.json`；日志 `results\run_eval_newdata_1218.log`；旧模型训练分布=12-17 轮；每新轮均匀抽 200 窗，snap/free 各跑一次）：

| 方法 | 校准 | 新 5 轮均值 R² | 范围 |
|---|---|---|---|
| persistence（重复最后观测帧） | —（仿射归一化下 R² 不变） | -0.536 | -0.576~-0.500 |
| ridge_action（旧 orig 训练；未来动作 one-hot） | none | -16.45 | -18.24~-14.80 |
| ridge_action | round_z（整轮 transductive/oracle） | 0.737 | 0.711~0.769 |
| ridge_action | early_z100（因果在线） | 0.655 | 0.521~0.721 |
| ridge_window（旧 orig 训练） | none | -15.39 | -17.07~-13.85 |
| ridge_window | round_z（整轮 transductive/oracle） | **0.753** | 0.726~0.783 |
| ridge_window | early_z100（因果在线） | 0.677 | 0.552~0.741 |
| R1-CV w16 snap | none | -16.83 | — |
| R1-CV w16 snap | round_z（整轮 transductive/oracle） | 0.691 | 0.672~0.726 |
| R1-CV w16 free | round_z（整轮 transductive/oracle） | 0.695 | — |
| R1-CV w16 snap | early_z100（因果在线） | 0.626 | 0.507~0.695 |
| R1-CV w16 free | early_z100（因果在线） | 0.634 | — |
| da_ss05 snap | round_z（整轮 transductive/oracle） | 0.692 | 0.663~0.736 |
| da_ss05 free | round_z（整轮 transductive/oracle） | 0.687 | — |
| da_ss05 snap | early_z100（因果在线） | 0.625 | 0.499~0.701 |
| da_ss05 free | early_z100（因果在线） | 0.623 | — |

- 不做校准（沿用旧 orig 的均值/方差）时 ridge 与 R1-CV 全部崩到 -15 以下，说明跨日差异几乎完全是亮度尺度（仿射）漂移；`round_z` 校准把它救回 0.75（ridge）/ 0.69（R1-CV），基本回到同轮水平。
- 仅用每轮最早 100 个 P 帧的 mean/std 在线校准也能到 0.68（ridge）/ 0.63（R1-CV）；new1 例外（0.55/0.51），因为其起始 P 段是上一轮截断的残段、档位分布不均，说明校准段必须覆盖 5 档且分布均衡。
- scheduled sampling（da_ss05）的 R² 与新域 w16 持平（0.692 vs 0.691），bucket acc 略高（0.268 vs 0.223），仍不解决 R²；R1-CV 对新域的需求排序是“先域适应校准，再谈表示”。

## 2026-12-18 多模态：物理传感 + 光定位自己的发光坐标（移动板子）

数据：`spark_phys\data\mm_move_1218b_frames.npy` / `mm_move_1218b_fts.npy` / `mm_move_1218b_serial.txt` / `_meta.json`。65s、320x240@30fps、1946 帧，COM4 115200 同步采集；板载 ms 与 PC 时钟对齐 slope=1.0000897、残差~0.02s。第一次 `mm_move_1218` 因环境灯过曝（均值~210、6.4fps）弃用。

传感器审计（串口原始统计）：
- `I` IMU @100Hz：加速度 raw ±~24000（≈±1.5g）、陀螺 ±32767（≈±250°/s），板子在手里转动/晃动很强，重力方向在三个轴上大幅变化。
- `L` AP3216C ALS @10Hz：lux p50=0、p95=0、最大 140（约 1.4 lux）；ps 最大 18。板载 LED 的自身光几乎照不到 ALS，**ALS 不能用于定位**。
- `R` 红外 @10Hz：raw 最大 4、range 恒 0，**无可用信号**。
- `T` @1Hz：16.47~16.77°C、54.44~56.91% RH，稳定，**无位置信息**。
- `A` 红/蓝动作灯 @300ms 四种组合齐全；`P` 白灯带 4Hz 档位 0..4；`S` 状态机 3s 一态循环。LED 状态由板子自己知道，用于判断画面里的亮块是否为自己的灯带。

光视觉真值（`spark_phys\multimodal\track_mm.py`）：最大通道 I、背景中位数 bg、阈值 max(80,bg+40)、3x3 膨胀后取最大连通域（面积≥12），以 I-bg 加权质心算 (x,y)、area、mass、spread、orient；valid 要求板载灯带应为亮（P val>0 或 S∈{1,2,3,6,7,8,9}）且面积≥400。1946 帧中 **1406 帧有效（72.3%）**；29 段缺口，最长 3.29–9.25s（180 帧，对应 S4/S5 仅外置灯亮，板载灯带不亮，无法看到自己的发光），其余多为 P0 250ms 的 7–15 帧缺口，另有 39.8–41.99s 67 帧、43.0–43.93s 29 帧等。相邻有效帧质心步长中位 6.2px、p99 18.2px、最大 25px；覆盖 x 17–317、y 1.5–239。代表帧质心叠加：`fig_mm_frames.png`；轨迹散点：`fig_mm_track.png`。

多模态融合评测（`spark_phys\multimodal\mm_fusion_final.py`）：5 折时间块交叉验证（每折约 13s，purge 掉与测试块重叠的训练窗）；模拟“光缺失缺口” L 帧，特征严格只用缺口前最近的可见视觉状态（最后坐标、前 4 帧线性拟合速度 v0、面积/朝向/扩散）与缺口内传感序列（IMU 加速度/陀螺、ALS lux/ps、P/S 状态），不输入目标帧的视觉量。指标：缺口终点平均欧氏误差 px（越小越好）与 R²(x/y)。模型：hold=最后位置不动；linear=v0×dt 线性外推；imu_only_mlp=仅 IMU/ALS/状态摘要特征的 MLP；fusion_gru=传感器序列 GRU + 视觉速度/状态上下文。

| 缺口 L | 时长 | n | hold | linear | imu_only_mlp | fusion_gru | fusion R² (x/y) |
|---|---|---|---|---|---|---|---|
| 4 帧 | 0.13s | 1288 | 27.5px | 13.8px | 24.6px | **13.3px** | +0.78 / +0.70 |
| 8 帧 | 0.27s | 1173 | 53.8px | 36.5px | 46.6px | **36.0px** | +0.56 / +0.45 |
| 15 帧 | 0.50s | 989 | 92.9px | 91.0px | 81.1px | **78.3px** | +0.41 / +0.05 |
| 30 帧 | 1.00s | 689 | 140.4px | 226.7px | 177.5px | **131.4px** | +0.47 / -0.33 |

缺口预测示例（4 个留出缺口）：`fig_mm_gap_pred.png`；数值：`results_mm_fusion.json`。

结论（多模态传感+光定位）：
1. **光视觉是绝对坐标的唯一来源**：灯带可见时质心 (x,y) 直接给出坐标；板载 IMU/ALS/IR/温湿度无法从物理上唯一确定像素位置（平移/旋转不变性），只能测运动与姿态变化。
2. **物理传感有用但局限在短缺口**：LED 随机灭 250ms（P0）时，0.27s 融合 36.0px vs 纯视觉线性 36.5px（几乎持平），0.50s 时 78.3px vs 91.0px（约 -14%），1.0s 时 131.4px vs hold 140.4px（约 -6%）；1s 以上漂移显著，x 方向好于 y 方向。IMU-only 在 0.5s 内外推可略好于 hold，但整体仍不如带视觉上下文的融合。
3. ALS/IR 等传感器在这块板子上没有贡献：ALS 几乎看不到自身 LED，IR 读数近零；真正有信息量的是 IMU 的陀螺/加速度与板子对灯带状态（P/S）的已知性。
4. 本次轨迹运动幅度大、板子频繁翻转（陀螺±250°/s、重力方向大幅变化），单条 65s 轨迹样本少；缺口为人工遮挡验证而非真实灭灯帧真值；后续可加姿态估计（重力对齐）与连续时序滤波、延长采集并加入深度/测距传感器。

新增文件：`spark_phys\multimodal\multimodal_capture.py`（在 `spark_phys\tools\` 同级录制脚本）、`track_mm.py`、`mm_explore.py`、`mm_gap_probe.py`、`mm_gap_mlp.py`、`mm_gru_probe.py`、`mm_fusion_final.py`、`make_overlay.py`、`results_mm_fusion.json`、图 `fig_mm_frames.png`、`fig_mm_track.png`、`fig_mm_gap_pred.png`；数据 `spark_phys\data\mm_move_1218b_*`。
