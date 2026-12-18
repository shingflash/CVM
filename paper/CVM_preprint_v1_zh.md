# CVM：语言与物理信号的连续向量模型——一个原型、若干负结果与开放路线

**CVM: Continuous Vector Models for Language and Physical Signals — A Prototype, Negative Results, and an Open Agenda**

**熊万清（Wanqing Xiong）** · 赣东学院（Gandong University, Fuzhou, Jiangxi, China） · 2571341282@qq.com

> **Preprint v1（2026-12-18）。未经同行评审，不是期刊录用版本。**
> 本文把“已跑通、已验证的结果”放前面（第一部分），把“没做到、但可能做到的方向”放后面（第二部分）。
> 代码、数据、复现脚本与版本记录：<https://github.com/shingflash/CVM>。

## 摘要

大语言模型（LLM）以离散 token 为基本单位，而物理世界的传感器信号是连续的、多速率的、带动作条件的。CVM（Continuous Vector Model）探索一个简单但代价很高的想法：**让 token 本身就是连续向量，而不是离散词表中的一个 id**，并尝试让语言与物理信号共享这个接口。

本工作完成了两个方向的探索性原型。语言侧，R1-CV 把冻结的 DeepSeek-R1-Distill-Qwen-1.5B 改造成连续向量 I/O 模型：文本块经冻结 R1 编码为 1536 维单位向量，模型直接预测下一块向量，不经过 softmax 词表。物理侧，我们搭建了 Spark（STM32F407）传感器测试台，采集了发光二极管→摄像头、IMU、环境光/接近、温湿度、音频和双机位数据，并完成了因果化归一化、等比特对照、最小跨域迁移矩阵和预注册的可预测性检验。R1-CV 的连续向量接口也被复用到物理闭环（val R² 0.83–0.85、orig2 0.66–0.69），但仍低于闭式 ridge（orig2 0.718）。

结果同时包含正面的接口证据和有约束力的负结果。R1-CV 的归纳复制任务达到 65.8% top-1（同数据 MLP 为 1.2%），说明预训练注意力可以在连续向量序列上执行 token 级计算；但真实文本“下一块预测”没有超过 MLP（cos 0.173 vs 0.176），可学习 decoder 与通用 AI 能力没有改善。物理侧，连续 token 可以学习动作条件预测；但在因果 early_z100 协议下，最好的神经网络 R²（0.6528）低于闭式 ridge_window（0.7149），等比特比较只在 8 bit 预算下显示小幅优势；3×3 迁移矩阵只有机械→视觉（M→V）稳健为正；144 点、预注册的可预测性分析未发现任何表征度量稳定超过数据量等平凡基线。独立内参和尺度锚支持双机位几何标定到约 1–2% 量级，但闭环控制的首轮实验被相机内部自动对焦阻塞，尚未通过稳定目标跟踪验收。

**我们不声明** CVM 已经是基础模型、五域统一基准、可预测迁移、端到端闭环控制或顶刊级结果。本文的价值在于：把“连续向量 token”这个想法拆成可复现的接口、数据、协议与失败记录，并给出下一步能够证伪它的实验路线。

**English abstract.** We explore *Continuous Vector Models* (CVM): models whose units are continuous vectors rather than discrete vocabulary ids, shared by language and multi-rate physical sensor streams. Two prototypes are studied: (i) R1-CV, which turns a frozen DeepSeek-R1-Distill-Qwen-1.5B into a continuous-vector I/O model; and (ii) a Spark-based physical testbed with camera, IMU, ambient light/proximity, temperature/humidity and audio streams. We report both positive interface evidence (continuous-vector induction copying: 65.8% top-1 vs 1.2% for an MLP) and negative evidence: next-chunk language prediction does not beat an MLP, learned decoding and general AI benchmarks do not improve, causal physical prediction is outperformed by closed-form ridge regression, equal-bit continuous tokens only have a small advantage at 8 bits, a minimal 3-domain transfer matrix has only one robust cross-domain edge (M→V), and a preregistered predictability study finds no metric that robustly exceeds trivial baselines. An independent dual-camera calibration provides a ~1–2% metric scale consistency check. The first closed-loop control attempt is blocked by an uncontrollable camera autofocus. We make no claim that CVM is a foundation model or that it already enables predictable transfer or closed-loop control; this preprint is a reproducible record of what has and has not been established.

**关键词**：连续向量；连续 token；JEPA；世界模型；物理交互；传感器；闭环控制；负结果；可复现性。

---

# 第一部分　已经完成并可以复核

## 1 引言

语言模型把词切成离散 token，预测 softmax 词表上的下一个 id。这个接口在文本上极其成功，但面对物理信号时会出现几个问题：信号是连续的、采样率不同、存在相位和噪声；离散化会丢掉时间细节；动作、状态和语言不在同一个表示空间里。

CVM 的问题是：**如果 token 不是离散词表 id，而是连续向量，模型能不能仍完成序列计算、预测和跨模态使用？** 这不是简单地把 embedding 变得更长。关键区别是：在“连续向量模型”中，输入、隐藏表示和输出都允许是连续向量；离散符号只在必要的外围（文本的词表、文档的字符或控制器的命令）出现。

本工作沿着两条线展开：

1. **语言侧 R1-CV**：冻结 R1，把 12-token 文本块编码成 1536 维单位向量；只训练 LoRA 和输入/输出适配器；模型预测下一块向量；用最近邻检索或可学习 decoder 还原文本。它回答“连续向量能否进入一个预训练语言模型的注意力计算”这个问题。
2. **物理侧 Spark 测试台**：用 WS2812 LED 作为可编程动作，摄像头、IMU、ALS/PS、温湿度作为传感器，采集连续信号；做动作条件预测、因果归一化、等比特连续/离散对照、跨域迁移和可预测性检验。它回答“连续 token 在物理信号上能否学、和闭式基线差多少、能否预测跨域迁移”。

此外，我们完成了双机位 1218g 的独立内参标定与绝对尺度一致性检查，并搭建了最小在线控制回路，但控制验收**没有通过**。

本文的组织遵循“做到在前、未做到在后”：第 2–3 节给背景和原理；第 4 节介绍数据与平台；第 5 节列出已经完成并复核的结果；第 6 节列出未完成但可探索的方向；第 7–8 节讨论限制和结论。

### 本文的贡献与不声明事项

- **接口层面的概念验证**：R1-CV 表明，冻结语言模型可以直接接受和输出连续向量，并在适当设计的归纳复制任务上执行 token 级序列计算；同时，下一块语言预测、可学习 decoder 和通用能力实验给出清晰的负结果。
- **可复现的物理数据与协议**：5 个旧轮次 + 5 个新轮次的 LED→摄像头数据，IMU/光感/温湿/音频/双机位数据，calibration、归一化、等比特和预注册协议，以及 6 域 data manifest。
- **一组诚实的负结果**：连续 token 不是“免费”的精度提升；闭式 ridge 在多个任务上更强；跨域正迁移只有一条稳健边；表征几何的表征度量没有被证明能预测跨域增益。
- **工程可行性**：完整记录 LED 在线控制固件、UVC 曝光锁定、看门狗与失败原因，使后续控制实验可以直接复用或修正。
- **不声明**：CVM 是 foundation model，五域实验已完成，连续 token 全面优于离散 token / ridge，迁移增益可预测，或已实现机械闭环控制。以上任何一条都没有被本文数据支持。

## 2 背景与相关工作

**JEPA 与潜空间预测.** LeCun 提出的 Joint Embedding Predictive Architecture（JEPA）主张在表示空间做预测，而不是重建像素或生成离散 token；联合嵌入预测架构使用目标编码器与预测器，并需要防止表示塌缩。I-JEPA 把该想法用于图像表示学习，V-JEPA/V-JEPA 2 扩展到视频，并尝试把预测世界模型用于规划。JEPA 与本工作的精神一致：都对“在连续表示空间里预测”感兴趣。但本工作**不是 JEPA**：R1-CV 使用固定目标编码器（冻结 R1）的 MSE 预测，没有 EMA target encoder，也没有 JEPA 的防塌缩机制；把它称为 JEPA 会误导读者。

**世界模型与连续信号模型.** World Models、Dreamer 等把环境压缩为潜变量，在潜空间中学习动力学，并在潜空间规划。与我们更接近的是把多速率传感器信号统一成连续 token 的尝试。工业与生理信号的基础模型（如 FISHER 的采样率建模、B[FM]^2 的连续时间建模）说明多速率和连续性是信号基础模型必须正视的问题。

**离散 token、连续 token 与信息论.** 离散 VQ / RVQ 能稳定训练自回归模型，但会引入量化瓶颈。连续 token / latent token 避免离散化，却可能向均值塌缩、需要学习 decoder，且不能自动获得“更高信息密度”。本文的等比特比较（同一 bit 预算下连续量化 token 与离散 VQ）就是针对这一点做的受控对照。本文也继承了 CKA 等表征相似度分析作为可预测性候选，但实验结果是阴性的。

**相关工作与本文关系.** R1-CV 的语言侧经验、物理侧的因果归一化、等比特对照和最小迁移矩阵共同构成一个“先测量再下结论”的小规模工作。我们有意不把某一篇外部论文的结论当成自己的结果；所有未验证的联系只放在开放问题中。

## 3 CVM 的基本原理

![CVM 连续向量接口示意](figures/fig1_cvm_concept.png)

*图 1. CVM 的接口示意：语言侧 R1-CV 与物理侧的连续向量/动作条件预测。当前两条线仍是分开验证的，语言侧尚未接入物理预测器。*

### 3.1 连续向量 token

令一个模态的输入窗口为 x_t（例如 1 秒图像 ROI、30 帧亮度、12-token 文本块、100 Hz IMU 窗口）。编码器 E_θ 把它映射为连续向量：

> z_t = E_θ(x_t) ∈ R^d，通常 L2 归一化为 ||z_t|| = 1。

一个序列由 z_1, ..., z_T 组成；预测器 F_φ 接收历史（以及可选的动作 a_t），预测未来向量：

> ẑ_{t+1} = F_φ(z_{≤t}, a_{≤t})。

解码器 D_ψ（可以是检索 bank、线性读出或可学习神经网络）把 ẑ 映射回文本块、传感器值或控制命令。关键在于：**模型内部不需要经过离散词表的 softmax**。这并不意味着连续 token 自动优于离散 token；它只是把瓶颈从“词表”移到了“编码器/预测器/解码器”。

### 3.2 语言侧的 R1-CV

文本块用冻结的 R1 编码，取最后隐藏层最后位置，减去训练集均值并做单位归一化，得到 1536 维 z。R1-CV 在 R1 的 q/k/v/o 上加入 LoRA r=16，并加入输入/输出适配器，输出 ẑ。训练目标为 MSE(ẑ, z)（单位向量下等价于 2(1−cos)）。文本只在两端出现：入口是文本→向量，出口是向量→文本（本文主要用最近邻 bank 和一个小型可学习 decoder 两种方式）。

这与“给 LLM 加一个软提示”不同：R1-CV 的接口替换了 token 的离散身份，预测目标是连续向量；而 soft prompt 只是添加额外上下文。它仍是 LLM 骨架，因为注意力仍然是预训练的 R1；这也是为什么它可能受益于预训练，也可能受语言先验限制。

### 3.3 物理侧：动作条件预测与归一化

Spark 物理回路的任务是：给过去一段亮度/动作历史，以及已知的未来动作序列，预测未来 0.5 秒（15 帧）的亮度。形式化为：

> ẑ_{t+h} = F_φ(z_{≤t}, a_{≤t+h})。

这里的动作是已知的 LED 档位序列，因此不是控制策略，只是“动作条件的世界模型”训练。要变成控制输出，还需要一个策略/规划器在给定目标时选择动作——这正是第二部分的内容。

**归一化是跨轮/跨机位的核心混淆变量。** 我们比较了三种统计：
- `round_z`：用整段/整轮数据估计均值和方差；它是 transductive/oracle，不能在线部署；
- `per_action_z`：按动作档位估计统计；
- `early_z100`：只用每轮最早的 100 个 P 帧估计均值和方差，是因果、可在线部署的协议。

主结果必须报告 `early_z100`；`round_z` 只能作为上界。等比特比较明确区分连续量化 token（B bit 预算）与离散 VQ token（相同 B bit 预算），同时记录 `discrete_super_b16` 等非同容量基线的高参数配置，避免偷换预算。

### 3.4 评价纪律

- 用 leave-one-round-out（LOO）与多 seed 表示跨轮变化；不能只看单 seed。
- 预注册先于结果：C3/C4 的协议在结果前写入 `paper/` 并在仓库保留。
- 所有负结果都保留：不把失败改为“不可行”，也不把 `round_z` 的结果写成部署结果。
- 基线必须包含 persistence、闭式 ridge、无动作/打乱动作对照；没有这些，连续 token 的“提升”不能成立。

## 4 物理测试台与数据

### 4.1 硬件

- **开发板**：星火一号 / STM32F407-RT-Spark，RT-Thread；板载 ICM20608 IMU、AP3216C（ALS/PS/IR）、AHT20（温湿度）；WS2812 灯环 19 颗 + 外接 30 颗。
- **执行器**：LED 档位（P，0–4）与颜色状态（S），可由采集脚本/在线命令控制；控制实验使用 v7 固件加入的 `P,<0..255>` 在线 PWM。
- **外部传感器**：USB 摄像头（PC，30 fps，手动曝光；后续 1218g 增加手机摄像头 ~10 fps），PC 麦克风（48 kHz）。
- **同步**：串口与摄像头帧时间戳都在同一台 PC 上记录；串口包括 IMU/ALS/PS/T/H/LED 状态。

### 4.2 数据与隐私

`data/` 中包含本次公开的派生数据（10 轮 camera ROI/特征/序列化、串口传感器记录、双机位标定 JSON/NPZ、M1/温湿 pilot 记录等）；完整原始文件与隐私字段见 `data/manifest/DATASET_MANIFEST.md`。**原始摄像头视频、房间画面、室友语音、手机原始日志以及本地私聊文本块**不进入公开仓库：它们含环境与个人隐私，且体积超过 GitHub 的实际限制。我们保留了字段说明、统计与哈希，以便在合规条件下复现。

| 域 | 硬件/信号 | 采样率 | 动作/干扰 | 当前状态 |
|---|---|---|---|---|
| 视觉（V） | PC 摄像头 ROI 亮度/质心 | 30 fps | LED P/S 状态、手遮 | 10 轮数据；C2/C3 使用 |
| 力学（M） | ICM20608 加速度/陀螺 | 100 Hz | 12 槽协议动作 | label2/label5；C3 使用 |
| 光/接近（L） | AP3216C ALS/PS/IR | 10 Hz | LED、手 | 已采集；板载 ALS 对自身灯带几乎无响应 |
| 温湿度（T/H） | AHT20 | 1 Hz | 湿手、哈气 | pilot 有信号，正式任务未完成 |
| 音频（A） | PC 麦克风 + 耳机/蜂鸣器 | 48 kHz | 播放/合成音 | 60 s 语音 + 合成 QPSK；样本不足 |
| 文本（附加） | R1-CV 文本块向量 | chunk 级 | 无动作 | 2400 chunks；私有语料不公开 |

**一个重要的观察**：板载 ALS 对自身 LED 档位无响应（lux 相关 −0.018），IR raw 最大 4、range 恒 0。这说明“本体光感”不能替代外部摄像头；物理多模态闭环需要外部传感器，而不是把已有数据里的弱通道当作有效信号。

## 5 已得到的结果

### 5.1 R1-CV：连续向量文本接口

R1-CV 的总可训练参数为 8.94 M（LoRA 4.36 M + 适配器 4.72 M，约 1.54 B 基座的 0.58%）。两个语言任务：

| 任务 | 指标 | R1-CV | 同数据 MLP | 读法 |
|---|---|---:|---:|---|
| 归纳复制（W=8，找重复向量并复制后继） | top-1 文本命中 | **65.8%** | 1.2% | 预训练注意力能在连续向量序列上做 token 级序列计算 |
| 真实聊天下一块预测 | val cos | 0.173 | 0.176 | 没有胜出；语义预测仍弱 |
| 真实聊天下一块预测 | top-1 检索 | 0 | 0 | 480 个验证窗口的小样本效应，但不应藏起来 |

同一批实验还显示：原 R1 的 held-out NLL 4.526 → R1-CV 4.761（ppl 92.4 → 116.9）；MMLU/C-Eval/ARC/HellaSwag 都在 25% 随机线附近，没有通用能力提升。可学习 decoder 试验中，Stage A（真实向量重建）token 准确率约 8.1%、整块完全命中 0.8%；接入 R1-CV 输出的 Stage B/C 更差（token 准确率约 4%，top-1 为 0）。

**结论**：连续向量接口是可行的， R1 的注意力确实可以处理连续向量序列；但“接口可训练”不等于“语义能力提高”。R1-CV 目前是一个接口层概念验证，不是可用的连续向量语言模型。

![R1-CV 归纳复制与下一块预测](figures/fig2_r1cv_results.png)

*图 2. R1-CV 的语言结果：归纳复制 top-1 与真实聊天下一块预测余弦。*

**R1-CV 在物理闭环上的复用**：同一套连续向量 I/O 也被接回摄像头→LED 的物理回路。词表由 45 个连续 token 组成（40 个帧 token：8 个亮度桶 × 5 个动作档位，加上 5 个动作 token），每个 token 是冻结 R1 对短文本的 last hidden、去均值并 L2 归一化；输入过去 W=30 帧，交替输入动作 token 与帧 token，在动作 token 位置监督下一帧 token，推理时自回归 rollout 15 步。结果：验证 R² 0.8308–0.8516，orig2 R² 0.6590–0.6925；闭式 ridge_window 的 orig2 为 0.718，因此 R1-CV 仍未超过 ridge；dist 约 0.55（ridge 0.602），far/close 因亮度/曝光分布漂移失败。样本效率方面，n=250 的 orig2 已达 0.648（全量 0.662），高于同预算的早期离散 75-token（0.394）和 latent d=8（0.516）。这支持“连续向量接口有样本效率信号”，但不支持“它已经是控制器”或“它超过了最佳闭式基线”。

### 5.2 因果动作条件物理预测（C2）

主表使用 `early_z100`（因果、可在线部署），240 个 NN runs + 10 个 ridge fold，全部为 10 折 LOO；`round_z` 的 oracle 表仅作为上界。结果（test R²）：

| group | bits/token | tokens | mean R² | cross-fold sd |
|---|---:|---:|---:|---:|
| cont_float | 256 | 1 | 0.6528 | 0.2212 |
| cont_quant_b8 | 8 | 1 | 0.5043 | 0.2600 |
| cont_quant_b16 | 16 | 1 | 0.6130 | 0.2082 |
| cont_quant_b32 | 32 | 1 | 0.6379 | 0.2156 |
| discrete_vq_b8 | 8 | 1 | 0.4633 | 0.2170 |
| discrete_vq_b16 | 16 | 2 | 0.5935 | 0.2586 |
| discrete_vq_b32 | 32 | 4 | 0.6439 | 0.2130 |
| discrete_super_b16 | 16 | 1 | 0.5040 | 0.1954 |
| ridge_window | 8640 | 0 | **0.7149** | 0.1506 |

等比特配对折统计（每折先平均 3 seeds，再跨 10 折配对）：B=8 连续−VQ = **+0.0410**（9/10 正，p_t=0.0270）；B=16 = **+0.0194**（6/10，p_t=0.3326）；B=32 = **−0.0060**（3/10，p_t=0.1140）。动作消融只在 oracle 上完成：不看动作/打乱动作时 R² 降到约 0.16–0.19；因果版 NN 的 no_action/shuffle 仍未跑完，不能拿 oracle 消融冒充因果消融。

**结论**：连续 token 可以学（cont_float 0.6528），但在这个任务上：
- 低比特预算下对离散 VQ 有小幅优势（B=8），B=16 不显著，B=32 不再占优；
- 所有 NN 组都低于闭式 `ridge_window`（0.7149）；
- 这更接近“动作→亮度”的平滑线性映射，闭式线性模型占优，而不是“神经网络越复杂越好”。

![C2 因果主表](figures/fig3_c2_causal_results.png)

*图 3. C2 因果 early_z100 主表；所有神经网络组均低于 ridge_window。*

### 5.3 最小 3 域跨域迁移矩阵（C3）

统一 token 率 10 Hz、d=8、历史 L=30、共享因果 TCN；G(S→T)=1−MSE_{S→T}/MSE_scratch。3×3 矩阵（seed mean）：

| 源 \ 目标 | → V | → M | → A |
|---|---:|---:|---:|
| V | 0.2000 | 0.0040 | 0.0118 |
| M | **0.1308** | 0.1123 | 0.0532 |
| A | 0.0547 | 0.0786 | −0.0013 |

只有 M→V 为稳健的跨域正迁移（3/3 seeds，seed 范围 0.1175–0.1517，测试窗口 n=1874）；V→M 甚至低于 shuffled 源域对照（0.0040 < 0.0188）；音频预训练段仅 330 窗口、测试仅 60 窗口，A→A 失败（−0.0013），A→V/A→M 各有 1/3 seed 为负，属于 underpowered。V→V/M→M 是同域基线，不是跨域迁移。**不能称为“五域结构性迁移矩阵”，更不是 5×5。**

![C3 最小迁移矩阵](figures/fig4_c3_transfer_matrix.png)

*图 4. 最小三域迁移矩阵；只有 M→V 稳健。*

### 5.4 预注册跨域可预测性检验（C4）

144 个设置-种子点（6 设置 × 3 seeds × 9 有序域对；d=16 不可行，A 域部分设置缺少 probe 窗口），13 个预注册候选度量与 8 个平凡基线。主结果：

- 最强候选 **MI_KSG：Spearman ρ=+0.452**；最强平凡基线 **source_data_volume：ρ=+0.414**；两者 bootstrap 95% CI 大幅重叠，点估计差约 0.038。
- CKA_lin / CKA_top8 / CKA_raw 的 ρ 分别约 +0.036 / +0.067 / +0.015，预注册的“表征相似度预测迁移”假设没有得到支持。
- 数据量（source_data_volume）本身显著（p=0.0018，q=0.0072），说明域对之间的数据量是主要混淆。
- 按预注册口径，没有候选度量能在留出域对排序上稳定超过所有平凡基线。

**结论**：这是阴性结果。我们不事后挑选指标、不把 CKA 的失败归因于“调参不够”；它说明在这份数据和设置下，“用无标签表征几何预测迁移增益”没有成立。

![C4 可预测性](figures/fig5_c4_predictability.png)

*图 5. C4 预注册可预测性检验：候选度量与平凡基线的 |Spearman ρ|。*

### 5.5 双机位 1218g 标定与物理失效边界

这是方法/数据资产，不属于 CVM 的核心语言/迁移主张，但它是“物理闭环”的必要前提：

- 两机独立棋盘格内参（PC 200 视图，RMS 0.293 px；手机 436 视图，RMS 0.368 px；主点固定、k3=0）；
- 固定内参、去畸变、无姿态约束重跑 1218g：重投影中位 1.50 px；R[2,2]=−0.0384；世界轨迹 bbox 17.1×22.0×14.4 cm；
- 三角尺短边尺度锚 7.230 cm（已知 7.15 cm，+1.1%）；按 PC 内参分半漂移传播后，尺度一致性按约 **1–2% 量级**保守使用，不声称更好；
- close/far 轮暴露了相机饱和与远距离动态范围压缩：close 轮的 96–99% 像素饱和，far 轮亮度动态范围被压缩，所有模型 R² 显著下降。它们是物理失效边界，不是模型“再调参”就能克服的。

![1218g 世界轨迹](figures/fig6_dual_1218g_world_track.png)

*图 6. 双机位 1218g 世界轨迹（208 个内点对）；原始图像与房间环境不公开。*

### 5.6 结果汇总

| 主张 | 证据 | 状态 |
|---|---|---|
| 连续向量接口可训练 | R1-CV；归纳复制 65.8% vs 1.2% | ✅ 接口/机制层面成立 |
| 连续向量序列能做 token 级计算 | 归纳复制任务 | ✅ 小任务上成立 |
| R1-CV 接口可复用到物理闭环 | val 0.83–0.85、orig2 0.66–0.69；样本效率信号 | ⚠️ 有信号但低于 ridge |
| 连续 token 比离散 token 更好 | 等比特仅 8 bit 有小幅优势 | ⚠️ 条件性/有限 |
| 连续 token 超过闭式 ridge | C2：0.6528 vs 0.7149 | ❌ 未成立 |
| 五域统一基准 | 只有 V/M/A 有可用任务 | ❌ 未成立 |
| 结构性迁移矩阵 | 只有 M→V 稳健 | ❌ 未成立 |
| 迁移增益可由表征度量预测 | C4 预注册阴性 | ❌ 未成立 |
| 双机位绝对尺度 | 独立内参 + 尺度锚 ≈1–2% | ✅ 方法层面成立，有限制 |
| 传感器→CV→控制闭环 | M1 未通过；无机械臂 | ❌ 未成立 |
| CVM 是 foundation model | 无 LLM/scale 对照 | ❌ 不声明 |

---

# 第二部分　没有做到、但可能做到的方向

## 6 开放问题与下一步

### 6.1 闭环控制与机械臂

**未做到什么**：M1a（LED 目标亮度闭环）没有通过“稳定跟踪”验收；M1b（连续向量控制器对比）没有开始；没有机械臂控制实验。M1 的工程结果包括：v7 固件支持 30 Hz `P,<0..255>` 在线命令、1 s 看门狗；UVC 曝光锁定后静态帧间标准差降到约 0.05–0.11 gray；命令回显中位约 20–25 ms，PWM 阶跃后首帧响应约 33 ms，看门狗约 1.05–1.07 s。但相机内部自动对焦无法通过 UVC/DirectShow 关闭，亮度变化会改变清晰度与 ROI 统计，导致目标阶跃在下行段卡死或失稳。因此不能用现有数据声称控制闭环成立。

**可能做到什么**：换一只固定焦或支持手动对焦的 USB 摄像头后，M1a 的稳定跟踪与延迟测试可以直接复跑；灯带闭环稳定后，再加入 MeArm 或单舵机做慢速挡/接球。真正需要验证的假设是：**在相同数据、相同执行器和相同任务下，连续向量策略/世界模型相对 PID、视觉伺服、ridge、离散 token 策略是否能产生可重复的控制优势**。评价指标应是成功率、跟踪误差、延迟、对干扰的恢复时间，而不是下一帧 R²。

### 6.2 温湿度域的初步信号

按现有 pilot：**哈气**在两次重复中分别产生约 +3.64 / +3.80 %RH 的峰（峰值在动作后约 9–11 s）；**湿手正对 AHT20（U8）**的 60 s 测试出现 +1.14 %RH、+0.18 g/m³（约 7σ/4σ），但只有 1 次重复；此前“手罩在板上方”的阴性结果已确认是手位未对准，不作结论。要成为 C1 的有效温湿域，至少需要统一动作的 3/3 次重复、同轮干手/空场对照、按轮切分、和 persistence/ridge/连续 token 的对比。这是一个低成本、可能补上第四域的方向，但现在还不属于已成立结果。

### 6.3 五域与 5×5 迁移矩阵

当前真正有可用任务的只有视觉、力学、音频；音频 60 s 仍 underpowered；光感缺少对自身 LED 的响应；温湿还没有正式任务。要到“五域统一基准”，需要：
- 温湿：正式动作协议与 ≥5 轮重复；
- 光感：手机屏/台灯/遮挡等可控刺激，或明确把光感改定义为“外部光源/相机通量”；
- 音频：至少 10–30 分钟受控数据；
- 统一 token 率、d、动作语义、预算和统计；
- 在完成之前，不写“五域”“5×5”“结构性迁移矩阵”。

### 6.4 JEPA 式连续向量世界模型

当前 R1-CV 不是 JEPA；C2 的 predictor 也是小模型/岭回归级别。一个明确可做的下一步是：用 EMA target encoder 与 stop-gradient 训练动作条件的潜空间预测器，避免塌缩，并在同一物理测试台上与 C2 的 brightness MSE 模型和 ridge 比较。评价不能只看重建，而应看：
- 线性探针下的状态/动作信息；
- 长 horizon 的 rollout 稳定性；
- 小样本/跨设备泛化；
- 作为控制世界模型时的规划性能。

### 6.5 CVM 与 LLM 的语义 token 融合

这是尚未形式化、但可以试验的假设：LLM 的语义 token 与传感器连续向量如何在同一个模型里工作？一条标准路径是把传感器 token 投影为 LLM 的 soft tokens / cross-attention 条件；另一条是本工作曾讨论过的、尚未实现的“语义条件卷积/频域融合”设想：用语义 token embedding 学一个调制器，生成时域核，再与传感器波形卷积，得到新的融合 token。其合理性、因果性、信息损失和与 cross-attention/FiLM 的对比都还没有被证明；在把它写进论文之前，需要先定义算子（谁与谁卷、谁是核、时间顺序如何）、避免卷积的对称性掩盖“我的动作造成的变化”，并和简单基线比较。我们不把它作为本文的结果。

### 6.6 规模、语言能力与算力

R1-CV 只有一个小基座的 LoRA；下一块预测、可学习 decoder 和通用能力都没有过关。继续推进需要：更大的基座、更多语料/指令数据、更好的 decoder（例如用冻结 lm_head/embedding 训练连续→词表投影）、以及严格的同规模离散 token 对照。当前 8 GB 单卡无法验证“用 DeepSeek-V4.1-Flash 改成连续向量模型”这样的规模假设；这一问题在本地无法靠调参解决。

### 6.7 可证伪的下一步清单

| 假设 | 最小实验 | 失败判据 |
|---|---|---|
| H1：连续向量控制器优于经典/离散基线 | 更换手动对焦相机，在灯带或单舵机上做闭环对比 | 在任何任务/扰动下均不优于 PID/ridge/离散 token |
| H2：湿手/哈气能形成稳定温湿任务 | 3 次统一动作重复 + 对照 + LOO | 3 次无同号响应，或不能超过 persistence |
| H3：JEPA 式潜预测比显式状态预测更稳健 | 同一数据上 EMA-target JEPA vs C2/ridge | 无样本效率/泛化/规划优势 |
| H4：语义 token 与传感器波形的条件卷积有用 | 与 cross-attention/FiLM 同等预算对比 | 无稳定增量，或不可因果部署 |

## 7 讨论、限制与伦理

- **规模**：单台 Spark、单机位/双机位摄像头、单卡 RTX 4060 Laptop 8 GB；n=1 硬件；大部分结果 3 seeds（个别 legacy 结果单 seed 已标明）。这些结果不足以支撑“基础模型/大模型”。
- **数据**：私人语音、视频、房间和聊天数据不可公开；公开仓库只包含派生数据/数值/图表。数据访问与隐私的边界需要长期维护。
- **方法**：R1-CV 是接口原型而非完整的连续向量语言模型；C2/C3/C4 是小规模受控实验；C4 是预注册阴性；1218g 只验证约 1–2% 尺度一致性，不验证坐标轴的全独立真值。
- **负面结果的价值**：等比特、因果归一化、闭式 ridge、平凡基线、预注册指标——这些约束让“连续 token 更好”“可预测迁移”这样的口号不能生存。一个负结果如果能让后续研究少走一年弯路，就有价值。
- **不使用**未验证的引用与夸大表述：本文不把 JEPA 当作已实现，不把 R1-CV 的接口可行性写成通用智能，不把 1218g 的 1% 写成亚厘米绝对精度。
- **伦理**：原始视频/音频包含宿舍和室友；未授权不发布。AI 辅助与数据采集按会场/平台政策披露。

## 8 结论

CVM 是一个值得继续研究的方向，但本工作只完成了它的前端和部分受控验证：连续向量接口在语言上可训练，在连续向量序列上能做 token 级计算；物理信号上连续 token 可以学习动作条件预测，但在当前任务中输给闭式 ridge，等比特优势有限，跨域迁移和可预测性均未得到强证据；真正的传感器→CV→控制闭环还没有通过验收。把这些结果、代码、数据边界和失败原因公开，比把未完成的故事包装成“基础模型”更有用。

---

# 声明

- **资助**：本研究未获得特定资助。
- **利益冲突**：作者声明无利益冲突。
- **AI 使用**：生成式 AI 工具被大量用于代码实现、数据分析和论文起草；作者负责研究方向和物理实验，审查结果，并对全部内容的准确性与完整性负责。AI 工具不是作者，也不承担责任。
- **许可证**：本预印本采用 CC BY 4.0。

# 复现与代码组织

- **论文图**：`python paper/make_figures.py`（matplotlib；读取 `data/multimodal_1218g/dual_1218g_world_track_final.npz` 与 `code/c3/results_c4_prediction.json`）。
- **语言侧 R1-CV**：`code/r1_cv/`（`r1_cv.py`、`r1_cv_induction.py`、`decoder_exp.py`、`REPORT.md`、结果 JSON）；私聊语料块 `chunks.json` 因隐私不公开。
- **物理侧 C2**：`code/c2/`（`C2_CAMERA_REPORT.md`、`results_c2_camera_early_z100.json`、`c2_paired_stats.json`）。
- **C3/C4**：`code/c3/`（`C3_TRANSFER_REPORT.md`、`C4_PREDICTABILITY_REPORT.md`、`results_c4_prediction.json`、`c4_metrics.py`）。
- **物理数据**：`data/camera_selfex/`、`data/sensor_mechanical/`、`data/multimodal_1218g/`、`data/m1/`、`data/temp_pilot/`、`data/manifest/`。
- **测试台固件/工具**：`code/firmware/`、`code/tools/`；固件 v5/v6/v7 及说明保留。
- **说明**：很多脚本含本机绝对路径（`C:\Users\25713\...`），复用时需替换路径/COM 口/摄像头索引；完整原始数据的发布边界由 `data/manifest/DATASET_MANIFEST.md` 定义。

## 参考文献（Preprint v1）

1. Y. LeCun. *A Path Towards Autonomous Machine Intelligence*. 2022.
2. M. Assran et al. *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*. CVPR 2023.
3. Q. Bardes et al. *V-JEPA: Latent Video Prediction for Visual Representation Learning*. 2024. arXiv:2404.13501.
4. M. Assran et al. *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*. 2025. arXiv:2506.09985.
5. D. Ha, J. Schmidhuber. *World Models*. 2018. arXiv:1803.10122.
6. DeepSeek-AI. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. 2025. arXiv:2501.12948.
7. DeepSeek-AI. *DeepSeek-R1-Distill-Qwen-1.5B*（模型权重）.
8. S. Kornblith et al. *Similarity of Neural Network Representations Revisited*. ICML 2019.
9. FISHER: *arXiv:2507.16696*（多采样率工业信号基础模型，据内部文献笔记核对）。
10. B[FM]^2: *arXiv:2606.20812*（EEG 连续时间流匹配模型，据内部文献笔记核对）。

> 本文为 Preprint v1；以上引用中的预印本条目仍需在正式投稿前按最终 venue 格式逐项核对。未核实的网络说法不进入参考文献。
