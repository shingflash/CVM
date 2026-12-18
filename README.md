# CVM — Continuous Vector Models

> **Preprint v1（2026-12-18）。未经同行评审。不是 foundation model 的宣称。**
> 作者：熊万清（Wanqing Xiong），赣东学院（Gandong University）
> 中文预印本：[`paper/CVM_preprint_v1_zh.md`](paper/CVM_preprint_v1_zh.md) · English preprint：[`paper/CVM_preprint_v1_en.md`](paper/CVM_preprint_v1_en.md)
> PDF：[中文](submission/CVM_preprint_v1_zh.pdf) · [English](submission/CVM_preprint_v1_en.pdf)
> GitHub release：[`preprint-v1`](https://github.com/shingflash/CVM/releases/tag/preprint-v1) · 四平台提交包：[`submission/README.md`](submission/README.md)（平台上传需作者本人登录；链接待提交后补）
> 声明：无特定资助；无利益冲突；生成式 AI 工具大量参与代码、分析和写作（详见论文 Declarations）；预印本采用 CC BY 4.0。

CVM 探索一个想法：把模型的 token 从离散词表 id 改为**连续向量**，并让语言与多速率物理传感器信号共享这个接口。仓库记录我们已跑通的接口、物理测试台、受控实验、负结果和没做到的方向。

## 已做到（可复核）

- **R1-CV（语言侧接口原型）**：冻结 DeepSeek-R1-Distill-Qwen-1.5B，文本块 → 1536 维单位向量；只训 LoRA + 输入/输出适配器（8.94 M）。归纳复制任务 **65.8% top-1 vs MLP 1.2%**；连续向量序列上能做 token 级序列计算。但真实文本“下一块预测”未超过 MLP（cos 0.173 vs 0.176），可学习 decoder、通用 AI 基准和语言 NLL 都未改善。
- **Spark 物理测试台与数据**：ST-LINK/RT-Thread STM32F407、WS2812 灯带、PC 摄像头、IMU、AP3216C（ALS/PS/IR）、AHT20、音频；10 轮 LED→摄像头数据、机械/光/温湿/双机位数据。提供 canonical 数据清单、ROI/特征、同步记录和预注册协议。
- **C2 因果动作条件预测**：主表用可在线部署的 `early_z100` 归一化，240 NN runs + 10 ridge folds，LOO。连续 token 可学；等比特比较在 **B=8** 时连续 token 对离散 VQ 有小幅优势（+0.0410，9/10 折，p_t=0.027），B=16 不显著，B=32 持平/略低；**全部 NN 低于闭式 `ridge_window`（0.7149 vs 最好 NN 0.6528）**。
- **C3 最小跨域迁移矩阵**：视觉/力学/音频 3 域 3×3。唯一稳健跨域正迁移是 **M→V**（G=0.1308，3/3 seeds）；音频样本不足；V→M 低于 shuffled。不是 5×5，也不是结构性矩阵。
- **C4 预注册可预测性**：144 点、13 个候选度量 vs 8 个平凡基线；最强 MI_KSG ρ=+0.452，最强平凡基线 `source_data_volume` ρ=+0.414，CI 重叠；CKA 族接近 0。**阴性结果**。
- **双机位 1218g 标定**：两机独立棋盘格内参；固定内参+去畸变、无姿态约束重跑，重投影中位 1.50 px，世界 bbox 17.1×22.0×14.4 cm；三角尺尺度锚短边 **7.230 cm（+1.1%）**，按内参漂移保守使用在 **约 1–2% 量级**。
- **工程资产**：v5/v6/v7 固件（v7 支持 30 Hz 串口在线 LED PWM、1 s 看门狗）、UVC 曝光锁定、标定/控制/延迟/看门狗脚本与数据。

## 没做到 / 还没验证

- **传感器→CV→控制输出的稳定闭环**：M1a 灯带目标跟踪没有通过验收——PC 摄像头内部自动对焦不可由 UVC/DirectShow 关闭，亮度变化会使 ROI/清晰度漂移；**M1b 和机械臂控制没有开始**。没有稳定控制结果，不能声称闭环控制。
- **五域统一基准 / 5×5 迁移矩阵 / 可预测迁移**：温湿、光感还没有正式任务；音频 60 s 仍 underpowered；C4 为阴性。
- **JEPA 式世界模型**：R1-CV/C2 都不是 JEPA；没有 EMA target encoder、防塌缩机制、动作条件潜空间规划。
- **CVM 与 LLM 的语义 token 融合**：包括语义 token 调制到波形、时域卷积/频域融合等想法，均未形式化、未实现、未验证。
- **规模与非平凡正结果**：没有 LLM 基线、没有 scaling；8 GB 单卡无法验证大底座改造。本文不声明 foundation model 或顶刊级贡献。

## 目录

```text
paper/
  CVM_preprint_v1_zh.md    # 中文预印本 v1（含英文摘要）
  CVM_preprint_v1_en.md    # English preprint v1
  make_figures.py          # 生成 figures/
  make_pdfs.py             # Markdown → HTML → PDF（依赖 Edge）
  figures/                 # 论文图
  reports/                 # M1/C1 pilot/预注册等进展报告
submission/
  CVM_preprint_v1_en.pdf   # arXiv / TechRxiv / Preprints.org 可用的英文 PDF
  CVM_preprint_v1_zh.pdf   # ChinaXiv 可用的中文 PDF
  README.md                # 四平台所需信息与提交前检查
  metadata.yml             # 标题/作者/摘要/关键词/分类/许可等可复制字段
  arxiv_endorsement_request.md
code/
  r1_cv/                   # 语言侧 R1-CV、归纳复制、decoder 实验
  latent_r1/               # 连续 latent / R1-CV 物理闭环与基线
  c2/          c3/         # C2 物理预测、C3 迁移、C4 预注册可预测性
  model/ tools/ multimodal/ audio_wave/ firmware/
  results_camera/ ...      # 保留的小结果
data/
  camera_selfex/           # 10 轮 ROI/特征/串口（无原始 frames）
  sensor_mechanical/       # 传感器数值序列与标签（无音频）
  multimodal_1218g/        # 双机位标定/轨迹数值、JSON/NPZ
  m1/                      # 灯带在线闭环尝试（含失败记录）
  temp_pilot/              # 温湿 pilot 数据（对照解读见报告）
  manifest/                # 完整内部数据清单与隐私边界
docs/
  DATASET_CARD.md          # 数据卡、隐私和排除项
  REPRODUCE.md             # 环境与复现说明
  PRIVACY.md               # 数据发布边界
  ROADMAP.md               # 下一步与可证伪假设
  STATUS.md                # 英文/中文状态摘要
```

## 数据与隐私

原始摄像头视频/图片、房间环境、室友语音、手机原始日志和私人聊天文本块**没有**进入仓库：它们含个人隐私，且体积不适合 GitHub。公开仓库只含数值/派生数据、统计、脚本和结果 JSON；完整原始数据的清单、字段和 SHA256 见 [`data/manifest/DATASET_MANIFEST.md`](data/manifest/DATASET_MANIFEST.md)。引用/再分发前请先读 [`docs/PRIVACY.md`](docs/PRIVACY.md) 和 [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md)。

## 复现

见 [`docs/REPRODUCE.md`](docs/REPRODUCE.md)。论文图可用：

```bash
python paper/make_figures.py
```

重新生成预印本 PDF（需要 markdown-it-py 和 Microsoft Edge）：

```bash
python paper/make_pdfs.py
```

很多脚本含原始机器的绝对路径（`C:\Users\25713\...`）、COM 口或摄像头索引；复用时需要替换为本机设置。R1-CV 训练权重和私有语料未放入仓库，完整训练需自备模型和语料。

## 相关仓库

- `spark-phys`：最初的最小 LED→摄像头物理自激励回路与数据/固件：<https://github.com/shingflash/spark-phys>
- 本仓库是 CVM 的更大范围工作台：语言侧 R1-CV、物理侧多域/双机位、负结果与开放路线。

## License

代码采用 MIT（`LICENSE`）。论文预印本采用 **CC BY 4.0**。

---

### English summary

CVM studies **continuous-vector tokens** instead of discrete vocabulary ids for both language and multi-rate physical sensor streams. This repository contains Preprint v1 (Chinese and English), the R1-CV language prototype, the Spark physical testbed, causal/equal-bit experiments, a preregistered (negative) predictability study, a dual-camera calibration estimate (~1–2% scale consistency), and a documented failed first attempt at closed-loop control. It is **not** a foundation model, does not claim predictable cross-domain transfer or a working sensor-to-control loop, and excludes private raw video/audio/chat data. See the paper and `docs/` for the exact claims and limitations.
