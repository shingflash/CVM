# CVM 数据卡（v0.1，2026-12-18）

## 范围

本仓库只发布**派生数据、数值记录、统计、图和脚本**。完整内部数据（约 6.3 GB、2733 个文件）的字段、来源、路径和 SHA256 见 [`data/manifest/DATASET_MANIFEST.md`](../data/manifest/DATASET_MANIFEST.md)。本卡的“纳入仓库”与“未纳入”共同描述发布边界。

## 域与任务

| 域 | 传感器/信号 | 采样率 | 动作/扰动 | 当前任务状态 | 仓库内数据 |
|---|---|---|---|---|---|
| 视觉 V | PC 摄像头 ROI 亮度/质心 | 30 fps | LED P/S、手遮 | C2、C3 | 10 轮派生数据集/特征/串口（无 frames） |
| 力学 M | ICM20608 加速度/陀螺 | 100 Hz | 12 槽机械动作 | C3 | label2/label5 数值传感器 CSV 与标签（无音频/截图） |
| 光/接近 L | AP3216C ALS/PS/IR | 10 Hz | LED、手 | 数据/分析；未成正式任务 | 随 camera_selfex 串口与传感器 CSV |
| 温湿度 T/H | AHT20 | 1 Hz | 湿手/哈气 | pilot（未定型） | `data/temp_pilot/`（无原始音频/视频） |
| 音频 A | PC 麦克风 + 合成 QPSK | 48 kHz | 播放/发声 | C3 中 underpowered | 仅指标/报告；原始 wav 未公开 |
| 双机位 | PC 30 fps + 手机 ~10 fps | 30/10 fps | LED 轨迹 | 标定/尺度/失效边界 | `data/multimodal_1218g/` 标定与轨迹数值（无 jpg） |
| 在线控制 M1 | 摄像头 + LED PWM | 30 fps / 30 Hz commands | 相机→LED 控制 | 未通过验收 | `data/m1/` 标定、控制日志、失败分析 |
| 文本（附加） | R1-CV 文本块向量 | 块级 | 无动作 | 语言接口与负结果 | 代码/结果 JSON；私人 `chunks.json` 不公开 |

## 划分与协议

- C2 主表：因果 `early_z100` 归一化，10 折 leave-one-round-out；oracle `round_z` 只作上界。
- C3：3 域 3×3，10 Hz token 率、d=8、W/L/探针协议预注册；见 [`paper/reports/C3_PREREG.md`](../paper/reports/C3_PREREG.md)。
- C4：预注册在结果之前冻结，见 [`paper/reports/C4_PREREG.md`](../paper/reports/C4_PREREG.md)。
- C4：预注册在结果之前冻结；144 点、13 候选 vs 8 平凡基线；阴性。
- 双机位 1218g：独立棋盘格内参、固定内参去畸变、尺度锚；具体协议见 `code/multimodal/REPORT_DUAL_1218G_WORLD.md`。

## 隐私与许可

- 原始相机图像/视频、环境/室友音频、手机原始传感器日志、本地私聊文本块**不发布**。公开的是派生特征、数值记录、统计、图与脚本。详见 [`PRIVACY.md`](PRIVACY.md)。
- 代码采用 MIT 许可（见根目录 `LICENSE`）。公开派生数据当前**没有单独的数据许可证**；再分发或用于商业用途前请先与作者确认。引用时请注明本仓库与对应报告。
- 仓库内所有数据仅供研究/复现使用；不得尝试重新识别原始录制中的个人。

## 完整性

- 完整内部数据的清单/哈希：`data/manifest/DATASET_MANIFEST.sha256`。
- 本仓库公开文件的哈希：`data/REPO_MANIFEST.sha256`（随仓库快照生成）。
- 由于私密原始数据、模型权重与私有语料未公开，仓库不能承诺“从零一键复现”全部实验结果；请以 `docs/REPRODUCE.md` 的说明为准。
