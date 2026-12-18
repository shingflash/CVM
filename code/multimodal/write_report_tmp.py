import json, io
BASE=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
sec = """
## 2026-12-18 多模态：物理传感 + 光定位自己的发光坐标（移动板子）

数据：`spark_phys\\data\\mm_move_1218b_frames.npy` / `mm_move_1218b_fts.npy` / `mm_move_1218b_serial.txt` / `_meta.json`。65s、320x240@30fps、1946 帧，COM4 115200 同步采集；板载 ms 与 PC 时钟对齐 slope=1.0000897、残差~0.02s。第一次 `mm_move_1218` 因环境灯过曝（均值~210、6.4fps）弃用。

传感器审计（串口原始统计）：
- `I` IMU @100Hz：加速度 raw ±~24000（≈±1.5g）、陀螺 ±32767（≈±250°/s），板子在手里转动/晃动很强，重力方向在三个轴上大幅变化。
- `L` AP3216C ALS @10Hz：lux p50=0、p95=0、最大 140（约 1.4 lux）；ps 最大 18。板载 LED 的自身光几乎照不到 ALS，**ALS 不能用于定位**。
- `R` 红外 @10Hz：raw 最大 4、range 恒 0，**无可用信号**。
- `T` @1Hz：16.47~16.77°C、54.44~56.91% RH，稳定，**无位置信息**。
- `A` 红/蓝动作灯 @300ms 四种组合齐全；`P` 白灯带 4Hz 档位 0..4；`S` 状态机 3s 一态循环。LED 状态由板子自己知道，用于判断画面里的亮块是否为自己的灯带。

光视觉真值（`spark_phys\\multimodal\\track_mm.py`）：最大通道 I、背景中位数 bg、阈值 max(80,bg+40)、3x3 膨胀后取最大连通域（面积≥12），以 I-bg 加权质心算 (x,y)、area、mass、spread、orient；valid 要求板载灯带应为亮（P val>0 或 S∈{1,2,3,6,7,8,9}）且面积≥400。1946 帧中 **1406 帧有效（72.3%）**；29 段缺口，最长 3.29–9.25s（180 帧，对应 S4/S5 仅外置灯亮，板载灯带不亮，无法看到自己的发光），其余多为 P0 250ms 的 7–15 帧缺口，另有 39.8–41.99s 67 帧、43.0–43.93s 29 帧等。相邻有效帧质心步长中位 6.2px、p99 18.2px、最大 25px；覆盖 x 17–317、y 1.5–239。代表帧质心叠加：`fig_mm_frames.png`；轨迹散点：`fig_mm_track.png`。

多模态融合评测（`spark_phys\\multimodal\\mm_fusion_final.py`）：5 折时间块交叉验证（每折约 13s，purge 掉与测试块重叠的训练窗）；模拟“光缺失缺口” L 帧，特征严格只用缺口前最近的可见视觉状态（最后坐标、前 4 帧线性拟合速度 v0、面积/朝向/扩散）与缺口内传感序列（IMU 加速度/陀螺、ALS lux/ps、P/S 状态），不输入目标帧的视觉量。指标：缺口终点平均欧氏误差 px（越小越好）与 R²(x/y)。模型：hold=最后位置不动；linear=v0×dt 线性外推；imu_only_mlp=仅 IMU/ALS/状态摘要特征的 MLP；fusion_gru=传感器序列 GRU + 视觉速度/状态上下文。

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

新增文件：`spark_phys\\multimodal\\multimodal_capture.py`（在 `spark_phys\\tools\\` 同级录制脚本）、`track_mm.py`、`mm_explore.py`、`mm_gap_probe.py`、`mm_gap_mlp.py`、`mm_gru_probe.py`、`mm_fusion_final.py`、`make_overlay.py`、`results_mm_fusion.json`、图 `fig_mm_frames.png`、`fig_mm_track.png`、`fig_mm_gap_pred.png`；数据 `spark_phys\\data\\mm_move_1218b_*`。
"""
# fix path typo note: multimodal_capture.py is in spark_phys/tools
main=r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\latent_r1\REPORT.md"
old=open(main,encoding="utf-8").read()
if "多模态：物理传感 + 光定位" not in old:
    open(main,"w",encoding="utf-8").write(old.rstrip()+"\n"+sec)
open(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\REPORT_MM.md","w",encoding="utf-8").write(sec.strip()+"\n")
open(r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\latent_r1\REPORT.md",encoding="utf-8").read()
print("report updated", len(sec))
