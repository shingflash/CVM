# 复现说明

工作环境（原始实验）：Windows 11 + Python 3.12（原机 `D:\venvs\yolo\Scripts\python.exe`）+ numpy/scipy/opencv/torch/transformers/matplotlib/pyserial；RT-Thread Studio / PlatformIO + ST-Link SWD；Spark STM32F407-RT-Spark；PC USB 摄像头；手机浏览器摄像头页面。

## 1. 论文图

在仓库根目录运行：

```bash
python paper/make_figures.py
```

依赖：numpy、matplotlib。输入：
- `data/multimodal_1218g/dual_1218g_world_track_final.npz`
- `code/c3/results_c4_prediction.json`

输出：`paper/figures/*.png`。

## 1b. 预印本 PDF

```bash
python paper/make_pdfs.py
```

需要 `markdown-it-py` 与 Microsoft Edge（Windows）。脚本把
`paper/CVM_preprint_v1_en.md` / `paper/CVM_preprint_v1_zh.md` 转成 HTML，再由
Edge 无头模式打印到 `submission/CVM_preprint_v1_en.pdf` /
`submission/CVM_preprint_v1_zh.pdf`。中间产物在 `submission/_build/`（不上传）。

## 2. C2 / C3 / C4

- C2 结果与分析：`code/c2/C2_CAMERA_REPORT.md`、`results_c2_camera_early_z100.json`、`summary_c2_camera.json`；脚本 `c2_analyze.py`、`c2_paired_stats.py`。
- C3：`code/c3/C3_TRANSFER_REPORT.md`、`results_c3_matrix.json`、`results_c3_seed_stats.json`；脚本 `c3_transfer.py`、`c3_seed_stats.py`。
- C4：`code/c3/C4_PREDICTABILITY_REPORT.md`、`results_c4_prediction.json`；脚本 `c4_metrics.py`、`c4_report.py`。
- 这些脚本的 `BASE`/`DATA` 常量指向原始工作目录。若在本仓库复跑，请改成：
  - C2/C3/C4 需要的派生数据：`data/camera_selfex/`、`data/sensor_mechanical/`；完整 C3/C4 的训练缓存/私有数据需按 `data/manifest/DATASET_MANIFEST.md` 自行准备。
  - 原始数据不含在本仓库中的部分（视频帧、音频、手机原始日志、私聊语料）无法重新生成自仓库内文件。

## 3. R1-CV（语言侧）

- 脚本：`code/r1_cv/r1_cv.py`、`r1_cv_induction.py`、`decoder_exp.py`、`check_orig_vs_lora.py`、`eval_benches.py`。
- 模型：`DeepSeek-R1-Distill-Qwen-1.5B`（本地权重路径不在仓库内）。
- 语料：`lconv_messages.jsonl` 为本地私人聊天记录，**未公开**；`chunks.json` 也未进入仓库。因此语言侧无法只凭本仓库完全复现训练，但可复现代码、模型结构和结果检查。
- 权重/适配器（`.pt`）文件未进入仓库（体积与来源数据限制）；结果 JSON 与报告在 `code/r1_cv/`。

## 4. 物理测试台与硬件

- 固件：`code/firmware/`（`main_v5_strip_p.c`、`main_v6_thpilot.c`、`main_v7_ledcmd.c`、对应 ELF/BIN 与说明）。烧录参见 `code/firmware/README.md` 与 M1 报告。
- M1 在线控制：`code/tools/m1_led_common.py`、`m1_led_calibrate.py`、`m1_led_control.py`、`m1_led_latency_watchdog.py`、`m1_step_analyze.py`、`m1_io_analyze.py`。M1 数据在 `data/m1/`；最终状态见 `paper/reports/M1A_LED_CLOSED_LOOP_20261218.md`。
- 原始相机帧、音频、手机原始日志不含在仓库；早期 M1 的 `sample_pwm*.png` 原始画面已排除。

## 5. 双机位 1218g

- 标定/轨迹数值：`data/multimodal_1218g/`（intrinsics、dual_1218g_track/pairs、world_track_final、scale anchor JSON）。
- 报告：`code/multimodal/REPORT_DUAL_1218G_WORLD.md`；脚本 `dual_1218g_3d.py`、`dual_1218g_recalib_indep.py`、`anchor_1218g_scale.py` 等。
- 原始 PC/手机图像与采集目录未进入仓库；重投影/轨迹检查需要原始帧与标定图像。

## 6. 环境注意

- 很多脚本硬编码了本机绝对路径、COM 口（如 `COM4`）、摄像头索引或 `192.168.137.237:5555` / ADB 设备号；请按你的环境替换。仓库中没有 API key 或登录凭据。
- 本仓库不代表已完成从零复现：未公开的原始数据、模型权重与私有语料会导致部分脚本无法直接运行。所有可公开的派生数据、结果、配置与代码已尽量保留。
