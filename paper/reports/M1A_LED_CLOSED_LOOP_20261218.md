# M1a：Spark 灯带在线闭环——当前状态（2026-12-18）

> **状态：未通过 M1a 的“稳定目标跟踪”验收；硬件阻塞于 PC 相机的内部自动对焦。**
> 曝光未锁定的问题已解决；用户确认没有第二台可替换的 USB 摄像头，按现状收尾。
> 手遮扰动尚未做（任务单 §3.3 允许后补），当前优先级低于相机阻塞。
>
> **旧稿已归档，不得作为 M1b 对照**：`paper/M1A_LED_CLOSED_LOOP_20261218_AUTOEXPOSURE_DRAFT.md`。  
> 旧数据是在 OpenCV 曝光设置未真正锁定时采集的，曝光问题已确认；旧目标/阶跃数据继续暂缓采用。

## 已完成并可复核

- **v7 固件**：保留 I/L/T/R，`PING`/`P,<0..255>`/`P,<ms>,<level>`，1 s 看门狗，`#WDOG` 输出；启动全灭。后加“同档位重复 `P` 不重复刷新 LED”的优化，解决 30 Hz 同档位刷新导致的相机亮度抖动。板子当前仍是 v7。
- **串口/看门狗链路**：30 Hz 命令、回显和 P 回显时间戳均可用；此前测得命令发送→回显中位 20–25 ms、PWM 阶跃后首帧变化中位约 33 ms；停发后 `#WDOG` 约 1052 ms 出现、相机约 1072 ms 看到熄灯、恢复命令约 62 ms 看到复亮。上述时间测试是在旧相机曝光设置下完成的，串口/循环时间应不受自动曝光影响，但**没有在 UVC 锁定曝光后重跑**。
- **UVC 曝光锁定**：安装 `duvc-ctl`；`m1_led_common.py` 改为打开相机后用 DirectShow/UVC 设置 `exposure=-9`、`gain=0`、`white_balance=4600`，并确认读回为 **Manual**。OpenCV 的 `CAP_PROP_EXPOSURE` 在该 MSMF 路径上并不可靠。
- **曝光锁定后的静态测试**：`m1cal_uvc9_1218_2235`（0–255 粗扫）和 `m1fine_uvc9_1218_2305`（0–20 逐档）显示帧间标准差约 **0.05–0.11 gray**，比之前的自动曝光状态稳定得多；但亮度对 PWM 的响应本身存在非单调/滞后，不能当作平滑线性对象。
- 控制/采集脚本、UVC 锁定代码、标定/阶跃/延迟/看门狗数据、报告草稿均已落盘（见下）。

## 阻塞：内部自动对焦不可控

- 该 USB2.0 HD UVC WebCam 在 UVC/DirectShow 里只暴露 `exposure`、`digital_zoom`、视频处理属性；读取或设置 `focus` 都返回 **unsupported**（`focus_supported=False`）。OpenCV 的 `CAP_PROP_AUTOFOCUS`/`CAP_PROP_FOCUS` 同样不可用。
- 曝光锁定后仍看到与焦点状态一致的变化：同一 PWM=8 的两帧在部分复测中 ROI 均值/锐度会随之前亮度历史变化（曾出现 ROI 约 79.5 与 100–101；在保存的两帧里 ROI 均值都约 79.2，但 ROI Laplacian 锐度从 **246 降到 227**）。控制目标时，80/100 阶跃的下行段也出现过卡在 P7、ROI 96.8（目标 80）的情况。
- 结论：这是相机侧不可由软件锁定的对焦行为。按照当前硬件，M1a 的“目标亮度阶跃/扰动下稳定跟踪、无持续振荡”不能成立。

## 曝光锁定后的目标阶跃尝试

使用的控制器：静态反查前馈 + P/PI、5 帧中值、PWM 死区；静态表为逐档细扫。尝试记录：
- `m1step_uvc9_1218_2245`：粗静态表 + PI，低目标段出现 PWM 量化极限环。
- `m1step_uvc9_fineP_1218_2315`：细静态表 + P，80/100 段曾达到约 0.2–1.2 gray RMSE，但 60 的下行段落在 P3，ROI 约 72（静态 P3 约 54.5），整轮不合格。
- `m1step_uvc9_80_100_1218_2340`：80/100 窗口仍有下行段卡在 P7、ROI 96.8，整轮不合格。

因此 **M1a 没有一条完整 5 段序列同时满足“全部进入 ±5%、最后 4 s RMSE 可接受、无持续振荡”**，不能作为 M1b 的稳定基线。

## 未完成 / 下一步

1. **M1a 稳定跟踪未完成**：需要在更换为支持手动对焦或固定焦的相机后重跑；或者确认该相机有厂商软件/硬件方式关闭内部自动对焦。当前这台相机无法在不改硬件的情况下通过验收。
2. **手遮扰动未做**：任务单允许后补；在相机阻塞解除前不投入。
3. **M1b 未开始**：连续向量/CV 控制器的对比依赖稳定的 M1a 测量链。
4. 如果换相机，需要更新 `spark_phys/tools/m1_led_common.py` 里的相机构建（当前按 `device_name="USB2.0 HD UVC WebCam"` 选 UVC 设备）和曝光值，再重跑同一套脚本。

## 产物与数据

- 固件：`C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\firmware\`（v7 源码、ELF/BIN、`M1_V7_NOTES.md`）
- 脚本：`C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\tools\`  
  `m1_led_common.py`（已加 UVC 锁）、`m1_led_calibrate.py`、`m1_led_control.py`、`m1_led_latency_watchdog.py`、`m1_step_analyze.py`、`m1_io_analyze.py`
- 旧（自动曝光）报告归档：`C:\Users\25713\Documents\deepseek-harness\default-workspace\paper\M1A_LED_CLOSED_LOOP_20261218_AUTOEXPOSURE_DRAFT.md`
- UVC 锁定相关数据：  
  `spark_phys/data/m1cal_uvc9_1218_2235/`（粗静态标定）、  
  `spark_phys/data/m1fine_uvc9_1218_2305/`（0–20 逐档标定与细扫描结果）、  
  `spark_phys/data/m1step_uvc9_*`（各轮失败/部分通过记录）。
- 旧相机/自动曝光数据：`spark_phys/data/m1cal_1218_2140/`、`m1step_final2_1218_2225/`、`m1lat_1218_2205/`、`m1wdog_1218_2210/`，仅作历史草稿，不作 M1b 对照。
