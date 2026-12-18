# -*- coding: utf-8 -*-
p = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\multimodal\REPORT_MM.md"
sec = """

## 同平面固定手机参考系定位（12-18，mm_coplanar_1218b）

- 数据：`spark_phys\\data\\mm_coplanar_1218b_*`，1789 帧 / 59.8 s / 30 fps；手机固定（传感器页正常写入），板子在手机屏幕同一平面内移动；手机屏幕仅在画面左下露出顶部。
- 手机屏幕锚点（截图双蓝按钮 → 摄像头蓝条相似变换）：比例 s=0.06304 cam px / screen px、旋转 1.03 度，cm/px=0.1028；手机屏幕物理 7.00x15.50 cm；屏幕中心在摄像头坐标 (98.59,282.8)（画面外下方），算得屏幕四角 [[65.9,206.6],[134.0,207.8],[131.3,359.0],[63.2,357.8]]。
- 板子大灯带检测：时间中值图差分 + 低色度(<=30)+高饱和(imax>=220)+连通域面积>=800；避开固定 RGB 鼠标/反光点与彩色小状态灯（chroma 高）。可靠跟踪 810/1789 帧（45.3%），其余帧灯带熄灭/暗淡/被遮挡。
- 以手机屏幕中心为原点的同平面坐标（x 向右、y 向上，cm）：x 分位 [4.10, 6.30, 8.03, 8.61, 9.15, 13.27, 14.98]；y 分位 [-10.34, -9.43, -8.68, -8.43, -8.16, -6.72, -5.92]；径向 [7.21,10.04,11.49,12.15,12.60,15.07,16.65]。相邻帧步长中位 0.11 cm、90% 0.76 cm、99% 2.87 cm；板子位于手机屏幕上方偏右约 (8.6, -8.4) cm 附近，x 方向 4~15 cm，y 方向 -10~-6 cm。
- 输出：`coplanar2_mm_coplanar_1218b_results.json`（手机几何）、`coplanar4_mm_coplanar_1218b_track.npz`、`coplanar4_mm_coplanar_1218b_results.json`、`coplanar4_mm_coplanar_1218b_overlay.png`。脚本：`coplanar_analyze2.py`、`coplanar_track2.py`。
- 注意：坐标基于“板子与手机同平面”假设；灯带质心取饱和亮斑质心（有 bloom 中心偏差）；手机离摄像头较远，尺度误差数%；灯带熄灭/低档帧无直接观测，未做外推。
"""
with open(p, "a", encoding="utf-8") as f:
    f.write(sec)
print("appended")
