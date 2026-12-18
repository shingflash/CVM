# CVM data 子集

本目录只包含**公开安全的派生/数值数据**。原始摄像头帧/视频、音频、手机原始日志、本地私聊语料、模型权重不在仓库中；完整内部数据的字段与哈希见 `manifest/DATASET_MANIFEST.md`、`manifest/DATASET_MANIFEST.sha256`。

| 目录 | 内容 | 来源/说明 |
|---|---|---|
| `camera_selfex/` | 10 轮 LED→摄像头派生数据：`dataset.npz`（帧级动作/亮度）、`fts.npy`、`meta.json`、`corr_map.npy`、`serial.txt` | 5 旧轮 + 5 新轮；无原始 `frames.npy` |
| `sensor_mechanical/` | label2/label5（及 aux label3）的数值传感器 CSV、标注时间戳；无音频/截图 | 原始音频含隐私，未发布 |
| `multimodal_1218g/` | 双机位 1218g 的标定/轨迹/尺度锚 JSON、NPZ、配对与串口数值 | 无原始 PC/手机 jpg、无房间图像 |
| `m1/` | 灯带在线闭环的标定、控制日志、延迟/看门狗/失败分析 | 已移除原始 `sample_pwm*.png` 相机帧；保留数值与由数值生成的图 |
| `temp_pilot/` | 温湿 pilot 的传感器 CSV/事件/分析图 | 湿手/哈气 pilot；结论以报告为准 |
| `manifest/` | 完整内部数据清单（6 域、2733 文件、约 6.3 GB）与 SHA256 | 字段/隐私边界见 `DATASET_MANIFEST.md`；不代表所有文件都在本仓库 |
| `r1_cv_README.md` | 语言侧私有语料统计与不公开说明 | `chunks.json` 含私聊内容，未发布 |

公开文件哈希：`REPO_MANIFEST.sha256`（由仓库快照生成；如果之后更新文件，请重新生成）。

使用边界请看 `../docs/DATASET_CARD.md` 和 `../docs/PRIVACY.md`。
