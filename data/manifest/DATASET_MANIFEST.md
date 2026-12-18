# spark_phys Canonical 数据集 Manifest

生成：`spark_phys/tools/build_manifest.py`；canonical 文件 2733 个；总大小 6.33 GB。完整逐文件 sha256 见 `DATASET_MANIFEST.sha256` / `DATASET_MANIFEST.json`。

发布/隐私说明：数据为本地实验采集，原始视频/音频/手机传感器文件含房间与室友声音等隐私。**canonical_internal 全部文件仅本地/内部使用；public_release 只发布 ROI/特征/统计/脚本**（见下节两张表）。外部 `r1_cv/bench_data.json` 仅 eval-only。

## Table 1. 逐域 canonical 数据总表

| 域 | 文件与数量 | 时长/样本数 | 采样率 | 通道 | 动作/标签 | 切分 | Canonical |
|---|---|---|---|---|---|---|---|
| **camera_selfex** | 60 个（10 轮 × frames/fts/serial/meta/dataset/corr_map） | 10 轮，每轮 125–130 s，3743–3896 帧（约 21.4 min） | 相机 30 fps；串口 IMU 100 Hz、ALS 10 Hz、温湿 1 Hz、P 4 Hz、A 3.33 Hz、S 3 s/态 | 相机 ROI 亮度 b（由 160×120/320×240 帧算 ROI 16914 px）；IMU 7 通道、ALS(lux,ps)、温湿、P 档位 0..4、A 红/蓝、S 状态 | P 白灯档位 0..4（4 Hz）；A 红蓝灯动作；S 状态机；b 为 ROI 归一化亮度 | 同机位：orig 窗 2732（时间 80/20 = 训练 2185/验证 547），测试 orig2/dist/far/close；12-18 新 5 轮作跨日测试域 | yes（canonical camera closed-loop；cam_test/webcam/cam_serial23 排除） |
| **multimodal_light_sensor** | capture 元数据/串口/tracking 文件 + PC 1795 帧（1795 张 jpg + pc_fts.npy，共 1796 文件）+ 手机 779 帧（779 张 jpg + frames.jsonl，共 780 文件） | mm_move_1218b 64.8 s/1946 帧；5 个 ambient 条件各约 60 s/1795–1796 帧；move_amb_near 64.8 s/1946 帧；ref_phone 59.2 s/1771 帧；coplanar_b 59.8 s/1789 帧；双机位 59.7 s（PC 1795 帧 30 fps；手机 779 帧 ~10.1 fps） | 相机 30 fps（240×320 或 PC 640×480/手机 640×854）；串口 v5: I 100 Hz, L 10 Hz, R 10 Hz, P 4 Hz, A 300 ms, S 状态, T 1 Hz；手机传感器 ~50 Hz | 相机亮度/质心；IMU(ax..gz)、ALS lux/ps、IR、温湿、P/A/S；手机 jsonl k=g_gravity/g_linacc/g_accel/g_gyro/g_absorient/orient/orientabs/motion/hb | P 0..4 白灯档位、A 红蓝、S 状态机；光视觉真值由 track_mm 生成 (x,y,area,mass,spread,orient)，valid 条件 P>0 或 S∈{1,2,3,6,7,8,9} 且 area≥400 | mm_move_1218b 用于 5 折时间块 CV（每折约 13 s，purge 重叠窗）；fixed/ambient 与 coplanar 用于条件对照；双机位单次同步采集：PC 1795 帧 / 手机 779 帧；配对口径：手机有效检测帧与最近 PC 有效帧 |Δt|≤0.08 s 且面积≥400 → 450 对（其中 P>0 407 对）；严格 clean 子集：手机每帧单候选、面积 1800–9000、色度<25、P>0、|Δt|≤0.06 s → 310 对（全部 P>0）；不设训练/测试划分 | yes（canonical 多模态/双机位；mm_move_1218 过曝、mm_coplanar_1218 失败、dualtest/smoke 排除；phone_ref1218.jsonl 全文件仅内部，canonical 用采集窗口裁剪文件 phone_ref_1218_window.jsonl） |
| **sensor_mechanical** | label2/label5 各 4 文件（sensor csv/audio/labels/alignment）+ video_audio.wav + frames/*.png 36 | label2 477.54 s（I47755/L4775/A1591/T477/K13）；label5 172.92 s（I17293/L1730/A576/T173/K13）；合计 650.46 s；label2_audio 105.024 s；label5_audio 142.912 s；video_audio 108.949 s；frames 36 张 PNG | IMU 100 Hz；ALS 10 Hz；温湿 1 Hz；A 3.33 Hz；K 事件同步；音频 48 kHz 单声道 16 bit | I,ms,ax,ay,az,gx,gy,gz（accel 16384 LSB/g, gyro 131 LSB/dps）；L,ms,lux_x100,ps；T,ms,tempC_x100,humi_x100；A,ms,red,blue；K,ms,seq | 12 个 slot 标签：静置/倾斜X(pitch)/回中/倾斜Y(roll)/回中/绕Z旋转/快晃/抬起放下/轻敲/盖光/松开/吹气；labels_label*.csv 给 start_ms/end_ms（label2 另有 video_start_s/video_end_s） | train_action.py: window100/horizon50/stride2，2 folds（label2↔label5）；frames/ 为 label 事件标注截图，label3 为 aux（不进主训练） | yes（label2+label5 主域；label3 aux；spark_play_1812 smoke 排除） |
| **audio_wave** | 1 个 canonical 语音 wav + 4 个生成脚本（QPSK 文本为确定性合成） | speech_train.wav 60.0 s / 2,880,000 samples / 2812 帧（1024 samples/帧，21.33 ms），活跃帧 2783（thr 0.008；2450 train/333 val）；合成 QPSK 文本 128 bit/帧×66 帧（1049 bytes / 8392 bit）+ 2000 随机训练帧 | 48 kHz 单声道 PCM16；帧率 46.875 帧/s；QPSK-OFDM 64 子载波（DFT bin 32..95），6000 bps | 1 声道语音波形；QPSK 复数子载波 64（128 bit/帧） | 无动作标签；任务=重建 SNR、下一 token 预测、QPSK 文本比特还原 BER/exact | 语音按帧 2450 train / 333 val（80/20 时间顺序，报告记录）；QPSK tokenizer 在 2000 随机帧训练、66 文本帧测试；seed=0（音频/codec 单 seed，待补 ≥3 seed） | yes（speech_train.wav + 合成 QPSK 流程；speech_test/probe/acoustic/loop/mic_test 排除） |
| **r1_cv_text** | chunks.json（1 个） | 2400 个文本 chunk（每条 20–200 chars 区间筛选后），n_train 1920 / 测试 480（K=12, W=6） | chunk 级（非时间序列）；平均字符数见 corpus 统计 | UTF-8 文本字符串 / ids | 无动作；连续向量预测任务（R1-CV 离散 token vs 连续 latent） | n_chunks 2400; n_train 1920; n_val/test 480; K=12 W=6 seed=0；从本机 AstrBot 记忆库 lconv_messages 筛选（45848 user / 5257 assistant，20–200 字共 11966 条，503,781 chars） | yes（chunks.json）；bench_data.json 为外部公开 benchmark（MMLU 等）eval-only，不参与训练 |
| **latent_r1_derived** | 5 个 cache_*.npz + persistence.json（derived） | orig 2732 窗、orig2 2899、dist 2895、far 2830、close 2896；W=30 过去帧、H=15 未来帧 | 由 30 fps 相机按窗切分（窗口步长按原实验） | 窗特征 X：每帧 [归一化亮度 b, 动作 5 档 one-hot] 共 270 维；目标 Y：未来 15 帧亮度 b | 动作 5 档（one-hot）与 P 档位；测试集 orig2/dist/far/close 为跨轮/跨机位 | orig 窗 2732 按时间 80/20 = 训练 2185 / 验证 547；其余整轮作测试；derived from camera_selfex rounds | yes（derived canonical，由 camera_selfex 确定性生成） |

## 发布范围：canonical_internal vs public_release

### canonical_internal（仅本地/内部，不直接发布）

| 域 | canonical 文件数 | 大小 (MB) | 说明 |
|---|---:|---:|---|
| camera_selfex | 60 | 2202.1 | 内部 canonical；含原始录制或派生数据，public_release 见 public_release 表。 |
| multimodal_light_sensor | 2617 | 3873.0 | 内部 canonical；含原始录制或派生数据，public_release 见 public_release 表。 |
| sensor_mechanical | 45 | 68.1 | 内部 canonical；含原始录制或派生数据，public_release 见 public_release 表。 |
| audio_wave | 5 | 5.8 | 内部 canonical；含原始录制或派生数据，public_release 见 public_release 表。 |
| r1_cv_text | 1 | 0.3 | 内部 canonical；含原始录制或派生数据，public_release 见 public_release 表。 |
| latent_r1_derived | 5 | 183.7 | 内部 canonical；含原始录制或派生数据，public_release 见 public_release 表。 |

### public_release（论文/公开物只含 ROI、特征、统计与脚本）

| 域/对象 | 可发布内容 | 仅内部/不发布 | 说明 |
|---|---|---|---|
| camera_selfex | ROI 亮度 b、派生特征/窗口（derived cache）、统计、脚本 | 原始 frames.npy 图像帧、原始串口记录（内部）；不发布原始视频 | canonical 内部文件含 frames.npy/serial；公开发布只给 ROI/特征/统计/脚本。 |
| multimodal_light_sensor | 光斑/ROI 轨迹 (x,y,area,mass,spread,orient)、配对/3D 特征、统计、脚本 | PC/手机 jpg（2574 张）、frames.npy、原始串口 txt、phone_ref1218.jsonl 全量及 phone_ref_1218_window.jsonl 原始手机日志 | phone_ref1218.jsonl（541,658 行）仅内部；裁剪窗口 phone_ref_1218_window.jsonl（16,514 行）列入 canonical_internal，但不进入 public_release 原始数据。 |
| sensor_mechanical | 派生特征、统计、脚本、标注时间戳（labels_label*.csv） | 原始音频 wav/audio、原始 CSV 传感器波形、frames/*.png 截图（内部） | 公开发布仅保留特征/统计/脚本，不发布原始录制与含环境的图像/音频。 |
| audio_wave | QPSK 合成脚本（确定性）、波形统计/指标、特征 | speech_train.wav 原始语音（含舍友杂波，内部） | QPSK 合成 payload 无静态二进制文件，可由脚本 seed=0 确定性生成。 |
| r1_cv_text | 统计 + sha256（见 r1_cv_stats） | chunks.json 全文（来自本机私聊记忆库，含隐私） | chunks.json 需脱敏后才能发布；当前 public_release 只发统计与 hash。；stats={"n_chunks": 2400, "n_train": 1920, "n_val": 480, "chars_total": 36168, "chars_mean": 15.07, "chars_min": 7, "chars_max": 37, "sha256_chunks_json": "092505d2c56bd4be032407fd157bca462f36f1272308760b36dbebc553234d58"} |
| latent_r1_derived | derived window cache（归一化 b + action one-hot 窗）、统计、脚本 | 原相机 raw frames/serial（内部） | cache_*.npz 是由 camera_selfex 确定性生成的 derived 特征。 |

## 逐域文件与 sha256 索引

### camera_selfex：灯带-摄像头自激励闭环（spark-phys camera）

旧 5 轮（12-17）与 12-18 新 5 轮均为 canonical；旧轮亮度均值约 52.8，新轮约 13.9–15.3。frames.npy 形状 (N,120,160,3) uint8；dataset.npz keys: fts,gm,act,P。原始视频仅内部保存，发布策略为只发 ROI/特征/统计。

| 文件 | 大小 (bytes) | sha256 |
|---|---:|---|
| `data/selfex_cam_1218_orig_corr_map.npy` | 76928 | `ae0d0c920efb0fb06746ac0457584dada5873daf84fe28d406c085e3062bfab3` |
| `data/selfex_cam_1218_orig_dataset.npz` | 59526 | `22b203a2e6334b03b8150471e2e5094666f518ae20252c4024628400d72b85d5` |
| `data/selfex_cam_1218_orig_frames.npy` | 215712128 | `eb5751cedeef410d72c0494744a2c3efff4ae74c3c7af054de0e03cecbd983cf` |
| `data/selfex_cam_1218_orig_fts.npy` | 30088 | `61f5f0c59f679274eab1136383e42e233f9d48c37026b5bc25c22d89f8f6fc1a` |
| `data/selfex_cam_1218_orig_meta.json` | 135 | `2ba220cec07fedbef9149bc92070c265fd43246a1190ba57fd6536aaa7da5c79` |
| `data/selfex_cam_1218_orig_serial.txt` | 869403 | `0873a78add833221aebbb3c541fa7503a23a82e34fdde0fb323f269f173666ff` |
| `data/selfex_cam_1218_r2_orig_corr_map.npy` | 76928 | `1da1db9525061946532eb17b8399b50002453413bd2ea4f54423a9c0f4fb3804` |
| `data/selfex_cam_1218_r2_orig_dataset.npz` | 58794 | `e6053092716830661c1a3f2b6801a38b97657962a8e0d37ad8704dc705ce2213` |
| `data/selfex_cam_1218_r2_orig_frames.npy` | 215596928 | `98b06d095a1420c15a145981e01aff6ce53b3f0788e1607ab0b6bb4e95bd1e08` |
| `data/selfex_cam_1218_r2_orig_fts.npy` | 30072 | `748d00cb2b59b66a04a00b14ac12d69d22143f591955cecc16eff950d272d13a` |
| `data/selfex_cam_1218_r2_orig_meta.json` | 136 | `87c738c95a34e01e23195d34b64b3698f4591aa00bad33fd2c86e28783106fba` |
| `data/selfex_cam_1218_r2_orig_serial.txt` | 869002 | `baf329eac89b4ff83c0ebd9c260b4cec54a39d41c2b431669568ac121c97b013` |
| `data/selfex_cam_1218_r3_orig_corr_map.npy` | 76928 | `035648562443a328b8404c6fcf4d866a7d1a7460467c74d0f0b558fc2ae1a5a6` |
| `data/selfex_cam_1218_r3_orig_dataset.npz` | 59684 | `024c62556ae4c608b407d0028428c4d61feaf7c788d3b04025a878372aa7a9bd` |
| `data/selfex_cam_1218_r3_orig_frames.npy` | 215769728 | `d5cca9beed8165a2726c8f8cd7886902e669222d8026d8fd23ea68fe2946ed01` |
| `data/selfex_cam_1218_r3_orig_fts.npy` | 30096 | `5f3b727b805700608d0fcb37e15bd9beb63a0d620937599c08b918c497f5b2c0` |
| `data/selfex_cam_1218_r3_orig_meta.json` | 134 | `a977f36ca61c8d945306c853bf3d6cd889326d9da859e0f66ac4521460c63bd7` |
| `data/selfex_cam_1218_r3_orig_serial.txt` | 870391 | `0415d09fe72b2ae680e494506676a266176cf0075bda3a8ca1dbd1fc07ba4444` |
| `data/selfex_cam_1218_r4_orig_corr_map.npy` | 76928 | `24eac3cd75147ffd8c3e2a556cde5db3903d86c359484c26827370f097fe50d3` |
| `data/selfex_cam_1218_r4_orig_dataset.npz` | 59700 | `efb493549e4956a605286305d9124085959cc0c316a38a2580781f0371d73cd9` |
| `data/selfex_cam_1218_r4_orig_frames.npy` | 215769728 | `6986fd61626236508f0095a88f32989a0f0194032f3bdde7fca99b4b62251926` |
| `data/selfex_cam_1218_r4_orig_fts.npy` | 30096 | `9b4b685b176c63daebebcf72cbbde49436b15855fffec697df47c9412c5200f8` |
| `data/selfex_cam_1218_r4_orig_meta.json` | 135 | `542eb261c5b0c8fb24948082b0dbc0afb3695d732ac6f7bb86c25a215b575b4c` |
| `data/selfex_cam_1218_r4_orig_serial.txt` | 870736 | `6ff5f53a8094a423ce709542d54892ad3fe8218487664f35b39b47f144dd87ba` |
| `data/selfex_cam_1218_r5_orig_corr_map.npy` | 76928 | `11bcc6e6c16d598f6b026703ac96c8354d83a6e718d9a5a1080f956d5a181a1e` |
| `data/selfex_cam_1218_r5_orig_dataset.npz` | 59684 | `9c706e480cc4339d3359a7caeb7125629384a33062413e617d74e2340a9b7517` |
| `data/selfex_cam_1218_r5_orig_frames.npy` | 215769728 | `722ba243c4894cb0f8b0950dfd0e05af9e5b707333c3d040254edd020feb0087` |
| `data/selfex_cam_1218_r5_orig_fts.npy` | 30096 | `1a1bce664ef180419b0de312d6066c42ffc7194b970faa2068bcb60f3f6d8abe` |
| `data/selfex_cam_1218_r5_orig_meta.json` | 136 | `f5a6ab45965984889c915c384152467cab0f6250fbbd65443660c8aff5c70d6e` |
| `data/selfex_cam_1218_r5_orig_serial.txt` | 870538 | `b28e99ed5202b776327b0ec59b8eb1a0791c5874c293bba3728b2cdf21f0b98d` |
| `data/selfex_cam_1930_corr_map.npy` | 76928 | `58f0bb05c874ecf16a2200677cdfe29f03700c5b7357a686d3208ad4960441ef` |
| `data/selfex_cam_1930_dataset.npz` | 59670 | `a121c03bbc05c4e0bb21e242db0568461ce5bd0e6a7026d501216705a49239ac` |
| `data/selfex_cam_1930_frames.npy` | 215712128 | `847335660a1e22feeaab8aaedf003eb32a621f487dc960693e004b23fc17f8b1` |
| `data/selfex_cam_1930_fts.npy` | 30088 | `bcdb4389a5c814b6485a5ec673ed686c80bd2fd760c90f90740b12c374446ccf` |
| `data/selfex_cam_1930_meta.json` | 134 | `244ed776177eb733daaff330798113961d38afc01b667008b26b8c3b16774164` |
| `data/selfex_cam_1930_serial.txt` | 864995 | `91b545460d32bf5679f28adcde4861aab256025777e5419ad8c23014afd35031` |
| `data/selfex_cam_r2_orig_corr_map.npy` | 76928 | `8eb90ff958af6696f7a482f6d3ad97390bb0f1ac1d993957a601e51d40345ca6` |
| `data/selfex_cam_r2_orig_dataset.npz` | 62104 | `ed75da01f332511a30e114ef7b36c9f884f3f30778cd6b459804fe9438af614e` |
| `data/selfex_cam_r2_orig_frames.npy` | 224409728 | `4b6277d6cd46a855cb1d657e5176eed1195fce59cd7e74f381198e378a7b733e` |
| `data/selfex_cam_r2_orig_fts.npy` | 31296 | `4bd0cba6f204d83e17f241e146500c6ff1caa1dca89c1570d7c216ad8d0d72b3` |
| `data/selfex_cam_r2_orig_meta.json` | 135 | `1980ca69120b21d967a89e753bb08d5b56c3036d1097d3eef7c38e80c953b0ab` |
| `data/selfex_cam_r2_orig_serial.txt` | 898709 | `609c689f7062bf1bd37d862fa16bd7edb37142f4bbd917ddc5d445aeb2b74c5a` |
| `data/selfex_cam_r3_dist_corr_map.npy` | 76928 | `2750bf77cd751b71e885c9b2e774092fb7fdc65cff8b91774928d11c582622e9` |
| `data/selfex_cam_r3_dist_dataset.npz` | 61914 | `3bcaee2d82a86d7cb096b85f506556b0b4c62057c89add368d56afef44916c2c` |
| `data/selfex_cam_r3_dist_frames.npy` | 224352128 | `e13cda88bcc4304c7559a97b47a6cb2501a0bb0f015c43ff5524f2c40b4471b0` |
| `data/selfex_cam_r3_dist_fts.npy` | 31288 | `4229d3a2dadafada8697677fa9025c0115794472e029ba63caac7fbd41baea65` |
| `data/selfex_cam_r3_dist_meta.json` | 308 | `6cce028df139a205798f9380dd7081eb78694a3b821eb25f3077f6e7a49e19f3` |
| `data/selfex_cam_r3_dist_serial.txt` | 910630 | `7be0faa7ef1c3b1e8b58b58eb15889f3e7f3de5d1e7cc87f3f6f5bb593a374de` |
| `data/selfex_cam_r4_close_corr_map.npy` | 76928 | `db6add15d24cb33cf77cefd7c24cf26c82fe1e2245bc7191b4f2512b0902a5c5` |
| `data/selfex_cam_r4_close_dataset.npz` | 62042 | `de112ae32d62813a7564c4a725347429696c221fc96bd12638ad192bd81f6aae` |
| `data/selfex_cam_r4_close_frames.npy` | 224352128 | `a9569e56babe89f41322e6ff3ce4a5c8bfb7def766f6f2257725207c8e96637a` |
| `data/selfex_cam_r4_close_fts.npy` | 31288 | `b3b258a333f9e8a6d9785f7b8371e902f0d03faa15f0897c594e25b5cb4a6cd1` |
| `data/selfex_cam_r4_close_meta.json` | 136 | `afab39fc797c3bb0b4d933c3b0f3821daf1b707b353318f549ddb6c5a0e5e1a6` |
| `data/selfex_cam_r4_close_serial.txt` | 923789 | `3856957a9dfda979120d3d7288524e8178d56a17508efd000edeaa026bb24709` |
| `data/selfex_cam_r5_far_corr_map.npy` | 76928 | `98accb1fc32d8b8aab69b0128612dff43b7d3fbbc0b6bb66d968e626ba5d4912` |
| `data/selfex_cam_r5_far_dataset.npz` | 62034 | `b90e0ae74f96116ad4bf4d122d21000d45d85e520f7eb53cc47ae7f082b22235` |
| `data/selfex_cam_r5_far_frames.npy` | 224121728 | `7bda03c48b633b75e5bd6b67fda46ab4080e5c766b0baf3ff12d12ce618ae531` |
| `data/selfex_cam_r5_far_fts.npy` | 31256 | `b3990a66fe3159ee6d3741d36707f1ded618a8449e42a3963f71044dbe12018b` |
| `data/selfex_cam_r5_far_meta.json` | 135 | `f6baeca7763c43696c7388ab2ca0969fd71bdfc4c768afbb685f124ef1cc39d8` |
| `data/selfex_cam_r5_far_serial.txt` | 906900 | `d4211281546dabeaf9587e461ae41c1da4b7aae684179a265c2143941a54eb72` |

### multimodal_light_sensor：多模态物理传感 + 光定位（mm/手机参考系/双机位）

双机位目录名为 data/dual_dual_1218f_pc 与 _phone（脚本 tag 自带 dual_ 前缀）；PC 1795 帧 = 1795 张 f_%06d.jpg q86 + pc_fts.npy（共 1796 文件），手机 779 帧 = 779 张 f_%06d.jpg + frames.jsonl（共 780 文件）。phone_ref1218.jsonl 全文件 541,658 行/75.3 MB 含多次网页会话，仅内部保存；canonical 仅用按 mm_ref_phone_1218 采集窗口 [t_start,t_end] 裁剪的 phone_ref_1218_window.jsonl（16,514 行，2.35 MB；tools/crop_phone_ref.py 生成）。额外待审/排除：mm_move_1218（过曝）、mm_coplanar_1218（手机页失败）、phone_test.jsonl、phone_cam_test/ 以及测试/smoke 双机位编号。

| 文件 | 大小 (bytes) | sha256 |
|---|---:|---|
| `data/dual_dual_1218f_meta.json` | 320 | `950eac1368b4a6df015792fbc6847b6900d0149011072f11b516951336e5b4d4` |
| `data/dual_dual_1218f_pc/f_*.jpg`（1795 文件；逐文件哈希见 .sha256 / .json，聚合哈希） | 45524581 | `7dae9e655e620e8289540930c4f55e50f6201b8694ee8dae70888d7c467d3b1e` |
| `data/dual_dual_1218f_pc/pc_fts.npy` | 14488 | `73dd559a7d13e99cdd15f27e136539bee310100b5b43aba3585450b8fd1a7c5b` |
| `data/dual_dual_1218f_phone/f_*.jpg`（779 文件；逐文件哈希见 .sha256 / .json，聚合哈希） | 33799949 | `2b0c679d84d0f2cb468abda974aff01f8f8738a05d9407bb306cbb393f0e164f` |
| `data/dual_dual_1218f_phone/frames.jsonl` | 92385 | `af999c4a62a456e9e08d0d3ea7e17a9cec2a7e3cac2fceaf64e320e0854c0a20` |
| `data/dual_dual_1218f_serial.txt` | 526720 | `f82126a8f7423102a4ff334a879e24c9b7a18e34a93e706e738381eec81e7ccd` |
| `data/dual_pairs_clean.npz` | 39084 | `72a6258852c00017c469107fe9b147dfae911f0abe448b8f295321a2cbacd43c` |
| `data/dual_track_pairs.npz` | 668174 | `e7fa946d0edc29194a0812d4f0c5fc91d30808a6e0f0b31393d63e59e0757c26` |
| `data/mm_amb_near_1218_frames.npy` | 413568128 | `7e89e77d673de6997e7df8e6a0ab302cea7f5e065bebc14715de033a3c651aa2` |
| `data/mm_amb_near_1218_fts.npy` | 14488 | `f3b9031af1ef08c666b091af84e5eff8507ebe5fa8d47b8c979f91588f875444` |
| `data/mm_amb_near_1218_meta.json` | 136 | `a872bb08e8db0fd606538cdd3255e1902386ce90228830081d610d25559159b7` |
| `data/mm_amb_near_1218_r2_frames.npy` | 413798528 | `384ed46efa2c4ed0b7e019c5713cf3c55d4c210c153022d0f99f0b9262ce5433` |
| `data/mm_amb_near_1218_r2_fts.npy` | 14496 | `cb3d3a5467e16fb44789b72477712080d0788593b7a396157f7e4d651876be02` |
| `data/mm_amb_near_1218_r2_meta.json` | 136 | `bb922cc47ff1b22801c71d1e3e4e55f05a1cc214e3d639f17d408ef8492042ac` |
| `data/mm_amb_near_1218_r2_serial.txt` | 463953 | `8116381264ed5e6fd57c6f0b9ab5a1a9a1248ecc84b7d6a5699b10aa6339955e` |
| `data/mm_amb_near_1218_serial.txt` | 474549 | `2dee601a4841b0670ee652e1c01b6454edfb293d5292350cd67eb04493f87101` |
| `data/mm_amb_off_1218_frames.npy` | 413798528 | `b5f14b0df347b27a3ae0dc4bd95883542dfc78db2a5ec07aa1ae872a00a50d19` |
| `data/mm_amb_off_1218_fts.npy` | 14496 | `a0b1053c00f72e402b913f694e33e5ec1b68b99f3970f0362e0c0effee147d75` |
| `data/mm_amb_off_1218_meta.json` | 137 | `d157c3c77ca5aa0b3c2887599fe2f86856936148fc5078f581c33123edada579` |
| `data/mm_amb_off_1218_serial.txt` | 471636 | `3abb0002b9a84eda426fc6012006967fbea80d61b84d4d3e5ebecfaf75dd02a8` |
| `data/mm_amb_on_1218_frames.npy` | 413798528 | `cf32aa54070e80118a36b4d81b6fbe50107b9c7f9605ab1438c1ceaa66c6f3c3` |
| `data/mm_amb_on_1218_fts.npy` | 14496 | `f912e1a7f25b3685b77a649126e0609a199886389ad64e12f82df9dc07bc67a5` |
| `data/mm_amb_on_1218_meta.json` | 135 | `9ff578d5446269f1d5b3485c25d0d30e4d228362ab144e4da4a515a6adf76efc` |
| `data/mm_amb_on_1218_serial.txt` | 464731 | `0d299d664657df65c8d69c7592d148e10a3f7718b13a756546373776942e576a` |
| `data/mm_amb_two_1218_frames.npy` | 413568128 | `30b1e39df4e094e85dce4758139d7f37c96f8de116110b81988a9230e940002d` |
| `data/mm_amb_two_1218_fts.npy` | 14488 | `d7385fad47199a89639290d86505ccb8bdbcb3f0f4bcee69b342e068353acb11` |
| `data/mm_amb_two_1218_meta.json` | 136 | `deea884bfe4a057d3c53ec4bf482ccfd1195b526404a91d22904086b67f18815` |
| `data/mm_amb_two_1218_serial.txt` | 475106 | `79633a798c079e7b6b97d30ff35c140f17f47446eaadbf7fdcfd97a52e7c0d0a` |
| `data/mm_coplanar_1218b_frames.npy` | 412185728 | `d664b262c0f9a343637729416926e650c0e515582df2ea359ed6aec1311139e4` |
| `data/mm_coplanar_1218b_fts.npy` | 14440 | `2a2bdaadbe3040dcb4a3fba64426d7b99b9073ddca366c4e466b996323cd579d` |
| `data/mm_coplanar_1218b_meta.json` | 136 | `45842616ad2781b2ea7044764789d3dbba81d1ec13e25a3509baf15f41d02236` |
| `data/mm_coplanar_1218b_serial.txt` | 453304 | `a2c50734ef6101be4ef1dfa874915913ad7e469c44255f5023f5caaac3a5a28b` |
| `data/mm_move_1218b_frames.npy` | 448358528 | `4a1bcdf07a70b517722632ae4c8e655be29df4445b31f3ae75e70822ba7282c5` |
| `data/mm_move_1218b_fts.npy` | 15696 | `c35baf9e3e726466fac88567ba7282f6788f852dc8e77c9f69ac7dc6fea4d813` |
| `data/mm_move_1218b_meta.json` | 137 | `d3c938ae0f8f997f4886f46b9259cb80756c595232c3a0c5384875de3e02617a` |
| `data/mm_move_1218b_serial.txt` | 536840 | `3b36d66be59bbee2dd25eab3cc4fbf1625bb3766146d98129676732e78b76e7d` |
| `data/mm_move_amb_near_1218_frames.npy` | 448358528 | `a31cbfbc599e43c67dcd8eb417b09dab0924cb92e3b32d2691fa01362837af6e` |
| `data/mm_move_amb_near_1218_fts.npy` | 15696 | `4d60e1777469c5cf8a49a2088bb7db268df4825e3f9658c97f5ce6321e4839a9` |
| `data/mm_move_amb_near_1218_meta.json` | 137 | `16a4e9c59028f557c5af133f80a648b7bdc508b11487e9520bdaa4a091ec7f49` |
| `data/mm_move_amb_near_1218_serial.txt` | 533220 | `70a05f28c1457327d0ca16745ed1f7e98e152ac21790098696cd4c3f11a4178b` |
| `data/mm_ref_phone_1218_frames.npy` | 408038528 | `23d41f9ed957aeac0eef142c7cf6dbc1a4e3106c253bd17cf10331163ba5b56e` |
| `data/mm_ref_phone_1218_fts.npy` | 14296 | `aee9102d7267ef31badadf7489531a4b37e19428a6967e5f66aefba87cec8aef` |
| `data/mm_ref_phone_1218_meta.json` | 137 | `2dfb432f5efa60f4a4550d751ed4c2fddaf2102024ce3c99b7012e8aa6d53198` |
| `data/mm_ref_phone_1218_serial.txt` | 486081 | `7e98a4238a19c2390bc3e96a1c12f2ee08bffbe94d11733db6493c499a0507ae` |
| `data/phone_ref_1218_window.jsonl` | 2349341 | `2ccf5cb12435d2464b99ef97d6d0c4e8a29c8a5e7883b9534ccf2db289e83cba` |

### sensor_mechanical：物理传感/机械动作 + 标注视频帧 + 音频

label2/label5 为同一硬件两次录制，可作跨轮 split；video_audio.wav 为 label2 对应视频音轨；label3（spark_label3_cycle.csv/labels_label3.csv）仅作辅助，未进主训练；spark_play_1812.* 为 smoke。

| 文件 | 大小 (bytes) | sha256 |
|---|---:|---|
| `data/frames/s01_25.png` | 566654 | `4ea89af8c6525711b5024ecf5a11b1b5c247de9a52e7afae1da23ad3eb3e91be` |
| `data/frames/s01_70.png` | 569010 | `a693afd5651d557ca50de2449dc89db7ce8cde17e443a630d09a9f6654afcb0f` |
| `data/frames/s01_end.png` | 2114140 | `2895b9f056b8957e1337b0b7afea054675f9a63c6e3731369f4bb9a7dff1645f` |
| `data/frames/s02_25.png` | 602055 | `84648bf58fe1dc7d5a46513b51cd4d8af2f3cecc0bc26b91238c69068b6b73d2` |
| `data/frames/s02_70.png` | 537706 | `12cdbeeb994cec6685d91294369fb0d1d2f7bc4ba0dfab9b7ce9271dbd345be2` |
| `data/frames/s03_25.png` | 557318 | `51959aa07a0bf9a2dfd87d8d65d713c43162032c9d45af5b0780089388c2ac11` |
| `data/frames/s03_70.png` | 533077 | `ff128fdeb80fbd87a03c4e9678e931ce4a4b82950ec8c4fc362d7ea9bcae9e21` |
| `data/frames/s03_end.png` | 1975457 | `9f8a47b19f56eb3b83067ac1ada6d6727dd18cb9549e6e696cf7a1f9b2fa8008` |
| `data/frames/s04_25.png` | 561694 | `5674dc30b730f155d48181187f0d3aa6fb0f5f3775c7510987cf7481b2b15a09` |
| `data/frames/s04_70.png` | 569938 | `3e04195f561a577d8f523c24de6db3b17b5513d69fe0d140ebe97b4981dcfd70` |
| `data/frames/s05_25.png` | 547383 | `b716fe9ca2567932c75b218a8920052e3e49375de7d65174f222b9dede66d4c3` |
| `data/frames/s05_70.png` | 596358 | `77bdde4393db977f9b7044c0b0372abb521b12b125dcfc658c9ae8fd93e39e1a` |
| `data/frames/s06_25.png` | 563381 | `8666238faaea47d36158fe7cfe6ad2becf14e4c15ce8565eed586abd77c3dfd9` |
| `data/frames/s06_70.png` | 539829 | `b2b0ce8dadb3b480fb7276fee295ef07d8f87701d365179a4e35689af4d08170` |
| `data/frames/s07_25.png` | 586454 | `cfc531e9da6aebc47ff537be7d36d62cb3b88512b9cd46015eda106e143c867f` |
| `data/frames/s07_70.png` | 524523 | `af84743b107b81421f086d5190bff78bfc9074e16d6200b5d0d7e3f7be09c07e` |
| `data/frames/s07_mid.png` | 1898712 | `e207d6297e14132ca5f0b4774cd79a5dace62f6ae294c03a2e13c0b3ee02443a` |
| `data/frames/s08_25.png` | 592963 | `e332f075380c951e31959301620ddc85b28daa733f78f7acafd89adb723dd74f` |
| `data/frames/s08_70.png` | 466982 | `984ddb5bbc13d8c4ba2df8d65f712292ab8a2074f8ff4cb5fb8ebe7adda42057` |
| `data/frames/s09_25.png` | 517334 | `3323f576034f30c8c13cc7a3150d5434d2530f12a0c537df79f2cf762ef8bbf7` |
| `data/frames/s09_70.png` | 472244 | `ad99ce4e7b8e0f979db9aa4eb8d3cd48dd998f460234fc211bef14ff6c3dca77` |
| `data/frames/s09_mid.png` | 1847467 | `ca3b36538f86a4d944360396580d76c0506c8ba224fdb1515a98695f521f8598` |
| `data/frames/s10_25.png` | 596195 | `5cd82c6de75db125a27337f19e3fb9768bfb12b13d636f93ffaa66dbe0cae33f` |
| `data/frames/s10_70.png` | 508741 | `3b3f2fb514d90aa73d2d0b25628295ecb500f5fd185987218731134a9738be8d` |
| `data/frames/s11_25.png` | 444781 | `9709758608423bdb64f0088053311bdd3d968db51724bd1b917a0d26199cba5a` |
| `data/frames/s11_70.png` | 497796 | `c5ccc5d78b1ce73506b67b0a5b22e472b82ca646e529d1449cb9ecbdabd026a3` |
| `data/frames/s11_mid.png` | 1834060 | `05d41864d01023d79135c4cd7f3722aa32d7971e3b02465e07805906be3f8af6` |
| `data/frames/s12_25.png` | 462182 | `4b39444859ae4d83d3b789e8f99989ca96c3abf6ef92af5978215937d8591286` |
| `data/frames/s12_70.png` | 470833 | `b7e6d6b1d16afca16956e65c34fdb5e773d8cc408386000071560bf77af85fa6` |
| `data/frames/s13_25.png` | 442093 | `45aecd9c979fe1170a8779a03773aaa5182d0fef46be81c2a6ae520cde814d89` |
| `data/frames/s13_70.png` | 399762 | `1c1faf595765eba3cf6d186a527e0ed4c04d5d55d5882c659f44cac53826454c` |
| `data/frames/s13_mid.png` | 1648031 | `6c43289714e6ce6ba7a0387970cd0905e14c2246d1fd94e2bfa2a2edca9607b3` |
| `data/frames/s14_25.png` | 457549 | `0a0a6695751b23752298fe4fd4bc457e66eb30a536a3aedb0bbc4de421c0944c` |
| `data/frames/s14_70.png` | 576759 | `f68da1b89a82a6130add6f085f45c7c58e2eb84e563c3f5fa904d587f0f3f79c` |
| `data/frames/sheet1.png` | 2715364 | `50b50a6c3af63180f6a61772d793c468ab9813e7cefd30d9a8334f5c97c83ef3` |
| `data/frames/sheet2.png` | 2507866 | `e06f97ab732763f59c2797a4c5d3c727664464ccb9148a9020a381db18d696f7` |
| `data/label2_alignment.json` | 2386 | `f1e9514043c9785b065abe9c41b20cb10e8e2cd146786aa15f898761836076f7` |
| `data/label2_audio.wav` | 10082382 | `d52f57f8caeaf392c3063730e63d1c72d1d041c1756a2e5a729a6da701dd7e5d` |
| `data/label5_alignment.json` | 535 | `17c4e241f23b1bfb223c025baa95f29c3af39aaedc7c5cf34ff2931fb932f054` |
| `data/label5_audio.wav` | 13719630 | `74fe52642fadac11c807124a2bbba398ddaab8239a627ea39e52adc1a34ebf74` |
| `data/labels_label2.csv` | 537 | `88f3f0d9f5cf330ee2ee8df84ce00c2a3b7fa691fce1841465fd4c8cf61c3790` |
| `data/labels_label5.csv` | 347 | `abe64eca88915d0443fa9f60ff2bfc374106cbc7af31e552c6ce78723507a4d4` |
| `data/spark_label2_cycle1.csv` | 1871479 | `763cfa961eb28303f0d213c7148cbd4b8dccb46d23add5bb358ea6b4e28a864f` |
| `data/spark_label5_cycle.csv` | 697183 | `3dc9ec3aa825706adefed39acb9bf2fbef4c0afb1e7e35205dc3bcf3173f5908` |
| `data/video_audio.wav` | 10459214 | `14bc8e6ae2cc9fc96ab1b9ee6d4bcdf41f612f4ca17e31216b675015bae1fb49` |

### audio_wave：音频波形 tokenizer + 文本 QPSK 波形

记录中报告曾写 36 s 语音，实际 speech_train.wav 为 60.0 s（2812 帧）；已核对并修正文案。speech_test_mic3.wav 25 s 仅测试；acoustic_mic2/3.wav、loop_test_mic3.wav、mic_test_*.wav、probe* 均为声学探测/失败试验，排除。语音含舍友杂波，只用于 tokenizer 容量/任务验证，不宣称真实声学闭环；QPSK 为合成 payload，无静态二进制文件，由这 4 个脚本以 seed=0 确定性生成。

| 文件 | 大小 (bytes) | sha256 |
|---|---:|---|
| `audio_wave/speech_train.wav` | 5760044 | `69393d358fcb8c5998147ef85ed25fa47ca50bd43d3e2473f11228c17aa47171` |
| `audio_wave/text_density.py` | 2373 | `074dc15869aef6e96415f7ab82e409d922cc0d80179b889a6890bfc8551f0f6a` |
| `audio_wave/text_in_wave.py` | 7133 | `5abb982e3fc45af24882726daf75b6764178202674ca2b7e140f881ada080f7a` |
| `audio_wave/text_quant.py` | 1762 | `2375ff2419099056835ceb423b79f79ff047b827b98aaad1487f5f3bca7ca2fe` |
| `audio_wave/text_vq_cap.py` | 1575 | `24d9a218e1c9d8b454edb7af4ebc87117c7d6b9231c4144fbf278e5ed81c323f` |

### r1_cv_text：文本 chunk 语料（r1_cv）

来源：C:\Users\25713\data\dsh_sdk_home\storages\dsh-compat\lconv_messages.jsonl（本机记忆库，含隐私）；chunks 切分 seed=0。r1_cv/bench_data.json（MMLU 等 14,042 条）、bench_results.json 为外部基准评测数据（eval-only，canonical=false）。r1_cv 内 .pt 为模型权重不是数据；r1_cv_induction/decoder 为附属实验。

| 文件 | 大小 (bytes) | sha256 |
|---|---:|---|
| `r1_cv/chunks.json` | 269964 | `092505d2c56bd4be032407fd157bca462f36f1272308760b36dbebc553234d58` |

### latent_r1_derived：latent_r1 相机窗口缓存（derived canonical）

cache_*.npz 由 latent_r1/run_latent_exp.py 生成；mu=52.8027 sd=22.9369（orig ROI 归一化）；full report、metrics_latent.json、posthoc.json 等为结果不是 raw data；cache_*.npz 的 sha256 也列入。

| 文件 | 大小 (bytes) | sha256 |
|---|---:|---|
| `latent_r1/results/cache_close.npz` | 37324388 | `daee86b8db4ded9aacc07d440afa7b8cfb1716a42dde4b71e6f913f67f521635` |
| `latent_r1/results/cache_dist.npz` | 37311500 | `6b54f0aa7f27030cf77d05c67666eeda77d62462f4c65cab5a306e459a2af3a7` |
| `latent_r1/results/cache_far.npz` | 36473780 | `f0aea444454e39b8a97635a116c0bdaed3843e6f4c3e3e55cca7c9b17b4af117` |
| `latent_r1/results/cache_orig.npz` | 35210756 | `ff2cee429d5371e20895c93aeeddce731ab19f5e336ded50627b0bca485e5d3f` |
| `latent_r1/results/cache_orig2.npz` | 37363052 | `287849e660c03d61eebfc97392d520ba3932823c96bd6825de81d432bb1b58c1` |

## 排除项（canonical=false）

| 组 | 文件数 | 大小 (MB) | 原因/模式 |
|---|---:|---:|---|
| 手机传感器全量记录（隐私，仅内部） | 1 | 75.3 | 全时段/多会话 541,658 行；不发布，canonical 仅用 phone_ref_1218_window.jsonl（16,514 行） |
| 测试/快速验证摄像头采集 | 16 | 1667.0 | smoke/test 数据，不作 canonical |
| 废弃/失败多模态采集 | 14 | 523.5 | 过曝/手机页失败/smoke；与 canonical 名称区分 |
| 双机位测试/失败采集 | 16 | 1.4 | 联调/掉线/失败尝试，只有 dual_dual_1218f 是 canonical |
| 旧探索数组与导出图片 | 87 | 2203.4 | 中间数组/日志/截图/模型校准产物；非原始数据集 |
| 辅助/未进主域标签 | 2 | 0.5 | label3 aux，不进主训练 |
| 音频探测/失败回路 | 15 | 13.4 | 弱声学耦合/探测/测试，排除 |
| 外部评测基准（eval-only） | 2 | 0.5 | 外部公开 benchmark，eval-only 不参与训练 |

## 口径备注
- `reports` 提到的「36 s 语音」与 `speech_train.wav` 实际 60.0 s 不符；本 manifest 以实际文件 60.0 s（2,880,000 samples, 2812 帧, 活跃 2783）为准。
- 音频/QPSK 与 R1-CV 文本多数结果目前为单 seed（音频 seed=0）；≥3 seeds 属第二批重训（C2）。
- 相机任务一律是 **action-conditioned**：使用未来动作 one-hot 预测未来帧；后续需给 no-action/action-shuffle 消融。
