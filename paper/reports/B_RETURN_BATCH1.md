# B 对话 → A 对话：第一批回传（manifest / 口径修正 / 等比特预算表）

日期：2026-12-18。所有数字均来自现有本地文件；未改动原始数据。

## 1. Canonical 数据 manifest（新增）
- 主表：`C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\DATASET_MANIFEST.md`
- 机器可读：`C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\DATASET_MANIFEST.json`
- 逐文件 sha256：`C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\DATASET_MANIFEST.sha256`
- 生成脚本：`C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\tools\build_manifest.py`

规模：canonical 2733 个文件 / 6.41 GB；sha256 2733 行。
逐域清单：
| 域 | 文件数 | 大小 MB | 时长/样本 | Canonical |
|---|---:|---:|---|---|
| camera_selfex | 60 | 2202.1 | 10 轮，每轮 125–130 s/3743–3896 帧（30 fps） | 是；cam_test/webcam/cam_serial23 排除 |
| multimodal_light_sensor | 2617 | 3945.9 | 9 个 mm capture ×4 文件 + phone_ref1218.jsonl + dual_1218f（PC 1795 帧@30fps / 手机 779 帧@~10.1fps）+ dual_track_pairs.npz + dual_pairs_clean.npz | 是；mm_move_1218 过曝、mm_coplanar_1218 失败、dualtest/smoke 排除 |
| sensor_mechanical | 45 | 68.1 | label2 477.54 s + label5 172.92 s + audio + alignment + frames 36 png | 是；label3 为 aux，spark_play_1812 排除 |
| audio_wave | 5 | 5.8 | speech_train.wav 60.0 s/2,880,000 samples/2812 帧（活跃 2783，2450/333）+ 4 个生成脚本 | 是；speech_test/probe/loop 等排除 |
| r1_cv_text | 1 | 0.3 | chunks.json 2400 条（train 1920/test 480，K12 W6，seed0） | 是；bench_data.json 为外部 eval-only，不参与训练 |
| latent_r1_derived | 5 | 183.7 | cache_*.npz（orig 2732 / orig2 2899 / dist 2895 / far 2830 / close 2896 窗） | 是（derived） |

Table 1 已逐域列出文件、时长/样本、采样率、通道、动作/标签、切分、canonical、排除项，可直接作为论文 Table 1。
隐私/发布口径：`DATASET_MANIFEST.md` 顶部明确原始视频/音频/手机传感器含房间与室友声音，不发布原始视频/音频；发布口径为 ROI/特征/统计。

备注：`phone_ref1218.jsonl` 共 541,658 行，含多个会话；manifest 已注明该文件为多会话，若只取 capture 窗口请按 fts/meta 裁剪。`dual_1218f` 手机目录 779 帧约 10.1 fps，与 PC 30 fps 非等频。

## 2. 报告口径修正（只改文字，不动数据）
### 2.1 `C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\audio_wave\report_wave.md`
- 第 4 行：删除「128bit 连续 vs 28bit VQ」的不等比结论，改为表 2 同比特对照（8 bit：VQ 8.32 dB vs 连续 d=8@1bit −0.04 dB；16 bit：9.92 vs 7.42 dB；32 bit：VQ 28bit 10.90 vs 连续 d=8@4bit 10.83 dB 基本打平）；注明 211× 是 token 数/前向速度压缩比，不是连续 vs 离散本身。
- 第 10 行：采集时长按文件改为 60 s（2,880,000 samples / 2812 帧 / 活跃 2783）。
- 第 36 行：重写同比特预算对比并明确「不能得出连续优于离散的结论」；注明连续 float32 d16/d32 对应 512/1024 bit 上界，非等比特。
- 第 97 行：结论限定为未量化 float 且标注当前单 seed，需补 ≥3 seeds。
- grep 验证：`同比特|60 s|211×` 均命中（4/10/36/97 等行）。

### 2.2 `C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\latent_r1\REPORT.md`
- 第 11 行：新增审稿口径约定（persistence / ridge_action / ridge_window 同表；round_z 统一标注整轮 transductive/oracle；同表给因果版 early_z100；close 0.885 为按动作均值预测可达，非细节恢复，不能当 close 成功）。
- 主相机表与 2. R1-CV 表：补 persistence、ridge_action（orig2 0.699 / dist 0.582 / far −47.37 / close −2.345）以及 ridge_window 闭式基线；persistence 行（原主表）orig2 −0.291 / dist −0.545 / far −0.533 / close −0.507；R1-CV 表 persistence val −0.740。
- 第 48/51 行：211× 注记（1 super-token vs 75 离散 token 的 token 数/前向速度比，不是精度/信息密度证据；离散期望 194.5 bit vs latent float32 256/1024 bit，非等比特）。
- 第 95 行起：DA 表补 persistence、ridge_action、round_z（整轮 transductive/oracle）、per_action_z（整轮 transductive/oracle；close 0.885 为按动作均值预测可达，非细节恢复，不能当 close 成功）、early_z100（因果在线：orig2 −0.125 / dist 0.836 / far 0.878 / close 0.438）。
- 第 109/128 行：加粗「close 0.885 …不能当 close 成功」。
- quick 表补 persistence/ridge_action/ridge_window/round_z/early_z100 行；R1-CV w16 early_z100 标「— / 需补实验」。
- 第 141–154 行：新 5 轮表补 persistence/ridge_action 行（标需补实验）；round_z 改标整轮 transductive/oracle；补 early_z100 因果在线（均值/范围）：ridge 0.677（0.552~0.741）；w16 snap 0.626（0.507~0.695）/ free 0.634；da_ss05 snap 0.625（0.499~0.701）/ free 0.623。
- grep 验证：`persistence|round_z|early_z100|close 0\.885|不能当 close` 均命中；无未标注 round_z 的主表行。

## 3. 等比特/等预算对照表（新增）
文件：`C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\COMPUTE_BUDGET_TABLE.md`（10,407 bytes）
要点（逐项 bit/帧、token 数、参数量、数据量、seed 数）：
- audio_wave 表 1/2 全行：连续 token d=8/16/32（M=0,1,2,4 步）；d8 M0 182,761；d16 M0 207,345 / M1 209,393 / M2 211,441 / M4 215,537；d32 M0 256,513 / M2 264,705；d8 M2 184,809。语音 2450 train / 333 val 帧，seed=1。同比特结论：8/16 bit VQ 胜，32 bit 打平；单 seed。
- latent_r1：离散 75 token = 194.5 bit/窗，离散 head 23,055 可训练 + 1.543B 冻结，seed=2（R² 0.497/0.254 score）；连续 d8 = 256 bit/窗（float32 上界），108,311 可训练，R² 0.629/0.450；d32 = 1024 bit/窗，151,343 可训练，R² 0.645/0.455；ridge_window 270 维 4065 参数、8640 bit 输入，R² 0.718/0.602。硬伤：真实连续模型仍未超过线性 ridge。
- spark-phys camera：ridge_action 1,155 参数 R² 0.8838；CamTCN action 39,279 参数 seed=3，r2_seed0 0.820；CamTCN noaction 38,079 参数 seed=3，r2_seed0 −186.5；连续 token 闭环模型需补实验。
- 缺口矩阵明确：当前没有任何格子同时满足「同 bit + 同 token 数 + 同参数量 + ≥3 seed + 超线性」全部条件；最大缺口为连续 token 对照与多 seed。

## 4. 未解决项 / 标「需补实验」的格子
- audio_wave：语音 tokenizer 目前单 seed（seed=0），需补 ≥3 seeds；VQ 码本利用率低（val code_usage 稀疏），但现有数据不能证明同 bit 下连续+量化更优。
- latent_r1：R1-CV w16 early_z100（quick 表所示）尚未计算；新 5 轮 persistence / ridge_action 尚未计算（已在表内标需补实验）；close 0.885 非细节恢复（动作饱和），不能算 close 成功。
- camera_selfex：无动作消融与 ≥3 seed 的均衡对照待 C2；跨域/迁移（视觉、力学、音频三域最小管线）待 C3。
- 多模态：phone_ref1218.jsonl 为多会话合并，使用前需按 capture 窗口截取；双机位为单次同步采集（PC 30fps / 手机 ~10.1fps），同步误差与标定误差待 C4/3D 校验；原始视频/音频含隐私，只保留统计/ROI 发布口径。
- r1_cv_text：bench_data.json 为外部 benchmark，仅 eval-only，不入训练。
