# R1-CV 语料与模型说明

`code/r1_cv/` 包含 R1-CV 的代码、结果 JSON 和报告，但**不包含**以下内容：

- `chunks.json`：2400 个文本块（来自本地私人聊天语料，含隐私，未公开）；
- `bench_data.json`：外部公开基准的 eval-only 快照（可选，未纳入）；
- `.pt` 适配器与 decoder 权重（体积约 296 MB）；
- `lconv_messages.jsonl` 原始语料（不在仓库范围内）。

公开的统计与哈希：

- n_chunks = 2400（n_train 1920 / n_val 480；K=12 tokens，W=6）；
- 原始内部数据清单中记录 `sha256_chunks_json = 092505d2c56bd4be032407fd157bca462f36f1272308760b36dbebc553234d58`；
- 语料来自本地 AstrBot 记忆库，含个人信息，公开前需要脱敏/替换。模型权重只用于本地复现；脚本在 `code/r1_cv/`（`r1_cv.py`、`r1_cv_induction.py`、`decoder_exp.py`）。

结果数字见 `code/r1_cv/REPORT.md`、`r1_cv_results_main.json`、`induction_results_ind.json`、`decoder_results.json`。
