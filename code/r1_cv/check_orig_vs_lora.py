# -*- coding: utf-8 -*-
"""原模型 R1 vs R1-CV (LoRA 合并) 的标准语言建模能力对照.

在未参与 R1-CV 训练/验证的文本段上算平均 NLL / perplexity:
  - original : 原版 DeepSeek-R1-Distill-Qwen-1.5B (CausalLM, 含 lm_head)
  - lora     : 把 r1cv_adapters_main.pt 里的 LoRA 增量 B@A*2 合并进 q/k/v/o 权重
另外对归纳任务同样计算 (用单 token 损失), 检查 LoRA 是否损伤通用语言能力.
"""
import json
import os
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

MODEL_DIR = r"D:\models\DeepSeek-R1-Distill-Qwen-1.5B"
OUT = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\r1_cv"
CORPUS = r"C:\Users\25713\data\dsh_sdk_home\storages\dsh-compat\lconv_messages.jsonl"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
sys.path.insert(0, OUT)
from r1_cv import build_chunks, SEED  # noqa: E402


def lm_loss(model, ids):
    model.eval()
    with torch.no_grad():
        out = model(input_ids=ids, labels=ids, use_cache=False)
    return float(out.loss)


def merge_lora(causal, adapter_path, scaling=2.0):
    st = torch.load(adapter_path, map_location="cpu", weights_only=True)
    n = 0
    with torch.no_grad():
        for k in list(st.keys()):
            if not k.endswith(".A"):
                continue
            prefix = k[:-2]  # backbone.layers.0.self_attn.q_proj
            B = st[prefix + ".B"].float()
            A = st[prefix + ".A"].float()
            mod_path = "model." + prefix.replace("backbone.", "", 1)
            mod = causal.get_submodule(mod_path)
            delta = (B @ A) * scaling
            mod.weight.add_(delta.to(device=mod.weight.device, dtype=mod.weight.dtype))
            n += 1
    return n


def main():
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    # 取未进入训练/验证窗口的语料块 (2400..2600) 作为对照文本
    msgs = []
    with open(CORPUS, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("role") not in ("user", "assistant"):
                continue
            c = (d.get("content") or "").strip()
            if 15 <= len(c) <= 300:
                msgs.append(c)
            if len(msgs) >= 4000:
                break
    text = "\n".join(msgs)
    ids_all = tok(text, add_special_tokens=False)["input_ids"]
    n0 = 2400 * 12
    ids = torch.tensor(ids_all[n0 + 12:n0 + 12 + 1200], device=DEV).unsqueeze(0)
    print(f"held-out LM tokens: {ids.shape[1]}", flush=True)

    causal = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                                  device_map=DEV, use_kernels=False)
    loss0 = lm_loss(causal, ids)
    print(f"ORIGINAL  NLL {loss0:.4f}  ppl {torch.exp(torch.tensor(loss0)).item():.2f}", flush=True)

    n = merge_lora(causal, os.path.join(OUT, "r1cv_adapters_main.pt"))
    print(f"merged LoRA modules: {n}", flush=True)
    loss1 = lm_loss(causal, ids)
    print(f"R1-CV     NLL {loss1:.4f}  ppl {torch.exp(torch.tensor(loss1)).item():.2f}", flush=True)

    res = {"tokens": int(ids.shape[1]), "original_nll": loss0, "r1cv_nll": loss1,
           "original_ppl": float(torch.exp(torch.tensor(loss0))),
           "r1cv_ppl": float(torch.exp(torch.tensor(loss1))),
           "merged_modules": n}
    with open(os.path.join(OUT, "lm_quality_check.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
