# -*- coding: utf-8 -*-
"""Evaluate R1 / R1+LoRA / R1-CV on public multiple-choice AI benchmarks.

Three evaluators on the same sampled questions (bench_data.json):
  original   : DeepSeek-R1-Distill-Qwen-1.5B, text token mode, letter logits
  lora_merged: same model with the main R1-CV LoRA deltas merged in (text token mode)
  r1cv       : continuous-vector next-chunk predictor + option-vector matching
               (decoder = nearest neighbour among 4 option chunks / 4 letter chunks)
"""
import gc
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

MODEL_DIR = r"D:\models\DeepSeek-R1-Distill-Qwen-1.5B"
OUT = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\r1_cv"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
K = 12
W = 6
MAX_PROMPT_TOK = 900
sys.path.insert(0, OUT)
from r1_cv import R1CV, wrap_lora


def build_text(item, bench):
    q = item["question"].strip()
    opts = item["options"]
    zh = bench == "C-Eval"
    if len(q) > 600:
        q = q[:200] + " ... " + q[-350:]
    if zh:
        head = "请回答下面的单项选择题，只回复选项字母（A/B/C/D）。"
        tail = "答案："
    else:
        head = "Answer the following multiple-choice question. Reply with only the option letter (A, B, C, or D)."
        tail = "Answer:"
    lines = [head, "", q, ""] + [f"{L}. {opt}" for L, opt in zip("ABCD", opts)] + ["", tail]
    return "\n".join(lines), zh


def chat_text(tok, user_text):
    return tok.apply_chat_template([{"role": "user", "content": user_text}],
                                   tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def eval_text(model, tok, items, bench, idmap, bs=8):
    model.eval()
    preds = []
    n_tok = 0
    prompts = []
    for it in items:
        user, _ = build_text(it, bench)
        prompts.append(chat_text(tok, user))
    for i in range(0, len(prompts), bs):
        batch = prompts[i:i + bs]
        enc = tok(batch, add_special_tokens=False, padding=True, return_tensors="pt")
        n_tok = max(n_tok, int(enc["input_ids"].shape[1]))
        enc = {k: v.to(DEV) for k, v in enc.items()}
        out = model(**enc)
        last = out.logits[:, -1, :]
        scores = torch.stack([last[:, idmap[L]] for L in "ABCD"], 1)
        preds += scores.argmax(1).cpu().tolist()
    acc = sum(int(p == it["answer"]) for p, it in zip(preds, items)) / len(items)
    return preds, acc, n_tok


def merge_lora(causal, adapter_path, scaling=2.0):
    st = torch.load(adapter_path, map_location="cpu", weights_only=True)
    n = 0
    with torch.no_grad():
        for k in list(st.keys()):
            if not k.endswith(".A"):
                continue
            prefix = k[:-2]
            B = st[prefix + ".B"].float()
            A = st[prefix + ".A"].float()
            mod = causal.get_submodule("model." + prefix.replace("backbone.", "", 1))
            mod.weight.add_(((B @ A) * scaling).to(device=mod.weight.device, dtype=mod.weight.dtype))
            n += 1
    return n


def make_chunk_ids(tok, text, pad_id):
    ids = tok.encode(text, add_special_tokens=False)[:K]
    if len(ids) < K:
        ids = ids + [pad_id] * (K - len(ids))
    return ids[:K]


@torch.no_grad()
def encode(backbone, chunk_list, bs=256):
    out = []
    for i in range(0, len(chunk_list), bs):
        ids = torch.tensor(chunk_list[i:i + bs], device=DEV)
        o = backbone(input_ids=ids, use_cache=False)
        out.append(o.last_hidden_state[:, -1].float().cpu())
    return torch.cat(out)


@torch.no_grad()
def eval_vector(model, enc_backbone, tok, items, bench, mu, pad_id, bs=64):
    """R1-CV: context = last W chunks of 12 tokens -> zhat; match against option chunks."""
    model.eval()
    H = enc_backbone.config.hidden_size
    ctx_chunks, ctx_sel, cand_letter, cand_opt, meta = [], [], [], [], []
    for it in items:
        user, zh = build_text(it, bench)
        ids = tok.encode(user, add_special_tokens=False)
        if len(ids) > W * K:
            ids = ids[-W * K:]
        if len(ids) < W * K:
            ids = [pad_id] * (W * K - len(ids)) + ids
        base = len(ctx_chunks)
        for w in range(W):
            ctx_chunks.append(ids[w * K:(w + 1) * K])
        ctx_sel.append(list(range(base, base + W)))
        opts = it["options"]
        for L in "ABCD":
            cand_letter.append(make_chunk_ids(tok, L, pad_id))
            cand_opt.append(make_chunk_ids(tok, f"{L}. {opts['ABCD'.index(L)]}", pad_id))
    # encode everything in one pass (context chunks + candidates)
    all_chunks = ctx_chunks + cand_letter + cand_opt
    z_raw = encode(enc_backbone, all_chunks)
    z = F.normalize(z_raw - mu, dim=-1)
    sel = torch.tensor(ctx_sel)  # (N, W)
    Zc = z[sel].to(DEV)          # (N, W, H)
    N = len(items)
    off_l = len(ctx_chunks)
    off_o = off_l + len(cand_letter)
    Zl = z[off_l:off_o].reshape(N, 4, H).to(DEV)
    Zo = z[off_o:off_o + len(cand_opt)].reshape(N, 4, H).to(DEV)
    pred_l, pred_o = [], []
    for i in range(0, N, bs):
        j = min(i + bs, N)
        zhat = model(Zc[i:j])  # (b, H) normalized
        sl = torch.einsum("bh,bkh->bk", zhat, Zl[i:j])
        so = torch.einsum("bh,bkh->bk", zhat, Zo[i:j])
        pred_l += sl.argmax(1).cpu().tolist()
        pred_o += so.argmax(1).cpu().tolist()
    al = sum(int(p == it["answer"]) for p, it in zip(pred_l, items)) / N
    ao = sum(int(p == it["answer"]) for p, it in zip(pred_o, items)) / N
    return pred_l, al, pred_o, ao


def main():
    t0 = time.time()
    data = json.load(open(os.path.join(OUT, "bench_data.json"), encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    idmap = {}
    for L in "ABCD":
        ids = tok.encode(L, add_special_tokens=False)
        assert len(ids) == 1, (L, ids)
        idmap[L] = ids[0]
    print("letter ids", idmap, flush=True)
    res = {"samples": {b: len(v["items"]) for b, v in data.items()},
           "chance": 0.25, "prompt_max_tokens": {}, "results": {}}

    causal = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                                  device_map=DEV, use_kernels=False)
    for bench, obj in data.items():
        items = obj["items"]
        preds, acc, ntok = eval_text(causal, tok, items, bench, idmap)
        res["results"].setdefault(bench, {})["original"] = {"acc": acc, "max_tokens": ntok, "preds": preds}
        res["prompt_max_tokens"][bench] = ntok
        print(f"[ORIGINAL] {bench}: acc={acc:.3f} n={len(items)} max_tokens={ntok}", flush=True)

    n = merge_lora(causal, os.path.join(OUT, "r1cv_adapters_main.pt"))
    print("merged lora modules", n, flush=True)
    for bench, obj in data.items():
        items = obj["items"]
        preds, acc, ntok = eval_text(causal, tok, items, bench, idmap)
        res["results"][bench]["lora_merged"] = {"acc": acc, "preds": preds}
        print(f"[LORA]     {bench}: acc={acc:.3f} n={len(items)}", flush=True)
    del causal
    gc.collect()
    torch.cuda.empty_cache()

    # ---------- R1-CV continuous vector mode ----------
    backbone = AutoModel.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                         device_map=DEV, use_kernels=False)
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.eval()
    H = backbone.config.hidden_size
    emb_std = float(backbone.get_input_embeddings().weight.float().std())
    # recompute mu / z_std / in_scale exactly as in r1_cv training
    chunks = json.load(open(os.path.join(OUT, "chunks.json"), encoding="utf-8"))
    z_raw = encode(backbone, chunks["ids"])
    n_train = int(len(chunks["ids"]) * 0.8)
    mu = z_raw[:n_train].mean(0, keepdim=True)
    z_norm = F.normalize(z_raw - mu, dim=-1)
    z_std = float(z_norm.std())
    in_scale = emb_std / z_std
    print(f"R1-CV H={H} emb_std={emb_std:.4f} z_std={z_std:.4f} in_scale={in_scale:.4f}", flush=True)

    n_lora = wrap_lora(backbone, r=16, alpha=32)
    model = R1CV(backbone, H, in_scale).to(DEV)
    st = torch.load(os.path.join(OUT, "r1cv_adapters_main.pt"), map_location="cpu", weights_only=True)
    have = set(model.state_dict().keys())
    missing = [k for k in st if k not in have]
    print(f"wrapped {n_lora} lora modules, adapters keys={len(st)}, missing={len(missing)}", flush=True)
    if missing:
        print("MISSING", missing[:5], flush=True)
    model.load_state_dict(st, strict=False)
    pad_id = tok.encode(".", add_special_tokens=False)[0]
    print("pad token id", pad_id, flush=True)

    for bench, obj in data.items():
        items = obj["items"]
        pl, al, po, ao = eval_vector(model, backbone, tok, items, bench, mu, pad_id)
        res["results"][bench]["r1cv_letter"] = {"acc": al, "preds": pl}
        res["results"][bench]["r1cv_option"] = {"acc": ao, "preds": po}
        print(f"[R1-CV]    {bench}: letter_acc={al:.3f} option_acc={ao:.3f} n={len(items)}", flush=True)

    res["elapsed_s"] = time.time() - t0
    with open(os.path.join(OUT, "bench_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("saved bench_results.json", res["elapsed_s"], flush=True)

    print("\n=== SUMMARY ===")
    print(f"{'bench':16s} {'n':>4s} {'orig':>6s} {'lora':>6s} {'cv_let':>7s} {'cv_opt':>7s}")
    for bench in data:
        r = res["results"][bench]
        print(f"{bench:16s} {len(data[bench]['items']):4d} {r['original']['acc']:6.3f} "
              f"{r['lora_merged']['acc']:6.3f} {r['r1cv_letter']['acc']:7.3f} {r['r1cv_option']['acc']:7.3f}")


if __name__ == "__main__":
    main()
