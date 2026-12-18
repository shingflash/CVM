# -*- coding: utf-8 -*-
"""可学习解码器：把 R1-CV 的连续输出 z_hat 解码回文本（替代 bank 最近邻检索）。

设计:
  - 8192 词表: 语料 token 频次 top-8192 的全局 token id (覆盖 chunks 全部 3314 个 token)
  - 解码器输入: z (1536 维) + 上一步 token 在冻结 R1 embedding 矩阵中的行向量
  - 隐藏态 GRUCell(512) -> Linear(512->1536) -> 与冻结 R1 lm_head 的 8192 行做内积 -> 8192 维词表分布
  - 阶段 A: 用真实 chunk 向量训练解码器重构 (z -> 12 tokens), 检验 z 是否可解码
  - 阶段 B: 现有 R1-CV 主适配器 + 阶段 A 解码器 (未联合训练) 解码 z_hat
  - 阶段 C: R1-CV (LoRA+adapter) 与解码器联合训练, loss = MSE(z_hat, z) + 0.05 * CE(dec(z_hat), 目标块 tokens)
"""
import json
import os
import sys
import time
from collections import Counter
from difflib import SequenceMatcher

import torch
import torch.nn as nn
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
K = 12
W = 6
N_CHUNKS = 2400
TRAIN_FRAC = 0.8
V_DEC = 8192
DH = 512
SEED = 0
sys.path.insert(0, OUT)
from r1_cv import R1CV, wrap_lora, encode_chunks, make_windows, retrieve_metrics  # noqa: E402


class ChunkDecoder(nn.Module):
    def __init__(self, emb_rows, lm_rows, vocab_ids, bos_row, H, dh=DH):
        super().__init__()
        self.H = H
        self.dh = dh
        self.V = int(vocab_ids.numel())
        V = self.V
        self.register_buffer("emb_rows", torch.cat([emb_rows, bos_row[None]], 0).float())  # (V+1, H)
        self.register_buffer("lm_rows", lm_rows.float())                                    # (V, H)
        self.register_buffer("vocab_ids", vocab_ids.long())
        self.W_z = nn.Linear(H, dh)
        self.W_in = nn.Linear(2 * H, dh)
        self.cell = nn.GRUCell(dh, dh)
        self.W_out = nn.Linear(dh, H)

    def logits_all(self, z, tgt_local):
        """z: (B,H); tgt_local: (B,K) local ids -> (B,K,V) logits teacher-forced."""
        B = z.shape[0]
        h = torch.tanh(self.W_z(z))
        prev = torch.full((B,), self.V, device=z.device, dtype=torch.long)  # BOS row
        outs = []
        for t in range(tgt_local.shape[1]):
            e = self.emb_rows[prev]
            inp = F.relu(self.W_in(torch.cat([e, z], -1)))
            h = self.cell(inp, h)
            outs.append(self.W_out(h) @ self.lm_rows.T)
            prev = tgt_local[:, t]
        return torch.stack(outs, 1)

    @torch.no_grad()
    def generate(self, z, steps=K):
        B = z.shape[0]
        h = torch.tanh(self.W_z(z))
        prev = torch.full((B,), self.V, device=z.device, dtype=torch.long)
        out = []
        for _ in range(steps):
            e = self.emb_rows[prev]
            inp = F.relu(self.W_in(torch.cat([e, z], -1)))
            h = self.cell(inp, h)
            lg = self.W_out(h) @ self.lm_rows.T
            pred = lg.argmax(-1)
            out.append(self.vocab_ids[pred])
            prev = pred
        return torch.stack(out, 1)


def decode_metrics(dec, zhat, tgt_global, tok):
    gen = dec.generate(zhat)  # global ids (N,K)
    exact = float((gen == tgt_global).all(1).float().mean())
    toks = float((gen == tgt_global).float().mean())
    sims = []
    for g, t in zip(gen.cpu().tolist(), tgt_global.cpu().tolist()):
        a = tok.decode(g, skip_special_tokens=False)
        b = tok.decode(t, skip_special_tokens=False)
        sims.append(SequenceMatcher(None, a, b).ratio())
    return gen, exact, toks, float(sum(sims) / len(sims))


def train_decoder(dec, z_tr, ids_tr, z_va, ids_va, tok, epochs=15, bs=64, lr=1e-3):
    opt = torch.optim.AdamW(dec.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = torch.Generator(device="cpu").manual_seed(SEED + 11)
    best = None
    best_state = None
    t0 = time.time()
    for ep in range(epochs):
        dec.train()
        perm = torch.randperm(len(z_tr), generator=rng)
        tot, n = 0.0, 0
        for s in range(0, len(z_tr), bs):
            j = perm[s:s + bs]
            opt.zero_grad()
            lg = dec.logits_all(z_tr[j], ids_tr[j])
            loss = F.cross_entropy(lg.reshape(-1, dec.V), ids_tr[j].reshape(-1))
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(j)
            n += len(j)
        sched.step()
        dec.eval()
        with torch.no_grad():
            va = float(F.cross_entropy(dec.logits_all(z_va, ids_va).reshape(-1, dec.V),
                                       ids_va.reshape(-1)))
        if best is None or va < best:
            best = va
            best_state = {k: v.detach().clone() for k, v in dec.state_dict().items()}
        if ep == 0 or (ep + 1) % 3 == 0 or ep == epochs - 1:
            print(f"[dec] ep {ep+1}/{epochs} train_ce {tot/n:.4f} val_ce {va:.4f} {time.time()-t0:.0f}s", flush=True)
    dec.load_state_dict(best_state)
    dec.eval()
    return dec, best


def train_joint(backbone, dec, z, chunk_ids, n_train, tok, epochs=25, bs=64, lr_lora=3e-4, lr_io=1e-3,
                lr_dec=5e-4, ce_w=0.05, in_scale=1.0):
    h = backbone.config.hidden_size
    model = R1CV(backbone, h, in_scale).to(DEV)
    dec = dec.to(DEV)
    lora_params = [p for n_, p in model.named_parameters() if "backbone" in n_ and p.requires_grad]
    io_params = [p for n_, p in model.named_parameters() if "backbone" not in n_ and p.requires_grad]
    dec_params = list(dec.parameters())
    opt = torch.optim.AdamW([
        {"params": io_params, "lr": lr_io},
        {"params": lora_params, "lr": lr_lora},
        {"params": dec_params, "lr": lr_dec},
    ], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    Xtr, Ytr = make_windows(z, W, n_train)
    Xva, Yva = make_windows(z, n_train, len(z))
    Ttr = chunk_ids[n_train:]  # not used
    Ytr_ids = torch.tensor([chunk_ids[i] for i in range(W, n_train)], dtype=torch.long)
    Yva_ids = torch.tensor([chunk_ids[i] for i in range(n_train, len(z))], dtype=torch.long)
    l2l = dec.l2l_buf if hasattr(dec, "l2l_buf") else None
    # local-index lookup
    full_v = 0
    # build local map on the fly from vocab_ids (size max_id+1)
    max_id = int(dec.vocab_ids.max().item())
    lmap = torch.full((max_id + 1,), -1, dtype=torch.long)
    lmap[dec.vocab_ids.cpu()] = torch.arange(dec.V)
    Xtr_g, Ytr_g = Xtr.to(DEV), Ytr.to(DEV)
    Xva_g, Yva_g = Xva.to(DEV), Yva.to(DEV)
    Ytr_ids_g, Yva_ids_g = Ytr_ids.to(DEV), Yva_ids.to(DEV)
    Ytr_loc, Yva_loc = lmap[Ytr_ids], lmap[Yva_ids]
    assert (Ytr_loc >= 0).all() and (Yva_loc >= 0).all()
    Ytr_loc_g, Yva_loc_g = Ytr_loc.to(DEV), Yva_loc.to(DEV)

    rng = torch.Generator(device="cpu").manual_seed(SEED + 21)
    best = None
    best_state = None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        dec.train()
        perm = torch.randperm(len(Xtr), generator=rng)
        tot_mse, tot_ce, n = 0.0, 0.0, 0
        for s in range(0, len(Xtr), bs):
            j = perm[s:s + bs]
            opt.zero_grad()
            zhat = model(Xtr_g[j])
            # decoder CE: teacher forcing with true target tokens
            lg = dec.logits_all(zhat, Ytr_loc_g[j])
            ce = F.cross_entropy(lg.reshape(-1, dec.V), Ytr_loc_g[j].reshape(-1))
            mse = F.mse_loss(zhat, Ytr_g[j])
            loss = mse + ce_w * ce
            loss.backward()
            opt.step()
            tot_mse += float(mse.detach()) * len(j)
            tot_ce += float(ce.detach()) * len(j)
            n += len(j)
        sched.step()
        model.eval()
        dec.eval()
        with torch.no_grad():
            zhat_va = model(Xva_g)
            va_mse = float(F.mse_loss(zhat_va, Yva_g))
            va_ce = float(F.cross_entropy(dec.logits_all(zhat_va, Yva_loc_g).reshape(-1, dec.V),
                                          Yva_loc_g.reshape(-1)))
            va_loss = va_mse + ce_w * va_ce
        if best is None or va_loss < best - 1e-9:
            best = va_loss
            best_state = {
                "model": {k: v.detach().clone() for k, v in model.state_dict().items()
                          if ("backbone" in k and v.requires_grad) or "backbone" not in k},
                "dec": {k: v.detach().clone() for k, v in dec.state_dict().items()},
            }
        if ep == 0 or (ep + 1) % 5 == 0 or ep == epochs - 1:
            print(f"[joint] ep {ep+1}/{epochs} tr_mse {tot_mse/n:.4f} tr_ce {tot_ce/n:.4f} "
                  f"va_mse {va_mse:.4f} va_ce {va_ce:.4f} {time.time()-t0:.0f}s", flush=True)
    model.load_state_dict(best_state["model"], strict=False)
    dec.load_state_dict(best_state["dec"])
    model.eval()
    dec.eval()
    return model, dec, best


def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    chunks = json.load(open(os.path.join(OUT, "chunks.json"), encoding="utf-8"))
    chunk_ids = chunks["ids"]
    texts = chunks["texts"]
    n = len(chunk_ids)
    n_train = int(n * TRAIN_FRAC)
    print(f"chunks={n} train={n_train} K={K} W={W}", flush=True)

    print("loading R1 (causal) ...", flush=True)
    causal = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                                  device_map=DEV, use_kernels=False)
    for p in causal.parameters():
        p.requires_grad_(False)
    causal.eval()
    backbone = causal.model
    emb_w = causal.get_input_embeddings().weight
    lm_w = causal.lm_head.weight
    H = backbone.config.hidden_size

    # frozen encoder z (same recipe as r1_cv.py)
    z_raw = encode_chunks(backbone, chunk_ids).float()
    mu = z_raw[:n_train].mean(0, keepdim=True)
    z = F.normalize(z_raw - mu, dim=-1)
    z_std = float(z.std())
    emb_std = float(emb_w.float().std())
    in_scale = emb_std / z_std
    z_g = z.to(DEV)
    print(f"encoded z, in_scale={in_scale:.4f} {time.time()-t0:.0f}s", flush=True)

    # ---- 8192-token vocab: corpus-frequency top-8192 (covering all chunk tokens) ----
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
    all_ids = tok("\n".join(msgs), add_special_tokens=False)["input_ids"]
    cnt = Counter(all_ids)
    chunk_tokens = set(x for r in chunk_ids for x in r)
    top = [t for t, _ in cnt.most_common()]
    chosen = []
    seen = set()
    for t in top:
        if t in chunk_tokens or len(chosen) < V_DEC - len(chunk_tokens):
            chosen.append(t)
            seen.add(t)
        if len(chosen) >= V_DEC:
            break
    for t in chunk_tokens:
        if t not in seen and len(chosen) < V_DEC:
            chosen.append(t)
            seen.add(t)
    vocab_ids = torch.tensor(chosen, dtype=torch.long)
    cov = sum(1 for t in chunk_tokens if t in seen)
    print(f"vocab={len(chosen)} chunk_token_coverage={cov}/{len(chunk_tokens)} corpus_tokens={len(all_ids)}",
          flush=True)
    emb_rows = emb_w[vocab_ids.to(DEV)].detach().float().cpu()
    lm_rows = lm_w[vocab_ids.to(DEV)].detach().float().cpu()
    bos_id = tok.eos_token_id
    bos_row = emb_w[bos_id].detach().float().cpu()

    dec = ChunkDecoder(emb_rows, lm_rows, vocab_ids.cpu(), bos_row, H).to(DEV)
    # local index lookup helper buffer on decoder object (not a state_dict entry? use plain attr)
    max_id = len(emb_w)
    lmap = torch.full((max_id,), -1, dtype=torch.long)
    lmap[vocab_ids] = torch.arange(len(vocab_ids))
    dec.l2l_buf = lmap

    z_tr = z[:n_train].to(DEV)
    z_va = z[n_train:].to(DEV)
    ids_tr = torch.tensor([chunk_ids[i] for i in range(0, n_train)], dtype=torch.long)
    ids_va = torch.tensor([chunk_ids[i] for i in range(n_train, n)], dtype=torch.long)
    tgt_tr = lmap[ids_tr].to(DEV)
    tgt_va = lmap[ids_va].to(DEV)

    # ---- Stage A: decoder reconstruction on true z ----
    print("Stage A: train decoder on true chunk vectors ...", flush=True)
    dec, best_ce = train_decoder(dec, z_tr, tgt_tr, z_va, tgt_va, tok, epochs=15, bs=64, lr=1e-3)
    genA, exA, tokA, simA = decode_metrics(dec, z_va, ids_va.to(DEV), tok)
    print(f"[A] recon: greedy_exact={exA:.3f} token_acc={tokA:.3f} char_sim={simA:.3f} val_ce={best_ce:.3f}",
          flush=True)
    for j in range(4):
        print("  A tgt:", repr(texts[n_train + j][:80]), "| dec:", repr(tok.decode(genA[j].cpu().tolist())[:80]),
              flush=True)

    Xva, Yva = make_windows(z, n_train, n)
    true_idx = torch.arange(n_train, n)

    # ---- Stage B: main adapters + decoder A (no joint training) ----
    print("Stage B: existing main R1-CV adapters + decoder A ...", flush=True)
    wrap_lora(backbone, r=16, alpha=32)
    model_b = R1CV(backbone, H, in_scale).to(DEV)
    st = torch.load(os.path.join(OUT, "r1cv_adapters_main.pt"), map_location="cpu", weights_only=True)
    model_b.load_state_dict(st, strict=False)
    model_b.eval()
    with torch.no_grad():
        zhat_b = model_b(Xva.to(DEV)).cpu()
    mb = retrieve_metrics(zhat_b, Yva.cpu(), z, texts, None, true_idx)
    genB, exB, tokB, simB = decode_metrics(dec, zhat_b.to(DEV), ids_va.to(DEV), tok)
    print(f"[B] bank: cos={mb['cos']:.4f} top1={mb['top1']:.4f} top5={mb['top5']:.4f} "
          f"text1={mb['text_match1']:.4f} | dec: exact={exB:.4f} token_acc={tokB:.4f} char_sim={simB:.4f}",
          flush=True)
    for j in range(4):
        print("  B tgt:", repr(texts[n_train + j][:80]), "| dec:", repr(tok.decode(genB[j].cpu().tolist())[:80]),
              flush=True)
    res = {"chunks": n, "n_train": n_train, "vocab": len(chosen), "K": K, "W": W,
           "stageA": {"val_ce": best_ce, "greedy_exact": exA, "token_acc": tokA, "char_sim": simA},
           "stageB": {"bank": mb, "dec": {"exact": exB, "token_acc": tokB, "char_sim": simB}}}
    with open(os.path.join(OUT, "decoder_stageAB.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    inner = {k: v.detach().clone() for k, v in dec.state_dict().items()}
    torch.save(inner, os.path.join(OUT, "decoder_v8192.pt"))
    del model_b
    del causal
    del backbone, emb_w, lm_w
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    # ---- Stage C: joint training from scratch (R1-CV + decoder) ----
    print("Stage C: joint training R1-CV + decoder ...", flush=True)
    torch.manual_seed(SEED)
    causal2 = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                                   device_map=DEV, use_kernels=False)
    for p in causal2.parameters():
        p.requires_grad_(False)
    causal2.eval()
    backbone2 = causal2.model
    wrap_lora(backbone2, r=16, alpha=32)
    dec2 = ChunkDecoder(emb_rows, lm_rows, vocab_ids.cpu(), bos_row, H).to(DEV)
    dec2.load_state_dict(dec.state_dict())
    dec2.l2l_buf = lmap
    model_c, dec2, best_loss = train_joint(backbone2, dec2, z, chunk_ids, n_train, tok, epochs=25, bs=64,
                                           ce_w=0.05, in_scale=in_scale)
    with torch.no_grad():
        zhat_c = model_c(Xva.to(DEV)).cpu()
    mc = retrieve_metrics(zhat_c, Yva.cpu(), z, texts, None, true_idx)
    genC, exC, tokC, simC = decode_metrics(dec2, zhat_c.to(DEV), ids_va.to(DEV), tok)
    print(f"[C] bank: cos={mc['cos']:.4f} top1={mc['top1']:.4f} top5={mc['top5']:.4f} "
          f"text1={mc['text_match1']:.4f} | dec: exact={exC:.4f} token_acc={tokC:.4f} char_sim={simC:.4f}",
          flush=True)
    for j in range(4):
        print("  C tgt:", repr(texts[n_train + j][:80]), "| dec:", repr(tok.decode(genC[j].cpu().tolist())[:80]),
              flush=True)
    res["stageC"] = {"bank": mc, "dec": {"exact": exC, "token_acc": tokC, "char_sim": simC}}
    st_c = {k: v.detach().cpu() for k, v in model_c.state_dict().items()
            if ("backbone" in k and ("A" in k or "B" in k)) or "backbone" not in k}
    st_c = {k: v for k, v in st_c.items() if "base" not in k}
    torch.save(st_c, os.path.join(OUT, "r1cv_decoder_adapters_joint.pt"))
    torch.save({k: v.detach().cpu() for k, v in dec2.state_dict().items()},
               os.path.join(OUT, "decoder_v8192_joint.pt"))
    with open(os.path.join(OUT, "decoder_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    res["elapsed_s"] = time.time() - t0
    print("done", res["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
