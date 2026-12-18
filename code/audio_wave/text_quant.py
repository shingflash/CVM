# -*- coding: utf-8 -*-
"""d=128 continuous wave token: how many bits/dim shrink it to a discrete token
and still carry the 128 text bits exactly?"""
import json
import os
import time
import numpy as np
import torch
import wave_exp as W
import text_in_wave as T
import text_density as D

OUT = W.OUT

def main():
    t0 = time.time()
    D.setup(64)
    rng = np.random.default_rng(0)
    text_bits = T.text_to_bits(T.TEXT)
    X_txt = T.bits_to_frames(text_bits)
    bits_tr = rng.integers(0, 2, (2000, T.BPF), dtype=np.uint8)
    bits_va = rng.integers(0, 2, (256, T.BPF), dtype=np.uint8)
    Xtr = T.bits_to_frames(bits_tr)
    Xva = T.bits_to_frames(bits_va)
    m, o = W.train_tok(Xtr, Xva, d=128, K=0, M=0, epochs=150, bs=64, seed=0)
    runs = []
    with torch.no_grad():
        ztr = m.enc(torch.tensor(Xtr, dtype=torch.float32).unsqueeze(1)).cpu()
    for b in [1, 2, 4, 8]:
        y = T.decode_wave(m, X_txt, b=b, tr_z=ztr)
        xt_t = torch.tensor(X_txt, dtype=torch.float32).unsqueeze(1)
        wsnr = float(W.snr_db(xt_t, torch.tensor(y, dtype=torch.float32).unsqueeze(1)))
        yb = T.frames_to_bits(y).ravel()[: len(text_bits)]
        ent = {"kind": "cont_quant", "d": 128, "b": b, "token_bits": 128 * b,
               "text_wave_snr": round(wsnr, 2),
               "ber": round(float((yb != text_bits).mean()), 5),
               "exact": bool(T.bits_to_text(yb) == T.TEXT)}
        runs.append(ent)
        print(json.dumps(ent), flush=True)
    with open(os.path.join(OUT, "metrics_text_quant.json"), "w", encoding="utf-8") as f:
        json.dump({"val_snr": round(o["val_snr"], 2), "runs": runs,
                   "elapsed_s": round(time.time() - t0, 1)}, f, ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
