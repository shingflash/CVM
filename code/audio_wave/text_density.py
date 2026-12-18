# -*- coding: utf-8 -*-
"""Follow-up: how many dimensions must a wave token have to carry QPSK text bits?
The QPSK waveform occupies 2*NB real dimensions; we sweep NB (subcarriers) and
token dim d, train the same tokenizer, then demodulate real text frames and
report waveform SNR / BER / exact text recovery.
"""
import os
import json
import math
import time
import numpy as np
import torch
import wave_exp as W
import text_in_wave as T

OUT = W.OUT

def setup(nb):
    T.NB = nb
    T.BINS = np.arange(32, 32 + nb)
    T.BPF = 2 * nb
    T.cosM = np.cos(2 * np.pi * T.BINS[:, None] * np.arange(T.N)[None, :] / T.N)
    T.sinM = np.sin(2 * np.pi * T.BINS[:, None] * np.arange(T.N)[None, :] / T.N)


def run(nb, d, epochs, seed=0, n_tr=2000, n_va=256):
    setup(nb)
    rng = np.random.default_rng(seed)
    text_bits = T.text_to_bits(T.TEXT)
    X_txt = T.bits_to_frames(text_bits)
    bits_tr = rng.integers(0, 2, (n_tr, T.BPF), dtype=np.uint8)
    bits_va = rng.integers(0, 2, (n_va, T.BPF), dtype=np.uint8)
    Xtr = T.bits_to_frames(bits_tr)
    Xva = T.bits_to_frames(bits_va)
    m, o = W.train_tok(Xtr, Xva, d=d, K=0, M=0, epochs=epochs, bs=64, seed=seed)
    y = T.decode_wave(m, X_txt)
    xt_t = torch.tensor(X_txt, dtype=torch.float32).unsqueeze(1)
    wsnr = float(W.snr_db(xt_t, torch.tensor(y, dtype=torch.float32).unsqueeze(1)))
    yb = T.frames_to_bits(y).ravel()[: len(text_bits)]
    ber = float((yb != text_bits).mean())
    exact = bool(T.bits_to_text(yb) == T.TEXT)
    ent = {"nb": nb, "bits_per_frame": T.BPF, "d": d, "epochs": epochs,
           "val_snr": round(o["val_snr"], 2), "text_wave_snr": round(wsnr, 2),
           "ber": round(ber, 5), "exact": exact,
           "text_frames": len(X_txt)}
    print(json.dumps(ent), flush=True)
    return ent


def main():
    t0 = time.time()
    res = {"runs": []}
    res["runs"].append(run(64, 128, 150))
    res["runs"].append(run(64, 192, 150))
    res["runs"].append(run(64, 256, 100))
    res["runs"].append(run(32, 64, 120))
    res["runs"].append(run(16, 32, 120))
    res["runs"].append(run(8, 16, 100))
    res["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "metrics_text_density.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("DONE", res["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
