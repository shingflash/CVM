# -*- coding: utf-8 -*-
"""Strict equal-bit audio tokenizer experiment (A review batch-1 fix #4).

Runs:
  - VQ K=256 (8 bit/codebook) d=8 and d=16, M=1,2,4 -> 8/16/32 bit/token
  - continuous d=8 with uniform b=1,2,4 bit/dim quantization -> 8/16/32 bit/token
All with seeds 0,1,2, same data split/epochs as wave_exp.py (60 epochs, 2450/333).
Writes metrics_equalbit.json incrementally.
"""
import json
import math
import os
import time
import numpy as np
import torch
import wave_exp as W

OUT = W.OUT


def summarize(vals):
    a = np.asarray(vals, dtype=float)
    return {"mean": round(float(a.mean()), 3), "std": round(float(a.std(ddof=0)), 3),
            "n": int(len(a)), "values": [round(float(x), 3) for x in a]}


def main():
    t0 = time.time()
    fr, rms, x = W.load_frames(os.path.join(OUT, "speech_train.wav"))
    n = len(fr)
    nval = max(50, int(0.12 * n))
    tr, va = fr[: n - nval], fr[n - nval:]
    seeds = [0, 1, 2]
    res = {
        "n_frames": n, "n_train": int(len(tr)), "n_val": int(len(va)),
        "device": W.DEV, "epochs": 60, "seeds": seeds,
        "note": "VQ K=256 gives exactly log2(K)=8 bit/codebook; M=1,2,4 -> 8/16/32 bit/token. "
                "Continuous d=8 with uniform quantization b=1,2,4 gives 8/16/32 bit/token.",
        "vq": [], "cont_d8": [],
    }
    out_path = os.path.join(OUT, "metrics_equalbit.json")

    def save():
        res["elapsed_s"] = round(time.time() - t0, 1)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)

    # Discrete VQ K=256
    for d in (8, 16):
        for M in (1, 2, 4):
            entries = []
            for seed in seeds:
                m, o = W.train_tok(tr, va, d=d, K=256, M=M, epochs=60, seed=seed)
                usage = o.get("code_usage", [])
                ent = {
                    "d": d, "K": 256, "M": M, "bits": int(round(M * math.log2(256))),
                    "seed": seed, "val_snr": round(float(o["val_snr"]), 3),
                    "val_mse": round(float(o["val_mse"]), 6),
                    "code_usage_nonzero": int(sum(1 for c in usage if c > 0)),
                    "code_usage_max": int(max(usage)) if usage else 0,
                    "code_usage_total": int(sum(usage)),
                }
                entries.append(ent)
                print("VQ", ent, flush=True)
                res["vq"] = [e for e in res["vq"] if not (e.get("d") == d and e.get("M") == M)] + entries
                save()
            print("VQ_SUMMARY d=%d M=%d snr=%s usage_nonzero=%s" % (
                d, M, summarize([e["val_snr"] for e in entries]),
                [e["code_usage_nonzero"] for e in entries]), flush=True)

    # Continuous d=8, quantization b=1,2,4 (8/16/32 bit/token)
    for seed in seeds:
        m, o = W.train_tok(tr, va, d=8, K=0, M=0, epochs=60, seed=seed)
        rd = {}
        for b in (1, 2, 4):
            s, mse_z = W.quantize_latent(m, va, b)
            rd[str(b)] = {"snr": round(float(s), 3), "bits": int(8 * b),
                          "mse_z": round(float(mse_z), 4)}
        ent = {"d": 8, "seed": seed, "val_snr": round(float(o["val_snr"]), 3), "rd": rd}
        res["cont_d8"].append(ent)
        print("CONT", ent, flush=True)
        save()

    # summaries
    summ = {"vq": {}, "cont": {}}
    for d in (8, 16):
        for M in (1, 2, 4):
            es = [e for e in res["vq"] if e["d"] == d and e["M"] == M]
            if es:
                summ["vq"][f"d{d}_M{M}"] = {
                    "bits": es[0]["bits"],
                    "snr": summarize([e["val_snr"] for e in es]),
                    "usage_nonzero": [e["code_usage_nonzero"] for e in es],
                }
    for b in (1, 2, 4):
        vals = [e["rd"][str(b)]["snr"] for e in res["cont_d8"] if str(b) in e["rd"]]
        summ["cont"][f"d8_b{b}"] = {"bits": 8 * b, "snr": summarize(vals)}
    res["summary"] = summ
    save()
    print("DONE", res["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
