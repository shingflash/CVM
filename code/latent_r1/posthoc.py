# -*- coding: utf-8 -*-
"""事后补充分析：
1) z 直接线性读出未来亮度（不经过 R1）vs 经过 R1 的 head，判断 R1 骨干是否贡献；
2) 微基准：同一张 4060 上 discrete(75 token) 与 latent(1 token) 的 R1 forward 每窗口耗时；
3) 两种表示的单窗口信息量（bit）记账。
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from transformers import AutoModel

import run_latent_exp as E

OUT = E.OUT
MODEL_DIR = E.MODEL_DIR


def ridge_z(Ztr, Ytr, Zte, Yte, alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0)):
    k = int(len(Ztr) * 0.8)
    A = np.concatenate([Ztr, np.ones((len(Ztr), 1))], 1).astype(np.float64)
    best = None
    for al in alphas:
        w = np.linalg.solve(A[:k].T @ A[:k] + al * np.eye(A.shape[1]), A[:k].T @ Ytr[:k])
        mv = float(((A[k:] @ w - Ytr[k:]) ** 2).mean())
        if best is None or mv < best[0]:
            best = (mv, al)
    al = best[1]
    w = np.linalg.solve(A.T @ A + al * np.eye(A.shape[1]), A.T @ Ytr)
    B = np.concatenate([Zte, np.ones((len(Zte), 1))], 1).astype(np.float64)
    p = (B @ w).astype(np.float32)
    return {"alpha": al, "mse": float(((p - Yte) ** 2).mean()), "r2": E.r2(p, Yte)}


def main():
    roi = np.abs(np.load(os.path.join(E.D, E.ROUNDS["orig"] + "_corr_map.npy"))) > 0.8
    raw = {}
    for tag, name in E.ROUNDS.items():
        r = E.load_round(name)
        r["b"] = r["g"][:, roi].mean(axis=1).astype(np.float32)
        r["segs"] = E.segments(r["act"] >= 0)
        raw[tag] = r
    mu = float(raw["orig"]["b"][raw["orig"]["act"] >= 0].mean())
    sd = float(raw["orig"]["b"][raw["orig"]["act"] >= 0].std())
    data = {}
    for tag in E.ROUNDS:
        r = raw[tag]
        X, Y = E.windows(r["segs"], (r["b"] - mu) / sd, r["act"])
        data[tag] = {"X": X, "Y": Y.astype(np.float32)}
    del raw
    Xtr_all = data["orig"]["X"]; Ytr_all = data["orig"]["Y"]
    k = int(len(Xtr_all) * 0.8)

    res = {}
    ckpts = sorted(f for f in os.listdir(OUT) if f.startswith("latent_d") and f.endswith(".pt"))
    for fn in ckpts:
        ck = torch.load(os.path.join(OUT, fn), weights_only=True)
        d, seed = int(ck["d"]), int(ck["seed"])
        enc = E.LatentEncoder(n_in=E.N_FEAT, d=d, hdim=1536).to(E.DEV)
        enc.load_state_dict(ck["enc"]); enc.eval()

        def z_of(X):
            out = []
            with torch.no_grad():
                for s in range(0, len(X), 256):
                    xb = torch.from_numpy(X[s:s + 256].reshape(len(X[s:s + 256]), -1)).to(E.DEV)
                    out.append(enc(xb)[0].cpu().numpy())
            return np.concatenate(out, 0)
        Ztr = z_of(Xtr_all)
        ent = {"d": d, "seed": seed, "z_ridge": {}}
        for tag in ["orig2", "dist", "far", "close"]:
            Zte = z_of(data[tag]["X"])
            ent["z_ridge"][tag] = ridge_z(Ztr, Ytr_all, Zte, data[tag]["Y"])
        res[fn] = ent
        print("Z-RIDGE", fn, {t: round(v["r2"], 3) for t, v in ent["z_ridge"].items()}, flush=True)

    # ---- forward microbenchmark ----
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    model = AutoModel.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, device_map=E.DEV,
                                      use_kernels=False)
    model.eval(); model.requires_grad_(False)
    # rebuild ids for orig (same bucket edges as main)
    r = E.load_round(E.ROUNDS["orig"])
    g = r["g"][:, roi].mean(axis=1).astype(np.float32)
    b_n = (g - mu) / sd
    edges = np.quantile(b_n[r["act"] >= 0], np.linspace(1, E.N_BINS - 1, E.N_BINS - 1) / E.N_BINS)
    ids = E.build_ids(data["orig"]["X"], edges,
                      np.array([15, 16, 17, 18, 19, 20, 21, 22], np.int64),
                      np.array([32, 33, 34, 35, 36], np.int64))
    bs = 128
    ids_t = torch.from_numpy(ids[:bs]).to(E.DEV)
    emb = torch.randn(bs, 1, 1536, device=E.DEV, dtype=torch.bfloat16)
    def bench(fn, reps=5):
        times = []
        for _ in range(reps):
            torch.cuda.synchronize(); t = time.time(); fn(); torch.cuda.synchronize()
            times.append((time.time() - t) * 1000)
        return sorted(times)[len(times) // 2]
    t_disc = bench(lambda: model(input_ids=ids_t).last_hidden_state)
    t_lat = bench(lambda: model(inputs_embeds=emb).last_hidden_state)
    bench_res = {"batch": bs, "discrete_tokens_per_window": int(ids.shape[1]),
                 "discrete_ms_per_batch": t_disc, "latent_ms_per_batch": t_lat,
                 "discrete_ms_per_window": t_disc / bs, "latent_ms_per_window": t_lat / bs,
                 "speedup_forward": t_disc / t_lat}
    # bit bookkeeping
    bits_disc = E.W * (np.log2(E.N_BINS) + np.log2(E.N_ACT)) + E.H * np.log2(E.N_ACT)
    bench_res["discrete_bits_per_window"] = float(bits_disc)
    bench_res["latent_bits_per_window"] = {str(d): float(d * 32) for d in (8, 32)}
    res["benchmark"] = bench_res
    print("BENCH", bench_res, flush=True)
    with open(os.path.join(OUT, "posthoc.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print("saved", os.path.join(OUT, "posthoc.json"), flush=True)


if __name__ == "__main__":
    main()
