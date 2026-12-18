# -*- coding: utf-8 -*-
"""本地 DeepSeek-R1-Distill-Qwen-1.5B：离散 token vs 连续 latent super-token 对照实验。

任务与 train_camera_multi.py 一致：给定过去 W=30 帧亮度+动作 one-hot，以及未来 H=15 帧
动作 one-hot，预测未来 H 帧亮度（同一机位 orig 训练，按时间 80/20 切分 train/val，
测试 orig2/dist/far/close 四个机位/重录轮）。

两种输入表示：
  - discrete : 过去每帧 = 亮度桶数字 token（"0".."7"）+ 动作字母 token（"A".."E"），
               未来每帧 = 动作字母 token；序列长 2W+H=75；R1 frozen，只训线性 head。
  - latent   : 整个窗口 (W+H, 6) 展平成 270 维 -> 小 MLP encoder -> z(d 维, tanh)
               -> Linear(d,1536) 投影成一次 inputs_embeds（1 个 super-token）；
               R1 frozen，只训 encoder/proj/head。
另加：ridge_action(未来动作 one-hot)、ridge_latent(整个窗口展平) 两个无 R1 基线；
     latent->动作序列的可逆性解码器；样本效率（训练窗口数 250/500/1000/2185）。
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

D = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
OUT = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\latent_r1\results"
MODEL_DIR = r"D:\models\DeepSeek-R1-Distill-Qwen-1.5B"
ROUNDS = {
    "orig": "selfex_cam_1930",
    "orig2": "selfex_cam_r2_orig",
    "dist": "selfex_cam_r3_dist",
    "close": "selfex_cam_r4_close",
    "far": "selfex_cam_r5_far",
}
W, H, N_ACT, N_BINS = 30, 15, 5, 8
DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_FEAT = (W + H) * (1 + N_ACT)


def load_round(name):
    fr = np.load(os.path.join(D, name + "_frames.npy"))
    fts = np.load(os.path.join(D, name + "_fts.npy"))
    ds = np.load(os.path.join(D, name + "_dataset.npz"))
    g = fr.astype(np.float32).mean(axis=3)
    return {"name": name, "fts": fts, "act": ds["act"].astype(np.int64), "g": g}


def segments(mask, min_len=40):
    segs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > min_len:
                segs.append((start, i))
            start = None
    if start is not None and len(mask) - start > min_len:
        segs.append((start, len(mask)))
    return segs


def windows(segs, b, act):
    xs, ys = [], []
    eye = np.eye(N_ACT, dtype=np.float32)
    for a, z in segs:
        n = z - a - W - H + 1
        if n <= 0:
            continue
        idx = np.arange(n)[:, None] + np.arange(W + H)[None, :] + a
        seq = np.zeros((n, W + H, 1 + N_ACT), np.float32)
        seq[:, :W, 0] = b[idx[:, :W]]
        seq[:, :W, 1:] = eye[act[idx[:, :W]]]
        seq[:, W:, 1:] = eye[act[idx[:, W:]]]
        xs.append(seq)
        ys.append(b[idx[:, W:W + H]])
    return np.concatenate(xs, 0), np.concatenate(ys, 0)


def r2(p, y):
    return float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def ridge(Xtr, Ytr, Xte, Yte, alphas=(0.1, 1.0,10.0, 100.0, 1000.0)):
    k = int(len(Xtr) * 0.8)
    A = np.concatenate([Xtr, np.ones((len(Xtr), 1))], 1).astype(np.float64)
    best = None
    for al in alphas:
        w = np.linalg.solve(A[:k].T @ A[:k] + al * np.eye(A.shape[1]), A[:k].T @ Ytr[:k])
        mv = float(((A[k:] @ w - Ytr[k:]) ** 2).mean())
        if best is None or mv < best[0]:
            best = (mv, al)
    al = best[1]
    w = np.linalg.solve(A.T @ A + al * np.eye(A.shape[1]), A.T @ Ytr)
    B = np.concatenate([Xte, np.ones((len(Xte), 1))], 1).astype(np.float64)
    p = (B @ w).astype(np.float32)
    return {"alpha": al, "mse": float(((p - Yte) ** 2).mean()), "r2": r2(p, Yte)}


def build_ids(X, edges, bucket_ids, action_ids):
    N = len(X)
    bucket = np.searchsorted(edges, X[:, :W, 0], side="right")
    bucket = np.clip(bucket, 0, N_BINS - 1)
    act = X[:, :, 1:].argmax(-1)
    ids = np.zeros((N, 2 * W + H), np.int64)
    ids[:, 0:2 * W:2] = bucket_ids[bucket]
    ids[:, 1:2 * W:2] = action_ids[act[:, :W]]
    ids[:, 2 * W:] = action_ids[act[:, W:]]
    return ids


@torch.no_grad()
def r1_discrete(model, ids, bs=128):
    last, pool = [], []
    for s in range(0, len(ids), bs):
        inp = torch.from_numpy(ids[s:s + bs]).to(DEV)
        out = model(input_ids=inp, use_cache=False).last_hidden_state.float()
        last.append(out[:, -1].clone())
        pool.append(out.mean(1).clone())
    return torch.cat(last, 0).cpu(), torch.cat(pool, 0).cpu()


def train_head(Htr, Ytr, Hva, Yva, seed, epochs=400, lr=1e-3, bs=256, wd=1e-2):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed + 11)
    head = nn.Linear(Htr.shape[1], Ytr.shape[1]).to(DEV)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    best = None
    best_state = None
    for ep in range(epochs):
        for s in range(0, len(Htr), bs):
            j = rng.permutation(len(Htr))[s:s + bs]
            opt.zero_grad()
            loss = F.mse_loss(head(Htr[j].to(DEV)), Ytr[j].to(DEV))
            loss.backward()
            opt.step()
        with torch.no_grad():
            va = float(F.mse_loss(head(Hva.to(DEV)), Yva.to(DEV)))
        if best is None or va < best:
            best = va
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head


class LatentEncoder(nn.Module):
    def __init__(self, n_in=N_FEAT, d=8, hidden=256, hdim=1536):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                                  nn.Linear(hidden, d), nn.Tanh())
        self.proj = nn.Linear(d, hdim)

    def forward(self, x):
        z = self.body(x)
        return z, self.proj(z)


def r1_embeds(model, embeds):
    out = model(inputs_embeds=embeds.to(torch.bfloat16), use_cache=False)
    return out.last_hidden_state[:, -1].float()


def train_latent(model_r1, Xtr, Ytr, Xva, Yva, d, seed, epochs=40, lr=2e-3,
                 bs=128, wd=1e-2, patience=8):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed + 11)
    enc = LatentEncoder(n_in=Xtr.reshape(len(Xtr), -1).shape[1], d=d,
                        hdim=model_r1.config.hidden_size).to(DEV)
    head = nn.Linear(model_r1.config.hidden_size, H).to(DEV)
    params = list(enc.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    Xtr = torch.from_numpy(Xtr.reshape(len(Xtr), -1))
    Ytr = torch.from_numpy(Ytr)
    Xva_t = torch.from_numpy(Xva.reshape(len(Xva), -1)).to(DEV)
    Yva_t = torch.from_numpy(Yva).to(DEV)
    best, best_state, bad = None, None, 0
    for ep in range(epochs):
        enc.train()
        perm = rng.permutation(len(Xtr))
        tot = 0.0
        for s in range(0, len(Xtr), bs):
            j = perm[s:s + bs]
            opt.zero_grad()
            z, e = enc(Xtr[j].to(DEV))
            h = r1_embeds(model_r1, e.unsqueeze(1))
            loss = F.mse_loss(head(h), Ytr[j].to(DEV))
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(j)
        enc.eval()
        with torch.no_grad():
            z, e = enc(Xva_t)
            va = float(F.mse_loss(head(r1_embeds(model_r1, e.unsqueeze(1))), Yva_t))
        if best is None or va < best - 1e-6:
            best, bad = va, 0
            best_state = {"enc": {k: v.detach().clone() for k, v in enc.state_dict().items()},
                          "head": {k: v.detach().clone() for k, v in head.state_dict().items()}}
        else:
            bad += 1
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"    ep{ep} train {tot/len(Xtr):.4f} val {va:.4f} best {best:.4f}", flush=True)
        if bad >= patience:
            break
    enc.load_state_dict(best_state["enc"])
    head.load_state_dict(best_state["head"])
    enc.eval()
    return enc, head, best


@torch.no_grad()
def latent_eval(model_r1, enc, head, X, bs=256):
    out = []
    for s in range(0, len(X), bs):
        xb = torch.from_numpy(X[s:s + bs].reshape(len(X[s:s + bs]), -1)).to(DEV)
        z, e = enc(xb)
        out.append(head(r1_embeds(model_r1, e.unsqueeze(1))).cpu().numpy())
    return np.concatenate(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs_latent", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--dims", default="8,32")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True

    t0 = time.time()
    roi = np.abs(np.load(os.path.join(D, ROUNDS["orig"] + "_corr_map.npy"))) > 0.8
    print("ROI", int(roi.sum()), "pixels; windows W,H=", W, H, flush=True)
    raw = {}
    for tag, name in ROUNDS.items():
        r = load_round(name)
        r["b"] = r["g"][:, roi].mean(axis=1).astype(np.float32)
        r["segs"] = segments(r["act"] >= 0)
        raw[tag] = r
        print("loaded", tag, len(r["b"]), "frames; segs", r["segs"], flush=True)
    mu = float(raw["orig"]["b"][raw["orig"]["act"] >= 0].mean())
    sd = float(raw["orig"]["b"][raw["orig"]["act"] >= 0].std())
    print("normalize mu/sd", mu, sd, flush=True)

    data = {}
    for tag in ROUNDS:
        r = raw[tag]
        b = (r["b"] - mu) / sd
        X, Y = windows(r["segs"], b, r["act"])
        data[tag] = {"X": X, "Y": Y.astype(np.float32), "b": b}
        print("windows", tag, X.shape, Y.shape, flush=True)

    # brightness bucket edges from training round b (valid frames)
    edges = np.quantile(data["orig"]["b"][raw["orig"]["act"] >= 0],
                        np.linspace(1, N_BINS - 1, N_BINS - 1) / N_BINS)
    print("bucket edges", edges, flush=True)
    del raw

    print("loading tokenizer/model ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model_r1 = AutoModel.from_pretrained(MODEL_DIR, dtype=torch.bfloat16,
                                         device_map=DEV, use_kernels=False)
    model_r1.eval()
    model_r1.requires_grad_(False)
    hdim = model_r1.config.hidden_size
    print("R1 hidden", hdim, "params(B)", sum(p.numel() for p in model_r1.parameters()) / 1e9,
          flush=True)

    def single(tokid):
        t = tok(str(tokid), add_special_tokens=False).input_ids
        assert len(t) == 1, (tokid, t)
        return t[0]
    bucket_ids = np.array([single(d) for d in "01234567"], np.int64)
    action_ids = np.array([single(ch) for ch in "ABCDE"], np.int64)
    print("bucket_token_ids", bucket_ids.tolist(), "action_token_ids", action_ids.tolist(),
          flush=True)

    # ---------- baselines ----------
    res = {"config": {"W": W, "H": H, "roi_pixels": int(roi.sum()), "mu": mu, "sd": sd,
                      "bucket_edges": [float(x) for x in edges],
                      "bucket_token_ids": bucket_ids.tolist(),
                      "action_token_ids": action_ids.tolist(),
                      "test_rounds": ["orig2", "dist", "far", "close"]},
           "discrete": {}, "latent": {}, "latent_sample_efficiency": {}, "reversibility": {}}
    Xtr_all = data["orig"]["X"]
    Ytr_all = data["orig"]["Y"]
    k = int(len(Xtr_all) * 0.8)
    print("train/val split", k, len(Xtr_all) - k, flush=True)

    def flat(X):
        return X.reshape(len(X), -1)

    ridge_res = {}
    fa_tr = flat(Xtr_all)
    for tag in ["orig2", "dist", "far", "close"]:
        Xte = data[tag]["X"]; Yte = data[tag]["Y"]
        r1e = ridge(data["orig"]["X"][:, W:, 1:].reshape(len(Xtr_all), -1).astype(np.float64),
                    Ytr_all, Xte[:, W:, 1:].reshape(len(Xte), -1).astype(np.float64), Yte)
        r2e = ridge(fa_tr, Ytr_all, flat(Xte), Yte)
        ridge_res[tag] = {"ridge_action": r1e, "ridge_window": r2e}
        print("RIDGE", tag, r1e, r2e, flush=True)
    res["ridges"] = ridge_res

    # ---------- discrete hidden cache ----------
    t1 = time.time()
    hid = {"orig": {}, "test": {}}
    for tag in ROUNDS:
        cpath = os.path.join(OUT, f"cache_{tag}.npz")
        if os.path.exists(cpath):
            z = np.load(cpath)
            if (len(z["last"]) == len(data[tag]["X"])
                    and z["last"].shape[1] == hdim and z["ids"].shape == (len(data[tag]["X"]), 2 * W + H)):
                hid[tag] = {"last": torch.from_numpy(z["last"]),
                            "pool": torch.from_numpy(z["pool"]), "ids": z["ids"]}
                print(f"loaded discrete cache {tag} {z['ids'].shape}", flush=True)
                continue
        ids = build_ids(data[tag]["X"], edges, bucket_ids, action_ids)
        last, pool = r1_discrete(model_r1, ids)
        hid[tag] = {"last": last, "pool": pool, "ids": ids}
        np.savez(cpath, last=last.numpy(), pool=pool.numpy(), ids=ids)
        print(f"discrete cache {tag} {ids.shape} in {time.time()-t1:.1f}s", flush=True)
    res["config"]["discrete_seq_len"] = int(hid["orig"]["ids"].shape[1])

    # ---------- discrete: full + sample efficiency ----------
    disc = {"full": {}}
    for pool_name in ["last", "pool"]:
        for seed in range(args.seeds):
            Htr = hid["orig"][pool_name][:k]; Hva = hid["orig"][pool_name][k:]
            YtrT = torch.from_numpy(Ytr_all[:k]); YvaT = torch.from_numpy(Ytr_all[k:])
            head = train_head(Htr, YtrT, Hva, YvaT, seed)
            ent = {}
            for tag in ["orig2", "dist", "far", "close"]:
                with torch.no_grad():
                    p = head(hid[tag][pool_name].to(DEV)).cpu().numpy()
                Yte = data[tag]["Y"]
                ent[tag] = {"mse": float(((p - Yte) ** 2).mean()), "r2": r2(p, Yte)}
            disc["full"].setdefault(pool_name, []).append(ent)
            print(f"DISCRETE full pool={pool_name} seed{seed}", ent, flush=True)
    res["discrete"] = disc
    # sample efficiency: last hidden, subset of train split
    sizes = [250, 500, 1000, k]
    for n in sizes:
        sub = np.random.RandomState(0).permutation(k)[:n]
        Htr = hid["orig"]["last"][sub]; YtrT = torch.from_numpy(Ytr_all[sub])
        Hva = hid["orig"]["last"][k:]; YvaT = torch.from_numpy(Ytr_all[k:])
        head = train_head(Htr, YtrT, Hva, YvaT, 0)
        ent = {}
        for tag in ["orig2", "dist", "far", "close"]:
            with torch.no_grad():
                p = head(hid[tag]["last"].to(DEV)).cpu().numpy()
            ent[tag] = r2(p, data[tag]["Y"])
        res.setdefault("discrete_sample_efficiency", {})[str(n)] = ent
        print("DISCRETE sample n=", n, ent, flush=True)
    del hid["orig"]["ids"]

    # ---------- latent ----------
    dims = [int(x) for x in args.dims.split(",")]
    for d in dims:
        res["latent"].setdefault(str(d), [])
        for seed in range(args.seeds):
            print(f"LATENT d={d} seed={seed} ...", flush=True)
            enc, head, bestv = train_latent(model_r1, Xtr_all[:k], Ytr_all[:k],
                                            Xtr_all[k:], Ytr_all[k:], d, seed,
                                            epochs=args.epochs_latent)
            ent = {"val_mse": bestv}
            for tag in ["orig2", "dist", "far", "close"]:
                p = latent_eval(model_r1, enc, head, data[tag]["X"])
                Yte = data[tag]["Y"]
                ent[tag] = {"mse": float(((p - Yte) ** 2).mean()), "r2": r2(p, Yte)}
            res["latent"][str(d)].append({"seed": seed, **ent})
            print(f"LATENT d={d} seed{seed}", ent, flush=True)
            # save encoder+head for introspection
            torch.save({"enc": enc.state_dict(), "head": head.state_dict(), "d": d, "seed": seed},
                       os.path.join(OUT, f"latent_d{d}_s{seed}.pt"))

    # ---------- sample efficiency (latent d=8 seed0) ----------
    for n in [250, 500, 1000]:
        sub = np.random.RandomState(0).permutation(k)[:n]
        enc, head, bestv = train_latent(model_r1, Xtr_all[sub], Ytr_all[sub],
                                        Xtr_all[k:], Ytr_all[k:], 8, 0,
                                        epochs=args.epochs_latent)
        ent = {"val_mse": bestv}
        for tag in ["orig2", "dist", "far", "close"]:
            p = latent_eval(model_r1, enc, head, data[tag]["X"])
            ent[tag] = r2(p, data[tag]["Y"])
        res["latent_sample_efficiency"][str(n)] = ent
        print("LATENT sample n=", n, ent, flush=True)

    # ---------- reversibility: latent z -> action levels of the whole window ----------
    print("reversibility ...", flush=True)
    for d in dims:
        for seed in range(args.seeds):
            ck = torch.load(os.path.join(OUT, f"latent_d{d}_s{seed}.pt"), weights_only=True)
            enc = LatentEncoder(d=d, hdim=model_r1.config.hidden_size).to(DEV)
            enc.load_state_dict(ck["enc"]); enc.eval()
            # train linear decoder (on train split z) via simple full-batch Adam
            with torch.no_grad():
                Ztr = []
                for s in range(0, k, 256):
                    xb = torch.from_numpy(flat(Xtr_all[:k][s:s + 256])).to(DEV)
                    Ztr.append(enc(xb)[0].cpu())
                Ztr = torch.cat(Ztr, 0).to(DEV)
            act_tr = Xtr_all[:k].reshape(k, W + H, 6)[:, :, 1:].argmax(-1)
            dec = nn.Linear(d, (W + H) * N_ACT).to(DEV)
            opt = torch.optim.AdamW(dec.parameters(), lr=5e-2, weight_decay=1e-2)
            Ytr_act = torch.from_numpy(act_tr).long().to(DEV)
            for ep in range(1000):
                opt.zero_grad()
                logits = dec(Ztr).reshape(k, W + H, N_ACT)
                loss = F.cross_entropy(logits.reshape(-1, N_ACT), Ytr_act.reshape(-1))
                loss.backward(); opt.step()
            accs = {}
            with torch.no_grad():
                for tag in ["orig2", "dist", "far", "close"]:
                    Xte = flat(data[tag]["X"])
                    Zte = []
                    for s in range(0, len(Xte), 256):
                        Zte.append(enc(torch.from_numpy(Xte[s:s + 256]).to(DEV))[0].cpu())
                    Zte = torch.cat(Zte, 0).to(DEV)
                    pr = dec(Zte).reshape(len(Xte), W + H, N_ACT).argmax(-1).cpu().numpy()
                    act_te = data[tag]["X"].reshape(len(Xte), W + H, 6)[:, :, 1:].argmax(-1)
                    accs[tag] = float((pr == act_te).mean())
                    accs[tag + "_exact_window"] = float((pr == act_te).all(1).mean())
                    accs[tag + "_future"] = float((pr[:, W:] == act_te[:, W:]).mean())
            res["reversibility"][f"d{d}_s{seed}"] = accs
            print("REV", d, seed, accs, flush=True)

    res["elapsed_s"] = time.time() - t0
    with open(os.path.join(OUT, "metrics_latent.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print("saved", os.path.join(OUT, "metrics_latent.json"), "elapsed", res["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
