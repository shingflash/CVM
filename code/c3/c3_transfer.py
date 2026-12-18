# -*- coding: utf-8 -*-
"""C3 minimal cross-domain transfer pipeline (see paper/C3_PREREG.md, v1).

Token rate 10 Hz, d=8 continuous tokens; L=30 history -> predict next token.
Shared causal TCN backbone; source pretrain then frozen-backbone ridge probe.
3 domains: V (camera selfex), M (sensors label2+label5), A (speech_train.wav).
Outputs G(S->T)=1-MSE_S_T/MSE_scratch, shuffled-source control, seed std + bootstrap CI.
"""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
import wave

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "model"))
from train_action import read_cycle  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
L = 30
D = 8
SPLIT = (0.60, 0.15, 0.10, 0.15)  # pretrain / probe-train / probe-val / test
SEEDS = [0, 1, 2]

V_RE = ["selfex_cam_1930", "selfex_cam_r2_orig", "selfex_cam_r3_dist",
        "selfex_cam_r4_close", "selfex_cam_r5_far",
        "selfex_cam_1218_orig", "selfex_cam_1218_r2_orig",
        "selfex_cam_1218_r3_orig", "selfex_cam_1218_r4_orig",
        "selfex_cam_1218_r5_orig"]


def vision_raw_features():
    corr = np.load(os.path.join(DATA, "selfex_cam_1930_corr_map.npy"))
    roi = np.abs(corr) > 0.8
    nr, nc = roi.shape
    reg = {}
    for nm, sl in {
        "top": (slice(0, nr // 2), slice(None)),
        "bottom": (slice(nr // 2, nr), slice(None)),
        "left": (slice(None), slice(0, nc // 2)),
        "right": (slice(None), slice(nc // 2, nc)),
    }.items():
        mm = np.zeros_like(roi)
        mm[sl] = roi[sl]
        reg[nm] = mm
    streams = []
    for name in V_RE:
        fr = np.load(os.path.join(DATA, name + "_frames.npy"), mmap_mode="r")
        n = len(fr)
        arr = []
        for s in range(0, n, 64):
            g = np.asarray(fr[s:s + 64], dtype=np.float32).mean(axis=3)
            vals = g[:, roi]
            row = [vals.mean(1), vals.std(1)]
            row += [g[:, reg[k]].mean(axis=1) for k in ("top", "bottom", "left", "right")]
            arr.append(np.stack(row, 1))
        per = np.concatenate(arr, 0)  # N x 6: mean, spatial_std, top, bottom, left, right
        nb = len(per) // 3
        if nb < 1:
            continue
        p = per[:nb * 3].reshape(nb, 3, 6)
        feat = np.stack([
            p[:, :, 0].mean(1), p[:, :, 0].std(1),
            p[:, :, 2].mean(1), p[:, :, 3].mean(1),
            p[:, :, 4].mean(1), p[:, :, 5].mean(1),
            p[:, 2, 0] - p[:, 0, 0], p[:, :, 1].mean(1),
        ], 1).astype(np.float32)
        streams.append(feat)
        print("vision", name, fr.shape, "blocks", feat.shape, flush=True)
        del fr, per
    return np.concatenate(streams, 0)


def mechanics_raw_features():
    outs = []
    for csv_name, lab_name in [
        ("spark_label2_cycle1.csv", "labels_label2.csv"),
        ("spark_label5_cycle.csv", "labels_label5.csv"),
    ]:
        mat, act, labels, t0, t1 = read_cycle(
            os.path.join(DATA, csv_name), os.path.join(DATA, lab_name))
        nb = len(mat) // 10
        blocks = mat[:nb * 10].reshape(nb, 10, mat.shape[1]).mean(1)
        outs.append(blocks.astype(np.float32))
        print("mechanics", csv_name, mat.shape, "blocks", blocks.shape, flush=True)
    return np.concatenate(outs, 0)


def audio_raw_features():
    w = wave.open(os.path.join(ROOT, "audio_wave", "speech_train.wav"), "rb")
    sr = w.getframerate()
    nch = w.getnchannels()
    n = w.getnframes()
    x = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
    w.close()
    if nch > 1:
        x = x.reshape(-1, nch).mean(1)
    block = sr // 10  # 4800
    nb = len(x) // block
    xb = x[:nb * block].reshape(nb, block) * np.hanning(block)[None, :]
    p = np.abs(np.fft.rfft(xb, axis=1)) ** 2
    freqs = np.fft.rfftfreq(block, 1.0 / sr)
    edges = np.geomspace(80.0, 16000.0, 9)
    feats = []
    for i in range(8):
        lo, hi = edges[i], edges[i + 1]
        m = (freqs >= lo) & (freqs < hi if i < 7 else freqs <= hi)
        feats.append(np.log1p(p[:, m].mean(1) * 100.0))
    out = np.stack(feats, 1).astype(np.float32)
    print("audio", sr, nch, n, "blocks", out.shape, flush=True)
    return out


def fit_tokenizer(feat, n_pre):
    mu = feat[:n_pre].mean(0)
    sd = feat[:n_pre].std(0) + 1e-6
    fz = (feat - mu) / sd
    c = fz[:n_pre].mean(0)
    Xc = fz[:n_pre] - c
    _, sv, vt = np.linalg.svd(Xc, full_matrices=False)
    comp = vt[:D]
    z = (fz - c) @ comp.T
    zm = z[:n_pre].mean(0)
    zs = z[:n_pre].std(0) + 1e-6
    z = (z - zm) / zs
    var = (sv ** 2)[:D] / (sv ** 2).sum()
    return z.astype(np.float32), {
        "raw_dim": int(feat.shape[1]), "n_tokens": int(len(z)),
        "pca_explained_variance_ratio_top8": [float(v) for v in var],
        "raw_mu": mu.tolist(), "raw_sd": sd.tolist(),
    }


def split_points(n):
    a = int(SPLIT[0] * n)
    b = int(SPLIT[1] * n)
    c = int(SPLIT[2] * n)
    return a, a + b, a + b + c, n


def make_windows(tokens, idx0, idx1):
    seg = tokens[idx0:idx1]
    n = len(seg) - L
    if n <= 0:
        raise ValueError(f"segment too short: {idx1 - idx0} tokens")
    X = np.stack([seg[i:i + L] for i in range(n)], 0).astype(np.float32)
    Y = seg[L:].astype(np.float32)
    return X, Y


class CausalBlock(nn.Module):
    def __init__(self, cin, cout, kernel=3, dilation=1):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, kernel, dilation=dilation)

    def forward(self, x):
        return F.relu(self.conv(F.pad(x, (self.pad, 0)))[..., :x.shape[-1]])


class SharedTCN(nn.Module):
    def __init__(self, d=D, hidden=64, dilations=(1, 2, 4)):
        super().__init__()
        layers, cin = [], d
        for dil in dilations:
            layers.append(CausalBlock(cin, hidden, 3, dil))
            cin = hidden
        self.layers = nn.ModuleList(layers)
        self.hidden = hidden

    def forward(self, x):
        # x: (B, L, d)
        h = x.transpose(1, 2)
        for lay in self.layers:
            h = lay(h)
        return h[:, :, -1]


class Net(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.backbone = SharedTCN()
        self.head = nn.Linear(64, 8)

    def forward(self, x):
        return self.head(self.backbone(x))


def train_backbone(Xtr, Ytr, Xva, Yva, seed, epochs, patience, batch=128, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    net = Net(seed).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    xtr = torch.from_numpy(Xtr).to(DEV)
    ytr = torch.from_numpy(Ytr).to(DEV)
    xva = torch.from_numpy(Xva).to(DEV)
    yva = torch.from_numpy(Yva).to(DEV)
    best = None
    best_va = float("inf")
    best_ep = 0
    wait = 0
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(len(xtr), device=DEV)
        for s in range(0, len(xtr), batch):
            idx = perm[s:s + batch]
            loss = F.mse_loss(net(xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            va = float(F.mse_loss(net(xva), yva).item())
        if va < best_va - 1e-9:
            best_va = va
            best_ep = ep
            best = {k: v.detach().clone() for k, v in net.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best is not None:
        net.load_state_dict(best)
    return net, best_ep, best_va


def extract(net, X, bs=1024):
    out = []
    net.eval()
    with torch.no_grad():
        for s in range(0, len(X), bs):
            xb = torch.from_numpy(X[s:s + bs]).to(DEV)
            out.append(net.backbone(xb).cpu().numpy())
    return np.concatenate(out, 0)


def ridge_probe(Htr, Ytr, Hva, Yva, Hte, Yte,
                alphas=(0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)):
    Htr = Htr.astype(np.float64)
    Ytr = Ytr.astype(np.float64)
    Hva = Hva.astype(np.float64)
    Yva = Yva.astype(np.float64)
    Hte = Hte.astype(np.float64)
    Yte = Yte.astype(np.float64)
    mh = Htr.mean(0)
    my = Ytr.mean(0)
    Xc = Htr - mh
    Yc = Ytr - my
    G = Xc.T @ Xc
    B = Xc.T @ Yc
    best = None
    for a in alphas:
        w = np.linalg.solve(G + a * np.eye(G.shape[0]), B)
        pv = (Hva - mh) @ w + my
        mv = float(((pv - Yva) ** 2).mean())
        if best is None or mv < best[0]:
            best = (mv, a, w)
    _, a, w = best
    pt = (Hte - mh) @ w + my
    se = ((pt - Yte) ** 2).mean(1)  # per-window MSE over 8 dims
    return float(se.mean()), se, float(a)


def permute_tokens(tokens, seed):
    rng = np.random.RandomState(1000 + seed)
    idx = rng.permutation(len(tokens))
    return tokens[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(ROOT, "c3", "results_c3_matrix.json"))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    raw = {
        "V": vision_raw_features(),
        "M": mechanics_raw_features(),
        "A": audio_raw_features(),
    }
    tokens = {}
    info = {}
    for k, feat in raw.items():
        n_pre = int(SPLIT[0] * len(feat))
        tokens[k], info[k] = fit_tokenizer(feat, n_pre)
        a, b, c, d = split_points(len(tokens[k]))
        info[k]["split_tokens"] = {"pretrain": [0, a], "probe_train": [a, b],
                                   "probe_val": [b, c], "test": [c, d]}
        print(k, info[k]["n_tokens"], info[k]["split_tokens"], flush=True)

    windows = {}
    for k, tok in tokens.items():
        a, b, c, d = split_points(len(tok))
        windows[k] = {
            "pretrain": make_windows(tok, 0, a),
            "probe_train": make_windows(tok, a, b),
            "probe_val": make_windows(tok, b, c),
            "test": make_windows(tok, c, d),
        }
        print("windows", k, {n: len(w[0]) for n, w in windows[k].items()}, flush=True)

    domains = ["V", "M", "A"]
    # scratch: random backbone per seed
    scratch = {T: {} for T in domains}
    scratch_err = {T: {} for T in domains}
    for seed in seeds:
        net = Net(seed).to(DEV)
        for T in domains:
            w = windows[T]
            Htr = extract(net, w["probe_train"][0])
            Hva = extract(net, w["probe_val"][0])
            Hte = extract(net, w["test"][0])
            mse, se, alpha = ridge_probe(Htr, w["probe_train"][1], Hva, w["probe_val"][1],
                                         Hte, w["test"][1])
            scratch[T][seed] = {"mse": mse, "alpha": alpha}
            scratch_err[T][seed] = se
            print("scratch", T, seed, "mse", round(mse, 5), flush=True)

    results = {f"{S}->{T}": {} for S in domains for T in domains}
    err = {}
    for S in domains:
        tok = tokens[S]
        a, b, c, d = split_points(len(tok))
        for seed in seeds:
            wp = make_windows(tok, 0, a)
            ntr = int(0.9 * len(wp[0]))
            # real source backbone
            net_real, ep, va = train_backbone(
                wp[0][:ntr], wp[1][:ntr], wp[0][ntr:], wp[1][ntr:], seed,
                args.epochs, args.patience)
            # shuffled source control
            wps = make_windows(permute_tokens(tok, seed), 0, a)
            ntrs = int(0.9 * len(wps[0]))
            net_shuf, eps, vas = train_backbone(
                wps[0][:ntrs], wps[1][:ntrs], wps[0][ntrs:], wps[1][ntrs:], seed,
                args.epochs, args.patience)
            for T in domains:
                w = windows[T]
                out = {}
                for tag, net in (("real", net_real), ("shuf", net_shuf)):
                    Htr = extract(net, w["probe_train"][0])
                    Hva = extract(net, w["probe_val"][0])
                    Hte = extract(net, w["test"][0])
                    mse, se, alpha = ridge_probe(
                        Htr, w["probe_train"][1], Hva, w["probe_val"][1],
                        Hte, w["test"][1])
                    out[tag] = {"mse": mse, "alpha": alpha}
                    if tag == "real":
                        err[(S, T, seed, "real")] = se
                    else:
                        err[(S, T, seed, "shuf")] = se
                key = f"{S}->{T}"
                results[key][seed] = {
                    "mse_real": out["real"]["mse"], "mse_shuf": out["shuf"]["mse"],
                    "g": 1.0 - out["real"]["mse"] / scratch[T][seed]["mse"],
                    "g_shuf": 1.0 - out["shuf"]["mse"] / scratch[T][seed]["mse"],
                    "alpha_real": out["real"]["alpha"], "alpha_shuf": out["shuf"]["alpha"],
                    "src_ep": ep, "src_ep_shuf": eps,
                }
                print(key, "seed", seed, "G", round(results[key][seed]["g"], 4),
                      "Gshuf", round(results[key][seed]["g_shuf"], 4), flush=True)

    # summarize
    summary = {}
    for S in domains:
        for T in domains:
            key = f"{S}->{T}"
            gs = [results[key][s]["g"] for s in seeds]
            gsh = [results[key][s]["g_shuf"] for s in seeds]
            # paired bootstrap over test windows, using seed-averaged per-window MSE
            nte = len(err[(S, T, seeds[0], "real")])
            er_real = np.mean([err[(S, T, s, "real")] for s in seeds], axis=0)
            er_shuf = np.mean([err[(S, T, s, "shuf")] for s in seeds], axis=0)
            er_scr = np.mean([scratch_err[T][s] for s in seeds], axis=0)
            rng = np.random.RandomState(2026 + domains.index(S) * 10 + domains.index(T))
            bgs, bgsh = [], []
            for _ in range(1000):
                idx = rng.randint(0, nte, nte)
                bgs.append(1.0 - er_real[idx].mean() / er_scr[idx].mean())
                bgsh.append(1.0 - er_shuf[idx].mean() / er_scr[idx].mean())
            ci = [float(np.percentile(bgs, 2.5)), float(np.percentile(bgs, 97.5))]
            cish = [float(np.percentile(bgsh, 2.5)), float(np.percentile(bgsh, 97.5))]
            summary[key] = {
                "G_mean": float(np.mean(gs)), "G_std": float(np.std(gs)),
                "G_shuf_mean": float(np.mean(gsh)), "G_shuf_std": float(np.std(gsh)),
                "G_ci95": ci, "G_shuf_ci95": cish,
                "n_test_windows": int(nte), "seeds": results[key],
                "scratch_mse_mean": float(np.mean([scratch[T][s]["mse"] for s in seeds])),
                "scratch_mse_std": float(np.std([scratch[T][s]["mse"] for s in seeds])),
            }
            print("SUMMARY", key, "G", summary[key]["G_mean"], "shuf",
                  summary[key]["G_shuf_mean"], "CI", ci, flush=True)

    out = {
        "protocol": "paper/C3_PREREG.md v1",
        "token_rate_hz": 10, "d": D, "L": L, "seeds": seeds,
        "epochs": args.epochs, "patience": args.patience,
        "device": DEV, "domains": info,
        "scratch": {T: {str(s): scratch[T][s] for s in seeds} for T in domains},
        "matrix": summary,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
