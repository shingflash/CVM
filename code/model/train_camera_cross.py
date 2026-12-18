# -*- coding: utf-8 -*-
"""Cross-round evaluation of the LED-level -> camera-brightness model.

Round 1: selfex_cam_1930 (reference camera position).
Round 2: selfex_cam_r2_orig (same position, re-recorded).
ROI mask fixed from round-1 P-only correlation map; brightness = mean over ROI.
Task identical to train_camera.py: W=30 history frames + H=15 future action
one-hot -> future H brightness frames.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
OUT = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\results_camera"
N_ACT = 5
R1 = "selfex_cam_1930"
R2 = "selfex_cam_r2_orig"


def load_round(name):
    fr = np.load(os.path.join(D, name + "_frames.npy"))
    fts = np.load(os.path.join(D, name + "_fts.npy"))
    ds = np.load(os.path.join(D, name + "_dataset.npz"))
    g = fr.astype(np.float32).mean(axis=3)
    return {"name": name, "fts": fts, "act": ds["act"].astype(np.int64),
            "gm": ds["gm"].astype(np.float32), "corr": np.load(os.path.join(D, name + "_corr_map.npy")),
            "g": g}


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


def windows(segs, b, act, W, H):
    xs, ys = [], []
    for a, z in segs:
        for s in range(0, z - a - W - H + 1):
            i0 = a + s
            seq = np.zeros((W + H, 1 + N_ACT), np.float32)
            seq[:W, 0] = b[i0:i0 + W]
            seq[:W, 1:] = np.eye(N_ACT)[act[i0:i0 + W]]
            seq[W:, 1:] = np.eye(N_ACT)[act[i0 + W:i0 + W + H]]
            xs.append(seq)
            ys.append(b[i0 + W:i0 + W + H])
    return np.array(xs, np.float32), np.array(ys, np.float32)


class CamTCN(nn.Module):
    def __init__(self, n_in=1 + N_ACT, n_out=15, hidden=48, kernel=5,
                 dilations=(1, 2, 4, 8)):
        super().__init__()
        self.convs = nn.ModuleList()
        self.pads = []
        c = n_in
        for d in dilations:
            self.convs.append(nn.Conv1d(c, hidden, kernel, dilation=d))
            self.pads.append((kernel - 1) * d)
            c = hidden
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, n_out))

    def forward(self, x):
        h = x.transpose(1, 2)
        for conv, pad in zip(self.convs, self.pads):
            h = torch.relu(conv(F.pad(h, (pad, 0))))
        return self.head(h[:, :, -1])


def train(model, Xtr, Ytr, Xva, Yva, seed, epochs=250, lr=2e-3, bs=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.RandomState(seed + 7)
    best, best_state = None, None
    for ep in range(epochs):
        idx = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), bs):
            j = idx[s:s + bs]
            opt.zero_grad()
            loss = F.mse_loss(model(torch.from_numpy(Xtr[j])), torch.from_numpy(Ytr[j]))
            loss.backward()
            opt.step()
        with torch.no_grad():
            va = F.mse_loss(model(torch.from_numpy(Xva)), torch.from_numpy(Yva)).item()
        if best is None or va < best:
            best = va
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def pred(model, X, bs=1024):
    outs = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            outs.append(model(torch.from_numpy(X[s:s + bs])).numpy())
    return np.concatenate(outs)


def mse(a, b):
    return float(((a - b) ** 2).mean())


def r2s(a, b):
    return float(1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum())


def ridge_eval(Xtr, Ytr, Xte, Yte, W):
    fut = Xtr[:, W:, 1:].reshape(len(Xtr), -1)
    cur = Xtr[:, W - 1, 1:]
    A = np.concatenate([fut, cur], axis=1).astype(np.float64)
    At = np.concatenate([A, np.ones((len(A), 1))], 1)
    best = None
    for alpha in (0.1, 1.0, 10.0, 100.0):
        w = np.linalg.solve(At.T @ At + alpha * np.eye(At.shape[1]),
                            At.T @ Ytr.astype(np.float64))
        # validation: last 20% windows of train set (time order)
        k = int(len(Xtr) * 0.8)
        Atr = At[:k]; Ava = At[k:]
        w2 = np.linalg.solve(Atr.T @ Atr + alpha * np.eye(Atr.shape[1]),
                             Atr.T @ Ytr[:k].astype(np.float64))
        pv = Ava @ w2
        mv = mse(pv, Ytr[k:])
        if best is None or mv < best[0]:
            best = (mv, alpha, w, w2)
    alpha = best[1]
    # refit on full train with selected alpha
    w = best[2]
    ft = Xte[:, W:, 1:].reshape(len(Xte), -1)
    ct = Xte[:, W - 1, 1:]
    Ate = np.concatenate([ft, ct], axis=1).astype(np.float64)
    Ate = np.concatenate([Ate, np.ones((len(Ate), 1))], 1)
    p = (Ate @ w).astype(np.float32)
    return {"alpha": alpha, "mse": mse(p, Yte), "r2": r2s(p, Yte)}


def main():
    os.makedirs(OUT, exist_ok=True)
    W, H = 30, 15
    r1, r2 = load_round(R1), load_round(R2)
    # ROI fixed from round1 P-only correlation map
    roi = np.abs(r1["corr"]) > 0.8
    print("ROI pixels", int(roi.sum()), "of", roi.size)
    for r in (r1, r2):
        r["b"] = r["g"][:, roi].mean(axis=1).astype(np.float32)
        r["segs"] = segments(r["act"] >= 0)
        print(r["name"], "segs", r["segs"], "P frames", int((r["act"] >= 0).sum()),
              "brightness mean %.1f std %.1f" % (r["b"].mean(), r["b"].std()))
        for l in range(5):
            m = (r["act"] == l)
            if m.sum():
                print("  level %d: n=%d mean %.1f std %.1f" % (l, m.sum(), r["b"][m].mean(), r["b"][m].std()))

    res = {"config": {"W": W, "H": H, "R1": R1, "R2": R2, "roi_pixels": int(roi.sum())}, "models": {}}

    for tag, tr, te in (("r1_to_r2", r1, r2), ("r2_to_r1", r2, r1)):
        mu = float(tr["b"][tr["act"] >= 0].mean())
        sd = float(tr["b"][tr["act"] >= 0].std())
        bn = lambda z: (z - mu) / sd
        btr = bn(tr["b"]); bte = bn(te["b"])
        Xtr, Ytr = windows(tr["segs"], btr, tr["act"], W, H)
        Xte, Yte = windows(te["segs"], bte, te["act"], W, H)
        k = int(len(Xtr) * 0.8)
        Xva, Yva = Xtr[k:], Ytr[k:]
        Xtr, Ytr = Xtr[:k], Ytr[:k]
        print("\n[%s] train %d val %d test %d" % (tag, len(Xtr), len(Xva), len(Xte)))
        entry = {"mu": mu, "sd": sd, "windows": {"train": int(len(Xtr)), "val": int(len(Xva)),
                                                  "test": int(len(Xte))}}

        last = Xte[:, W - 1, 0:1]
        p = np.repeat(last, H, axis=1)
        entry["persistence"] = {"mse": mse(p, Yte), "r2": r2s(p, Yte)}
        entry["ridge_action"] = ridge_eval(Xtr, Ytr, Xte, Yte, W)

        for name, drop in (("tcn_action", False), ("tcn_noaction", True)):
            Xa, Xb, Xc = Xtr.copy(), Xva.copy(), Xte.copy()
            if drop:
                for X in (Xa, Xb, Xc):
                    X[:, :, 1:] = 0.0
            ms = []
            for seed in range(3):
                model = CamTCN(n_out=H)
                model = train(model, Xa, Ytr, Xb, Yva, seed)
                p = pred(model, Xc)
                ms.append(mse(p, Yte))
                if seed == 0:
                    r2s0 = r2s(p, Yte)
            entry[name] = {"seeds": ms, "mse_mean": float(np.mean(ms)),
                           "mse_std": float(np.std(ms)), "r2_seed0": r2s0}
            print(name, entry[name])
        for name in ("persistence",):
            print(name, entry[name])
        print("ridge_action", entry["ridge_action"])
        res["models"][tag] = entry

    with open(os.path.join(OUT, "metrics_cross.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("saved", os.path.join(OUT, "metrics_cross.json"))


if __name__ == "__main__":
    main()

