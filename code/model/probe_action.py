r"""Probe: can a tiny model tell which physical action is happening from sensors alone?

Input : 1 s (100 samples @100Hz) of the 10 sensor channels, normalized by the
        training cycle's per-channel mean/std.
Output: 12-way slot classification (one-hot protocol action).
Train on one cycle, test on the other (A->B and B->A).

Run:
  D:\ComfyUI\venv\Scripts\python.exe probe_action.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import N_SENSOR  # noqa: E402
from physdata import CHANNELS, DT_MS  # noqa: E402
from train_action import SLOT_EN, read_cycle  # noqa: E402

SENSOR_CH = CHANNELS[:N_SENSOR]


class ProbeMLP(nn.Module):
    def __init__(self, n_in, hidden=64, n_classes=12):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


def main():
    p = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    d = os.path.join(here, "..", "data")
    p.add_argument("--data-a", default=os.path.join(d, "spark_label2_cycle1.csv"))
    p.add_argument("--labels-a", default=os.path.join(d, "labels_label2.csv"))
    p.add_argument("--data-b", default=os.path.join(d, "spark_label5_cycle.csv"))
    p.add_argument("--labels-b", default=os.path.join(d, "labels_label5.csv"))
    p.add_argument("--out", default=os.path.join(here, "..", "results_probe"))
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--threads", type=int, default=6)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    os.makedirs(os.path.abspath(args.out), exist_ok=True)

    cycles = {}
    for key, dp, lp in (("A", args.data_a, args.labels_a), ("B", args.data_b, args.labels_b)):
        mat, act, labels, t0, t1 = read_cycle(os.path.abspath(dp), os.path.abspath(lp))
        cycles[key] = {"mat": mat, "act": act, "labels": labels, "t0": t0, "t1": t1}
        print(f"cycle {key}: grid={mat.shape}", flush=True)

    W = args.window
    metrics = {"window": W, "stride": args.stride, "sensor_channels": SENSOR_CH,
               "classes": SLOT_EN, "folds": []}

    for train_key, test_key in (("A", "B"), ("B", "A")):
        tr, te = cycles[train_key], cycles[test_key]
        mu, sd = tr["mat"].mean(0), tr["mat"].std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)

        def build(cyc, norm=True):
            s = ((cyc["mat"] - mu) / sd).astype(np.float32) if norm else cyc["mat"].astype(np.float32)
            idx = np.arange(W, len(s), args.stride, dtype=np.int64)
            sl = np.lib.stride_tricks.sliding_window_view(s, W, axis=0)
            x = np.ascontiguousarray(sl[idx - W + 1])  # window [i-W+1 .. i]
            tms = cyc["t0"] + idx * DT_MS
            y = np.full(len(idx), -1, dtype=np.int64)
            for i, r in enumerate(cyc["labels"]):
                y[(tms >= r["start_ms"]) & (tms < r["end_ms"])] = i
            keep = y >= 0
            return x[keep], y[keep]

        x_tr, y_tr = build(tr)
        x_te, y_te = build(te)
        fold = {"train": train_key, "test": test_key,
                "n_train": int(len(x_tr)), "n_test": int(len(x_te)), "seeds": []}
        print(f"[{train_key}->{test_key}] train={len(x_tr)} test={len(x_te)}", flush=True)

        for seed in range(args.seeds):
            torch.manual_seed(seed)
            rng = np.random.RandomState(seed)
            model = ProbeMLP(N_SENSOR * W, hidden=args.hidden).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            loss_fn = nn.CrossEntropyLoss()
            for ep in range(args.epochs):
                model.train()
                perm = rng.permutation(len(x_tr))
                for s in range(0, len(perm), args.batch):
                    bi = perm[s:s + args.batch]
                    xb = torch.from_numpy(x_tr[bi].reshape(len(bi), -1)).to(device)
                    yb = torch.from_numpy(y_tr[bi]).to(device)
                    opt.zero_grad(set_to_none=True)
                    loss_fn(model(xb), yb).backward()
                    opt.step()
            model.eval()
            with torch.no_grad():
                preds = []
                for s in range(0, len(x_te), 1024):
                    xb = torch.from_numpy(x_te[s:s + 1024].reshape(-1, N_SENSOR * W)).to(device)
                    preds.append(model(xb).argmax(1).cpu().numpy())
                pred = np.concatenate(preds)
            acc = float((pred == y_te).mean())
            cm = np.zeros((12, 12), dtype=np.int64)
            for t, p_ in zip(y_te, pred):
                cm[t, p_] += 1
            per_slot = {SLOT_EN[i]: float(cm[i, i] / max(cm[i].sum(), 1)) for i in range(12)}
            fold["seeds"].append({"seed": seed, "acc": acc, "per_slot_recall": per_slot,
                                  "confusion": cm.tolist()})
            print(f"  seed={seed} acc={acc:.3f}  min_slot_recall="
                  f"{min(per_slot.values()):.3f} ({min(per_slot, key=per_slot.get)})", flush=True)

        accs = [s["acc"] for s in fold["seeds"]]
        fold["acc_mean"] = float(np.mean(accs))
        fold["acc_std"] = float(np.std(accs))
        metrics["folds"].append(fold)
        with open(os.path.join(os.path.abspath(args.out), "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("saved", os.path.join(os.path.abspath(args.out), "metrics.json"))


if __name__ == "__main__":
    main()
