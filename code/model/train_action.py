r"""Action-conditioned physical small model on the 12-slot beep-labelled cycles.

Two clean cycles (label2 phone round, label5 webcam round), each 96 s:
  slot 1..12: 静置 / 倾斜X / 回中 / 倾斜Y / 回中 / 绕Z / 快晃 / 抬起放下 / 轻敲 / 盖光 / 松开 / 吹气
Action = one-hot of the current protocol slot (schedule known from the K markers).

Fold A->B: train on label2 cycle, hold out last 20% of it for early stop, test on label5 cycle.
Fold B->A: the reverse. Everything else identical.

Baselines: persistence, ridge (sensors only / sensors+action one-hot), PhysTCN (sensors only),
PhysTCN conditioned on the action one-hot. Residual prediction over the last frame.

Run:
  D:\ComfyUI\venv\Scripts\python.exe train_action.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import N_SENSOR, FlatMLP, PhysTCN, count_params  # noqa: E402
from physdata import CHANNELS, DT_MS  # noqa: E402

SENSOR_CH = CHANNELS[:N_SENSOR]
SLOT_EN = ["still", "tiltX", "center", "tiltY", "center2", "rotateZ",
           "shake", "lift_drop", "tap", "cover", "release", "blow"]


def read_cycle(csv_path: str, labels_path: str):
    labels = []
    with open(labels_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            labels.append({"slot": int(row["slot"]), "label": row["label"],
                           "start_ms": int(row["start_ms"]), "end_ms": int(row["end_ms"])})
    labels.sort(key=lambda r: r["start_ms"])
    t0, t1 = labels[0]["start_ms"], labels[-1]["end_ms"]
    rec = {"I": [], "L": [], "T": []}
    with open(csv_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            p = line.strip().split(",")
            k = p[0]
            if k not in rec:
                continue
            try:
                ts = int(p[1])
            except ValueError:
                continue
            if ts < t0 or ts > t1:
                continue
            if k == "I" and len(p) == 8:
                rec[k].append([int(x) for x in p[1:]])
            elif k in ("L", "T") and len(p) == 4:
                rec[k].append([int(x) for x in p[1:]])
    n = int((t1 - t0) // DT_MS) + 1
    mat = np.zeros((n, N_SENSOR), dtype=np.float32)
    col = 0
    for key, nch in (("I", 6), ("L", 2), ("T", 2)):
        v = np.asarray(rec[key], dtype=np.int64)
        ts = v[:, 0]
        vals = v[:, 1:1 + nch].astype(np.float32)
        idx = np.clip((ts - t0 + DT_MS // 2) // DT_MS, 0, n - 1).astype(np.int64)
        m = np.zeros((n, nch), dtype=np.float32)
        m[idx] = vals
        filled = np.zeros(n, bool)
        filled[idx] = True
        pos = np.maximum.accumulate(np.where(filled, np.arange(n), 0))
        m = m[pos]
        mat[:, col:col + nch] = m
        col += nch
    act = np.zeros((n, 12), dtype=np.float32)
    tms = t0 + np.arange(n) * DT_MS
    for i, r in enumerate(labels):
        act[(tms >= r["start_ms"]) & (tms < r["end_ms"]), i] = 1.0
    act[act.sum(1) == 0, 11] = 1.0
    return mat, act, labels, t0, t1


def make_windows(arr_in, arr_tgt, idx, W):
    sl = np.lib.stride_tricks.sliding_window_view(arr_in, W, axis=0)
    x = np.ascontiguousarray(sl[idx])
    y = np.ascontiguousarray(arr_tgt[idx + W, :N_SENSOR])
    return x, y


def pred_sensors(model, xb):
    return xb[:, :N_SENSOR, -1] + model(xb)


def train_model(factory, x_tr, y_tr, x_va, y_va, seed, args, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = factory().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    loss_fn = nn.MSELoss()
    rng = np.random.RandomState(seed + 1000)
    best_val, best_state, bad = float("inf"), None, 0
    epochs_run = 0
    for ep in range(args.epochs):
        epochs_run = ep + 1
        model.train()
        perm = rng.permutation(len(x_tr))
        for s in range(0, len(perm), args.batch):
            bi = perm[s:s + args.batch]
            xb = torch.from_numpy(x_tr[bi]).to(device)
            yb = torch.from_numpy(y_tr[bi]).to(device)
            opt.zero_grad(set_to_none=True)
            loss_fn(pred_sensors(model, xb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            tot, cnt = 0.0, 0
            for s in range(0, len(x_va), 2048):
                xb = torch.from_numpy(x_va[s:s + 2048]).to(device)
                yb = torch.from_numpy(y_va[s:s + 2048]).to(device)
                tot += float(((pred_sensors(model, xb) - yb) ** 2).sum().item())
                cnt += yb.numel()
        val = tot / cnt
        if val < best_val - 1e-8:
            best_val = val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val, epochs_run


def predict(model, x, device, batch=2048):
    outs = []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(x), batch):
            xb = torch.from_numpy(x[s:s + batch]).to(device)
            outs.append(pred_sensors(model, xb).cpu().numpy())
    return np.concatenate(outs, 0)


def rollout_model(model, x, act_future, H, device, batch=256):
    out = []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(x), batch):
            xb = torch.from_numpy(x[s:s + batch]).to(device)
            preds = []
            for h in range(H):
                p = pred_sensors(model, xb)
                preds.append(p)
                if act_future is not None:
                    step = torch.cat([p, torch.from_numpy(act_future[s:s + batch, h]).to(device)], dim=1)
                else:
                    step = p
                xb = torch.cat([xb[:, :, 1:], step[:, :, None], ], dim=2)
            out.append(torch.stack(preds, 1).cpu().numpy())
    return np.concatenate(out, 0)


class RLinear:
    """Ridge on the flattened sensor window (+ optional action one-hot at the predicted step)."""

    def __init__(self, alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)):
        self.alphas = alphas

    def design(self, x):
        z = x[:, :N_SENSOR, :].reshape(len(x), -1).astype(np.float64)
        if x.shape[1] > N_SENSOR:
            a = x[:, N_SENSOR:, -1].astype(np.float64)  # action at last history step
            z = np.concatenate([z, a], axis=1)
        return np.concatenate([z, np.ones((len(z), 1))], axis=1)

    def fit(self, x_tr, y_tr, x_va, y_va):
        r_tr = y_tr - x_tr[:, :N_SENSOR, -1]
        r_va = y_va - x_va[:, :N_SENSOR, -1]
        X = self.design(x_tr)
        Y = r_tr.astype(np.float64)
        G = X.T @ X
        Xy = X.T @ Y
        reg = np.ones(X.shape[1])
        reg[-1] = 0.0
        best = None
        for a in self.alphas:
            w = np.linalg.solve(G + a * np.diag(reg), Xy)
            p = x_va[:, :N_SENSOR, -1] + self.design(x_va) @ w
            mse = float(((p - y_va) ** 2).mean())
            if best is None or mse < best[0]:
                best = (mse, a, w)
        self.alpha, self.w = best[1], best[2]
        return self

    def predict(self, x):
        return (x[:, :N_SENSOR, -1] + self.design(x) @ self.w).astype(np.float32)


def rollout_rlinear(r, x, act_future, H, batch=256):
    out = []
    for s in range(0, len(x), batch):
        xb = x[s:s + batch].copy()
        preds = []
        for h in range(H):
            p = r.predict(xb)
            preds.append(p)
            if act_future is not None:
                step = np.concatenate([p, act_future[s:s + batch, h]], axis=1)
            else:
                step = p
            xb = np.concatenate([xb[:, :, 1:], step[:, :, None]], axis=2)
        out.append(np.stack(preds, 1))
    return np.concatenate(out, 0)


def slot_of(idx, W, labels, t0):
    tms = t0 + (idx + W) * DT_MS
    out = np.full(len(idx), -1)
    for i, r in enumerate(labels):
        out[(tms >= r["start_ms"]) & (tms < r["end_ms"])] = i
    return out


def main():
    p = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    d = os.path.join(here, "..", "data")
    p.add_argument("--data-a", default=os.path.join(d, "spark_label2_cycle1.csv"))
    p.add_argument("--labels-a", default=os.path.join(d, "labels_label2.csv"))
    p.add_argument("--data-b", default=os.path.join(d, "spark_label5_cycle.csv"))
    p.add_argument("--labels-b", default=os.path.join(d, "labels_label5.csv"))
    p.add_argument("--out", default=os.path.join(here, "..", "results_action"))
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--no-mlp", action="store_true")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    device = torch.device("cpu")
    out_dir = os.path.abspath(args.out)
    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
    W, H = args.window, args.horizon

    cycles = {}
    for key, dp, lp in (("A", args.data_a, args.labels_a), ("B", args.data_b, args.labels_b)):
        mat, act, labels, t0, t1 = read_cycle(os.path.abspath(dp), os.path.abspath(lp))
        cycles[key] = {"mat": mat, "act": act, "labels": labels, "t0": t0, "t1": t1,
                       "csv": os.path.basename(dp)}
        print(f"cycle {key}: {os.path.basename(dp)} grid={mat.shape} t0={t0} t1={t1}", flush=True)

    folds = [("A", "B"), ("B", "A")]
    metrics = {
        "window": W, "horizon": H, "stride": args.stride, "seeds": args.seeds,
        "torch": torch.__version__, "threads": args.threads,
        "sensor_channels": SENSOR_CH,
        "action": "12-slot one-hot; slots=" + "/".join(SLOT_EN),
        "folds": [],
    }

    for train_key, test_key in folds:
        tr, te = cycles[train_key], cycles[test_key]
        mu = tr["mat"].mean(0)
        sd = tr["mat"].std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        tr_s = ((tr["mat"] - mu) / sd).astype(np.float32)
        te_s = ((te["mat"] - mu) / sd).astype(np.float32)
        n_tr = len(tr_s)
        n_te = len(te_s)
        # chronological split inside the training cycle: first 80% train, last 20% val
        tr_end = int(n_tr * 0.8)
        tr_idx = np.arange(0, tr_end - W - 1, args.stride, dtype=np.int64)
        va_idx = np.arange(tr_end, n_tr - W - 1, args.stride, dtype=np.int64)
        te_idx = np.arange(0, n_te - W, args.stride, dtype=np.int64)
        ro_idx = np.arange(0, n_te - W - H, max(args.stride, 2), dtype=np.int64)

        def stacked(s, a):
            return np.concatenate([s, a], axis=1)

        tr_in2 = stacked(tr_s, tr["act"])
        te_in2 = stacked(te_s, te["act"])
        x_tr2, y_tr = make_windows(tr_in2, tr["mat"], tr_idx, W)
        x_va2, y_va = make_windows(tr_in2, tr["mat"], va_idx, W)
        x_te2, y_te = make_windows(te_in2, te["mat"], te_idx, W)
        x_ro2, y_ro_raw = make_windows(te_in2, te["mat"], ro_idx, W)
        y_tr_n = ((y_tr - mu) / sd).astype(np.float32)
        y_va_n = ((y_va - mu) / sd).astype(np.float32)
        y_te_n = ((y_te - mu) / sd).astype(np.float32)

        # no-action variants
        x_tr1, _ = make_windows(tr_s, tr["mat"], tr_idx, W)
        x_va1, _ = make_windows(tr_s, tr["mat"], va_idx, W)
        x_te1, _ = make_windows(te_s, te["mat"], te_idx, W)
        x_ro1, _ = make_windows(te_s, te["mat"], ro_idx, W)

        # future action one-hot for rollout [n, H, 12]
        idx_mat = ro_idx[:, None] + W + np.arange(H)[None, :]
        act_future = te["act"][idx_mat].astype(np.float32)

        # truth for rollout: normalized sensor frames
        truth_ro = np.stack([te_s[i + W:i + W + H] for i in ro_idx]).astype(np.float32)

        fold = {"train": train_key, "test": test_key,
                "train_cycle_csv": tr["csv"], "test_cycle_csv": te["csv"],
                "n_windows": {"train": int(len(x_tr2)), "val": int(len(x_va2)),
                              "test": int(len(x_te2)), "rollout": int(len(x_ro2))},
                "one_step_mse": {}, "rollout_mse": {}}

        # ---- persistence ----
        last_te = te_s[te_idx + W - 1]
        tgt_te = te_s[te_idx + W]
        pers = ((tgt_te - last_te) ** 2).mean(0)
        fold["one_step_mse"]["persistence"] = {"overall": float(pers.mean())}

        # ---- ridge baselines ----
        r_no = RLinear().fit(x_tr1, y_tr_n, x_va1, y_va_n)
        p_no = r_no.predict(x_te1)
        fold["one_step_mse"]["ridge_sensors"] = {
            "overall": float(((p_no - y_te_n) ** 2).mean()), "alpha": r_no.alpha}
        r_ac = RLinear().fit(x_tr2, y_tr_n, x_va2, y_va_n)
        p_ac = r_ac.predict(x_te2)
        fold["one_step_mse"]["ridge_action"] = {
            "overall": float(((p_ac - y_te_n) ** 2).mean()), "alpha": r_ac.alpha}

        # ---- persistence rollout ----
        last_ro = te_s[ro_idx + W - 1]
        pers_ro = np.repeat(last_ro[:, None, :], H, axis=1)
        pers_curve = ((pers_ro - truth_ro) ** 2).mean(axis=(0, 2))
        fold["rollout_mse"]["persistence"] = {"curve": pers_curve.tolist()}

        # ---- TCN (no action) ----
        for name, in_ch, xtr, xva, xte, xro, use_act in (
            ("tcn_sensors", N_SENSOR, x_tr1, x_va1, x_te1, x_ro1, None),
            ("tcn_action", 2 * N_SENSOR + 2, x_tr2, x_va2, x_te2, x_ro2, act_future),
        ):
            seeds_mse, seeds_roll, seeds_val, times = [], [], [], []
            first_roll = None
            for seed in range(args.seeds):
                t_start = time.time()
                factory = (lambda: PhysTCN(n_in=in_ch, n_out=N_SENSOR, hidden=args.hidden))
                model, best_val, epochs_run = train_model(factory, xtr, y_tr_n, xva, y_va_n, seed, args, device)
                p_te = predict(model, xte, device)
                mse = float(((p_te - y_te_n) ** 2).mean())
                roll = rollout_model(model, xro, use_act, H, device)
                curve = ((roll - truth_ro) ** 2).mean(axis=(0, 2))
                seeds_mse.append(mse)
                seeds_roll.append(curve)
                seeds_val.append(float(best_val))
                times.append(time.time() - t_start)
                torch.save({"state_dict": model.state_dict()},
                           os.path.join(out_dir, "checkpoints", f"{train_key}_to_{test_key}_{name}_seed{seed}.pt"))
                print(f"[{train_key}->{test_key}] {name} seed={seed} ep={epochs_run} val={best_val:.4f} "
                      f"test1={mse:.5f} roll@50={curve[-1]:.5f} t={times[-1]:.1f}s", flush=True)
                if seed == 0:
                    first_roll = roll
            fold["one_step_mse"][name] = {
                "overall_mean": float(np.mean(seeds_mse)), "overall_std": float(np.std(seeds_mse)),
                "per_seed": seeds_mse, "val_best_per_seed": seeds_val,
                "rollout_curve_mean": np.mean(seeds_roll, 0).tolist(),
                "rollout_curve_std": np.std(seeds_roll, 0).tolist(),
                "rollout_at": {f"{h*DT_MS}ms": float(np.mean(seeds_roll, 0)[h-1]) for h in (1, 10, 25, 50) if h <= H},
            }
            fold["rollout_mse"][name] = {
                "curve_mean": np.mean(seeds_roll, 0).tolist(),
                "curve_std": np.std(seeds_roll, 0).tolist(),
            }
            if name == "tcn_action" and first_roll is not None:
                # per-slot one-step MSE for seed 0 (informational; test cycle labels)
                sl = slot_of(te_idx, W, te["labels"], te["t0"])
                m0 = predict(model, xte, device)
                per_slot = {}
                for si in range(12):
                    msk = sl == si
                    if msk.sum():
                        per_slot[SLOT_EN[si]] = float(((m0[msk] - y_te_n[msk]) ** 2).mean())
                fold["per_slot_one_step_mse_tcn_action_seed0"] = per_slot
                fold["per_slot_persistence_seed0"] = {
                    SLOT_EN[si]: float(((last_te[sl == si] - tgt_te[sl == si]) ** 2).mean())
                    for si in range(12) if (sl == si).sum()}

        # ---- flat MLP baselines ----
        if not args.no_mlp:
            for name, in_ch, xtr, xva, xte, use_act in (
                ("mlp_action", 2 * N_SENSOR + 2, x_tr2, x_va2, x_te2, act_future),
            ):
                seeds_mse, times = [], []
                for seed in range(args.seeds):
                    t_start = time.time()
                    factory = (lambda: FlatMLP(n_in=in_ch, n_out=N_SENSOR, window=W, hidden=args.hidden))
                    model, best_val, epochs_run = train_model(factory, xtr, y_tr_n, xva, y_va_n, seed, args, device)
                    p_te = predict(model, xte, device)
                    mse = float(((p_te - y_te_n) ** 2).mean())
                    seeds_mse.append(mse)
                    times.append(time.time() - t_start)
                    print(f"[{train_key}->{test_key}] {name} seed={seed} test1={mse:.5f}", flush=True)
                fold["one_step_mse"][name] = {"overall_mean": float(np.mean(seeds_mse)),
                                               "overall_std": float(np.std(seeds_mse)),
                                               "per_seed": seeds_mse}

        # ---- summary ----
        def at(d, h):
            if "curve_mean" in d:
                return d["curve_mean"][h - 1]
            if "rollout_curve_mean" in d:
                return d["rollout_curve_mean"][h - 1]
            return d["curve"][h - 1]
        fold["summary_rollout"] = {
            "persistence": {f"{h*DT_MS}ms": float(pers_curve[h-1]) for h in (1, 10, 25, 50) if h <= H},
        }
        for k in ("tcn_sensors", "tcn_action"):
            fold["summary_rollout"][k] = {f"{h*DT_MS}ms": round(at(fold["rollout_mse"][k], h), 5)
                                          for h in (1, 10, 25, 50) if h <= H}
        metrics["folds"].append(fold)
        print(f"\n[{train_key}->{test_key}] one-step:", {k: round((v.get("overall") if "overall" in v else v.get("overall_mean", 0)), 5)
                                                          for k, v in fold["one_step_mse"].items()})
        print(f"[{train_key}->{test_key}] rollout@50:", {k: round(v, 5) for k, v in fold["summary_rollout"].items()
                                                          if k != "persistence"} if False else fold["summary_rollout"])
        print(flush=True)

    metrics["command"] = " ".join([sys.executable] + sys.argv)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("saved", os.path.join(out_dir, "metrics.json"))


if __name__ == "__main__":
    main()
