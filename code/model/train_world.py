r"""Direct action-conditioned world model: predict the sensor state H steps ahead.

Task (direct, no autoregressive rollout):
  history : 1 s (W=100 @100Hz) of sensor frames + one-hot slot schedule
  actions : one-hot slot schedule for the next H=50 steps (0.5 s)
  target  : sensor state at t+H-1 (0.5 s ahead), predicted as last_frame + residual

Why: one-step prediction is dominated by persistence; autoregressive rollout
compounds small residual bias.  A direct 0.5 s prediction with the future action
schedule asks exactly "given what the board is doing now and what I am about to
do, what will it read in 0.5 s".

Models / baselines per fold (A->B and B->A):
  persistence   last frame carried forward
  ridge_sensors history sensors only -> residual (alpha chosen on held-out val)
  ridge_action  history sensors + future action schedule -> residual
  world_noact   WorldModel (PhysTCN history encoder) without action schedule
  world_action  WorldModel with action schedule

Run:
  D:\ComfyUI\venv\Scripts\python.exe train_world.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import N_SENSOR, PhysTCN, count_params  # noqa: E402
from physdata import CHANNELS, DT_MS  # noqa: E402
from train_action import SLOT_EN, read_cycle  # noqa: E402

SENSOR_CH = CHANNELS[:N_SENSOR]


class WorldModel(nn.Module):
    def __init__(self, n_sensor=N_SENSOR, n_action=12, hidden=32, kernel=5,
                 dilations=(1, 2, 4, 8), horizon=50):
        super().__init__()
        self.hist = PhysTCN(n_in=n_sensor + n_action, n_out=hidden, hidden=hidden,
                            kernel=kernel, dilations=dilations)
        self.act_enc = nn.Sequential(nn.Linear(n_action * horizon, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, n_sensor))

    def forward(self, x, a_future, use_action=True):
        h1 = self.hist(x)
        if use_action:
            h2 = self.act_enc(a_future.flatten(1))
        else:
            h2 = torch.zeros_like(h1)
        return self.head(torch.cat([h1, h2], 1))


def windows_direct(arr_in, act_full, mat_true, idx, W, H):
    """x[n, C, W], a_future[n, H, 12], y[n, 10] (raw), last[n, 10] (raw)."""
    sl = np.lib.stride_tricks.sliding_window_view(arr_in, W, axis=0)
    x = np.ascontiguousarray(sl[idx])
    ai = idx[:, None] + W + np.arange(H)[None, :]
    a_future = np.ascontiguousarray(act_full[ai]).astype(np.float32)
    y = np.ascontiguousarray(mat_true[idx + W + H - 1, :N_SENSOR])
    last = np.ascontiguousarray(mat_true[idx + W - 1, :N_SENSOR])
    return x, a_future, y, last


class RidgeDirect:
    """Ridge on flattened history sensors (+ optional future action schedule)."""

    def __init__(self, alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4)):
        self.alphas = alphas

    def design(self, x, a_future, use_action):
        z = x[:, :N_SENSOR, :].reshape(len(x), -1).astype(np.float64)
        if use_action:
            z = np.concatenate([z, a_future.reshape(len(x), -1).astype(np.float64)], axis=1)
        return np.concatenate([z, np.ones((len(z), 1))], axis=1)

    def fit(self, x_tr, a_tr, last_tr, y_tr, x_va, a_va, last_va, y_va, use_action):
        r_tr = y_tr - last_tr
        r_va = y_va - last_va
        X = self.design(x_tr, a_tr, use_action)
        Y = r_tr.astype(np.float64)
        G = X.T @ X
        Xy = X.T @ Y
        reg = np.ones(X.shape[1])
        reg[-1] = 0.0
        best = None
        for alpha in self.alphas:
            w = np.linalg.solve(G + alpha * np.diag(reg), Xy)
            p = last_va + self.design(x_va, a_va, use_action) @ w
            mse = float(((p - y_va) ** 2).mean())
            if best is None or mse < best[0]:
                best = (mse, alpha, w)
        self.alpha, self.w, self.use_action = best[1], best[2], use_action
        return self

    def predict(self, x, a_future, last):
        return (last + self.design(x, a_future, self.use_action) @ self.w).astype(np.float32)


def train_model(factory, x_tr, a_tr, last_tr, y_tr, x_va, a_va, last_va, y_va,
                use_action, seed, args, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = factory().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    loss_fn = nn.MSELoss()
    rng = np.random.RandomState(seed + 1000)

    def forward(xb, ab, lastb):
        out = model(xb, ab, use_action=use_action)
        return (lastb + out) if use_action else (lastb + out)

    best_val, best_state, bad = float("inf"), None, 0
    epochs_run = 0
    for ep in range(args.epochs):
        epochs_run = ep + 1
        model.train()
        perm = rng.permutation(len(x_tr))
        for s in range(0, len(perm), args.batch):
            bi = perm[s:s + args.batch]
            xb = torch.from_numpy(x_tr[bi]).to(device)
            ab = torch.from_numpy(a_tr[bi]).to(device)
            lb = torch.from_numpy(last_tr[bi]).to(device)
            yb = torch.from_numpy(y_tr[bi]).to(device)
            opt.zero_grad(set_to_none=True)
            loss_fn(forward(xb, ab, lb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            tot, cnt = 0.0, 0
            for s in range(0, len(x_va), 1024):
                xb = torch.from_numpy(x_va[s:s + 1024]).to(device)
                ab = torch.from_numpy(a_va[s:s + 1024]).to(device)
                lb = torch.from_numpy(last_va[s:s + 1024]).to(device)
                yb = torch.from_numpy(y_va[s:s + 1024]).to(device)
                tot += float(((forward(xb, ab, lb) - yb) ** 2).sum().item())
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


def predict_model(model, x, a_future, last, use_action, device, batch=1024):
    outs = []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(x), batch):
            xb = torch.from_numpy(x[s:s + batch]).to(device)
            ab = torch.from_numpy(a_future[s:s + batch]).to(device)
            lb = torch.from_numpy(last[s:s + batch]).to(device)
            p = lb + model(xb, ab, use_action=use_action)
            outs.append(p.cpu().numpy())
    return np.concatenate(outs, 0)


def slot_of_time(tms, labels):
    out = np.full(len(tms), -1, dtype=np.int64)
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
    p.add_argument("--out", default=os.path.join(here, "..", "results_world"))
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--threads", type=int, default=6)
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

    metrics = {"window": W, "horizon": H, "stride": args.stride, "seeds": args.seeds,
               "target": "sensor state at t+H-1 (0.5s ahead), residual over last frame",
               "sensor_channels": SENSOR_CH,
               "action": "12-slot one-hot; slots=" + "/".join(SLOT_EN),
               "folds": []}

    for train_key, test_key in (("A", "B"), ("B", "A")):
        tr, te = cycles[train_key], cycles[test_key]
        mu = tr["mat"].mean(0)
        sd = tr["mat"].std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        tr_s = ((tr["mat"] - mu) / sd).astype(np.float32)
        te_s = ((te["mat"] - mu) / sd).astype(np.float32)
        n_tr, n_te = len(tr_s), len(te_s)
        tr_end = int(n_tr * 0.8)
        tr_idx = np.arange(0, tr_end - W - H, args.stride, dtype=np.int64)
        va_idx = np.arange(tr_end, n_tr - W - H, args.stride, dtype=np.int64)
        te_idx = np.arange(0, n_te - W - H, args.stride, dtype=np.int64)

        tr_in = np.concatenate([tr_s, tr["act"]], axis=1)
        te_in = np.concatenate([te_s, te["act"]], axis=1)
        # inputs are normalized sensors + one-hot actions. Targets/last are normalized too.
        tr_n = tr_s
        te_n = te_s
        x_tr, a_tr, y_tr, last_tr = windows_direct(tr_in, tr["act"], tr_n, tr_idx, W, H)
        x_va, a_va, y_va, last_va = windows_direct(tr_in, tr["act"], tr_n, va_idx, W, H)
        x_te, a_te, y_te, last_te = windows_direct(te_in, te["act"], te_n, te_idx, W, H)
        print(f"[{train_key}->{test_key}] windows train={len(x_tr)} val={len(x_va)} test={len(x_te)}",
              flush=True)

        tgt_ms = te["t0"] + (te_idx + W + H - 1) * DT_MS
        slot_te = slot_of_time(tgt_ms, te["labels"])

        fold = {"train": train_key, "test": test_key, "train_cycle_csv": tr["csv"],
                "test_cycle_csv": te["csv"],
                "n_windows": {"train": int(len(x_tr)), "val": int(len(x_va)), "test": int(len(x_te))},
                "mse": {}}

        def rec(name, pred):
            mse = ((pred - y_te) ** 2).mean()
            per_ch = ((pred - y_te) ** 2).mean(0)
            per_slot = {}
            for si in range(12):
                msk = slot_te == si
                if msk.sum():
                    per_slot[SLOT_EN[si]] = float(((pred[msk] - y_te[msk]) ** 2).mean())
            fold["mse"][name] = {"overall": float(mse),
                                 "per_channel": {SENSOR_CH[i]: float(per_ch[i]) for i in range(N_SENSOR)},
                                 "per_slot": per_slot}
            print(f"  {name:14s} mse={mse:.5f}", flush=True)
            return pred

        rec("persistence", last_te.copy())

        r_no = RidgeDirect().fit(x_tr, a_tr, last_tr, y_tr, x_va, a_va, last_va, y_va, False)
        rec("ridge_sensors", r_no.predict(x_te, a_te, last_te))
        r_ac = RidgeDirect().fit(x_tr, a_tr, last_tr, y_tr, x_va, a_va, last_va, y_va, True)
        rec("ridge_action", r_ac.predict(x_te, a_te, last_te))

        for name, use_action in (("world_noact", False), ("world_action", True)):
            seeds_mse, seeds_pred0, params = [], None, None
            for seed in range(args.seeds):
                t_start = time.time()
                factory = (lambda: WorldModel(hidden=args.hidden, horizon=H))
                model, best_val, epochs_run = train_model(
                    factory, x_tr, a_tr, last_tr, y_tr, x_va, a_va, last_va, y_va,
                    use_action, seed, args, device)
                params = count_params(model)
                p_te = predict_model(model, x_te, a_te, last_te, use_action, device)
                mse = float(((p_te - y_te) ** 2).mean())
                seeds_mse.append(mse)
                if seed == 0:
                    seeds_pred0 = p_te
                torch.save({"state_dict": model.state_dict(), "use_action": use_action},
                           os.path.join(out_dir, "checkpoints",
                                        f"{train_key}_to_{test_key}_{name}_seed{seed}.pt"))
                print(f"  {name} seed={seed} ep={epochs_run} val={best_val:.5f} "
                      f"test={mse:.5f} t={time.time()-t_start:.1f}s", flush=True)
            fold["mse"][name] = {
                "overall_mean": float(np.mean(seeds_mse)),
                "overall_std": float(np.std(seeds_mse)),
                "per_seed": seeds_mse,
                "params": int(params),
            }
            if seeds_pred0 is not None:
                rec(f"{name}_seed0_full", seeds_pred0)

        # save sample predictions for plots (test cycle, seed 0 world_action vs noact)
        np.savez_compressed(
            os.path.join(out_dir, f"examples_{train_key}_to_{test_key}.npz"),
            te_idx=te_idx, last=last_te, y=y_te, slot=slot_te,
            act_future=a_te)
        metrics["folds"].append(fold)
        with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("saved", os.path.join(out_dir, "metrics.json"))


if __name__ == "__main__":
    main()
