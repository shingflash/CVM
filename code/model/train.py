r"""From-scratch physical small model on 星火一号 raw sensor streams.

Everything is deterministic given --seeds and the input CSV (CPU only, fixed
thread count, fixed numpy shuffling). Outputs results/metrics.json,
results/examples.npz and results/checkpoints/*.pt.

Run:
  D:\ComfyUI\venv\Scripts\python.exe train.py ^
      --data ..\data\spark_play_1812.csv --out ..\results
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
from model import N_SENSOR, FlatMLP, PhysTCN, count_params  # noqa: E402
from physdata import CHANNELS, FS_HZ, load_grid, normalize, sha256_file  # noqa: E402

SENSOR_CH = CHANNELS[:N_SENSOR]  # ax,ay,az,gx,gy,gz,lux,ps,temp,humi


def parse_split(s: str):
    out = []
    for part in s.split(","):
        a, b = part.split(":")
        out.append((int(a), int(b)))
    return out


def windows(arr_in: np.ndarray, arr_tgt: np.ndarray, idx: np.ndarray, window: int):
    """Build [n, C_in, W] inputs and [n, 10] sensor targets from the 100 Hz grid."""
    sl = np.lib.stride_tricks.sliding_window_view(arr_in, window, axis=0)
    x = np.ascontiguousarray(sl[idx])
    y = np.ascontiguousarray(arr_tgt[idx + window, :N_SENSOR])
    return x, y


def rollout_truth(arr_tgt: np.ndarray, idx: np.ndarray, window: int, horizon: int):
    return np.ascontiguousarray(
        np.stack([arr_tgt[i + window:i + window + horizon, :N_SENSOR] for i in idx])
    )


def trange(a, b, stride=1):
    return np.arange(a, b, stride, dtype=np.int64)


class Ridge:
    """Closed-form ridge on the flattened 1 s window -> residual over last frame."""

    def __init__(self, alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)):
        self.alphas = alphas

    @staticmethod
    def design(x):
        z = x.reshape(len(x), -1).astype(np.float64)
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


def pred_sensors(model, xb):
    return xb[:, :N_SENSOR, -1] + model(xb)


def train_model(make_model, x_tr, y_tr, x_va, y_va, seed, args, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model().to(device)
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
            loss = loss_fn(pred_sensors(model, xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            tot, cnt = 0.0, 0
            for s in range(0, len(x_va), 1024):
                xb = torch.from_numpy(x_va[s:s + 1024]).to(device)
                yb = torch.from_numpy(y_va[s:s + 1024]).to(device)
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


def predict(model, x, device, batch=1024):
    outs = []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(x), batch):
            xb = torch.from_numpy(x[s:s + batch]).to(device)
            outs.append(pred_sensors(model, xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def rollout_model(model, x, act_future, horizon, device, batch=256):
    """Autoregressive rollout. act_future: None or float32 tensor [n, H, 2]."""
    out = []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(x), batch):
            xb = torch.from_numpy(x[s:s + batch]).to(device)
            preds = []
            for h in range(horizon):
                p = pred_sensors(model, xb)  # [b, 10]
                preds.append(p)
                if act_future is not None:
                    step = torch.cat([p, act_future[s:s + batch, h, :].to(device)], dim=1)
                else:
                    step = p
                xb = torch.cat([xb[:, :, 1:], step.unsqueeze(-1)], dim=2)
            out.append(torch.stack(preds, dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


def rollout_ridge(ridge, x, act_future, horizon, batch=256):
    out = []
    for s in range(0, len(x), batch):
        xb = x[s:s + batch].copy()
        preds = []
        for h in range(horizon):
            p = ridge.predict(xb).astype(np.float32)
            preds.append(p)
            if act_future is not None:
                step = np.concatenate([p, act_future[s:s + batch, h, :]], axis=1)
            else:
                step = p
            xb = np.concatenate([xb[:, :, 1:], step[:, :, None]], axis=2)
        out.append(np.stack(preds, axis=1))
    return np.concatenate(out, axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "data", "spark_play_1812.csv"))
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    p.add_argument("--split", default="0:48,49:64,65:80", help="train:val:test seconds ranges")
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--rollout", type=int, default=50)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--hidden", type=int, default=48)
    p.add_argument("--examples", type=int, default=3)
    p.add_argument("--no-action", action="store_true",
                   help="use only the 10 sensor channels as input (drop LED action bits)")
    p.add_argument("--train-seconds", type=float, default=0.0,
                   help="if >0, train only on the first N seconds of the train split")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    device = torch.device(args.device)
    data_path = os.path.abspath(args.data)
    out_dir = os.path.abspath(args.out)
    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)

    raw, t0 = load_grid(data_path)
    split = parse_split(args.split)
    (tr_a, tr_b), (va_a, va_b), (te_a, te_b) = split
    max_b = min(te_b * FS_HZ, len(raw))
    arr, mu, sd = normalize(raw[:max_b], tr_b * FS_HZ)  # [max_b, 12] normalized
    W, H = args.window, args.rollout
    tr_end = tr_b * FS_HZ
    if args.train_seconds and args.train_seconds > 0:
        tr_end = min(tr_end, tr_a * FS_HZ + int(args.train_seconds * FS_HZ))
    tr_idx = trange(tr_a * FS_HZ, min(tr_end - W, len(arr) - W))
    va_idx = trange(va_a * FS_HZ, min(va_b * FS_HZ - W, len(arr) - W))
    te_idx = trange(te_a * FS_HZ, min(te_b * FS_HZ - W, len(arr) - W))
    ro_idx = trange(te_a * FS_HZ, min(te_b * FS_HZ - W - H, len(arr) - W - H))
    for name, idx in (("train", tr_idx), ("val", va_idx), ("test", te_idx), ("rollout", ro_idx)):
        if len(idx) < 10:
            raise SystemExit(f"split {name} too small ({len(idx)} windows); check --split / data length")

    if args.no_action:
        arr_in = arr[:, :N_SENSOR]
    else:
        arr_in = arr

    x_tr, y_tr = windows(arr_in, arr, tr_idx, W)
    x_va, y_va = windows(arr_in, arr, va_idx, W)
    x_te, y_te = windows(arr_in, arr, te_idx, W)
    x_ro, y_ro = windows(arr_in, arr, ro_idx, W)
    truth_ro = rollout_truth(arr, ro_idx, W, H)
    if args.no_action:
        act_future = None
    else:
        idx_mat = ro_idx[:, None] + W + np.arange(H)[None, :]
        act_future = torch.from_numpy(arr[idx_mat][:, :, N_SENSOR:].astype(np.float32))
    n_in = int(arr_in.shape[1])

    print(f"data={data_path} grid={raw.shape} used={arr.shape} inputs={n_in}ch "
          f"train={len(x_tr)} val={len(x_va)} test={len(x_te)} rollout={len(x_ro)} "
          f"n_params TCN={count_params(PhysTCN(n_in=n_in, hidden=args.hidden))} "
          f"MLP={count_params(FlatMLP(n_in=n_in, window=W))}", flush=True)

    metrics = {
        "data": {
            "file": os.path.basename(data_path), "sha256": sha256_file(data_path),
            "grid_steps_full": int(raw.shape[0]), "grid_steps_used": int(arr.shape[0]),
            "t0_ms": int(t0), "fs_hz": FS_HZ, "sensor_channels": SENSOR_CH,
        },
        "split": {"train_s": [tr_a, tr_b], "val_s": [va_a, va_b], "test_s": [te_a, te_b]},
        "inputs": "sensors" if args.no_action else "sensors+action",
        "window": W, "rollout_horizon": H, "seeds": args.seeds,
        "torch": torch.__version__, "device": args.device, "threads": args.threads,
        "param_counts": {
            "PhysTCN": count_params(PhysTCN(n_in=n_in, hidden=args.hidden)),
            "FlatMLP": count_params(FlatMLP(n_in=n_in, window=W)),
        },
        "normalization": {"mu": mu.tolist(), "sd": sd.tolist()},
        "one_step_mse": {}, "rollout_mse": {},
    }

    # --- Baselines -----------------------------------------------------
    last_te = arr[te_idx + W - 1, :N_SENSOR]
    tgt_te = arr[te_idx + W, :N_SENSOR]
    pers_per_ch = ((tgt_te - last_te) ** 2).mean(axis=0)
    ridge = Ridge().fit(x_tr, y_tr, x_va, y_va)
    pred_ridge_te = ridge.predict(x_te)
    ridge_te = float(((pred_ridge_te - y_te) ** 2).mean())
    ridge_per_ch = ((pred_ridge_te - y_te) ** 2).mean(axis=0)
    print(f"baseline persistence test MSE={float(pers_per_ch.mean()):.5f}  "
          f"ridge(alpha={ridge.alpha}) MSE={ridge_te:.5f}", flush=True)

    metrics["one_step_mse"]["persistence"] = {
        "overall": float(pers_per_ch.mean()),
        "per_channel": {c: float(v) for c, v in zip(SENSOR_CH, pers_per_ch)},
    }
    metrics["one_step_mse"]["ridge"] = {
        "overall": ridge_te, "alpha": ridge.alpha,
        "per_channel": {c: float(v) for c, v in zip(SENSOR_CH, ridge_per_ch)},
    }
    metrics["one_step_mse"]["persistence"]["per_channel"] = pers_per_ch.tolist()
    metrics["one_step_mse"]["ridge"]["per_channel"] = ridge_per_ch.tolist()

    pers_roll = np.repeat(x_ro[:, :N_SENSOR, -1:], H, axis=2).transpose(0, 2, 1)
    pers_roll_mse = ((pers_roll - truth_ro) ** 2).mean(axis=(0, 2))
    ridge_roll = rollout_ridge(ridge, x_ro, None if args.no_action else act_future.numpy(), H)
    ridge_roll_mse = ((ridge_roll - truth_ro) ** 2).mean(axis=(0, 2))
    metrics["rollout_mse"]["persistence"] = {"curve": pers_roll_mse.tolist()}
    metrics["rollout_mse"]["ridge"] = {"curve": ridge_roll_mse.tolist()}

    # --- Neural models ---------------------------------------------------
    factories = {
        "PhysTCN": lambda: PhysTCN(n_in=n_in, hidden=args.hidden),
        "FlatMLP": lambda: FlatMLP(n_in=n_in, window=W),
    }
    examples_saved = False
    for name, factory in factories.items():
        seeds_mse, seeds_val, seed_per_ch, seed_curve, times = [], [], [], [], []
        first_roll = None
        for seed in range(args.seeds):
            t_start = time.time()
            model, best_val, epochs_run = train_model(factory, x_tr, y_tr, x_va, y_va, seed, args, device)
            p_te = predict(model, x_te, device)
            mse = float(((p_te - y_te) ** 2).mean())
            per_ch = ((p_te - y_te) ** 2).mean(axis=0)
            roll = rollout_model(model, x_ro, act_future, H, device)
            roll_mse = ((roll - truth_ro) ** 2).mean(axis=(0, 2))
            seeds_mse.append(mse)
            seeds_val.append(float(best_val))
            seed_per_ch.append(per_ch)
            seed_curve.append(roll_mse)
            dt = time.time() - t_start
            times.append(dt)
            torch.save({"state_dict": model.state_dict()},
                       os.path.join(out_dir, "checkpoints", f"{name}_seed{seed}.pt"))
            print(f"{name} seed={seed} epochs={epochs_run} val={best_val:.5f} test={mse:.5f} "
                  f"rollout@50={roll_mse[-1]:.5f} time={dt:.1f}s", flush=True)
            if seed == 0:
                first_roll = roll
        per_ch_mean = np.mean(seed_per_ch, axis=0)
        curve_mean = np.mean(seed_curve, axis=0)
        curve_std = np.std(seed_curve, axis=0)
        metrics["one_step_mse"][name] = {
            "overall_mean": float(np.mean(seeds_mse)), "overall_std": float(np.std(seeds_mse)),
            "per_seed": [float(v) for v in seeds_mse],
            "val_best_per_seed": seeds_val,
            "per_channel_mean": {c: float(v) for c, v in zip(SENSOR_CH, per_ch_mean)},
            "per_channel_mean_list": per_ch_mean.tolist(),
        }
        metrics["rollout_mse"][name] = {
            "curve_mean": curve_mean.tolist(), "curve_std": curve_std.tolist(),
            "per_seed_curves": [c.tolist() for c in seed_curve],
        }
        metrics.setdefault("train_time_s", {})[name] = times
        if not examples_saved and args.examples > 0:
            sel = np.linspace(0, len(x_ro) - 1, args.examples).astype(int)
            np.savez_compressed(
                os.path.join(out_dir, "examples.npz"),
                history=x_ro[sel], truth=truth_ro[sel], pred_tcn=first_roll[sel],
                channels=np.array(SENSOR_CH),
                window_start_s=(ro_idx[sel] / FS_HZ),
            )
            examples_saved = True

    hor_steps = [h for h in (1, 10, 25, 50) if h <= H]
    summary = {}
    for method, d in metrics["rollout_mse"].items():
        curve = np.asarray(d["curve_mean"] if "curve_mean" in d else d["curve"])
        d["mse_at"] = {f"{h * 10}ms": float(curve[h - 1]) for h in hor_steps}
        if "curve_std" in d:
            std = np.asarray(d["curve_std"])
            d["std_at"] = {f"{h * 10}ms": float(std[h - 1]) for h in hor_steps}
        summary[method] = {f"{h * 10}ms": round(float(curve[h - 1]), 5) for h in hor_steps}
    metrics["rollout_summary_mse"] = summary
    metrics["command"] = " ".join([sys.executable] + sys.argv)

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\n=== one-step test MSE (normalized units, 10 sensor channels) ===")
    for k in ("persistence", "ridge", "FlatMLP", "PhysTCN"):
        d = metrics["one_step_mse"].get(k)
        if not d:
            continue
        if "overall_mean" in d:
            print(f"{k:12s} {d['overall_mean']:.5f} ± {d['overall_std']:.5f}  per_seed={['%.5f' % v for v in d['per_seed']]}")
        else:
            print(f"{k:12s} {d['overall']:.5f}")
    print("\n=== rollout MSE (mean over sensor channels) ===")
    for method, row in summary.items():
        print(f"{method:12s} " + "  ".join(f"{k}={v:.5f}" for k, v in row.items()))
    print(f"\nsaved: {os.path.join(out_dir, 'metrics.json')}")


if __name__ == "__main__":
    main()
