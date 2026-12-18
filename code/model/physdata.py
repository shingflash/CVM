"""Spark-1 (STM32F407-RT-SPARK) sensor stream parsing for the physical small model.

Raw capture CSV rows (see tools/spark_capture.py + firmware/applications/main.c):
  I,<ms>,<ax>,<ay>,<az>,<gx>,<gy>,<gz>   IMU   100 Hz, accel 16384 LSB/g, gyro 131 LSB/dps
  L,<ms>,<lux*100>,<ps>                  AP3216C 10 Hz
  T,<ms>,<tempC*100>,<humi*100>          AHT20   1 Hz
  A,<ms>,<red>,<blue>                    LED action 3.33 Hz, 1 = on

`load_capture` parses those rows; `to_grid` lifts them to a uniform 100 Hz grid by
zero-order hold (forward fill), which is the representation the model consumes.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz", "lux", "ps", "temp", "humi", "red", "blue"]
CHANNEL_GROUPS = [("I", 6), ("L", 2), ("T", 2), ("A", 2)]
DT_MS = 10
FS_HZ = 100


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_capture(path: str) -> dict:
    """Parse a spark_capture CSV into {kind: int64 array [n, 1+nch]}."""
    rec = {"I": [], "L": [], "T": [], "A": []}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            p = line.strip().split(",")
            k = p[0]
            try:
                if k == "I" and len(p) == 8:
                    rec["I"].append([int(x) for x in p[1:]])
                elif k in ("L", "T", "A") and len(p) == 4:
                    rec[k].append([int(x) for x in p[1:]])
            except ValueError:
                continue
    out = {}
    for k, v in rec.items():
        if not v:
            raise ValueError(f"{path}: no {k} rows")
        out[k] = np.asarray(v, dtype=np.int64)
    return out


def to_grid(rec: dict, dt_ms: int = DT_MS):
    """Lift parsed rows onto a uniform 100 Hz grid. Returns (array [N, 12], t0_ms)."""
    t0 = min(int(v[0, 0]) for v in rec.values())
    t1 = max(int(v[-1, 0]) for v in rec.values())
    n = int((t1 - t0) // dt_ms) + 1
    mat = np.zeros((n, len(CHANNELS)), dtype=np.float32)
    start = 0
    col = 0
    for key, nch in CHANNEL_GROUPS:
        v = rec[key]
        ts = v[:, 0].astype(np.int64)
        vals = v[:, 1:1 + nch].astype(np.float32)
        idx = np.clip((ts - t0 + dt_ms // 2) // dt_ms, 0, n - 1).astype(np.int64)
        m = np.zeros((n, nch), dtype=np.float32)
        m[idx] = vals  # last write wins on collisions
        filled = np.zeros(n, dtype=bool)
        filled[idx] = True
        pos = np.maximum.accumulate(np.where(filled, np.arange(n), 0))
        m = m[pos]  # zero-order hold between samples
        start = max(start, int(np.argmax(filled)))
        mat[:, col:col + nch] = m
        col += nch
    return mat[start:], t0 + start * dt_ms


def load_grid(path: str):
    """Convenience: parse + lift. Returns (array [N, 12], t0_ms)."""
    return to_grid(load_capture(path))


def split_indices(n_steps: int, fs: int = FS_HZ, split=((0, 48), (49, 64), (65, 80))):
    """Chronological train/val/test ranges in seconds -> step index pairs."""
    return [(a * fs, min(b * fs, n_steps)) for a, b in split]


def normalize(arr: np.ndarray, train_end: int):
    """Per-channel z-score using only the first `train_end` grid steps."""
    mu = arr[:train_end].mean(axis=0)
    sd = arr[:train_end].std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (arr - mu) / sd, mu, sd
