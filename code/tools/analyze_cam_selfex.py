# -*- coding: utf-8 -*-
"""Analyze the synchronized webcam+serial self-excitation capture."""
import sys
import json
import numpy as np

D = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
NAME = sys.argv[1] if len(sys.argv) > 1 else "selfex_cam_1930"
fr = np.load(D + "\\" + NAME + "_frames.npy")
fts = np.load(D + "\\" + NAME + "_fts.npy")
P = []
S = []
all_lines = []
for ln in open(D + "\\" + NAME + "_serial.txt", encoding="utf-8"):
    t, rest = ln.rstrip("\n").split("\t", 1)
    t = float(t)
    p = rest.split(",")
    all_lines.append((t, p))
    if p[0] == "P" and len(p) == 3:
        P.append((t, int(p[2])))
    elif p[0] == "S" and len(p) >= 3 and p[2].isdigit():
        S.append((t, int(p[2])))
P = np.array(P, np.float64)
S = np.array(S, np.float64)
if len(P) == 0:
    print("no P lines"); sys.exit(1)

# P blocks: split where consecutive P lines are > 1 s apart
gaps = np.diff(P[:, 0])
cuts = np.where(gaps > 1.0)[0]
pstarts = [0] + [int(c) + 1 for c in cuts]
pends = [int(c) for c in cuts] + [len(P) - 1]

# frame action: -1 outside P blocks (S cycle / unknown), lvl 0..4 inside
act = np.full(len(fts), -1, np.int16)
for a, b in zip(pstarts, pends):
    tA, tB = P[a, 0], P[b, 0] + 0.25
    m = (fts >= tA) & (fts <= tB)
    idx = np.clip(np.searchsorted(P[:, 0], fts[m]) - 1, 0, len(P) - 1)
    act[m] = P[idx, 1].astype(np.int16)

g = fr.astype(np.float32).mean(axis=3)
gm = g.mean(axis=(1, 2))
print("frames %d, fts %.1fs..%.1fs (%.1fs)" % (len(fts), fts[0] - fts[0], fts[-1] - fts[0], fts[-1] - fts[0]))
print("P lines %d blocks %d ; S lines %d" % (len(P), len(pstarts), len(S)))
for a, b in zip(pstarts, pends):
    print("  P block: rel %.1f..%.1f s, steps %d, levels %s"
          % (P[a, 0] - fts[0], P[b, 0] - fts[0], b - a + 1,
             np.bincount(P[a:b + 1, 1].astype(int), minlength=5).tolist()))
if len(S):
    print("S lines rel:", np.round(S[:, 0] - fts[0], 1).tolist(), S[:, 1].astype(int).tolist())

sel = act >= 0
print("frames in P blocks: %d / %d" % (int(sel.sum()), len(fts)))
if sel.sum() > 20:
    gg = g[sel]
    lv = act[sel].astype(np.float32)
    gm2 = gm[sel]
    print("P-only: global corr %.3f" % np.corrcoef(gm2, lv)[0, 1])
    g0 = gg - gg.mean(axis=0, keepdims=True)
    l0 = lv - lv.mean()
    cm = (g0 * l0[:, None, None]).sum(axis=0) / (
        np.sqrt((g0 * g0).sum(axis=0) * (l0 * l0).sum()) + 1e-6)
    yy, xx = np.unravel_index(np.argmax(np.abs(cm)), cm.shape)
    print("P-only: per-pixel corr max %.3f at y=%d x=%d" % (cm[yy, xx], yy, xx))
    order = np.argsort(np.abs(cm).ravel())[-10:][::-1]
    for k in order:
        y, x = divmod(int(k), 160)
        print("   y=%3d x=%3d corr=%+.3f rgb=%s" % (y, x, cm[y, x], np.round(fr[sel][:, y, x, :].mean(axis=0), 0)))
    np.save(D + "\\" + NAME + "_corr_map.npy", cm)

# per-level brightness (global)
for l in range(5):
    m = act == l
    if m.sum():
        print("  level %d: n=%4d global mean %.2f std %.2f" % (l, m.sum(), gm[m].mean(), gm[m].std()))

np.savez(D + "\\" + NAME + "_dataset.npz", fts=fts, gm=gm, act=act, P=P)

# simple linear model test: next frame brightness from current level (in P blocks only)
if sel.sum() > 100:
    # features: one-hot of level & lag-1 one-hot -> next brightness
    idx = np.where(sel)[0]
    # build sequences of consecutive frames inside same P block
    X = []
    Y = []
    for i in range(len(idx) - 1):
        if idx[i + 1] == idx[i] + 1 and act[idx[i]] >= 0 and act[idx[i + 1]] >= 0:
            X.append(act[idx[i]])
            Y.append(gm[idx[i + 1]])
    X = np.array(X); Y = np.array(Y)
    if len(X) > 50:
        A = np.zeros((len(X), 5))
        A[np.arange(len(X)), X] = 1
        w, *_ = np.linalg.lstsq(A, Y, rcond=None)
        pred = A @ w
        r2 = 1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean()) ** 2).sum()
        print("level -> next global brightness: R2 %.3f, per-level means %s"
              % (r2, np.round(w, 1).tolist()))
