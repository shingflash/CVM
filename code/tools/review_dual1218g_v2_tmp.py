# A 的独立复核（第二轮）：1218g 整改版 + 尺度锚
# 不复用 B 的 triangulate/world/diagnostics 代码；只读 B 的数据与标定结果。
import json, os
import numpy as np

ROOT = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys"
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "multimodal")
cxA, cyA, cxB, cyB = 320.0, 240.0, 320.0, 427.0
pcA = np.array([-35.0, 47.0, 28.9]); phB = np.array([-1.2, 19.7, 26.4])
base = float(np.linalg.norm(phB - pcA))
R_A = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], float)

cal = json.load(open(os.path.join(OUT, "dual_1218g_calib_free.json")))
fA, fB, dt = cal["fA"], cal["fB"], cal["dt"]
R, t = np.array(cal["R"]), np.array(cal["t"])
tr = np.load(os.path.join(DATA, "dual_1218g_track.npz"))
pr = np.load(os.path.join(DATA, "dual_1218g_pairs.npz"))
sel = pr["inlier"].astype(bool)
T = pr["t"][sel] - tr["pc_fts"][0]
UB, VB = pr["uB"][sel], pr["vB"][sel]
ok = np.isfinite(tr["pc_x"]) & (tr["pc_area"] >= 100) & (tr["pc_p"] > 0)
pct = tr["pc_fts"][ok] - tr["pc_fts"][0]
pcx, pcy = tr["pc_x"][ok], tr["pc_y"][ok]
ua = np.interp(T - dt, pct, pcx); va = np.interp(T - dt, pct, pcy)


def rays(fa, fb, RR, ua, va, ub, vb):
    dA = np.c_[(ua - cxA) / fa, (va - cyA) / fa, np.ones(len(ua))]
    dA /= np.linalg.norm(dA, axis=1, keepdims=True)
    dB = np.c_[(ub - cxB) / fb, (vb - cyB) / fb, np.ones(len(ub))]
    dB = dB @ RR.T
    dB /= np.linalg.norm(dB, axis=1, keepdims=True)
    return dA, dB


def tri_new(fa, fb, RR, tt, ua, va, ub, vb):
    dA, dB = rays(fa, fb, RR, ua, va, ub, vb)
    X = np.zeros((len(ua), 3)); dep = np.zeros((len(ua), 2)); ray_gap = np.zeros(len(ua))
    for i in range(len(ua)):
        a, b = dA[i], dB[i]
        sA, sB = np.linalg.lstsq(np.c_[a, -b], tt, rcond=None)[0]
        X[i] = 0.5 * (sA * a + tt + sB * b)
        dep[i] = sA, sB
        pa, pb = sA * a, tt + sB * b
        ray_gap[i] = np.linalg.norm(pa - pb)
    return X, dep, ray_gap


def tri_old(fa, fb, RR, tt, ua, va, ub, vb):
    # 旧写法：X = s*a 且 X = t + s*b 共享同一深度 s
    dA, dB = rays(fa, fb, RR, ua, va, ub, vb)
    X = np.zeros((len(ua), 3))
    for i in range(len(ua)):
        # 原代码 M=[I,-a; I,-b]、未知 [X,s] 的等价最小二乘：
        A = np.vstack([np.c_[np.eye(3), -dA[i]], np.c_[np.eye(3), -dB[i]]])
        rhs = np.r_[np.zeros(3), tt]
        sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
        X[i] = sol[:3]
    return X


def reproj_A(X, fa):
    return cxA + fa * X[:, 0] / X[:, 2], cyA + fa * X[:, 1] / X[:, 2]


def reproj_B(X, fb, RR, tt):
    # B 坐标系 = R^T (X_A - t)，行向量写成 (X - t) @ R
    XB = (X - tt) @ RR
    return cxB + fb * XB[:, 0] / XB[:, 2], cyB + fb * XB[:, 1] / XB[:, 2]


print("baseline", base, "n pairs", len(T))
X_new, dep, gap = tri_new(fA, fB, R, t, ua, va, UB, VB)
good = (dep[:, 0] > 0) & (dep[:, 1] > 0)
W_new = pcA + (X_new * base) @ R_A.T
print("NEW n good", good.sum(), "tri ray gap median cm", np.median(gap) * base)
print("NEW depthA pct", np.round(np.percentile(dep[good, 0] * base, [5, 50, 95]), 2),
      "depthB pct", np.round(np.percentile(dep[good, 1] * base, [5, 50, 95]), 2))
print("NEW bbox", np.round(W_new.max(0) - W_new.min(0), 2))
print("NEW world pct", np.round(np.percentile(W_new, [5, 25, 50, 75, 95], axis=0), 2).tolist())
raw = float(np.linalg.norm(np.diff(W_new, axis=1 if False else 0), axis=1).sum())
k = 5; pad = np.pad(W_new, ((k // 2, k // 2), (0, 0)), mode="edge")
sm = np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(3)], axis=1)
smooth = float(np.linalg.norm(np.diff(sm, axis=0), axis=1).sum())
step = np.linalg.norm(np.diff(W_new, axis=0), axis=1) / np.maximum(np.diff(T[good]), 1e-6)
print("NEW path raw", round(raw, 2), "smooth", round(smooth, 2), "speed p10/50/90", np.round(np.percentile(step, [10, 50, 90]), 2))
# 与 B 落盘 npz 对比
wp = np.load(os.path.join(OUT, "dual_1218g_world_track.npz"))
Wb = wp["Xworld_cm"]
print("npz keys", list(wp.keys()), "shape B", Wb.shape, "shape new", W_new.shape)
if Wb.shape == W_new.shape:
    print("max diff vs B npz mm", float(np.max(np.abs(Wb - W_new)) * 10))

# 新旧三角化回投误差（A/B 两机原始像素）
for name, X in (("NEW", X_new), ("OLD", tri_old(fA, fB, R, t, ua, va, UB, VB))):
    uA2, vA2 = reproj_A(X, fA)
    uB2, vB2 = reproj_B(X, fB, R, t)
    eA = np.hypot(uA2 - ua, vA2 - va)
    eB = np.hypot(uB2 - UB, vB2 - VB)
    print(name, "reproj median A/B", round(float(np.median(eA)), 2), round(float(np.median(eB)), 2),
          "mean A/B", round(float(eA.mean()), 2), round(float(eB.mean()), 2),
          "p90 A/B", round(float(np.percentile(eA, 90)), 2), round(float(np.percentile(eB, 90)), 2))

# 尺度锚
anch = json.load(open(os.path.join(OUT, "dual_anchor1218g_scale.json")))
sens = json.load(open(os.path.join(OUT, "dual_1218g_sensitivity.json")))
sol = {r["name"]: (r["fA"], r["fB"], np.array(r["R"]), np.array(r["t"])) for r in sens}
sol["calib_free"] = (fA, fB, R, t)
print("\nANCHOR known", anch["known_short_cm"], "pairs", len(anch["pairs"]))
# 检查端点重投误差（在各自解下）
for sname, (fa, fb, RR, tt) in sol.items():
    lens = []; eA_all = []; eB_all = []
    for pr_ in anch["pairs"]:
        P = []
        for pa, pb in ((pr_["tl_a"], pr_["tl_b"]), (pr_["tr_a"], pr_["tr_b"])):
            X, dep_, gap_ = tri_new(fa, fb, RR, tt, np.array([pa[0]]), np.array([pa[1]]), np.array([pb[0]]), np.array([pb[1]]))
            P.append(X[0])
            uA2, vA2 = reproj_A(X, fa); uB2, vB2 = reproj_B(X, fb, RR, tt)
            eA_all.append(float(np.hypot(uA2[0] - pa[0], vA2[0] - pa[1])))
            eB_all.append(float(np.hypot(uB2[0] - pb[0], vB2[0] - pb[1])))
        lens.append(float(np.linalg.norm(P[0] - P[1]) * base))
    lens = np.array(lens)
    print("%-22s med %.3f [%.3f, %.3f] std %.3f rejA/B med %.2f/%.2f max %.2f/%.2f" % (
        sname, np.median(lens), lens.min(), lens.max(), lens.std(), np.median(eA_all), np.median(eB_all), max(eA_all), max(eB_all)))

# 锚点端点像素误差传播：给每个角点加 0.5/1 px 随机噪声，看短边长度变化
fa, fb, RR, tt = sol["soft_wa1000_wr500"]
lens0 = []
for pr_ in anch["pairs"]:
    P = []
    for pa, pb in ((pr_["tl_a"], pr_["tl_b"]), (pr_["tr_a"], pr_["tr_b"])):
        X, _, _ = tri_new(fa, fb, RR, tt, np.array([pa[0]]), np.array([pa[1]]), np.array([pb[0]]), np.array([pb[1]]))
        P.append(X[0])
    lens0.append(np.linalg.norm(P[0] - P[1]) * base)
lens0 = np.array(lens0)
rng = np.random.default_rng(42)
for sig in (0.5, 1.0, 2.0):
    cur = []
    for _ in range(420):
        ls = []
        for pr_ in anch["pairs"]:
            P = []
            for pa, pb in ((pr_["tl_a"], pr_["tl_b"]), (pr_["tr_a"], pr_["tr_b"])):
                a = np.array(pa) + rng.normal(0, sig, 2)
                b = np.array(pb) + rng.normal(0, sig, 2)
                X, _, _ = tri_new(fa, fb, RR, tt, a[:1], a[1:], b[:1], b[1:])
                P.append(X[0])
            ls.append(np.linalg.norm(P[0] - P[1]) * base)
        cur.append(np.median(ls))
    cur = np.array(cur)
    print("endpoint noise sig %.1f px -> median length sd %.3f cm, p5/p95 %.3f/%.3f" % (
        sig, cur.std(), np.percentile(cur, 5), np.percentile(cur, 95)))

# 锚点长度 vs 像素角点的手工扰动（单点 1px 沿边方向）
print("\nDONE")
