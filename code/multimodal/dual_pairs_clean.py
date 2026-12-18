import pickle, numpy as np, os
from collections import defaultdict

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
d = pickle.load(open(os.path.join(BASE, "phone_cands.pkl"), "rb"))
rows = d["rows"]; recv = d["recv"]; pstate = d["pstate"]; allc = d["allc"]
track = np.load(os.path.join(BASE, "dual_track_pairs.npz"))
pc_fts = track["pc_fts"]; pc_x = track["pc_x"]; pc_y = track["pc_y"]; pc_area = track["pc_area"]; pc_p = track["pc_p"]
good_pc = np.isfinite(pc_x) & (pc_area >= 100)
gt = pc_fts[good_pc]; gx = pc_x[good_pc]; gy = pc_y[good_pc]

byf = defaultdict(list)
for c in allc:
    if 1800 <= c[1] <= 9000 and c[4] < 25:
        byf[c[0]].append(c)

T = []; UA = []; VA = []; UB = []; VB = []; AREA = []; PS = []; PHI = []; CL = []
for i, t in enumerate(recv):
    if pstate[i] <= 0:
        continue
    cs = byf.get(i, [])
    if len(cs) != 1:
        continue
    c = cs[0]
    k = np.searchsorted(gt, t)
    cand = []
    if k - 1 >= 0: cand.append(k - 1)
    if k < len(gt): cand.append(k)
    if not cand:
        continue
    kk = min(cand, key=lambda q: abs(gt[q] - t))
    if abs(gt[kk] - t) > 0.06:
        continue
    T.append(t); UA.append(gx[kk]); VA.append(gy[kk]); UB.append(c[2]); VB.append(c[3]); AREA.append(c[1]); PS.append(pstate[i]); PHI.append(i)
    CL.append(float(rows[i].get("client_t", 0)) / 1000.0)
T = np.array(T); UA = np.array(UA); VA = np.array(VA); UB = np.array(UB); VB = np.array(VB); AREA = np.array(AREA); PS = np.array(PS); PHI = np.array(PHI); CL = np.array(CL)
print("clean pairs", len(T), "time range", T.min() - pc_fts[0], T.max() - pc_fts[0])
np.savez(os.path.join(BASE, "dual_pairs_clean.npz"), t=T, uA=UA, vA=VA, uB=UB, vB=VB, area=AREA, p=PS, phi=PHI, client_t=CL, pc_fts=pc_fts)
# print some
for k in range(0, len(T), max(1, len(T) // 20)):
    print("t=%.2f P%d A=(%.0f,%.0f) B=(%.0f,%.0f) area=%d" % (T[k] - pc_fts[0], PS[k], UA[k], VA[k], UB[k], VB[k], AREA[k]))
