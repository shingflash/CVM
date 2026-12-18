import numpy as np, cv2, json, os, pickle

BASE = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data"
TAG = "dual_dual_1218f"
ph_d = os.path.join(BASE, TAG + "_phone")
pc_d = os.path.join(BASE, TAG + "_pc")
pc_fts = np.load(os.path.join(pc_d, "pc_fts.npy"))
rows = [json.loads(l) for l in open(os.path.join(ph_d, "frames.jsonl")) if l.strip()]
rows = [r for r in rows if pc_fts[0] <= r["recv"] <= pc_fts[-1] + 0.05]
recv = np.array([r["recv"] for r in rows])
# P states
P = []
for line in open(os.path.join(BASE, TAG + "_serial.txt"), errors="ignore"):
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 2:
        continue
    a = parts[-1].split(",")
    if a[0] == "P" and len(a) >= 2:
        P.append((float(parts[0]), int(a[2])))
P = np.array(P)
j = np.searchsorted(P[:, 0], recv, "right") - 1
pstate = np.where(j >= 0, P[np.clip(j, 0, len(P) - 1), 1], -1).astype(int)

allc = []
for i, r in enumerate(rows):
    im = cv2.imread(os.path.join(ph_d, r["file"]))
    m = (im.min(2) >= 250).astype(np.uint8)
    n, l, st, cen = cv2.connectedComponentsWithStats(m, 8)
    for k in range(1, n):
        a = int(st[k, 4])
        if a < 300:
            continue
        x, y, w, h = map(int, st[k, :4])
        cx, cy = float(cen[k, 0]), float(cen[k, 1])
        comp = im[y:y + h, x:x + w].reshape(-1, 3).astype(float)
        mean = comp.mean(0)
        chroma = float((comp.max(1) - comp.min(1)).mean())
        allc.append((i, a, cx, cy, chroma, mean[0], mean[1], mean[2], x, y, w, h))

print("total candidates", len(allc), "frames", len(rows))
# greedy cluster by centroid distance < 30 px, counting distinct frames
clusters = []
for c in allc:
    placed = False
    for cl in clusters:
        if abs(c[2] - cl["cx"]) < 30 and abs(c[3] - cl["cy"]) < 30:
            cl["items"].append(c)
            cl["cx"] = np.mean([q[2] for q in cl["items"]])
            cl["cy"] = np.mean([q[3] for q in cl["items"]])
            placed = True
            break
    if not placed:
        clusters.append({"cx": c[2], "cy": c[3], "items": [c]})
for cl in clusters:
    fr = set(q[0] for q in cl["items"])
    cl["nfr"] = len(fr)
clusters.sort(key=lambda cl: -cl["nfr"])
print("clusters", len(clusters))
for cl in clusters[:30]:
    if cl["nfr"] < 8:
        continue
    items = cl["items"]
    print("cl nfr=%d center=(%.0f,%.0f) med_area=%.0f chroma=%.1f bbox_med=(%.0f,%.0f,%.0f,%.0f)" % (
        cl["nfr"], cl["cx"], cl["cy"], np.median([q[1] for q in items]),
        np.median([q[4] for q in items]),
        np.median([q[8] for q in items]), np.median([q[9] for q in items]),
        np.median([q[10] for q in items]), np.median([q[11] for q in items])))

pickle.dump(dict(rows=rows, recv=recv, pstate=pstate, allc=allc, clusters=clusters), open(os.path.join(BASE, "phone_cands.pkl"), "wb"))
print("saved", os.path.join(BASE, "phone_cands.pkl"))
