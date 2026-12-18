import numpy as np, csv, sys

path = sys.argv[1] if len(sys.argv) > 1 else r"F:\ai_sensor_data\spark_label5_1915.csv"
ks = []; I = []; L = []; T = []
for line in open(path, encoding="utf-8", errors="ignore"):
    if line.startswith("K,"):
        p = line.strip().split(","); ks.append((int(p[1]), int(p[2])))
    elif line.startswith("I,"):
        p = line.strip().split(","); I.append([float(v) for v in p[1:]])
    elif line.startswith("L,"):
        p = line.strip().split(","); L.append([float(v) for v in p[1:]])
    elif line.startswith("T,"):
        p = line.strip().split(","); T.append([float(v) for v in p[1:]])
I = np.array(I); L = np.array(L); T = np.array(T)
ks = sorted(ks, key=lambda x: x[0])
print("K:", [(k[1], k[0]) for k in ks])
Ms = I[:, 0]; ax, ay, az = I[:, 1], I[:, 2], I[:, 3]; gx, gy, gz = I[:, 4], I[:, 5], I[:, 6]
pitch = np.degrees(np.arctan2(ax, np.sqrt(ay**2 + az**2)))
roll = np.degrees(np.arctan2(ay, az))
labels = ["静置", "倾斜X(pitch)", "回中", "倾斜Y(roll)", "回中", "绕Z旋转", "快晃", "抬起放下", "轻敲", "盖光", "松开", "吹气"]
rows = []
for i in range(12):
    a, b = ks[i][0], ks[i + 1][0]
    m = (Ms >= a) & (Ms < b)
    l = (L[:, 0] >= a) & (L[:, 0] < b)
    t = (T[:, 0] >= a) & (T[:, 0] < b)
    print("S%02d %-14s gyro_std=(%5.1f,%5.1f,%5.1f) gmax=%5.1f acc_std=(%.3f,%.3f,%.3f) pitch[%.1f..%.1f] roll[%.1f..%.1f] lux=%.1f psmax=%d H[%.1f->%.1f]" % (
        i + 1, labels[i],
        np.std(gx[m]) / 131, np.std(gy[m]) / 131, np.std(gz[m]) / 131,
        max(abs(gx[m]).max(), abs(gy[m]).max(), abs(gz[m]).max()) / 131,
        np.std(ax[m]) / 16384, np.std(ay[m]) / 16384, np.std(az[m]) / 16384,
        pitch[m].min(), pitch[m].max(), roll[m].min(), roll[m].max(),
        np.mean(L[l, 1]) / 100 if l.sum() else float("nan"),
        int(L[l, 2].max()) if l.sum() else -1,
        T[t, 2][0] / 100 if t.sum() else float("nan"),
        T[t, 2][-1] / 100 if t.sum() else float("nan")))
    rows.append({"slot": i + 1, "label": labels[i], "start_ms": int(a), "end_ms": int(b)})
if "--write" in sys.argv:
    out = r"C:\Users\25713\Documents\deepseek-harness\default-workspace\spark_phys\data\labels_label5.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", out)
