# -*- coding: utf-8 -*-
"""Merge C2 run JSON shards into canonical results_c2_camera.json (dedupe)."""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "results_c2_camera.json")
SHARDS = [
    "results_c2_camera_actionsA.json",
    "results_c2_camera_actionsB.json",
    "results_c2_camera_actions_vq_shuffle.json",
    "results_c2_camera_actions_super_noaction.json",
    "results_c2_camera_actions_super_shuffle.json",
]


def main():
    if os.path.exists(BASE):
        kp = os.path.join(HERE, "results_c2_camera_premerge_backup.json")
        if not os.path.exists(kp):
            shutil.copy2(BASE, kp)
        base = json.load(open(BASE, encoding="utf-8"))
    else:
        base = {"config": {}, "runs": []}
    merged = {}
    order = []
    for r in base.get("runs", []):
        key = (r["group"], r["action"], r.get("seed"), r["fold"])
        if key not in merged:
            order.append(key)
        merged[key] = r
    for sh in SHARDS:
        p = os.path.join(HERE, sh)
        if not os.path.exists(p):
            print("missing shard", sh)
            continue
        try:
            old = json.load(open(p, encoding="utf-8"))
        except Exception as e:
            print("warn unreadable", sh, e)
            continue
        n = 0
        for r in old.get("runs", []):
            key = (r["group"], r["action"], r.get("seed"), r["fold"])
            if key not in merged:
                order.append(key)
            merged[key] = r
            n += 1
        print(sh, "runs", n)
    runs = [merged[k] for k in order]
    base["runs"] = runs
    by = {}
    for r in runs:
        k = (r["group"], r["action"])
        by[k] = by.get(k, 0) + 1
    for k in sorted(by, key=lambda x: (str(x[0]), str(x[1]))):
        print(k, by[k])
    with open(BASE, "w", encoding="utf-8") as f:
        json.dump(base, f, ensure_ascii=False, indent=1)
    print("merged total runs", len(runs), "->", BASE)


if __name__ == "__main__":
    main()
