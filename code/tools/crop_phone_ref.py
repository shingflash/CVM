# -*- coding: utf-8 -*-
"""Crop the full phone sensor log to the mm_ref_phone_1218 capture window.

The full phone_ref1218.jsonl contains multiple browser sessions (541,658 lines).
Canonical multimodal dataset uses only events whose PC receive timestamp `recv`
falls inside the camera capture window recorded in mm_ref_phone_1218_meta.json.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "data" / "mm_ref_phone_1218_meta.json"
SRC = ROOT / "data" / "phone_ref1218.jsonl"
DST = ROOT / "data" / "phone_ref_1218_window.jsonl"


def main():
    meta = json.loads(META.read_text(encoding="utf-8-sig"))
    t0, t1 = float(meta["t_start"]), float(meta["t_end"])
    n_in = n_all = 0
    with open(SRC, "r", encoding="utf-8") as fi, open(DST, "w", encoding="utf-8") as fo:
        for line in fi:
            if not line.strip():
                continue
            n_all += 1
            try:
                rec = json.loads(line)
                recv = float(rec.get("recv", -1e20))
            except Exception:
                continue
            if t0 <= recv <= t1:
                fo.write(line)
                n_in += 1
    print(json.dumps({"src": str(SRC), "dst": str(DST), "t_start": t0, "t_end": t1,
                      "n_all": n_all, "n_window": n_in, "bytes": DST.stat().st_size},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
