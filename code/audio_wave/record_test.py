# -*- coding: utf-8 -*-
"""Record 30s from both candidate mics so the user can speak/tap to verify which mic works."""
import os
import threading
import numpy as np
import sounddevice as sd
import soundfile as sf

OUT = os.path.dirname(os.path.abspath(__file__))
SR = 48000
DUR = 30.0
DEVS = {2: "array", 3: "headset"}

def rec(dev, buf, errs):
    try:
        buf[dev] = sd.rec(int(DUR * SR), samplerate=SR, channels=1, dtype="float32", device=dev)
    except Exception as e:
        errs[dev] = e

buf, errs = {}, {}
threads = [threading.Thread(target=rec, args=(d, buf, errs)) for d in DEVS]
for t in threads: t.start()
sd.wait()
for t in threads: t.join()
for d in DEVS:
    if d in errs:
        print("ERR", d, errs[d]); continue
    r = buf[d][:, 0]
    fn = os.path.join(OUT, f"mic_test_{DEVS[d]}.wav")
    sf.write(fn, r, SR)
    # report loudest 0.1s block
    blk = int(0.1 * SR)
    rms = np.sqrt((r[: len(r) // blk * blk].reshape(-1, blk) ** 2).mean(1))
    print(f"mic{d}({DEVS[d]}): rms_all={np.sqrt((r**2).mean()):.5f} peak={np.abs(r).max():.4f} loudest_block={rms.max():.4f} at {rms.argmax()*0.1:.1f}s -> {fn}", flush=True)
