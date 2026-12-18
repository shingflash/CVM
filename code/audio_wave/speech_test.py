# -*- coding: utf-8 -*-
"""Record 25 s from the headset mic (device 3) so the user can speak into it."""
import os
import numpy as np
import sounddevice as sd
import soundfile as sf

OUT = os.path.dirname(os.path.abspath(__file__))
SR = 48000
DUR = 25.0
rec = sd.rec(int(DUR * SR), samplerate=SR, channels=1, dtype="float32", device=3)
sd.wait()
r = rec[:, 0]
sf.write(os.path.join(OUT, "speech_test_mic3.wav"), r, SR)
print("rms", float(np.sqrt((r ** 2).mean())), "peak", float(np.abs(r).max()))
for i in range(int(DUR)):
    seg = r[i * SR:(i + 1) * SR].astype(np.float64)
    print("%2ds rms=%.4f" % (i, float(np.sqrt((seg ** 2).mean()))))
