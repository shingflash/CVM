# -*- coding: utf-8 -*-
"""Wait 5 s for the message to reach the user, then record 60 s of speech from
the headset mic (device 3, 48 kHz mono)."""
import os
import time
import numpy as np
import sounddevice as sd
import soundfile as sf

OUT = os.path.dirname(os.path.abspath(__file__))
SR = 48000
DUR = 60.0
time.sleep(5.0)
rec = sd.rec(int(DUR * SR), samplerate=SR, channels=1, dtype="float32", device=3)
sd.wait()
r = rec[:, 0]
sf.write(os.path.join(OUT, "speech_train.wav"), r, SR)
print("rms", float(np.sqrt((r ** 2).mean())), "peak", float(np.abs(r).max()))
for i in range(0, int(DUR), 2):
    seg = r[i * SR:(i + 2) * SR].astype(np.float64)
    print("%2ds rms=%.4f" % (i, float(np.sqrt((seg ** 2).mean()))))
