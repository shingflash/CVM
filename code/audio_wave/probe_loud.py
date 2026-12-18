# -*- coding: utf-8 -*-
"""Loud-tone acoustic loop probe while the mic sits between the two earcups.
Records mic3 (headset mic? MME device 3) and a WASAPI loopback of the speaker at
the same time, so we can tell 'playback failed' from 'mic did not pick it up'."""
import os
import threading
import time
import numpy as np
import sounddevice as sd
import soundfile as sf
import soundcard as sc

OUT = os.path.dirname(os.path.abspath(__file__))
SR = 48000
DUR = 12.0
A = 0.9

# raise headphone volume to 100 %
try:
    import comtypes
    comtypes.CoInitialize()
    from pycaw.pycaw import AudioUtilities
    for d in AudioUtilities.GetAllDevices():
        if d.FriendlyName.startswith("耳机") and d.FriendlyName.startswith("耳机 (Realtek"):
            d.volume_percent = 100.0
            print("set volume", d.volume_percent)
except Exception as e:
    print("volume set failed:", e)

spk = sc.default_speaker()
print("speaker:", spk.name)
print("mics(soundcard):", [m.name for m in sc.all_microphones(include_loopback=True)])

loop_rec = sc.get_microphone(id=str(spk.name), include_loopback=True)
loop_buf = {}

def do_loop():
    loop_buf["x"] = loop_rec.record(int(DUR * SR), samplerate=SR)

def play(f, dur, amp=A):
    t = np.arange(int(dur * SR)) / SR
    tone = (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)
    spk.play(np.stack([tone, tone], 1), samplerate=SR)

tl = threading.Thread(target=do_loop, daemon=True)
tl.start()
rec = sd.rec(int(DUR * SR), samplerate=SR, channels=1, dtype="float32", device=3)
time.sleep(1.0)
play(440.0, 2.5)
time.sleep(0.5)
play(1000.0, 2.5)
sd.wait()
tl.join()
r = rec[:, 0]
sf.write(os.path.join(OUT, "probe_loud_mic3.wav"), r, SR)
lp = loop_buf["x"]
lp_mono = lp.mean(axis=1) if lp.ndim > 1 else lp
sf.write(os.path.join(OUT, "probe_loud_loopback.wav"), lp_mono, SR)

def amp(x, f, t0, t1, sr=SR):
    seg = x[int(t0 * sr):int(t1 * sr)].astype(np.float64)
    w = seg * np.hanning(len(seg))
    X = np.abs(np.fft.rfft(w))
    fr = np.fft.rfftfreq(len(seg), 1 / sr)
    i = (fr > f - 8) & (fr < f + 8)
    return float(2 * X[i].max() / len(seg))

print("mic  rms=%.4f peak=%.4f A440(1.2-3.4)=%.4f A440(0.2-0.9)=%.4f A1000(4.2-6.4)=%.4f A1000(8-11)=%.4f" % (
    float(np.sqrt((r ** 2).mean())), float(np.abs(r).max()),
    amp(r, 440, 1.2, 3.4), amp(r, 440, 0.2, 0.9), amp(r, 1000, 4.2, 6.4), amp(r, 1000, 8, 11)))
print("loop rms=%.4f peak=%.4f A440(1.2-3.4)=%.4f A1000(4.2-6.4)=%.4f" % (
    float(np.sqrt((lp_mono ** 2).mean())), float(np.abs(lp_mono).max()),
    amp(lp_mono, 440, 1.2, 3.4), amp(lp_mono, 1000, 4.2, 6.4)))
for i in range(int(DUR)):
    seg = r[i * SR:(i + 1) * SR].astype(np.float64)
    print("%2ds mic rms=%.4f" % (i, float(np.sqrt((seg ** 2).mean()))))
