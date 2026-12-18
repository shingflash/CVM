# -*- coding: utf-8 -*-
"""Wait 25s (so the user can bring the earcup to the mic), then record 42s from the
headset mic while playing 440Hz and 1kHz tones; report whether the tones show up
in the recording vs the pre-tone baseline.

Playback goes through soundcard (WASAPI) instead of sounddevice: opening an MME
output stream after an MME input stream starves the recording (zeros after play)."""
import os
import time
import numpy as np
import sounddevice as sd
import soundfile as sf
import soundcard as sc

OUT = os.path.dirname(os.path.abspath(__file__))
SR = 48000
REC_D = 24.0
PRE = 2.0
F1, T1 = 440.0, 3.0
F2, T2 = 1000.0, 3.0
A = 0.35

spk = sc.default_speaker()

def play_tone(f, dur, amp=A):
    t = np.arange(int(dur * SR)) / SR
    tone = (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)
    spk.play(np.stack([tone, tone], 1), samplerate=SR)

def amp_at(x, f, t0, t1, sr=SR):
    seg = x[int(t0 * sr): int(t1 * sr)].astype(np.float64)
    w = seg * np.hanning(len(seg))
    X = np.abs(np.fft.rfft(w)); fr = np.fft.rfftfreq(len(seg), 1 / sr)
    i = (fr > f - 8) & (fr < f + 8)
    return float(2 * X[i].max() / len(seg))

rec = sd.rec(int(REC_D * SR), samplerate=SR, channels=1, dtype="float32", device=3)
time.sleep(PRE)
play_tone(F1, T1)
time.sleep(1.0)
play_tone(F2, T2)
sd.wait()
r = rec[:, 0]
sf.write(os.path.join(OUT, "loop_test_mic3.wav"), r, SR)
print("baseline rms", float(np.sqrt((r[: int(PRE * SR)] ** 2).mean())))
print("A440 pre=%.5f during=%.5f" % (amp_at(r, F1, 0.0, PRE - 0.2), amp_at(r, F1, PRE + 0.5, PRE + T1 - 0.5)))
print("A1000 pre=%.5f during=%.5f" % (amp_at(r, F2, PRE + 0.5, PRE + T1 - 0.5), amp_at(r, F2, PRE + T1 + 1.5, PRE + T1 + 1.0 + T2 - 0.5)))
print("peak", float(np.abs(r).max()))
for i in range(0, int(REC_D), 1):
    seg = r[i * SR:(i + 1) * SR].astype(np.float64)
    print("%2ds rms=%.4f" % (i, float(np.sqrt((seg ** 2).mean()))))
