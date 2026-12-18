# -*- coding: utf-8 -*-
"""Probe the headset: record ambient, then play a tone through the headphone output
while recording from candidate mic devices; report RMS/peak so we can tell which
device actually hears the headset."""
import os
import time
import numpy as np
import sounddevice as sd
import soundfile as sf

OUT = os.path.dirname(os.path.abspath(__file__))
DUR = 2.0
SR = 48000
TONE_F = 1000.0
TONE_A = 0.15

CAND_MICS = [1, 3, 22, 2]   # PicoStreamingMicrophone(MME), Realtek mic(MME), Realtek mic(WASAPI), array
CAND_OUTS = [6, 19]         # 耳机 Realtek (MME / WASAPI)

def info(idx):
    try:
        d = sd.query_devices(idx)
        print(f"[{idx}] {d['name']} | host={d['hostapi']} in={d['max_input_channels']} out={d['max_output_channels']} sr={d['default_samplerate']}")
    except Exception as e:
        print(f"[{idx}] ERR {e}")

for i in CAND_MICS + CAND_OUTS:
    info(i)

# silence-ish ambient for reference
try:
    amb = sd.rec(int(DUR * SR), samplerate=SR, channels=1, dtype="float32", device=CAND_MICS[0])
    sd.wait()
    print("ambient mic1 rms=%.5f peak=%.5f" % (np.sqrt((amb**2).mean()), np.abs(amb).max()))
except Exception as e:
    print("ambient ERR", e)

t = np.arange(int(DUR * SR)) / SR
tone = (TONE_A * np.sin(2 * np.pi * TONE_F * t)).astype(np.float32)
stereo = np.stack([tone, tone], 1)

for mic in CAND_MICS:
    for out in CAND_OUTS:
        try:
            rec = sd.playrec(stereo, samplerate=SR, channels=1, dtype="float32",
                             device=(mic, out), blocking=True)
            r = rec[:, 0]
            rms = float(np.sqrt((r**2).mean())); pk = float(np.abs(r).max())
            # correlate with the tone to confirm it's our signal
            r0 = r[: len(tone)]
            corr = float(np.abs(np.corrcoef(r0, tone)[0, 1]))
            print(f"play out={out} rec mic={mic}: rms={rms:.5f} peak={pk:.5f} corr_with_tone={corr:.3f}", flush=True)
            sf.write(os.path.join(OUT, f"probe_mic{mic}_out{out}.wav"), r, SR)
        except Exception as e:
            print(f"play out={out} rec mic={mic}: ERR {e}", flush=True)
