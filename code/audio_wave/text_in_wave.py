# -*- coding: utf-8 -*-
"""Text inside a waveform, then tokenize the waveform.

Scheme (per 1024-sample frame @48k): 64 QPSK subcarriers at DFT bins 32..95 ->
128 bits/frame (16 bytes) -> 6 kbit/s.  The same waveform tokenizer as wave_exp
(discrete residual-VQ codes vs continuous d-dim latent) is trained on random
QPSK frames, then tested on frames that carry REAL TEXT (UTF-8 bits):
encode waveform -> token -> decode waveform -> FFT demod -> bits -> text.
Metrics: waveform SNR, bit error rate (BER), exact text recovery.
"""
import os
import json
import time
import math
import numpy as np
import torch
import soundfile as sf
import wave_exp as W

OUT = W.OUT
N = 1024
SR = 48000
NB = 64
BINS = np.arange(32, 32 + NB)
BPF = 2 * NB                       # 128 bits per frame
cosM = np.cos(2 * np.pi * BINS[:, None] * np.arange(N)[None, :] / N)
sinM = np.sin(2 * np.pi * BINS[:, None] * np.arange(N)[None, :] / N)

TEXT = (
    "语言是人和系统之间的接口。文字只是信号的一种编码，波形同样可以携带信息。"
    "把文字变成波形里的符号，解码后再还原成文字，这就是把文本信号塞进波形里。"
    "一条二十一点三毫秒的波形帧，可以承载一百二十八比特，相当于十六个字节，"
    "约五个汉字的 UTF-8 编码。离散码本每个帧只能给七个或十四个比特，连续隐变量却可以给得更多。"
    "The quick brown fox jumps over the lazy dog. Hello world, this is a waveform tokenizer test. "
    "Pack text bits into QPSK subcarriers, let the waveform encoder compress a frame into a token, "
    "let the decoder rebuild the waveform, and let the FFT demodulate the bits back into text. "
    "信息论说信道容量不等于语义容量，但这里我们只问一件事：波形 token 能不能把文字原样带回来。"
    "如果连续隐变量能做到低误码率，那么 token 的信息密度就被波形放大了一个数量级。"
    "0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz !?.,:;'\"()[]{}"
)


def bits_to_frames(bits):
    bits = np.asarray(bits, np.uint8).ravel()
    n = (len(bits) + BPF - 1) // BPF
    pad = np.zeros(n * BPF, np.uint8)
    pad[:len(bits)] = bits
    b = pad.reshape(n, NB, 2).astype(np.float64)
    a = (2 * b[:, :, 0] - 1) / np.sqrt(2.0)
    bb = (2 * b[:, :, 1] - 1) / np.sqrt(2.0)
    x = a @ cosM - bb @ sinM
    x = x / np.sqrt((x ** 2).mean(1, keepdims=True))
    return x.astype(np.float32)


def frames_to_bits(x):
    X = np.fft.rfft(np.asarray(x, np.float64), axis=-1)
    c = X[:, BINS]
    b0 = (c.real > 0).astype(np.uint8)
    b1 = (c.imag > 0).astype(np.uint8)
    return np.stack([b0, b1], -1).reshape(len(x), -1)


def text_to_bits(text):
    b = np.unpackbits(np.frombuffer(text.encode("utf-8"), np.uint8))
    return b


def bits_to_text(bits):
    nbytes = len(bits) // 8
    bb = np.packbits(np.asarray(bits[: nbytes * 8], np.uint8))
    return bb.tobytes().decode("utf-8", "replace")


def decode_wave(model, X, b=None, tr_z=None):
    """X (F,N) float32 -> decoded waveform (F,N); if b is given, quantize latent
    uniformly b bits/dim with range taken from training latents tr_z."""
    model = model.to(W.DEV)
    with torch.no_grad():
        xt = torch.tensor(X, dtype=torch.float32, device=W.DEV).unsqueeze(1)
        z = model.enc(xt)
        if model.vq is not None:
            zq = model.vq(z)[0]
        elif b is not None:
            lo = tr_z.min(0).values.to(z.device); hi = tr_z.max(0).values.to(z.device)
            step = (hi - lo) / (2 ** b - 1) + 1e-9
            q = torch.round((z - lo) / step).clamp(0, 2 ** b - 1)
            zq = q * step + lo
        else:
            zq = z
        y = model.dec(zq).squeeze(1).cpu().numpy()
    return y


def main():
    t0 = time.time()
    text_bits = text_to_bits(TEXT)
    n_txt_frames = (len(text_bits) + BPF - 1) // BPF
    X_txt = bits_to_frames(text_bits)
    # sanity: identity roundtrip
    id_bits = frames_to_bits(X_txt).ravel()[: len(text_bits)]
    id_text = bits_to_text(id_bits)
    print("text bytes", len(TEXT.encode("utf-8")), "bits", len(text_bits),
          "frames", n_txt_frames, "identity ok:", id_text == TEXT, flush=True)

    res = {"scheme": {"frame_samples": N, "sr": SR, "frame_ms": 1000 * N / SR,
                      "subcarriers": NB, "bits_per_frame": BPF,
                      "bytes_per_frame": BPF // 8,
                      "bitrate_bps": SR * BPF / N},
           "text_bytes": len(TEXT.encode("utf-8")), "text_bits": int(len(text_bits)),
           "text_frames": int(n_txt_frames), "identity_ok": id_text == TEXT}

    rng = np.random.default_rng(0)
    n_tr, n_va = 2000, 256
    bits_tr = rng.integers(0, 2, (n_tr, BPF), dtype=np.uint8)
    bits_va = rng.integers(0, 2, (n_va, BPF), dtype=np.uint8)
    Xtr = bits_to_frames(bits_tr)
    Xva = bits_to_frames(bits_va)

    configs = [("disc", 16, 1), ("disc", 16, 2), ("disc", 16, 4), ("disc", 16, 8),
               ("cont", 8, 0), ("cont", 16, 0), ("cont", 32, 0), ("cont", 64, 0)]
    runs = []
    for kind, d, M in configs:
        m, o = W.train_tok(Xtr, Xva, d=d, K=128 if M else 0, M=M, epochs=80, bs=64, seed=0)
        # waveform SNR on the text frames
        y = decode_wave(m, X_txt)
        xt_t = torch.tensor(X_txt, dtype=torch.float32).unsqueeze(1)
        wsnr = W.snr_db(xt_t, torch.tensor(y, dtype=torch.float32).unsqueeze(1))
        yb = frames_to_bits(y).ravel()[: len(text_bits)]
        ber = float((yb != text_bits).mean())
        yt = bits_to_text(yb)
        ent = {"kind": kind, "d": d, "M": M, "bits": (int(M * math.log2(128)) if M else None),
               "val_snr": round(o["val_snr"], 2), "text_wave_snr": round(wsnr, 2),
               "ber": round(ber, 5), "exact": bool(yt == TEXT),
               "text_exact_hamming": int((yb != text_bits).sum()),
               "decoded_text": yt[:120]}
        if kind == "cont":
            # latent range from training latents for b-bit quantization
            with torch.no_grad():
                m2 = m.to(W.DEV)
                tr_z = m2.enc(torch.tensor(Xtr, dtype=torch.float32, device=W.DEV).unsqueeze(1)).cpu()
                m.cpu()
            ent["quant"] = {}
            for b in [2, 4, 8]:
                yq = decode_wave(m, X_txt, b=b, tr_z=tr_z)
                yb2 = frames_to_bits(yq).ravel()[: len(text_bits)]
                ber2 = float((yb2 != text_bits).mean())
                ent["quant"][str(b)] = {"bits": b * d, "ber": round(ber2, 5),
                                        "exact": bool(bits_to_text(yb2) == TEXT)}
        runs.append(ent)
        print(kind, "d=%d M=%d" % (d, M), "bits=%s" % ent["bits"],
              "val_snr=%.2f" % o["val_snr"], "text_snr=%.2f" % wsnr,
              "BER=%.4f" % ber, "exact=%s" % ent["exact"], flush=True)
    res["runs"] = runs
    res["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "metrics_text_wave.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("DONE %.1fs" % res["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
