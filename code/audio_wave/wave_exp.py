# -*- coding: utf-8 -*-
"""Waveform token experiment on mic-recorded speech (48 kHz, single channel).

Every 21.3 ms of waveform (1024 samples) is one token:
  - discrete:  residual VQ codebook ids (M codebooks x log2 K bits)
  - continuous: a d-dim latent (quantized to b bits/dim for a rate-distortion curve)
A small causal predictor then forecasts the NEXT token from the previous 8 tokens.
Compare: reconstruction at matched bits, next-token prediction, sample efficiency.
"""
import os
import json
import time
import math
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import soundfile as sf

OUT = os.path.dirname(os.path.abspath(__file__))
SR = 48000
L = 1024
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_frames(path, thr=0.008):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    assert sr == SR, sr
    n = len(x) // L
    fr = x[: n * L].reshape(n, L)
    rms = np.sqrt((fr ** 2).mean(1))
    keep = rms > thr
    fr = fr[keep]; rms = rms[keep]
    frn = fr / rms[:, None]          # per-frame unit rms
    return frn, rms, x


class Enc(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 8, 4, 2), nn.GELU(),
            nn.Conv1d(32, 64, 8, 4, 2), nn.GELU(),
            nn.Conv1d(64, 96, 4, 2, 1), nn.GELU(),
            nn.Conv1d(96, 96, 4, 2, 1), nn.GELU(),
        )
        self.fc = nn.Linear(96 * 16, d)

    def forward(self, x):                    # x (B,1,L)
        return self.fc(self.net(x).flatten(1))


class Dec(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, 96 * 16)
        self.net = nn.Sequential(
            nn.ConvTranspose1d(96, 96, 4, 2, 1), nn.GELU(),
            nn.ConvTranspose1d(96, 64, 4, 2, 1), nn.GELU(),
            nn.ConvTranspose1d(64, 32, 8, 4, 2), nn.GELU(),
            nn.ConvTranspose1d(32, 1, 8, 4, 2),
        )

    def forward(self, z):                    # z (B,d)
        return self.net(self.fc(z).reshape(-1, 96, 16))


class VQ(nn.Module):
    def __init__(self, d, K, M):
        super().__init__()
        self.K, self.M = K, M
        self.cb = nn.Parameter(torch.randn(M, K, d) * 0.1)

    def forward(self, z):                    # z (B,d) -> zq (st), idx (B,M), code_loss, commit
        res = z
        qs, idxs = [], []
        for m in range(self.M):
            c = self.cb[m]
            d2 = -2 * res @ c.T + (c * c).sum(1)[None, :]
            idx = d2.argmin(1)
            q = c[idx]
            res = res - q
            qs.append(q); idxs.append(idx)
        zq = sum(qs)
        code_loss = F.mse_loss(z.detach(), zq)
        commit = F.mse_loss(z, zq.detach())
        zq_st = z + (zq - z).detach()
        return zq_st, torch.stack(idxs, 1), code_loss, commit


def snr_db(y, yh):
    y = y.detach(); yh = yh.detach()
    return float(10 * torch.log10((y ** 2).sum().clamp_min(1e-12) / ((y - yh) ** 2).sum().clamp_min(1e-12)))


class TokModel(nn.Module):
    def __init__(self, d, K=128, M=0):
        super().__init__()
        self.d, self.K, self.M = d, K, M
        self.enc, self.dec = Enc(d), Dec(d)
        self.vq = VQ(d, K, M) if M > 0 else None

    def encode(self, x):
        z = self.enc(x)
        if self.vq is None:
            return z, None, 0.0, 0.0
        zq, idx, cl, cm = self.vq(z)
        return zq, idx, cl, cm

    def forward(self, x):
        zq, idx, cl, cm = self.encode(x)
        return self.dec(zq), idx, cl, cm


def train_tok(train_f, val_f, d=16, K=128, M=0, n_train=None, epochs=40, bs=64, lr=1e-3, seed=0, verbose=False):
    set_seed(seed)
    tf = train_f if n_train is None else train_f[:n_train]
    Xtr = torch.tensor(tf, dtype=torch.float32, device=DEV).unsqueeze(1)
    Xva = torch.tensor(val_f, dtype=torch.float32, device=DEV).unsqueeze(1)
    model = TokModel(d, K, M).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(Xtr)
    best = -1e9
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEV)
        used = torch.zeros(K, dtype=torch.long)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = Xtr[idx]
            yh, idxs, cl, cm = model(xb)
            rec = F.mse_loss(yh, xb)
            loss = rec + cl + 0.25 * cm
            opt.zero_grad(); loss.backward(); opt.step()
            if model.vq is not None:
                for j in range(M):
                    used += torch.bincount(idxs[:, j].detach().cpu(), minlength=K)
        if model.vq is not None and ep % 3 == 0 and int(used.min()) == 0:
            # dead-code restart: replace unused codes with random encoder residuals
            with torch.no_grad():
                zs = model.enc(Xtr[torch.randint(0, n, (min(n, 256),), device=DEV)])
                res = zs.clone()
                for m in range(M):
                    cb = model.vq.cb[m]
                    d2 = -2 * res @ cb.T + (cb * cb).sum(1)[None, :]
                    res = res - cb[d2.argmin(1)]
                    dead = (used == 0) & (torch.zeros(K, dtype=torch.bool) == False)
                    if dead.any():
                        take = res[torch.randint(0, len(res), (int(dead.sum()),), device=DEV)]
                        cb.data[dead] = take.detach()
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            model.eval()
            with torch.no_grad():
                yh, _, _, _ = model(Xva)
                print("ep", ep, "val snr %.2f" % snr_db(Xva, yh), flush=True)
    model.eval()
    with torch.no_grad():
        yh, idxs, _, _ = model(Xva)
        out = {"val_snr": snr_db(Xva, yh), "val_mse": float(F.mse_loss(yh, Xva)),
               "val_frames": len(Xva), "train_frames": len(Xtr),
               "d": d, "K": K, "M": M, "bits": M * math.log2(K) if M > 0 else None}
        if idxs is not None:
            out["code_usage"] = [int(x) for x in torch.bincount(idxs[:, 0].cpu(), minlength=K)]
    model.cpu()
    return model, out


def quantize_latent(model, va_np, b):
    """Uniform b-bit quantization per latent dim (range from val itself for the best case)."""
    with torch.no_grad():
        Xva = torch.tensor(va_np, dtype=torch.float32).unsqueeze(1)
        z = model.enc(Xva)
        if b <= 0:
            zq = z
        else:
            lo = z.min(0).values; hi = z.max(0).values
            step = (hi - lo) / (2 ** b - 1) + 1e-9
            q = torch.round((z - lo) / step).clamp(0, 2 ** b - 1)
            zq = q * step + lo
        yh = model.dec(zq)
        return snr_db(Xva, yh), float(F.mse_loss(zq, z))


class PredNet(nn.Module):
    """Causal next-token predictor over K=8 past tokens. Discrete: cross-entropy per
    codebook; continuous: MSE on the next latent. Same trunk for both."""
    def __init__(self, d, M=0, K=128, hist=8, hidden=256):
        super().__init__()
        self.d, self.M, self.K, self.hist = d, M, K, hist
        inp = hist * (M * K if M > 0 else d)
        self.trunk = nn.Sequential(nn.Linear(inp, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.head = nn.Linear(hidden, M * K if M > 0 else d)

    def forward(self, past):              # past (B,hist,inp_per)
        h = self.trunk(past.flatten(1))
        return self.head(h)


def train_pred(model, train_f, val_f, seeds=1, steps=600, bs=64, lr=1e-3, hist=8):
    """Build token stream over the frame sequence (time order!), predict next token."""
    out = {}
    model = model.to(DEV).eval()
    with torch.no_grad():
        Xtr = torch.tensor(train_f, dtype=torch.float32, device="cpu").unsqueeze(1)
        Xva = torch.tensor(val_f, dtype=torch.float32, device="cpu").unsqueeze(1)

        def tokenize(X):
            Xd = X.to(DEV)
            z = model.enc(Xd)
            if model.vq is not None:
                _, idx, _, _ = model.vq(z)
                idx = idx.cpu()                      # (T,M)
                oh = F.one_hot(idx, model.K).float().flatten(1)   # (T, M*K)
                rec = model.dec(model.vq(z)[0]).cpu()
                return oh, idx, z.cpu(), rec
            rec = model.dec(z).cpu()
            return z.cpu(), None, z.cpu(), rec
        tr_tok, tr_idx, tr_z, tr_rec = tokenize(Xtr)
        va_tok, va_idx, va_z, va_rec = tokenize(Xva)
        # (feat, target-id-or-z, true-latent, true-rec)
        def mk_windows(tok, tgt, z, rec):
            Xw, Yw, Zr, Rr = [], [], [], []
            for t in range(hist, len(tok)):
                Xw.append(tok[t - hist:t].flatten())
                Yw.append(t)
                Zr.append(z[t]); Rr.append(rec[t])
            return torch.stack(Xw), torch.tensor(Yw), torch.stack(Zr), torch.stack(Rr)
        Xw_tr, Ytr, Ztr, Rtr = mk_windows(tr_tok, tr_idx, tr_z, tr_rec)
        Xw_va, Yva, Zva, Rva = mk_windows(va_tok, va_idx, va_z, va_rec)
        # token labels for CE: M codebook ids of the target frame
        lab_tr = (tr_idx[Ytr] if model.vq is not None else None)
        lab_va = (va_idx[Yva] if model.vq is not None else None)
        pred = PredNet(model.d, model.M, model.K, hist=hist).to(DEV)
        opt = torch.optim.AdamW(pred.parameters(), lr=lr, weight_decay=1e-4)
        for st in range(steps):
            with torch.enable_grad():
                i = torch.randint(0, len(Xw_tr), (bs,))
                xb = Xw_tr[i].to(DEV)
                logit = pred(xb)
                if model.vq is not None:
                    yb = lab_tr[i].to(DEV)           # (bs,M)
                    loss = 0.0
                    for m in range(model.M):
                        loss = loss + F.cross_entropy(logit[:, m * model.K:(m + 1) * model.K], yb[:, m])
                    loss = loss / model.M
                else:
                    loss = F.mse_loss(logit, Ztr[i].to(DEV))
                opt.zero_grad(); loss.backward(); opt.step()
        pred.eval()
        with torch.no_grad():
            logit = pred(Xw_va.to(DEV))
            if model.vq is not None:
                # one-step: top-1 accuracy per codebook; waveform SNR after decoding predicted ids
                ids = []
                accs = []
                for m in range(model.M):
                    pr = logit[:, m * model.K:(m + 1) * model.K]
                    ids.append(pr.argmax(1).cpu())
                    accs.append(float((ids[-1] == lab_va[:, m]).float().mean()))
                ids = torch.stack(ids, 1)
                zq = model.vq.cb[torch.arange(model.M, device=DEV)[None, :], ids.to(DEV)]  # (N,M,d)
                zq = zq.sum(1)
                yh = model.dec(zq).cpu()
                snr1 = snr_db(Xva[Yva], yh)
                out.update({"top1": [round(a, 3) for a in accs], "one_step_snr": round(snr1, 2)})
            else:
                yh = model.dec(logit.cpu().to(DEV)).cpu()
                snr1 = snr_db(Xva[Yva], yh)
                out.update({"one_step_snr": round(snr1, 2),
                            "one_step_mse_z": round(float(F.mse_loss(logit.cpu(), Zva)), 4)})
            # autoregressive rollout of 6 frames (predicted token fed back as history)
            T = len(va_tok)
            sel = torch.randperm(len(Xw_va))[:min(512, len(Xw_va))]
            tsel = Yva[sel]
            ok = (tsel + 5) < T
            sel, tsel = sel[ok], tsel[ok]
            inp_per = (model.M * model.K) if model.vq is not None else model.d
            histtok = Xw_va[sel].clone().to(DEV).reshape(-1, hist, inp_per)   # (N, hist, inp)
            snr_h = [[] for _ in range(6)]
            for s in range(6):
                lg = pred(histtok)
                if model.vq is not None:
                    ids = torch.stack([lg[:, m * model.K:(m + 1) * model.K].argmax(1)
                                       for m in range(model.M)], 1)
                    zq = model.vq.cb[torch.arange(model.M)[None, :], ids].sum(1)
                    wave = model.dec(zq)
                    samp = F.one_hot(ids, model.K).float().flatten(1)
                else:
                    zq = lg.detach()
                    wave = model.dec(zq)
                    samp = zq
                histtok = torch.cat([histtok[:, 1:], samp[:, None]], 1)
                true_wave = Xva[tsel + s].to(DEV)
                snr_h[s].append(snr_db(true_wave, wave))
            out["rollout_snr"] = [round(float(np.mean(v)), 2) for v in snr_h]
            out["rollout_n"] = int(len(sel))
        out["steps"] = steps
        out["pred_params"] = int(sum(p.numel() for p in pred.parameters()))
    return out


def main():
    t0 = time.time()
    fr, rms, x = load_frames(os.path.join(OUT, "speech_train.wav"))
    n = len(fr)
    nval = max(50, int(0.12 * n))
    tr, va = fr[: n - nval], fr[n - nval:]
    print("frames", n, "train", len(tr), "val", len(va), "rms mean", float(rms.mean()), flush=True)
    res = {"n_frames": n, "n_train": len(tr), "n_val": len(va), "device": DEV,
           "frame_samples": L, "sr": SR, "frame_ms": 1000 * L / SR}
    runs = []
    # 1) tokenizers at full data: discrete M=1,2,4 (K=128) vs continuous d=16,32
    for (d, M) in [(16, 1), (16, 2), (16, 4), (32, 2), (8, 2)]:
        m, o = train_tok(tr, va, d=d, K=128, M=M, epochs=60, verbose=False)
        o["kind"] = "discrete"; runs.append(o)
        print("DISC", o, flush=True)
    for d in [8, 16, 32]:
        m, o = train_tok(tr, va, d=d, K=0, M=0, epochs=60)
        o["kind"] = "cont"; o["bits"] = None
        # rate-distortion for uniform b-bit quantization of the latent
        rd = {}
        for b in [1, 2, 4, 8]:
            s, mse_z = quantize_latent(m, va, b)
            rd[b] = {"snr": round(s, 2), "bits": b * d, "mse_z": round(mse_z, 4)}
        o["rd"] = rd
        runs.append(o)
        print("CONT", o, flush=True)
    res["runs"] = runs
    # 2) sample efficiency: d=16 cont vs d=16 M=2 discrete at n=100,300,1000,full
    eff = {"disc": {}, "cont": {}}
    for ntr in [100, 300, 1000, len(tr)]:
        _, od = train_tok(tr, va, d=16, K=128, M=2, n_train=ntr, epochs=80, seed=0)
        _, oc = train_tok(tr, va, d=16, K=0, M=0, n_train=ntr, epochs=80, seed=0)
        eff["disc"][str(ntr)] = round(od["val_snr"], 2)
        eff["cont"][str(ntr)] = round(oc["val_snr"], 2)
        print("EFF n=%d disc=%.2f cont=%.2f" % (ntr, od["val_snr"], oc["val_snr"]), flush=True)
    res["sample_efficiency"] = eff
    # 3) next-token prediction: same architecture, discrete (M=2, 128) vs continuous (d=16)
    md, od = train_tok(tr, va, d=16, K=128, M=2, epochs=60)
    mc, oc = train_tok(tr, va, d=16, K=0, M=0, epochs=60)
    res["pred"] = {"disc": train_pred(md, tr, va, steps=400), "cont": train_pred(mc, tr, va, steps=400)}
    res["pred"]["disc_tok"] = {k: od.get(k) for k in ("val_snr", "bits")}
    res["pred"]["cont_tok"] = {k: oc.get(k) for k in ("val_snr", "bits")}
    print("PRED", res["pred"], flush=True)
    res["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "metrics_wave.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "metrics_wave.log"), "w", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False, indent=1))
    print("DONE", res["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
