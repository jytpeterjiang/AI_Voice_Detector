# -*- coding: utf-8 -*-
"""Shared building blocks: LFCC front-end, MFM/LCNN, EER, augmentation.

Deliberately dependency-light: numpy + scipy + torch only.
"""
import io

import numpy as np
from scipy.fftpack import dct
from scipy.signal import resample_poly

SR = 16000
NFFT = 512
WIN = 320          # 20 ms
HOP = 160          # 10 ms
NFILT = 60
NCEP = 20          # -> 60 dims after delta + delta-delta
TFRAMES = 400      # 4 s at 100 fps
NFEAT = NCEP * 3
PREEMPH = 0.97


def build_filterbank(nfilt=NFILT, nfft=NFFT, sr=SR, fmin=0.0, fmax=None):
    """Triangular linear-frequency filters, shape (nfilt, nfft//2+1)."""
    fmax = fmax if fmax is not None else sr / 2
    freqs = np.arange(nfft // 2 + 1) * sr / nfft

    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    # linear scale, uniformly spaced in Hz
    pts = np.linspace(fmin, fmax, nfilt + 2)
    fb = np.zeros((nfilt, len(freqs)), dtype=np.float32)
    for i in range(nfilt):
        lo, ctr, hi = pts[i], pts[i + 1], pts[i + 2]
        left = (freqs - lo) / max(ctr - lo, 1e-6)
        right = (hi - freqs) / max(hi - ctr, 1e-6)
        fb[i] = np.maximum(0.0, np.minimum(left, right))
    return fb


_FB = build_filterbank()


def delta(feat, n=2):
    """Standard regression deltas along time axis, shape (T, D) -> (T, D)."""
    t = feat.shape[0]
    pad = np.pad(feat, ((n, n), (0, 0)), mode="edge")
    denom = 2.0 * sum(k * k for k in range(1, n + 1))
    out = np.zeros_like(feat)
    for k in range(1, n + 1):
        out += k * (pad[n + k: t + n + k] - pad[n - k: t + n - k])
    return out / denom


def log_power_spectrum(wav):
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = np.append(wav[0], wav[1:] - PREEMPH * wav[:-1])
    if len(wav) < WIN:
        wav = np.pad(wav, (0, WIN - len(wav)))
    n_frames = 1 + (len(wav) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = wav[idx] * np.hamming(WIN)[None, :].astype(np.float32)
    spec = np.fft.rfft(frames, n=NFFT, axis=1)
    return np.log(np.abs(spec) ** 2 + 1e-10).astype(np.float32)


def lfcc(wav, t_frames=TFRAMES, center=False):
    """(T, 60) LFCC features: 20 static + delta + delta-delta."""
    logspec = log_power_spectrum(wav)
    filt = logspec @ _FB.T                      # (T, nfilt)
    ceps = dct(filt, type=2, axis=1, norm="ortho")[:, :NCEP]
    feat = np.concatenate([ceps, delta(ceps), delta(delta(ceps))], axis=1)
    feat = feat.astype(np.float32)
    return fix_length(feat, t_frames, center=center)


def fix_length(feat, t_frames=TFRAMES, center=False):
    t = feat.shape[0]
    if t >= t_frames:
        start = (t - t_frames) // 2 if center else np.random.randint(0, t - t_frames + 1)
        return feat[start:start + t_frames]
    pad = t_frames - t
    if center:
        left = pad // 2
        return np.pad(feat, ((left, pad - left), (0, 0)), mode="edge")
    return np.pad(feat, ((0, pad), (0, 0)), mode="edge")


def cmvn(feat):
    mu = feat.mean(axis=0, keepdims=True)
    sd = feat.std(axis=0, keepdims=True) + 1e-8
    return (feat - mu) / sd


def decode_audio(raw):
    import soundfile as sf
    data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SR:
        g = np.gcd(int(sr), SR)
        data = resample_poly(data, SR // g, sr // g).astype(np.float32)
    return data


def augment(wav, rng):
    """Cheap channel simulation: gain, noise, sample-rate round trip, quantise.

    Real MP3 encoding is applied offline when building the S3 attack set, so
    the model never sees the exact same operator at train time.
    """
    wav = wav.copy()
    if rng.random() < 0.5:                       # random gain / clipping
        wav *= rng.uniform(0.3, 1.5)
        np.clip(wav, -1.0, 1.0, out=wav)
    if rng.random() < 0.5:                       # additive noise
        snr_db = rng.uniform(5.0, 20.0)
        p_sig = np.mean(wav ** 2) + 1e-12
        amp = np.sqrt(p_sig / (10 ** (snr_db / 10)))
        wav += amp * rng.standard_normal(len(wav)).astype(np.float32)
    if rng.random() < 0.4:                       # sample-rate round trip
        target = int(rng.choice([8000, 11025, 22050]))
        g = np.gcd(target, SR)
        down = resample_poly(wav, target // g, SR // g)
        wav = resample_poly(down, SR // g, target // g).astype(np.float32)
    if rng.random() < 0.3:                       # 8-bit quantisation
        wav = np.round(wav * 127.0) / 127.0
    return wav.astype(np.float32)


def compute_eer(bona_scores, spoof_scores):
    """Equal error rate from two score arrays (higher score = more bonafide)."""
    bona = np.asarray(bona_scores, dtype=np.float64)
    spoof = np.asarray(spoof_scores, dtype=np.float64)
    n_b, n_s = len(bona), len(spoof)
    if n_b == 0 or n_s == 0:
        raise ValueError("need both classes")
    scores = np.concatenate([bona, spoof])
    is_bona = np.concatenate([np.ones(n_b), np.zeros(n_s)]).astype(bool)
    order = np.argsort(-scores, kind="mergesort")
    lab = is_bona[order]
    tp = np.cumsum(lab)                       # bonafide accepted
    fp = np.cumsum(~lab)                      # spoof accepted
    frr = 1.0 - tp / n_b
    far = fp / n_s
    idx = int(np.argmin(np.abs(far - frr)))
    return float((far[idx] + frr[idx]) / 2.0), float(scores[order][idx])


def tpr_at_fpr(bona_scores, spoof_scores, fpr_target=0.01):
    """TPR (bonafide recall) at a fixed false-positive rate."""
    bona = np.sort(np.asarray(bona_scores, dtype=np.float64))
    spoof = np.sort(np.asarray(spoof_scores, dtype=np.float64))
    n_s = len(spoof)
    k = max(1, int(round(fpr_target * n_s)))
    thr = spoof[-k] if k <= n_s else spoof[0]
    return float((bona >= thr).mean()), float(thr)


# --------------------------------------------------------------------------- model
import torch
import torch.nn as nn


class MFM(nn.Module):
    """Max-Feature-Map: split channels in halves, element-wise max -> halves."""

    def forward(self, x):
        c = x.shape[1] // 2
        return torch.maximum(x[:, :c], x[:, c:])


def _block(cin, cout2, k):
    return nn.Sequential(
        nn.Conv2d(cin, cout2, k, padding=k // 2, bias=False),
        nn.BatchNorm2d(cout2),
        MFM(),
        nn.MaxPool2d(2, ceil_mode=True),
    )


class LCNN(nn.Module):
    def __init__(self, n_class=2, p_drop=0.3):
        super().__init__()
        self.features = nn.Sequential(
            _block(1, 64, 5),      # -> 32 x 200 x 30
            _block(32, 128, 5),    # -> 64 x 100 x 15
            _block(64, 256, 5),    # -> 128 x 50 x 7
            _block(128, 256, 5),   # -> 128 x 25 x 3
            _block(128, 256, 3),   # -> 128 x 12 x 1
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(p_drop)
        self.fc = nn.Linear(128, n_class)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.drop(x))


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
