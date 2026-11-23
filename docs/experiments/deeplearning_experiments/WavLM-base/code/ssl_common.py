# -*- coding: utf-8 -*-
"""Shared plumbing for the SSL front-end (WavLM / wav2vec 2.0).

Frozen encoder -> frame features -> masked pooling -> (MLP head lives elsewhere).

Three switches that matter for the experiments:
  layer  : which hidden state to pool (0 = conv embedding, 12 = last layer)
  pool   : "mean" or "meanstd" (masked mean, optionally + masked std)
  extra  : append cheap condition-proxy acoustics (bandwidth, tilt, ...) that are
           computable at test time, so score calibration may condition on them

Deliberately self-contained: numpy + soundfile + torch + transformers only.
"""
import io
import os

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
CONV_STRIDE = 320
MAX_SEC = 6.0
LABEL_BONAFIDE = 0

# ---- channel simulation targets: the 2021-LA codec conditions -------------
# C1 none(16k) C2 alaw(8k) C3 pstn(8k) C4 g722(16k) C5 ulaw(8k) C6 gsm(8k) C7 opus(16k)
NARROWBAND_HZ = 8000


def decode_audio(raw):
    data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = np.ascontiguousarray(data, dtype=np.float32)
    if sr != SR:
        g = np.gcd(int(sr), SR)
        data = resample_poly(data, SR // g, sr // g).astype(np.float32)
    return data


def truncate(wav, max_sec=MAX_SEC):
    n = int(round(max_sec * SR))
    return wav[:n] if len(wav) > n else wav


def normalize(wav):
    m = wav.mean()
    s = np.sqrt(wav.var() + 1e-7)
    return ((wav - m) / s).astype(np.float32)


# ---------------------------------------------------------------- augmentation
def _resample(x, sr_from, sr_to):
    g = np.gcd(int(sr_from), int(sr_to))
    return resample_poly(x, int(sr_to) // g, int(sr_from) // g).astype(np.float32)


def _mulaw(x, mu=255.0):
    x = np.clip(x, -1.0, 1.0)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    return (np.sign(y) * ((1.0 + mu) ** np.abs(y) - 1.0) / mu).astype(np.float32)


def _alaw(x, A=87.6):
    x = np.clip(x, -1.0, 1.0)
    a = np.abs(x)
    y = np.where(a < 1.0 / A, A * a / (1.0 + np.log(A)),
                 (1.0 + np.log(A * a)) / (1.0 + np.log(A)))
    y = np.sign(x) * y
    a = np.abs(y)
    back = np.where(a < 1.0 / (1.0 + np.log(A)), a * (1.0 + np.log(A)) / A,
                    np.exp(a * (1.0 + np.log(A)) - 1.0) / A)
    return (np.sign(y) * back).astype(np.float32)


def augment_channel(wav, rng):
    """Simulate the 2021-LA channel conditions, so the model stops trusting
    fullband-only cues.  Each operator is applied at random."""
    x = wav.astype(np.float32).copy()
    peak = np.max(np.abs(x)) + 1e-9
    x = x / peak * 0.7

    if rng.random() < 0.55:                       # narrowband round trip (C2/C3/C5/C6)
        x = _resample(_resample(x, SR, NARROWBAND_HZ), NARROWBAND_HZ, SR)
    r = rng.random()
    if r < 0.35:                                  # mu-law (C5)
        x = _mulaw(x)
    elif r < 0.70:                                # A-law (C2)
        x = _alaw(x)
    if rng.random() < 0.35:                       # 8-bit quantisation
        x = np.round(x * 127.0) / 127.0
    if rng.random() < 0.5:                        # gain / clipping
        x = np.clip(x * rng.uniform(0.4, 1.6), -1.0, 1.0)
    if rng.random() < 0.4:                        # additive noise
        snr_db = rng.uniform(5.0, 25.0)
        p = np.mean(x ** 2) + 1e-12
        x = x + np.sqrt(p / (10 ** (snr_db / 10.0))) * rng.standard_normal(len(x)).astype(np.float32)
    return x.astype(np.float32)


# ------------------------------------------------- condition-proxy acoustics
def acoustic_extras(wav, sr=SR):
    """7 numbers describing the channel, computed from the waveform alone.

    These are legal at test time (no codec metadata needed) and let the head
    learn to calibrate instead of using one global threshold.
    """
    x = np.asarray(wav, dtype=np.float64)
    nfft, hop = 512, 256
    if len(x) < nfft:
        x = np.pad(x, (0, nfft - len(x)))
    nf = 1 + (len(x) - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(nf)[:, None]
    frames = x[idx] * np.hanning(nfft)[None, :]
    spec = np.abs(np.fft.rfft(frames, n=nfft, axis=1)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    tot = spec.sum(axis=0)
    cum = np.cumsum(tot) / tot.sum()
    r95 = freqs[min(np.searchsorted(cum, 0.95), len(freqs) - 1)]
    r99 = freqs[min(np.searchsorted(cum, 0.99), len(freqs) - 1)]
    hi = tot[freqs >= 4000].sum() / tot.sum()
    tilt = np.polyfit(freqs, np.log(tot), 1)[0]
    rms = float(np.sqrt(np.mean(x ** 2)) + 1e-12)
    crest = float(np.max(np.abs(x)) / rms)
    zcr = float(np.mean(np.abs(np.diff(np.sign(x))) > 0))
    return np.array([r99 / 8000.0, r95 / 8000.0, hi, tilt * 1000.0,
                     rms, min(crest, 50.0) / 10.0, zcr], dtype=np.float32)


EXTRA_DIM = 7


# -------------------------------------------------------------------- encoder
def load_encoder(path, device):
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(path, trust_remote_code=False)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def frame_lengths(model, sample_lengths, device):
    import torch

    t = torch.as_tensor(sample_lengths, dtype=torch.long, device=device)
    if hasattr(model, "_get_feat_extract_output_lengths"):
        return model._get_feat_extract_output_lengths(t).cpu().numpy()
    return np.maximum(1, (np.asarray(sample_lengths) - 400) // CONV_STRIDE + 1)


def encode_batch(model, wavs, device, pool="mean", layer=-1):
    """wavs: list of 1-D float32 raw waveforms -> (B, D [+ EXTRA_DIM])."""
    import torch

    lens = np.array([len(w) for w in wavs], dtype=np.int64)
    padded = np.zeros((len(wavs), int(lens.max())), dtype=np.float32)
    for i, w in enumerate(wavs):
        padded[i, :len(w)] = normalize(w)
    x = torch.from_numpy(padded).to(device)
    with torch.inference_mode():
        out = model(x, output_hidden_states=True)
    h = out.last_hidden_state if layer < 0 else out.hidden_states[layer]
    flen = frame_lengths(model, lens, device)
    tmax = h.shape[1]
    mask = (torch.arange(tmax, device=h.device)[None, :]
            < torch.as_tensor(flen, device=h.device)[:, None]).unsqueeze(-1)
    h = h.float()
    mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
    if pool == "meanstd":
        var = (((h - mean[:, None, :]) ** 2) * mask).sum(1) / mask.sum(1).clamp(min=1)
        feat = torch.cat([mean, torch.sqrt(var + 1e-6)], dim=1)
    else:
        feat = mean
    return feat.cpu().numpy().astype(np.float32)


def forward_all(model, wavs, device, batch=32, pool="mean", layer=-1,
                extra=False, log_every=0, tag=""):
    """Encode waveforms (length-sorted so padding stays small) + optional extras."""
    order = np.argsort([len(w) for w in wavs], kind="mergesort")
    chunks = []
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        f = encode_batch(model, [wavs[i] for i in idx], device, pool=pool, layer=layer)
        chunks.append((idx, f))
        if log_every and (s // batch) % log_every == 0:
            print("  [%s] %d/%d" % (tag, min(s + batch, len(order)), len(order)), flush=True)
    dim = chunks[0][1].shape[1]
    feats = np.zeros((len(wavs), dim), dtype=np.float32)
    for idx, f in chunks:
        feats[idx] = f
    if extra:
        ex = np.stack([acoustic_extras(w) for w in wavs]).astype(np.float32)
        feats = np.concatenate([feats, ex], axis=1)
    return feats


# ----------------------------------------------------------------- helpers
def audio_bytes(col):
    if hasattr(col, "combine_chunks"):
        col = col.combine_chunks()
    return col.field("bytes").to_pylist()


def norm_name(n):
    for ext in (".flac", ".wav"):
        if n.endswith(ext):
            return n[:-len(ext)]
    return n


def keys_root():
    return os.path.expanduser("~/datasets/asvspoof2021/keys/keys")


def trial_table(track="LA"):
    path = os.path.join(keys_root(), track, "CM", "trial_metadata.txt")
    out = {}
    with open(path) as f:
        for line in f:
            s = line.split()
            if len(s) >= 8:
                out[s[1]] = (0 if s[5] == "bonafide" else 1, s[7])
    return out
