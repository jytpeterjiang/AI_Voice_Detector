# -*- coding: utf-8 -*-
"""Score arbitrary audio files with the trained LFCC+LCNN detector.

Robust to out-of-domain material: reports every 4 s window separately, so a
single lucky window cannot drive the verdict.

    python infer.py --ckpt .../ckpt.pt a.mp3 b.m4a
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asvlib as L  # noqa: E402

WIN = 4.0          # seconds per window
HOP_S = 2.0
SR = L.SR


def decode(path):
    """Return float32 mono 16 kHz waveform; soundfile first, PyAV as fallback."""
    try:
        import soundfile as sf
        x, sr = sf.read(path, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        return np.asarray(x, dtype=np.float32), int(sr), "soundfile"
    except Exception:
        pass
    import av
    with av.open(path) as c:
        stream = c.streams.audio[0]
        chunks, sr = [], None
        for frame in c.decode(stream):
            arr = frame.to_ndarray()
            if arr.ndim > 1:
                arr = arr.mean(axis=0)
            chunks.append(arr.astype(np.float32))
            sr = frame.sample_rate
        x = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
    return x, int(sr), "pyav"


def to_16k(x, sr):
    if sr == SR:
        return x
    from scipy.signal import resample_poly
    g = np.gcd(int(sr), SR)
    return resample_poly(x, SR // g, int(sr) // g).astype(np.float32)


@torch.no_grad()
def score_windows(model, wav, device):
    n = int(WIN * SR)
    hop = int(HOP_S * SR)
    starts = list(range(0, max(1, len(wav) - n + 1), hop)) or [0]
    out = []
    for s in starts:
        seg = wav[s:s + n]
        if len(seg) < n:
            seg = np.pad(seg, (0, n - len(seg)), mode="constant")
        # skip silent windows
        if np.sqrt((seg ** 2).mean()) < 1e-3:
            continue
        feat = L.cmvn(L.lfcc(seg, center=True))
        x = torch.from_numpy(feat[None, None].astype(np.float32)).to(device)
        lg = model(x)
        out.append(float(lg[0, 0] - lg[0, 1]))
    if not out:
        feat = L.cmvn(L.lfcc(wav, center=True))
        x = torch.from_numpy(feat[None, None].astype(np.float32)).to(device)
        lg = model(x)
        out = [float(lg[0, 0] - lg[0, 1])]
    return np.asarray(out), starts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--thr", type=float, default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = L.LCNN().to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    thr = args.thr
    if thr is None:
        p = os.path.join(os.path.dirname(args.ckpt), "dev_metrics.json")
        thr = json.load(open(p))["threshold"] if os.path.exists(p) else 0.0
    print("ckpt epoch %s | dev EER %.4f | threshold %.4f | device %s"
          % (ck.get("epoch"), ck.get("eer", float("nan")), thr, device), flush=True)
    print("score = logit(bonafide) - logit(spoof);  > thr  =>  judged REAL\n", flush=True)

    rows = []
    for f in args.files:
        wav, sr, how = decode(f)
        wav16 = to_16k(wav, sr)
        ws, starts = score_windows(model, wav16, device)
        mean = float(ws.mean())
        frac_real = float((ws > thr).mean())
        p_bona = 1.0 / (1.0 + np.exp(-mean))      # softmax over the two logits
        p_fake = 1.0 - p_bona
        rows.append({"file": os.path.basename(f), "decoder": how, "sr_in": sr,
                     "dur": len(wav16) / SR, "n_win": len(ws),
                     "win_scores": [round(v, 3) for v in ws],
                     "mean": round(mean, 3), "std": round(float(ws.std()), 3),
                     "p_bonafide": round(float(p_bona), 4), "p_spoof": round(float(p_fake), 4),
                     "frac_win_real": round(frac_real, 3)})
        print("%-28s %-9s %5.1f kHz  %5.2f s  %d win" % (os.path.basename(f), how, sr / 1000, len(wav16) / SR, len(ws)))
        print("    window scores: %s" % ", ".join("%.2f" % v for v in ws))
        print("    score %+.3f   p(bonafide) %.3f   p(spoof) %.3f"
              % (mean, p_bona, p_fake))
        print("    verdict @thr %.3f: %s   (windows above thr: %.0f%%)"
              % (thr, "REAL" if mean > thr else "FAKE", frac_real * 100))
        print("", flush=True)

    if len(rows) == 2:
        a, b = rows
        d = a["mean"] - b["mean"]
        print("=== relative comparison ===")
        print("  %s  %+.3f" % (a["file"], a["mean"]))
        print("  %s  %+.3f" % (b["file"], b["mean"]))
        print("  Δ = %+.3f  -> the higher score is the more likely REAL: %s"
              % (d, a["file"] if d > 0 else b["file"]))
        print("  |Δ| = %.3f  %s" % (abs(d), "clear" if abs(d) > 1.0 else "small / inconclusive"))

    out = os.path.expanduser("~/exp/audio_df/04_figs/metrics/query.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
