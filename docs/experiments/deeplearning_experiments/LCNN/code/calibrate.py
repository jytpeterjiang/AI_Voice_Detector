# -*- coding: utf-8 -*-
"""Calibrate detector scores against known REAL / FAKE sets, then locate queries.

Answers the question "is +1.35 high or low?" by mapping raw scores onto the
empirical distributions of (a) held-out bona fide eval utts, (b) XTTS attacks.
"""
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asvlib as L  # noqa: E402
import infer as I  # noqa: E402
import train as T  # noqa: E402

CKPT = os.path.expanduser("~/exp/audio_df/03_runs/lcnn_v1/ckpt.pt")
MAN = os.path.expanduser("~/exp/audio_df/02_data/attacks/manifest.json")
QUERY = [os.path.expanduser("~/exp/audio_df/02_data/query/q1.mp3"),
         os.path.expanduser("~/exp/audio_df/02_data/query/q2.m4a")]


def clip_stats(path):
    wav, sr, how = I.decode(path)
    x = I.to_16k(wav, sr)
    n = len(x)
    spec = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(n, 1 / L.SR)
    tot = spec.sum()
    centroid = float((freqs * spec).sum() / tot)
    cum = np.cumsum(spec) / tot
    rolloff = float(freqs[np.searchsorted(cum, 0.85)])
    hf6 = float(spec[freqs > 6000].sum() / tot * 100)
    hf8 = float(spec[freqs > 8000].sum() / tot * 100)
    # crude silence / speech activity
    frame = 400
    e = np.array([np.sqrt((x[i:i + frame] ** 2).mean()) for i in range(0, max(1, n - frame), frame)])
    sil = float((e < 0.01 * e.max()).mean())
    return dict(file=os.path.basename(path), sr_khz=sr / 1000, dur=round(n / L.SR, 2),
                rms=round(float(np.sqrt((x ** 2).mean())), 4),
                centroid_hz=round(centroid), rolloff85_hz=round(rolloff),
                hf_gt6k_pct=round(hf6, 2), hf_gt8k_pct=round(hf8, 2),
                silent_frac=round(sil, 3), decoder=how)


@torch.no_grad()
def score_file(model, path, device):
    wav, sr, _ = I.decode(path)
    x = I.to_16k(wav, sr)
    ws, _ = I.score_windows(model, x, device)
    return float(ws.mean())


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(CKPT, map_location=device, weights_only=False)
    model = L.LCNN().to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    man = json.load(open(MAN))
    groups = {"REAL(eval)": [m["path"] for m in man if m["label"] == 0]}
    for v in ("A", "B", "C", "D"):
        groups["FAKE-%s" % v] = [m["path"] for m in man if m["variant"] == v]

    dist = {}
    for g, paths in groups.items():
        s = np.array([score_file(model, p, device) for p in paths])
        dist[g] = s
        print("%-11s n=%3d  mean %+7.3f  std %5.3f  p5 %+7.3f  p50 %+7.3f  p95 %+7.3f"
              % (g, len(s), s.mean(), s.std(), np.percentile(s, 5),
                 np.percentile(s, 50), np.percentile(s, 95)), flush=True)

    print("\n=== query clips ===")
    out = []
    for p in QUERY:
        st = clip_stats(p)
        sc = score_file(model, p, device)
        st["score"] = round(sc, 3)
        # percentile inside each reference group
        for g, s in dist.items():
            st["pct_in_" + g] = round(float((s < sc).mean() * 100), 1)
        out.append(st)
        print(json.dumps(st, ensure_ascii=False))

    dst = os.path.expanduser("~/exp/audio_df/04_figs/metrics/calibration.json")
    json.dump({"groups": {g: {"mean": float(s.mean()), "std": float(s.std()),
                              "p5": float(np.percentile(s, 5)),
                              "p50": float(np.percentile(s, 50)),
                              "p95": float(np.percentile(s, 95))} for g, s in dist.items()},
               "query": out}, open(dst, "w"), indent=1)
    print("\nwrote", dst)


if __name__ == "__main__":
    main()
