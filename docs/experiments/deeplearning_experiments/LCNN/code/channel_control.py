# -*- coding: utf-8 -*-
"""Channel control: does heavy transcoding alone push REAL clips below threshold?

If yes, a low score on a WeChat clip says more about the channel than the voice.
"""
import glob
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asvlib as L  # noqa: E402
import infer as I  # noqa: E402

CKPT = os.path.expanduser("~/exp/audio_df/03_runs/lcnn_v1/ckpt.pt")
ADIR = os.path.expanduser("~/exp/audio_df/02_data/attacks")


def transcode(x, sr_in, sr_mid=24000, mp3=True):
    g = np.gcd(sr_mid, sr_in)
    y = resample_poly(x, sr_mid // g, sr_in // g).astype(np.float32)
    if not mp3:
        return y, sr_mid
    tmp = "/tmp/_cc.mp3"
    sf.write(tmp, y, sr_mid, format="MP3", subtype="MPEG_LAYER_III")
    z, sr2 = sf.read(tmp, dtype="float32", always_2d=False)
    return z, sr2


@torch.no_grad()
def score(model, x, sr, device):
    x = I.to_16k(x, sr)
    ws, _ = I.score_windows(model, x, device)
    return float(ws.mean())


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(CKPT, map_location=device, weights_only=False)
    model = L.LCNN().to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    reals = sorted(glob.glob(os.path.join(ADIR, "REAL_*.wav")))[:40]
    clean, tc = [], []
    for p in reals:
        w, sr = sf.read(p, dtype="float32", always_2d=False)
        if w.ndim > 1:
            w = w.mean(axis=1)
        clean.append(score(model, w, sr, device))
        z, sr2 = transcode(w, sr)
        tc.append(score(model, z, sr2, device))

    clean = np.asarray(clean)
    tc = np.asarray(tc)
    print("REAL  clean   16 kHz        mean %+7.3f  std %5.3f  p5 %+6.3f  p95 %+6.3f"
          % (clean.mean(), clean.std(), np.percentile(clean, 5), np.percentile(clean, 95)))
    print("REAL  after MP3 @24 kHz      mean %+7.3f  std %5.3f  p5 %+6.3f  p95 %+6.3f"
          % (tc.mean(), tc.std(), np.percentile(tc, 5), np.percentile(tc, 95)))
    print("shift: %+.3f  (threshold is +2.096)" % (tc.mean() - clean.mean()))

    for name, p in (("q1.mp3", os.path.join(os.path.expanduser("~/exp/audio_df/02_data/query"), "q1.mp3")),
                    ("q2.m4a", os.path.join(os.path.expanduser("~/exp/audio_df/02_data/query"), "q2.m4a"))):
        w, sr, _ = I.decode(p)
        s = score(model, w, sr, device)
        print("  %-7s score %+7.3f   percentile in transcoded-REAL: %5.1f%%   in clean-REAL: %5.1f%%"
              % (name, s, float((tc < s).mean() * 100), float((clean < s).mean() * 100)))

    json.dump({"clean_real": {"mean": float(clean.mean()), "std": float(clean.std())},
               "transcoded_real": {"mean": float(tc.mean()), "std": float(tc.std()),
                                   "scores": [round(float(v), 3) for v in tc]}},
              open(os.path.expanduser("~/exp/audio_df/04_figs/metrics/channel_control.json"), "w"),
              indent=1)
    print("wrote channel_control.json")


if __name__ == "__main__":
    main()
