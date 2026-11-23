# -*- coding: utf-8 -*-
"""Band-energy breakdown: is the clip really band-limited, or is a low rumble dominating?"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asvlib as L  # noqa: E402
import infer as I  # noqa: E402

BANDS = [(0, 100), (100, 300), (300, 1000), (1000, 3000),
         (3000, 6000), (6000, 8000), (8000, 16000)]
NAMES = ["%d-%d" % b for b in BANDS]


def bands(path):
    wav, sr, _ = I.decode(path)
    x = I.to_16k(wav, sr)
    n = len(x)
    spec = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2 + 1e-12
    f = np.fft.rfftfreq(n, 1 / L.SR)
    tot = spec.sum()
    vals = []
    for lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        vals.append(float(spec[m].sum() / tot * 100))
    m = f < 200
    peak = float(f[m][np.argmax(spec[m])])
    return vals, peak, float(np.sqrt((x ** 2).mean()))


print("%-10s %s %9s %7s" % ("clip", " ".join("%7s" % n for n in NAMES), "peak<200", "rms"))
paths = [
    ("REF-REAL", os.path.expanduser("~/exp/audio_df/02_data/attacks/REAL_000.wav")),
    ("REF-FAKEB", os.path.expanduser("~/exp/audio_df/02_data/attacks/B_LA_0072_00.wav")),
    ("q1.mp3", os.path.expanduser("~/exp/audio_df/02_data/query/q1.mp3")),
    ("q2.m4a", os.path.expanduser("~/exp/audio_df/02_data/query/q2.m4a")),
]
for name, p in paths:
    if not os.path.exists(p):
        print("missing", p)
        continue
    vals, peak, rms = bands(p)
    print("%-10s %s %9.1f %7.4f"
          % (name, " ".join("%7.2f" % v for v in vals), peak, rms))
