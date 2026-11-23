# -*- coding: utf-8 -*-
"""Sanity-check the generated attack set: counts, durations, levels."""
import json
import os
import sys
from collections import defaultdict

import numpy as np
import soundfile as sf

man = json.load(open(os.path.expanduser("~/exp/audio_df/02_data/attacks/manifest.json")))
by = defaultdict(list)
for m in man:
    by[m["variant"]].append(m["path"])

print("%-6s %5s %8s %8s %8s %8s" % ("var", "n", "dur_mean", "dur_min", "dur_max", "rms"))
for v in sorted(by):
    durs, rmss = [], []
    for p in by[v]:
        x, sr = sf.read(p, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        durs.append(len(x) / sr)
        rmss.append(float(np.sqrt((x ** 2).mean()) + 1e-12))
    print("%-6s %5d %8.2f %8.2f %8.2f %8.4f"
          % (v, len(by[v]), np.mean(durs), np.min(durs), np.max(durs), np.mean(rmss)))

# sampling rate / channels of one file per variant
for v in sorted(by):
    info = sf.info(by[v][0])
    print("  %-5s %5d Hz  %d ch  %s" % (v, info.samplerate, info.channels, info.format))
