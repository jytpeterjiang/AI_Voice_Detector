# -*- coding: utf-8 -*-
"""Time the LFCC front-end on 2021 LA/DF audio without importing torch."""
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from scipy.fftpack import dct

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asvlib as L  # noqa: E402

track = sys.argv[1] if len(sys.argv) > 1 else "la"
n_want = int(sys.argv[2]) if len(sys.argv) > 2 else 100
root = os.path.expanduser("~/datasets/asvspoof2021/%s" % track)
shards = sorted(f for f in os.listdir(root) if f.endswith(".parquet"))
pf = pq.ParquetFile(os.path.join(root, shards[0]))

raws, durs = [], []
for b in pf.iter_batches(batch_size=64, columns=["audio", "path"]):
    col = b.column("audio")
    if hasattr(col, "combine_chunks"):
        col = col.combine_chunks()
    raws.extend(col.field("bytes").to_pylist())
    if len(raws) >= n_want:
        break
raws = raws[:n_want]
print("track %s files %d" % (track, len(raws)))

t = time.time()
feats = []
for r in raws:
    wav = L.decode_audio(r)
    durs.append(len(wav) / 16000.0)
    feats.append(wav)
t_dec = time.time() - t

t = time.time()
for wav in feats:
    filt = L.log_power_spectrum(wav) @ L._FB.T
    ceps = dct(filt, type=2, axis=1, norm="ortho")[:, :L.NCEP]
    _ = np.concatenate([ceps, L.delta(ceps), L.delta(L.delta(ceps))], axis=1)
t_feat = time.time() - t

print("decode %.2f s (%.1f ms/file)  lfcc %.2f s (%.1f ms/file)"
      % (t_dec, 1000 * t_dec / len(raws), t_feat, 1000 * t_feat / len(raws)))
print("duration: mean %.2f s max %.2f s min %.2f s"
      % (np.mean(durs), np.max(durs), np.min(durs)))
