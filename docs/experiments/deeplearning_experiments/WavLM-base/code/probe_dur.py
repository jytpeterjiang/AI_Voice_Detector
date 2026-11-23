# -*- coding: utf-8 -*-
"""How many 2021-LA utterances are longer than the 6 s cap used for pooling?"""
import glob
import os
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ssl_common as C  # noqa: E402

root = os.path.expanduser("~/datasets/asvspoof2021/la")
shards = sorted(glob.glob(os.path.join(root, "test-*.parquet")))
pf = pq.ParquetFile(shards[0])
durs = []
for b in pf.iter_batches(batch_size=256, columns=["audio"]):
    for raw in C.audio_bytes(b.column("audio")):
        durs.append(len(C.decode_audio(raw)) / C.SR)
    if len(durs) >= 800:
        break
d = np.array(durs)
print("n=%d  mean %.2fs  p50 %.2f  p90 %.2f  p99 %.2f  max %.2f"
      % (len(d), d.mean(), np.percentile(d, 50), np.percentile(d, 90),
         np.percentile(d, 99), d.max()))
print("fraction longer than %.1fs cap: %.1f%%" % (C.MAX_SEC, 100.0 * (d > C.MAX_SEC).mean()))
