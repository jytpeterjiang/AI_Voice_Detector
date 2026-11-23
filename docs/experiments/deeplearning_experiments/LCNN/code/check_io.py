# -*- coding: utf-8 -*-
"""CPU-only sanity check: parquet IO -> waveform -> LFCC -> model forward."""
import os
import sys

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asvlib as L
import train as T

for split in ("train", "dev", "eval"):
    raw, lab, names = T.load_rows(split)
    wav = L.decode_audio(raw[0])
    feat = L.lfcc(wav, center=True)
    feat = L.cmvn(feat)
    print("%-5s rows=%6d  bonafide=%5d  wav=%.2fs  feat=%s  dtype=%s"
          % (split, len(raw), int((lab == 0).sum()), len(wav) / L.SR,
             feat.shape, feat.dtype))

import torch
torch.manual_seed(0)
m = L.LCNN()
x = torch.zeros(2, 1, L.TFRAMES, L.NFEAT)
with torch.no_grad():
    y = m(x)
for n, mod in m.features.named_children():
    with torch.no_grad():
        x = mod(x)
    print("block", n, tuple(x.shape))
print("logits", tuple(y.shape), "params %.3f M" % (L.n_params(m) / 1e6))

# EER sanity: separable scores -> 0, identical score distributions -> ~50%
print("eer separable  %.3f" % L.compute_eer([5, 6, 7, 8], [0, 1, 2, 3])[0])
rng = np.random.default_rng(0)
print("eer overlapping %.3f" % L.compute_eer(rng.normal(1, 1, 5000), rng.normal(0, 1, 5000))[0])
