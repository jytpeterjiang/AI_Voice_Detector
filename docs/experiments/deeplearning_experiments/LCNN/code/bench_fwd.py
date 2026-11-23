# -*- coding: utf-8 -*-
"""Time LCNN forward on CPU for different thread counts / batch sizes."""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asvlib as L  # noqa: E402

ck = torch.load(os.path.expanduser("~/exp/audio_df/03_runs/lcnn_v1/ckpt.pt"), map_location="cpu")
print("threads available:", torch.get_num_threads(), "cpus:", os.cpu_count(), flush=True)

for nthreads in (8, 32, 64):
    torch.set_num_threads(nthreads)
    model = L.LCNN()
    model.load_state_dict(ck["model"])
    model.eval()
    for bs in (64, 256, 1024):
        x = torch.zeros(bs, 1, L.TFRAMES, L.NFEAT)
        with torch.no_grad():
            model(x[:8])                       # warm-up
            t = time.time()
            model(x)
            dt = time.time() - t
        print("threads %2d batch %4d : %7.1f ms  %6.1f ms/window  %5.1f GFLOP/s"
              % (nthreads, bs, dt * 1000, dt * 1000 / bs, bs * 4.2 / dt), flush=True)
