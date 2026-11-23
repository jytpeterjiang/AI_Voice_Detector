# -*- coding: utf-8 -*-
"""Time LCNN forward on GPU for a few batch sizes."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asvlib as L  # noqa: E402

if not torch.cuda.is_available():
    sys.exit("no cuda on this node: %s" % torch.cuda.get_device_name(0))

ck = torch.load(os.path.expanduser("~/exp/audio_df/03_runs/lcnn_v1/ckpt.pt"), map_location="cuda")
model = L.LCNN().cuda()
model.load_state_dict(ck["model"])
model.eval()
print("device", torch.cuda.get_device_name(0), "cpus", os.cpu_count(), flush=True)

for bs in (64, 256, 1024, 4096):
    x = torch.zeros(bs, 1, L.TFRAMES, L.NFEAT, device="cuda")
    with torch.no_grad():
        model(x[:16])
        torch.cuda.synchronize()
        t = time.time()
        model(x)
        torch.cuda.synchronize()
        dt = time.time() - t
    print("batch %4d : %8.2f ms  %7.3f ms/window  %7.1f GFLOP/s"
          % (bs, dt * 1000, dt * 1000 / bs, bs * 4.2 / dt), flush=True)
