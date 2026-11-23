# -*- coding: utf-8 -*-
"""Train the LFCC + LCNN baseline on ASVspoof2019 LA.

Model selection uses a fixed dev subset (cheap, every epoch); the full dev
split is scored once at the end, the eval split is never touched here.

    python train.py --epochs 100 --out ~/exp/audio_df/03_runs/lcnn_v1
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asvlib as L  # noqa: E402

DATA = os.path.expanduser("~/datasets/asvspoof2019-la")
SPLIT_FILE = {"train": "train-00000-of-00001.parquet",
              "dev": "validation-00000-of-00001.parquet",
              "eval": "test-00000-of-00001.parquet"}


def load_rows(split):
    """Return (audio_bytes list, labels list, names list)."""
    path = os.path.join(DATA, SPLIT_FILE[split])
    pf = pq.ParquetFile(path)
    raw, lab, names = [], [], []
    for batch in pf.iter_batches(batch_size=4096,
                                 columns=["audio", "key", "audio_file_name"]):
        audio = batch.column("audio")
        if hasattr(audio, "combine_chunks"):     # RecordBatch -> ChunkedArray
            audio = audio.combine_chunks()
        raw.extend(audio.field("bytes").to_pylist())
        lab.extend(batch.column("key").to_pylist())
        names.extend(batch.column("audio_file_name").to_pylist())
    labels = np.asarray(lab, dtype=np.int64)      # 0 = bonafide, 1 = spoof
    return raw, labels, names


class SpoofDS(Dataset):
    def __init__(self, raw, labels, augment=False, t_frames=L.TFRAMES):
        self.raw = raw
        self.labels = labels
        self.augment = augment
        self.t_frames = t_frames
        self.rng = None

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, i):
        if self.rng is None:
            self.rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))
        wav = L.decode_audio(self.raw[i])
        if self.augment:
            wav = L.augment(wav, self.rng)
        feat = L.lfcc(wav, t_frames=self.t_frames, center=not self.augment)
        feat = L.cmvn(feat)
        if self.augment:                            # SpecAugment on top
            if self.rng.random() < 0.5:
                w = int(self.rng.integers(1, 24))
                s = int(self.rng.integers(0, self.t_frames - w))
                feat[s:s + w] = 0.0
            if self.rng.random() < 0.5:
                w = int(self.rng.integers(1, 8))
                s = int(self.rng.integers(0, L.NFEAT - w))
                feat[:, s:s + w] = 0.0
        return torch.from_numpy(feat[None].astype(np.float32)), int(self.labels[i])


@torch.no_grad()
def score_model(model, raw, labels, device, batch=64, workers=6):
    model.eval()
    ds = SpoofDS(raw, labels, augment=False)
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)
    out = []
    for x, _ in dl:
        logits = model(x.to(device, non_blocking=True))
        out.append((logits[:, 0] - logits[:, 1]).float().cpu().numpy())  # log p(bona)/p(spoof)
    scores = np.concatenate(out)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dev-sub", type=int, default=5000,
                    help="balanced dev subset used for per-epoch model selection")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-train", type=int, default=0,
                    help="subsample the training split (smoke tests only)")
    ap.add_argument("--out", default=os.path.expanduser("~/exp/audio_df/03_runs/lcnn_v1"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "|", torch.cuda.get_device_name(0) if device == "cuda" else "cpu", flush=True)

    t0 = time.time()
    raw_tr, lab_tr, _ = load_rows("train")
    raw_dv, lab_dv, name_dv = load_rows("dev")
    print("loaded train %d / dev %d in %.1f s" % (len(raw_tr), len(raw_dv), time.time() - t0), flush=True)

    rng = np.random.default_rng(args.seed)
    if args.max_train and len(raw_tr) > args.max_train:
        sel = rng.choice(len(raw_tr), args.max_train, replace=False)
        raw_tr = [raw_tr[i] for i in sel]
        lab_tr = lab_tr[sel]
        print("subsampled train -> %d utts" % len(raw_tr), flush=True)
    idx_b = np.where(lab_dv == 0)[0]
    idx_s = np.where(lab_dv == 1)[0]
    k = min(len(idx_b), len(idx_s), args.dev_sub // 2)
    sub = np.concatenate([rng.choice(idx_b, k, replace=False),
                          rng.choice(idx_s, k, replace=False)])
    raw_sub = [raw_dv[i] for i in sub]
    lab_sub = lab_dv[sub]

    model = L.LCNN().to(device)
    print("params: %.3f M" % (L.n_params(model) / 1e6), flush=True)

    w = torch.tensor([1.0 / (lab_tr == 0).mean(), 1.0 / (lab_tr == 1).mean()],
                     dtype=torch.float32, device=device)
    w = w / w.sum() * 2.0
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    dl = DataLoader(SpoofDS(raw_tr, lab_tr, augment=True), batch_size=args.batch,
                    shuffle=True, num_workers=args.workers, drop_last=True,
                    persistent_workers=True, prefetch_factor=4)

    best = 1e9
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        te = time.time()
        tot, nb = 0.0, 0
        for x, y in dl:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.item())
            nb += 1
        sched.step()
        s = score_model(model, raw_sub, lab_sub, device, workers=args.workers)
        eer, thr = L.compute_eer(s[lab_sub == 0], s[lab_sub == 1])
        hist.append({"epoch": ep, "loss": tot / max(nb, 1), "dev_sub_eer": eer})
        if eer < best:
            best = eer
            torch.save({"model": model.state_dict(), "epoch": ep, "eer": eer,
                        "args": vars(args)}, os.path.join(args.out, "ckpt.pt"))
        print("epoch %3d  loss %.4f  dev_sub_eer %.4f  best %.4f  (%.0f s)"
              % (ep, tot / max(nb, 1), eer, best, time.time() - te), flush=True)
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(hist, f, indent=1)

    print("--- final: full dev scoring ---", flush=True)
    ck = torch.load(os.path.join(args.out, "ckpt.pt"), map_location=device)
    model.load_state_dict(ck["model"])
    s = score_model(model, raw_dv, lab_dv, device, workers=args.workers)
    eer, thr = L.compute_eer(s[lab_dv == 0], s[lab_dv == 1])
    tpr, _ = L.tpr_at_fpr(s[lab_dv == 0], s[lab_dv == 1])
    print("DEV  EER %.4f%%  TPR@FPR1%% %.4f  threshold %.4f  (best epoch %d)"
          % (eer * 100, tpr, thr, ck["epoch"]), flush=True)
    np.savez(os.path.join(args.out, "dev_scores.npz"), scores=s, labels=lab_dv, names=name_dv)
    with open(os.path.join(args.out, "dev_metrics.json"), "w") as f:
        json.dump({"eer": eer, "tpr_at_fpr1": tpr, "threshold": thr,
                   "epoch": ck["epoch"], "seconds": time.time() - t0}, f, indent=1)
    print("total %.1f min" % ((time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
