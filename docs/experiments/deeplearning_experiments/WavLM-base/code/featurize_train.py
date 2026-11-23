# -*- coding: utf-8 -*-
"""Frozen-encoder feature extraction for ASVspoof 2019-LA (train / validation).

    python featurize_train.py --split train --out ../02_data/feats/wavlm_train.npz
    python featurize_train.py --split train --layer 9 --pool meanstd --extra 1 \
                              --aug 2 --out .../train_L9_Pms_aug2.npz

Switches (the four stage-2 experiments all funnel through here):
    --layer N     hidden state to pool (0 = conv embedding, 12 = last)
    --pool        mean | meanstd
    --extra 1     append 7 test-time-computable channel-proxy numbers
    --aug N       N extra augmented replicas of the split (train only)

Writes X (N, D), y (0 = bonafide, 1 = spoof), names, speakers.
"""
import argparse
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ssl_common as C  # noqa: E402

ROOT = os.path.expanduser("~/datasets/asvspoof2019-la")
WAVLM = os.path.expanduser("~/exp/adf-ssl/02_data/pretrained/wavlm-base-plus")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "validation", "test"])
    ap.add_argument("--parquet", default="")
    ap.add_argument("--enc", default=WAVLM)
    ap.add_argument("--out", default="")
    ap.add_argument("--layer", type=int, default=-1)
    ap.add_argument("--pool", default="mean", choices=["mean", "meanstd"])
    ap.add_argument("--extra", type=int, default=0)
    ap.add_argument("--aug", type=int, default=0, help="augmented replicas")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--read-batch", type=int, default=512)
    ap.add_argument("--max-sec", type=float, default=C.MAX_SEC)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = args.parquet or os.path.join(
        ROOT, "%s-00000-of-00001.parquet" % args.split)
    out = args.out or os.path.expanduser(
        "~/exp/adf-ssl/02_data/feats/wavlm_%s.npz"
        % ("dev" if args.split == "validation" else args.split))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    n_aug = args.aug if args.split == "train" else 0

    print("split=%s layer=%d pool=%s extra=%d aug=%d device=%s"
          % (args.split, args.layer, args.pool, args.extra, n_aug, device), flush=True)
    t0 = time.time()
    model = C.load_encoder(args.enc, device)
    fwd = dict(pool=args.pool, layer=args.layer, extra=bool(args.extra))

    pf = pq.ParquetFile(path)
    feats, ys, names, spks = [], [], [], []
    n_read = 0
    for b in pf.iter_batches(batch_size=args.read_batch,
                             columns=["audio", "audio_file_name", "key", "speaker_id"]):
        raws = C.audio_bytes(b.column("audio"))
        fn = b.column("audio_file_name").to_pylist()
        keys = b.column("key").to_pylist()
        spk = b.column("speaker_id").to_pylist()
        if args.limit:
            left = args.limit - n_read
            if left <= 0:
                break
            raws, fn, keys, spk = raws[:left], fn[:left], keys[:left], spk[:left]
        wavs = [C.truncate(C.decode_audio(r), args.max_sec) for r in raws]

        f = C.forward_all(model, wavs, device, batch=args.batch, **fwd)
        feats.append(f)
        ys.append(np.asarray(keys, dtype=np.int64))
        names.extend(fn)
        spks.extend(spk)

        for rep in range(1, n_aug + 1):
            rng = np.random.RandomState(hash((n_read, rep)) % (2 ** 31))
            wavs_a = [C.truncate(C.augment_channel(w, rng), args.max_sec) for w in wavs]
            fa = C.forward_all(model, wavs_a, device, batch=args.batch, **fwd)
            feats.append(fa)
            ys.append(np.asarray(keys, dtype=np.int64))
            names.extend([n + "~aug%d" % rep for n in fn])
            spks.extend(spk)

        n_read += len(wavs)
        el = time.time() - t0
        print("  %d utts  %.1f s  %.1f utt/s  dim=%d"
              % (n_read, el, n_read / max(el, 1e-9), f.shape[1]), flush=True)
        if args.limit and n_read >= args.limit:
            break

    X = np.concatenate(feats, axis=0)
    y = np.concatenate(ys, axis=0)
    np.savez_compressed(out, X=X, y=y,
                        names=np.asarray(names), speakers=np.asarray(spks))
    print("wrote %s  X=%s  y=%s  bona=%d spoof=%d  %.1f min"
          % (out, X.shape, y.shape, int((y == 0).sum()), int((y == 1).sum()),
             (time.time() - t0) / 60), flush=True)
    print("FEAT_OK", flush=True)


if __name__ == "__main__":
    main()
