# -*- coding: utf-8 -*-
"""Score the 2019-LA-trained LFCC+LCNN checkpoint on an ASVspoof 2021 track.

Reads the HF-mirror parquet shards, extracts LFCC with the *training* front-end
(asvlib), runs every 4 s window through the LCNN and writes per-shard files:

    scores/shard-000.txt        name  <center-crop score>  <mean-window score>

Only trials listed in the official key file with subset == eval are scored.

    python score21.py --track LA --shard 0 --workers 8
    python score21.py --track DF --shard 7 --workers 8 --limit 200   # smoke
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.fftpack import dct

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asvlib as L  # noqa: E402

KEYS_ROOT = os.path.expanduser("~/datasets/asvspoof2021/keys/keys")
T = L.TFRAMES


def trial_subsets(track):
    """name -> subset (eval / progress / hidden) from the official key file."""
    path = os.path.join(KEYS_ROOT, track, "CM", "trial_metadata.txt")
    out = {}
    with open(path) as f:
        for line in f:
            s = line.split()
            if len(s) >= 8:
                out[s[1]] = s[7]
    return out


def norm_name(n):
    for ext in (".flac", ".wav"):
        if n.endswith(ext):
            return n[:-len(ext)]
    return n


def lfcc_full(wav):
    """(T, 60) LFCC, same maths as asvlib.lfcc but without the length fix."""
    logspec = L.log_power_spectrum(wav)
    filt = logspec @ L._FB.T
    ceps = dct(filt, type=2, axis=1, norm="ortho")[:, :L.NCEP]
    feat = np.concatenate([ceps, L.delta(ceps), L.delta(L.delta(ceps))], axis=1)
    return L.cmvn(feat.astype(np.float32))


def windows(feat):
    """Split (T, 60) into (k, T, 60) 4 s windows, edge-padding the last one."""
    n = feat.shape[0]
    out = []
    for s in range(0, n, T):
        w = feat[s:s + T]
        if w.shape[0] < T:
            w = np.pad(w, ((0, T - w.shape[0]), (0, 0)), mode="edge")
        out.append(w)
    return np.stack(out)


def featurise(raw):
    wav = L.decode_audio(raw)
    return windows(lfcc_full(wav))


def audio_bytes(col):
    if hasattr(col, "combine_chunks"):
        col = col.combine_chunks()
    return col.field("bytes").to_pylist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True, choices=["LA", "DF"])
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--ckpt", default=os.path.expanduser("~/exp/audio_df/03_runs/lcnn_v1/ckpt.pt"))
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2, help="torch threads")
    ap.add_argument("--read-batch", type=int, default=512)
    ap.add_argument("--score-batch", type=int, default=1024, help="max windows per forward")
    ap.add_argument("--subsets", default="eval", help="comma list of key subsets to score")
    ap.add_argument("--limit", type=int, default=0, help="only the first N trials (smoke)")
    args = ap.parse_args()

    root = os.path.expanduser("~/datasets/asvspoof2021/%s" % args.track.lower())
    shards = sorted(glob.glob(os.path.join(root, "test-*.parquet")))
    if not shards:
        sys.exit("no parquet shards under %s" % root)
    outdir = args.out or os.path.expanduser("~/exp/audio_df/03_runs/eval2021/%s" % args.track)
    os.makedirs(outdir, exist_ok=True)
    dest = os.path.join(outdir, "scores", "shard-%03d.txt" % args.shard)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and not args.limit:
        print("[skip] %s exists" % dest, flush=True)
        return

    subsets = set(args.subsets.split(","))
    wanted = trial_subsets(args.track)
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device)
    model = L.LCNN().to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    n_trials = sum(1 for v in wanted.values() if v in subsets)
    print("track %s shard %d/%d  ckpt epoch %s  device %s  subsets %s (%d trials)"
          % (args.track, args.shard, len(shards), ck.get("epoch"), device, args.subsets, n_trials),
          flush=True)

    path = shards[args.shard]
    pf = pq.ParquetFile(path)
    t0 = time.time()
    n_done = n_skip = n_win = 0
    fails = []
    tmp = dest + ".tmp"
    with open(tmp, "w") as fout, cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        cols = ["audio", "path"]
        for batch in pf.iter_batches(batch_size=args.read_batch, columns=cols):
            raws = audio_bytes(batch.column("audio"))
            pths = [norm_name(p) for p in batch.column("path").to_pylist()]
            keep = [i for i, p in enumerate(pths) if wanted.get(p) in subsets]
            if not keep:
                continue
            raws = [raws[i] for i in keep]
            pths = [pths[i] for i in keep]
            if args.limit:
                left = args.limit - n_done
                if left <= 0:
                    break
                raws, pths = raws[:left], pths[:left]
            futures = [ex.submit(featurise, r) for r in raws]
            scores = []
            win_counts = []
            for p, fu in zip(pths, futures):
                try:
                    win = fu.result()
                except Exception as e:  # noqa: BLE001
                    fails.append("%s %s" % (p, e))
                    win = None
                scores.append(win)
            with torch.no_grad():
                buf, meta = [], []
                for i, win in enumerate(scores):
                    if win is None:
                        continue
                    for w in win:
                        buf.append(w)
                        meta.append(i)
                if buf:
                    s_all = np.zeros(len(buf), dtype=np.float32)
                    for j in range(0, len(buf), args.score_batch):
                        x = torch.from_numpy(np.stack(buf[j:j + args.score_batch])[:, None])
                        lg = model(x.to(device))
                        s_all[j:j + args.score_batch] = (lg[:, 0] - lg[:, 1]).float().cpu().numpy()
                    idx = 0
                    for i, win in enumerate(scores):
                        if win is None:
                            continue
                        k = win.shape[0]
                        sc = s_all[idx:idx + k]
                        idx += k
                        center = float(sc[(k - 1) // 2])
                        fout.write("%s %r %r\n" % (pths[i], center, float(sc.mean())))
                        win_counts.append(k)
            n_done += len(pths)
            n_win += int(sum(win_counts))
            el = time.time() - t0
            rate = n_done / max(el, 1e-9)
            print("[%s/%03d] %d trials, %d windows, %d fail, %.1f min, %.2f file/s"
                  % (args.track, args.shard, n_done, n_win, len(fails), el / 60, rate), flush=True)
            if args.limit and n_done >= args.limit:
                break
    os.replace(tmp, dest)
    with open(os.path.join(outdir, "scores", "shard-%03d.json" % args.shard), "w") as f:
        json.dump({"track": args.track, "shard": args.shard, "n": n_done, "windows": n_win,
                   "fails": fails[:50], "n_fails": len(fails),
                   "minutes": (time.time() - t0) / 60}, f, indent=1)
    print("wrote %s  n=%d fails=%d  %.1f min" % (dest, n_done, len(fails), (time.time() - t0) / 60))


if __name__ == "__main__":
    main()


