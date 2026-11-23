# -*- coding: utf-8 -*-
"""Score ASVspoof 2021-LA shards with a frozen-SSL + MLP checkpoint.

The encoder is loaded **once** and reused across shards: reloading the 361 MB
snapshot per shard costs ~80 s on Lustre, which dwarfs the ~20 s of actual work.

    python score21_ssl.py --shards all   --ckpt ../03_runs/L6_mean/ckpt.pt
    python score21_ssl.py --shards 0-3   --ckpt ...          # subset
    python score21_ssl.py --shard 0 --limit 200 --ckpt ...    # smoke

Layer / pooling / extra-feature settings are read back from the checkpoint, so a
run can never be scored with the wrong front-end.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ssl_common as C  # noqa: E402
from train_mlp import MLP  # noqa: E402

WAVLM = os.path.expanduser("~/exp/adf-ssl/02_data/pretrained/wavlm-base-plus")


def parse_shards(spec, n):
    if spec == "all":
        return list(range(n))
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return [s for s in out if 0 <= s < n]


def score_shard(model, head, mu, sd, layer, pool, extra, shard, shards, out_dir,
                wanted, subsets, args, device):
    dest = os.path.join(out_dir, "scores", "shard-%03d.txt" % shard)
    if os.path.exists(dest) and not args.limit:
        print("[skip] %s exists" % dest, flush=True)
        return 0
    pf = pq.ParquetFile(shards[shard])
    t0 = time.time()
    n_done = 0
    tmp = dest + ".tmp"
    with open(tmp, "w") as fout:
        for b in pf.iter_batches(batch_size=args.read_batch, columns=["audio", "path"]):
            raws = C.audio_bytes(b.column("audio"))
            pths = [C.norm_name(p) for p in b.column("path").to_pylist()]
            keep = [i for i, p in enumerate(pths) if wanted.get(p, (0, ""))[1] in subsets]
            if not keep:
                continue
            if args.limit:
                left = args.limit - n_done
                if left <= 0:
                    break
                keep = keep[:left]
            wavs = [C.truncate(C.decode_audio(raws[i]), args.max_sec) for i in keep]
            f = C.forward_all(model, wavs, device, batch=args.batch,
                              pool=pool, layer=layer, extra=extra)
            with torch.no_grad():
                x = (torch.from_numpy(f).to(device) - mu) / sd
                lg = head(x)
                sc = (lg[:, 0] - lg[:, 1]).float().cpu().numpy()
            for i, s in zip(keep, sc):
                fout.write("%s %.6f %.6f\n" % (pths[i], float(s), float(s)))
            n_done += len(keep)
            if args.limit and n_done >= args.limit:
                break
    os.replace(tmp, dest)
    print("shard %03d  n=%d  %.2f min" % (shard, n_done, (time.time() - t0) / 60), flush=True)
    return n_done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="LA")
    ap.add_argument("--shard", type=int, default=-1, help="single shard (smoke)")
    ap.add_argument("--shards", default="all", help="all | 0-23 | 0,2,5")
    ap.add_argument("--enc", default=WAVLM)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--read-batch", type=int, default=512)
    ap.add_argument("--subsets", default="eval,progress,hidden")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-sec", type=float, default=C.MAX_SEC)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = os.path.expanduser("~/datasets/asvspoof2021/%s" % args.track.lower())
    shards = sorted(glob.glob(os.path.join(root, "test-*.parquet")))
    if not shards:
        sys.exit("no parquet shards under %s" % root)
    out_dir = args.out or os.path.join(os.path.dirname(os.path.abspath(args.ckpt)),
                                       "eval2021", args.track)
    os.makedirs(os.path.join(out_dir, "scores"), exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    targs = ck["args"]
    layer = int(targs.get("layer", -1))
    pool = targs.get("pool", "mean")
    extra = bool(int(targs.get("extra", 0)))
    subsets = set(args.subsets.split(","))
    wanted = C.trial_table(args.track)

    head = MLP(ck["pool_dim"], hidden=targs["hidden"], p_drop=targs["drop"]).to(device)
    head.load_state_dict(ck["state"])
    head.eval()
    mu = torch.from_numpy(ck["mu"]).to(device)
    sd = torch.from_numpy(ck["sd"]).to(device)
    print("ckpt %s  epoch %s  layer %d pool %s extra %d dim %d  device %s"
          % (os.path.basename(os.path.dirname(args.ckpt)), ck["best_epoch"],
             layer, pool, int(extra), ck["pool_dim"], device), flush=True)

    model = C.load_encoder(args.enc, device)
    todo = [args.shard] if args.shard >= 0 else parse_shards(args.shards, len(shards))
    print("shards to do: %d of %d" % (len(todo), len(shards)), flush=True)
    t0 = time.time()
    total = 0
    for s in todo:
        total += score_shard(model, head, mu, sd, layer, pool, extra, s, shards,
                             out_dir, wanted, subsets, args, device)
        if args.limit:
            break
    print("done %d shards, %d trials, %.1f min" % (len(todo), total, (time.time() - t0) / 60))
    print("SCORE_OK")


if __name__ == "__main__":
    main()
