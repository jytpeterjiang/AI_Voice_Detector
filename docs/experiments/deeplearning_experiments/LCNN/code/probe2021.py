# -*- coding: utf-8 -*-
"""Probe ASVspoof2021 LA/DF parquet shards and official keys. Read-only."""
import glob
import os

import pyarrow.parquet as pq

ROOT = os.path.expanduser("~/datasets/asvspoof2021")
KEYS = os.path.join(ROOT, "keys", "keys")


def probe_track(track, shard_glob):
    files = sorted(glob.glob(shard_glob))
    print("== %s: %d shards ==" % (track, len(files)))
    if not files:
        return
    pf = pq.ParquetFile(files[0])
    print("schema:", pf.schema_arrow.names)
    print("rows in shard 0:", pf.metadata.num_rows)
    b = next(pf.iter_batches(batch_size=3))
    print("cols:", b.schema.names)
    for c in b.schema.names:
        col = b.column(c)
        try:
            v = col.to_pylist()[0]
            v = (v[:20] if isinstance(v, (bytes, bytearray)) else v)
            print("  %-18s %s  %r" % (c, col.type, v))
        except Exception as e:  # noqa: BLE001
            print("  %-18s ERR %s" % (c, e))


def probe_keys(track):
    p = os.path.join(KEYS, track, "CM", "trial_metadata.txt")
    n = {"bonafide": 0, "spoof": 0}
    subsets = {}
    with open(p) as f:
        for line in f:
            s = line.split()
            if len(s) < 8:
                continue
            n[s[5]] = n.get(s[5], 0) + 1
            subsets[s[7]] = subsets.get(s[7], 0) + 1
    print("== keys %s ==  rows=%d %s subsets=%s" % (track, sum(n.values()), n, subsets))


if __name__ == "__main__":
    probe_track("LA", os.path.join(ROOT, "la", "test-*.parquet"))
    probe_track("DF", os.path.join(ROOT, "df", "test-*.parquet"))
    probe_keys("LA")
    probe_keys("DF")
    print("evalpkg:", os.path.isdir(os.path.expanduser("~/exp/adf-conformer/05_slurm/eval-package")))
