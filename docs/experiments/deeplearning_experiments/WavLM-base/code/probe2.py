# -*- coding: utf-8 -*-
"""Full-column scan of the 2019-LA parquet label columns (no audio read)."""
import collections
import os

import pyarrow.parquet as pq

ROOT = "/home/student/u430026290/datasets/asvspoof2019-la"

for split in ("train", "validation", "test"):
    path = os.path.join(ROOT, "%s-00000-of-00001.parquet" % split)
    pf = pq.ParquetFile(path)
    keys, sysids = [], []
    for b in pf.iter_batches(batch_size=20000, columns=["key", "system_id"]):
        keys.extend(b.column("key").to_pylist())
        sysids.extend(b.column("system_id").to_pylist())
    kc = collections.Counter(keys)
    print("[%s] rows=%d  key=%s" % (split, len(keys), kc.most_common(6)))
    print("       systems(top8):", collections.Counter(sysids).most_common(8))
    # is the file sorted by key?
    first_b, last_b = keys[:5], keys[-5:]
    print("       head keys:", first_b, " tail keys:", last_b)
