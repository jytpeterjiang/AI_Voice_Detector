# -*- coding: utf-8 -*-
"""Sanity probe for the ASVspoof 2019-LA data and the WavLM encoder.

Checks, in one pass:
  1. 2019-LA parquet: column semantics, label distribution, audio format.
  2. 2021-LA parquet: label column content and path naming.
  3. WavLM: loads from the local snapshot and forwards 4 s of audio.
"""
import collections
import io
import json
import os

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = "/home/student/u430026290/datasets"
RUN = "/home/student/u430026290/exp/adf-ssl"
WAVLM = os.path.join(RUN, "02_data", "pretrained", "wavlm-base-plus")


def audio_col(col):
    if hasattr(col, "combine_chunks"):
        col = col.combine_chunks()
    return col.field("bytes").to_pylist()


def head_of(path, n=200):
    pf = pq.ParquetFile(path)
    batch = next(pf.iter_batches(batch_size=n))
    return batch


def probe_2019():
    path = os.path.join(ROOT, "asvspoof2019-la", "train-00000-of-00001.parquet")
    b = head_of(path)
    keys = b.column("key").to_pylist()
    sysids = b.column("system_id").to_pylist()
    raws = audio_col(b.column("audio"))
    durs, srs = [], set()
    for r in raws[:40]:
        data, sr = sf.read(io.BytesIO(r), dtype="float32")
        srs.add(sr)
        durs.append(len(data) / sr)
    print("[2019] key value_counts:", collections.Counter(keys).most_common(5))
    print("[2019] key<->system pairs:", collections.Counter(zip(keys, sysids)).most_common(3))
    print("[2019] systems seen:", sorted(set(sysids))[:8], "...")
    print("[2019] sample rates:", srs,
          " dur min/mean/max: %.2f / %.2f / %.2f s"
          % (min(durs), float(np.mean(durs)), max(durs)))
    print("[2019] raw bytes/sample:", [len(r) for r in raws[:3]])
    return path


def probe_2021():
    path = os.path.join(ROOT, "asvspoof2021", "la", "test-00000-of-00024.parquet")
    b = head_of(path)
    labels = b.column("label").to_pylist()
    paths = b.column("path").to_pylist()
    raws = audio_col(b.column("audio"))
    data, sr = sf.read(io.BytesIO(raws[0]), dtype="float32")
    print("[2021] label value_counts:", collections.Counter(labels).most_common(5))
    print("[2021] path samples:", paths[:3])
    print("[2021] first audio sr=%d dur=%.2f s bytes=%d" % (sr, len(data) / sr, len(raws[0])))
    # cross-check with the official key file
    km = os.path.join(ROOT, "asvspoof2021", "keys", "keys", "LA", "CM", "trial_metadata.txt")
    n = 0
    with open(km) as f:
        for line in f:
            n += 1
    print("[2021] key file lines:", n)


def probe_wavlm():
    import torch
    from transformers import AutoModel

    print("[wavlm] files:", sorted(os.listdir(WAVLM)))
    model = AutoModel.from_pretrained(WAVLM, trust_remote_code=False)
    model.eval()
    cfg = model.config
    print("[wavlm] class:", type(model).__name__,
          "hidden", cfg.hidden_size, "layers", cfg.num_hidden_layers)
    rng = np.random.RandomState(0)
    wav = rng.randn(4 * 16000).astype(np.float32) * 0.1
    x = (wav - wav.mean()) / np.sqrt(wav.var() + 1e-7)
    with torch.no_grad():
        out = model(torch.from_numpy(x)[None], output_hidden_states=True)
    print("[wavlm] last_hidden_state:", tuple(out.last_hidden_state.shape),
          "num_hidden_states:", len(out.hidden_states))
    n_par = sum(p.numel() for p in model.parameters())
    print("[wavlm] params: %.1f M" % (n_par / 1e6))


if __name__ == "__main__":
    probe_2019()
    probe_2021()
    probe_wavlm()
    print("PROBE_OK")
