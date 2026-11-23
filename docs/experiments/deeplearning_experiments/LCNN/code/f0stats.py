# -*- coding: utf-8 -*-
"""Independent acoustic view: F0 statistics (voicing, pitch range, jitter).

Synthetic voices tend to be more periodic and narrower in pitch range than
real connected speech. Compared against the known REAL / FAKE references.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asvlib as L  # noqa: E402
import infer as I  # noqa: E402

MAN = os.path.expanduser("~/exp/audio_df/02_data/attacks/manifest.json")
QUERY = [os.path.expanduser("~/exp/audio_df/02_data/query/q1.mp3"),
         os.path.expanduser("~/exp/audio_df/02_data/query/q2.m4a")]


def f0_track(x, sr, fmin=60.0, fmax=400.0, win=0.04, hop=0.01):
    n_win = int(win * sr)
    n_hop = max(1, int(hop * sr))
    out = []
    for s in range(0, max(1, len(x) - n_win), n_hop):
        seg = x[s:s + n_win]
        if len(seg) < n_win:
            break
        seg = seg.astype(np.float64)
        seg = seg - seg.mean()
        if np.sqrt((seg ** 2).mean()) < 1e-4:
            out.append(0.0)
            continue
        ac = np.correlate(seg, seg, "full")[n_win - 1:]
        ac = ac / (ac[0] + 1e-12)
        lo = max(1, int(sr / fmax))
        hi = min(len(ac) - 1, int(sr / fmin))
        if hi <= lo:
            out.append(0.0)
            continue
        k = int(np.argmax(ac[lo:hi])) + lo
        out.append(sr / k if ac[k] > 0.3 else 0.0)
    return np.asarray(out)


def stats(path):
    wav, sr, _ = I.decode(path)
    x = I.to_16k(wav, sr)
    f0 = f0_track(x, L.SR)
    v = f0[f0 > 0]
    if len(v) < 5:
        return dict(voiced=0.0, f0_med=0.0, range_st=0.0, jitter=0.0)
    st = 12 * np.log2(v / np.median(v))
    jit = np.abs(np.diff(12 * np.log2(v))) if len(v) > 1 else np.array([0.0])
    return dict(voiced=round(float((f0 > 0).mean()), 3),
                f0_med=round(float(np.median(v)), 1),
                range_st=round(float(np.percentile(st, 95) - np.percentile(st, 5)), 2),
                jitter=round(float(np.median(jit)), 3))


def main():
    man = json.load(open(MAN))
    groups = {"REAL(eval)": [m["path"] for m in man if m["label"] == 0][:30]}
    for v in ("A", "B", "C", "D"):
        groups["FAKE-%s" % v] = [m["path"] for m in man if m["variant"] == v][:30]

    print("%-11s %7s %8s %8s %8s" % ("group", "voiced", "f0_med", "range_st", "jitter"))
    ref = {}
    for g, paths in groups.items():
        rows = [stats(p) for p in paths]
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        ref[g] = agg
        print("%-11s %7.2f %8.1f %8.2f %8.3f"
              % (g, agg["voiced"], agg["f0_med"], agg["range_st"], agg["jitter"]), flush=True)

    print("\n=== query ===")
    qs = []
    for p in QUERY:
        s = stats(p)
        s["file"] = os.path.basename(p)
        qs.append(s)
        print(json.dumps(s, ensure_ascii=False))

    json.dump({"ref": ref, "query": qs},
              open(os.path.expanduser("~/exp/audio_df/04_figs/metrics/f0.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
