# -*- coding: utf-8 -*-
"""Merge per-shard 2021-LA score files and check coverage against the official key.

    python cc21.py --track LA --out ../03_runs/eval2021/LA

Writes <out>/scores_21LA.txt (name score, one line per trial in the key file)
and <out>/coverage_21LA.json.  A missing trial makes the official metrics fail,
so this is the gate before running main.py.
"""
import argparse
import glob
import json
import os

KEYS_ROOT = os.path.expanduser("~/datasets/asvspoof2021/keys/keys")


def all_trials(track):
    path = os.path.join(KEYS_ROOT, track, "CM", "trial_metadata.txt")
    out = {}
    with open(path) as f:
        for line in f:
            s = line.split()
            if len(s) >= 8:
                out[s[1]] = (0 if s[5] == "bonafide" else 1, s[7])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="LA")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.out, "scores", "shard-*.txt")))
    if not files:
        raise SystemExit("no shard score files under %s/scores" % args.out)
    rows, dup = {}, 0
    for f in files:
        with open(f) as fh:
            for line in fh:
                p, c, m = line.split()
                if p in rows:
                    dup += 1
                rows[p] = float(c)          # center and mean are identical here

    trials = all_trials(args.track)
    missing = [n for n in trials if n not in rows]
    extra = [n for n in rows if n not in trials]

    dest = os.path.join(args.out, "scores_21%s.txt" % args.track)
    with open(dest, "w") as f:
        for n in sorted(rows):
            f.write("%s %.8f\n" % (n, rows[n]))
    print("wrote %s  lines=%d" % (dest, len(rows)))

    per_subset = {}
    for n, (lab, sub) in trials.items():
        d = per_subset.setdefault(sub, [0, 0, 0])
        d[0] += 1
        d[1] += lab
        d[2] += 1 - lab
    rep = {"track": args.track, "shards": len(files), "scored": len(rows),
           "keys_total": len(trials), "missing": len(missing), "extra": len(extra),
           "duplicates": dup, "per_subset": per_subset, "missing_head": missing[:20]}
    with open(os.path.join(args.out, "coverage_21%s.json" % args.track), "w") as f:
        json.dump(rep, f, indent=1)
    print("coverage:", json.dumps({k: rep[k] for k in
                                   ("shards", "scored", "keys_total", "missing", "extra")}))
    if missing:
        print("WARNING: %d trials missing; official metrics will fail" % len(missing))
    else:
        print("COVERAGE_OK")


if __name__ == "__main__":
    main()
