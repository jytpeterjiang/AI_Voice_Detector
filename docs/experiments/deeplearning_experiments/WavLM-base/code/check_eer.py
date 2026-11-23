# -*- coding: utf-8 -*-
"""Independent EER check on a merged 2021 score file (does not trust the official
package): pooled EER plus per-attack and per-codec breakdowns."""
import argparse
import collections
import os

import numpy as np

KEYS = os.path.expanduser("~/datasets/asvspoof2021/keys/keys/LA/CM/trial_metadata.txt")


def eer(bona, spoof):
    if len(bona) == 0 or len(spoof) == 0:
        return float("nan")
    scores = np.concatenate([bona, spoof])
    is_b = np.concatenate([np.ones(len(bona)), np.zeros(len(spoof))]).astype(bool)
    o = np.argsort(-scores, kind="mergesort")
    lab = is_b[o]
    frr = 1.0 - np.cumsum(lab) / len(bona)
    far = np.cumsum(~lab) / len(spoof)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2.0) * 100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--subset", default="eval")
    args = ap.parse_args()

    trials = {}
    with open(KEYS) as f:
        for line in f:
            s = line.split()
            if len(s) >= 8:
                trials[s[1]] = {"label": 0 if s[5] == "bonafide" else 1,
                                "attack": s[4], "codec": s[2], "subset": s[7]}
    sc = {}
    with open(args.scores) as f:
        for line in f:
            p = line.split()
            sc[p[0]] = float(p[1])

    names = [n for n in trials if trials[n]["subset"] == args.subset and n in sc]
    y = np.array([trials[n]["label"] for n in names])
    s = np.array([sc[n] for n in names])
    print("subset=%s  trials=%d  bona=%d spoof=%d" % (args.subset, len(names),
                                                      int((y == 0).sum()), int((y == 1).sum())))
    print("pooled EER: %.2f%%" % eer(s[y == 0], s[y == 1]))

    for key, label in (("attack", "attack"), ("codec", "codec")):
        print("--- per %s ---" % label)
        g = collections.defaultdict(list)
        for n in names:
            g[trials[n][key]].append(n)
        for k in sorted(g):
            sub = g[k]
            yy = np.array([trials[n]["label"] for n in sub])
            ss = np.array([sc[n] for n in sub])
            print("  %-6s n=%-6d EER %6.2f%%" % (k, len(sub), eer(ss[yy == 0], ss[yy == 1])))


if __name__ == "__main__":
    main()
