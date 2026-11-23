# -*- coding: utf-8 -*-
"""Side-by-side view: stage-1 (LFCC+LCNN) vs stage-2 (frozen SSL + MLP) on 2021-LA."""
import json
import os

SSL = os.path.expanduser("~/exp/adf-ssl/03_runs/eval2021/LA/metrics_21LA.json")
LCNN = os.path.expanduser("~/exp/audio_df/03_runs/eval2021/LA/metrics_21LA.%s.json")


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    ssl = load(SSL)
    stages = {"stage1_LCNN": load(LCNN % "mean"),
              "stage2_SSLfrozen": ssl}
    print("%-18s %8s %10s" % ("system", "EER%", "min tDCF"))
    for k, d in stages.items():
        print("%-18s %8.2f %10.4f" % (k, d["EER"]["pooled"], d["min_tDCF"]["pooled"]))
    print()
    print("per-condition EER (C1..C7):")
    for k, d in stages.items():
        print("  %-18s %s" % (k, " ".join("%5.2f" % v for v in d["EER"]["per_condition"])))
    print("\nper-attack EER:")
    groups = sorted(ssl["EER"]["per_group"])
    print("  %-10s %8s %8s %8s" % ("attack", "stage1", "stage2", "delta"))
    s1 = stages["stage1_LCNN"]["EER"]["per_group"]
    s2 = ssl["EER"]["per_group"]
    for g in groups:
        print("  %-10s %8.2f %8.2f %+8.2f" % (g, s1.get(g, float("nan")),
                                              s2.get(g, float("nan")),
                                              s2.get(g, 0) - s1.get(g, 0)))


if __name__ == "__main__":
    main()
