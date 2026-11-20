"""Recompute the archived LA metrics from trial scores and the official full LA keys."""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "docs/experiments"
PACKAGE = ROOT / "ASVspoof_2021/ASVspoof 2021 Baseline CM & Evaluation Package/eval-package"
sys.path.insert(0, str(PACKAGE))
from config import ConfigLA
from eval_metrics import compute_eer
from main import evaluation_API


def read_scores(path):
    frame = pd.read_csv(path, sep=" ", names=["trial", "score"], float_precision="round_trip")
    if frame.trial.duplicated().any() or not np.isfinite(frame.score).all():
        raise ValueError(f"Duplicate trial or nonfinite score in {path}")
    return frame.set_index("trial").score


def check_hash(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)


def check_operating_points(folder, k, trials, metrics):
    dev = EXPERIMENTS / "la-full-k-grid/results"
    dev_rows = pd.read_csv(dev / "dev.txt", sep=" ", header=None, index_col=1)
    dev_scores = read_scores(dev / f"k-{k}/scores.txt").loc[dev_rows.index]
    bona = dev_scores[dev_rows[4] == "bonafide"].to_numpy()
    spoof = dev_scores[dev_rows[4] == "spoof"].to_numpy()
    if k == 512:
        _, threshold = compute_eer(bona, spoof)
    else:
        if spoof.max() >= bona.min():
            raise ValueError(f"Dev scores overlap for K={k}")
        threshold = (spoof.max() + bona.min()) / 2
    verified = json.loads((folder / "verification.json").read_text())
    close(threshold, verified["dev_threshold"])
    bona = trials.score[trials.label == "bonafide"]
    spoof = trials.score[trials.label == "spoof"]
    close([sum(bona <= threshold), sum(spoof > threshold)],
          [verified["eval_false_reject_at_dev_threshold"], verified["eval_false_accept_at_dev_threshold"]])
    close([100 * np.mean(bona <= threshold), 100 * np.mean(spoof > threshold)],
          [verified["eval_FRR_percent_at_dev_threshold"], verified["eval_FAR_percent_at_dev_threshold"]])
    close([verified["verified_trial_scores"], verified["verified_eval_trials"],
           verified["independent_eer_percent"], verified["independent_min_tDCF"]],
          [181566, len(trials), metrics["eer_percent"], metrics["min_tDCF"]])
    wrong = (trials.score > metrics["eval_eer_threshold"]) != (trials.label == "bonafide")
    columns = ["attack", "codec", "transmission", "label", "score"]
    archived = pd.read_csv(folder / "errors.csv.gz", index_col="trial_id", float_precision="round_trip")
    pd.testing.assert_frame_equal(trials.loc[wrong, columns], archived, check_exact=True)
    check_hash(dev / f"k-{k}/params.npz", metrics["model_sha256"])


def verify(keys):
    # The official evaluator reads the released C012 dictionary with allow_pickle=True.
    check_hash(keys / "LA/LA-C012-eval.npy", "fe0383985d31c3df67c01bd31ab2b6a29d2c085232116fae560aac6f81eb75b1")
    protocol = keys / "LA/CM/trial_metadata.txt"
    check_hash(protocol, "6cc64a94d74c3c749a4ad8f5e377d0f46ed221477cfe3585996d8b550548bba8")
    rows = pd.read_csv(protocol, sep=" ", index_col="trial_id", names=[
        "speaker", "trial_id", "codec", "transmission", "attack", "label", "trim", "subset"
    ])
    directory = EXPERIMENTS / "la2021-lfcc-gmm"
    manifest_path = directory / "pcm-manifest.csv.gz"
    audit = json.loads((directory / "pcm-audit.json").read_text())
    with gzip.open(manifest_path, "rb") as manifest:
        if hashlib.sha256(manifest.read()).hexdigest() != audit["manifest_sha256"]:
            raise ValueError("PCM verification manifest hash mismatch")
    pcm = pd.read_csv(manifest_path, index_col="trial", dtype={"pcm_md5": str})
    if (not pcm.index.equals(rows.index) or pcm.index.has_duplicates
            or not pcm.pcm_md5.str.fullmatch("[0-9a-f]{32}", na=False).all()
            or not (pcm.samples > 0).all()
            or pcm.decoder.value_counts().to_dict() != audit["verified_sources"]
            or len(pcm) != audit["exported_wavs"]):
        raise ValueError("PCM manifest does not cover the verified LA trial set")
    config = ConfigLA()
    for name in ("k-128", "k-256", "k-512", "official"):
        folder = EXPERIMENTS / "la2021-lfcc-gmm" / name
        path = keys / "LA/CM/LFCC-GMM/score.txt" if name == "official" else folder / "scores.txt.gz"
        scores = read_scores(path)
        if len(scores) != len(rows) or not rows.index.isin(scores.index).all():
            raise ValueError(f"Incomplete trial scores for {name}")
        if name != "official" and not rows.index.equals(scores.index):
            raise ValueError(f"Unexpected trial order for {name}")
        trials = rows.loc[rows.subset == "eval"].copy()
        trials["score"] = scores
        metrics = json.loads((folder / "metrics.json").read_text())
        bona = trials.score[trials.label == "bonafide"].to_numpy()
        spoof = trials.score[trials.label == "spoof"].to_numpy()
        eer, threshold = compute_eer(bona, spoof)
        close([len(trials), len(bona), len(spoof), eer * 100, threshold,
               sum(bona <= threshold), sum(spoof > threshold)],
              [metrics[key] for key in ("trials", "bonafide", "spoof", "eer_percent",
                                       "eval_eer_threshold", "false_reject", "false_accept")])
        costs, eers = evaluation_API(str(path), "LA", subset="eval", label_dir=str(keys))
        conditions = pd.read_csv(folder / "conditions.csv", keep_default_na=False).set_index(["attack", "codec"])
        expected_index = pd.MultiIndex.from_product([config.factor_1_list, config.factor_2_list])
        if not conditions.index.equals(expected_index):
            raise ValueError(f"Unexpected attack/codec grid for {name}")
        close(costs.ravel(), conditions.min_tDCF)
        close(eers.ravel() * 100, conditions.eer_percent)
        close(costs[-1, -1], metrics["min_tDCF"])
        if name != "official":
            check_operating_points(folder, int(name.split("-")[1]), trials, metrics)
        print(f"Verified {name}, {len(scores)} scores, EER {eer*100:.5f}%, min t-DCF {costs[-1,-1]:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", type=Path, required=True, help="Directory containing official LA/CM and LA-C012 files under LA/")
    verify(parser.parse_args().keys)
