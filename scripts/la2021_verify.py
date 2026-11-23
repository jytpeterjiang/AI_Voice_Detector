"""Recompute the archived LA metrics from trial scores and the official full LA keys.

Without --results this checks the archived K grid and official scores. A result folder
<set>/la2021/<name> was scored with the model <set>/results/<name>. --write first
creates its metrics, conditions, errors and verification files from scores.txt.gz.
The set may also lie outside docs/experiments (for example a fresh LCNN run directory);
paths are then recorded relative to the set's parent. A model summary.json with
"classifier": "lcnn" is recorded by classifier and seed instead of K.
"""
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
from eval_wrapper import load_C012_dict
from main import evaluation_API

ARCHIVED = ("k-128", "k-256", "k-512", "official")
OUTPUTS = ("metrics.json", "conditions.csv", "errors.csv.gz", "verification.json")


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


def relative(path):
    """Name of a set/kind/name folder: relative to docs/experiments, else to the set's parent."""
    try:
        return path.relative_to(EXPERIMENTS).as_posix()
    except ValueError:
        return path.relative_to(path.parents[2]).as_posix()


def model_folder(folder):
    if folder.parent == EXPERIMENTS / "la2021-lfcc-gmm":
        return EXPERIMENTS / "la-full-k-grid/results" / folder.name
    return folder.parents[1] / "results" / folder.name


def dev_threshold(model):
    dev_rows = pd.read_csv(model.parent / "dev.txt", sep=" ", header=None, index_col=1)
    dev_scores = read_scores(model / "scores.txt").loc[dev_rows.index]
    bona = dev_scores[dev_rows[4] == "bonafide"].to_numpy()
    spoof = dev_scores[dev_rows[4] == "spoof"].to_numpy()
    if spoof.max() < bona.min():
        return (spoof.max() + bona.min()) / 2, "midpoint between maximum Dev spoof and minimum Dev bonafide"
    _, threshold = compute_eer(bona, spoof)
    return threshold, "2019 Dev threshold minimizing absolute FRR-FAR difference using the official EER convention"


def scan_rates(bona, spoof, c012):
    """EER and normalized min t-DCF from a direct scan over the distinct scores."""
    thresholds = np.unique(np.concatenate([bona, spoof]))
    frr = np.r_[0, np.searchsorted(np.sort(bona), thresholds, side="right") / len(bona)]
    far = np.r_[1, 1 - np.searchsorted(np.sort(spoof), thresholds, side="right") / len(spoof)]
    i = np.argmin(abs(frr - far))
    c0, c1, c2 = (c012[key] for key in ("C0", "C1", "C2"))
    return (frr[i] + far[i]) / 2, ((c0 + c1 * frr + c2 * far) / (c0 + min(c1, c2))).min()


def model_config(model):
    summary = json.loads((model / "summary.json").read_text(encoding="utf-8"))
    if summary.get("classifier", "gmm") != "gmm":
        return {"classifier": summary["classifier"], "seed": summary["seed"],
                "features": summary["features"], "normalization": summary["normalization"]}
    return {"k": summary["k"], "seed": summary["seed"], "features": summary.get("features", "lfcc-spafe"),
            "normalization": summary.get("normalization", "none")}


def write(folder, rows, keys):
    if any((folder / name).exists() for name in OUTPUTS):
        raise ValueError(f"Result files already exist in {folder}")
    model = model_folder(folder)
    path = folder / "scores.txt.gz"
    scores = read_scores(path)
    if not rows.index.equals(scores.index):
        raise ValueError(f"Unexpected trial set or order in {path}")
    trials = rows.loc[rows.subset == "eval"].copy()
    trials["score"] = scores
    bona = trials.score[trials.label == "bonafide"]
    spoof = trials.score[trials.label == "spoof"]
    eer, threshold = compute_eer(bona.to_numpy(), spoof.to_numpy())
    costs, eers = evaluation_API(str(path), "LA", subset="eval", label_dir=str(keys))
    config = ConfigLA()
    index = pd.MultiIndex.from_product([config.factor_1_list, config.factor_2_list], names=["attack", "codec"])
    pd.DataFrame({"eer_percent": eers.ravel() * 100, "min_tDCF": costs.ravel()}, index=index).to_csv(
        folder / "conditions.csv", lineterminator="\n")
    metrics = {
        "trials": len(trials), "bonafide": len(bona), "spoof": len(spoof),
        "eer_percent": eer * 100, "min_tDCF": costs[-1, -1], "eval_eer_threshold": threshold,
        "false_reject": int(sum(bona <= threshold)), "false_accept": int(sum(spoof > threshold)),
        "model_sha256": hashlib.sha256((model / "params.npz").read_bytes()).hexdigest(),
        "model": relative(model), **model_config(model),
    }
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float) + "\n", encoding="utf-8", newline="\n")
    wrong = (trials.score > threshold) != (trials.label == "bonafide")
    trials.loc[wrong, ["attack", "codec", "transmission", "label", "score"]].to_csv(
        folder / "errors.csv.gz", lineterminator="\n", compression={"method": "gzip", "mtime": 0})
    independent = scan_rates(bona.to_numpy(), spoof.to_numpy(), load_C012_dict(keys / "LA/LA-C012-eval.npy")["Pooled"]["Pooled"])
    dev, rule = dev_threshold(model)
    verification = {
        "verified_trial_scores": len(scores), "verified_eval_trials": len(trials),
        "independent_eer_percent": independent[0] * 100, "independent_min_tDCF": independent[1],
        "dev_threshold_rule": rule, "dev_threshold": dev,
        "eval_false_reject_at_dev_threshold": int(sum(bona <= dev)),
        "eval_false_accept_at_dev_threshold": int(sum(spoof > dev)),
        "eval_FRR_percent_at_dev_threshold": 100 * np.mean(bona <= dev),
        "eval_FAR_percent_at_dev_threshold": 100 * np.mean(spoof > dev),
    }
    (folder / "verification.json").write_text(json.dumps(verification, indent=2, default=float) + "\n", encoding="utf-8", newline="\n")


def check_operating_points(folder, trials, metrics):
    model = model_folder(folder)
    threshold, rule = dev_threshold(model)
    verified = json.loads((folder / "verification.json").read_text(encoding="utf-8"))
    close(threshold, verified["dev_threshold"])
    if rule != verified["dev_threshold_rule"]:
        raise ValueError(f"Unexpected Dev threshold rule for {folder}")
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
    check_hash(model / "params.npz", metrics["model_sha256"])
    if "model" in metrics:
        if metrics["model"] != relative(model) or metrics != {**metrics, **model_config(model)}:
            raise ValueError(f"Model metadata mismatch for {folder}")


def protocol(keys):
    # The official evaluator reads the released C012 dictionary with allow_pickle=True.
    check_hash(keys / "LA/LA-C012-eval.npy", "fe0383985d31c3df67c01bd31ab2b6a29d2c085232116fae560aac6f81eb75b1")
    protocol = keys / "LA/CM/trial_metadata.txt"
    check_hash(protocol, "6cc64a94d74c3c749a4ad8f5e377d0f46ed221477cfe3585996d8b550548bba8")
    return pd.read_csv(protocol, sep=" ", index_col="trial_id", names=[
        "speaker", "trial_id", "codec", "transmission", "attack", "label", "trim", "subset"
    ])


def verify(keys, folders):
    rows = protocol(keys)
    directory = EXPERIMENTS / "la2021-lfcc-gmm"
    manifest_path = directory / "pcm-manifest.csv.gz"
    audit = json.loads((directory / "pcm-audit.json").read_text(encoding="utf-8"))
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
    for folder in folders:
        name = folder.name if folder.parent == EXPERIMENTS / "la2021-lfcc-gmm" else relative(folder)
        path = keys / "LA/CM/LFCC-GMM/score.txt" if name == "official" else folder / "scores.txt.gz"
        scores = read_scores(path)
        if len(scores) != len(rows) or not rows.index.isin(scores.index).all():
            raise ValueError(f"Incomplete trial scores for {name}")
        if name != "official" and not rows.index.equals(scores.index):
            raise ValueError(f"Unexpected trial order for {name}")
        trials = rows.loc[rows.subset == "eval"].copy()
        trials["score"] = scores
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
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
            check_operating_points(folder, trials, metrics)
        print(f"Verified {name}, {len(scores)} scores, EER {eer*100:.5f}%, min t-DCF {costs[-1,-1]:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", type=Path, required=True, help="Directory containing official LA/CM and LA-C012 files under LA/")
    parser.add_argument("--results", type=Path, nargs="+", help="2021 result folders, default the archived K grid")
    parser.add_argument("--write", action="store_true", help="Create the metric files of new --results folders")
    args = parser.parse_args()
    if args.write and not args.results:
        parser.error("--write needs --results")
    folders = [p.resolve() for p in args.results] if args.results else [EXPERIMENTS / "la2021-lfcc-gmm" / name for name in ARCHIVED]
    if args.write:
        rows = protocol(args.keys)
        for folder in folders:
            write(folder, rows, args.keys)
    verify(args.keys, folders)
