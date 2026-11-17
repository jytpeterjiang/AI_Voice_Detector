"""Small LA GMM experiment: generated self-check or a real 2019 train/dev subset."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
from pathlib import Path
import pickle
import random
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ASVspoof_2021/ASVspoof 2021 Baseline CM & Evaluation Package"
LABELS = ("bonafide", "spoof")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="generate toy audio, not speech")
    mode.add_argument("--data-root", type=Path, help="directory containing ASVspoof2019_LA_* folders")
    cli.add_argument("--features", choices=("lfcc", "cqcc"), default="lfcc")
    cli.add_argument("--train-per-class", type=positive_int, default=20)
    cli.add_argument("--dev-per-class", type=positive_int, default=10)
    cli.add_argument("--components", type=positive_int, default=2)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--output", type=Path, required=True, help="new run directory; never overwritten")
    return cli


def load_module(path, name):
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def read_protocol(path):
    rows, seen = [], set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5 or fields[4] not in LABELS:
            raise ValueError(f"Invalid five-column labelled protocol: {path}:{line_number}")
        speaker, utterance, _, attack, label = fields
        if not re.fullmatch(r"[A-Za-z0-9_-]+", utterance) or utterance in seen:
            raise ValueError(f"Invalid or duplicate utterance ID: {utterance}")
        seen.add(utterance)
        rows.append(dict(speaker=speaker, id=utterance, attack=attack, label=label))
    return rows


def select_rows(rows, count, seed):
    rng = random.Random(seed)
    selected = []
    for label in LABELS:
        candidates = sorted((row for row in rows if row["label"] == label), key=lambda row: row["id"])
        if len(candidates) < count:
            raise ValueError(f"Need {count} {label} utterances, found {len(candidates)}")
        selected.extend(rng.sample(candidates, count))
    return selected


def check_disjoint(train, dev):
    for key in ("id", "speaker"):
        overlap = {row[key] for row in train} & {row[key] for row in dev}
        if overlap:
            raise ValueError(f"Train/dev {key} overlap: {sorted(overlap)[:3]}")


def synthetic_data(root, train_count, dev_count, seed):
    """Create separate train/dev signals under the normal LA directory layout."""
    rng = np.random.default_rng(seed)
    protocol_dir = root / "ASVspoof2019_LA_cm_protocols"
    protocol_dir.mkdir(parents=True)
    for split, count in (("train", train_count), ("dev", dev_count)):
        folder = root / f"ASVspoof2019_LA_{split}" / "flac"
        folder.mkdir(parents=True)
        rows = []
        for label in LABELS:
            for index in range(count):
                utterance = f"toy_{split}_{label}_{index:04d}"
                frequency = rng.uniform(150, 300) if label == "bonafide" else rng.uniform(850, 1250)
                t = np.arange(16000) / 16000
                signal = 0.3 * np.sin(2 * np.pi * frequency * t + rng.uniform(0, 2 * np.pi))
                signal += 0.02 * rng.standard_normal(len(t))
                sf.write(folder / f"{utterance}.flac", signal, 16000)
                rows.append(f"toy_{split}_speaker {utterance} - - {label}")
        suffix = "trn" if split == "train" else "trl"
        (protocol_dir / f"ASVspoof2019.LA.cm.{split}.{suffix}.txt").write_text(
            "\n".join(rows) + "\n", encoding="utf-8")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect_audio(rows, folder, split):
    inspected = []
    for row in rows:
        path = (folder / (row["id"] + ".flac")).resolve()
        info = sf.info(path)
        if info.samplerate != 16000 or info.channels != 1 or info.frames < 1600:
            raise ValueError(f"Expected >=0.1 s, 16 kHz mono audio: {path}")
        inspected.append(dict(row, split=split, path=str(path), sha256=checksum(path),
                              seconds=info.duration, samples=info.frames))
    return inspected


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@contextmanager
def working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def run(args):
    started = time.monotonic()
    if not 0 <= args.seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    handler = logging.FileHandler(output / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger = logging.getLogger()
    old_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        write_json(output / "status.json", {"status": "running"})
        root = output / "synthetic-data" if args.synthetic else args.data_root.resolve()
        if args.synthetic:
            synthetic_data(root, args.train_per_class, args.dev_per_class, args.seed)
        selected, protocols, audio_dirs = {}, {}, {}
        all_rows = {}
        for split, count, suffix in (("train", args.train_per_class, "trn"),
                                      ("dev", args.dev_per_class, "trl")):
            protocol = root / "ASVspoof2019_LA_cm_protocols" / f"ASVspoof2019.LA.cm.{split}.{suffix}.txt"
            all_rows[split] = read_protocol(protocol)
            selected[split] = select_rows(all_rows[split], count, args.seed)
            audio_dirs[split] = root / f"ASVspoof2019_LA_{split}" / "flac"
            protocols[split] = {"path": str(protocol), "sha256": checksum(protocol)}
        # Check the full protocol partitions, not just a lucky disjoint sample.
        check_disjoint(all_rows["train"], all_rows["dev"])
        manifest = sum((inspect_audio(selected[split], audio_dirs[split], split)
                        for split in ("train", "dev")), [])
        hashes = {row["sha256"] for row in manifest if row["split"] == "train"}
        if hashes & {row["sha256"] for row in manifest if row["split"] == "dev"}:
            raise ValueError("Identical audio files occur in both train and dev")
        write_json(output / "manifest.json", manifest)
        for split in ("train", "dev"):
            (output / f"{split}.txt").write_text("".join(
                f"{row['speaker']} {row['id']} - {row['attack']} {row['label']}\n"
                for row in selected[split]), encoding="utf-8")
        module_path = BASE / f"LA/Baseline-{args.features.upper()}-GMM/python/gmm.py"
        gmm = load_module(module_path, f"smoke_{args.features}")
        metric_module = load_module(BASE / "eval-package/eval_metrics.py", "smoke_metrics")
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        config = dict(features=args.features, mode="synthetic" if args.synthetic else "asvspoof2019-la",
                      seed=args.seed, components=args.components, train_per_class=args.train_per_class,
                      dev_per_class=args.dev_per_class, init_only=False, track="LA",
                      protocols=protocols, feature_source_sha256=checksum(module_path),
                      git_commit=revision.stdout.strip() if revision.returncode == 0 else None,
                      python=sys.version, packages={name: importlib.metadata.version(name) for name in
                          ("numpy", "scipy", "scikit-learn", "spafe", "soundfile", "pandas", "h5py")},
                      cqcc_parameters=getattr(gmm, "CQCC_CONFIG", None))
        write_json(output / "config.json", config)
        with working_directory(output):
            np.random.seed(args.seed)
            models = {}
            for label, key in (("bonafide", "bona"), ("spoof", "spoof")):
                model = gmm.train_gmm(label, args.features, [str(output / "train.txt")],
                                      [str(audio_dirs["train"]) + os.sep], ".flac",
                                      "training.pkl", args.components, init_only=False)
                models[key] = model._get_parameters()  # Save final EM result, not the init checkpoint.
            model_file = output / "model.pkl"
            model_file.write_bytes(pickle.dumps(models))
            gmm.scoring(str(output / "scores.txt"), str(model_file), args.features,
                        str(output / "dev.txt"), str(audio_dirs["dev"]) + os.sep,
                        ".flac", features_cached=False)
        scores = pd.read_csv(output / "scores.txt", sep=" ", header=None, names=["id", "score"])
        if scores["id"].tolist() != [row["id"] for row in selected["dev"]]:
            raise ValueError("Score IDs do not match the selected dev protocol")
        values = scores["score"].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError("Non-finite dev scores")
        labels = np.array([row["label"] for row in selected["dev"]])
        eer, threshold = metric_module.compute_eer(values[labels == "bonafide"], values[labels == "spoof"])
        metrics = dict(eer_fraction=float(eer), eer_percent=float(eer * 100),
                       dev_eer_threshold=float(threshold), scored=len(scores),
                       elapsed_seconds=time.monotonic() - started,
                       interpretation="Toy signal self-check; not detection performance" if args.synthetic
                       else "Small development subset only; not final evaluation performance")
        write_json(output / "metrics.json", metrics)
        write_json(output / "status.json", {"status": "complete"})
        print(json.dumps({"output": str(output), **metrics}, ensure_ascii=False))
    except Exception as error:
        logger.exception("Smoke pipeline failed")
        write_json(output / "status.json", {"status": "failed", "error": str(error)})
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(old_level)


if __name__ == "__main__":
    run(parser().parse_args())
