"""Run the ASVspoof 2019 LA small LFCC-GMM experiment one stage at a time."""
import argparse
from collections import defaultdict, deque
from contextlib import chdir
import json
import os
from pathlib import Path
import pickle
import random
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ASVspoof_2021/ASVspoof 2021 Baseline CM & Evaluation Package"
sys.path[:0] = [str(BASE / "LA/Baseline-LFCC-GMM/python"), str(BASE / "eval-package")]
import gmm
from eval_metrics import compute_eer

ATTACKS = ("A01", "A02", "A03", "A04", "A05", "A06")
SEED = 42
COMPONENTS = 2  # Default for the small run. The full LA baseline uses 512.
TRAIN_PER_ATTACK = 10  # 12 * TRAIN_PER_ATTACK training files: A01-A06 plus bonafide.
DEV_PER_ATTACK = 5  # 12 * DEV_PER_ATTACK development files.


class Trial(NamedTuple):
    speaker: str
    audio_id: str
    placeholder: str
    attack: str
    label: str


def read_protocol(path):
    rows = []
    ids = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{path}:{number}: expected five protocol fields")
        row = Trial(*fields)
        if (row.label, row.attack) != ("bonafide", "-") and not (
            row.label == "spoof" and row.attack in ATTACKS
        ):
            raise ValueError(f"{path}:{number}: unexpected label or attack {row}")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", row.audio_id) or row.audio_id in ids:
            raise ValueError(f"{path}:{number}: invalid or duplicate ID {row.audio_id}")
        ids.add(row.audio_id)
        rows.append(row)
    return rows


def sample(rows, per_attack, rng):
    groups = defaultdict(lambda: defaultdict(list))
    for row in sorted(rows, key=lambda row: row.audio_id):
        groups[row.attack][row.speaker].append(row)

    selected = []
    for attack in ("-", *ATTACKS):
        by_speaker = groups[attack]
        speakers = sorted(by_speaker)
        rng.shuffle(speakers)
        for speaker in speakers:
            rng.shuffle(by_speaker[speaker])
        active = deque(speakers)
        quota = per_attack * len(ATTACKS) if attack == "-" else per_attack
        for _ in range(quota):
            if not active:
                raise ValueError(f"Insufficient audio for group {attack}, need {quota}")
            speaker = active.popleft()
            selected.append(by_speaker[speaker].pop())
            if by_speaker[speaker]:
                active.append(speaker)
    rng.shuffle(selected)
    return selected


def audio_folder(root, split):
    return root / f"ASVspoof2019_LA_{split}" / "flac"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(root, run, out, options):
    protocol_dir = root / "ASVspoof2019_LA_cm_protocols"
    train = read_protocol(protocol_dir / "ASVspoof2019.LA.cm.train.trn.txt")
    dev = read_protocol(protocol_dir / "ASVspoof2019.LA.cm.dev.trl.txt")
    for field in ("audio_id", "speaker"):
        overlap = {getattr(row, field) for row in train} & {getattr(row, field) for row in dev}
        if overlap:
            raise ValueError(f"Train/dev {field} overlap: {min(overlap)}")

    rng = random.Random(SEED)
    quotas = {"train": options.train_per_attack, "dev": options.dev_per_attack}
    counts = {}
    for split, rows in (("train", train), ("dev", dev)):
        quota = quotas[split]
        selected = sample(rows, quota, rng)
        counts[split] = len(selected)
        for i, row in enumerate(selected):
            path = audio_folder(root, split) / (row.audio_id + ".flac")
            with sf.SoundFile(path) as audio:
                signal = audio.read(dtype="float32")
                if audio.samplerate != 16000 or audio.channels != 1 or not len(signal) or len(signal) != audio.frames:
                    raise ValueError(f"Expected readable, non-empty 16 kHz mono audio: {path}")
            if split == "train" and i == 0:
                features = gmm.extract_lfcc(str(path))
                if features.shape[0] != 60 or features.shape[1] < 2 or not np.isfinite(features).all():
                    raise ValueError(f"Invalid LFCC preview for {row.audio_id}")
                write_json(out / "feature-example.json", dict(
                    audio_id=row.audio_id, seconds=len(signal) / 16000,
                    shape_coefficients_frames=features.shape, first_two_frames=features[:, :2].T.tolist()))
        (out / f"{split}.txt").write_text("".join(" ".join(row) + "\n" for row in selected), encoding="utf-8")
        print(f"{split}: {len(selected)} audio files checked")
    write_json(out / "sampling.json", dict(seed=SEED, train_per_attack=options.train_per_attack,
                                           dev_per_attack=options.dev_per_attack, files=counts))


def train(root, run, out, options):
    protocol = run / "prepare/train.txt"
    np.random.seed(SEED)  # The baseline uses sklearn's global RNG for initialization.
    params = {}
    with chdir(out):  # Isolate the baseline's relative feature cache and checkpoints.
        for label, key in (("bonafide", "bona"), ("spoof", "spoof")):
            model = gmm.train_gmm(label, "lfcc", [str(protocol)],
                                  [str(audio_folder(root, "train")) + os.sep], ".flac",
                                  "training", options.components, init_only=False)
            params[key] = model._get_parameters()
    with (out / "model.pkl").open("wb") as stream:
        pickle.dump(params, stream)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    write_json(out / "config.json", dict(features="lfcc", components=options.components, seed=SEED,
                                         git_commit=revision.stdout.strip() or None))


def score(root, run, out, options):
    protocol = run / "prepare/dev.txt"
    rows = read_protocol(protocol)
    model_path = run / "train/model.pkl"
    folder = audio_folder(root, "dev")
    gmm.scoring(str(out / "scores.txt"), str(model_path), "lfcc", str(protocol),
                str(folder) + os.sep, ".flac", features_cached=False)
    scores = pd.read_csv(out / "scores.txt", sep=" ", header=None, names=["audio_id", "score"],
                         dtype={"audio_id": str}, float_precision="round_trip")
    if scores.audio_id.tolist() != [row.audio_id for row in rows] or not np.isfinite(scores.score).all():
        raise ValueError("Expected one finite score for each development ID, in protocol order")
    scores["label"] = [row.label for row in rows]
    with model_path.open("rb") as stream:
        params = pickle.load(stream)
    models = {}
    for key in ("bona", "spoof"):
        models[key] = GaussianMixture(covariance_type="diag")
        models[key]._set_parameters(params[key])
    examples = []
    for label in ("bonafide", "spoof"):
        example = scores.loc[scores.label == label].iloc[0]
        frames = gmm.extract_lfcc(str(folder / (example.audio_id + ".flac"))).T
        bona, spoof = (models[key].score(frames) for key in ("bona", "spoof"))
        if not np.isclose(bona - spoof, example.score, rtol=1e-10, atol=1e-10):
            raise ValueError(f"Score verification failed for {example.audio_id}")
        examples.append(dict(audio_id=example.audio_id, label=label, bona_log_likelihood=bona,
                             spoof_log_likelihood=spoof, score=example.score))
    write_json(out / "score-examples.json", examples)
    eer, threshold = compute_eer(scores.score[scores.label == "bonafide"].to_numpy(),
                                 scores.score[scores.label == "spoof"].to_numpy())
    write_json(out / "metrics.json", dict(dev_trials=len(rows), eer_percent=100 * eer, threshold=threshold))
    print(f"{len(rows)} development scores, EER {100 * eer:.2f}%")


def main():
    stages = {"prepare": prepare, "train": train, "score": score}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--data-root", required=True, type=Path, help="directory containing ASVspoof2019_LA_*")
    parser.add_argument("--run-dir", required=True, type=Path, help="shared output directory for the three stages")
    parser.add_argument("--components", type=int, default=COMPONENTS,
                        help=f"Gaussian components per GMM (default: {COMPONENTS}; full LA baseline: 512)")
    parser.add_argument("--train-per-attack", type=int, default=TRAIN_PER_ATTACK,
                        help=f"training files per attack group (default: {TRAIN_PER_ATTACK})")
    parser.add_argument("--dev-per-attack", type=int, default=DEV_PER_ATTACK,
                        help=f"development files per attack group (default: {DEV_PER_ATTACK})")
    args = parser.parse_args()
    for name in ("components", "train_per_attack", "dev_per_attack"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    run = args.run_dir.resolve()
    dest = run / args.stage
    if dest.exists():
        parser.error(f"{dest} already exists; use a new run directory for a fresh experiment")
    run.mkdir(parents=True, exist_ok=True)
    # Publish a stage only after it succeeds. A failed attempt can be retried.
    with TemporaryDirectory(dir=run, prefix=f".{args.stage}-") as temporary:
        out = Path(temporary)
        stages[args.stage](args.data_root.resolve(), run, out, args)
        out.rename(dest)
    print(f"{args.stage} outputs: {dest}")


if __name__ == "__main__":
    main()
