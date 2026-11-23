"""Score the 181,566 ASVspoof 2021 LA FLACs with an archived 2019 LA GMM pair.

Build la2021_flac_recover.cpp and set LA_FLAC_RECOVER to the executable.
Input --keys is the official extracted keys directory containing LA/.
--k selects a model of the original K grid. --model selects any folder written by
la_full_grid.py train; its summary.json fixes the LFCC front end and normalisation.
"""
import argparse
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from sklearn.mixture import GaussianMixture

from full_grid.features import extract, normalize
from la2021_pcm import verified_pcm, wav_buffer

EXPERIMENTS = Path(__file__).resolve().parents[1] / "docs/experiments"
MODELS = []
CONFIG = {}


def load_models(k, folder=None):
    if folder is None:
        folder = EXPERIMENTS / f"la-full-k-grid/results/k-{k}"
        metrics = EXPERIMENTS / f"la2021-lfcc-gmm/k-{k}/metrics.json"
        if hashlib.sha256((folder / "params.npz").read_bytes()).hexdigest() != json.loads(metrics.read_text(encoding="utf-8"))["model_sha256"]:
            raise ValueError(f"Frozen model hash mismatch for K={k}")
    summary = json.loads((Path(folder) / "summary.json").read_text(encoding="utf-8"))
    k = summary["k"]
    CONFIG.update(features=summary.get("features", "lfcc-spafe"),
                  normalization=summary.get("normalization", "none"))
    MODELS.clear()
    with np.load(Path(folder) / "params.npz", allow_pickle=False) as arrays:
        for label in ("bonafide", "spoof"):
            model = GaussianMixture(n_components=k, covariance_type="diag")
            model.weights_ = arrays[f"{label}_weights"]
            model.means_ = arrays[f"{label}_means"]
            model.covariances_ = arrays[f"{label}_variances"]
            model.precisions_cholesky_ = 1 / np.sqrt(model.covariances_)
            MODELS.append(model)


def score(path):
    pcm, _ = verified_pcm(path)
    frames = normalize(extract(wav_buffer(pcm), CONFIG["features"]), CONFIG["normalization"])
    value = MODELS[0].score(frames) - MODELS[1].score(frames)
    if not np.isfinite(value):
        raise ValueError(f"Invalid score for {path}")
    return path.stem, float(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--k", type=int, choices=(128, 256, 512))
    model.add_argument("--model", type=Path, help="Folder with params.npz and summary.json")
    parser.add_argument("--audio-dir", type=Path, required=True, help="Directory containing the FLACs")
    parser.add_argument("--keys", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New gzip-compressed score file")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Supply a new output path and a positive worker count.")
    protocol = args.keys / "LA/CM/trial_metadata.txt"
    ids = [line.split()[1] for line in protocol.read_text(encoding="utf-8").splitlines()]
    audio = {p.stem for p in args.audio_dir.glob("*.flac")}
    if len(ids) != 181566 or len(audio) != len(ids) or set(ids) != audio:
        raise ValueError("Incomplete or mismatched LA protocol and audio")
    load_models(args.k, args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        pending = Path(temp) / "scores.txt.gz"
        paths = (args.audio_dir / (trial + ".flac") for trial in ids)
        with multiprocessing.get_context("spawn").Pool(
            args.workers, initializer=load_models, initargs=(args.k, args.model)
        ) as pool, gzip.open(pending, "wt", encoding="ascii", newline="\n") as out:
            for trial, value in pool.imap(score, paths, chunksize=16):
                out.write(f"{trial} {value:.17g}\n")
        pending.replace(args.output)


if __name__ == "__main__":
    main()
