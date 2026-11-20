"""Score the 181,566 ASVspoof 2021 LA FLACs with an archived 2019 LA GMM pair.

The fallback used in the experiment requires ffmpeg and macOS afconvert on PATH.
Input --keys is the official extracted keys directory containing LA/.
"""
import argparse
import gzip
import hashlib
import io
import json
import multiprocessing
import os
import subprocess
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import soundfile as sf
from sklearn.mixture import GaussianMixture

import la_small_run as baseline

EXPERIMENTS = Path(__file__).resolve().parents[1] / "docs/experiments"
MODELS = []


def load_models(k):
    path = EXPERIMENTS / f"la-full-k-grid/results/k-{k}/params.npz"
    metrics = EXPERIMENTS / f"la2021-lfcc-gmm/k-{k}/metrics.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != json.loads(metrics.read_text())["model_sha256"]:
        raise ValueError(f"Frozen model hash mismatch for K={k}")
    MODELS.clear()
    with np.load(path, allow_pickle=False) as arrays:
        for label in ("bonafide", "spoof"):
            model = GaussianMixture(n_components=k, covariance_type="diag")
            model.weights_ = arrays[f"{label}_weights"]
            model.means_ = arrays[f"{label}_means"]
            model.covariances_ = arrays[f"{label}_variances"]
            model.precisions_cholesky_ = 1 / np.sqrt(model.covariances_)
            MODELS.append(model)


def score(path):
    try:
        frames = baseline.gmm.extract_lfcc(str(path)).T
    except sf.LibsndfileError:
        # Verify decoded samples against the original FLAC STREAMINFO before scoring.
        info = sf.info(path)
        if (info.samplerate, info.channels, info.subtype) != (16000, 1, "PCM_16"):
            raise ValueError(f"Unexpected format: {path}")
        decoded = subprocess.run(
            ["ffmpeg", "-v", "error", "-xerror", "-err_detect", "crccheck+explode", "-i", str(path),
             "-f", "s16le", "pipe:1"], check=True, stdout=subprocess.PIPE
        ).stdout
        with path.open("rb") as original:
            header = original.read(42)
        if (header[:4] != b"fLaC" or (header[4] & 127) != 0
                or len(decoded) != 2 * info.frames):
            raise ValueError(f"Lossless fallback validation failed for {path}")
        proof = "FLAC MD5"
        if hashlib.md5(decoded).digest() != header[26:42]:
            with TemporaryDirectory() as temporary:
                wav = Path(temporary) / "reference.wav"
                subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16",
                                str(path), str(wav)], check=True)
                reference, rate = sf.read(wav, dtype="int16")
                if (rate != 16000 or reference.shape != (info.frames,)
                        or reference.astype("<i2", copy=False).tobytes() != decoded):
                    raise ValueError(f"Independent PCM decoders disagree for {path}")
            proof = "two decoders; embedded MD5 mismatch"
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as out:
            out.setparams((1, 2, info.samplerate, 0, "NONE", "not compressed"))
            out.writeframes(decoded)
        buffer.seek(0)
        frames = baseline.gmm.extract_lfcc(buffer).T
        print(f"PCM fallback ({proof}): {path.stem}", flush=True)
    value = MODELS[0].score(frames) - MODELS[1].score(frames)
    if not np.isfinite(value):
        raise ValueError(f"Invalid score for {path}")
    return path.stem, float(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, required=True, choices=(128, 256, 512))
    parser.add_argument("--audio-dir", type=Path, required=True, help="Directory containing the FLACs")
    parser.add_argument("--keys", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New gzip-compressed score file")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Supply a new output path and a positive worker count.")
    protocol = args.keys / "LA/CM/trial_metadata.txt"
    ids = [line.split()[1] for line in protocol.read_text().splitlines()]
    audio = {p.stem for p in args.audio_dir.glob("*.flac")}
    if len(ids) != 181566 or len(audio) != len(ids) or set(ids) != audio:
        raise ValueError("Incomplete or mismatched LA protocol and audio")
    load_models(args.k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        pending = Path(temp) / "scores.txt.gz"
        paths = (args.audio_dir / (trial + ".flac") for trial in ids)
        with multiprocessing.get_context("spawn").Pool(
            args.workers, initializer=load_models, initargs=(args.k,)
        ) as pool, gzip.open(pending, "wt", encoding="ascii", newline="\n") as out:
            for trial, value in pool.imap(score, paths, chunksize=16):
                out.write(f"{trial} {value:.17g}\n")
        pending.replace(args.output)


if __name__ == "__main__":
    main()
