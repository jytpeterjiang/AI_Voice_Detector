"""Read the original LA mono PCM, accepting only STREAMINFO-verified samples."""
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import wave

import soundfile as sf


def verified_pcm(path):
    data = Path(path).read_bytes()
    if len(data) < 42 or data[:4] != b"fLaC" or data[4] & 127 or data[5:8] != b"\x00\x00\x22":
        raise ValueError(f"Missing FLAC STREAMINFO in {path}")
    audio = int.from_bytes(data[18:26], "big")
    frames = audio & ((1 << 36) - 1)
    fmt = (audio >> 44, ((audio >> 41) & 7) + 1, ((audio >> 36) & 31) + 1)
    digest = data[26:42]
    if fmt != (16000, 1, 16) or not frames or not any(digest):
        raise ValueError(f"Unsupported format or missing PCM checksum in {path}")
    try:
        samples, rate = sf.read(io.BytesIO(data), dtype="int16")
        pcm = samples.astype("<i2", copy=False).tobytes()
        if rate == 16000 and samples.shape == (frames,) and hashlib.md5(pcm).digest() == digest:
            return pcm, "soundfile"
    except sf.LibsndfileError:
        pass
    helper = os.environ.get("LA_FLAC_RECOVER") or shutil.which("la2021_flac_recover")
    if not helper:
        raise RuntimeError("Build scripts/la2021_flac_recover.cpp and set LA_FLAC_RECOVER")
    for group in (1, 4, 8, 16, 65536):
        result = subprocess.run([helper, str(group)], input=data, capture_output=True)
        if result.returncode:
            raise ValueError(f"FLAC recovery failed for {path}: {result.stderr.decode(errors='replace')}")
        pcm = result.stdout
        if len(pcm) == frames * 2 and hashlib.md5(pcm).digest() == digest:
            return pcm, f"predictor-{group}"
    raise ValueError(f"Recovered PCM length or STREAMINFO MD5 mismatch for {path}")


def wav_buffer(pcm):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        out.writeframes(pcm)
    buffer.seek(0)
    return buffer
