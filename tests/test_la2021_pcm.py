import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import la2021_pcm


@pytest.fixture
def mono_flac(tmp_path):
    path = tmp_path / "speech.flac"
    signal = np.array([0, 301, -32768, -17, 32767, 0] * 128, dtype="<i2")
    sf.write(path, signal, 16000, subtype="PCM_16")
    return path, signal.tobytes()


def test_pcm_matches_streaminfo_and_survives_wav_export(mono_flac):
    path, original = mono_flac
    pcm, route = la2021_pcm.verified_pcm(path)
    assert route == "soundfile"
    assert hashlib.md5(pcm).digest() == path.read_bytes()[26:42]
    decoded, rate = sf.read(la2021_pcm.wav_buffer(pcm), dtype="int16")
    assert rate == 16000
    assert decoded.astype("<i2").tobytes() == pcm == original


def test_matching_decoders_cannot_override_pcm_checksum(mono_flac, monkeypatch):
    path, original = mono_flac
    # All decoders return exactly the same length and samples but the stored
    # fingerprint differs. No candidate can be passed to the feature extractor.
    data = bytearray(path.read_bytes())
    data[26] ^= 1
    path.write_bytes(data)
    monkeypatch.setenv("LA_FLAC_RECOVER", "test-helper")
    result = SimpleNamespace(returncode=0, stdout=original, stderr=b"")
    monkeypatch.setattr(la2021_pcm.subprocess, "run", lambda *a, **kw: result)
    with pytest.raises(ValueError, match="MD5 mismatch"):
        la2021_pcm.verified_pcm(path)


def test_predictor_8_recovers_lpc_tail(tmp_path, monkeypatch):
    # Single 16-sample LPC frame. The prediction is half the previous sample.
    # Samples 1 and 8 reconstruct to +32768. Sample 2 needs wrapped history
    # (-32768), while sample 9 needs full-width history (+32768).
    flac = tmp_path / "lpc-tail.flac"
    flac.write_bytes(bytes.fromhex(
        "664c6143 80000022 00100010 000030000030 03e800f000000010"
        "620239c120855ec2b6c8193dbb76f218"
        "fff86508000fd840000010a07c500000"
        "00000000000000000000000020400000"
        "00000000000000000000000000009b7e"
    ))
    expected = np.array([
        0, -32768, -16384, -8192, -4096, -2048, -1024, -512,
        -32768, 16384, 8192, 4096, 2048, 1024, 512, 256,
    ], dtype="<i2").tobytes()

    source = Path(la2021_pcm.__file__).with_name("la2021_flac_recover.cpp")
    helper = tmp_path / ("recover.exe" if os.name == "nt" else "recover")
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler:
        subprocess.run([compiler, "-std=c++17", source, "-o", helper], check=True)
    elif os.name == "nt" and shutil.which("cl"):
        subprocess.run(["cl", "/std:c++17", "/EHsc", source, f"/Fe:{helper}"],
                       cwd=tmp_path, check=True)
    else:
        pytest.fail("The FLAC recovery regression test requires a C++17 compiler")
    monkeypatch.setenv("LA_FLAC_RECOVER", str(helper))

    pcm, route = la2021_pcm.verified_pcm(flac)
    assert route == "predictor-8"
    assert pcm == expected
    assert hashlib.md5(pcm).hexdigest() == "620239c120855ec2b6c8193dbb76f218"


@pytest.mark.skipif(not os.environ.get("LA2021_FLAC_DIR"), reason="requires original LA evaluation FLACs")
@pytest.mark.parametrize(("trial", "digest"), [
    ("LA_E_5035912", "7fff682f85882b581ed1d4ea7993f427"),
    ("LA_E_1667136", "3c95765c7fbdda928bbb93709a11fb71"),
    ("LA_E_9610841", "45b42c35f5065b64e937c8e5073a7fc2"),
    ("LA_E_1667887", "8f0eedc02e36ab5c041d2afbf85b0b53"),
])
def test_released_pcm_including_lpc_frame_tail(trial, digest):
    path = Path(os.environ["LA2021_FLAC_DIR"]) / (trial + ".flac")
    pcm, _ = la2021_pcm.verified_pcm(path)
    assert hashlib.md5(pcm).hexdigest() == digest
