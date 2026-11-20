import hashlib
import os
from pathlib import Path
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
