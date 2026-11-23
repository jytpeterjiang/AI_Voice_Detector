# -*- coding: utf-8 -*-
"""Import-level probe for the Coqui TTS stack (no model load)."""
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("COQUI_TOS_AGREED", "1")

for mod in ("torch", "torchaudio", "librosa", "transformers"):
    try:
        m = __import__(mod)
        print("%-14s %s" % (mod, getattr(m, "__version__", "ok")))
    except Exception as exc:
        print("%-14s MISSING %s: %s" % (mod, type(exc).__name__, exc))

try:
    import TTS
    from TTS.api import TTS as Api
    print("TTS            ", getattr(TTS, "__version__", "?"))
    print("api import      ok")
except Exception as exc:
    import traceback
    traceback.print_exc()

p = os.path.expanduser("~/tts_models/XTTS-v2")
for f in ("config.json", "model.pth", "dvae.pth", "mel_stats.pth",
          "speakers_xtts.pth", "vocab.json"):
    fp = os.path.join(p, f)
    print("  %-18s %s" % (f, os.path.getsize(fp) if os.path.exists(fp) else "MISSING"))
