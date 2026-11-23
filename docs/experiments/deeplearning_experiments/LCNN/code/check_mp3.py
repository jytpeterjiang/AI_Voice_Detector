# -*- coding: utf-8 -*-
"""Environment probe: MP3 encode support, torchaudio/tts availability."""
import soundfile as sf

print("libsndfile:", sf.__libsndfile_version__)
fmts = sf.available_formats()
print("formats:", sorted(fmts))
print("MP3 write:", "MP3" in fmts, fmts.get("MP3"))
st = sf.available_subtypes("MP3") if "MP3" in fmts else {}
print("MP3 subtypes:", sorted(st))

for mod in ("TTS", "torch", "torchaudio", "transformers", "lameenc", "librosa"):
    try:
        m = __import__(mod)
        print("%-14s %s" % (mod, getattr(m, "__version__", "ok")))
    except Exception as exc:
        print("%-14s MISSING (%s)" % (mod, type(exc).__name__))
