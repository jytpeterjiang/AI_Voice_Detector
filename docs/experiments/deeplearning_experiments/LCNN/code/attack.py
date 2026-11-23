# -*- coding: utf-8 -*-
"""S3: synthesise the four-tier attack ladder with XTTS-v2 (zero-shot cloning).

A  generic XTTS speaker, no cloning         (easiest to detect, expected)
B  zero-shot clone of a dev speaker          (same speaker, unseen generator)
C  B + 8 kHz round trip + MP3 encode/decode  (telephony / codec channel)
D  C + background music                      (real-world distribution shift)

Texts are fixed generic sentences, never the transcript of the cloned
utterance -- otherwise a detector could win on content mismatch instead of
acoustics.

    python attack.py --out ~/exp/audio_df/02_data/attacks
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asvlib as L  # noqa: E402
import train as T  # noqa: E402

TEXTS = [
    "The meeting has been moved to Thursday afternoon.",
    "Please confirm the delivery address before Friday.",
    "I think we should review the numbers one more time.",
    "She said the train would arrive around seven in the evening.",
    "Could you send me the report by the end of the day?",
    "The weather this weekend is supposed to be much warmer.",
    "We need a decision before the contract expires.",
    "He has been working on this project since last summer.",
    "The restaurant on the corner is finally open again.",
    "Let me know if you need anything else from my side.",
    "Our flight was delayed because of the storm.",
    "I will call you back as soon as I finish this call.",
    "The new policy takes effect at the beginning of next month.",
    "They are still waiting for approval from the committee.",
    "Can you explain how this part of the system works?",
    "The results were better than anyone had expected.",
    "I have already sent the documents to the legal team.",
    "We should probably leave a bit earlier tomorrow.",
    "That sounds like a reasonable plan to me.",
    "Thank you for taking the time to speak with us.",
]


def mp3_roundtrip(wav, sr, tmp):
    sf.write(tmp, wav, sr, format="MP3", subtype="MPEG_LAYER_III")
    out, sr2 = sf.read(tmp, dtype="float32", always_2d=False)
    return out, sr2


def to_8k_roundtrip(wav, sr):
    g = np.gcd(8000, sr)
    down = resample_poly(wav, 8000 // g, sr // g)
    return resample_poly(down, sr // g, 8000 // g).astype(np.float32)


def music_bed(n, sr, rng):
    """Cheap harmonic chord bed, no external asset needed."""
    t = np.arange(n) / sr
    roots = [220.0, 196.0, 174.6, 196.0]
    seg = max(1, n // len(roots))
    out = np.zeros(n, dtype=np.float32)
    for i, f0 in enumerate(roots):
        s = i * seg
        e = min(n, s + seg)
        tt = t[s:e] - t[s]
        env = np.minimum(1.0, np.minimum(tt / 0.05, (tt[-1] - tt) / 0.05)) if e - s > 1 else 1.0
        chord = (np.sin(2 * np.pi * f0 * tt) + 0.5 * np.sin(2 * np.pi * f0 * 1.5 * tt)
                 + 0.33 * np.sin(2 * np.pi * f0 * 2.0 * tt))
        out[s:e] = (chord * env).astype(np.float32)
    out += 0.05 * rng.standard_normal(n).astype(np.float32)
    return out / (np.abs(out).max() + 1e-8)


def mix_at_snr(sig, noise, snr_db):
    p_s = np.mean(sig ** 2) + 1e-12
    p_n = np.mean(noise ** 2) + 1e-12
    g = np.sqrt(p_s / (p_n * 10 ** (snr_db / 10)))
    return (sig + g * noise).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/exp/audio_df/02_data/attacks"))
    ap.add_argument("--speakers", type=int, default=3)
    ap.add_argument("--n-text", type=int, default=20)
    ap.add_argument("--n-real", type=int, default=60, help="real utts used as the negative class")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import torch
    from TTS.api import TTS

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    os.makedirs(args.out, exist_ok=True)
    sr = L.SR

    raw, lab, names = T.load_rows("dev")
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(os.path.join(T.DATA, T.SPLIT_FILE["dev"]))
    spk = []
    for b in pf.iter_batches(batch_size=4096, columns=["speaker_id"]):
        spk.extend(b.column("speaker_id").to_pylist())
    spk = np.asarray(spk)

    bona_idx = np.where(lab == 0)[0]
    uniq = sorted(set(spk[bona_idx].tolist()))
    rng = np.random.default_rng(7)
    # speakers must have several bona fide utterances in dev
    counts = {s: int((spk[bona_idx] == s).sum()) for s in uniq}
    pick = [s for s in uniq if counts[s] >= 6]
    rng.shuffle(pick)
    ref_speakers = pick[:args.speakers]
    print("reference speakers:", ref_speakers, flush=True)

    # real negative pool: bona fide utts NOT used as references
    real_pool = []
    for s in ref_speakers:
        idx = bona_idx[spk[bona_idx] == s]
        real_pool.extend(idx[1:])                    # skip the first = reference
    real_pool = real_pool[:args.n_real]

    manifest = []
    local = os.path.expanduser("~/tts_models/XTTS-v2")
    print("loading XTTS-v2 ...", flush=True)
    if os.path.exists(os.path.join(local, "model.pth")):
        print("using local weights:", local, flush=True)
        tts = TTS(model_path=os.path.join(local, "model.pth"),
                  config_path=os.path.join(local, "config.json")).to(device)
    else:
        print("falling back to hub download via HF_ENDPOINT", flush=True)
        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

    def save(wav, variant, tag):
        p = os.path.join(args.out, "%s_%s.wav" % (variant, tag))
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        sf.write(p, wav, sr)
        return p

    n_text = min(args.n_text, len(TEXTS))
    builtin = tts.speakers[0] if getattr(tts, "speakers", None) else "Claribel Dervla"
    print("builtin speaker:", builtin, flush=True)

    # ---- A: generic voice, no cloning
    for i in range(n_text):
        w = tts.tts(text=TEXTS[i], speaker=builtin, language="en")
        p = save(w, "A", "%02d" % i)
        manifest.append({"path": p, "label": 1, "variant": "A", "speaker": "builtin", "text": TEXTS[i]})
        if i % 5 == 0:
            print("  A %d/%d" % (i + 1, n_text), flush=True)

    # ---- B/C/D: zero-shot clone of each reference speaker
    for s in ref_speakers:
        idx = bona_idx[spk[bona_idx] == s][:1]
        ref = raw[int(idx[0])]
        ref_wav = L.decode_audio(ref)
        ref_path = os.path.join(args.out, "ref_%s.wav" % s)
        sf.write(ref_path, ref_wav, sr)
        for i in range(n_text):
            w = tts.tts(text=TEXTS[i], speaker_wav=ref_path, language="en")
            w = np.asarray(w, dtype=np.float32)
            pB = save(w, "B", "%s_%02d" % (s, i))
            manifest.append({"path": pB, "label": 1, "variant": "B", "speaker": s, "text": TEXTS[i]})

            w8 = to_8k_roundtrip(w, sr)
            tmp = os.path.join(args.out, ".tmp.mp3")
            wm, srm = mp3_roundtrip(w8, sr, tmp)
            pC = save(wm, "C", "%s_%02d" % (s, i))
            manifest.append({"path": pC, "label": 1, "variant": "C", "speaker": s, "text": TEXTS[i]})

            bed = music_bed(len(wm), srm, rng)
            wd = mix_at_snr(wm, bed, 10.0)
            pD = save(wd, "D", "%s_%02d" % (s, i))
            manifest.append({"path": pD, "label": 1, "variant": "D", "speaker": s, "text": TEXTS[i]})
            if i % 5 == 0:
                print("  %s %d/%d" % (s, i + 1, n_text), flush=True)

    # ---- real class: held-out bona fide utterances from the EVAL split.
    # dev is used for checkpoint selection, so it would bias the negative class.
    raw_ev, lab_ev, _ = T.load_rows("eval")
    ev_bona = np.where(lab_ev == 0)[0]
    sel = rng.choice(ev_bona, size=min(args.n_real, len(ev_bona)), replace=False)
    for j, i in enumerate(sel):
        w = L.decode_audio(raw_ev[int(i)])
        p = save(w, "REAL", "%03d" % j)
        manifest.append({"path": p, "label": 0, "variant": "REAL", "speaker": "eval", "text": ""})
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    n_fake = sum(1 for m in manifest if m["label"] == 1)
    print("done: %d fake, %d real -> %s" % (n_fake, len(manifest) - n_fake, args.out), flush=True)


if __name__ == "__main__":
    main()
