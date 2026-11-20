"""Compare sampled Dev scores to sklearn and features freshly extracted from FLAC."""

import json

import numpy as np
from sklearn.mixture import GaussianMixture

import la_small_run as baseline


def check_audio(data, results, components):
    rows = baseline.read_protocol(results / "dev.txt")
    groups = sorted({(r.label, r.attack) for r in rows})
    frames = {}
    for label, attack in groups:
        pool = [r.audio_id for r in rows if r.label == label and r.attack == attack]
        for audio_id in (pool[0], pool[len(pool) // 2], pool[-1]):
            path = baseline.audio_folder(data, "dev") / (audio_id + ".flac")
            frames[audio_id] = baseline.gmm.extract_lfcc(str(path)).T
    report = {}
    for k in components:
        folder = results / f"k-{k}"
        models = {}
        for label in ("bonafide", "spoof"):
            with np.load(folder / "params.npz", allow_pickle=False) as arrays:
                w, mu, var = [
                    arrays[f"{label}_{key}"]
                    for key in ("weights", "means", "variances")
                ]
            model = GaussianMixture(n_components=k, covariance_type="diag")
            model.weights_, model.means_, model.covariances_ = w, mu, var
            model.precisions_cholesky_ = 1 / np.sqrt(var)
            models[label] = model
        scores = dict(
            line.split() for line in (folder / "scores.txt").read_text().splitlines()
        )
        errors = []
        for audio_id, x in frames.items():
            score = models["bonafide"].score(x) - models["spoof"].score(x)
            errors.append(abs(score - float(scores[audio_id])))
        assert max(errors) < 1e-8
        report[k] = float(max(errors))
    (results / "audio-verification.json").write_text(
        json.dumps(
            {"ids": list(frames), "max_absolute_score_error_by_k": report}, indent=2
        )
    )
    print(
        "Fresh audio comparisons",
        len(frames) * len(report),
        "maximum error",
        max(report.values()),
    )
