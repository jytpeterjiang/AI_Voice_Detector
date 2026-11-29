"""Compare sampled Dev scores to sklearn and features freshly extracted from FLAC."""

import json

import numpy as np
from sklearn.mixture import GaussianMixture

import la_small_run as baseline
from .features import extract, normalize
from .verify import result_name


def check_audio(data, results, components, seeds=(42,)):
    rows = baseline.read_protocol(results / "dev.txt")
    groups = sorted({(r.label, r.attack) for r in rows})
    features = json.loads((results / "cache.json").read_text(encoding="utf-8")).get(
        "features", "lfcc-spafe"
    )
    frames = {}
    for label, attack in groups:
        pool = [r.audio_id for r in rows if r.label == label and r.attack == attack]
        for audio_id in (pool[0], pool[len(pool) // 2], pool[-1]):
            path = baseline.audio_folder(data, "dev") / (audio_id + ".flac")
            frames[audio_id] = extract(str(path), features)
    report = {}
    with_seed = list(seeds) != [42]
    for k, seed in ((k, seed) for k in components for seed in seeds):
        folder = results / result_name(k, seed)
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        normalization = summary.get("normalization", "none")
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
            line.split() for line in (folder / "scores.txt").read_text(encoding="utf-8").splitlines()
        )
        errors = []
        for audio_id, x in frames.items():
            x = normalize(x, normalization)
            score = models["bonafide"].score(x) - models["spoof"].score(x)
            errors.append(abs(score - float(scores[audio_id])))
        assert max(errors) < 1e-8
        report[folder.name if with_seed else k] = float(max(errors))
    key = "max_absolute_score_error_by_model" if with_seed else "max_absolute_score_error_by_k"
    (results / "audio-verification.json").write_text(
        json.dumps({"ids": list(frames), key: report}, indent=2), encoding="utf-8", newline="\n"
    )
    print(
        "Fresh audio comparisons",
        len(frames) * len(report),
        "maximum error",
        max(report.values()),
    )
