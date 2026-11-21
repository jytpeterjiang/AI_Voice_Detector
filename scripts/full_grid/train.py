"""Train one full-data LFCC-GMM configuration, recording exact input IDs and times."""

import csv
import json
import time
import warnings
import numpy as np
from sklearn.mixture import GaussianMixture

import la_small_run as baseline
from .backend import evaluate_blocks
from .features import normalize
from .verify import result_name


def inputs(root, group, normalization="none"):
    results = root / "results"
    meta = json.loads((results / "cache.json").read_text())
    with (results / f"{group}-frames.csv").open() as f:
        index = list(csv.DictReader(f))
    x = np.memmap(
        root / "cache" / f"{group}.bin",
        mode="r",
        dtype=np.float64,
        shape=(meta[group]["frames"], 60),
    )
    # Two moment accumulators use the same matrix product as the log density.
    feat = np.zeros((len(x), 128), dtype=np.float64)
    feat[:, 0] = 1
    feat[:, 1:61] = x
    if normalization != "none":
        starts = [int(r["start"]) for r in index] + [len(x)]
        for a in range(0, len(index), 1000):
            b = min(a + 1000, len(index))
            lo, hi = starts[a], starts[b]
            feat[lo:hi, 1:61] = normalize(
                x[lo:hi], normalization, np.array(starts[a:b]) - lo
            )
    np.square(feat[:, 1:61], out=feat[:, 61:121])
    return feat, index


def expectation(feat, params, fit, kernel):
    weights, means, variances = params
    precision = 1 / variances
    coef = np.zeros((len(weights), feat.shape[1]))
    coef[:, 0] = np.log(weights) - 0.5 * (
        np.log(2 * np.pi * variances).sum(axis=1)
        + (means * means * precision).sum(axis=1)
    )
    coef[:, 1:61] = means * precision
    coef[:, 61:121] = -0.5 * precision
    ll = np.empty(len(feat))
    stats = np.empty_like(coef) if fit else None
    evaluate_blocks(feat, coef, ll, stats, kernel)
    assert np.isfinite(ll).all()
    return ll, stats


def check_numeric(feat, params, kernel):
    # Direct Gaussian formula and reference sufficient statistics on real frames.
    from scipy.special import logsumexp

    sample = np.ascontiguousarray(feat[np.linspace(0, len(feat) - 1, 257, dtype=int)])
    x = sample[:, 1:61]
    w, mu, var = params
    columns = [
        np.log(p) - 0.5 * (np.log(2 * np.pi * v).sum() + ((x - m) ** 2 / v).sum(axis=1))
        for p, m, v in zip(w, mu, var)
    ]
    weighted = np.column_stack(columns)
    reference = logsumexp(weighted, axis=1)
    r = np.exp(weighted - reference[:, None])
    actual, stats = expectation(sample, params, True, kernel)
    np.testing.assert_allclose(actual, reference, rtol=1e-11, atol=1e-9)
    direct = np.einsum("nk,nd->kd", r, sample, optimize=False)
    np.testing.assert_allclose(stats, direct, rtol=1e-9, atol=1e-7)
    return float(np.max(abs(actual - reference)))


def train_class(root, k, label, out, kernel, normalization):
    results = root / "results"
    feat, rows = inputs(root, label, normalization)
    fixed = (results / f"init-{label}.txt").read_text().splitlines()
    chosen = rows[::10]
    assert [r["id"] for r in chosen] == fixed
    start = time.perf_counter()
    init = np.concatenate(
        [feat[int(r["start"]) : int(r["stop"]), 1:61] for r in chosen]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("once")
        model = GaussianMixture(
            n_components=k, covariance_type="diag", max_iter=10
        ).fit(init)
    del init
    init_s = time.perf_counter() - start
    params = (model.weights_, model.means_, model.covariances_)
    error_init = check_numeric(feat, params, kernel)
    previous_ll = None
    start = time.perf_counter()
    with (out / f"{label}-em.csv").open("w", buffering=1) as f:
        print("round,mean_frame_ll_before_update,delta", file=f)
        for step in range(1, 501):
            ll, stats = expectation(feat, params, True, kernel)
            avg = float(ll.mean())
            delta = avg - previous_ll if previous_ll is not None else None
            nk = stats[:, 0] + len(rows) * 10 * np.finfo(float).eps
            means = stats[:, 1:61] / nk[:, None]
            var = stats[:, 61:121] / nk[:, None] - means * means + model.reg_covar
            assert (var > 0).all() and np.isfinite(var).all()
            params = (nk / nk.sum(), means, var)
            print(step, avg, delta if delta is not None else "", sep=",", file=f)
            if delta is not None and abs(delta) < model.tol:
                break
            previous_ll = avg
        else:
            raise RuntimeError(f"{label} hit iteration cap")
    em_s = time.perf_counter() - start
    err_final = check_numeric(feat, params, kernel)
    return params, dict(
        updates=step,
        delta=delta,
        mean_ll=avg,
        init_seconds=init_s,
        em_seconds=em_s,
        init_updates=int(model.n_iter_),
        init_converged=bool(model.converged_),
        init_warnings=sorted(set(str(a.message) for a in caught)),
        initial_frame_check_error=error_init,
        final_frame_check_error=err_final,
    )


def run(root, k, kernel, seed=42, normalization="none"):
    results = root / "results"
    meta = json.loads((results / "cache.json").read_text())
    out = results / result_name(k, seed)
    out.mkdir()
    np.random.seed(seed)
    models, details = {}, {}
    for label in ("bonafide", "spoof"):
        models[label], details[label] = train_class(
            root, k, label, out, kernel, normalization
        )
        print(k, seed, label, details[label], flush=True)
    arrays = {
        f"{label}_{key}": value
        for label, params in models.items()
        for key, value in zip(("weights", "means", "variances"), params, strict=True)
    }
    np.savez(out / "params.npz", **arrays)
    feat, rows = inputs(root, "dev", normalization)
    starts = np.array([int(r["start"]) for r in rows])
    lengths = np.array([int(r["stop"]) - int(r["start"]) for r in rows])
    dev_scores = []
    for label in ("bonafide", "spoof"):
        ll, _ = expectation(feat, models[label], False, kernel)
        dev_scores.append(np.add.reduceat(ll, starts) / lengths)
    scores = dev_scores[0] - dev_scores[1]
    bona = np.array([r["label"] == "bonafide" for r in rows])
    assert len(scores) == 24844 and np.isfinite(scores).all()
    eer, threshold = baseline.compute_eer(scores[bona], scores[~bona])
    with (out / "scores.txt").open("w") as f:
        for r, v in zip(rows, scores):
            print(r["id"], repr(float(v)), file=f)
    total = sum(v["init_seconds"] + v["em_seconds"] for v in details.values())
    summary = dict(
        k=k,
        seed=seed,
        features=meta.get("features", "lfcc-spafe"),
        normalization=normalization,
        components_per_class=k,
        backend="accelerate" if kernel else "numpy",
        full_em_tol=0.001,
        covariance="diag",
        reg_covar=1e-6,
        max_init_iter=10,
        init_policy="per-class [::10]",
        dev_trials=len(scores),
        sha256=meta["sha256"],
        stopping=details,
        eer_percent=100 * float(eer),
        threshold=float(threshold),
        training_seconds=total,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("COMPLETE", k, seed, 100 * eer, total, flush=True)
