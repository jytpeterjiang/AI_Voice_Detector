"""Recompute Dev EER from saved scores and verify the stopping round for each class."""

import csv
import hashlib
import json
import math


def result_name(k, seed=42):
    # Seed 42 keeps the archived folder names.
    return f"k-{k}" if seed == 42 else f"k-{k}-seed-{seed}"


def verify(results, components, seeds=(42,), write_table=False):
    meta = json.loads((results / "cache.json").read_text())
    for filename, expected in meta["sha256"].items():
        assert hashlib.sha256((results / filename).read_bytes()).hexdigest() == expected
    dev = [line.split() for line in (results / "dev.txt").read_text().splitlines()]
    train = [line.split() for line in (results / "train.txt").read_text().splitlines()]
    assert len(train) == 25380 and len(dev) == 24844
    assert len({r[1] for r in train + dev}) == len(train) + len(dev)
    assert {r[0] for r in train}.isdisjoint({r[0] for r in dev})
    ids = [r[1] for r in dev]
    labels = [r[-1] == "bonafide" for r in dev]
    nreal = sum(labels)
    nfake = len(dev) - nreal
    assert (nreal, nfake) == (2548, 22296)
    for label, expected_count in (("bonafide", 258), ("spoof", 2280)):
        selected = [r[1] for r in train if r[-1] == label][::10]
        assert len(selected) == expected_count
        assert selected == (results / f"init-{label}.txt").read_text().splitlines()

    table = []
    with_seed = list(seeds) != [42]
    for k, seed in ((k, seed) for k in components for seed in seeds):
        folder = results / result_name(k, seed)
        run = json.loads((folder / "summary.json").read_text())
        assert run["k"] == k and run["seed"] == seed and run["dev_trials"] == len(ids)
        assert run["sha256"] == meta["sha256"]
        assert run.get("features", "lfcc-spafe") == meta.get("features", "lfcc-spafe")
        pairs = [
            line.split() for line in (folder / "scores.txt").read_text().splitlines()
        ]
        assert [p[0] for p in pairs] == ids
        values = [float(p[1]) for p in pairs]
        assert all(map(math.isfinite, values))
        ordered = sorted(zip(values, labels), key=lambda item: (item[0], not item[1]))
        missed, accepted = 0, nfake
        gap, eer = 1.0, 0.5
        counts = (0, nfake)
        for value, real in ordered:
            missed += real
            accepted -= not real
            frr, far = missed / nreal, accepted / nfake
            if abs(frr - far) < gap:
                gap, eer = abs(frr - far), (frr + far) / 2
                counts = (missed, accepted)
        assert abs(eer * 100 - run["eer_percent"]) < 1e-10
        row = {
            "K": k,
            **({"seed": seed} if with_seed else {}),
            "dev_utterances": len(values),
            "dev_eer_percent": eer * 100,
            "false_rejections_at_eer": counts[0],
            "false_acceptances_at_eer": counts[1],
            "minimum_bonafide_score": min(v for v, real in ordered if real),
            "maximum_spoof_score": max(v for v, real in ordered if not real),
        }
        if eer == 0:
            assert row["minimum_bonafide_score"] > row["maximum_spoof_score"]
        for label in ("bonafide", "spoof"):
            detail = run["stopping"][label]
            with (folder / f"{label}-em.csv").open() as stream:
                rounds = list(csv.DictReader(stream))
            likelihoods = [float(r["mean_frame_ll_before_update"]) for r in rounds]
            deltas = [b - a for a, b in zip(likelihoods, likelihoods[1:])]
            assert all(math.isfinite(v) for v in likelihoods)
            assert all(abs(d) >= run["full_em_tol"] for d in deltas[:-1])
            assert 0 <= deltas[-1] < run["full_em_tol"]
            assert len(rounds) == detail["updates"]
            row[f"{label}_em_rounds"] = len(rounds)
            row[f"{label}_init_seconds"] = detail["init_seconds"]
            row[f"{label}_em_seconds"] = detail["em_seconds"]
        assert math.isclose(
            sum(v for name, v in row.items() if name.endswith("_seconds")),
            run["training_seconds"],
        )
        row["training_seconds"] = run["training_seconds"]
        table.append(row)
    if write_table:
        with (results / "comparison.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=table[0].keys())
            writer.writeheader()
            writer.writerows(table)
    else:
        with (results / "comparison.csv").open() as stream:
            reported = {
                (int(row["K"]), int(row.get("seed", 42))): row
                for row in csv.DictReader(stream)
            }
        for row in table:
            saved = reported[row["K"], row.get("seed", 42)]
            assert all(float(saved[key]) == value for key, value in row.items())
    print(
        "Verified",
        len(table),
        "model pairs and",
        len(table) * len(ids),
        "utterance scores",
    )
    for row in table:
        print(
            row["K"],
            row.get("seed", 42),
            row["dev_eer_percent"],
            row["bonafide_em_rounds"],
            row["spoof_em_rounds"],
            row["training_seconds"],
        )
