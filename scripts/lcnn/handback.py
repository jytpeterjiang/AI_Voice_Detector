"""One seed end to end on another machine, collected into a small folder that is handed back.

`la_lcnn.py seed` trains (or skips) the seed exactly as `train`, scores all 181,566 2021 LA
trials exactly as `score --split la2021`, and copies the files that are archived under
docs/experiments/<SET>/ into <run>/handback/<SET>/ (AUGMENTED_SET instead of SET for a
model trained with the codec and mask augmentation). The 2021 metrics are written there with
la2021_verify.py, so their recorded model path already names <SET> and the copied folder
verifies unchanged after it is merged into docs/experiments/. <run>/handback/<name>.json lists
every handed-back file with its size and SHA-256 plus where the seed was trained.
"""

import json
import shutil
from pathlib import Path

from . import data, train as trainer

SET = "la2021-lfcc-4k-cmvn-lcnn"
AUGMENTED_SET = "la2021-lfcc-4k-cmvn-lcnn-codec-mask"  # same, trained with codec copies and masks
PROTOCOLS = ("train.txt", "dev.txt")
MODEL_FILES = ("params.npz", "summary.json", "scores.txt", "history.csv")
LA2021_FILES = ("scores.txt.gz", "metrics.json", "conditions.csv", "errors.csv.gz", "verification.json")
PROVENANCE = ("seed", "device", "os", "python", "torch", "commit", "scripts_modified", "nondeterministic_ops")


def score_la2021(model_folder, cache, keys, output, device):
    """As `la_lcnn.py score --split la2021`: all 2021 trials of cache into a new gzip score file."""
    model, summary = trainer.load_model(model_folder, device)
    group = data.check_2021(data.open_group(cache), data.read_trials_2021(keys))
    scores = trainer.score_group(model, group, summary["frames"], summary["eval_batch_frames"], device)
    data.write_2021_scores(output, group.ids, scores)


def _copy(source, target):
    """Copy a finished file; an existing different copy is an error, never overwritten."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != source.read_bytes():
            raise ValueError(f"{target} differs from {source}; remove the handback folder to rebuild it")
        return
    shutil.copyfile(source, target)


def collect(run_dir, seed, keys, default_recipe, log=print, set_name=SET):
    """Copy a scored seed into <run>/handback/<set_name>/, write and verify its 2021 metrics there.

    set_name is SET for the plain recipe and AUGMENTED_SET for models trained with augmentation.
    """
    import la2021_verify  # pandas and matplotlib; imported by the caller before training too

    run_dir, keys = Path(run_dir), Path(keys)
    name = trainer.model_name(seed)
    root = run_dir / "handback"
    target = (root / set_name).resolve()
    trained = json.loads((run_dir / "results" / name / "summary.json").read_text(encoding="utf-8"))
    if ("augment" in trained) != (set_name == AUGMENTED_SET):
        raise ValueError(f"{name}: augmentation {trained.get('augment')} does not belong in {set_name}")
    for filename in PROTOCOLS:
        _copy(run_dir / "results" / filename, target / "results" / filename)
    for filename in MODEL_FILES:
        _copy(run_dir / "results" / name / filename, target / "results" / name / filename)
    folder = target / "la2021" / name
    _copy(run_dir / "la2021" / name / "scores.txt.gz", folder / "scores.txt.gz")
    if not (folder / "metrics.json").exists():
        la2021_verify.write(folder, la2021_verify.protocol(keys), keys)
    la2021_verify.verify(keys, [folder])

    summary = json.loads((target / "results" / name / "summary.json").read_text(encoding="utf-8"))
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    files = [f"results/{f}" for f in PROTOCOLS] + [f"results/{name}/{f}" for f in MODEL_FILES] + [
        f"la2021/{name}/{f}" for f in LA2021_FILES]
    manifest = {
        "set": set_name, "model": name, "default_recipe": default_recipe,
        **{key: summary.get(key) for key in PROVENANCE},
        **({"augment": summary["augment"]} if "augment" in summary else {}),
        "dev_eer_percent": summary["eer_percent"], "la2021_eval_eer_percent": metrics["eer_percent"],
        "la2021_eval_min_tDCF": metrics["min_tDCF"],
        "files": {f: {"bytes": (target / f).stat().st_size, "sha256": data.sha256(target / f)} for f in files},
    }
    path = root / f"{name}.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    total = sum(f["bytes"] for f in manifest["files"].values())
    log(name, f"handback ready: {root} ({total / 1e6:.1f} MB),",
        f"2021 eval EER {metrics['eer_percent']:.4f}%, min t-DCF {metrics['min_tDCF']:.6f}")
    return path
