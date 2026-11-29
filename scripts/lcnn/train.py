"""Train one LCNN seed on the cached 2019 LA Train features, select it without 2021 eval.

Every epoch the model scores the selection sets in eval mode: the 2021 LA progress subset
(trials of the official trial_metadata.txt with subset == progress), the original 2019 Dev
and, if given, a codec copy of 2019 Dev. The epoch with the lowest EER on the --select set
is kept; training stops after --patience epochs without improvement or at --epochs.
2021 eval trials are never scored here.

Each epoch is a pure function of (seed, epoch) and the weights before it, and a checkpoint
is written after every epoch, so an interrupted run resumes at the last finished epoch.

Optional training-only augmentation (codec replacement from a codec copy of Train, time and
cepstral masks; data.train_batches) is off by default; off, training is that of the plain
recipe bit for bit. Selection scoring and exported scores never see it.

summary.json records where a seed was trained (device type, operating system, Python, torch
and the code commit) but no host name, user name or absolute path.
"""

import csv
import json
import os
import platform
import subprocess
import time
import warnings
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS

import numpy as np
import torch
from torch import nn

from . import data
from .model import LCNN, load_arrays, parameter_count, state_arrays

SELECTION_SETS = ("progress", "dev", "dev-codec")
HYPER = ("frames", "batch_size", "lr", "lr_step", "lr_gamma", "epochs", "patience", "select",
         "class_weight", "dropout", "eval_batch_frames", "train_limit")
HISTORY = ("epoch", "lr", "train_loss", "train_seconds", "progress_eer_percent", "dev_eer_percent",
           "dev_codec_eer_percent", "dev_codec_pooled_eer_percent", "eval_seconds", "selected")


def model_name(seed):
    return f"lcnn-seed-{seed}"


def pick_device(name="auto"):
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"--device {name}: torch {torch.__version__} sees no CUDA device "
                           f"(built for CUDA {torch.version.cuda}); install a CUDA build of torch "
                           "as described on pytorch.org, or pass --device cpu")
    if device.type == "mps" and not (getattr(torch.backends, "mps", None)
                                     and torch.backends.mps.is_available()):
        raise RuntimeError(f"--device {name}: Apple MPS is not available")
    return device


def deterministic(device):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


DETERMINISM_ALERT = "does not have a deterministic implementation"


def nondeterministic_ops(device, frames, dropout):
    """Operations of a training step and a scoring pass without a deterministic implementation.

    deterministic() keeps warn_only=True, so such an operation runs anyway and only warns. This
    probe runs one Adam step and one scoring pass of a throw-away model on device, before the
    seed is set, so the weights and random streams of the run are untouched. A non-empty
    result (logged and stored in summary.json) means reruns on this device may differ slightly.
    """
    model = LCNN(data.DIM, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters())
    x = torch.linspace(-2, 2, 2 * frames * data.DIM).reshape(2, frames, data.DIM).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.0, device=device))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.train()
        loss = loss_fn(model(x), torch.tensor([1.0, 0.0], device=device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            model.eval()
            model(x).cpu()
    found = set()
    for w in caught:
        text = str(w.message)
        if DETERMINISM_ALERT in text:
            found.add(text.split(DETERMINISM_ALERT)[0].strip())
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return sorted(found)


def code_commit():
    """(HEAD commit, whether tracked files under scripts/ differ from it), or (None, None)."""
    def git(*args):
        result = subprocess.run(["git", "-C", str(data.ROOT), *args], capture_output=True,
                                encoding="utf-8", errors="replace", timeout=60)
        return result.stdout.strip() if result.returncode == 0 else None
    try:
        commit = git("rev-parse", "--verify", "HEAD")
        changes = git("status", "--porcelain", "--untracked-files=no", "--", "scripts")
    except (OSError, subprocess.SubprocessError):
        return None, None
    if not commit or len(commit) != 40:
        return None, None
    return commit, None if changes is None else bool(changes)


@torch.no_grad()
def score_group(model, group, frames, max_frames, device):
    """Logits of every utterance of a cached group, in group order."""
    model.eval()
    out = np.full(len(group), np.nan)
    for indices, x in data.eval_batches(group, frames, max_frames):
        out[indices] = model(torch.from_numpy(x).to(device)).float().cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("Non-finite LCNN score")
    return out


def train_group(cache, rows, train_limit=None):
    """Groups bonafide and spoof of a 2019 Train cache in one in-memory group, protocol order.

    One float32 array of 1.4 GB for the full Train set; train_limit keeps evenly spaced
    utterances of each class (smoke tests).
    """
    parts = [data.check_2019(data.open_group(cache, label), rows, label) for label in data.LABELS]
    if train_limit:
        parts = [g.subset(np.linspace(0, len(g) - 1, min(train_limit, len(g))).astype(int))
                 for g in parts]
    frames = np.concatenate([np.asarray(g.raw(i)) for g in parts for i in range(len(g))])
    lengths = np.concatenate([g.lengths for g in parts])
    codecs = None if parts[0].codecs is None else parts[0].codecs + parts[1].codecs
    return data.Group(frames, parts[0].ids + parts[1].ids, np.r_[0, np.cumsum(lengths)[:-1]],
                      lengths, parts[0].labels + parts[1].labels, codecs)


class Inputs:
    """Train and selection groups, checked against the official protocols.

    codec_aug_cache: optional codec copy of the Train set (la_lcnn.py prepare-codec), one
    copy per utterance with the ids and frame counts of Train, read into memory like Train
    (another 1.4 GB); it is used only by the codec replacement augmentation.
    """

    def __init__(self, data_root, train_cache, dev_cache, la2021_cache=None, keys=None,
                 dev_codec_cache=None, train_limit=None, codec_aug_cache=None):
        train_rows = data.read_protocol_2019(data.protocol_2019(data_root, "train"))
        dev_rows = data.read_protocol_2019(data.protocol_2019(data_root, "dev"))
        self.train = train_group(train_cache, train_rows, train_limit)
        self.train.codecs = None
        self.targets = np.array([label == "bonafide" for label in self.train.labels])
        self.codec = None
        if codec_aug_cache is not None:
            self.codec = train_group(codec_aug_cache, train_rows, train_limit)
            if self.codec.ids != self.train.ids or not np.array_equal(self.codec.lengths, self.train.lengths):
                raise ValueError("Codec copy of Train differs from Train in ids or frame counts")
            if self.codec.codecs is None or "none" in self.codec.codecs:
                raise ValueError("Codec copy of Train has rows without a codec (codec column 'none')")
        self.dev = data.check_2019(data.open_group(dev_cache, "dev"), dev_rows)
        self.sets = {"dev": self.dev}
        if la2021_cache is not None:
            rows = data.read_trials_2021(keys)
            group = data.check_2021(data.open_group(la2021_cache), rows)
            progress = [i for i, r in enumerate(rows) if r["subset"] == "progress"]
            self.sets["progress"] = group.subset(progress)
        if dev_codec_cache is not None:
            codec = data.open_group(dev_codec_cache, "dev")
            if codec.ids != self.dev.ids or codec.labels != self.dev.labels:
                raise ValueError("Codec Dev copy is not in 2019 Dev protocol order")
            self.sets["dev-codec"] = codec
        self.protocols = {"train.txt": data.protocol_2019(data_root, "train"),
                          "dev.txt": data.protocol_2019(data_root, "dev")}
        self.caches = {name: data.sha256(Path(path) / "cache.json") for name, path in (
            ("train", train_cache), ("dev", dev_cache), ("la2021", la2021_cache),
            ("dev_codec", dev_codec_cache), ("codec_aug", codec_aug_cache)) if path is not None}


def evaluate(model, inputs, hyper, device):
    start = time.perf_counter()
    row, scores = {}, {}
    for name, group in inputs.sets.items():
        scores[name] = score_group(model, group, hyper["frames"], hyper["eval_batch_frames"], device)
        if name != "dev-codec":
            row[f"{name.replace('-', '_')}_eer_percent"] = data.eer(scores[name], group.labels)[0]
    if "dev-codec" in scores:
        row["dev_codec_eer_percent"] = data.eer(scores["dev-codec"], inputs.sets["dev-codec"].labels)[0]
        row["dev_codec_pooled_eer_percent"] = data.eer(
            np.r_[scores["dev"], scores["dev-codec"]], inputs.dev.labels * 2)[0]
    row["eval_seconds"] = time.perf_counter() - start
    return row, scores


def selection_key(select):
    return {"progress": "progress_eer_percent", "dev": "dev_eer_percent",
            "dev-codec": "dev_codec_pooled_eer_percent"}[select]


def _save(obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    os.replace(temp, path)


def codec_counts(group):
    return {c: group.codecs.count(c) for c in sorted(set(group.codecs))}


def run(run_dir, seed, inputs, hyper, device, resume=False, log=print, augment=None):
    """Train or resume one seed; returns the results/<name> folder of the selected model.

    augment: training-only augmentation (data.augment_settings, off by default). When it is
    on, it is part of the checkpoint configuration and recorded in summary.json; when it is
    off, checkpoints and summary.json are those of the plain recipe.
    """
    augment = data.augment_settings(augment, hyper["frames"])
    augmenting = augment != data.AUGMENT_OFF
    codec = getattr(inputs, "codec", None)
    if (augment["codec_aug_p"] > 0) != (codec is not None):
        raise ValueError("A codec copy of Train is needed exactly when codec_aug_p > 0")
    run_dir = Path(run_dir)
    name = model_name(seed)
    results = run_dir / "results"
    folder, ckpt_dir = results / name, run_dir / "checkpoints" / name
    if (folder / "summary.json").exists():
        done = json.loads((folder / "summary.json").read_text(encoding="utf-8")).get("augment")
        if (done and {k: done[k] for k in data.AUGMENT_OFF}) != (augment if augmenting else None):
            raise ValueError(f"{folder} was trained with augmentation {done}, not {augment}; "
                             "use another --run-dir")
        log(name, "already complete, skipped")
        return folder
    last = ckpt_dir / "last.pt"
    if last.exists() and not resume:
        raise FileExistsError(f"{last} exists; pass --resume to continue it")
    if hyper["select"] not in inputs.sets:
        raise ValueError(f"Selection set {hyper['select']} needs its cache")
    results.mkdir(parents=True, exist_ok=True)
    for filename, source in inputs.protocols.items():
        target = results / filename
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise ValueError(f"{target} differs from {source}")
        target.write_bytes(source.read_bytes())
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    deterministic(device)
    unsupported = nondeterministic_ops(device, hyper["frames"], hyper["dropout"])
    if unsupported:
        log(name, f"WARNING: no deterministic {device.type} implementation of", ", ".join(unsupported),
            "- training continues; reruns on this device may differ slightly")

    torch.manual_seed(seed)
    model = LCNN(data.DIM, hyper["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=hyper["lr"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, hyper["lr_step"], hyper["lr_gamma"])
    n_bona = int(inputs.targets.sum())
    weight = (len(inputs.targets) - n_bona) / n_bona if hyper["class_weight"] == "balanced" else 1.0
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    config = {"seed": seed, **{k: hyper[k] for k in HYPER}, "caches": inputs.caches,
              "train_utterances": len(inputs.train), "pos_weight": weight}
    if augmenting:
        config["augment"] = augment
    state = {"epoch": 0, "history": [], "best_epoch": None, "best": float("inf"), "bad_epochs": 0,
             "train_seconds": 0.0}
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=True)
        if saved["config"] != config:
            raise ValueError(f"{last} was written with a different configuration")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        state = saved["state"]
        log(name, "resumed after epoch", state["epoch"])
    key = selection_key(hyper["select"])

    while state["epoch"] < hyper["epochs"] and state["bad_epochs"] < hyper["patience"]:
        epoch = state["epoch"] + 1
        torch.manual_seed(seed * 1000 + epoch)  # dropout of this epoch
        model.train()
        start, total, count = time.perf_counter(), 0.0, 0
        lr = optimizer.param_groups[0]["lr"]
        for x, y in data.train_batches(inputs.train, inputs.targets, hyper["frames"],
                                       hyper["batch_size"], seed, epoch, codec, augment):
            x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
            loss = loss_fn(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total = total + loss.detach() * len(y)  # summed on the device, read once per epoch
            count += len(y)
        scheduler.step()
        seconds = time.perf_counter() - start
        row, _ = evaluate(model, inputs, hyper, device)
        row = {"epoch": epoch, "lr": lr, "train_loss": float(total) / count, "train_seconds": seconds, **row}
        improved = row[key] < state["best"]
        row["selected"] = improved
        if improved:
            state.update(best=row[key], best_epoch=epoch, bad_epochs=0)
            _save(model.state_dict(), ckpt_dir / "best.pt")
        else:
            state["bad_epochs"] += 1
        state["epoch"] = epoch
        state["train_seconds"] += seconds + row["eval_seconds"]
        state["history"].append(row)
        _save({"config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "scheduler": scheduler.state_dict(), "state": state}, last)
        log(name, f"epoch {epoch} loss {row['train_loss']:.4f}",
            *(f"{k[:-12]} {row[k]:.3f}%" for k in row if k.endswith("_eer_percent")),
            f"{seconds:.0f}+{row['eval_seconds']:.0f}s", "*" if improved else "")

    stopped = "patience" if state["bad_epochs"] >= hyper["patience"] else "epochs"
    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=True))
    folder.mkdir(exist_ok=True)
    np.savez(folder / "params.npz", **state_arrays(model))
    # Dev scores of the exported weights, reloaded as la_lcnn.py score would.
    with np.load(folder / "params.npz", allow_pickle=False) as arrays:
        model = load_arrays(LCNN(data.DIM, hyper["dropout"]), arrays).to(device)
    dev = score_group(model, inputs.dev, hyper["frames"], hyper["eval_batch_frames"], device)
    data.write_dev_scores(folder / "scores.txt", inputs.dev.ids, dev)
    dev_eer, threshold = data.eer(dev, inputs.dev.labels)
    with (folder / "history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, HISTORY, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(state["history"])
    best_row = state["history"][state["best_epoch"] - 1]
    commit, modified = code_commit()
    summary = {
        "classifier": "lcnn", "seed": seed, "features": data.FEATURES,
        "normalization": data.NORMALIZATION, **{k: hyper[k] for k in HYPER},
        "pos_weight": weight, "optimizer": "Adam", "loss": "BCEWithLogits, bonafide = 1",
        **({"augment": {**augment, "codec_copies": None if codec is None else codec_counts(codec)}}
           if augmenting else {}),
        "parameters": parameter_count(model), "train_utterances": len(inputs.train),
        "selected_epoch": state["best_epoch"], "epochs_run": state["epoch"], "stopped_by": stopped,
        "selection_metric": key, "selection_value": state["best"], "selected_row": best_row,
        "dev_trials": len(dev), "eer_percent": dev_eer, "threshold": threshold,
        "sha256": {name: data.sha256(results / name) for name in inputs.protocols},
        "caches": inputs.caches, "params_sha256": data.sha256(folder / "params.npz"),
        "device": device.type, "torch": torch.__version__, "python": platform.python_version(),
        "os": platform.system(), "commit": commit, "scripts_modified": modified,
        "nondeterministic_ops": unsupported, "training_seconds": state["train_seconds"],
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    log(name, "selected epoch", state["best_epoch"], f"{key} {state['best']:.4f}",
        f"Dev EER {dev_eer:.4f}%", "stopped by", stopped)
    return folder


def load_model(folder, device):
    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if (summary.get("classifier"), summary.get("features"), summary.get("normalization")) != (
            "lcnn", data.FEATURES, data.NORMALIZATION):
        raise ValueError(f"{folder} is not an lfcc-4k + cmvn LCNN model")
    with np.load(folder / "params.npz", allow_pickle=False) as arrays:
        model = load_arrays(LCNN(data.DIM, summary["dropout"]), arrays)
    return model.to(device), summary
