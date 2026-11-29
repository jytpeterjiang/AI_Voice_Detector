"""Windows-relevant behaviour of the LCNN route that can be checked on any system.

Text files must not depend on the locale encoding (GBK on Chinese Windows) or on the platform
line ending, process pools must work with spawn (the only start method on Windows), and run
outputs must be byte-comparable between machines and record no host-specific paths or names.
"""
import ast
import getpass
import gzip
import json
import pickle
import socket
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).parent))
from lcnn import data

try:
    import torch
    from lcnn import handback, train as trainer
except ImportError:  # the torch-free checks above still run
    torch = None
needs_torch = pytest.mark.skipif(torch is None, reason="needs torch")

ROUTE = ["scripts/la_lcnn.py", "scripts/lcnn/data.py", "scripts/lcnn/cache.py", "scripts/lcnn/codec.py",
         "scripts/lcnn/train.py",
         "scripts/lcnn/handback.py", "scripts/lcnn/model.py", "scripts/full_grid/audio.py",
         "scripts/full_grid/features.py", "scripts/full_grid/normalization.py", "scripts/la2021_pcm.py",
         "scripts/la2021_score.py", "scripts/la2021_verify.py"]


def text_io_calls(path):
    """(line, call, keywords) of read_text, write_text and text-mode open calls."""
    for node in ast.walk(ast.parse((ROOT / path).read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        keywords = {k.arg for k in node.keywords}
        if name in ("read_text", "write_text"):
            yield node.lineno, name, keywords
        elif name == "open" and not (isinstance(func, ast.Attribute) and getattr(func.value, "id", "") in
                                     ("gzip", "wave", "np")):
            modes = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            modes += [k.value.value for k in node.keywords if k.arg == "mode" and isinstance(k.value, ast.Constant)]
            mode = modes[-1] if modes else "r"
            if "b" not in mode:
                yield node.lineno, f"open({mode!r})", keywords


@pytest.mark.parametrize("path", ROUTE)
def test_text_io_names_encoding_and_line_ending(path):
    for line, call, keywords in text_io_calls(path):
        assert "encoding" in keywords, f"{path}:{line}: {call} without encoding="
        if call == "write_text" or (call.startswith("open") and any(m in call for m in "wax")):
            assert "newline" in keywords, f"{path}:{line}: {call} without newline="


def test_pool_functions_pickle_for_spawn():
    pytest.importorskip("soundfile")
    from lcnn import cache, codec

    for function in (cache.frames_2019, cache.frames_2021, codec.frames):
        assert pickle.loads(pickle.dumps(function)) is function
    for path in ("scripts/lcnn/cache.py", "scripts/lcnn/codec.py"):
        source = (ROOT / path).read_text(encoding="utf-8")
        assert 'get_context("spawn")' in source and "fork" not in source
    for path in ("scripts/la_lcnn.py", "scripts/la2021_score.py", "scripts/la2021_verify.py"):
        assert 'if __name__ == "__main__":' in (ROOT / path).read_text(encoding="utf-8")


def test_score_files_are_byte_identical_across_writes(tmp_path):
    trials = [f"LA_E_{i}" for i in range(data.LA2021_TRIALS)]
    scores = np.resize([0.5, -1 / 3, 2e-9], data.LA2021_TRIALS)
    data.write_2021_scores(tmp_path / "a/scores.txt.gz", trials, scores)
    data.write_2021_scores(tmp_path / "b/scores.txt.gz", trials, scores)
    raw = (tmp_path / "a/scores.txt.gz").read_bytes()
    assert raw == (tmp_path / "b/scores.txt.gz").read_bytes()
    assert raw[3] == 0 and raw[4:8] == b"\0\0\0\0"  # no FNAME flag, mtime 0
    text = gzip.decompress(raw)
    assert b"\r" not in text and text.startswith(b"LA_E_0 0.5\nLA_E_1 -0.33333333333333331\n")
    data.write_dev_scores(tmp_path / "dev.txt", ["LA_D_1", "LA_D_2"], np.array([1.5, -2.0]))
    assert (tmp_path / "dev.txt").read_bytes() == b"LA_D_1 1.5\nLA_D_2 -2.0\n"


@needs_torch
def test_cuda_and_mps_requests_fail_clearly_when_unavailable():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="no CUDA device.*pytorch.org"):
            trainer.pick_device("cuda")
    if not torch.backends.mps.is_available():
        with pytest.raises(RuntimeError, match="MPS is not available"):
            trainer.pick_device("mps")


@needs_torch
def test_nondeterministic_ops_are_reported_not_hidden(monkeypatch):
    trainer.deterministic(torch.device("cpu"))
    assert trainer.nondeterministic_ops(torch.device("cpu"), 32, 0.7) == []

    class Alerting(trainer.LCNN):
        def forward(self, x):
            warnings.warn("pool_backward_cuda does not have a deterministic implementation, but you set "
                          "'torch.use_deterministic_algorithms(True, warn_only=True)'.")
            warnings.warn("unrelated", DeprecationWarning)
            return super().forward(x)

    monkeypatch.setattr(trainer, "LCNN", Alerting)
    with pytest.warns(DeprecationWarning, match="unrelated"):  # other warnings are passed on
        assert trainer.nondeterministic_ops(torch.device("cpu"), 32, 0.7) == ["pool_backward_cuda"]


@needs_torch
def test_probe_leaves_the_random_streams_of_the_run_alone():
    torch.manual_seed(3)
    expected = torch.rand(4)
    trainer.nondeterministic_ops(torch.device("cpu"), 16, 0.7)
    torch.manual_seed(3)
    assert torch.equal(torch.rand(4), expected)


@needs_torch
def test_code_commit_is_a_hash_or_unknown():
    commit, modified = trainer.code_commit()
    assert (commit is None and modified is None) or (len(commit) == 40 and modified in (True, False, None))


@needs_torch
def test_summary_records_the_platform_but_no_host_details(tmp_path):
    from test_lcnn_model import HYPER, make_inputs

    inputs = make_inputs(tmp_path / "in")
    folder = trainer.run(tmp_path / "run", 7, inputs, {**HYPER, "epochs": 1}, torch.device("cpu"), log=lambda *a: None)
    raw = (folder / "summary.json").read_bytes()
    summary = json.loads(raw)
    assert b"\r" not in raw and b"\r" not in (folder / "history.csv").read_bytes()
    assert summary["device"] == "cpu" and summary["os"] in ("Darwin", "Linux", "Windows")
    assert summary["python"].count(".") == 2 and summary["torch"] == torch.__version__
    assert summary["nondeterministic_ops"] == [] and "commit" in summary and "scripts_modified" in summary
    text = raw.decode("utf-8")
    for private in {str(tmp_path), str(Path.home()), getpass.getuser(), socket.gethostname()}:
        assert private not in text


@needs_torch
def test_handback_collects_the_archived_layout(tmp_path, monkeypatch):
    run = tmp_path / "run"
    name = "lcnn-seed-5"
    for path, content in {"results/train.txt": "t\n", "results/dev.txt": "d\n",
                          f"results/{name}/params.npz": "p", f"results/{name}/scores.txt": "s\n",
                          f"results/{name}/history.csv": "h\n", f"la2021/{name}/scores.txt.gz": "z"}.items():
        (run / path).parent.mkdir(parents=True, exist_ok=True)
        (run / path).write_text(content, encoding="utf-8", newline="\n")
    summary = {"seed": 5, "device": "cuda", "os": "Windows", "python": "3.13.7", "torch": "2.13.0+cu130",
               "commit": "0" * 40, "scripts_modified": False, "nondeterministic_ops": [], "eer_percent": 1.5}
    (run / f"results/{name}/summary.json").write_text(json.dumps(summary), encoding="utf-8", newline="\n")

    class Verify:  # stands in for la2021_verify, which needs the official keys
        @staticmethod
        def protocol(keys):
            return "rows"

        @staticmethod
        def write(folder, rows, keys):
            assert folder.parents[1].name == handback.SET and rows == "rows"
            for f in handback.LA2021_FILES[1:]:
                (folder / f).write_text("{\"eer_percent\": 9.5, \"min_tDCF\": 0.25}" if f == "metrics.json" else "x",
                                        encoding="utf-8", newline="\n")

        verified = []

        @classmethod
        def verify(cls, keys, folders):
            cls.verified += folders

    monkeypatch.setitem(sys.modules, "la2021_verify", Verify)
    manifest = json.loads(handback.collect(run, 5, tmp_path / "keys", True, log=lambda *a: None).read_text(
        encoding="utf-8"))
    target = run / "handback" / handback.SET
    assert sorted(manifest["files"]) == sorted(
        p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file())
    assert len(manifest["files"]) == 11 and manifest["files"]["results/train.txt"]["bytes"] == 2
    assert (manifest["device"], manifest["os"], manifest["default_recipe"]) == ("cuda", "Windows", True)
    assert (manifest["la2021_eval_eer_percent"], manifest["dev_eer_percent"]) == (9.5, 1.5)
    assert str(tmp_path) not in json.dumps(manifest)
    # Rerunning is a no-op; a changed source is refused instead of silently overwritten.
    handback.collect(run, 5, tmp_path / "keys", True, log=lambda *a: None)
    assert len(Verify.verified) == 2
    (run / f"results/{name}/scores.txt").write_text("changed\n", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="differs"):
        handback.collect(run, 5, tmp_path / "keys", True, log=lambda *a: None)
