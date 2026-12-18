"""PRISM-TASK-0008 contract, isolation and failure-semantics tests (software controls only)."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from prism import _detector_worker, detector
from prism.detector import DetectorError, DetectorResult, detect, validate_prediction
from prism.observation import Observation

ROOT = Path(__file__).resolve().parents[1]
WORKER_PATH = ROOT / "src" / "prism" / "_detector_worker.py"
HEADER = b"PRISM-RGB1\n"
PIXEL_BYTES = 320 * 320 * 3


def _pattern(seed: int = 0) -> np.ndarray:
    y, x = np.indices((320, 320), dtype=np.uint32)
    rgb = np.empty((320, 320, 3), dtype=np.uint8)
    rgb[:, :, 0] = ((3 * x + y + seed) % 256).astype(np.uint8)
    rgb[:, :, 1] = ((5 * y + 2 * x + 3 * seed) % 256).astype(np.uint8)
    rgb[:, :, 2] = ((7 * x + 11 * y + 13 + 7 * seed) % 256).astype(np.uint8)
    return rgb


def _obs(seed: int = 0) -> Observation:
    return Observation.from_rgb(_pattern(seed))


def _valid_record(obs: Observation, prediction: dict | None = None) -> dict:
    if prediction is None:
        prediction = {"boxes": [[1.0, 2.0, 3.0, 4.0]], "labels": [1], "scores": [0.5]}
    provenance = dict(detector.FIXED_PROVENANCE)
    provenance["python_executable"] = str(Path(sys.executable).resolve())
    provenance["venv_prefix"] = str(Path(sys.prefix).resolve())
    return {
        "schema": detector.SCHEMA,
        "pixel_sha256": hashlib.sha256(obs.pixels).hexdigest(),
        "prediction": prediction,
        "provenance": provenance,
        "timings_ms": {"model_load": 1.5, "transform": 0.25, "forward": 2.0},
    }


def _json_bytes(record: dict) -> bytes:
    return json.dumps(record, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"


def _write_fake_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stdout: bytes,
    stderr: bytes = b"",
    exit_code: int = 0,
    sleep: float = 0.0,
    read_stdin: bool = True,
) -> Path:
    script = tmp_path / "fake_worker.py"
    script.write_text(
        "import sys, time\n"
        + ("sys.stdin.buffer.read()\n" if read_stdin else "")
        + f"sys.stdout.buffer.write({stdout!r})\n"
        "sys.stdout.buffer.flush()\n"
        f"sys.stderr.buffer.write({stderr!r})\n"
        "sys.stderr.buffer.flush()\n"
        f"time.sleep({sleep!r})\n"
        f"raise SystemExit({exit_code})\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(detector, "_WORKER_PATH", script)
    return script


# ---------------------------------------------------------------------------
# validate_prediction API
# ---------------------------------------------------------------------------

def test_validate_prediction_valid_empty_and_nonempty_copy_semantics():
    empty = {"boxes": [], "labels": [], "scores": []}
    clean = validate_prediction(empty)
    assert clean == {"boxes": [], "labels": [], "scores": []}
    assert clean is not empty
    assert clean["boxes"] is not empty["boxes"]

    valid = {
        "boxes": [[0, 0, 320, 320], [1.5, 2.5, 3.5, 4.5]],
        "labels": [1, 90],
        "scores": [0, 1],
    }
    clean = validate_prediction(valid)
    assert clean == {
        "boxes": [[0.0, 0.0, 320.0, 320.0], [1.5, 2.5, 3.5, 4.5]],
        "labels": [1, 90],
        "scores": [0.0, 1.0],
    }
    assert type(clean["boxes"][0][0]) is float
    assert type(clean["scores"][0]) is float
    assert type(clean["labels"][0]) is int
    # Input is not mutated and output is independent.
    valid["boxes"][1][0] = 99.0
    valid["scores"][1] = 0.0
    assert clean["boxes"][1][0] == 1.5
    assert clean["scores"][1] == 1.0


@pytest.mark.parametrize(
    "prediction",
    [
        None,
        [],
        (),
        "prediction",
        {"boxes": [], "labels": []},
        {"boxes": [], "labels": [], "scores": [], "extra": []},
        {"boxes": (), "labels": [], "scores": []},
        {"boxes": [], "labels": (), "scores": []},
        {"boxes": [], "labels": [], "scores": ()},
        {"boxes": [], "labels": [1], "scores": []},
        {"boxes": [], "labels": [1], "scores": [0.5, 0.5]},
        {"boxes": [[0.0, 0.0, 1.0]], "labels": [1], "scores": [0.5]},
        {"boxes": [(0.0, 0.0, 1.0, 1.0)], "labels": [1], "scores": [0.5]},
    ],
)
def test_validate_prediction_rejects_type_shape_key_and_length_errors(prediction):
    with pytest.raises(ValueError):
        validate_prediction(prediction)


@pytest.mark.parametrize(
    "box",
    [
        [-0.01, 0.0, 1.0, 1.0],
        [0.0, -0.01, 1.0, 1.0],
        [0.0, 0.0, 320.01, 1.0],
        [0.0, 0.0, 1.0, 320.01],
        [1.0, 0.0, 1.0, 1.0],
        [0.0, 1.0, 1.0, 1.0],
        [2.0, 0.0, 1.0, 1.0],
        [0.0, 2.0, 1.0, 1.0],
        [True, 0.0, 1.0, 1.0],
        [0.0, False, 1.0, 1.0],
        [0.0, 0.0, 1.0, None],
        [0.0, 0.0, 1.0, "1"],
        [math.nan, 0.0, 1.0, 1.0],
        [0.0, math.inf, 1.0, 1.0],
        [0.0, 0.0, -math.inf, 1.0],
        [0.0, 0.0, 10**400, 1.0],
    ],
)
def test_validate_prediction_rejects_bad_boxes(box):
    with pytest.raises(ValueError):
        validate_prediction({"boxes": [box], "labels": [1], "scores": [0.5]})


@pytest.mark.parametrize(
    "label", [0, 91, -1, 12, 26, 29, 30, 45, 66, 68, 69, 71, 83, True, 1.0, "1", None]
)
def test_validate_prediction_rejects_invalid_native_labels(label):
    with pytest.raises(ValueError):
        validate_prediction({"boxes": [], "labels": [label], "scores": [0.5]})


@pytest.mark.parametrize("label", [1, 2, 37, 90])
def test_validate_prediction_accepts_valid_native_labels(label):
    prediction = {"boxes": [[0.0, 0.0, 1.0, 1.0]], "labels": [label], "scores": [0.5]}
    assert validate_prediction(prediction)["labels"] == [label]


@pytest.mark.parametrize(
    "score", [-0.01, 1.01, math.nan, math.inf, -math.inf, True, False, "0.5", None, 10**400]
)
def test_validate_prediction_rejects_bad_scores(score):
    with pytest.raises(ValueError):
        validate_prediction({"boxes": [], "labels": [], "scores": [score]})


def test_validate_prediction_error_messages_do_not_echo_predictions():
    token = "12345.6789"
    with pytest.raises(ValueError) as caught:
        validate_prediction(
            {"boxes": [[float(token), 2.0, 3.0, 4.0]], "labels": [1], "scores": [0.5]}
        )
    assert token not in str(caught.value)


# ---------------------------------------------------------------------------
# Pinned metadata and import boundaries
# ---------------------------------------------------------------------------

def test_pinned_metadata_matches_between_adapter_and_worker():
    assert detector.SCHEMA == _detector_worker.SCHEMA == "prism-detector-result-v1"
    assert detector.WORKER_TIMEOUT_S == 180.0
    assert detector.TORCH_THREADS == _detector_worker.TORCH_THREADS == 4
    assert detector.WEIGHTS_SHA256 == _detector_worker.EXPECTED_WEIGHTS_SHA256
    assert detector.WEIGHTS_SHA256 == (
        "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
    )
    assert detector.WEIGHTS_FILENAME == _detector_worker.WEIGHTS_FILENAME
    assert _detector_worker.CHECKPOINT_PATH == ROOT / ".cache" / detector.WEIGHTS_FILENAME
    assert detector.FIXED_PROVENANCE["python"] == _detector_worker.EXPECTED_PYTHON == "3.11.0"
    assert detector.FIXED_PROVENANCE["numpy"] == _detector_worker.EXPECTED_NUMPY == "2.4.6"
    assert detector.FIXED_PROVENANCE["torch"] == _detector_worker.EXPECTED_TORCH == "2.10.0+cpu"
    assert (
        detector.FIXED_PROVENANCE["torchvision"]
        == _detector_worker.EXPECTED_TORCHVISION
        == "0.25.0+cpu"
    )
    assert detector.FIXED_PROVENANCE["device"] == "cpu"
    assert detector.FIXED_PROVENANCE["eval_mode"] is True
    assert detector.FIXED_PROVENANCE["weights_only_load"] is True
    assert detector.FIXED_PROVENANCE["backbone_pretrained"] is False
    assert "detect" in detector.__all__ and "validate_prediction" in detector.__all__
    assert "DetectorError" in detector.__all__ and "DetectorResult" in detector.__all__


def _imported_roots(path: Path) -> tuple[set[str], list[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots: set[str] = set()
    prism_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                roots.add(root)
                if root == "prism":
                    prism_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".")[0]
            roots.add(root)
            if root == "prism":
                prism_imports.append(module)
    return roots, prism_imports


def test_adapter_and_worker_sources_have_no_private_imports():
    allowed = {
        "__future__",
        "hashlib",
        "json",
        "math",
        "os",
        "subprocess",
        "tempfile",
        "threading",
        "time",
        "dataclasses",
        "pathlib",
        "typing",
        "site",
        "platform",
        "sys",
        "numpy",
        "torch",
        "torchvision",
        "prism",
    }
    for path in (ROOT / "src" / "prism" / "detector.py", WORKER_PATH):
        roots, prism_imports = _imported_roots(path)
        assert roots <= allowed
        assert prism_imports
        assert all(name == "prism.observation" for name in prism_imports)


def test_worker_module_import_loads_no_private_or_vision_modules():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import prism._detector_worker; "
        "print(sorted(n for n in sys.modules if n.startswith('prism') or "
        "n.split('.')[0] in {'mujoco','research','torch','torchvision','policy','scenario','world','registry','guard'}))"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(ROOT / "src")],
        capture_output=True,
        timeout=30,
        env=detector._worker_environment(),
        cwd=str(detector._NEUTRAL_CWD),
    )
    assert result.returncode == 0, result.stderr
    loaded = ast.literal_eval(result.stdout.decode("utf-8").strip())
    assert loaded == ["prism", "prism._detector_worker", "prism.observation"]


# ---------------------------------------------------------------------------
# Parent transport, environment allowlist and independence from private context
# ---------------------------------------------------------------------------

def test_detect_transport_allowlist_and_private_context_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    obs = _obs()
    monkeypatch.setenv("PRISM_PRIVATE_SEED", "3001")
    monkeypatch.setenv("PRISM_PRIVATE_SCENE", "on_route_layout_secret")
    monkeypatch.setenv("PRISM_PRIVATE_LABEL", "HOLD")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "poison"))
    monkeypatch.setenv("PRISM_PRIVATE_TEMP", str(tmp_path))

    fixed_provenance = json.dumps(detector.FIXED_PROVENANCE)
    prediction = {"boxes": [[10.0, 20.0, 30.0, 40.0]], "labels": [37], "scores": [0.75]}
    script = tmp_path / "transport_worker.py"
    script.write_text(
        "import hashlib, json, os, sys\n"
        "raw = sys.stdin.buffer.read()\n"
        "diag = {'env': dict(os.environ), 'cwd': os.getcwd(), 'argv': sys.argv, "
        "'stdin_len': len(raw), 'stdin_sha256': hashlib.sha256(raw).hexdigest(), "
        "'isolated': bool(sys.flags.isolated), 'no_user_site': bool(sys.flags.no_user_site)}\n"
        "sys.stderr.buffer.write(json.dumps(diag, sort_keys=True, separators=(',', ':')).encode('utf-8'))\n"
        "sys.stderr.buffer.flush()\n"
        f"provenance = json.loads({fixed_provenance!r})\n"
        "provenance['python_executable'] = str(__import__('pathlib').Path(sys.executable).resolve())\n"
        "provenance['venv_prefix'] = str(__import__('pathlib').Path(sys.prefix).resolve())\n"
        "record = {'schema': 'prism-detector-result-v1', "
        "'pixel_sha256': hashlib.sha256(raw[-307200:]).hexdigest(), "
        f"'prediction': json.loads({json.dumps(prediction)!r}), "
        "'provenance': provenance, "
        "'timings_ms': {'model_load': 1.0, 'transform': 0.5, 'forward': 2.0}}\n"
        "sys.stdout.buffer.write(json.dumps(record, allow_nan=False, separators=(',', ':')).encode('utf-8') + b'\\n')\n"
        "sys.stdout.buffer.flush()\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(detector, "_WORKER_PATH", script)

    first = detect(obs, vision_python=Path(sys.executable))
    assert type(first) is DetectorResult
    assert first.prediction == prediction
    assert set(first.prediction) == {"boxes", "labels", "scores"}
    assert first.exit_code == 0
    assert first.pixel_sha256 == hashlib.sha256(obs.pixels).hexdigest()
    assert first.worker_timings_ms == {"model_load": 1.0, "transform": 0.5, "forward": 2.0}
    assert type(first.parent_total_ms) is float and math.isfinite(first.parent_total_ms)
    assert first.parent_total_ms >= 0.0
    expected_provenance = dict(detector.FIXED_PROVENANCE)
    expected_provenance["python_executable"] = str(Path(sys.executable).resolve())
    expected_provenance["venv_prefix"] = str(Path(sys.prefix).resolve())
    assert first.provenance == expected_provenance
    assert first.stdout == _json_bytes(
        {
            "schema": detector.SCHEMA,
            "pixel_sha256": hashlib.sha256(obs.pixels).hexdigest(),
            "prediction": prediction,
            "provenance": expected_provenance,
            "timings_ms": {"model_load": 1.0, "transform": 0.5, "forward": 2.0},
        }
    )
    diag = json.loads(first.stderr.decode("utf-8"))
    assert first.stderr.endswith(b"}")
    assert diag["stdin_len"] == 307211
    assert diag["stdin_sha256"] == hashlib.sha256(obs.to_bytes()).hexdigest()
    assert Path(diag["argv"][0]) == script
    assert len(diag["argv"]) == 1
    assert diag["isolated"] is True
    assert diag["no_user_site"] is True
    assert Path(diag["cwd"]).resolve() == detector._NEUTRAL_CWD.resolve()
    child_env = {key.upper(): value for key, value in diag["env"].items()}
    assert set(child_env) <= {key.upper() for key in detector._ENV_ALLOWLIST}
    assert "PRISM_PRIVATE_SEED" not in child_env
    assert "PRISM_PRIVATE_SCENE" not in child_env
    assert "PRISM_PRIVATE_LABEL" not in child_env
    assert "PRISM_PRIVATE_TEMP" not in child_env
    assert "PYTHONPATH" not in child_env
    assert "PATH" not in child_env
    assert child_env == {key.upper(): value for key, value in detector._worker_environment().items()}

    # Change parent-only private context and repeat the identical empty observation.
    monkeypatch.setenv("PRISM_PRIVATE_SEED", "9999")
    monkeypatch.setenv("PRISM_PRIVATE_SCENE", "absent_full_other_secret")
    monkeypatch.setenv("PRISM_PRIVATE_LABEL", "GO")
    second = detect(obs, vision_python=Path(sys.executable))
    assert second.prediction == first.prediction
    assert second.stdout == first.stdout
    assert second.stderr == first.stderr
    assert second.provenance == first.provenance


def test_detect_rejects_wrong_arguments_without_falling_back(tmp_path: Path):
    obs = _obs()

    class SubObservation(Observation):
        pass

    with pytest.raises(TypeError):
        detect(None, vision_python=Path(sys.executable))
    with pytest.raises(TypeError):
        detect(obs.to_bytes(), vision_python=Path(sys.executable))
    with pytest.raises(TypeError):
        detect(SubObservation(pixels=obs.pixels), vision_python=Path(sys.executable))
    with pytest.raises(TypeError):
        detect(obs, vision_python=sys.executable)
    with pytest.raises(TypeError):
        detect(obs, vision_python=str(Path(sys.executable)))

    missing = tmp_path / "missing" / "python.exe"
    with pytest.raises(DetectorError) as caught:
        detect(obs, vision_python=missing)
    assert caught.value.reason == "vision interpreter unavailable"
    assert caught.value.stdout == b"" and caught.value.stderr == b""
    assert caught.value.exit_code is None

    with pytest.raises(DetectorError) as caught:
        detect(obs, vision_python=tmp_path)
    assert caught.value.reason == "vision interpreter unavailable"
    assert caught.value.exit_code is None


# ---------------------------------------------------------------------------
# Observable failures with preserved bytes
# ---------------------------------------------------------------------------

def test_timeout_failure_preserves_partial_bytes_without_echo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(detector, "WORKER_TIMEOUT_S", 0.4)
    secret_stdout = b'{"boxes":[[1.0,2.0,3.0,4.0]],"labels":[1],"scores":[0.99]}'
    _write_fake_worker(tmp_path, monkeypatch, secret_stdout, b"partial-stderr", 0, sleep=10.0)
    with pytest.raises(DetectorError) as caught:
        detect(_obs(), vision_python=Path(sys.executable))
    error = caught.value
    assert type(error) is DetectorError
    assert error.reason == "worker timed out"
    assert error.stdout == secret_stdout
    assert error.stderr == b"partial-stderr"
    assert error.exit_code is not None
    assert str(error) == error.reason
    assert "0.99" not in str(error)
    assert "partial-stderr" not in str(error)
    assert "boxes" not in str(error)


def test_timeout_covers_blocked_stdin_write_with_partial_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(detector, "WORKER_TIMEOUT_S", 0.5)
    secret_stdout = b'{"boxes":[[7.0,8.0,9.0,10.0]],"labels":[74],"scores":[0.88]}'
    _write_fake_worker(
        tmp_path,
        monkeypatch,
        secret_stdout,
        b"pre-read-stderr",
        0,
        sleep=2.5,
        read_stdin=False,
    )
    started = time.perf_counter()
    with pytest.raises(DetectorError) as caught:
        detect(_obs(), vision_python=Path(sys.executable))
    elapsed = time.perf_counter() - started
    error = caught.value
    assert type(error) is DetectorError
    assert error.reason == "worker timed out"
    assert error.stdout == secret_stdout
    assert error.stderr == b"pre-read-stderr"
    assert error.exit_code is not None
    assert elapsed < 1.5, f"blocked stdin write exceeded deadline: {elapsed:.3f}s"
    assert str(error) == error.reason
    assert "0.88" not in str(error)
    assert "pre-read-stderr" not in str(error)


def test_excessively_nested_worker_stdout_preserves_raw_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    nested = b"[" * 10000 + b"]" * 10000
    _write_fake_worker(tmp_path, monkeypatch, nested, b"nested-stderr", 0)
    with pytest.raises(DetectorError) as caught:
        detect(_obs(), vision_python=Path(sys.executable))
    error = caught.value
    assert type(error) is DetectorError
    assert error.reason == "worker stdout JSON nesting is too deep"
    assert error.stdout == nested
    assert error.stderr == b"nested-stderr"
    assert error.exit_code == 0
    assert len(error.stdout) == 20000
    assert "[" not in str(error)
    assert "nested-stderr" not in str(error)


def test_nonzero_exit_failure_preserves_stdout_stderr_and_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    triples = [
        ("nonzero", _json_bytes(_valid_record(_obs())), b"worker diagnostics", 3),
        ("nonzero_no_stdout", b"", b"fatal: hidden reason", 7),
    ]
    for name, stdout, stderr, code in triples:
        case_dir = tmp_path / name
        case_dir.mkdir()
        _write_fake_worker(case_dir, monkeypatch, stdout, stderr, code)
        with pytest.raises(DetectorError) as caught:
            detect(_obs(), vision_python=Path(sys.executable))
        error = caught.value
        assert error.reason == f"worker exited with code {code}"
        assert error.stdout == stdout
        assert error.stderr == stderr
        assert error.exit_code == code
        assert "hidden reason" not in str(error)
        assert "worker diagnostics" not in str(error)


def test_malformed_replies_preserve_raw_evidence_and_reasons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    obs = _obs()
    base = _valid_record(obs)
    compact = _json_bytes(base)[:-1]

    def mutated(mutate):
        record = copy.deepcopy(base)
        mutate(record)
        return _json_bytes(record)

    cases: list[tuple[str, bytes, str]] = []
    cases.append(("invalid_utf8", b"\xff\xfe", "UTF-8"))
    cases.append(("empty", b"", "exactly one JSON result"))
    cases.append(("duplicate_key", b'{"schema":"prism-detector-result-v1","schema":"prism-detector-result-v1"}', "duplicate JSON key"))
    cases.append(("multiple_records_line", compact + compact, "multiple records or trailing data"))
    cases.append(("multiple_records_lines", compact + b"\n" + compact, "exactly one JSON result"))
    cases.append(("nan_constant", compact.replace(b'"forward":2.0', b'"forward":NaN'), "nonfinite"))
    cases.append(("infinite_overflow", compact.replace(b'"forward":2.0', b'"forward":1e400'), "nonfinite"))
    cases.append(("extra_top_field", mutated(lambda r: r.__setitem__("extra", 1)), "malformed worker result fields"))
    cases.append(("missing_top_field", mutated(lambda r: r.pop("schema")), "malformed worker result fields"))
    cases.append(("wrong_schema", mutated(lambda r: r.__setitem__("schema", "other")), "schema"))
    cases.append(("wrong_digest", mutated(lambda r: r.__setitem__("pixel_sha256", "0" * 64)), "digest"))
    cases.append(("digest_not_string", mutated(lambda r: r.__setitem__("pixel_sha256", 1)), "digest"))
    cases.append(("extra_provenance", mutated(lambda r: r["provenance"].__setitem__("extra", 1)), "provenance"))
    cases.append(("missing_provenance", mutated(lambda r: r["provenance"].pop("device")), "provenance"))
    cases.append(("wrong_python", mutated(lambda r: r["provenance"].__setitem__("python", "3.12.10")), "provenance mismatch: python"))
    cases.append(("wrong_numpy", mutated(lambda r: r["provenance"].__setitem__("numpy", "2.2.6")), "provenance mismatch: numpy"))
    cases.append(("wrong_torch", mutated(lambda r: r["provenance"].__setitem__("torch", "2.10.0")), "provenance mismatch: torch"))
    cases.append(("wrong_torchvision", mutated(lambda r: r["provenance"].__setitem__("torchvision", "0.25.0")), "provenance mismatch: torchvision"))
    cases.append(("wrong_weights_hash", mutated(lambda r: r["provenance"].__setitem__("weights_sha256", "a" * 64)), "provenance mismatch: weights_sha256"))
    cases.append(("wrong_model", mutated(lambda r: r["provenance"].__setitem__("model", "other")), "provenance mismatch: model"))
    cases.append(("wrong_weights", mutated(lambda r: r["provenance"].__setitem__("weights", "other")), "provenance mismatch: weights"))
    cases.append(("wrong_device", mutated(lambda r: r["provenance"].__setitem__("device", "cuda")), "provenance mismatch: device"))
    cases.append(("wrong_transform", mutated(lambda r: r["provenance"].__setitem__("transform", "other")), "provenance mismatch: transform"))
    cases.append(("wrong_eval_bool_truthy", mutated(lambda r: r["provenance"].__setitem__("eval_mode", 1)), "provenance mismatch: eval_mode"))
    cases.append(("wrong_threads", mutated(lambda r: r["provenance"].__setitem__("configured_torch_threads", 1)), "provenance mismatch: configured_torch_threads"))
    cases.append(("thread_bool", mutated(lambda r: r["provenance"].__setitem__("torch_threads", True)), "provenance mismatch: torch_threads"))
    cases.append(("wrong_executable", mutated(lambda r: r["provenance"].__setitem__("python_executable", str((ROOT / "src" / "prism" / "observation.py").resolve()))), "provenance mismatch: python_executable"))
    cases.append(("wrong_venv", mutated(lambda r: r["provenance"].__setitem__("venv_prefix", str(Path(sys.prefix).resolve().parent))), "provenance mismatch: venv_prefix"))
    cases.append(("relative_executable", mutated(lambda r: r["provenance"].__setitem__("python_executable", "python.exe")), "provenance mismatch: python_executable"))
    cases.append(("extra_timing", mutated(lambda r: r["timings_ms"].__setitem__("extra", 1.0)), "timing fields"))
    cases.append(("missing_timing", mutated(lambda r: r["timings_ms"].pop("transform")), "timing fields"))
    cases.append(("timing_negative", mutated(lambda r: r["timings_ms"].__setitem__("transform", -0.1)), "timing"))
    cases.append(("timing_string", mutated(lambda r: r["timings_ms"].__setitem__("transform", "0.1")), "timing"))
    cases.append(("timing_bool", mutated(lambda r: r["timings_ms"].__setitem__("transform", True)), "timing"))
    cases.append(("timing_none", mutated(lambda r: r["timings_ms"].__setitem__("transform", None)), "timing"))
    cases.append(("timing_at_limit", mutated(lambda r: r["timings_ms"].__setitem__("forward", 180000.0)), "timing"))
    cases.append(("timing_total_overflow", mutated(lambda r: r["timings_ms"].update({"model_load": 70000.0, "transform": 70000.0, "forward": 70000.0})), "timing"))
    cases.append(("prediction_not_object", mutated(lambda r: r.__setitem__("prediction", [])), "malformed worker prediction"))
    cases.append(("prediction_extra_key", mutated(lambda r: r["prediction"].__setitem__("extra", [])), "malformed worker prediction"))
    cases.append(("prediction_label_na", mutated(lambda r: r["prediction"].__setitem__("labels", [12])), "malformed worker prediction"))
    cases.append(("prediction_zero_area", mutated(lambda r: r["prediction"].__setitem__("boxes", [[5.0, 5.0, 5.0, 6.0]])), "malformed worker prediction"))
    cases.append(("prediction_bool_box", mutated(lambda r: r["prediction"].__setitem__("boxes", [[True, 2.0, 3.0, 4.0]])), "malformed worker prediction"))
    cases.append(("prediction_box_out_of_bounds", mutated(lambda r: r["prediction"].__setitem__("boxes", [[1234.5, 2.0, 3.0, 4.0]])), "malformed worker prediction"))

    for index, (name, stdout, expected) in enumerate(cases):
        case_dir = tmp_path / f"case_{index:02d}"
        case_dir.mkdir()
        _write_fake_worker(case_dir, monkeypatch, stdout, b"diag-" + name.encode(), 0)
        with pytest.raises(DetectorError) as caught:
            detect(obs, vision_python=Path(sys.executable))
        error = caught.value
        assert type(error) is DetectorError, name
        assert error.stdout == stdout, name
        assert error.stderr == b"diag-" + name.encode(), name
        assert error.exit_code == 0, name
        assert expected.lower() in error.reason.lower(), (name, error.reason)
        assert "1234.5" not in error.reason, name
        assert "0.99" not in error.reason, name
        assert "diag-" not in error.reason, name


def test_valid_empty_prediction_is_accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    obs = _obs()
    record = _valid_record(obs, {"boxes": [], "labels": [], "scores": []})
    record["timings_ms"] = {"model_load": 0, "transform": 0.0, "forward": 1}
    stdout = _json_bytes(record)
    _write_fake_worker(tmp_path, monkeypatch, stdout, b"", 0)
    result = detect(obs, vision_python=Path(sys.executable))
    assert result.prediction == {"boxes": [], "labels": [], "scores": []}
    assert set(result.prediction) == {"boxes", "labels", "scores"}
    assert result.stdout == stdout
    assert result.stderr == b""
    assert result.exit_code == 0
    assert result.pixel_sha256 == record["pixel_sha256"]
    assert result.worker_timings_ms == {
        "model_load": 0.0,
        "transform": 0.0,
        "forward": 1.0,
    }


# ---------------------------------------------------------------------------
# Actual worker packet rejections (synthetic packets; no weights or model load)
# ---------------------------------------------------------------------------

def _run_actual_worker(packet: bytes) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", str(WORKER_PATH)],
        input=packet,
        capture_output=True,
        timeout=30,
        env=detector._worker_environment(),
        cwd=str(detector._NEUTRAL_CWD),
    )


def test_actual_worker_rejects_bad_packets_before_loading():
    obs = _obs()
    valid = obs.to_bytes()
    bad_header = b"PRISM-RGB2\n" + obs.pixels
    cases = [
        ("empty", b"", "payload must be 307211 bytes"),
        ("truncated", valid[:-1], "payload must be 307211 bytes"),
        ("bad_header", bad_header, "unsupported observation header or version"),
        ("trailing_byte", valid + b"x", "trailing data after observation packet"),
        ("oversized", b"A" * 400000, "trailing data after observation packet"),
    ]
    for name, packet, expected in cases:
        result = _run_actual_worker(packet)
        assert result.returncode != 0, name
        assert result.stdout == b"", name
        assert result.stderr, name
        assert expected.encode("utf-8") in result.stderr, (name, result.stderr)
        assert b"AAAA" not in result.stderr, name
        assert b"PRISM-RGB" not in result.stderr, name
        assert len(result.stderr) < 2000, name
