"""PRISM-TASK-0064 contract, isolation and failure-semantics tests (synthetic only)."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

from prism import _model_screen_worker, detector, model_screen
from prism.detector import DetectorError, DetectorResult
from prism.model_screen import detect
from prism.observation import Observation

ROOT = Path(__file__).resolve().parents[1]
WORKER_PATH = ROOT / "src" / "prism" / "_model_screen_worker.py"


def _pattern(seed: int = 0) -> np.ndarray:
    y, x = np.indices((320, 320), dtype=np.uint32)
    rgb = np.empty((320, 320, 3), dtype=np.uint8)
    rgb[:, :, 0] = ((3 * x + y + seed) % 256).astype(np.uint8)
    rgb[:, :, 1] = ((5 * y + 2 * x + 3 * seed) % 256).astype(np.uint8)
    rgb[:, :, 2] = ((7 * x + 11 * y + 13 + 7 * seed) % 256).astype(np.uint8)
    return rgb


def _obs(seed: int = 0) -> Observation:
    return Observation.from_rgb(_pattern(seed))


def _valid_record(
    model: str, obs: Observation, prediction: dict | None = None
) -> dict:
    if prediction is None:
        prediction = {
            "boxes": [[1.0, 2.0, 3.0, 4.0]],
            "labels": [1],
            "scores": [0.5],
        }
    provenance = dict(model_screen.FIXED_PROVENANCE_BY_MODEL[model])
    provenance["python_executable"] = str(Path(sys.executable).resolve())
    provenance["venv_prefix"] = str(Path(sys.prefix).resolve())
    return {
        "schema": model_screen.SCHEMA,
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
    monkeypatch.setattr(model_screen, "_WORKER_PATH", script)
    return script


# ---------------------------------------------------------------------------
# Pinned metadata and delegation
# ---------------------------------------------------------------------------

def test_pinned_metadata_matches_between_adapter_and_worker():
    assert model_screen.SCHEMA == _model_screen_worker.SCHEMA == detector.SCHEMA
    assert _model_screen_worker.SCHEMA == "prism-detector-result-v1"
    assert model_screen.WORKER_TIMEOUT_S == 180.0
    assert detector.TORCH_THREADS == model_screen.TORCH_THREADS == 4
    assert _model_screen_worker.TORCH_THREADS == 4
    assert model_screen.MODEL_NAMES == ("ssdlite", "fasterrcnn", "retinanet")
    assert set(model_screen.MODEL_SPECS) == set(_model_screen_worker.MODEL_SPECS)
    assert _model_screen_worker.CHECKPOINT_DIR == ROOT / ".cache"
    assert _model_screen_worker.EXPECTED_PYTHON == detector.FIXED_PROVENANCE["python"]
    assert _model_screen_worker.EXPECTED_NUMPY == detector.FIXED_PROVENANCE["numpy"]
    assert _model_screen_worker.EXPECTED_TORCH == detector.FIXED_PROVENANCE["torch"]
    assert (
        _model_screen_worker.EXPECTED_TORCHVISION
        == detector.FIXED_PROVENANCE["torchvision"]
    )
    for model in model_screen.MODEL_NAMES:
        adapter = model_screen.MODEL_SPECS[model]
        worker = _model_screen_worker.MODEL_SPECS[model]
        for key in ("model", "weights", "filename", "weights_sha256", "transform"):
            assert adapter[key] == worker[key]
        assert worker["weights"] == "COCO_V1"
        fixed = model_screen.FIXED_PROVENANCE_BY_MODEL[model]
        assert fixed["model"] == worker["model"]
        assert fixed["weights_sha256"] == worker["weights_sha256"]
        assert fixed["transform"] == worker["transform"]
        assert fixed["weights_only_load"] is True
        assert fixed["backbone_pretrained"] is False
    assert model_screen.FIXED_PROVENANCE_BY_MODEL["ssdlite"] == detector.FIXED_PROVENANCE
    assert model_screen.MODEL_SPECS["ssdlite"]["filename"] == detector.WEIGHTS_FILENAME
    assert (
        model_screen.MODEL_SPECS["ssdlite"]["weights_sha256"]
        == detector.WEIGHTS_SHA256
    )
    assert model_screen.MODEL_SPECS["fasterrcnn"]["filename"] == (
        "fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth"
    )
    assert model_screen.MODEL_SPECS["fasterrcnn"]["weights_sha256"] == (
        "907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5"
    )
    assert model_screen.MODEL_SPECS["retinanet"]["filename"] == (
        "retinanet_resnet50_fpn_v2_coco-5905b1c5.pth"
    )
    assert model_screen.MODEL_SPECS["retinanet"]["weights_sha256"] == (
        "5905b1c544219215e544dbe319720397bc4e68de61a733a59350d7976645b769"
    )
    assert _model_screen_worker.MODEL_SPECS["fasterrcnn"]["constructor"] == (
        "fasterrcnn_mobilenet_v3_large_320_fpn"
    )
    assert _model_screen_worker.MODEL_SPECS["fasterrcnn"]["weights_enum"] == (
        "FasterRCNN_MobileNet_V3_Large_320_FPN_Weights"
    )
    assert _model_screen_worker.MODEL_SPECS["retinanet"]["constructor"] == (
        "retinanet_resnet50_fpn_v2"
    )
    assert _model_screen_worker.MODEL_SPECS["retinanet"]["weights_enum"] == (
        "RetinaNet_ResNet50_FPN_V2_Weights"
    )


def test_ssdlite_delegates_to_existing_detector(monkeypatch: pytest.MonkeyPatch):
    obs = _obs()
    calls: list[tuple[Observation, Path]] = []
    sentinel = DetectorResult(
        prediction={"boxes": [], "labels": [], "scores": []},
        stdout=b"native",
        stderr=b"",
        exit_code=0,
        pixel_sha256=hashlib.sha256(obs.pixels).hexdigest(),
        provenance=dict(detector.FIXED_PROVENANCE),
        worker_timings_ms={"model_load": 0.0, "transform": 0.0, "forward": 0.0},
        parent_total_ms=1.0,
    )

    def fake_detect(observation: Observation, *, vision_python: Path):
        calls.append((observation, vision_python))
        return sentinel

    monkeypatch.setattr(detector, "detect", fake_detect)
    monkeypatch.setattr(
        model_screen.subprocess,
        "Popen",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("worker launched")),
    )
    result = detect(obs, vision_python=Path(sys.executable), model="ssdlite")
    assert result is sentinel
    assert calls == [(obs, Path(sys.executable))]

    def fake_failure(observation: Observation, *, vision_python: Path):
        raise DetectorError("native failed", stdout=b"raw-out", stderr=b"raw-err", exit_code=5)

    monkeypatch.setattr(detector, "detect", fake_failure)
    with pytest.raises(DetectorError) as caught:
        detect(obs, vision_python=Path(sys.executable), model="ssdlite")
    assert caught.value.reason == "native failed"
    assert caught.value.stdout == b"raw-out"
    assert caught.value.stderr == b"raw-err"
    assert caught.value.exit_code == 5


def test_detect_rejects_wrong_arguments_without_falling_back(tmp_path: Path):
    obs = _obs()

    class SubObservation(Observation):
        pass

    for bad_model in (None, 1, True, "yolo", ""):
        with pytest.raises((TypeError, ValueError)):
            detect(obs, vision_python=Path(sys.executable), model=bad_model)
    with pytest.raises(ValueError):
        detect(obs, vision_python=Path(sys.executable), model="yolo")
    with pytest.raises(TypeError):
        detect(None, vision_python=Path(sys.executable), model="fasterrcnn")
    with pytest.raises(TypeError):
        detect(obs.to_bytes(), vision_python=Path(sys.executable), model="fasterrcnn")
    with pytest.raises(TypeError):
        detect(
            SubObservation(pixels=obs.pixels),
            vision_python=Path(sys.executable),
            model="fasterrcnn",
        )
    with pytest.raises(TypeError):
        detect(obs, vision_python=sys.executable, model="fasterrcnn")
    with pytest.raises(TypeError):
        detect(obs, vision_python=str(Path(sys.executable)), model="fasterrcnn")

    missing = tmp_path / "missing" / "python.exe"
    with pytest.raises(DetectorError) as caught:
        detect(obs, vision_python=missing, model="retinanet")
    assert caught.value.reason == "vision interpreter unavailable"
    assert caught.value.stdout == b"" and caught.value.stderr == b""
    assert caught.value.exit_code is None
    with pytest.raises(DetectorError) as caught:
        detect(obs, vision_python=tmp_path, model="retinanet")
    assert caught.value.reason == "vision interpreter unavailable"
    assert caught.value.exit_code is None


# ---------------------------------------------------------------------------
# Parent isolation and transport
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model", ["fasterrcnn", "retinanet"])
def test_transport_isolation_model_argument_and_private_context_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
):
    obs = _obs()
    monkeypatch.setenv("PRISM_PRIVATE_SEED", "3001")
    monkeypatch.setenv("PRISM_PRIVATE_SCENE", "on_route_layout_secret")
    monkeypatch.setenv("PRISM_PRIVATE_LABEL", "HOLD")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "poison"))
    monkeypatch.setenv("PRISM_PRIVATE_TEMP", str(tmp_path))
    fixed = model_screen.FIXED_PROVENANCE_BY_MODEL[model]
    prediction = {
        "boxes": [[10.0, 20.0, 30.0, 40.0]],
        "labels": [37],
        "scores": [0.75],
    }
    script = tmp_path / "transport_worker.py"
    script.write_text(
        "import hashlib, json, os, sys\n"
        "from pathlib import Path\n"
        "raw = sys.stdin.buffer.read()\n"
        "diag = {'env': dict(os.environ), 'cwd': os.getcwd(), 'argv': sys.argv, "
        "'stdin_len': len(raw), 'stdin_sha256': hashlib.sha256(raw).hexdigest(), "
        "'isolated': bool(sys.flags.isolated), 'no_user_site': bool(sys.flags.no_user_site)}\n"
        "sys.stderr.buffer.write(json.dumps(diag, sort_keys=True, separators=(',', ':')).encode('utf-8'))\n"
        "sys.stderr.buffer.flush()\n"
        f"provenance = json.loads({json.dumps(fixed)!r})\n"
        "provenance['python_executable'] = str(Path(sys.executable).resolve())\n"
        "provenance['venv_prefix'] = str(Path(sys.prefix).resolve())\n"
        f"prediction = json.loads({json.dumps(prediction)!r})\n"
        "record = {'schema': 'prism-detector-result-v1', "
        "'pixel_sha256': hashlib.sha256(raw[-307200:]).hexdigest(), "
        "'prediction': prediction, 'provenance': provenance, "
        "'timings_ms': {'model_load': 1.0, 'transform': 0.5, 'forward': 2.0}}\n"
        "sys.stdout.buffer.write(json.dumps(record, allow_nan=False, separators=(',', ':')).encode('utf-8') + b'\\n')\n"
        "sys.stdout.buffer.flush()\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(model_screen, "_WORKER_PATH", script)

    first = detect(obs, vision_python=Path(sys.executable), model=model)
    assert type(first) is DetectorResult
    assert first.prediction == prediction
    assert set(first.prediction) == {"boxes", "labels", "scores"}
    assert first.exit_code == 0
    assert first.pixel_sha256 == hashlib.sha256(obs.pixels).hexdigest()
    assert first.worker_timings_ms == {
        "model_load": 1.0,
        "transform": 0.5,
        "forward": 2.0,
    }
    assert type(first.parent_total_ms) is float and math.isfinite(first.parent_total_ms)
    assert first.parent_total_ms >= 0.0
    expected_provenance = dict(fixed)
    expected_provenance["python_executable"] = str(Path(sys.executable).resolve())
    expected_provenance["venv_prefix"] = str(Path(sys.prefix).resolve())
    assert first.provenance == expected_provenance
    assert first.stdout == _json_bytes(
        {
            "schema": model_screen.SCHEMA,
            "pixel_sha256": hashlib.sha256(obs.pixels).hexdigest(),
            "prediction": prediction,
            "provenance": expected_provenance,
            "timings_ms": {"model_load": 1.0, "transform": 0.5, "forward": 2.0},
        }
    )
    diag = json.loads(first.stderr.decode("utf-8"))
    assert first.stderr.endswith(b"}")
    assert diag["stdin_len"] == len(obs.to_bytes())
    assert diag["stdin_sha256"] == hashlib.sha256(obs.to_bytes()).hexdigest()
    assert Path(diag["argv"][0]) == script
    assert diag["argv"][1:] == [model]
    assert len(diag["argv"]) == 2
    assert diag["isolated"] is True
    assert diag["no_user_site"] is True
    assert Path(diag["cwd"]).resolve() == detector._NEUTRAL_CWD.resolve()
    child_env = {key.upper(): value for key, value in diag["env"].items()}
    assert set(child_env) <= {key.upper() for key in detector._ENV_ALLOWLIST}
    for hidden in (
        "PRISM_PRIVATE_SEED",
        "PRISM_PRIVATE_SCENE",
        "PRISM_PRIVATE_LABEL",
        "PRISM_PRIVATE_TEMP",
        "PYTHONPATH",
        "PATH",
    ):
        assert hidden not in child_env
    assert child_env == {
        key.upper(): value for key, value in detector._worker_environment().items()
    }

    monkeypatch.setenv("PRISM_PRIVATE_SEED", "9999")
    monkeypatch.setenv("PRISM_PRIVATE_SCENE", "absent_full_other_secret")
    monkeypatch.setenv("PRISM_PRIVATE_LABEL", "GO")
    second = detect(obs, vision_python=Path(sys.executable), model=model)
    assert second.prediction == first.prediction
    assert second.stdout == first.stdout
    assert second.stderr == first.stderr
    assert second.provenance == first.provenance


def test_worker_module_import_loads_no_vision_or_private_modules():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import prism._model_screen_worker; "
        "print(sorted(n for n in sys.modules if n.startswith('prism') or "
        "n.split('.')[0] in {'mujoco','research','torch','torchvision','policy',"
        "'scenario','world','registry','guard'}))"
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
    assert loaded == [
        "prism",
        "prism._detector_worker",
        "prism._model_screen_worker",
        "prism.observation",
    ]


# ---------------------------------------------------------------------------
# Reply validation, failure retention and edge outputs
# ---------------------------------------------------------------------------

def test_malformed_replies_preserve_raw_evidence_and_reasons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    obs = _obs()
    model = "fasterrcnn"
    base = _valid_record(model, obs)
    compact = _json_bytes(base)[:-1]

    def mutated(mutate):
        record = copy.deepcopy(base)
        mutate(record)
        return _json_bytes(record)

    cases: list[tuple[str, bytes, str]] = []
    cases.append(("invalid_utf8", b"\xff\xfe", "UTF-8"))
    cases.append(("empty", b"", "exactly one JSON result"))
    cases.append(
        (
            "duplicate_key",
            b'{"schema":"prism-detector-result-v1","schema":"prism-detector-result-v1"}',
            "duplicate JSON key",
        )
    )
    cases.append(
        (
            "multiple_records_line",
            compact + compact,
            "multiple records or trailing data",
        )
    )
    cases.append(
        ("multiple_records_lines", compact + b"\n" + compact, "exactly one JSON result")
    )
    cases.append(
        ("nan_constant", compact.replace(b'"forward":2.0', b'"forward":NaN'), "nonfinite")
    )
    cases.append(
        (
            "infinite_overflow",
            compact.replace(b'"forward":2.0', b'"forward":1e400'),
            "nonfinite",
        )
    )
    cases.append(
        ("extra_top_field", mutated(lambda r: r.__setitem__("extra", 1)), "malformed worker result fields")
    )
    cases.append(
        ("missing_top_field", mutated(lambda r: r.pop("schema")), "malformed worker result fields")
    )
    cases.append(
        ("wrong_schema", mutated(lambda r: r.__setitem__("schema", "other")), "schema")
    )
    cases.append(
        ("wrong_digest", mutated(lambda r: r.__setitem__("pixel_sha256", "0" * 64)), "digest")
    )
    cases.append(
        ("digest_not_string", mutated(lambda r: r.__setitem__("pixel_sha256", 1)), "digest")
    )
    cases.append(
        ("extra_provenance", mutated(lambda r: r["provenance"].__setitem__("extra", 1)), "provenance")
    )
    cases.append(
        ("missing_provenance", mutated(lambda r: r["provenance"].pop("device")), "provenance")
    )
    cases.append(
        ("wrong_python", mutated(lambda r: r["provenance"].__setitem__("python", "3.12.10")), "provenance mismatch: python")
    )
    cases.append(
        ("wrong_numpy", mutated(lambda r: r["provenance"].__setitem__("numpy", "2.2.6")), "provenance mismatch: numpy")
    )
    cases.append(
        ("wrong_torch", mutated(lambda r: r["provenance"].__setitem__("torch", "2.10.0")), "provenance mismatch: torch")
    )
    cases.append(
        ("wrong_torchvision", mutated(lambda r: r["provenance"].__setitem__("torchvision", "0.25.0")), "provenance mismatch: torchvision")
    )
    cases.append(
        ("wrong_weights_hash", mutated(lambda r: r["provenance"].__setitem__("weights_sha256", "a" * 64)), "provenance mismatch: weights_sha256")
    )
    cases.append(
        ("cross_model_metadata", mutated(lambda r: r["provenance"].update({"model": model_screen.FIXED_PROVENANCE_BY_MODEL["ssdlite"]["model"], "transform": model_screen.FIXED_PROVENANCE_BY_MODEL["ssdlite"]["transform"]})), "provenance mismatch: model")
    )
    cases.append(
        ("wrong_weights_enum", mutated(lambda r: r["provenance"].__setitem__("weights", "DEFAULT")), "provenance mismatch: weights")
    )
    cases.append(
        ("wrong_device", mutated(lambda r: r["provenance"].__setitem__("device", "cuda")), "provenance mismatch: device")
    )
    cases.append(
        ("wrong_transform", mutated(lambda r: r["provenance"].__setitem__("transform", "other")), "provenance mismatch: transform")
    )
    cases.append(
        ("wrong_eval_bool_truthy", mutated(lambda r: r["provenance"].__setitem__("eval_mode", 1)), "provenance mismatch: eval_mode")
    )
    cases.append(
        ("wrong_inference_mode", mutated(lambda r: r["provenance"].__setitem__("inference_mode", False)), "provenance mismatch: inference_mode")
    )
    cases.append(
        ("wrong_backbone_pretrained", mutated(lambda r: r["provenance"].__setitem__("backbone_pretrained", True)), "provenance mismatch: backbone_pretrained")
    )
    cases.append(
        ("wrong_weights_only", mutated(lambda r: r["provenance"].__setitem__("weights_only_load", False)), "provenance mismatch: weights_only_load")
    )
    cases.append(
        ("wrong_configured_threads", mutated(lambda r: r["provenance"].__setitem__("configured_torch_threads", 1)), "provenance mismatch: configured_torch_threads")
    )
    cases.append(
        ("thread_bool", mutated(lambda r: r["provenance"].__setitem__("torch_threads", True)), "provenance mismatch: torch_threads")
    )
    cases.append(
        ("wrong_executable", mutated(lambda r: r["provenance"].__setitem__("python_executable", str((ROOT / "src" / "prism" / "observation.py").resolve()))), "provenance mismatch: python_executable")
    )
    cases.append(
        ("wrong_venv", mutated(lambda r: r["provenance"].__setitem__("venv_prefix", str(Path(sys.prefix).resolve().parent))), "provenance mismatch: venv_prefix")
    )
    cases.append(
        ("relative_executable", mutated(lambda r: r["provenance"].__setitem__("python_executable", "python.exe")), "provenance mismatch: python_executable")
    )
    cases.append(
        ("extra_timing", mutated(lambda r: r["timings_ms"].__setitem__("extra", 1.0)), "timing fields")
    )
    cases.append(
        ("missing_timing", mutated(lambda r: r["timings_ms"].pop("transform")), "timing fields")
    )
    cases.append(
        ("timing_negative", mutated(lambda r: r["timings_ms"].__setitem__("transform", -0.1)), "timing")
    )
    cases.append(
        ("timing_string", mutated(lambda r: r["timings_ms"].__setitem__("transform", "0.1")), "timing")
    )
    cases.append(
        ("timing_bool", mutated(lambda r: r["timings_ms"].__setitem__("transform", True)), "timing")
    )
    cases.append(
        ("timing_none", mutated(lambda r: r["timings_ms"].__setitem__("transform", None)), "timing")
    )
    cases.append(
        ("timing_at_limit", mutated(lambda r: r["timings_ms"].__setitem__("forward", 180000.0)), "timing")
    )
    cases.append(
        ("timing_total_overflow", mutated(lambda r: r["timings_ms"].update({"model_load": 70000.0, "transform": 70000.0, "forward": 70000.0})), "timing")
    )
    cases.append(
        ("prediction_not_object", mutated(lambda r: r.__setitem__("prediction", [])), "malformed worker prediction")
    )
    cases.append(
        ("prediction_extra_key", mutated(lambda r: r["prediction"].__setitem__("extra", [])), "malformed worker prediction")
    )
    cases.append(
        ("prediction_label_na", mutated(lambda r: r["prediction"].__setitem__("labels", [12])), "malformed worker prediction")
    )
    cases.append(
        ("prediction_zero_area", mutated(lambda r: r["prediction"].__setitem__("boxes", [[5.0, 5.0, 5.0, 6.0]])), "malformed worker prediction")
    )
    cases.append(
        ("prediction_bool_box", mutated(lambda r: r["prediction"].__setitem__("boxes", [[True, 2.0, 3.0, 4.0]])), "malformed worker prediction")
    )
    cases.append(
        ("prediction_box_out_of_bounds", mutated(lambda r: r["prediction"].__setitem__("boxes", [[1234.5, 2.0, 3.0, 4.0]])), "malformed worker prediction")
    )

    for index, (name, stdout, expected) in enumerate(cases):
        case_dir = tmp_path / f"case_{index:02d}"
        case_dir.mkdir()
        _write_fake_worker(case_dir, monkeypatch, stdout, b"diag-" + name.encode(), 0)
        with pytest.raises(DetectorError) as caught:
            detect(obs, vision_python=Path(sys.executable), model=model)
        error = caught.value
        assert type(error) is DetectorError, name
        assert error.stdout == stdout, name
        assert error.stderr == b"diag-" + name.encode(), name
        assert error.exit_code == 0, name
        assert expected.lower() in error.reason.lower(), (name, error.reason)
        assert "1234.5" not in error.reason, name
        assert "0.99" not in error.reason, name
        assert "diag-" not in error.reason, name


@pytest.mark.parametrize("model", ["fasterrcnn", "retinanet"])
def test_empty_and_nonempty_valid_outputs_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
):
    obs = _obs()
    predictions = [
        {"boxes": [], "labels": [], "scores": []},
        {"boxes": [[0, 0, 320, 320]], "labels": [90], "scores": [1]},
    ]
    for index, prediction in enumerate(predictions):
        case_dir = tmp_path / f"valid_{index}"
        case_dir.mkdir()
        record = _valid_record(model, obs, prediction)
        record["timings_ms"] = {"model_load": 0, "transform": 0.0, "forward": 1}
        stdout = _json_bytes(record)
        _write_fake_worker(case_dir, monkeypatch, stdout, b"", 0)
        result = detect(obs, vision_python=Path(sys.executable), model=model)
        assert type(result) is DetectorResult
        assert result.prediction == prediction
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
        assert result.provenance["model"] == model_screen.MODEL_SPECS[model]["model"]


def test_timeout_failure_preserves_partial_bytes_without_echo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(model_screen, "WORKER_TIMEOUT_S", 0.4)
    secret_stdout = b'{"boxes":[[1.0,2.0,3.0,4.0]],"labels":[1],"scores":[0.99]}'
    _write_fake_worker(
        tmp_path, monkeypatch, secret_stdout, b"partial-stderr", 0, sleep=10.0
    )
    with pytest.raises(DetectorError) as caught:
        detect(_obs(), vision_python=Path(sys.executable), model="fasterrcnn")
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
    monkeypatch.setattr(model_screen, "WORKER_TIMEOUT_S", 0.5)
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
        detect(_obs(), vision_python=Path(sys.executable), model="retinanet")
    elapsed = time.perf_counter() - started
    error = caught.value
    assert type(error) is DetectorError
    assert error.reason == "worker timed out"
    assert error.stdout == secret_stdout
    assert error.stderr == b"pre-read-stderr"
    assert error.exit_code is not None
    assert elapsed < 1.5, f"blocked stdin write exceeded deadline: {elapsed:.3f}s"
    assert "0.88" not in str(error)
    assert "pre-read-stderr" not in str(error)


def test_nonzero_exit_failure_preserves_stdout_stderr_and_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    triples = [
        ("nonzero", _json_bytes(_valid_record("fasterrcnn", _obs())), b"worker diagnostics", 3),
        ("nonzero_no_stdout", b"", b"fatal: hidden reason", 7),
    ]
    for name, stdout, stderr, code in triples:
        case_dir = tmp_path / name
        case_dir.mkdir()
        _write_fake_worker(case_dir, monkeypatch, stdout, stderr, code)
        with pytest.raises(DetectorError) as caught:
            detect(_obs(), vision_python=Path(sys.executable), model="fasterrcnn")
        error = caught.value
        assert error.reason == f"worker exited with code {code}"
        assert error.stdout == stdout
        assert error.stderr == stderr
        assert error.exit_code == code
        assert "hidden reason" not in str(error)
        assert "worker diagnostics" not in str(error)


# ---------------------------------------------------------------------------
# Worker packet/model argument rejections before weights or model load
# ---------------------------------------------------------------------------

def _run_actual_worker(args: list[str], packet: bytes) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", str(WORKER_PATH), *args],
        input=packet,
        capture_output=True,
        timeout=30,
        env=detector._worker_environment(),
        cwd=str(detector._NEUTRAL_CWD),
    )


def test_actual_worker_rejects_bad_arguments_and_packets_before_loading():
    obs = _obs()
    valid = obs.to_bytes()
    bad_header = b"PRISM-RGB2\n" + obs.pixels
    arg_cases = [
        ([], "exactly one model name"),
        (["fasterrcnn", "extra"], "exactly one model name"),
        (["yolo"], "unsupported model name"),
    ]
    for args, expected in arg_cases:
        result = _run_actual_worker(args, valid)
        assert result.returncode != 0, args
        assert result.stdout == b"", args
        assert expected.encode("utf-8") in result.stderr
        assert b"weights" not in result.stderr

    packet_cases = [
        ("empty", b"", "payload must be 307211 bytes"),
        ("truncated", valid[:-1], "payload must be 307211 bytes"),
        ("bad_header", bad_header, "unsupported observation header or version"),
        ("trailing_byte", valid + b"x", "trailing data after observation packet"),
        ("oversized", b"A" * 400000, "trailing data after observation packet"),
    ]
    for name, packet, expected in packet_cases:
        for model in ("fasterrcnn", "retinanet"):
            result = _run_actual_worker([model], packet)
            assert result.returncode != 0, (name, model)
            assert result.stdout == b"", (name, model)
            assert result.stderr, (name, model)
            assert expected.encode("utf-8") in result.stderr, (name, model, result.stderr)
            assert b"AAAA" not in result.stderr, (name, model)
            assert b"PRISM-RGB" not in result.stderr, (name, model)
            assert b"weights" not in result.stderr, (name, model)
            assert len(result.stderr) < 2000, (name, model)


# ---------------------------------------------------------------------------
# Worker weight pin, corruption, mock-only loading and provenance
# ---------------------------------------------------------------------------

def test_worker_check_weights_missing_corruption_and_valid_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(_model_screen_worker, "CHECKPOINT_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="cached fasterrcnn weights not found"):
        _model_screen_worker._check_weights("fasterrcnn")
    with pytest.raises(FileNotFoundError, match="cached retinanet weights not found"):
        _model_screen_worker._check_weights("retinanet")

    corrupt = tmp_path / _model_screen_worker.MODEL_SPECS["retinanet"]["filename"]
    corrupt.write_bytes(b"not the pinned checkpoint")
    with pytest.raises(RuntimeError, match="cached retinanet weights SHA-256 mismatch"):
        _model_screen_worker._check_weights("retinanet")

    fake_bytes = b"mock checkpoint bytes for pin test" * 1000
    valid = tmp_path / _model_screen_worker.MODEL_SPECS["fasterrcnn"]["filename"]
    valid.write_bytes(fake_bytes)
    expected_digest = hashlib.sha256(fake_bytes).hexdigest()
    monkeypatch.setitem(
        _model_screen_worker.MODEL_SPECS["fasterrcnn"],
        "weights_sha256",
        expected_digest,
    )
    path, digest = _model_screen_worker._check_weights("fasterrcnn")
    assert path == valid
    assert digest == expected_digest


def _model_fakes(
    model: str,
    *,
    net_name: str | None = None,
    transform_name: str | None = None,
    state: object = None,
    load_exception: Exception | None = None,
    constructor_exception: Exception | None = None,
    post_training: bool = False,
    reported_threads: int | None = None,
    cpu_parameter: bool = True,
    own_get_state_dict: bool = False,
):
    spec = _model_screen_worker.MODEL_SPECS[model]
    records: dict = {}
    valid_state = {"mock_weight": 1} if state is None else state

    transform_obj = type(transform_name or spec["transform_class"], (), {})()

    class BaseWeights:
        meta = {"categories": ["background"] * 91}

        def transforms(self):
            records["transforms_called"] = True
            return transform_obj

        def get_state_dict(self, *args, **kwargs):
            records["original_get_state_dict_called"] = (args, kwargs)
            raise AssertionError("pretrained download path called")

    if own_get_state_dict:

        class MockWeights(BaseWeights):
            def get_state_dict(self, *args, **kwargs):
                return BaseWeights.get_state_dict(self, *args, **kwargs)
    else:

        class MockWeights(BaseWeights):
            pass

    weights_obj = MockWeights()
    weights_type = type(weights_obj)
    records["weights_obj"] = weights_obj
    records["weights_type"] = weights_type
    records["weights_had_own"] = "get_state_dict" in weights_type.__dict__
    records["weights_original_get_state_dict"] = weights_type.get_state_dict
    weights_enum = types.SimpleNamespace(COCO_V1=weights_obj)

    class FakeNet:
        def __init__(self, weights=None, weights_backbone=None):
            self.training = True

        def load_state_dict(self, state_arg, strict=False):
            records["load_state_dict"] = (state_arg, strict)
            if load_exception is not None:
                raise load_exception
            return None

        def eval(self):
            self.training = post_training
            return self

        def parameters(self):
            device_type = "cpu" if cpu_parameter else "cuda"
            return iter([types.SimpleNamespace(device=types.SimpleNamespace(type=device_type))])

    net_cls = type(net_name or spec["net_class"], (FakeNet,), {})
    net_holder: dict = {}

    def constructor(weights=None, weights_backbone=None):
        records["constructor"] = (weights, weights_backbone)
        records["get_state_dict_state"] = (
            weights.get_state_dict(progress=True, check_hash=True)
            if weights is not None
            else "not-called"
        )
        if constructor_exception is not None:
            raise constructor_exception
        net = net_cls(weights=weights, weights_backbone=weights_backbone)
        net_holder["net"] = net
        return net

    detection = types.SimpleNamespace(
        **{
            spec["weights_enum"]: weights_enum,
            spec["constructor"]: constructor,
        }
    )

    class FakeTorch:
        __version__ = "2.10.0+cpu"

        def __init__(self):
            self.threads = 4
            self.load_calls: list[tuple] = []

        def set_num_threads(self, value):
            records["set_num_threads"] = value
            self.threads = value

        def get_num_threads(self):
            return self.threads if reported_threads is None else reported_threads

        def load(self, path, map_location=None, weights_only=False):
            self.load_calls.append((path, map_location, weights_only))
            return valid_state

    return FakeTorch(), detection, records, transform_obj, net_holder


@pytest.mark.parametrize("model", ["ssdlite", "fasterrcnn", "retinanet"])
def test_worker_load_model_mock_only_strict_state_and_checks(
    tmp_path: Path, model: str
):
    torch, detection, records, transform_obj, net_holder = _model_fakes(model)
    checkpoint = tmp_path / "mock.pth"
    net, transform, load_ms = _model_screen_worker._load_model(
        torch, detection, model, checkpoint
    )
    assert net is net_holder["net"]
    assert transform is transform_obj
    assert type(load_ms) is float and math.isfinite(load_ms) and load_ms >= 0.0
    assert records["constructor"] == (records["weights_obj"], None)
    assert records["get_state_dict_state"] == {"mock_weight": 1}
    assert "original_get_state_dict_called" not in records
    assert records["set_num_threads"] == 4
    assert records["transforms_called"] is True
    assert torch.load_calls == [(str(checkpoint), "cpu", True)]
    assert records["load_state_dict"] == ({"mock_weight": 1}, True)
    assert net.training is False
    assert type(net).__name__ == _model_screen_worker.MODEL_SPECS[model]["net_class"]
    assert type(transform).__name__ == "ObjectDetection"
    assert records["weights_type"].get_state_dict is records[
        "weights_original_get_state_dict"
    ]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"net_name": "WrongNet"}, "model identity mismatch"),
        ({"transform_name": "WrongTransform"}, "transform identity mismatch"),
        ({"state": [1, 2, 3]}, "not a state dict"),
        ({"constructor_exception": RuntimeError("constructor failed")}, "constructor failed"),
        ({"load_exception": RuntimeError("missing key")}, "missing key"),
        ({"post_training": True}, "eval mode"),
        ({"reported_threads": 1}, "thread configuration"),
        ({"cpu_parameter": False}, "not on CPU"),
    ],
)
def test_worker_load_model_rejects_identity_state_and_environment_faults(
    tmp_path: Path, kwargs: dict, message: str
):
    torch, detection, records, _transform, _holder = _model_fakes(
        "fasterrcnn", **kwargs
    )
    with pytest.raises(RuntimeError) as caught:
        _model_screen_worker._load_model(
            torch, detection, "fasterrcnn", tmp_path / "mock.pth"
        )
    assert message in str(caught.value)
    if kwargs.get("state") == [1, 2, 3]:
        assert "constructor" not in records
    weights_type = records["weights_type"]
    assert weights_type.get_state_dict is records["weights_original_get_state_dict"]
    assert ("get_state_dict" in weights_type.__dict__) == records["weights_had_own"]


@pytest.mark.parametrize("own_get_state_dict", [False, True])
def test_native_pretrained_constructor_binds_verified_state_and_restores_enum(
    tmp_path: Path, own_get_state_dict: bool
):
    torch, detection, records, _transform, _holder = _model_fakes(
        "fasterrcnn", own_get_state_dict=own_get_state_dict
    )
    checkpoint = tmp_path / "mock.pth"
    _model_screen_worker._load_model(torch, detection, "fasterrcnn", checkpoint)
    weights = records["weights_obj"]
    assert records["constructor"] == (weights, None)
    assert records["get_state_dict_state"] == {"mock_weight": 1}
    assert "original_get_state_dict_called" not in records
    assert torch.load_calls == [(str(checkpoint), "cpu", True)]
    assert type(weights).get_state_dict is records[
        "weights_original_get_state_dict"
    ]
    assert ("get_state_dict" in type(weights).__dict__) == records["weights_had_own"]
    with pytest.raises(AssertionError, match="pretrained download path called"):
        weights.get_state_dict(progress=True, check_hash=True)


def test_worker_detect_once_records_provenance_and_checks_weights_first(
    monkeypatch: pytest.MonkeyPatch
):
    obs = _obs()
    fake_venv = Path(sys.prefix).resolve()
    versioned = lambda value: types.SimpleNamespace(__version__=value)
    digest = model_screen.MODEL_SPECS["retinanet"]["weights_sha256"]
    monkeypatch.setattr(
        _model_screen_worker,
        "_check_weights",
        lambda model: (Path("mock.pth"), digest),
    )
    calls = []

    def fake_load(torch, detection, model, checkpoint_path):
        calls.append(("load", model, detection, checkpoint_path))
        return (
            types.SimpleNamespace(training=False),
            object(),
            12.5,
        )

    def fake_infer(observation, torch, net, transform):
        calls.append(("infer", observation))
        return (
            {"boxes": [], "labels": [], "scores": []},
            0.25,
            1.75,
            True,
        )

    fake_torch = types.SimpleNamespace(
        get_num_threads=lambda: 4,
        __version__="2.10.0+cpu",
    )
    monkeypatch.setattr(_model_screen_worker, "_import_detection", lambda: "DET")
    monkeypatch.setattr(_model_screen_worker, "_load_model", fake_load)
    # fake_load ignores its torch argument; provide it through detect_once environment.
    monkeypatch.setattr(
        _model_screen_worker,
        "_check_environment",
        lambda: (
            versioned("2.4.6"),
            fake_torch,
            versioned("0.25.0+cpu"),
            fake_venv,
        ),
    )
    monkeypatch.setattr(_model_screen_worker, "_infer", fake_infer)

    record = _model_screen_worker.detect_once(obs, "retinanet")
    assert set(record) == {"schema", "pixel_sha256", "prediction", "provenance", "timings_ms"}
    assert record["schema"] == "prism-detector-result-v1"
    assert record["pixel_sha256"] == hashlib.sha256(obs.pixels).hexdigest()
    assert record["prediction"] == {"boxes": [], "labels": [], "scores": []}
    assert record["timings_ms"] == {
        "model_load": 12.5,
        "transform": 0.25,
        "forward": 1.75,
    }
    provenance = record["provenance"]
    assert provenance["model"] == "retinanet_resnet50_fpn_v2"
    assert provenance["weights"] == "COCO_V1"
    assert provenance["weights_sha256"] == digest
    assert provenance["transform"] == model_screen.MODEL_SPECS["retinanet"]["transform"]
    assert provenance["weights_only_load"] is True
    assert provenance["backbone_pretrained"] is False
    assert provenance["device"] == "cpu"
    assert provenance["eval_mode"] is True
    assert provenance["inference_mode"] is True
    assert provenance["configured_torch_threads"] == 4
    assert provenance["torch_threads"] == 4
    assert provenance["numpy"] == "2.4.6"
    assert provenance["torch"] == "2.10.0+cpu"
    assert provenance["torchvision"] == "0.25.0+cpu"
    assert provenance["python_executable"] == str(Path(sys.executable).resolve())
    assert provenance["venv_prefix"] == str(fake_venv)
    assert calls == [("load", "retinanet", "DET", Path("mock.pth")), ("infer", obs)]

    def corrupt(model):
        raise RuntimeError("cached fasterrcnn weights SHA-256 mismatch")

    monkeypatch.setattr(_model_screen_worker, "_check_weights", corrupt)
    monkeypatch.setattr(
        _model_screen_worker,
        "_import_detection",
        lambda: (_ for _ in ()).throw(AssertionError("deserialization started")),
    )
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        _model_screen_worker.detect_once(obs, "fasterrcnn")
