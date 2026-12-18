"""PRISM-TASK-0064: isolated local M1 detector adapters.

Public API:
- `detect(observation, *, vision_python, model)` selects one of the three pinned
  torchvision detectors. SSDLite delegates to the existing detector adapter; Faster
  R-CNN and RetinaNet run one fresh isolated CPU worker each and return the same
  validated `prism.detector.DetectorResult`.
- Every failure raises `prism.detector.DetectorError` retaining available stdout,
  stderr and exit code. Native worker stdout is one strict JSON record with
  `pixel_sha256`, `prediction`, `provenance` and `timings_ms`.
"""

from __future__ import annotations

import hashlib
import subprocess
import time
from pathlib import Path
from typing import Any

from prism import detector
from prism.detector import DetectorError, DetectorResult
from prism.observation import Observation

__all__ = (
    "MODEL_NAMES",
    "MODEL_SPECS",
    "FIXED_PROVENANCE_BY_MODEL",
    "SCHEMA",
    "WORKER_TIMEOUT_S",
    "TORCH_THREADS",
    "detect",
)

SCHEMA = detector.SCHEMA
WORKER_TIMEOUT_S = 180.0
TORCH_THREADS = detector.TORCH_THREADS
_NEUTRAL_CWD = detector._NEUTRAL_CWD
_WORKER_PATH = Path(__file__).resolve().with_name("_model_screen_worker.py")

MODEL_NAMES = ("ssdlite", "fasterrcnn", "retinanet")
MODEL_SPECS: dict[str, dict[str, str]] = {
    "ssdlite": {
        "model": "ssdlite320_mobilenet_v3_large",
        "weights": "COCO_V1",
        "filename": detector.WEIGHTS_FILENAME,
        "weights_sha256": detector.WEIGHTS_SHA256,
        "transform": detector.FIXED_PROVENANCE["transform"],
    },
    "fasterrcnn": {
        "model": "fasterrcnn_mobilenet_v3_large_320_fpn",
        "weights": "COCO_V1",
        "filename": "fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth",
        "weights_sha256": (
            "907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5"
        ),
        "transform": (
            "FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1.transforms()"
        ),
    },
    "retinanet": {
        "model": "retinanet_resnet50_fpn_v2",
        "weights": "COCO_V1",
        "filename": "retinanet_resnet50_fpn_v2_coco-5905b1c5.pth",
        "weights_sha256": (
            "5905b1c544219215e544dbe319720397bc4e68de61a733a59350d7976645b769"
        ),
        "transform": "RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1.transforms()",
    },
}


def _fixed_provenance(model: str) -> dict[str, Any]:
    spec = MODEL_SPECS[model]
    fixed = dict(detector.FIXED_PROVENANCE)
    fixed["model"] = spec["model"]
    fixed["weights"] = spec["weights"]
    fixed["weights_sha256"] = spec["weights_sha256"]
    fixed["transform"] = spec["transform"]
    return fixed


FIXED_PROVENANCE_BY_MODEL = {
    model: _fixed_provenance(model) for model in MODEL_NAMES
}


def _validate_provenance(
    provenance: Any, interpreter: Path, model: str
) -> dict[str, Any]:
    if type(provenance) is not dict or set(provenance) != detector.PROVENANCE_KEYS:
        raise ValueError("invalid worker provenance fields")
    expected = FIXED_PROVENANCE_BY_MODEL[model]
    clean: dict[str, Any] = {}
    for key, value_expected in expected.items():
        value = provenance[key]
        if type(value) is not type(value_expected) or value != value_expected:
            raise ValueError(f"worker provenance mismatch: {key}")
        clean[key] = value
    for key in ("python_executable", "venv_prefix"):
        value = provenance[key]
        if type(value) is not str or not Path(value).is_absolute():
            raise ValueError(f"worker provenance mismatch: {key}")
        clean[key] = value
    try:
        executable = Path(clean["python_executable"]).resolve(strict=True)
        prefix = Path(clean["venv_prefix"]).resolve(strict=True)
    except OSError:
        raise ValueError("worker provenance path unavailable") from None
    if executable != interpreter:
        raise ValueError("worker provenance mismatch: python_executable")
    if prefix != interpreter.parent.parent.resolve():
        raise ValueError("worker provenance mismatch: venv_prefix")
    return clean


def _decode_record(
    record: dict[str, Any], observation: Observation, interpreter: Path, model: str
) -> tuple[dict[str, list[Any]], dict[str, Any], dict[str, float], str]:
    if set(record) != detector.RECORD_KEYS:
        raise ValueError("malformed worker result fields")
    if type(record["schema"]) is not str or record["schema"] != SCHEMA:
        raise ValueError("worker result schema mismatch")
    expected_digest = hashlib.sha256(observation.pixels).hexdigest()
    digest = record["pixel_sha256"]
    if type(digest) is not str or digest != expected_digest:
        raise ValueError("worker input digest mismatch")
    try:
        prediction = detector.validate_prediction(record["prediction"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"malformed worker prediction: {exc}") from None
    provenance = _validate_provenance(record["provenance"], interpreter, model)
    timings = detector._validate_timings(record["timings_ms"])
    return prediction, provenance, timings, expected_digest


def detect(
    observation: Observation, *, vision_python: Path, model: str
) -> DetectorResult:
    """Run one pinned local detector through the existing or isolated adapter."""
    if type(model) is not str:
        raise TypeError("model must be a str")
    if model not in MODEL_SPECS:
        raise ValueError("unknown model")
    if type(observation) is not Observation:
        raise TypeError("observation must be an exact prism.observation.Observation")
    if not isinstance(vision_python, Path):
        raise TypeError("vision_python must be a pathlib.Path")
    if model == "ssdlite":
        return detector.detect(observation, vision_python=vision_python)

    start_ns = time.perf_counter_ns()
    try:
        interpreter = vision_python.resolve(strict=True)
    except OSError:
        raise DetectorError("vision interpreter unavailable") from None
    if not interpreter.is_file():
        raise DetectorError("vision interpreter unavailable")
    if not _NEUTRAL_CWD.is_dir():
        raise DetectorError("neutral working directory unavailable")

    payload = observation.to_bytes()
    try:
        process = subprocess.Popen(
            [str(interpreter), "-I", str(_WORKER_PATH), model],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(_NEUTRAL_CWD),
            env=detector._worker_environment(),
            shell=False,
        )
    except OSError as exc:
        raise DetectorError(f"worker launch failed ({type(exc).__name__})") from None

    watchdog = detector._KillWatchdog(process, WORKER_TIMEOUT_S)
    timed_out = False
    try:
        watchdog.start()
        try:
            stdout_bytes, stderr_bytes = process.communicate(payload, timeout=WORKER_TIMEOUT_S)
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            process.kill()
            remainder_out, remainder_err = process.communicate()
            stdout_bytes = remainder_out if remainder_out else (exc.output or b"")
            stderr_bytes = remainder_err if remainder_err else (exc.stderr or b"")
        else:
            timed_out = watchdog.fired
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()
    stdout_bytes = stdout_bytes or b""
    stderr_bytes = stderr_bytes or b""
    exit_code = process.returncode
    if timed_out:
        raise DetectorError(
            "worker timed out",
            stdout=stdout_bytes,
            stderr=stderr_bytes,
            exit_code=exit_code,
        )
    if exit_code != 0:
        raise DetectorError(
            f"worker exited with code {exit_code}",
            stdout=stdout_bytes,
            stderr=stderr_bytes,
            exit_code=exit_code,
        )
    try:
        record = detector._parse_stdout(stdout_bytes)
        prediction, provenance, timings, pixel_sha256 = _decode_record(
            record, observation, interpreter, model
        )
    except ValueError as exc:
        raise DetectorError(
            str(exc),
            stdout=stdout_bytes,
            stderr=stderr_bytes,
            exit_code=exit_code,
        ) from None
    parent_total_ms = (time.perf_counter_ns() - start_ns) / 1e6
    return DetectorResult(
        prediction=prediction,
        stdout=stdout_bytes,
        stderr=stderr_bytes,
        exit_code=exit_code,
        pixel_sha256=pixel_sha256,
        provenance=provenance,
        worker_timings_ms=timings,
        parent_total_ms=parent_total_ms,
    )
