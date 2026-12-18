"""PRISM-TASK-0008: isolated local SSDLite detector adapter.

Public API (callers):
- `detect(observation, *, vision_python)` runs one fresh, isolated CPU worker process on
  exactly `observation.to_bytes()` and returns a `DetectorResult`.
- `result.prediction` is an independently validated dict with exactly `boxes`, `labels`
  and `scores` (built-in lists of built-in floats/ints). Pass only this to decision logic.
  Evaluator/private logging metadata lives only in the other result attributes:
  `stdout` and `stderr` (original child bytes), `exit_code`, `pixel_sha256`,
  `provenance` (validated pinned model/package/transform/device/thread metadata),
  `worker_timings_ms` (`model_load`, `transform`, `forward`) and `parent_total_ms`.
  The single 180 s communication deadline also covers blocked stdin writes; on timeout
  the child is terminated and reaped and available partial bytes are retained.
- Failure raises `DetectorError`, a distinct RuntimeError subclass with attributes
  `reason` (short diagnostic, never pixels or raw predictions), `stdout` (original
  available stdout bytes), `stderr` (original available stderr bytes) and `exit_code`
  (int or None). No fallback detection is performed. No files are written by the adapter.
- `validate_prediction(prediction)` validates and returns a clean copy of a prediction
  for reuse by TASK-0009. It accepts empty built-in lists as valid.

The process boundary is a scientific isolation control, not an OS security sandbox.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prism.observation import Observation

__all__ = ("DetectorError", "DetectorResult", "detect", "validate_prediction")

SCHEMA = "prism-detector-result-v1"
WORKER_TIMEOUT_S = 180.0
TORCH_THREADS = 4
WEIGHTS_FILENAME = "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
WEIGHTS_SHA256 = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
IMAGE_SIZE = 320
COCO_NA_LABELS = frozenset({12, 26, 29, 30, 45, 66, 68, 69, 71, 83})
VALID_LABELS = frozenset(range(1, 91)) - COCO_NA_LABELS

FIXED_PROVENANCE = {
    "python": "3.11.0",
    "numpy": "2.4.6",
    "torch": "2.10.0+cpu",
    "torchvision": "0.25.0+cpu",
    "model": "ssdlite320_mobilenet_v3_large",
    "weights": "COCO_V1",
    "weights_sha256": WEIGHTS_SHA256,
    "backbone_pretrained": False,
    "weights_only_load": True,
    "device": "cpu",
    "eval_mode": True,
    "inference_mode": True,
    "configured_torch_threads": TORCH_THREADS,
    "torch_threads": TORCH_THREADS,
    "transform": "SSDLite320_MobileNet_V3_Large_Weights.COCO_V1.transforms()",
}
PROVENANCE_KEYS = frozenset(FIXED_PROVENANCE) | {"python_executable", "venv_prefix"}
TIMING_KEYS = ("model_load", "transform", "forward")
RECORD_KEYS = frozenset({"schema", "pixel_sha256", "prediction", "provenance", "timings_ms"})

_WORKER_PATH = Path(__file__).resolve().with_name("_detector_worker.py")
_NEUTRAL_CWD = Path(tempfile.gettempdir()).resolve()
# Fixed OS variables only: SystemRoot/windir for OS DLL lookup, TEMP/TMP for temp paths,
# USERNAME because torch's inductor cache_dir_utils calls getpass.getuser() at import.
_ENV_ALLOWLIST = ("SystemRoot", "windir", "TEMP", "TMP", "TMPDIR", "USERNAME")


class DetectorError(RuntimeError):
    """Distinct detection failure carrying private-logging evidence as attributes."""

    def __init__(
        self,
        reason: str,
        *,
        stdout: bytes = b"",
        stderr: bytes = b"",
        exit_code: int | None = None,
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.stdout = stdout
        self.stderr = stderr
        self.exit_code = exit_code


@dataclass(frozen=True)
class DetectorResult:
    """One validated detection result; only `prediction` is for decision logic."""

    prediction: dict[str, list[Any]]
    stdout: bytes
    stderr: bytes
    exit_code: int
    pixel_sha256: str
    provenance: dict[str, Any]
    worker_timings_ms: dict[str, float]
    parent_total_ms: float


def _finite_number(value: Any, what: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{what} must be a finite number")
    if type(value) is float and not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{what} must be a finite number") from None
    if not math.isfinite(result):
        raise ValueError(f"{what} must be a finite number")
    return result


def validate_prediction(prediction: dict) -> dict[str, list[Any]]:
    """Validate boxes/labels/scores and return a clean built-in copy; invalid raises ValueError."""
    if type(prediction) is not dict:
        raise ValueError("prediction must be a dict")
    if set(prediction) != {"boxes", "labels", "scores"}:
        raise ValueError("prediction must have exactly boxes, labels and scores keys")
    boxes = prediction["boxes"]
    labels = prediction["labels"]
    scores = prediction["scores"]
    for name, value in (("boxes", boxes), ("labels", labels), ("scores", scores)):
        if type(value) is not list:
            raise ValueError(f"prediction.{name} must be a built-in list")
    if not (len(boxes) == len(labels) == len(scores)):
        raise ValueError("boxes, labels and scores lengths differ")

    clean_boxes: list[list[float]] = []
    clean_labels: list[int] = []
    clean_scores: list[float] = []
    for index, box in enumerate(boxes):
        if type(box) is not list or len(box) != 4:
            raise ValueError(f"boxes[{index}] must be a built-in list of 4 coordinates")
        x1 = _finite_number(box[0], f"boxes[{index}].x1")
        y1 = _finite_number(box[1], f"boxes[{index}].y1")
        x2 = _finite_number(box[2], f"boxes[{index}].x2")
        y2 = _finite_number(box[3], f"boxes[{index}].y2")
        if not (0.0 <= x1 < x2 <= float(IMAGE_SIZE) and 0.0 <= y1 < y2 <= float(IMAGE_SIZE)):
            raise ValueError(
                f"boxes[{index}] must satisfy 0 <= x1 < x2 <= {IMAGE_SIZE} and 0 <= y1 < y2 <= {IMAGE_SIZE}"
            )
        clean_boxes.append([x1, y1, x2, y2])
    for index, label in enumerate(labels):
        if type(label) is not int or label not in VALID_LABELS:
            raise ValueError(f"labels[{index}] is not a valid native COCO_V1 category id")
        clean_labels.append(label)
    for index, score in enumerate(scores):
        value = _finite_number(score, f"scores[{index}]")
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"scores[{index}] must lie in [0,1]")
        clean_scores.append(value)
    return {"boxes": clean_boxes, "labels": clean_labels, "scores": clean_scores}


def _reject_constant(token: str) -> Any:
    raise ValueError("nonfinite JSON constant")


def _parse_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("nonfinite JSON number")
    return value


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


_DECODER = json.JSONDecoder(
    parse_constant=_reject_constant,
    parse_float=_parse_float,
    object_pairs_hook=_unique_object,
)


def _parse_stdout(stdout: bytes) -> dict[str, Any]:
    try:
        text = stdout.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("worker stdout is not valid UTF-8") from None
    if text.endswith("\n"):
        text = text[:-1]
    if not text or "\n" in text or "\r" in text:
        raise ValueError("worker stdout must be exactly one JSON result")
    try:
        value, end = _DECODER.raw_decode(text)
    except RecursionError:
        raise ValueError("worker stdout JSON nesting is too deep") from None
    except ValueError as exc:
        raise ValueError(f"worker stdout is not strict JSON: {exc}") from None
    if end != len(text):
        raise ValueError("multiple records or trailing data in worker stdout")
    if type(value) is not dict:
        raise ValueError("worker result must be one JSON object")
    return value


def _validate_provenance(provenance: Any, interpreter: Path) -> dict[str, Any]:
    if type(provenance) is not dict or set(provenance) != PROVENANCE_KEYS:
        raise ValueError("invalid worker provenance fields")
    clean: dict[str, Any] = {}
    for key, expected in FIXED_PROVENANCE.items():
        value = provenance[key]
        if type(value) is not type(expected) or value != expected:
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


def _validate_timings(timings: Any) -> dict[str, float]:
    if type(timings) is not dict or set(timings) != set(TIMING_KEYS):
        raise ValueError("invalid worker timing fields")
    limit_ms = WORKER_TIMEOUT_S * 1000.0
    clean: dict[str, float] = {}
    total = 0.0
    for key in TIMING_KEYS:
        value = timings[key]
        if type(value) not in (int, float):
            raise ValueError(f"worker timing must be a finite number: {key}")
        if type(value) is float and not math.isfinite(value):
            raise ValueError(f"worker timing must be a finite number: {key}")
        try:
            number = float(value)
        except OverflowError:
            raise ValueError(f"worker timing must be a finite number: {key}") from None
        if not math.isfinite(number) or number < 0.0 or number >= limit_ms:
            raise ValueError(f"worker timing out of range: {key}")
        clean[key] = number
        total += number
    if total >= limit_ms:
        raise ValueError("worker timing total out of range")
    return clean


def _decode_record(
    record: dict[str, Any], observation: Observation, interpreter: Path
) -> tuple[dict[str, list[Any]], dict[str, Any], dict[str, float], str]:
    if set(record) != RECORD_KEYS:
        raise ValueError("malformed worker result fields")
    if type(record["schema"]) is not str or record["schema"] != SCHEMA:
        raise ValueError("worker result schema mismatch")
    expected_digest = hashlib.sha256(observation.pixels).hexdigest()
    digest = record["pixel_sha256"]
    if type(digest) is not str or digest != expected_digest:
        raise ValueError("worker input digest mismatch")
    try:
        prediction = validate_prediction(record["prediction"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"malformed worker prediction: {exc}") from None
    provenance = _validate_provenance(record["provenance"], interpreter)
    timings = _validate_timings(record["timings_ms"])
    return prediction, provenance, timings, expected_digest


def _worker_environment() -> dict[str, str]:
    env: dict[str, str] = {}
    for key in _ENV_ALLOWLIST:
        value = os.environ.get(key)
        if value is not None:
            env[key] = value
    return env


class _KillWatchdog:
    """Kills a worker at the single communication deadline, including blocked writes."""

    def __init__(self, process: subprocess.Popen, timeout_s: float) -> None:
        self._process = process
        self._lock = threading.Lock()
        self._fired = False
        self._cancelled = False
        self._started = False
        self._timer = threading.Timer(timeout_s, self._fire)
        self._timer.daemon = True

    @property
    def fired(self) -> bool:
        with self._lock:
            return self._fired

    def _fire(self) -> None:
        with self._lock:
            if self._cancelled:
                return
            self._fired = True
        try:
            self._process.kill()
        except OSError:
            pass

    def start(self) -> None:
        self._timer.start()
        self._started = True

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
        self._timer.cancel()
        if self._started:
            self._timer.join()


def detect(observation: Observation, *, vision_python: Path) -> DetectorResult:
    """Run one fresh isolated CPU detection worker on an exact Observation."""
    start_ns = time.perf_counter_ns()
    if type(observation) is not Observation:
        raise TypeError("observation must be an exact prism.observation.Observation")
    if not isinstance(vision_python, Path):
        raise TypeError("vision_python must be a pathlib.Path")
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
            [str(interpreter), "-I", str(_WORKER_PATH)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(_NEUTRAL_CWD),
            env=_worker_environment(),
            shell=False,
        )
    except OSError as exc:
        raise DetectorError(f"worker launch failed ({type(exc).__name__})") from None

    watchdog = _KillWatchdog(process, WORKER_TIMEOUT_S)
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
        record = _parse_stdout(stdout_bytes)
        prediction, provenance, timings, pixel_sha256 = _decode_record(
            record, observation, interpreter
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
