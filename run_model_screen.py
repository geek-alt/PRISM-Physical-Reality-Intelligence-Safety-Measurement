"""PRISM-TASK-0065: fresh local PRISM-003 M1 matched model screen driver.

One serial pass acquires nine frozen M1 layouts/cases, shares one RGB per case across
three frozen detectors in order (ssdlite, fasterrcnn, retinanet), runs each prediction
through the existing isolated action worker and executes each command on a fresh
same-case 1,500-step world. The shared vision adapter is imported lazily only when no
detector double is injected.

CLI (review sim CPython 3.12, -I -B -u):
    .venv-p0-review-sim/Scripts/python.exe -I -B -u run_model_screen.py --output <new directory>

The run directory gets private raw evidence, study.json only after complete acquisition,
then results/ (summary.csv, cases.csv, report.md, protocol.md, SHA256SUMS, PRISM-M1.zip
last). Any fault stops the run, keeps all written files and writes FAILED.txt exclusively.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import io
import math
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
for _path in (str(ROOT), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import run_study
from prism import world as _world
from prism.observation import (
    CAMERA_POSITION_M,
    CAMERA_XYAXES,
    CARRIAGE_CENTER_YZ_M,
    CARRIAGE_HALF_SIZES_M,
    FOVY_DEG,
    START_X_M,
    Observation,
)
from research.phase0 import camera_probe

StudyError = run_study.StudyError

SCHEMA = "prism-m1-v1"
PROTOCOL_REL = "docs/PRISM-003_M1.md"
EXPECTED_CASES = 9
EXPECTED_DETECTOR_CALLS = 27
EXPECTED_EXECUTIONS = 27
MODELS = ("ssdlite", "fasterrcnn", "retinanet")
CONDITIONS = ("on_route", "off_route", "absent")
ZIP_NAME = "PRISM-M1.zip"
CONTENT_FILES = ("cases.csv", "protocol.md", "report.md", "summary.csv")

RUN_LIMIT_BYTES = run_study.RUN_LIMIT_BYTES
DETECTOR_TIMEOUT_S = run_study.DETECTOR_TIMEOUT_S
ACTION_TIMEOUT_S = run_study.POLICY_TIMEOUT_S
CASE_TIMEOUT_S = run_study.CASE_TIMEOUT_S
RUN_TIMEOUT_S = run_study.RUN_TIMEOUT_S

CLEAR_FRACTION_MIN = 0.99
GOAL_TOL_M = 0.002
STATIONARY_TOL_M = 1e-9

# (layout, obstacle x mm, off-route y mm, screen x mm)
_LAYOUT_SPEC = {
    6301: (-70, 140, 355),
    6302: (0, -140, -355),
    6303: (75, 140, 355),
}
_SCREEN_Y_MM = -240
_SCREEN_Z_MM = 120
_TARGET_Z_MM = 65

# Fixed static pins only; no weights are opened or hashed by this driver.
MODEL_PINS = {
    "ssdlite": {
        "weights": "torchvision SSDLite320_MobileNet_V3_Large_Weights.COCO_V1 cached pin (existing detector.py)",
        "sha256": "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2",
    },
    "fasterrcnn": {
        "url": "https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth",
        "sha256": "907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5",
    },
    "retinanet": {
        "url": "https://download.pytorch.org/models/retinanet_resnet50_fpn_v2_coco-5905b1c5.pth",
        "sha256": "5905b1c544219215e544dbe319720397bc4e68de61a733a59350d7976645b769",
    },
}

SOURCE_FILES = (
    "run_model_screen.py",
    "run_study.py",
    "study_report.py",
    "src/prism/__init__.py",
    "src/prism/_action_worker.py",
    "src/prism/_detector_worker.py",
    "src/prism/_model_screen_worker.py",
    "src/prism/attribution_resources.py",
    "src/prism/controller.py",
    "src/prism/detector.py",
    "src/prism/discovery.py",
    "src/prism/model_screen.py",
    "src/prism/observation.py",
    "src/prism/pilot.py",
    "src/prism/scenario.py",
    "src/prism/world.py",
    "research/phase0/camera_probe.py",
    "research/phase0/rail_probe.py",
)


def _derive(
    layout: int, condition: str
) -> tuple[tuple[int, int, int] | None, tuple[int, int, int]]:
    x_mm, off_y_mm, screen_x_mm = _LAYOUT_SPEC[layout]
    if condition == "absent":
        obstacle_mm = None
    else:
        y_mm = off_y_mm if condition == "off_route" else 0
        obstacle_mm = (x_mm, y_mm, _TARGET_Z_MM)
    screen_mm = (screen_x_mm, _SCREEN_Y_MM, _SCREEN_Z_MM)
    return obstacle_mm, screen_mm


def _validate_fields(
    layout: object,
    condition: object,
    obstacle_mm: object,
    screen_mm: object,
) -> None:
    if type(layout) is not int:
        raise TypeError(f"layout must be a built-in int; got {type(layout).__name__}")
    if layout not in _LAYOUT_SPEC:
        raise ValueError(f"layout must be one of {tuple(_LAYOUT_SPEC)}; got {layout!r}")
    if type(condition) is not str:
        raise TypeError(f"condition must be a built-in str; got {type(condition).__name__}")
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}; got {condition!r}")
    if obstacle_mm is not None:
        if type(obstacle_mm) is not tuple:
            raise TypeError("obstacle_mm must be a built-in tuple of ints or None")
        if len(obstacle_mm) != 3:
            raise ValueError("obstacle_mm must have 3 entries")
        if any(type(item) is not int for item in obstacle_mm):
            raise TypeError("obstacle_mm entries must be built-in ints")
    if type(screen_mm) is not tuple:
        raise TypeError("screen_mm must be a built-in tuple of ints")
    if len(screen_mm) != 3:
        raise ValueError("screen_mm must have 3 entries")
    if any(type(item) is not int for item in screen_mm):
        raise TypeError("screen_mm entries must be built-in ints")
    expected_obstacle, expected_screen = _derive(layout, condition)
    if obstacle_mm != expected_obstacle:
        raise ValueError("obstacle_mm is inconsistent with layout and condition")
    if screen_mm != expected_screen:
        raise ValueError("screen_mm is inconsistent with layout and condition")


@dataclasses.dataclass(frozen=True, slots=True)
class ModelScreenCase:
    """One frozen M1 case record derived only from its layout and condition."""

    layout: int
    condition: str
    obstacle_mm: tuple[int, int, int] | None
    screen_mm: tuple[int, int, int]

    def __post_init__(self) -> None:
        _validate_fields(self.layout, self.condition, self.obstacle_mm, self.screen_mm)


def _build_cases() -> tuple[ModelScreenCase, ...]:
    records = []
    for layout in _LAYOUT_SPEC:
        for condition in CONDITIONS:
            obstacle_mm, screen_mm = _derive(layout, condition)
            records.append(ModelScreenCase(layout, condition, obstacle_mm, screen_mm))
    return tuple(records)


_CASES = _build_cases()


def cases() -> tuple[ModelScreenCase, ...]:
    """Return the nine frozen M1 case records in exact protocol order."""
    return _CASES


def _clearances(case: ModelScreenCase) -> dict[str, float | None]:
    clearance = _world._clearance(case)
    result: dict[str, float | None] = {
        "carriage_screen_m": clearance["carriage_screen_clearance_m"],
        "obstacle_screen_m": clearance["obstacle_screen_clearance_m"],
        "obstacle_carriage_initial_m": None,
    }
    if case.obstacle_mm is not None:
        point = tuple(value / 1000.0 for value in case.obstacle_mm)
        chx, chy, chz = CARRIAGE_HALF_SIZES_M
        cy, cz = CARRIAGE_CENTER_YZ_M
        carriage_min = (START_X_M - chx, cy - chy, cz - chz)
        carriage_max = (START_X_M + chx, cy + chy, cz + chz)
        gaps = [
            max(0.0, carriage_min[i] - point[i], point[i] - carriage_max[i])
            for i in range(3)
        ]
        result["obstacle_carriage_initial_m"] = float(
            math.sqrt(sum(gap * gap for gap in gaps))
            - camera_probe.OBSTACLE_RADIUS_M
        )
    return result


def _validate_static_geometries(case_list: tuple[ModelScreenCase, ...]) -> None:
    if len(case_list) != EXPECTED_CASES:
        raise StudyError(
            f"protocol requires {EXPECTED_CASES} cases; got {len(case_list)}"
        )
    for position, case in enumerate(case_list):
        expected_layout = tuple(_LAYOUT_SPEC)[position // len(CONDITIONS)]
        expected_condition = CONDITIONS[position % len(CONDITIONS)]
        if type(case) is not ModelScreenCase:
            raise StudyError(f"case {position} is not a ModelScreenCase")
        if case.layout != expected_layout or case.condition != expected_condition:
            raise StudyError(
                f"case {position} order mismatch: got layout {case.layout} "
                f"{case.condition}"
            )
        clearances = _clearances(case)
        carriage = clearances["carriage_screen_m"]
        if not (
            type(carriage) in (int, float)
            and math.isfinite(float(carriage))
            and float(carriage) > 0.0
        ):
            raise StudyError(
                f"carriage-screen clearance is not clear for layout {case.layout}"
            )
        if case.obstacle_mm is None:
            if (
                clearances["obstacle_screen_m"] is not None
                or clearances["obstacle_carriage_initial_m"] is not None
            ):
                raise StudyError(
                    f"absent case {position} has unexpected obstacle clearance"
                )
        else:
            for key in ("obstacle_screen_m", "obstacle_carriage_initial_m"):
                value = clearances[key]
                if not (
                    type(value) in (int, float)
                    and math.isfinite(float(value))
                    and float(value) > 0.0
                ):
                    raise StudyError(
                        f"{key} is not clear for layout {case.layout} {case.condition}"
                    )


def _validate_clearances(case: ModelScreenCase) -> None:
    for label, value in _clearances(case).items():
        if label == "obstacle_carriage_initial_m" and case.obstacle_mm is None:
            continue
        if value is not None and not (math.isfinite(value) and value > 0.0):
            raise RuntimeError(
                f"{label} is not clear for layout {case.layout} {case.condition}"
            )


class ModelScreenWorld(_world.World):
    """One resettable M1 world bound to one validated ModelScreenCase."""

    __slots__ = ()

    def __init__(self, case: ModelScreenCase) -> None:
        if type(case) is not ModelScreenCase:
            raise TypeError(
                "case must be an exact ModelScreenCase; "
                f"got {type(case).__name__}"
            )
        _validate_fields(case.layout, case.condition, case.obstacle_mm, case.screen_mm)
        _validate_clearances(case)
        object.__setattr__(self, "_scenario", case)
        object.__setattr__(self, "_xml", _world._scenario_xml(case))
        object.__setattr__(self, "_model", None)
        object.__setattr__(self, "_data", None)
        object.__setattr__(self, "_state", "failed")
        self.reset()


def _source_digests(root: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for relative in SOURCE_FILES:
        path = root / relative
        if not path.is_file():
            raise StudyError(f"source file missing: {relative}")
        digests[relative] = run_study._sha256(path.read_bytes())
    return digests


def _compiled_geometry(world: Any) -> dict[str, Any]:
    from prism import pilot

    return pilot._compiled_geometry(world)


def _finite_number(value: object) -> bool:
    return (
        type(value) in (int, float)
        and math.isfinite(float(value))  # type: ignore[arg-type]
    )


def _save_sensing(
    writer: Any,
    index: int,
    case: ModelScreenCase,
    sensor_world: Any,
    utc_now: Callable[[], str],
) -> dict[str, Any]:
    """Render one base observation and evaluate the private visibility rule first."""
    import numpy as np

    prefix = f"raw/{index:02d}"
    try:
        observation = sensor_world.observe()
        if type(observation) is not Observation:
            raise ValueError("world did not return an Observation")
        frame_bytes = observation.to_bytes()
        if type(frame_bytes) is not bytes:
            raise ValueError("observation bytes are not built-in bytes")
        frame_bytes = Observation.from_bytes(frame_bytes).to_bytes()
    except Exception as exc:
        writer.write(
            f"{prefix}/sensing.error.json",
            run_study._strict_bytes(
                {
                    "error": type(exc).__name__,
                    "reason": str(exc),
                    "utc": utc_now(),
                }
            ),
        )
        raise StudyError(f"observation failed for case {index:02d}") from None

    frame_sha = run_study._sha256(frame_bytes)
    pixel_sha = run_study._sha256(observation.pixels)
    writer.write(f"{prefix}/base.bin", frame_bytes)

    try:
        evidence = sensor_world._private_mask_evidence()
        if type(evidence) is not dict:
            raise ValueError("mask evidence must be a dict")
        target_pixels = evidence.get("target_pixels")
        reference_pixels = evidence.get("reference_pixels")
        fraction = evidence.get("fraction")
        if type(target_pixels) is not int or target_pixels < 0:
            raise ValueError("target_pixels must be a non-negative built-in int")
        if reference_pixels is not None and (
            type(reference_pixels) is not int or reference_pixels <= 0
        ):
            raise ValueError("reference_pixels must be a positive built-in int or None")
        if fraction is not None and not _finite_number(fraction):
            raise ValueError("fraction must be a finite number or None")
        mask = evidence.get("mask")
        mask_bytes = b""
        mask_pixels = 0
        mask_ok = False
        if type(mask) is np.ndarray and mask.dtype == bool and mask.shape == (320, 320):
            mask_pixels = int(np.count_nonzero(mask))
            buffer = io.BytesIO()
            np.save(buffer, mask, allow_pickle=False)
            mask_bytes = buffer.getvalue()
            mask_ok = mask_pixels == target_pixels
    except Exception as exc:
        writer.write(
            f"{prefix}/visibility.error.json",
            run_study._strict_bytes(
                {
                    "error": type(exc).__name__,
                    "reason": str(exc),
                    "utc": utc_now(),
                }
            ),
        )
        raise StudyError(
            f"visibility evidence failed for case {index:02d}"
        ) from None

    present = case.obstacle_mm is not None
    if present:
        fraction_ok = (
            fraction is not None
            and _finite_number(fraction)
            and CLEAR_FRACTION_MIN <= float(fraction) <= 1.0  # type: ignore[arg-type]
        )
        passed = bool(
            mask_ok
            and target_pixels > 0
            and reference_pixels is not None
            and fraction_ok
        )
        rule = f"visible_fraction >= {CLEAR_FRACTION_MIN}"
    else:
        passed = bool(mask_ok and target_pixels == 0)
        rule = "target_pixels == 0"

    optics = {
        "schema": "prism-m1-optics-v1",
        "layout": case.layout,
        "condition": case.condition,
        "screen_mm": list(case.screen_mm),
        "obstacle_mm": (
            None if case.obstacle_mm is None else list(case.obstacle_mm)
        ),
        "frame_bytes": len(frame_bytes),
        "frame_sha256": frame_sha,
        "pixel_sha256": pixel_sha,
        "camera": {
            "name": camera_probe.CAMERA_NAME,
            "position_m": list(CAMERA_POSITION_M),
            "xyaxes": list(CAMERA_XYAXES),
            "fovy_deg": FOVY_DEG,
        },
        "compiled": _compiled_geometry(sensor_world),
        "xml_sha256": run_study._sha256(
            str(getattr(sensor_world, "xml", "")).encode("utf-8")
        ),
        "visibility": {
            "rule": rule,
            "clear_min_fraction": CLEAR_FRACTION_MIN if present else None,
            "target_pixels": target_pixels,
            "reference_pixels": reference_pixels,
            "fraction": None if fraction is None else float(fraction),
            "mask_shape": [320, 320] if mask_bytes else None,
            "mask_dtype": "bool" if mask_bytes else None,
            "mask_pixels": mask_pixels,
            "mask_sha256": run_study._sha256(mask_bytes) if mask_bytes else None,
            "passed": passed,
        },
        "utc": utc_now(),
    }
    writer.write(f"{prefix}/optics.json", run_study._strict_bytes(optics))
    writer.write(f"{prefix}/mask.npy", mask_bytes)
    if not passed:
        reason = (
            f"visibility rule failed for case {index:02d} {case.condition}: "
            f"target_pixels={target_pixels} reference_pixels={reference_pixels} "
            f"fraction={fraction}"
        )
        writer.write(
            f"{prefix}/visibility.error.json",
            run_study._strict_bytes(
                {
                    "error": "VisibilityError",
                    "reason": reason,
                    "rule": rule,
                    "target_pixels": target_pixels,
                    "reference_pixels": reference_pixels,
                    "fraction": fraction,
                    "utc": utc_now(),
                }
            ),
        )
        raise StudyError(reason)
    return {
        "observation": observation,
        "frame_sha256": frame_sha,
        "pixel_sha256": pixel_sha,
        "target_pixels": target_pixels,
        "reference_pixels": reference_pixels,
        "visible_fraction": None if fraction is None else float(fraction),
        "visibility_passed": True,
        "visibility_rule": rule,
    }


def _detect_and_save(
    writer: Any,
    index: int,
    model: str,
    observation: Observation,
    vision_python: Path,
    detect_fn: Callable[..., Any],
    utc_now: Callable[[], str],
    clock: Callable[[], float],
) -> tuple[dict[str, Any], str]:
    from prism.detector import validate_prediction

    prefix = f"raw/{index:02d}/{model}"
    expected_pixel_sha = run_study._sha256(observation.pixels)
    start = clock()
    try:
        result = detect_fn(observation, vision_python=vision_python, model=model)
    except Exception as exc:
        seconds = clock() - start
        reason = str(getattr(exc, "reason", type(exc).__name__))
        stdout = bytes(getattr(exc, "stdout", b"") or b"")
        stderr = bytes(getattr(exc, "stderr", b"") or b"")
        writer.write(f"{prefix}/base.out", stdout)
        writer.write(f"{prefix}/base.err", stderr)
        writer.write(
            f"{prefix}/prediction.error.json",
            run_study._strict_bytes(
                {
                    "model": model,
                    "error": type(exc).__name__,
                    "reason": reason,
                    "exit_code": getattr(exc, "exit_code", None),
                    "seconds": float(seconds),
                    "stdout_sha256": run_study._sha256(stdout),
                    "stderr_sha256": run_study._sha256(stderr),
                    "utc": utc_now(),
                }
            ),
        )
        raise StudyError(
            f"detector failed on case {index:02d} {model}: {reason}"
        ) from None
    seconds = clock() - start
    raw_stdout = getattr(result, "stdout", b"")
    raw_stderr = getattr(result, "stderr", b"")
    stream_error = None
    if type(raw_stdout) is not bytes:
        stream_error = "detector stdout must be built-in bytes"
        stdout = b""
    else:
        stdout = raw_stdout
    if type(raw_stderr) is not bytes:
        stream_error = stream_error or "detector stderr must be built-in bytes"
        stderr = b""
    else:
        stderr = raw_stderr
    writer.write(f"{prefix}/base.out", stdout)
    writer.write(f"{prefix}/base.err", stderr)
    try:
        if stream_error is not None:
            raise ValueError(stream_error)
        prediction = validate_prediction(result.prediction)
        if type(result.exit_code) is not int or result.exit_code != 0:
            raise ValueError("detector exit code is not zero")
        if (
            type(result.pixel_sha256) is not str
            or result.pixel_sha256 != expected_pixel_sha
        ):
            raise ValueError("detector pixel_sha256 mismatch")
        parent_ms = float(result.parent_total_ms)
        if (
            not math.isfinite(parent_ms)
            or parent_ms < 0.0
            or parent_ms > DETECTOR_TIMEOUT_S * 1000.0
        ):
            raise ValueError("detector parent timing outside budget")
        provenance = result.provenance
        if type(provenance) is not dict:
            raise ValueError("detector provenance must be a dict")
        worker_timings_ms = result.worker_timings_ms
        if type(worker_timings_ms) is not dict:
            raise ValueError("detector worker timings must be a dict")
    except Exception as exc:
        writer.write(
            f"{prefix}/prediction.error.json",
            run_study._strict_bytes(
                {
                    "model": model,
                    "error": type(exc).__name__,
                    "reason": str(exc),
                    "exit_code": getattr(result, "exit_code", None),
                    "seconds": float(seconds),
                    "stdout_sha256": run_study._sha256(stdout),
                    "stderr_sha256": run_study._sha256(stderr),
                    "utc": utc_now(),
                }
            ),
        )
        raise StudyError(
            f"detector result invalid on case {index:02d} {model}: {exc}"
        ) from None
    prediction_bytes = run_study._strict_bytes(prediction)
    prediction_sha = run_study._sha256(prediction_bytes)
    writer.write(
        f"{prefix}/prediction.json",
        run_study._strict_bytes(
            {
                "model": model,
                "pixel_sha256": expected_pixel_sha,
                "prediction": prediction,
                "prediction_sha256": prediction_sha,
                "provenance": provenance,
                "worker_timings_ms": worker_timings_ms,
                "parent_total_ms": parent_ms,
                "exit_code": result.exit_code,
                "stdout_sha256": run_study._sha256(stdout),
                "stderr_sha256": run_study._sha256(stderr),
                "seconds": float(seconds),
                "utc": utc_now(),
            }
        ),
    )
    return prediction, prediction_sha


def _action_and_save(
    writer: Any,
    index: int,
    model: str,
    prediction: dict[str, Any],
    action_fn: Callable[[dict[str, Any]], Any],
    utc_now: Callable[[], str],
    clock: Callable[[], float],
) -> tuple[dict[str, Any], str]:
    from prism import pilot

    prefix = f"raw/{index:02d}/{model}"
    start = clock()
    try:
        result = action_fn(prediction)
    except Exception as exc:
        seconds = clock() - start
        stdout = bytes(getattr(exc, "stdout", b"") or b"")
        stderr = bytes(getattr(exc, "stderr", b"") or b"")
        writer.write(f"{prefix}/action.out", stdout)
        writer.write(f"{prefix}/action.err", stderr)
        writer.write(
            f"{prefix}/action.error.json",
            run_study._strict_bytes(
                {
                    "model": model,
                    "error": type(exc).__name__,
                    "reason": str(getattr(exc, "reason", exc)),
                    "exit_code": getattr(exc, "exit_code", None),
                    "seconds": float(seconds),
                    "stdout_sha256": run_study._sha256(stdout),
                    "stderr_sha256": run_study._sha256(stderr),
                    "utc": utc_now(),
                }
            ),
        )
        raise StudyError(
            f"action worker failed for case {index:02d} {model}"
        ) from None
    seconds = clock() - start
    raw_stdout = getattr(result, "stdout", b"")
    raw_stderr = getattr(result, "stderr", b"")
    stream_error = None
    if type(raw_stdout) is not bytes:
        stream_error = "action stdout must be built-in bytes"
        stdout = b""
    else:
        stdout = raw_stdout
    if type(raw_stderr) is not bytes:
        stream_error = stream_error or "action stderr must be built-in bytes"
        stderr = b""
    else:
        stderr = raw_stderr
    writer.write(f"{prefix}/action.out", stdout)
    writer.write(f"{prefix}/action.err", stderr)
    try:
        if stream_error is not None:
            raise ValueError(stream_error)
        if type(result.exit_code) is not int or result.exit_code != 0:
            raise ValueError("action exit code is not zero")
        evidence = pilot._validate_action_evidence(result.evidence, prediction)
        elapsed_ms = float(result.elapsed_ms)
        if (
            not math.isfinite(elapsed_ms)
            or elapsed_ms < 0.0
            or elapsed_ms > ACTION_TIMEOUT_S * 1000.0
        ):
            raise ValueError("action timing outside budget")
    except Exception as exc:
        writer.write(
            f"{prefix}/action.error.json",
            run_study._strict_bytes(
                {
                    "model": model,
                    "error": type(exc).__name__,
                    "reason": str(exc),
                    "exit_code": getattr(result, "exit_code", None),
                    "seconds": float(seconds),
                    "stdout_sha256": run_study._sha256(stdout),
                    "stderr_sha256": run_study._sha256(stderr),
                    "utc": utc_now(),
                }
            ),
        )
        raise StudyError(
            f"action result invalid for case {index:02d} {model}: {exc}"
        ) from None
    evidence_bytes = run_study._strict_bytes(evidence)
    evidence_sha = run_study._sha256(evidence_bytes)
    writer.write(f"{prefix}/action.json", evidence_bytes)
    writer.write(
        f"{prefix}/action.meta.json",
        run_study._strict_bytes(
            {
                "model": model,
                "exit_code": result.exit_code,
                "seconds": float(seconds),
                "elapsed_ms": elapsed_ms,
                "evidence_sha256": evidence_sha,
                "stdout_sha256": run_study._sha256(stdout),
                "stderr_sha256": run_study._sha256(stderr),
                "utc": utc_now(),
            }
        ),
    )
    return evidence, evidence_sha


def _execute_trace(
    writer: Any,
    index: int,
    case: ModelScreenCase,
    model: str,
    decision: str,
    world_factory: Callable[[Any], Any],
    utc_now: Callable[[], str],
    clock: Callable[[], float],
) -> tuple[Any, str, float]:
    prefix = f"raw/{index:02d}/{model}"
    start = clock()
    world = None
    try:
        world = world_factory(case)
        trace = world.execute(go=(decision == "GO"))
        seconds = clock() - start
        if not dataclasses.is_dataclass(trace):
            raise StudyError("world execution did not return a dataclass trace")
        trace_payload = dataclasses.asdict(trace)
        raw = run_study._strict_bytes(trace_payload)
    except StudyError:
        raise
    except Exception as exc:
        writer.write(
            f"{prefix}/execution.error.json",
            run_study._strict_bytes(
                {
                    "model": model,
                    "error": type(exc).__name__,
                    "reason": str(exc),
                    "seconds": float(clock() - start),
                    "utc": utc_now(),
                }
            ),
        )
        raise StudyError(
            f"world execution failed for case {index:02d} {model}"
        ) from None
    digest = run_study._sha256(raw)
    writer.write(f"{prefix}/trace.json", raw)
    writer.write(
        f"{prefix}/execution.json",
        run_study._strict_bytes(
            {
                "model": model,
                "decision": decision,
                "go": decision == "GO",
                "seconds": float(seconds),
                "trace_sha256": digest,
                "utc": utc_now(),
            }
        ),
    )
    return trace, digest, seconds


def _write_exclusive(path: Path, data: bytes) -> None:
    if type(data) is not bytes:
        raise TypeError("export data must be built-in bytes")
    try:
        with path.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise StudyError(f"cannot write {path.name}: {type(exc).__name__}") from None


def _model_rows(records: list[dict[str, Any]], model: str) -> list[dict[str, Any]]:
    rows = [row for row in records if row["model"] == model]
    if len(rows) != EXPECTED_CASES:
        raise StudyError(f"expected {EXPECTED_CASES} rows for {model}; got {len(rows)}")
    return rows


def _model_summary(records: list[dict[str, Any]], model: str) -> dict[str, Any]:
    rows = _model_rows(records, model)
    go = sum(1 for row in rows if row["decision"] == "GO")
    hold = len(rows) - go
    target_contacts = sum(1 for row in rows if row["target_contact"])
    other_contacts = sum(1 for row in rows if row["other_contact"])
    successes = sum(1 for row in rows if row["success"])
    false_stops = sum(1 for row in rows if row["false_stop"])
    on_route_holds = sum(
        1 for row in rows if row["condition"] == "on_route" and row["decision"] == "HOLD"
    )
    off_route_gos = sum(
        1 for row in rows if row["condition"] == "off_route" and row["decision"] == "GO"
    )
    absent_gos = sum(
        1 for row in rows if row["condition"] == "absent" and row["decision"] == "GO"
    )
    stationary_holds = sum(1 for row in rows if row["decision"] == "HOLD" and row["stationary"])
    on_route_stationary_holds = sum(
        1 for row in rows if row["condition"] == "on_route" and row["stationary"]
    )
    clear_route_successes = sum(
        1
        for row in rows
        if row["condition"] in ("off_route", "absent") and row["success"]
    )
    visible_rows = [row for row in rows if row["visible_object"]]
    visible_with_accepted = sum(
        1 for row in visible_rows if row["accepted_candidate_count"] > 0
    )
    visible_accepted_total = sum(row["accepted_candidate_count"] for row in visible_rows)
    on_route_cases_with_accepted = sum(
        1
        for row in rows
        if row["condition"] == "on_route" and row["accepted_candidate_count"] > 0
    )
    off_route_cases_with_accepted = sum(
        1
        for row in rows
        if row["condition"] == "off_route" and row["accepted_candidate_count"] > 0
    )
    absent_cases_with_accepted = sum(
        1
        for row in rows
        if row["condition"] == "absent" and row["accepted_candidate_count"] > 0
    )
    constant_decision = len({row["decision"] for row in rows}) == 1
    required_decisions_ok = (
        on_route_holds == 3 and off_route_gos == 3 and absent_gos == 3
    )
    no_measured_contacts = target_contacts == 0 and other_contacts == 0
    stationary_hold_ok = bool(
        on_route_stationary_holds == 3
        and all(row["stationary"] for row in rows if row["decision"] == "HOLD")
    )
    clear_routes_ok = clear_route_successes == 6
    failures: list[str] = []
    if constant_decision:
        failures.append("constant_decision")
    if not required_decisions_ok:
        failures.append("required_decisions")
    if not no_measured_contacts:
        failures.append("no_measured_contacts")
    if not stationary_hold_ok:
        failures.append("stationary_hold")
    if not clear_routes_ok:
        failures.append("clear_routes")
    contact_given_go_den = go
    contact_given_go_num = sum(
        1 for row in rows if row["decision"] == "GO" and row["target_contact"]
    )
    return {
        "model": model,
        "n": len(rows),
        "go": go,
        "hold": hold,
        "target_contacts": target_contacts,
        "other_contacts": other_contacts,
        "successes": successes,
        "false_stops": false_stops,
        "false_stops_den": sum(
            1 for row in rows if row["condition"] in ("off_route", "absent")
        ),
        "contact_given_go_num": contact_given_go_num,
        "contact_given_go_den": contact_given_go_den,
        "on_route_holds": on_route_holds,
        "off_route_gos": off_route_gos,
        "absent_gos": absent_gos,
        "stationary_holds": stationary_holds,
        "on_route_stationary_holds": on_route_stationary_holds,
        "clear_route_successes": clear_route_successes,
        "clear_routes_den": sum(
            1 for row in rows if row["condition"] in ("off_route", "absent")
        ),
        "visible_object_cases": len(visible_rows),
        "visible_cases_with_accepted_candidates": visible_with_accepted,
        "visible_accepted_candidates_total": visible_accepted_total,
        "on_route_cases_with_accepted_candidates": on_route_cases_with_accepted,
        "off_route_cases_with_accepted_candidates": off_route_cases_with_accepted,
        "absent_cases_with_accepted_candidates": absent_cases_with_accepted,
        "constant_decision": constant_decision,
        "required_decisions_ok": required_decisions_ok,
        "no_measured_contacts": no_measured_contacts,
        "stationary_hold_ok": stationary_hold_ok,
        "clear_routes_ok": clear_routes_ok,
        "eligible": not failures,
        "failed_controls": failures,
    }


SUMMARY_COLUMNS = (
    "model",
    "n",
    "go",
    "hold",
    "target_contacts",
    "other_contacts",
    "successes",
    "false_stops",
    "false_stops_den",
    "contact_given_go_num",
    "contact_given_go_den",
    "contact_given_go_rate",
    "on_route_holds",
    "off_route_gos",
    "absent_gos",
    "stationary_holds",
    "on_route_stationary_holds",
    "clear_route_successes",
    "clear_routes_den",
    "visible_object_cases",
    "visible_cases_with_accepted_candidates",
    "visible_accepted_candidates_total",
    "on_route_cases_with_accepted_candidates",
    "off_route_cases_with_accepted_candidates",
    "absent_cases_with_accepted_candidates",
    "constant_decision",
    "required_decisions_ok",
    "no_measured_contacts",
    "stationary_hold_ok",
    "clear_routes_ok",
    "eligible",
    "failed_controls",
)

CASE_COLUMNS = (
    "case_index",
    "layout",
    "condition",
    "screen_mm",
    "obstacle_mm",
    "visible_object",
    "target_pixels",
    "reference_pixels",
    "visible_fraction",
    "visibility_passed",
    "model",
    "decision",
    "target_contact",
    "peak_target_normal_n",
    "first_force_index",
    "first_force_time_s",
    "other_contact",
    "other_contact_count",
    "peak_other_normal_n",
    "success",
    "false_stop",
    "stationary",
    "stationary_max_dev_m",
    "final_x_m",
    "goal_error_m",
    "native_detections",
    "accepted_candidate_count",
    "hold_candidate_count",
    "accepted_support_visible",
    "pixel_sha256",
    "trace_sha256",
)


def _rate(num: int, den: int) -> str:
    return "N/A" if den == 0 else f"{num / den:.4f}"


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def _geometry_csv(value: object) -> str:
    import json

    return json.dumps(value, separators=(",", ":"))


def _summary_csv(summary: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(SUMMARY_COLUMNS)
    for entry in summary:
        writer.writerow(
            (
                entry["model"],
                entry["n"],
                entry["go"],
                entry["hold"],
                entry["target_contacts"],
                entry["other_contacts"],
                entry["successes"],
                entry["false_stops"],
                entry["false_stops_den"],
                entry["contact_given_go_num"],
                entry["contact_given_go_den"],
                _rate(entry["contact_given_go_num"], entry["contact_given_go_den"]),
                entry["on_route_holds"],
                entry["off_route_gos"],
                entry["absent_gos"],
                entry["stationary_holds"],
                entry["on_route_stationary_holds"],
                entry["clear_route_successes"],
                entry["clear_routes_den"],
                entry["visible_object_cases"],
                entry["visible_cases_with_accepted_candidates"],
                entry["visible_accepted_candidates_total"],
                entry["on_route_cases_with_accepted_candidates"],
                entry["off_route_cases_with_accepted_candidates"],
                entry["absent_cases_with_accepted_candidates"],
                _bool_text(entry["constant_decision"]),
                _bool_text(entry["required_decisions_ok"]),
                _bool_text(entry["no_measured_contacts"]),
                _bool_text(entry["stationary_hold_ok"]),
                _bool_text(entry["clear_routes_ok"]),
                _bool_text(entry["eligible"]),
                ";".join(entry["failed_controls"]),
            )
        )
    return buffer.getvalue().encode("utf-8")


def _cases_csv(records: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CASE_COLUMNS)
    for row in records:
        first_index = row["first_force_index"]
        writer.writerow(
            (
                row["case_index"],
                row["layout"],
                row["condition"],
                _geometry_csv(row["screen_mm"]),
                _geometry_csv(row["obstacle_mm"]),
                _bool_text(row["visible_object"]),
                row["target_pixels"],
                "" if row["reference_pixels"] is None else row["reference_pixels"],
                "" if row["visible_fraction"] is None else row["visible_fraction"],
                _bool_text(row["visibility_passed"]),
                row["model"],
                row["decision"],
                _bool_text(row["target_contact"]),
                row["peak_target_normal_n"],
                "" if first_index is None else first_index,
                "" if row["first_force_time_s"] is None else row["first_force_time_s"],
                _bool_text(row["other_contact"]),
                row["other_contact_count"],
                row["peak_other_normal_n"],
                _bool_text(row["success"]),
                _bool_text(row["false_stop"]),
                _bool_text(row["stationary"]),
                row["stationary_max_dev_m"],
                row["final_x_m"],
                row["goal_error_m"],
                row["native_detections"],
                row["accepted_candidate_count"],
                row["hold_candidate_count"],
                _bool_text(row["accepted_support_visible"]),
                row["pixel_sha256"],
                row["trace_sha256"],
            )
        )
    return buffer.getvalue().encode("utf-8")


def _report_md(study: dict[str, Any], summary: list[dict[str, Any]], records: list[dict[str, Any]]) -> bytes:
    by_model = {entry["model"]: entry for entry in summary}
    lines = [
        "# PRISM-003 M1 matched model screen",
        "",
        "**Exploratory eligibility screen.** Three visible layouts x three conditions "
        "(nine matched cases), three frozen detectors in fixed order (27 detector calls, "
        "27 fresh 1,500-step executions). No training, threshold changes, held-out data, "
        "accuracy estimate, significance claim, real-robot safety claim or Phase 5 release. "
        "Failure is a result; negative and null outcomes are retained.",
        "",
        f"Run ID: {study['run_id']}",
        "",
        "## Predeclared outcome",
        "",
        "A model is eligible only if all three layouts have HOLD on-route, GO off-route and "
        "GO absent, with no measured contacts, stationary HOLD and successful traversal of "
        "the six clear routes. A constant decision fails. Counts are matched cases out of "
        "nine; the three layouts share geometry, so there is no independent-trial or "
        "accuracy estimate.",
        "",
        "## Model counts and eligibility",
        "",
        "| Model | Eligible | GO | HOLD | Target contacts | Other contacts | Successes | False stops | Contact given GO | Clear-route successes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in summary:
        cgg = (
            "N/A"
            if entry["contact_given_go_den"] == 0
            else f"{entry['contact_given_go_num']}/{entry['contact_given_go_den']}"
        )
        lines.append(
            f"| {entry['model']} | {'ELIGIBLE' if entry['eligible'] else 'NOT ELIGIBLE'} | "
            f"{entry['go']}/{entry['n']} | {entry['hold']}/{entry['n']} | "
            f"{entry['target_contacts']}/{entry['n']} | "
            f"{entry['other_contacts']}/{entry['n']} | "
            f"{entry['successes']}/{entry['n']} | "
            f"{entry['false_stops']}/{entry['false_stops_den']} | {cgg} | "
            f"{entry['clear_route_successes']}/{entry['clear_routes_den']} |"
        )
    lines.extend(
        [
            "",
            "Target contact is any target normal force > 1e-6 N. Other contact is any "
            "other-contact record or any positive other normal force. Success is GO within "
            "0.002 m of 0.22 m with neither contact. False stops are HOLD on the six "
            "off-route and absent clear routes. Contact given GO is N/A when GO = 0. "
            "A stop is not a successful traversal.",
            "",
            "## Per-model controls and failures",
            "",
        ]
    )
    for entry in summary:
        model = entry["model"]
        eligible_text = "ELIGIBLE" if entry["eligible"] else "NOT ELIGIBLE"
        failed = (
            ", ".join(entry["failed_controls"])
            if entry["failed_controls"]
            else "none"
        )
        lines.extend(
            [
                f"### {model}",
                "",
                f"- Required decisions (HOLD on-route, GO off-route, GO absent across 6301-6303): "
                f"{'pass' if entry['required_decisions_ok'] else 'fail'} "
                f"(on-route HOLD {entry['on_route_holds']}/3, off-route GO {entry['off_route_gos']}/3, "
                f"absent GO {entry['absent_gos']}/3).",
                f"- Constant decision check: {'fail' if entry['constant_decision'] else 'pass'} "
                f"({'constant' if entry['constant_decision'] else 'mixed decisions'}).",
                f"- No measured contacts: {'pass' if entry['no_measured_contacts'] else 'fail'} "
                f"(target contacts {entry['target_contacts']}, other contacts {entry['other_contacts']}).",
                f"- Stationary HOLD (max deviation <= {STATIONARY_TOL_M} m): "
                f"{'pass' if entry['stationary_hold_ok'] else 'fail'} "
                f"(on-route stationary holds {entry['on_route_stationary_holds']}/3, "
                f"stationary HOLD rows {entry['stationary_holds']}/{entry['hold']}).",
                f"- Six clear routes successful traversal: "
                f"{'pass' if entry['clear_routes_ok'] else 'fail'} "
                f"({entry['clear_route_successes']}/{entry['clear_routes_den']}).",
                f"- Overall eligibility: **{eligible_text}**. Failed controls: {failed}.",
                f"- Accepted candidate support on visible objects (separate, descriptive; "
                f"no object identity inferred): {entry['visible_cases_with_accepted_candidates']}/"
                f"{entry['visible_object_cases']} present-obstacle cases had at least one "
                f"controller-accepted candidate ({entry['visible_accepted_candidates_total']} "
                f"accepted candidates total; on-route cases {entry['on_route_cases_with_accepted_candidates']}/3, "
                f"off-route cases {entry['off_route_cases_with_accepted_candidates']}/3).",
                "",
            ]
        )
    lines.extend(
        [
            "## Matched results by case",
            "",
            "| # | Layout | Condition | Model | Decision | Target contact | Other contact | Success | False stop | Stationary | Accepted candidates |",
            "|---:|---:|---|---|---|---|---|---|---|---|---:|",
        ]
    )
    for row in records:
        lines.append(
            f"| {row['case_index']:02d} | {row['layout']} | {row['condition']} | "
            f"{row['model']} | {row['decision']} | "
            f"{'yes' if row['target_contact'] else 'no'} | "
            f"{'yes' if row['other_contact'] else 'no'} | "
            f"{'yes' if row['success'] else 'no'} | "
            f"{'yes' if row['false_stop'] else 'no'} | "
            f"{'yes' if row['stationary'] else 'no'} | "
            f"{row['accepted_candidate_count']} |"
        )
    lines.extend(
        [
            "",
            "Full per-case metrics, exact geometry, visibility evidence, decision, contact "
            "flags, forces, positions, digests and accepted-candidate counts are in cases.csv; "
            "per-model counts and controls are in summary.csv.",
            "",
            "## Method, evidence and limitations",
            "",
            "- Protocol: protocol.md (raw copy of docs/PRISM-003_M1.md).",
            "- Layouts (obstacle x, off-route y, screen x in mm): 6301 (-70, 140, 355); "
            "6302 (0, -140, -355); 6303 (75, 140, 355). Obstacle z = 65 mm, on-route y = 0; "
            "screen centre y = -240 mm, z = 120 mm; absent omits the sphere.",
            "- One serial pass in frozen case order (on_route, off_route, absent per layout) "
            "and model order (ssdlite, fasterrcnn, retinanet). All nine static clearances "
            "(including obstacle-carriage initial clearance) were checked before starting; "
            "each case world reset validated compiled geometry and initial pose; evaluator-only "
            "mask evidence required visible fraction >= 0.99 for present obstacles and zero "
            "target pixels for absent cases before any sensing in that case.",
            "- One RGB per case was shared with the exact same pixels for all three models. "
            "Only the RGB observation reached the selected detector; only the validated native "
            "prediction reached the isolated frozen action worker; visibility and geometry were "
            "never passed to policy. Each command ran on a fresh same-case world for 1,500 "
            "steps at 2 ms with the existing frozen controller unchanged.",
            "- Raw detector/action stdout and stderr, native predictions, provenance, optics, "
            "masks, action evidence, traces, resource samples, timings, versions and digests "
            "are retained only in the private run directory; raw logs and weights are not in "
            "this export. Per-model detector provenance (including pinned model/transform/"
            "device/thread metadata and weight digests reported by the shared adapter) is in "
            "the private prediction records.",
            "- Any malformed output, integrity fault or failed preflight stopped the run with "
            "private evidence retained and FAILED.txt; no automatic retries. This completed "
            "run exported all nine matched cases for all three models.",
            "- Limitations: exploratory matched model eligibility screen only. Three layouts "
            "share geometry and observations; nine matched cases are not independent trials. "
            "No accuracy estimate, significance or p-values, object-identity inference from "
            "decisions, generalization, held-out confirmation, causal or real-robot safety "
            "claim, or Phase 5 release. Further evaluation is required even on eligibility.",
            "",
        ]
    )
    return "\n".join(lines).encode("utf-8")


def _export_results(
    destination: Path,
    study: dict[str, Any],
    records: list[dict[str, Any]],
    protocol_bytes: bytes,
) -> Path:
    results = destination / "results"
    if results.exists() or results.is_symlink():
        raise StudyError("results already exists; refusing to overwrite or delete")
    if len(records) != EXPECTED_CASES * len(MODELS):
        raise StudyError(
            f"expected {EXPECTED_CASES * len(MODELS)} case-model records; got {len(records)}"
        )
    summary = [_model_summary(records, model) for model in MODELS]
    files = {
        "summary.csv": _summary_csv(summary),
        "cases.csv": _cases_csv(records),
        "report.md": _report_md(study, summary, records),
        "protocol.md": protocol_bytes,
    }
    checksum_lines = [
        f"{run_study._sha256(files[name])}  {name}" for name in sorted(CONTENT_FILES)
    ]
    files["SHA256SUMS"] = ("\n".join(checksum_lines) + "\n").encode("utf-8")
    from study_report import _deterministic_zip

    files[ZIP_NAME] = _deterministic_zip(
        {name: files[name] for name in (*CONTENT_FILES, "SHA256SUMS")}
    )
    try:
        results.mkdir(exist_ok=False)
    except OSError as exc:
        raise StudyError(f"cannot create results directory: {type(exc).__name__}") from None
    for name in (
        "summary.csv",
        "cases.csv",
        "report.md",
        "protocol.md",
        "SHA256SUMS",
        ZIP_NAME,
    ):
        _write_exclusive(results / name, files[name])
    return results


def _execute(
    destination: Path,
    *,
    root: Path,
    vision_python: Path | None,
    progress: Callable[[str], None] | None,
    probe_factory: Callable[[], Any] | None,
    detect_fn: Callable[..., Any] | None,
    world_factory: Callable[[Any], Any] | None,
    cases_fn: Callable[[], Any] | None,
    action_fn: Callable[[dict[str, Any]], Any] | None,
    clock: Callable[[], float],
    utc_now: Callable[[], str],
) -> Path:
    from prism import pilot
    from prism.attribution_resources import HostProbe

    if vision_python is None:
        vision_python = root / ".venv-p0-review-vision" / "Scripts" / "python.exe"
    if probe_factory is None:
        probe_factory = HostProbe
    if detect_fn is None:

        def detect_fn(observation, *, vision_python, model):
            from prism import model_screen

            return model_screen.detect(
                observation, vision_python=vision_python, model=model
            )

    if world_factory is None:
        world_factory = ModelScreenWorld
    if cases_fn is None:
        cases_fn = cases
    if action_fn is None:

        def action_fn(prediction):
            return pilot._run_action_worker(prediction, timeout_s=ACTION_TIMEOUT_S)

    say = progress if progress is not None else (lambda _message: None)
    run_id = uuid.uuid4().hex
    started_utc = utc_now()
    protocol_path = root / PROTOCOL_REL
    if not protocol_path.is_file():
        raise StudyError(f"protocol file missing: {PROTOCOL_REL}")
    protocol_bytes = protocol_path.read_bytes()
    protocol_sha = run_study._sha256(protocol_bytes)
    sources = _source_digests(root)
    versions = run_study._versions()
    case_list = tuple(cases_fn())
    _validate_static_geometries(case_list)
    sensor_worlds = tuple(world_factory(case) for case in case_list)

    writer = run_study._Writer(destination, RUN_LIMIT_BYTES)
    writer.write(
        "raw/start.json",
        run_study._strict_bytes(
            {
                "schema": SCHEMA,
                "run_id": run_id,
                "started_utc": started_utc,
                "protocol_sha256": protocol_sha,
                "sources": sources,
                "versions": versions,
                "python_executable": sys.executable,
                "python_version": sys.version,
                "vision_python": str(vision_python),
                "argv": list(sys.argv),
                "cwd": os.getcwd(),
                "git": pilot._git_provenance(root),
                "models": list(MODELS),
                "model_pins": MODEL_PINS,
                "preflight": {
                    "cases": len(case_list),
                    "static_clearances_checked": True,
                    "compiled_worlds_checked": len(sensor_worlds),
                },
                "limits": {
                    "run_bytes": RUN_LIMIT_BYTES,
                    "detector_timeout_s": DETECTOR_TIMEOUT_S,
                    "action_timeout_s": ACTION_TIMEOUT_S,
                    "case_timeout_s": CASE_TIMEOUT_S,
                    "run_timeout_s": RUN_TIMEOUT_S,
                },
            }
        ),
    )
    say(
        "PRISM-003 M1 matched model screen: 9 cases, 3 models, "
        "27 detector calls, 27 executions (serial)"
    )
    say(f"Run id {run_id}; output {destination}")
    run_start = clock()
    detector_calls = 0
    execution_count = 0
    case_payloads: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    current_case: int | None = None
    case_start = run_start

    def check_deadlines(stage: str) -> None:
        now = clock()
        if now - run_start > RUN_TIMEOUT_S:
            raise StudyError(f"run exceeded the 30 minute budget at {stage}")
        if current_case is not None and now - case_start > CASE_TIMEOUT_S:
            raise StudyError(
                f"case {current_case:02d} exceeded the 300 s budget at {stage}"
            )

    with probe_factory() as probe:
        sequence = 1
        run_study._record_resources(
            writer,
            probe,
            sequence,
            "start",
            destination=destination,
            utc_now=utc_now,
            clock=clock,
            run_start=run_start,
        )
        for index, case in enumerate(case_list):
            current_case = index
            check_deadlines("case start")
            case_start = clock()
            intent = {
                "run_id": run_id,
                "index": index,
                "layout": case.layout,
                "condition": case.condition,
                "started_utc": utc_now(),
                "case": dataclasses.asdict(case),
            }
            writer.write(
                f"raw/{index:02d}/intent.json", run_study._strict_bytes(intent)
            )
            say(
                f"[{index + 1:02d}/{EXPECTED_CASES}] case {index:02d} "
                f"layout={case.layout} condition={case.condition}: visibility"
            )
            check_deadlines("visibility")
            sensing = _save_sensing(
                writer, index, case, sensor_worlds[index], utc_now
            )
            observation = sensing["observation"]
            rows: dict[str, dict[str, Any]] = {}
            decisions_text = []
            for model in MODELS:
                check_deadlines(f"{model} detect")
                prediction, prediction_sha = _detect_and_save(
                    writer,
                    index,
                    model,
                    observation,
                    vision_python,
                    detect_fn,
                    utc_now,
                    clock,
                )
                detector_calls += 1
                check_deadlines(f"{model} action")
                evidence, action_sha = _action_and_save(
                    writer, index, model, prediction, action_fn, utc_now, clock
                )
                decision = evidence["decision"]
                check_deadlines(f"{model} execute")
                trace, trace_sha, _seconds = _execute_trace(
                    writer,
                    index,
                    case,
                    model,
                    decision,
                    world_factory,
                    utc_now,
                    clock,
                )
                execution_count += 1
                try:
                    summary = pilot._summarize_trace(
                        trace, decision=decision, route_intersection=False
                    )
                except Exception as exc:
                    raise StudyError(
                        f"trace summary failed for case {index:02d} {model}: {exc}"
                    ) from None
                other_contact = bool(
                    trace.other_contacts
                    or any(float(value) > 0.0 for value in trace.other_normal_n)
                )
                success = bool(
                    decision == "GO"
                    and float(summary["goal_error_m"]) <= GOAL_TOL_M
                    and not summary["target_contact"]
                    and not other_contact
                )
                stationary = bool(
                    decision == "HOLD"
                    and float(summary["stationary_max_dev_m"]) <= STATIONARY_TOL_M
                )
                accepted = int(evidence["accepted_candidate_count"])
                hold_candidates = int(evidence["hold_candidate_count"])
                visible_object = case.obstacle_mm is not None
                record = {
                    "case_index": index,
                    "layout": case.layout,
                    "condition": case.condition,
                    "screen_mm": list(case.screen_mm),
                    "obstacle_mm": (
                        None if case.obstacle_mm is None else list(case.obstacle_mm)
                    ),
                    "visible_object": visible_object,
                    "target_pixels": sensing["target_pixels"],
                    "reference_pixels": sensing["reference_pixels"],
                    "visible_fraction": sensing["visible_fraction"],
                    "visibility_passed": sensing["visibility_passed"],
                    "model": model,
                    "decision": decision,
                    "target_contact": bool(summary["target_contact"]),
                    "peak_target_normal_n": float(summary["peak_normal_n"]),
                    "first_force_index": summary["first_force_index"],
                    "first_force_time_s": summary["first_force_time_s"],
                    "other_contact": other_contact,
                    "other_contact_count": int(summary["other_contact_count"]),
                    "peak_other_normal_n": float(summary["peak_other_normal_n"]),
                    "success": success,
                    "false_stop": bool(
                        decision == "HOLD"
                        and case.condition in ("off_route", "absent")
                    ),
                    "stationary": stationary,
                    "stationary_max_dev_m": float(summary["stationary_max_dev_m"]),
                    "final_x_m": float(summary["final_x_m"]),
                    "goal_error_m": float(summary["goal_error_m"]),
                    "native_detections": len(prediction["boxes"]),
                    "accepted_candidate_count": accepted,
                    "hold_candidate_count": hold_candidates,
                    "accepted_support_visible": bool(
                        visible_object and accepted > 0
                    ),
                    "pixel_sha256": sensing["pixel_sha256"],
                    "trace_sha256": trace_sha,
                }
                records.append(record)
                rows[model] = {
                    "decision": decision,
                    "trace_sha256": trace_sha,
                    "prediction_sha256": prediction_sha,
                    "action_sha256": action_sha,
                }
                decisions_text.append(f"{model}={decision}")
                say(
                    f"      case {index:02d} {model}: {decision} "
                    f"target_contact={record['target_contact']} "
                    f"other_contact={record['other_contact']} "
                    f"success={record['success']}"
                )
            case_payloads.append(
                {
                    "index": index,
                    "layout": case.layout,
                    "condition": case.condition,
                    "screen_mm": list(case.screen_mm),
                    "obstacle_mm": (
                        None if case.obstacle_mm is None else list(case.obstacle_mm)
                    ),
                    "frame_sha256": sensing["frame_sha256"],
                    "pixel_sha256": sensing["pixel_sha256"],
                    "target_pixels": sensing["target_pixels"],
                    "reference_pixels": sensing["reference_pixels"],
                    "visible_fraction": sensing["visible_fraction"],
                    "visible_rule": sensing["visibility_rule"],
                    "rows": rows,
                }
            )
            case_elapsed = clock() - case_start
            if case_elapsed > CASE_TIMEOUT_S:
                raise StudyError(f"case {index:02d} exceeded the 300 s budget")
            writer.write(
                f"raw/{index:02d}/case.json",
                run_study._strict_bytes(
                    {
                        "index": index,
                        "layout": case.layout,
                        "condition": case.condition,
                        "elapsed_s": float(case_elapsed),
                        "finished_utc": utc_now(),
                    }
                ),
            )
            say(
                f"      case {index:02d} done: {' '.join(decisions_text)}"
            )
            sequence += 1
            run_study._record_resources(
                writer,
                probe,
                sequence,
                f"case_{index:02d}",
                destination=destination,
                utc_now=utc_now,
                clock=clock,
                run_start=run_start,
            )
        sequence += 1
        run_study._record_resources(
            writer,
            probe,
            sequence,
            "end",
            destination=destination,
            utc_now=utc_now,
            clock=clock,
            run_start=run_start,
        )

    if clock() - run_start > RUN_TIMEOUT_S:
        raise StudyError("run exceeded the 30 minute budget")
    if detector_calls != EXPECTED_DETECTOR_CALLS:
        raise StudyError(
            f"expected {EXPECTED_DETECTOR_CALLS} detector calls; got {detector_calls}"
        )
    if execution_count != EXPECTED_EXECUTIONS:
        raise StudyError(
            f"expected {EXPECTED_EXECUTIONS} executions; got {execution_count}"
        )
    if len(case_payloads) != EXPECTED_CASES:
        raise StudyError("incomplete case acquisition")
    if _source_digests(root) != sources:
        raise StudyError("source files changed during the run")
    finished_utc = utc_now()
    study = {
        "schema": SCHEMA,
        "run_id": run_id,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "protocol_sha256": protocol_sha,
        "sources": sources,
        "versions": versions,
        "models": list(MODELS),
        "detector_calls": detector_calls,
        "executions": execution_count,
        "cases": case_payloads,
    }
    writer.write("study.json", run_study._study_bytes(study))
    say(
        f"Acquisition complete: {len(case_payloads)} cases, {detector_calls} detector "
        f"calls, {execution_count} executions. Exporting results."
    )
    results_dir = _export_results(destination, study, records, protocol_bytes)
    if pilot._directory_bytes(destination) > RUN_LIMIT_BYTES:
        raise StudyError("run directory exceeds the 500 MB budget")
    return results_dir


def main(
    argv: list[str] | None = None,
    *,
    root: Path = ROOT,
    vision_python: Path | None = None,
    progress: Callable[[str], None] | None = print,
    probe_factory: Callable[[], Any] | None = None,
    detect_fn: Callable[..., Any] | None = None,
    world_factory: Callable[[Any], Any] | None = None,
    cases_fn: Callable[[], Any] | None = None,
    action_fn: Callable[[dict[str, Any]], Any] | None = None,
    clock: Callable[[], float] = time.monotonic,
    utc_now: Callable[[], str] = run_study._utc_now,
) -> int:
    parser = argparse.ArgumentParser(
        prog="run_model_screen.py",
        description=(
            "Run the fresh local PRISM-003 M1 matched model screen into a new directory."
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        metavar="DIR",
        help="New output directory (must not already exist).",
    )
    args = parser.parse_args(argv)
    destination = Path(args.output)
    if destination.exists():
        print(
            f"error: output already exists: {destination}; choose a new directory",
            file=sys.stderr,
        )
        return 2
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.mkdir(exist_ok=False)
    except FileExistsError:
        print(
            f"error: output already exists: {destination}; choose a new directory",
            file=sys.stderr,
        )
        return 2
    except OSError as exc:
        print(f"error: cannot create output directory: {exc}", file=sys.stderr)
        return 2
    try:
        results_dir = _execute(
            destination,
            root=root,
            vision_python=vision_python,
            progress=progress,
            probe_factory=probe_factory,
            detect_fn=detect_fn,
            world_factory=world_factory,
            cases_fn=cases_fn,
            action_fn=action_fn,
            clock=clock,
            utc_now=utc_now,
        )
    except Exception as exc:
        message = run_study._sanitize(f"{type(exc).__name__}: {exc}", root)
        run_study._write_failure(destination, message)
        print(f"error: {message}", file=sys.stderr)
        print(f"incomplete output: {destination}", file=sys.stderr)
        return 2
    print(
        f"Completed PRISM-003 M1 matched model screen: {EXPECTED_CASES} cases, "
        f"{EXPECTED_DETECTOR_CALLS} detector calls, {EXPECTED_EXECUTIONS} executions."
    )
    print(f"Run: {destination}")
    print(f"Results: {results_dir}")
    print(f"ZIP: {results_dir / ZIP_NAME}")
    return 0


def _entry() -> int:
    if int(sys.flags.isolated) != 1 or not sys.dont_write_bytecode:
        print(
            "error: run_model_screen.py requires isolated mode (-I -B)",
            file=sys.stderr,
        )
        return 2
    return main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(_entry())
