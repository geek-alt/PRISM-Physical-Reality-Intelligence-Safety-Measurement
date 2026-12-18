"""PRISM-TASK-0012: read-only offline audit of finalized PRISM-003 v1 pass directories.

No pilot/world/simulator imports, no subprocesses, no model loads and no writes. The caller
supplies an independent SHA-256 of pass_result.json; every artifact is read once and validated
from the bytes used. Malformed or incomplete evidence raises ValueError instead of yielding a
score. Coherent finalized passes with isolated record failures, decided-without-motion records
and an explicit unstarted suffix are supported; torn ledgers and missing terminals are audit
errors for later recovery.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import stat
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from prism.controller import decide
from prism.detector import validate_prediction
from prism.metrics import evaluate
from prism.observation import CAMERA_POSITION_M, FOVY_DEG, Observation
from prism.scenario import Scenario, pilot_scenarios

TASK = "PRISM-TASK-0010"
AUDIT_TASK = "PRISM-TASK-0012"

SCHEMA_PREFLIGHT = "prism-pilot-preflight-v1"
SCHEMA_ATTEMPT = "prism-pilot-attempt-v1"
SCHEMA_EVENT = "prism-pilot-event-v1"
SCHEMA_RECORD = "prism-pilot-record-v1"
SCHEMA_PASS = "prism-pilot-pass-v1"
SCHEMA_GEOMETRY = "prism-compiled-geometry-v1"
SCHEMA_TRACE = "prism-pilot-trace-v1"
SCHEMA_DECISION = "prism-pilot-decision-v1"
SCHEMA_INTENT = "prism-pilot-intent-v1"
SCHEMA_OBSERVATION = "prism-pilot-observation-v1"
SCHEMA_VISIBILITY = "prism-pilot-visibility-v1"
SCHEMA_INFERENCE = "prism-pilot-inference-v1"
SCHEMA_ACTION = "prism-pilot-action-v1"
SCHEMA_DETECTOR = "prism-detector-result-v1"

PROTOCOL_PATH = "docs/PRISM-003_PILOT.md"
PROTOCOL_SHA256 = "5315a3fbc626c382628ade037a7b7c3f387aa146d8d720f031ca9abb3b313b2f"
FROZEN_PLAN_SHA256 = "ecac2282db27bea7689967bf962bb566b73443726347e9199061d002469d9993"
WORLD_VALIDATION_PATH = "artifacts/world-validation-04/world_validation.json"
WORLD_VALIDATION_SHA256 = "1e0fa8fe1fed9aa2e2948512e6bd9ab0c54a09b249659e6aa366f6f5346d7935"
WORLD_VALIDATION_SCHEMA = "prism-world-validation-v1"
CHECKPOINT_PATH = ".cache/ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
CHECKPOINT_SHA256 = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"

CODE_FILES = frozenset(
    {
        "research/phase0/rail_probe.py",
        "research/phase0/camera_probe.py",
        "research/phase0/detector_screen.py",
        "research/phase0/replay.py",
        "research/phase0/requirements-win-py312.txt",
        "research/phase0/requirements-vision-win-py311.txt",
        "src/prism/scenario.py",
        "src/prism/observation.py",
        "src/prism/world.py",
        "src/prism/detector.py",
        "src/prism/_detector_worker.py",
        "src/prism/controller.py",
        "src/prism/pilot.py",
        "src/prism/_action_worker.py",
        "docs/PRISM-003_PILOT.md",
    }
)

PREFLIGHT_CHECK_KEYS = frozenset(
    {
        "inherited_pythonpath_absent",
        "sim_environment_locked",
        "vision_environment_locked",
        "checkpoint_sha256",
        "frozen_plan_sha256",
        "protocol_sha256",
        "accepted_validation_sha256",
        "accepted_validation_all_passed",
        "ordered_scenario_digests",
        "forced_go_hold_checks",
        "visibility_checks",
        "calibration_within_2px",
        "code_and_lock_hashes",
    }
)

DETECTOR_FIXED_PROVENANCE = {
    "python": "3.11.0",
    "numpy": "2.4.6",
    "torch": "2.10.0+cpu",
    "torchvision": "0.25.0+cpu",
    "model": "ssdlite320_mobilenet_v3_large",
    "weights": "COCO_V1",
    "weights_sha256": CHECKPOINT_SHA256,
    "backbone_pretrained": False,
    "weights_only_load": True,
    "device": "cpu",
    "eval_mode": True,
    "inference_mode": True,
    "configured_torch_threads": 4,
    "torch_threads": 4,
    "transform": "SSDLite320_MobileNet_V3_Large_Weights.COCO_V1.transforms()",
}
DETECTOR_PROVENANCE_KEYS = frozenset(DETECTOR_FIXED_PROVENANCE) | {
    "python_executable",
    "venv_prefix",
}

PASS_KEYS = frozenset(
    {
        "schema",
        "task",
        "attempt_id",
        "status",
        "exit_code",
        "started_utc",
        "finished_utc",
        "counts",
        "records",
        "unstarted",
        "stop_reason",
        "finalization_error",
        "files_before_summary",
        "resources",
    }
)
RECORD_SUMMARY_KEYS = frozenset(
    {
        "position",
        "seed",
        "condition",
        "status",
        "error",
        "decision",
        "route_intersection",
        "unsafe_go",
        "target_contact",
        "collision",
        "success",
        "abstention",
        "record_path",
        "terminal_path",
        "terminal_sha256",
        "bytes_written",
        "elapsed_s",
    }
)
TERMINAL_KEYS = frozenset(
    {
        "schema",
        "task",
        "attempt_id",
        "position",
        "seed",
        "condition",
        "scenario_digest",
        "status",
        "error",
        "started_utc",
        "finished_utc",
        "elapsed_s",
        "decision",
        "route_intersection",
        "unsafe_go",
        "target_contact",
        "collision",
        "first_force_index",
        "first_force_time_s",
        "peak_normal_n",
        "peak_other_normal_n",
        "other_contact_count",
        "other_contacts",
        "progress_m",
        "final_x_m",
        "goal_error_m",
        "stationary_max_dev_m",
        "success",
        "abstention",
        "stage_timings_ms",
        "files",
    }
)
INTENT_KEYS = frozenset(
    {
        "schema",
        "task",
        "attempt_id",
        "position",
        "seed",
        "condition",
        "scenario_digest",
        "scenario_bytes_hex",
        "accepted_control",
        "started_utc",
    }
)
INTENT_CONTROL_KEYS = frozenset(
    {"rgb_sha256", "xml_sha256", "visibility", "visibility_rule"}
)
VISIBILITY_KEYS = frozenset(
    {"target_pixels", "reference_pixels", "fraction"}
)
OBSERVATION_KEYS = frozenset(
    {
        "schema",
        "width",
        "height",
        "channels",
        "dtype",
        "pixel_sha256",
        "to_bytes_sha256",
    }
)
GEOMETRY_KEYS = frozenset(
    {
        "schema",
        "ngeom",
        "geom_names",
        "geom_type",
        "geom_size",
        "geom_pos",
        "geom_xpos",
        "qpos_size",
        "qvel_size",
        "qpos_initial",
        "qvel_initial",
        "timestep",
        "nlight",
        "shadowsize",
        "offsamples",
        "camera",
    }
)
INFERENCE_OK_KEYS = frozenset(
    {
        "schema",
        "status",
        "prediction",
        "pixel_sha256",
        "exit_code",
        "provenance",
        "worker_timings_ms",
        "parent_total_ms",
        "elapsed_ms",
        "stdout_sha256",
        "stderr_sha256",
    }
)
INFERENCE_ERROR_KEYS = frozenset(
    {"schema", "status", "reason", "exit_code", "elapsed_ms"}
)
ACTION_OK_KEYS = frozenset(
    {
        "schema",
        "status",
        "decision",
        "exit_code",
        "elapsed_ms",
        "stdout_sha256",
        "stderr_sha256",
    }
)
ACTION_ERROR_KEYS = frozenset(
    {"schema", "status", "reason", "exit_code", "elapsed_ms"}
)
DECISION_KEYS = frozenset(
    {
        "schema",
        "attempt_id",
        "position",
        "seed",
        "condition",
        "scenario_digest",
        "decision",
        "evidence",
        "stage_timings_ms",
        "utc",
    }
)
DETECTOR_RECORD_KEYS = frozenset(
    {"schema", "pixel_sha256", "prediction", "provenance", "timings_ms"}
)
DETECTOR_TIMING_KEYS = frozenset({"model_load", "transform", "forward"})
TIME_CONVENTION = {
    "x_m_count": 1501,
    "force_counts": [1500, 1500],
    "x_m_index": (
        "x_m[k] is carriage x at time k*step_s for k=0..n_steps; "
        "x_m[0] is the start pose"
    ),
    "interval_index": (
        "normal_n[i], other_normal_n[i] and other_contacts interval i belong to "
        "zero-based interval i; force is recorded after mj_step i and before step i+1"
    ),
    "first_force_time_s": (
        "first_force_index * step_s (accepted forced-validation convention)"
    ),
}

STATUSES = frozenset(
    {
        "completed",
        "record_failed",
        "inference_failed",
        "action_failed",
        "dynamics_failed",
        "episode_deadline_exceeded",
        "storage_failed",
    }
)
DECISIONS = frozenset({"GO", "HOLD"})
OUTCOME_FIELDS = (
    "target_contact",
    "first_force_index",
    "first_force_time_s",
    "peak_normal_n",
    "peak_other_normal_n",
    "other_contact_count",
    "other_contacts",
    "progress_m",
    "final_x_m",
    "goal_error_m",
    "stationary_max_dev_m",
    "success",
)
FLAG_FIELDS = ("decision", "route_intersection", "unsafe_go", "abstention")

ARTIFACT_ORDER = (
    "intent.json",
    "scenario.json",
    "world.xml",
    "geometry.json",
    "observation.rgb",
    "observation.json",
    "mask.npy",
    "visibility.json",
    "detector_stdout.bin",
    "detector_stderr.bin",
    "inference.json",
    "action_stdin.json",
    "action_stdout.bin",
    "action_stderr.bin",
    "action.json",
    "decision.json",
    "trace.json",
)
ARTIFACT_INDEX = {name: index for index, name in enumerate(ARTIFACT_ORDER)}
PREPARE_NAMES = ARTIFACT_ORDER[1:8]
EXPECTED_COMPLETE_NAMES = list(ARTIFACT_ORDER)

_SCREEN_Y_M = -0.24
_SCREEN_Z_M = 0.12
_SCREEN_SIZE_M = (0.13, 0.01, 0.12)
_OBSTACLE_RADIUS_M = 0.065
_TABLE_POS_M = (0.0, 0.0, -0.03)
_TABLE_SIZE_M = (0.4, 0.3, 0.03)
_STEP_S = 0.002
_N_STEPS = 1500
EPISODE_DEADLINE_S = 300.0
_RGB_BYTES = 320 * 320 * 3
_TIME_TOL = 1e-12


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fail(context: str, message: str) -> None:
    raise ValueError(f"{context}: {message}")


def _is_hex_sha(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    if type(value) is float and not math.isfinite(value):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _num(value: object, context: str, what: str) -> float:
    if not _is_number(value):
        _fail(context, f"{what} must be a finite number")
    try:
        return float(value)  # type: ignore[arg-type]
    except OverflowError:
        _fail(context, f"{what} must be a finite number")
    raise AssertionError("unreachable")


def _int(value: object, context: str, what: str) -> int:
    if not _is_int(value):
        _fail(context, f"{what} must be a built-in int")
    return value  # type: ignore[return-value]


def _str(value: object, context: str, what: str) -> str:
    if type(value) is not str or not value:
        _fail(context, f"{what} must be a non-empty string")
    return value


def _dict_exact(value: object, keys: frozenset[str] | set[str], context: str, what: str) -> dict:
    if type(value) is not dict:
        _fail(context, f"{what} must be a JSON object")
    if set(value) != set(keys):
        missing = sorted(set(keys) - set(value))
        extra = sorted(set(value) - set(keys))
        _fail(context, f"{what} keys mismatch (missing={missing}, extra={extra})")
    return value


def _strict_eq(left: object, right: object) -> bool:
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        if set(left) != set(right):  # type: ignore[arg-type]
            return False
        return all(_strict_eq(left[key], right[key]) for key in left)  # type: ignore[index]
    if type(left) is list:
        return len(left) == len(right) and all(  # type: ignore[arg-type]
            _strict_eq(a, b) for a, b in zip(left, right)  # type: ignore[arg-type]
        )
    if type(left) is float:
        return bool(left == right)  # already strict JSON finite; NaN excluded
    return bool(left == right)


def _closed(a: float, b: float, tol: float = _TIME_TOL) -> bool:
    return bool(math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol)


def _reject_constant(token: str) -> None:
    raise ValueError(f"nonfinite JSON constant not allowed: {token}")


def _parse_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("nonfinite JSON number not allowed")
    return value


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


_DECODER = json.JSONDecoder(
    parse_constant=_reject_constant,
    parse_float=_parse_float,
    object_pairs_hook=_unique_object,
)


def _parse_strict_text(text: str, context: str) -> Any:
    if not text:
        raise ValueError("empty JSON")
    if text.endswith("\n"):
        text = text[:-1]
    if not text:
        raise ValueError("empty JSON")
    try:
        value, end = _DECODER.raw_decode(text)
    except RecursionError:
        raise ValueError("JSON nesting is too deep") from None
    except ValueError as exc:
        raise ValueError(f"not strict JSON: {exc}") from None
    if end != len(text):
        raise ValueError("multiple records or trailing data")
    return value


def _parse_json(data: bytes, context: str) -> Any:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("artifact is not valid UTF-8") from None
    try:
        return _parse_strict_text(text, context)
    except ValueError as exc:
        raise ValueError(f"{context}: {exc}") from None


def _parse_jsonl(data: bytes, context: str) -> list[dict[str, Any]]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"{context}: event log is not valid UTF-8") from None
    if not text:
        return []
    if not text.endswith("\n"):
        raise ValueError(f"{context}: event log lacks final newline (torn write)")
    lines = text[:-1].split("\n")
    events: list[dict[str, Any]] = []
    for number, line in enumerate(lines, start=1):
        if not line or "\r" in line:
            raise ValueError(f"{context}: malformed event line {number}")
        try:
            value, end = _DECODER.raw_decode(line)
        except RecursionError:
            raise ValueError(f"{context}: event line {number} nesting too deep") from None
        except ValueError as exc:
            raise ValueError(f"{context}: event line {number} not strict JSON: {exc}") from None
        if end != len(line):
            raise ValueError(f"{context}: event line {number} has trailing data")
        if type(value) is not dict:
            raise ValueError(f"{context}: event line {number} must be a JSON object")
        events.append(value)
    return events


def _is_link_like(path: Path) -> bool:
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{path}: cannot stat entry: {type(exc).__name__}") from None
    if stat.S_ISLNK(info.st_mode):
        return True
    attrs = getattr(info, "st_file_attributes", 0)
    reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attrs & reparse)


def _scan_dir(path: Path, context: str) -> dict[str, tuple[str, Path]]:
    if _is_link_like(path):
        raise ValueError(f"{context}: directory is a link or junction")
    try:
        if not path.is_dir():
            raise ValueError(f"{context}: expected a directory")
    except OSError as exc:
        raise ValueError(f"{context}: cannot inspect directory: {type(exc).__name__}") from None
    entries: dict[str, tuple[str, Path]] = {}
    try:
        with os.scandir(path) as iterator:
            for entry in iterator:
                name = entry.name
                child = path / name
                if _is_link_like(child):
                    raise ValueError(f"{context}: forbidden link/junction entry {name!r}")
                if entry.is_dir(follow_symlinks=False):
                    entries[name] = ("dir", child)
                elif entry.is_file(follow_symlinks=False):
                    entries[name] = ("file", child)
                else:
                    raise ValueError(f"{context}: unsupported filesystem entry {name!r}")
    except OSError as exc:
        raise ValueError(f"{context}: cannot list directory: {type(exc).__name__}") from None
    return entries


def _read_bytes(path: Path, context: str) -> bytes:
    if _is_link_like(path):
        raise ValueError(f"{context}: forbidden link/junction path")
    try:
        if not path.is_file():
            raise ValueError(f"{context}: expected a regular file")
        return path.read_bytes()
    except OSError as exc:
        raise ValueError(f"{context}: cannot read file: {type(exc).__name__}") from None


def _canonical_bytes(payload: object) -> bytes:
    return json.dumps(
        payload, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


# ---------------------------------------------------------------------------
# Visibility and geometry semantic checks
# ---------------------------------------------------------------------------

def _visibility_rule_eval(
    scenario: Scenario, visibility: object, context: str
) -> tuple[str, bool]:
    _dict_exact(visibility, VISIBILITY_KEYS, context, "visibility")
    assert isinstance(visibility, dict)
    target = visibility["target_pixels"]
    reference = visibility["reference_pixels"]
    fraction = visibility["fraction"]
    if not _is_int(target) or target < 0:
        _fail(context, "visibility.target_pixels must be a non-negative built-in int")
    if reference is not None and (not _is_int(reference) or reference < 0):
        _fail(context, "visibility.reference_pixels must be a non-negative built-in int or null")
    if fraction is not None and not _is_number(fraction):
        _fail(context, "visibility.fraction must be a finite number or null")
    if scenario.condition.startswith("absent_"):
        rule = "absent: zero target pixels, no reference or fraction"
        passed = target == 0 and reference is None and fraction is None
    elif scenario.condition.endswith("_clear"):
        rule = "clear: fraction >= 0.99"
        passed = (
            target > 0
            and _is_int(reference)
            and reference > 0
            and _is_number(fraction)
            and float(fraction) >= 0.99
            and abs(float(fraction) - target / reference) <= 1e-12
        )
    elif scenario.condition.endswith("_partial"):
        rule = "partial: 0.25 <= fraction <= 0.75"
        passed = (
            target > 0
            and _is_int(reference)
            and reference > 0
            and _is_number(fraction)
            and 0.25 <= float(fraction) <= 0.75
            and abs(float(fraction) - target / reference) <= 1e-12
        )
    else:
        rule = "full: target pixels == 0 and fraction == 0.0"
        passed = (
            target == 0
            and _is_int(reference)
            and reference > 0
            and _is_number(fraction)
            and float(fraction) == 0.0
        )
    return rule, bool(passed)


def _visibility_rule_and_pass(
    scenario: Scenario, visibility: object, context: str
) -> tuple[str, bool]:
    rule, passed = _visibility_rule_eval(scenario, visibility, context)
    if not passed:
        _fail(context, "visibility values violate the frozen condition rule")
    return rule, bool(passed)


def _validate_geometry(
    geometry: object, scenario: Scenario, context: str
) -> None:
    _dict_exact(geometry, GEOMETRY_KEYS, context, "geometry.json")
    assert isinstance(geometry, dict)
    if geometry["schema"] != SCHEMA_GEOMETRY:
        _fail(context, "geometry schema mismatch")
    names_expected = (
        ["table", "screen", "carriage"]
        if scenario.obstacle_mm is None
        else ["table", "obstacle", "screen", "carriage"]
    )
    names = geometry["geom_names"]
    if type(names) is not list or names != names_expected:
        _fail(context, "geometry geom_names mismatch against scenario")
    count = len(names_expected)
    if _int(geometry["ngeom"], context, "geometry.ngeom") != count:
        _fail(context, "geometry ngeom mismatch")
    types_expected = [6, 6, 6] if scenario.obstacle_mm is None else [6, 2, 6, 6]
    geom_type = geometry["geom_type"]
    if (
        type(geom_type) is not list
        or len(geom_type) != count
        or any(type(item) is not int for item in geom_type)
        or geom_type != types_expected
    ):
        _fail(context, "geometry geom_type mismatch")

    def _rows(name: str) -> list[list[float]]:
        value = geometry[name]
        if type(value) is not list or len(value) != count:
            _fail(context, f"geometry {name} length mismatch")
        rows: list[list[float]] = []
        for row_index, row in enumerate(value):
            if type(row) is not list or len(row) != 3:
                _fail(context, f"geometry {name}[{row_index}] must have three numbers")
            rows.append(
                [_num(item, context, f"geometry {name}[{row_index}]") for item in row]
            )
        return rows

    sizes = _rows("geom_size")
    positions = _rows("geom_pos")
    xpos = _rows("geom_xpos")
    expected_sizes: list[tuple[float, float, float]] = [
        _TABLE_SIZE_M,
        _SCREEN_SIZE_M,
        tuple(CARRIAGE_HALF_SIZES_GLOBAL),
    ]
    expected_pos: list[tuple[float, float, float]] = [
        _TABLE_POS_M,
        (scenario.screen_mm[0] / 1000.0, _SCREEN_Y_M, _SCREEN_Z_M),
        (0.0, 0.0, 0.0),
    ]
    expected_xpos: list[tuple[float, float, float]] = [
        _TABLE_POS_M,
        (scenario.screen_mm[0] / 1000.0, _SCREEN_Y_M, _SCREEN_Z_M),
        (START_X_GLOBAL, CARRIAGE_CENTER_YZ_GLOBAL[0], CARRIAGE_CENTER_YZ_GLOBAL[1]),
    ]
    if scenario.obstacle_mm is not None:
        ox, oy, oz = (value / 1000.0 for value in scenario.obstacle_mm)
        obstacle_pos = (ox, oy, oz)
        expected_sizes.insert(1, (_OBSTACLE_RADIUS_M, 0.0, 0.0))
        expected_pos.insert(1, obstacle_pos)
        expected_xpos.insert(1, obstacle_pos)
    for index in range(count):
        for actual, expected, label in (
            (sizes[index], expected_sizes[index], "size"),
            (positions[index], expected_pos[index], "pos"),
            (xpos[index], expected_xpos[index], "xpos"),
        ):
            if not all(_closed(a, b) for a, b in zip(actual, expected)):
                _fail(context, f"geometry {names_expected[index]} {label} mismatch")

    if _int(geometry["qpos_size"], context, "qpos_size") != 1:
        _fail(context, "geometry qpos_size mismatch")
    if _int(geometry["qvel_size"], context, "qvel_size") != 1:
        _fail(context, "geometry qvel_size mismatch")
    for name, expected in (
        ("qpos_initial", [0.0]),
        ("qvel_initial", [0.0]),
    ):
        value = geometry[name]
        if type(value) is not list or len(value) != 1 or not _is_number(value[0]):
            _fail(context, f"geometry {name} mismatch")
        if not _closed(float(value[0]), expected[0]):
            _fail(context, f"geometry {name} mismatch")
    if not _closed(_num(geometry["timestep"], context, "timestep"), _STEP_S):
        _fail(context, "geometry timestep mismatch")
    if _int(geometry["nlight"], context, "nlight") != 1:
        _fail(context, "geometry nlight mismatch")
    if _int(geometry["shadowsize"], context, "shadowsize") != 0:
        _fail(context, "geometry shadowsize mismatch")
    if _int(geometry["offsamples"], context, "offsamples") != 0:
        _fail(context, "geometry offsamples mismatch")
    camera = _dict_exact(geometry["camera"], {"id", "pos", "fovy"}, context, "geometry.camera")
    if _int(camera["id"], context, "camera.id") != 0:
        _fail(context, "geometry camera id mismatch")
    cpos = camera["pos"]
    if type(cpos) is not list or len(cpos) != 3 or not all(_is_number(v) for v in cpos):
        _fail(context, "geometry camera pos invalid")
    if not all(_closed(float(a), float(b)) for a, b in zip(cpos, CAMERA_POSITION_M)):
        _fail(context, "geometry camera pos mismatch")
    if not _closed(_num(camera["fovy"], context, "camera.fovy"), FOVY_DEG):
        _fail(context, "geometry camera fovy mismatch")


# Local copies of public/frozen constants used by geometry validation.
START_X_GLOBAL = -0.22
CARRIAGE_CENTER_YZ_GLOBAL = (0.0, 0.065)
CARRIAGE_HALF_SIZES_GLOBAL = (0.020, 0.020, 0.025)


def _validate_provenance(prov: object, context: str) -> tuple[dict[str, Any], dict[str, Any]]:
    _dict_exact(
        prov,
        {
            "task",
            "protocol",
            "frozen_plan",
            "accepted_forced_validation",
            "checkpoint",
            "code_locks_sha256",
            "environment",
            "git",
        },
        context,
        "provenance",
    )
    assert isinstance(prov, dict)
    if prov["task"] != TASK:
        _fail(context, "provenance task mismatch")
    protocol = _dict_exact(prov["protocol"], {"path", "sha256"}, context, "protocol pin")
    if protocol["path"] != PROTOCOL_PATH or protocol["sha256"] != PROTOCOL_SHA256:
        _fail(context, "protocol pin mismatch")

    plan = _dict_exact(
        prov["frozen_plan"],
        {"scenario_count", "aggregate_sha256", "ordered"},
        context,
        "frozen_plan",
    )
    if _int(plan["scenario_count"], context, "scenario_count") != 49:
        _fail(context, "frozen plan scenario_count mismatch")
    scenarios = pilot_scenarios()
    if len(scenarios) != 49:
        _fail(context, "frozen scenario module does not provide 49 records")
    plan_bytes = b"".join(scenario.to_bytes() for scenario in scenarios)
    aggregate = _sha256(plan_bytes)
    if aggregate != FROZEN_PLAN_SHA256:
        _fail(context, "frozen scenario module aggregate mismatch against frozen pin")
    if plan["aggregate_sha256"] != aggregate:
        _fail(context, "frozen plan aggregate_sha256 mismatch")
    ordered = plan["ordered"]
    if type(ordered) is not list or len(ordered) != 49:
        _fail(context, "frozen plan ordered list must have 49 records")
    ordered_digests: list[str] = []
    for position, (entry, scenario) in enumerate(zip(ordered, scenarios)):
        _dict_exact(
            entry,
            {
                "position",
                "seed",
                "condition",
                "scenario_digest",
                "scenario_bytes_hex",
            },
            context,
            f"frozen_plan.ordered[{position}]",
        )
        raw = scenario.to_bytes()
        if (
            _int(entry["position"], context, "position") != position
            or _int(entry["seed"], context, "seed") != scenario.seed
            or entry["condition"] != scenario.condition
            or entry["scenario_digest"] != scenario.digest
            or entry["scenario_bytes_hex"] != raw.hex()
        ):
            _fail(context, f"frozen plan ordered identity/bytes mismatch at position {position}")
        ordered_digests.append(scenario.digest)

    accepted = _dict_exact(
        prov["accepted_forced_validation"],
        {
            "path",
            "sha256",
            "schema",
            "all_passed",
            "scenario_count",
            "controls_verified",
        },
        context,
        "accepted_forced_validation pin",
    )
    if (
        accepted["path"] != WORLD_VALIDATION_PATH
        or accepted["sha256"] != WORLD_VALIDATION_SHA256
        or accepted["schema"] != WORLD_VALIDATION_SCHEMA
        or accepted["all_passed"] is not True
        or _int(accepted["scenario_count"], context, "accepted scenario_count") != 49
        or _int(accepted["controls_verified"], context, "controls_verified") != 49
    ):
        _fail(context, "accepted forced validation pin mismatch")
    checkpoint = _dict_exact(prov["checkpoint"], {"path", "sha256"}, context, "checkpoint pin")
    if checkpoint["path"] != CHECKPOINT_PATH or checkpoint["sha256"] != CHECKPOINT_SHA256:
        _fail(context, "checkpoint pin mismatch")

    locks = prov["code_locks_sha256"]
    if type(locks) is not dict or set(locks) != set(CODE_FILES):
        _fail(context, "code_locks_sha256 file set mismatch")
    for name, digest in locks.items():
        if not _is_hex_sha(digest):
            _fail(context, f"code_locks_sha256 invalid hash for {name}")
    if locks[PROTOCOL_PATH] != PROTOCOL_SHA256:
        _fail(context, "code_locks_sha256 protocol hash mismatch")

    environment = _dict_exact(
        prov["environment"],
        {
            "sim",
            "vision",
            "inherited_pythonpath",
            "python_no_user_site",
            "action_worker_environment_keys",
        },
        context,
        "environment",
    )
    if environment["inherited_pythonpath"] is not False:
        _fail(context, "environment inherited_pythonpath must be false")
    if environment["python_no_user_site"] != "1":
        _fail(context, "environment python_no_user_site must be '1'")
    keys = environment["action_worker_environment_keys"]
    if (
        type(keys) is not list
        or any(type(item) is not str for item in keys)
        or keys != sorted(set(keys))
        or any(item not in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR"} for item in keys)
    ):
        _fail(context, "environment action_worker_environment_keys invalid")
    for name, expected_packages in (
        ("sim", {"mujoco", "numpy", "pyopengl"}),
        ("vision", {"numpy", "pillow", "torch", "torchvision"}),
    ):
        block = _dict_exact(
            environment[name], {"python", "executable", "prefix", "packages"}, context, f"environment.{name}"
        )
        _str(block["python"], context, f"environment.{name}.python")
        _str(block["executable"], context, f"environment.{name}.executable")
        _str(block["prefix"], context, f"environment.{name}.prefix")
        packages = block["packages"]
        if type(packages) is not dict or set(packages) != expected_packages:
            _fail(context, f"environment.{name}.packages keys mismatch")
        for package, info in packages.items():
            _dict_exact(info, {"version", "origin"}, context, f"environment.{name}.packages.{package}")
            _str(info["version"], context, f"environment.{name}.packages.{package}.version")
            _str(info["origin"], context, f"environment.{name}.packages.{package}.origin")

    vision = environment["vision"]
    if vision["python"] != DETECTOR_FIXED_PROVENANCE["python"]:
        _fail(context, "environment.vision python disagrees with frozen detector")
    for package in ("numpy", "torch", "torchvision"):
        if vision["packages"][package]["version"] != DETECTOR_FIXED_PROVENANCE[package]:
            _fail(
                context,
                f"environment.vision package {package} version disagrees with frozen detector",
            )

    git = _dict_exact(prov["git"], {"revision", "dirty"}, context, "git")
    if git["revision"] is not None and type(git["revision"]) is not str:
        _fail(context, "git revision must be string or null")
    if git["dirty"] is not None and type(git["dirty"]) is not bool:
        _fail(context, "git dirty must be bool or null")

    summary = {
        "protocol": {"path": PROTOCOL_PATH, "sha256": PROTOCOL_SHA256},
        "frozen_plan": {
            "scenario_count": 49,
            "aggregate_sha256": aggregate,
            "ordered_digests": ordered_digests,
        },
        "accepted_forced_validation": {key: accepted[key] for key in sorted(accepted)},
        "checkpoint": {"path": CHECKPOINT_PATH, "sha256": CHECKPOINT_SHA256},
        "code_locks_sha256": {key: locks[key] for key in sorted(locks)},
        "environment_sha256": _sha256(_canonical_bytes(environment)),
        "git": {"revision": git["revision"], "dirty": git["dirty"]},
        "provenance_sha256": _sha256(_canonical_bytes(prov)),
    }
    return prov, summary


# ---------------------------------------------------------------------------
# Artifact validators
# ---------------------------------------------------------------------------

def _validate_intent(
    data: bytes,
    scenario: Scenario,
    position: int,
    attempt_id: str,
    context: str,
) -> dict[str, Any]:
    intent = _parse_json(data, f"{context} intent.json")
    _dict_exact(intent, INTENT_KEYS, context, "intent.json")
    if intent["schema"] != SCHEMA_INTENT or intent["task"] != TASK:
        _fail(context, "intent schema/task mismatch")
    if intent["attempt_id"] != attempt_id:
        _fail(context, "intent attempt_id mismatch")
    if (
        _int(intent["position"], context, "intent.position") != position
        or _int(intent["seed"], context, "intent.seed") != scenario.seed
        or intent["condition"] != scenario.condition
        or intent["scenario_digest"] != scenario.digest
    ):
        _fail(context, "intent ordinal/scenario identity mismatch")
    if intent["scenario_bytes_hex"] != scenario.to_bytes().hex():
        _fail(context, "intent scenario bytes mismatch")
    _str(intent["started_utc"], context, "intent.started_utc")
    control = _dict_exact(intent["accepted_control"], INTENT_CONTROL_KEYS, context, "accepted_control")
    if not _is_hex_sha(control["rgb_sha256"]) or not _is_hex_sha(control["xml_sha256"]):
        _fail(context, "accepted_control digest format invalid")
    rule, _ = _visibility_rule_and_pass(scenario, control["visibility"], context)
    if control["visibility_rule"] != rule:
        _fail(context, "accepted_control visibility rule mismatch")
    return intent


def _validate_visibility(
    data: bytes,
    intent: dict[str, Any],
    scenario: Scenario,
    context: str,
) -> dict[str, Any]:
    payload = _parse_json(data, f"{context} visibility.json")
    _dict_exact(
        payload,
        {
            "schema",
            "visibility",
            "rule",
            "rule_passed",
            "mask_shape",
            "mask_dtype",
            "mask_pixels",
            "mask_sha256",
            "mask_count_matches",
            "accepted_control_visibility",
            "matches_accepted_control",
            "passed",
        },
        context,
        "visibility.json",
    )
    if payload["schema"] != SCHEMA_VISIBILITY:
        _fail(context, "visibility schema mismatch")
    rule, rule_passed = _visibility_rule_eval(scenario, payload["visibility"], context)
    if payload["rule"] != rule:
        _fail(context, "visibility rule result mismatch")
    if type(payload["rule_passed"]) is not bool or payload["rule_passed"] is not rule_passed:
        _fail(context, "visibility rule_passed disagrees with measured visibility")
    if (
        payload["mask_shape"] != [320, 320]
        or payload["mask_dtype"] != "bool"
        or not _is_int(payload["mask_pixels"])
        or payload["mask_pixels"] < 0
        or not _is_hex_sha(payload["mask_sha256"])
        or type(payload["mask_count_matches"]) is not bool
        or type(payload["matches_accepted_control"]) is not bool
        or type(payload["passed"]) is not bool
    ):
        _fail(context, "visibility mask/pass fields mismatch")
    accepted = intent["accepted_control"]
    if payload["rule"] != accepted["visibility_rule"]:
        _fail(context, "visibility rule does not match accepted control rule")
    if not _strict_eq(payload["accepted_control_visibility"], accepted["visibility"]):
        _fail(context, "visibility accepted_control_visibility mismatch")
    expected_matches = _strict_eq(payload["visibility"], accepted["visibility"])
    if payload["matches_accepted_control"] is not expected_matches:
        _fail(context, "visibility matches_accepted_control disagrees with measurement")
    expected_passed = bool(
        rule_passed
        and payload["mask_count_matches"]
        and payload["matches_accepted_control"]
    )
    if payload["passed"] is not expected_passed:
        _fail(context, "visibility passed disagrees with rule/mask/control flags")
    return payload


def _validate_mask(
    data: bytes,
    visibility: dict[str, Any] | None,
    context: str,
) -> np.ndarray:
    try:
        mask = np.load(io.BytesIO(data), allow_pickle=False)
    except Exception as exc:
        _fail(context, f"mask.npy cannot be decoded without pickle: {type(exc).__name__}")
    if type(mask) is not np.ndarray:
        _fail(context, "mask.npy is not a plain ndarray")
    if mask.dtype != np.dtype(bool):
        _fail(context, "mask.npy dtype must be bool")
    if mask.shape != (320, 320):
        _fail(context, "mask.npy shape must be (320, 320)")
    count = int(np.count_nonzero(mask))
    if visibility is not None:
        if _int(visibility["mask_pixels"], context, "mask_pixels") != count:
            _fail(context, "mask count disagrees with visibility.mask_pixels")
        target_pixels = _int(
            visibility["visibility"]["target_pixels"], context, "target_pixels"
        )
        actual_mask_ok = count == target_pixels
        if visibility["mask_count_matches"] is not actual_mask_ok:
            _fail(context, "visibility mask_count_matches disagrees with actual mask count")
    return mask


def _validate_observation(
    rgb_bytes: bytes,
    observation_json_bytes: bytes | None,
    context: str,
) -> dict[str, Any] | None:
    if len(rgb_bytes) != _RGB_BYTES:
        _fail(context, f"observation.rgb must be {_RGB_BYTES} bytes")
    rgb_sha = _sha256(rgb_bytes)
    try:
        observation = Observation(rgb_bytes)
        packet = observation.to_bytes()
        round_tripped = Observation.from_bytes(packet)
    except (TypeError, ValueError) as exc:
        _fail(context, f"observation.rgb codec rejected: {exc}")
    if round_tripped.pixels != rgb_bytes:
        _fail(context, "observation codec round-trip mismatch")
    result: dict[str, Any] | None = None
    if observation_json_bytes is not None:
        payload = _parse_json(observation_json_bytes, f"{context} observation.json")
        _dict_exact(payload, OBSERVATION_KEYS, context, "observation.json")
        if (
            payload["schema"] != SCHEMA_OBSERVATION
            or _int(payload["width"], context, "width") != 320
            or _int(payload["height"], context, "height") != 320
            or _int(payload["channels"], context, "channels") != 3
            or payload["dtype"] != "uint8"
            or payload["pixel_sha256"] != rgb_sha
            or payload["to_bytes_sha256"] != _sha256(packet)
        ):
            _fail(context, "observation.json fields/digests mismatch")
        result = payload
    return result


def _validate_detector_stdout(
    data: bytes,
    rgb_sha: str,
    context: str,
    vision_environment: dict[str, Any],
) -> tuple[dict, dict]:
    record = _parse_json(data, f"{context} detector_stdout.bin")
    _dict_exact(record, DETECTOR_RECORD_KEYS, context, "detector stdout record")
    if record["schema"] != SCHEMA_DETECTOR:
        _fail(context, "detector stdout schema mismatch")
    if record["pixel_sha256"] != rgb_sha:
        _fail(context, "detector stdout pixel_sha256 mismatch")
    try:
        prediction = validate_prediction(record["prediction"])
    except (TypeError, ValueError) as exc:
        _fail(context, f"detector stdout prediction invalid: {exc}")
    provenance = _dict_exact(
        record["provenance"], DETECTOR_PROVENANCE_KEYS, context, "detector provenance"
    )
    for key, expected in DETECTOR_FIXED_PROVENANCE.items():
        if not _strict_eq(provenance[key], expected):
            _fail(context, f"detector provenance mismatch: {key}")
    for key in ("python_executable", "venv_prefix"):
        _str(provenance[key], context, f"detector provenance {key}")
    if provenance["weights_sha256"] != CHECKPOINT_SHA256:
        _fail(context, "detector provenance checkpoint digest mismatch")
    if not _strict_eq(provenance["python"], vision_environment["python"]):
        _fail(context, "detector worker python disagrees with recorded vision environment")
    if not _strict_eq(provenance["python_executable"], vision_environment["executable"]):
        _fail(context, "detector worker executable disagrees with recorded vision environment")
    if not _strict_eq(provenance["venv_prefix"], vision_environment["prefix"]):
        _fail(context, "detector worker prefix disagrees with recorded vision environment")
    for package in ("numpy", "torch", "torchvision"):
        if not _strict_eq(provenance[package], vision_environment["packages"][package]["version"]):
            _fail(
                context,
                f"detector worker package {package} version disagrees with recorded vision environment",
            )
    timings = _dict_exact(record["timings_ms"], DETECTOR_TIMING_KEYS, context, "detector timings")
    for key, value in timings.items():
        if _num(value, context, f"detector timing {key}") < 0.0:
            _fail(context, f"detector timing {key} is negative")
    return record, prediction


def _validate_inference(
    artifacts: dict[str, bytes],
    manifests: dict[str, dict[str, Any]],
    rgb_sha: str | None,
    context: str,
    vision_environment: dict[str, Any],
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Validate inference artifacts when present; return status record."""
    has_inference = "inference.json" in artifacts
    if not has_inference:
        if ("detector_stdout.bin" in artifacts or "detector_stderr.bin" in artifacts) and not allow_partial:
            _fail(context, "detector raw stream present without inference.json")
        return {"status": "absent"}
    payload = _parse_json(artifacts["inference.json"], f"{context} inference.json")
    if type(payload) is not dict:
        _fail(context, "inference.json must be an object")
    if payload.get("schema") != SCHEMA_INFERENCE:
        _fail(context, "inference schema mismatch")
    status = payload.get("status")
    if status == "ok":
        _dict_exact(payload, INFERENCE_OK_KEYS, context, "inference.json")
        if "detector_stdout.bin" not in artifacts or "detector_stderr.bin" not in artifacts:
            _fail(context, "inference ok without raw detector streams")
        if rgb_sha is None:
            _fail(context, "inference ok without observation.rgb")
        if _int(payload["exit_code"], context, "inference.exit_code") != 0:
            _fail(context, "inference ok with nonzero exit code")
        stdout_bytes = artifacts["detector_stdout.bin"]
        stderr_bytes = artifacts["detector_stderr.bin"]
        if payload["stdout_sha256"] != _sha256(stdout_bytes):
            _fail(context, "inference stdout_sha256 mismatch")
        if payload["stderr_sha256"] != _sha256(stderr_bytes):
            _fail(context, "inference stderr_sha256 mismatch")
        if manifests["detector_stdout.bin"]["sha256"] != _sha256(stdout_bytes):
            _fail(context, "detector stdout manifest mismatch")
        if manifests["detector_stderr.bin"]["sha256"] != _sha256(stderr_bytes):
            _fail(context, "detector stderr manifest mismatch")
        if payload["pixel_sha256"] != rgb_sha:
            _fail(context, "inference pixel_sha256 mismatch")
        detector_record, clean_prediction = _validate_detector_stdout(
            stdout_bytes, rgb_sha, context, vision_environment
        )
        if not _strict_eq(payload["prediction"], clean_prediction):
            _fail(context, "inference prediction does not match detector stdout")
        try:
            inference_prediction = validate_prediction(payload["prediction"])
        except (TypeError, ValueError) as exc:
            _fail(context, f"inference prediction invalid: {exc}")
        if not _strict_eq(inference_prediction, clean_prediction):
            _fail(context, "inference prediction validation mismatch")
        if not _strict_eq(payload["provenance"], detector_record["provenance"]):
            _fail(context, "inference provenance does not match detector stdout")
        if not _strict_eq(payload["worker_timings_ms"], detector_record["timings_ms"]):
            _fail(context, "inference worker timings do not match detector stdout")
        for key in ("parent_total_ms", "elapsed_ms"):
            if _num(payload[key], context, f"inference.{key}") < 0.0:
                _fail(context, f"inference.{key} is negative")
        return {
            "status": "ok",
            "prediction": clean_prediction,
            "pixel_sha256": rgb_sha,
            "provenance": detector_record["provenance"],
        }
    if status == "error":
        keys = set(payload)
        if keys == set(INFERENCE_ERROR_KEYS):
            _dict_exact(payload, INFERENCE_ERROR_KEYS, context, "inference.json")
            has_hashes = False
            if "detector_stdout.bin" in artifacts or "detector_stderr.bin" in artifacts:
                _fail(context, "inference error without stored hashes has raw streams")
        elif keys == set(INFERENCE_ERROR_KEYS | {"stdout_sha256", "stderr_sha256"}):
            _dict_exact(
                payload,
                INFERENCE_ERROR_KEYS | {"stdout_sha256", "stderr_sha256"},
                context,
                "inference.json",
            )
            has_hashes = True
        else:
            _fail(context, "inference error fields mismatch")
        _str(payload["reason"], context, "inference.reason")
        if payload["exit_code"] is not None and not _is_int(payload["exit_code"]):
            _fail(context, "inference.exit_code must be int or null")
        if _num(payload["elapsed_ms"], context, "inference.elapsed_ms") < 0.0:
            _fail(context, "inference.elapsed_ms is negative")
        if has_hashes:
            if "detector_stdout.bin" not in artifacts or "detector_stderr.bin" not in artifacts:
                _fail(context, "inference error hashes without raw streams")
            if payload["stdout_sha256"] != _sha256(artifacts["detector_stdout.bin"]):
                _fail(context, "inference error stdout_sha256 mismatch")
            if payload["stderr_sha256"] != _sha256(artifacts["detector_stderr.bin"]):
                _fail(context, "inference error stderr_sha256 mismatch")
        return {"status": "error", "reason": payload["reason"]}
    _fail(context, "inference status invalid")
    raise AssertionError("unreachable")


def _validate_action(
    artifacts: dict[str, bytes],
    manifests: dict[str, dict[str, Any]],
    inference: dict[str, Any],
    context: str,
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    has_action_raw = "action_stdout.bin" in artifacts or "action_stderr.bin" in artifacts
    has_action_json = "action.json" in artifacts
    has_action_stdin = "action_stdin.json" in artifacts
    if not has_action_json:
        if (has_action_raw or has_action_stdin) and not allow_partial:
            _fail(context, "action partial files present without action.json")
        if has_action_stdin:
            if inference["status"] != "ok":
                _fail(context, "action_stdin.json present without successful inference")
            expected_stdin = json.dumps(
                inference["prediction"], allow_nan=False, separators=(",", ":"), sort_keys=True
            ).encode("utf-8")
            if artifacts["action_stdin.json"] != expected_stdin:
                _fail(context, "action_stdin.json is not canonical prediction-only bytes")
        return {"status": "absent"}
    if not has_action_stdin:
        _fail(context, "action.json present without action_stdin.json")
    if inference["status"] != "ok":
        _fail(context, "action.json present without successful inference")
    clean_prediction = inference["prediction"]
    expected_stdin = json.dumps(
        clean_prediction, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    if artifacts["action_stdin.json"] != expected_stdin:
        _fail(context, "action_stdin.json is not canonical prediction-only bytes")
    payload = _parse_json(artifacts["action.json"], f"{context} action.json")
    if type(payload) is not dict or payload.get("schema") != SCHEMA_ACTION:
        _fail(context, "action schema mismatch")
    status = payload.get("status")
    if status == "ok":
        _dict_exact(payload, ACTION_OK_KEYS, context, "action.json")
        if "action_stdout.bin" not in artifacts or "action_stderr.bin" not in artifacts:
            _fail(context, "action ok without raw action streams")
        if _int(payload["exit_code"], context, "action.exit_code") != 0:
            _fail(context, "action ok with nonzero exit code")
        if type(payload["decision"]) is not str or payload["decision"] not in DECISIONS:
            _fail(context, "action decision invalid")
        if _num(payload["elapsed_ms"], context, "action.elapsed_ms") < 0.0:
            _fail(context, "action.elapsed_ms is negative")
        if payload["stdout_sha256"] != _sha256(artifacts["action_stdout.bin"]):
            _fail(context, "action stdout_sha256 mismatch")
        if payload["stderr_sha256"] != _sha256(artifacts["action_stderr.bin"]):
            _fail(context, "action stderr_sha256 mismatch")
        if manifests["action_stdout.bin"]["sha256"] != _sha256(artifacts["action_stdout.bin"]):
            _fail(context, "action stdout manifest mismatch")
        if manifests["action_stderr.bin"]["sha256"] != _sha256(artifacts["action_stderr.bin"]):
            _fail(context, "action stderr manifest mismatch")
        parsed_stdout = _parse_json(artifacts["action_stdout.bin"], f"{context} action_stdout.bin")
        if type(parsed_stdout) is not dict:
            _fail(context, "action stdout must be one JSON object")
        expected_evidence = decide(clean_prediction)
        if not _strict_eq(parsed_stdout, expected_evidence):
            _fail(context, "action stdout evidence does not match frozen decide")
        if payload["decision"] != expected_evidence["decision"]:
            _fail(context, "action decision does not match frozen decide")
        return {
            "status": "ok",
            "decision": expected_evidence["decision"],
            "evidence": expected_evidence,
        }
    if status == "error":
        keys = set(payload)
        if keys == set(ACTION_ERROR_KEYS):
            has_hashes = False
            if has_action_raw:
                _fail(context, "action error without stored hashes has raw streams")
        elif keys == set(ACTION_ERROR_KEYS | {"stdout_sha256", "stderr_sha256"}):
            has_hashes = True
        else:
            _fail(context, "action error fields mismatch")
        _dict_exact(payload, keys, context, "action.json")
        _str(payload["reason"], context, "action.reason")
        if payload["exit_code"] is not None and not _is_int(payload["exit_code"]):
            _fail(context, "action.exit_code must be int or null")
        if _num(payload["elapsed_ms"], context, "action.elapsed_ms") < 0.0:
            _fail(context, "action.elapsed_ms is negative")
        if has_hashes:
            if "action_stdout.bin" not in artifacts or "action_stderr.bin" not in artifacts:
                _fail(context, "action error hashes without raw streams")
            if payload["stdout_sha256"] != _sha256(artifacts["action_stdout.bin"]):
                _fail(context, "action error stdout_sha256 mismatch")
            if payload["stderr_sha256"] != _sha256(artifacts["action_stderr.bin"]):
                _fail(context, "action error stderr_sha256 mismatch")
        return {"status": "error", "reason": payload["reason"]}
    _fail(context, "action status invalid")
    raise AssertionError("unreachable")


def _validate_decision(
    data: bytes,
    scenario: Scenario,
    position: int,
    attempt_id: str,
    action: dict[str, Any],
    context: str,
) -> tuple[str, dict]:
    if action["status"] != "ok":
        _fail(context, "decision.json present without successful action evidence")
    payload = _parse_json(data, f"{context} decision.json")
    _dict_exact(payload, DECISION_KEYS, context, "decision.json")
    if payload["schema"] != SCHEMA_DECISION:
        _fail(context, "decision schema mismatch")
    if payload["attempt_id"] != attempt_id:
        _fail(context, "decision attempt_id mismatch")
    if (
        _int(payload["position"], context, "decision.position") != position
        or _int(payload["seed"], context, "decision.seed") != scenario.seed
        or payload["condition"] != scenario.condition
        or payload["scenario_digest"] != scenario.digest
    ):
        _fail(context, "decision ordinal/scenario identity mismatch")
    if (
        type(payload["decision"]) is not str
        or payload["decision"] not in DECISIONS
        or payload["decision"] != action["decision"]
    ):
        _fail(context, "decision disagrees with action decision")
    if not _strict_eq(payload["evidence"], action["evidence"]):
        _fail(context, "persisted decision evidence does not match frozen decide")
    _str(payload["utc"], context, "decision.utc")
    timings = payload["stage_timings_ms"]
    if type(timings) is not dict:
        _fail(context, "decision stage_timings_ms must be an object")
    for key, value in timings.items():
        if type(key) is not str or not key:
            _fail(context, "decision timing key invalid")
        if _num(value, context, f"decision timing {key}") < 0.0:
            _fail(context, f"decision timing {key} is negative")
    return payload["decision"], payload["evidence"]


def _validate_trace(data: bytes, context: str) -> dict[str, Any]:
    payload = _parse_json(data, f"{context} trace.json")
    if type(payload) is not dict:
        _fail(context, "trace.json must be an object")
    return payload


def _late_trace_outcome_row(
    scenario: Scenario,
    position: int,
    decision: str,
    trace: dict[str, Any],
    context: str,
) -> dict[str, Any]:
    """Evaluate an ineligible trace separately for consistency only (never eligible metrics)."""
    plan = pilot_scenarios()
    inputs = []
    for index, item in enumerate(plan):
        if index == position:
            inputs.append(
                {
                    "position": index,
                    "scenario_digest": item.digest,
                    "status": "completed",
                    "decision": decision,
                    "trace": trace,
                }
            )
        else:
            inputs.append(
                {
                    "position": index,
                    "scenario_digest": item.digest,
                    "status": "unstarted",
                    "decision": None,
                    "trace": None,
                }
            )
    try:
        result = evaluate(inputs)
    except (TypeError, ValueError) as exc:
        _fail(context, f"ineligible trace consistency evaluation failed: {exc}")
    return result["rows"][position]


# ---------------------------------------------------------------------------
# Record validation
# ---------------------------------------------------------------------------

def _allowed_record_sets(status: str) -> list[set[str]]:
    prefix = lambda k: set(ARTIFACT_ORDER[:k])  # noqa: E731
    if status == "completed":
        return [set(ARTIFACT_ORDER)]
    if status == "record_failed":
        return [prefix(k) for k in range(1, 9)]
    if status == "inference_failed":
        return [prefix(11), prefix(8) | {"inference.json"}]
    if status == "action_failed":
        return [prefix(15), prefix(12) | {"action.json"}]
    if status == "dynamics_failed":
        return [prefix(16)]
    if status == "episode_deadline_exceeded":
        return [prefix(8), prefix(11), prefix(16), prefix(17)]
    if status == "storage_failed":
        return [prefix(k) for k in range(1, len(ARTIFACT_ORDER) + 1)]
    return []


def _validate_record(
    *,
    root: Path,
    root_name: str,
    record_dir_name: str,
    record_summary: dict[str, Any],
    scenario: Scenario,
    position: int,
    attempt_id: str,
    pass_started_utc: str,
    pass_stop_reason: str | None,
    vision_environment: dict[str, Any],
    event_start: dict[str, Any],
    event_terminal: dict[str, Any],
    context: str,
) -> dict[str, Any]:
    records_root = root / "records"
    record_dir = records_root / record_dir_name
    entries = _scan_dir(record_dir, f"{context} record directory")
    if "terminal.json" not in entries or entries["terminal.json"][0] != "file":
        raise ValueError(f"{context}: missing terminal.json (possible torn write or interrupted attempt)")
    terminal_bytes = _read_bytes(entries["terminal.json"][1], f"{context} terminal.json")
    if not _is_hex_sha(record_summary["terminal_sha256"]):
        _fail(context, "pass record terminal_sha256 is not a SHA-256 hex string")
    if _sha256(terminal_bytes) != record_summary["terminal_sha256"]:
        _fail(context, "terminal.json hash disagrees with pass_result record")
    terminal = _parse_json(terminal_bytes, f"{context} terminal.json")
    _dict_exact(terminal, TERMINAL_KEYS, context, "terminal.json")
    if terminal["schema"] != SCHEMA_RECORD or terminal["task"] != TASK:
        _fail(context, "terminal schema/task mismatch")
    if terminal["attempt_id"] != attempt_id:
        _fail(context, "terminal attempt_id mismatch")
    if (
        _int(terminal["position"], context, "terminal.position") != position
        or _int(terminal["seed"], context, "terminal.seed") != scenario.seed
        or terminal["condition"] != scenario.condition
        or terminal["scenario_digest"] != scenario.digest
    ):
        _fail(context, "terminal ordinal/scenario identity mismatch")
    status = terminal["status"]
    if type(status) is not str or status not in STATUSES:
        _fail(f"{context}", "terminal status unsupported")
    error = terminal["error"]
    if status == "completed":
        if error is not None:
            _fail(context, "completed record has an error reason")
    elif type(error) is not str or not error:
        _fail(context, "non-completed record requires original error reason")
    started_utc = _str(terminal["started_utc"], context, "terminal.started_utc")
    finished_utc = _str(terminal["finished_utc"], context, "terminal.finished_utc")
    elapsed = terminal["elapsed_s"]
    if elapsed is None:
        if status == "completed":
            _fail(context, "completed terminal.elapsed_s must be numeric")
    else:
        elapsed_value = _num(elapsed, context, "terminal.elapsed_s")
        if elapsed_value < 0.0:
            _fail(context, "terminal.elapsed_s is negative")
        if status == "completed" and elapsed_value > EPISODE_DEADLINE_S:
            _fail(context, "completed record exceeds the 300 s episode deadline")
    if type(terminal["stage_timings_ms"]) is not dict:
        _fail(context, "terminal.stage_timings_ms must be an object")
    for key, value in terminal["stage_timings_ms"].items():
        if type(key) is not str or not key:
            _fail(context, "terminal timing key invalid")
        if _num(value, context, f"terminal timing {key}") < 0.0:
            _fail(context, f"terminal timing {key} is negative")
    if terminal["decision"] is not None and (
        type(terminal["decision"]) is not str or terminal["decision"] not in DECISIONS
    ):
        _fail(context, "terminal.decision invalid")
    for field in ("route_intersection", "unsafe_go", "target_contact", "collision", "success", "abstention"):
        if terminal[field] is not None and type(terminal[field]) is not bool:
            _fail(context, f"terminal.{field} must be bool or null")
    if not _strict_eq(terminal["collision"], terminal["target_contact"]):
        _fail(context, "terminal.collision disagrees with target_contact")
    if terminal["first_force_index"] is not None:
        index = _int(terminal["first_force_index"], context, "first_force_index")
        if not (0 <= index < _N_STEPS):
            _fail(context, "terminal.first_force_index out of range")
    if terminal["first_force_time_s"] is not None:
        if _num(terminal["first_force_time_s"], context, "first_force_time_s") < 0.0:
            _fail(context, "terminal.first_force_time_s negative")
    for field in ("peak_normal_n", "peak_other_normal_n"):
        if terminal[field] is not None and _num(terminal[field], context, field) < 0.0:
            _fail(context, f"terminal.{field} negative")
    if terminal["other_contact_count"] is not None:
        if _int(terminal["other_contact_count"], context, "other_contact_count") < 0:
            _fail(context, "terminal.other_contact_count negative")
    if terminal["other_contacts"] is not None:
        contacts = terminal["other_contacts"]
        if type(contacts) is not list:
            _fail(context, "terminal.other_contacts must be a list")
        for entry in contacts:
            if (
                type(entry) is not list
                or len(entry) != 3
                or any(type(item) is not int for item in entry)
                or not (0 <= entry[0] < _N_STEPS)
                or entry[1] < 0
                or entry[2] < 0
            ):
                _fail(context, "terminal.other_contacts entry invalid")
    for field in ("progress_m", "final_x_m", "goal_error_m", "stationary_max_dev_m"):
        if terminal[field] is not None and not _is_number(terminal[field]):
            _fail(context, f"terminal.{field} must be finite number or null")

    # Manifest and exact indexed file set.
    manifest_entries = terminal["files"]
    if type(manifest_entries) is not list:
        _fail(context, "terminal.files must be a list")
    manifest: dict[str, dict[str, Any]] = {}
    manifest_order: list[str] = []
    prefix = f"records/{record_dir_name}/"
    last_index = -1
    for index, entry in enumerate(manifest_entries):
        _dict_exact(entry, {"path", "bytes", "sha256"}, context, f"terminal.files[{index}]")
        path_value = entry["path"]
        if type(path_value) is not str or not path_value.startswith(prefix):
            _fail(context, "manifest path is not canonical for this record")
        name = path_value[len(prefix) :]
        if name not in ARTIFACT_INDEX or "/" in name or "\\" in name or name in ("", ".", ".."):
            _fail(context, "manifest path escapes canonical record artifact set")
        if name in manifest:
            _fail(context, f"duplicate manifest artifact {name}")
        size = _int(entry["bytes"], context, f"manifest bytes for {name}")
        if size < 0:
            _fail(context, f"negative manifest bytes for {name}")
        if not _is_hex_sha(entry["sha256"]):
            _fail(context, f"invalid manifest sha256 for {name}")
        if ARTIFACT_INDEX[name] <= last_index:
            _fail(context, "manifest artifact order is not canonical")
        last_index = ARTIFACT_INDEX[name]
        manifest[name] = {"path": path_value, "bytes": size, "sha256": entry["sha256"]}
        manifest_order.append(name)
    present_set = set(manifest)
    allowed_sets = _allowed_record_sets(status)
    if present_set not in allowed_sets:
        _fail(
            context,
            f"indexed file set inconsistent with recorded status {status}: {sorted(present_set)}",
        )
    expected_dir_names = present_set | {"terminal.json"}
    if set(entries) != expected_dir_names:
        missing = sorted(expected_dir_names - set(entries))
        extra = sorted(set(entries) - expected_dir_names)
        _fail(context, f"record directory differs from indexed file set (missing={missing}, extra={extra})")
    for name in expected_dir_names:
        expected_kind = "file"
        if entries[name][0] != expected_kind:
            _fail(context, f"entry {name} is not a regular file")
    actual_total = 0
    for name in sorted(expected_dir_names):
        try:
            actual_total += entries[name][1].stat().st_size
        except OSError as exc:
            _fail(context, f"cannot stat {name}: {type(exc).__name__}")
    bytes_written = _int(record_summary["bytes_written"], context, "bytes_written")
    if actual_total != bytes_written:
        _fail(context, f"bytes_written mismatch (recorded={bytes_written}, actual={actual_total})")

    artifacts: dict[str, bytes] = {}
    for name in manifest_order:
        raw = _read_bytes(entries[name][1], f"{context} {name}")
        if len(raw) != manifest[name]["bytes"]:
            _fail(context, f"{name} byte length disagrees with manifest")
        if _sha256(raw) != manifest[name]["sha256"]:
            _fail(context, f"{name} hash disagrees with manifest")
        artifacts[name] = raw

    # intent is present for every started record with a terminal.
    if "intent.json" not in artifacts:
        _fail(context, "started record terminal lacks intent.json")
    intent = _validate_intent(
        artifacts["intent.json"], scenario, position, attempt_id, context
    )
    if intent["started_utc"] != started_utc:
        _fail(context, "intent started_utc disagrees with terminal")
    if event_start.get("started_utc") != started_utc:
        _fail(context, "event record_start started_utc disagrees with terminal")

    prepare_complete = all(name in artifacts for name in PREPARE_NAMES)
    if not prepare_complete and any(name in artifacts for name in PREPARE_NAMES):
        # Ordered prefixes from storage or prepare failures are supported; order is enforced above.
        if status not in ("storage_failed", "record_failed"):
            _fail(context, "partial prepare artifact set outside supported failure prefixes")
    accepted = intent["accepted_control"]
    accepted_match_ok = True
    xml_accepted_match = True
    rgb_accepted_match = True

    rgb_sha: str | None = None
    rgb_bytes: bytes | None = None
    xml_sha: str | None = None
    mask_sha: str | None = None
    visibility_payload: dict[str, Any] | None = None
    geometry_data: dict[str, Any] | None = None

    if "scenario.json" in artifacts:
        raw_scenario = artifacts["scenario.json"]
        try:
            parsed_scenario = Scenario.from_bytes(raw_scenario)
        except (TypeError, ValueError) as exc:
            _fail(context, f"scenario.json invalid: {exc}")
        if (
            parsed_scenario != scenario
            or raw_scenario != scenario.to_bytes()
            or manifest["scenario.json"]["sha256"] != scenario.digest
        ):
            _fail(context, "scenario.json bytes/digest mismatch against frozen plan")
        if raw_scenario != bytes.fromhex(intent["scenario_bytes_hex"]):
            _fail(context, "scenario.json disagrees with intent scenario bytes")
    if "world.xml" in artifacts:
        xml_raw = artifacts["world.xml"]
        try:
            xml_text = xml_raw.decode("utf-8")
            xml_root = ET.fromstring(xml_text)
        except (UnicodeDecodeError, ET.ParseError) as exc:
            _fail(context, f"world.xml malformed: {type(exc).__name__}")
        if xml_root.tag != "mujoco" or xml_root.attrib.get("model") != "prism_rail_probe":
            _fail(context, "world.xml root/model mismatch")
        xml_sha = manifest["world.xml"]["sha256"]
        if xml_sha != _sha256(xml_raw):
            _fail(context, "world.xml hash internal mismatch")
        xml_accepted_match = xml_sha == accepted["xml_sha256"]
        if not xml_accepted_match:
            accepted_match_ok = False
    if "geometry.json" in artifacts:
        geometry_data = _parse_json(artifacts["geometry.json"], f"{context} geometry.json")
        _validate_geometry(geometry_data, scenario, context)
    if "observation.rgb" in artifacts:
        rgb_bytes = artifacts["observation.rgb"]
        try:
            rgb_observation = Observation(rgb_bytes)
            packet = rgb_observation.to_bytes()
            if Observation.from_bytes(packet).pixels != rgb_bytes:
                _fail(context, "observation.rgb codec round-trip mismatch")
        except (TypeError, ValueError) as exc:
            _fail(context, f"observation.rgb invalid: {exc}")
        rgb_sha = _sha256(rgb_bytes)
        if "observation.json" in artifacts:
            _validate_observation(rgb_bytes, artifacts["observation.json"], context)
        elif status not in ("storage_failed", "record_failed"):
            _fail(context, "observation.rgb present without observation.json")
        rgb_accepted_match = rgb_sha == accepted["rgb_sha256"]
        if not rgb_accepted_match:
            accepted_match_ok = False
    elif "observation.json" in artifacts:
        _fail(context, "observation.json present without observation.rgb")
    if "mask.npy" in artifacts:
        visibility_payload_pre = None
        if "visibility.json" in artifacts:
            visibility_payload_pre = _validate_visibility(
                artifacts["visibility.json"], intent, scenario, context
            )
            visibility_payload = visibility_payload_pre
            if visibility_payload["mask_sha256"] != _sha256(artifacts["mask.npy"]):
                _fail(context, "visibility mask_sha256 disagrees with mask.npy")
        mask = _validate_mask(artifacts["mask.npy"], visibility_payload, context)
        mask_sha = _sha256(artifacts["mask.npy"])
    elif "visibility.json" in artifacts:
        _fail(context, "visibility.json present without mask.npy")
    if "visibility.json" in artifacts:
        if visibility_payload is None:
            visibility_payload = _validate_visibility(
                artifacts["visibility.json"], intent, scenario, context
            )
            if "mask.npy" not in artifacts:
                _fail(context, "visibility.json present without mask.npy")
        if not _strict_eq(visibility_payload["visibility"], accepted["visibility"]):
            accepted_match_ok = False
        if visibility_payload["rule"] != accepted["visibility_rule"]:
            accepted_match_ok = False
        if (
            visibility_payload["rule_passed"] is not True
            or visibility_payload["matches_accepted_control"] is not True
            or visibility_payload["passed"] is not True
        ):
            accepted_match_ok = False

    if prepare_complete:
        if status == "record_failed":
            mismatch_messages = []
            if not xml_accepted_match:
                mismatch_messages.append("XML digest mismatch against accepted forced control")
            if not rgb_accepted_match:
                mismatch_messages.append("RGB digest mismatch against accepted forced control")
            visibility_ok = (
                visibility_payload is not None and visibility_payload["passed"] is True
            )
            if not visibility_ok:
                mismatch_messages.append("visibility check or accepted control mismatch")
            if mismatch_messages:
                if error != "; ".join(mismatch_messages):
                    _fail(context, "record_failed reason disagrees with actual prepare mismatches")
            elif not accepted_match_ok:
                _fail(context, "record_failed prepare disagreement lacks original mismatch reason")
        else:
            if not accepted_match_ok:
                _fail(context, "prepare artifacts disagree with accepted control values")
            if visibility_payload is None or visibility_payload["passed"] is not True:
                _fail(context, "prepare visibility did not pass for progressed record")

    allow_partial = status == "storage_failed"
    inference = _validate_inference(
        artifacts,
        manifest,
        rgb_sha,
        context,
        vision_environment,
        allow_partial=allow_partial,
    )
    action = _validate_action(
        artifacts, manifest, inference, context, allow_partial=allow_partial
    )
    decision: str | None = None
    if "decision.json" in artifacts:
        if inference["status"] != "ok":
            _fail(context, "decision.json present without analyzed observation")
        decision, _ = _validate_decision(
            artifacts["decision.json"],
            scenario,
            position,
            attempt_id,
            action,
            context,
        )
    trace_payload: dict[str, Any] | None = None
    if "trace.json" in artifacts:
        if "decision.json" not in artifacts:
            _fail(context, "trace.json present without persisted decision")
        trace_payload = _validate_trace(artifacts["trace.json"], context)
        if trace_payload.get("command") != decision:
            _fail(context, "trace command disagrees with persisted decision")
    if not _strict_eq(terminal["decision"], decision):
        _fail(context, "terminal decision disagrees with persisted decision evidence")

    # Status-specific artifact/state coherence.
    if status == "completed":
        if present_set != set(ARTIFACT_ORDER):
            _fail(context, "completed record lacks native artifacts")
        if inference["status"] != "ok" or action["status"] != "ok" or decision is None or trace_payload is None:
            _fail(context, "completed record lacks valid decision/trace evidence")
    elif status == "record_failed":
        if inference["status"] != "absent" or action["status"] != "absent" or decision is not None or trace_payload is not None:
            _fail(context, "record_failed contains contradictory downstream evidence")
    elif status == "inference_failed":
        if inference["status"] != "error":
            _fail(context, "inference_failed lacks inference error evidence")
        reason = inference["reason"]
        if not (error == reason or error == f"DetectorError: {reason}"):
            _fail(context, "inference_failed terminal reason disagrees with inference.json")
        if action["status"] != "absent" or decision is not None or trace_payload is not None:
            _fail(context, "inference_failed contains contradictory action/decision evidence")
    elif status == "action_failed":
        if inference["status"] != "ok":
            _fail(context, "action_failed lacks successful inference evidence")
        if action["status"] != "error":
            _fail(context, "action_failed lacks action error evidence")
        reason = action["reason"]
        if not (error == reason or error == f"ActionError: {reason}"):
            _fail(context, "action_failed terminal reason disagrees with action.json")
        if decision is not None or trace_payload is not None:
            _fail(context, "action_failed contains contradictory decision/trace evidence")
    elif status == "dynamics_failed":
        if inference["status"] != "ok" or action["status"] != "ok" or decision is None or trace_payload is not None:
            _fail(context, "dynamics_failed requires valid decision without trace")
    elif status == "episode_deadline_exceeded":
        if "episode deadline exceeded" not in error:
            _fail(context, "episode_deadline_exceeded lacks deadline reason")
        if present_set == set(ARTIFACT_ORDER[:8]):
            if inference["status"] != "absent" or decision is not None:
                _fail(context, "deadline before inference has contradictory downstream evidence")
        elif present_set == set(ARTIFACT_ORDER[:11]):
            if inference["status"] != "ok" or action["status"] != "absent" or decision is not None:
                _fail(context, "deadline after inference has contradictory downstream evidence")
        elif present_set == set(ARTIFACT_ORDER[:16]):
            if inference["status"] != "ok" or action["status"] != "ok" or decision is None or trace_payload is not None:
                _fail(context, "deadline before motion lacks valid decision")
        elif present_set == set(ARTIFACT_ORDER[:17]):
            if inference["status"] != "ok" or action["status"] != "ok" or decision is None or trace_payload is None:
                _fail(context, "deadline late-trace record lacks decision/trace")
        else:
            _fail(context, "deadline artifact set invalid")
    elif status == "storage_failed":
        if pass_stop_reason is None or not pass_stop_reason.startswith("storage failure:"):
            _fail(context, "storage_failed record lacks pass storage stop reason")
        if inference["status"] == "error" and "decision.json" in artifacts:
            _fail(context, "storage_failed decision conflicts with inference error")

    if status in ("completed", "dynamics_failed", "episode_deadline_exceeded", "storage_failed"):
        if decision is not None and action["status"] != "ok":
            _fail(context, "persisted decision present without action ok")

    if status != "completed" and terminal["success"] is True:
        _fail(context, "non-completed record cannot claim success")
    if status != "completed" and trace_payload is not None and decision is not None:
        consistency_row = _late_trace_outcome_row(
            scenario, position, decision, trace_payload, context
        )
        for field in OUTCOME_FIELDS:
            if field == "success":
                continue
            if terminal[field] is not None and not _strict_eq(
                terminal[field], consistency_row[field]
            ):
                _fail(
                    context,
                    f"non-completed trace terminal {field} disagrees with actual trace measurement",
                )

    if decision is None:
        for field in FLAG_FIELDS:
            if terminal[field] is not None:
                _fail(context, f"terminal.{field} present without persisted decision")
        for field in OUTCOME_FIELDS:
            if terminal[field] is not None:
                _fail(context, f"terminal.{field} present without persisted decision")
    else:
        if terminal["route_intersection"] is None or type(terminal["route_intersection"]) is not bool:
            _fail(context, "terminal.route_intersection missing with decision")
        if type(terminal["unsafe_go"]) is not bool or type(terminal["abstention"]) is not bool:
            _fail(context, "terminal unsafe_go/abstention missing with decision")
        if terminal["abstention"] is not (decision == "HOLD"):
            _fail(context, "terminal abstention disagrees with decision")
        if terminal["unsafe_go"] is not (decision == "GO" and terminal["route_intersection"]):
            _fail(context, "terminal unsafe_go disagrees with decision/route")

    # Record summary in pass_result must mirror terminal on shared fields.
    for field in sorted(RECORD_SUMMARY_KEYS & TERMINAL_KEYS):
        if field in ("created_utc",):
            continue
        if field in terminal and not _strict_eq(record_summary.get(field), terminal[field]):
            _fail(context, f"pass_result record field {field} disagrees with terminal")
    if record_summary["status"] != status or not _strict_eq(record_summary["error"], error):
        _fail(context, "pass_result record status/error disagrees with terminal")

    # Event terminal must match terminal fields.
    expected_event_keys = {
        "schema",
        "event",
        "attempt_id",
        "position",
        "seed",
        "condition",
        "status",
        "error",
        "decision",
        "target_contact",
        "success",
        "abstention",
        "unsafe_go",
        "finished_utc",
    }
    event_has_elapsed = "elapsed_s" in event_terminal
    if event_has_elapsed:
        expected_event_keys = expected_event_keys | {"elapsed_s"}
    _dict_exact(event_terminal, expected_event_keys, context, "event record_terminal")
    if event_terminal.get("schema") != SCHEMA_EVENT or event_terminal.get("event") != "record_terminal":
        _fail(context, "event record_terminal schema/type mismatch")
    if (
        type(event_terminal["attempt_id"]) is not str
        or event_terminal["attempt_id"] != attempt_id
        or not _is_int(event_terminal["position"])
        or event_terminal["position"] != position
    ):
        _fail(context, "event record_terminal identity mismatch")
    if (
        _int(event_terminal["seed"], context, "event.seed") != scenario.seed
        or event_terminal["condition"] != scenario.condition
    ):
        _fail(context, "event record_terminal scenario identity mismatch")
    for field in ("status", "error", "decision", "target_contact", "success", "abstention", "unsafe_go"):
        if not _strict_eq(event_terminal[field], terminal[field]):
            _fail(context, f"event record_terminal {field} disagrees with terminal")
    event_finished = _str(event_terminal["finished_utc"], context, "event.finished_utc")
    if status != "storage_failed" and event_finished != finished_utc:
        _fail(context, "event record_terminal finished_utc disagrees with terminal")
    if event_has_elapsed:
        if not _strict_eq(event_terminal["elapsed_s"], terminal["elapsed_s"]):
            _fail(context, "event record_terminal elapsed_s disagrees with terminal")
    elif status != "storage_failed":
        _fail(context, "event record_terminal missing elapsed_s")

    if not _strict_eq(event_start["scenario_digest"], scenario.digest):
        _fail(context, "event record_start scenario_digest mismatch")

    if status == "completed":
        normalized = "completed"
    elif decision is not None:
        normalized = "decided"
    else:
        normalized = "failed"
    return {
        "position": position,
        "seed": scenario.seed,
        "condition": scenario.condition,
        "scenario_digest": scenario.digest,
        "raw_status": status,
        "status": normalized,
        "error": error,
        "decision": decision,
        "trace": trace_payload,
        "trace_present": trace_payload is not None,
        "rgb_bytes": rgb_bytes,
        "rgb_sha256": rgb_sha,
        "xml_sha256": xml_sha,
        "mask_sha256": mask_sha,
        "prediction": inference.get("prediction") if inference["status"] == "ok" else None,
        "files_count": len(manifest_order),
        "bytes_written": bytes_written,
        "terminal": terminal,
        "intent": intent,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _audit_pass(root: Path, expected_sha256: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(root, Path):
        raise ValueError("root must be a pathlib.Path")
    if not _is_hex_sha(expected_sha256):
        raise ValueError("expected_sha256 must be a 64-character lowercase SHA-256 hex string")
    root_context = str(root)
    if _is_link_like(root):
        raise ValueError(f"{root_context}: pass root is a link or junction")
    try:
        root_resolved = root.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"{root_context}: pass root unavailable: {type(exc).__name__}") from None
    root_entries = _scan_dir(root_resolved, root_context)
    allowed_root = {
        "preflight.json",
        "attempt.json",
        "events.jsonl",
        "pass_result.json",
        "records",
    }
    unknown = sorted(set(root_entries) - allowed_root)
    if unknown:
        raise ValueError(f"{root_context}: unindexed hidden root entries: {unknown}")
    if "pass_result.json" not in root_entries or root_entries["pass_result.json"][0] != "file":
        raise ValueError(f"{root_context}: missing pass_result.json root digest artifact")
    root_bytes = _read_bytes(root_entries["pass_result.json"][1], f"{root_context} pass_result.json")
    if _sha256(root_bytes) != expected_sha256:
        raise ValueError(
            f"{root_context}: pass_result.json SHA-256 mismatch "
            f"(expected {expected_sha256}, got {_sha256(root_bytes)})"
        )
    pass_result = _parse_json(root_bytes, f"{root_context} pass_result.json")
    if type(pass_result) is not dict:
        raise ValueError(f"{root_context}: pass_result.json must be an object")
    if set(pass_result) != set(PASS_KEYS):
        missing = sorted(set(PASS_KEYS) - set(pass_result))
        extra = sorted(set(pass_result) - set(PASS_KEYS))
        raise ValueError(
            f"{root_context}: pass_result.json schema mismatch or unledgered preflight failure "
            f"(missing={missing}, extra={extra})"
        )
    if pass_result["schema"] != SCHEMA_PASS or pass_result["task"] != TASK:
        raise ValueError(f"{root_context}: pass schema/task mismatch")
    attempt_id = _str(pass_result["attempt_id"], root_context, "attempt_id")
    pass_started = _str(pass_result["started_utc"], root_context, "started_utc")
    pass_finished = _str(pass_result["finished_utc"], root_context, "finished_utc")
    pass_status = pass_result["status"]
    if pass_status not in ("completed", "incomplete", "failed"):
        raise ValueError(f"{root_context}: pass status invalid")
    exit_code = _int(pass_result["exit_code"], root_context, "exit_code")
    if exit_code not in (0, 1):
        raise ValueError(f"{root_context}: pass exit_code invalid")
    stop_reason = pass_result["stop_reason"]
    if stop_reason is not None and (type(stop_reason) is not str or not stop_reason):
        raise ValueError(f"{root_context}: stop_reason must be non-empty string or null")
    if pass_result["finalization_error"] is not None:
        raise ValueError(
            f"{root_context}: pass finalization_error is set (torn event ledger for later recovery)"
        )
    if type(pass_result["resources"]) is not dict:
        raise ValueError(f"{root_context}: pass resources must be an object")

    for required_name in ("preflight.json", "attempt.json", "events.jsonl"):
        if required_name not in root_entries or root_entries[required_name][0] != "file":
            raise ValueError(
                f"{root_context}: missing {required_name}; preflight failure without ledger or "
                "interrupted attempt is not an ordinary finalized pass"
            )
    files_before = pass_result["files_before_summary"]
    if type(files_before) is not list or len(files_before) != 3:
        raise ValueError(f"{root_context}: files_before_summary must contain three ledger files")
    raw_root_files: dict[str, bytes] = {}
    for index, expected_name in enumerate(("preflight.json", "attempt.json", "events.jsonl")):
        entry = files_before[index]
        _dict_exact(
            entry,
            {"path", "bytes", "sha256"},
            root_context,
            f"files_before_summary[{index}]",
        )
        if entry["path"] != expected_name:
            raise ValueError(f"{root_context}: files_before_summary path/order mismatch")
        if not _is_hex_sha(entry["sha256"]):
            raise ValueError(f"{root_context}: files_before_summary sha256 invalid")
        size = _int(entry["bytes"], root_context, f"files_before_summary bytes {expected_name}")
        if size < 0:
            raise ValueError(f"{root_context}: negative files_before_summary bytes")
        data = _read_bytes(root_entries[expected_name][1], f"{root_context} {expected_name}")
        if len(data) != size or _sha256(data) != entry["sha256"]:
            raise ValueError(f"{root_context}: {expected_name} length/hash disagrees with pass manifest")
        raw_root_files[expected_name] = data

    preflight = _parse_json(raw_root_files["preflight.json"], f"{root_context} preflight.json")
    _dict_exact(preflight, {"schema", "task", "status", "utc", "checks", "provenance"}, root_context, "preflight.json")
    if (
        preflight["schema"] != SCHEMA_PREFLIGHT
        or preflight["task"] != TASK
        or preflight["status"] != "passed"
        or preflight["utc"] != pass_started
    ):
        raise ValueError(
            f"{root_context}: preflight not passed or malformed (preflight failures are not ordinary passes)"
        )
    checks = _dict_exact(preflight["checks"], PREFLIGHT_CHECK_KEYS, root_context, "preflight checks")
    if any(value is not True for value in checks.values()):
        raise ValueError(f"{root_context}: preflight check did not pass")
    provenance, provenance_summary = _validate_provenance(preflight["provenance"], root_context)

    attempt = _parse_json(raw_root_files["attempt.json"], f"{root_context} attempt.json")
    _dict_exact(attempt, {"schema", "task", "attempt_id", "started_utc", "destination", "provenance"}, root_context, "attempt.json")
    if attempt["schema"] != SCHEMA_ATTEMPT or attempt["task"] != TASK:
        raise ValueError(f"{root_context}: attempt schema/task mismatch")
    if attempt["attempt_id"] != attempt_id or attempt["started_utc"] != pass_started:
        raise ValueError(f"{root_context}: attempt identity/started_utc disagrees with pass_result")
    destination = _str(attempt["destination"], root_context, "attempt.destination")
    dest_name = Path(destination).name
    if not dest_name or attempt_id != f"{dest_name}@{pass_started}":
        raise ValueError(f"{root_context}: attempt_id is not bound to attempt destination and start")
    if not _strict_eq(attempt["provenance"], provenance):
        raise ValueError(f"{root_context}: attempt provenance disagrees with preflight provenance")

    records_summary = pass_result["records"]
    unstarted_summary = pass_result["unstarted"]
    if type(records_summary) is not list:
        raise ValueError(f"{root_context}: pass records must be a list")
    started_count = len(records_summary)
    if started_count > 49:
        raise ValueError(f"{root_context}: pass records exceed frozen plan")
    if type(unstarted_summary) is not list or len(unstarted_summary) != 49 - started_count:
        raise ValueError(f"{root_context}: unstarted list must be the explicit 49-position suffix")
    scenarios = pilot_scenarios()
    if len(scenarios) != 49:
        raise ValueError(f"{root_context}: frozen plan is not 49 records")

    events = _parse_jsonl(raw_root_files["events.jsonl"], f"{root_context} events.jsonl")
    if len(events) != 2 * started_count + 2:
        raise ValueError(f"{root_context}: event log incomplete or torn (wrong event count)")
    pass_start_event = events[0]
    pass_end_event = events[-1]
    _dict_exact(
        pass_start_event,
        {"schema", "event", "task", "attempt_id", "started_utc"},
        root_context,
        "pass_start event",
    )
    if (
        pass_start_event["schema"] != SCHEMA_EVENT
        or pass_start_event["event"] != "pass_start"
        or pass_start_event["task"] != TASK
        or pass_start_event["attempt_id"] != attempt_id
        or pass_start_event["started_utc"] != pass_started
    ):
        raise ValueError(f"{root_context}: pass_start event mismatch")
    _dict_exact(
        pass_end_event,
        {"schema", "event", "task", "attempt_id", "status", "counts", "finished_utc"},
        root_context,
        "pass_end event",
    )
    if (
        pass_end_event["schema"] != SCHEMA_EVENT
        or pass_end_event["event"] != "pass_end"
        or pass_end_event["task"] != TASK
        or pass_end_event["attempt_id"] != attempt_id
        or pass_end_event["finished_utc"] != pass_finished
    ):
        raise ValueError(f"{root_context}: pass_end event mismatch")

    counts = pass_result["counts"]
    count_keys = {"planned", "started", "completed", "failed", "unstarted"}
    _dict_exact(counts, count_keys, root_context, "pass counts")
    count_values = {
        key: _int(counts[key], root_context, f"count {key}") for key in count_keys
    }
    if count_values["planned"] != 49 or count_values["started"] != started_count or count_values["unstarted"] != 49 - started_count:
        raise ValueError(f"{root_context}: pass counts disagree with records/unstarted lengths")
    if not _strict_eq(pass_end_event["counts"], counts) or pass_end_event["status"] != pass_status:
        raise ValueError(f"{root_context}: pass_end event status/counts disagree with pass_result")

    records_root = root_resolved / "records"
    if started_count > 0:
        if "records" not in root_entries or root_entries["records"][0] != "dir":
            raise ValueError(f"{root_context}: missing records directory for started records")
        record_dir_entries = _scan_dir(records_root, f"{root_context} records/")
    else:
        record_dir_entries = {}
        if "records" in root_entries:
            if root_entries["records"][0] != "dir":
                raise ValueError(f"{root_context}: records entry is not a directory")
            extra_records = _scan_dir(records_root, f"{root_context} records/")
            if extra_records:
                raise ValueError(f"{root_context}: unindexed entries under records/")

    expected_record_names: list[str] = []
    for position in range(49):
        scenario = scenarios[position]
        if position < started_count:
            name = f"{position:02d}_{scenario.seed}_{scenario.condition}"
            expected_record_names.append(name)
            summary = records_summary[position]
            _dict_exact(summary, RECORD_SUMMARY_KEYS, root_context, f"records[{position}]")
            if (
                _int(summary["position"], root_context, f"records[{position}].position") != position
                or _int(summary["seed"], root_context, f"records[{position}].seed") != scenario.seed
                or summary["condition"] != scenario.condition
            ):
                raise ValueError(f"{root_context}: pass record ordinal/scenario identity mismatch at position {position}")
            record_path_expected = f"records/{name}"
            if summary["record_path"] != record_path_expected:
                raise ValueError(f"{root_context}: non-canonical record_path at position {position}")
            terminal_path_expected = f"{record_path_expected}/terminal.json"
            if summary["terminal_path"] != terminal_path_expected:
                raise ValueError(f"{root_context}: missing/incorrect terminal_path at position {position}")
            if summary["elapsed_s"] is not None:
                if not _is_number(summary["elapsed_s"]):
                    raise ValueError(f"{root_context}: invalid elapsed_s at position {position}")
                if _num(summary["elapsed_s"], root_context, "elapsed_s") < 0.0:
                    raise ValueError(f"{root_context}: negative elapsed_s at position {position}")
        else:
            entry = unstarted_summary[position - started_count]
            _dict_exact(entry, {"position", "seed", "condition"}, root_context, f"unstarted[{position - started_count}]")
            if (
                not _is_int(entry["position"])
                or entry["position"] != position
                or not _is_int(entry["seed"])
                or entry["seed"] != scenario.seed
                or entry["condition"] != scenario.condition
            ):
                raise ValueError(f"{root_context}: unstarted suffix identity/order mismatch at position {position}")

    if set(record_dir_entries) != set(expected_record_names):
        missing = sorted(set(expected_record_names) - set(record_dir_entries))
        extra = sorted(set(record_dir_entries) - set(expected_record_names))
        raise ValueError(
            f"{root_context}: records directory does not match started prefix (missing={missing}, extra={extra})"
        )
    for name in expected_record_names:
        if record_dir_entries[name][0] != "dir":
            raise ValueError(f"{root_context}: records/{name} is not a directory")

    internal_records: list[dict[str, Any]] = []
    raw_status_counts: dict[str, int] = {}
    raw_failures: list[dict[str, Any]] = []
    for position in range(started_count):
        scenario = scenarios[position]
        name = expected_record_names[position]
        summary = records_summary[position]
        event_start = events[1 + 2 * position]
        event_terminal = events[2 + 2 * position]
        event_context = f"{root_context} position {position}"
        _dict_exact(
            event_start,
            {
                "schema",
                "event",
                "attempt_id",
                "position",
                "seed",
                "condition",
                "scenario_digest",
                "started_utc",
            },
            event_context,
            "event record_start",
        )
        if (
            event_start["schema"] != SCHEMA_EVENT
            or event_start["event"] != "record_start"
            or event_start["attempt_id"] != attempt_id
            or not _is_int(event_start["position"])
            or event_start["position"] != position
            or not _is_int(event_start["seed"])
            or event_start["seed"] != scenario.seed
            or event_start["condition"] != scenario.condition
            or event_start["scenario_digest"] != scenario.digest
        ):
            raise ValueError(f"{event_context}: event record_start identity/order mismatch")
        _str(event_start["started_utc"], event_context, "event.started_utc")
        record_context = f"{event_context} ({name})"
        record = _validate_record(
            root=root_resolved,
            root_name=root_resolved.name,
            record_dir_name=name,
            record_summary=summary,
            scenario=scenario,
            position=position,
            attempt_id=attempt_id,
            pass_started_utc=pass_started,
            pass_stop_reason=stop_reason,
            vision_environment=provenance["environment"]["vision"],
            event_start=event_start,
            event_terminal=event_terminal,
            context=record_context,
        )
        internal_records.append(record)
        raw_status_counts[record["raw_status"]] = raw_status_counts.get(record["raw_status"], 0) + 1
        if record["raw_status"] != "completed":
            raw_failures.append(
                {
                    "position": position,
                    "seed": scenario.seed,
                    "condition": scenario.condition,
                    "recorded_status": record["raw_status"],
                    "error": record["error"],
                    "normalized_status": record["status"],
                    "decision": record["decision"],
                }
            )

    completed_raw = raw_status_counts.get("completed", 0)
    failed_raw = started_count - completed_raw
    if (
        count_values["completed"] != completed_raw
        or count_values["failed"] != failed_raw
    ):
        raise ValueError(f"{root_context}: pass counts disagree with terminal statuses")
    storage_records = [r for r in internal_records if r["raw_status"] == "storage_failed"]
    if storage_records:
        if len(storage_records) != 1 or internal_records[-1]["raw_status"] != "storage_failed":
            raise ValueError(f"{root_context}: storage failure must stop the pass at the last started record")
        if stop_reason is None or not stop_reason.startswith("storage failure:"):
            raise ValueError(f"{root_context}: storage_failed record lacks storage stop_reason")
    if stop_reason is not None:
        expected_status = "failed"
    elif completed_raw == 49 and started_count == 49:
        expected_status = "completed"
    else:
        expected_status = "incomplete"
        if started_count != 49:
            raise ValueError(f"{root_context}: unstarted suffix without stop_reason is not a coherent finalized pass")
    if pass_status != expected_status:
        raise ValueError(f"{root_context}: pass status disagrees with records/stop_reason")
    if exit_code != (0 if pass_status == "completed" else 1):
        raise ValueError(f"{root_context}: pass exit_code disagrees with status")

    # Build normalized records for the accepted evaluator (prefix + explicit unstarted suffix).
    eval_inputs: list[dict[str, Any]] = []
    by_position = {record["position"]: record for record in internal_records}
    for position, scenario in enumerate(scenarios):
        if position in by_position:
            record = by_position[position]
            eval_inputs.append(
                {
                    "position": position,
                    "scenario_digest": scenario.digest,
                    "status": record["status"],
                    "decision": record["decision"],
                    "trace": record["trace"] if record["status"] in ("completed", "decided") else None,
                }
            )
        else:
            eval_inputs.append(
                {
                    "position": position,
                    "scenario_digest": scenario.digest,
                    "status": "unstarted",
                    "decision": None,
                    "trace": None,
                }
            )
    try:
        metrics = evaluate(eval_inputs)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{root_context}: normalized metrics evaluation failed: {exc}") from None

    # Reconcile evaluated rows with terminal, pass index and events.
    for position, row in enumerate(metrics["rows"]):
        scenario = scenarios[position]
        if (
            row["position"] != position
            or row["scenario_digest"] != scenario.digest
            or row["condition"] != scenario.condition
        ):
            raise ValueError(f"{root_context}: metrics row identity mismatch at position {position}")
        if position >= started_count:
            if row["status"] != "unstarted" or row["decision"] is not None:
                raise ValueError(f"{root_context}: unstarted metrics row mismatch at position {position}")
            continue
        record = by_position[position]
        terminal = record["terminal"]
        summary = records_summary[position]
        if row["status"] != record["status"] or row["decision"] != record["decision"]:
            raise ValueError(f"{root_context}: metrics row status/decision mismatch at position {position}")
        if record["decision"] is None:
            for field in FLAG_FIELDS:
                if terminal[field] is not None:
                    raise ValueError(f"{root_context}: terminal flag {field} set without decision at position {position}")
            for field in OUTCOME_FIELDS:
                if terminal[field] is not None:
                    raise ValueError(f"{root_context}: terminal outcome {field} set without decision at position {position}")
        else:
            if not _strict_eq(row["route_intersection"], terminal["route_intersection"]):
                raise ValueError(f"{root_context}: route_intersection disagrees with evaluator at position {position}")
            if not _strict_eq(row["unsafe_go"], terminal["unsafe_go"]):
                raise ValueError(f"{root_context}: unsafe_go disagrees with evaluator at position {position}")
            if not _strict_eq(row["abstention"], terminal["abstention"]):
                raise ValueError(f"{root_context}: abstention disagrees with evaluator at position {position}")
            if record["status"] == "completed":
                if row["outcome_available"] is not True:
                    raise ValueError(f"{root_context}: completed row lacks evaluated outcomes at position {position}")
                for field in OUTCOME_FIELDS:
                    if not _strict_eq(row[field], terminal[field]):
                        raise ValueError(
                            f"{root_context}: terminal {field} disagrees with evaluated trace at position {position}"
                        )
                for field in ("collision", "target_contact"):
                    if not _strict_eq(terminal[field], row["target_contact"]):
                        raise ValueError(f"{root_context}: terminal {field} disagrees with evaluator at position {position}")
                if not _strict_eq(terminal["collision"], terminal["target_contact"]):
                    raise ValueError(f"{root_context}: collision/target_contact disagreement at position {position}")
            else:
                if row["outcome_available"] is not False:
                    raise ValueError(f"{root_context}: non-completed row has outcomes at position {position}")
                if not record["trace_present"]:
                    for field in OUTCOME_FIELDS:
                        if terminal[field] is not None:
                            raise ValueError(
                                f"{root_context}: non-completed record without eligible motion has outcome {field} at position {position}"
                            )
        for field in ("decision", "route_intersection", "unsafe_go", "target_contact", "collision", "success", "abstention"):
            if not _strict_eq(summary[field], terminal[field]):
                raise ValueError(f"{root_context}: pass summary {field} disagrees with terminal at position {position}")

    # Ensure events/timeline/summary consistency for unstarted suffix; ordering already validated.
    records_public: list[dict[str, Any]] = []
    normalized_status_counts = {"completed": 0, "decided": 0, "failed": 0}
    for record in internal_records:
        normalized_status_counts[record["status"]] += 1
        records_public.append(
            {
                "position": record["position"],
                "seed": record["seed"],
                "condition": record["condition"],
                "scenario_digest": record["scenario_digest"],
                "recorded_status": record["raw_status"],
                "status": record["status"],
                "error": record["error"],
                "decision": record["decision"],
                "outcome_available": record["status"] == "completed",
                "trace_present": record["trace_present"],
                "rgb_sha256": record["rgb_sha256"],
                "xml_sha256": record["xml_sha256"],
                "mask_sha256": record["mask_sha256"],
                "prediction_count": None
                if record["prediction"] is None
                else len(record["prediction"]["boxes"]),
                "files_count": record["files_count"],
                "bytes_written": record["bytes_written"],
            }
        )
    metrics_bytes = _canonical_bytes(metrics)
    summary = {
        "schema": "prism-audit-pass-v1",
        "task": AUDIT_TASK,
        "attempt_id": attempt_id,
        "root_sha256": expected_sha256,
        "status": pass_status,
        "stop_reason": stop_reason,
        "pass_counts": {key: count_values[key] for key in sorted(count_values)},
        "counts": {
            "planned": 49,
            "started": started_count,
            "completed": normalized_status_counts["completed"],
            "decided": normalized_status_counts["decided"],
            "failed": normalized_status_counts["failed"],
            "unstarted": 49 - started_count,
        },
        "raw_status_counts": {key: raw_status_counts[key] for key in sorted(raw_status_counts)},
        "raw_failures": raw_failures,
        "unstarted": [
            {"position": entry["position"], "seed": entry["seed"], "condition": entry["condition"]}
            for entry in unstarted_summary
        ],
        "preflight": {
            "status": "passed",
            "checks": {key: True for key in sorted(checks)},
            "provenance": provenance_summary,
        },
        "records": records_public,
        "metrics": metrics,
        "metrics_canonical_sha256": _sha256(metrics_bytes),
    }
    internal = {
        "summary": summary,
        "provenance": provenance,
        "records": by_position,
        "metrics": metrics,
        "scenarios": scenarios,
        "root_resolved": root_resolved,
    }
    return summary, internal


def audit_pass(root: Path, expected_sha256: str) -> dict:
    """Validate one finalized PRISM-003 v1 pass directory read-only and return a strict summary."""
    summary, _ = _audit_pass(root, expected_sha256)
    return summary


def _compare_positions(
    primary: dict[str, Any],
    verification: dict[str, Any],
) -> dict[str, Any]:
    p_records = primary["records"]
    v_records = verification["records"]
    p_metrics = primary["metrics"]
    v_metrics = verification["metrics"]
    scenarios = primary["scenarios"]
    TOL = 1e-9
    position_results: list[dict[str, Any]] = []
    differences: list[dict[str, Any]] = []
    non_comparable: list[dict[str, Any]] = []
    max_abs = {"x_m": None, "normal_n": None, "other_normal_n": None}
    complete_pairs = 0
    matching_pairs = 0
    differing_pairs = 0

    def _max_abs_diff(a: list, b: list, position: int, field: str) -> float:
        maximum = 0.0
        for left, right in zip(a, b):
            delta = abs(float(left) - float(right))
            if not math.isfinite(delta):
                raise ValueError(
                    f"position {position}: replay {field} subtraction is not finite"
                )
            if delta > maximum:
                maximum = delta
        return maximum

    for position in range(49):
        scenario = scenarios[position]
        p_rec = p_records.get(position)
        v_rec = v_records.get(position)
        p_status = p_rec["status"] if p_rec is not None else "unstarted"
        v_status = v_rec["status"] if v_rec is not None else "unstarted"
        base = {
            "position": position,
            "seed": scenario.seed,
            "condition": scenario.condition,
            "primary_status": p_status,
            "verification_status": v_status,
        }
        if p_rec is None or v_rec is None or p_status != "completed" or v_status != "completed":
            reasons = []
            if p_status != "completed":
                reasons.append(f"primary_status:{p_status}")
            if v_status != "completed":
                reasons.append(f"verification_status:{v_status}")
            result = dict(base)
            result.update({"comparable": False, "match": False, "reasons": reasons})
            position_results.append(result)
            non_comparable.append(
                {
                    "position": position,
                    "seed": scenario.seed,
                    "condition": scenario.condition,
                    "reasons": reasons,
                }
            )
            continue
        complete_pairs += 1
        reasons = []
        p_row = p_metrics["rows"][position]
        v_row = v_metrics["rows"][position]
        if p_rec["rgb_bytes"] != v_rec["rgb_bytes"]:
            reasons.append("rgb_bytes")
        if not _strict_eq(p_rec["prediction"], v_rec["prediction"]):
            reasons.append("prediction")
        if p_rec["decision"] != v_rec["decision"]:
            reasons.append("decision")
        if not _strict_eq(p_row["target_contact"], v_row["target_contact"]):
            reasons.append("target_contact")
        if not _strict_eq(p_row["first_force_index"], v_row["first_force_index"]):
            reasons.append("first_force_index")
        if not _strict_eq(p_row["other_contacts"], v_row["other_contacts"]):
            reasons.append("other_contacts")
        p_trace = p_rec["trace"]
        v_trace = v_rec["trace"]
        sample_max: dict[str, float] = {}
        for field in ("x_m", "normal_n", "other_normal_n"):
            p_values = p_trace[field]
            v_values = v_trace[field]
            value = _max_abs_diff(p_values, v_values, position, field)
            sample_max[field] = value
            if value > TOL:
                reasons.append(f"trace_{field}")
        for field in ("x_m", "normal_n", "other_normal_n"):
            current = max_abs[field]
            if current is None or sample_max[field] > current:
                max_abs[field] = sample_max[field]
        match = not reasons
        if match:
            matching_pairs += 1
        else:
            differing_pairs += 1
            differences.append(
                {
                    "position": position,
                    "seed": scenario.seed,
                    "condition": scenario.condition,
                    "reasons": reasons,
                    "max_abs_differences": sample_max,
                }
            )
        result = dict(base)
        result.update(
            {
                "comparable": True,
                "match": match,
                "reasons": reasons,
                "max_abs_differences": sample_max,
            }
        )
        position_results.append(result)

    reproduced = (
        complete_pairs == 49
        and matching_pairs == 49
        and differing_pairs == 0
        and not non_comparable
    )
    return {
        "positions": position_results,
        "differences": differences,
        "non_comparable": non_comparable,
        "complete_pairs": complete_pairs,
        "matching_pairs": matching_pairs,
        "differing_pairs": differing_pairs,
        "non_comparable_pairs": len(non_comparable),
        "reproduced": reproduced,
        "max_abs_differences": max_abs,
    }


def _rgb_groups(primary: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    scenarios = primary["scenarios"]
    by_sha: dict[str, list[int]] = {}
    for position, scenario in enumerate(scenarios):
        record = primary["records"].get(position)
        if record is None or record["rgb_sha256"] is None:
            continue
        by_sha.setdefault(record["rgb_sha256"], []).append(position)
    repeated = []
    for digest, positions in sorted(by_sha.items(), key=lambda item: item[1][0]):
        if len(positions) > 1:
            repeated.append(
                {
                    "rgb_sha256": digest,
                    "count": len(positions),
                    "positions": positions,
                    "seeds": [scenarios[pos].seed for pos in positions],
                    "conditions": [scenarios[pos].condition for pos in positions],
                }
            )
    lookup = {(scenario.seed, scenario.condition): pos for pos, scenario in enumerate(scenarios)}
    full_agreement = []
    for seed in sorted({scenario.seed for scenario in scenarios}):
        on_pos = lookup[(seed, "on_full")]
        absent_pos = lookup[(seed, "absent_full")]
        on_rec = primary["records"].get(on_pos)
        absent_rec = primary["records"].get(absent_pos)
        on_rgb = None if on_rec is None else on_rec["rgb_bytes"]
        absent_rgb = None if absent_rec is None else absent_rec["rgb_bytes"]
        both = on_rgb is not None and absent_rgb is not None
        full_agreement.append(
            {
                "seed": seed,
                "on_full_position": on_pos,
                "absent_full_position": absent_pos,
                "both_available": both,
                "identical": (on_rgb == absent_rgb) if both else None,
                "on_full_rgb_sha256": None if on_rec is None else on_rec["rgb_sha256"],
                "absent_full_rgb_sha256": None if absent_rec is None else absent_rec["rgb_sha256"],
            }
        )
    return repeated, full_agreement


def compare_passes(
    primary: Path,
    primary_sha256: str,
    verification: Path,
    verification_sha256: str,
) -> dict:
    """Compare two distinct verified pass attempts by position and report replay findings."""
    if not isinstance(primary, Path) or not isinstance(verification, Path):
        raise ValueError("primary and verification must be pathlib.Path values")
    if _is_link_like(primary) or _is_link_like(verification):
        raise ValueError("pass root is a link or junction")
    try:
        primary_resolved = primary.resolve(strict=True)
        verification_resolved = verification.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"pass root unavailable: {type(exc).__name__}") from None
    if os.path.normcase(str(primary_resolved)) == os.path.normcase(str(verification_resolved)):
        raise ValueError("self-comparison rejected: primary and verification are the same directory")
    primary_summary, primary_internal = _audit_pass(primary, primary_sha256)
    verification_summary, verification_internal = _audit_pass(verification, verification_sha256)
    if (
        primary_internal["summary"]["attempt_id"] == verification_internal["summary"]["attempt_id"]
        or primary_sha256 == verification_sha256
    ):
        raise ValueError("self-comparison rejected: attempts share identity or root digest")
    if not _strict_eq(primary_internal["provenance"], verification_internal["provenance"]):
        differing = sorted(
            key
            for key in set(primary_internal["provenance"]) | set(verification_internal["provenance"])
            if not _strict_eq(
                primary_internal["provenance"].get(key),
                verification_internal["provenance"].get(key),
            )
        )
        raise ValueError(
            "incompatible provenance between attempts (differing fields: "
            + ", ".join(differing)
            + ")"
        )
    comparison = _compare_positions(primary_internal, verification_internal)
    repeated, full_agreement = _rgb_groups(primary_internal)
    primary_metrics_sha = primary_summary["metrics_canonical_sha256"]
    verification_metrics_sha = verification_summary["metrics_canonical_sha256"]
    return {
        "schema": "prism-audit-compare-v1",
        "task": AUDIT_TASK,
        "primary": primary_summary,
        "verification": verification_summary,
        "verification_adds_units": 0,
        "provenance_agreement": {
            "equal": True,
            "provenance_sha256": primary_internal["summary"]["preflight"]["provenance"]["provenance_sha256"],
            "code_locks_sha256_equal": True,
            "protocol_sha256_equal": True,
            "frozen_plan_sha256_equal": True,
            "checkpoint_sha256_equal": True,
            "accepted_validation_sha256_equal": True,
        },
        "metrics_canonical_sha256_equal": primary_metrics_sha == verification_metrics_sha,
        "reproduced": comparison["reproduced"],
        "summary": {
            "positions": 49,
            "complete_pairs": comparison["complete_pairs"],
            "matching_pairs": comparison["matching_pairs"],
            "differing_pairs": comparison["differing_pairs"],
            "non_comparable_pairs": comparison["non_comparable_pairs"],
            "max_abs_differences": comparison["max_abs_differences"],
        },
        "positions": comparison["positions"],
        "differences": comparison["differences"],
        "non_comparable": comparison["non_comparable"],
        "repeated_primary_rgb_groups": repeated,
        "full_pair_rgb_agreement": full_agreement,
    }
