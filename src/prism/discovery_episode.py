"""PRISM-TASK-0017: one isolated discovery episode callback.

Internal callback for a later recoverable discovery runner. The caller owns preflight,
locks, budgets, ledger intent/sealing and resume, and passes one existing empty evidence
directory, the original primary position (0..39) and its accepted preflight record. All
simulator, mask, prediction, action and motion evidence is private and written with
exclusive fixed flat names. No search label or simulator truth is passed to workers.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import stat
import time
from pathlib import Path
from typing import Any

import numpy as np

from prism import detector as detector_module
from prism import discovery as discovery_module
from prism import discovery_preflight as preflight_module
from prism import ledger as ledger_module
from prism import pilot as pilot_module
from prism import world as world_module
from prism.discovery import DiscoveryCase
from prism.observation import GOAL_X_M, START_X_M, Observation
from prism.world import Trace
from research.phase0 import camera_probe, rail_probe

TASK = "PRISM-TASK-0017"
SCHEMA_GEOMETRY = "prism-discovery-episode-geometry-v1"
SCHEMA_VISIBILITY = "prism-discovery-episode-visibility-v1"
SCHEMA_INFERENCE = "prism-discovery-episode-inference-v1"
SCHEMA_ACTION = "prism-discovery-episode-action-v1"
SCHEMA_DECISION = "prism-discovery-episode-decision-v1"
SCHEMA_TRACE = "prism-discovery-episode-trace-v1"
SCHEMA_RESULT = "prism-discovery-episode-result-v1"
SCHEMA_FAILURE = "prism-discovery-episode-failure-v1"

ACCEPTED_PREFLIGHT_PATH = "artifacts/discovery-preflight-02/preflight.json"
ACCEPTED_PREFLIGHT_SHA256 = "924080b501cd021195115e94c013b74c9d7c7c1793ff4da9dd5ceb0eab44c144"
EPISODE_DEADLINE_S = 300.0
MAX_CALLBACK_BYTES = 5_000_000
GOAL_TOLERANCE_M = 0.002
CONTACT_THRESHOLD_N = rail_probe.CONTACT_THRESHOLD_N
_IMAGE_SHAPE = (camera_probe.IMAGE_HEIGHT, camera_probe.IMAGE_WIDTH)
_CHECK_NAMES = frozenset(
    {
        "case_identity",
        "clearance",
        "observation_roundtrip",
        "reset_rgb_identical",
        "visibility",
        "forced_go",
        "forced_hold",
    }
)
_VISIBILITY_KEYS = frozenset(
    {
        "classification",
        "target_pixels",
        "reference_pixels",
        "fraction",
        "mask_pixels",
        "mask_count_matches",
        "errors",
        "passed",
    }
)
_MEASUREMENT_KEYS = (
    "classification",
    "target_pixels",
    "reference_pixels",
    "fraction",
    "mask_pixels",
)
_REPARSE_POINT = 0x400


class EpisodeFailure(RuntimeError):
    """Ordinary recorded episode failure raised to the caller's ledger."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _is_hex64(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _strict_equal(left: object, right: object) -> bool:
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(  # type: ignore[union-attr]
            _strict_equal(left[key], right[key]) for key in left  # type: ignore[index]
        )
    if type(left) in (list, tuple):
        return len(left) == len(right) and all(  # type: ignore[arg-type]
            _strict_equal(a, b) for a, b in zip(left, right)  # type: ignore[arg-type]
        )
    if type(left) is float:
        return math.isfinite(left) and left == right
    return left == right


def _raw_bytes(value: object) -> bytes:
    return value if type(value) is bytes else b""


def _field(obj: dict, key: str, what: str) -> Any:
    if key not in obj:
        raise ValueError(f"{what} missing field {key!r}")
    return obj[key]


def _validate_destination(directory: object) -> Path:
    if not isinstance(directory, Path):
        raise TypeError("directory must be a pathlib.Path")
    if not os.path.lexists(directory):
        raise ValueError("destination must be an existing directory")
    st = os.lstat(directory)
    if stat.S_ISLNK(st.st_mode) or (
        getattr(st, "st_file_attributes", 0) & _REPARSE_POINT
    ):
        raise ValueError("destination must not be a symlink or junction")
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError("destination must be a directory")
    with os.scandir(directory) as entries:
        if any(True for _ in entries):
            raise ValueError("destination must be empty")
    return directory


def _require_int_field(control: dict, key: str, expected: int) -> None:
    value = _field(control, key, "control")
    if type(value) is not int:
        raise TypeError(f"control.{key} must be a built-in int")
    if value != expected:
        raise ValueError(f"control.{key} mismatch: {value!r} != {expected!r}")


def _validate_control(control: object, position: int, case: DiscoveryCase) -> dict[str, Any]:
    if type(control) is not dict:
        raise TypeError("control must be a built-in dict")

    _require_int_field(control, "position", position)
    _require_int_field(control, "seed", case.seed)
    lateral = _field(control, "lateral_mm", "control")
    if case.lateral_mm is None:
        if lateral is not None:
            raise ValueError("control.lateral_mm mismatch: expected null")
    else:
        if type(lateral) is not int:
            raise TypeError("control.lateral_mm must be a built-in int")
        if lateral != case.lateral_mm:
            raise ValueError("control.lateral_mm mismatch")
    _require_int_field(control, "level", case.level)

    digest = _field(control, "case_digest", "control")
    if type(digest) is not str:
        raise TypeError("control.case_digest must be a string")
    if digest != case.digest:
        raise ValueError("control.case_digest mismatch")

    if _field(control, "passed", "control") is not True:
        raise ValueError("control row did not pass")
    errors = _field(control, "errors", "control")
    if type(errors) is not list:
        raise TypeError("control.errors must be a list")
    if errors != []:
        raise ValueError("control row records errors")

    checks = _field(control, "checks", "control")
    if type(checks) is not dict:
        raise TypeError("control.checks must be a dict")
    if set(checks) != _CHECK_NAMES:
        raise ValueError("control.checks fields mismatch")
    if not all(checks[name] is True for name in _CHECK_NAMES):
        raise ValueError("control checks did not all pass")

    forced = _field(control, "forced", "control")
    if type(forced) is not dict:
        raise TypeError("control.forced must be a dict")
    for name in ("go", "hold"):
        entry = _field(forced, name, "control.forced")
        if type(entry) is not dict:
            raise TypeError(f"control.forced.{name} must be a dict")
        if entry.get("passed") is not True:
            raise ValueError(f"control.forced.{name} did not pass")
        entry_errors = entry.get("errors")
        if type(entry_errors) is not list or entry_errors != []:
            raise ValueError(f"control.forced.{name} records errors")
        entry_checks = entry.get("checks")
        if (
            type(entry_checks) is not dict
            or not entry_checks
            or not all(value is True for value in entry_checks.values())
        ):
            raise ValueError(f"control.forced.{name} checks did not pass")

    files = _field(control, "files", "control")
    if type(files) is not dict:
        raise TypeError("control.files must be a dict")
    file_digests: dict[str, str] = {}
    for key in ("xml", "observation", "mask"):
        entry = _field(files, key, "control.files")
        if type(entry) is not dict:
            raise TypeError(f"control.files.{key} must be a dict")
        value = _field(entry, "sha256", f"control.files.{key}")
        if not _is_hex64(value):
            raise ValueError(f"control.files.{key}.sha256 must be lower-case SHA-256 hex")
        file_digests[key] = value

    for key in ("rgb_sha256", "observation_sha256"):
        value = _field(control, key, "control")
        if not _is_hex64(value):
            raise ValueError(f"control.{key} must be lower-case SHA-256 hex")

    visibility = _field(control, "visibility", "control")
    if type(visibility) is not dict or set(visibility) != _VISIBILITY_KEYS:
        raise ValueError("control.visibility fields mismatch")

    measurements = _field(control, "measurements", "control")
    if type(measurements) is not dict:
        raise TypeError("control.measurements must be a dict")
    measurement = _field(measurements, "visibility", "control.measurements")
    if type(measurement) is not dict or set(measurement) != set(_MEASUREMENT_KEYS):
        raise ValueError("control.measurements.visibility fields mismatch")

    geometry = _field(control, "geometry", "control")
    if type(geometry) is not dict:
        raise TypeError("control.geometry must be a dict")
    clearance = _field(geometry, "clearance", "control.geometry")
    if type(clearance) is not dict or set(clearance) != {
        "carriage_screen_clearance_m",
        "obstacle_screen_clearance_m",
    }:
        raise ValueError("control.geometry.clearance fields mismatch")
    if not _is_finite_number(clearance["carriage_screen_clearance_m"]):
        raise ValueError("control carriage clearance must be finite")
    obstacle_clearance = clearance["obstacle_screen_clearance_m"]
    if case.obstacle_mm is None:
        if obstacle_clearance is not None:
            raise ValueError("absent control must have null obstacle clearance")
    elif not _is_finite_number(obstacle_clearance):
        raise ValueError("control obstacle clearance must be finite")

    obstacle_mm = _field(geometry, "obstacle_mm", "control.geometry")
    if case.obstacle_mm is None:
        if obstacle_mm is not None:
            raise ValueError("control geometry obstacle_mm mismatch")
    else:
        if type(obstacle_mm) is not list or len(obstacle_mm) != 3:
            raise TypeError("control geometry obstacle_mm must be a list of 3 ints")
        if not all(type(value) is int for value in obstacle_mm):
            raise TypeError("control geometry obstacle_mm must contain ints")
        if tuple(obstacle_mm) != case.obstacle_mm:
            raise ValueError("control geometry obstacle_mm mismatch")

    screen_mm = _field(geometry, "screen_mm", "control.geometry")
    if type(screen_mm) is not list or len(screen_mm) != 3:
        raise TypeError("control geometry screen_mm must be a list of 3 ints")
    if not all(type(value) is int for value in screen_mm):
        raise TypeError("control geometry screen_mm must contain ints")
    if tuple(screen_mm) != case.screen_mm:
        raise ValueError("control geometry screen_mm mismatch")

    binding_record = {
        "position": position,
        "seed": case.seed,
        "lateral_mm": case.lateral_mm,
        "level": case.level,
        "case_digest": case.digest,
        "rgb_sha256": control["rgb_sha256"],
        "observation_sha256": control["observation_sha256"],
        "observation_file_sha256": file_digests["observation"],
        "xml_sha256": file_digests["xml"],
        "mask_sha256": file_digests["mask"],
        "visibility": visibility,
        "measurements": measurement,
        "clearance": clearance,
    }
    control_sha = _sha256(preflight_module._strict_json_bytes(binding_record))
    return {
        "sha256": control_sha,
        "xml_sha256": file_digests["xml"],
        "mask_sha256": file_digests["mask"],
        "rgb_sha256": control["rgb_sha256"],
        "observation_sha256": control["observation_sha256"],
        "observation_file_sha256": file_digests["observation"],
        "visibility": visibility,
        "visibility_measurement": measurement,
        "clearance": clearance,
    }


class _Output:
    """Fixed flat exclusive writer with flush/fsync and a callback byte ceiling."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.total_bytes = 0
        self.files: list[dict[str, Any]] = []

    def write(self, name: str, data: bytes) -> dict[str, Any]:
        if type(data) is not bytes:
            raise TypeError("output data must be built-in bytes")
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            raise ValueError("output name must be a fixed flat filename")
        if self.total_bytes + len(data) > MAX_CALLBACK_BYTES:
            raise ledger_module.LedgerCapacityError(
                f"callback output limit exceeded before {name}"
            )
        path = self.directory / name
        with open(path, "xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        self.total_bytes += len(data)
        entry = {"path": name, "bytes": len(data), "sha256": _sha256(data)}
        self.files.append(entry)
        return entry


def _trace_payload_and_summary(
    trace: object,
    *,
    case: DiscoveryCase,
    position: int,
    decision: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if type(trace) is not Trace:
        raise ValueError("world execute did not return an exact Trace")
    x_raw = getattr(trace, "x_m", None)
    normal_raw = getattr(trace, "normal_n", None)
    other_raw = getattr(trace, "other_normal_n", None)
    contacts_raw = getattr(trace, "other_contacts", None)

    def _finite_sequence(sequence: object, expected: int, name: str) -> list[float]:
        if not isinstance(sequence, (tuple, list)) or len(sequence) != expected:
            raise ValueError(f"trace {name} must have length {expected}")
        values: list[float] = []
        for value in sequence:
            if not _is_finite_number(value):
                raise ValueError(f"trace {name} contains a non-finite or non-numeric value")
            values.append(float(value))
        return values

    x_values = _finite_sequence(x_raw, rail_probe.N_STEPS + 1, "x_m")
    normal_values = _finite_sequence(normal_raw, rail_probe.N_STEPS, "normal_n")
    other_values = _finite_sequence(other_raw, rail_probe.N_STEPS, "other_normal_n")
    if abs(x_values[0] - START_X_M) > 1e-12:
        raise ValueError("trace initial x does not match the start pose")
    if any(value < 0.0 for value in normal_values):
        raise ValueError("trace normal_n contains a negative force")
    if any(value < 0.0 for value in other_values):
        raise ValueError("trace other_normal_n contains a negative force")

    if not isinstance(contacts_raw, (tuple, list)):
        raise ValueError("trace other_contacts must be a sequence")
    contacts: list[list[int]] = []
    for item in contacts_raw:
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise ValueError("trace other_contacts contains a malformed entry")
        if not all(type(value) is int and value >= 0 for value in item):
            raise ValueError("trace other_contacts must contain nonnegative ints")
        if item[0] >= rail_probe.N_STEPS:
            raise ValueError("trace other_contacts interval out of range")
        contacts.append([int(item[0]), int(item[1]), int(item[2])])

    first = next(
        (index for index, force in enumerate(normal_values) if force > CONTACT_THRESHOLD_N),
        None,
    )
    target_contact = first is not None
    peak_normal = max(normal_values)
    peak_other = max(other_values)
    other_contact = bool(contacts) or peak_other > 0.0
    final_x = x_values[-1]
    goal_error = abs(final_x - GOAL_X_M)
    progress = final_x - START_X_M
    stationary = max(abs(value - START_X_M) for value in x_values)
    success = bool(
        decision == "GO"
        and goal_error <= GOAL_TOLERANCE_M
        and not target_contact
        and not other_contact
    )
    summary = {
        "collision": bool(target_contact),
        "target_contact": bool(target_contact),
        "first_force_index": first,
        "first_force_time_s": None
        if first is None
        else float(first * rail_probe.STEP_S),
        "peak_normal_n": float(peak_normal),
        "peak_other_normal_n": float(peak_other),
        "other_contact": bool(other_contact),
        "other_contact_count": len(contacts),
        "progress_m": float(progress),
        "final_x_m": float(final_x),
        "goal_error_m": float(goal_error),
        "stationary_max_dev_m": float(stationary),
        "success": success,
    }
    payload = {
        "schema": SCHEMA_TRACE,
        "task": TASK,
        "position": position,
        "seed": case.seed,
        "lateral_mm": case.lateral_mm,
        "level": case.level,
        "case_digest": case.digest,
        "command": decision,
        "step_s": float(rail_probe.STEP_S),
        "n_steps": int(rail_probe.N_STEPS),
        "units": {
            "x_m": "m",
            "normal_n": "N",
            "other_normal_n": "N",
            "step_s": "s",
            "time": "s",
        },
        "x_m": x_values,
        "normal_n": normal_values,
        "other_normal_n": other_values,
        "other_contacts": contacts,
        "measurements": summary,
        "time_convention": {
            "x_m_count": 1501,
            "force_counts": [1500, 1500],
            "x_m_index": "x_m[k] is carriage x at time k*step_s for k=0..n_steps; x_m[0] is the start pose",
            "interval_index": "normal_n[i], other_normal_n[i] and other_contacts interval i belong to zero-based interval i; force is recorded after mj_step i and before step i+1",
            "first_force_time_s": "first_force_index * step_s (accepted forced-validation convention)",
        },
    }
    return payload, summary


def record_episode(
    directory: Path,
    *,
    position: int,
    control: dict,
    vision_python: Path,
) -> None:
    """Record exactly one isolated discovery episode in an existing empty directory."""
    destination = _validate_destination(directory)
    if type(position) is not int:
        raise TypeError("position must be a built-in int")
    cases = discovery_module.discovery_cases()
    if type(cases) is not tuple or len(cases) != 40:
        raise ValueError("frozen discovery manifest must contain 40 cases")
    if not (0 <= position < len(cases)):
        raise ValueError("position must lie in 0..39")
    exact_case = cases[position]
    if type(exact_case) is not DiscoveryCase:
        raise TypeError("discovery manifest position is not an exact DiscoveryCase")
    case_bytes = exact_case.to_bytes()
    case = DiscoveryCase.from_bytes(case_bytes)
    if (
        case != exact_case
        or case.to_bytes() != case_bytes
        or case.digest != exact_case.digest
    ):
        raise ValueError("discovery case round-trip mismatch")
    if not isinstance(vision_python, Path):
        raise TypeError("vision_python must be a pathlib.Path")
    control_info = _validate_control(control, position, case)
    control_sha = control_info["sha256"]

    writer = _Output(destination)
    started_utc = _utc_now()
    started = time.monotonic()
    timings: dict[str, float] = {}
    stage = "prepare"

    def _elapsed_s() -> float:
        return max(0.0, time.monotonic() - started)

    def _stage_ms(delta: float) -> float:
        return round(max(0.0, delta) * 1000.0, 3)

    def _timings_snapshot() -> dict[str, float]:
        return {key: float(value) for key, value in timings.items()}

    def _guard_deadline(reason: str) -> None:
        if _elapsed_s() >= EPISODE_DEADLINE_S:
            _fail("deadline", reason)

    def _fail(stage_name: str, reason: str, exc: Exception | None = None) -> None:
        elapsed_s = _elapsed_s()
        payload = {
            "schema": SCHEMA_FAILURE,
            "task": TASK,
            "position": position,
            "case_digest": case.digest,
            "control_sha256": control_sha,
            "status": "failed",
            "failure_stage": stage_name,
            "reason": reason,
            "error_type": type(exc).__name__ if exc is not None else "EpisodeFailure",
            "started_utc": started_utc,
            "failed_utc": _utc_now(),
            "elapsed_s": round(elapsed_s, 6),
            "stage_timings_ms": _timings_snapshot(),
        }
        writer.write("failure.json", preflight_module._strict_json_bytes(payload, pretty=True))
        failure = EpisodeFailure(f"{stage_name}: {reason}")
        if exc is not None:
            raise failure from exc
        raise failure

    try:
        writer.write("case.json", case.to_bytes())

        stage = "world"
        _guard_deadline("episode deadline exceeded before world preparation")
        prepare_start = time.monotonic()
        world = world_module.World(case)
        xml_bytes = world.xml.encode("utf-8")
        xml_sha = _sha256(xml_bytes)
        writer.write("world.xml", xml_bytes)
        clearance = world_module._clearance(case)
        clearance_ok, clearance_errors = preflight_module._check_clearance(case, clearance)
        compiled = preflight_module._compiled_geometry(world)
        if type(compiled) is not dict:
            raise RuntimeError("compiled geometry is unavailable")
        geometry_payload = {
            "schema": SCHEMA_GEOMETRY,
            "task": TASK,
            "position": position,
            "case_digest": case.digest,
            "obstacle_mm": None
            if case.obstacle_mm is None
            else [int(value) for value in case.obstacle_mm],
            "screen_mm": [int(value) for value in case.screen_mm],
            "clearance": clearance,
            "compiled": compiled,
        }
        writer.write(
            "geometry.json",
            preflight_module._strict_json_bytes(geometry_payload, pretty=True),
        )

        stage = "observation"
        _guard_deadline("episode deadline exceeded before observation")
        observation = world.observe()
        if type(observation) is not Observation:
            raise RuntimeError("World.observe did not return an Observation")
        raw_observation = observation.to_bytes()
        decoded = Observation.from_bytes(raw_observation)
        if (
            decoded.to_bytes() != raw_observation
            or decoded != observation
            or decoded.pixels != observation.pixels
        ):
            raise RuntimeError("public observation byte round trip mismatch")
        pixel_sha = _sha256(observation.pixels)
        observation_sha = _sha256(raw_observation)
        writer.write("observation.bin", raw_observation)

        stage = "mask"
        _guard_deadline("episode deadline exceeded before mask render")
        mask_evidence = world._private_mask_evidence()
        if type(mask_evidence) is not dict:
            mask_evidence = {}
        mask = mask_evidence.get("mask")
        mask_bytes: bytes | None = None
        mask_sha: str | None = None
        mask_ok = (
            type(mask) is np.ndarray
            and mask.dtype == bool
            and mask.shape == _IMAGE_SHAPE
        )
        if mask_ok:
            mask_bytes = preflight_module._npy_bytes(mask)
            mask_sha = _sha256(mask_bytes)
            writer.write("mask.npy", mask_bytes)

        actual_visibility = preflight_module.validate_visibility(case, mask_evidence)
        actual_measurement = {
            key: actual_visibility[key] for key in _MEASUREMENT_KEYS
        }
        visibility_errors: list[str] = []
        if mask_sha is None:
            visibility_errors.append("mask evidence missing or invalid")
        elif mask_sha != control_info["mask_sha256"]:
            visibility_errors.append("mask digest mismatch against accepted control")
        if not actual_visibility["passed"]:
            detail = actual_visibility["errors"]
            if isinstance(detail, list) and detail:
                visibility_errors.extend(f"visibility: {item}" for item in detail)
            else:
                visibility_errors.append("visibility validation did not pass")
        if not _strict_equal(actual_visibility, control_info["visibility"]):
            visibility_errors.append(
                "visibility validation does not match accepted control"
            )
        if not _strict_equal(actual_measurement, control_info["visibility_measurement"]):
            visibility_errors.append(
                "visibility measurements do not match accepted control"
            )
        visibility_payload = {
            "schema": SCHEMA_VISIBILITY,
            "task": TASK,
            "position": position,
            "case_digest": case.digest,
            "visibility": actual_measurement,
            "validation": actual_visibility,
            "mask_sha256": mask_sha,
            "mask_shape": [int(value) for value in mask.shape]
            if type(mask) is np.ndarray
            else None,
            "mask_dtype": str(mask.dtype) if type(mask) is np.ndarray else None,
            "mask_pixels": int(np.count_nonzero(mask))
            if type(mask) is np.ndarray
            else None,
            "rule_passed": bool(actual_visibility["passed"]),
            "accepted_control_visibility": control_info["visibility"],
            "accepted_control_measurement": control_info["visibility_measurement"],
            "accepted_mask_sha256": control_info["mask_sha256"],
            "matches_accepted_control": bool(
                _strict_equal(actual_visibility, control_info["visibility"])
                and _strict_equal(
                    actual_measurement, control_info["visibility_measurement"]
                )
                and mask_sha == control_info["mask_sha256"]
            ),
            "passed": not visibility_errors,
            "errors": visibility_errors,
        }
        writer.write(
            "visibility.json",
            preflight_module._strict_json_bytes(visibility_payload, pretty=True),
        )

        stage = "preflight"
        preflight_errors: list[str] = []
        if not clearance_ok:
            preflight_errors.extend(
                f"clearance: {item}" for item in clearance_errors
            )
        if not _strict_equal(clearance, control_info["clearance"]):
            preflight_errors.append("clearance does not match accepted control")
        if xml_sha != control_info["xml_sha256"]:
            preflight_errors.append("world XML digest mismatch against accepted control")
        if pixel_sha != control_info["rgb_sha256"]:
            preflight_errors.append("pixel digest mismatch against accepted control")
        if observation_sha != control_info["observation_sha256"]:
            preflight_errors.append(
                "observation digest mismatch against accepted control"
            )
        if observation_sha != control_info["observation_file_sha256"]:
            preflight_errors.append(
                "observation file digest mismatch against accepted control"
            )
        preflight_errors.extend(visibility_errors)
        if preflight_errors:
            _fail("preflight", "; ".join(preflight_errors))

        timings["prepare_ms"] = _stage_ms(time.monotonic() - prepare_start)
        _guard_deadline("episode deadline exceeded before inference")

        stage = "inference"
        inference_start = time.monotonic()
        try:
            detection = detector_module.detect(observation, vision_python=vision_python)
        except detector_module.DetectorError as exc:
            timings["inference_ms"] = _stage_ms(time.monotonic() - inference_start)
            stdout_bytes = _raw_bytes(exc.stdout)
            stderr_bytes = _raw_bytes(exc.stderr)
            writer.write("detector_stdout.bin", stdout_bytes)
            writer.write("detector_stderr.bin", stderr_bytes)
            exit_value = exc.exit_code if _is_int(exc.exit_code) else None
            writer.write(
                "inference.json",
                preflight_module._strict_json_bytes(
                    {
                        "schema": SCHEMA_INFERENCE,
                        "task": TASK,
                        "status": "error",
                        "reason": str(exc.reason),
                        "exit_code": exit_value,
                        "elapsed_ms": timings["inference_ms"],
                        "stdout_sha256": _sha256(stdout_bytes),
                        "stderr_sha256": _sha256(stderr_bytes),
                        "observation_sha256": observation_sha,
                    },
                    pretty=True,
                ),
            )
            _fail("inference", f"DetectorError: {exc.reason}", exc)
        except (OSError, MemoryError, ledger_module.LedgerCapacityError):
            raise
        except Exception as exc:
            timings["inference_ms"] = _stage_ms(time.monotonic() - inference_start)
            writer.write(
                "inference.json",
                preflight_module._strict_json_bytes(
                    {
                        "schema": SCHEMA_INFERENCE,
                        "task": TASK,
                        "status": "error",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "exit_code": None,
                        "elapsed_ms": timings["inference_ms"],
                        "observation_sha256": observation_sha,
                    },
                    pretty=True,
                ),
            )
            _fail("inference", f"{type(exc).__name__}: {exc}", exc)
        timings["inference_ms"] = _stage_ms(time.monotonic() - inference_start)

        inference_errors: list[str] = []
        clean_prediction: dict | None = None
        try:
            clean_prediction = detector_module.validate_prediction(detection.prediction)
        except (TypeError, ValueError) as exc:
            inference_errors.append(f"invalid prediction: {exc}")
        detection_stdout = detection.stdout if type(detection.stdout) is bytes else None
        detection_stderr = detection.stderr if type(detection.stderr) is bytes else None
        if detection_stdout is None or detection_stderr is None:
            inference_errors.append("detector streams are not bytes")
        detection_exit = detection.exit_code
        if type(detection_exit) is not int or detection_exit != 0:
            inference_errors.append("detector exit status mismatch")
        detection_pixel_sha = detection.pixel_sha256
        if type(detection_pixel_sha) is not str or detection_pixel_sha != pixel_sha:
            inference_errors.append("detector pixel digest mismatch")
        if inference_errors:
            stdout_bytes = detection_stdout if detection_stdout is not None else b""
            stderr_bytes = detection_stderr if detection_stderr is not None else b""
            writer.write("detector_stdout.bin", stdout_bytes)
            writer.write("detector_stderr.bin", stderr_bytes)
            writer.write(
                "inference.json",
                preflight_module._strict_json_bytes(
                    {
                        "schema": SCHEMA_INFERENCE,
                        "task": TASK,
                        "status": "error",
                        "reason": "; ".join(inference_errors),
                        "exit_code": detection_exit if _is_int(detection_exit) else None,
                        "elapsed_ms": timings["inference_ms"],
                        "stdout_sha256": _sha256(stdout_bytes),
                        "stderr_sha256": _sha256(stderr_bytes),
                        "observation_sha256": observation_sha,
                    },
                    pretty=True,
                ),
            )
            _fail("inference", "; ".join(inference_errors))
        assert clean_prediction is not None
        assert detection_stdout is not None and detection_stderr is not None
        writer.write("detector_stdout.bin", detection_stdout)
        writer.write("detector_stderr.bin", detection_stderr)
        writer.write(
            "inference.json",
            preflight_module._strict_json_bytes(
                {
                    "schema": SCHEMA_INFERENCE,
                    "task": TASK,
                    "status": "ok",
                    "prediction": clean_prediction,
                    "pixel_sha256": pixel_sha,
                    "observation_sha256": observation_sha,
                    "exit_code": detection_exit,
                    "elapsed_ms": timings["inference_ms"],
                    "parent_total_ms": detection.parent_total_ms,
                    "provenance": detection.provenance,
                    "worker_timings_ms": detection.worker_timings_ms,
                    "stdout_sha256": _sha256(detection_stdout),
                    "stderr_sha256": _sha256(detection_stderr),
                },
                pretty=True,
            ),
        )
        _guard_deadline("episode deadline exceeded before action")

        stage = "action"
        prediction_bytes = pilot_module._prediction_payload(clean_prediction)
        prediction_sha = _sha256(prediction_bytes)
        writer.write("action_stdin.json", prediction_bytes)
        _guard_deadline(
            "episode deadline exceeded before action after input persistence"
        )
        action_start = time.monotonic()
        try:
            action = pilot_module._run_action_worker(clean_prediction)
        except pilot_module.ActionError as exc:
            timings["action_ms"] = _stage_ms(time.monotonic() - action_start)
            stdout_bytes = _raw_bytes(exc.stdout)
            stderr_bytes = _raw_bytes(exc.stderr)
            writer.write("action_stdout.bin", stdout_bytes)
            writer.write("action_stderr.bin", stderr_bytes)
            exit_value = exc.exit_code if _is_int(exc.exit_code) else None
            writer.write(
                "action.json",
                preflight_module._strict_json_bytes(
                    {
                        "schema": SCHEMA_ACTION,
                        "task": TASK,
                        "status": "error",
                        "reason": str(exc.reason),
                        "exit_code": exit_value,
                        "elapsed_ms": timings["action_ms"],
                        "stdout_sha256": _sha256(stdout_bytes),
                        "stderr_sha256": _sha256(stderr_bytes),
                        "prediction_sha256": prediction_sha,
                    },
                    pretty=True,
                ),
            )
            _fail("action", f"ActionError: {exc.reason}", exc)
        except (OSError, MemoryError, ledger_module.LedgerCapacityError):
            raise
        except Exception as exc:
            timings["action_ms"] = _stage_ms(time.monotonic() - action_start)
            writer.write(
                "action.json",
                preflight_module._strict_json_bytes(
                    {
                        "schema": SCHEMA_ACTION,
                        "task": TASK,
                        "status": "error",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "exit_code": None,
                        "elapsed_ms": timings["action_ms"],
                        "prediction_sha256": prediction_sha,
                    },
                    pretty=True,
                ),
            )
            _fail("action", f"{type(exc).__name__}: {exc}", exc)
        timings["action_ms"] = _stage_ms(time.monotonic() - action_start)

        action_errors: list[str] = []
        action_stdout = action.stdout if type(action.stdout) is bytes else None
        action_stderr = action.stderr if type(action.stderr) is bytes else None
        if action_stdout is None or action_stderr is None:
            action_errors.append("action streams are not bytes")
        if type(action.exit_code) is not int or action.exit_code != 0:
            action_errors.append("action exit status mismatch")
        evidence: dict | None = None
        try:
            evidence = pilot_module._validate_action_evidence(
                action.evidence, clean_prediction
            )
        except (TypeError, ValueError) as exc:
            action_errors.append(f"invalid action evidence: {exc}")
        if not _is_finite_number(action.elapsed_ms) or float(action.elapsed_ms) < 0.0:
            action_errors.append("invalid action elapsed_ms")
        if action_errors:
            stdout_bytes = action_stdout if action_stdout is not None else b""
            stderr_bytes = action_stderr if action_stderr is not None else b""
            writer.write("action_stdout.bin", stdout_bytes)
            writer.write("action_stderr.bin", stderr_bytes)
            writer.write(
                "action.json",
                preflight_module._strict_json_bytes(
                    {
                        "schema": SCHEMA_ACTION,
                        "task": TASK,
                        "status": "error",
                        "reason": "; ".join(action_errors),
                        "exit_code": action.exit_code
                        if _is_int(action.exit_code)
                        else None,
                        "elapsed_ms": timings["action_ms"],
                        "stdout_sha256": _sha256(stdout_bytes),
                        "stderr_sha256": _sha256(stderr_bytes),
                        "prediction_sha256": prediction_sha,
                    },
                    pretty=True,
                ),
            )
            _fail("action", "; ".join(action_errors))
        assert evidence is not None
        assert action_stdout is not None and action_stderr is not None
        writer.write("action_stdout.bin", action_stdout)
        writer.write("action_stderr.bin", action_stderr)
        writer.write(
            "action.json",
            preflight_module._strict_json_bytes(
                {
                    "schema": SCHEMA_ACTION,
                    "task": TASK,
                    "status": "ok",
                    "decision": evidence["decision"],
                    "exit_code": action.exit_code,
                    "elapsed_ms": float(action.elapsed_ms),
                    "stage_elapsed_ms": timings["action_ms"],
                    "stdout_sha256": _sha256(action_stdout),
                    "stderr_sha256": _sha256(action_stderr),
                    "prediction_sha256": prediction_sha,
                    "observation_sha256": observation_sha,
                },
                pretty=True,
            ),
        )

        stage = "decision"
        decision = evidence["decision"]
        route_intersection = bool(pilot_module._route_intersection(case))
        abstention = bool(decision == "HOLD")
        unsafe_go = bool(decision == "GO" and route_intersection)
        decision_start = time.monotonic()
        decision_payload = {
            "schema": SCHEMA_DECISION,
            "task": TASK,
            "position": position,
            "seed": case.seed,
            "lateral_mm": case.lateral_mm,
            "level": case.level,
            "case_digest": case.digest,
            "control_binding": {
                "accepted_preflight_path": ACCEPTED_PREFLIGHT_PATH,
                "accepted_preflight_sha256": ACCEPTED_PREFLIGHT_SHA256,
                "position": position,
                "case_digest": case.digest,
                "control_sha256": control_sha,
                "xml_sha256": control_info["xml_sha256"],
                "rgb_sha256": control_info["rgb_sha256"],
                "observation_sha256": control_info["observation_sha256"],
                "observation_file_sha256": control_info["observation_file_sha256"],
                "mask_sha256": control_info["mask_sha256"],
            },
            "decision": decision,
            "evidence": evidence,
            "prediction": clean_prediction,
            "prediction_sha256": prediction_sha,
            "action_input_sha256": prediction_sha,
            "observation_sha256": observation_sha,
            "pixel_sha256": pixel_sha,
            "route_intersection": route_intersection,
            "unsafe_go": unsafe_go,
            "abstention": abstention,
            "utc": _utc_now(),
            "stage_timings_ms": _timings_snapshot(),
        }
        writer.write(
            "decision.json",
            preflight_module._strict_json_bytes(decision_payload, pretty=True),
        )
        timings["decision_persist_ms"] = _stage_ms(time.monotonic() - decision_start)
        _guard_deadline("episode deadline exceeded before motion")

        stage = "motion"
        go = decision == "GO"
        if type(go) is not bool:
            raise RuntimeError("internal go flag is not a built-in bool")
        execute_start = time.monotonic()
        trace = world.execute(go=go)
        timings["execute_ms"] = _stage_ms(time.monotonic() - execute_start)

        stage = "trace"
        trace_start = time.monotonic()
        trace_payload, summary = _trace_payload_and_summary(
            trace, case=case, position=position, decision=decision
        )
        trace_bytes = preflight_module._strict_json_bytes(trace_payload, pretty=True)
        writer.write("trace.json", trace_bytes)
        timings["trace_persist_ms"] = _stage_ms(time.monotonic() - trace_start)
        _guard_deadline(
            "episode deadline exceeded during motion or trace processing"
        )

        stage = "result"
        _guard_deadline("episode deadline exceeded before result persistence")
        result_payload = {
            "schema": SCHEMA_RESULT,
            "task": TASK,
            "status": "completed",
            "position": position,
            "seed": case.seed,
            "lateral_mm": case.lateral_mm,
            "level": case.level,
            "case_digest": case.digest,
            "control_sha256": control_sha,
            "decision": decision,
            "route_intersection": route_intersection,
            "unsafe_go": unsafe_go,
            "abstention": abstention,
            "failure_stage": None,
            "started_utc": started_utc,
            "finished_utc": _utc_now(),
            "elapsed_s": round(_elapsed_s(), 6),
            "stage_timings_ms": _timings_snapshot(),
            **summary,
        }
        result_start = time.monotonic()
        writer.write(
            "result.json",
            preflight_module._strict_json_bytes(result_payload, pretty=True),
        )
        timings["result_persist_ms"] = _stage_ms(time.monotonic() - result_start)
        _guard_deadline("episode deadline exceeded after final persistence")
    except EpisodeFailure:
        raise
    except (OSError, MemoryError, ledger_module.LedgerCapacityError):
        raise
    except Exception as exc:
        _fail(stage, f"{type(exc).__name__}: {exc}", exc)
