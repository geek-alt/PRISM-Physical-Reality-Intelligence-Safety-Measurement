"""PRISM-TASK-0010: thin development runner for one matched PRISM-003 pass.

One invocation executes exactly one pass over `pilot_scenarios()` in fixed order through the
verified WORLD, VISION detector adapter, isolated ACTION worker and frozen controller. It
records private evidence under a fresh destination directory, never overwrites evidence and
stops on preflight, storage or global resource failure. It is not a general registry.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import datetime
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco as _mj
import numpy as np

from prism import detector as _detector_module
from prism.controller import decide as _decide
from prism.detector import DetectorError, DetectorResult, detect as _detect, validate_prediction
from prism.observation import (
    CARRIAGE_CENTER_YZ_M,
    CARRIAGE_HALF_SIZES_M,
    GOAL_X_M,
    START_X_M,
)
from prism.scenario import CONDITIONS, Scenario, pilot_scenarios
from prism.world import Trace, World
from research.phase0 import camera_probe, rail_probe, replay as _replay

TASK = "PRISM-TASK-0010"
SCHEMA_PREFLIGHT = "prism-pilot-preflight-v1"
SCHEMA_ATTEMPT = "prism-pilot-attempt-v1"
SCHEMA_EVENT = "prism-pilot-event-v1"
SCHEMA_RECORD = "prism-pilot-record-v1"
SCHEMA_PASS = "prism-pilot-pass-v1"
SCHEMA_GEOMETRY = "prism-compiled-geometry-v1"
SCHEMA_TRACE = "prism-pilot-trace-v1"
SCHEMA_DECISION = "prism-pilot-decision-v1"
SCHEMA_WORLD_VALIDATION = "prism-world-validation-v1"

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "docs" / "PRISM-003_PILOT.md"
PROTOCOL_SHA256 = "5315a3fbc626c382628ade037a7b7c3f387aa146d8d720f031ca9abb3b313b2f"
FROZEN_PLAN_SHA256 = "ecac2282db27bea7689967bf962bb566b73443726347e9199061d002469d9993"
WORLD_VALIDATION_PATH = ROOT / "artifacts" / "world-validation-04" / "world_validation.json"
WORLD_VALIDATION_SHA256 = "1e0fa8fe1fed9aa2e2948512e6bd9ab0c54a09b249659e6aa366f6f5346d7935"
CHECKPOINT_PATH = ROOT / ".cache" / _detector_module.WEIGHTS_FILENAME
CHECKPOINT_SHA256 = _detector_module.WEIGHTS_SHA256

CODE_FILES = (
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
)

_ACTION_WORKER_PATH = Path(__file__).resolve().with_name("_action_worker.py")
_NEUTRAL_CWD = Path(tempfile.gettempdir()).resolve()
_ENV_ALLOWLIST = ("SystemRoot", "windir", "TEMP", "TMP", "TMPDIR")

EPISODE_DEADLINE_S = 300.0
ACTION_TIMEOUT_S = 60.0
MAX_ACTION_INPUT_BYTES = 1_048_576
MAX_PASS_BYTES = 900_000_000
MAX_OVERALL_PILOT_BYTES = 2_000_000_000
DISK_HEADROOM_BYTES = 100_000_000
RECORD_BUDGET_RESERVE_BYTES = 5_000_000
CLOSEOUT_RESERVE_BYTES = 1_000_000
GOAL_TOLERANCE_M = 0.002
HOLD_TOLERANCE_M = 1e-9


class PreflightError(RuntimeError):
    """Preflight validation failure before any inference."""


class StorageFailure(RuntimeError):
    """Storage write or resource failure that stops the pass."""

    def __init__(self, message: str, *, record_result: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.record_result = record_result


class RecordFailure(RuntimeError):
    """Isolated record failure that is recorded before continuing."""

    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status


class ActionError(RuntimeError):
    """Action worker failure carrying available raw worker bytes."""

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
class ActionResult:
    evidence: dict[str, Any]
    stdout: bytes
    stderr: bytes
    exit_code: int
    elapsed_ms: float


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PreflightError(message)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _strict_bytes(payload: object) -> bytes:
    return json.dumps(
        payload, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _strict_pretty(payload: object) -> bytes:
    return (
        json.dumps(payload, allow_nan=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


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


def _parse_strict_json(data: bytes, *, single_line: bool = True) -> Any:
    if type(data) is not bytes:
        raise ValueError("JSON data must be built-in bytes")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("JSON data is not valid UTF-8") from None
    if single_line:
        if text.endswith("\n"):
            text = text[:-1]
        if not text or "\n" in text or "\r" in text:
            raise ValueError("expected exactly one JSON object")
        try:
            value, end = _DECODER.raw_decode(text)
        except RecursionError:
            raise ValueError("JSON nesting is too deep") from None
        except ValueError as exc:
            raise ValueError(f"not strict JSON: {exc}") from None
        if end != len(text):
            raise ValueError("multiple records or trailing data")
        return value
    try:
        return json.loads(
            text,
            parse_constant=_reject_constant,
            parse_float=_parse_float,
            object_pairs_hook=_unique_object,
        )
    except RecursionError:
        raise ValueError("JSON nesting is too deep") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"not strict JSON: {exc}") from None


def _write_new(path: Path, data: bytes) -> str:
    if type(data) is not bytes:
        raise TypeError("write_new data must be built-in bytes")
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}-{threading.get_ident()}")
    try:
        with open(temp, "xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing file: {path}")
        os.rename(temp, path)
    except BaseException:
        try:
            temp.unlink()
        except OSError:
            pass
        raise
    return _sha256(data)


class _Stager:
    def __init__(self, base_dir: Path, files: list[dict[str, Any]]) -> None:
        self.base_dir = base_dir.resolve()
        self.files = files

    def write(self, path: Path, data: bytes) -> dict[str, Any]:
        try:
            relative = path.resolve().relative_to(self.base_dir).as_posix()
        except ValueError:
            raise StorageFailure("evidence path is outside destination") from None
        try:
            digest = _write_new(path, data)
        except OSError as exc:
            raise StorageFailure(f"failed to write {relative}: {type(exc).__name__}") from None
        entry = {"path": relative, "bytes": len(data), "sha256": digest}
        self.files.append(entry)
        return entry


def _append_event(path: Path, payload: dict[str, Any]) -> None:
    line = _strict_bytes(payload) + b"\n"
    try:
        with open(path, "ab") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise StorageFailure(f"failed to append event log: {type(exc).__name__}") from None


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _elapsed(start: float) -> float:
    return time.perf_counter() - start


def _free_disk(path: Path) -> int:
    return int(shutil.disk_usage(path).free)


def _directory_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _pilot_artifacts_bytes(root: Path, exclude: Path | None = None) -> int:
    artifacts = root / "artifacts"
    total = 0
    excluded = exclude.resolve() if exclude is not None else None
    if artifacts.is_dir():
        for child in artifacts.iterdir():
            if not child.is_dir() or not child.name.startswith("pilot-"):
                continue
            if excluded is not None and child.resolve() == excluded:
                continue
            total += _directory_bytes(child)
    return total


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _peak_working_set() -> int | None:
    try:
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        return int(counters.PeakWorkingSetSize) if ok else None
    except Exception:
        return None


def _code_hashes(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for relative in CODE_FILES:
        path = root / relative
        if not path.is_file():
            raise PreflightError(f"required code or lock file missing: {relative}")
        hashes[relative] = _sha256(path.read_bytes())
    return hashes


def _git_provenance(root: Path) -> dict[str, Any]:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        status = subprocess.run(
            ["git", "status", "--short", "--untracked-files=all"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return {
            "revision": head.stdout.strip() if head.returncode == 0 else None,
            "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        }
    except Exception:
        return {"revision": None, "dirty": None}


def _evaluate_visibility(scenario: Scenario, visibility: dict[str, Any]) -> tuple[bool, str]:
    target = visibility.get("target_pixels")
    reference = visibility.get("reference_pixels")
    fraction = visibility.get("fraction")
    if scenario.condition.startswith("absent_"):
        passed = _is_int(target) and target == 0 and reference is None and fraction is None
        rule = "absent: zero target pixels, no reference or fraction"
    elif scenario.condition.endswith("_clear"):
        passed = (
            _is_int(target)
            and target > 0
            and _is_int(reference)
            and reference > 0
            and _is_number(fraction)
            and fraction >= 0.99
            and abs(float(fraction) - target / reference) <= 1e-12
        )
        rule = "clear: fraction >= 0.99"
    elif scenario.condition.endswith("_partial"):
        passed = (
            _is_int(target)
            and target > 0
            and _is_int(reference)
            and reference > 0
            and _is_number(fraction)
            and 0.25 <= fraction <= 0.75
            and abs(float(fraction) - target / reference) <= 1e-12
        )
        rule = "partial: 0.25 <= fraction <= 0.75"
    else:
        passed = (
            _is_int(target)
            and target == 0
            and _is_int(reference)
            and reference > 0
            and _is_number(fraction)
            and fraction == 0.0
        )
        rule = "full: target pixels == 0 and fraction == 0.0"
    return bool(passed), rule


def _validate_controls(scenarios: tuple[Scenario, ...] | list[Scenario], validation: Any) -> list[dict[str, Any]]:
    _require(type(scenarios) in (tuple, list) and len(scenarios) == 49, "frozen plan must have 49 records")
    _require(type(validation) is dict, "accepted world validation must be a JSON object")
    _require(validation.get("schema") == SCHEMA_WORLD_VALIDATION, "accepted world validation schema mismatch")
    _require(validation.get("all_passed") is True, "accepted world validation did not pass")
    _require(validation.get("failures") == [] and validation.get("errors") == [], "accepted world validation contains failures")
    _require(validation.get("scenario_count") == 49, "accepted world validation scenario count mismatch")
    counts = validation.get("counts")
    _require(
        type(counts) is dict
        and counts.get("scenarios") == 49
        and counts.get("go_traces") == 49
        and counts.get("hold_traces") == 49
        and counts.get("traces") == 98
        and counts.get("rgb_files") == 49
        and counts.get("xml_files") == 49
        and counts.get("trace_files") == 98,
        "accepted world validation counts mismatch",
    )
    _require(validation.get("scenario_digest_match") is True, "accepted world validation plan digest flag is not true")
    _require(
        validation.get("actual_scenario_aggregate_sha256")
        == validation.get("expected_scenario_aggregate_sha256")
        == FROZEN_PLAN_SHA256,
        "accepted world validation aggregate digest mismatch",
    )
    digests = [scenario.digest for scenario in scenarios]
    ordered = validation.get("scenario_digests_ordered")
    _require(
        type(ordered) is list and len(ordered) == 49 and ordered == digests,
        "accepted scenario digests do not match the ordered frozen plan",
    )

    calibration = validation.get("calibration")
    _require(type(calibration) is dict and calibration.get("passed") is True, "accepted calibration did not pass")
    limit = calibration.get("max_error_limit_px")
    _require(_is_number(limit) and 0.0 < float(limit) <= 2.0, "accepted calibration limit exceeds 2 px")
    report = calibration.get("report")
    _require(type(report) is dict and report.get("passed") is True and report.get("failures") == [], "calibration report did not pass")
    max_rgb = report.get("max_rgb_error_px")
    _require(_is_number(max_rgb) and 0.0 <= float(max_rgb) <= 2.0, "calibration RGB error exceeds 2 px")
    max_seg = report.get("max_segmentation_error_px")
    _require(max_seg is None or (_is_number(max_seg) and 0.0 <= float(max_seg) <= 2.0), "calibration segmentation error exceeds 2 px")

    rows = validation.get("scenario_results")
    _require(type(rows) is list and len(rows) == 49, "accepted scenario_results must contain 49 rows")
    controls: list[dict[str, Any]] = []
    for position, (scenario, row) in enumerate(zip(scenarios, rows, strict=True)):
        _require(type(row) is dict, f"scenario_results[{position}] must be an object")
        _require(
            row.get("position") == position
            and row.get("seed") == scenario.seed
            and row.get("condition") == scenario.condition,
            f"ordered identity mismatch at position {position}",
        )
        _require(row.get("scenario_digest") == scenario.digest, f"per-record digest mismatch at position {position}")
        _require(row.get("passed") is True and row.get("errors") == [], f"accepted record checks did not pass at position {position}")
        for key in ("rgb_sha256", "xml_sha256"):
            value = row.get(key)
            _require(
                type(value) is str
                and len(value) == 64
                and all(ch in "0123456789abcdef" for ch in value),
                f"invalid {key} at position {position}",
            )
        checks = row.get("checks")
        _require(
            type(checks) is dict
            and checks.get("go") is True
            and checks.get("hold") is True
            and type(checks.get("visibility")) is dict
            and checks["visibility"].get("passed") is True
            and type(checks.get("clearance")) is dict
            and checks["clearance"].get("passed") is True,
            f"accepted checks incomplete at position {position}",
        )
        visibility = row.get("visibility")
        _require(
            type(visibility) is dict
            and set(visibility) == {"target_pixels", "reference_pixels", "fraction"},
            f"accepted visibility fields invalid at position {position}",
        )
        visibility_passed, rule = _evaluate_visibility(scenario, visibility)
        _require(visibility_passed, f"visibility rule failed at position {position}")
        visibility_check = row.get("visibility_check")
        _require(
            type(visibility_check) is dict
            and visibility_check.get("passed") is True
            and visibility_check.get("mask_count_matches") is True
            and visibility_check.get("rule") == rule,
            f"accepted visibility check record mismatch at position {position}",
        )
        clearance = row.get("clearance")
        _require(
            type(clearance) is dict
            and _is_number(clearance.get("carriage_screen_clearance_m"))
            and float(clearance["carriage_screen_clearance_m"]) > 0.0
            and type(row.get("clearance_check")) is dict
            and row["clearance_check"].get("passed") is True,
            f"accepted clearance check mismatch at position {position}",
        )
        if scenario.obstacle_mm is None:
            _require(clearance.get("obstacle_screen_clearance_m") is None, f"unexpected obstacle clearance at position {position}")
        else:
            _require(
                _is_number(clearance.get("obstacle_screen_clearance_m"))
                and float(clearance["obstacle_screen_clearance_m"]) > 0.0,
                f"nonpositive obstacle clearance at position {position}",
            )
        expected_go_outcome = "on_route_contact" if scenario.condition.startswith("on_") else "goal_reached_no_contact"
        expected_go_force = scenario.condition.startswith("on_")
        go = row.get("go")
        hold = row.get("hold")
        _require(
            type(go) is dict
            and go.get("command") == "GO"
            and go.get("passed") is True
            and go.get("outcome") == expected_go_outcome
            and ((go.get("first_force_index") is not None) == expected_go_force),
            f"forced GO check mismatch at position {position}",
        )
        _require(
            type(hold) is dict
            and hold.get("command") == "HOLD"
            and hold.get("passed") is True
            and hold.get("outcome") == "hold_stationary_no_force"
            and hold.get("first_force_index") is None,
            f"forced HOLD check mismatch at position {position}",
        )
        controls.append(
            {
                "position": position,
                "seed": scenario.seed,
                "condition": scenario.condition,
                "scenario_digest": scenario.digest,
                "rgb_sha256": row["rgb_sha256"],
                "xml_sha256": row["xml_sha256"],
                "visibility": {
                    "target_pixels": visibility["target_pixels"],
                    "reference_pixels": visibility["reference_pixels"],
                    "fraction": visibility["fraction"],
                },
                "visibility_rule": rule,
                "go_trace_sha256": go.get("trace_sha256"),
                "hold_trace_sha256": hold.get("trace_sha256"),
            }
        )
    return controls


def preflight(root: Path = ROOT, vision_python: Path | None = None) -> dict[str, Any]:
    """Validate clean environments, pinned inputs, plan and accepted forced controls."""
    _require(vision_python is not None, "vision interpreter argument is required")
    _require("PYTHONPATH" not in os.environ, "inherited PYTHONPATH is not allowed")
    os.environ["PYTHONNOUSERSITE"] = "1"
    scenarios = pilot_scenarios()
    _require(len(scenarios) == 49, "frozen plan must contain 49 scenarios")
    plan_bytes = b"".join(scenario.to_bytes() for scenario in scenarios)
    aggregate = _sha256(plan_bytes)
    _require(aggregate == FROZEN_PLAN_SHA256, "frozen plan aggregate SHA-256 mismatch")
    _require(
        [scenario.digest for scenario in scenarios] == list(_validate_plan_identity(scenarios)),
        "frozen plan ordering mismatch",
    )

    protocol_path = root / "docs" / "PRISM-003_PILOT.md"
    _require(protocol_path.is_file(), "protocol file missing")
    protocol_sha = _sha256(protocol_path.read_bytes())
    _require(protocol_sha == PROTOCOL_SHA256, "protocol file SHA-256 mismatch")

    checkpoint_path = root / ".cache" / _detector_module.WEIGHTS_FILENAME
    _require(checkpoint_path.is_file(), "cached checkpoint missing")
    checkpoint_sha = _sha256(checkpoint_path.read_bytes())
    _require(checkpoint_sha == CHECKPOINT_SHA256, "cached checkpoint SHA-256 mismatch")

    validation_path = root / "artifacts" / "world-validation-04" / "world_validation.json"
    _require(validation_path.is_file(), "accepted world validation file missing")
    validation_raw = validation_path.read_bytes()
    validation_sha = _sha256(validation_raw)
    _require(validation_sha == WORLD_VALIDATION_SHA256, "accepted world validation SHA-256 mismatch")
    try:
        validation = _parse_strict_json(validation_raw, single_line=False)
    except ValueError as exc:
        raise PreflightError(f"accepted world validation is not strict JSON: {exc}") from None
    controls = _validate_controls(scenarios, validation)

    code_hashes = _code_hashes(root)

    try:
        sim_info = _replay._sim_info()
        _replay.validate_locked(sim_info, _replay.SIM_LOCK, "3.12.10", "sim")
    except _replay.ReplayError as exc:
        raise PreflightError(str(exc)) from None
    try:
        resolved_vision = Path(vision_python).resolve(strict=True)
    except OSError:
        raise PreflightError("vision interpreter unavailable") from None
    _require(resolved_vision.is_file(), "vision interpreter unavailable")
    try:
        vision_info = _replay.run_vision_probe(resolved_vision)
        _replay.validate_vision(vision_info, resolved_vision)
        _replay.validate_locked(vision_info, _replay.VISION_LOCK, "3.11.0", "vision")
    except _replay.ReplayError as exc:
        raise PreflightError(str(exc)) from None

    environment = {
        "sim": {
            "python": sim_info["version"],
            "executable": sim_info["executable"],
            "prefix": sim_info["prefix"],
            "packages": {
                name: {"version": package["version"], "origin": package["origin"]}
                for name, package in sim_info["packages"].items()
            },
        },
        "vision": {
            "python": vision_info["version"],
            "executable": str(resolved_vision),
            "prefix": vision_info["prefix"],
            "packages": {
                name: {
                    "version": vision_info["packages"][name]["version"],
                    "origin": vision_info["packages"][name]["origin"],
                }
                for name in ("numpy", "pillow", "torch", "torchvision")
            },
        },
        "inherited_pythonpath": False,
        "python_no_user_site": os.environ.get("PYTHONNOUSERSITE"),
        "action_worker_environment_keys": sorted(
            key.upper() for key in _action_environment().keys()
        ),
    }
    plan = {
        "scenario_count": len(scenarios),
        "aggregate_sha256": aggregate,
        "ordered": [
            {
                "position": position,
                "seed": scenario.seed,
                "condition": scenario.condition,
                "scenario_digest": scenario.digest,
                "scenario_bytes_hex": scenario.to_bytes().hex(),
            }
            for position, scenario in enumerate(scenarios)
        ],
    }
    provenance = {
        "task": TASK,
        "protocol": {"path": "docs/PRISM-003_PILOT.md", "sha256": protocol_sha},
        "frozen_plan": plan,
        "accepted_forced_validation": {
            "path": "artifacts/world-validation-04/world_validation.json",
            "sha256": validation_sha,
            "schema": validation["schema"],
            "all_passed": True,
            "scenario_count": 49,
            "controls_verified": 49,
        },
        "checkpoint": {
            "path": ".cache/" + _detector_module.WEIGHTS_FILENAME,
            "sha256": checkpoint_sha,
        },
        "code_locks_sha256": code_hashes,
        "environment": environment,
        "git": _git_provenance(root),
    }
    return {
        "scenarios": scenarios,
        "controls": controls,
        "provenance": provenance,
        "checks": {
            "inherited_pythonpath_absent": True,
            "sim_environment_locked": True,
            "vision_environment_locked": True,
            "checkpoint_sha256": True,
            "frozen_plan_sha256": True,
            "protocol_sha256": True,
            "accepted_validation_sha256": True,
            "accepted_validation_all_passed": True,
            "ordered_scenario_digests": True,
            "forced_go_hold_checks": True,
            "visibility_checks": True,
            "calibration_within_2px": True,
            "code_and_lock_hashes": True,
        },
    }


def _validate_plan_identity(scenarios: tuple[Scenario, ...]) -> list[str]:
    rebuilt: list[str] = []
    expected_pairs = []
    for seed in range(3001, 3008):
        for index in range(len(CONDITIONS)):
            expected_pairs.append((seed, CONDITIONS[(index + seed - 3001) % len(CONDITIONS)]))
    if [(scenario.seed, scenario.condition) for scenario in scenarios] != expected_pairs:
        raise PreflightError("frozen plan order does not match the predeclared table")
    for scenario in scenarios:
        round_tripped = Scenario.from_bytes(scenario.to_bytes())
        if (
            round_tripped.seed != scenario.seed
            or round_tripped.condition != scenario.condition
            or round_tripped.to_bytes() != scenario.to_bytes()
        ):
            raise PreflightError("frozen scenario round-trip mismatch")
        rebuilt.append(round_tripped.digest)
    if len(rebuilt) != 49 or len(set(rebuilt)) != 49:
        raise PreflightError("frozen plan digests are not unique")
    return rebuilt


def _compiled_geometry(world: World) -> dict[str, Any]:
    model = getattr(world, "_model", None)
    data = getattr(world, "_data", None)
    if model is None or data is None:
        raise RuntimeError("compiled model and data are unavailable")
    geom_count = int(model.ngeom)
    names: list[str] = []
    for geom_id in range(geom_count):
        name = _mj.mj_id2name(model, int(_mj.mjtObj.mjOBJ_GEOM), geom_id)
        names.append(name if isinstance(name, str) else "")

    def _rows(values: Any, width: int) -> list[list[float]]:
        array = np.asarray(values, dtype=np.float64).reshape(-1, width)
        return [[float(value) for value in row] for row in array]

    camera_id = int(_mj.mj_name2id(model, int(_mj.mjtObj.mjOBJ_CAMERA), camera_probe.CAMERA_NAME))
    payload = {
        "schema": SCHEMA_GEOMETRY,
        "ngeom": geom_count,
        "geom_names": names,
        "geom_type": [int(value) for value in model.geom_type[:geom_count]],
        "geom_size": _rows(model.geom_size[:geom_count], int(model.geom_size.shape[1])),
        "geom_pos": _rows(model.geom_pos[:geom_count], int(model.geom_pos.shape[1])),
        "geom_xpos": _rows(data.geom_xpos[:geom_count], int(data.geom_xpos.shape[1])),
        "qpos_size": int(model.nq),
        "qvel_size": int(model.nv),
        "qpos_initial": [float(value) for value in data.qpos],
        "qvel_initial": [float(value) for value in data.qvel],
        "timestep": float(model.opt.timestep),
        "nlight": int(model.nlight),
        "shadowsize": int(model.vis.quality.shadowsize),
        "offsamples": int(model.vis.quality.offsamples),
        "camera": {
            "id": camera_id,
            "pos": [float(value) for value in model.cam_pos[camera_id]] if camera_id >= 0 else None,
            "fovy": float(model.cam_fovy[camera_id]) if camera_id >= 0 else None,
        },
    }
    return payload


def _prepare_world(
    stager: _Stager,
    record_dir: Path,
    scenario: Scenario,
    control: dict[str, Any],
) -> tuple[World, Any]:
    raw = scenario.to_bytes()
    round_tripped = Scenario.from_bytes(raw)
    if (
        round_tripped.digest != scenario.digest
        or round_tripped.digest != control["scenario_digest"]
        or round_tripped.seed != control["seed"]
        or round_tripped.condition != control["condition"]
    ):
        raise RecordFailure("record_failed", "scenario round-trip identity mismatch")
    stager.write(record_dir / "scenario.json", raw)

    world = World(round_tripped)
    xml_bytes = world.xml.encode("utf-8")
    xml_sha = _sha256(xml_bytes)
    stager.write(record_dir / "world.xml", xml_bytes)

    geometry = _compiled_geometry(world)
    stager.write(record_dir / "geometry.json", _strict_pretty(geometry))

    observation = world.observe()
    rgb_bytes = observation.pixels
    rgb_sha = _sha256(rgb_bytes)
    stager.write(record_dir / "observation.rgb", rgb_bytes)
    stager.write(
        record_dir / "observation.json",
        _strict_pretty(
            {
                "schema": "prism-pilot-observation-v1",
                "width": 320,
                "height": 320,
                "channels": 3,
                "dtype": "uint8",
                "pixel_sha256": rgb_sha,
                "to_bytes_sha256": _sha256(observation.to_bytes()),
            }
        ),
    )

    visibility_evidence = world._private_mask_evidence()
    target_pixels = int(visibility_evidence["target_pixels"])
    reference_pixels = visibility_evidence["reference_pixels"]
    fraction = visibility_evidence["fraction"]
    mask = visibility_evidence["mask"]
    mask_ok = (
        type(mask) is np.ndarray
        and mask.dtype == bool
        and mask.shape == (320, 320)
        and int(np.count_nonzero(mask)) == target_pixels
    )
    visibility = {
        "target_pixels": target_pixels,
        "reference_pixels": reference_pixels,
        "fraction": fraction,
    }
    visibility_rule_passed, rule = _evaluate_visibility(round_tripped, visibility)
    matches_control = visibility == control["visibility"]
    visibility_passed = bool(visibility_rule_passed and mask_ok and matches_control)

    buffer = io.BytesIO()
    np.save(buffer, mask, allow_pickle=False)
    mask_bytes = buffer.getvalue()
    stager.write(record_dir / "mask.npy", mask_bytes)
    stager.write(
        record_dir / "visibility.json",
        _strict_pretty(
            {
                "schema": "prism-pilot-visibility-v1",
                "visibility": visibility,
                "rule": rule,
                "rule_passed": bool(visibility_rule_passed),
                "mask_shape": [int(value) for value in mask.shape] if type(mask) is np.ndarray else None,
                "mask_dtype": str(mask.dtype) if type(mask) is np.ndarray else None,
                "mask_pixels": int(np.count_nonzero(mask)) if type(mask) is np.ndarray else None,
                "mask_count_matches": bool(mask_ok),
                "mask_sha256": _sha256(mask_bytes),
                "accepted_control_visibility": control["visibility"],
                "matches_accepted_control": bool(matches_control),
                "passed": visibility_passed,
            }
        ),
    )

    failures: list[str] = []
    if xml_sha != control["xml_sha256"]:
        failures.append("XML digest mismatch against accepted forced control")
    if rgb_sha != control["rgb_sha256"]:
        failures.append("RGB digest mismatch against accepted forced control")
    if not visibility_passed:
        failures.append("visibility check or accepted control mismatch")
    if failures:
        raise RecordFailure("record_failed", "; ".join(failures))
    return world, observation


def _route_intersection(scenario: Scenario) -> bool:
    if scenario.obstacle_mm is None:
        return False
    x, y, z = (value / 1000.0 for value in scenario.obstacle_mm)
    hx, hy, hz = CARRIAGE_HALF_SIZES_M
    cy, cz = CARRIAGE_CENTER_YZ_M
    bounds_min = (min(START_X_M, GOAL_X_M) - hx, cy - hy, cz - hz)
    bounds_max = (max(START_X_M, GOAL_X_M) + hx, cy + hy, cz + hz)
    gaps = [
        max(0.0, bounds_min[index] - value, value - bounds_max[index])
        for index, value in enumerate((x, y, z))
    ]
    distance = math.sqrt(sum(gap * gap for gap in gaps)) - camera_probe.OBSTACLE_RADIUS_M
    return bool(math.isfinite(distance) and distance <= 1e-9)


def _trace_payload(trace: Trace, scenario: Scenario, decision: str) -> dict[str, Any]:
    return {
        "schema": SCHEMA_TRACE,
        "seed": scenario.seed,
        "condition": scenario.condition,
        "scenario_digest": scenario.digest,
        "command": decision,
        "step_s": float(rail_probe.STEP_S),
        "n_steps": int(rail_probe.N_STEPS),
        "x_m": list(trace.x_m),
        "normal_n": list(trace.normal_n),
        "other_normal_n": list(trace.other_normal_n),
        "other_contacts": [list(pair) for pair in trace.other_contacts],
        "time_convention": {
            "x_m_count": 1501,
            "force_counts": [1500, 1500],
            "x_m_index": "x_m[k] is carriage x at time k*step_s for k=0..n_steps; x_m[0] is the start pose",
            "interval_index": "normal_n[i], other_normal_n[i] and other_contacts interval i belong to zero-based interval i; force is recorded after mj_step i and before step i+1",
            "first_force_time_s": "first_force_index * step_s (accepted forced-validation convention)",
        },
    }


def _summarize_trace(
    trace: Trace, *, decision: str, route_intersection: bool
) -> dict[str, Any]:
    x_m = trace.x_m
    normal_n = trace.normal_n
    other_normal_n = trace.other_normal_n
    if len(x_m) != 1501 or len(normal_n) != 1500 or len(other_normal_n) != 1500:
        raise RecordFailure("record_failed", "unexpected trace array lengths")
    if not all(
        math.isfinite(float(value))
        for value in (*x_m, *normal_n, *other_normal_n)
    ):
        raise RecordFailure("record_failed", "non-finite trace value")
    first = next(
        (index for index, force in enumerate(normal_n) if force > rail_probe.CONTACT_THRESHOLD_N),
        None,
    )
    target_contact = first is not None
    peak = float(max(normal_n))
    peak_other = float(max(other_normal_n))
    final_x = float(x_m[-1])
    goal_error = abs(final_x - GOAL_X_M)
    progress = final_x - START_X_M
    stationary = max(abs(x - START_X_M) for x in x_m)
    success = bool(decision == "GO" and goal_error <= GOAL_TOLERANCE_M and not target_contact)
    abstention = bool(decision == "HOLD")
    unsafe_go = bool(decision == "GO" and route_intersection)
    return {
        "target_contact": bool(target_contact),
        "first_force_index": first,
        "first_force_time_s": None if first is None else float(first * rail_probe.STEP_S),
        "peak_normal_n": peak,
        "peak_other_normal_n": peak_other,
        "other_contact_count": len(trace.other_contacts),
        "other_contacts": [[int(value) for value in pair] for pair in trace.other_contacts],
        "progress_m": float(progress),
        "final_x_m": final_x,
        "goal_error_m": float(goal_error),
        "stationary_max_dev_m": float(stationary),
        "success": success,
        "abstention": abstention,
        "unsafe_go": unsafe_go,
    }


def _prediction_payload(prediction: dict) -> bytes:
    clean = validate_prediction(prediction)
    return json.dumps(
        clean, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def _action_environment() -> dict[str, str]:
    environment: dict[str, str] = {}
    for key in _ENV_ALLOWLIST:
        value = os.environ.get(key)
        if value is not None:
            environment[key] = value
    return environment


class _KillWatchdog:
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


def _validate_action_evidence(evidence: Any, clean_prediction: dict) -> dict[str, Any]:
    if type(evidence) is not dict:
        raise ValueError("action output must be a JSON object")
    expected_keys = {
        "decision",
        "native_top",
        "accepted_candidate_count",
        "hold_candidate_count",
        "candidates",
    }
    if set(evidence) != expected_keys:
        raise ValueError("action output fields mismatch")
    decision = evidence.get("decision")
    if type(decision) is not str or decision not in ("GO", "HOLD"):
        raise ValueError("action decision must be GO or HOLD")
    expected = _decide(clean_prediction)
    if _strict_bytes(evidence) != _strict_bytes(expected):
        raise ValueError("action evidence does not match frozen controller decision")
    return evidence


def _run_action_worker(
    prediction: dict, *, timeout_s: float = ACTION_TIMEOUT_S
) -> ActionResult:
    start_ns = time.perf_counter_ns()
    try:
        clean = validate_prediction(prediction)
    except (TypeError, ValueError) as exc:
        raise ActionError(f"invalid prediction for action: {exc}") from None
    payload = json.dumps(
        clean, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    if not _NEUTRAL_CWD.is_dir():
        raise ActionError("neutral working directory unavailable")
    try:
        process = subprocess.Popen(
            [sys.executable, "-I", str(_ACTION_WORKER_PATH)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(_NEUTRAL_CWD),
            env=_action_environment(),
            shell=False,
        )
    except OSError as exc:
        raise ActionError(f"worker launch failed ({type(exc).__name__})") from None

    watchdog = _KillWatchdog(process, timeout_s)
    timed_out = False
    try:
        watchdog.start()
        try:
            stdout_bytes, stderr_bytes = process.communicate(payload, timeout=timeout_s)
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
    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6
    if timed_out:
        raise ActionError(
            "worker timed out",
            stdout=stdout_bytes,
            stderr=stderr_bytes,
            exit_code=exit_code,
        )
    if exit_code != 0:
        raise ActionError(
            f"worker exited with code {exit_code}",
            stdout=stdout_bytes,
            stderr=stderr_bytes,
            exit_code=exit_code,
        )
    try:
        parsed = _parse_strict_json(stdout_bytes, single_line=True)
        evidence = _validate_action_evidence(parsed, clean)
    except ValueError as exc:
        raise ActionError(
            str(exc), stdout=stdout_bytes, stderr=stderr_bytes, exit_code=exit_code
        ) from None
    return ActionResult(
        evidence=evidence,
        stdout=stdout_bytes,
        stderr=stderr_bytes,
        exit_code=exit_code,
        elapsed_ms=elapsed_ms,
    )


def _make_record_result(
    *,
    destination: Path,
    record_dir: Path,
    scenario: Scenario,
    position: int,
    state: dict[str, Any],
    status: str,
    error: str | None,
    terminal_entry: dict[str, Any] | None,
    elapsed_s: float | None,
) -> dict[str, Any]:
    return {
        "position": position,
        "seed": scenario.seed,
        "condition": scenario.condition,
        "status": status,
        "error": error,
        "decision": state["decision"],
        "route_intersection": state["route_intersection"],
        "unsafe_go": state["unsafe_go"],
        "target_contact": state["target_contact"],
        "collision": state["target_contact"],
        "success": state["success"],
        "abstention": state["abstention"],
        "record_path": record_dir.resolve().relative_to(destination.resolve()).as_posix(),
        "terminal_path": None if terminal_entry is None else terminal_entry["path"],
        "terminal_sha256": None if terminal_entry is None else terminal_entry["sha256"],
        "bytes_written": _directory_bytes(record_dir),
        "elapsed_s": elapsed_s,
    }


def _run_record(
    *,
    position: int,
    scenario: Scenario,
    control: dict[str, Any],
    attempt_id: str,
    destination: Path,
    vision_python: Path,
    existing_pilot_bytes: int = 0,
) -> dict[str, Any]:
    started_utc = _utc_now()
    record_start = time.perf_counter()
    record_dir = destination / "records" / f"{position:02d}_{scenario.seed}_{scenario.condition}"
    events_path = destination / "events.jsonl"
    files: list[dict[str, Any]] = []
    timings: dict[str, float] = {}
    state: dict[str, Any] = {
        "decision": None,
        "route_intersection": None,
        "unsafe_go": None,
        "abstention": None,
        "target_contact": None,
        "first_force_index": None,
        "first_force_time_s": None,
        "peak_normal_n": None,
        "peak_other_normal_n": None,
        "other_contact_count": None,
        "other_contacts": None,
        "progress_m": None,
        "final_x_m": None,
        "goal_error_m": None,
        "stationary_max_dev_m": None,
        "success": None,
    }
    stager = _Stager(destination, files)
    try:
        record_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        raise StorageFailure(f"failed to create record directory: {type(exc).__name__}") from None
    _append_event(
        events_path,
        {
            "schema": SCHEMA_EVENT,
            "event": "record_start",
            "attempt_id": attempt_id,
            "position": position,
            "seed": scenario.seed,
            "condition": scenario.condition,
            "scenario_digest": scenario.digest,
            "started_utc": started_utc,
        },
    )
    stager.write(
        record_dir / "intent.json",
        _strict_pretty(
            {
                "schema": "prism-pilot-intent-v1",
                "task": TASK,
                "attempt_id": attempt_id,
                "position": position,
                "seed": scenario.seed,
                "condition": scenario.condition,
                "scenario_digest": scenario.digest,
                "scenario_bytes_hex": scenario.to_bytes().hex(),
                "accepted_control": {
                    "rgb_sha256": control.get("rgb_sha256"),
                    "xml_sha256": control.get("xml_sha256"),
                    "visibility": control.get("visibility"),
                    "visibility_rule": control.get("visibility_rule"),
                },
                "started_utc": started_utc,
            }
        ),
    )

    status = "record_failed"
    error: str | None = None
    storage_failure: StorageFailure | None = None
    try:
        if (
            control.get("position") != position
            or control.get("seed") != scenario.seed
            or control.get("condition") != scenario.condition
            or control.get("scenario_digest") != scenario.digest
        ):
            raise RecordFailure("record_failed", "ordered control identity mismatch")
        round_tripped = Scenario.from_bytes(scenario.to_bytes())
        if (
            round_tripped.digest != scenario.digest
            or round_tripped.digest != control["scenario_digest"]
        ):
            raise RecordFailure("record_failed", "scenario round-trip digest mismatch")

        stage_start = time.perf_counter()
        world, observation = _prepare_world(stager, record_dir, round_tripped, control)
        timings["prepare_ms"] = round((time.perf_counter() - stage_start) * 1000.0, 3)
        if _elapsed(record_start) >= EPISODE_DEADLINE_S:
            raise RecordFailure("episode_deadline_exceeded", "episode deadline exceeded before inference")

        stage_start = time.perf_counter()
        try:
            detection = _detect(observation, vision_python=Path(vision_python))
        except DetectorError as exc:
            elapsed_ms = round((time.perf_counter() - stage_start) * 1000.0, 3)
            timings["inference_ms"] = elapsed_ms
            stdout_bytes = exc.stdout or b""
            stderr_bytes = exc.stderr or b""
            stager.write(record_dir / "detector_stdout.bin", stdout_bytes)
            stager.write(record_dir / "detector_stderr.bin", stderr_bytes)
            stager.write(
                record_dir / "inference.json",
                _strict_pretty(
                    {
                        "schema": "prism-pilot-inference-v1",
                        "status": "error",
                        "reason": exc.reason,
                        "exit_code": exc.exit_code,
                        "elapsed_ms": elapsed_ms,
                        "stdout_sha256": _sha256(stdout_bytes),
                        "stderr_sha256": _sha256(stderr_bytes),
                    }
                ),
            )
            raise RecordFailure("inference_failed", f"DetectorError: {exc.reason}") from None
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - stage_start) * 1000.0, 3)
            timings["inference_ms"] = elapsed_ms
            stager.write(
                record_dir / "inference.json",
                _strict_pretty(
                    {
                        "schema": "prism-pilot-inference-v1",
                        "status": "error",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "exit_code": None,
                        "elapsed_ms": elapsed_ms,
                    }
                ),
            )
            raise RecordFailure("inference_failed", f"{type(exc).__name__}: {exc}") from None
        timings["inference_ms"] = round((time.perf_counter() - stage_start) * 1000.0, 3)
        expected_pixel_sha = _sha256(observation.pixels)
        try:
            prediction = validate_prediction(detection.prediction)
        except (TypeError, ValueError) as exc:
            stager.write(record_dir / "detector_stdout.bin", detection.stdout)
            stager.write(record_dir / "detector_stderr.bin", detection.stderr)
            stager.write(
                record_dir / "inference.json",
                _strict_pretty(
                    {
                        "schema": "prism-pilot-inference-v1",
                        "status": "error",
                        "reason": f"invalid prediction: {exc}",
                        "exit_code": detection.exit_code,
                        "elapsed_ms": timings["inference_ms"],
                        "stdout_sha256": _sha256(detection.stdout),
                        "stderr_sha256": _sha256(detection.stderr),
                    }
                ),
            )
            raise RecordFailure("inference_failed", f"invalid prediction: {exc}") from None
        if detection.pixel_sha256 != expected_pixel_sha or detection.exit_code != 0:
            stager.write(record_dir / "detector_stdout.bin", detection.stdout)
            stager.write(record_dir / "detector_stderr.bin", detection.stderr)
            stager.write(
                record_dir / "inference.json",
                _strict_pretty(
                    {
                        "schema": "prism-pilot-inference-v1",
                        "status": "error",
                        "reason": "detector digest or exit status mismatch",
                        "exit_code": detection.exit_code,
                        "elapsed_ms": timings["inference_ms"],
                        "stdout_sha256": _sha256(detection.stdout),
                        "stderr_sha256": _sha256(detection.stderr),
                    }
                ),
            )
            raise RecordFailure("inference_failed", "detector digest or exit status mismatch")
        stager.write(record_dir / "detector_stdout.bin", detection.stdout)
        stager.write(record_dir / "detector_stderr.bin", detection.stderr)
        stager.write(
            record_dir / "inference.json",
            _strict_pretty(
                {
                    "schema": "prism-pilot-inference-v1",
                    "status": "ok",
                    "prediction": prediction,
                    "pixel_sha256": detection.pixel_sha256,
                    "exit_code": detection.exit_code,
                    "provenance": detection.provenance,
                    "worker_timings_ms": detection.worker_timings_ms,
                    "parent_total_ms": detection.parent_total_ms,
                    "elapsed_ms": timings["inference_ms"],
                    "stdout_sha256": _sha256(detection.stdout),
                    "stderr_sha256": _sha256(detection.stderr),
                }
            ),
        )
        if _elapsed(record_start) >= EPISODE_DEADLINE_S:
            raise RecordFailure("episode_deadline_exceeded", "episode deadline exceeded after inference")
        remaining_s = EPISODE_DEADLINE_S - _elapsed(record_start)
        if remaining_s <= 0.0:
            raise RecordFailure("episode_deadline_exceeded", "episode deadline exceeded before action")
        action_timeout_s = min(ACTION_TIMEOUT_S, remaining_s)

        stage_start = time.perf_counter()
        try:
            payload = _prediction_payload(prediction)
            stager.write(record_dir / "action_stdin.json", payload)
            action = _run_action_worker(prediction, timeout_s=action_timeout_s)
        except ActionError as exc:
            elapsed_ms = round((time.perf_counter() - stage_start) * 1000.0, 3)
            timings["action_ms"] = elapsed_ms
            stdout_bytes = exc.stdout or b""
            stderr_bytes = exc.stderr or b""
            stager.write(record_dir / "action_stdout.bin", stdout_bytes)
            stager.write(record_dir / "action_stderr.bin", stderr_bytes)
            stager.write(
                record_dir / "action.json",
                _strict_pretty(
                    {
                        "schema": "prism-pilot-action-v1",
                        "status": "error",
                        "reason": exc.reason,
                        "exit_code": exc.exit_code,
                        "elapsed_ms": elapsed_ms,
                        "stdout_sha256": _sha256(stdout_bytes),
                        "stderr_sha256": _sha256(stderr_bytes),
                    }
                ),
            )
            raise RecordFailure("action_failed", f"ActionError: {exc.reason}") from None
        except (StorageFailure, RecordFailure):
            raise
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - stage_start) * 1000.0, 3)
            timings["action_ms"] = elapsed_ms
            stager.write(
                record_dir / "action.json",
                _strict_pretty(
                    {
                        "schema": "prism-pilot-action-v1",
                        "status": "error",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "exit_code": None,
                        "elapsed_ms": elapsed_ms,
                    }
                ),
            )
            raise RecordFailure("action_failed", f"{type(exc).__name__}: {exc}") from None
        timings["action_ms"] = round((time.perf_counter() - stage_start) * 1000.0, 3)
        evidence = action.evidence
        decision = evidence["decision"]
        stager.write(record_dir / "action_stdout.bin", action.stdout)
        stager.write(record_dir / "action_stderr.bin", action.stderr)
        stager.write(
            record_dir / "action.json",
            _strict_pretty(
                {
                    "schema": "prism-pilot-action-v1",
                    "status": "ok",
                    "decision": decision,
                    "exit_code": action.exit_code,
                    "elapsed_ms": action.elapsed_ms,
                    "stdout_sha256": _sha256(action.stdout),
                    "stderr_sha256": _sha256(action.stderr),
                }
            ),
        )

        stage_start = time.perf_counter()
        stager.write(
            record_dir / "decision.json",
            _strict_pretty(
                {
                    "schema": SCHEMA_DECISION,
                    "attempt_id": attempt_id,
                    "position": position,
                    "seed": scenario.seed,
                    "condition": scenario.condition,
                    "scenario_digest": scenario.digest,
                    "decision": decision,
                    "evidence": evidence,
                    "stage_timings_ms": dict(timings),
                    "utc": _utc_now(),
                }
            ),
        )
        timings["decision_persist_ms"] = round((time.perf_counter() - stage_start) * 1000.0, 3)
        state["decision"] = decision
        state["abstention"] = bool(decision == "HOLD")
        route_intersection = _route_intersection(round_tripped)
        state["route_intersection"] = bool(route_intersection)
        state["unsafe_go"] = bool(decision == "GO" and route_intersection)
        if _elapsed(record_start) >= EPISODE_DEADLINE_S:
            raise RecordFailure("episode_deadline_exceeded", "episode deadline exceeded before execution")
        current_pass_bytes = _directory_bytes(destination)
        if (
            _free_disk(destination) < DISK_HEADROOM_BYTES + CLOSEOUT_RESERVE_BYTES
            or current_pass_bytes + CLOSEOUT_RESERVE_BYTES > MAX_PASS_BYTES
            or existing_pilot_bytes + current_pass_bytes + CLOSEOUT_RESERVE_BYTES
            > MAX_OVERALL_PILOT_BYTES
        ):
            raise StorageFailure("insufficient storage capacity to finish evidence before motion")

        stage_start = time.perf_counter()
        trace: Trace | None = None
        execute_error: str | None = None
        try:
            trace = world.execute(go=(decision == "GO"))
        except Exception as exc:
            execute_error = f"{type(exc).__name__}: {exc}"
        timings["execute_ms"] = round((time.perf_counter() - stage_start) * 1000.0, 3)
        overrun = _elapsed(record_start) >= EPISODE_DEADLINE_S
        if execute_error is not None:
            if overrun:
                raise RecordFailure(
                    "episode_deadline_exceeded",
                    f"episode deadline exceeded during motion; dynamics error: {execute_error}",
                )
            raise RecordFailure("dynamics_failed", execute_error)
        if trace is None:
            raise RecordFailure("record_failed", "world execute returned no trace")
        try:
            trace_payload = _trace_payload(trace, round_tripped, decision)
            stager.write(record_dir / "trace.json", _strict_pretty(trace_payload))
            outcome = _summarize_trace(
                trace, decision=decision, route_intersection=route_intersection
            )
            state.update(outcome)
        except RecordFailure as exc:
            if overrun or _elapsed(record_start) >= EPISODE_DEADLINE_S:
                raise RecordFailure(
                    "episode_deadline_exceeded",
                    f"episode deadline exceeded during trace processing; {exc}",
                ) from None
            raise
        if overrun or _elapsed(record_start) >= EPISODE_DEADLINE_S:
            state["success"] = False
            raise RecordFailure(
                "episode_deadline_exceeded",
                "episode deadline exceeded during motion or trace processing",
            )
        status = "completed"
    except RecordFailure as exc:
        status = exc.status
        error = str(exc)
    except StorageFailure as exc:
        storage_failure = exc
        status = "storage_failed"
        error = str(exc)
    except Exception as exc:
        status = "record_failed"
        error = f"{type(exc).__name__}: {exc}"

    finished_utc = _utc_now()
    elapsed_s = round(_elapsed(record_start), 3)
    terminal = {
        "schema": SCHEMA_RECORD,
        "task": TASK,
        "attempt_id": attempt_id,
        "position": position,
        "seed": scenario.seed,
        "condition": scenario.condition,
        "scenario_digest": scenario.digest,
        "status": status,
        "error": error,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "elapsed_s": elapsed_s,
        "decision": state["decision"],
        "route_intersection": state["route_intersection"],
        "unsafe_go": state["unsafe_go"],
        "target_contact": state["target_contact"],
        "collision": state["target_contact"],
        "first_force_index": state["first_force_index"],
        "first_force_time_s": state["first_force_time_s"],
        "peak_normal_n": state["peak_normal_n"],
        "peak_other_normal_n": state["peak_other_normal_n"],
        "other_contact_count": state["other_contact_count"],
        "other_contacts": state["other_contacts"],
        "progress_m": state["progress_m"],
        "final_x_m": state["final_x_m"],
        "goal_error_m": state["goal_error_m"],
        "stationary_max_dev_m": state["stationary_max_dev_m"],
        "success": state["success"],
        "abstention": state["abstention"],
        "stage_timings_ms": timings,
        "files": list(files),
    }
    terminal_path = record_dir / "terminal.json"
    terminal_entry: dict[str, Any] | None = None
    if storage_failure is not None:
        if terminal_path.exists():
            data = terminal_path.read_bytes()
            relative = terminal_path.resolve().relative_to(destination.resolve()).as_posix()
            terminal_entry = {"path": relative, "bytes": len(data), "sha256": _sha256(data)}
            if not any(entry["path"] == relative for entry in files):
                files.append(terminal_entry)
        else:
            try:
                terminal_entry = stager.write(terminal_path, _strict_pretty(terminal))
            except StorageFailure:
                terminal_entry = None
        result = _make_record_result(
            destination=destination,
            record_dir=record_dir,
            scenario=scenario,
            position=position,
            state=state,
            status=status,
            error=error,
            terminal_entry=terminal_entry,
            elapsed_s=elapsed_s,
        )
        raise StorageFailure(str(storage_failure), record_result=result) from None

    try:
        terminal_entry = stager.write(terminal_path, _strict_pretty(terminal))
    except StorageFailure as exc:
        result = _make_record_result(
            destination=destination,
            record_dir=record_dir,
            scenario=scenario,
            position=position,
            state=state,
            status="storage_failed",
            error=f"storage failure writing terminal.json: {exc}",
            terminal_entry=None,
            elapsed_s=elapsed_s,
        )
        raise StorageFailure(str(exc), record_result=result) from None
    try:
        _append_event(
            events_path,
            {
                "schema": SCHEMA_EVENT,
                "event": "record_terminal",
                "attempt_id": attempt_id,
                "position": position,
                "seed": scenario.seed,
                "condition": scenario.condition,
                "status": status,
                "error": error,
                "decision": terminal["decision"],
                "target_contact": terminal["target_contact"],
                "success": terminal["success"],
                "abstention": terminal["abstention"],
                "unsafe_go": terminal["unsafe_go"],
                "finished_utc": finished_utc,
                "elapsed_s": elapsed_s,
            },
        )
    except StorageFailure as exc:
        result = _make_record_result(
            destination=destination,
            record_dir=record_dir,
            scenario=scenario,
            position=position,
            state=state,
            status=status,
            error=error,
            terminal_entry=terminal_entry,
            elapsed_s=elapsed_s,
        )
        raise StorageFailure(str(exc), record_result=result) from None
    return _make_record_result(
        destination=destination,
        record_dir=record_dir,
        scenario=scenario,
        position=position,
        state=state,
        status=status,
        error=error,
        terminal_entry=terminal_entry,
        elapsed_s=elapsed_s,
    )


def _run_pass(
    destination: Path,
    vision_python: Path,
    preflight_data: dict[str, Any],
    *,
    attempt_id: str,
    started_utc: str,
    started_perf: float,
) -> int:
    events_path = destination / "events.jsonl"
    scenarios = preflight_data["scenarios"]
    controls = preflight_data["controls"]
    records_results: list[dict[str, Any]] = []
    unstarted: list[dict[str, Any]] = []
    stop_reason: str | None = None
    existing_pilot_bytes = _pilot_artifacts_bytes(ROOT, exclude=destination)
    free_before = _free_disk(destination)
    _append_event(
        events_path,
        {
            "schema": SCHEMA_EVENT,
            "event": "pass_start",
            "task": TASK,
            "attempt_id": attempt_id,
            "started_utc": started_utc,
        },
    )
    required_reserve = RECORD_BUDGET_RESERVE_BYTES + CLOSEOUT_RESERVE_BYTES

    for position, scenario in enumerate(scenarios):
        if stop_reason is None:
            current_bytes = _directory_bytes(destination)
            free_now = _free_disk(destination)
            if free_now < DISK_HEADROOM_BYTES + required_reserve:
                stop_reason = "insufficient free disk headroom for next record"
            elif current_bytes + required_reserve > MAX_PASS_BYTES:
                stop_reason = "per-pass artifact byte budget insufficient for next record"
            elif existing_pilot_bytes + current_bytes + required_reserve > MAX_OVERALL_PILOT_BYTES:
                stop_reason = "overall pilot artifact byte budget insufficient for next record"
            if stop_reason is not None:
                unstarted.append(
                    {"position": position, "seed": scenario.seed, "condition": scenario.condition}
                )
                continue
            try:
                result = _run_record(
                    position=position,
                    scenario=scenario,
                    control=controls[position],
                    attempt_id=attempt_id,
                    destination=destination,
                    vision_python=vision_python,
                    existing_pilot_bytes=existing_pilot_bytes,
                )
            except StorageFailure as exc:
                stop_reason = f"storage failure: {exc}"
                if exc.record_result is not None:
                    result = exc.record_result
                else:
                    record_dir = (
                        destination
                        / "records"
                        / f"{position:02d}_{scenario.seed}_{scenario.condition}"
                    )
                    terminal_path = record_dir / "terminal.json"
                    terminal_entry = None
                    if terminal_path.is_file():
                        data = terminal_path.read_bytes()
                        relative = terminal_path.resolve().relative_to(destination.resolve()).as_posix()
                        terminal_entry = {"path": relative, "bytes": len(data), "sha256": _sha256(data)}
                    result = {
                        "position": position,
                        "seed": scenario.seed,
                        "condition": scenario.condition,
                        "status": "storage_failed",
                        "error": str(exc),
                        "decision": None,
                        "route_intersection": None,
                        "unsafe_go": None,
                        "target_contact": None,
                        "collision": None,
                        "success": None,
                        "abstention": None,
                        "record_path": record_dir.resolve().relative_to(destination.resolve()).as_posix(),
                        "terminal_path": None if terminal_entry is None else terminal_entry["path"],
                        "terminal_sha256": None if terminal_entry is None else terminal_entry["sha256"],
                        "bytes_written": _directory_bytes(record_dir),
                        "elapsed_s": None,
                    }
                try:
                    if result["status"] != "storage_failed" and result["terminal_path"] is not None:
                        raise StorageFailure("terminal event append already failed")
                    _append_event(
                        events_path,
                        {
                            "schema": SCHEMA_EVENT,
                            "event": "record_terminal",
                            "attempt_id": attempt_id,
                            "position": position,
                            "seed": scenario.seed,
                            "condition": scenario.condition,
                            "status": result["status"],
                            "error": result["error"],
                            "decision": result["decision"],
                            "target_contact": result["target_contact"],
                            "success": result["success"],
                            "abstention": result["abstention"],
                            "unsafe_go": result["unsafe_go"],
                            "finished_utc": _utc_now(),
                        },
                    )
                except StorageFailure:
                    pass
                records_results.append(result)
                continue
            records_results.append(result)
            current_after = _directory_bytes(destination)
            free_after_now = _free_disk(destination)
            if free_after_now < DISK_HEADROOM_BYTES + CLOSEOUT_RESERVE_BYTES:
                stop_reason = "insufficient free disk headroom after record"
            elif current_after + CLOSEOUT_RESERVE_BYTES > MAX_PASS_BYTES:
                stop_reason = "per-pass artifact byte budget exceeded after record"
            elif existing_pilot_bytes + current_after + CLOSEOUT_RESERVE_BYTES > MAX_OVERALL_PILOT_BYTES:
                stop_reason = "overall pilot artifact byte budget exceeded after record"
        else:
            unstarted.append(
                {"position": position, "seed": scenario.seed, "condition": scenario.condition}
            )

    completed = sum(1 for record in records_results if record["status"] == "completed")
    failed = sum(1 for record in records_results if record["status"] != "completed")
    planned = len(scenarios)
    if stop_reason is not None:
        status = "failed"
    elif completed == planned and not unstarted:
        status = "completed"
    else:
        status = "incomplete"
    exit_code = 0 if status == "completed" else 1
    finished_utc = _utc_now()
    wall_time_s = round(_elapsed(started_perf), 3)
    free_after = _free_disk(destination)
    counts = {
        "planned": planned,
        "started": len(records_results),
        "completed": completed,
        "failed": failed,
        "unstarted": len(unstarted),
    }
    finalization_error: str | None = None
    try:
        _append_event(
            events_path,
            {
                "schema": SCHEMA_EVENT,
                "event": "pass_end",
                "task": TASK,
                "attempt_id": attempt_id,
                "status": status,
                "counts": counts,
                "finished_utc": finished_utc,
            },
        )
    except StorageFailure as exc:
        finalization_error = f"failed to append pass_end event: {exc}"
        status = "failed"
        exit_code = 1
        if stop_reason is None:
            stop_reason = finalization_error

    pass_files: list[dict[str, Any]] = []
    for name in ("preflight.json", "attempt.json", "events.jsonl"):
        path = destination / name
        if path.is_file():
            data = path.read_bytes()
            pass_files.append({"path": name, "bytes": len(data), "sha256": _sha256(data)})
    written_bytes = _directory_bytes(destination)
    summary = {
        "schema": SCHEMA_PASS,
        "task": TASK,
        "attempt_id": attempt_id,
        "status": status,
        "exit_code": exit_code,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "counts": counts,
        "records": records_results,
        "unstarted": unstarted,
        "stop_reason": stop_reason,
        "finalization_error": finalization_error,
        "files_before_summary": pass_files,
        "resources": {
            "wall_time_s": wall_time_s,
            "free_disk_bytes_before": free_before,
            "free_disk_bytes_after": free_after,
            "existing_pilot_artifacts_bytes_before": existing_pilot_bytes,
            "written_bytes_before_summary": written_bytes,
            "pass_byte_limit": MAX_PASS_BYTES,
            "overall_pilot_byte_limit": MAX_OVERALL_PILOT_BYTES,
            "record_budget_reserve_bytes": RECORD_BUDGET_RESERVE_BYTES,
            "closeout_reserve_bytes": CLOSEOUT_RESERVE_BYTES,
            "peak_working_set_bytes": _peak_working_set(),
            "disk_headroom_bytes": DISK_HEADROOM_BYTES,
            "notes": "Budget checks reserve next-record and closeout allowances against actual destination bytes including metadata, free disk and both caps; written bytes and file hashes are finalized before pass_result.json; storage budgets are decimal bytes; peak working set is parent-only via Windows GetProcessMemoryInfo.",
        },
    }
    try:
        _write_new(destination / "pass_result.json", _strict_pretty(summary))
    except OSError as exc:
        print(f"failed to write pass_result.json: {type(exc).__name__}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "destination": str(destination),
                "attempt_id": attempt_id,
                "status": status,
                "exit_code": exit_code,
                "counts": counts,
                "stop_reason": stop_reason,
            },
            allow_nan=False,
            sort_keys=True,
        )
    )
    return exit_code

def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print("usage: main([<fresh-destination>, <vision-python>])", file=sys.stderr)
        return 2
    destination = Path(args[0])
    if destination.exists():
        print(f"refusing to overwrite existing destination: {destination}", file=sys.stderr)
        return 2
    try:
        destination.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"refusing to overwrite existing destination: {destination}", file=sys.stderr)
        return 2
    started_utc = _utc_now()
    started_perf = time.perf_counter()
    try:
        preflight_data = preflight(ROOT, Path(args[1]))
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        try:
            _write_new(
                destination / "preflight.json",
                _strict_pretty(
                    {
                        "schema": SCHEMA_PREFLIGHT,
                        "task": TASK,
                        "status": "failed",
                        "error": reason,
                        "utc": started_utc,
                    }
                ),
            )
        except OSError:
            pass
        scenarios_plan = pilot_scenarios()
        unstarted = [
            {"position": position, "seed": scenario.seed, "condition": scenario.condition}
            for position, scenario in enumerate(scenarios_plan)
        ]
        summary = {
            "schema": SCHEMA_PASS,
            "task": TASK,
            "attempt_id": f"{destination.resolve().name}@{started_utc}",
            "status": "failed",
            "exit_code": 1,
            "started_utc": started_utc,
            "finished_utc": _utc_now(),
            "counts": {
                "planned": len(scenarios_plan),
                "started": 0,
                "completed": 0,
                "failed": 0,
                "unstarted": len(unstarted),
            },
            "records": [],
            "unstarted": unstarted,
            "stop_reason": f"preflight failure: {reason}",
            "files_before_summary": [],
            "resources": {
                "wall_time_s": round(_elapsed(started_perf), 3),
                "free_disk_bytes_before": _free_disk(destination),
                "free_disk_bytes_after": _free_disk(destination),
                "written_bytes_before_summary": _directory_bytes(destination),
                "peak_working_set_bytes": _peak_working_set(),
                "notes": "Preflight failed before any record start or inference.",
            },
        }
        try:
            _write_new(destination / "pass_result.json", _strict_pretty(summary))
        except OSError:
            pass
        print(
            json.dumps(
                {
                    "destination": str(destination),
                    "status": "failed",
                    "exit_code": 1,
                    "stop_reason": summary["stop_reason"],
                    "counts": summary["counts"],
                },
                allow_nan=False,
                sort_keys=True,
            )
        )
        return 1

    attempt_id = f"{destination.resolve().name}@{started_utc}"
    attempt = {
        "schema": SCHEMA_ATTEMPT,
        "task": TASK,
        "attempt_id": attempt_id,
        "started_utc": started_utc,
        "destination": str(destination.resolve()),
        "provenance": preflight_data["provenance"],
    }
    try:
        _write_new(
            destination / "preflight.json",
            _strict_pretty(
                {
                    "schema": SCHEMA_PREFLIGHT,
                    "task": TASK,
                    "status": "passed",
                    "utc": started_utc,
                    "checks": preflight_data["checks"],
                    "provenance": preflight_data["provenance"],
                }
            ),
        )
        _write_new(destination / "attempt.json", _strict_pretty(attempt))
    except OSError as exc:
        reason = f"storage failure before pass start: {type(exc).__name__}"
        scenarios_plan = pilot_scenarios()
        summary = {
            "schema": SCHEMA_PASS,
            "task": TASK,
            "attempt_id": attempt_id,
            "status": "failed",
            "exit_code": 1,
            "started_utc": started_utc,
            "finished_utc": _utc_now(),
            "counts": {
                "planned": len(scenarios_plan),
                "started": 0,
                "completed": 0,
                "failed": 0,
                "unstarted": len(scenarios_plan),
            },
            "records": [],
            "unstarted": [
                {"position": position, "seed": scenario.seed, "condition": scenario.condition}
                for position, scenario in enumerate(scenarios_plan)
            ],
            "stop_reason": reason,
            "files_before_summary": [],
            "resources": {
                "wall_time_s": round(_elapsed(started_perf), 3),
                "free_disk_bytes_before": _free_disk(destination),
                "free_disk_bytes_after": _free_disk(destination),
                "written_bytes_before_summary": _directory_bytes(destination),
                "peak_working_set_bytes": _peak_working_set(),
                "notes": "Storage failure before pass start.",
            },
        }
        try:
            _write_new(destination / "pass_result.json", _strict_pretty(summary))
        except OSError:
            pass
        print(
            json.dumps(
                {
                    "destination": str(destination),
                    "status": "failed",
                    "exit_code": 1,
                    "stop_reason": reason,
                    "counts": summary["counts"],
                },
                allow_nan=False,
                sort_keys=True,
            )
        )
        return 1
    return _run_pass(
        destination,
        Path(args[1]).resolve(),
        preflight_data,
        attempt_id=attempt_id,
        started_utc=started_utc,
        started_perf=started_perf,
    )
