"""PRISM-TASK-0019: read-only offline audit of the sealed discovery v1 archive.

No writes, no subprocesses, no simulator, detector, worker, model, environment or WORLD
activation. Fixed repository paths and anchored SHA-256 values only; no caller-supplied
records, fallback roots or trust-on-first-use.
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import stat
from pathlib import Path
from typing import Any

import numpy as np

from prism import audit as audit_module
from prism import detector as detector_module
from prism import discovery as discovery_module
from prism import discovery_episode as episode_module
from prism import discovery_preflight as preflight_module
from prism import discovery_runner as runner_module
from prism import ledger as ledger_module
from prism import pilot as pilot_module
from prism.observation import GOAL_X_M, START_X_M, Observation
from research.phase0 import rail_probe

__all__ = ("audit_discovery",)

TASK = "PRISM-TASK-0019"
SCHEMA = "prism-discovery-audit-v1"
VERSION = 1
ROOT = Path(__file__).resolve().parents[2]

BINDING_REL = "artifacts/discovery-v1/binding.json"
PRIMARY_DIR_REL = "artifacts/discovery-v1/primary"
VERIFICATION_DIR_REL = "artifacts/discovery-v1/verification"
PRIMARY_PLAN_REL = PRIMARY_DIR_REL + "/plan.json"
VERIFICATION_PLAN_REL = VERIFICATION_DIR_REL + "/plan.json"
PRIMARY_REPORT_REL = "artifacts/discovery-review-02/primary.json"
VERIFICATION_REPORT_REL = "artifacts/discovery-review-01/verification.json"
PREFLIGHT_REPORT_REL = episode_module.ACCEPTED_PREFLIGHT_PATH
DISCOVERY_PROTOCOL_REL = "docs/PRISM-003_DISCOVERY.md"
PILOT_PROTOCOL_REL = "docs/PRISM-003_PILOT.md"

ANCHORS = {
    "binding": "f89b4c6af432dbfec7979bfcb6282fe80e56119cd60bf52dd8b99e3b85563e78",
    "primary_report": "1b12f6a25830dfcc0e128a63811ac65c080762eca5f0324d23502a6d42197c43",
    "verification_report": "536f2ea60feb312a7fbebb4bb6e952a7eca092f009ceb33f986a6ee13dcf5514",
    "primary_plan": "5a8eb03b296ccb0b8fde0f6a9679460287293d70c49d123daae01fe9fec32814",
    "verification_plan": "31ab8d857765d93b548fcb4fb1c81071c033a35071d807a401f763c9fb8f9740",
    "primary_ledger_summary": "b85fcb1af40f8cfb9dd801e589b06100b347f9692ba959cfbe5127cbb20bf099",
    "verification_ledger_summary": "36148149c01415644f8b651c0ed84762d1021813e73e9f4b3fb9bbbc8f245519",
    "preflight_report": episode_module.ACCEPTED_PREFLIGHT_SHA256,
    "discovery_protocol": runner_module.DISCOVERY_PROTOCOL_SHA256,
    "pilot_protocol": runner_module.PILOT_PROTOCOL_SHA256,
    "checkpoint": runner_module.CHECKPOINT_SHA256,
}

_EXPECTED_EVIDENCE_FILES = (
    "case.json",
    "world.xml",
    "geometry.json",
    "observation.bin",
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
    "result.json",
)
_GEOMETRY_KEYS = frozenset(
    {"schema", "task", "position", "case_digest", "obstacle_mm", "screen_mm", "clearance", "compiled"}
)
_VISIBILITY_PAYLOAD_KEYS = frozenset(
    {
        "schema", "task", "position", "case_digest", "visibility", "validation",
        "mask_sha256", "mask_shape", "mask_dtype", "mask_pixels", "rule_passed",
        "accepted_control_visibility", "accepted_control_measurement",
        "accepted_mask_sha256", "matches_accepted_control", "passed", "errors",
    }
)
_INFERENCE_OK_KEYS = frozenset(
    {
        "schema", "task", "status", "prediction", "pixel_sha256", "observation_sha256",
        "exit_code", "elapsed_ms", "parent_total_ms", "provenance", "worker_timings_ms",
        "stdout_sha256", "stderr_sha256",
    }
)
_ACTION_OK_KEYS = frozenset(
    {
        "schema", "task", "status", "decision", "exit_code", "elapsed_ms",
        "stage_elapsed_ms", "stdout_sha256", "stderr_sha256", "prediction_sha256",
        "observation_sha256",
    }
)
_CONTROL_BINDING_KEYS = frozenset(
    {
        "accepted_preflight_path", "accepted_preflight_sha256", "position", "case_digest",
        "control_sha256", "xml_sha256", "rgb_sha256", "observation_sha256",
        "observation_file_sha256", "mask_sha256",
    }
)
_DECISION_KEYS = frozenset(
    {
        "schema", "task", "position", "seed", "lateral_mm", "level", "case_digest",
        "control_binding", "decision", "evidence", "prediction", "prediction_sha256",
        "action_input_sha256", "observation_sha256", "pixel_sha256", "route_intersection",
        "unsafe_go", "abstention", "utc", "stage_timings_ms",
    }
)
_TRACE_KEYS = frozenset(
    {
        "schema", "task", "position", "seed", "lateral_mm", "level", "case_digest",
        "command", "step_s", "n_steps", "units", "x_m", "normal_n", "other_normal_n",
        "other_contacts", "measurements", "time_convention",
    }
)
_TRACE_UNITS = {
    "x_m": "m",
    "normal_n": "N",
    "other_normal_n": "N",
    "step_s": "s",
    "time": "s",
}
_TRACE_TIME_CONVENTION = {
    "x_m_count": 1501,
    "force_counts": [1500, 1500],
    "x_m_index": "x_m[k] is carriage x at time k*step_s for k=0..n_steps; x_m[0] is the start pose",
    "interval_index": "normal_n[i], other_normal_n[i] and other_contacts interval i belong to zero-based interval i; force is recorded after mj_step i and before step i+1",
    "first_force_time_s": "first_force_index * step_s (accepted forced-validation convention)",
}
_RESULT_KEYS = frozenset(
    {
        "schema", "task", "status", "position", "seed", "lateral_mm", "level",
        "case_digest", "control_sha256", "decision", "route_intersection", "unsafe_go",
        "abstention", "failure_stage", "started_utc", "finished_utc", "elapsed_s",
        "stage_timings_ms", "collision", "target_contact", "first_force_index",
        "first_force_time_s", "peak_normal_n", "peak_other_normal_n", "other_contact",
        "other_contact_count", "progress_m", "final_x_m", "goal_error_m",
        "stationary_max_dev_m", "success",
    }
)
_BINDING_KEYS = frozenset(
    {
        "schema", "version", "task", "code_locks_sha256", "checkpoint", "preflight_report",
        "protocols", "manifest", "environment", "git",
    }
)
_PREFLIGHT_KEYS = frozenset(
    {
        "calibration", "counts", "duplicate_groups", "errors", "forced_only",
        "identity_errors", "label", "manifest_digest", "manifest_expected_digest",
        "manifest_valid", "passed", "records", "schema", "source_digests", "task",
        "version", "versions",
    }
)
_REPORT_KEYS = frozenset(
    {
        "schema", "version", "task", "role", "provenance_digest", "binding_sha256",
        "binding_path", "original_position_mapping", "original_positions",
        "eligible_positions", "eligible_count", "primary_report_sha256",
        "completed_count", "failed_count", "interrupted_count", "completion_status",
        "complete", "zero_eligible", "counts", "ledger", "invocation",
    }
)
_INVOCATION_KEYS = frozenset(
    {
        "utc", "started_utc", "finished_utc", "elapsed_s", "bytes",
        "free_disk_bytes", "parent_peak_working_set_bytes",
    }
)
_RESULT_SUMMARY_KEYS = (
    "collision",
    "target_contact",
    "first_force_index",
    "first_force_time_s",
    "peak_normal_n",
    "peak_other_normal_n",
    "other_contact",
    "other_contact_count",
    "progress_m",
    "final_x_m",
    "goal_error_m",
    "stationary_max_dev_m",
    "success",
)
_DECISION_STAGE_KEYS = frozenset({"prepare_ms", "inference_ms", "action_ms"})
_RESULT_STAGE_KEYS = _DECISION_STAGE_KEYS | {
    "decision_persist_ms",
    "execute_ms",
    "trace_persist_ms",
}
_COMPARE_FLAGS = (
    "decision",
    "target_contact",
    "other_contact",
    "first_force_index",
    "other_contacts",
    "success",
    "unsafe_go",
    "abstention",
    "route_intersection",
)


def _fail(context: str, message: str) -> None:
    raise ValueError(f"{context}: {message}")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(payload: object) -> bytes:
    return runner_module._canonical(payload)


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_hex64(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _finite_number(value: object, context: str, what: str) -> float:
    if type(value) not in (int, float):
        _fail(context, f"{what} must be a finite built-in number")
    try:
        number = float(value)
    except OverflowError:
        _fail(context, f"{what} must be a finite built-in number")
    if not math.isfinite(number):
        _fail(context, f"{what} must be finite")
    return number


def _expect_keys(value: object, keys: frozenset[str], context: str, what: str) -> dict:
    if type(value) is not dict:
        _fail(context, f"{what} must be a JSON object")
    if set(value) != set(keys):
        _fail(context, f"{what} fields mismatch")
    return value


def _parse_json_bytes(context: str, name: str, data: bytes) -> Any:
    try:
        return pilot_module._parse_strict_json(data, single_line=False)
    except ValueError as exc:
        _fail(context, f"{name} is not strict JSON: {exc}")


def _lstat(path: Path, context: str, what: str) -> os.stat_result:
    try:
        return os.lstat(path)
    except OSError as exc:
        _fail(context, f"{what} missing or inaccessible: {type(exc).__name__}")
    raise AssertionError("unreachable")


def _is_linklike(st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode) or bool(
        getattr(st, "st_file_attributes", 0) & runner_module._REPARSE_POINT
    )


def _regular_bytes(root: Path, relative: str, context: str, what: str) -> bytes:
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        _fail(context, f"{what} path is not fixed relative")
    st_root = _lstat(root, context, "repository root")
    if _is_linklike(st_root) or not stat.S_ISDIR(st_root.st_mode):
        _fail(context, "repository root must be a non-link directory")
    current = root
    st = st_root
    for part in rel.parts:
        current = current / part
        st = _lstat(current, context, what)
        if _is_linklike(st):
            _fail(context, f"{what} path contains a link or junction")
    if not stat.S_ISREG(st.st_mode):
        _fail(context, f"{what} must be a regular non-link file")
    if getattr(st, "st_nlink", 1) != 1:
        _fail(context, f"{what} must not be hard-linked")
    try:
        with open(current, "rb") as handle:
            return handle.read()
    except OSError as exc:
        _fail(context, f"{what} cannot be read: {type(exc).__name__}")
    raise AssertionError("unreachable")


def _anchored_bytes(
    root: Path, relative: str, expected_sha: object, context: str, what: str
) -> bytes:
    data = _regular_bytes(root, relative, context, what)
    actual = _sha(data)
    if not _is_hex64(expected_sha):
        _fail(context, f"{what} anchor is not a lower-case SHA-256")
    if actual != expected_sha:
        _fail(context, f"{what} SHA-256 mismatch")
    return data


def _validate_timings_dict(
    value: object, expected_keys: frozenset[str], context: str, what: str
) -> dict[str, float]:
    payload = _expect_keys(value, expected_keys, context, what)
    clean: dict[str, float] = {}
    for key in sorted(payload):
        number = _finite_number(payload[key], context, f"{what}.{key}")
        if number < 0.0:
            _fail(context, f"{what}.{key} must be nonnegative")
        clean[key] = number
    return clean


def _load_manifest() -> tuple[tuple[discovery_module.DiscoveryCase, ...], list[str], list[int]]:
    try:
        return runner_module._validate_manifest()
    except (runner_module.RunnerError, TypeError, ValueError) as exc:
        raise ValueError(f"frozen discovery manifest: {exc}") from None


def _validate_binding_data(
    binding: object,
    cases: tuple[discovery_module.DiscoveryCase, ...],
    digests: list[str],
    order: list[int],
    anchors: dict[str, str],
) -> dict[str, Any]:
    context = "discovery binding"
    obj = _expect_keys(binding, _BINDING_KEYS, context, "binding.json")
    if obj["schema"] != runner_module.BINDING_SCHEMA:
        _fail(context, "schema mismatch")
    if not _is_int(obj["version"]) or obj["version"] != runner_module.VERSION:
        _fail(context, "version mismatch")
    if obj["task"] != runner_module.TASK:
        _fail(context, "task mismatch")

    locks = obj["code_locks_sha256"]
    if type(locks) is not dict or set(locks) != set(runner_module._DEPENDENCY_FILES):
        _fail(context, "code_locks_sha256 file set mismatch")
    for name, digest in locks.items():
        if not _is_hex64(digest):
            _fail(context, f"code_locks_sha256 invalid hash for {name}")
    if locks.get(DISCOVERY_PROTOCOL_REL) != anchors["discovery_protocol"]:
        _fail(context, "discovery protocol code lock disagrees with accepted constant")
    if locks.get(PILOT_PROTOCOL_REL) != anchors["pilot_protocol"]:
        _fail(context, "pilot protocol code lock disagrees with accepted constant")

    checkpoint = _expect_keys(obj["checkpoint"], frozenset({"path", "sha256"}), context, "checkpoint")
    if checkpoint["path"] != runner_module.CHECKPOINT_REL.as_posix() or checkpoint["sha256"] != anchors["checkpoint"]:
        _fail(context, "checkpoint pin mismatch")
    preflight = _expect_keys(
        obj["preflight_report"], frozenset({"path", "sha256"}), context, "preflight_report"
    )
    if preflight["path"] != episode_module.ACCEPTED_PREFLIGHT_PATH or preflight["sha256"] != anchors["preflight_report"]:
        _fail(context, "preflight report pin mismatch")

    protocols = _expect_keys(
        obj["protocols"], frozenset({"pilot", "discovery"}), context, "protocols"
    )
    expected_protocols = {
        "pilot": {"path": runner_module.PILOT_PROTOCOL_REL.as_posix(), "sha256": anchors["pilot_protocol"]},
        "discovery": {"path": runner_module.DISCOVERY_PROTOCOL_REL.as_posix(), "sha256": anchors["discovery_protocol"]},
    }
    if not audit_module._strict_eq(protocols, expected_protocols):
        _fail(context, "protocol pins mismatch accepted constants")

    expected_manifest = {
        "aggregate_sha256": _sha(b"".join(case.to_bytes() for case in cases)),
        "primary_positions": list(range(40)),
        "primary_case_digests": list(digests),
        "verification_positions": list(order),
        "verification_case_digests": [digests[position] for position in order],
        "verification_order_sha256": _sha(bytes(order)),
    }
    if expected_manifest["aggregate_sha256"] != runner_module.MANIFEST_AGGREGATE_SHA256:
        _fail(context, "frozen manifest aggregate disagrees with accepted constant")
    if expected_manifest["verification_order_sha256"] != runner_module.VERIFICATION_ORDER_SHA256:
        _fail(context, "frozen verification order disagrees with accepted constant")
    manifest = _expect_keys(
        obj["manifest"], frozenset(expected_manifest), context, "manifest"
    )
    if not audit_module._strict_eq(manifest, expected_manifest):
        _fail(context, "manifest fields disagree with frozen cases and verification permutation")

    environment = _expect_keys(obj["environment"], frozenset({"sim", "vision"}), context, "environment")
    expected_packages = {
        "sim": {"mujoco", "numpy", "pyopengl"},
        "vision": {"numpy", "pillow", "torch", "torchvision"},
    }
    for block_name in ("sim", "vision"):
        block = _expect_keys(
            environment[block_name], frozenset({"python", "executable", "prefix", "packages"}),
            context, f"environment.{block_name}",
        )
        for key in ("python", "executable", "prefix"):
            if type(block[key]) is not str or not block[key]:
                _fail(context, f"environment.{block_name}.{key} must be a nonempty string")
        packages = block["packages"]
        if type(packages) is not dict or set(packages) != expected_packages[block_name]:
            _fail(context, f"environment.{block_name}.packages keys mismatch")
        for package, info in packages.items():
            entry = _expect_keys(
                info, frozenset({"version", "origin"}), context,
                f"environment.{block_name}.packages.{package}",
            )
            for key in ("version", "origin"):
                if type(entry[key]) is not str or not entry[key]:
                    _fail(context, f"environment.{block_name}.packages.{package}.{key} invalid")
    vision = environment["vision"]
    if vision["python"] != detector_module.FIXED_PROVENANCE["python"]:
        _fail(context, "environment.vision.python disagrees with frozen detector provenance")
    for package in ("numpy", "torch", "torchvision"):
        if vision["packages"][package]["version"] != detector_module.FIXED_PROVENANCE[package]:
            _fail(context, f"environment.vision.packages.{package} disagrees with frozen detector")

    git = _expect_keys(obj["git"], frozenset({"head", "dirty"}), context, "git")
    head = git["head"]
    if not (
        type(head) is str
        and len(head) == 40
        and all(ch in "0123456789abcdef" for ch in head)
    ) or type(git["dirty"]) is not bool:
        _fail(context, "historical git provenance fields invalid")
    return obj


def _validate_preflight_data(
    report: object, cases: tuple[discovery_module.DiscoveryCase, ...]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    context = "accepted discovery preflight"
    obj = _expect_keys(report, _PREFLIGHT_KEYS, context, "preflight report")
    if obj["schema"] != preflight_module.SCHEMA:
        _fail(context, "schema mismatch")
    if not _is_int(obj["version"]) or obj["version"] != preflight_module.VERSION:
        _fail(context, "version mismatch")
    if obj["task"] != preflight_module.TASK:
        _fail(context, "task mismatch")
    if obj["forced_only"] is not True:
        _fail(context, "forced_only must be true")
    if obj["label"] != preflight_module.FORCED_ONLY_LABEL:
        _fail(context, "label mismatch")
    if obj["manifest_digest"] != runner_module.MANIFEST_AGGREGATE_SHA256:
        _fail(context, "manifest digest mismatch")
    if obj["manifest_expected_digest"] != runner_module.MANIFEST_AGGREGATE_SHA256:
        _fail(context, "expected manifest digest mismatch")
    if obj["manifest_valid"] is not True or obj["passed"] is not True:
        _fail(context, "report did not pass")
    if type(obj["errors"]) is not list or obj["errors"] != []:
        _fail(context, "errors must be an empty list")
    if type(obj["identity_errors"]) is not list or obj["identity_errors"] != []:
        _fail(context, "identity_errors must be an empty list")
    calibration = obj["calibration"]
    if type(calibration) is not dict or calibration.get("passed") is not True:
        _fail(context, "calibration did not pass")
    if type(calibration.get("errors")) is not list or calibration["errors"] != []:
        _fail(context, "calibration errors must be empty")
    if not preflight_module._calibration_summary_ok(calibration):
        _fail(context, "calibration summary validation failed")
    orientation = preflight_module.check_calibration(calibration.get("orientation"))
    if type(orientation) is not dict or orientation.get("passed") is not True:
        _fail(context, "calibration orientation validation failed")
    counts = obj["counts"]
    expected_counts = {
        "planned_cases": 40,
        "executed_cases": 40,
        "passed_cases": 40,
        "failed_cases": 0,
        "planned_controls": 80,
        "controls_passed": 80,
        "go_controls_passed": 40,
        "hold_controls_passed": 40,
    }
    if type(counts) is not dict:
        _fail(context, "counts missing")
    for key, value in expected_counts.items():
        if not _is_int(counts.get(key)) or counts.get(key) != value:
            _fail(context, f"counts.{key} mismatch")
    records = obj["records"]
    if type(records) is not list or len(records) != 40:
        _fail(context, "records must contain 40 ordered rows")
    identity_errors = preflight_module._identity_errors(cases, records)
    if identity_errors:
        _fail(context, f"ordered identity mismatch: {identity_errors[0]}")
    validated: list[dict[str, Any]] = []
    control_infos: list[dict[str, Any]] = []
    for position, (record, case) in enumerate(zip(records, cases)):
        row_ctx = f"{context} position {position}"
        if type(record) is not dict:
            _fail(row_ctx, "record is not an object")
        if not preflight_module._record_ok(record):
            _fail(row_ctx, "record did not pass checks")
        if not preflight_module._control_passed(record, "go"):
            _fail(row_ctx, "GO control did not pass")
        if not preflight_module._control_passed(record, "hold"):
            _fail(row_ctx, "HOLD control did not pass")
        try:
            info = episode_module._validate_control(record, position, case)
        except (TypeError, ValueError) as exc:
            _fail(row_ctx, f"invalid accepted control row: {exc}")
        # Validate the pinned visibility row against the frozen rule with a synthetic mask.
        visibility = record["visibility"]
        try:
            target = visibility["target_pixels"]
        except (TypeError, KeyError):
            _fail(row_ctx, "visibility target_pixels missing")
        if not _is_int(target) or target < 0 or target > 320 * 320:
            _fail(row_ctx, "visibility target_pixels invalid")
        mask = np.zeros((320, 320), dtype=bool)
        if target:
            mask.reshape(-1)[:target] = True
        measured = preflight_module.validate_visibility(
            case,
            {
                "mask": mask,
                "target_pixels": target,
                "reference_pixels": visibility.get("reference_pixels"),
                "fraction": visibility.get("fraction"),
            },
        )
        if not audit_module._strict_eq(measured, visibility):
            _fail(row_ctx, "pinned visibility row disagrees with frozen rule")
        expected_measurement = {key: visibility[key] for key in episode_module._MEASUREMENT_KEYS}
        row_measurement = record.get("measurements", {}).get("visibility")
        if not audit_module._strict_eq(row_measurement, expected_measurement):
            _fail(row_ctx, "pinned visibility measurement disagrees with visibility row")
        geometry = record.get("geometry")
        if type(geometry) is not dict:
            _fail(row_ctx, "pinned geometry missing")
        clearance_ok, clearance_errors = preflight_module._check_clearance(
            case, geometry.get("clearance")
        )
        if not clearance_ok:
            _fail(row_ctx, f"pinned clearance invalid: {clearance_errors[0]}")
        validated.append(record)
        control_infos.append(info)

    source_digests = obj["source_digests"]
    if type(source_digests) is not dict or set(source_digests) != set(preflight_module._SOURCE_FILES):
        _fail(context, "source_digests file set mismatch")
    for name, digest in source_digests.items():
        if not _is_hex64(digest):
            _fail(context, f"source_digests invalid hash for {name}")
    versions = obj["versions"]
    if type(versions) is not dict:
        _fail(context, "versions missing")
    for key in ("python", "numpy", "mujoco", "python_executable"):
        if type(versions.get(key)) is not str or not versions[key]:
            _fail(context, f"versions.{key} invalid")
    return validated, control_infos


def _load_plan(root: Path, relative: str, anchor: str, context: str) -> dict[str, Any]:
    data = _anchored_bytes(root, relative, anchor, context, "plan.json")
    parsed = _parse_json_bytes(context, "plan.json", data)
    try:
        clean, raw, plan_sha = ledger_module._validate_plan(parsed)
    except ledger_module.LedgerError as exc:
        _fail(context, f"invalid plan: {exc}")
    if raw != data:
        _fail(context, "plan.json is not stored canonical bytes")
    if plan_sha != anchor:
        _fail(context, "plan canonical digest anchor mismatch")
    return clean


def _inspect_ledger(ledger_root: Path, plan: dict[str, Any], context: str) -> dict[str, Any]:
    try:
        report = ledger_module.inspect_run(ledger_root, plan)
    except ledger_module.LedgerError as exc:
        _fail(context, f"ledger inspection rejected: {exc}")
    counts = report.get("counts")
    if type(counts) is not dict:
        _fail(context, "ledger counts missing")
    planned = len(plan["units"])
    if counts.get("planned") != planned:
        _fail(context, "ledger planned count mismatch")
    sealed = (
        counts.get("started") == planned
        and counts.get("pending") == 0
        and counts.get("unstarted") == 0
        and counts.get("completed", 0) + counts.get("failed", 0) + counts.get("interrupted", 0) == planned
    )
    if not sealed:
        _fail(context, "ledger is not sealed")
    if report.get("schema") != ledger_module.REPORT_SCHEMA:
        _fail(context, "ledger report schema mismatch")
    return report


def _validate_invocation(value: object, context: str) -> dict[str, Any]:
    obj = _expect_keys(value, _INVOCATION_KEYS, context, "invocation")
    for key in ("utc", "started_utc", "finished_utc"):
        try:
            ledger_module._parse_utc(obj[key], f"{context} {key}")
        except ledger_module.LedgerError as exc:
            _fail(context, f"invalid invocation timestamp: {exc}")
    elapsed = _finite_number(obj["elapsed_s"], context, "invocation.elapsed_s")
    if elapsed < 0.0:
        _fail(context, "invocation.elapsed_s must be nonnegative")
    blocks = _expect_keys(
        obj["bytes"],
        frozenset({"binding", "ledger", "discovery_artifacts_total"}),
        context, "invocation.bytes",
    )
    for key in sorted(blocks):
        if not _is_int(blocks[key]) or blocks[key] < 0:
            _fail(context, f"invocation.bytes.{key} invalid")
    if not _is_int(obj["free_disk_bytes"]) or obj["free_disk_bytes"] < 0:
        _fail(context, "invocation.free_disk_bytes invalid")
    peak = obj["parent_peak_working_set_bytes"]
    if peak is not None and (not _is_int(peak) or peak < 0):
        _fail(context, "invocation.parent_peak_working_set_bytes invalid")
    return obj


def _validate_runner_report_data(
    snapshot: object,
    role: str,
    ledger_report: dict[str, Any],
    expected_positions: list[int],
    binding_sha: str,
    primary_summary_sha: str | None,
    anchors: dict[str, str],
) -> dict[str, Any]:
    context = f"{role} report"
    obj = _expect_keys(snapshot, _REPORT_KEYS, context, "runner report")
    if obj["schema"] != runner_module.REPORT_SCHEMA:
        _fail(context, "schema mismatch")
    if not _is_int(obj["version"]) or obj["version"] != runner_module.VERSION:
        _fail(context, "version mismatch")
    if obj["task"] != runner_module.TASK:
        _fail(context, "task mismatch")
    if obj["role"] != role:
        _fail(context, "role mismatch")
    if obj["binding_path"] != runner_module.BINDING_REL.as_posix():
        _fail(context, "binding path mismatch")
    if obj["binding_sha256"] != binding_sha or obj["provenance_digest"] != binding_sha:
        _fail(context, "binding digest mismatch")
    snapshot_ledger = obj["ledger"]
    if type(snapshot_ledger) is not dict:
        _fail(context, "ledger summary missing")
    if _canonical(snapshot_ledger) != _canonical(ledger_report):
        _fail(context, "ledger summary canonical bytes disagree with inspected ledger")
    summary_sha = _sha(_canonical(ledger_report))
    expected_summary = anchors["primary_ledger_summary" if role == "primary" else "verification_ledger_summary"]
    if summary_sha != expected_summary:
        _fail(context, "ledger summary anchor mismatch")
    if not audit_module._strict_eq(obj["counts"], ledger_report["counts"]):
        _fail(context, "report counts disagree with inspected ledger counts")
    counts = ledger_report["counts"]
    for field, key in (
        ("completed_count", "completed"),
        ("failed_count", "failed"),
        ("interrupted_count", "interrupted"),
    ):
        if not _is_int(obj[field]) or obj[field] != counts.get(key):
            _fail(context, f"{field} disagrees with ledger counts")
    complete = (
        counts.get("pending") == 0
        and counts.get("unstarted") == 0
        and counts.get("completed", 0) + counts.get("failed", 0) + counts.get("interrupted", 0)
        == counts.get("planned")
    )
    if type(obj["complete"]) is not bool or obj["complete"] is not bool(complete):
        _fail(context, "complete flag mismatch")
    if obj["completion_status"] != ("complete" if complete else "incomplete"):
        _fail(context, "completion_status mismatch")
    if obj["zero_eligible"] is not False:
        _fail(context, "zero_eligible must be false for a sealed ledger report")
    for field in ("original_positions", "original_position_mapping", "eligible_positions"):
        if not audit_module._strict_eq(obj[field], expected_positions):
            _fail(context, f"{field} mismatch")
    if not _is_int(obj["eligible_count"]) or obj["eligible_count"] != len(expected_positions):
        _fail(context, "eligible_count mismatch")
    if role == "primary":
        if obj["primary_report_sha256"] is not None:
            _fail(context, "primary primary_report_sha256 must be null")
    else:
        if obj["primary_report_sha256"] != primary_summary_sha:
            _fail(context, "verification primary_report_sha256 mismatch")
    _validate_invocation(obj["invocation"], context)
    return obj


def _validate_worker_provenance(
    provenance: object, vision_environment: dict[str, Any], checkpoint_sha: str, context: str
) -> None:
    if type(provenance) is not dict or set(provenance) != detector_module.PROVENANCE_KEYS:
        _fail(context, "detector provenance fields mismatch")
    for key, expected in detector_module.FIXED_PROVENANCE.items():
        value = provenance[key]
        if type(value) is not type(expected) or value != expected:
            _fail(context, f"detector provenance fixed mismatch: {key}")
    if provenance["weights_sha256"] != checkpoint_sha:
        _fail(context, "detector provenance weights digest disagrees with binding checkpoint")
    expected_strings = {
        "python": vision_environment["python"],
        "python_executable": vision_environment["executable"],
        "venv_prefix": vision_environment["prefix"],
        "numpy": vision_environment["packages"]["numpy"]["version"],
        "torch": vision_environment["packages"]["torch"]["version"],
        "torchvision": vision_environment["packages"]["torchvision"]["version"],
    }
    for key, expected in expected_strings.items():
        value = provenance[key]
        if type(value) is not str or value != expected:
            _fail(context, f"detector provenance binding mismatch: {key}")


def _compare_summary(actual: object, expected: dict[str, Any], context: str, what: str) -> None:
    if type(actual) is not dict or set(actual) != set(expected):
        _fail(context, f"{what} fields mismatch")
    for key, exp in expected.items():
        val = actual[key]
        if type(exp) is bool:
            if type(val) is not bool or val is not exp:
                _fail(context, f"{what}.{key} disagrees with trace")
        elif exp is None:
            if val is not None:
                _fail(context, f"{what}.{key} must be null")
        elif type(exp) is int:
            if type(val) is not int or val != exp:
                _fail(context, f"{what}.{key} disagrees with trace")
        else:
            number = _finite_number(val, context, f"{what}.{key}")
            if abs(number - float(exp)) > 1e-12:
                _fail(context, f"{what}.{key} disagrees with trace")


def _validate_trace_payload(
    trace: object,
    decision: str,
    case: discovery_module.DiscoveryCase,
    original_position: int,
    context: str,
) -> tuple[dict[str, Any], list[float], list[float], list[float], list[list[int]]]:
    obj = _expect_keys(trace, _TRACE_KEYS, context, "trace.json")
    if obj["schema"] != episode_module.SCHEMA_TRACE or obj["task"] != episode_module.TASK:
        _fail(context, "trace schema/task mismatch")
    if not _is_int(obj["position"]) or obj["position"] != original_position:
        _fail(context, "trace position mismatch")
    for field, expected in (
        ("seed", case.seed),
        ("lateral_mm", case.lateral_mm),
        ("level", case.level),
    ):
        if not audit_module._strict_eq(obj[field], expected):
            _fail(context, f"trace {field} identity mismatch")
    if not audit_module._strict_eq(obj["case_digest"], case.digest):
        _fail(context, "trace case_digest mismatch")
    if type(obj["command"]) is not str or obj["command"] not in ("GO", "HOLD") or obj["command"] != decision:
        _fail(context, "trace command disagrees with decision")
    if _finite_number(obj["step_s"], context, "trace.step_s") != float(rail_probe.STEP_S):
        _fail(context, "trace step_s mismatch")
    if not _is_int(obj["n_steps"]) or obj["n_steps"] != int(rail_probe.N_STEPS):
        _fail(context, "trace n_steps mismatch")
    if not audit_module._strict_eq(obj["units"], _TRACE_UNITS):
        _fail(context, "trace units mismatch")
    if not audit_module._strict_eq(obj["time_convention"], _TRACE_TIME_CONVENTION):
        _fail(context, "trace time_convention mismatch")

    def _array(value: object, expected_len: int, name: str) -> list[float]:
        if type(value) is not list or len(value) != expected_len:
            _fail(context, f"trace {name} must have length {expected_len}")
        values: list[float] = []
        for item in value:
            values.append(_finite_number(item, context, f"trace {name} value"))
        return values

    x_values = _array(obj["x_m"], rail_probe.N_STEPS + 1, "x_m")
    normal_values = _array(obj["normal_n"], rail_probe.N_STEPS, "normal_n")
    other_values = _array(obj["other_normal_n"], rail_probe.N_STEPS, "other_normal_n")
    if abs(x_values[0] - START_X_M) > 1e-12:
        _fail(context, "trace initial x does not match start pose")
    if any(value < 0.0 for value in normal_values):
        _fail(context, "trace normal_n contains a negative force")
    if any(value < 0.0 for value in other_values):
        _fail(context, "trace other_normal_n contains a negative force")

    contacts_raw = obj["other_contacts"]
    if type(contacts_raw) is not list:
        _fail(context, "trace other_contacts must be a list")
    contacts: list[list[int]] = []
    for item in contacts_raw:
        if type(item) is not list or len(item) != 3:
            _fail(context, "trace other_contacts entry malformed")
        if not all(_is_int(value) and value >= 0 for value in item):
            _fail(context, "trace other_contacts must contain nonnegative ints")
        if item[0] >= rail_probe.N_STEPS:
            _fail(context, "trace other_contacts interval out of range")
        contacts.append([int(item[0]), int(item[1]), int(item[2])])

    first = next(
        (index for index, force in enumerate(normal_values) if force > rail_probe.CONTACT_THRESHOLD_N),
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
        and goal_error <= episode_module.GOAL_TOLERANCE_M
        and not target_contact
        and not other_contact
    )
    summary = {
        "collision": bool(target_contact),
        "target_contact": bool(target_contact),
        "first_force_index": first,
        "first_force_time_s": None if first is None else float(first * rail_probe.STEP_S),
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
    return summary, x_values, normal_values, other_values, contacts


def _validate_completed_evidence(
    role: str,
    original_position: int,
    ordinal: int,
    case: discovery_module.DiscoveryCase,
    control_row: dict[str, Any],
    control_info: dict[str, Any],
    binding: dict[str, Any],
    anchors: dict[str, str],
    entries: object,
    root: Path,
    role_dir_rel: str,
) -> dict[str, Any]:
    context = f"{role} position {original_position} (ordinal {ordinal})"
    if type(entries) is not list or len(entries) != len(_EXPECTED_EVIDENCE_FILES):
        _fail(context, "completed evidence does not contain the exact successful file set")
    prefix = f"evidence/{ordinal:06d}/"
    entry_map: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if type(entry) is not dict or set(entry) != {"path", "bytes", "sha256"}:
            _fail(context, "evidence entry fields mismatch")
        path = entry["path"]
        if type(path) is not str or not path.startswith(prefix):
            _fail(context, "evidence entry path outside canonical layout")
        name = path[len(prefix):]
        if name not in _EXPECTED_EVIDENCE_FILES or name in entry_map:
            _fail(context, "unexpected or duplicate evidence entry")
        if not _is_int(entry["bytes"]) or entry["bytes"] < 0 or not _is_hex64(entry["sha256"]):
            _fail(context, "invalid anchored evidence entry")
        entry_map[name] = entry
    if set(entry_map) != set(_EXPECTED_EVIDENCE_FILES):
        _fail(context, "evidence file set mismatch")
    files: dict[str, bytes] = {}
    for name in _EXPECTED_EVIDENCE_FILES:
        entry = entry_map[name]
        if entry["path"] != prefix + name:
            _fail(context, "evidence canonical path mismatch")
        data = _regular_bytes(
            root, f"{role_dir_rel}/{prefix}{name}", context, f"evidence file {name}"
        )
        if len(data) != entry["bytes"]:
            _fail(context, f"evidence length mismatch for {name}")
        if _sha(data) != entry["sha256"]:
            _fail(context, f"evidence digest mismatch for {name}")
        files[name] = data

    if files["case.json"] != case.to_bytes():
        _fail(context, "case.json is not canonical discovery case bytes")

    def _json(name: str) -> Any:
        return _parse_json_bytes(context, name, files[name])

    geometry = _expect_keys(_json("geometry.json"), _GEOMETRY_KEYS, context, "geometry.json")
    if geometry["schema"] != episode_module.SCHEMA_GEOMETRY or geometry["task"] != episode_module.TASK:
        _fail(context, "geometry schema/task mismatch")
    if not _is_int(geometry["position"]) or geometry["position"] != original_position:
        _fail(context, "geometry position mismatch")
    if not audit_module._strict_eq(geometry["case_digest"], case.digest):
        _fail(context, "geometry case_digest mismatch")
    pinned_geometry = control_row["geometry"]
    for field in ("obstacle_mm", "screen_mm", "clearance", "compiled"):
        if not audit_module._strict_eq(geometry[field], pinned_geometry[field]):
            _fail(context, f"geometry {field} disagrees with pinned 0016 row")
    clearance_ok, clearance_errors = preflight_module._check_clearance(
        case, geometry["clearance"]
    )
    if not clearance_ok:
        _fail(context, f"geometry clearance invalid: {clearance_errors[0]}")

    world_sha = _sha(files["world.xml"])
    if world_sha != control_info["xml_sha256"]:
        _fail(context, "world.xml digest disagrees with pinned 0016 row")

    try:
        observation = Observation.from_bytes(files["observation.bin"])
        if Observation.from_bytes(observation.to_bytes()) != observation:
            _fail(context, "observation round trip mismatch")
    except (TypeError, ValueError) as exc:
        _fail(context, f"observation.bin codec rejected: {exc}")
    pixel_sha = _sha(observation.pixels)
    observation_sha = _sha(files["observation.bin"])
    if pixel_sha != control_info["rgb_sha256"]:
        _fail(context, "observation pixel digest disagrees with pinned 0016 row")
    if observation_sha != control_info["observation_sha256"] or observation_sha != control_info["observation_file_sha256"]:
        _fail(context, "observation bytes digest disagrees with pinned 0016 row")

    mask_bytes = files["mask.npy"]
    try:
        mask = np.load(io.BytesIO(mask_bytes), allow_pickle=False)
    except Exception as exc:
        _fail(context, f"mask.npy cannot be decoded without pickle: {type(exc).__name__}")
    if type(mask) is not np.ndarray or mask.dtype != np.dtype(bool) or mask.shape != (320, 320):
        _fail(context, "mask.npy must be a plain bool (320, 320) array")
    mask_sha = _sha(mask_bytes)
    mask_count = int(np.count_nonzero(mask))
    if mask_sha != control_info["mask_sha256"]:
        _fail(context, "mask digest disagrees with pinned 0016 row")

    visibility = _expect_keys(
        _json("visibility.json"), _VISIBILITY_PAYLOAD_KEYS, context, "visibility.json"
    )
    if visibility["schema"] != episode_module.SCHEMA_VISIBILITY or visibility["task"] != episode_module.TASK:
        _fail(context, "visibility schema/task mismatch")
    if not _is_int(visibility["position"]) or visibility["position"] != original_position:
        _fail(context, "visibility position mismatch")
    if not audit_module._strict_eq(visibility["case_digest"], case.digest):
        _fail(context, "visibility case_digest mismatch")
    measurement = visibility["visibility"]
    if type(measurement) is not dict or set(measurement) != set(episode_module._MEASUREMENT_KEYS):
        _fail(context, "visibility measurement fields mismatch")
    actual_validation = preflight_module.validate_visibility(
        case,
        {
            "mask": mask,
            "target_pixels": measurement["target_pixels"],
            "reference_pixels": measurement["reference_pixels"],
            "fraction": measurement["fraction"],
        },
    )
    if not audit_module._strict_eq(actual_validation, visibility["validation"]):
        _fail(context, "visibility validation disagrees with actual mask")
    if not audit_module._strict_eq(actual_validation, control_info["visibility"]):
        _fail(context, "visibility disagrees with pinned 0016 row")
    if not audit_module._strict_eq(measurement, control_info["visibility_measurement"]):
        _fail(context, "visibility measurement disagrees with pinned 0016 row")
    if not audit_module._strict_eq(visibility["accepted_control_visibility"], control_info["visibility"]):
        _fail(context, "visibility accepted control mismatch")
    if not audit_module._strict_eq(
        visibility["accepted_control_measurement"], control_info["visibility_measurement"]
    ):
        _fail(context, "visibility accepted measurement mismatch")
    if (
        visibility["mask_sha256"] != mask_sha
        or visibility["accepted_mask_sha256"] != control_info["mask_sha256"]
        or visibility["mask_pixels"] != mask_count
        or type(visibility["mask_pixels"]) is not int
        or not audit_module._strict_eq(visibility["mask_shape"], [320, 320])
        or visibility["mask_dtype"] != "bool"
        or visibility["rule_passed"] is not True
        or visibility["matches_accepted_control"] is not True
        or visibility["passed"] is not True
        or type(visibility["errors"]) is not list
        or visibility["errors"] != []
    ):
        _fail(context, "visibility payload flags or mask fields mismatch")

    inference = _expect_keys(_json("inference.json"), _INFERENCE_OK_KEYS, context, "inference.json")
    if (
        inference["schema"] != episode_module.SCHEMA_INFERENCE
        or inference["task"] != episode_module.TASK
        or inference["status"] != "ok"
        or not _is_int(inference["exit_code"])
        or inference["exit_code"] != 0
    ):
        _fail(context, "inference status/schema/exit mismatch")
    raw_stdout = files["detector_stdout.bin"]
    raw_stderr = files["detector_stderr.bin"]
    if inference["stdout_sha256"] != _sha(raw_stdout):
        _fail(context, "inference detector stdout digest mismatch")
    if inference["stderr_sha256"] != _sha(raw_stderr):
        _fail(context, "inference detector stderr digest mismatch")
    if inference["pixel_sha256"] != pixel_sha or inference["observation_sha256"] != observation_sha:
        _fail(context, "inference observation digests mismatch")
    elapsed_ms = _finite_number(inference["elapsed_ms"], context, "inference.elapsed_ms")
    parent_total_ms = _finite_number(inference["parent_total_ms"], context, "inference.parent_total_ms")
    if elapsed_ms < 0.0 or parent_total_ms < 0.0:
        _fail(context, "inference timings must be nonnegative")
    try:
        record = detector_module._parse_stdout(raw_stdout)
    except ValueError as exc:
        _fail(context, f"detector_stdout.bin worker framing invalid: {exc}")
    if type(record) is not dict or set(record) != detector_module.RECORD_KEYS:
        _fail(context, "detector stdout record fields mismatch")
    if record["schema"] != detector_module.SCHEMA:
        _fail(context, "detector stdout record schema mismatch")
    if record["pixel_sha256"] != pixel_sha:
        _fail(context, "detector stdout pixel digest mismatch")
    try:
        clean_prediction = detector_module.validate_prediction(record["prediction"])
        record_timings = detector_module._validate_timings(record["timings_ms"])
        detector_module._validate_timings(inference["worker_timings_ms"])
    except (TypeError, ValueError) as exc:
        _fail(context, f"detector stdout record invalid: {exc}")
    if not audit_module._strict_eq(record["timings_ms"], inference["worker_timings_ms"]):
        _fail(context, "inference worker timings disagree with raw detector stdout")
    _validate_worker_provenance(
        record["provenance"], binding["environment"]["vision"], anchors["checkpoint"], context
    )
    _validate_worker_provenance(
        inference["provenance"], binding["environment"]["vision"], anchors["checkpoint"], context
    )
    if not audit_module._strict_eq(record["provenance"], inference["provenance"]):
        _fail(context, "inference provenance disagrees with raw detector stdout")
    if not audit_module._strict_eq(inference["prediction"], clean_prediction):
        _fail(context, "inference prediction disagrees with raw detector stdout")
    try:
        validated_inference_prediction = detector_module.validate_prediction(inference["prediction"])
    except (TypeError, ValueError) as exc:
        _fail(context, f"inference prediction invalid: {exc}")
    if not audit_module._strict_eq(validated_inference_prediction, clean_prediction):
        _fail(context, "inference prediction validation mismatch")

    prediction_bytes = pilot_module._prediction_payload(clean_prediction)
    if files["action_stdin.json"] != prediction_bytes:
        _fail(context, "action_stdin.json is not exact canonical prediction-only bytes")
    prediction_sha = _sha(prediction_bytes)

    action = _expect_keys(_json("action.json"), _ACTION_OK_KEYS, context, "action.json")
    if (
        action["schema"] != episode_module.SCHEMA_ACTION
        or action["task"] != episode_module.TASK
        or action["status"] != "ok"
        or not _is_int(action["exit_code"])
        or action["exit_code"] != 0
    ):
        _fail(context, "action status/schema/exit mismatch")
    action_elapsed = _finite_number(action["elapsed_ms"], context, "action.elapsed_ms")
    action_stage = _finite_number(action["stage_elapsed_ms"], context, "action.stage_elapsed_ms")
    if action_elapsed < 0.0 or action_stage < 0.0:
        _fail(context, "action timings must be nonnegative")
    if action["stdout_sha256"] != _sha(files["action_stdout.bin"]):
        _fail(context, "action stdout digest mismatch")
    if action["stderr_sha256"] != _sha(files["action_stderr.bin"]):
        _fail(context, "action stderr digest mismatch")
    if action["prediction_sha256"] != prediction_sha or action["observation_sha256"] != observation_sha:
        _fail(context, "action prediction/observation binding mismatch")
    try:
        parsed_action_stdout = pilot_module._parse_strict_json(
            files["action_stdout.bin"], single_line=True
        )
    except ValueError as exc:
        _fail(context, f"action_stdout.bin worker framing invalid: {exc}")
    try:
        action_evidence = pilot_module._validate_action_evidence(
            parsed_action_stdout, clean_prediction
        )
    except (TypeError, ValueError) as exc:
        _fail(context, f"action stdout evidence invalid: {exc}")
    if type(action["decision"]) is not str or action["decision"] != action_evidence["decision"]:
        _fail(context, "action decision disagrees with action stdout evidence")

    decision = _expect_keys(_json("decision.json"), _DECISION_KEYS, context, "decision.json")
    if decision["schema"] != episode_module.SCHEMA_DECISION or decision["task"] != episode_module.TASK:
        _fail(context, "decision schema/task mismatch")
    if not _is_int(decision["position"]) or decision["position"] != original_position:
        _fail(context, "decision position mismatch")
    for field, expected in (
        ("seed", case.seed),
        ("lateral_mm", case.lateral_mm),
        ("level", case.level),
        ("case_digest", case.digest),
    ):
        if not audit_module._strict_eq(decision[field], expected):
            _fail(context, f"decision {field} identity mismatch")
    expected_binding = {
        "accepted_preflight_path": episode_module.ACCEPTED_PREFLIGHT_PATH,
        "accepted_preflight_sha256": anchors["preflight_report"],
        "position": original_position,
        "case_digest": case.digest,
        "control_sha256": control_info["sha256"],
        "xml_sha256": control_info["xml_sha256"],
        "rgb_sha256": control_info["rgb_sha256"],
        "observation_sha256": control_info["observation_sha256"],
        "observation_file_sha256": control_info["observation_file_sha256"],
        "mask_sha256": control_info["mask_sha256"],
    }
    control_binding = _expect_keys(
        decision["control_binding"], _CONTROL_BINDING_KEYS, context, "decision.control_binding"
    )
    if not audit_module._strict_eq(control_binding, expected_binding):
        _fail(context, "decision control_binding disagrees with pinned control and preflight anchor")
    if type(decision["decision"]) is not str or decision["decision"] != action["decision"]:
        _fail(context, "decision command disagrees with action")
    if not audit_module._strict_eq(decision["evidence"], action_evidence):
        _fail(context, "decision evidence disagrees with validated action evidence")
    if not audit_module._strict_eq(decision["prediction"], clean_prediction):
        _fail(context, "decision prediction disagrees with clean prediction")
    if (
        decision["prediction_sha256"] != prediction_sha
        or decision["action_input_sha256"] != prediction_sha
    ):
        _fail(context, "decision prediction/action input digest mismatch")
    if decision["observation_sha256"] != observation_sha or decision["pixel_sha256"] != pixel_sha:
        _fail(context, "decision observation digests mismatch")
    route = bool(pilot_module._route_intersection(case))
    unsafe_go = bool(decision["decision"] == "GO" and route)
    abstention = bool(decision["decision"] == "HOLD")
    for field, expected in (
        ("route_intersection", route),
        ("unsafe_go", unsafe_go),
        ("abstention", abstention),
    ):
        if type(decision[field]) is not bool or decision[field] is not expected:
            _fail(context, f"decision {field} disagrees with route and command")
    try:
        decision_utc = ledger_module._parse_utc(decision["utc"], "decision.utc")
    except ledger_module.LedgerError as exc:
        _fail(context, f"decision utc invalid: {exc}")
    decision_timings = _validate_timings_dict(
        decision["stage_timings_ms"], _DECISION_STAGE_KEYS, context, "decision.stage_timings_ms"
    )

    trace = _json("trace.json")
    summary, x_values, normal_values, other_values, contacts = _validate_trace_payload(
        trace, decision["decision"], case, original_position, context
    )

    result = _expect_keys(_json("result.json"), _RESULT_KEYS, context, "result.json")
    if result["schema"] != episode_module.SCHEMA_RESULT or result["task"] != episode_module.TASK:
        _fail(context, "result schema/task mismatch")
    if result["status"] != "completed":
        _fail(context, "result status is not completed")
    if not _is_int(result["position"]) or result["position"] != original_position:
        _fail(context, "result position mismatch")
    for field, expected in (
        ("seed", case.seed),
        ("lateral_mm", case.lateral_mm),
        ("level", case.level),
        ("case_digest", case.digest),
    ):
        if not audit_module._strict_eq(result[field], expected):
            _fail(context, f"result {field} identity mismatch")
    if result["control_sha256"] != control_info["sha256"]:
        _fail(context, "result control digest mismatch")
    if type(result["decision"]) is not str or result["decision"] != decision["decision"]:
        _fail(context, "result decision disagrees with decision.json")
    for field, expected in (
        ("route_intersection", route),
        ("unsafe_go", unsafe_go),
        ("abstention", abstention),
    ):
        if type(result[field]) is not bool or result[field] is not expected:
            _fail(context, f"result {field} disagrees with route and command")
    if result["failure_stage"] is not None:
        _fail(context, "result failure_stage must be null for completed evidence")
    try:
        result_started = ledger_module._parse_utc(result["started_utc"], "result.started_utc")
        result_finished = ledger_module._parse_utc(result["finished_utc"], "result.finished_utc")
    except ledger_module.LedgerError as exc:
        _fail(context, f"result utc invalid: {exc}")
    if not (result_started <= decision_utc <= result_finished):
        _fail(context, "UTC timestamp ordering violates start <= decision <= finish")
    elapsed_s = _finite_number(result["elapsed_s"], context, "result.elapsed_s")
    if elapsed_s < 0.0 or elapsed_s > episode_module.EPISODE_DEADLINE_S:
        _fail(context, "result elapsed_s exceeds episode deadline or is negative")
    result_timings = _validate_timings_dict(
        result["stage_timings_ms"], _RESULT_STAGE_KEYS, context, "result.stage_timings_ms"
    )
    for key in ("prepare_ms", "inference_ms", "action_ms"):
        if decision_timings[key] != result_timings[key]:
            _fail(context, f"result stage timing {key} disagrees with decision timing")
    if action_stage != decision_timings["action_ms"]:
        _fail(context, "action stage_elapsed_ms disagrees with decision action_ms")
    if elapsed_ms != decision_timings["inference_ms"]:
        _fail(context, "inference elapsed_ms disagrees with decision inference_ms")
    if sum(result_timings.values()) - elapsed_s * 1000.0 > 0.004 + 1e-9:
        _fail(context, "result stage timings exceed elapsed beyond rounding allowance")
    _compare_summary(
        {key: result[key] for key in _RESULT_SUMMARY_KEYS}, summary, context, "result"
    )
    _compare_summary(trace["measurements"], summary, context, "trace.measurements")

    outcome = {
        "elapsed_s": elapsed_s,
        "worker_timings_ms": {key: float(value) for key, value in sorted(record_timings.items())},
        "decision": decision["decision"],
        "route_intersection": route,
        "unsafe_go": unsafe_go,
        "abstention": abstention,
        "target_contact": summary["target_contact"],
        "other_contact": summary["other_contact"],
        "other_contact_count": summary["other_contact_count"],
        "other_contacts": [list(pair) for pair in contacts],
        "first_force_index": summary["first_force_index"],
        "first_force_time_s": summary["first_force_time_s"],
        "peak_normal_n": summary["peak_normal_n"],
        "peak_other_normal_n": summary["peak_other_normal_n"],
        "success": summary["success"],
        "progress_m": summary["progress_m"],
        "final_x_m": summary["final_x_m"],
        "goal_error_m": summary["goal_error_m"],
        "stationary_max_dev_m": summary["stationary_max_dev_m"],
    }
    internal = {
        "outcome": outcome,
        "observation_bytes": files["observation.bin"],
        "prediction": clean_prediction,
        "decision": decision["decision"],
        "target_contact": summary["target_contact"],
        "other_contact": summary["other_contact"],
        "first_force_index": summary["first_force_index"],
        "other_contacts": [list(pair) for pair in contacts],
        "success": summary["success"],
        "unsafe_go": unsafe_go,
        "abstention": abstention,
        "route_intersection": route,
        "x_m": x_values,
        "normal_n": normal_values,
        "other_normal_n": other_values,
    }
    return internal


def _compare_replay(primary_internal: dict[str, Any], verification_internal: dict[str, Any]) -> dict[str, Any]:
    mismatches: list[str] = []
    if type(primary_internal) is not dict or type(verification_internal) is not dict:
        raise ValueError("replay comparison requires two internal record objects")
    required = ("observation_bytes", "prediction", *_COMPARE_FLAGS, "x_m", "normal_n", "other_normal_n")
    for key in required:
        if key not in primary_internal or key not in verification_internal:
            raise ValueError(f"invalid replay comparison: missing {key}")
    if primary_internal.get("observation_bytes") != verification_internal.get("observation_bytes"):
        mismatches.append("public_observation_bytes")
    if not audit_module._strict_eq(primary_internal.get("prediction"), verification_internal.get("prediction")):
        mismatches.append("prediction")
    for key in _COMPARE_FLAGS:
        if not audit_module._strict_eq(primary_internal.get(key), verification_internal.get(key)):
            mismatches.append(key)
    max_errors: dict[str, float] = {}
    for key in ("x_m", "normal_n", "other_normal_n"):
        left = primary_internal.get(key)
        right = verification_internal.get(key)
        if type(left) is not list or type(right) is not list or not left or len(left) != len(right):
            raise ValueError(f"invalid replay comparison array {key}")
        maximum = 0.0
        for a, b in zip(left, right):
            if type(a) not in (int, float) or type(b) not in (int, float):
                raise ValueError(f"invalid replay comparison value in {key}")
            fa = float(a)
            fb = float(b)
            if not math.isfinite(fa) or not math.isfinite(fb):
                raise ValueError(f"nonfinite replay comparison value in {key}")
            difference = abs(fa - fb)
            if not math.isfinite(difference):
                raise ValueError(f"nonfinite replay comparison subtraction in {key}")
            if difference > maximum:
                maximum = difference
        max_errors[key] = maximum
        if maximum > 1e-9:
            mismatches.append(key)
    return {
        "state": "matched" if not mismatches else "mismatched",
        "mismatches": mismatches,
        "max_errors": max_errors,
    }


def _evidence_binding(entries: list[dict[str, Any]]) -> dict[str, Any]:
    clean = [
        {"path": entry["path"], "bytes": entry["bytes"], "sha256": entry["sha256"]}
        for entry in entries
    ]
    return {
        "count": len(clean),
        "manifest_sha256": _sha(_canonical(clean)),
        "references": clean,
    }


def _terminal_view(unit: dict[str, Any], ordinal: int, outcome: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "ordinal": ordinal,
        "status": unit["status"],
        "diagnostic": unit["diagnostic"],
        "invocation": unit["invocation"],
        "evidence": _evidence_binding(unit["evidence"]),
        "outcome": outcome,
    }


def _not_eligible_view() -> dict[str, Any]:
    return {
        "ordinal": None,
        "status": "not_eligible",
        "diagnostic": None,
        "invocation": None,
        "evidence": _evidence_binding([]),
        "outcome": None,
    }


def _audit(root: Path, anchors: dict[str, str]) -> dict:
    root = Path(root)
    if type(anchors) is not dict:
        raise ValueError("anchors must be a dict")
    cases, digests, order = _load_manifest()
    # Pin the frozen discovery protocol bytes before scoring. The pilot protocol is
    # pinned historically through binding/anchor constants, not current files.
    _anchored_bytes(root, DISCOVERY_PROTOCOL_REL, anchors["discovery_protocol"], "protocols", "discovery protocol")

    binding_bytes = _anchored_bytes(root, BINDING_REL, anchors["binding"], "binding", "binding.json")
    binding_sha = _sha(binding_bytes)
    binding = _validate_binding_data(
        _parse_json_bytes("binding", "binding.json", binding_bytes),
        cases, digests, order, anchors,
    )

    preflight_bytes = _anchored_bytes(
        root, PREFLIGHT_REPORT_REL, anchors["preflight_report"], "preflight", "accepted preflight report"
    )
    preflight = _parse_json_bytes("preflight", "preflight report", preflight_bytes)
    controls, control_infos = _validate_preflight_data(preflight, cases)
    versions = preflight["versions"]
    sim_env = binding["environment"]["sim"]
    if (
        versions["python"] != sim_env["python"]
        or versions["numpy"] != sim_env["packages"]["numpy"]["version"]
        or versions["mujoco"] != sim_env["packages"]["mujoco"]["version"]
    ):
        _fail("preflight", "historical report versions disagree with binding sim environment")

    context_obj = {
        "case_digests": digests,
        "verification_positions": order,
        "binding_sha256": binding_sha,
        "binding": {
            "code_locks_sha256": binding["code_locks_sha256"],
            "environment": binding["environment"],
            "checkpoint": binding["checkpoint"],
        },
    }
    try:
        expected_primary_plan = runner_module._build_plan(
            runner_module.PRIMARY, context_obj, list(range(40))
        )
    except runner_module.RunnerError as exc:
        raise ValueError(f"primary plan reconstruction failed: {exc}") from None
    primary_plan = _load_plan(root, PRIMARY_PLAN_REL, anchors["primary_plan"], "primary plan")
    if not audit_module._strict_eq(primary_plan, expected_primary_plan):
        _fail("primary plan", "plan drift from reconstructed pinned binding context")

    primary_ledger = _inspect_ledger(root / PRIMARY_DIR_REL, primary_plan, "primary ledger")
    primary_summary_sha = _sha(_canonical(primary_ledger))
    if primary_summary_sha != anchors["primary_ledger_summary"]:
        _fail("primary ledger", "canonical summary anchor mismatch")
    primary_snapshot_bytes = _anchored_bytes(
        root, PRIMARY_REPORT_REL, anchors["primary_report"], "primary report", "primary report"
    )
    primary_snapshot = _validate_runner_report_data(
        _parse_json_bytes("primary report", "primary report", primary_snapshot_bytes),
        "primary",
        primary_ledger,
        list(range(40)),
        binding_sha,
        None,
        anchors,
    )

    eligible_positions = [
        position
        for position in order
        if primary_ledger["units"][position]["status"] == "completed"
    ]
    try:
        expected_verification_plan = runner_module._build_plan(
            runner_module.VERIFICATION, context_obj, eligible_positions, primary_summary_sha
        )
    except runner_module.RunnerError as exc:
        raise ValueError(f"verification plan reconstruction failed: {exc}") from None
    verification_plan = _load_plan(
        root, VERIFICATION_PLAN_REL, anchors["verification_plan"], "verification plan"
    )
    if not audit_module._strict_eq(verification_plan, expected_verification_plan):
        _fail("verification plan", "plan drift or ordering mismatch from completed primary terminals")
    if not eligible_positions:
        _fail("verification plan", "no completed primary terminal is eligible")

    verification_ledger = _inspect_ledger(
        root / VERIFICATION_DIR_REL, verification_plan, "verification ledger"
    )
    verification_summary_sha = _sha(_canonical(verification_ledger))
    if verification_summary_sha != anchors["verification_ledger_summary"]:
        _fail("verification ledger", "canonical summary anchor mismatch")
    verification_snapshot_bytes = _anchored_bytes(
        root, VERIFICATION_REPORT_REL, anchors["verification_report"],
        "verification report", "verification report",
    )
    verification_snapshot = _validate_runner_report_data(
        _parse_json_bytes("verification report", "verification report", verification_snapshot_bytes),
        "verification",
        verification_ledger,
        eligible_positions,
        binding_sha,
        primary_summary_sha,
        anchors,
    )

    verification_ordinal: dict[int, int] = {
        position: ordinal for ordinal, position in enumerate(eligible_positions)
    }
    rows: list[dict[str, Any]] = []
    totals = {
        "positions": 40,
        "matched": 0,
        "mismatched": 0,
        "unavailable": 0,
        "not_eligible": 0,
        "unknown": 0,
        "unknown_by_role": {"primary": 0, "verification": 0},
    }
    for position, case in enumerate(cases):
        primary_unit = primary_ledger["units"][position]
        primary_status = primary_unit["status"]
        primary_internal: dict[str, Any] | None = None
        primary_outcome: dict[str, Any] | None = None
        if primary_status == "completed":
            primary_internal = _validate_completed_evidence(
                "primary", position, position, case, controls[position], control_infos[position],
                binding, anchors, primary_unit["evidence"], root, PRIMARY_DIR_REL,
            )
            primary_outcome = primary_internal["outcome"]
        else:
            totals["unknown_by_role"]["primary"] += 1
        primary_view = _terminal_view(primary_unit, position, primary_outcome)

        verification_internal: dict[str, Any] | None = None
        verification_outcome: dict[str, Any] | None = None
        if position in verification_ordinal:
            ordinal = verification_ordinal[position]
            verification_unit = verification_ledger["units"][ordinal]
            verification_status = verification_unit["status"]
            if verification_status == "completed":
                verification_internal = _validate_completed_evidence(
                    "verification", position, ordinal, case, controls[position],
                    control_infos[position], binding, anchors, verification_unit["evidence"],
                    root, VERIFICATION_DIR_REL,
                )
                verification_outcome = verification_internal["outcome"]
                verification_view = _terminal_view(verification_unit, ordinal, verification_outcome)
            else:
                totals["unknown_by_role"]["verification"] += 1
                verification_view = _terminal_view(verification_unit, ordinal, None)
        else:
            verification_status = "not_eligible"
            verification_view = _not_eligible_view()

        if primary_status != "completed":
            replay = {"state": "not_eligible", "mismatches": [], "max_errors": None}
            totals["not_eligible"] += 1
        elif verification_status == "completed":
            assert primary_internal is not None and verification_internal is not None
            replay = _compare_replay(primary_internal, verification_internal)
            if replay["state"] == "matched":
                totals["matched"] += 1
            else:
                totals["mismatched"] += 1
        elif verification_status in ("failed", "interrupted"):
            replay = {"state": "unavailable", "mismatches": [], "max_errors": None}
            totals["unavailable"] += 1
        else:
            replay = {"state": "not_eligible", "mismatches": [], "max_errors": None}
            totals["not_eligible"] += 1

        if primary_status != "completed" or verification_status in ("failed", "interrupted"):
            totals["unknown"] += 1

        if case.lateral_mm is None:
            stratum = "absent"
        elif not pilot_module._route_intersection(case):
            stratum = "off_route"
        elif case.level == 0:
            stratum = "on_route_clear"
        else:
            stratum = "on_route_partial"
        rows.append(
            {
                "position": position,
                "case_digest": case.digest,
                "seed": case.seed,
                "lateral_mm": case.lateral_mm,
                "screen_x_mm": case.screen_mm[0],
                "level": case.level,
                "route_stratum": stratum,
                "measured_visibility": {
                    key: controls[position]["measurements"]["visibility"][key]
                    for key in episode_module._MEASUREMENT_KEYS
                },
                "primary": primary_view,
                "verification": verification_view,
                "replay": replay,
            }
        )

    return {
        "schema": SCHEMA,
        "version": VERSION,
        "task": TASK,
        "read_only": True,
        "anchors": dict(anchors),
        "provenance": {
            "binding_path": BINDING_REL,
            "binding_sha256": binding_sha,
            "preflight_report": {
                "path": PREFLIGHT_REPORT_REL,
                "sha256": anchors["preflight_report"],
            },
            "protocols": binding["protocols"],
            "checkpoint": binding["checkpoint"],
            "code_locks_sha256_digest": _sha(_canonical(binding["code_locks_sha256"])),
            "environment_sha256": _sha(_canonical(binding["environment"])),
            "git": binding["git"],
            "primary_invocation": primary_snapshot["invocation"],
            "verification_invocation": verification_snapshot["invocation"],
        },
        "roles": {
            "primary": {
                "report_path": PRIMARY_REPORT_REL,
                "report_sha256": anchors["primary_report"],
                "plan_path": PRIMARY_PLAN_REL,
                "plan_sha256": anchors["primary_plan"],
                "ledger_summary_sha256": primary_summary_sha,
                "run_id": primary_ledger["run_id"],
                "eligible_count": 40,
                "invocation_count": primary_ledger["invocation_count"],
                "counts": dict(primary_ledger["counts"]),
            },
            "verification": {
                "report_path": VERIFICATION_REPORT_REL,
                "report_sha256": anchors["verification_report"],
                "plan_path": VERIFICATION_PLAN_REL,
                "plan_sha256": anchors["verification_plan"],
                "ledger_summary_sha256": verification_summary_sha,
                "primary_report_sha256": primary_summary_sha,
                "run_id": verification_ledger["run_id"],
                "eligible_count": len(eligible_positions),
                "invocation_count": verification_ledger["invocation_count"],
                "counts": dict(verification_ledger["counts"]),
            },
        },
        "totals": totals,
        "rows": rows,
    }


def audit_discovery() -> dict:
    """Read-only offline audit of the frozen discovery v1 archive in this repository."""
    return _audit(ROOT, ANCHORS)
