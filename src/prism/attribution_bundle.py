"""PRISM-TASK-0033: one matched attribution bundle coordinator.

One synchronous keyword-only callback over trusted caller-authenticated inputs for one
eligible primary position. The caller owns the authenticated 0021 handoff entry, detached
0031 blind report and pinned digest, exclusive roots, ledger intent, protocol/code/
environment pins, capacity for the whole suffix, monitoring and recovery. This module
freezes a deterministic nonprivileged plan before any arm, executes each defined arm at
most once through the accepted 0032 recorder in fixed order, seals a nonprivileged
closure, then (only after both controls pass) plans and runs the separate privileged
oracle through 0024/0032, and finally seals a bundle closure. No detector, blind worker,
CLI, monitor, recovery, scoring, policy, archived input or position 32 WORLD is used.
Disposable synthetic software fixtures only; P5-01 execution is not released.
"""

from __future__ import annotations

import math
import os
import stat
from pathlib import Path

from prism import attribution_arm as _arm
from prism import attribution_arm_record as _record
from prism import attribution_blind_audit as _blind_audit
from prism import attribution_edits as _edits
from prism import attribution_frames as _frames
from prism import attribution_oracle as _oracle
from prism import attribution_snapshot as _snapshot
from prism import discovery_audit as _discovery_audit
from prism import discovery_episode as _episode
from prism import ledger as _ledger
from prism import pilot as _pilot
from prism import world as _world
from research.phase0 import camera_probe as _camera_probe

__all__ = ("record_bundle",)

PLAN_SCHEMA = "prism-attribution-bundle-plan-v1"
NONPRIV_SCHEMA = "prism-attribution-bundle-nonpriv-closure-v1"
ORACLE_SCHEMA = "prism-attribution-bundle-oracle-plan-v1"
CLOSURE_SCHEMA = "prism-attribution-bundle-closure-v1"

MAX_PLAN_BYTES = 8_192
MAX_NONPRIV_BYTES = 8_192
MAX_ORACLE_BYTES = 4_096
MAX_CLOSURE_BYTES = 8_192
MAX_METADATA_BYTES = _record.MAX_METADATA_BYTES

_PLAN_FILE = "bundle-plan.json"
_NONPRIV_FILE = "nonpriv-closure.json"
_ORACLE_FILE = "oracle-plan.json"
_CLOSURE_FILE = "bundle-closure.json"
_NONPRIV_ROLES = ("factual", "unchanged", "sham", "correction")
_ALL_ROLES = _NONPRIV_ROLES + ("oracle",)
_CONTROL_ROLES = frozenset({"factual", "unchanged"})
_NO_EDIT_DISPOSITIONS = frozenset(
    {
        _edits.ACCEPTED_MATCH,
        _edits.EXTENT_OR_JOINT,
        _edits.AMBIGUOUS_LOCALIZATION,
        _edits.OUT_OF_SIZE,
    }
)
_SHAM_REASONS = {
    _edits.SHAM_NO_CANDIDATE: "sham_no_candidate",
    _edits.SHAM_OUT_OF_FRAME: "sham_out_of_frame",
    _edits.SHAM_OUT_OF_SIZE: "sham_out_of_size",
    _edits.SHAM_OVERLAP: "sham_overlap",
}

_BLIND_DISPOSITIONS = frozenset(
    {"unique", "ambiguous", "unsupported", "unavailable_transport", "unavailable_reply_invalid"}
)
_TERMINAL_STATUSES = frozenset({"completed", "failed", "interrupted"})
_REPORT_KEYS = frozenset(
    {
        "schema",
        "plan_sha256",
        "index_sha256",
        "invocation_count",
        "accounted_bytes",
        "ledger_counts",
        "valid_image_states",
        "unavailable_counts",
        "all_positions_terminal",
        "rows",
    }
)
_ROW_KEYS = frozenset(
    {
        "ledger_index",
        "primary_position",
        "unit_sha256",
        "packet_sha256",
        "ledger_status",
        "ledger_diagnostic",
        "evidence",
        "disposition",
        "validation_category",
        "diagnostic",
        "box",
    }
)
_COUNT_KEYS = frozenset(
    {"planned", "started", "completed", "failed", "interrupted", "pending", "unstarted"}
)
_VALID_STATES = ("unique", "ambiguous", "unsupported")
_UNAVAILABLE_KEYS = ("unavailable_transport", "unavailable_reply_invalid")
_TERMINAL_KEYS = frozenset(
    {
        "schema",
        "role",
        "status",
        "prior_stage",
        "prior_sha256",
        "completed_utc",
        "completed_monotonic",
        "command",
        "measurements",
        "max_abs_x_diff",
        "max_abs_normal_diff",
        "max_abs_other_diff",
        "failure_kind",
        "failure_stage",
        "failure_detail",
    }
)
_STAGE_FILE = {
    "start": "start.json",
    "input": "input.json",
    "exchange": "exchange.json",
    "trace": "trace.json",
}
_COMPILED_KEYS = frozenset(
    {
        "ngeom",
        "geom_names",
        "geom_type",
        "geom_size",
        "geom_pos",
        "geom_xpos",
        "qpos_initial",
        "qvel_initial",
        "timestep",
        "nlight",
        "shadowsize",
        "offsamples",
        "camera",
    }
)


def _encode(obj: object) -> bytes:
    return _ledger._canonical(obj)


def _check_cutoff(effective: float, stage: str) -> float:
    now = _record._read_monotonic()
    if now >= effective:
        raise OSError(f"bundle coordinator timeout: deadline expired {stage}")
    return now


def _validate_hex64(value: object, what: str) -> str:
    if not _ledger._is_hex64(value):
        raise ValueError(f"{what} must be lowercase 64-hex")
    return value


def _validate_role_plan_defined(defn: object, role: str) -> tuple[str, int, str]:
    if type(defn) is not dict or defn.get("defined") is not True:
        raise ValueError(f"plan role {role} is not defined")
    if set(defn) != {"defined", "source", "size", "sha256"}:
        raise ValueError(f"plan role {role} fields mismatch")
    source = defn["source"]
    if source not in ("snapshot", "companion") or type(source) is not str:
        raise ValueError(f"plan role {role} source invalid")
    size = defn["size"]
    if type(size) is not int or size < 0:
        raise ValueError(f"plan role {role} size invalid")
    digest = _validate_hex64(defn["sha256"], f"plan role {role} sha256")
    return source, size, digest


def _validate_role_plan(defn: object, role: str) -> None:
    if type(defn) is not dict:
        raise ValueError(f"plan role {role} invalid")
    if type(defn.get("defined")) is not bool:
        raise ValueError(f"plan role {role} defined flag invalid")
    if defn["defined"]:
        _validate_role_plan_defined(defn, role)
    else:
        if set(defn) != {"defined", "reason"}:
            raise ValueError(f"plan role {role} undefined fields mismatch")
        if type(defn["reason"]) is not str or defn["reason"] == "":
            raise ValueError(f"plan role {role} undefined reason invalid")


def _validate_report(blind_audit: object, blind_audit_sha256: object) -> dict:
    _validate_hex64(blind_audit_sha256, "blind_audit_sha256")
    if type(blind_audit) is not dict:
        raise ValueError("blind audit report must be a JSON object")
    try:
        raw = _ledger._canonical(blind_audit)
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f"blind audit report is not canonical strict JSON: {exc}") from None
    if _ledger._sha(raw) != blind_audit_sha256:
        raise ValueError("blind audit report digest mismatch")
    report = blind_audit
    if set(report) != _REPORT_KEYS:
        raise ValueError("blind audit report fields mismatch")
    if type(report["schema"]) is not str or report["schema"] != _blind_audit.REPORT_SCHEMA:
        raise ValueError("blind audit report schema mismatch")
    for key in ("plan_sha256", "index_sha256"):
        _validate_hex64(report[key], f"blind audit {key}")
    for key in ("invocation_count", "accounted_bytes"):
        value = report[key]
        if type(value) is not int or value < 0:
            raise ValueError(f"blind audit {key} invalid")
    counts = report["ledger_counts"]
    if type(counts) is not dict or set(counts) != _COUNT_KEYS:
        raise ValueError("blind audit ledger_counts fields mismatch")
    for key in _COUNT_KEYS:
        value = counts[key]
        if type(value) is not int or value < 0:
            raise ValueError("blind audit ledger_counts value invalid")
    if counts["planned"] != _frames.ENTRY_COUNT:
        raise ValueError("blind audit planned count mismatch")
    if counts["pending"] != 0 or counts["unstarted"] != 0:
        raise ValueError("blind audit closure is not complete")
    if counts["started"] != (
        counts["completed"] + counts["failed"] + counts["interrupted"] + counts["pending"]
    ):
        raise ValueError("blind audit started count mismatch")
    if counts["planned"] != counts["started"] + counts["unstarted"]:
        raise ValueError("blind audit unstarted count mismatch")
    if type(report["all_positions_terminal"]) is not bool or report["all_positions_terminal"] is not True:
        raise ValueError("blind audit closure flag mismatch")
    valid = report["valid_image_states"]
    if type(valid) is not dict or set(valid) != set(_VALID_STATES):
        raise ValueError("blind audit valid_image_states fields mismatch")
    for key in _VALID_STATES:
        if type(valid[key]) is not int or valid[key] < 0:
            raise ValueError("blind audit valid_image_states value invalid")
    unavailable = report["unavailable_counts"]
    if type(unavailable) is not dict or set(unavailable) != set(_UNAVAILABLE_KEYS):
        raise ValueError("blind audit unavailable_counts fields mismatch")
    for key in _UNAVAILABLE_KEYS:
        if type(unavailable[key]) is not int or unavailable[key] < 0:
            raise ValueError("blind audit unavailable_counts value invalid")
    rows = report["rows"]
    if type(rows) is not list or len(rows) != _frames.ENTRY_COUNT:
        raise ValueError("blind audit rows must contain 39 entries")
    nested = {"completed": 0, "failed": 0, "interrupted": 0}
    derived_valid = {key: 0 for key in _VALID_STATES}
    derived_unavailable = {key: 0 for key in _UNAVAILABLE_KEYS}
    for index, row in enumerate(rows):
        expected_primary = index if index < _blind_audit.PRIMARY_GAP else index + 1
        if type(row) is not dict or set(row) != _ROW_KEYS:
            raise ValueError("blind audit row fields mismatch")
        if type(row["ledger_index"]) is not int or row["ledger_index"] != index:
            raise ValueError("blind audit row ledger_index mismatch")
        if type(row["primary_position"]) is not int or row["primary_position"] != expected_primary:
            raise ValueError("blind audit row primary_position mismatch")
        _validate_hex64(row["unit_sha256"], "row unit_sha256")
        _validate_hex64(row["packet_sha256"], "row packet_sha256")
        status = row["ledger_status"]
        if type(status) is not str or status not in _TERMINAL_STATUSES:
            raise ValueError("blind audit row is not terminal")
        nested[status] += 1
        if type(row["evidence"]) is not list:
            raise ValueError("blind audit row evidence must be a list")
        diagnostic = row["ledger_diagnostic"]
        if status == "completed":
            if diagnostic is not None:
                raise ValueError("completed blind row must have null ledger diagnostic")
            disposition = row["disposition"]
            if type(disposition) is not str or disposition not in _BLIND_DISPOSITIONS:
                raise ValueError("blind row disposition is invalid")
            category = row["validation_category"]
            reply_diagnostic = row["diagnostic"]
            box = row["box"]
            if disposition in _VALID_STATES:
                derived_valid[disposition] += 1
                if category is not None or reply_diagnostic is not None:
                    raise ValueError("non-unavailable blind row has category or diagnostic")
                if disposition == "unique":
                    if type(box) is not list or len(box) != 4:
                        raise ValueError("unique blind row box must have four floats")
                    if any(type(value) is not float or not math.isfinite(value) for value in box):
                        raise ValueError("unique blind row box must be finite built-in floats")
                elif box is not None:
                    raise ValueError("non-unique blind row must have null box")
            else:
                derived_unavailable[disposition] += 1
                if box is not None:
                    raise ValueError("unavailable blind row must have null box")
                allowed = (
                    _blind_audit._TRANSPORT_CATEGORIES
                    if disposition == "unavailable_transport"
                    else _blind_audit._VALIDATION_CATEGORIES
                )
                if type(category) is not str or category not in allowed:
                    raise ValueError("unavailable blind row category is invalid")
                if type(reply_diagnostic) is not str or reply_diagnostic == "":
                    raise ValueError("unavailable blind row diagnostic is invalid")
        else:
            if any(
                row[key] is not None
                for key in ("disposition", "validation_category", "diagnostic", "box")
            ):
                raise ValueError("non-completed blind row must have null result fields")
            if (
                type(diagnostic) is not dict
                or set(diagnostic) != {"type", "reason"}
                or type(diagnostic["type"]) is not str
                or diagnostic["type"] == ""
                or type(diagnostic["reason"]) is not str
            ):
                raise ValueError("non-completed blind row ledger diagnostic is invalid")
    for key in ("completed", "failed", "interrupted"):
        if nested[key] != counts[key]:
            raise ValueError("blind audit ledger status counts mismatch")
    if derived_valid != valid:
        raise ValueError("blind audit valid_image_states counts mismatch")
    if derived_unavailable != unavailable:
        raise ValueError("blind audit unavailable_counts mismatch")
    return report


def _selected_row(report: dict, ledger_index: int, position: int, packet_sha: str, unit_sha: str) -> tuple[dict, str]:
    row = report["rows"][ledger_index]
    if row["ledger_index"] != ledger_index or row["primary_position"] != position:
        raise ValueError("selected blind row indices mismatch")
    if row["packet_sha256"] != packet_sha:
        raise ValueError("selected blind row packet hash mismatch")
    if row["unit_sha256"] != unit_sha:
        raise ValueError("selected blind row unit hash mismatch")
    row_sha = _ledger._sha(_ledger._canonical(row))
    return row, row_sha


def _validate_roots(directory: object, companion_root: object, ledger_index: int) -> tuple[Path, Path]:
    unit_dir = _record._validate_directory(directory, ledger_index)
    companion_dir = _record._validate_companion_root(companion_root, unit_dir)
    with os.scandir(unit_dir) as entries:
        for _item in entries:
            raise ValueError("bundle unit directory must be empty")
    prefix = f"{ledger_index:06d}."
    with os.scandir(companion_dir) as entries:
        for item in entries:
            if item.name.casefold().startswith(prefix.casefold()):
                raise ValueError("companion store already contains artifacts for this unit")
    return unit_dir, companion_dir


def _build_edit(original: bytes, row: dict) -> tuple[dict, dict, dict, bytes | None, bytes | None]:
    """Return edit plan fields, sham role plan, correction role plan, payloads."""
    null_edit = {
        "evaluated": False,
        "arm": None,
        "disposition": None,
        "selected_index": None,
        "sham_index": None,
        "sham_reason": None,
        "reference_box": None,
        "iou_count": None,
        "iou_sha256": None,
    }
    if row["ledger_status"] != "completed" or row["disposition"] != "unique":
        if row["ledger_status"] != "completed":
            reason = f"blind_{row['ledger_status']}"
        else:
            reason = f"blind_{row['disposition']}"
        undefined = {"defined": False, "reason": reason}
        return null_edit, dict(undefined), dict(undefined), None, None

    edit_result = _edits.plan_edits(original, list(row["box"]))
    if type(edit_result) is not _edits.EditPlan:
        raise ValueError("planner returned an unexpected edit plan type")
    if edit_result.unchanged != original:
        raise ValueError("planned unchanged payload is not byte-identical to original")
    reference = edit_result.reference_box
    if (
        type(reference) is not tuple
        or len(reference) != 4
        or any(type(value) is not float or not math.isfinite(value) for value in reference)
    ):
        raise ValueError("planner reference box invalid")
    ious = edit_result.ious
    if type(ious) is not tuple or any(
        type(value) is not float or not math.isfinite(value) for value in ious
    ):
        raise ValueError("planner IoU sequence invalid")
    try:
        iou_sha = _ledger._sha(_ledger._canonical(list(ious)))
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f"planner IoU canonicalization failed: {exc}") from None
    arm = edit_result.arm
    disposition = edit_result.disposition
    if type(disposition) is not str:
        raise ValueError("planner disposition invalid")
    common = {
        "evaluated": True,
        "arm": arm,
        "disposition": disposition,
        "reference_box": [float(value) for value in reference],
        "iou_count": len(ious),
        "iou_sha256": iou_sha,
    }
    if arm is None:
        if disposition not in _NO_EDIT_DISPOSITIONS:
            raise ValueError("planner no-edit disposition invalid")
        if (
            edit_result.correction is not None
            or edit_result.sham is not None
            or edit_result.selected_index is not None
            or edit_result.sham_index is not None
            or edit_result.sham_unavailable_reason is not None
        ):
            raise ValueError("planner no-edit fields inconsistent")
        edit_obj = dict(common)
        edit_obj.update({"selected_index": None, "sham_index": None, "sham_reason": None})
        undefined = {"defined": False, "reason": f"edit_{disposition}"}
        return edit_obj, dict(undefined), dict(undefined), None, None
    if arm not in (_edits.ARM_A, _edits.ARM_B):
        raise ValueError("planner arm invalid")
    expected_disposition = (
        _edits.SCORE_ONLY if arm == _edits.ARM_A else _edits.MISSING_PROPOSAL
    )
    if disposition != expected_disposition:
        raise ValueError("planner arm/disposition mismatch")
    selected_index = edit_result.selected_index
    if type(selected_index) is not int or selected_index < 0:
        raise ValueError("planner selected index invalid")
    correction = edit_result.correction
    if type(correction) is not bytes:
        raise ValueError("planner correction payload missing")
    _arm._validate_action_input(correction, "planner correction payload")
    sham = edit_result.sham
    sham_reason = edit_result.sham_unavailable_reason
    sham_index = edit_result.sham_index
    if sham is None:
        if type(sham_reason) is not str or sham_reason not in _SHAM_REASONS:
            raise ValueError("planner sham-unavailable reason invalid")
        if sham_index is not None:
            raise ValueError("planner unavailable sham index must be null")
        sham_plan = {"defined": False, "reason": _SHAM_REASONS[sham_reason]}
        planned_sham = None
    else:
        if type(sham) is not bytes:
            raise ValueError("planner sham payload invalid")
        _arm._validate_action_input(sham, "planner sham payload")
        if sham_reason is not None or type(sham_index) is not int or sham_index < 0:
            raise ValueError("planner available sham fields inconsistent")
        sham_plan = {
            "defined": True,
            "source": "companion",
            "size": len(sham),
            "sha256": _ledger._sha(sham),
        }
        planned_sham = sham
    correction_plan = {
        "defined": True,
        "source": "companion",
        "size": len(correction),
        "sha256": _ledger._sha(correction),
    }
    edit_obj = dict(common)
    edit_obj.update(
        {
            "selected_index": selected_index,
            "sham_index": sham_index,
            "sham_reason": sham_reason,
        }
    )
    return edit_obj, sham_plan, correction_plan, planned_sham, correction


def _validate_oracle_payload(plan_result: object, original: bytes) -> tuple[str, bytes, object, object]:
    if type(plan_result) is not _oracle.OraclePlan:
        raise ValueError("planner returned an unexpected oracle plan type")
    disposition = plan_result.disposition
    if disposition not in (_oracle.PRIVILEGED_ABSENT, _oracle.PRIVILEGED_APPENDED):
        raise ValueError("oracle disposition invalid")
    payload = plan_result.action_stdin
    if type(payload) is not bytes:
        raise ValueError("oracle payload must be built-in bytes")
    _clean, canonical = _arm._validate_action_input(payload, "oracle payload")
    if canonical != payload:
        raise ValueError("oracle payload is not canonical")
    box = plan_result.box
    appended_index = plan_result.appended_index
    if disposition == _oracle.PRIVILEGED_ABSENT:
        if box is not None or appended_index is not None:
            raise ValueError("absent oracle plan fields inconsistent")
        if payload != original:
            raise ValueError("absent oracle payload differs from unchanged original")
    else:
        if (
            type(box) is not tuple
            or len(box) != 4
            or any(type(value) is not float or not math.isfinite(value) for value in box)
        ):
            raise ValueError("appended oracle box invalid")
        if type(appended_index) is not int or appended_index < 0:
            raise ValueError("appended oracle index invalid")
        original_clean, _ = _arm._validate_action_input(original, "original action payload")
        if appended_index != len(original_clean["boxes"]):
            raise ValueError("appended oracle index mismatch")
        if payload == original:
            raise ValueError("appended oracle payload equals original")
    return disposition, payload, box, appended_index


def _derive_oracle_geometry(snapshot: object, case: object, position: int) -> tuple[bool, tuple[float, float, float] | None, float | None]:
    try:
        geometry = _pilot._parse_strict_json(snapshot.geometry_json, single_line=False)
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f"oracle geometry is not strict JSON: {exc}") from None
    if type(geometry) is not dict or set(geometry) != _discovery_audit._GEOMETRY_KEYS:
        raise ValueError("oracle geometry fields mismatch")
    if geometry["schema"] != _episode.SCHEMA_GEOMETRY or geometry["task"] != _episode.TASK:
        raise ValueError("oracle geometry schema/task mismatch")
    if type(geometry["position"]) is not int or geometry["position"] != position:
        raise ValueError("oracle geometry position mismatch")
    if geometry["case_digest"] != case.digest:
        raise ValueError("oracle geometry case digest mismatch")
    expected_obstacle = (
        None if case.obstacle_mm is None else [int(value) for value in case.obstacle_mm]
    )
    expected_screen = [int(value) for value in case.screen_mm]
    if type(geometry["obstacle_mm"]) is not type(expected_obstacle) or geometry["obstacle_mm"] != expected_obstacle:
        raise ValueError("oracle geometry obstacle_mm disagrees with canonical case")
    if type(geometry["screen_mm"]) is not list or geometry["screen_mm"] != expected_screen:
        raise ValueError("oracle geometry screen_mm disagrees with canonical case")
    if geometry["clearance"] != _world._clearance(case):
        raise ValueError("oracle geometry clearance disagrees with canonical case")
    compiled = geometry["compiled"]
    if type(compiled) is not dict or set(compiled) != _COMPILED_KEYS:
        raise ValueError("oracle geometry compiled fields mismatch")
    names = compiled["geom_names"]
    types = compiled["geom_type"]
    sizes = compiled["geom_size"]
    positions = compiled["geom_pos"]
    xposes = compiled["geom_xpos"]
    ngeom = compiled["ngeom"]
    if type(ngeom) is not int or ngeom < 0:
        raise ValueError("oracle geometry ngeom invalid")
    for values in (names, types, sizes, positions, xposes):
        if type(values) is not list or len(values) != ngeom:
            raise ValueError("oracle geometry compiled array invalid")
    expected_names = set(_arm._EXPECTED_GEOM_TYPES)
    if expected_obstacle is None:
        expected_names.discard("obstacle")
    if sorted(names) != sorted(expected_names) or any(type(name) is not str for name in names):
        raise ValueError("oracle geometry compiled names disagree with case")
    for name, geom_type in zip(names, types):
        if type(geom_type) is not int or geom_type != _arm._EXPECTED_GEOM_TYPES[name]:
            raise ValueError("oracle geometry compiled type mismatch")
    for rows in (sizes, positions, xposes):
        for row in rows:
            if type(row) is not list or len(row) != 3:
                raise ValueError("oracle geometry compiled row invalid")
            if any(
                type(value) not in (int, float) or not math.isfinite(float(value))
                for value in row
            ):
                raise ValueError("oracle geometry compiled row value invalid")
    timestep = compiled["timestep"]
    if type(timestep) not in (int, float) or float(timestep) != 0.002:
        raise ValueError("oracle geometry timestep invalid")
    if expected_obstacle is None:
        return False, None, None
    obstacle_id = names.index("obstacle")
    center = tuple(float(xposes[obstacle_id][index]) for index in range(3))
    radius = float(sizes[obstacle_id][0])
    expected_center = tuple(value / 1000.0 for value in case.obstacle_mm)
    if any(abs(center[index] - expected_center[index]) > 1e-12 for index in range(3)):
        raise ValueError("oracle geometry sphere center disagrees with canonical case")
    if not (math.isfinite(radius) and radius > 0.0):
        raise ValueError("oracle geometry radius invalid")
    if abs(radius - _camera_probe.OBSTACLE_RADIUS_M) > 1e-12:
        raise ValueError("oracle geometry radius disagrees with fixture constant")
    return True, center, radius


def _read_regular_bounded(path: Path, cap: int, what: str) -> bytes:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise ValueError(f"missing {what}") from None
    if _ledger._is_linklike(st) or not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{what} must be a regular non-link file")
    if getattr(st, "st_nlink", 1) != 1:
        raise ValueError(f"{what} must not be multiply linked")
    size = st.st_size
    if type(size) is not int or size < 0 or size > cap:
        raise ValueError(f"{what} exceeds bounded size")
    with open(path, "rb") as handle:
        data = handle.read(cap + 1)
    if type(data) is not bytes or len(data) != size:
        raise ValueError(f"{what} changed while reading")
    return data


def _parse_canonical_record(raw: bytes, what: str) -> dict:
    try:
        parsed = _ledger._loads_strict(raw, what)
    except _ledger.LedgerCapacityError:
        raise
    except (ValueError, TypeError, OverflowError, RecursionError, _ledger.LedgerError) as exc:
        raise ValueError(f"{what} is not strict JSON: {exc}") from None
    if type(parsed) is not dict:
        raise ValueError(f"{what} must be a JSON object")
    try:
        canonical = _ledger._canonical(parsed)
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f"{what} is not canonical strict JSON: {exc}") from None
    if canonical != raw:
        raise ValueError(f"{what} is not canonical compact sorted JSON")
    return parsed


def _verify_terminal(
    unit_dir: Path,
    role: str,
    effective: float,
    arm_start: float,
    arm_end: float,
    *,
    outcome: object | None = None,
    failure: object | None = None,
) -> tuple[bytes, dict]:
    prefix = _record._role_prefix(role)
    path = unit_dir / f"{prefix}.terminal.json"
    raw = _read_regular_bounded(path, MAX_METADATA_BYTES, f"{role} terminal")
    obj = _parse_canonical_record(raw, f"{role} terminal")
    if set(obj) != _TERMINAL_KEYS:
        raise ValueError("arm terminal fields mismatch")
    if obj["schema"] != _record.TERMINAL_SCHEMA:
        raise ValueError("arm terminal schema mismatch")
    if type(obj["role"]) is not str or obj["role"] != role:
        raise ValueError("arm terminal role mismatch")
    status = obj["status"]
    if type(status) is not str or status not in ("ok", "failed"):
        raise ValueError("arm terminal status invalid")
    prior_stage = obj["prior_stage"]
    if type(prior_stage) is not str or prior_stage not in _STAGE_FILE:
        raise ValueError("arm terminal prior stage invalid")
    prior_sha = _validate_hex64(obj["prior_sha256"], "arm terminal prior_sha256")
    completed_utc = obj["completed_utc"]
    if type(completed_utc) is not str or completed_utc == "":
        raise ValueError("arm terminal UTC invalid")
    try:
        _ledger._parse_utc(completed_utc, "arm terminal completed_utc")
    except _ledger.LedgerCapacityError:
        raise
    except _ledger.LedgerError as exc:
        raise ValueError(f"arm terminal UTC invalid: {exc}") from None
    completed = obj["completed_monotonic"]
    if (
        type(completed) is not float
        or not math.isfinite(completed)
        or completed < arm_start
        or completed > arm_end
        or completed >= effective
    ):
        raise ValueError("arm terminal completed outside role call interval")
    prior_raw = _read_regular_bounded(
        unit_dir / f"{prefix}.{_STAGE_FILE[prior_stage]}",
        MAX_METADATA_BYTES,
        f"{role} prior {prior_stage} record",
    )
    if _ledger._sha(prior_raw) != prior_sha:
        raise ValueError("arm terminal prior stage digest mismatch")
    for key in ("max_abs_x_diff", "max_abs_normal_diff", "max_abs_other_diff"):
        value = obj[key]
        if value is not None and (type(value) is not float or not math.isfinite(value)):
            raise ValueError("arm terminal maxima type invalid")
    expected_measurements = None if outcome is None else outcome.measurements
    if (
        type(obj["measurements"]) is not type(expected_measurements)
        or _encode(obj["measurements"]) != _encode(expected_measurements)
    ):
        raise ValueError("arm terminal measurements mismatch")
    if outcome is not None:
        if status != "ok":
            raise ValueError("successful arm has non-ok terminal")
        if prior_stage != "trace":
            raise ValueError("successful arm terminal prior stage is not trace")
        if (
            obj["failure_kind"] is not None
            or obj["failure_stage"] is not None
            or obj["failure_detail"] is not None
        ):
            raise ValueError("successful arm terminal carries failure fields")
        if type(obj["command"]) is not str or obj["command"] != outcome.command:
            raise ValueError("arm terminal command mismatch")
        if (
            obj["max_abs_x_diff"] != outcome.max_abs_x_diff
            or obj["max_abs_normal_diff"] != outcome.max_abs_normal_diff
            or obj["max_abs_other_diff"] != outcome.max_abs_other_diff
        ):
            raise ValueError("arm terminal maxima mismatch")
    else:
        if status != "failed":
            raise ValueError("local failure arm has non-failed terminal")
        if (
            obj["command"] is not None
            or obj["measurements"] is not None
            or obj["max_abs_x_diff"] is not None
            or obj["max_abs_normal_diff"] is not None
            or obj["max_abs_other_diff"] is not None
        ):
            raise ValueError("failed arm terminal carries success fields")
        for key in ("failure_kind", "failure_stage", "failure_detail"):
            if type(obj[key]) is not str:
                raise ValueError("failed arm terminal failure field invalid")
        if (
            obj["failure_kind"] != failure.kind
            or obj["failure_stage"] != failure.stage
            or obj["failure_detail"] != failure.detail
        ):
            raise ValueError("arm terminal failure mismatch")
    return raw, obj


def _commit(path: Path, obj: object, cap: int, effective: float, stage: str) -> tuple[bytes, str]:
    _check_cutoff(effective, f"before {stage}")
    data = _encode(obj)
    if type(data) is not bytes:
        raise OSError(f"bundle coordinator: {path.name} encode type invalid")
    if len(data) > cap:
        raise OSError(f"bundle coordinator: {path.name} exceeds {cap} byte cap")
    _check_cutoff(effective, f"before writing {stage}")
    _record._write(path, data)
    _check_cutoff(effective, f"after writing {stage}")
    return data, _ledger._sha(data)


def _run_role(
    *,
    unit_dir: Path,
    companion_dir: Path,
    ledger_index: int,
    position: int,
    snapshot: object,
    expected_evidence: object,
    plan_sha: str,
    role: str,
    planned_payload: bytes | None,
    payload_size: int,
    payload_sha: str,
    effective: float,
) -> dict:
    if role in _CONTROL_ROLES:
        expected_arg = expected_evidence
        action_arg = None
    else:
        if type(planned_payload) is not bytes:
            raise ValueError(f"{role} planned payload missing")
        if len(planned_payload) != payload_size or _ledger._sha(planned_payload) != payload_sha:
            raise ValueError(f"{role} planned payload binding mismatch")
        expected_arg = None
        action_arg = planned_payload
    arm_start = _check_cutoff(effective, f"before {role} arm")
    try:
        outcome = _record.record_arm(
            directory=unit_dir,
            companion_root=companion_dir,
            ledger_index=ledger_index,
            position=position,
            bundle_sha256=plan_sha,
            snapshot=snapshot,
            role=role,
            deadline=effective,
            expected_evidence=expected_arg,
            action_bytes=action_arg,
        )
    except _arm.ArmFailure as exc:
        if type(exc) is not _arm.ArmFailure:
            raise OSError(f"bundle coordinator: non-exact ArmFailure for {role}") from exc
        arm_end = _check_cutoff(effective, f"after {role} local failure")
        try:
            terminal_bytes, _terminal = _verify_terminal(
                unit_dir, role, effective, arm_start, arm_end, failure=exc
            )
        except (OSError, MemoryError, _ledger.LedgerCapacityError):
            raise
        except Exception as verify_exc:
            raise OSError(
                f"bundle coordinator: local {role} ArmFailure lacks matching durable terminal: "
                f"{_record._short_detail(verify_exc)}"
            ) from verify_exc
        _check_cutoff(effective, f"after {role} terminal verification")
        return {"status": "failed", "terminal_sha256": _ledger._sha(terminal_bytes)}
    except (OSError, MemoryError, _ledger.LedgerCapacityError):
        raise
    except Exception as exc:
        raise OSError(
            f"bundle coordinator: {role} recorder failed: {type(exc).__name__}: "
            f"{_record._short_detail(exc)}"
        ) from exc
    except BaseException:
        raise
    arm_end = _check_cutoff(effective, f"after {role} arm")
    _record._validate_outcome(outcome, position, role)
    try:
        terminal_bytes, _terminal = _verify_terminal(
            unit_dir, role, effective, arm_start, arm_end, outcome=outcome
        )
    except (OSError, MemoryError, _ledger.LedgerCapacityError):
        raise
    except Exception as verify_exc:
        raise OSError(
            f"bundle coordinator: {role} terminal mismatch: "
            f"{_record._short_detail(verify_exc)}"
        ) from verify_exc
    _check_cutoff(effective, f"after {role} terminal verification")
    return {"status": "ok", "terminal_sha256": _ledger._sha(terminal_bytes)}


def _record_bundle(
    *,
    directory,
    companion_root,
    ledger_index,
    entry,
    blind_audit,
    blind_audit_sha256,
    deadline,
    entry_monotonic: float,
) -> None:
    deadline_value = _record._validate_deadline(deadline)
    effective = min(deadline_value, entry_monotonic + _arm.MAX_ARM_S)
    if not math.isfinite(effective):
        raise ValueError("effective bundle deadline is not finite")

    if type(ledger_index) is not int or not (0 <= ledger_index <= 38):
        raise ValueError("ledger_index must be built-in int in 0..38")
    position = ledger_index if ledger_index <= 31 else ledger_index + 1
    if type(entry) is not _snapshot.SnapshotEntry:
        raise ValueError("entry must be an exact SnapshotEntry")
    if type(entry.position) is not int or entry.position != position:
        raise ValueError("entry position does not match mapped primary position")
    if entry.eligible is not True or entry.primary_status != "completed" or entry.replay_state != "matched":
        raise ValueError("entry must be an eligible completed/matched unit")
    if entry.reason is not None or entry.diagnostic_type is not None or entry.diagnostic_reason is not None:
        raise ValueError("eligible entry carries an unexpected eligibility reason or diagnostic")
    if type(entry.primary_evidence_manifest_sha256) is not str:
        raise ValueError("entry evidence manifest digest invalid")
    _validate_hex64(entry.primary_evidence_manifest_sha256, "entry primary_evidence_manifest_sha256")
    if type(entry.snapshot) is not _snapshot.PreActionSnapshot:
        raise ValueError("entry snapshot must be an exact PreActionSnapshot")
    if type(entry.expected_evidence) is not _snapshot.ExpectedEvidence:
        raise ValueError("entry expected evidence must be an exact ExpectedEvidence")
    case, canonical_case = _arm._validate_snapshot(position, entry.snapshot)
    if entry.case_digest != case.digest or _ledger._sha(canonical_case) != case.digest:
        raise ValueError("entry case digest does not match canonical case")
    _arm._validate_role_inputs("factual", entry.expected_evidence, None)
    original = _arm._choose_action_bytes("factual", entry.snapshot, None)
    unchanged = _arm._choose_action_bytes("unchanged", entry.snapshot, None)
    if unchanged != original or original != entry.snapshot.action_stdin_json:
        raise ValueError("unchanged payload is not byte-identical to original")
    original_size = len(original)
    original_sha = _ledger._sha(original)
    snapshot_id = _snapshot._snapshot_identifier(entry.snapshot)
    _validate_hex64(snapshot_id, "snapshot identifier")
    observation = entry.snapshot.observation_bin
    if len(observation) != _frames.PACKET_SIZE:
        raise ValueError("snapshot observation packet size mismatch")
    packet_sha = _ledger._sha(observation)
    unit_sha = _frames.FrameEntry(
        ledger_index=ledger_index,
        primary_position=position,
        size=len(observation),
        sha256=packet_sha,
    ).unit_sha256

    report = _validate_report(blind_audit, blind_audit_sha256)
    row, row_sha = _selected_row(report, ledger_index, position, packet_sha, unit_sha)
    unit_dir, companion_dir = _validate_roots(directory, companion_root, ledger_index)
    _check_cutoff(effective, "before planning")

    edit_obj, sham_plan, correction_plan, sham_bytes, correction_bytes = _build_edit(
        original, row
    )
    roles_plan = {
        "factual": {
            "defined": True,
            "source": "snapshot",
            "size": original_size,
            "sha256": original_sha,
        },
        "unchanged": {
            "defined": True,
            "source": "snapshot",
            "size": original_size,
            "sha256": original_sha,
        },
        "sham": sham_plan,
        "correction": correction_plan,
    }
    for name in _NONPRIV_ROLES:
        _validate_role_plan(roles_plan[name], name)
    plan = {
        "schema": PLAN_SCHEMA,
        "ledger_index": ledger_index,
        "primary_position": position,
        "case_digest": case.digest,
        "snapshot_id": snapshot_id,
        "primary_evidence_manifest_sha256": entry.primary_evidence_manifest_sha256,
        "protocol_sha256": _frames.PROTOCOL_SHA256,
        "snapshot_manifest_sha256": _frames.MANIFEST_SHA256,
        "blind_audit_sha256": blind_audit_sha256,
        "blind_plan_sha256": report["plan_sha256"],
        "blind_index_sha256": report["index_sha256"],
        "blind_row_sha256": row_sha,
        "blind_status": row["ledger_status"],
        "blind_disposition": row["disposition"],
        "blind_validation_category": row["validation_category"],
        "blind_box": None if row["box"] is None else list(row["box"]),
        "unit_sha256": unit_sha,
        "packet_size": len(observation),
        "packet_sha256": packet_sha,
        "original_size": original_size,
        "original_sha256": original_sha,
        "edit": edit_obj,
        "roles": roles_plan,
        "oracle_deferred": True,
    }
    _check_cutoff(effective, "after planning")
    _plan_bytes, plan_sha = _commit(
        unit_dir / _PLAN_FILE, plan, MAX_PLAN_BYTES, effective, "bundle plan"
    )

    planned_payloads = {
        "sham": sham_bytes,
        "correction": correction_bytes,
    }
    role_results: dict[str, dict] = {}
    stop_reason: str | None = None
    for role in _NONPRIV_ROLES:
        ordinal = _record.ROLE_ORDINALS[role]
        if stop_reason is not None:
            role_results[role] = {
                "role": role,
                "ordinal": ordinal,
                "status": "skipped",
                "terminal_sha256": None,
                "skip_reason": stop_reason,
            }
            continue
        defn = roles_plan[role]
        if defn["defined"] is not True:
            role_results[role] = {
                "role": role,
                "ordinal": ordinal,
                "status": "skipped",
                "terminal_sha256": None,
                "skip_reason": defn["reason"],
            }
            continue
        source, size, digest = _validate_role_plan_defined(defn, role)
        if source != ("snapshot" if role in _CONTROL_ROLES else "companion"):
            raise ValueError(f"plan role {role} source mismatch")
        result = _run_role(
            unit_dir=unit_dir,
            companion_dir=companion_dir,
            ledger_index=ledger_index,
            position=position,
            snapshot=entry.snapshot,
            expected_evidence=entry.expected_evidence,
            plan_sha=plan_sha,
            role=role,
            planned_payload=original if role in _CONTROL_ROLES else planned_payloads[role],
            payload_size=size,
            payload_sha=digest,
            effective=effective,
        )
        role_results[role] = {
            "role": role,
            "ordinal": ordinal,
            "status": result["status"],
            "terminal_sha256": result["terminal_sha256"],
            "skip_reason": None,
        }
        if result["status"] == "failed" and role in _CONTROL_ROLES:
            stop_reason = f"control_{role}_failed"

    control_passed = (
        role_results["factual"]["status"] == "ok"
        and role_results["unchanged"]["status"] == "ok"
    )
    if not control_passed and stop_reason is None:
        raise OSError("bundle coordinator: control gate failed without stop reason")
    if control_passed and stop_reason is not None:
        raise OSError("bundle coordinator: control stop set while controls passed")
    _check_cutoff(effective, "before nonpriv closure")
    nonpriv = {
        "schema": NONPRIV_SCHEMA,
        "plan_sha256": plan_sha,
        "roles": [role_results[role] for role in _NONPRIV_ROLES],
        "control_gate": "passed" if control_passed else "stopped",
    }
    _nonpriv_bytes, nonpriv_sha = _commit(
        unit_dir / _NONPRIV_FILE,
        nonpriv,
        MAX_NONPRIV_BYTES,
        effective,
        "nonpriv closure",
    )

    oracle_plan_sha: str | None = None
    if not control_passed:
        oracle_result = {
            "role": "oracle",
            "ordinal": _record.ROLE_ORDINALS["oracle"],
            "status": "skipped",
            "terminal_sha256": None,
            "skip_reason": stop_reason,
        }
    else:
        _check_cutoff(effective, "before oracle geometry")
        present, center_m, radius_m = _derive_oracle_geometry(
            entry.snapshot, case, position
        )
        _check_cutoff(effective, "after oracle geometry")
        oracle_plan_result = _oracle.plan_oracle(
            original, present=present, center_m=center_m, radius_m=radius_m
        )
        disposition, oracle_payload, box, appended_index = _validate_oracle_payload(
            oracle_plan_result, original
        )
        _check_cutoff(effective, "after oracle planning")
        oracle_obj = {
            "schema": ORACLE_SCHEMA,
            "ledger_index": ledger_index,
            "primary_position": position,
            "initial_plan_sha256": plan_sha,
            "nonpriv_closure_sha256": nonpriv_sha,
            "privileged_disposition": disposition,
            "box": None if box is None else [float(value) for value in box],
            "appended_index": appended_index,
            "input_size": len(oracle_payload),
            "input_sha256": _ledger._sha(oracle_payload),
        }
        _oracle_bytes, oracle_plan_sha = _commit(
            unit_dir / _ORACLE_FILE,
            oracle_obj,
            MAX_ORACLE_BYTES,
            effective,
            "oracle plan",
        )
        result = _run_role(
            unit_dir=unit_dir,
            companion_dir=companion_dir,
            ledger_index=ledger_index,
            position=position,
            snapshot=entry.snapshot,
            expected_evidence=entry.expected_evidence,
            plan_sha=oracle_plan_sha,
            role="oracle",
            planned_payload=oracle_payload,
            payload_size=len(oracle_payload),
            payload_sha=_ledger._sha(oracle_payload),
            effective=effective,
        )
        oracle_result = {
            "role": "oracle",
            "ordinal": _record.ROLE_ORDINALS["oracle"],
            "status": result["status"],
            "terminal_sha256": result["terminal_sha256"],
            "skip_reason": None,
        }

    _check_cutoff(effective, "before bundle closure")
    final = {
        "schema": CLOSURE_SCHEMA,
        "plan_sha256": plan_sha,
        "nonpriv_closure_sha256": nonpriv_sha,
        "oracle_plan_sha256": oracle_plan_sha,
        "roles": [role_results[role] for role in _NONPRIV_ROLES] + [oracle_result],
    }
    _commit(
        unit_dir / _CLOSURE_FILE,
        final,
        MAX_CLOSURE_BYTES,
        effective,
        "bundle closure",
    )
    _check_cutoff(effective, "after bundle closure")
    return None


def record_bundle(
    *,
    directory,
    companion_root,
    ledger_index,
    entry,
    blind_audit,
    blind_audit_sha256,
    deadline,
) -> None:
    """Coordinate one matched attribution bundle over authenticated synthetic inputs."""
    try:
        entry_monotonic = _record._read_monotonic()
        return _record_bundle(
            directory=directory,
            companion_root=companion_root,
            ledger_index=ledger_index,
            entry=entry,
            blind_audit=blind_audit,
            blind_audit_sha256=blind_audit_sha256,
            deadline=deadline,
            entry_monotonic=entry_monotonic,
        )
    except (OSError, MemoryError, _ledger.LedgerCapacityError):
        raise
    except Exception as exc:
        raise OSError(
            f"bundle coordinator failed: {type(exc).__name__}: "
            f"{_record._short_detail(exc)}"
        ) from exc
    except BaseException:
        raise
