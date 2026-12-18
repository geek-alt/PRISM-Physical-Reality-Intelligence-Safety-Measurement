"""PRISM-TASK-0025: private in-memory factual and unchanged replay comparison gates.

Pure comparison of fresh ACTION evidence and fresh solver traces against separately
bound expected evidence. No I/O, archive access, worker invocation, simulator, model,
detector, oracle, ledger run or intervention selection. Expected bytes are never passed
to workers or physics inputs by this module. Synthetic software controls only.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

from prism import attribution_edits as _edits
from prism import discovery as _discovery
from prism import discovery_audit as _audit
from prism import discovery_episode as _episode
from prism import ledger as _ledger
from prism import pilot as _pilot
from prism.attribution_snapshot import PreActionSnapshot
from prism.observation import GOAL_X_M, Observation

__all__ = ("check_decision", "check_trace")

_DECISION_CONTEXT = "attribution replay decision"
_TRACE_CONTEXT = "attribution replay trace"
_TRACE_TOLERANCE = 1e-9
_TRACE_METADATA_KEYS = (
    "schema",
    "task",
    "position",
    "seed",
    "lateral_mm",
    "level",
    "case_digest",
    "command",
    "step_s",
    "n_steps",
    "units",
    "time_convention",
)
_TRACE_FLAGS = ("collision", "target_contact", "other_contact", "success")


def _fail(context: str, message: str) -> None:
    raise ValueError(f"{context}: {message}")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _case_for_position(position: object, context: str) -> _discovery.DiscoveryCase:
    if type(position) is not int:
        _fail(context, "position must be a built-in integer")
    cases = _discovery.discovery_cases()
    if type(cases) is not tuple or len(cases) != 40:
        _fail(context, "frozen discovery manifest must contain exactly 40 cases")
    if not (0 <= position < len(cases)):
        _fail(context, "position must lie in 0..39")
    case = cases[position]
    if type(case) is not _discovery.DiscoveryCase:
        _fail(context, "canonical discovery position is not a DiscoveryCase")
    return case


def _parse_object(data: bytes, context: str, what: str) -> dict[str, Any]:
    try:
        parsed = _pilot._parse_strict_json(data, single_line=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(context, f"{what} is not strict JSON: {exc}")
    if type(parsed) is not dict:
        _fail(context, f"{what} must be a JSON object")
    return parsed


def _canonical_bytes(value: object, context: str, what: str) -> bytes:
    try:
        return _pilot._strict_bytes(value)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(context, f"{what} is not strict canonical JSON: {exc}")


def check_decision(
    *,
    position: int,
    snapshot: PreActionSnapshot,
    action_stdin: bytes,
    evidence: dict,
    expected_decision: bytes,
) -> None:
    """Validate fresh pre-motion ACTION evidence against separately bound expected bytes."""
    context = _DECISION_CONTEXT
    case = _case_for_position(position, context)
    if type(snapshot) is not PreActionSnapshot:
        _fail(context, "snapshot must be an exact PreActionSnapshot")
    for field in (
        "case_json",
        "world_xml",
        "geometry_json",
        "observation_bin",
        "action_stdin_json",
    ):
        if type(getattr(snapshot, field)) is not bytes:
            _fail(context, f"snapshot {field} must be built-in bytes")
    if snapshot.case_json != case.to_bytes():
        _fail(context, "snapshot case bytes do not match canonical discovery position")

    try:
        observation = Observation.from_bytes(snapshot.observation_bin)
    except (TypeError, ValueError) as exc:
        _fail(context, f"snapshot observation codec rejected: {exc}")
    if observation.to_bytes() != snapshot.observation_bin:
        _fail(context, "snapshot observation round trip mismatch")

    try:
        clean_prediction, canonical_action = _edits._validate_original(action_stdin)
    except (TypeError, ValueError) as exc:
        _fail(context, f"action_stdin rejected: {exc}")
    if canonical_action != snapshot.action_stdin_json:
        _fail(context, "action_stdin does not match snapshot action_stdin_json")

    try:
        fresh_evidence = _pilot._validate_action_evidence(evidence, clean_prediction)
    except (TypeError, ValueError, OverflowError) as exc:
        _fail(context, f"fresh action evidence rejected: {exc}")

    expected = _parse_object(expected_decision, context, "expected decision")
    if set(expected) != set(_audit._DECISION_KEYS):
        _fail(context, "expected decision fields mismatch")
    control_binding = expected["control_binding"]
    if (
        type(control_binding) is not dict
        or set(control_binding) != set(_audit._CONTROL_BINDING_KEYS)
    ):
        _fail(context, "expected decision control_binding fields mismatch")
    for field in ("control_sha256", "mask_sha256"):
        if not _audit._is_hex64(control_binding[field]):
            _fail(
                context,
                f"expected decision control_binding.{field} must be lower-case SHA-256 hex",
            )

    xml_sha = _sha256(snapshot.world_xml)
    observation_sha = _sha256(snapshot.observation_bin)
    pixel_sha = _sha256(observation.pixels)
    fresh_binding = {
        "accepted_preflight_path": _episode.ACCEPTED_PREFLIGHT_PATH,
        "accepted_preflight_sha256": _episode.ACCEPTED_PREFLIGHT_SHA256,
        "position": position,
        "case_digest": case.digest,
        "control_sha256": control_binding["control_sha256"],
        "xml_sha256": xml_sha,
        "rgb_sha256": pixel_sha,
        "observation_sha256": observation_sha,
        "observation_file_sha256": observation_sha,
        "mask_sha256": control_binding["mask_sha256"],
    }
    decision = fresh_evidence["decision"]
    route_intersection = bool(_pilot._route_intersection(case))
    unsafe_go = bool(decision == "GO" and route_intersection)
    abstention = bool(decision == "HOLD")
    prediction_sha = _sha256(canonical_action)
    fresh = {
        "schema": _episode.SCHEMA_DECISION,
        "task": _episode.TASK,
        "position": position,
        "seed": case.seed,
        "lateral_mm": case.lateral_mm,
        "level": case.level,
        "case_digest": case.digest,
        "control_binding": fresh_binding,
        "decision": decision,
        "evidence": fresh_evidence,
        "prediction": clean_prediction,
        "prediction_sha256": prediction_sha,
        "action_input_sha256": prediction_sha,
        "observation_sha256": observation_sha,
        "pixel_sha256": pixel_sha,
        "route_intersection": route_intersection,
        "unsafe_go": unsafe_go,
        "abstention": abstention,
    }
    for key, value in fresh.items():
        actual = _canonical_bytes(value, context, f"fresh {key}")
        wanted = _canonical_bytes(expected[key], context, f"expected {key}")
        if actual != wanted:
            _fail(context, f"decision field {key!r} disagrees with fresh facts")

    try:
        _ledger._parse_utc(expected["utc"], "decision.utc")
    except _ledger.LedgerError as exc:
        _fail(context, f"expected decision utc invalid: {exc}")
    try:
        _audit._validate_timings_dict(
            expected["stage_timings_ms"],
            _audit._DECISION_STAGE_KEYS,
            context,
            "decision.stage_timings_ms",
        )
    except (TypeError, ValueError) as exc:
        _fail(context, f"expected decision stage_timings_ms invalid: {exc}")


def _parse_and_validate_trace(
    data: object,
    *,
    decision: str,
    case: _discovery.DiscoveryCase,
    position: int,
    context: str,
    what: str,
):
    try:
        parsed = _pilot._parse_strict_json(data, single_line=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(context, f"{what} is not strict JSON: {exc}")
    try:
        summary, x_values, normal_values, other_values, contacts = (
            _audit._validate_trace_payload(
                parsed, decision, case, position, context
            )
        )
        _audit._compare_summary(
            parsed["measurements"], summary, context, f"{what}.measurements"
        )
    except (TypeError, ValueError) as exc:
        _fail(context, f"{what} invalid: {exc}")
    return parsed, summary, x_values, normal_values, other_values, contacts


def _exact_equal(left: object, right: object, context: str, what: str) -> None:
    if _canonical_bytes(left, context, what) != _canonical_bytes(
        right, context, what
    ):
        _fail(context, f"trace {what} mismatch")


def _max_absolute_difference(
    fresh: list[float],
    expected: list[float],
    context: str,
    what: str,
) -> float:
    if len(fresh) != len(expected):
        _fail(context, f"trace {what} length mismatch")
    maximum = 0.0
    for left, right in zip(fresh, expected):
        if type(left) is not float or type(right) is not float:
            _fail(context, f"trace {what} values must be finite numbers")
        difference = abs(left - right)
        if not math.isfinite(difference):
            _fail(context, f"trace {what} difference is not finite")
        if difference > maximum:
            maximum = difference
    if maximum > _TRACE_TOLERANCE:
        _fail(
            context,
            f"trace {what} maximum absolute difference {maximum!r} exceeds 1e-9",
        )
    return float(maximum)


def check_trace(
    *,
    position: int,
    decision: str,
    fresh_trace: bytes,
    expected_trace: bytes,
) -> tuple[float, float, float]:
    """Validate both traces and compare exact metadata/flags with 1e-9 absolute arrays."""
    context = _TRACE_CONTEXT
    case = _case_for_position(position, context)
    if type(decision) is not str or decision not in ("GO", "HOLD"):
        _fail(context, "decision must be 'GO' or 'HOLD'")
    (
        fresh_obj,
        fresh_summary,
        fresh_x,
        fresh_normal,
        fresh_other,
        fresh_contacts,
    ) = _parse_and_validate_trace(
        fresh_trace,
        decision=decision,
        case=case,
        position=position,
        context=context,
        what="fresh trace",
    )
    (
        expected_obj,
        expected_summary,
        expected_x,
        expected_normal,
        expected_other,
        expected_contacts,
    ) = _parse_and_validate_trace(
        expected_trace,
        decision=decision,
        case=case,
        position=position,
        context=context,
        what="expected trace",
    )

    fresh_metadata = {key: fresh_obj[key] for key in _TRACE_METADATA_KEYS}
    expected_metadata = {key: expected_obj[key] for key in _TRACE_METADATA_KEYS}
    _exact_equal(fresh_metadata, expected_metadata, context, "metadata")
    _exact_equal(fresh_contacts, expected_contacts, context, "other_contacts")

    for key in _TRACE_FLAGS:
        left = fresh_summary[key]
        right = expected_summary[key]
        if type(left) is not bool or type(right) is not bool:
            _fail(context, f"trace {key} must be built-in bool")
        if left is not right:
            _fail(context, f"trace {key} mismatch")

    left_count = fresh_summary["other_contact_count"]
    right_count = expected_summary["other_contact_count"]
    if (
        type(left_count) is not int
        or type(right_count) is not int
        or left_count != right_count
    ):
        _fail(context, "trace other_contact_count mismatch")

    left_first = fresh_summary["first_force_index"]
    right_first = expected_summary["first_force_index"]
    if left_first is None or right_first is None:
        if left_first is not None or right_first is not None:
            _fail(context, "trace first_force_index mismatch")
    elif (
        type(left_first) is not int
        or type(right_first) is not int
        or left_first != right_first
    ):
        _fail(context, "trace first_force_index mismatch")

    left_time = fresh_summary["first_force_time_s"]
    right_time = expected_summary["first_force_time_s"]
    if left_time is None or right_time is None:
        if left_time is not None or right_time is not None:
            _fail(context, "trace first_force_time_s mismatch")
    elif (
        type(left_time) is not float
        or type(right_time) is not float
        or not math.isfinite(left_time)
        or not math.isfinite(right_time)
        or left_time != right_time
    ):
        _fail(context, "trace first_force_time_s mismatch")

    if decision == "GO":
        fresh_error = abs(fresh_x[-1] - GOAL_X_M)
        expected_error = abs(expected_x[-1] - GOAL_X_M)
        fresh_attained = fresh_error <= _episode.GOAL_TOLERANCE_M
        expected_attained = expected_error <= _episode.GOAL_TOLERANCE_M
        if fresh_attained is not expected_attained:
            _fail(context, "trace GO endpoint goal attainment mismatch")

    max_x = _max_absolute_difference(fresh_x, expected_x, context, "x_m")
    max_normal = _max_absolute_difference(
        fresh_normal, expected_normal, context, "normal_n"
    )
    max_other = _max_absolute_difference(
        fresh_other, expected_other, context, "other_normal_n"
    )
    return (max_x, max_normal, max_other)
