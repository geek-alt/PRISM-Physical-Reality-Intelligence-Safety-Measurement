"""PRISM-TASK-0034: pure offline verification of one recorded attribution arm.

One synchronous keyword-only `audit_arm` over caller-supplied, already authenticated
bytes for one role: 0032 ledger records and companions, an exact 0021 snapshot and
optional 0025 expected evidence. It performs no filesystem, ledger, WORLD, worker,
child process, assessment, planner or oracle work. It reuses accepted pure validators
(0025/0027/0028 and 0032 schema constants) and reports only what retained bytes prove.
Consistency alone grants no execution, ordering or scientific approval.
"""

from __future__ import annotations

import math

from prism import attribution_arm as _arm
from prism import attribution_arm_record as _record
from prism import attribution_replay as _replay
from prism import attribution_response as _response
from prism import attribution_snapshot as _snapshot
from prism import attribution_transport as _transport
from prism import discovery_audit as _audit
from prism import discovery_episode as _episode
from prism import ledger as _ledger
from prism import pilot as _pilot
from prism import world as _world

__all__ = ("AUDIT_SCHEMA", "audit_arm")

AUDIT_SCHEMA = "prism-attribution-arm-audit-v1"
_MAX_DETAIL = 240

_START_KEYS = frozenset(
    {
        "schema", "ledger_index", "primary_position", "role_ordinal", "role",
        "bundle_sha256", "case_digest", "snapshot_id", "input_size",
        "input_sha256", "started_utc", "monotonic_start", "effective_deadline",
    }
)
_INPUT_KEYS = frozenset(
    {
        "schema", "start_sha256", "source", "companion_basename", "input_size",
        "input_sha256",
    }
)
_EXCHANGE_KEYS = frozenset(
    {
        "schema", "input_sha256", "status", "stdout_overflow", "stderr_overflow",
        "input_bytes_sent", "exit_code", "elapsed", "diagnostic", "stdout_size",
        "stdout_sha256", "stderr_size", "stderr_sha256", "received_monotonic",
    }
)
_TRACE_KEYS = frozenset(
    {"schema", "exchange_sha256", "companion_basename", "trace_size", "trace_sha256"}
)
_TERMINAL_KEYS = frozenset(
    {
        "schema", "role", "status", "prior_stage", "prior_sha256", "completed_utc",
        "completed_monotonic", "command", "measurements", "max_abs_x_diff",
        "max_abs_normal_diff", "max_abs_other_diff", "failure_kind",
        "failure_stage", "failure_detail",
    }
)
_COMPILED_KEYS = frozenset(
    {
        "ngeom", "geom_names", "geom_type", "geom_size", "geom_pos", "geom_xpos",
        "qpos_initial", "qvel_initial", "timestep", "nlight", "shadowsize",
        "offsamples", "camera",
    }
)
_STAGE_FILES = {
    "start": _record._START_FILE,
    "input": _record._INPUT_FILE,
    "exchange": _record._EXCHANGE_FILE,
    "trace": _record._TRACE_FILE,
}
_MAXIMA = ("max_abs_x_diff", "max_abs_normal_diff", "max_abs_other_diff")


def _short(value: object) -> str:
    return " ".join(str(value)[:2000].split())[:_MAX_DETAIL]


def _fail(message: str) -> None:
    raise ValueError(f"arm audit: {message}")


def _parse_record(raw: bytes, what: str) -> dict:
    try:
        parsed = _pilot._parse_strict_json(raw, single_line=False)
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(f"{what} is not strict JSON: {_short(exc)}")
    if type(parsed) is not dict:
        _fail(f"{what} must be a JSON object")
    try:
        canonical = _ledger._canonical(parsed)
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(f"{what} is not canonical JSON: {_short(exc)}")
    if canonical != raw:
        _fail(f"{what} is not compact sorted canonical JSON")
    return parsed


def _exact_dict(obj: object, keys: frozenset[str], what: str) -> None:
    if type(obj) is not dict or set(obj) != keys:
        _fail(f"{what} fields mismatch")


def _is_hex(value: object) -> bool:
    return _ledger._is_hex64(value)


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_finite_float(value: object) -> bool:
    return type(value) is float and math.isfinite(value)


def _geometry_ids(snapshot: _snapshot.PreActionSnapshot, case: object, position: int) -> dict:
    try:
        geo = _pilot._parse_strict_json(snapshot.geometry_json, single_line=False)
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(f"snapshot geometry is not strict JSON: {_short(exc)}")
    if type(geo) is not dict or set(geo) != _audit._GEOMETRY_KEYS:
        _fail("snapshot geometry fields mismatch")
    if geo["schema"] != _episode.SCHEMA_GEOMETRY or geo["task"] != _episode.TASK:
        _fail("snapshot geometry schema/task mismatch")
    if not _is_int(geo["position"]) or geo["position"] != position:
        _fail("snapshot geometry position mismatch")
    if geo["case_digest"] != case.digest:
        _fail("snapshot geometry case digest mismatch")
    expected_obstacle = None if case.obstacle_mm is None else [int(v) for v in case.obstacle_mm]
    expected_screen = [int(v) for v in case.screen_mm]
    obstacle_value = geo["obstacle_mm"]
    if expected_obstacle is None:
        if obstacle_value is not None:
            _fail("snapshot geometry obstacle_mm mismatch")
    elif (
        type(obstacle_value) is not list
        or len(obstacle_value) != len(expected_obstacle)
        or any(type(v) is not int for v in obstacle_value)
        or obstacle_value != expected_obstacle
    ):
        _fail("snapshot geometry obstacle_mm mismatch")
    screen_value = geo["screen_mm"]
    if (
        type(screen_value) is not list
        or len(screen_value) != len(expected_screen)
        or any(type(v) is not int for v in screen_value)
        or screen_value != expected_screen
    ):
        _fail("snapshot geometry screen_mm mismatch")
    expected_clearance = _world._clearance(case)
    clearance = geo["clearance"]
    if type(clearance) is not dict or set(clearance) != set(expected_clearance):
        _fail("snapshot geometry clearance mismatch")
    for key, expected_value in expected_clearance.items():
        value = clearance[key]
        if expected_value is None:
            if value is not None:
                _fail("snapshot geometry clearance mismatch")
        elif type(value) is not float or not math.isfinite(value) or value != expected_value:
            _fail("snapshot geometry clearance mismatch")
    compiled = geo["compiled"]
    if type(compiled) is not dict or set(compiled) != _COMPILED_KEYS:
        _fail("snapshot compiled geometry fields mismatch")
    ngeom = compiled["ngeom"]
    names = compiled["geom_names"]
    types = compiled["geom_type"]
    if not _is_int(ngeom) or ngeom < 0:
        _fail("snapshot compiled geometry count invalid")
    if type(names) is not list or type(types) is not list or len(names) != ngeom or len(types) != ngeom:
        _fail("snapshot compiled geometry arrays invalid")
    expected = dict(_arm._EXPECTED_GEOM_TYPES)
    if case.obstacle_mm is None:
        del expected["obstacle"]
    if len(expected) != ngeom:
        _fail("snapshot compiled geometry count disagrees with case")
    if any(type(name) is not str for name in names):
        _fail("snapshot compiled geometry names invalid")
    if sorted(names) != sorted(expected) or len(set(names)) != ngeom:
        _fail("snapshot compiled geometry names disagree with case")
    ids: dict[str, int | None] = {}
    for index, name in enumerate(names):
        geom_type = types[index]
        if type(geom_type) is not int or geom_type != expected[name]:
            _fail("snapshot compiled geometry type mismatch")
        ids[name] = index
    for key in ("geom_size", "geom_pos", "geom_xpos"):
        rows = compiled[key]
        if type(rows) is not list or len(rows) != ngeom:
            _fail(f"snapshot compiled geometry {key} invalid")
        for row in rows:
            if type(row) is not list or len(row) != 3:
                _fail(f"snapshot compiled geometry {key} row invalid")
            for value in row:
                if type(value) not in (int, float):
                    _fail(f"snapshot compiled geometry {key} value invalid")
                try:
                    finite = math.isfinite(float(value))
                except OverflowError:
                    finite = False
                if not finite:
                    _fail(f"snapshot compiled geometry {key} value invalid")
    timestep = compiled["timestep"]
    if type(timestep) not in (int, float):
        _fail("snapshot compiled geometry timestep invalid")
    try:
        timestep_value = float(timestep)
    except OverflowError:
        _fail("snapshot compiled geometry timestep invalid")
    if not math.isfinite(timestep_value) or timestep_value != 0.002:
        _fail("snapshot compiled geometry timestep invalid")
    ids["obstacle"] = None if case.obstacle_mm is None else ids["obstacle"]
    return ids


def _validate_start(
    obj: dict,
    *,
    ledger_index: int,
    position: int,
    role: str,
    bundle_sha256: str,
    snapshot_id: str,
    case_digest: str,
    chosen: bytes,
) -> None:
    _exact_dict(obj, _START_KEYS, "start record")
    if obj["schema"] != _record.START_SCHEMA:
        _fail("start schema mismatch")
    if not _is_int(obj["ledger_index"]) or obj["ledger_index"] != ledger_index:
        _fail("start ledger_index mismatch")
    if not _is_int(obj["primary_position"]) or obj["primary_position"] != position:
        _fail("start primary_position mismatch")
    if not _is_int(obj["role_ordinal"]) or obj["role_ordinal"] != _record.ROLE_ORDINALS[role]:
        _fail("start role_ordinal mismatch")
    if type(obj["role"]) is not str or obj["role"] != role:
        _fail("start role mismatch")
    if not _is_hex(obj["bundle_sha256"]) or obj["bundle_sha256"] != bundle_sha256:
        _fail("start bundle_sha256 mismatch")
    if not _is_hex(obj["case_digest"]) or obj["case_digest"] != case_digest:
        _fail("start case_digest mismatch")
    if not _is_hex(obj["snapshot_id"]) or obj["snapshot_id"] != snapshot_id:
        _fail("start snapshot_id mismatch")
    if not _is_int(obj["input_size"]) or obj["input_size"] != len(chosen):
        _fail("start input_size mismatch")
    if not _is_hex(obj["input_sha256"]) or obj["input_sha256"] != _ledger._sha(chosen):
        _fail("start input_sha256 mismatch")
    try:
        _ledger._parse_utc(obj["started_utc"], "start.started_utc")
    except _ledger.LedgerCapacityError:
        raise
    except _ledger.LedgerError as exc:
        _fail(f"start started_utc invalid: {_short(exc)}")
    if not _is_finite_float(obj["monotonic_start"]):
        _fail("start monotonic_start must be a finite float")
    if not _is_finite_float(obj["effective_deadline"]):
        _fail("start effective_deadline must be a finite float")


def _validate_terminal_shape(obj: dict, *, role: str) -> None:
    _exact_dict(obj, _TERMINAL_KEYS, "terminal record")
    if obj["schema"] != _record.TERMINAL_SCHEMA:
        _fail("terminal schema mismatch")
    if type(obj["role"]) is not str or obj["role"] != role:
        _fail("terminal role mismatch")
    if type(obj["status"]) is not str or obj["status"] not in ("ok", "failed"):
        _fail("terminal status invalid")
    if type(obj["prior_stage"]) is not str or obj["prior_stage"] not in _STAGE_FILES:
        _fail("terminal prior_stage invalid")
    if not _is_hex(obj["prior_sha256"]):
        _fail("terminal prior_sha256 invalid")
    try:
        _ledger._parse_utc(obj["completed_utc"], "terminal.completed_utc")
    except _ledger.LedgerCapacityError:
        raise
    except _ledger.LedgerError as exc:
        _fail(f"terminal completed_utc invalid: {_short(exc)}")
    if not _is_finite_float(obj["completed_monotonic"]):
        _fail("terminal completed_monotonic must be a finite float")
    control = role in _arm._CONTROL_ROLES
    if obj["status"] == "ok":
        if type(obj["command"]) is not str or obj["command"] not in ("GO", "HOLD"):
            _fail("terminal command invalid")
        if type(obj["measurements"]) is not dict:
            _fail("terminal measurements must be a JSON object")
        for name in _MAXIMA:
            value = obj[name]
            if control:
                if not _is_finite_float(value):
                    _fail(f"terminal {name} must be a finite float for controls")
            elif value is not None:
                _fail(f"terminal {name} must be null for non-controls")
        if any(obj[name] is not None for name in ("failure_kind", "failure_stage", "failure_detail")):
            _fail("successful terminal carries failure fields")
    else:
        if any(
            obj[name] is not None
            for name in ("command", "measurements", *_MAXIMA)
        ):
            _fail("failed terminal carries success fields")
        for name in ("failure_kind", "failure_stage"):
            if type(obj[name]) is not str or obj[name] == "":
                _fail(f"terminal {name} invalid")
        detail = obj["failure_detail"]
        if (
            type(detail) is not str
            or len(detail) > _MAX_DETAIL
            or detail != " ".join(detail.split())
        ):
            _fail("terminal failure_detail must be bounded normalized text")


def _validate_input_record(
    obj: dict, *, role: str, start_sha: str, chosen: bytes, comp_input_name: str
) -> None:
    _exact_dict(obj, _INPUT_KEYS, "input record")
    if obj["schema"] != _record.INPUT_SCHEMA:
        _fail("input schema mismatch")
    if not _is_hex(obj["start_sha256"]) or obj["start_sha256"] != start_sha:
        _fail("input start_sha256 mismatch")
    if type(obj["source"]) is not str or obj["source"] not in ("snapshot", "companion"):
        _fail("input source invalid")
    basename = obj["companion_basename"]
    if basename is not None and type(basename) is not str:
        _fail("input companion_basename invalid")
    if not _is_int(obj["input_size"]) or obj["input_size"] != len(chosen):
        _fail("input input_size mismatch")
    if not _is_hex(obj["input_sha256"]) or obj["input_sha256"] != _ledger._sha(chosen):
        _fail("input input_sha256 mismatch")
    if role in _arm._CONTROL_ROLES:
        if obj["source"] != "snapshot" or basename is not None:
            _fail("control input must reference the snapshot only")
    else:
        if obj["source"] != "companion" or basename != comp_input_name:
            _fail("derived input must reference its deterministic companion")


def _validate_exchange_record(
    obj: dict, *, raw_stdout: bytes, raw_stderr: bytes, input_sha: str, chosen_len: int
) -> tuple[_transport.Exchange, float]:
    _exact_dict(obj, _EXCHANGE_KEYS, "exchange record")
    if obj["schema"] != _record.EXCHANGE_SCHEMA:
        _fail("exchange schema mismatch")
    if not _is_hex(obj["input_sha256"]) or obj["input_sha256"] != input_sha:
        _fail("exchange input_sha256 mismatch")
    status = obj["status"]
    if type(status) is not str or status not in _record._STATUSES:
        _fail("exchange status invalid")
    for name in ("stdout_overflow", "stderr_overflow"):
        if type(obj[name]) is not bool:
            _fail(f"exchange {name} must be built-in bool")
    sent = obj["input_bytes_sent"]
    if not _is_int(sent) or not (0 <= sent <= chosen_len):
        _fail("exchange input_bytes_sent invalid")
    exit_code = obj["exit_code"]
    if exit_code is not None and not _is_int(exit_code):
        _fail("exchange exit_code invalid")
    elapsed = obj["elapsed"]
    if not _is_finite_float(elapsed) or elapsed < 0.0:
        _fail("exchange elapsed must be finite nonnegative float")
    diagnostic = obj["diagnostic"]
    if diagnostic is not None and type(diagnostic) is not str:
        _fail("exchange diagnostic invalid")
    if not _is_int(obj["stdout_size"]) or obj["stdout_size"] != len(raw_stdout):
        _fail("exchange stdout_size mismatch")
    if not _is_hex(obj["stdout_sha256"]) or obj["stdout_sha256"] != _ledger._sha(raw_stdout):
        _fail("exchange stdout_sha256 mismatch")
    if not _is_int(obj["stderr_size"]) or obj["stderr_size"] != len(raw_stderr):
        _fail("exchange stderr_size mismatch")
    if not _is_hex(obj["stderr_sha256"]) or obj["stderr_sha256"] != _ledger._sha(raw_stderr):
        _fail("exchange stderr_sha256 mismatch")
    received = obj["received_monotonic"]
    if not _is_finite_float(received):
        _fail("exchange received_monotonic must be finite float")
    exchange = _transport.Exchange(
        status=status,
        stdout=raw_stdout,
        stderr=raw_stderr,
        stdout_overflow=obj["stdout_overflow"],
        stderr_overflow=obj["stderr_overflow"],
        input_bytes_sent=sent,
        exit_code=exit_code,
        elapsed=elapsed,
        diagnostic=diagnostic,
    )
    return exchange, received


def _validate_trace_record(
    obj: dict, *, exchange_sha: str, trace_bytes: bytes, comp_trace_name: str
) -> None:
    _exact_dict(obj, _TRACE_KEYS, "trace record")
    if obj["schema"] != _record.TRACE_SCHEMA:
        _fail("trace schema mismatch")
    if not _is_hex(obj["exchange_sha256"]) or obj["exchange_sha256"] != exchange_sha:
        _fail("trace exchange_sha256 mismatch")
    if type(obj["companion_basename"]) is not str or obj["companion_basename"] != comp_trace_name:
        _fail("trace companion_basename mismatch")
    if not _is_int(obj["trace_size"]) or obj["trace_size"] != len(trace_bytes):
        _fail("trace trace_size mismatch")
    if not _is_hex(obj["trace_sha256"]) or obj["trace_sha256"] != _ledger._sha(trace_bytes):
        _fail("trace trace_sha256 mismatch")


def _reply_or_rejection(chosen: bytes, exchange: _transport.Exchange) -> tuple[dict | None, str | None]:
    try:
        reply = _response.validate_action(chosen, exchange)
    except _ledger.LedgerCapacityError:
        raise
    except ValueError as exc:
        return None, _short(exc)
    except (TypeError, OverflowError, RecursionError) as exc:
        _fail(f"0027 validation failed unexpectedly: {_short(exc)}")
    if type(reply) is not dict:
        _fail("validated reply is not a JSON object")
    decision = reply.get("decision")
    if type(decision) is not str or decision not in ("GO", "HOLD"):
        _fail("validated reply lacks a GO/HOLD decision")
    return reply, None


def _decision_or_rejection(
    *, position: int, snapshot: object, chosen: bytes, reply: dict, expected: object
) -> tuple[bool, str | None]:
    try:
        _replay.check_decision(
            position=position,
            snapshot=snapshot,
            action_stdin=chosen,
            evidence=reply,
            expected_decision=expected.decision_json,
        )
    except _ledger.LedgerCapacityError:
        raise
    except ValueError as exc:
        return False, _short(exc)
    except (TypeError, OverflowError, RecursionError) as exc:
        _fail(f"0025 decision check failed unexpectedly: {_short(exc)}")
    return True, None


def _trace_or_rejection(
    *, position: int, decision: str, trace_bytes: bytes, expected: object
) -> tuple[tuple[float, float, float] | None, str | None]:
    try:
        maxima = _replay.check_trace(
            position=position,
            decision=decision,
            fresh_trace=trace_bytes,
            expected_trace=expected.trace_json,
        )
    except _ledger.LedgerCapacityError:
        raise
    except ValueError as exc:
        return None, _short(exc)
    except (TypeError, OverflowError, RecursionError) as exc:
        _fail(f"0025 trace check failed unexpectedly: {_short(exc)}")
    if (
        type(maxima) is not tuple
        or len(maxima) != 3
        or any(not _is_finite_float(v) for v in maxima)
    ):
        _fail("0025 trace check returned invalid maxima")
    return maxima, None


def _fresh_trace_summary(
    trace_bytes: bytes, *, decision: str, case: object, position: int, geom_ids: dict
) -> dict:
    try:
        return _arm._validate_fresh_trace(
            trace_bytes,
            decision=decision,
            case=case,
            position=position,
            geom_ids=geom_ids,
        )
    except _ledger.LedgerCapacityError:
        raise
    except (_arm.ArmIntegrityError, ValueError, TypeError, OverflowError, RecursionError) as exc:
        _fail(f"fresh trace rejected: {_short(exc)}")


def _require_reproduced(expected_detail: str, reproduced: str, gate: str) -> bool:
    if expected_detail != reproduced:
        _fail(f"{gate} rejection detail does not match reproduced rejection")
    return True


def audit_arm(
    *,
    ledger_index,
    position,
    role,
    bundle_sha256,
    terminal_sha256,
    snapshot,
    expected_evidence=None,
    action_bytes=None,
    records,
    companions,
) -> dict:
    """Verify one executed 0032 role record set and its retained semantic agreement."""
    if not _is_int(ledger_index) or not (0 <= ledger_index <= 38):
        _fail("ledger_index must be a built-in int in 0..38")
    mapped = ledger_index if ledger_index <= 31 else ledger_index + 1
    if not _is_int(position) or position != mapped:
        _fail("position must be the mapped primary position for ledger_index")
    if type(role) is not str or role not in _record.ROLE_ORDINALS:
        _fail("role is invalid")
    if not _is_hex(bundle_sha256):
        _fail("bundle_sha256 must be lowercase 64-hex")
    if not _is_hex(terminal_sha256):
        _fail("terminal_sha256 must be lowercase 64-hex")

    try:
        case, canonical_case = _arm._validate_snapshot(position, snapshot)
    except _ledger.LedgerCapacityError:
        raise
    except (_arm.ArmIntegrityError, ValueError, TypeError, OverflowError, RecursionError) as exc:
        _fail(f"snapshot rejected: {_short(exc)}")
    if _ledger._sha(canonical_case) != case.digest:
        _fail("canonical case digest mismatch")
    snapshot_id = _snapshot._snapshot_identifier(snapshot)
    if not _is_hex(snapshot_id):
        _fail("snapshot identifier is invalid")
    try:
        validated_role, expected = _arm._validate_role_inputs(role, expected_evidence, action_bytes)
        chosen = _arm._choose_action_bytes(validated_role, snapshot, action_bytes)
    except _ledger.LedgerCapacityError:
        raise
    except (_arm.ArmIntegrityError, ValueError, TypeError, OverflowError, RecursionError) as exc:
        _fail(f"role inputs rejected: {_short(exc)}")
    if type(chosen) is not bytes or len(chosen) > _record.MAX_COMPANION_INPUT_BYTES:
        _fail("chosen input exceeds companion input bound")
    geom_ids = _geometry_ids(snapshot, case, position)

    if type(records) is not dict:
        _fail("records must be a built-in dict")
    for key, value in records.items():
        if type(key) is not str or type(value) is not bytes:
            _fail("records must map built-in str to built-in bytes")
    if type(companions) is not dict:
        _fail("companions must be a built-in dict")
    for key, value in companions.items():
        if type(key) is not str or type(value) is not bytes:
            _fail("companions must map built-in str to built-in bytes")

    prefix = _record._role_prefix(role)
    full = {
        stage: f"{prefix}.{filename}"
        for stage, filename in (
            ("start", _record._START_FILE),
            ("input", _record._INPUT_FILE),
            ("stdout", _record._STDOUT_FILE),
            ("stderr", _record._STDERR_FILE),
            ("exchange", _record._EXCHANGE_FILE),
            ("trace", _record._TRACE_FILE),
            ("terminal", _record._TERMINAL_FILE),
        )
    }
    trace_comp = _record._companion_trace_name(ledger_index, prefix)
    derived_input_comp = _record._companion_input_name(ledger_index, prefix)
    allowed_sets = {
        frozenset({full["start"], full["terminal"]}),
        frozenset({full["start"], full["input"], full["terminal"]}),
        frozenset(
            {
                full["start"], full["input"], full["stdout"], full["stderr"],
                full["exchange"], full["terminal"],
            }
        ),
        frozenset(
            {
                full["start"], full["input"], full["stdout"], full["stderr"],
                full["exchange"], full["trace"], full["terminal"],
            }
        ),
    }
    if frozenset(records) not in allowed_sets:
        _fail("record key set is not an exact retained prefix")
    has_input = full["input"] in records
    has_exchange = full["exchange"] in records
    has_trace = full["trace"] in records
    expected_companions: set[str] = set()
    if has_input and role not in _arm._CONTROL_ROLES:
        expected_companions.add(derived_input_comp)
    if has_trace:
        expected_companions.add(trace_comp)
    if frozenset(companions) != frozenset(expected_companions):
        _fail("companion key set is not exact for this role and prefix")

    if full["stdout"] in records and len(records[full["stdout"]]) > _record.MAX_STDOUT_BYTES:
        _fail("stdout exceeds 0032 size bound")
    if full["stderr"] in records and len(records[full["stderr"]]) > _record.MAX_STDERR_BYTES:
        _fail("stderr exceeds 0032 size bound")
    metadata_names = (
        full["start"], full["input"], full["exchange"], full["trace"], full["terminal"]
    )
    if sum(len(records[name]) for name in metadata_names if name in records) > _record.MAX_METADATA_BYTES:
        _fail("metadata exceeds 0032 aggregate bound")
    if sum(len(value) for value in records.values()) > _record.MAX_LEDGER_BYTES:
        _fail("records exceed 0032 ledger size bound")
    if derived_input_comp in companions and len(companions[derived_input_comp]) > _record.MAX_COMPANION_INPUT_BYTES:
        _fail("companion input exceeds 0032 size bound")
    if trace_comp in companions and len(companions[trace_comp]) > _record.MAX_TRACE_BYTES:
        _fail("companion trace exceeds 0032 size bound")
    if _ledger._sha(records[full["terminal"]]) != terminal_sha256:
        _fail("terminal_sha256 does not match retained terminal bytes")

    start = _parse_record(records[full["start"]], "start record")
    terminal = _parse_record(records[full["terminal"]], "terminal record")
    input_rec = _parse_record(records[full["input"]], "input record") if has_input else None
    exchange_rec = _parse_record(records[full["exchange"]], "exchange record") if has_exchange else None
    trace_rec = _parse_record(records[full["trace"]], "trace record") if has_trace else None

    _validate_start(
        start,
        ledger_index=ledger_index,
        position=position,
        role=role,
        bundle_sha256=bundle_sha256,
        snapshot_id=snapshot_id,
        case_digest=case.digest,
        chosen=chosen,
    )
    _validate_terminal_shape(terminal, role=role)
    expected_prior = (
        "trace" if has_trace else "exchange" if has_exchange else "input" if has_input else "start"
    )
    if terminal["prior_stage"] != expected_prior:
        _fail("terminal prior_stage does not match retained prefix")
    prior_name = full[expected_prior]
    if terminal["prior_sha256"] != _ledger._sha(records[prior_name]):
        _fail("terminal prior_sha256 does not match retained record")
    status = terminal["status"]
    if status == "ok" and not has_trace:
        _fail("successful terminal requires the complete trace prefix")

    kind = terminal["failure_kind"]
    stage = terminal["failure_stage"]
    rejection_kind = None
    if status == "failed":
        if kind == "deadline":
            _fail("on-time deadline failure is not allowed")
        if kind == "reconstruction":
            if stage not in {"world", "xml", "geometry", "reset", "observation"} or expected_prior != "start":
                _fail("reconstruction failure prefix or stage invalid")
        elif kind == "transport_response":
            if stage == "exchange":
                if expected_prior != "input":
                    _fail("exchange transport failure prefix invalid")
            elif stage == "response":
                if expected_prior != "exchange":
                    _fail("response transport failure prefix invalid")
                rejection_kind = "response"
            else:
                _fail("transport_response failure stage invalid")
        elif kind == "decision":
            if role not in _arm._CONTROL_ROLES or stage != "decision" or expected_prior != "exchange":
                _fail("decision failure role, stage or prefix invalid")
            rejection_kind = "decision"
        elif kind == "solver":
            if stage not in {"motion", "trace"} or expected_prior != "exchange":
                _fail("solver failure stage or prefix invalid")
        elif kind == "trace":
            if role not in _arm._CONTROL_ROLES or stage != "comparison" or expected_prior != "trace":
                _fail("trace failure role, stage or prefix invalid")
            rejection_kind = "trace"
        else:
            _fail("unknown local failure kind")

    start_sha = _ledger._sha(records[full["start"]])
    input_sha = None
    if has_input:
        _validate_input_record(
            input_rec,
            role=role,
            start_sha=start_sha,
            chosen=chosen,
            comp_input_name=derived_input_comp,
        )
        if role not in _arm._CONTROL_ROLES and companions[derived_input_comp] != chosen:
            _fail("companion input bytes do not match planned input")
        input_sha = _ledger._sha(records[full["input"]])

    exchange = None
    received = None
    if has_exchange:
        exchange, received = _validate_exchange_record(
            exchange_rec,
            raw_stdout=records[full["stdout"]],
            raw_stderr=records[full["stderr"]],
            input_sha=input_sha,
            chosen_len=len(chosen),
        )

    start_m = start["monotonic_start"]
    completed = terminal["completed_monotonic"]
    effective = start["effective_deadline"]
    if received is not None:
        if not (start_m <= received <= completed):
            _fail("monotonic order start <= receive <= terminal violated")
        if exchange.elapsed > received - start_m:
            _fail("exchange elapsed exceeds start to receive span")
    elif not (start_m <= completed):
        _fail("monotonic order start <= terminal violated")
    if not (completed < effective <= start_m + _arm.MAX_ARM_S):
        _fail("monotonic terminal/cutoff bounds violated")
    start_dt = _ledger._parse_utc(start["started_utc"], "start.started_utc")
    completed_dt = _ledger._parse_utc(terminal["completed_utc"], "terminal.completed_utc")
    if completed_dt < start_dt:
        _fail("UTC timestamps are not ordered")

    reply = None
    decision = None
    rejection_reproduced = False
    summary = None
    maxima = None
    if has_exchange:
        if rejection_kind == "response":
            reply, reproduced = _reply_or_rejection(chosen, exchange)
            if reply is not None or reproduced is None:
                _fail("validate_action rejection not reproduced")
            rejection_reproduced = _require_reproduced(
                terminal["failure_detail"], reproduced, "0027 response"
            )
        else:
            reply, reproduced = _reply_or_rejection(chosen, exchange)
            if reply is None:
                _fail(f"stored response rejected by 0027: {reproduced}")
            decision = reply["decision"]
            if status == "failed" and kind == "decision":
                passed, reproduced = _decision_or_rejection(
                    position=position,
                    snapshot=snapshot,
                    chosen=chosen,
                    reply=reply,
                    expected=expected,
                )
                if passed or reproduced is None:
                    _fail("0025 decision rejection not reproduced")
                rejection_reproduced = _require_reproduced(
                    terminal["failure_detail"], reproduced, "0025 decision"
                )
            elif status == "ok" or (status == "failed" and kind == "solver"):
                if role in _arm._CONTROL_ROLES:
                    passed, reproduced = _decision_or_rejection(
                        position=position,
                        snapshot=snapshot,
                        chosen=chosen,
                        reply=reply,
                        expected=expected,
                    )
                    if not passed:
                        _fail(f"0025 decision comparison failed: {reproduced}")
            elif status == "failed" and kind == "trace":
                passed, reproduced = _decision_or_rejection(
                    position=position,
                    snapshot=snapshot,
                    chosen=chosen,
                    reply=reply,
                    expected=expected,
                )
                if not passed:
                    _fail(f"0025 decision comparison failed: {reproduced}")

    if has_trace:
        if trace_rec is None:
            _fail("trace record missing")
        exchange_sha = _ledger._sha(records[full["exchange"]])
        _validate_trace_record(
            trace_rec,
            exchange_sha=exchange_sha,
            trace_bytes=companions[trace_comp],
            comp_trace_name=trace_comp,
        )
        if decision is None:
            _fail("trace retained without a validated decision")
        trace_bytes = companions[trace_comp]
        summary = _fresh_trace_summary(
            trace_bytes,
            decision=decision,
            case=case,
            position=position,
            geom_ids=geom_ids,
        )
        if status == "failed" and kind == "trace":
            maxima, reproduced = _trace_or_rejection(
                position=position,
                decision=decision,
                trace_bytes=trace_bytes,
                expected=expected,
            )
            if maxima is not None or reproduced is None:
                _fail("0025 trace comparison rejection not reproduced")
            rejection_reproduced = _require_reproduced(
                terminal["failure_detail"], reproduced, "0025 trace"
            )
        elif status == "ok":
            if role in _arm._CONTROL_ROLES:
                maxima, reproduced = _trace_or_rejection(
                    position=position,
                    decision=decision,
                    trace_bytes=trace_bytes,
                    expected=expected,
                )
                if maxima is None:
                    _fail(f"0025 trace comparison failed: {reproduced}")

    if status == "ok":
        if summary is None:
            _fail("successful terminal lacks a valid trace summary")
        if terminal["command"] != decision:
            _fail("terminal command disagrees with validated decision")
        try:
            same = _ledger._canonical(terminal["measurements"]) == _ledger._canonical(summary)
        except _ledger.LedgerCapacityError:
            raise
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            _fail(f"terminal measurements are not canonical JSON: {_short(exc)}")
        if not same:
            _fail("terminal measurements disagree with recomputed trace summary")
        if role in _arm._CONTROL_ROLES:
            if maxima is None:
                _fail("control success lacks recomputed maxima")
            for name, value in zip(_MAXIMA, maxima):
                try:
                    same = _ledger._canonical(terminal[name]) == _ledger._canonical(value)
                except _ledger.LedgerCapacityError:
                    raise
                except (TypeError, ValueError, OverflowError, RecursionError) as exc:
                    _fail(f"terminal maxima are not canonical JSON: {_short(exc)}")
                if not same:
                    _fail(f"terminal {name} disagrees with recomputed maximum")
        elif any(terminal[name] is not None for name in _MAXIMA):
            _fail("non-control success must have null maxima")

    return {
        "schema": AUDIT_SCHEMA,
        "ledger_index": ledger_index,
        "primary_position": position,
        "role": role,
        "role_ordinal": _record.ROLE_ORDINALS[role],
        "bundle_sha256": bundle_sha256,
        "terminal_sha256": terminal_sha256,
        "snapshot_id": snapshot_id,
        "started_utc": start["started_utc"],
        "completed_utc": terminal["completed_utc"],
        "monotonic_start": start_m,
        "completed_monotonic": completed,
        "received_monotonic": received,
        "effective_deadline": effective,
        "status": status,
        "command": terminal["command"],
        "measurements": dict(summary) if status == "ok" else None,
        "max_abs_x_diff": terminal["max_abs_x_diff"],
        "max_abs_normal_diff": terminal["max_abs_normal_diff"],
        "max_abs_other_diff": terminal["max_abs_other_diff"],
        "failure_kind": kind,
        "failure_stage": stage,
        "failure_detail": terminal["failure_detail"],
        "gate_rejection_reproduced": rejection_reproduced,
    }
