"""PRISM-TASK-0028: fresh WORLD reconstruction and one isolated attribution arm.

One synchronous executor over already authenticated in-memory inputs for one arm. The
caller (a separate future task) owns manifest/plan authentication, durable start and
capacity reservations, an independent monitor, bundle stop/skip policy and recovery.
This module performs no filesystem, archive, detector, acquisition, ledger, monitor or
oracle work. It constructs one fresh WORLD per call, makes one bounded ACTION exchange,
accepts only the freshly validated command for that same WORLD and hands input, raw
Exchange and compact trace bytes synchronously to the caller's sink.

Only disposable synthetic software fixtures are supported in this task; P5-01 execution
is not released. Expected evidence is used only for the factual/unchanged comparison
gates and never as a worker, policy or solver input.
"""

from __future__ import annotations

import inspect
import math
import time
from dataclasses import dataclass
from typing import Callable, Mapping

import mujoco as _mj
import numpy as np

from prism import attribution_edits as _edits
from prism import attribution_replay as _replay
from prism import attribution_response as _response
from prism import attribution_transport as _transport
from prism import discovery as _discovery
from prism import discovery_audit as _audit
from prism import discovery_episode as _episode
from prism import discovery_preflight as _preflight
from prism import pilot as _pilot
from prism import world as _world_module
from prism.attribution_snapshot import ExpectedEvidence, PreActionSnapshot
from prism.observation import Observation
from prism.world import Trace, World
from research.phase0 import rail_probe

__all__ = (
    "ArmFailure",
    "ArmIntegrityError",
    "ArmOutcome",
    "MAX_ARM_S",
    "MAX_OTHER_EVENTS",
    "MAX_PAIR_EVENTS_PER_INTERVAL",
    "MAX_TRACE_BYTES",
    "ROLES",
    "run_arm",
)

MAX_ARM_S = 300.0
MAX_TRACE_BYTES = 2_000_000
MAX_OTHER_EVENTS = 150_000
MAX_PAIR_EVENTS_PER_INTERVAL = 50
_EXCLUDED_POSITION = 32
_UNCHANGED = "unchanged"
_FACTUAL = "factual"
_ORACLE = "oracle"
_CONTROL_ROLES = frozenset({_FACTUAL, _UNCHANGED})
ROLES = frozenset({_FACTUAL, _UNCHANGED, "sham", "correction", _ORACLE})
_LOCAL_KINDS = frozenset(
    {"deadline", "reconstruction", "transport_response", "decision", "solver", "trace"}
)
_STAGE_INPUT = "input"
_STAGE_EXCHANGE = "exchange"
_STAGE_TRACE = "trace"

_GEOM_OBJ = int(_mj.mjtObj.mjOBJ_GEOM)
_BOX = int(_mj.mjtGeom.mjGEOM_BOX)
_SPHERE = int(_mj.mjtGeom.mjGEOM_SPHERE)
_EXPECTED_GEOM_TYPES = {"table": _BOX, "carriage": _BOX, "screen": _BOX, "obstacle": _SPHERE}
_EXPECTED_TYPES = {"table": _BOX, "carriage": _BOX, "screen": _BOX}


class ArmFailure(RuntimeError):
    """Explicit arm-local failure eligible for the caller's continuation policy."""

    __slots__ = ("kind", "stage", "detail")

    def __init__(self, kind: str, stage: str, detail: str) -> None:
        if kind not in _LOCAL_KINDS:
            raise ValueError(f"invalid arm failure kind {kind!r}")
        clean = " ".join(str(detail).split())[:240]
        self.kind = kind
        self.stage = stage
        self.detail = clean
        super().__init__(f"arm {kind} at {stage}: {clean}")


class ArmIntegrityError(RuntimeError):
    """Fatal configuration, binding, D54, infrastructure, sink or unexpected fault."""


@dataclass(frozen=True, slots=True)
class ArmOutcome:
    """Small validated arm result; carries no WORLD, raw evidence or oracle state."""

    position: int
    role: str
    command: str
    measurements: dict[str, object]
    max_abs_x_diff: float | None = None
    max_abs_normal_diff: float | None = None
    max_abs_other_diff: float | None = None


def _monotonic() -> float:
    return time.monotonic()


def _short_detail(exc: BaseException | str) -> str:
    text = str(exc) if isinstance(exc, BaseException) else exc
    return " ".join(text.split())[:240]


def _fatal(message: str) -> None:
    raise ArmIntegrityError(message)


def _is_plain_error(exc: BaseException, kinds: tuple[type, ...]) -> bool:
    return type(exc) in kinds


def _validate_deadline(deadline: object) -> float:
    if type(deadline) not in (int, float):
        _fatal("deadline must be a finite built-in number")
    try:
        value = float(deadline)  # type: ignore[arg-type]
    except (OverflowError, ValueError) as exc:
        if not _is_plain_error(exc, (OverflowError, ValueError)):
            raise
        _fatal("deadline must be finite")
    if not math.isfinite(value):
        _fatal("deadline must be finite")
    return value


def _validate_snapshot(
    position: int, snapshot: object
) -> tuple[_discovery.DiscoveryCase, bytes]:
    if type(position) is not int:
        _fatal("position must be a built-in int")
    if position == _EXCLUDED_POSITION:
        _fatal("position 32 is excluded and has no reconstruction or treatment")
    if not (0 <= position < 40):
        _fatal("position must lie in 0..39")
    cases = _discovery.discovery_cases()
    if type(cases) is not tuple or len(cases) != 40:
        _fatal("frozen discovery manifest must contain exactly 40 cases")
    case = cases[position]
    if type(case) is not _discovery.DiscoveryCase:
        _fatal("canonical discovery position is not an exact DiscoveryCase")
    if type(snapshot) is not PreActionSnapshot:
        _fatal("snapshot must be an exact PreActionSnapshot")
    for field in (
        "case_json",
        "world_xml",
        "geometry_json",
        "observation_bin",
        "action_stdin_json",
    ):
        if type(getattr(snapshot, field)) is not bytes:
            _fatal(f"snapshot {field} must be built-in bytes")
    canonical_case = case.to_bytes()
    if snapshot.case_json != canonical_case:
        _fatal("snapshot case.json does not match canonical case for position")
    try:
        parsed_case = _discovery.DiscoveryCase.from_bytes(snapshot.case_json)
    except (TypeError, ValueError) as exc:
        if not _is_plain_error(exc, (TypeError, ValueError)):
            raise
        _fatal(f"snapshot case.json rejected: {_short_detail(exc)}")
    if parsed_case != case:
        _fatal("snapshot case.json canonical round trip mismatch")
    try:
        observation = Observation.from_bytes(snapshot.observation_bin)
        encoded = observation.to_bytes()
    except (TypeError, ValueError) as exc:
        if not _is_plain_error(exc, (TypeError, ValueError)):
            raise
        _fatal(f"snapshot observation codec rejected: {_short_detail(exc)}")
    if encoded != snapshot.observation_bin:
        _fatal("snapshot observation bytes are not canonical")
    return case, canonical_case


def _validate_role_inputs(
    role: object,
    expected_evidence: object,
    action_bytes: object,
) -> tuple[str, ExpectedEvidence | None]:
    if type(role) is not str or role not in ROLES:
        _fatal("role must be factual, unchanged, sham, correction or oracle")
    if role in _CONTROL_ROLES:
        if type(expected_evidence) is not ExpectedEvidence:
            _fatal("control arms require an exact ExpectedEvidence")
        if action_bytes is not None:
            _fatal("control arms must not supply edited bytes")
        if type(expected_evidence.decision_json) is not bytes:
            _fatal("expected decision_json must be built-in bytes")
        if type(expected_evidence.trace_json) is not bytes:
            _fatal("expected trace_json must be built-in bytes")
        return role, expected_evidence
    if expected_evidence is not None:
        _fatal("non-control arms must not supply expected evidence")
    if type(action_bytes) is not bytes:
        _fatal("non-control arms require explicit canonical bytes")
    return role, None


def _validate_action_input(data: bytes, what: str) -> tuple[dict, bytes]:
    try:
        clean, canonical = _edits._validate_original(data)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        if not _is_plain_error(exc, (TypeError, ValueError, OverflowError, RecursionError)):
            raise
        _fatal(f"{what} rejected by 0023: {_short_detail(exc)}")
    if canonical != data:
        _fatal(f"{what} is not canonical prediction-only bytes")
    return clean, canonical


def _choose_action_bytes(
    role: str,
    snapshot: PreActionSnapshot,
    action_bytes: bytes | None,
) -> bytes:
    clean, original = _validate_action_input(
        snapshot.action_stdin_json, "snapshot action_stdin_json"
    )
    if role == _FACTUAL:
        chosen = original
    elif role == _UNCHANGED:
        try:
            reserialized = _pilot._prediction_payload(clean)
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            if not _is_plain_error(exc, (TypeError, ValueError, OverflowError, RecursionError)):
                raise
            _fatal(f"unchanged reserialization failed: {_short_detail(exc)}")
        if reserialized != original or reserialized != snapshot.action_stdin_json:
            _fatal("unchanged reserialized prediction is not byte-identical to original")
        chosen = reserialized
    else:
        if type(action_bytes) is not bytes:
            _fatal("non-control arms require explicit canonical bytes")
        chosen = action_bytes
    _validate_action_input(chosen, "chosen action input")
    return chosen


def _check_deadline(effective: float, stage: str) -> None:
    if _monotonic() >= effective:
        raise ArmFailure("deadline", stage, "caller arm deadline reached")


def _emit(
    sink: Callable[[str, object], None],
    stage: str,
    value: object,
) -> None:
    try:
        result = sink(stage, value)
    except ArmFailure as exc:
        raise ArmIntegrityError(
            f"sink {stage} raised an arm-local failure"
        ) from exc
    if result is not None:
        if inspect.iscoroutine(result):
            result.close()
        raise ArmIntegrityError(
            f"sink {stage} did not return None synchronously "
            f"(got {type(result).__name__})"
        )


def _d54_model_error(
    geom_names: list[object],
    geom_types: list[object],
    npair: object,
    nplugin: object,
    timestep: object,
    case: _discovery.DiscoveryCase,
) -> str | None:
    expected = dict(_EXPECTED_TYPES)
    if case.obstacle_mm is not None:
        expected["obstacle"] = _EXPECTED_GEOM_TYPES["obstacle"]
    if len(geom_names) != len(expected) or len(geom_types) != len(geom_names):
        return "compiled geometry count mismatch"
    if any(type(name) is not str for name in geom_names):
        return "compiled geometry name is not a string"
    if sorted(geom_names) != sorted(expected):
        return "compiled geometry names mismatch"
    for name, geom_type in zip(geom_names, geom_types):
        if type(geom_type) is bool or int(geom_type) != expected[name]:
            return f"compiled geometry type mismatch for {name}"
    if type(npair) is bool or int(npair) != 0:
        return "explicit contact pairs present"
    if type(nplugin) is bool or int(nplugin) != 0:
        return "plugins present"
    if type(timestep) is bool:
        return "timestep invalid"
    try:
        if float(timestep) != 0.002:  # type: ignore[arg-type]
            return "compiled timestep is not 0.002 s"
    except (TypeError, ValueError, OverflowError) as exc:
        if not _is_plain_error(exc, (TypeError, ValueError, OverflowError)):
            raise
        return "compiled timestep invalid"
    return None


def _assert_d54_assumptions(model: object, case: _discovery.DiscoveryCase) -> dict[str, int | None]:
    if getattr(_mj, "mjMAXCONPAIR", None) != 50:
        _fatal("D54 assumption violated: mjMAXCONPAIR is not 50")
    if rail_probe.N_STEPS != 1500 or rail_probe.STEP_S != 0.002:
        _fatal("D54 assumption violated: interval count or step is not 1500 x 0.002 s")
    try:
        ngeom = int(model.ngeom)  # type: ignore[attr-defined]
        names: list[object] = []
        types: list[object] = []
        ids: dict[str, int | None] = {}
        for geom_id in range(ngeom):
            name = _mj.mj_id2name(model, _GEOM_OBJ, geom_id)
            names.append(name)
            types.append(int(model.geom_type[geom_id]))  # type: ignore[attr-defined]
        for name in _EXPECTED_GEOM_TYPES:
            if name == "obstacle" and case.obstacle_mm is None:
                ids[name] = None
                continue
            geom_id = int(_mj.mj_name2id(model, _GEOM_OBJ, name))
            if geom_id < 0:
                _fatal(f"D54 assumption violated: missing compiled geom {name}")
            ids[name] = geom_id
        error = _d54_model_error(
            names,
            types,
            int(model.npair),  # type: ignore[attr-defined]
            int(model.nplugin),  # type: ignore[attr-defined]
            float(model.opt.timestep),  # type: ignore[attr-defined]
            case,
        )
    except ArmIntegrityError:
        raise
    except (AttributeError, TypeError, ValueError, OverflowError, IndexError) as exc:
        if not _is_plain_error(
            exc, (AttributeError, TypeError, ValueError, OverflowError, IndexError)
        ):
            raise
        _fatal(f"D54 compiled model inspection failed: {_short_detail(exc)}")
    if error is not None:
        _fatal(f"D54 assumption violated: {error}")
    return ids


def _geometry_bytes(world: object, case: _discovery.DiscoveryCase, position: int) -> bytes:
    clearance = _world_module._clearance(case)
    compiled = _preflight._compiled_geometry(world)
    if type(compiled) is not dict:
        raise ArmFailure("reconstruction", "geometry", "compiled geometry unavailable")
    payload = {
        "schema": _episode.SCHEMA_GEOMETRY,
        "task": _episode.TASK,
        "position": position,
        "case_digest": case.digest,
        "obstacle_mm": None
        if case.obstacle_mm is None
        else [int(value) for value in case.obstacle_mm],
        "screen_mm": [int(value) for value in case.screen_mm],
        "clearance": clearance,
        "compiled": compiled,
    }
    try:
        return _preflight._strict_json_bytes(payload, pretty=True)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        if not _is_plain_error(exc, (TypeError, ValueError, OverflowError, RecursionError)):
            raise
        _fatal(f"fresh geometry serialization failed: {_short_detail(exc)}")


def _assert_reset_state(data: object) -> None:
    try:
        time_s = float(data.time)  # type: ignore[attr-defined]
        ctrl = np.asarray(data.ctrl, dtype=np.float64)  # type: ignore[attr-defined]
        qvel = np.asarray(data.qvel, dtype=np.float64)  # type: ignore[attr-defined]
        qpos = np.asarray(data.qpos, dtype=np.float64)  # type: ignore[attr-defined]
    except (AttributeError, TypeError, ValueError) as exc:
        if not _is_plain_error(exc, (AttributeError, TypeError, ValueError)):
            raise
        raise ArmFailure("reconstruction", "reset", f"reset state unavailable: {_short_detail(exc)}") from None
    if not math.isfinite(time_s) or time_s != 0.0:
        raise ArmFailure("reconstruction", "reset", "reset time is not zero")
    if ctrl.size and not np.all(ctrl == 0.0):
        raise ArmFailure("reconstruction", "reset", "reset control is not zero")
    if qvel.size and not np.all(qvel == 0.0):
        raise ArmFailure("reconstruction", "reset", "reset velocity is not zero")
    if qpos.size and not np.all(np.isfinite(qpos)):
        raise ArmFailure("reconstruction", "reset", "reset position is non-finite")


def _check_d54_contact_count(count: int) -> None:
    if count > MAX_OTHER_EVENTS:
        _fatal(f"D54 other contact event bound exceeded: {count} > {MAX_OTHER_EVENTS}")


def _check_d54_contacts(
    contacts: object, geom_ids: Mapping[str, int | None]
) -> None:
    if type(contacts) not in (list, tuple):
        _fatal("D54 other contacts is not a list")
    _check_d54_contact_count(len(contacts))
    carriage = geom_ids["carriage"]
    table = geom_ids["table"]
    screen = geom_ids["screen"]
    if carriage is None or table is None or screen is None:
        _fatal("D54 carriage/table/screen geom ids unavailable")
    allowed = {
        frozenset((carriage, table)),
        frozenset((carriage, screen)),
    }
    previous_interval = -1
    counts: dict[tuple[int, int, int], int] = {}
    for item in contacts:
        if type(item) not in (list, tuple) or len(item) != 3:
            _fatal("D54 malformed other contact entry")
        interval, g1, g2 = item
        if (
            type(interval) is not int
            or type(g1) is not int
            or type(g2) is not int
        ):
            _fatal("D54 other contact entry fields must be built-in ints")
        if not (0 <= interval < rail_probe.N_STEPS):
            _fatal("D54 other contact interval out of range")
        if interval < previous_interval:
            _fatal("D54 other contact intervals are not nondecreasing")
        previous_interval = interval
        if g1 == g2 or frozenset((g1, g2)) not in allowed:
            _fatal("D54 other contact pair is not carriage-table or carriage-screen")
        key = (interval, min(g1, g2), max(g1, g2))
        count = counts.get(key, 0) + 1
        if count > MAX_PAIR_EVENTS_PER_INTERVAL:
            _fatal(
                "D54 other contact pair bound exceeded: "
                f"{count} > {MAX_PAIR_EVENTS_PER_INTERVAL} per interval"
            )
        counts[key] = count


def _precheck_trace_contacts(trace: object) -> None:
    if not isinstance(trace, Trace):
        return
    contacts_raw = getattr(trace, "other_contacts", None)
    if not isinstance(contacts_raw, (tuple, list)):
        _fatal("D54 malformed other_contacts: expected a sequence")
    for index, item in enumerate(contacts_raw):
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            _fatal(f"D54 malformed other_contacts[{index}]: expected three fields")
        for value in item:
            if type(value) is not int:
                _fatal(
                    f"D54 malformed other_contacts[{index}]: fields must be built-in ints"
                )
        interval, g1, g2 = item
        if not (0 <= interval < rail_probe.N_STEPS):
            _fatal(f"D54 other_contacts[{index}]: interval out of range")
        if g1 < 0 or g2 < 0:
            _fatal(f"D54 other_contacts[{index}]: negative geom id")


def _check_trace_d54_bounds(
    trace_bytes: bytes, contacts: object, geom_ids: Mapping[str, int | None]
) -> None:
    if len(trace_bytes) > MAX_TRACE_BYTES:
        _fatal(
            f"D54 complete trace size bound exceeded: {len(trace_bytes)} > {MAX_TRACE_BYTES}"
        )
    _check_d54_contacts(contacts, geom_ids)


def _validate_fresh_trace(
    trace_bytes: bytes,
    *,
    decision: str,
    case: _discovery.DiscoveryCase,
    position: int,
    geom_ids: Mapping[str, int | None],
) -> dict[str, object]:
    if len(trace_bytes) > MAX_TRACE_BYTES:
        _fatal(f"D54 complete trace size bound exceeded: {len(trace_bytes)} > {MAX_TRACE_BYTES}")
    try:
        parsed = _pilot._parse_strict_json(trace_bytes, single_line=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        if not _is_plain_error(exc, (TypeError, ValueError, OverflowError, RecursionError)):
            raise
        _fatal(f"fresh compact trace is not strict JSON: {_short_detail(exc)}")
    try:
        if _pilot._strict_bytes(parsed) != trace_bytes:
            _fatal("fresh compact trace is not canonical compact sorted JSON")
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        if not _is_plain_error(exc, (TypeError, ValueError, OverflowError, RecursionError)):
            raise
        _fatal(f"fresh compact trace canonical check failed: {_short_detail(exc)}")
    try:
        summary, _x, _normal, _other, contacts = _audit._validate_trace_payload(
            parsed,
            decision,
            case,
            position,
            "attribution arm trace",
        )
        _audit._compare_summary(
            parsed["measurements"],
            summary,
            "attribution arm trace",
            "trace.measurements",
        )
    except (TypeError, ValueError, OverflowError) as exc:
        if not _is_plain_error(exc, (TypeError, ValueError, OverflowError)):
            raise
        _fatal(f"fresh trace schema or summary invalid: {_short_detail(exc)}")
    _check_d54_contacts(contacts, geom_ids)
    return summary


def _world_reconstruction(
    case: _discovery.DiscoveryCase,
    position: int,
    snapshot: PreActionSnapshot,
    effective: float,
) -> tuple[object, dict[str, int | None]]:
    _check_deadline(effective, "world")
    world = World(case)
    try:
        world_xml = world.xml
        if type(world_xml) is not str:
            raise ArmFailure("reconstruction", "xml", "fresh WORLD XML is not built-in str")
        fresh_xml = world_xml.encode("utf-8")
    except ArmFailure:
        raise
    except UnicodeEncodeError as exc:
        if type(exc) is not UnicodeEncodeError:
            raise
        raise ArmFailure("reconstruction", "xml", f"fresh XML encoding failed: {_short_detail(exc)}") from None
    if fresh_xml != snapshot.world_xml:
        raise ArmFailure("reconstruction", "xml", "fresh WORLD XML differs from snapshot")
    model = getattr(world, "_model", None)
    data = getattr(world, "_data", None)
    if model is None or data is None:
        raise ArmFailure("reconstruction", "world", "fresh WORLD has no live compiled state")
    geom_ids = _assert_d54_assumptions(model, case)
    fresh_geometry = _geometry_bytes(world, case, position)
    if fresh_geometry != snapshot.geometry_json:
        raise ArmFailure(
            "reconstruction",
            "geometry",
            "fresh discovery geometry bytes differ from snapshot",
        )
    _assert_reset_state(data)
    _check_deadline(effective, "observation")
    observation = world.observe()
    if type(observation) is not Observation:
        raise ArmFailure("reconstruction", "observation", "WORLD observe did not return an Observation")
    try:
        raw_observation = observation.to_bytes()
        round_trip = Observation.from_bytes(raw_observation).to_bytes()
    except (TypeError, ValueError) as exc:
        if not _is_plain_error(exc, (TypeError, ValueError)):
            raise
        raise ArmFailure("reconstruction", "observation", f"fresh observation codec failed: {_short_detail(exc)}") from None
    if round_trip != raw_observation:
        raise ArmFailure("reconstruction", "observation", "fresh observation codec round trip mismatch")
    if raw_observation != snapshot.observation_bin:
        raise ArmFailure(
            "reconstruction",
            "observation",
            "fresh public observation bytes differ from snapshot",
        )
    return world, geom_ids


def run_arm(
    *,
    position: int,
    snapshot: PreActionSnapshot,
    role: str,
    deadline: float,
    sink: Callable[[str, object], None],
    expected_evidence: ExpectedEvidence | None = None,
    action_bytes: bytes | None = None,
) -> ArmOutcome:
    """Execute one isolated arm from fresh reconstruction through one ACTION and trace."""
    entry = _monotonic()
    deadline_value = _validate_deadline(deadline)
    if not callable(sink):
        _fatal("sink must be a synchronous callable")
    case, _canonical_case = _validate_snapshot(position, snapshot)
    validated_role, expected = _validate_role_inputs(role, expected_evidence, action_bytes)
    chosen = _choose_action_bytes(validated_role, snapshot, action_bytes)
    effective = min(deadline_value, entry + MAX_ARM_S)
    is_control = validated_role in _CONTROL_ROLES

    _transport._supervised_gate("reconstruct", "action", effective, clock=_monotonic)
    world, geom_ids = _world_reconstruction(case, position, snapshot, effective)
    _check_deadline(effective, _STAGE_INPUT)
    _emit(sink, _STAGE_INPUT, chosen)
    _check_deadline(effective, _STAGE_INPUT)
    _check_deadline(effective, _STAGE_EXCHANGE)
    result = _transport.exchange("action", chosen, deadline=effective)
    if type(result) is not _transport.Exchange:
        raise ArmFailure("transport_response", "exchange", "transport did not return an exact Exchange")
    _emit(sink, _STAGE_EXCHANGE, result)
    _check_deadline(effective, _STAGE_EXCHANGE)
    try:
        reply = _response.validate_action(chosen, result)
    except ValueError as exc:
        if type(exc) is not ValueError:
            raise
        raise ArmFailure(
            "transport_response", "response", _short_detail(exc)
        ) from None
    decision = reply.get("decision")
    if type(decision) is not str or decision not in ("GO", "HOLD"):
        raise ArmFailure(
            "transport_response", "response", "validated reply lacks a GO/HOLD decision"
        )
    if is_control:
        assert expected is not None
        try:
            _replay.check_decision(
                position=position,
                snapshot=snapshot,
                action_stdin=chosen,
                evidence=reply,
                expected_decision=expected.decision_json,
            )
        except ValueError as exc:
            if type(exc) is not ValueError:
                raise
            raise ArmFailure("decision", "decision", _short_detail(exc)) from None
        _check_deadline(effective, "decision")
    _transport._supervised_gate("motion", "action", effective, clock=_monotonic)
    _check_deadline(effective, "motion")
    try:
        trace = world.execute(go=decision == "GO")
    except RuntimeError as exc:
        if type(exc) is not RuntimeError:
            raise
        raise ArmFailure("solver", "motion", _short_detail(exc)) from None
    _precheck_trace_contacts(trace)
    try:
        trace_payload, _summary = _episode._trace_payload_and_summary(
            trace, case=case, position=position, decision=decision
        )
    except (TypeError, ValueError) as exc:
        if not _is_plain_error(exc, (TypeError, ValueError)):
            raise
        if isinstance(trace, Trace):
            _check_d54_contacts(trace.other_contacts, geom_ids)
        raise ArmFailure("solver", "trace", _short_detail(exc)) from None
    try:
        trace_bytes = _pilot._strict_bytes(trace_payload)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        if not _is_plain_error(exc, (TypeError, ValueError, OverflowError, RecursionError)):
            raise
        _fatal(f"fresh trace serialization failed: {_short_detail(exc)}")
    _emit(sink, _STAGE_TRACE, trace_bytes)
    _check_trace_d54_bounds(trace_bytes, trace.other_contacts, geom_ids)
    _check_deadline(effective, _STAGE_TRACE)
    summary = _validate_fresh_trace(
        trace_bytes,
        decision=decision,
        case=case,
        position=position,
        geom_ids=geom_ids,
    )
    maxima: tuple[float, float, float] | None = None
    if is_control:
        assert expected is not None
        try:
            maxima = _replay.check_trace(
                position=position,
                decision=decision,
                fresh_trace=trace_bytes,
                expected_trace=expected.trace_json,
            )
        except ValueError as exc:
            if type(exc) is not ValueError:
                raise
            raise ArmFailure("trace", "comparison", _short_detail(exc)) from None
        _check_deadline(effective, "comparison")
    _check_deadline(effective, "completion")
    measurements = {key: value for key, value in summary.items()}
    return ArmOutcome(
        position=position,
        role=validated_role,
        command=decision,
        measurements=measurements,
        max_abs_x_diff=None if maxima is None else float(maxima[0]),
        max_abs_normal_diff=None if maxima is None else float(maxima[1]),
        max_abs_other_diff=None if maxima is None else float(maxima[2]),
    )
