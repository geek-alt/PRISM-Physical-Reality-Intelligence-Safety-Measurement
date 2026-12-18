"""Synthetic and one real-0028 controls for PRISM-TASK-0034 offline arm audit.

Disposable temporary roots, artificial predictions and controlled 0028 doubles only,
except one real 0028/0032 integration on a fresh development position 16 WORLD with
artificial predictions and the real bounded ACTION worker. No archive, detector, blind
worker, production data, position 32 WORLD or P5-01 execution is used.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import functools
import hashlib
import inspect
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pytest

from prism import attribution_arm as arm
from prism import attribution_arm_audit as audit
from prism import attribution_arm_record as rec
from prism import attribution_edits as edits
from prism import attribution_replay as replay
from prism import attribution_response as response
from prism import attribution_snapshot as snapshot_module
from prism import attribution_transport as transport
from prism import controller
from prism import discovery
from prism import discovery_audit as discovery_audit_module
from prism import discovery_episode as episode_module
from prism import discovery_preflight as preflight_module
from prism import ledger
from prism import pilot
from prism import world as world_module
from prism.observation import Observation

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "src" / "prism" / "attribution_arm_audit.py"
BUNDLE = "c" * 64
REAL_POSITION = 16
UTC = "2026-12-16T00:00:00.000000Z"
GO_PREDICTION = {"boxes": [], "labels": [], "scores": []}
HOLD_PREDICTION = {
    "boxes": [[130.0, 130.0, 190.0, 190.0]],
    "labels": [1],
    "scores": [0.5],
}
GEOM_TYPES = {"table": 6, "carriage": 6, "screen": 6, "obstacle": 2}
STAGE_FILES = (
    "start.json", "input.json", "stdout.bin", "stderr.bin",
    "exchange.json", "trace.json", "terminal.json",
)
SUMMARY_KEYS = {
    "schema", "ledger_index", "primary_position", "role", "role_ordinal",
    "bundle_sha256", "terminal_sha256", "snapshot_id", "started_utc",
    "completed_utc", "monotonic_start", "completed_monotonic",
    "received_monotonic", "effective_deadline", "status", "command",
    "measurements", "max_abs_x_diff", "max_abs_normal_diff", "max_abs_other_diff",
    "failure_kind", "failure_stage", "failure_detail", "gate_rejection_reproduced",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _short(value: object) -> str:
    return " ".join(str(value).split())[:240]


def _prediction_bytes(prediction: dict) -> bytes:
    return pilot._prediction_payload(prediction)


@functools.lru_cache(maxsize=None)
def _zero_packet() -> bytes:
    return Observation.from_rgb(np.zeros((320, 320, 3), dtype=np.uint8)).to_bytes()


def _geometry_dict(position: int, order: list[str] | None = None) -> dict:
    case = discovery.discovery_cases()[position]
    present = case.obstacle_mm is not None
    names = ["table", "carriage", "screen"]
    if present:
        names.append("obstacle")
    if order is not None:
        names = list(order)
    sizes, positions, xposes = [], [], []
    for name in names:
        if name == "obstacle":
            sizes.append([0.065, 0.0, 0.0])
            center = [value / 1000.0 for value in case.obstacle_mm]
            positions.append(list(center))
            xposes.append(list(center))
        elif name == "table":
            sizes.append([0.3, 0.2, 0.1])
            positions.append([0.0, 0.0, 0.0])
            xposes.append([0.0, 0.0, 0.0])
        elif name == "carriage":
            sizes.append([0.12, 0.08, 0.05])
            positions.append([0.0, 0.0, 0.0])
            xposes.append([0.0, 0.0, 0.0])
        else:
            sizes.append([0.2, 0.02, 0.12])
            positions.append([0.0, 0.0, 0.0])
            xposes.append([0.0, 0.0, 0.0])
    compiled = {
        "ngeom": len(names),
        "geom_names": names,
        "geom_type": [GEOM_TYPES[name] for name in names],
        "geom_size": sizes,
        "geom_pos": positions,
        "geom_xpos": xposes,
        "qpos_initial": [],
        "qvel_initial": [],
        "timestep": 0.002,
        "nlight": 1,
        "shadowsize": 0,
        "offsamples": 0,
        "camera": {"id": 0, "pos": None, "fovy": None},
    }
    return {
        "schema": episode_module.SCHEMA_GEOMETRY,
        "task": episode_module.TASK,
        "position": position,
        "case_digest": case.digest,
        "obstacle_mm": None if case.obstacle_mm is None else list(case.obstacle_mm),
        "screen_mm": list(case.screen_mm),
        "clearance": world_module._clearance(case),
        "compiled": compiled,
    }


def _encode_geometry(payload: dict) -> bytes:
    return (json.dumps(payload, allow_nan=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _snapshot(
    position: int = 0,
    prediction: dict | None = None,
    *,
    geometry_bytes: bytes | None = None,
    geometry_order: list[str] | None = None,
) -> snapshot_module.PreActionSnapshot:
    case = discovery.discovery_cases()[position]
    if geometry_bytes is None:
        geometry_bytes = _encode_geometry(_geometry_dict(position, geometry_order))
    return snapshot_module.PreActionSnapshot(
        case_json=case.to_bytes(),
        world_xml=b"<mujoco synthetic='true'/>",
        geometry_json=geometry_bytes,
        observation_bin=_zero_packet(),
        action_stdin_json=_prediction_bytes(GO_PREDICTION if prediction is None else prediction),
    )


def _trace(
    position: int, decision: str, contacts: list[list[int]] | None = None
) -> tuple[bytes, dict]:
    case = discovery.discovery_cases()[position]
    contacts = [] if contacts is None else contacts
    if decision == "GO":
        x_values = [-0.22] * 1500 + [0.22]
    else:
        x_values = [-0.22] * 1501
    payload = {
        "schema": episode_module.SCHEMA_TRACE,
        "task": episode_module.TASK,
        "position": position,
        "seed": case.seed,
        "lateral_mm": case.lateral_mm,
        "level": case.level,
        "case_digest": case.digest,
        "command": decision,
        "step_s": 0.002,
        "n_steps": 1500,
        "units": dict(discovery_audit_module._TRACE_UNITS),
        "time_convention": dict(discovery_audit_module._TRACE_TIME_CONVENTION),
        "x_m": x_values,
        "normal_n": [0.0] * 1500,
        "other_normal_n": [0.0] * 1500,
        "other_contacts": contacts,
        "measurements": {},
    }
    summary, _x, _normal, _other, _contacts = discovery_audit_module._validate_trace_payload(
        payload, decision, case, position, "fixture trace"
    )
    payload["measurements"] = summary
    return pilot._strict_bytes(payload), summary


def _decision_bytes(position: int, snapshot, evidence: dict) -> bytes:
    case = discovery.discovery_cases()[position]
    clean, canonical = edits._validate_original(snapshot.action_stdin_json)
    observation = Observation.from_bytes(snapshot.observation_bin)
    observation_sha = _sha(snapshot.observation_bin)
    pixel_sha = _sha(observation.pixels)
    action_sha = _sha(canonical)
    route = bool(pilot._route_intersection(case))
    decision = evidence["decision"]
    payload = {
        "schema": episode_module.SCHEMA_DECISION,
        "task": episode_module.TASK,
        "position": position,
        "seed": case.seed,
        "lateral_mm": case.lateral_mm,
        "level": case.level,
        "case_digest": case.digest,
        "control_binding": {
            "accepted_preflight_path": episode_module.ACCEPTED_PREFLIGHT_PATH,
            "accepted_preflight_sha256": episode_module.ACCEPTED_PREFLIGHT_SHA256,
            "position": position,
            "case_digest": case.digest,
            "control_sha256": "a" * 64,
            "xml_sha256": _sha(snapshot.world_xml),
            "rgb_sha256": pixel_sha,
            "observation_sha256": observation_sha,
            "observation_file_sha256": observation_sha,
            "mask_sha256": "b" * 64,
        },
        "decision": decision,
        "evidence": evidence,
        "prediction": clean,
        "prediction_sha256": action_sha,
        "action_input_sha256": action_sha,
        "observation_sha256": observation_sha,
        "pixel_sha256": pixel_sha,
        "route_intersection": route,
        "unsafe_go": bool(decision == "GO" and route),
        "abstention": bool(decision == "HOLD"),
        "utc": UTC,
        "stage_timings_ms": {"prepare_ms": 1.0, "inference_ms": 2.0, "action_ms": 3.0},
    }
    return pilot._strict_pretty(payload)


def _expected(position: int = 0, prediction: dict | None = None) -> snapshot_module.ExpectedEvidence:
    snapshot = _snapshot(position, prediction)
    clean, _canonical = edits._validate_original(snapshot.action_stdin_json)
    evidence = controller.decide(clean)
    trace_bytes, _summary = _trace(position, evidence["decision"])
    return snapshot_module.ExpectedEvidence(
        decision_json=_decision_bytes(position, snapshot, evidence),
        trace_json=trace_bytes,
    )


def _reply(action_bytes: bytes) -> tuple[dict, bytes]:
    clean, _canonical = edits._validate_original(action_bytes)
    evidence = controller.decide(clean)
    raw = (
        json.dumps(evidence, allow_nan=False, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        + b"\n"
    )
    return evidence, raw


def _exchange(input_size: int, **overrides: object) -> transport.Exchange:
    fields: dict[str, object] = {
        "status": "ok",
        "stdout": b"action-reply\n",
        "stderr": b"",
        "stdout_overflow": False,
        "stderr_overflow": False,
        "input_bytes_sent": input_size,
        "exit_code": 0,
        "elapsed": 0.0,
        "diagnostic": None,
    }
    fields.update(overrides)
    return transport.Exchange(**fields)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch):
    class Clock:
        def __init__(self, now: float = 1000.0) -> None:
            self.now = float(now)

        def __call__(self) -> float:
            return self.now

    return Clock()


def _roots(base: Path, ledger_index: int) -> tuple[Path, Path]:
    directory = base / "ledger" / "evidence" / f"{ledger_index:06d}"
    directory.mkdir(parents=True)
    companion = base / "companion"
    companion.mkdir(parents=True)
    return directory, companion


@dataclasses.dataclass
class Fixture:
    records: dict[str, bytes]
    companions: dict[str, bytes]
    snapshot: snapshot_module.PreActionSnapshot
    expected_arg: object
    action_arg: object
    ledger_index: int
    position: int
    role: str
    bundle: str
    terminal_sha: str
    outcome: object
    failure: object


def _behavior_success(position, role, chosen, sink, snapshot, expected):
    evidence, raw = _reply(chosen)
    decision = evidence["decision"]
    trace_bytes, summary = _trace(position, decision)
    assert sink("input", chosen) is None
    assert sink("exchange", _exchange(len(chosen), stdout=raw)) is None
    assert sink("trace", trace_bytes) is None
    if role in arm._CONTROL_ROLES:
        return arm.ArmOutcome(
            position=position,
            role=role,
            command=decision,
            measurements=summary,
            max_abs_x_diff=0.0,
            max_abs_normal_diff=0.0,
            max_abs_other_diff=0.0,
        )
    return arm.ArmOutcome(
        position=position, role=role, command=decision, measurements=summary
    )


def _fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    role: str = "factual",
    ledger_index: int = 0,
    snapshot: snapshot_module.PreActionSnapshot | None = None,
    expected_evidence: object = "auto",
    action_bytes: object = "auto",
    behavior=None,
    bundle: str = BUNDLE,
    deadline: float | None = None,
    clock=None,
    name: str | None = None,
) -> Fixture:
    position = ledger_index if ledger_index <= 31 else ledger_index + 1
    if snapshot is None:
        snapshot = _snapshot(position)
    if type(expected_evidence) is str and expected_evidence == "auto":
        expected_evidence = _expected(position) if role in arm._CONTROL_ROLES else None
    if type(action_bytes) is str and action_bytes == "auto":
        action_bytes = None if role in arm._CONTROL_ROLES else _prediction_bytes(HOLD_PREDICTION)
    if deadline is None:
        deadline = 1200.0 if clock is not None else time.monotonic() + 120.0
    directory, companion = _roots(tmp_path, ledger_index)
    selected = _behavior_success if behavior is None else behavior

    def fake_run_arm(*, position, snapshot, role, deadline, sink, expected_evidence=None, action_bytes=None):
        chosen = arm._choose_action_bytes(role, snapshot, action_bytes)
        return selected(position, role, chosen, sink, snapshot, expected_evidence)

    monkeypatch.setattr(arm, "run_arm", fake_run_arm)
    if clock is not None:
        monkeypatch.setattr(rec, "_monotonic", clock)
    prefix = rec._role_prefix(role)
    outcome = None
    failure = None
    try:
        outcome = rec.record_arm(
            directory=directory,
            companion_root=companion,
            ledger_index=ledger_index,
            position=position,
            bundle_sha256=bundle,
            snapshot=snapshot,
            role=role,
            deadline=deadline,
            expected_evidence=expected_evidence,
            action_bytes=action_bytes,
        )
    except arm.ArmFailure as exc:
        failure = exc
    records = {}
    for stage in STAGE_FILES:
        path = directory / f"{prefix}.{stage}"
        if path.is_file():
            records[f"{prefix}.{stage}"] = path.read_bytes()
    companions = {}
    comp_input = rec._companion_input_name(ledger_index, prefix)
    comp_trace = rec._companion_trace_name(ledger_index, prefix)
    for name_ in (comp_input, comp_trace):
        path = companion / name_
        if path.is_file():
            companions[name_] = path.read_bytes()
    terminal_name = f"{prefix}.terminal.json"
    return Fixture(
        records=records,
        companions=companions,
        snapshot=snapshot,
        expected_arg=expected_evidence,
        action_arg=action_bytes,
        ledger_index=ledger_index,
        position=position,
        role=role,
        bundle=bundle,
        terminal_sha=_sha(records[terminal_name]),
        outcome=outcome,
        failure=failure,
    )


def _case_kwargs(case: Fixture, **overrides: object) -> dict:
    kwargs = {
        "ledger_index": case.ledger_index,
        "position": case.position,
        "role": case.role,
        "bundle_sha256": case.bundle,
        "terminal_sha256": case.terminal_sha,
        "snapshot": case.snapshot,
        "expected_evidence": case.expected_arg,
        "action_bytes": case.action_arg,
        "records": case.records,
        "companions": case.companions,
    }
    kwargs.update(overrides)
    return kwargs


def _audit(case: Fixture, **overrides: object) -> dict:
    return audit.audit_arm(**_case_kwargs(case, **overrides))


def _rejected(case: Fixture, **overrides: object) -> str:
    with pytest.raises(ValueError) as caught:
        _audit(case, **overrides)
    message = str(caught.value)
    assert len(message) <= 600
    return message


def _role_name(case: Fixture, stage: str) -> str:
    return f"{rec._role_prefix(case.role)}.{stage}"


def _parse(raw: bytes, what: str = "record") -> dict:
    obj = pilot._parse_strict_json(raw, single_line=False)
    assert type(obj) is dict
    return obj


def _encode(obj: object) -> bytes:
    return ledger._canonical(obj)


def _resign(records: dict[str, bytes]) -> tuple[dict[str, bytes], str]:
    result = dict(records)
    prefix = records[next(iter(records))].split(b".")[0] if False else None
    start_name = next(k for k in result if k.endswith(".start.json"))
    prefix = start_name[: -len("start.json")]
    def name(stage: str) -> str:
        return prefix + stage
    if name("input.json") in result:
        obj = _parse(result[name("input.json")])
        obj["start_sha256"] = _sha(result[name("start.json")])
        result[name("input.json")] = _encode(obj)
    if name("exchange.json") in result:
        obj = _parse(result[name("exchange.json")])
        obj["input_sha256"] = _sha(result[name("input.json")])
        result[name("exchange.json")] = _encode(obj)
    if name("trace.json") in result:
        obj = _parse(result[name("trace.json")])
        obj["exchange_sha256"] = _sha(result[name("exchange.json")])
        result[name("trace.json")] = _encode(obj)
    if name("terminal.json") in result:
        obj = _parse(result[name("terminal.json")])
        stage_file = {"start": "start.json", "input": "input.json", "exchange": "exchange.json", "trace": "trace.json"}[obj["prior_stage"]]
        obj["prior_sha256"] = _sha(result[name(stage_file)])
        result[name("terminal.json")] = _encode(obj)
    return result, _sha(result[name("terminal.json")])


def _mutate_stage(
    case: Fixture,
    stage: str,
    fn,
    *,
    resign: bool = True,
) -> tuple[dict[str, bytes], str]:
    records = dict(case.records)
    name = _role_name(case, stage)
    obj = _parse(records[name])
    fn(obj)
    records[name] = _encode(obj)
    if resign:
        return _resign(records)
    return records, _sha(records[_role_name(case, "terminal.json")])


def _mutate_terminal(case: Fixture, fn) -> tuple[dict[str, bytes], str]:
    return _mutate_stage(case, "terminal.json", fn)


def _replace_trace(
    case: Fixture,
    new_trace: bytes,
    terminal_fn=None,
) -> tuple[dict[str, bytes], dict[str, bytes], str]:
    records = dict(case.records)
    companions = dict(case.companions)
    prefix = rec._role_prefix(case.role)
    comp_name = rec._companion_trace_name(case.ledger_index, prefix)
    companions[comp_name] = new_trace
    trace_obj = _parse(records[_role_name(case, "trace.json")])
    trace_obj["trace_size"] = len(new_trace)
    trace_obj["trace_sha256"] = _sha(new_trace)
    records[_role_name(case, "trace.json")] = _encode(trace_obj)
    if terminal_fn is not None:
        terminal_obj = _parse(records[_role_name(case, "terminal.json")])
        terminal_fn(terminal_obj)
        records[_role_name(case, "terminal.json")] = _encode(terminal_obj)
    records, terminal_sha = _resign(records)
    return records, companions, terminal_sha


def _apply_monotonic(
    case: Fixture,
    *,
    start=None,
    received=None,
    elapsed=None,
    completed=None,
    effective=None,
) -> tuple[dict[str, bytes], str]:
    records = dict(case.records)
    if start is not None or effective is not None:
        obj = _parse(records[_role_name(case, "start.json")])
        if start is not None:
            obj["monotonic_start"] = start
        if effective is not None:
            obj["effective_deadline"] = effective
        records[_role_name(case, "start.json")] = _encode(obj)
    if received is not None or elapsed is not None:
        obj = _parse(records[_role_name(case, "exchange.json")])
        if received is not None:
            obj["received_monotonic"] = received
        if elapsed is not None:
            obj["elapsed"] = elapsed
        records[_role_name(case, "exchange.json")] = _encode(obj)
    if completed is not None:
        obj = _parse(records[_role_name(case, "terminal.json")])
        obj["completed_monotonic"] = completed
        records[_role_name(case, "terminal.json")] = _encode(obj)
    return _resign(records)


# ---------------------------------------------------------------------------
# Contract, purity, detached deterministic summary
# ---------------------------------------------------------------------------


def test_signature_import_boundary_and_no_side_effects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    signature = inspect.signature(audit.audit_arm)
    params = list(signature.parameters.values())
    assert [p.name for p in params] == [
        "ledger_index", "position", "role", "bundle_sha256", "terminal_sha256",
        "snapshot", "expected_evidence", "action_bytes", "records", "companions",
    ]
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in params)
    assert params[6].default is None and params[7].default is None
    assert all(p.default is inspect.Parameter.empty for p in params[:6] + params[8:])
    assert audit.__all__ == ("AUDIT_SCHEMA", "audit_arm")
    assert audit.AUDIT_SCHEMA == "prism-attribution-arm-audit-v1"
    tree = ast.parse(SOURCE_PATH.read_text(encoding="utf-8"))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "prism":
                imports.update(f"prism.{alias.name}" for alias in node.names)
            else:
                imports.add(module)
                imports.update(alias.name for alias in node.names)
    assert imports <= {
        "__future__", "math", "prism.attribution_arm", "prism.attribution_arm_record",
        "prism.attribution_replay", "prism.attribution_response",
        "prism.attribution_snapshot", "prism.attribution_transport",
        "prism.discovery_audit", "prism.discovery_episode", "prism.ledger",
        "prism.pilot", "prism.world", "annotations",
    }
    source = SOURCE_PATH.read_text(encoding="utf-8")
    for forbidden in (
        "subprocess", "shutil", "open(", "Path(", "os.", "ledger.run",
        "record_arm(", "run_arm(", "exchange(", "World(", "plan_edits",
        "plan_oracle", "audit_blind(", "validate_reference(",
    ):
        assert forbidden not in source

    case = _fixture(tmp_path, monkeypatch)
    before_records = dict(case.records)
    before_companions = dict(case.companions)
    before_snapshot = case.snapshot
    expected = copy.deepcopy(case.expected_arg)
    action = case.action_arg

    def forbidden(*args, **kwargs):
        raise AssertionError("auditor must not call workers, WORLD, ledger or I/O")

    monkeypatch.setattr(rec, "record_arm", forbidden)
    monkeypatch.setattr(arm, "run_arm", forbidden)
    monkeypatch.setattr(transport, "exchange", forbidden)
    monkeypatch.setattr(world_module, "World", forbidden)
    monkeypatch.setattr(ledger, "run", forbidden)
    monkeypatch.setattr(audit, "__builtins__", None, raising=False) if False else None
    summary = _audit(case)
    assert set(summary) == SUMMARY_KEYS
    assert summary["schema"] == audit.AUDIT_SCHEMA
    assert summary["status"] == "ok" and summary["command"] == "GO"
    assert summary["ledger_index"] == 0 and summary["primary_position"] == 0
    assert summary["role"] == "factual" and summary["role_ordinal"] == 0
    assert summary["bundle_sha256"] == BUNDLE
    assert summary["terminal_sha256"] == case.terminal_sha
    assert summary["gate_rejection_reproduced"] is False
    assert summary["failure_kind"] is None and summary["failure_stage"] is None
    assert summary["failure_detail"] is None
    assert summary["max_abs_x_diff"] == 0.0
    assert type(summary["measurements"]) is dict
    assert summary["measurements"]["success"] is True
    assert ledger._canonical(summary)
    assert case.records == before_records
    assert case.companions == before_companions
    assert case.snapshot is before_snapshot
    assert case.expected_arg == expected and case.action_arg is action
    second = _audit(case)
    assert second == summary and second is not summary
    assert second["measurements"] is not summary["measurements"]
    second["measurements"]["success"] = False
    second["command"] = "HOLD"
    assert _audit(case) == summary


# ---------------------------------------------------------------------------
# All roles, real 0032 chains, mapping gap, repeated bytes, absent oracle
# ---------------------------------------------------------------------------


def test_all_roles_success_real_0032_chains_and_absent_oracle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for index, role in enumerate(("factual", "unchanged", "sham", "correction", "oracle")):
        case = _fixture(tmp_path / role, monkeypatch, role=role)
        result = _audit(case)
        assert result["status"] == "ok"
        assert result["role"] == role
        assert result["role_ordinal"] == rec.ROLE_ORDINALS[role]
        assert result["bundle_sha256"] == BUNDLE
        if role in arm._CONTROL_ROLES:
            assert result["max_abs_x_diff"] == 0.0
            assert result["max_abs_normal_diff"] == 0.0
            assert result["max_abs_other_diff"] == 0.0
            assert case.expected_arg is not None and case.action_arg is None
            assert set(case.companions) == {
                rec._companion_trace_name(0, rec._role_prefix(role))
            }
        else:
            assert result["max_abs_x_diff"] is None
            assert result["max_abs_normal_diff"] is None
            assert result["max_abs_other_diff"] is None
            assert case.expected_arg is None and type(case.action_arg) is bytes
            assert set(case.companions) == {
                rec._companion_input_name(0, rec._role_prefix(role)),
                rec._companion_trace_name(0, rec._role_prefix(role)),
            }
            assert case.companions[
                rec._companion_input_name(0, rec._role_prefix(role))
            ] == case.action_arg
        assert result["received_monotonic"] is not None

    # Mapping gap 32 -> primary 33, plus absent-target oracle companion input.
    gap = _fixture(tmp_path / "gap", monkeypatch, role="factual", ledger_index=32)
    assert gap.position == 33
    gap_result = _audit(gap)
    assert gap_result["ledger_index"] == 32 and gap_result["primary_position"] == 33
    assert gap_result["status"] == "ok"

    absent_snapshot = _snapshot(REAL_POSITION)
    absent_original = absent_snapshot.action_stdin_json
    absent = _fixture(
        tmp_path / "absent-oracle",
        monkeypatch,
        role="oracle",
        ledger_index=REAL_POSITION,
        snapshot=absent_snapshot,
        action_bytes=absent_original,
    )
    comp_input = rec._companion_input_name(REAL_POSITION, rec._role_prefix("oracle"))
    assert absent.companions[comp_input] == absent_original
    input_record = _parse(absent.records[_role_name(absent, "input.json")])
    assert input_record["source"] == "companion"
    assert input_record["companion_basename"] == comp_input
    absent_result = _audit(absent)
    assert absent_result["status"] == "ok" and absent_result["max_abs_x_diff"] is None

    # Repeated identical derived bytes across roles keep distinct names and both stand.
    sham = _fixture(tmp_path / "same-sham", monkeypatch, role="sham")
    correction = _fixture(tmp_path / "same-correction", monkeypatch, role="correction")
    assert sham.action_arg == correction.action_arg
    assert _audit(sham)["status"] == "ok" and _audit(correction)["status"] == "ok"
    message = _rejected(
        sham,
        records=correction.records,
    )
    assert "record key set" in message


# ---------------------------------------------------------------------------
# Arguments, keys, substitutions and companion direction
# ---------------------------------------------------------------------------


def test_argument_types_keys_and_companion_substitutions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    control = _fixture(tmp_path / "control", monkeypatch, role="factual")
    derived = _fixture(tmp_path / "derived", monkeypatch, role="sham")

    # Index / role / digest / snapshot / expected / action argument validation.
    for overrides in (
        {"ledger_index": True},
        {"ledger_index": -1},
        {"ledger_index": 39},
        {"ledger_index": 31, "position": 32},
        {"position": 1},
        {"position": 32},
        {"role": "unknown"},
        {"role": 0},
        {"bundle_sha256": "C" * 64},
        {"terminal_sha256": "0" * 64},
        {"records": [], "companions": {}},
        {"records": {"x": "not-bytes"}},
        {"records": {"x": b"data"}},
        {"companions": {"x": "not-bytes"}},
        {"companions": {"x": b"data"}},
        {"expected_evidence": None},
        {"action_bytes": b"{}"},
        {"snapshot": None},
    ):
        _rejected(control if overrides.get("role", "factual") != "unknown" or "role" not in overrides else derived, **overrides)

    # Position 32 / snapshot type / stage and companion key substitutions.
    _rejected(control, snapshot=dataclasses.replace(control.snapshot, case_json=b"{}"))
    _rejected(control, snapshot=dataclasses.replace(control.snapshot, observation_bin=b"bad"))

    records = dict(control.records)
    remove_name = _role_name(control, "terminal.json")
    del records[remove_name]
    _rejected(control, records=records)

    records = dict(control.records)
    records[_role_name(control, "extra.json")] = b"{}"
    _rejected(control, records=records)

    records = dict(control.records)
    del records[_role_name(control, "stderr.bin")]
    _rejected(control, records=records)

    records = dict(control.records)
    records[_role_name(control, "stderr.bin")] = b"x" * 10
    _rejected(control, records=records)

    # Extra/orphan companions for controls and derived roles.
    extra = dict(control.companions)
    extra[rec._companion_input_name(0, rec._role_prefix("factual"))] = b"{}"
    _rejected(control, companions=extra)
    extra = dict(derived.companions)
    extra[rec._companion_trace_name(0, rec._role_prefix("sham")) + ".extra"] = b"{}"
    _rejected(derived, companions=extra)
    missing = dict(derived.companions)
    missing.pop(rec._companion_input_name(0, rec._role_prefix("sham")))
    _rejected(derived, companions=missing)
    swapped = {
        rec._companion_input_name(0, rec._role_prefix("sham")): derived.companions[
            rec._companion_trace_name(0, rec._role_prefix("sham"))
        ],
        rec._companion_trace_name(0, rec._role_prefix("sham")): derived.companions[
            rec._companion_input_name(0, rec._role_prefix("sham"))
        ],
    }
    _rejected(derived, companions=swapped)

    # Companion bytes substituted without matching record refs.
    comp_input = rec._companion_input_name(0, rec._role_prefix("sham"))
    comp_trace = rec._companion_trace_name(0, rec._role_prefix("sham"))
    bad_input = dict(derived.companions)
    bad_input[comp_input] = _prediction_bytes(GO_PREDICTION)
    _rejected(derived, companions=bad_input)
    bad_trace = dict(derived.companions)
    bad_trace[comp_trace] = b"{}"
    _rejected(derived, companions=bad_trace)

    # Path-like or cross-role companion basenames, rehashed.
    for field, bad in (
        ("input.json", {"companion_basename": "../000000.0-sham.input.json"}),
        ("input.json", {"source": "snapshot", "companion_basename": None}),
        ("trace.json", {"companion_basename": "000000.2-correction.trace.json"}),
    ):
        records, terminal_sha = _mutate_stage(derived, field, lambda obj, bad=bad: obj.update(bad))
        _rejected(derived, records=records, terminal_sha256=terminal_sha)

    # Cross-role records/companions cannot be relabelled.
    _rejected(derived, companions=copy.deepcopy(control.companions))
    _rejected(derived, records=control.records, companions=control.companions)

    # Wrong bundle hash, wrong input bytes in record/companion.
    _rejected(derived, bundle_sha256="d" * 64)
    _rejected(derived, action_bytes=_prediction_bytes(GO_PREDICTION))


# ---------------------------------------------------------------------------
# Geometry / D54 derived IDs and snapshot-derived trace validation
# ---------------------------------------------------------------------------


def test_geometry_ids_reordered_d54_and_geometry_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reordered compiled geometry gives snapshot-derived D54 IDs.
    order = ["screen", "carriage", "obstacle", "table"]
    snapshot = _snapshot(0, geometry_order=order)
    contacts = [[5, 1, 0]]  # reordered carriage-screen, valid
    trace_bytes, summary = _trace(0, "HOLD", contacts)

    def behavior(position, role, chosen, sink, snapshot, expected):
        _evidence, raw = _reply(chosen)
        assert sink("input", chosen) is None
        assert sink("exchange", _exchange(len(chosen), stdout=raw)) is None
        assert sink("trace", trace_bytes) is None
        return arm.ArmOutcome(
            position=position, role=role, command="HOLD", measurements=summary
        )

    reordered = _fixture(
        tmp_path / "reordered",
        monkeypatch,
        role="sham",
        snapshot=snapshot,
        behavior=behavior,
    )
    result = _audit(reordered)
    assert result["status"] == "ok" and result["measurements"]["other_contact"] is True

    # Old standard IDs (carriage-screen 1,2) are not valid for reordered geometry.
    bad_contacts = [[5, 1, 2]]
    bad_trace, bad_summary = _trace(0, "HOLD", bad_contacts)

    def bad_behavior(position, role, chosen, sink, snapshot, expected):
        _evidence, raw = _reply(chosen)
        assert sink("input", chosen) is None
        assert sink("exchange", _exchange(len(chosen), stdout=raw)) is None
        assert sink("trace", bad_trace) is None
        return arm.ArmOutcome(
            position=position, role=role, command="HOLD", measurements=bad_summary
        )

    bad_case = _fixture(
        tmp_path / "reordered-bad",
        monkeypatch,
        role="sham",
        snapshot=snapshot,
        behavior=bad_behavior,
    )
    assert "fresh trace rejected" in _rejected(bad_case)

    # Geometry count/type/name/presence/timestep mutations rejected by the auditor.
    invalid_geometries = []
    geo = _geometry_dict(0)
    geo["compiled"]["geom_names"][0] = "unknown"
    invalid_geometries.append(geo)
    geo = _geometry_dict(0)
    geo["compiled"]["geom_type"][0] = 2
    invalid_geometries.append(geo)
    geo = _geometry_dict(0)
    geo["compiled"]["ngeom"] = 3
    invalid_geometries.append(geo)
    geo = _geometry_dict(0)
    geo["compiled"]["timestep"] = 0.003
    invalid_geometries.append(geo)
    geo = _geometry_dict(0)
    geo["compiled"]["geom_size"][0][0] = 10**400
    invalid_geometries.append(geo)
    geo = _geometry_dict(0)
    geo["screen_mm"] = [float(v) for v in geo["screen_mm"]]
    invalid_geometries.append(geo)
    geo = _geometry_dict(0)
    geo["obstacle_mm"][0] = float(geo["obstacle_mm"][0])
    invalid_geometries.append(geo)
    geo = _geometry_dict(16)  # absent obstacle
    geo["compiled"]["geom_names"].append("obstacle")
    invalid_geometries.append(geo)
    geo = _geometry_dict(0)
    geo["obstacle_mm"] = None
    invalid_geometries.append(geo)
    for index, bad_geometry in enumerate(invalid_geometries):
        bad_snapshot = _snapshot(
            0, geometry_bytes=_encode_geometry(bad_geometry)
        )
        case = _fixture(
            tmp_path / f"bad-geo-{index}",
            monkeypatch,
            role="factual",
            snapshot=bad_snapshot,
            expected_evidence=_expected(0),
        )
        message = _rejected(case)
        assert "geometry" in message


def test_internally_rehashed_d54_contact_violations_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for contacts, reason in (
        ([[0, 0, 2]], "illegal pair"),  # table-screen not allowed
        ([[0, 1, 0]] * 51, "pair bound"),  # >50 per interval
    ):
        case = _fixture(tmp_path / reason.replace(" ", "-"), monkeypatch, role="sham")
        new_trace, new_summary = _trace(0, "HOLD", contacts)

        def update_terminal(obj, new_summary=new_summary):
            obj["measurements"] = new_summary

        records, companions, terminal_sha = _replace_trace(
            case, new_trace, update_terminal
        )
        # Hashes and anchors are internally consistent before the semantic check.
        for key in (records, companions):
            pass
        message = _rejected(
            case, records=records, companions=companions, terminal_sha256=terminal_sha
        )
        assert "fresh trace rejected" in message


# ---------------------------------------------------------------------------
# Failures: reproduced gates vs report-only, prefixes, timeouts
# ---------------------------------------------------------------------------


def test_failure_paths_reproduction_report_only_and_prefix_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reconstruction failure: start only, report-only.
    def recon_behavior(position, role, chosen, sink, snapshot, expected):
        raise arm.ArmFailure("reconstruction", "xml", "fresh WORLD XML differs from snapshot")

    recon = _fixture(tmp_path / "recon", monkeypatch, behavior=recon_behavior)
    assert recon.failure is not None
    assert set(recon.records) == {
        _role_name(recon, "start.json"), _role_name(recon, "terminal.json")
    }
    assert recon.companions == {}
    result = _audit(recon)
    assert result["status"] == "failed"
    assert result["failure_kind"] == "reconstruction"
    assert result["failure_stage"] == "xml"
    assert result["failure_detail"] == "fresh WORLD XML differs from snapshot"
    assert result["gate_rejection_reproduced"] is False
    assert result["received_monotonic"] is None
    assert result["command"] is None and result["measurements"] is None
    assert result["max_abs_x_diff"] is None

    # Transport non-Exchange at exchange: through input only, report-only.
    def transport_exchange_behavior(position, role, chosen, sink, snapshot, expected):
        assert sink("input", chosen) is None
        raise arm.ArmFailure(
            "transport_response", "exchange", "transport did not return an exact Exchange"
        )

    tr_ex = _fixture(
        tmp_path / "tr-exchange", monkeypatch, role="correction",
        behavior=transport_exchange_behavior,
    )
    assert set(tr_ex.records) == {
        _role_name(tr_ex, "start.json"), _role_name(tr_ex, "input.json"),
        _role_name(tr_ex, "terminal.json"),
    }
    assert set(tr_ex.companions) == {
        rec._companion_input_name(0, rec._role_prefix("correction"))
    }
    result = _audit(tr_ex)
    assert result["status"] == "failed" and result["failure_kind"] == "transport_response"
    assert result["failure_stage"] == "exchange"
    assert result["gate_rejection_reproduced"] is False
    assert result["received_monotonic"] is None

    # Malformed reply at response: reproduce 0027 rejection.
    def malformed_behavior(position, role, chosen, sink, snapshot, expected):
        assert sink("input", chosen) is None
        exchange = _exchange(len(chosen), stdout=b"not json\n")
        assert sink("exchange", exchange) is None
        try:
            response.validate_action(chosen, exchange)
        except ValueError as exc:
            raise arm.ArmFailure("transport_response", "response", _short(exc)) from None
        raise AssertionError("malformed reply accepted")

    malformed = _fixture(
        tmp_path / "malformed", monkeypatch, role="correction", behavior=malformed_behavior
    )
    result = _audit(malformed)
    assert result["status"] == "failed" and result["failure_kind"] == "transport_response"
    assert result["failure_stage"] == "response"
    assert result["gate_rejection_reproduced"] is True
    assert result["failure_detail"] == malformed.failure.detail
    assert "not strict JSON" in result["failure_detail"]

    # Non-ok timeout with cleanup beyond 60 s but remaining bundle time: on-time local.
    timeout_clock = None

    def make_clock():
        class C:
            def __init__(self):
                self.now = 1000.0
            def __call__(self):
                return self.now
        return C()

    timeout_clock = make_clock()

    def timeout_behavior(position, role, chosen, sink, snapshot, expected):
        assert sink("input", chosen) is None
        timeout_clock.now = 1070.0
        exchange = _exchange(
            len(chosen),
            stdout=b"",
            stderr=b"",
            status="timeout",
            exit_code=None,
            input_bytes_sent=0,
            elapsed=65.0,
            diagnostic="effective deadline reached",
        )
        assert sink("exchange", exchange) is None
        timeout_clock.now = 1071.0
        try:
            response.validate_action(chosen, exchange)
        except ValueError as exc:
            raise arm.ArmFailure("transport_response", "response", _short(exc)) from None
        raise AssertionError("timeout exchange accepted")

    timeout = _fixture(
        tmp_path / "timeout", monkeypatch, role="correction",
        behavior=timeout_behavior, clock=timeout_clock, deadline=1200.0,
    )
    result = _audit(timeout)
    assert result["status"] == "failed"
    assert result["monotonic_start"] == 1000.0
    assert result["received_monotonic"] == 1070.0
    assert result["completed_monotonic"] == 1071.0
    assert result["effective_deadline"] == 1200.0
    assert result["gate_rejection_reproduced"] is True
    exchange_obj = _parse(timeout.records[_role_name(timeout, "exchange.json")])
    assert exchange_obj["status"] == "timeout" and exchange_obj["elapsed"] == 65.0

    # Solver failure: reported only, decision gate passed for a control.
    def solver_behavior(position, role, chosen, sink, snapshot, expected):
        evidence, raw = _reply(chosen)
        assert sink("input", chosen) is None
        assert sink("exchange", _exchange(len(chosen), stdout=raw)) is None
        if role in arm._CONTROL_ROLES:
            replay.check_decision(
                position=position, snapshot=snapshot, action_stdin=chosen,
                evidence=evidence, expected_decision=expected.decision_json,
            )
        raise arm.ArmFailure("solver", "motion", "synthetic solver failure")

    solver = _fixture(
        tmp_path / "solver", monkeypatch, role="factual", behavior=solver_behavior
    )
    result = _audit(solver)
    assert result["status"] == "failed" and result["failure_kind"] == "solver"
    assert result["failure_stage"] == "motion"
    assert result["gate_rejection_reproduced"] is False
    assert result["failure_detail"] == "synthetic solver failure"

    # Decision failure: controls only, reproduce 0025 rejection.
    wrong_expected = _expected(0)
    decision_bytes = json.loads(wrong_expected.decision_json)
    decision_bytes["decision"] = "HOLD" if decision_bytes["decision"] == "GO" else "GO"
    wrong_expected = snapshot_module.ExpectedEvidence(
        decision_json=pilot._strict_pretty(decision_bytes),
        trace_json=wrong_expected.trace_json,
    )

    def decision_behavior(position, role, chosen, sink, snapshot, expected):
        evidence, raw = _reply(chosen)
        assert sink("input", chosen) is None
        assert sink("exchange", _exchange(len(chosen), stdout=raw)) is None
        try:
            replay.check_decision(
                position=position, snapshot=snapshot, action_stdin=chosen,
                evidence=evidence, expected_decision=expected.decision_json,
            )
        except ValueError as exc:
            raise arm.ArmFailure("decision", "decision", _short(exc)) from None
        raise AssertionError("decision mismatch accepted")

    decision_case = _fixture(
        tmp_path / "decision", monkeypatch, role="factual",
        expected_evidence=wrong_expected, behavior=decision_behavior,
    )
    result = _audit(decision_case)
    assert result["status"] == "failed" and result["failure_kind"] == "decision"
    assert result["gate_rejection_reproduced"] is True
    assert result["failure_detail"] == decision_case.failure.detail

    # Trace comparison failure: controls only, fresh valid, reproduce 0025 rejection.
    expected_go = _expected(0)
    hold_trace, _summary = _trace(0, "HOLD")
    wrong_trace_expected = snapshot_module.ExpectedEvidence(
        decision_json=expected_go.decision_json, trace_json=hold_trace
    )

    def trace_behavior(position, role, chosen, sink, snapshot, expected):
        evidence, raw = _reply(chosen)
        trace_bytes, _summary = _trace(position, evidence["decision"])
        assert sink("input", chosen) is None
        assert sink("exchange", _exchange(len(chosen), stdout=raw)) is None
        replay.check_decision(
            position=position, snapshot=snapshot, action_stdin=chosen,
            evidence=evidence, expected_decision=expected.decision_json,
        )
        assert sink("trace", trace_bytes) is None
        try:
            replay.check_trace(
                position=position, decision=evidence["decision"],
                fresh_trace=trace_bytes, expected_trace=expected.trace_json,
            )
        except ValueError as exc:
            raise arm.ArmFailure("trace", "comparison", _short(exc)) from None
        raise AssertionError("trace mismatch accepted")

    trace_case = _fixture(
        tmp_path / "trace-failure", monkeypatch, role="factual",
        expected_evidence=wrong_trace_expected, behavior=trace_behavior,
    )
    assert set(trace_case.companions) == {
        rec._companion_trace_name(0, rec._role_prefix("factual"))
    }
    result = _audit(trace_case)
    assert result["status"] == "failed" and result["failure_kind"] == "trace"
    assert result["failure_stage"] == "comparison"
    assert result["gate_rejection_reproduced"] is True
    assert result["failure_detail"] == trace_case.failure.detail
    assert result["measurements"] is None and result["max_abs_x_diff"] is None


def test_masked_trace_faults_and_impossible_failure_prefixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Valid trace failure fixture, then replace trace with integrity/format faults.
    expected_go = _expected(0)
    hold_trace, _summary = _trace(0, "HOLD")
    wrong_expected = snapshot_module.ExpectedEvidence(
        decision_json=expected_go.decision_json, trace_json=hold_trace
    )

    def trace_behavior(position, role, chosen, sink, snapshot, expected):
        evidence, raw = _reply(chosen)
        trace_bytes, _summary = _trace(position, evidence["decision"])
        assert sink("input", chosen) is None
        assert sink("exchange", _exchange(len(chosen), stdout=raw)) is None
        replay.check_decision(
            position=position, snapshot=snapshot, action_stdin=chosen,
            evidence=evidence, expected_decision=expected.decision_json,
        )
        assert sink("trace", trace_bytes) is None
        try:
            replay.check_trace(
                position=position, decision=evidence["decision"],
                fresh_trace=trace_bytes, expected_trace=expected.trace_json,
            )
        except ValueError as exc:
            raise arm.ArmFailure("trace", "comparison", _short(exc)) from None
        raise AssertionError("trace mismatch accepted")

    base = _fixture(
        tmp_path / "base", monkeypatch, role="factual",
        expected_evidence=wrong_expected, behavior=trace_behavior,
    )
    assert _audit(base)["gate_rejection_reproduced"] is True

    # Malformed JSON trace, D54-violating trace and pretty noncanonical trace.
    pretty = _encode(_parse(base.companions[rec._companion_trace_name(0, "0-factual")]))
    pretty_json = (json.dumps(_parse(pretty), allow_nan=False, sort_keys=True, indent=2) + "\n").encode()
    illegal_trace, _summary2 = _trace(0, "GO", [[0, 0, 2]])
    for label, replacement in (
        ("malformed", b"{\"bad\":true}"),
        ("d54", illegal_trace),
        ("noncanonical", pretty_json),
    ):
        records, companions, terminal_sha = _replace_trace(base, replacement)
        message = _rejected(
            base, records=records, companions=companions, terminal_sha256=terminal_sha
        )
        assert "fresh trace rejected" in message

    # Reconstruction failure with input extra or deadline kind / wrong stage.
    def recon(position, role, chosen, sink, snapshot, expected):
        raise arm.ArmFailure("reconstruction", "xml", "fresh WORLD XML differs from snapshot")

    recon_case = _fixture(tmp_path / "recon", monkeypatch, behavior=recon)
    assert _audit(recon_case)["status"] == "failed"

    for field, value in (
        ("failure_kind", "deadline"),
        ("failure_stage", "motion"),
        ("command", "GO"),
        ("measurements", {}),
        ("max_abs_x_diff", 0.0),
        ("failure_detail", "a  b"),
        ("failure_detail", "x" * 241),
    ):
        records, terminal_sha = _mutate_terminal(
            recon_case, lambda obj, field=field, value=value: obj.__setitem__(field, value)
        )
        _rejected(recon_case, records=records, terminal_sha256=terminal_sha)

    # Prior stage mismatch.
    records = dict(recon_case.records)
    term = _parse(records[_role_name(recon_case, "terminal.json")])
    term["prior_stage"] = "input"
    records[_role_name(recon_case, "terminal.json")] = _encode(term)
    _rejected(
        recon_case, records=records,
        terminal_sha256=_sha(records[_role_name(recon_case, "terminal.json")]),
    )

    # Success terminal rewritten to failed trace comparison (false failure).
    success = _fixture(tmp_path / "success", monkeypatch, role="factual")
    OK_go = _audit(success)

    def make_false_failure(obj):
        obj.update(
            {
                "status": "failed",
                "command": None,
                "measurements": None,
                "max_abs_x_diff": None,
                "max_abs_normal_diff": None,
                "max_abs_other_diff": None,
                "failure_kind": "trace",
                "failure_stage": "comparison",
                "failure_detail": "trace x_m mismatch",
            }
        )

    records, terminal_sha = _mutate_terminal(success, make_false_failure)
    assert "not reproduced" in _rejected(
        success, records=records, terminal_sha256=terminal_sha
    )

    # Success terminal rewritten to failed solver while trace prefix remains.
    def make_bad_solver_failure(obj):
        obj.update(
            {
                "status": "failed",
                "command": None,
                "measurements": None,
                "max_abs_x_diff": None,
                "max_abs_normal_diff": None,
                "max_abs_other_diff": None,
                "failure_kind": "solver",
                "failure_stage": "motion",
                "failure_detail": "solver failure",
            }
        )

    records, terminal_sha = _mutate_terminal(success, make_bad_solver_failure)
    _rejected(success, records=records, terminal_sha256=terminal_sha)

    # Success with failure fields or failed with success fields.
    records, terminal_sha = _mutate_terminal(
        success, lambda obj: obj.__setitem__("failure_kind", "solver")
    )
    _rejected(success, records=records, terminal_sha256=terminal_sha)

    # Decision / trace failures are controls-only.
    derived = _fixture(tmp_path / "derived-fail", monkeypatch, role="sham")

    def make_derived_decision_failure(obj):
        obj.update(
            {
                "status": "failed",
                "command": None,
                "measurements": None,
                "max_abs_x_diff": None,
                "max_abs_normal_diff": None,
                "max_abs_other_diff": None,
                "failure_kind": "decision",
                "failure_stage": "decision",
                "failure_detail": "decision mismatch",
            }
        )

    records, terminal_sha = _mutate_terminal(derived, make_derived_decision_failure)
    records, terminal_sha = _resign(records)
    _rejected(derived, records=records, terminal_sha256=terminal_sha)

    # Failed exchange response with valid reply must be rejected (not a 0027 rejection).
    def response_fabrication(position, role, chosen, sink, snapshot, expected):
        evidence, raw = _reply(chosen)
        assert sink("input", chosen) is None
        assert sink("exchange", _exchange(len(chosen), stdout=raw)) is None
        raise arm.ArmFailure("transport_response", "response", "synthetic response failure")

    fabricated = _fixture(
        tmp_path / "fabricated-response", monkeypatch, role="correction",
        behavior=response_fabrication,
    )
    assert "not reproduced" in _rejected(fabricated)

    # Verify the valid success result was unchanged.
    assert _audit(success) == OK_go


# ---------------------------------------------------------------------------
# Rehashed semantic mutations: command, measurements, maxima, D54, expected
# ---------------------------------------------------------------------------


def test_internally_rehashed_semantic_mutations_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    control = _fixture(tmp_path / "control", monkeypatch, role="factual")
    assert _audit(control)["status"] == "ok"

    # Fabricated command with consistent hashes/anchors.
    records, terminal_sha = _mutate_terminal(
        control, lambda obj: obj.__setitem__("command", "HOLD")
    )
    _rejected(control, records=records, terminal_sha256=terminal_sha)

    # Fabricated measurements (value and native type bool/int).
    for mutation in (
        lambda obj: obj["measurements"].__setitem__("success", False),
        lambda obj: obj["measurements"].__setitem__("success", 1),
        lambda obj: obj["measurements"].__setitem__("peak_normal_n", 1.0),
        lambda obj: obj["measurements"].__setitem__("peak_normal_n", 0),
    ):
        records, terminal_sha = _mutate_terminal(control, mutation)
        _rejected(control, records=records, terminal_sha256=terminal_sha)

    # Fabricated maxima and typed maxima.
    for mutation in (
        lambda obj: obj.__setitem__("max_abs_x_diff", 0.1),
        lambda obj: obj.__setitem__("max_abs_x_diff", -0.0),
        lambda obj: obj.__setitem__("max_abs_x_diff", 0),
    ):
        records, terminal_sha = _mutate_terminal(control, mutation)
        _rejected(control, records=records, terminal_sha256=terminal_sha)

    # Wrong control outcome: expected trace for the opposite command.
    hold_trace, _summary = _trace(0, "HOLD")
    wrong_expected = snapshot_module.ExpectedEvidence(
        decision_json=control.expected_arg.decision_json,
        trace_json=hold_trace,
    )
    _rejected(control, expected_evidence=wrong_expected)
    # Wrong expected decision fields (malformed expected data).
    _rejected(
        control,
        expected_evidence=snapshot_module.ExpectedEvidence(
            decision_json=b"{}", trace_json=control.expected_arg.trace_json
        ),
    )

    # Non-control maxima must be null.
    derived = _fixture(tmp_path / "derived", monkeypatch, role="sham")
    records, terminal_sha = _mutate_terminal(
        derived, lambda obj: obj.__setitem__("max_abs_x_diff", 0.0)
    )
    _rejected(derived, records=records, terminal_sha256=terminal_sha)

    # Fabricated non-control measurements with consistent hashes.
    records, terminal_sha = _mutate_terminal(
        derived, lambda obj: obj["measurements"].__setitem__("other_contact", True)
    )
    _rejected(derived, records=records, terminal_sha256=terminal_sha)

    # Fabricated failure detail / stage changes with rehashed chain.
    def rejected_response(position, role, chosen, sink, snapshot, expected):
        assert sink("input", chosen) is None
        exchange = _exchange(len(chosen), stdout=b"not json\n")
        assert sink("exchange", exchange) is None
        try:
            response.validate_action(chosen, exchange)
        except ValueError as exc:
            raise arm.ArmFailure("transport_response", "response", _short(exc)) from None
        raise AssertionError("malformed reply accepted")

    failure_case = _fixture(
        tmp_path / "failure", monkeypatch, role="correction",
        behavior=rejected_response,
    )
    assert _audit(failure_case)["gate_rejection_reproduced"] is True
    records, terminal_sha = _mutate_terminal(
        failure_case, lambda obj: obj.__setitem__("failure_detail", "fabricated detail")
    )
    _rejected(failure_case, records=records, terminal_sha256=terminal_sha)
    records, terminal_sha = _mutate_terminal(
        failure_case, lambda obj: obj.__setitem__("failure_kind", "solver")
    )
    _rejected(failure_case, records=records, terminal_sha256=terminal_sha)


# ---------------------------------------------------------------------------
# Clock, UTC, elapsed and deadline bounds
# ---------------------------------------------------------------------------


def test_clock_utc_and_deadline_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _fixture(tmp_path / "base", monkeypatch, role="factual")
    assert _audit(case)["status"] == "ok"

    # Valid boundary: equality start == receive == terminal < effective == start+300.
    records, terminal_sha = _apply_monotonic(
        case,
        start=1000.0,
        received=1000.0,
        elapsed=0.0,
        completed=1000.0,
        effective=1300.0,
    )
    assert _audit(case, records=records, terminal_sha256=terminal_sha)["status"] == "ok"

    # Valid elapsed equal to start-to-receive span.
    records, terminal_sha = _apply_monotonic(
        case,
        start=1000.0,
        received=1010.0,
        elapsed=10.0,
        completed=1020.0,
        effective=1300.0,
    )
    assert _audit(case, records=records, terminal_sha256=terminal_sha)["status"] == "ok"

    # Invalid monotonic orders/bounds.
    for changes in (
        {"start": 1001.0, "received": 1000.0, "completed": 1000.0, "effective": 1300.0},
        {"start": 1000.0, "received": 1001.0, "completed": 1000.0, "effective": 1300.0},
        {"start": 1000.0, "received": 1000.0, "completed": 1300.0, "effective": 1300.0},
        {"start": 1000.0, "received": 1000.0, "completed": 1301.0, "effective": 1300.0},
        {"start": 1000.0, "received": 1000.0, "completed": 1001.0, "effective": 1300.1},
        {"start": 1000.0, "received": 1000.0, "completed": 1001.0, "effective": 1001.0},
        {"start": 1000.0, "received": 1000.0, "elapsed": 0.1, "completed": 1001.0, "effective": 1300.0},
        {"start": 1000.0, "received": 1000.0, "elapsed": -0.1, "completed": 1001.0, "effective": 1300.0},
    ):
        records, terminal_sha = _apply_monotonic(case, **changes)
        _rejected(case, records=records, terminal_sha256=terminal_sha)

    # Typed monotonic/numeric fields (int, bool where float required).
    for field, bad in (
        ("monotonic_start", 1000),
        ("monotonic_start", True),
        ("effective_deadline", 1200),
    ):
        records, terminal_sha = _mutate_stage(
            case, "start.json", lambda obj, field=field, bad=bad: obj.__setitem__(field, bad)
        )
        _rejected(case, records=records, terminal_sha256=terminal_sha)
    for field, bad in (
        ("elapsed", 0),
        ("elapsed", True),
        ("received_monotonic", 1000),
        ("input_bytes_sent", True),
    ):
        records, terminal_sha = _mutate_stage(
            case, "exchange.json",
            lambda obj, field=field, bad=bad: obj.__setitem__(field, bad),
        )
        _rejected(case, records=records, terminal_sha256=terminal_sha)
    records, terminal_sha = _mutate_terminal(
        case, lambda obj: obj.__setitem__("completed_monotonic", 2000)
    )
    _rejected(case, records=records, terminal_sha256=terminal_sha)

    # Invalid / unordered UTC timestamps.
    for field, bad in (
        ("started_utc", "2026-12-16T00:00:00Z"),
        ("started_utc", "not-a-time"),
        ("started_utc", "9999-12-31T23:59:59.999999Z"),
    ):
        records, terminal_sha = _mutate_stage(
            case, "start.json", lambda obj, field=field, bad=bad: obj.__setitem__(field, bad)
        )
        _rejected(case, records=records, terminal_sha256=terminal_sha)
    records, terminal_sha = _mutate_terminal(
        case, lambda obj: obj.__setitem__("completed_utc", "2020-01-01T00:00:00.000000Z")
    )
    _rejected(case, records=records, terminal_sha256=terminal_sha)
    records, terminal_sha = _mutate_terminal(
        case, lambda obj: obj.__setitem__("completed_utc", "2026-12-16T00:00:00Z")
    )
    _rejected(case, records=records, terminal_sha256=terminal_sha)


# ---------------------------------------------------------------------------
# Canonicality, native types and 0032 byte caps
# ---------------------------------------------------------------------------


def test_canonicality_native_types_and_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    control = _fixture(tmp_path / "control", monkeypatch, role="factual")
    derived = _fixture(tmp_path / "derived", monkeypatch, role="sham")

    # Noncanonical metadata (pretty, trailing LF, duplicate key, nonfinite token).
    pretty = (json.dumps(_parse(control.records[_role_name(control, "start.json")]), sort_keys=True, indent=2) + "\n").encode()
    records = dict(control.records)
    records[_role_name(control, "start.json")] = pretty
    _rejected(control, records=records, terminal_sha256=control.terminal_sha)

    for raw in (
        b'{"schema":"prism-attribution-arm-terminal-v1"} ',
        b'{"a":1,"a":2}',
        b'{"a":NaN}',
        b'{"a":1e400}',
        b'{"a":1}\n',
    ):
        records = dict(control.records)
        records[_role_name(control, "terminal.json")] = raw
        _rejected(control, records=records, terminal_sha256=_sha(raw))

    for stage in ("input.json", "exchange.json", "trace.json"):
        obj = _parse(control.records[_role_name(control, stage)])
        raw = (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode()
        records = dict(control.records)
        records[_role_name(control, stage)] = raw
        _rejected(control, records=records, terminal_sha256=control.terminal_sha)

    # Native type coercions in metadata.
    for stage, field, bad in (
        ("start.json", "ledger_index", True),
        ("start.json", "ledger_index", 0.0),
        ("start.json", "input_size", False),
        ("start.json", "monotonic_start", "1000.0"),
        ("exchange.json", "stdout_overflow", 0),
        ("exchange.json", "status", "OK"),
        ("trace.json", "trace_size", True),
        ("terminal.json", "status", None),
        ("terminal.json", "measurements", []),
    ):
        records, terminal_sha = _mutate_stage(
            control, stage, lambda obj, field=field, bad=bad: obj.__setitem__(field, bad)
        )
        _rejected(control, records=records, terminal_sha256=terminal_sha)

    # 0032 caps checked before parsing: oversized raw streams / metadata / companions.
    for stage, size in (("stdout.bin", rec.MAX_STDOUT_BYTES + 1), ("stderr.bin", rec.MAX_STDERR_BYTES + 1)):
        records = dict(control.records)
        records[_role_name(control, stage)] = b"x" * size
        _rejected(control, records=records, terminal_sha256=control.terminal_sha)

    records = dict(control.records)
    records[_role_name(control, "start.json")] = b"{" + b" " * (rec.MAX_METADATA_BYTES + 1) + b"}"
    _rejected(control, records=records, terminal_sha256=control.terminal_sha)

    comp_input = rec._companion_input_name(0, rec._role_prefix("sham"))
    comp_trace = rec._companion_trace_name(0, rec._role_prefix("sham"))
    companions = dict(derived.companions)
    companions[comp_input] = b"x" * (rec.MAX_COMPANION_INPUT_BYTES + 1)
    _rejected(derived, companions=companions)
    companions = dict(derived.companions)
    companions[comp_trace] = b"x" * (rec.MAX_TRACE_BYTES + 1)
    _rejected(derived, companions=companions)


# ---------------------------------------------------------------------------
# D59 fatal exceptions and bounded diagnostics
# ---------------------------------------------------------------------------


def test_d59_fatal_errors_propagate_and_errors_are_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _fixture(tmp_path / "case", monkeypatch, role="factual")
    assert _audit(case)["status"] == "ok"

    real_validate = audit._response.validate_action
    for exc_type in (MemoryError, KeyboardInterrupt, OSError):
        exc = exc_type("synthetic fatal")
        monkeypatch.setattr(
            audit._response, "validate_action",
            lambda *a, _exc=exc, **k: (_ for _ in ()).throw(_exc),
        )
        with pytest.raises(exc_type) as caught:
            _audit(case)
        assert caught.value is exc
    monkeypatch.setattr(audit._response, "validate_action", real_validate)

    capacity = ledger.LedgerCapacityError("synthetic capacity")
    monkeypatch.setattr(
        audit._ledger, "_parse_utc",
        lambda *a, **k: (_ for _ in ()).throw(capacity),
    )
    with pytest.raises(ledger.LedgerCapacityError) as caught:
        _audit(case)
    assert caught.value is capacity

    # Error context is bounded and does not dump inputs.
    huge = b'{"schema":"' + b"A" * 10000
    records = dict(case.records)
    records[_role_name(case, "start.json")] = huge
    with pytest.raises(ValueError) as caught:
        _audit(case, records=records)
    message = str(caught.value)
    assert len(message) <= 400
    assert "A" * 50 not in message


def test_control_maxima_capacity_error_identity_factual_and_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_canonical = audit._ledger._canonical
    for role in ("factual", "unchanged"):
        case = _fixture(tmp_path / role, monkeypatch, role=role)
        assert _audit(case)["status"] == "ok"
        sentinel = ledger.LedgerCapacityError(f"synthetic {role} maxima capacity")

        def trap(value, _sentinel=sentinel):
            if type(value) is float and value == 0.0:
                raise _sentinel
            return real_canonical(value)

        monkeypatch.setattr(audit._ledger, "_canonical", trap)
        try:
            with pytest.raises(ledger.LedgerCapacityError) as caught:
                _audit(case)
            assert caught.value is sentinel
        finally:
            monkeypatch.setattr(audit._ledger, "_canonical", real_canonical)


# ---------------------------------------------------------------------------
# One real 0028 integration on synthetic inputs for software verification
# ---------------------------------------------------------------------------


def _real_snapshot() -> snapshot_module.PreActionSnapshot:
    case = discovery.discovery_cases()[REAL_POSITION]
    world = world_module.World(case)
    payload = {
        "schema": episode_module.SCHEMA_GEOMETRY,
        "task": episode_module.TASK,
        "position": REAL_POSITION,
        "case_digest": case.digest,
        "obstacle_mm": None if case.obstacle_mm is None else [int(v) for v in case.obstacle_mm],
        "screen_mm": [int(v) for v in case.screen_mm],
        "clearance": world_module._clearance(case),
        "compiled": preflight_module._compiled_geometry(world),
    }
    return snapshot_module.PreActionSnapshot(
        case_json=case.to_bytes(),
        world_xml=world.xml.encode("utf-8"),
        geometry_json=preflight_module._strict_json_bytes(payload, pretty=True),
        observation_bin=world.observe().to_bytes(),
        action_stdin_json=_prediction_bytes(GO_PREDICTION),
    )


def test_real_0028_integration_synthetic_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _real_snapshot()
    clean, _canonical = edits._validate_original(snapshot.action_stdin_json)
    evidence = controller.decide(clean)
    decision = evidence["decision"]
    assert decision == "GO"
    case = discovery.discovery_cases()[REAL_POSITION]
    trace = world_module.World(case).execute(go=True)
    trace_payload, _summary = episode_module._trace_payload_and_summary(
        trace, case=case, position=REAL_POSITION, decision="GO"
    )
    expected = snapshot_module.ExpectedEvidence(
        decision_json=_decision_bytes(REAL_POSITION, snapshot, evidence),
        trace_json=pilot._strict_pretty(trace_payload),
    )
    directory, companion = _roots(tmp_path, REAL_POSITION)
    outcome = rec.record_arm(
        directory=directory,
        companion_root=companion,
        ledger_index=REAL_POSITION,
        position=REAL_POSITION,
        bundle_sha256=BUNDLE,
        snapshot=snapshot,
        role="factual",
        deadline=time.monotonic() + 120.0,
        expected_evidence=expected,
    )
    assert outcome.command == "GO"
    prefix = rec._role_prefix("factual")
    records = {
        f"{prefix}.{stage}": (directory / f"{prefix}.{stage}").read_bytes()
        for stage in STAGE_FILES
    }
    comp_trace = rec._companion_trace_name(REAL_POSITION, prefix)
    companions = {comp_trace: (companion / comp_trace).read_bytes()}
    result = audit.audit_arm(
        ledger_index=REAL_POSITION,
        position=REAL_POSITION,
        role="factual",
        bundle_sha256=BUNDLE,
        terminal_sha256=_sha(records[f"{prefix}.terminal.json"]),
        snapshot=snapshot,
        expected_evidence=expected,
        records=records,
        companions=companions,
    )
    assert result["status"] == "ok" and result["command"] == "GO"
    assert result["measurements"]["success"] is True
    assert result["max_abs_x_diff"] == 0.0
    assert result["max_abs_normal_diff"] == 0.0
    assert result["max_abs_other_diff"] == 0.0
    assert result["gate_rejection_reproduced"] is False
    assert result["received_monotonic"] <= result["completed_monotonic"]
