"""Synthetic controls for PRISM-TASK-0028 fresh WORLD and isolated arm execution.

In-memory fixtures are built independently from fresh canonical development WORLD
instances, real local rendering/physics and artificial predictions. No archive, snapshot
loader, discovered prediction, real assessment, mask evidence, detector model, ledger,
monitor, CLI or experimental artifact is read or written. Real bounded ACTION workers
receive only artificial prediction bytes.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import time

import mujoco as mj
import pytest

from prism import attribution_arm as arm
from prism import attribution_edits as edits
from prism import attribution_replay as replay
from prism import attribution_snapshot as snapshot_module
from prism import attribution_transport as transport_module
from prism import controller
from prism import detector as detector_module
from prism import discovery as discovery_module
from prism import discovery_episode as episode_module
from prism import discovery_preflight as preflight_module
from prism import pilot as pilot_module
from prism import world as world_module
from prism.observation import GOAL_X_M, START_X_M, Observation
from prism.world import Trace

CASES = discovery_module.discovery_cases()
POSITION = 16  # absent target, no obstacle, synthetic off-route-free control case
GO_PREDICTION = {"boxes": [], "labels": [], "scores": []}
HOLD_PREDICTION = {
    "boxes": [[130.0, 130.0, 190.0, 190.0]],
    "labels": [1],
    "scores": [0.5],
}
UTC = "2026-12-16T00:00:00.000000Z"
TIMINGS = {"prepare_ms": 1.0, "inference_ms": 2.0, "action_ms": 3.0}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _action_bytes(prediction: dict) -> bytes:
    return pilot_module._prediction_payload(prediction)


def _pretty(payload: object) -> bytes:
    return pilot_module._strict_pretty(payload)


@functools.lru_cache(maxsize=None)
def _snapshot_for_bytes(position: int, action_bytes: bytes) -> snapshot_module.PreActionSnapshot:
    case = CASES[position]
    world = world_module.World(case)
    clearance = world_module._clearance(case)
    compiled = preflight_module._compiled_geometry(world)
    assert type(compiled) is dict
    geometry_payload = {
        "schema": episode_module.SCHEMA_GEOMETRY,
        "task": episode_module.TASK,
        "position": position,
        "case_digest": case.digest,
        "obstacle_mm": None
        if case.obstacle_mm is None
        else [int(value) for value in case.obstacle_mm],
        "screen_mm": [int(value) for value in case.screen_mm],
        "clearance": clearance,
        "compiled": compiled,
    }
    geometry_bytes = preflight_module._strict_json_bytes(geometry_payload, pretty=True)
    observation = world.observe().to_bytes()
    return snapshot_module.PreActionSnapshot(
        case_json=case.to_bytes(),
        world_xml=world.xml.encode("utf-8"),
        geometry_json=geometry_bytes,
        observation_bin=observation,
        action_stdin_json=action_bytes,
    )


def _snapshot(position: int, prediction: dict) -> snapshot_module.PreActionSnapshot:
    return _snapshot_for_bytes(position, _action_bytes(prediction))


def _decision_bytes(
    position: int, snapshot: snapshot_module.PreActionSnapshot, evidence: dict
) -> bytes:
    case = CASES[position]
    clean, canonical = edits._validate_original(snapshot.action_stdin_json)
    observation = Observation.from_bytes(snapshot.observation_bin)
    observation_sha = _sha(snapshot.observation_bin)
    pixel_sha = _sha(observation.pixels)
    action_sha = _sha(canonical)
    route = bool(pilot_module._route_intersection(case))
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
        "stage_timings_ms": dict(TIMINGS),
    }
    return _pretty(payload)


@functools.lru_cache(maxsize=None)
def _expected_evidence_for_bytes(
    position: int, action_bytes: bytes
) -> snapshot_module.ExpectedEvidence:
    snapshot = _snapshot_for_bytes(position, action_bytes)
    clean, _canonical = edits._validate_original(action_bytes)
    evidence = controller.decide(clean)
    decision = evidence["decision"]
    case = CASES[position]
    trace = world_module.World(case).execute(go=decision == "GO")
    trace_payload, _summary = episode_module._trace_payload_and_summary(
        trace, case=case, position=position, decision=decision
    )
    return snapshot_module.ExpectedEvidence(
        decision_json=_decision_bytes(position, snapshot, evidence),
        trace_json=_pretty(trace_payload),
    )


def _expected_evidence(position: int, prediction: dict) -> snapshot_module.ExpectedEvidence:
    return _expected_evidence_for_bytes(position, _action_bytes(prediction))


def _controller_reply(action_bytes: bytes) -> bytes:
    clean, _canonical = edits._validate_original(action_bytes)
    evidence = controller.decide(clean)
    return (
        json.dumps(
            evidence,
            allow_nan=False,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        + b"\n"
    )


def _ok_exchange(action_bytes: bytes, *, elapsed: float = 0.01) -> transport_module.Exchange:
    return transport_module.Exchange(
        status="ok",
        stdout=_controller_reply(action_bytes),
        stderr=b"",
        stdout_overflow=False,
        stderr_overflow=False,
        input_bytes_sent=len(action_bytes),
        exit_code=0,
        elapsed=float(elapsed),
        diagnostic=None,
    )


class _Clock:
    def __init__(self, now: float) -> None:
        self.now = float(now)

    def __call__(self) -> float:
        return self.now


class _Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []
        self.fail_on: str | None = None
        self.fail_exc: BaseException | None = None
        self.on_stage: dict[str, object] = {}

    def __call__(self, stage: str, value: object) -> None:
        self.events.append((stage, value))
        hook = self.on_stage.get(stage)
        if callable(hook):
            hook(stage, value)
        if self.fail_on == stage:
            assert self.fail_exc is not None
            raise self.fail_exc

    @property
    def stages(self) -> list[str]:
        return [stage for stage, _value in self.events]


@functools.lru_cache(maxsize=None)
def _geom_ids(position: int) -> dict[str, int | None]:
    world = world_module.World(CASES[position])
    ids: dict[str, int | None] = {}
    for name in ("table", "carriage", "screen", "obstacle"):
        value = int(mj.mj_name2id(world._model, int(mj.mjtObj.mjOBJ_GEOM), name))
        ids[name] = value if value >= 0 else None
    return ids


def _synthetic_trace(
    contacts: tuple[tuple[int, int, int], ...] = (),
    *,
    decision: str = "HOLD",
) -> Trace:
    if decision == "GO":
        x = [START_X_M + (GOAL_X_M - START_X_M) * i / 1500.0 for i in range(1501)]
        x[0] = START_X_M
        x[-1] = GOAL_X_M
    else:
        x = [START_X_M] * 1501
    return Trace(
        x_m=tuple(float(value) for value in x),
        normal_n=(0.0,) * 1500,
        other_normal_n=(0.0,) * 1500,
        other_contacts=tuple(tuple(item) for item in contacts),
    )


def _recording_world(monkeypatch: pytest.MonkeyPatch, records: list):
    base = world_module.World

    class RecorderWorld(base):
        def __init__(self, case):
            super().__init__(case)
            self.observe_calls = 0
            self.execute_calls = []
            records.append(self)

        def observe(self):
            self.observe_calls += 1
            return super().observe()

        def execute(self, *, go):
            self.execute_calls.append(go)
            return super().execute(go=go)

    monkeypatch.setattr(arm, "World", RecorderWorld)
    return RecorderWorld


# ---------------------------------------------------------------------------
# Contract and validation
# ---------------------------------------------------------------------------


def test_invalid_inputs_and_position_32_rejected_before_world(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    expected = _expected_evidence(POSITION, GO_PREDICTION)
    world_calls = []

    def forbidden_world(case):
        world_calls.append(case)
        raise AssertionError("WORLD must not be constructed")

    monkeypatch.setattr(arm, "World", forbidden_world)
    monkeypatch.setattr(
        arm._transport,
        "exchange",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("exchange must not run")),
    )

    base = dict(
        position=POSITION,
        snapshot=snapshot,
        role="factual",
        deadline=time.monotonic() + 60.0,
        sink=lambda stage, value: None,
        expected_evidence=expected,
        action_bytes=None,
    )
    cases = []
    for position in (32, -1, 40, True, 16.0, "16", None):
        cases.append({**base, "position": position})
    cases.extend(
        [
            {**base, "snapshot": object()},
            {**base, "snapshot": dataclasses.replace(snapshot, case_json=CASES[0].to_bytes())},
            {
                **base,
                "snapshot": dataclasses.replace(
                    snapshot, observation_bin=b"not-an-observation"
                ),
            },
            {
                **base,
                "snapshot": dataclasses.replace(
                    snapshot, action_stdin_json=b' {"boxes":[],"labels":[],"scores":[]}'
                ),
            },
            {**base, "role": "Factual"},
            {**base, "role": None},
            {**base, "role": "batch"},
            {**base, "expected_evidence": None},
            {**base, "expected_evidence": object()},
            {**base, "action_bytes": b"{}"},
            {**base, "deadline": float("nan")},
            {**base, "deadline": float("inf")},
            {**base, "deadline": True},
            {**base, "deadline": "later"},
            {**base, "sink": None},
            {**base, "sink": 42},
            {
                **base,
                "role": "sham",
                "expected_evidence": expected,
                "action_bytes": _action_bytes(HOLD_PREDICTION),
            },
            {**base, "role": "correction", "expected_evidence": None, "action_bytes": None},
            {
                **base,
                "role": "sham",
                "expected_evidence": None,
                "action_bytes": bytearray(_action_bytes(HOLD_PREDICTION)),
            },
            {
                **base,
                "role": "sham",
                "expected_evidence": None,
                "action_bytes": b'{"boxes":[],"labels":[],"scores":[]} ',
            },
            {
                **base,
                "role": "oracle",
                "expected_evidence": None,
                "action_bytes": b'{"boxes":[[1,1,2,2]],"labels":[37],"scores":[0.2]}',
            },
        ]
    )
    for kwargs in cases:
        with pytest.raises(arm.ArmIntegrityError):
            arm.run_arm(**kwargs)
    assert world_calls == []


def test_derived_role_rejects_bad_canonical_bytes_before_world(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    monkeypatch.setattr(
        arm,
        "World",
        lambda case: (_ for _ in ()).throw(AssertionError("no WORLD")),
    )
    invalid = b'{"boxes":[[1.0,1.0,2.0,2.0]],"labels":[1],"scores":[0.5],"extra":0}'
    with pytest.raises(arm.ArmIntegrityError):
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="sham",
            deadline=time.monotonic() + 60.0,
            sink=lambda stage, value: None,
            action_bytes=invalid,
        )


def test_factual_unchanged_negative_fatal_types_are_distinct():
    assert issubclass(arm.ArmFailure, RuntimeError)
    assert issubclass(arm.ArmIntegrityError, RuntimeError)
    assert not issubclass(arm.ArmIntegrityError, arm.ArmFailure)
    with pytest.raises(ValueError):
        arm.ArmFailure("not-a-kind", "stage", "detail")


# ---------------------------------------------------------------------------
# Real fresh WORLD and fixed isolated ACTION worker controls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prediction", "command"),
    [(GO_PREDICTION, "GO"), (HOLD_PREDICTION, "HOLD")],
)
def test_real_factual_go_and_hold_controls(monkeypatch, prediction, command):
    snapshot = _snapshot(POSITION, prediction)
    expected = _expected_evidence(POSITION, prediction)
    original = snapshot.action_stdin_json
    records = []
    _recording_world(monkeypatch, records)
    sink = _Recorder()
    validate_calls = []
    original_validate = edits._validate_original

    def spy_validate(data):
        validate_calls.append(data)
        return original_validate(data)

    monkeypatch.setattr(arm._edits, "_validate_original", spy_validate)
    exchange_calls = []
    original_exchange = transport_module.exchange

    def spy_exchange(kind, payload, *, deadline):
        exchange_calls.append((kind, payload, deadline))
        return original_exchange(kind, payload, deadline=deadline)

    monkeypatch.setattr(arm._transport, "exchange", spy_exchange)
    caller_deadline = time.monotonic() + 60.0
    outcome = arm.run_arm(
        position=POSITION,
        snapshot=snapshot,
        role="factual",
        deadline=caller_deadline,
        sink=sink,
        expected_evidence=expected,
    )
    assert len(records) == 1
    world = records[0]
    assert world.observe_calls == 1
    assert world.execute_calls == [command == "GO"]
    assert validate_calls[0] == original and original in validate_calls
    assert sink.stages == ["input", "exchange", "trace"]
    input_bytes = sink.events[0][1]
    raw_exchange = sink.events[1][1]
    trace_bytes = sink.events[2][1]
    assert input_bytes == original
    assert type(input_bytes) is bytes
    assert len(exchange_calls) == 1
    assert exchange_calls[0] == ("action", original, caller_deadline)
    assert type(raw_exchange) is transport_module.Exchange
    assert raw_exchange.status == "ok" and raw_exchange.exit_code == 0
    assert raw_exchange.input_bytes_sent == len(original)
    assert input_bytes not in (expected.decision_json, expected.trace_json)
    assert type(trace_bytes) is bytes
    parsed_trace = pilot_module._parse_strict_json(trace_bytes, single_line=False)
    assert pilot_module._strict_bytes(parsed_trace) == trace_bytes
    assert len(trace_bytes) <= arm.MAX_TRACE_BYTES
    assert parsed_trace["command"] == command
    assert outcome.position == POSITION
    assert outcome.role == "factual"
    assert outcome.command == command
    assert outcome.measurements["success"] is (command == "GO")
    assert outcome.max_abs_x_diff == 0.0
    assert outcome.max_abs_normal_diff == 0.0
    assert outcome.max_abs_other_diff == 0.0
    if command == "HOLD":
        assert outcome.measurements["success"] is False
        assert outcome.measurements["target_contact"] is False
        assert outcome.measurements["other_contact"] is False
        assert outcome.measurements["stationary_max_dev_m"] <= 1e-9
    # Fixture and caller snapshot bytes are not mutated.
    assert snapshot == _snapshot(POSITION, prediction)


def test_real_unchanged_control_reserializes_identical(monkeypatch):
    snapshot = _snapshot(POSITION, HOLD_PREDICTION)
    expected = _expected_evidence(POSITION, HOLD_PREDICTION)
    records = []
    _recording_world(monkeypatch, records)
    sink = _Recorder()
    validate_calls = []
    original_validate = edits._validate_original

    def spy_validate(data):
        validate_calls.append(data)
        return original_validate(data)

    monkeypatch.setattr(arm._edits, "_validate_original", spy_validate)
    outcome = arm.run_arm(
        position=POSITION,
        snapshot=snapshot,
        role="unchanged",
        deadline=time.monotonic() + 60.0,
        sink=sink,
        expected_evidence=expected,
    )
    assert outcome.role == "unchanged"
    assert outcome.command == "HOLD"
    assert outcome.measurements["success"] is False
    assert outcome.max_abs_x_diff == 0.0
    assert sink.stages == ["input", "exchange", "trace"]
    assert sink.events[0][1] == snapshot.action_stdin_json
    assert len(records) == 1 and records[0].execute_calls == [False]
    assert validate_calls.count(snapshot.action_stdin_json) >= 2


@pytest.mark.parametrize(
    ("role", "derived_prediction", "original_prediction", "expected_command"),
    [
        ("sham", HOLD_PREDICTION, GO_PREDICTION, "HOLD"),
        ("correction", GO_PREDICTION, HOLD_PREDICTION, "GO"),
        ("oracle", GO_PREDICTION, GO_PREDICTION, "GO"),
    ],
)
def test_real_derived_roles_use_explicit_bytes_without_control_gates(
    monkeypatch, role, derived_prediction, original_prediction, expected_command
):
    snapshot = _snapshot(POSITION, original_prediction)
    derived = _action_bytes(derived_prediction)
    records = []
    _recording_world(monkeypatch, records)
    sink = _Recorder()

    monkeypatch.setattr(
        arm._replay,
        "check_decision",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("control gate must not run")),
    )
    monkeypatch.setattr(
        arm._replay,
        "check_trace",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("control gate must not run")),
    )
    validate_calls = []
    original_validate = edits._validate_original

    def spy_validate(data):
        validate_calls.append(data)
        return original_validate(data)

    monkeypatch.setattr(arm._edits, "_validate_original", spy_validate)
    outcome = arm.run_arm(
        position=POSITION,
        snapshot=snapshot,
        role=role,
        deadline=time.monotonic() + 60.0,
        sink=sink,
        expected_evidence=None,
        action_bytes=derived,
    )
    assert outcome.role == role
    assert outcome.command == expected_command
    assert outcome.max_abs_x_diff is None
    assert outcome.max_abs_normal_diff is None
    assert outcome.max_abs_other_diff is None
    assert sink.stages == ["input", "exchange", "trace"]
    assert sink.events[0][1] == derived
    assert snapshot.action_stdin_json in validate_calls and derived in validate_calls
    assert len(records) == 1
    assert records[0].execute_calls == [expected_command == "GO"]


def test_observe_once_no_mask_detector_acquisition_or_archive(monkeypatch):
    snapshot = _snapshot(POSITION, HOLD_PREDICTION)
    derived = _action_bytes(GO_PREDICTION)
    records = []
    _recording_world(monkeypatch, records)
    sink = _Recorder()

    monkeypatch.setattr(
        world_module.World,
        "_private_mask_evidence",
        lambda self: (_ for _ in ()).throw(AssertionError("private mask forbidden")),
    )
    monkeypatch.setattr(
        detector_module,
        "detect",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("detector forbidden")),
    )
    monkeypatch.setattr(
        episode_module,
        "record_episode",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("acquisition forbidden")),
    )
    monkeypatch.setattr(
        snapshot_module,
        "load_snapshots",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("archive forbidden")),
    )
    seen_exchange = []

    def fake_exchange(kind, payload, *, deadline):
        seen_exchange.append((kind, payload, deadline))
        assert kind == "action" and payload == derived
        return _ok_exchange(derived)

    monkeypatch.setattr(arm._transport, "exchange", fake_exchange)
    outcome = arm.run_arm(
        position=POSITION,
        snapshot=snapshot,
        role="correction",
        deadline=time.monotonic() + 60.0,
        sink=sink,
        action_bytes=derived,
    )
    assert outcome.command == "GO"
    assert len(records) == 1 and records[0].observe_calls == 1
    assert len(seen_exchange) == 1


def test_deadline_cap_never_extends_and_each_call_fresh_world(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    clock = _Clock(1000.0)
    monkeypatch.setattr(arm, "_monotonic", clock)
    records = []
    _recording_world(monkeypatch, records)
    calls = []

    def fake_exchange(kind, payload, *, deadline):
        calls.append((kind, payload, deadline))
        return _ok_exchange(payload)

    monkeypatch.setattr(arm._transport, "exchange", fake_exchange)
    for caller_deadline, expected_deadline in [(5000.0, 1300.0), (1200.25, 1200.25)]:
        outcome = arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=caller_deadline,
            sink=_Recorder(),
            action_bytes=derived,
        )
        assert outcome.command == "HOLD"
        assert calls[-1][0] == "action"
        assert calls[-1][1] == derived
        assert calls[-1][2] == expected_deadline
    assert len(records) == 2
    assert records[0] is not records[1]
    assert records[0].execute_calls == [False] and records[1].execute_calls == [False]
    assert records[0].observe_calls == 1 and records[1].observe_calls == 1


def test_deadline_rejected_before_world_and_after_stages(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    clock = _Clock(1000.0)
    monkeypatch.setattr(arm, "_monotonic", clock)

    world_calls = []
    monkeypatch.setattr(
        arm,
        "World",
        lambda case: world_calls.append(case) or (_ for _ in ()).throw(AssertionError("no world")),
    )
    with pytest.raises(arm.ArmFailure) as caught:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=999.0,
            sink=_Recorder(),
            action_bytes=derived,
        )
    assert caught.value.kind == "deadline"
    assert world_calls == []

    # Advancing the clock inside World construction stops before observe and exchange.
    records = []
    real_world = world_module.World

    class AdvancingWorld(real_world):
        def __init__(self, case):
            super().__init__(case)
            records.append(self)
            clock.now = 5000.0

        def observe(self):
            raise AssertionError("observe must not run after expiry")

    monkeypatch.setattr(arm, "World", AdvancingWorld)
    monkeypatch.setattr(
        arm._transport,
        "exchange",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("exchange must not run")),
    )
    sink = _Recorder()
    with pytest.raises(arm.ArmFailure) as caught:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=1050.0,
            sink=sink,
            action_bytes=derived,
        )
    assert caught.value.kind == "deadline"
    assert caught.value.stage == "observation"
    assert sink.events == []

    # Advancing the clock in the input sink stops after preserving input.
    clock.now = 1000.0
    sink = _Recorder()
    sink.on_stage["input"] = lambda stage, value: setattr(clock, "now", 5000.0)
    monkeypatch.setattr(arm, "World", _recording_world(monkeypatch, records))
    monkeypatch.setattr(
        arm._transport,
        "exchange",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("exchange must not run")),
    )
    records.clear()
    with pytest.raises(arm.ArmFailure) as caught:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=1050.0,
            sink=sink,
            action_bytes=derived,
        )
    assert caught.value.kind == "deadline"
    assert caught.value.stage == "input"
    assert sink.stages == ["input"]


# ---------------------------------------------------------------------------
# Reconstruction and D54 gates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mismatch", ["xml", "geometry", "observation"])
def test_reconstruction_mismatches_are_local_with_no_exchange(monkeypatch, mismatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    expected = _expected_evidence(POSITION, GO_PREDICTION)
    if mismatch == "xml":
        bad = dataclasses.replace(snapshot, world_xml=b"<mujoco>wrong</mujoco>")
    elif mismatch == "geometry":
        bad = dataclasses.replace(snapshot, geometry_json=b'{}\n')
    else:
        other_observation = Observation(bytes(320 * 320 * 3)).to_bytes()
        assert other_observation != snapshot.observation_bin
        bad = dataclasses.replace(snapshot, observation_bin=other_observation)
    monkeypatch.setattr(
        arm._transport,
        "exchange",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("exchange must not run")),
    )
    sink = _Recorder()
    with pytest.raises(arm.ArmFailure) as caught:
        arm.run_arm(
            position=POSITION,
            snapshot=bad,
            role="factual",
            deadline=time.monotonic() + 60.0,
            sink=sink,
            expected_evidence=expected,
        )
    assert caught.value.kind == "reconstruction"
    assert caught.value.stage == mismatch
    assert sink.events == []


@pytest.mark.parametrize("field", ["time", "ctrl"])
def test_reset_state_mismatch_is_local_reconstruction_failure(monkeypatch, field):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    expected = _expected_evidence(POSITION, GO_PREDICTION)
    real_world = world_module.World

    class TamperedResetWorld(real_world):
        def __init__(self, case):
            super().__init__(case)
            if field == "time":
                self._data.time = 0.25
            else:
                self._data.ctrl[0] = 0.5

    monkeypatch.setattr(arm, "World", TamperedResetWorld)
    monkeypatch.setattr(
        arm._transport,
        "exchange",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("exchange must not run")),
    )
    sink = _Recorder()
    with pytest.raises(arm.ArmFailure) as caught:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="factual",
            deadline=time.monotonic() + 60.0,
            sink=sink,
            expected_evidence=expected,
        )
    assert caught.value.kind == "reconstruction"
    assert caught.value.stage == "reset"
    assert sink.events == []


def test_d54_model_assumption_helper_and_trace_bounds():
    case_present = CASES[0]
    case_absent = CASES[POSITION]
    box = int(mj.mjtGeom.mjGEOM_BOX)
    sphere = int(mj.mjtGeom.mjGEOM_SPHERE)
    present_names = ["table", "obstacle", "screen", "carriage"]
    present_types = [box, sphere, box, box]
    assert arm._d54_model_error(present_names, present_types, 0, 0, 0.002, case_present) is None
    assert arm._d54_model_error(["table", "screen", "carriage"], [box, box, box], 0, 0, 0.002, case_absent) is None
    assert arm._d54_model_error(["table", "screen", "carriage"], [box, box], 0, 0, 0.002, case_absent)
    assert arm._d54_model_error(["table", "screen", "carriage"], [box, sphere, box], 0, 0, 0.002, case_absent)
    assert arm._d54_model_error(["table", "screen", "carriage", "obstacle"], [box, box, box, sphere], 0, 0, 0.002, case_absent)
    assert arm._d54_model_error(present_names, present_types, 1, 0, 0.002, case_present)
    assert arm._d54_model_error(present_names, present_types, 0, 1, 0.002, case_present)
    assert arm._d54_model_error(present_names, present_types, 0, 0, 0.004, case_present)

    ids = _geom_ids(POSITION)
    assert ids["obstacle"] is None
    assert ids["table"] is not None and ids["carriage"] is not None and ids["screen"] is not None
    arm._check_d54_contacts([], ids)
    arm._check_d54_contacts(
        [
            [0, ids["carriage"], ids["table"]],
            [0, ids["table"], ids["carriage"]],
            [1, ids["carriage"], ids["screen"]],
            [1, ids["screen"], ids["carriage"]],
        ],
        ids,
    )
    invalid_lists = [
        [[0, ids["carriage"], ids["carriage"]]],
        [[0, ids["carriage"], 99]],
        [[1, ids["carriage"], ids["table"]], [0, ids["carriage"], ids["table"]]],
        [[0, ids["carriage"], ids["table"]]] * 51,
        [[1500, ids["carriage"], ids["table"]]],
    ]
    for contacts in invalid_lists:
        with pytest.raises(arm.ArmIntegrityError):
            arm._check_d54_contacts(contacts, ids)
    arm._check_d54_contact_count(arm.MAX_OTHER_EVENTS)
    with pytest.raises(arm.ArmIntegrityError):
        arm._check_d54_contact_count(arm.MAX_OTHER_EVENTS + 1)
    with pytest.raises(arm.ArmIntegrityError):
        arm._validate_fresh_trace(
            b"x" * (arm.MAX_TRACE_BYTES + 1),
            decision="HOLD",
            case=case_absent,
            position=POSITION,
            geom_ids=ids,
        )


def test_invalid_contacts_are_global_integrity_and_preserve_trace(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    ids = _geom_ids(POSITION)
    real_world = world_module.World

    class FixedTraceWorld(real_world):
        def execute(self, *, go):
            assert go is False
            return _synthetic_trace(((0, ids["table"], 99),))

    monkeypatch.setattr(arm, "World", FixedTraceWorld)
    monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload))
    sink = _Recorder()
    with pytest.raises(arm.ArmIntegrityError):
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=time.monotonic() + 60.0,
            sink=sink,
            action_bytes=derived,
        )
    assert sink.stages == ["input", "exchange", "trace"]

    class ValidContactWorld(real_world):
        def execute(self, *, go):
            assert go is False
            return _synthetic_trace(
                (
                    (0, ids["carriage"], ids["table"]),
                    (0, ids["table"], ids["carriage"]),
                    (1, ids["carriage"], ids["screen"]),
                    (1, ids["screen"], ids["carriage"]),
                )
            )

    monkeypatch.setattr(arm, "World", ValidContactWorld)
    monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload))
    sink = _Recorder()
    outcome = arm.run_arm(
        position=POSITION,
        snapshot=snapshot,
        role="correction",
        deadline=time.monotonic() + 60.0,
        sink=sink,
        action_bytes=derived,
    )
    assert outcome.command == "HOLD"
    assert outcome.measurements["other_contact"] is True
    assert outcome.measurements["other_contact_count"] == 4
    assert outcome.measurements["success"] is False
    assert sink.stages == ["input", "exchange", "trace"]


def test_d54_violation_from_reconstruction_is_fatal_before_exchange(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    original_assert = arm._assert_d54_assumptions

    def bad_d54(model, case):
        original_assert(model, case)
        raise arm.ArmIntegrityError("D54 synthetic model violation")

    monkeypatch.setattr(arm, "_assert_d54_assumptions", bad_d54)
    monkeypatch.setattr(
        arm._transport,
        "exchange",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("exchange must not run")),
    )
    sink = _Recorder()
    with pytest.raises(arm.ArmIntegrityError):
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=time.monotonic() + 60.0,
            sink=sink,
            action_bytes=_action_bytes(HOLD_PREDICTION),
        )
    assert sink.events == []


# ---------------------------------------------------------------------------
# Transport, decision, trace and late-return gates
# ---------------------------------------------------------------------------


def test_bad_transport_and_invalid_fresh_response_are_local_with_raw_evidence(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    good = _ok_exchange(derived)
    bad_results = [
        dataclasses.replace(good, status="error", diagnostic="worker failed"),
        dataclasses.replace(good, exit_code=1),
        dataclasses.replace(good, stderr=b"noise"),
        dataclasses.replace(good, stdout_overflow=True),
        dataclasses.replace(good, stdout=b"not json\n"),
        dataclasses.replace(good, stdout=_controller_reply(derived).replace(b'"HOLD"', b'"GO"', 1)),
    ]
    for bad in bad_results:
        monkeypatch.setattr(arm, "World", _recording_world(monkeypatch, []))
        monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline, bad=bad: bad)
        sink = _Recorder()
        with pytest.raises(arm.ArmFailure) as caught:
            arm.run_arm(
                position=POSITION,
                snapshot=snapshot,
                role="correction",
                deadline=time.monotonic() + 60.0,
                sink=sink,
                action_bytes=derived,
            )
        assert caught.value.kind == "transport_response"
        assert sink.stages == ["input", "exchange"]
        assert sink.events[1][1] is bad


def test_transport_non_exchange_return_is_local(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    monkeypatch.setattr(
        arm._transport, "exchange", lambda kind, payload, *, deadline: {"not": "exchange"}
    )
    sink = _Recorder()
    with pytest.raises(arm.ArmFailure) as caught:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=time.monotonic() + 60.0,
            sink=sink,
            action_bytes=derived,
        )
    assert caught.value.kind == "transport_response"
    assert caught.value.stage == "exchange"
    assert sink.stages == ["input"]


def test_control_decision_disagreement_stops_before_motion_without_expected_leakage(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    wrong_expected = _expected_evidence(POSITION, HOLD_PREDICTION)
    records = []
    _recording_world(monkeypatch, records)
    calls = []

    def fake_exchange(kind, payload, *, deadline):
        calls.append((kind, payload, deadline))
        return _ok_exchange(payload)

    monkeypatch.setattr(arm._transport, "exchange", fake_exchange)
    sink = _Recorder()
    with pytest.raises(arm.ArmFailure) as caught:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="factual",
            deadline=time.monotonic() + 60.0,
            sink=sink,
            expected_evidence=wrong_expected,
        )
    assert caught.value.kind == "decision"
    assert sink.stages == ["input", "exchange"]
    assert sink.events[0][1] == snapshot.action_stdin_json
    assert calls[0][1] == snapshot.action_stdin_json
    assert calls[0][1] not in (wrong_expected.decision_json, wrong_expected.trace_json)
    assert records[0].execute_calls == []


def test_control_trace_disagreement_is_local_and_preserves_trace(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    go_expected = _expected_evidence(POSITION, GO_PREDICTION)
    hold_expected = _expected_evidence(POSITION, HOLD_PREDICTION)
    expected = snapshot_module.ExpectedEvidence(
        decision_json=go_expected.decision_json,
        trace_json=hold_expected.trace_json,
    )
    monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload))
    sink = _Recorder()
    with pytest.raises(arm.ArmFailure) as caught:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="factual",
            deadline=time.monotonic() + 60.0,
            sink=sink,
            expected_evidence=expected,
        )
    assert caught.value.kind == "trace"
    assert sink.stages == ["input", "exchange", "trace"]
    assert len(sink.events[2][1]) > 0


def test_late_exchange_preserves_raw_and_skips_validation_motion(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    clock = _Clock(1000.0)
    monkeypatch.setattr(arm, "_monotonic", clock)
    records = []
    _recording_world(monkeypatch, records)

    def late_exchange(kind, payload, *, deadline):
        assert deadline == 1050.0
        clock.now = 5000.0
        return _ok_exchange(payload)

    monkeypatch.setattr(arm._transport, "exchange", late_exchange)
    monkeypatch.setattr(
        arm._response,
        "validate_action",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("late reply must not validate")),
    )
    sink = _Recorder()
    with pytest.raises(arm.ArmFailure) as caught:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=1050.0,
            sink=sink,
            action_bytes=derived,
        )
    assert caught.value.kind == "deadline"
    assert caught.value.stage == "exchange"
    assert sink.stages == ["input", "exchange"]
    assert sink.events[1][1].status == "ok"
    assert records[0].execute_calls == []


def test_late_trace_sink_preserves_trace_and_stops_before_comparison(monkeypatch):
    snapshot = _snapshot(POSITION, HOLD_PREDICTION)
    derived = _action_bytes(GO_PREDICTION)
    clock = _Clock(1000.0)
    monkeypatch.setattr(arm, "_monotonic", clock)
    monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload))
    sink = _Recorder()
    sink.on_stage["trace"] = lambda stage, value: setattr(clock, "now", 5000.0)
    monkeypatch.setattr(
        arm,
        "_validate_fresh_trace",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("late trace must not compare")),
    )
    with pytest.raises(arm.ArmFailure) as caught:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=1050.0,
            sink=sink,
            action_bytes=derived,
        )
    assert caught.value.kind == "deadline"
    assert caught.value.stage == "trace"
    assert sink.stages == ["input", "exchange", "trace"]


def test_deadline_after_control_comparison_retains_evidence(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    expected = _expected_evidence(POSITION, GO_PREDICTION)
    clock = _Clock(1000.0)
    monkeypatch.setattr(arm, "_monotonic", clock)
    monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload))
    original_check_trace = replay.check_trace

    def late_compare(**kwargs):
        result = original_check_trace(**kwargs)
        clock.now = 5000.0
        return result

    monkeypatch.setattr(arm._replay, "check_trace", late_compare)
    sink = _Recorder()
    with pytest.raises(arm.ArmFailure) as caught:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="factual",
            deadline=1050.0,
            sink=sink,
            expected_evidence=expected,
        )
    assert caught.value.kind == "deadline"
    assert caught.value.stage == "comparison"
    assert sink.stages == ["input", "exchange", "trace"]


# ---------------------------------------------------------------------------
# Solver, sink and fatal propagation
# ---------------------------------------------------------------------------


def test_solver_failure_and_bad_trace_are_local_after_exchange(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    real_world = world_module.World

    solver_calls = []

    class SolverFailWorld(real_world):
        def execute(self, *, go):
            solver_calls.append(go)
            raise RuntimeError("synthetic solver failure")

    monkeypatch.setattr(arm, "World", SolverFailWorld)
    monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload))
    sink = _Recorder()
    with pytest.raises(arm.ArmFailure) as caught:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=time.monotonic() + 60.0,
            sink=sink,
            action_bytes=derived,
        )
    assert caught.value.kind == "solver"
    assert caught.value.stage == "motion"
    assert solver_calls == [False]
    assert sink.stages == ["input", "exchange"]

    class BadTraceWorld(real_world):
        def execute(self, *, go):
            return Trace((), (), (), ())

    monkeypatch.setattr(arm, "World", BadTraceWorld)
    monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload))
    sink = _Recorder()
    with pytest.raises(arm.ArmFailure) as caught:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=time.monotonic() + 60.0,
            sink=sink,
            action_bytes=derived,
        )
    assert caught.value.kind == "solver"
    assert caught.value.stage == "trace"
    assert sink.stages == ["input", "exchange"]


def test_sink_failure_propagates_untouched_and_stops_later_stages(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    clock = _Clock(1000.0)
    monkeypatch.setattr(arm, "_monotonic", clock)

    class SinkBoom(Exception):
        pass

    for stage in ("input", "exchange", "trace"):
        seen = []
        exchange_calls = []

        def fake_exchange(kind, payload, *, deadline):
            exchange_calls.append(payload)
            return _ok_exchange(payload)

        monkeypatch.setattr(arm._transport, "exchange", fake_exchange)
        boom = SinkBoom(stage)
        sink = _Recorder()
        sink.fail_on = stage
        sink.fail_exc = boom
        with pytest.raises(SinkBoom) as caught:
            arm.run_arm(
                position=POSITION,
                snapshot=snapshot,
                role="correction",
                deadline=1050.0,
                sink=sink,
                action_bytes=derived,
            )
        assert caught.value is boom
        assert stage in sink.stages
        if stage == "input":
            assert exchange_calls == []
        else:
            assert len(exchange_calls) == 1


@pytest.mark.parametrize(
    ("where", "exc_type"),
    [
        ("world", OSError),
        ("observe", MemoryError),
        ("exchange", OSError),
        ("exchange", MemoryError),
        ("execute", OSError),
        ("execute", MemoryError),
        ("sink", OSError),
        ("sink", MemoryError),
    ],
)
def test_fatal_exceptions_propagate_not_as_arm_failure(monkeypatch, where, exc_type):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    real_world = world_module.World

    if where == "world":
        def world_factory(case):
            raise exc_type("fatal")

        monkeypatch.setattr(arm, "World", world_factory)
    elif where == "observe":
        class ObserveFatal(real_world):
            def observe(self):
                raise exc_type("fatal")

        monkeypatch.setattr(arm, "World", ObserveFatal)
    elif where == "execute":
        class ExecuteFatal(real_world):
            def execute(self, *, go):
                raise exc_type("fatal")

        monkeypatch.setattr(arm, "World", ExecuteFatal)
        monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload))
    elif where == "exchange":
        def exchange_fatal(kind, payload, *, deadline):
            raise exc_type("fatal")

        monkeypatch.setattr(arm._transport, "exchange", exchange_fatal)
    else:
        monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload))

    sink = _Recorder()
    if where == "sink":
        sink.fail_on = "input"
        sink.fail_exc = exc_type("fatal")
    with pytest.raises(exc_type):
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=time.monotonic() + 60.0,
            sink=sink,
            action_bytes=derived,
        )


def test_source_boundary_no_filesystem_or_archive_helpers():
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1] / "src" / "prism" / "attribution_arm.py"
    ).read_text(encoding="utf-8")
    for forbidden in (
        "load_snapshots",
        "record_episode",
        "_private_mask_evidence",
        "open(",
        "Path(",
        "artifacts/",
        "attribution_oracle",
        "from prism import ledger",
        "discovery_runner",
        "detect(",
    ):
        assert forbidden not in source
    assert "from prism.attribution_snapshot import ExpectedEvidence, PreActionSnapshot" in source

@pytest.mark.parametrize(
    "contacts_kind",
    ["illegal_pair", "decreasing_intervals", "per_pair_excess"],
)
def test_d54_contact_violation_not_masked_by_invalid_arrays(
    monkeypatch, contacts_kind
):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    ids = _geom_ids(POSITION)
    carriage = ids["carriage"]
    table = ids["table"]
    if contacts_kind == "illegal_pair":
        contacts = ((0, carriage, 98),)
    elif contacts_kind == "decreasing_intervals":
        contacts = ((1, carriage, table), (0, carriage, table))
    else:
        contacts = tuple((0, carriage, table) for _ in range(51))
    real_world = world_module.World

    class InvalidArraysContactBreachWorld(real_world):
        def execute(self, *, go):
            return Trace(
                x_m=(),
                normal_n=(),
                other_normal_n=(),
                other_contacts=contacts,
            )

    monkeypatch.setattr(arm, "World", InvalidArraysContactBreachWorld)
    monkeypatch.setattr(
        arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload)
    )
    sink = _Recorder()
    with pytest.raises(arm.ArmIntegrityError):
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=time.monotonic() + 60.0,
            sink=sink,
            action_bytes=derived,
        )
    assert sink.stages == ["input", "exchange"]


# ---------------------------------------------------------------------------
# R1 regressions: synchronous sink acknowledgement, fatal identity, D54 precedence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_stage", ["input", "exchange", "trace"])
@pytest.mark.parametrize("return_kind", ["coroutine", "generator", "sentinel"])
def test_sink_must_return_none_synchronously_at_every_stage(
    monkeypatch, target_stage, return_kind
):
    import gc
    import warnings

    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    created_coros = []
    generator_executed = []

    async def deferred():
        return None

    def generator_sink_result():
        generator_executed.append(False)
        yield 1

    def make_result():
        if return_kind == "coroutine":
            coro = deferred()
            created_coros.append(coro)
            return coro
        if return_kind == "generator":
            return generator_sink_result()
        return "non-None-ack"

    events = []

    def sink(stage, value):
        events.append((stage, value))
        if stage == target_stage:
            return make_result()
        return None

    exchange_calls = []
    execute_calls = []

    def fake_exchange(kind, payload, *, deadline):
        exchange_calls.append((kind, payload))
        return _ok_exchange(payload)

    monkeypatch.setattr(arm._transport, "exchange", fake_exchange)
    real_world = world_module.World

    class SinkReturnWorld(real_world):
        def execute(self, *, go):
            execute_calls.append(go)
            return super().execute(go=go)

    monkeypatch.setattr(arm, "World", SinkReturnWorld)
    original_validate_action = arm._response.validate_action
    original_validate_trace = arm._validate_fresh_trace

    def guarded_validate_action(*args, **kwargs):
        if target_stage == "exchange":
            raise AssertionError("invalid exchange sink acknowledgement must stop before validation")
        return original_validate_action(*args, **kwargs)

    def guarded_validate_trace(*args, **kwargs):
        if target_stage == "trace":
            raise AssertionError("invalid trace sink acknowledgement must stop before comparison")
        return original_validate_trace(*args, **kwargs)

    monkeypatch.setattr(arm._response, "validate_action", guarded_validate_action)
    monkeypatch.setattr(arm, "_validate_fresh_trace", guarded_validate_trace)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(arm.ArmIntegrityError) as raised:
            arm.run_arm(
                position=POSITION,
                snapshot=snapshot,
                role="correction",
                deadline=time.monotonic() + 60.0,
                sink=sink,
                action_bytes=derived,
            )
        for coro in created_coros:
            coro.close()
        created_coros.clear()
        gc.collect()
    assert target_stage in str(raised.value)
    assert [stage for stage, _value in events][-1] == target_stage
    assert generator_executed == []
    assert not any("was never awaited" in str(item.message) for item in caught)
    if target_stage == "input":
        assert exchange_calls == []
        assert execute_calls == []
    elif target_stage == "exchange":
        assert len(exchange_calls) == 1
        assert execute_calls == []
    else:
        assert len(exchange_calls) == 1
        assert len(execute_calls) == 1


def test_sink_coroutine_is_closed_without_await_and_no_warning(monkeypatch):
    import gc
    import warnings

    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    created = []

    async def deferred():
        return None

    def sink(stage, value):
        if stage == "input":
            coro = deferred()
            created.append(coro)
            return coro
        return None

    monkeypatch.setattr(arm._transport, "exchange", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no launch")))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(arm.ArmIntegrityError):
            arm.run_arm(
                position=POSITION,
                snapshot=snapshot,
                role="correction",
                deadline=time.monotonic() + 60.0,
                sink=sink,
                action_bytes=derived,
            )
        assert created[0].cr_frame is None
        created.clear()
        gc.collect()
    assert not any("was never awaited" in str(item.message) for item in caught)


@pytest.mark.parametrize("target_stage", ["input", "exchange", "trace"])
def test_sink_raised_arm_failure_becomes_integrity_failure_with_cause(
    monkeypatch, target_stage
):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload))
    sink_events = []
    local_error = arm.ArmFailure("solver", "sink", "injected sink arm failure")

    def sink(stage, value):
        sink_events.append(stage)
        if stage == target_stage:
            raise local_error

    with pytest.raises(arm.ArmIntegrityError) as raised:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=time.monotonic() + 60.0,
            sink=sink,
            action_bytes=derived,
        )
    assert raised.value is not local_error
    assert not isinstance(raised.value, arm.ArmFailure)
    assert raised.value.__cause__ is local_error
    assert sink_events[-1] == target_stage


def test_sink_plain_exception_identity_preserved_and_arm_failure_wrapped(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    monkeypatch.setattr(arm._transport, "exchange", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no launch")))
    plain = ValueError("ordinary sink failure")

    def plain_sink(stage, value):
        raise plain

    with pytest.raises(ValueError) as raised:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=time.monotonic() + 60.0,
            sink=plain_sink,
            action_bytes=derived,
        )
    assert raised.value is plain


@pytest.mark.parametrize(
    "fatal_factory",
    [
        lambda: arm.ArmIntegrityError("injected execute integrity"),
        lambda: RecursionError("injected execute recursion"),
    ],
)
def test_execute_fatal_exceptions_preserve_identity_not_solver(
    monkeypatch, fatal_factory
):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    fatal = fatal_factory()
    real_world = world_module.World
    execute_calls = []

    class FatalExecuteWorld(real_world):
        def execute(self, *, go):
            execute_calls.append(go)
            raise fatal

    monkeypatch.setattr(arm, "World", FatalExecuteWorld)
    monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload))
    sink = _Recorder()
    with pytest.raises(type(fatal)) as raised:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=time.monotonic() + 60.0,
            sink=sink,
            action_bytes=derived,
        )
    assert raised.value is fatal
    assert not isinstance(raised.value, arm.ArmFailure)
    assert execute_calls == [False]
    assert sink.stages == ["input", "exchange"]


class _SyntheticCapacityError(ValueError):
    pass


@pytest.mark.parametrize(
    ("boundary", "role"),
    [
        ("response", "correction"),
        ("decision", "factual"),
        ("trace", "factual"),
        ("trace_builder", "correction"),
    ],
)
def test_helper_fatal_value_error_subclasses_propagate_identity(
    monkeypatch, boundary, role
):
    fatal = _SyntheticCapacityError("injected capacity fault")
    if role == "factual":
        snapshot = _snapshot(POSITION, GO_PREDICTION)
        expected = _expected_evidence(POSITION, GO_PREDICTION)
        action = None
    else:
        snapshot = _snapshot(POSITION, GO_PREDICTION)
        expected = None
        action = _action_bytes(HOLD_PREDICTION)
    monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload))
    if boundary == "response":
        monkeypatch.setattr(
            arm._response,
            "validate_action",
            lambda *args, **kwargs: (_ for _ in ()).throw(fatal),
        )
    elif boundary == "decision":
        monkeypatch.setattr(
            arm._replay,
            "check_decision",
            lambda *args, **kwargs: (_ for _ in ()).throw(fatal),
        )
    elif boundary == "trace":
        monkeypatch.setattr(
            arm._replay,
            "check_trace",
            lambda *args, **kwargs: (_ for _ in ()).throw(fatal),
        )
    else:
        monkeypatch.setattr(
            arm._episode,
            "_trace_payload_and_summary",
            lambda *args, **kwargs: (_ for _ in ()).throw(fatal),
        )
    sink = _Recorder()
    with pytest.raises(_SyntheticCapacityError) as raised:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role=role,
            deadline=time.monotonic() + 60.0,
            sink=sink,
            expected_evidence=expected,
            action_bytes=action,
        )
    assert raised.value is fatal
    assert not isinstance(raised.value, arm.ArmFailure)


@pytest.mark.parametrize(
    "contacts_kind",
    [
        "interval_out_of_range",
        "negative_interval",
        "negative_geom",
        "bool_interval",
        "bool_geom",
        "short_entry",
    ],
)
def test_d54_malformed_contacts_are_fatal_before_builder_and_late(
    monkeypatch, contacts_kind
):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    ids = _geom_ids(POSITION)
    carriage = ids["carriage"]
    table = ids["table"]
    if contacts_kind == "interval_out_of_range":
        bad_contacts = ((1500, carriage, table),)
    elif contacts_kind == "negative_interval":
        bad_contacts = ((-1, carriage, table),)
    elif contacts_kind == "negative_geom":
        bad_contacts = ((0, -1, table),)
    elif contacts_kind == "bool_interval":
        bad_contacts = ((True, carriage, table),)
    elif contacts_kind == "bool_geom":
        bad_contacts = ((0, True, table),)
    else:
        bad_contacts = ((0, carriage),)
    clock = _Clock(1000.0)
    monkeypatch.setattr(arm, "_monotonic", clock)
    real_world = world_module.World

    class BadContactWorld(real_world):
        def execute(self, *, go):
            result = _synthetic_trace(bad_contacts, decision="HOLD")
            clock.now = 5000.0
            return result

    monkeypatch.setattr(arm, "World", BadContactWorld)
    monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload))
    monkeypatch.setattr(
        arm._episode,
        "_trace_payload_and_summary",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("malformed D54 contacts must fail before 0017 builder")
        ),
    )
    sink = _Recorder()
    with pytest.raises(arm.ArmIntegrityError):
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=1050.0,
            sink=sink,
            action_bytes=derived,
        )
    assert sink.stages == ["input", "exchange"]


@pytest.mark.parametrize(
    "contacts_kind",
    ["invalid_pair", "decreasing", "per_pair_excess"],
)
def test_d54_serializable_trace_breach_is_fatal_even_when_late_and_preserved(
    monkeypatch, contacts_kind
):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    ids = _geom_ids(POSITION)
    carriage = ids["carriage"]
    table = ids["table"]
    if contacts_kind == "invalid_pair":
        contacts = ((0, table, 98),)
    elif contacts_kind == "decreasing":
        contacts = ((1, carriage, table), (0, carriage, table))
    else:
        contacts = tuple((0, carriage, table) for _ in range(51))
    clock = _Clock(1000.0)
    monkeypatch.setattr(arm, "_monotonic", clock)
    real_world = world_module.World

    class SerializableBreachWorld(real_world):
        def execute(self, *, go):
            return _synthetic_trace(contacts, decision="HOLD")

    monkeypatch.setattr(arm, "World", SerializableBreachWorld)
    monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload))
    monkeypatch.setattr(
        arm,
        "_validate_fresh_trace",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("late trace must stop before scientific comparison")
        ),
    )
    sink = _Recorder()
    sink.on_stage["trace"] = lambda stage, value: setattr(clock, "now", 5000.0)
    with pytest.raises(arm.ArmIntegrityError):
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=1050.0,
            sink=sink,
            action_bytes=derived,
        )
    assert sink.stages == ["input", "exchange", "trace"]
    trace_bytes = sink.events[2][1]
    parsed = pilot_module._parse_strict_json(trace_bytes, single_line=False)
    assert parsed["other_contacts"] == [list(item) for item in contacts]
    assert len(trace_bytes) <= arm.MAX_TRACE_BYTES


def test_d54_size_bound_fatal_even_when_late_and_complete_trace_preserved(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    ids = _geom_ids(POSITION)
    clock = _Clock(1000.0)
    monkeypatch.setattr(arm, "_monotonic", clock)
    monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload))
    monkeypatch.setattr(
        arm._episode,
        "_trace_payload_and_summary",
        lambda *args, **kwargs: (
            {
                "oversize": "x" * (arm.MAX_TRACE_BYTES + 1),
            },
            {},
        ),
    )
    sink = _Recorder()
    sink.on_stage["trace"] = lambda stage, value: setattr(clock, "now", 5000.0)
    with pytest.raises(arm.ArmIntegrityError):
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=1050.0,
            sink=sink,
            action_bytes=derived,
        )
    assert sink.stages == ["input", "exchange", "trace"]
    assert len(sink.events[2][1]) > arm.MAX_TRACE_BYTES


def test_ordinary_invalid_arrays_remain_local_solver_failure(monkeypatch):
    snapshot = _snapshot(POSITION, GO_PREDICTION)
    derived = _action_bytes(HOLD_PREDICTION)
    real_world = world_module.World

    class InvalidArraysWorld(real_world):
        def execute(self, *, go):
            return Trace(
                x_m=(START_X_M,),
                normal_n=(),
                other_normal_n=(),
                other_contacts=(),
            )

    monkeypatch.setattr(arm, "World", InvalidArraysWorld)
    monkeypatch.setattr(arm._transport, "exchange", lambda kind, payload, *, deadline: _ok_exchange(payload))
    sink = _Recorder()
    with pytest.raises(arm.ArmFailure) as caught:
        arm.run_arm(
            position=POSITION,
            snapshot=snapshot,
            role="correction",
            deadline=time.monotonic() + 60.0,
            sink=sink,
            action_bytes=derived,
        )
    assert caught.value.kind == "solver"
    assert caught.value.stage == "trace"
    assert sink.stages == ["input", "exchange"]

