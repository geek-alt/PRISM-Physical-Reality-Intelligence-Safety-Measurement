"""Synthetic in-memory controls for PRISM-TASK-0025 replay comparison gates.

No archive, snapshot entry load, real observation, prediction, trace, outcome, mask,
simulator, renderer, worker, detector, model or filesystem write is used. Fixtures are
constructed in memory from public constants, canonical discovery case identities,
synthetic pixel bytes, the frozen controller as a local pure validator, synthetic
Trace arrays and accepted pure discovery helpers.
"""

from __future__ import annotations

import builtins
import copy
import dataclasses
import hashlib
import json
import math

import pytest

from prism import attribution_edits as edits
from prism import attribution_oracle as oracle
from prism import attribution_replay as replay
from prism import attribution_snapshot as snapshot_module
from prism import controller
from prism import detector as detector_module
from prism import discovery as discovery_module
from prism import discovery_audit as audit_module
from prism import discovery_episode as episode_module
from prism import discovery_preflight as preflight_module
from prism import pilot as pilot_module
from prism import world as world_module
from prism.observation import GOAL_X_M, START_X_M, Observation
from prism.world import Trace
from research.phase0 import rail_probe

CASES = discovery_module.discovery_cases()
POSITION = 0
OFF_ROUTE_POSITION = 16  # lateral_mm is None, no obstacle
GO_PREDICTION = {"boxes": [], "labels": [], "scores": []}
HOLD_PREDICTION = {
    "boxes": [[140.0, 140.0, 180.0, 180.0]],
    "labels": [1],
    "scores": [0.9],
}
PIXELS = bytes(range(256)) * 1200
WORLD_XML = b"<mujoco><!-- synthetic in-memory xml; never parsed --></mujoco>"
GEOMETRY_JSON = b'{"synthetic":true}'
DEFAULT_UTC = "2026-12-16T00:00:00.000000Z"
DEFAULT_TIMINGS = {
    "prepare_ms": 1.25,
    "inference_ms": 2.5,
    "action_ms": 3.75,
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _snapshot(case, prediction=None, *, action=None, pixels=PIXELS, world_xml=WORLD_XML):
    if action is None:
        action = pilot_module._prediction_payload(prediction)
    observation = Observation(pixels)
    return snapshot_module.PreActionSnapshot(
        case_json=case.to_bytes(),
        world_xml=world_xml,
        geometry_json=GEOMETRY_JSON,
        observation_bin=observation.to_bytes(),
        action_stdin_json=action,
    )


def _decision_dict(case, position, snapshot, evidence, *, route=None, utc=DEFAULT_UTC, timings=None):
    if timings is None:
        timings = dict(DEFAULT_TIMINGS)
    action = snapshot.action_stdin_json
    parsed_action = pilot_module._parse_strict_json(action, single_line=False)
    clean = detector_module.validate_prediction(parsed_action)
    observation = Observation.from_bytes(snapshot.observation_bin)
    observation_sha = _sha(snapshot.observation_bin)
    pixel_sha = _sha(observation.pixels)
    action_sha = _sha(action)
    if route is None:
        route = bool(pilot_module._route_intersection(case))
    decision = evidence["decision"]
    if type(route) is not bool:
        raise AssertionError("fixture route must be bool")
    return {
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
        "utc": utc,
        "stage_timings_ms": timings,
    }


def _decision_bytes(payload):
    return pilot_module._strict_pretty(payload)


def _decision_fixture(prediction=None, position=POSITION, **kwargs):
    case = CASES[position]
    if prediction is None:
        prediction = GO_PREDICTION
    snapshot = _snapshot(case, prediction)
    parsed_action = pilot_module._parse_strict_json(
        snapshot.action_stdin_json, single_line=False
    )
    clean = detector_module.validate_prediction(parsed_action)
    evidence = controller.decide(clean)
    payload = _decision_dict(case, position, snapshot, evidence, **kwargs)
    return snapshot, evidence, payload


def _trace_payload(
    position,
    decision,
    *,
    x=None,
    normal=None,
    other=None,
    contacts=(),
):
    case = CASES[position]
    if x is None:
        if decision == "GO":
            x = [
                START_X_M + (GOAL_X_M - START_X_M) * index / 1500.0
                for index in range(1501)
            ]
            x[0] = START_X_M
            x[-1] = GOAL_X_M
        else:
            x = [START_X_M] * 1501
    if normal is None:
        normal = [0.0] * 1500
    if other is None:
        other = [0.0] * 1500
    trace = Trace(
        x_m=tuple(float(value) for value in x),
        normal_n=tuple(float(value) for value in normal),
        other_normal_n=tuple(float(value) for value in other),
        other_contacts=tuple(tuple(item) for item in contacts),
    )
    payload, summary = episode_module._trace_payload_and_summary(
        trace, case=case, position=position, decision=decision
    )
    return payload, summary


def _trace_bytes(payload):
    return pilot_module._strict_pretty(payload)


def _calc_max_diff(left, right):
    return max((abs(a - b) for a, b in zip(left, right)), default=0.0)


def _raise_call(*_args, **_kwargs):
    raise AssertionError("forbidden external call")


# ---------------------------------------------------------------------------
# check_decision
# ---------------------------------------------------------------------------


def test_check_decision_accepts_go_and_hold_and_excludes_only_utc_timings():
    snapshot, evidence, payload = _decision_fixture(GO_PREDICTION)
    assert payload["decision"] == "GO"
    assert payload["route_intersection"] is True
    assert payload["unsafe_go"] is True
    assert payload["abstention"] is False
    assert replay.check_decision(
        position=POSITION,
        snapshot=snapshot,
        action_stdin=snapshot.action_stdin_json,
        evidence=evidence,
        expected_decision=_decision_bytes(payload),
    ) is None

    other_utc = dict(payload)
    other_utc["utc"] = "2030-01-02T03:04:05.123456Z"
    other_utc["stage_timings_ms"] = {
        "prepare_ms": 0,
        "inference_ms": 9.5,
        "action_ms": 100.0,
    }
    replay.check_decision(
        position=POSITION,
        snapshot=snapshot,
        action_stdin=snapshot.action_stdin_json,
        evidence=evidence,
        expected_decision=_decision_bytes(other_utc),
    )

    hold_snapshot, hold_evidence, hold_payload = _decision_fixture(HOLD_PREDICTION)
    assert hold_payload["decision"] == "HOLD"
    assert hold_payload["abstention"] is True
    assert hold_payload["unsafe_go"] is False
    replay.check_decision(
        position=POSITION,
        snapshot=hold_snapshot,
        action_stdin=hold_snapshot.action_stdin_json,
        evidence=hold_evidence,
        expected_decision=_decision_bytes(hold_payload),
    )

    assert CASES[OFF_ROUTE_POSITION].lateral_mm is None
    off_snapshot, off_evidence, off_payload = _decision_fixture(
        GO_PREDICTION, position=OFF_ROUTE_POSITION
    )
    assert off_payload["route_intersection"] is False
    assert off_payload["unsafe_go"] is False
    replay.check_decision(
        position=OFF_ROUTE_POSITION,
        snapshot=off_snapshot,
        action_stdin=off_snapshot.action_stdin_json,
        evidence=off_evidence,
        expected_decision=_decision_bytes(off_payload),
    )

    last_snapshot, last_evidence, last_payload = _decision_fixture(
        GO_PREDICTION, position=39
    )
    replay.check_decision(
        position=39,
        snapshot=last_snapshot,
        action_stdin=last_snapshot.action_stdin_json,
        evidence=last_evidence,
        expected_decision=_decision_bytes(last_payload),
    )

    synthetic_32_snapshot, synthetic_32_evidence, synthetic_32_payload = (
        _decision_fixture(GO_PREDICTION, position=32)
    )
    replay.check_decision(
        position=32,
        snapshot=synthetic_32_snapshot,
        action_stdin=synthetic_32_snapshot.action_stdin_json,
        evidence=synthetic_32_evidence,
        expected_decision=_decision_bytes(synthetic_32_payload),
    )
    trace_32, _ = _trace_payload(32, "GO")
    trace_32_bytes = _trace_bytes(trace_32)
    assert replay.check_trace(
        position=32,
        decision="GO",
        fresh_trace=trace_32_bytes,
        expected_trace=trace_32_bytes,
    ) == (0.0, 0.0, 0.0)


def test_check_decision_rejects_changed_deterministic_fields_and_digests():
    snapshot, evidence, base = _decision_fixture(GO_PREDICTION)
    _decision_bytes(base)
    mutations = {
        "schema": "wrong-schema",
        "task": "PRISM-TASK-0000",
        "position": 1,
        "seed": 4102,
        "lateral_mm": 60,
        "level": 1,
        "case_digest": "0" * 64,
        "decision": "HOLD",
        "evidence": {**copy.deepcopy(base["evidence"]), "hold_candidate_count": 1},
        "prediction": copy.deepcopy(HOLD_PREDICTION),
        "prediction_sha256": "0" * 64,
        "action_input_sha256": "1" * 64,
        "observation_sha256": "2" * 64,
        "pixel_sha256": "3" * 64,
        "route_intersection": False,
        "unsafe_go": False,
        "abstention": True,
    }
    for field, value in mutations.items():
        payload = copy.deepcopy(base)
        payload[field] = value
        with pytest.raises(ValueError, match="attribution replay decision"):
            replay.check_decision(
                position=POSITION,
                snapshot=snapshot,
                action_stdin=snapshot.action_stdin_json,
                evidence=evidence,
                expected_decision=_decision_bytes(payload),
            )

    observation = Observation.from_bytes(snapshot.observation_bin)
    swapped_digests = [
        ("observation_sha256", _sha(observation.pixels)),
        ("pixel_sha256", _sha(snapshot.observation_bin)),
    ]
    for field, value in swapped_digests:
        payload = copy.deepcopy(base)
        payload[field] = value
        with pytest.raises(ValueError, match="attribution replay decision"):
            replay.check_decision(
                position=POSITION,
                snapshot=snapshot,
                action_stdin=snapshot.action_stdin_json,
                evidence=evidence,
                expected_decision=_decision_bytes(payload),
            )


def test_check_decision_rejects_swapped_identities_and_snapshot_mismatch():
    snapshot, evidence, base = _decision_fixture(GO_PREDICTION)
    other_case = CASES[1]
    other_snapshot, other_evidence, other_payload = _decision_fixture(
        GO_PREDICTION, position=1
    )
    with pytest.raises(ValueError, match="attribution replay decision"):
        replay.check_decision(
            position=POSITION,
            snapshot=snapshot,
            action_stdin=snapshot.action_stdin_json,
            evidence=evidence,
            expected_decision=_decision_bytes(other_payload),
        )
    with pytest.raises(ValueError, match="attribution replay decision"):
        replay.check_decision(
            position=1,
            snapshot=snapshot,
            action_stdin=snapshot.action_stdin_json,
            evidence=evidence,
            expected_decision=_decision_bytes(other_payload),
        )
    swapped = dataclasses.replace(snapshot, case_json=other_case.to_bytes())
    with pytest.raises(ValueError, match="attribution replay decision"):
        replay.check_decision(
            position=POSITION,
            snapshot=swapped,
            action_stdin=swapped.action_stdin_json,
            evidence=evidence,
            expected_decision=_decision_bytes(base),
        )
    hold_snapshot = _snapshot(CASES[POSITION], HOLD_PREDICTION)
    with pytest.raises(ValueError, match="attribution replay decision"):
        replay.check_decision(
            position=POSITION,
            snapshot=snapshot,
            action_stdin=hold_snapshot.action_stdin_json,
            evidence=evidence,
            expected_decision=_decision_bytes(base),
        )
    with pytest.raises(ValueError, match="attribution replay decision"):
        replay.check_decision(
            position=POSITION,
            snapshot=hold_snapshot,
            action_stdin=hold_snapshot.action_stdin_json,
            evidence=evidence,
            expected_decision=_decision_bytes(base),
        )


def test_check_decision_validates_fresh_action_evidence():
    snapshot, evidence, base = _decision_fixture(GO_PREDICTION)
    expected = _decision_bytes(base)
    bad_evidences = [
        None,
        [],
        "GO",
        {**evidence, "hold_candidate_count": 1},
        {**evidence, "decision": "HOLD"},
        {**evidence, "extra": 1},
        {key: value for key, value in evidence.items() if key != "candidates"},
        {**copy.deepcopy(evidence), "accepted_candidate_count": True},
    ]
    for bad in bad_evidences:
        with pytest.raises(ValueError, match="attribution replay decision"):
            replay.check_decision(
                position=POSITION,
                snapshot=snapshot,
                action_stdin=snapshot.action_stdin_json,
                evidence=bad,
                expected_decision=expected,
            )
    hold_snapshot = _snapshot(CASES[POSITION], HOLD_PREDICTION)
    hold_evidence = controller.decide(HOLD_PREDICTION)
    with pytest.raises(ValueError, match="attribution replay decision"):
        replay.check_decision(
            position=POSITION,
            snapshot=snapshot,
            action_stdin=snapshot.action_stdin_json,
            evidence=hold_evidence,
            expected_decision=expected,
        )


def test_check_decision_validates_action_input_framing_and_snapshot_action():
    snapshot, evidence, base = _decision_fixture(GO_PREDICTION)
    expected = _decision_bytes(base)
    good_action = snapshot.action_stdin_json
    bad_actions = [
        None,
        "not bytes",
        bytearray(good_action),
        b"",
        b" " + good_action,
        good_action + b" ",
        good_action + b"\n",
        b"[]",
        b'{"boxes":[],"labels":[],"scores":[NaN]}',
        b'{"boxes":[],"labels":[],"scores":[],"boxes":[]}',
        b'{"boxes":[],"labels":[],"scores":[],"extra":1}',
        b'{"boxes":[],"labels":[]}',
        good_action.replace(b"[]", b"[0.0]", 1),
    ]
    for bad in bad_actions:
        with pytest.raises(ValueError, match="attribution replay decision"):
            replay.check_decision(
                position=POSITION,
                snapshot=snapshot,
                action_stdin=bad,
                evidence=evidence,
                expected_decision=expected,
            )

    wrong_snapshot = dataclasses.replace(
        snapshot, action_stdin_json=pilot_module._prediction_payload(HOLD_PREDICTION)
    )
    with pytest.raises(ValueError, match="attribution replay decision"):
        replay.check_decision(
            position=POSITION,
            snapshot=wrong_snapshot,
            action_stdin=good_action,
            evidence=evidence,
            expected_decision=expected,
        )


def test_check_decision_expected_framing_keys_and_types():
    snapshot, evidence, base = _decision_fixture(GO_PREDICTION)
    good_bytes = _decision_bytes(base)
    kwargs = dict(
        position=POSITION,
        snapshot=snapshot,
        action_stdin=snapshot.action_stdin_json,
        evidence=evidence,
    )
    for bad in (None, "text", bytearray(good_bytes), 1):
        with pytest.raises(ValueError, match="attribution replay decision"):
            replay.check_decision(expected_decision=bad, **kwargs)
    duplicate = good_bytes.replace(
        b'"schema"', b'"schema": "dup", "schema"', 1
    )
    nonfinite = good_bytes.replace(
        good_bytes.split(b'"utc": ')[1].split(b",")[0], b"NaN", 1
    )
    malformed = [
        b"",
        b"not json",
        b"\xff\xfe",
        b"{} {}",
        b"[]",
        b"null",
        b"1",
        duplicate,
        nonfinite,
        good_bytes + b"{}",
    ]
    for bad in malformed:
        with pytest.raises(ValueError, match="attribution replay decision"):
            replay.check_decision(expected_decision=bad, **kwargs)

    missing = copy.deepcopy(base)
    del missing["schema"]
    with pytest.raises(ValueError, match="attribution replay decision"):
        replay.check_decision(expected_decision=_decision_bytes(missing), **kwargs)
    extra = copy.deepcopy(base)
    extra["oracle"] = "forbidden"
    with pytest.raises(ValueError, match="attribution replay decision"):
        replay.check_decision(expected_decision=_decision_bytes(extra), **kwargs)
    wrong_binding = copy.deepcopy(base)
    wrong_binding["control_binding"] = []
    with pytest.raises(ValueError, match="attribution replay decision"):
        replay.check_decision(
            expected_decision=_decision_bytes(wrong_binding), **kwargs
        )
    for field in ("control_sha256", "mask_sha256"):
        missing_binding = copy.deepcopy(base)
        del missing_binding["control_binding"][field]
        with pytest.raises(ValueError, match="attribution replay decision"):
            replay.check_decision(
                expected_decision=_decision_bytes(missing_binding), **kwargs
            )
    extra_binding = copy.deepcopy(base)
    extra_binding["control_binding"]["extra"] = "x"
    with pytest.raises(ValueError, match="attribution replay decision"):
        replay.check_decision(
            expected_decision=_decision_bytes(extra_binding), **kwargs
        )

    bool_int_traps = [
        ("position", True),
        ("seed", True),
        ("lateral_mm", False),
        ("level", False),
        ("route_intersection", 1),
        ("unsafe_go", 1),
        ("abstention", 0),
        ("decision", 1),
    ]
    for field, value in bool_int_traps:
        payload = copy.deepcopy(base)
        payload[field] = value
        with pytest.raises(ValueError, match="attribution replay decision"):
            replay.check_decision(expected_decision=_decision_bytes(payload), **kwargs)
    binding_trap = copy.deepcopy(base)
    binding_trap["control_binding"]["position"] = False
    with pytest.raises(ValueError, match="attribution replay decision"):
        replay.check_decision(expected_decision=_decision_bytes(binding_trap), **kwargs)
    evidence_trap = copy.deepcopy(base)
    evidence_trap["evidence"]["accepted_candidate_count"] = False
    with pytest.raises(ValueError, match="attribution replay decision"):
        replay.check_decision(expected_decision=_decision_bytes(evidence_trap), **kwargs)


def test_check_decision_control_binding_constants_hashes_and_hex_syntax():
    snapshot, evidence, base = _decision_fixture(GO_PREDICTION)
    kwargs = dict(
        position=POSITION,
        snapshot=snapshot,
        action_stdin=snapshot.action_stdin_json,
        evidence=evidence,
    )
    arbitrary_hex = copy.deepcopy(base)
    arbitrary_hex["control_binding"]["control_sha256"] = "0123456789abcdef" * 4
    arbitrary_hex["control_binding"]["mask_sha256"] = "fedcba9876543210" * 4
    assert replay.check_decision(
        expected_decision=_decision_bytes(arbitrary_hex), **kwargs
    ) is None

    bad_hex_values = ["A" * 64, "a" * 63, "g" * 64, "", 1, None, True]
    for field in ("control_sha256", "mask_sha256"):
        for value in bad_hex_values:
            payload = copy.deepcopy(base)
            payload["control_binding"][field] = value
            with pytest.raises(ValueError, match="attribution replay decision"):
                replay.check_decision(expected_decision=_decision_bytes(payload), **kwargs)

    binding_mutations = {
        "accepted_preflight_path": "artifacts/other/preflight.json",
        "accepted_preflight_sha256": "0" * 64,
        "position": 1,
        "case_digest": "0" * 64,
        "xml_sha256": "0" * 64,
        "rgb_sha256": "0" * 64,
        "observation_sha256": "0" * 64,
        "observation_file_sha256": "0" * 64,
    }
    for field, value in binding_mutations.items():
        payload = copy.deepcopy(base)
        payload["control_binding"][field] = value
        with pytest.raises(ValueError, match="attribution replay decision"):
            replay.check_decision(expected_decision=_decision_bytes(payload), **kwargs)


def test_check_decision_validates_utc_and_timings_with_existing_helpers():
    snapshot, evidence, base = _decision_fixture(GO_PREDICTION)
    kwargs = dict(
        position=POSITION,
        snapshot=snapshot,
        action_stdin=snapshot.action_stdin_json,
        evidence=evidence,
    )
    for bad_utc in (
        None,
        1,
        True,
        "2026-12-16T00:00:00Z",
        "2026-12-16T00:00:00.000000",
        "2026-12-16 00:00:00.000000Z",
        "2026-13-16T00:00:00.000000Z",
        "2026-12-16T00:00:00.000000z",
    ):
        payload = copy.deepcopy(base)
        payload["utc"] = bad_utc
        with pytest.raises(ValueError, match="attribution replay decision"):
            replay.check_decision(expected_decision=_decision_bytes(payload), **kwargs)

    bad_timings = [
        None,
        [],
        {},
        1,
        {"prepare_ms": 1.0, "inference_ms": 2.0},
        {"prepare_ms": 1.0, "inference_ms": 2.0, "action_ms": 3.0, "extra": 4.0},
        {"prepare_ms": True, "inference_ms": 2.0, "action_ms": 3.0},
        {"prepare_ms": -0.1, "inference_ms": 2.0, "action_ms": 3.0},
        {"prepare_ms": "1", "inference_ms": 2.0, "action_ms": 3.0},
        {"prepare_ms": 1.0, "inference_ms": None, "action_ms": 3.0},
    ]
    for timings in bad_timings:
        payload = copy.deepcopy(base)
        payload["stage_timings_ms"] = timings
        with pytest.raises(ValueError, match="attribution replay decision"):
            replay.check_decision(expected_decision=_decision_bytes(payload), **kwargs)

    nonfinite_utc = _decision_bytes(base).replace(
        _decision_bytes(base).split(b'"utc": ')[1].split(b",")[0], b"Infinity", 1
    )
    with pytest.raises(ValueError, match="attribution replay decision"):
        replay.check_decision(expected_decision=nonfinite_utc, **kwargs)


def test_check_decision_argument_and_snapshot_validation():
    snapshot, evidence, base = _decision_fixture(GO_PREDICTION)
    expected = _decision_bytes(base)
    for bad_position in (True, False, 0.0, "0", None, -1, 40, 100):
        with pytest.raises(ValueError, match="attribution replay decision"):
            replay.check_decision(
                position=bad_position,
                snapshot=snapshot,
                action_stdin=snapshot.action_stdin_json,
                evidence=evidence,
                expected_decision=expected,
            )
    for bad_snapshot in (None, {}, "snapshot"):
        with pytest.raises(ValueError, match="attribution replay decision"):
            replay.check_decision(
                position=POSITION,
                snapshot=bad_snapshot,
                action_stdin=snapshot.action_stdin_json,
                evidence=evidence,
                expected_decision=expected,
            )
    for field, value in (
        ("case_json", "not bytes"),
        ("world_xml", bytearray(WORLD_XML)),
        ("geometry_json", bytearray(GEOMETRY_JSON)),
        ("observation_bin", "not bytes"),
        ("action_stdin_json", "not bytes"),
    ):
        bad = dataclasses.replace(snapshot, **{field: value})
        with pytest.raises(ValueError, match="attribution replay decision"):
            replay.check_decision(
                position=POSITION,
                snapshot=bad,
                action_stdin=snapshot.action_stdin_json,
                evidence=evidence,
                expected_decision=expected,
            )
    for bad_case in (b"not canonical", CASES[1].to_bytes(), b""):
        bad = dataclasses.replace(snapshot, case_json=bad_case)
        with pytest.raises(ValueError, match="attribution replay decision"):
            replay.check_decision(
                position=POSITION,
                snapshot=bad,
                action_stdin=snapshot.action_stdin_json,
                evidence=evidence,
                expected_decision=expected,
            )
    for bad_observation in (b"", b"PRISM-RGB1\n" + b"\x00" * 10, b"WRONG" + snapshot.observation_bin[5:]):
        bad = dataclasses.replace(snapshot, observation_bin=bad_observation)
        with pytest.raises(ValueError, match="attribution replay decision"):
            replay.check_decision(
                position=POSITION,
                snapshot=bad,
                action_stdin=snapshot.action_stdin_json,
                evidence=evidence,
                expected_decision=expected,
            )


def test_check_decision_no_mutation_execution_files_or_oracle(monkeypatch):
    snapshot, evidence, base = _decision_fixture(GO_PREDICTION)
    expected = _decision_bytes(base)
    evidence_before = copy.deepcopy(evidence)
    action_before = bytes(snapshot.action_stdin_json)
    snapshot_before = (
        snapshot.case_json,
        snapshot.world_xml,
        snapshot.geometry_json,
        snapshot.observation_bin,
        snapshot.action_stdin_json,
    )
    forbidden = [
        (pilot_module, "_run_action_worker"),
        (pilot_module, "_utc_now"),
        (detector_module, "detect"),
        (oracle, "plan_oracle"),
        (edits, "plan_edits"),
        (snapshot_module, "load_snapshots"),
        (episode_module, "record_episode"),
        (world_module, "World"),
        (builtins, "open"),
    ]
    for owner, name in forbidden:
        monkeypatch.setattr(owner, name, _raise_call)
    assert replay.check_decision(
        position=POSITION,
        snapshot=snapshot,
        action_stdin=snapshot.action_stdin_json,
        evidence=evidence,
        expected_decision=expected,
    ) is None
    assert evidence == evidence_before
    assert snapshot.action_stdin_json == action_before
    assert (
        snapshot.case_json,
        snapshot.world_xml,
        snapshot.geometry_json,
        snapshot.observation_bin,
        snapshot.action_stdin_json,
    ) == snapshot_before


# ---------------------------------------------------------------------------
# check_trace
# ---------------------------------------------------------------------------


def test_check_trace_accepts_identical_hold_go_and_tolerated_deltas_in_order():
    hold_payload, hold_summary = _trace_payload(POSITION, "HOLD")
    assert hold_summary["success"] is False
    assert hold_summary["target_contact"] is False
    assert hold_summary["other_contact"] is False
    hold_bytes = _trace_bytes(hold_payload)
    assert replay.check_trace(
        position=POSITION,
        decision="HOLD",
        fresh_trace=hold_bytes,
        expected_trace=hold_bytes,
    ) == (0.0, 0.0, 0.0)

    base_payload, _ = _trace_payload(POSITION, "GO")
    assert base_payload["measurements"]["success"] is True
    x = list(base_payload["x_m"])
    normal = list(base_payload["normal_n"])
    other = list(base_payload["other_normal_n"])
    other[9] = 0.005
    base_payload, _ = _trace_payload(
        POSITION, "GO", x=x, normal=normal, other=other
    )
    expected_x = list(base_payload["x_m"])
    expected_normal = list(base_payload["normal_n"])
    expected_other = list(base_payload["other_normal_n"])
    expected_x[100] += 5e-10
    expected_normal[7] = 4e-10
    expected_other[9] += 7e-10
    expected_payload, _ = _trace_payload(
        POSITION, "GO", x=expected_x, normal=expected_normal, other=expected_other
    )
    result = replay.check_trace(
        position=POSITION,
        decision="GO",
        fresh_trace=_trace_bytes(base_payload),
        expected_trace=_trace_bytes(expected_payload),
    )
    assert result == (
        _calc_max_diff(base_payload["x_m"], expected_payload["x_m"]),
        _calc_max_diff(base_payload["normal_n"], expected_payload["normal_n"]),
        _calc_max_diff(base_payload["other_normal_n"], expected_payload["other_normal_n"]),
    )
    assert result[0] < 1e-9 and result[1] < 1e-9 and result[2] < 1e-9
    assert result[1] < result[0] < result[2]


def test_check_trace_absolute_1e_9_boundary_nextabove_and_large_forces():
    base_x = [START_X_M + (GOAL_X_M - START_X_M) * i / 1500.0 for i in range(1501)]
    base_x[0] = START_X_M
    base_x[-1] = GOAL_X_M
    base_x[5] = 0.0
    for array_name in ("x", "normal", "other"):
        if array_name == "x":
            x_exact, normal_exact, other_exact = list(base_x), [0.0] * 1500, [0.0] * 1500
            x_exact[5] = 1e-9
        elif array_name == "normal":
            x_exact, normal_exact, other_exact = list(base_x), [0.0] * 1500, [0.0] * 1500
            normal_exact[3] = 1e-9
        else:
            x_exact, normal_exact, other_exact = list(base_x), [0.0] * 1500, [0.0] * 1500
            other_exact[2] = 1e-9
        base_kwargs = dict(
            x=base_x,
            normal=[0.0] * 1500,
            other=[0.0] * 1500,
            contacts=((10, 1, 2),) if array_name == "other" else (),
        )
        base_payload, _ = _trace_payload(POSITION, "GO", **base_kwargs)
        exact_payload, _ = _trace_payload(
            POSITION,
            "GO",
            x=x_exact,
            normal=normal_exact,
            other=other_exact,
            contacts=((10, 1, 2),) if array_name == "other" else (),
        )
        result = replay.check_trace(
            position=POSITION,
            decision="GO",
            fresh_trace=_trace_bytes(base_payload),
            expected_trace=_trace_bytes(exact_payload),
        )
        assert 1e-9 in result
        assert max(result) == 1e-9

        above = math.nextafter(1e-9, math.inf)
        if array_name == "x":
            x_above = list(x_exact)
            x_above[5] = above
            above_payload, _ = _trace_payload(
                POSITION, "GO", x=x_above, normal=normal_exact, other=other_exact, contacts=((10, 1, 2),) if array_name == "other" else ()
            )
        elif array_name == "normal":
            normal_above = list(normal_exact)
            normal_above[3] = above
            above_payload, _ = _trace_payload(
                POSITION, "GO", x=x_exact, normal=normal_above, other=other_exact
            )
        else:
            other_above = list(other_exact)
            other_above[2] = above
            above_payload, _ = _trace_payload(
                POSITION, "GO", x=x_exact, normal=normal_exact, other=other_above, contacts=((10, 1, 2),)
            )
        with pytest.raises(ValueError, match="attribution replay trace"):
            replay.check_trace(
                position=POSITION,
                decision="GO",
                fresh_trace=_trace_bytes(base_payload),
                expected_trace=_trace_bytes(above_payload),
            )

    large_normal_a = [0.0] * 1500
    large_normal_b = [0.0] * 1500
    large_normal_a[10] = 1e9
    large_normal_b[10] = 1e9 + 1e-6
    normal_a_payload, _ = _trace_payload(POSITION, "GO", normal=large_normal_a)
    normal_b_payload, _ = _trace_payload(POSITION, "GO", normal=large_normal_b)
    with pytest.raises(ValueError, match="attribution replay trace"):
        replay.check_trace(
            position=POSITION,
            decision="GO",
            fresh_trace=_trace_bytes(normal_a_payload),
            expected_trace=_trace_bytes(normal_b_payload),
        )

    large_other_a = [0.0] * 1500
    large_other_b = [0.0] * 1500
    large_other_a[11] = 1e9
    large_other_b[11] = 1e9 + 1e-6
    other_a_payload, _ = _trace_payload(POSITION, "GO", other=large_other_a)
    other_b_payload, _ = _trace_payload(POSITION, "GO", other=large_other_b)
    with pytest.raises(ValueError, match="attribution replay trace"):
        replay.check_trace(
            position=POSITION,
            decision="GO",
            fresh_trace=_trace_bytes(other_a_payload),
            expected_trace=_trace_bytes(other_b_payload),
        )


def test_check_trace_threshold_crossings_within_tolerance_rejected():
    threshold = rail_probe.CONTACT_THRESHOLD_N
    small = 1e-10
    assert small < 1e-9
    assert math.isfinite(threshold)

    below = [0.0] * 1500
    above = [0.0] * 1500
    below[5] = threshold
    above[5] = threshold + small
    below_payload, below_summary = _trace_payload(POSITION, "GO", normal=below)
    above_payload, above_summary = _trace_payload(POSITION, "GO", normal=above)
    assert below_summary["target_contact"] is False
    assert below_summary["first_force_index"] is None
    assert above_summary["target_contact"] is True
    assert above_summary["first_force_index"] == 5
    with pytest.raises(ValueError, match="attribution replay trace"):
        replay.check_trace(
            position=POSITION,
            decision="GO",
            fresh_trace=_trace_bytes(below_payload),
            expected_trace=_trace_bytes(above_payload),
        )

    first_a = [0.0] * 1500
    first_b = [0.0] * 1500
    first_a[4] = threshold
    first_a[5] = threshold + small
    first_b[4] = threshold + small
    first_b[5] = threshold + small
    first_a_payload, first_a_summary = _trace_payload(POSITION, "GO", normal=first_a)
    first_b_payload, first_b_summary = _trace_payload(POSITION, "GO", normal=first_b)
    assert first_a_summary["first_force_index"] == 5
    assert first_b_summary["first_force_index"] == 4
    with pytest.raises(ValueError, match="first_force_index"):
        replay.check_trace(
            position=POSITION,
            decision="GO",
            fresh_trace=_trace_bytes(first_a_payload),
            expected_trace=_trace_bytes(first_b_payload),
        )

    other_a_payload, other_a_summary = _trace_payload(POSITION, "GO")
    other_b = [0.0] * 1500
    other_b[3] = small
    other_b_payload, other_b_summary = _trace_payload(POSITION, "GO", other=other_b)
    assert other_a_summary["other_contact"] is False
    assert other_a_summary["success"] is True
    assert other_b_summary["other_contact"] is True
    assert other_b_summary["success"] is False
    with pytest.raises(ValueError, match="other_contact"):
        replay.check_trace(
            position=POSITION,
            decision="GO",
            fresh_trace=_trace_bytes(other_a_payload),
            expected_trace=_trace_bytes(other_b_payload),
        )

    goal_a = [START_X_M + (GOAL_X_M - START_X_M) * i / 1500.0 for i in range(1501)]
    goal_a[0] = START_X_M
    goal_a[-1] = 0.22199999999999998
    goal_b = list(goal_a)
    goal_b[-1] = 0.222
    goal_a_payload, goal_a_summary = _trace_payload(POSITION, "GO", x=goal_a)
    goal_b_payload, goal_b_summary = _trace_payload(POSITION, "GO", x=goal_b)
    assert goal_a_summary["success"] is True
    assert goal_b_summary["success"] is False
    assert abs(goal_b[-1] - goal_a[-1]) < 1e-9
    with pytest.raises(ValueError, match="success"):
        replay.check_trace(
            position=POSITION,
            decision="GO",
            fresh_trace=_trace_bytes(goal_a_payload),
            expected_trace=_trace_bytes(goal_b_payload),
        )

    contact_payload, contact_summary = _trace_payload(
        POSITION, "GO", contacts=((10, 1, 2),)
    )
    assert contact_summary["other_contact"] is True
    assert contact_summary["success"] is False
    assert replay.check_trace(
        position=POSITION,
        decision="GO",
        fresh_trace=_trace_bytes(contact_payload),
        expected_trace=_trace_bytes(contact_payload),
    ) == (0.0, 0.0, 0.0)


def test_check_trace_measurements_validated_against_own_arrays():
    base_payload, _ = _trace_payload(
        POSITION,
        "GO",
        normal=[0.0] * 1500,
        contacts=((10, 1, 2), (20, 3, 4)),
    )
    base_x = list(base_payload["x_m"])
    base_x[3] = 0.001
    normal = [0.0] * 1500
    normal[5] = 1e-5
    payload, _ = _trace_payload(
        POSITION,
        "GO",
        x=base_x,
        normal=normal,
        other=[0.0] * 1500,
        contacts=((10, 1, 2), (20, 3, 4)),
    )
    good = _trace_bytes(payload)
    assert replay.check_trace(
        position=POSITION,
        decision="GO",
        fresh_trace=good,
        expected_trace=good,
    ) == (0.0, 0.0, 0.0)

    mutations = {
        "peak_normal_n": 2e-5,
        "peak_other_normal_n": 0.1,
        "progress_m": 0.0,
        "final_x_m": 0.0,
        "goal_error_m": 0.1,
        "stationary_max_dev_m": 0.0,
        "first_force_index": 1,
        "first_force_time_s": 0.0,
        "other_contact_count": 1,
        "target_contact": False,
        "collision": False,
        "other_contact": False,
        "success": True,
    }
    for field, value in mutations.items():
        mutated = copy.deepcopy(payload)
        mutated["measurements"][field] = value
        with pytest.raises(ValueError, match="attribution replay trace"):
            replay.check_trace(
                position=POSITION,
                decision="GO",
                fresh_trace=_trace_bytes(mutated),
                expected_trace=good,
            )
    missing = copy.deepcopy(payload)
    del missing["measurements"]["success"]
    with pytest.raises(ValueError, match="attribution replay trace"):
        replay.check_trace(
            position=POSITION,
            decision="GO",
            fresh_trace=_trace_bytes(missing),
            expected_trace=good,
        )
    extra = copy.deepcopy(payload)
    extra["measurements"]["extra"] = 1.0
    with pytest.raises(ValueError, match="attribution replay trace"):
        replay.check_trace(
            position=POSITION,
            decision="GO",
            fresh_trace=good,
            expected_trace=_trace_bytes(extra),
        )
    bool_int = copy.deepcopy(payload)
    bool_int["measurements"]["success"] = 1
    with pytest.raises(ValueError, match="attribution replay trace"):
        replay.check_trace(
            position=POSITION,
            decision="GO",
            fresh_trace=good,
            expected_trace=_trace_bytes(bool_int),
        )
    mutated_value = copy.deepcopy(payload)
    mutated_value["measurements"]["peak_normal_n"] += 1e-9
    with pytest.raises(ValueError, match="attribution replay trace"):
        replay.check_trace(
            position=POSITION,
            decision="GO",
            fresh_trace=_trace_bytes(mutated_value),
            expected_trace=good,
        )


def test_check_trace_invalid_forces_lengths_contacts_pose_and_parsing():
    payload, _ = _trace_payload(POSITION, "GO")
    good = _trace_bytes(payload)
    kwargs = dict(position=POSITION, decision="GO", expected_trace=good)

    for bad in (None, "text", bytearray(good), 1):
        with pytest.raises(ValueError, match="attribution replay trace"):
            replay.check_trace(fresh_trace=bad, **kwargs)
    duplicate = good.replace(b'"step_s"', b'"step_s": 0.002, "step_s"', 1)
    nonfinite = good.replace(b'"normal_n": [', b'"normal_n": [NaN, ', 1)
    malformed = [
        b"",
        b"not json",
        b"\xff",
        b"[]",
        b"{} {}",
        duplicate,
        nonfinite,
        good.replace(b"0.002", b"1e999", 1),
    ]
    for bad in malformed:
        with pytest.raises(ValueError, match="attribution replay trace"):
            replay.check_trace(fresh_trace=bad, **kwargs)

    for field in (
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
    ):
        mutated = copy.deepcopy(payload)
        if field == "schema":
            mutated[field] = "wrong"
        elif field == "task":
            mutated[field] = "wrong"
        elif field == "position":
            mutated[field] = 1
        elif field == "seed":
            mutated[field] = 4102
        elif field == "lateral_mm":
            mutated[field] = 60
        elif field == "level":
            mutated[field] = 1
        elif field == "case_digest":
            mutated[field] = "0" * 64
        elif field == "command":
            mutated[field] = "HOLD"
        elif field == "step_s":
            mutated[field] = 0.001
        elif field == "n_steps":
            mutated[field] = 1499
        elif field == "units":
            mutated[field] = {"x_m": "cm", "normal_n": "N", "other_normal_n": "N", "step_s": "s", "time": "s"}
        else:
            mutated[field] = copy.deepcopy(mutated[field])
            mutated[field]["x_m_count"] = 1500
        with pytest.raises(ValueError, match="attribution replay trace"):
            replay.check_trace(
                position=POSITION,
                decision="GO",
                fresh_trace=_trace_bytes(mutated),
                expected_trace=good,
            )

    negative_normal = copy.deepcopy(payload)
    negative_normal["normal_n"][0] = -1e-9
    negative_other = copy.deepcopy(payload)
    negative_other["other_normal_n"][0] = -1e-9
    bad_start = copy.deepcopy(payload)
    bad_start["x_m"][0] = START_X_M + 1e-6
    wrong_lengths = []
    for field, length in (
        ("x_m", 1500),
        ("x_m", 1502),
        ("normal_n", 1499),
        ("normal_n", 1501),
        ("other_normal_n", 1499),
        ("other_normal_n", 1501),
    ):
        mutated = copy.deepcopy(payload)
        array = list(mutated[field])[:length]
        if len(array) < length:
            array.extend([0.0] * (length - len(array)))
        mutated[field] = array
        wrong_lengths.append(mutated)
    bad_force_type = copy.deepcopy(payload)
    bad_force_type["normal_n"][0] = "0"
    bad_force_bool = copy.deepcopy(payload)
    bad_force_bool["normal_n"][0] = False
    bad_contacts = []
    for contacts in (
        [[10, 1]],
        [[10, 1, 2, 3]],
        [[-1, 1, 2]],
        [[10, -1, 2]],
        [[10, 1, -2]],
        [[1500, 1, 2]],
        [[True, 1, 2]],
        [[10, 1.0, 2]],
        "not a list",
        [[10, 1, 2, 3]],
    ):
        mutated = copy.deepcopy(payload)
        mutated["other_contacts"] = contacts
        bad_contacts.append(mutated)
    for mutated in [
        negative_normal,
        negative_other,
        bad_start,
        *wrong_lengths,
        bad_force_type,
        bad_force_bool,
        *bad_contacts,
    ]:
        with pytest.raises(ValueError, match="attribution replay trace"):
            replay.check_trace(
                position=POSITION,
                decision="GO",
                fresh_trace=_trace_bytes(mutated),
                expected_trace=good,
            )

    for bad_position in (True, False, 0.0, "0", None, -1, 40):
        with pytest.raises(ValueError, match="attribution replay trace"):
            replay.check_trace(
                position=bad_position,
                decision="GO",
                fresh_trace=good,
                expected_trace=good,
            )
    for bad_decision in (None, True, 1, "go", "yes", ""):
        with pytest.raises(ValueError, match="attribution replay trace"):
            replay.check_trace(
                position=POSITION,
                decision=bad_decision,
                fresh_trace=good,
                expected_trace=good,
            )
    swapped_payload, _ = _trace_payload(1, "GO")
    with pytest.raises(ValueError, match="attribution replay trace"):
        replay.check_trace(
            position=POSITION,
            decision="GO",
            fresh_trace=_trace_bytes(swapped_payload),
            expected_trace=good,
        )


def test_check_trace_ordered_events_and_exact_flags_and_index_time():
    payload, summary = _trace_payload(
        POSITION,
        "GO",
        contacts=((10, 101, 2), (20, 202, 3)),
    )
    good = _trace_bytes(payload)
    assert summary["other_contact"] is True
    assert summary["other_contact_count"] == 2
    assert summary["success"] is False
    assert replay.check_trace(
        position=POSITION,
        decision="GO",
        fresh_trace=good,
        expected_trace=good,
    ) == (0.0, 0.0, 0.0)

    reordered = copy.deepcopy(payload)
    reordered["other_contacts"] = [[20, 202, 3], [10, 101, 2]]
    changed = copy.deepcopy(payload)
    changed["other_contacts"] = [[10, 101, 2], [20, 999, 3]]
    missing = copy.deepcopy(payload)
    missing["other_contacts"] = [[10, 101, 2]]
    extra = copy.deepcopy(payload)
    extra["other_contacts"] = [[10, 101, 2], [20, 202, 3], [30, 303, 4]]
    duplicate = copy.deepcopy(payload)
    duplicate["other_contacts"] = [[10, 101, 2], [10, 101, 2]]
    for mutated in (reordered, changed, missing, extra, duplicate):
        with pytest.raises(ValueError, match="attribution replay trace"):
            replay.check_trace(
                position=POSITION,
                decision="GO",
                fresh_trace=_trace_bytes(mutated),
                expected_trace=good,
            )

    first_payload, first_summary = _trace_payload(
        POSITION, "GO", normal=[0.0] * 1499 + [1e-5]
    )
    assert first_summary["first_force_index"] == 1499
    assert first_summary["first_force_time_s"] == 1499 * rail_probe.STEP_S
    assert first_summary["peak_normal_n"] == 1e-5




def _masked_go_trace(final_x, condition):
    x = [START_X_M] * 1500 + [final_x]
    normal = [0.0] * 1500
    other = [0.0] * 1500
    contacts = ()
    if condition == "target_contact":
        normal[10] = 2.0
    elif condition == "other_force":
        other[11] = 2.0
    elif condition == "other_contact_event":
        contacts = ((12, 3, 4),)
    else:
        raise AssertionError("unknown condition")
    payload, summary = _trace_payload(
        POSITION, "GO", x=x, normal=normal, other=other, contacts=contacts
    )
    assert summary["success"] is False
    if condition == "target_contact":
        assert summary["target_contact"] is True
        assert summary["other_contact"] is False
    elif condition == "other_force":
        assert summary["target_contact"] is False
        assert summary["other_contact"] is True
    else:
        assert summary["target_contact"] is False
        assert summary["other_contact"] is True
        assert summary["other_contact_count"] == 1
    return payload


def test_check_trace_go_goal_endpoint_flip_masked_by_contact_rejected():
    endpoints = {
        "low": (0.218 + 1e-11, 0.218 - 1e-11),
        "high": (0.222 - 1e-11, 0.222 + 1e-11),
    }
    design = {
        "low": (0.218 + 2e-11, 0.218 - 2e-11),
        "high": (0.222 - 2e-11, 0.222 + 2e-11),
    }
    for endpoint, (inside, outside) in endpoints.items():
        assert abs(inside - GOAL_X_M) <= 0.002
        assert abs(outside - GOAL_X_M) > 0.002
        inside_far, outside_far = design[endpoint]
        assert abs(inside_far - GOAL_X_M) <= 0.002
        assert abs(outside_far - GOAL_X_M) > 0.002
        assert 0.0 < abs(inside - inside_far) < 1e-9
        assert 0.0 < abs(outside - outside_far) < 1e-9
        assert 0.0 < abs(outside - inside) < 1e-9
        for condition in ("target_contact", "other_force", "other_contact_event"):
            inside_bytes = _trace_bytes(_masked_go_trace(inside, condition))
            outside_bytes = _trace_bytes(_masked_go_trace(outside, condition))
            for fresh, expected in (
                (inside_bytes, outside_bytes),
                (outside_bytes, inside_bytes),
            ):
                with pytest.raises(ValueError, match="attribution replay trace"):
                    replay.check_trace(
                        position=POSITION,
                        decision="GO",
                        fresh_trace=fresh,
                        expected_trace=expected,
                    )
            for first, second in (
                (inside, inside_far),
                (outside, outside_far),
            ):
                first_bytes = _trace_bytes(_masked_go_trace(first, condition))
                second_bytes = _trace_bytes(_masked_go_trace(second, condition))
                assert replay.check_trace(
                    position=POSITION,
                    decision="GO",
                    fresh_trace=first_bytes,
                    expected_trace=second_bytes,
                ) == (abs(first - second), 0.0, 0.0)

    hold_x = [START_X_M] * 1500
    hold_a, hold_a_summary = _trace_payload(
        POSITION, "HOLD", x=hold_x + [endpoints["low"][0]]
    )
    hold_b, hold_b_summary = _trace_payload(
        POSITION, "HOLD", x=hold_x + [endpoints["low"][1]]
    )
    assert hold_a_summary["success"] is False
    assert hold_b_summary["success"] is False
    assert replay.check_trace(
        position=POSITION,
        decision="HOLD",
        fresh_trace=_trace_bytes(hold_a),
        expected_trace=_trace_bytes(hold_b),
    ) == (abs(endpoints["low"][0] - endpoints["low"][1]), 0.0, 0.0)


def test_check_trace_nonfinite_difference_rejected():
    giant = [START_X_M + (GOAL_X_M - START_X_M) * i / 1500.0 for i in range(1501)]
    giant[0] = START_X_M
    giant[-1] = GOAL_X_M
    giant[1] = 1e308
    opposite = list(giant)
    opposite[1] = -1e308
    giant_payload, _ = _trace_payload(POSITION, "GO", x=giant)
    opposite_payload, _ = _trace_payload(POSITION, "GO", x=opposite)
    with pytest.raises(ValueError, match="not finite"):
        replay.check_trace(
            position=POSITION,
            decision="GO",
            fresh_trace=_trace_bytes(giant_payload),
            expected_trace=_trace_bytes(opposite_payload),
        )


def test_check_trace_no_mutation_execution_files_or_oracle(monkeypatch):
    payload, _ = _trace_payload(POSITION, "GO")
    fresh = list(payload["x_m"])
    expected_x = list(fresh)
    fresh[10] = 0.0
    expected_x[10] = 5e-10
    fresh_payload, _ = _trace_payload(POSITION, "GO", x=fresh)
    expected_payload, _ = _trace_payload(POSITION, "GO", x=expected_x)
    fresh_bytes = _trace_bytes(fresh_payload)
    expected_bytes = _trace_bytes(expected_payload)
    forbidden = [
        (pilot_module, "_run_action_worker"),
        (pilot_module, "_utc_now"),
        (detector_module, "detect"),
        (oracle, "plan_oracle"),
        (edits, "plan_edits"),
        (snapshot_module, "load_snapshots"),
        (episode_module, "record_episode"),
        (world_module, "World"),
        (builtins, "open"),
    ]
    for owner, name in forbidden:
        monkeypatch.setattr(owner, name, _raise_call)
    result = replay.check_trace(
        position=POSITION,
        decision="GO",
        fresh_trace=fresh_bytes,
        expected_trace=expected_bytes,
    )
    assert result == (5e-10, 0.0, 0.0)
    assert fresh_bytes == _trace_bytes(fresh_payload)
    assert expected_bytes == _trace_bytes(expected_payload)
