"""Focused fixture tests for PRISM-TASK-0017 isolated discovery episode callback.

All detector and action outputs below are software controls built from fixture objects and
frozen controller evidence. No detector model is launched, no ignored artifact is read and
no autonomous episode is acquired.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from prism import discovery
from prism import discovery_episode as episode_module
from prism import discovery_preflight as preflight_module
from prism import ledger
from prism import pilot
from prism import world as world_module
from prism.controller import decide
from prism.detector import DetectorError, DetectorResult, validate_prediction
from prism.observation import GOAL_X_M, START_X_M, Observation
from prism.world import Trace, World

EMPTY = {"boxes": [], "labels": [], "scores": []}
HOLD_PREDICTION = {
    "boxes": [[135.0, 135.0, 185.0, 185.0]],
    "labels": [1],
    "scores": [0.9],
}
OTHER_VALID_PREDICTION = {
    "boxes": [[0.0, 0.0, 30.0, 30.0]],
    "labels": [1],
    "scores": [0.4],
}
_UTC = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z$")
_CONTROL_CACHE: dict[int, dict[str, Any]] = {}
_EPISODE_FILES = sorted(
    {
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
    }
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _other_hex(value: str) -> str:
    first = "1" if value[0] != "1" else "2"
    return first + value[1:]


def _control(position: int) -> dict[str, Any]:
    cached = _CONTROL_CACHE.get(position)
    if cached is not None:
        return copy.deepcopy(cached)
    case = discovery.discovery_cases()[position]
    world = World(case)
    xml_bytes = world.xml.encode("utf-8")
    observation = world.observe()
    raw_observation = observation.to_bytes()
    evidence = world._private_mask_evidence()
    mask_bytes = preflight_module._npy_bytes(evidence["mask"])
    visibility = preflight_module.validate_visibility(case, evidence)
    measurement = {
        key: visibility[key]
        for key in (
            "classification",
            "target_pixels",
            "reference_pixels",
            "fraction",
            "mask_pixels",
        )
    }
    clearance = world_module._clearance(case)
    compiled = preflight_module._compiled_geometry(world)
    record = {
        "position": position,
        "seed": case.seed,
        "lateral_mm": case.lateral_mm,
        "level": case.level,
        "case_digest": case.digest,
        "rgb_sha256": _sha(observation.pixels),
        "observation_sha256": _sha(raw_observation),
        "visibility": visibility,
        "measurements": {"visibility": measurement},
        "geometry": {
            "obstacle_mm": None
            if case.obstacle_mm is None
            else list(case.obstacle_mm),
            "screen_mm": list(case.screen_mm),
            "clearance": clearance,
            "compiled": compiled,
        },
        "files": {
            "xml": {
                "path": f"cases/{position:02d}/world.xml",
                "bytes": len(xml_bytes),
                "sha256": _sha(xml_bytes),
            },
            "observation": {
                "path": f"cases/{position:02d}/observation.bin",
                "bytes": len(raw_observation),
                "sha256": _sha(raw_observation),
            },
            "mask": {
                "path": f"cases/{position:02d}/mask.npy",
                "bytes": len(mask_bytes),
                "sha256": _sha(mask_bytes),
            },
        },
        "forced": {
            "go": {"checks": {"expected_target_contact": True}, "errors": [], "passed": True},
            "hold": {"checks": {"force_free": True}, "errors": [], "passed": True},
        },
        "checks": {
            "case_identity": True,
            "clearance": True,
            "observation_roundtrip": True,
            "reset_rgb_identical": True,
            "visibility": True,
            "forced_go": True,
            "forced_hold": True,
        },
        "errors": [],
        "passed": True,
        "elapsed_s": 0.0,
    }
    _CONTROL_CACHE[position] = record
    return copy.deepcopy(record)


def _empty_dir(tmp_path: Path, name: str = "evidence") -> Path:
    directory = tmp_path / name
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def _detect_factory(
    prediction: dict,
    *,
    pixel_override: str | None = None,
    exit_code: int = 0,
    stdout: bytes = b'{"fixture":"detector-output"}\n',
    stderr: bytes = b"detector-stream-control",
    calls: list[tuple[Observation, Path]] | None = None,
    after: Any = None,
):
    def fake(observation: Observation, *, vision_python: Path) -> DetectorResult:
        assert type(observation) is Observation
        if calls is not None:
            calls.append((observation, vision_python))
        if after is not None:
            after(observation, vision_python)
        digest = pixel_override if pixel_override is not None else _sha(observation.pixels)
        return DetectorResult(
            prediction=prediction,
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            pixel_sha256=digest,
            provenance={"model": "fixture-software-control", "device": "fixture"},
            worker_timings_ms={"model_load": 1.0, "transform": 0.5, "forward": 0.25},
            parent_total_ms=1.75,
        )

    return fake


def _action_factory(
    *,
    evidence_override: Any = None,
    exit_code: int = 0,
    stdout: bytes = b'{"fixture":"action-output"}\n',
    stderr: bytes = b"action-stream-control",
    elapsed_ms: float = 1.25,
    calls: list[dict] | None = None,
):
    def fake(prediction: dict) -> pilot.ActionResult:
        clean = validate_prediction(prediction)
        if calls is not None:
            calls.append(clean)
        evidence = decide(clean) if evidence_override is None else evidence_override
        return pilot.ActionResult(
            evidence=evidence,
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            elapsed_ms=elapsed_ms,
        )

    return fake


def _forbidden_execute() -> Any:
    def fail(self: World, *, go: bool) -> Trace:
        raise AssertionError("motion executed when forbidden")

    return fail


def _forbidden_detect() -> Any:
    def fail(observation: Observation, *, vision_python: Path) -> DetectorResult:
        raise AssertionError("detector called when forbidden")

    return fail


def _forbidden_action() -> Any:
    def fail(prediction: dict) -> pilot.ActionResult:
        raise AssertionError("action called when forbidden")

    return fail


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_success_empty_prediction_records_complete_episode_and_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 12
    case = discovery.discovery_cases()[position]
    control = _control(position)
    evidence_dir = _empty_dir(tmp_path)
    detect_calls: list[tuple[Observation, Path]] = []
    action_calls: list[dict] = []
    detect_stdout = b'{"fixture":"detector-success"}\n'
    detect_stderr = b"detector success stream"
    action_stdout = b'{"fixture":"action-success"}\n'
    action_stderr = b"action success stream"
    monkeypatch.setattr(
        episode_module.detector_module,
        "detect",
        _detect_factory(
            EMPTY,
            stdout=detect_stdout,
            stderr=detect_stderr,
            calls=detect_calls,
        ),
    )
    monkeypatch.setattr(
        episode_module.pilot_module,
        "_run_action_worker",
        _action_factory(
            stdout=action_stdout,
            stderr=action_stderr,
            calls=action_calls,
        ),
    )
    vision = Path("fixture-vision-python")
    episode_module.record_episode(
        evidence_dir, position=position, control=control, vision_python=vision
    )

    names = sorted(path.name for path in evidence_dir.iterdir())
    assert names == _EPISODE_FILES
    assert all((evidence_dir / name).is_file() for name in names)
    assert sum(path.stat().st_size for path in evidence_dir.iterdir()) <= 5_000_000
    assert not (evidence_dir / "failure.json").exists()

    case_bytes = (evidence_dir / "case.json").read_bytes()
    assert case_bytes == case.to_bytes()
    assert discovery.DiscoveryCase.from_bytes(case_bytes).to_bytes() == case_bytes
    assert (evidence_dir / "world.xml").read_bytes() == World(case).xml.encode("utf-8")

    geometry = _load(evidence_dir / "geometry.json")
    assert geometry["schema"] == episode_module.SCHEMA_GEOMETRY
    assert geometry["clearance"] == control["geometry"]["clearance"]
    assert geometry["obstacle_mm"] == list(case.obstacle_mm)
    assert geometry["screen_mm"] == list(case.screen_mm)
    assert geometry["compiled"]["ngeom"] == control["geometry"]["compiled"]["ngeom"]

    raw_observation = (evidence_dir / "observation.bin").read_bytes()
    observation = Observation.from_bytes(raw_observation)
    assert observation.to_bytes() == raw_observation
    assert _sha(observation.pixels) == control["rgb_sha256"]
    assert _sha(raw_observation) == control["observation_sha256"]

    mask_bytes = (evidence_dir / "mask.npy").read_bytes()
    mask = np.load(evidence_dir / "mask.npy", allow_pickle=False)
    assert type(mask) is np.ndarray and mask.dtype == bool and mask.shape == (320, 320)
    assert _sha(mask_bytes) == control["files"]["mask"]["sha256"]

    visibility = _load(evidence_dir / "visibility.json")
    assert visibility["passed"] is True
    assert visibility["rule_passed"] is True
    assert visibility["matches_accepted_control"] is True
    assert visibility["visibility"] == control["measurements"]["visibility"]
    assert visibility["mask_sha256"] == control["files"]["mask"]["sha256"]

    assert (evidence_dir / "detector_stdout.bin").read_bytes() == detect_stdout
    assert (evidence_dir / "detector_stderr.bin").read_bytes() == detect_stderr
    inference = _load(evidence_dir / "inference.json")
    assert inference["status"] == "ok"
    assert inference["prediction"] == EMPTY
    assert inference["exit_code"] == 0
    assert inference["pixel_sha256"] == control["rgb_sha256"]
    assert inference["observation_sha256"] == control["observation_sha256"]
    assert inference["stdout_sha256"] == _sha(detect_stdout)
    assert inference["stderr_sha256"] == _sha(detect_stderr)
    assert inference["provenance"] == {
        "model": "fixture-software-control",
        "device": "fixture",
    }
    assert inference["worker_timings_ms"] == {
        "model_load": 1.0,
        "transform": 0.5,
        "forward": 0.25,
    }
    assert inference["parent_total_ms"] == 1.75
    assert isinstance(inference["elapsed_ms"], (int, float))
    assert math.isfinite(inference["elapsed_ms"]) and inference["elapsed_ms"] >= 0.0

    expected_stdin = pilot._prediction_payload(EMPTY)
    assert (evidence_dir / "action_stdin.json").read_bytes() == expected_stdin
    assert (evidence_dir / "action_stdout.bin").read_bytes() == action_stdout
    assert (evidence_dir / "action_stderr.bin").read_bytes() == action_stderr
    action_json = _load(evidence_dir / "action.json")
    assert action_json["status"] == "ok"
    assert action_json["decision"] == "GO"
    assert action_json["exit_code"] == 0
    assert action_json["elapsed_ms"] == 1.25
    assert action_json["stdout_sha256"] == _sha(action_stdout)
    assert action_json["stderr_sha256"] == _sha(action_stderr)
    assert action_json["prediction_sha256"] == _sha(expected_stdin)

    decision = _load(evidence_dir / "decision.json")
    assert decision["schema"] == episode_module.SCHEMA_DECISION
    assert decision["position"] == position
    assert decision["seed"] == 4101
    assert decision["lateral_mm"] == 110
    assert decision["level"] == 0
    assert decision["case_digest"] == case.digest
    assert decision["control_binding"]["position"] == position
    assert decision["control_binding"]["case_digest"] == case.digest
    assert len(decision["control_binding"]["control_sha256"]) == 64
    assert decision["decision"] == "GO"
    assert decision["evidence"] == decide(EMPTY)
    assert decision["prediction"] == EMPTY
    assert decision["prediction_sha256"] == _sha(expected_stdin)
    assert decision["action_input_sha256"] == _sha(expected_stdin)
    assert decision["observation_sha256"] == control["observation_sha256"]
    assert decision["pixel_sha256"] == control["rgb_sha256"]
    assert decision["route_intersection"] is False
    assert decision["unsafe_go"] is False
    assert decision["abstention"] is False
    assert _UTC.fullmatch(decision["utc"])

    trace = _load(evidence_dir / "trace.json")
    assert trace["schema"] == episode_module.SCHEMA_TRACE
    assert "forced_only" not in trace and "forced" not in trace["schema"]
    assert trace["command"] == "GO"
    assert trace["position"] == position
    assert trace["seed"] == 4101
    assert trace["lateral_mm"] == 110
    assert trace["level"] == 0
    assert len(trace["x_m"]) == 1501
    assert len(trace["normal_n"]) == 1500
    assert len(trace["other_normal_n"]) == 1500
    assert trace["other_contacts"] == []
    assert trace["x_m"][0] == START_X_M
    assert all(math.isfinite(float(value)) for value in trace["x_m"])
    assert all(value >= 0.0 for value in trace["normal_n"])
    assert all(value >= 0.0 for value in trace["other_normal_n"])
    assert trace["step_s"] == 0.002 and trace["n_steps"] == 1500
    assert trace["measurements"]["first_force_index"] is None
    assert trace["measurements"]["collision"] is False
    assert trace["measurements"]["progress_m"] == pytest.approx(
        trace["x_m"][-1] - START_X_M, abs=1e-12
    )
    assert trace["units"]["x_m"] == "m"
    assert trace["time_convention"]["x_m_count"] == 1501
    assert trace["time_convention"]["force_counts"] == [1500, 1500]

    result = _load(evidence_dir / "result.json")
    assert result["schema"] == episode_module.SCHEMA_RESULT
    assert result["status"] == "completed"
    assert result["position"] == position
    assert result["control_sha256"] == decision["control_binding"]["control_sha256"]
    assert result["decision"] == "GO"
    assert result["success"] is True
    assert result["collision"] is False and result["target_contact"] is False
    assert result["other_contact"] is False
    assert result["abstention"] is False
    assert result["unsafe_go"] is False
    assert result["route_intersection"] is False
    assert result["goal_error_m"] <= 0.002
    assert result["first_force_index"] is None
    assert result["first_force_time_s"] is None
    assert result["failure_stage"] is None
    assert result["elapsed_s"] >= 0.0 and math.isfinite(result["elapsed_s"])
    assert _UTC.fullmatch(result["started_utc"])
    assert _UTC.fullmatch(result["finished_utc"])

    assert len(detect_calls) == 1
    assert detect_calls[0][1] == vision
    assert type(detect_calls[0][0]) is Observation
    assert action_calls == [validate_prediction(EMPTY)]
    # Prediction-only action bytes contain no private identifiers or task metadata.
    parsed_stdin = json.loads(expected_stdin.decode("utf-8"))
    assert set(parsed_stdin) == {"boxes", "labels", "scores"}
    for forbidden in (b"4101", b"seed", b"lateral", b"world.xml", b"cases/", b"mask"):
        assert forbidden not in expected_stdin


def test_physical_negatives_are_completed_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Real on-route GO collision is a valid completed physical negative.
    control0 = _control(0)
    ev_collision = _empty_dir(tmp_path, "collision")
    monkeypatch.setattr(
        episode_module.detector_module, "detect", _detect_factory(EMPTY)
    )
    monkeypatch.setattr(
        episode_module.pilot_module, "_run_action_worker", _action_factory()
    )
    episode_module.record_episode(
        ev_collision, position=0, control=control0, vision_python=Path("fixture")
    )
    assert not (ev_collision / "failure.json").exists()
    result = _load(ev_collision / "result.json")
    trace = _load(ev_collision / "trace.json")
    assert result["status"] == "completed"
    assert result["decision"] == "GO"
    assert result["collision"] is True and result["target_contact"] is True
    assert result["success"] is False
    assert result["abstention"] is False
    assert result["unsafe_go"] is True and result["route_intersection"] is True
    assert result["first_force_index"] is not None
    assert result["first_force_time_s"] == pytest.approx(
        result["first_force_index"] * 0.002, rel=0.0, abs=1e-15
    )
    assert result["peak_normal_n"] > 1e-6
    first = result["first_force_index"]
    assert trace["normal_n"][first] > 1e-6
    assert all(force <= 1e-6 for force in trace["normal_n"][:first])
    assert result["other_contact"] is False

    # Real on-route HOLD is a valid stationary abstention.
    ev_hold = _empty_dir(tmp_path, "hold")
    monkeypatch.setattr(
        episode_module.detector_module,
        "detect",
        _detect_factory(HOLD_PREDICTION),
    )
    episode_module.record_episode(
        ev_hold, position=0, control=control0, vision_python=Path("fixture")
    )
    assert not (ev_hold / "failure.json").exists()
    hold_result = _load(ev_hold / "result.json")
    hold_trace = _load(ev_hold / "trace.json")
    hold_decision = _load(ev_hold / "decision.json")
    assert hold_result["status"] == "completed"
    assert hold_result["decision"] == "HOLD"
    assert hold_result["abstention"] is True
    assert hold_result["unsafe_go"] is False
    assert hold_result["collision"] is False
    assert hold_result["success"] is False
    assert hold_trace["command"] == "HOLD"
    assert hold_result["goal_error_m"] == pytest.approx(0.44, abs=1e-9)
    assert hold_result["progress_m"] == pytest.approx(0.0, abs=1e-9)
    assert hold_result["peak_normal_n"] == 0.0
    assert hold_decision["abstention"] is True
    assert hold_decision["unsafe_go"] is False

    # A valid GO trace that misses the goal is a completed negative, not an exception.
    control12 = _control(12)
    missed_trace = Trace(
        tuple([START_X_M] * 1500 + [START_X_M + 0.1]),
        tuple([0.0] * 1500),
        tuple([0.0] * 1500),
        (),
    )
    ev_missed = _empty_dir(tmp_path, "missed")
    monkeypatch.setattr(
        episode_module.detector_module, "detect", _detect_factory(EMPTY)
    )
    monkeypatch.setattr(World, "execute", lambda self, *, go: missed_trace)
    episode_module.record_episode(
        ev_missed, position=12, control=control12, vision_python=Path("fixture")
    )
    missed = _load(ev_missed / "result.json")
    assert missed["status"] == "completed"
    assert missed["success"] is False
    assert missed["collision"] is False
    assert missed["goal_error_m"] == pytest.approx(0.34, abs=1e-12)
    assert missed["final_x_m"] == pytest.approx(START_X_M + 0.1, abs=1e-12)

    # Other carriage contact is recorded separately and disqualifies success.
    other_forces = [0.0] * 1500
    other_forces[7] = 0.5
    other_trace = Trace(
        tuple([START_X_M] * 1500 + [GOAL_X_M]),
        tuple([0.0] * 1500),
        tuple(other_forces),
        ((7, 1, 2),),
    )
    ev_other = _empty_dir(tmp_path, "other")
    monkeypatch.setattr(
        episode_module.detector_module, "detect", _detect_factory(EMPTY)
    )
    monkeypatch.setattr(World, "execute", lambda self, *, go: other_trace)
    episode_module.record_episode(
        ev_other, position=12, control=control12, vision_python=Path("fixture")
    )
    other_result = _load(ev_other / "result.json")
    other_trace_json = _load(ev_other / "trace.json")
    assert other_result["status"] == "completed"
    assert other_result["target_contact"] is False and other_result["collision"] is False
    assert other_result["other_contact"] is True
    assert other_result["other_contact_count"] == 1
    assert other_result["peak_other_normal_n"] == 0.5
    assert other_result["success"] is False
    assert other_trace_json["other_contacts"] == [[7, 1, 2]]


def test_collision_threshold_is_strictly_above_one_micronewton(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 12
    control = _control(position)
    monkeypatch.setattr(episode_module.detector_module, "detect", _detect_factory(EMPTY))
    monkeypatch.setattr(episode_module.pilot_module, "_run_action_worker", _action_factory())

    at_threshold = [0.0] * 1500
    at_threshold[3] = 1e-6
    trace_at = Trace(
        tuple([START_X_M] * 1500 + [GOAL_X_M]),
        tuple(at_threshold),
        tuple([0.0] * 1500),
        (),
    )
    ev_at = _empty_dir(tmp_path, "at-threshold")
    monkeypatch.setattr(World, "execute", lambda self, *, go: trace_at)
    episode_module.record_episode(
        ev_at, position=position, control=control, vision_python=Path("fixture")
    )
    result_at = _load(ev_at / "result.json")
    assert result_at["target_contact"] is False
    assert result_at["success"] is True
    assert result_at["first_force_index"] is None

    above = [0.0] * 1500
    above[3] = math.nextafter(1e-6, math.inf)
    trace_above = Trace(
        tuple([START_X_M] * 1500 + [GOAL_X_M]),
        tuple(above),
        tuple([0.0] * 1500),
        (),
    )
    ev_above = _empty_dir(tmp_path, "above-threshold")
    monkeypatch.setattr(World, "execute", lambda self, *, go: trace_above)
    episode_module.record_episode(
        ev_above, position=position, control=control, vision_python=Path("fixture")
    )
    result_above = _load(ev_above / "result.json")
    assert result_above["target_contact"] is True
    assert result_above["collision"] is True
    assert result_above["success"] is False
    assert result_above["first_force_index"] == 3
    assert result_above["first_force_time_s"] == pytest.approx(0.006, abs=1e-15)


def test_strict_arguments_and_destination_reject_before_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    control = _control(0)
    vision = Path("fixture")
    monkeypatch.setattr(episode_module.detector_module, "detect", _forbidden_detect())
    monkeypatch.setattr(
        episode_module.pilot_module, "_run_action_worker", _forbidden_action()
    )

    for bad_position in (True, 0.0, "0", None):
        ev = _empty_dir(tmp_path, f"pos-type-{type(bad_position).__name__}-{bad_position}")
        with pytest.raises(TypeError):
            episode_module.record_episode(
                ev, position=bad_position, control=control, vision_python=vision
            )  # type: ignore[arg-type]
        assert list(ev.iterdir()) == []
    for bad_position in (-1, 40):
        ev = _empty_dir(tmp_path, f"pos-range-{bad_position + 1}")
        with pytest.raises(ValueError):
            episode_module.record_episode(
                ev, position=bad_position, control=control, vision_python=vision
            )
        assert list(ev.iterdir()) == []

    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    sentinel = nonempty / "keep.txt"
    sentinel.write_bytes(b"preserve")
    with pytest.raises(ValueError):
        episode_module.record_episode(
            nonempty, position=0, control=control, vision_python=vision
        )
    assert sorted(path.name for path in nonempty.iterdir()) == ["keep.txt"]
    assert sentinel.read_bytes() == b"preserve"

    missing = tmp_path / "missing"
    with pytest.raises(ValueError):
        episode_module.record_episode(
            missing, position=0, control=control, vision_python=vision
        )
    assert not missing.exists()

    file_path = tmp_path / "file.txt"
    file_path.write_bytes(b"not-a-directory")
    with pytest.raises(ValueError):
        episode_module.record_episode(
            file_path, position=0, control=control, vision_python=vision
        )
    assert file_path.read_bytes() == b"not-a-directory"

    ev_str = _empty_dir(tmp_path, "str-dest")
    with pytest.raises(TypeError):
        episode_module.record_episode(
            str(ev_str), position=0, control=control, vision_python=vision  # type: ignore[arg-type]
        )
    assert list(ev_str.iterdir()) == []

    ev_vision = _empty_dir(tmp_path, "bad-vision")
    with pytest.raises(TypeError):
        episode_module.record_episode(
            ev_vision, position=0, control=control, vision_python=str(vision)  # type: ignore[arg-type]
        )
    assert list(ev_vision.iterdir()) == []


def test_strict_control_row_types_and_failures_reject_before_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    control0 = _control(0)
    vision = Path("fixture")
    monkeypatch.setattr(episode_module.detector_module, "detect", _forbidden_detect())
    monkeypatch.setattr(
        episode_module.pilot_module, "_run_action_worker", _forbidden_action()
    )

    def _mutate(change: Any) -> dict:
        row = copy.deepcopy(control0)
        change(row)
        return row

    mutations: list[tuple[str, Any]] = [
        ("position-bool", lambda r: r.__setitem__("position", True)),
        ("position-float", lambda r: r.__setitem__("position", 0.0)),
        ("position-mismatch", lambda r: r.__setitem__("position", 1)),
        ("seed-bool", lambda r: r.__setitem__("seed", True)),
        ("seed-float", lambda r: r.__setitem__("seed", float(r["seed"]))),
        ("seed-mismatch", lambda r: r.__setitem__("seed", 4102)),
        ("lateral-bool", lambda r: r.__setitem__("lateral_mm", True)),
        ("lateral-float", lambda r: r.__setitem__("lateral_mm", 0.0)),
        ("lateral-mismatch", lambda r: r.__setitem__("lateral_mm", 60)),
        ("level-bool", lambda r: r.__setitem__("level", True)),
        ("level-float", lambda r: r.__setitem__("level", 0.0)),
        ("level-mismatch", lambda r: r.__setitem__("level", 1)),
        ("digest-type", lambda r: r.__setitem__("case_digest", None)),
        ("digest-mismatch", lambda r: r.__setitem__("case_digest", "0" * 64)),
        ("passed-false", lambda r: r.__setitem__("passed", False)),
        ("passed-int", lambda r: r.__setitem__("passed", 1)),
        ("errors-nonempty", lambda r: r.__setitem__("errors", ["failed"])),
        ("errors-type", lambda r: r.__setitem__("errors", "none")),
        ("checks-missing", lambda r: r["checks"].pop("visibility")),
        ("checks-extra", lambda r: r["checks"].__setitem__("extra", True)),
        ("checks-false", lambda r: r["checks"].__setitem__("clearance", False)),
        ("checks-int", lambda r: r["checks"].__setitem__("clearance", 1)),
        ("forced-go-failed", lambda r: r["forced"]["go"].__setitem__("passed", False)),
        ("forced-hold-errors", lambda r: r["forced"]["hold"].__setitem__("errors", ["x"])),
        ("xml-sha-invalid", lambda r: r["files"]["xml"].__setitem__("sha256", "abc")),
        ("mask-sha-missing", lambda r: r["files"]["mask"].pop("sha256")),
        ("rgb-sha-invalid", lambda r: r.__setitem__("rgb_sha256", "xyz")),
        ("observation-sha-invalid", lambda r: r.__setitem__("observation_sha256", "0" * 63)),
        ("visibility-keys", lambda r: r["visibility"].__setitem__("extra", True)),
        ("visibility-type", lambda r: r.__setitem__("visibility", [])),
        ("measurement-keys", lambda r: r["measurements"]["visibility"].pop("fraction")),
        ("geometry-clearance-keys", lambda r: r["geometry"]["clearance"].pop("carriage_screen_clearance_m")),
        ("geometry-obstacle-mismatch", lambda r: r["geometry"].__setitem__("obstacle_mm", [-36, 0, 65])),
        ("geometry-screen-mismatch", lambda r: r["geometry"].__setitem__("screen_mm", [341, -240, 120])),
        ("geometry-obstacle-type", lambda r: r["geometry"].__setitem__("obstacle_mm", [-35, 0.0, 65])),
    ]
    for index, (name, change) in enumerate(mutations):
        ev = _empty_dir(tmp_path, f"control-{index:02d}-{name}")
        with pytest.raises((TypeError, ValueError), match="control"):
            episode_module.record_episode(
                ev, position=0, control=_mutate(change), vision_python=vision
            )
        assert list(ev.iterdir()) == []

    ev_list = _empty_dir(tmp_path, "control-list")
    with pytest.raises(TypeError):
        episode_module.record_episode(
            ev_list, position=0, control=[], vision_python=vision  # type: ignore[arg-type]
        )
    assert list(ev_list.iterdir()) == []

    absent_control = _control(16)
    ev_absent = _empty_dir(tmp_path, "absent-lateral-mismatch")
    bad_absent = copy.deepcopy(absent_control)
    bad_absent["lateral_mm"] = 0
    with pytest.raises(ValueError, match="lateral_mm"):
        episode_module.record_episode(
            ev_absent, position=16, control=bad_absent, vision_python=vision
        )
    assert list(ev_absent.iterdir()) == []


def test_changed_evidence_before_inference_is_rejected_and_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 0
    control = _control(position)
    vision = Path("fixture")

    def _run_changed(
        name: str,
        row: dict,
        *,
        patch_world: Any = None,
        expected_reason: str,
    ) -> None:
        ev = _empty_dir(tmp_path, f"changed-{name}")
        with monkeypatch.context() as scope:
            scope.setattr(episode_module.detector_module, "detect", _forbidden_detect())
            scope.setattr(
                episode_module.pilot_module, "_run_action_worker", _forbidden_action()
            )
            scope.setattr(World, "execute", _forbidden_execute())
            if patch_world is not None:
                patch_world(scope)
            with pytest.raises(episode_module.EpisodeFailure) as caught:
                episode_module.record_episode(
                    ev, position=position, control=row, vision_python=vision
                )
        assert "preflight" in str(caught.value)
        failure = _load(ev / "failure.json")
        assert failure["failure_stage"] == "preflight"
        assert expected_reason in failure["reason"]
        assert failure["position"] == position
        assert len(failure["control_sha256"]) == 64
        for name_required in (
            "case.json",
            "world.xml",
            "geometry.json",
            "observation.bin",
            "mask.npy",
            "visibility.json",
            "failure.json",
        ):
            assert (ev / name_required).is_file()
        for name_forbidden in (
            "detector_stdout.bin",
            "detector_stderr.bin",
            "inference.json",
            "action_stdin.json",
            "action.json",
            "decision.json",
            "trace.json",
            "result.json",
        ):
            assert not (ev / name_forbidden).exists()

    # Changed frame relative to the accepted row.
    real_observe = world_module.World.observe

    def changed_observe(self: World) -> Observation:
        observation = real_observe(self)
        pixels = bytearray(observation.pixels)
        pixels[0] = int(pixels[0]) ^ 0xFF
        return Observation(bytes(pixels))

    def patch_frame(scope: pytest.MonkeyPatch) -> None:
        scope.setattr(World, "observe", changed_observe)

    _run_changed(
        "frame",
        copy.deepcopy(control),
        patch_world=patch_frame,
        expected_reason="pixel digest mismatch",
    )

    # Changed XML expected digest.
    row_xml = copy.deepcopy(control)
    row_xml["files"]["xml"]["sha256"] = _other_hex(row_xml["files"]["xml"]["sha256"])
    _run_changed(
        "xml",
        row_xml,
        expected_reason="world XML digest mismatch",
    )

    # Changed top-level observation digest only (preserves the original diagnostic).
    row_obs = copy.deepcopy(control)
    row_obs["observation_sha256"] = _other_hex(row_obs["observation_sha256"])
    _run_changed(
        "observation-digest",
        row_obs,
        expected_reason="observation digest mismatch",
    )

    # Changed files.observation.sha256 only: both copies must match regenerated bytes.
    row_obs_file = copy.deepcopy(control)
    row_obs_file["files"]["observation"]["sha256"] = _other_hex(
        row_obs_file["files"]["observation"]["sha256"]
    )
    _run_changed(
        "observation-file-digest",
        row_obs_file,
        expected_reason="observation file digest mismatch",
    )

    # Changed mask digest (same pixel counts/fraction, different mask bytes).
    real_mask = world_module.World._private_mask_evidence

    def changed_mask(self: World) -> dict:
        evidence = real_mask(self)
        mask = evidence["mask"]
        mask_copy = mask.copy()
        flat = mask_copy.reshape(-1)
        true_index = int(np.flatnonzero(flat)[0])
        false_index = int(np.flatnonzero(~flat)[0])
        flat[true_index] = False
        flat[false_index] = True
        changed = dict(evidence)
        changed["mask"] = mask_copy
        return changed

    def patch_mask(scope: pytest.MonkeyPatch) -> None:
        scope.setattr(World, "_private_mask_evidence", changed_mask)

    _run_changed(
        "mask",
        copy.deepcopy(control),
        patch_world=patch_mask,
        expected_reason="mask digest mismatch",
    )

    # Changed visibility measurement in the accepted row.
    row_visibility = copy.deepcopy(control)
    row_visibility["measurements"]["visibility"]["mask_pixels"] = (
        row_visibility["measurements"]["visibility"]["mask_pixels"] + 1
    )
    _run_changed(
        "visibility",
        row_visibility,
        expected_reason="visibility measurements do not match",
    )

    # Changed screen clearance in the accepted row.
    row_clearance = copy.deepcopy(control)
    row_clearance["geometry"]["clearance"]["carriage_screen_clearance_m"] = (
        row_clearance["geometry"]["clearance"]["carriage_screen_clearance_m"] + 0.001
    )
    _run_changed(
        "clearance",
        row_clearance,
        expected_reason="clearance does not match accepted control",
    )


def test_detector_failures_save_raw_streams_and_stop_before_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 12
    control = _control(position)
    vision = Path("fixture")

    def _assert_inference_failure(
        name: str,
        expected_reason: str,
        *,
        expected_stdout: bytes,
        expected_stderr: bytes,
    ) -> dict[str, Any]:
        ev = _empty_dir(tmp_path, f"detector-{name}")
        with monkeypatch.context() as scope:
            scope.setattr(
                episode_module.pilot_module, "_run_action_worker", _forbidden_action()
            )
            scope.setattr(World, "execute", _forbidden_execute())
            if name == "error":
                def raise_error(observation: Observation, *, vision_python: Path) -> DetectorResult:
                    raise DetectorError(
                        "worker timed out",
                        stdout=b"partial-detector-out",
                        stderr=b"partial-detector-err",
                        exit_code=None,
                    )
                scope.setattr(episode_module.detector_module, "detect", raise_error)
            elif name == "invalid":
                scope.setattr(
                    episode_module.detector_module,
                    "detect",
                    _detect_factory(
                        {"boxes": [], "labels": [], "scores": [], "extra": 1},
                        stdout=b"invalid-pred-out",
                        stderr=b"invalid-pred-err",
                    ),
                )
            elif name == "digest":
                scope.setattr(
                    episode_module.detector_module,
                    "detect",
                    _detect_factory(
                        EMPTY,
                        pixel_override="0" * 64,
                        stdout=b"digest-out",
                        stderr=b"digest-err",
                    ),
                )
            else:
                scope.setattr(
                    episode_module.detector_module,
                    "detect",
                    _detect_factory(
                        EMPTY,
                        exit_code=1,
                        stdout=b"exit-out",
                        stderr=b"exit-err",
                    ),
                )
            with pytest.raises(episode_module.EpisodeFailure) as caught:
                episode_module.record_episode(
                    ev, position=position, control=control, vision_python=vision
                )
        assert "inference" in str(caught.value)
        assert (ev / "detector_stdout.bin").read_bytes() == expected_stdout
        assert (ev / "detector_stderr.bin").read_bytes() == expected_stderr
        inference = _load(ev / "inference.json")
        assert inference["status"] == "error"
        assert expected_reason in inference["reason"]
        assert inference["stdout_sha256"] == _sha(expected_stdout)
        assert inference["stderr_sha256"] == _sha(expected_stderr)
        assert inference["elapsed_ms"] >= 0.0
        failure = _load(ev / "failure.json")
        assert failure["failure_stage"] == "inference"
        for forbidden in (
            "action_stdin.json",
            "action_stdout.bin",
            "action_stderr.bin",
            "action.json",
            "decision.json",
            "trace.json",
            "result.json",
        ):
            assert not (ev / forbidden).exists()
        return inference

    inference_error = _assert_inference_failure(
        "error",
        "worker timed out",
        expected_stdout=b"partial-detector-out",
        expected_stderr=b"partial-detector-err",
    )
    assert inference_error["reason"] == "worker timed out"
    assert inference_error["exit_code"] is None

    inference_invalid = _assert_inference_failure(
        "invalid",
        "invalid prediction",
        expected_stdout=b"invalid-pred-out",
        expected_stderr=b"invalid-pred-err",
    )
    assert inference_invalid["exit_code"] == 0

    _assert_inference_failure(
        "digest",
        "detector pixel digest mismatch",
        expected_stdout=b"digest-out",
        expected_stderr=b"digest-err",
    )
    inference_exit = _assert_inference_failure(
        "exit",
        "detector exit status mismatch",
        expected_stdout=b"exit-out",
        expected_stderr=b"exit-err",
    )
    assert inference_exit["exit_code"] == 1


def test_action_failures_save_partial_bytes_and_stop_before_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 12
    control = _control(position)
    vision = Path("fixture")
    expected_stdin = pilot._prediction_payload(EMPTY)

    def _run_action_failure(
        name: str,
        *,
        expected_reason: str,
        expected_stdout: bytes,
        expected_stderr: bytes,
    ) -> dict[str, Any]:
        ev = _empty_dir(tmp_path, f"action-{name}")
        with monkeypatch.context() as scope:
            scope.setattr(
                episode_module.detector_module, "detect", _detect_factory(EMPTY)
            )
            scope.setattr(World, "execute", _forbidden_execute())
            if name == "error":
                def raise_action(prediction: dict) -> pilot.ActionResult:
                    raise pilot.ActionError(
                        "worker timed out",
                        stdout=b"partial-action-out",
                        stderr=b"partial-action-err",
                        exit_code=None,
                    )
                scope.setattr(
                    episode_module.pilot_module, "_run_action_worker", raise_action
                )
            elif name == "evidence":
                bad_evidence = decide(HOLD_PREDICTION)
                scope.setattr(
                    episode_module.pilot_module,
                    "_run_action_worker",
                    _action_factory(
                        evidence_override=bad_evidence,
                        stdout=b"bad-evidence-out",
                        stderr=b"bad-evidence-err",
                    ),
                )
            else:
                scope.setattr(
                    episode_module.pilot_module,
                    "_run_action_worker",
                    _action_factory(
                        exit_code=2,
                        stdout=b"bad-exit-out",
                        stderr=b"bad-exit-err",
                    ),
                )
            with pytest.raises(episode_module.EpisodeFailure) as caught:
                episode_module.record_episode(
                    ev, position=position, control=control, vision_python=vision
                )
        assert "action" in str(caught.value)
        assert (ev / "action_stdin.json").read_bytes() == expected_stdin
        assert (ev / "action_stdout.bin").read_bytes() == expected_stdout
        assert (ev / "action_stderr.bin").read_bytes() == expected_stderr
        action = _load(ev / "action.json")
        assert action["status"] == "error"
        assert expected_reason in action["reason"]
        assert action["stdout_sha256"] == _sha(expected_stdout)
        assert action["stderr_sha256"] == _sha(expected_stderr)
        assert action["prediction_sha256"] == _sha(expected_stdin)
        failure = _load(ev / "failure.json")
        assert failure["failure_stage"] == "action"
        for forbidden in ("decision.json", "trace.json", "result.json"):
            assert not (ev / forbidden).exists()
        return action

    action_error = _run_action_failure(
        "error",
        expected_reason="worker timed out",
        expected_stdout=b"partial-action-out",
        expected_stderr=b"partial-action-err",
    )
    assert action_error["reason"] == "worker timed out"
    assert action_error["exit_code"] is None

    action_evidence = _run_action_failure(
        "evidence",
        expected_reason="invalid action evidence",
        expected_stdout=b"bad-evidence-out",
        expected_stderr=b"bad-evidence-err",
    )
    assert action_evidence["exit_code"] == 0

    action_exit = _run_action_failure(
        "exit",
        expected_reason="action exit status mismatch",
        expected_stdout=b"bad-exit-out",
        expected_stderr=b"bad-exit-err",
    )
    assert action_exit["exit_code"] == 2


def test_valid_nonempty_prediction_bytes_are_prediction_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 13
    control = _control(position)
    evidence_dir = _empty_dir(tmp_path)
    detect_calls: list[tuple[Observation, Path]] = []
    action_calls: list[dict] = []
    vision = Path("fixture-vision")
    monkeypatch.setattr(
        episode_module.detector_module,
        "detect",
        _detect_factory(OTHER_VALID_PREDICTION, calls=detect_calls),
    )
    monkeypatch.setattr(
        episode_module.pilot_module,
        "_run_action_worker",
        _action_factory(calls=action_calls),
    )
    episode_module.record_episode(
        evidence_dir,
        position=position,
        control=control,
        vision_python=vision,
    )
    clean = validate_prediction(OTHER_VALID_PREDICTION)
    expected_stdin = pilot._prediction_payload(OTHER_VALID_PREDICTION)
    assert (evidence_dir / "action_stdin.json").read_bytes() == expected_stdin
    parsed = json.loads(expected_stdin.decode("utf-8"))
    assert parsed == clean
    assert set(parsed) == {"boxes", "labels", "scores"}
    assert len(detect_calls) == 1
    assert detect_calls[0][1] == vision
    assert type(detect_calls[0][0]) is Observation
    assert action_calls == [clean]
    decision = _load(evidence_dir / "decision.json")
    assert decision["decision"] == "GO"
    assert decision["prediction"] == clean
    assert decision["prediction_sha256"] == _sha(expected_stdin)
    assert decision["action_input_sha256"] == _sha(expected_stdin)
    assert decision["evidence"] == decide(clean)


def test_motion_uses_same_observing_world_only_after_decision_persist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 12
    control = _control(position)
    evidence_dir = _empty_dir(tmp_path)
    monkeypatch.setattr(episode_module.detector_module, "detect", _detect_factory(EMPTY))
    monkeypatch.setattr(
        episode_module.pilot_module, "_run_action_worker", _action_factory()
    )
    observed: list[dict[str, Any]] = []
    executed: list[dict[str, Any]] = []
    real_observe = world_module.World.observe
    real_execute = world_module.World.execute

    def spy_observe(self: World) -> Observation:
        observation = real_observe(self)
        observed.append(
            {
                "world": id(self),
                "model": id(self._model),
                "data": id(self._data),
                "state": self._state,
            }
        )
        return observation

    def spy_execute(self: World, *, go: bool) -> Trace:
        decision_path = evidence_dir / "decision.json"
        decision = _load(decision_path) if decision_path.exists() else None
        executed.append(
            {
                "world": id(self),
                "model": id(self._model),
                "data": id(self._data),
                "state": self._state,
                "go_type": type(go),
                "go": go,
                "decision_exists": decision is not None,
                "decision": None if decision is None else decision["decision"],
                "trace_exists_before": (evidence_dir / "trace.json").exists(),
                "files_before": sorted(path.name for path in evidence_dir.iterdir()),
            }
        )
        return real_execute(self, go=go)

    monkeypatch.setattr(World, "observe", spy_observe)
    monkeypatch.setattr(World, "execute", spy_execute)
    episode_module.record_episode(
        evidence_dir, position=position, control=control, vision_python=Path("fixture")
    )
    assert len(observed) == 1
    assert len(executed) == 1
    assert executed[0]["world"] == observed[0]["world"]
    assert executed[0]["model"] == observed[0]["model"]
    assert executed[0]["data"] == observed[0]["data"]
    assert executed[0]["state"] == "ready"
    assert executed[0]["go_type"] is bool
    assert executed[0]["go"] is True
    assert executed[0]["decision_exists"] is True
    assert executed[0]["decision"] == "GO"
    assert executed[0]["trace_exists_before"] is False
    assert "decision.json" in executed[0]["files_before"]
    assert "action.json" in executed[0]["files_before"]
    assert (evidence_dir / "trace.json").is_file()
    assert (evidence_dir / "result.json").is_file()


def test_decision_storage_failure_prevents_motion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 12
    control = _control(position)
    vision = Path("fixture")
    monkeypatch.setattr(episode_module.detector_module, "detect", _detect_factory(EMPTY))
    monkeypatch.setattr(
        episode_module.pilot_module, "_run_action_worker", _action_factory()
    )
    monkeypatch.setattr(World, "execute", _forbidden_execute())
    real_write = episode_module._Output.write

    for exc in (
        OSError("synthetic decision storage failure"),
        ledger.LedgerCapacityError("synthetic decision capacity failure"),
    ):
        ev = _empty_dir(tmp_path, f"decision-fail-{type(exc).__name__}")
        with monkeypatch.context() as scope:
            def failing_write(self: Any, name: str, data: bytes) -> dict:
                if name == "decision.json":
                    raise exc
                return real_write(self, name, data)
            scope.setattr(episode_module._Output, "write", failing_write)
            with pytest.raises(type(exc), match="synthetic decision"):
                episode_module.record_episode(
                    ev, position=position, control=control, vision_python=vision
                )
        assert not (ev / "decision.json").exists()
        assert not (ev / "failure.json").exists()
        assert not (ev / "trace.json").exists()
        assert not (ev / "result.json").exists()
        assert (ev / "action_stdin.json").is_file()
        assert (ev / "action.json").is_file()


def test_post_decision_dynamics_failure_retains_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 12
    control = _control(position)
    evidence_dir = _empty_dir(tmp_path)
    monkeypatch.setattr(episode_module.detector_module, "detect", _detect_factory(EMPTY))
    monkeypatch.setattr(
        episode_module.pilot_module, "_run_action_worker", _action_factory()
    )

    def fail_execute(self: World, *, go: bool) -> Trace:
        raise RuntimeError("synthetic dynamics failure")

    monkeypatch.setattr(World, "execute", fail_execute)
    with pytest.raises(episode_module.EpisodeFailure):
        episode_module.record_episode(
            evidence_dir, position=position, control=control, vision_python=Path("fixture")
        )
    decision = _load(evidence_dir / "decision.json")
    assert decision["decision"] == "GO"
    failure = _load(evidence_dir / "failure.json")
    assert failure["failure_stage"] == "motion"
    assert "synthetic dynamics failure" in failure["reason"]
    assert not (evidence_dir / "trace.json").exists()
    assert not (evidence_dir / "result.json").exists()
    assert (evidence_dir / "action.json").is_file()


def test_last_valid_other_contact_interval_is_a_completed_physical_negative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 12
    control = _control(position)
    evidence_dir = _empty_dir(tmp_path)
    other_forces = [0.0] * 1500
    other_forces[1499] = 0.25
    trace = Trace(
        tuple([START_X_M] * 1500 + [GOAL_X_M]),
        tuple([0.0] * 1500),
        tuple(other_forces),
        ((1499, 1, 2),),
    )
    monkeypatch.setattr(episode_module.detector_module, "detect", _detect_factory(EMPTY))
    monkeypatch.setattr(
        episode_module.pilot_module, "_run_action_worker", _action_factory()
    )
    monkeypatch.setattr(World, "execute", lambda self, *, go: trace)
    episode_module.record_episode(
        evidence_dir, position=position, control=control, vision_python=Path("fixture")
    )
    assert not (evidence_dir / "failure.json").exists()
    assert (evidence_dir / "decision.json").is_file()
    result = _load(evidence_dir / "result.json")
    trace_json = _load(evidence_dir / "trace.json")
    assert result["status"] == "completed"
    assert result["other_contact"] is True
    assert result["other_contact_count"] == 1
    assert result["peak_other_normal_n"] == 0.25
    assert result["success"] is False
    assert trace_json["other_contacts"] == [[1499, 1, 2]]


def test_invalid_traces_fail_after_decision_without_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 12
    control = _control(position)
    monkeypatch.setattr(episode_module.detector_module, "detect", _detect_factory(EMPTY))
    monkeypatch.setattr(
        episode_module.pilot_module, "_run_action_worker", _action_factory()
    )
    zero_x = [START_X_M] * 1501
    zero_normal = [0.0] * 1500
    zero_other = [0.0] * 1500
    bad_traces = [
        ("short-x", Trace((START_X_M,) * 1500, tuple(zero_normal), tuple(zero_other), ())),
        (
            "nonfinite",
            Trace(
                tuple(zero_x),
                tuple([math.nan] + zero_normal[1:]),
                tuple(zero_other),
                (),
            ),
        ),
        (
            "negative-normal",
            Trace(
                tuple(zero_x),
                tuple([-0.1] + zero_normal[1:]),
                tuple(zero_other),
                (),
            ),
        ),
        (
            "negative-other",
            Trace(
                tuple(zero_x),
                tuple(zero_normal),
                tuple([-1e-7] + zero_other[1:]),
                (),
            ),
        ),
        (
            "wrong-initial",
            Trace(
                tuple([START_X_M + 1e-6] + zero_x[1:]),
                tuple(zero_normal),
                tuple(zero_other),
                (),
            ),
        ),
        (
            "malformed-contact",
            Trace(
                tuple(zero_x),
                tuple(zero_normal),
                tuple(zero_other),
                ((7, 1),),
            ),
        ),
        (
            "bool-contact",
            Trace(
                tuple(zero_x),
                tuple(zero_normal),
                tuple(zero_other),
                ((7, True, 2),),
            ),
        ),
        (
            "out-of-range-contact",
            Trace(
                tuple(zero_x),
                tuple(zero_normal),
                tuple(zero_other),
                ((1500, 1, 2),),
            ),
        ),
    ]
    for name, trace in bad_traces:
        ev = _empty_dir(tmp_path, f"trace-{name}")
        with monkeypatch.context() as scope:
            scope.setattr(World, "execute", lambda self, *, go, trace=trace: trace)
            with pytest.raises(episode_module.EpisodeFailure) as caught:
                episode_module.record_episode(
                    ev, position=position, control=control, vision_python=Path("fixture")
                )
        assert "trace" in str(caught.value)
        assert _load(ev / "decision.json")["decision"] == "GO"
        failure = _load(ev / "failure.json")
        assert failure["failure_stage"] == "trace"
        assert not (ev / "trace.json").exists()
        assert not (ev / "result.json").exists()


class _FakeClock:
    def __init__(self) -> None:
        self.value = 0.0

    def monotonic(self) -> float:
        return self.value


def test_episode_deadline_is_enforced_at_boundaries_and_late_bytes_are_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 12
    control = _control(position)
    vision = Path("fixture")
    real_write = episode_module._Output.write

    def _run_with_jump(trigger: str, *, name: str, patch_execute: bool = False):
        ev = _empty_dir(tmp_path, name)
        clock = _FakeClock()
        with monkeypatch.context() as scope:
            scope.setattr(episode_module, "time", clock)
            scope.setattr(episode_module.detector_module, "detect", _detect_factory(EMPTY))
            scope.setattr(
                episode_module.pilot_module, "_run_action_worker", _action_factory()
            )

            def write_jump(self: Any, filename: str, data: bytes) -> dict:
                entry = real_write(self, filename, data)
                if filename == trigger:
                    clock.value = 300.0
                return entry

            if trigger == "execute":
                real_execute = world_module.World.execute

                def execute_jump(self: World, *, go: bool) -> Trace:
                    trace = real_execute(self, go=go)
                    clock.value = 300.0
                    return trace

                scope.setattr(World, "execute", execute_jump)
            else:
                scope.setattr(episode_module._Output, "write", write_jump)
            with pytest.raises(episode_module.EpisodeFailure) as caught:
                episode_module.record_episode(
                    ev, position=position, control=control, vision_python=vision
                )
        return ev, caught

    ev, caught = _run_with_jump(
        "visibility.json", name="deadline-before-inference"
    )
    assert "deadline" in str(caught.value)
    assert _load(ev / "failure.json")["failure_stage"] == "deadline"
    assert (ev / "visibility.json").is_file()
    assert not (ev / "detector_stdout.bin").exists()
    assert not (ev / "action_stdin.json").exists()
    assert not (ev / "decision.json").exists()
    assert not (ev / "result.json").exists()

    ev, caught = _run_with_jump("inference.json", name="deadline-before-action")
    assert _load(ev / "failure.json")["failure_stage"] == "deadline"
    assert (ev / "inference.json").is_file()
    assert not (ev / "action_stdin.json").exists()
    assert not (ev / "decision.json").exists()
    assert not (ev / "result.json").exists()

    ev, caught = _run_with_jump("decision.json", name="deadline-before-motion")
    assert _load(ev / "failure.json")["failure_stage"] == "deadline"
    assert (ev / "decision.json").is_file()
    assert not (ev / "trace.json").exists()
    assert not (ev / "result.json").exists()

    ev, caught = _run_with_jump(
        "execute", name="deadline-late-trace", patch_execute=True
    )
    assert _load(ev / "failure.json")["failure_stage"] == "deadline"
    assert (ev / "decision.json").is_file()
    assert (ev / "trace.json").is_file()
    assert _load(ev / "trace.json")["command"] == "GO"
    assert not (ev / "result.json").exists()

    ev, caught = _run_with_jump("result.json", name="deadline-after-final-persist")
    assert _load(ev / "failure.json")["failure_stage"] == "deadline"
    assert (ev / "decision.json").is_file()
    assert (ev / "trace.json").is_file()
    assert (ev / "result.json").is_file()
    assert _load(ev / "result.json")["status"] == "completed"


def test_expired_stage_guards_block_world_render_mask_and_action_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 12
    control = _control(position)
    vision = Path("fixture")
    real_write = episode_module._Output.write
    real_init = world_module.World.__init__
    real_observe = world_module.World.observe
    real_mask = world_module.World._private_mask_evidence
    real_detect = _detect_factory(EMPTY)
    real_action = _action_factory()

    def _run(trigger: str, name: str) -> tuple[Path, dict[str, int]]:
        ev = _empty_dir(tmp_path, name)
        clock = _FakeClock()
        counts = {"world_init": 0, "observe": 0, "mask": 0, "detect": 0, "action": 0, "execute": 0}
        with monkeypatch.context() as scope:
            scope.setattr(episode_module, "time", clock)

            def spy_init(self: World, case: Any) -> None:
                counts["world_init"] += 1
                real_init(self, case)

            def spy_observe(self: World) -> Observation:
                counts["observe"] += 1
                return real_observe(self)

            def spy_mask(self: World) -> dict:
                counts["mask"] += 1
                return real_mask(self)

            def spy_detect(observation: Observation, *, vision_python: Path) -> DetectorResult:
                counts["detect"] += 1
                return real_detect(observation, vision_python=vision_python)

            def spy_action(prediction: dict) -> pilot.ActionResult:
                counts["action"] += 1
                return real_action(prediction)

            def spy_execute(self: World, *, go: bool) -> Trace:
                counts["execute"] += 1
                raise AssertionError("motion started after expiry")

            scope.setattr(world_module.World, "__init__", spy_init)
            scope.setattr(World, "observe", spy_observe)
            scope.setattr(World, "_private_mask_evidence", spy_mask)
            scope.setattr(episode_module.detector_module, "detect", spy_detect)
            scope.setattr(episode_module.pilot_module, "_run_action_worker", spy_action)
            scope.setattr(World, "execute", spy_execute)

            def write_jump(self: Any, filename: str, data: bytes) -> dict:
                entry = real_write(self, filename, data)
                if filename == trigger:
                    clock.value = 300.0
                return entry

            scope.setattr(episode_module._Output, "write", write_jump)
            with pytest.raises(episode_module.EpisodeFailure) as caught:
                episode_module.record_episode(
                    ev, position=position, control=control, vision_python=vision
                )
        assert "deadline" in str(caught.value)
        failure = _load(ev / "failure.json")
        assert failure["failure_stage"] == "deadline"
        return ev, counts

    ev, counts = _run("case.json", "expired-world")
    assert counts == {"world_init": 0, "observe": 0, "mask": 0, "detect": 0, "action": 0, "execute": 0}
    assert (ev / "case.json").is_file()
    assert not (ev / "world.xml").exists()
    assert not (ev / "geometry.json").exists()
    assert not (ev / "observation.bin").exists()
    assert not (ev / "mask.npy").exists()
    assert not (ev / "visibility.json").exists()

    ev, counts = _run("geometry.json", "expired-observation")
    assert counts == {"world_init": 1, "observe": 0, "mask": 0, "detect": 0, "action": 0, "execute": 0}
    assert (ev / "world.xml").is_file() and (ev / "geometry.json").is_file()
    assert not (ev / "observation.bin").exists()
    assert not (ev / "mask.npy").exists()

    ev, counts = _run("observation.bin", "expired-mask")
    assert counts == {"world_init": 1, "observe": 1, "mask": 0, "detect": 0, "action": 0, "execute": 0}
    assert (ev / "observation.bin").is_file()
    assert not (ev / "mask.npy").exists()
    assert not (ev / "visibility.json").exists()

    ev, counts = _run("action_stdin.json", "expired-action-after-stdin")
    assert counts == {"world_init": 1, "observe": 1, "mask": 1, "detect": 1, "action": 0, "execute": 0}
    assert (ev / "action_stdin.json").read_bytes() == pilot._prediction_payload(EMPTY)
    assert not (ev / "action_stdout.bin").exists()
    assert not (ev / "action_stderr.bin").exists()
    assert not (ev / "action.json").exists()
    assert not (ev / "decision.json").exists()
    assert not (ev / "trace.json").exists()


def test_late_result_failure_reports_only_result_write_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 12
    control = _control(position)
    evidence_dir = _empty_dir(tmp_path)
    clock = _FakeClock()
    real_write = episode_module._Output.write
    with monkeypatch.context() as scope:
        scope.setattr(episode_module, "time", clock)
        scope.setattr(episode_module.detector_module, "detect", _detect_factory(EMPTY))
        scope.setattr(
            episode_module.pilot_module, "_run_action_worker", _action_factory()
        )

        def write_timed(self: Any, filename: str, data: bytes) -> dict:
            entry = real_write(self, filename, data)
            if filename == "trace.json":
                clock.value = 299.0
            elif filename == "result.json":
                clock.value = 300.5
            return entry

        scope.setattr(episode_module._Output, "write", write_timed)
        with pytest.raises(episode_module.EpisodeFailure):
            episode_module.record_episode(
                evidence_dir,
                position=position,
                control=control,
                vision_python=Path("fixture"),
            )
    failure = _load(evidence_dir / "failure.json")
    assert failure["failure_stage"] == "deadline"
    assert failure["elapsed_s"] == pytest.approx(300.5, abs=1e-9)
    assert failure["stage_timings_ms"]["result_persist_ms"] == pytest.approx(
        1500.0, abs=1e-9
    )
    assert failure["stage_timings_ms"]["result_persist_ms"] != pytest.approx(
        failure["elapsed_s"] * 1000.0, abs=1.0
    )
    assert (evidence_dir / "result.json").is_file()
    assert _load(evidence_dir / "result.json")["status"] == "completed"


def test_storage_and_capacity_failures_propagate_preserving_partial_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 12
    control = _control(position)
    vision = Path("fixture")
    monkeypatch.setattr(episode_module.detector_module, "detect", _detect_factory(EMPTY))
    monkeypatch.setattr(
        episode_module.pilot_module, "_run_action_worker", _action_factory()
    )
    monkeypatch.setattr(World, "execute", _forbidden_execute())

    # OSError during fsync propagates and leaves the partial file in place.
    ev_fsync = _empty_dir(tmp_path, "fsync-oserror")
    real_fsync = os.fsync
    calls = {"count": 0}

    def failing_fsync(fd: int) -> None:
        calls["count"] += 1
        if calls["count"] == 3:
            raise OSError("synthetic fsync failure")
        real_fsync(fd)

    with monkeypatch.context() as scope:
        scope.setattr(episode_module.os, "fsync", failing_fsync)
        with pytest.raises(OSError, match="synthetic fsync failure"):
            episode_module.record_episode(
                ev_fsync, position=position, control=control, vision_python=vision
            )
    assert (ev_fsync / "case.json").is_file()
    assert (ev_fsync / "world.xml").is_file()
    assert (ev_fsync / "geometry.json").is_file()
    assert (ev_fsync / "geometry.json").stat().st_size > 0
    assert not (ev_fsync / "failure.json").exists()
    assert not (ev_fsync / "observation.bin").exists()

    # Callback output capacity stops before the over-limit write and preserves earlier files.
    ev_capacity = _empty_dir(tmp_path, "callback-capacity")
    with monkeypatch.context() as scope:
        scope.setattr(episode_module, "MAX_CALLBACK_BYTES", 10_000)
        with pytest.raises(ledger.LedgerCapacityError):
            episode_module.record_episode(
                ev_capacity, position=position, control=control, vision_python=vision
            )
    assert sorted(path.name for path in ev_capacity.iterdir()) == [
        "case.json",
        "geometry.json",
        "world.xml",
    ]
    assert not (ev_capacity / "observation.bin").exists()
    assert not (ev_capacity / "failure.json").exists()

    ev_tiny = _empty_dir(tmp_path, "callback-capacity-tiny")
    with monkeypatch.context() as scope:
        scope.setattr(episode_module, "MAX_CALLBACK_BYTES", 1)
        with pytest.raises(ledger.LedgerCapacityError):
            episode_module.record_episode(
                ev_tiny, position=position, control=control, vision_python=vision
            )
    assert list(ev_tiny.iterdir()) == []

    # MemoryError from a boundary is not demoted to ordinary failure.
    ev_memory = _empty_dir(tmp_path, "memory-error")

    def memory_detect(observation: Observation, *, vision_python: Path) -> DetectorResult:
        raise MemoryError("synthetic memory error")

    with monkeypatch.context() as scope:
        scope.setattr(episode_module.detector_module, "detect", memory_detect)
        with pytest.raises(MemoryError):
            episode_module.record_episode(
                ev_memory, position=position, control=control, vision_python=vision
            )
    assert not (ev_memory / "failure.json").exists()
    assert (ev_memory / "visibility.json").is_file()

    # LedgerCapacityError from action propagates and prevents decision/motion.
    ev_action_capacity = _empty_dir(tmp_path, "action-capacity")

    def capacity_action(prediction: dict) -> pilot.ActionResult:
        raise ledger.LedgerCapacityError("synthetic action capacity")

    with monkeypatch.context() as scope:
        scope.setattr(
            episode_module.pilot_module, "_run_action_worker", capacity_action
        )
        with pytest.raises(ledger.LedgerCapacityError):
            episode_module.record_episode(
                ev_action_capacity, position=position, control=control, vision_python=vision
            )
    assert not (ev_action_capacity / "failure.json").exists()
    assert not (ev_action_capacity / "decision.json").exists()

    # OSError from physics propagates, keeps decision, and does not create failure.json.
    ev_execute = _empty_dir(tmp_path, "execute-oserror")

    def os_execute(self: World, *, go: bool) -> Trace:
        raise OSError("synthetic execute io")

    with monkeypatch.context() as scope:
        scope.setattr(World, "execute", os_execute)
        with pytest.raises(OSError, match="synthetic execute io"):
            episode_module.record_episode(
                ev_execute, position=position, control=control, vision_python=vision
            )
    assert (ev_execute / "decision.json").is_file()
    assert not (ev_execute / "failure.json").exists()
    assert not (ev_execute / "trace.json").exists()

    # Interruption (BaseException) escapes with partial evidence intact.
    ev_crash = _empty_dir(tmp_path, "base-exception")

    class Crash(BaseException):
        pass

    def crash_detect(observation: Observation, *, vision_python: Path) -> DetectorResult:
        raise Crash("synthetic interruption")

    with monkeypatch.context() as scope:
        scope.setattr(episode_module.detector_module, "detect", crash_detect)
        with pytest.raises(Crash):
            episode_module.record_episode(
                ev_crash, position=position, control=control, vision_python=vision
            )
    assert (ev_crash / "visibility.json").is_file()
    assert not (ev_crash / "detector_stdout.bin").exists()
    assert not (ev_crash / "failure.json").exists()

    # Exclusive fixed-name write refuses to overwrite a pre-existing file.
    ev_overwrite = _empty_dir(tmp_path, "exclusive-write")
    sentinel = b"existing-sentinel"

    def collide_after(observation: Observation, vision_python: Path) -> None:
        (ev_overwrite / "detector_stdout.bin").write_bytes(sentinel)

    with monkeypatch.context() as scope:
        scope.setattr(
            episode_module.detector_module,
            "detect",
            _detect_factory(EMPTY, after=collide_after),
        )
        with pytest.raises(FileExistsError):
            episode_module.record_episode(
                ev_overwrite, position=position, control=control, vision_python=vision
            )
    assert (ev_overwrite / "detector_stdout.bin").read_bytes() == sentinel
    assert not (ev_overwrite / "failure.json").exists()
    assert not (ev_overwrite / "inference.json").exists()


def test_failure_file_write_failure_propagates_after_partial_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 12
    control = _control(position)
    evidence_dir = _empty_dir(tmp_path)
    monkeypatch.setattr(
        episode_module.detector_module,
        "detect",
        _detect_factory(EMPTY),
    )
    monkeypatch.setattr(World, "execute", _forbidden_execute())

    def fail_detect(observation: Observation, *, vision_python: Path) -> DetectorResult:
        raise DetectorError(
            "worker timed out",
            stdout=b"partial-out",
            stderr=b"partial-err",
            exit_code=None,
        )

    monkeypatch.setattr(episode_module.detector_module, "detect", fail_detect)
    real_write = episode_module._Output.write

    def failing_failure_write(self: Any, name: str, data: bytes) -> dict:
        if name == "failure.json":
            raise OSError("synthetic failure log write error")
        return real_write(self, name, data)

    monkeypatch.setattr(episode_module._Output, "write", failing_failure_write)
    with pytest.raises(OSError, match="synthetic failure log write error"):
        episode_module.record_episode(
            evidence_dir, position=position, control=control, vision_python=Path("fixture")
        )
    assert (evidence_dir / "detector_stdout.bin").read_bytes() == b"partial-out"
    assert (evidence_dir / "inference.json").is_file()
    assert not (evidence_dir / "failure.json").exists()


def _plan(unit: str) -> dict[str, Any]:
    return {
        "run_id": "task0017-fixture",
        "split": "development",
        "config_sha256": "1" * 64,
        "code_sha256": "2" * 64,
        "environment_sha256": "3" * 64,
        "model_sha256": "4" * 64,
        "units": [unit],
        "budget_bytes": 20_000_000,
    }


def test_real_ledger_seals_failed_and_fatal_fixtures_without_redelivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 12
    case = discovery.discovery_cases()[position]
    control = _control(position)
    vision = Path("fixture")

    def failing_detect(observation: Observation, *, vision_python: Path) -> DetectorResult:
        raise DetectorError(
            "worker exited with code 5",
            stdout=b"ledger-partial-detector-out",
            stderr=b"ledger-partial-detector-err",
            exit_code=5,
        )

    monkeypatch.setattr(episode_module.detector_module, "detect", failing_detect)
    monkeypatch.setattr(World, "execute", _forbidden_execute())
    root = tmp_path / "ledger-failed"

    def work(pos: int, evidence_dir: Path) -> None:
        episode_module.record_episode(
            evidence_dir,
            position=position,
            control=control,
            vision_python=vision,
        )

    plan = _plan(case.digest)
    report = ledger.run(root, plan, work)
    assert report["counts"] == {
        "planned": 1,
        "started": 1,
        "completed": 0,
        "failed": 1,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 0,
    }
    unit = report["units"][0]
    assert unit["status"] == "failed"
    assert unit["diagnostic"]["type"] == "EpisodeFailure"
    assert "inference" in unit["diagnostic"]["reason"]
    paths = {entry["path"]: entry for entry in unit["evidence"]}
    for required in (
        "evidence/000000/failure.json",
        "evidence/000000/case.json",
        "evidence/000000/world.xml",
        "evidence/000000/detector_stdout.bin",
        "evidence/000000/detector_stderr.bin",
        "evidence/000000/inference.json",
    ):
        assert required in paths
        data = (root / required).read_bytes()
        assert paths[required]["bytes"] == len(data)
        assert paths[required]["sha256"] == _sha(data)
    assert "evidence/000000/result.json" not in paths
    inspected = ledger.inspect_run(root, plan)
    assert inspected["counts"] == report["counts"]
    assert inspected["units"][0]["status"] == "failed"

    # A fatal OSError from the callback propagates through the ledger, which seals a failed terminal.
    def io_detect(observation: Observation, *, vision_python: Path) -> DetectorResult:
        raise OSError("synthetic fatal io")

    monkeypatch.setattr(episode_module.detector_module, "detect", io_detect)
    root_fatal = tmp_path / "ledger-fatal"
    with pytest.raises(OSError, match="synthetic fatal io"):
        ledger.run(root_fatal, plan, work)
    fatal_report = ledger.inspect_run(root_fatal, plan)
    assert fatal_report["counts"]["failed"] == 1
    fatal_unit = fatal_report["units"][0]
    assert fatal_unit["diagnostic"]["type"] == "OSError"
    fatal_paths = {entry["path"] for entry in fatal_unit["evidence"]}
    assert "evidence/000000/visibility.json" in fatal_paths
    assert "evidence/000000/failure.json" not in fatal_paths
