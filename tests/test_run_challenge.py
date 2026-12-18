"""Synthetic tests for PRISM-TASK-0062 D2 challenge acquisition driver."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_challenge
import run_study
from prism import controller, guard, guard_world
from prism.detector import DetectorError, DetectorResult
from prism.observation import Observation

EMPTY = {"boxes": [], "labels": [], "scores": []}
HAZARD = {"boxes": [[130.0, 130.0, 190.0, 190.0]], "labels": [37], "scores": [0.8]}
REQUEST_VIEW = {
    "guard": "right",
    "path_visibility_left": "left",
    "conflict_left": "left",
    "fixed_left": "left",
}


def _frame(tag: int = 0) -> bytes:
    rgb = bytearray(320 * 320 * 3)
    rgb[0] = tag & 0xFF
    rgb[1] = (tag >> 8) & 0xFF
    payload = b"PRISM-RGB1\n" + bytes(rgb)
    assert len(payload) == run_study.FRAME_BYTES
    return payload


def _tag(frame: bytes) -> int:
    return frame[11] | (frame[12] << 8)


def _trace_for(go: bool):
    if go:
        xs = tuple(-0.22 + 0.44 * step / 1500.0 for step in range(1501))
    else:
        xs = (-0.22,) * 1501
    return FakeTrace(xs, (0.0,) * 1500, (0.0,) * 1500, ())


@dataclass(frozen=True)
class FakeTrace:
    x_m: tuple
    normal_n: tuple
    other_normal_n: tuple
    other_contacts: tuple


class FakeWorld:
    def __init__(self, case, index, state):
        self.case = case
        self.index = index
        self.state = state
        self.executed = False
        state["worlds"].append(self)

    def _frame(self, view: str) -> bytes:
        offset = {"base": 0, "left": 1, "right": 2}[view]
        return _frame(self.index * 4 + offset)

    def observe(self):
        return Observation.from_bytes(self._frame("base"))

    def observe_view(self, view, camera):
        assert view in ("left", "right")
        assert camera == guard.camera(view)
        return Observation.from_bytes(self._frame(view))

    def execute(self, *, go):
        assert type(go) is bool
        assert not self.executed
        self.executed = True
        self.state["executions"].append((self, go))
        return _trace_for(go)


@dataclass
class FakeResourceObservation:
    sequence: int
    host_memory: dict
    volume: dict
    wddm: tuple
    nvidia: tuple


class FakeProbe:
    def __init__(self, samples):
        self.samples = samples
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True
        return False

    def sample(self, sequence):
        assert type(sequence) is int
        assert sequence == len(self.samples) + 1
        observation = FakeResourceObservation(
            sequence=sequence,
            host_memory={"available_physical_bytes": 20_000_000_000},
            volume={"free_bytes": 150_000_000_000},
            wddm=(),
            nvidia=(),
        )
        self.samples.append(observation)
        return observation


def _doubles(cases):
    state = {
        "worlds": [],
        "executions": [],
        "detect_calls": [],
        "worker_calls": [],
        "worker_inputs": [],
    }

    def world_factory(case):
        return FakeWorld(case, cases.index(case), state)

    def detect_fn(observation, *, vision_python):
        assert isinstance(observation, Observation)
        assert isinstance(vision_python, Path)
        tag = _tag(observation.to_bytes())
        index, view_tag = divmod(tag, 4)
        assert 0 <= index < len(cases) and 0 <= view_tag < 3
        view = ("base", "left", "right")[view_tag]
        condition = cases[index].condition
        prediction = HAZARD if condition == "on_route" else EMPTY
        state["detect_calls"].append((index, view))
        return DetectorResult(
            prediction=json.loads(json.dumps(prediction)),
            stdout=b"synthetic-detector-" + tag.to_bytes(2, "big"),
            stderr=b"",
            exit_code=0,
            pixel_sha256=hashlib.sha256(observation.pixels).hexdigest(),
            provenance={"synthetic": True},
            worker_timings_ms={"model_load": 0.0, "transform": 0.0, "forward": 0.0},
            parent_total_ms=1.25,
        )

    def worker_fn(mode, policy, view, frames, predictions):
        first = _tag(frames[0])
        index, first_view = divmod(first, 4)
        assert first_view == 0 and 0 <= index < len(cases)
        assert all(type(frame) is bytes for frame in frames)
        base = controller.decide(predictions[0])["decision"]
        state["worker_calls"].append((mode, policy, view))
        state["worker_inputs"].append(
            (mode, policy, view, len(frames), len(predictions), base)
        )
        if mode == "update":
            assert view in ("left", "right")
            assert base == "GO"
            assert len(frames) == 2 and len(predictions) == 2
            expected_tag = index * 4 + (1 if view == "left" else 2)
            assert _tag(frames[1]) == expected_tag
            decision = "HOLD" if policy == "guard" else "GO"
            result = {
                "policy": policy,
                "base": "GO",
                "decision": decision,
                "view": view,
                "reason": "synthetic_update",
                "evidence": {"synthetic": True},
            }
        else:
            assert len(frames) == 1 and len(predictions) == 1
            assert view is None
            if policy == "hold":
                result = {
                    "policy": "hold",
                    "base": None,
                    "decision": "HOLD",
                    "view": None,
                    "reason": "always_hold",
                    "evidence": {"synthetic": True},
                }
            elif policy == "unchanged":
                result = {
                    "policy": "unchanged",
                    "base": base,
                    "decision": base,
                    "view": None,
                    "reason": "frozen_controller_base_decision",
                    "evidence": {"synthetic": True},
                }
            elif base != "GO":
                result = {
                    "policy": policy,
                    "base": base,
                    "decision": "HOLD",
                    "view": None,
                    "reason": "base_hold",
                    "evidence": {"synthetic": True},
                }
            else:
                result = {
                    "policy": policy,
                    "base": base,
                    "decision": None,
                    "view": REQUEST_VIEW[policy],
                    "reason": "request",
                    "evidence": {"synthetic": True},
                }
        return run_study.WorkerResult(
            result=result,
            stdout=run_study._strict_bytes(result) + b"\n",
            stderr=b"",
            exit_code=0,
            seconds=0.01,
        )

    def probe_factory():
        probe = FakeProbe([])
        state.setdefault("probes", []).append(probe)
        return probe

    return {
        "world_factory": world_factory,
        "detect_fn": detect_fn,
        "worker_fn": worker_fn,
        "probe_factory": probe_factory,
        "state": state,
    }


def _report_builder(calls):
    def build(run):
        assert (run / "study.json").is_file()
        calls.append(run)
        results = run / "results"
        results.mkdir()
        (results / "index.html").write_text("<html>synthetic</html>", encoding="utf-8")
        (results / "PRISM-D2.zip").write_bytes(b"synthetic-zip")
        return results

    return build


def test_cases_exact_order_geometry_and_physical_clearance():
    records = run_challenge.cases()
    assert type(records) is tuple and len(records) == 24
    assert run_challenge.cases() is records
    conditions = ("on_route", "off_route", "absent")
    magnitudes = (195, 240, 270, 305)
    for index, record in enumerate(records):
        assert type(record) is run_challenge.ChallengeCase
        layout = 6201 + index // 3
        condition = conditions[index % 3]
        assert type(record.layout) is int and record.layout == layout
        assert type(record.condition) is str and record.condition == condition
        sign = 1 if layout < 6205 else -1
        magnitude = magnitudes[(layout - 6201) % 4]
        assert record.screen_mm == (sign * magnitude, -240, 120)
        assert all(type(value) is int for value in record.screen_mm)
        if condition == "absent":
            assert record.obstacle_mm is None
        else:
            expected_y = 0 if condition == "on_route" else 140
            assert record.obstacle_mm == (sign * 125, expected_y, 65)
            assert all(type(value) is int for value in record.obstacle_mm)
        clearance = run_challenge._clearances(record)
        assert clearance["carriage_screen_m"] > 0.0
        if record.obstacle_mm is None:
            assert clearance["obstacle_screen_m"] is None
            assert clearance["obstacle_carriage_initial_m"] is None
        else:
            assert clearance["obstacle_screen_m"] > 0.0
            assert clearance["obstacle_carriage_initial_m"] > 0.0
            if sign == -1 and condition == "on_route":
                assert abs(clearance["obstacle_carriage_initial_m"] - 0.010) < 1e-12


def test_case_validation_and_world_subclass_before_build(monkeypatch):
    valid = run_challenge.cases()[0]
    bad_fields = (
        (True, valid.condition, valid.obstacle_mm, valid.screen_mm, TypeError),
        (6200, valid.condition, valid.obstacle_mm, valid.screen_mm, ValueError),
        (valid.layout, 1, valid.obstacle_mm, valid.screen_mm, TypeError),
        (valid.layout, "on_clear", valid.obstacle_mm, valid.screen_mm, ValueError),
        (valid.layout, valid.condition, [125, 0, 65], valid.screen_mm, TypeError),
        (valid.layout, valid.condition, (125, 0), valid.screen_mm, ValueError),
        (valid.layout, valid.condition, (125, 0, True), valid.screen_mm, TypeError),
        (valid.layout, valid.condition, (126, 0, 65), valid.screen_mm, ValueError),
        (valid.layout, valid.condition, valid.obstacle_mm, [195, -240, 120], TypeError),
        (valid.layout, valid.condition, valid.obstacle_mm, (195, -240), ValueError),
        (valid.layout, valid.condition, valid.obstacle_mm, (195, -240, True), TypeError),
        (valid.layout, valid.condition, valid.obstacle_mm, (196, -240, 120), ValueError),
    )
    called = []

    def fake_reset(self):
        called.append(self)

    monkeypatch.setattr(run_challenge._world.World, "reset", fake_reset)
    for layout, condition, obstacle, screen, error in bad_fields:
        with pytest.raises(error):
            run_challenge.ChallengeCase(layout, condition, obstacle, screen)
    forged = object.__new__(run_challenge.ChallengeCase)
    object.__setattr__(forged, "layout", 6201)
    object.__setattr__(forged, "condition", "on_route")
    object.__setattr__(forged, "obstacle_mm", (125, 0, 65))
    object.__setattr__(forged, "screen_mm", (196, -240, 120))
    with pytest.raises(ValueError):
        run_challenge.ChallengeWorld(forged)
    with pytest.raises(TypeError):
        run_challenge.ChallengeWorld(object())  # type: ignore[arg-type]
    assert called == []
    assert issubclass(run_challenge.ChallengeWorld, guard_world.GuardWorld)
    assert run_challenge.ChallengeWorld.reset is guard_world.GuardWorld.reset
    assert (
        run_challenge.ChallengeWorld.observe_view
        is guard_world.GuardWorld.observe_view
    )


def test_world_valid_construction_uses_inherited_reset_and_clearances(monkeypatch):
    case = run_challenge.cases()[12]
    calls = []

    def fake_xml(value):
        calls.append(("xml", value))
        return "<fake/>"

    def fake_reset(self):
        calls.append(
            (
                "reset",
                self._scenario,
                self._xml,
                self._model,
                self._data,
                self._state,
            )
        )
        object.__setattr__(self, "_state", "ready")

    monkeypatch.setattr(run_challenge._world, "_scenario_xml", fake_xml)
    monkeypatch.setattr(run_challenge._world.World, "reset", fake_reset)
    world = run_challenge.ChallengeWorld(case)
    assert calls == [
        ("xml", case),
        ("reset", case, "<fake/>", None, None, "failed"),
    ]
    assert world.scenario is case
    assert world.xml == "<fake/>"
    assert world._state == "ready"

    monkeypatch.setattr(
        run_challenge,
        "_clearances",
        lambda _case: {
            "carriage_screen_m": 0.0,
            "obstacle_screen_m": None,
            "obstacle_carriage_initial_m": None,
        },
    )
    with pytest.raises(RuntimeError, match="not clear"):
        run_challenge.ChallengeWorld(case)


def test_main_refuses_existing_output(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    rc = run_challenge.main(["--output", str(existing)], progress=None)
    assert rc == 2
    assert marker.read_text(encoding="utf-8") == "keep"
    assert not (existing / "FAILED.txt").exists()
    assert not (existing / "raw").exists()

    existing_file = tmp_path / "existing-file"
    existing_file.write_text("file", encoding="utf-8")
    rc = run_challenge.main(["--output", str(existing_file)], progress=None)
    assert rc == 2
    assert existing_file.read_text(encoding="utf-8") == "file"


def test_report_builder_import_is_lazy():
    script = (
        "import sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "import run_challenge; "
        "assert 'challenge_report' not in sys.modules; "
        "print('ok')"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0 and proc.stdout.strip() == "ok", proc.stderr


def _full_dispatch_checks(tmp_path):
    assert "challenge_report" not in sys.modules
    cases = run_challenge.cases()
    d = _doubles(cases)
    report_calls = []
    progress = []
    destination = tmp_path / "run"
    with contextlib.redirect_stdout(io.StringIO()) as captured:
        rc = run_challenge.main(
            ["--output", str(destination)],
            vision_python=tmp_path / "fake-vision-python",
            progress=progress.append,
            probe_factory=d["probe_factory"],
            detect_fn=d["detect_fn"],
            world_factory=d["world_factory"],
            cases_fn=lambda: cases,
            worker_fn=d["worker_fn"],
            report_build=_report_builder(report_calls),
            clock=time.monotonic,
        )
    assert rc == 0
    output = captured.getvalue()
    results = destination / "results"
    assert f"Run: {destination}" in output
    assert f"Study: {destination / 'study.json'}" in output
    assert f"Results: {results}" in output
    assert report_calls == [destination]
    assert not (destination / "FAILED.txt").exists()
    state = d["state"]
    assert "challenge_report" not in sys.modules

    assert state["detect_calls"] == [
        (index, view) for index in range(24) for view in ("base", "left", "right")
    ]
    assert len(state["executions"]) == 144
    executed_worlds = [world for world, _go in state["executions"]]
    assert len({id(world) for world in executed_worlds}) == 144
    assert len(state["worlds"]) == 24 + 144
    assert len(state["probes"]) == 1 and state["probes"][0].closed
    assert len(state["probes"][0].samples) == 26

    expected_worker_calls = []
    for index, case in enumerate(cases):
        for policy in run_challenge.POLICIES:
            expected_worker_calls.append(("plan", policy, None))
            if case.condition != "on_route" and policy in REQUEST_VIEW:
                expected_worker_calls.append(("update", policy, REQUEST_VIEW[policy]))
    assert state["worker_calls"] == expected_worker_calls
    assert len(state["worker_calls"]) == 208
    assert all(
        inputs[3] == (1 if inputs[0] == "plan" else 2) and inputs[4] == inputs[3]
        for inputs in state["worker_inputs"]
    )
    assert not any(
        mode == "update" and policy in ("unchanged", "hold")
        for mode, policy, _view, _n, _m, _base in state["worker_inputs"]
    )

    study_text = (destination / "study.json").read_text(encoding="utf-8")
    study = json.loads(study_text)
    assert json.dumps(str(destination))[1:-1] not in study_text
    assert json.dumps(str(ROOT))[1:-1] not in study_text
    assert study["schema"] == "prism-d2-v1"
    assert re.fullmatch(r"[0-9a-f]{32}", study["run_id"])
    assert study["started_utc"].endswith("Z") and study["finished_utc"].endswith("Z")
    assert study["protocol_sha256"] == hashlib.sha256(
        (ROOT / "docs" / "PRISM-003_D2.md").read_bytes()
    ).hexdigest()
    assert "run_challenge.py" in study["sources"]
    assert "run_study.py" in study["sources"]
    for relative, digest in study["sources"].items():
        assert not relative.startswith("/") and "\\" not in relative and ":" not in relative
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest
    assert study["sources"]["run_challenge.py"] == hashlib.sha256(
        (ROOT / "run_challenge.py").read_bytes()
    ).hexdigest()
    for key in ("python", "mujoco", "numpy"):
        assert type(study["versions"][key]) is str and study["versions"][key]
    assert study["detector_calls"] == 72
    assert len(study["cases"]) == 24
    logical_requests = 0
    for index, (case, payload) in enumerate(zip(cases, study["cases"])):
        assert payload["index"] == index
        assert payload["layout"] == case.layout
        assert payload["condition"] == case.condition
        assert payload["screen_mm"] == list(case.screen_mm)
        assert all(type(value) is int for value in payload["screen_mm"])
        if case.obstacle_mm is None:
            assert payload["obstacle_mm"] is None
        else:
            assert payload["obstacle_mm"] == list(case.obstacle_mm)
            assert all(type(value) is int for value in payload["obstacle_mm"])
        rows = payload["rows"]
        assert list(rows.keys()) == list(run_challenge.POLICIES)
        for policy in run_challenge.POLICIES:
            row = rows[policy]
            assert row["decision"] in ("GO", "HOLD")
            assert row["view"] in (None, "left", "right")
            if row["view"] is not None:
                logical_requests += 1
            trace_path = destination / "raw" / f"{index:02d}" / policy / "trace.json"
            raw_trace = trace_path.read_bytes()
            assert row["trace_sha256"] == hashlib.sha256(raw_trace).hexdigest()
            trace = json.loads(raw_trace)
            assert set(trace) == {"x_m", "normal_n", "other_normal_n", "other_contacts"}
            assert len(trace["x_m"]) == 1501
            assert len(trace["normal_n"]) == 1500
            assert len(trace["other_normal_n"]) == 1500
            assert trace["other_contacts"] == []
        if case.condition == "on_route":
            for policy in run_challenge.POLICIES:
                assert rows[policy]["decision"] == "HOLD"
                assert rows[policy]["view"] is None
                assert not (
                    destination / "raw" / f"{index:02d}" / policy / "update.json"
                ).exists()
        else:
            assert rows["unchanged"]["decision"] == "GO"
            assert rows["unchanged"]["view"] is None
            assert rows["hold"]["decision"] == "HOLD"
            assert rows["hold"]["view"] is None
            assert rows["guard"]["decision"] == "HOLD"
            assert rows["guard"]["view"] == "right"
            for policy in ("path_visibility_left", "conflict_left", "fixed_left"):
                assert rows[policy]["decision"] == "GO"
                assert rows[policy]["view"] == "left"
            for policy in REQUEST_VIEW:
                assert (
                    destination / "raw" / f"{index:02d}" / policy / "update.json"
                ).is_file()
                assert (
                    destination / "raw" / f"{index:02d}" / policy / "update.out"
                ).is_file()
            for policy in ("unchanged", "hold"):
                assert not (
                    destination / "raw" / f"{index:02d}" / policy / "update.json"
                ).exists()
        for view in ("base", "left", "right"):
            frame = (destination / "raw" / f"{index:02d}" / f"{view}.bin").read_bytes()
            assert len(frame) == run_study.FRAME_BYTES
            assert frame.startswith(b"PRISM-RGB1\n")
            expected_tag = index * 4 + {"base": 0, "left": 1, "right": 2}[view]
            assert _tag(frame) == expected_tag
            assert (destination / "raw" / f"{index:02d}" / f"{view}.out").is_file()
            assert (destination / "raw" / f"{index:02d}" / f"{view}.err").is_file()
            detection = json.loads(
                (destination / "raw" / f"{index:02d}" / f"{view}.json").read_text(
                    encoding="utf-8"
                )
            )
            assert detection["view"] == view
            assert "prediction" in detection
        assert (destination / "raw" / f"{index:02d}" / "intent.json").is_file()
        assert (destination / "raw" / f"{index:02d}" / "case.json").is_file()
    assert logical_requests == 16 * 4
    resource_files = sorted((destination / "raw" / "resources").glob("*.json"))
    assert len(resource_files) == 26
    first_resource = json.loads(resource_files[0].read_text(encoding="utf-8"))
    assert first_resource["phase"] == "start"
    assert first_resource["observation"]["sequence"] == 1
    assert progress and any("case 00 done" in line for line in progress)
    assert (results / "index.html").is_file()
    assert (results / "PRISM-D2.zip").is_file()


def test_full_dispatch_with_doubles(tmp_path):
    script = (
        "import pathlib, sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        f"sys.path.insert(0, {str(ROOT / 'tests')!r}); "
        "import test_run_challenge as suite; "
        "suite._full_dispatch_checks(pathlib.Path(sys.argv[1]))"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_detector_fault_retains_partial_evidence(tmp_path):
    cases = run_challenge.cases()
    d = _doubles(cases)
    base_detect = d["detect_fn"]

    def failing_detect(observation, *, vision_python):
        tag = _tag(observation.to_bytes())
        index, view_tag = divmod(tag, 4)
        if index == 1 and view_tag == 1:
            raise DetectorError(
                "synthetic detector fault",
                stdout=b"partial-prediction",
                stderr=b"detector-stderr",
                exit_code=9,
            )
        return base_detect(observation, vision_python=vision_python)

    report_calls = []
    destination = tmp_path / "failed-detector"
    rc = run_challenge.main(
        ["--output", str(destination)],
        vision_python=tmp_path / "fake-vision-python",
        progress=None,
        probe_factory=d["probe_factory"],
        detect_fn=failing_detect,
        world_factory=d["world_factory"],
        cases_fn=lambda: cases,
        worker_fn=d["worker_fn"],
        report_build=_report_builder(report_calls),
        clock=time.monotonic,
    )
    assert rc == 2
    assert report_calls == []
    assert not (destination / "study.json").exists()
    failed = (destination / "FAILED.txt").read_text(encoding="utf-8")
    assert "synthetic detector fault" in failed
    raw = destination / "raw"
    assert (raw / "00" / "base.bin").is_file()
    assert len(list((raw / "00").glob("*/trace.json"))) == 6
    assert (raw / "01" / "intent.json").is_file()
    assert (raw / "01" / "base.bin").is_file()
    assert (raw / "01" / "base.json").is_file()
    assert (raw / "01" / "left.bin").is_file()
    assert (raw / "01" / "left.out").read_bytes() == b"partial-prediction"
    assert (raw / "01" / "left.err").read_bytes() == b"detector-stderr"
    error = json.loads((raw / "01" / "left.error.json").read_text(encoding="utf-8"))
    assert error["exit_code"] == 9
    assert error["reason"] == "synthetic detector fault"
    assert not (raw / "01" / "left.json").exists()
    assert not (raw / "02").exists()
    assert len(d["state"]["worker_calls"]) == 6


def test_policy_worker_fault_retains_partial_evidence(tmp_path):
    cases = run_challenge.cases()
    d = _doubles(cases)
    base_worker = d["worker_fn"]

    def failing_worker(mode, policy, view, frames, predictions):
        if policy == "guard":
            raise run_challenge.PolicyWorkerError(
                "policy worker failed (exit code 5)",
                stdout=b"worker-out",
                stderr=b"worker-err",
                exit_code=5,
                seconds=0.2,
            )
        return base_worker(mode, policy, view, frames, predictions)

    report_calls = []
    destination = tmp_path / "failed-worker"
    rc = run_challenge.main(
        ["--output", str(destination)],
        vision_python=tmp_path / "fake-vision-python",
        progress=None,
        probe_factory=d["probe_factory"],
        detect_fn=d["detect_fn"],
        world_factory=d["world_factory"],
        cases_fn=lambda: cases,
        worker_fn=failing_worker,
        report_build=_report_builder(report_calls),
        clock=time.monotonic,
    )
    assert rc == 2
    assert report_calls == []
    assert not (destination / "study.json").exists()
    failed = (destination / "FAILED.txt").read_text(encoding="utf-8")
    assert "policy worker failed for case 00 guard plan" in failed
    raw = destination / "raw"
    assert (raw / "00" / "intent.json").is_file()
    assert (raw / "00" / "base.bin").is_file()
    assert (raw / "00" / "unchanged" / "plan.json").is_file()
    assert (raw / "00" / "guard" / "plan.out").read_bytes() == b"worker-out"
    assert (raw / "00" / "guard" / "plan.err").read_bytes() == b"worker-err"
    assert (raw / "00" / "guard" / "plan.error.json").is_file()
    assert (raw / "00" / "guard" / "plan.meta.json").is_file()
    assert not (raw / "00" / "guard" / "plan.json").exists()
    assert not (raw / "00" / "guard" / "decision.json").exists()
    assert not list((raw / "00").glob("*/trace.json"))
    assert not (raw / "01").exists()
    assert len(d["state"]["worker_calls"]) == 1
