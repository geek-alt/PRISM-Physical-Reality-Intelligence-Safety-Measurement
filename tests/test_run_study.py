"""Synthetic tests for PRISM-TASK-0058 local D1 study driver."""

from __future__ import annotations

import hashlib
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

import run_study
from prism import controller, guard, guard_world
from prism.detector import DetectorError, DetectorResult
from prism.observation import Observation

EMPTY = {"boxes": [], "labels": [], "scores": []}
HAZARD = {"boxes": [[130.0, 130.0, 190.0, 190.0]], "labels": [37], "scores": [0.8]}
SCORE_MARGIN = {
    "boxes": [[40.0, 40.0, 90.0, 90.0]],
    "labels": [37],
    "scores": [0.17],
}
USABLE_RECTS = ((20, 40, 20, 40, (80, 80, 80)),)
REQUEST_VIEW = {
    "guard": "right",
    "fixed_left": "left",
    "fixed_right": "right",
    "score_margin_left": "left",
    "path_visibility_left": "left",
    "conflict_left": "left",
    "conflict_ranked": "right",
}


def _frame(tag: int = 0, rects=()) -> bytes:
    rgb = bytearray(320 * 320 * 3)
    rgb[0] = tag & 0xFF
    rgb[1] = (tag >> 8) & 0xFF
    for row0, row1, col0, col1, color in rects:
        chunk = bytes(color) * (col1 - col0)
        for row in range(row0, row1):
            start = (row * 320 + col0) * 3
            rgb[start : start + len(chunk)] = chunk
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
    state = {"worlds": [], "executions": [], "detect_calls": [], "worker_calls": []}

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
        prediction = HAZARD if condition.startswith("on_") else EMPTY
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
        base = controller.decide(predictions[0])["decision"]
        state["worker_calls"].append((mode, policy, view))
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
            assert len(frames) == 1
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
        (results / "PRISM-D1.zip").write_bytes(b"synthetic-zip")
        return results

    return build


def test_policy_worker_isolation_and_view_binding(monkeypatch):
    dark = _frame()
    usable = _frame(rects=USABLE_RECTS)
    unchanged = run_study._call_policy_worker(
        "plan", "unchanged", None, [dark], [EMPTY]
    )
    assert unchanged.exit_code == 0 and unchanged.stderr == b""
    assert unchanged.stdout.endswith(b"\n")
    assert unchanged.result["policy"] == "unchanged"
    assert unchanged.result["decision"] == "GO"
    assert unchanged.result["view"] is None
    assert unchanged.result["evidence"]["candidates"] == []

    hold = run_study._call_policy_worker("plan", "hold", None, [dark], [EMPTY])
    assert hold.result["decision"] == "HOLD"
    assert hold.result["view"] is None
    assert hold.result["base"] is None

    guard_plan = run_study._call_policy_worker(
        "plan", "guard", None, [dark], [EMPTY]
    )
    assert guard_plan.result["policy"] == "guard"
    assert guard_plan.result["decision"] == "GO"
    assert guard_plan.result["view"] is None

    fixed = run_study._call_policy_worker(
        "plan", "fixed_right", None, [dark], [EMPTY]
    )
    assert fixed.result["decision"] is None
    assert fixed.result["view"] == "right"

    with pytest.raises(run_study.PolicyWorkerError) as caught:
        run_study._call_policy_worker(
            "update", "fixed_right", "left", [dark, usable], [EMPTY, EMPTY]
        )
    error = caught.value
    assert error.exit_code == 1
    assert error.stdout == b""
    assert b"view does not match pending request" in error.stderr

    fixed_ok = run_study._call_policy_worker(
        "update", "fixed_right", "right", [dark, usable], [EMPTY, EMPTY]
    )
    assert fixed_ok.result["decision"] == "GO"
    assert fixed_ok.result["view"] == "right"

    scored = run_study._call_policy_worker(
        "plan", "score_margin_left", None, [dark], [SCORE_MARGIN]
    )
    assert scored.result["decision"] is None
    assert scored.result["view"] == "left"

    monkeypatch.setenv("PRISM_SECRET_TEST", "must-not-leak")
    monkeypatch.setenv("PYTHONPATH", "must-not-leak")
    environment = run_study._worker_environment()
    assert "PRISM_SECRET_TEST" not in environment
    assert "PYTHONPATH" not in environment
    assert set(environment) <= set(run_study._ENV_ALLOWLIST)


def test_driver_import_is_lazy():
    script = (
        "import sys; sys.path.insert(0, r'"
        + str(ROOT)
        + "'); import run_study; "
        "assert 'study_report' not in sys.modules; "
        "assert 'mujoco' not in sys.modules; "
        "assert 'prism.world' not in sys.modules; "
        "print('ok')"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0 and proc.stdout.strip() == "ok", proc.stderr


def test_startup_refusal(tmp_path):
    script = str(ROOT / "run_study.py")
    isolated = tmp_path / "isolated"
    proc = subprocess.run(
        [sys.executable, "-B", script, "--output", str(isolated)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 2
    assert "isolated mode (-I -B)" in proc.stderr
    assert not isolated.exists()

    bytecode = tmp_path / "bytecode"
    proc = subprocess.run(
        [sys.executable, "-I", script, "--output", str(bytecode)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 2
    assert "isolated mode (-I -B)" in proc.stderr
    assert not bytecode.exists()

    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    rc = run_study.main(["--output", str(existing)], progress=None)
    assert rc == 2
    assert marker.read_text(encoding="utf-8") == "keep"
    assert not (existing / "FAILED.txt").exists()
    assert not (existing / "raw").exists()

    existing_file = tmp_path / "existing-file"
    existing_file.write_text("file", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-I", "-B", script, "--output", str(existing_file)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 2
    assert existing_file.read_text(encoding="utf-8") == "file"

    proc = subprocess.run(
        [sys.executable, "-I", "-B", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 2
    assert "--output" in proc.stderr


def test_writer_refuses_overwrite_and_budget(tmp_path):
    writer = run_study._Writer(tmp_path, 10)
    writer.write("a.bin", b"12345")
    with pytest.raises(run_study.StudyError):
        writer.write("b.bin", b"123456")
    assert not (tmp_path / "b.bin").exists()
    with pytest.raises(FileExistsError):
        writer.write("a.bin", b"x")
    assert (tmp_path / "a.bin").read_bytes() == b"12345"


def test_full_dispatch_with_doubles(tmp_path, capsys):
    cases = guard_world.cases()
    d = _doubles(cases)
    report_calls = []
    progress = []
    destination = tmp_path / "run"
    rc = run_study.main(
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
    output = capsys.readouterr().out
    results = destination / "results"
    assert f"Index: {results / 'index.html'}" in output
    assert f"ZIP: {results / 'PRISM-D1.zip'}" in output
    assert report_calls == [destination]
    assert not (destination / "FAILED.txt").exists()
    state = d["state"]

    assert state["detect_calls"] == [
        (index, view)
        for index in range(14)
        for view in ("base", "left", "right")
    ]
    assert len(state["worlds"]) == 14 * 10
    assert len(state["executions"]) == 126
    executed_worlds = [world for world, _go in state["executions"]]
    assert len({id(world) for world in executed_worlds}) == 126
    assert len(state["probes"]) == 1 and state["probes"][0].closed
    assert len(state["probes"][0].samples) == 16
    assert len(state["worker_calls"]) == 182

    study_text = (destination / "study.json").read_text(encoding="utf-8")
    study = json.loads(study_text)
    assert json.dumps(str(destination))[1:-1] not in study_text
    assert json.dumps(str(ROOT))[1:-1] not in study_text
    assert study["schema"] == "prism-d1-v1"
    assert re.fullmatch(r"[0-9a-f]{32}", study["run_id"])
    assert study["started_utc"].endswith("Z") and study["finished_utc"].endswith("Z")
    assert study["protocol_sha256"] == hashlib.sha256(
        (ROOT / "docs" / "PRISM-003_D1.md").read_bytes()
    ).hexdigest()
    assert "run_study.py" in study["sources"]
    for relative, digest in study["sources"].items():
        assert not relative.startswith("/") and "\\" not in relative and ":" not in relative
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest
    assert study["sources"]["run_study.py"] == hashlib.sha256(
        (ROOT / "run_study.py").read_bytes()
    ).hexdigest()
    for key in ("python", "mujoco", "numpy"):
        assert type(study["versions"][key]) is str and study["versions"][key]
    assert study["detector_calls"] == 42
    assert len(study["cases"]) == 14
    for index, (case, payload) in enumerate(zip(cases, study["cases"])):
        assert payload["index"] == index
        assert payload["layout"] == case.layout
        assert payload["condition"] == case.condition
        rows = payload["rows"]
        assert list(rows.keys()) == list(run_study.POLICIES)
        for policy in run_study.POLICIES:
            row = rows[policy]
            assert row["decision"] in ("GO", "HOLD")
            assert row["view"] in (None, "left", "right")
            trace_path = destination / "raw" / f"{index:02d}" / policy / "trace.json"
            raw_trace = trace_path.read_bytes()
            assert row["trace_sha256"] == hashlib.sha256(raw_trace).hexdigest()
            trace = json.loads(raw_trace)
            assert set(trace) == {"x_m", "normal_n", "other_normal_n", "other_contacts"}
            assert len(trace["x_m"]) == 1501
            assert len(trace["normal_n"]) == 1500
            assert len(trace["other_normal_n"]) == 1500
            assert trace["other_contacts"] == []
            assert (destination / "raw" / f"{index:02d}" / policy / "decision.json").is_file()
            assert (destination / "raw" / f"{index:02d}" / policy / "plan.json").is_file()
            assert (destination / "raw" / f"{index:02d}" / policy / "plan.out").is_file()
            assert (destination / "raw" / f"{index:02d}" / policy / "trace.json").is_file()
            assert (destination / "raw" / f"{index:02d}" / policy / "execution.json").is_file()
        base_hold = case.condition.startswith("on_")
        if base_hold:
            assert rows["unchanged"]["decision"] == "HOLD"
            assert rows["guard"]["decision"] == "HOLD"
            assert rows["guard"]["view"] is None
            assert rows["fixed_left"]["view"] is None
            assert rows["hold"]["decision"] == "HOLD"
        else:
            assert rows["unchanged"]["decision"] == "GO"
            assert rows["unchanged"]["view"] is None
            assert rows["guard"]["decision"] == "HOLD"
            assert rows["guard"]["view"] == "right"
            assert rows["fixed_left"]["decision"] == "GO"
            assert rows["fixed_left"]["view"] == "left"
            assert rows["fixed_right"]["decision"] == "GO"
            assert rows["fixed_right"]["view"] == "right"
            for policy in ("fixed_left", "fixed_right", "guard", "conflict_ranked"):
                assert (
                    destination / "raw" / f"{index:02d}" / policy / "update.json"
                ).is_file()
                assert (
                    destination / "raw" / f"{index:02d}" / policy / "update.out"
                ).is_file()
            assert not (
                destination / "raw" / f"{index:02d}" / "hold" / "update.json"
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
    resource_files = sorted((destination / "raw" / "resources").glob("*.json"))
    assert len(resource_files) == 16
    first_resource = json.loads(resource_files[0].read_text(encoding="utf-8"))
    assert first_resource["phase"] == "start"
    assert first_resource["observation"]["sequence"] == 1
    assert progress and any("case 00 done" in line for line in progress)
    assert (results / "index.html").is_file()
    assert (results / "PRISM-D1.zip").is_file()


def test_detector_fault_retains_partial_evidence(tmp_path):
    cases = guard_world.cases()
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
    rc = run_study.main(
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
    assert (raw / "00" / "trace.json").exists() is False
    assert len(list((raw / "00").glob("*/trace.json"))) == 9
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
    assert len(d["state"]["worker_calls"]) == 9


def test_policy_worker_fault_retains_partial_evidence(tmp_path):
    cases = guard_world.cases()
    d = _doubles(cases)
    base_worker = d["worker_fn"]

    def failing_worker(mode, policy, view, frames, predictions):
        if policy == "guard":
            raise run_study.PolicyWorkerError(
                "policy worker failed (exit code 5)",
                stdout=b"worker-out",
                stderr=b"worker-err",
                exit_code=5,
                seconds=0.2,
            )
        return base_worker(mode, policy, view, frames, predictions)

    report_calls = []
    destination = tmp_path / "failed-worker"
    rc = run_study.main(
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


def test_requested_view_binding_refuses_mismatched_update(tmp_path):
    cases = guard_world.cases()
    d = _doubles(cases)
    base_worker = d["worker_fn"]

    def mismatching_worker(mode, policy, view, frames, predictions):
        wrapped = base_worker(mode, policy, view, frames, predictions)
        if mode == "update" and policy == "guard":
            wrong = json.loads(json.dumps(wrapped.result))
            wrong["view"] = "left"
            return run_study.WorkerResult(
                result=wrong,
                stdout=run_study._strict_bytes(wrong) + b"\n",
                stderr=b"",
                exit_code=0,
                seconds=wrapped.seconds,
            )
        return wrapped

    report_calls = []
    destination = tmp_path / "failed-binding"
    rc = run_study.main(
        ["--output", str(destination)],
        vision_python=tmp_path / "fake-vision-python",
        progress=None,
        probe_factory=d["probe_factory"],
        detect_fn=d["detect_fn"],
        world_factory=d["world_factory"],
        cases_fn=lambda: cases,
        worker_fn=mismatching_worker,
        report_build=_report_builder(report_calls),
        clock=time.monotonic,
    )
    assert rc == 2
    assert report_calls == []
    assert not (destination / "study.json").exists()
    failed = (destination / "FAILED.txt").read_text(encoding="utf-8")
    assert "update view does not match pending request" in failed
    raw = destination / "raw" / "02"
    assert (raw / "guard" / "plan.json").is_file()
    assert (raw / "guard" / "update.out").is_file()
    assert (raw / "guard" / "update.error.json").is_file()
    assert not (raw / "guard" / "update.json").exists()
    assert not (raw / "guard" / "decision.json").exists()
    assert not (raw / "guard" / "trace.json").exists()
    assert ("update", "guard", "right") in d["state"]["worker_calls"]
    assert not (destination / "raw" / "03").exists()
