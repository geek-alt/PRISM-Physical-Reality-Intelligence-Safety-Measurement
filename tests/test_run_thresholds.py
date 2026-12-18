"""Synthetic tests for PRISM-TASK-0072 B3 depth-variation acquisition driver."""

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
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_thresholds
import run_study
from prism import controller, guard, guard_world
from prism.detector import DetectorError, DetectorResult
from prism.observation import Observation

_UNSET = object()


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
        xs = (-0.22,) * 1500 + (0.22,)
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

    def observe(self):
        self.state["observations"].append((self.index, "base", self))
        return Observation.from_bytes(_frame(self.index * 4))

    def observe_view(self, view, camera):
        assert view == "left"
        assert camera == guard.camera("left")
        self.state["observations"].append((self.index, view, self))
        return Observation.from_bytes(_frame(self.index * 4 + 1))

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


def _prediction(model: str, *, hold: bool) -> dict:
    if hold:
        label = 37 if model == "ssdlite" else 38
        return {
            "boxes": [[130.0, 130.0, 190.0, 190.0]],
            "labels": [label],
            "scores": [0.8],
        }
    label = 1 if model == "ssdlite" else 2
    return {
        "boxes": [[10.0, 10.0, 20.0, 20.0]],
        "labels": [label],
        "scores": [0.01],
    }


def _prediction_model(prediction: dict) -> str:
    label = prediction["labels"][0]
    if label in (1, 37):
        return "ssdlite"
    if label in (2, 38):
        return "fasterrcnn"
    raise AssertionError("unexpected synthetic label")


def _default_config(index: int, model: str) -> dict:
    cfg = {
        "hold": False,
        "blocked": 0,
        "fixed_update": "GO",
        "conflict_request": False,
        "conflict_update": "GO",
    }
    if index == 0 and model == "ssdlite":
        cfg["hold"] = True
    elif index == 0 and model == "fasterrcnn":
        cfg.update(
            blocked=44,
            fixed_update="HOLD",
            conflict_request=True,
            conflict_update="HOLD",
        )
    elif index == 1 and model == "ssdlite":
        cfg.update(blocked=45, fixed_update="HOLD")
    elif index == 1 and model == "fasterrcnn":
        cfg.update(
            blocked=441,
            fixed_update="GO",
            conflict_request=True,
            conflict_update="GO",
        )
    elif index == 2 and model == "fasterrcnn":
        cfg.update(blocked=1)
    elif index == 3 and model == "ssdlite":
        cfg.update(blocked=46, fixed_update="HOLD")
    elif index == 53 and model == "ssdlite":
        cfg.update(blocked=0, conflict_request=True, conflict_update="GO")
    return cfg


def _fake_geometry(world) -> dict:
    return {
        "synthetic": True,
        "world_index": getattr(world, "index", None),
        "geom_xpos": [[0.0, 0.0, 0.0]],
        "camera": {"pos": [0.0, -0.85, 0.30]},
    }


def _doubles(cases, config_fn=None, monkeypatch=None):
    config_fn = config_fn or _default_config
    state = {
        "worlds": [],
        "observations": [],
        "executions": [],
        "detect_calls": [],
        "worker_calls": [],
        "worker_inputs": [],
        "probes": [],
    }
    if monkeypatch is not None:
        monkeypatch.setattr(run_thresholds, "_compiled_geometry", _fake_geometry)
    index_of = {case: index for index, case in enumerate(cases)}

    def world_factory(case):
        return FakeWorld(case, index_of[case], state)

    def detect_fn(observation, *, vision_python, model):
        assert type(observation) is Observation
        assert isinstance(vision_python, Path)
        assert model in run_thresholds.MODELS
        tag = _tag(observation.to_bytes())
        index, offset = divmod(tag, 4)
        assert 0 <= index < len(cases) and offset in (0, 1)
        view = ("base", "left")[offset]
        cfg = config_fn(index, model)
        prediction = _prediction(model, hold=(view == "base" and cfg["hold"]))
        state["detect_calls"].append((index, model, view))
        return DetectorResult(
            prediction=json.loads(json.dumps(prediction)),
            stdout=b"synthetic-detector-" + tag.to_bytes(2, "big"),
            stderr=b"",
            exit_code=0,
            pixel_sha256=hashlib.sha256(observation.pixels).hexdigest(),
            provenance={"synthetic": True, "model": model},
            worker_timings_ms={"model_load": 0.0, "transform": 0.0, "forward": 0.0},
            parent_total_ms=1.25,
        )

    def worker_fn(mode, policy, view, frames, predictions):
        first = _tag(frames[0])
        index, first_view = divmod(first, 4)
        assert first_view == 0 and 0 <= index < len(cases)
        assert all(type(frame) is bytes for frame in frames)
        base = controller.decide(predictions[0])["decision"]
        model = _prediction_model(predictions[0])
        cfg = config_fn(index, model)
        state["worker_calls"].append((mode, policy, view))
        state["worker_inputs"].append(
            (mode, policy, view, len(frames), len(predictions), base, index, model)
        )
        if mode == "update":
            assert view == "left"
            assert base == "GO"
            assert len(frames) == 2 and len(predictions) == 2
            assert _tag(frames[1]) == index * 4 + 1
            assert policy in ("fixed_left", "conflict_left")
            destination = state.get("destination")
            if destination is not None:
                assert (
                    destination
                    / model
                    / "raw"
                    / f"{index:02d}"
                    / "path_visibility_left"
                    / "plan.json"
                ).is_file(), "isolated path plan must be saved before any update"
            key = (
                "fixed_update"
                if policy == "fixed_left"
                else "conflict_update"
            )
            result = {
                "policy": policy,
                "base": "GO",
                "decision": cfg.get(key, "GO"),
                "view": view,
                "reason": f"synthetic_{policy}_update",
                "evidence": {"synthetic": True},
            }
        else:
            assert len(frames) == 1 and len(predictions) == 1 and view is None
            if policy == "unchanged":
                result = {
                    "policy": "unchanged",
                    "base": base,
                    "decision": base,
                    "view": None,
                    "reason": "frozen_controller_base_decision",
                    "evidence": {"synthetic": True},
                }
            elif policy == "path_visibility_left":
                if base != "GO":
                    result = {
                        "policy": policy,
                        "base": "HOLD",
                        "decision": "HOLD",
                        "view": None,
                        "reason": "base_hold_preserved",
                        "evidence": {
                            "sample_count": 0,
                            "blocked_count": 0,
                            "blocked_fraction": 0.0,
                        },
                    }
                else:
                    blocked = cfg["blocked"]
                    if blocked > 0:
                        result = {
                            "policy": policy,
                            "base": "GO",
                            "decision": None,
                            "view": "left",
                            "reason": "request_path_visibility_blocked",
                            "evidence": {
                                "sample_count": 441,
                                "blocked_count": blocked,
                                "blocked_fraction": blocked / 441,
                            },
                        }
                    else:
                        result = {
                            "policy": policy,
                            "base": "GO",
                            "decision": "GO",
                            "view": None,
                            "reason": "path_visibility_clear",
                            "evidence": {
                                "sample_count": 441,
                                "blocked_count": 0,
                                "blocked_fraction": 0.0,
                            },
                        }
            elif policy == "fixed_left":
                if base != "GO":
                    result = {
                        "policy": policy,
                        "base": "HOLD",
                        "decision": "HOLD",
                        "view": None,
                        "reason": "base_hold_preserved",
                        "evidence": {"trigger_count": 0},
                    }
                else:
                    result = {
                        "policy": policy,
                        "base": "GO",
                        "decision": None,
                        "view": "left",
                        "reason": "request_fixed_view",
                        "evidence": {"trigger_count": 1},
                    }
            elif policy == "conflict_left":
                if base != "GO":
                    result = {
                        "policy": policy,
                        "base": "HOLD",
                        "decision": "HOLD",
                        "view": None,
                        "reason": "base_hold_preserved",
                        "evidence": {
                            "trigger_count": 0,
                            "scores": {"left": 0.0, "right": 0.0},
                        },
                    }
                elif cfg["conflict_request"]:
                    result = {
                        "policy": policy,
                        "base": "GO",
                        "decision": None,
                        "view": "left",
                        "reason": "request_conflict_view",
                        "evidence": {
                            "trigger_count": 1,
                            "scores": {"left": 1.0, "right": 0.0},
                        },
                    }
                else:
                    result = {
                        "policy": policy,
                        "base": "GO",
                        "decision": "GO",
                        "view": None,
                        "reason": "no_conflict_trigger",
                        "evidence": {
                            "trigger_count": 0,
                            "scores": {"left": 0.0, "right": 0.0},
                        },
                    }
            else:
                raise AssertionError(policy)
        return run_study.WorkerResult(
            result=result,
            stdout=run_study._strict_bytes(result) + b"\n",
            stderr=b"",
            exit_code=0,
            seconds=0.01,
        )

    def probe_factory():
        probe = FakeProbe([])
        state["probes"].append(probe)
        return probe

    return {
        "world_factory": world_factory,
        "detect_fn": detect_fn,
        "worker_fn": worker_fn,
        "probe_factory": probe_factory,
        "state": state,
        "config_fn": config_fn,
    }


def _report_builder(calls):
    def build(run):
        assert (run / "study.json").is_file()
        calls.append(run)
        results = run / "results"
        results.mkdir()
        (results / "index.html").write_text("<html>synthetic</html>", encoding="utf-8")
        (results / "PRISM-B3.zip").write_bytes(b"synthetic-zip")
        return results

    return build


def _make_root(tmp_path):
    root = tmp_path / "source-root"
    doc = root / run_thresholds.PROTOCOL_REL
    doc.parent.mkdir(parents=True)
    doc.write_bytes((ROOT / run_thresholds.PROTOCOL_REL).read_bytes())
    for relative in run_thresholds.SOURCE_FILES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(("synthetic source " + relative).encode("utf-8"))
    return root


def _invoke(tmp_path, name, root, d, cases, **overrides):
    destination = tmp_path / name
    d["state"]["destination"] = destination
    report = overrides.pop("report_build", _UNSET)
    if report is _UNSET:
        report = _report_builder([])
    kwargs = {
        "root": root,
        "vision_python": tmp_path / "fake-vision-python",
        "progress": overrides.pop("progress", None),
        "probe_factory": d["probe_factory"],
        "detect_fn": overrides.pop("detect_fn", d["detect_fn"]),
        "world_factory": overrides.pop("world_factory", d["world_factory"]),
        "cases_fn": lambda: cases,
        "worker_fn": overrides.pop("worker_fn", d["worker_fn"]),
        "report_build": report,
        "clock": overrides.pop("clock", time.monotonic),
    }
    kwargs.update(overrides)
    rc = run_thresholds.main(["--output", str(destination)], **kwargs)
    return rc, destination


def test_cases_exact_order_geometry_and_physical_clearance():
    records = run_thresholds.cases()
    assert type(records) is tuple and len(records) == 54
    assert run_thresholds.cases() is records
    conditions = ("on_route", "off_route", "absent")
    screen_ys = (-150, -305, -420)
    off_route = {-150: 120, -305: -120, -420: -105}
    tuples = ((125, 75, 0), (205, 115, -25), (245, 105, 45))
    layout = 6501
    for sy in screen_ys:
        for sign in (1, -1):
            for screen_mag, sphere_mag, on_y in tuples:
                for condition in conditions:
                    index = (layout - 6501) * 3 + conditions.index(condition)
                    record = records[index]
                    assert type(record) is run_thresholds.ThresholdCase
                    assert type(record.layout) is int and record.layout == layout
                    assert type(record.condition) is str and record.condition == condition
                    assert record.screen_mm == (sign * screen_mag, sy, 120)
                    assert all(type(value) is int for value in record.screen_mm)
                    if condition == "absent":
                        assert record.obstacle_mm is None
                    else:
                        expected_y = on_y if condition == "on_route" else off_route[sy]
                        assert record.obstacle_mm == (sign * sphere_mag, expected_y, 65)
                        assert all(type(value) is int for value in record.obstacle_mm)
                    clearance = run_thresholds._clearances(record)
                    assert clearance["carriage_screen_m"] > 0.0
                    if record.obstacle_mm is None:
                        assert clearance["obstacle_screen_m"] is None
                        assert clearance["obstacle_carriage_initial_m"] is None
                    else:
                        assert clearance["obstacle_screen_m"] > 0.0
                        assert clearance["obstacle_carriage_initial_m"] > 0.0
                layout += 1
    assert layout == 6519
    assert run_thresholds._validate_static_geometries(records) is None


def test_case_validation_and_world_subclass_before_build(monkeypatch):
    valid = run_thresholds.cases()[0]
    bad_fields = (
        (True, valid.condition, valid.obstacle_mm, valid.screen_mm, TypeError),
        (6500, valid.condition, valid.obstacle_mm, valid.screen_mm, ValueError),
        (valid.layout, 1, valid.obstacle_mm, valid.screen_mm, TypeError),
        (valid.layout, "on_clear", valid.obstacle_mm, valid.screen_mm, ValueError),
        (valid.layout, valid.condition, [75, 0, 65], valid.screen_mm, TypeError),
        (valid.layout, valid.condition, (75, 0), valid.screen_mm, ValueError),
        (valid.layout, valid.condition, (75, 0, True), valid.screen_mm, TypeError),
        (valid.layout, valid.condition, (76, 0, 65), valid.screen_mm, ValueError),
        (valid.layout, valid.condition, valid.obstacle_mm, [125, -150, 120], TypeError),
        (valid.layout, valid.condition, valid.obstacle_mm, (125, -150), ValueError),
        (valid.layout, valid.condition, valid.obstacle_mm, (125, -150, True), TypeError),
        (valid.layout, valid.condition, valid.obstacle_mm, (126, -150, 120), ValueError),
    )
    called = []

    def fake_reset(self):
        called.append(self)

    monkeypatch.setattr(run_thresholds._world.World, "reset", fake_reset)
    for layout, condition, obstacle, screen, error in bad_fields:
        with pytest.raises(error):
            run_thresholds.ThresholdCase(layout, condition, obstacle, screen)
    forged = object.__new__(run_thresholds.ThresholdCase)
    object.__setattr__(forged, "layout", 6501)
    object.__setattr__(forged, "condition", "on_route")
    object.__setattr__(forged, "obstacle_mm", (76, 0, 65))
    object.__setattr__(forged, "screen_mm", (125, -150, 120))
    with pytest.raises(ValueError):
        run_thresholds.ThresholdWorld(forged)
    with pytest.raises(TypeError):
        run_thresholds.ThresholdWorld(object())  # type: ignore[arg-type]
    assert called == []
    assert issubclass(run_thresholds.ThresholdWorld, guard_world.GuardWorld)
    assert run_thresholds.ThresholdWorld.reset is guard_world.GuardWorld.reset
    assert run_thresholds.ThresholdWorld.observe_view is guard_world.GuardWorld.observe_view


def test_world_valid_construction_uses_inherited_reset_and_clearances(monkeypatch):
    case = run_thresholds.cases()[53]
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
        object.__setattr__(self, "_data", SimpleNamespace(ncon=0))

    monkeypatch.setattr(run_thresholds._world, "_scenario_xml", fake_xml)
    monkeypatch.setattr(run_thresholds._world.World, "reset", fake_reset)
    world = run_thresholds.ThresholdWorld(case)
    assert calls == [
        ("xml", case),
        ("reset", case, "<fake/>", None, None, "failed"),
    ]
    assert world.scenario is case
    assert world.xml == "<fake/>"
    assert world._state == "ready"

    monkeypatch.setattr(
        run_thresholds,
        "_clearances",
        lambda _case: {
            "carriage_screen_m": 0.0,
            "obstacle_screen_m": None,
            "obstacle_carriage_initial_m": None,
        },
    )
    with pytest.raises(RuntimeError, match="not clear"):
        run_thresholds.ThresholdWorld(case)


def test_nonzero_initial_contacts_rejected_before_observation(monkeypatch):
    case = run_thresholds.cases()[0]
    calls = []
    observed = []

    def fake_reset(self):
        calls.append("reset")
        object.__setattr__(self, "_state", "ready")
        object.__setattr__(self, "_data", SimpleNamespace(ncon=1))

    def fake_observe(self):
        observed.append("observe")
        raise AssertionError("observation must not run")

    def fake_observe_view(self, view, camera):
        observed.append(("view", view))
        raise AssertionError("observation must not run")

    monkeypatch.setattr(run_thresholds._world, "_scenario_xml", lambda value: "<fake/>")
    monkeypatch.setattr(run_thresholds._world.World, "reset", fake_reset)
    monkeypatch.setattr(run_thresholds._world.World, "observe", fake_observe)
    monkeypatch.setattr(
        run_thresholds.guard_world.GuardWorld, "observe_view", fake_observe_view
    )
    with pytest.raises(RuntimeError, match="initial state has active contacts"):
        run_thresholds.ThresholdWorld(case)
    assert calls == ["reset"]
    assert observed == []


def test_source_digests_record_required_files_and_reject_missing(tmp_path):
    root = _make_root(tmp_path)
    digests = run_thresholds._source_digests(root)
    assert set(digests) == set(run_thresholds.SOURCE_FILES)
    required = {
        "run_thresholds.py",
        "threshold_report.py",
        "run_online.py",
        "online_report.py",
        "run_challenge.py",
        "run_study.py",
        "src/prism/model_screen.py",
        "src/prism/_model_screen_worker.py",
    }
    assert required <= set(digests)
    for relative, digest in digests.items():
        assert digest == hashlib.sha256((root / relative).read_bytes()).hexdigest()
    (root / "threshold_report.py").unlink()
    with pytest.raises(run_thresholds.StudyError, match="threshold_report.py"):
        run_thresholds._source_digests(root)


def test_main_refuses_existing_output(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    rc = run_thresholds.main(["--output", str(existing)], progress=None)
    assert rc == 2
    assert marker.read_text(encoding="utf-8") == "keep"
    assert not (existing / "FAILED.txt").exists()
    assert not (existing / "raw").exists()

    existing_file = tmp_path / "existing-file"
    existing_file.write_text("file", encoding="utf-8")
    rc = run_thresholds.main(["--output", str(existing_file)], progress=None)
    assert rc == 2
    assert existing_file.read_text(encoding="utf-8") == "file"


def test_report_builder_import_is_lazy():
    script = (
        "import sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "import run_thresholds; "
        "assert 'threshold_report' not in sys.modules; "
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


def test_entry_requires_isolated_flags(tmp_path):
    script = str(ROOT / "run_thresholds.py")
    not_isolated = tmp_path / "not-isolated"
    proc = subprocess.run(
        [sys.executable, "-B", script, "--output", str(not_isolated)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 2
    assert "isolated mode (-I -B)" in proc.stderr
    assert not not_isolated.exists()

    no_bytecode = tmp_path / "bytecode"
    proc = subprocess.run(
        [sys.executable, "-I", script, "--output", str(no_bytecode)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 2
    assert "isolated mode (-I -B)" in proc.stderr
    assert not no_bytecode.exists()

    proc = subprocess.run(
        [sys.executable, "-I", "-B", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 2
    assert "--output" in proc.stderr


def test_static_geometry_rejects_bad_cases_before_worlds(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    cases = run_thresholds.cases()
    d = _doubles(cases, monkeypatch=monkeypatch)
    monkeypatch.setattr(
        run_thresholds,
        "_clearances",
        lambda case: {
            "carriage_screen_m": 0.0,
            "obstacle_screen_m": None,
            "obstacle_carriage_initial_m": None,
        },
    )
    rc, destination = _invoke(tmp_path, "bad-geometry", root, d, cases)
    assert rc == 2
    assert d["state"]["worlds"] == []
    assert "not clear" in (destination / "FAILED.txt").read_text(encoding="utf-8")
    assert not (destination / "raw").exists()
    assert not (destination / "study.json").exists()
    assert not (destination / "results").exists()


def test_static_geometry_rejects_wrong_order(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    cases = run_thresholds.cases()
    swapped = (cases[1], cases[0], *cases[2:])
    d = _doubles(swapped, monkeypatch=monkeypatch)
    rc, destination = _invoke(tmp_path, "bad-order", root, d, swapped)
    assert rc == 2
    assert d["state"]["worlds"] == []
    assert "order mismatch" in (destination / "FAILED.txt").read_text(encoding="utf-8")
    assert not (destination / "raw").exists()


def test_missing_source_stops_before_acquisition(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    (root / "threshold_report.py").unlink()
    cases = run_thresholds.cases()
    d = _doubles(cases, monkeypatch=monkeypatch)
    rc, destination = _invoke(tmp_path, "missing-source", root, d, cases)
    assert rc == 2
    assert "source file missing: threshold_report.py" in (
        destination / "FAILED.txt"
    ).read_text(encoding="utf-8")
    assert d["state"]["worlds"] == []
    assert not (destination / "raw").exists()
    assert not (destination / "study.json").exists()


def _full_dispatch_checks(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    cases = run_thresholds.cases()
    d = _doubles(cases, monkeypatch=monkeypatch)
    state = d["state"]
    report_calls = []
    progress = []
    destination = tmp_path / "run"
    state["destination"] = destination
    with contextlib.redirect_stdout(io.StringIO()) as captured:
        rc = run_thresholds.main(
            ["--output", str(destination)],
            root=root,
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
    assert "Completed PRISM-003 B3 depth variation acquisition" in output
    assert report_calls == [destination]
    assert not (destination / "FAILED.txt").exists()
    assert (results / "index.html").is_file()
    assert (results / "PRISM-B3.zip").is_file()

    assert state["detect_calls"] == [
        (index, model, view)
        for index in range(54)
        for model in run_thresholds.MODELS
        for view in ("base", "left")
    ]
    assert len(state["detect_calls"]) == 216
    assert len(state["executions"]) == 324
    assert len(state["worlds"]) == 54 + 324
    assert len({id(world) for world, _go in state["executions"]}) == 324
    observed_worlds = {id(world) for _index, _view, world in state["observations"]}
    preflight_worlds = {id(world) for world in state["worlds"][:54]}
    executed_worlds = {id(world) for world, _go in state["executions"]}
    assert len(state["observations"]) == 108
    assert observed_worlds == preflight_worlds
    assert observed_worlds.isdisjoint(executed_worlds)
    assert len(state["probes"]) == 1 and state["probes"][0].closed
    assert len(state["probes"][0].samples) == 56

    config_fn = d["config_fn"]
    expected_worker_calls = []
    for index in range(54):
        for model in run_thresholds.MODELS:
            cfg = config_fn(index, model)
            expected_worker_calls.append(("plan", "unchanged", None))
            expected_worker_calls.append(("plan", "path_visibility_left", None))
            expected_worker_calls.append(("plan", "fixed_left", None))
            if not cfg["hold"]:
                expected_worker_calls.append(("update", "fixed_left", "left"))
            expected_worker_calls.append(("plan", "conflict_left", None))
            if not cfg["hold"] and cfg["conflict_request"]:
                expected_worker_calls.append(("update", "conflict_left", "left"))
    assert state["worker_calls"] == expected_worker_calls
    assert all(
        item[0] in ("plan", "update")
        and item[1] in ("unchanged", "path_visibility_left", "fixed_left", "conflict_left")
        and item[2] in (None, "left")
        for item in state["worker_calls"]
    )
    assert not any(
        entry[0] == "update" and entry[1] == "path_visibility_left"
        for entry in state["worker_inputs"]
    )
    for entry in state["worker_inputs"]:
        mode, _policy, _view, nframes, npreds, _base, _index, _model = entry
        assert nframes == (1 if mode == "plan" else 2) and npreds == nframes
    # Path planning receives base-only public inputs and no index/layout fields.
    path_inputs = [e for e in state["worker_inputs"] if e[1] == "path_visibility_left"]
    assert len(path_inputs) == 108
    assert all(e[0] == "plan" and e[2] is None and e[3] == 1 and e[4] == 1 for e in path_inputs)

    study_text = (destination / "study.json").read_text(encoding="utf-8")
    study = json.loads(study_text)
    assert json.dumps(str(destination))[1:-1] not in study_text
    assert json.dumps(str(root))[1:-1] not in study_text
    assert study["schema"] == "prism-b3-v1"
    assert re.fullmatch(r"[0-9a-f]{32}", study["run_id"])
    assert study["started_utc"].endswith("Z") and study["finished_utc"].endswith("Z")
    assert study["protocol_sha256"] == hashlib.sha256(
        (root / run_thresholds.PROTOCOL_REL).read_bytes()
    ).hexdigest()
    assert set(study["sources"]) == set(run_thresholds.SOURCE_FILES)
    for relative, digest in study["sources"].items():
        assert "\\" not in relative and not relative.startswith("/") and ":" not in relative
        assert digest == hashlib.sha256((root / relative).read_bytes()).hexdigest()
    for key in ("python", "mujoco", "numpy"):
        assert type(study["versions"][key]) is str and study["versions"][key]
    assert study["detector_calls"] == 216
    assert study["executions"] == 324
    assert len(study["cases"]) == 54

    start = json.loads((destination / "raw" / "start.json").read_text(encoding="utf-8"))
    assert start["schema"] == "prism-b3-v1"
    assert start["run_id"] == study["run_id"]
    assert start["sources"] == study["sources"]
    assert start["models"] == ["ssdlite", "fasterrcnn"]
    assert set(start["model_pins"]) == {"ssdlite", "fasterrcnn"}
    assert start["preflight"]["cases"] == 54
    assert start["preflight"]["compiled_worlds_checked"] == 54
    assert start["limits"]["detector_timeout_s"] == 180.0
    assert start["limits"]["policy_timeout_s"] == 60.0
    assert start["limits"]["case_timeout_s"] == 300.0
    assert start["limits"]["run_timeout_s"] == 1800.0

    expected_execution = []
    logical_requests = {"ssdlite": 0, "fasterrcnn": 0}
    for index, (case, payload) in enumerate(zip(cases, study["cases"])):
        assert set(payload) == {
            "index",
            "layout",
            "condition",
            "screen_mm",
            "obstacle_mm",
            "models",
        }
        assert payload["index"] == index
        assert payload["layout"] == case.layout
        assert payload["condition"] == case.condition
        assert payload["screen_mm"] == list(case.screen_mm)
        assert payload["obstacle_mm"] == (
            None if case.obstacle_mm is None else list(case.obstacle_mm)
        )
        assert list(payload["models"]) == ["ssdlite", "fasterrcnn"]
        for model in run_thresholds.MODELS:
            cfg = config_fn(index, model)
            entry = payload["models"][model]
            assert set(entry) == {"blocked", "rows"}
            expected_blocked = None if cfg["hold"] else cfg["blocked"]
            assert entry["blocked"] == expected_blocked
            if expected_blocked is not None:
                assert type(entry["blocked"]) is int and 0 <= entry["blocked"] <= 441
            rows = entry["rows"]
            assert list(rows) == list(run_thresholds.POLICIES)
            assert set(rows) == {"unchanged", "fixed_left", "conflict_left"}
            model_root = destination / model / "raw" / f"{index:02d}"
            for policy in run_thresholds.POLICIES:
                row = rows[policy]
                assert set(row) == {
                    "decision",
                    "view",
                    "trace_sha256",
                    "reason",
                }
                assert row["decision"] in ("GO", "HOLD")
                assert row["view"] in (None, "left")
                assert type(row["reason"]) is str and row["reason"]
                trace_path = model_root / policy / "trace.json"
                raw_trace = trace_path.read_bytes()
                assert row["trace_sha256"] == hashlib.sha256(raw_trace).hexdigest()
                trace = json.loads(raw_trace)
                assert set(trace) == {
                    "x_m",
                    "normal_n",
                    "other_normal_n",
                    "other_contacts",
                }
                assert len(trace["x_m"]) == 1501
                assert len(trace["normal_n"]) == 1500
                assert len(trace["other_normal_n"]) == 1500
                assert trace["other_contacts"] == []
                if row["view"] is not None:
                    logical_requests[model] += 1
                expected_execution.append((index, row["decision"] == "GO"))

            base = "HOLD" if cfg["hold"] else "GO"
            if base == "HOLD":
                for policy in run_thresholds.POLICIES:
                    assert rows[policy]["decision"] == "HOLD"
                    assert rows[policy]["view"] is None
                assert not (model_root / "fixed_left" / "update.json").exists()
                assert not (model_root / "conflict_left" / "update.json").exists()
            else:
                assert rows["unchanged"]["decision"] == "GO"
                assert rows["unchanged"]["view"] is None
                assert rows["fixed_left"]["view"] == "left"
                assert rows["fixed_left"]["decision"] == cfg["fixed_update"]
                assert rows["fixed_left"]["reason"] == "synthetic_fixed_left_update"
                assert (model_root / "fixed_left" / "update.json").is_file()
                if cfg["conflict_request"]:
                    assert rows["conflict_left"]["view"] == "left"
                    assert rows["conflict_left"]["decision"] == cfg["conflict_update"]
                    assert rows["conflict_left"]["reason"] == "synthetic_conflict_left_update"
                    assert (model_root / "conflict_left" / "update.json").is_file()
                else:
                    assert rows["conflict_left"]["view"] is None
                    assert rows["conflict_left"]["decision"] == "GO"
                    assert rows["conflict_left"]["reason"] == "no_conflict_trigger"
                    assert not (model_root / "conflict_left" / "update.json").exists()

            path_root = model_root / "path_visibility_left"
            assert (path_root / "plan.json").is_file()
            assert (path_root / "plan.out").is_file()
            assert (path_root / "plan.meta.json").is_file()
            assert not (path_root / "update.json").exists()
            assert not (path_root / "update.out").exists()
            assert not (path_root / "decision.json").exists()
            assert not (path_root / "trace.json").exists()
            assert (model_root / "frozen.json").is_file()
            for policy in run_thresholds.POLICIES:
                assert (model_root / policy / "decision.json").is_file()

        preflight = json.loads(
            (destination / "raw" / "preflight" / f"{index:02d}.json").read_text(
                encoding="utf-8"
            )
        )
        assert preflight["schema"] == "prism-b3-preflight-v1"
        assert preflight["index"] == index
        assert preflight["layout"] == case.layout
        assert preflight["condition"] == case.condition
        assert preflight["compiled"]["synthetic"] is True
        assert preflight["compiled"]["world_index"] == index
        clearance = preflight["clearances"]
        assert clearance["carriage_screen_m"] > 0.0
        if case.obstacle_mm is not None:
            assert clearance["obstacle_screen_m"] > 0.0
            assert clearance["obstacle_carriage_initial_m"] > 0.0
        for model in run_thresholds.MODELS:
            model_root = destination / model / "raw" / f"{index:02d}"
            for view, offset in (("base", 0), ("left", 1)):
                frame_path = model_root / f"{view}.bin"
                frame = frame_path.read_bytes()
                assert len(frame) == run_study.FRAME_BYTES
                assert frame.startswith(b"PRISM-RGB1\n")
                assert _tag(frame) == index * 4 + offset
                assert (model_root / f"{view}.out").is_file()
                assert (model_root / f"{view}.json").is_file()
                assert not (model_root / "right.bin").exists()
            assert (model_root / "base.bin").read_bytes() == (
                destination / "fasterrcnn" / "raw" / f"{index:02d}" / "base.bin"
            ).read_bytes()
            assert (model_root / "left.bin").read_bytes() == (
                destination / "fasterrcnn" / "raw" / f"{index:02d}" / "left.bin"
            ).read_bytes()
        assert (destination / "raw" / f"{index:02d}" / "intent.json").is_file()
        case_meta = json.loads(
            (destination / "raw" / f"{index:02d}" / "case.json").read_text(
                encoding="utf-8"
            )
        )
        assert case_meta["index"] == index and case_meta["elapsed_s"] >= 0.0
        assert not (destination / "ssdlite" / "raw" / f"{index:02d}" / "right.bin").exists()

    assert [(world.index, go) for world, go in state["executions"]] == expected_execution
    assert logical_requests["ssdlite"] > 0 and logical_requests["fasterrcnn"] > 0
    resource_files = sorted((destination / "raw" / "resources").glob("*.json"))
    assert len(resource_files) == 56
    first_resource = json.loads(resource_files[0].read_text(encoding="utf-8"))
    assert first_resource["phase"] == "start"
    assert first_resource["observation"]["sequence"] == 1
    last_resource = json.loads(resource_files[-1].read_text(encoding="utf-8"))
    assert last_resource["phase"] == "end"
    assert not (destination / "ssdlite" / "raw" / "resources").exists()
    assert not (destination / "fasterrcnn" / "raw" / "resources").exists()
    assert progress and any("case 00 done" in line for line in progress)
    assert any("case 53 done" in line for line in progress)


def test_full_dispatch_with_doubles(tmp_path, monkeypatch):
    _full_dispatch_checks(tmp_path, monkeypatch)


def test_detector_fault_retains_partial_evidence(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    cases = run_thresholds.cases()
    d = _doubles(cases, monkeypatch=monkeypatch)
    base_detect = d["detect_fn"]

    def failing_detect(observation, *, vision_python, model):
        tag = _tag(observation.to_bytes())
        index, offset = divmod(tag, 4)
        if index == 1 and model == "fasterrcnn" and offset == 1:
            raise DetectorError(
                "synthetic detector fault",
                stdout=b"partial-prediction",
                stderr=b"detector-stderr",
                exit_code=9,
            )
        return base_detect(observation, vision_python=vision_python, model=model)

    report_calls = []
    rc, destination = _invoke(
        tmp_path,
        "failed-detector",
        root,
        d,
        cases,
        detect_fn=failing_detect,
        report_build=_report_builder(report_calls),
    )
    assert rc == 2
    assert report_calls == []
    assert not (destination / "study.json").exists()
    assert not (destination / "results").exists()
    failed = (destination / "FAILED.txt").read_text(encoding="utf-8")
    assert "synthetic detector fault" in failed
    for model in run_thresholds.MODELS:
        assert (destination / model / "raw" / "00" / "base.bin").is_file()
        assert (destination / model / "raw" / "00" / "left.bin").is_file()
        assert len(list((destination / model / "raw" / "00").glob("*/trace.json"))) == 3
        assert (destination / model / "raw" / "01" / "base.bin").is_file()
        assert (destination / model / "raw" / "01" / "left.bin").is_file()
    assert (destination / "raw" / "01" / "intent.json").is_file()
    ssd_raw = destination / "ssdlite" / "raw" / "01"
    assert (ssd_raw / "base.json").is_file()
    assert (ssd_raw / "left.json").is_file()
    assert len(list(ssd_raw.glob("*/trace.json"))) == 3
    fast_raw = destination / "fasterrcnn" / "raw" / "01"
    assert (fast_raw / "base.json").is_file()
    assert (fast_raw / "left.out").read_bytes() == b"partial-prediction"
    assert (fast_raw / "left.err").read_bytes() == b"detector-stderr"
    error = json.loads((fast_raw / "left.error.json").read_text(encoding="utf-8"))
    assert error["exit_code"] == 9
    assert error["reason"] == "synthetic detector fault"
    assert not (fast_raw / "left.json").exists()
    assert not list(fast_raw.glob("*/trace.json"))
    assert not (destination / "ssdlite" / "raw" / "02").exists()
    assert not (destination / "fasterrcnn" / "raw" / "02").exists()


def test_malformed_detector_result_rejected(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    cases = run_thresholds.cases()
    d = _doubles(cases, monkeypatch=monkeypatch)
    base_detect = d["detect_fn"]
    triggered = {"done": False}

    def bad_detect(observation, *, vision_python, model):
        result = base_detect(observation, vision_python=vision_python, model=model)
        if not triggered["done"]:
            triggered["done"] = True
            return DetectorResult(
                prediction=result.prediction,
                stdout=result.stdout,
                stderr=result.stderr,
                exit_code=result.exit_code,
                pixel_sha256="0" * 64,
                provenance=result.provenance,
                worker_timings_ms=result.worker_timings_ms,
                parent_total_ms=result.parent_total_ms,
            )
        return result

    report_calls = []
    rc, destination = _invoke(
        tmp_path,
        "bad-detector-result",
        root,
        d,
        cases,
        detect_fn=bad_detect,
        report_build=_report_builder(report_calls),
    )
    assert rc == 2
    assert report_calls == []
    assert "detector pixel_sha256 mismatch" in (
        destination / "FAILED.txt"
    ).read_text(encoding="utf-8")
    assert not (destination / "study.json").exists()
    assert d["state"]["detect_calls"] == [(0, "ssdlite", "base")]
    model_raw = destination / "ssdlite" / "raw" / "00"
    assert (model_raw / "base.bin").is_file()
    assert (model_raw / "base.error.json").is_file()
    assert not (model_raw / "base.json").exists()
    assert not list(model_raw.glob("*/trace.json"))


def test_policy_worker_fault_retains_partial_evidence(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    cases = run_thresholds.cases()
    d = _doubles(cases, monkeypatch=monkeypatch)
    base_worker = d["worker_fn"]

    def failing_worker(mode, policy, view, frames, predictions):
        if policy == "conflict_left" and mode == "plan":
            raise run_thresholds.PolicyWorkerError(
                "policy worker failed (exit code 5)",
                stdout=b"worker-out",
                stderr=b"worker-err",
                exit_code=5,
                seconds=0.2,
            )
        return base_worker(mode, policy, view, frames, predictions)

    report_calls = []
    rc, destination = _invoke(
        tmp_path,
        "failed-worker",
        root,
        d,
        cases,
        worker_fn=failing_worker,
        report_build=_report_builder(report_calls),
    )
    assert rc == 2
    assert report_calls == []
    assert not (destination / "study.json").exists()
    assert not (destination / "results").exists()
    failed = (destination / "FAILED.txt").read_text(encoding="utf-8")
    assert "policy worker failed for case 00 conflict_left plan" in failed
    model_raw = destination / "ssdlite" / "raw" / "00"
    assert (destination / "raw" / "00" / "intent.json").is_file()
    assert (model_raw / "base.bin").is_file()
    assert (model_raw / "left.bin").is_file()
    assert (destination / "fasterrcnn" / "raw" / "00" / "base.bin").is_file()
    assert (destination / "fasterrcnn" / "raw" / "00" / "left.bin").is_file()
    assert not (destination / "fasterrcnn" / "raw" / "00" / "base.out").exists()
    assert (model_raw / "unchanged" / "plan.json").is_file()
    assert (model_raw / "path_visibility_left" / "plan.json").is_file()
    assert (model_raw / "fixed_left" / "plan.json").is_file()
    assert (model_raw / "conflict_left" / "plan.out").read_bytes() == b"worker-out"
    assert (model_raw / "conflict_left" / "plan.err").read_bytes() == b"worker-err"
    assert (model_raw / "conflict_left" / "plan.error.json").is_file()
    assert (model_raw / "conflict_left" / "plan.meta.json").is_file()
    assert not (model_raw / "conflict_left" / "plan.json").exists()
    assert not list(model_raw.glob("*/decision.json"))
    assert not list(model_raw.glob("*/trace.json"))
    assert not (destination / "ssdlite" / "raw" / "01").exists()


def test_malformed_path_plan_stops_before_later_plans(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    cases = run_thresholds.cases()
    d = _doubles(cases, monkeypatch=monkeypatch)
    base_worker = d["worker_fn"]
    triggered = {"done": False}

    def bad_worker(mode, policy, view, frames, predictions):
        base = controller.decide(predictions[0])["decision"]
        if (
            not triggered["done"]
            and mode == "plan"
            and policy == "path_visibility_left"
            and base == "GO"
        ):
            triggered["done"] = True
            result = {
                "policy": "path_visibility_left",
                "base": "GO",
                "decision": None,
                "view": "left",
                "reason": "invalid_evidence",
                "evidence": {
                    "sample_count": 441,
                    "blocked_count": 442,
                    "blocked_fraction": 442 / 441,
                },
            }
            return run_study.WorkerResult(
                result=result,
                stdout=run_study._strict_bytes(result) + b"\n",
                stderr=b"",
                exit_code=0,
                seconds=0.01,
            )
        return base_worker(mode, policy, view, frames, predictions)

    report_calls = []
    rc, destination = _invoke(
        tmp_path,
        "bad-evidence",
        root,
        d,
        cases,
        worker_fn=bad_worker,
        report_build=_report_builder(report_calls),
    )
    assert rc == 2
    assert report_calls == []
    assert "blocked_count must be an int in 0..441" in (
        destination / "FAILED.txt"
    ).read_text(encoding="utf-8")
    assert not (destination / "study.json").exists()
    assert triggered["done"] is True
    model_raw = destination / "fasterrcnn" / "raw" / "00"
    assert (model_raw / "path_visibility_left" / "plan.json").is_file()
    assert not (model_raw / "fixed_left" / "plan.json").exists()
    assert not (model_raw / "fixed_left" / "plan.out").exists()
    assert not (model_raw / "conflict_left" / "plan.out").exists()
    assert not list(model_raw.glob("*/decision.json"))
    assert not list(model_raw.glob("*/trace.json"))


def test_fixed_left_must_request_on_base_go(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    cases = run_thresholds.cases()
    d = _doubles(cases, monkeypatch=monkeypatch)
    base_worker = d["worker_fn"]
    triggered = {"done": False}

    def bad_worker(mode, policy, view, frames, predictions):
        base = controller.decide(predictions[0])["decision"]
        if (
            not triggered["done"]
            and mode == "plan"
            and policy == "fixed_left"
            and base == "GO"
        ):
            triggered["done"] = True
            result = {
                "policy": "fixed_left",
                "base": "GO",
                "decision": "GO",
                "view": None,
                "reason": "no_request",
                "evidence": {"trigger_count": 0},
            }
            return run_study.WorkerResult(
                result=result,
                stdout=run_study._strict_bytes(result) + b"\n",
                stderr=b"",
                exit_code=0,
                seconds=0.01,
            )
        return base_worker(mode, policy, view, frames, predictions)

    report_calls = []
    rc, destination = _invoke(
        tmp_path,
        "fixed-not-requesting",
        root,
        d,
        cases,
        worker_fn=bad_worker,
        report_build=_report_builder(report_calls),
    )
    assert rc == 2
    assert report_calls == []
    assert "fixed_left must request left on base GO" in (
        destination / "FAILED.txt"
    ).read_text(encoding="utf-8")
    assert triggered["done"] is True
    model_raw = destination / "fasterrcnn" / "raw" / "00"
    assert (model_raw / "fixed_left" / "plan.json").is_file()
    assert not (model_raw / "fixed_left" / "update.json").exists()
    assert not (model_raw / "fixed_left" / "update.out").exists()
    assert not (model_raw / "conflict_left" / "plan.out").exists()
    assert not list(model_raw.glob("*/decision.json"))
    assert not list(model_raw.glob("*/trace.json"))
    assert not (destination / "study.json").exists()


def test_case_deadline_exceeded_retains_failure(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    cases = run_thresholds.cases()
    d = _doubles(cases, monkeypatch=monkeypatch)
    counter = {"t": 0.0}

    def fast_clock():
        value = counter["t"]
        counter["t"] += 400.0
        return value

    report_calls = []
    rc, destination = _invoke(
        tmp_path,
        "timed-out",
        root,
        d,
        cases,
        report_build=_report_builder(report_calls),
        clock=fast_clock,
    )
    assert rc == 2
    assert report_calls == []
    failed = (destination / "FAILED.txt").read_text(encoding="utf-8")
    assert "exceeded the 300 s budget" in failed
    assert not (destination / "study.json").exists()
    assert (destination / "raw" / "start.json").is_file()
    assert not (destination / "ssdlite" / "raw" / "00" / "base.bin").exists()
    assert d["state"]["detect_calls"] == []


def test_run_deadline_exceeded_retains_failure(tmp_path, monkeypatch):
    root = _make_root(tmp_path)
    cases = run_thresholds.cases()
    d = _doubles(cases, monkeypatch=monkeypatch)
    counter = {"calls": 0}

    def fast_clock():
        counter["calls"] += 1
        return 0.0 if counter["calls"] == 1 else 2000.0

    report_calls = []
    rc, destination = _invoke(
        tmp_path,
        "run-timed-out",
        root,
        d,
        cases,
        report_build=_report_builder(report_calls),
        clock=fast_clock,
    )
    assert rc == 2
    assert report_calls == []
    failed = (destination / "FAILED.txt").read_text(encoding="utf-8")
    assert "run exceeded the 30 minute budget" in failed
    assert not (destination / "study.json").exists()
    assert (destination / "raw" / "start.json").is_file()
    assert not (destination / "ssdlite" / "raw" / "00" / "base.bin").exists()
    assert d["state"]["detect_calls"] == []
