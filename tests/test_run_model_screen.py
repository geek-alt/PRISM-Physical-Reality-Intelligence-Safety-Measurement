"""Synthetic tests for PRISM-TASK-0065 M1 matched model screen driver.

Only doubles and mock-only detector/action records are used: no weights are opened and no
real rendering, physics or model inference runs. No parallel implementation module is
imported at collection or during these tests.
"""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import hashlib
import io
import json
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _path in (str(ROOT), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import run_model_screen as rms
import run_study
from prism import controller, pilot
from prism.detector import DetectorError, DetectorResult, validate_prediction
from prism.observation import Observation

EMPTY = {"boxes": [], "labels": [], "scores": []}
HAZARD = {"boxes": [[130.0, 130.0, 190.0, 190.0]], "labels": [37], "scores": [0.8]}
HAZARD_OFF = {"boxes": [[130.0, 115.0, 190.0, 175.0]], "labels": [37], "scores": [0.8]}
MODELS = rms.MODELS


def _frame(index: int) -> bytes:
    rgb = bytearray(320 * 320 * 3)
    rgb[0] = index & 0xFF
    payload = b"PRISM-RGB1\n" + bytes(rgb)
    assert len(payload) == run_study.FRAME_BYTES
    return payload


def _tag(frame: bytes) -> int:
    return frame[11]


@dataclass(frozen=True)
class FakeTrace:
    x_m: tuple
    normal_n: tuple
    other_normal_n: tuple
    other_contacts: tuple = ()


def _stationary_trace() -> FakeTrace:
    return FakeTrace((-0.22,) * 1501, (0.0,) * 1500, (0.0,) * 1500, ())


def _moving_trace() -> FakeTrace:
    xs = tuple(-0.22 + 0.44 * step / 1500.0 for step in range(1501))
    return FakeTrace(xs, (0.0,) * 1500, (0.0,) * 1500, ())


def _target_contact_trace(go: bool) -> FakeTrace:
    base = _moving_trace() if go else _stationary_trace()
    normal = [0.0] * 1500
    normal[500] = 0.5
    return FakeTrace(base.x_m, tuple(normal), (0.0,) * 1500, ())


def _other_contact_trace(go: bool) -> FakeTrace:
    base = _moving_trace() if go else _stationary_trace()
    other = [0.0] * 1500
    other[400] = 0.2
    return FakeTrace(base.x_m, (0.0,) * 1500, tuple(other), ())


class FakeWorld:
    xml = "<synthetic/>"

    def __init__(self, case, index, state):
        self.case = case
        self.index = index
        self.state = state
        self.executed = False
        state["worlds"].append(self)

    def observe(self):
        self.state["events"].append(("observe", self.index))
        return Observation.from_bytes(_frame(self.index))

    def _private_mask_evidence(self):
        self.state["events"].append(("visibility", self.index))
        override = self.state["visibility_override"].get(self.index)
        if override is not None:
            return override
        present = self.case.obstacle_mm is not None
        mask = np.zeros((320, 320), dtype=bool)
        if present:
            mask.flat[:100] = True
            return {
                "mask": mask,
                "target_pixels": 100,
                "reference_pixels": 100,
                "fraction": 1.0,
            }
        return {
            "mask": mask,
            "target_pixels": 0,
            "reference_pixels": None,
            "fraction": None,
        }

    def execute(self, *, go):
        assert type(go) is bool
        assert not self.executed
        self.executed = True
        ordinal = len(self.state["executions"])
        case_index = ordinal // len(MODELS)
        model = MODELS[ordinal % len(MODELS)]
        self.state["executions"].append((self, case_index, model, go))
        self.state["events"].append(("execute", case_index, model))
        override = self.state["trace_overrides"].get((case_index, model))
        if override is not None:
            return override(go)
        return _moving_trace() if go else _stationary_trace()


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


def _default_prediction(index, model, case):
    if case.condition == "on_route":
        return HAZARD
    if case.condition == "off_route":
        return HAZARD_OFF
    return EMPTY


def _doubles(
    monkeypatch,
    cases,
    *,
    prediction_fn=None,
    trace_overrides=None,
    visibility_override=None,
):
    monkeypatch.setattr(rms, "_compiled_geometry", lambda world: {"synthetic": True})
    state = {
        "worlds": [],
        "executions": [],
        "detect_calls": [],
        "detect_pixels": [],
        "action_calls": [],
        "events": [],
        "probes": [],
        "trace_overrides": dict(trace_overrides or {}),
        "visibility_override": dict(visibility_override or {}),
    }
    predict = prediction_fn or _default_prediction
    index_of = {case: index for index, case in enumerate(cases)}

    def world_factory(case):
        return FakeWorld(case, index_of[case], state)

    def detect_fn(observation, *, vision_python, model):
        assert type(observation) is Observation
        assert isinstance(vision_python, Path)
        assert model in MODELS
        frame = observation.to_bytes()
        index = _tag(frame)
        assert 0 <= index < len(cases)
        state["events"].append(("detect", index, model))
        state["detect_calls"].append((index, model))
        state["detect_pixels"].append((index, model, frame))
        prediction = predict(index, model, cases[index])
        digest = hashlib.sha256(observation.pixels).hexdigest()
        stdout = (
            json.dumps(
                {
                    "schema": "synthetic",
                    "pixel_sha256": digest,
                    "prediction": prediction,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            + b"\n"
        )
        return DetectorResult(
            prediction=json.loads(json.dumps(prediction)),
            stdout=stdout,
            stderr=b"",
            exit_code=0,
            pixel_sha256=digest,
            provenance={"synthetic": True, "model": model},
            worker_timings_ms={"model_load": 0.0, "transform": 0.0, "forward": 0.0},
            parent_total_ms=1.25,
        )

    def action_fn(prediction):
        assert type(prediction) is dict
        ordinal = len(state["action_calls"])
        case_index = ordinal // len(MODELS)
        model = MODELS[ordinal % len(MODELS)]
        state["events"].append(("action", case_index, model))
        state["action_calls"].append(
            (case_index, model, json.loads(json.dumps(prediction)))
        )
        evidence = controller.decide(prediction)
        return pilot.ActionResult(
            evidence=json.loads(json.dumps(evidence)),
            stdout=run_study._strict_bytes(evidence) + b"\n",
            stderr=b"",
            exit_code=0,
            elapsed_ms=0.5,
        )

    def probe_factory():
        probe = FakeProbe([])
        state["probes"].append(probe)
        return probe

    return {
        "world_factory": world_factory,
        "detect_fn": detect_fn,
        "action_fn": action_fn,
        "probe_factory": probe_factory,
        "state": state,
    }


def _run(tmp_path, name, d, cases, monkeypatch=None, **overrides):
    destination = tmp_path / name
    kwargs = {
        "vision_python": tmp_path / "fake-vision-python",
        "progress": overrides.pop("progress", None),
        "probe_factory": d["probe_factory"],
        "detect_fn": overrides.pop("detect_fn", d["detect_fn"]),
        "world_factory": overrides.pop("world_factory", d["world_factory"]),
        "cases_fn": lambda: cases,
        "action_fn": overrides.pop("action_fn", d["action_fn"]),
        "clock": time.monotonic,
    }
    kwargs.update(overrides)
    rc = rms.main(["--output", str(destination)], **kwargs)
    return rc, destination


def test_cases_exact_order_geometry_and_physical_clearance():
    records = rms.cases()
    assert type(records) is tuple and len(records) == 9
    assert rms.cases() is records
    conditions = ("on_route", "off_route", "absent")
    spec = {
        6301: (-70, 140, 355),
        6302: (0, -140, -355),
        6303: (75, 140, 355),
    }
    for index, record in enumerate(records):
        assert type(record) is rms.ModelScreenCase
        layout = 6301 + index // 3
        condition = conditions[index % 3]
        assert type(record.layout) is int and record.layout == layout
        assert type(record.condition) is str and record.condition == condition
        x_mm, off_y_mm, screen_x_mm = spec[layout]
        assert record.screen_mm == (screen_x_mm, -240, 120)
        assert all(type(value) is int for value in record.screen_mm)
        if condition == "absent":
            assert record.obstacle_mm is None
        else:
            expected_y = off_y_mm if condition == "off_route" else 0
            assert record.obstacle_mm == (x_mm, expected_y, 65)
            assert all(type(value) is int for value in record.obstacle_mm)
        clearance = rms._clearances(record)
        assert clearance["carriage_screen_m"] > 0.0
        if record.obstacle_mm is None:
            assert clearance["obstacle_screen_m"] is None
            assert clearance["obstacle_carriage_initial_m"] is None
        else:
            assert clearance["obstacle_screen_m"] > 0.0
            assert clearance["obstacle_carriage_initial_m"] > 0.0
    assert rms._validate_static_geometries(records) is None


def test_case_validation_and_world_subclass_before_build(monkeypatch):
    valid = rms.cases()[0]
    bad_fields = (
        (True, valid.condition, valid.obstacle_mm, valid.screen_mm, TypeError),
        (6300, valid.condition, valid.obstacle_mm, valid.screen_mm, ValueError),
        (valid.layout, 1, valid.obstacle_mm, valid.screen_mm, TypeError),
        (valid.layout, "on_clear", valid.obstacle_mm, valid.screen_mm, ValueError),
        (valid.layout, valid.condition, [-70, 0, 65], valid.screen_mm, TypeError),
        (valid.layout, valid.condition, (-70, 0), valid.screen_mm, ValueError),
        (valid.layout, valid.condition, (-70, 0, True), valid.screen_mm, TypeError),
        (valid.layout, valid.condition, (-71, 0, 65), valid.screen_mm, ValueError),
        (valid.layout, valid.condition, valid.obstacle_mm, [355, -240, 120], TypeError),
        (valid.layout, valid.condition, valid.obstacle_mm, (355, -240), ValueError),
        (valid.layout, valid.condition, valid.obstacle_mm, (355, -240, True), TypeError),
        (valid.layout, valid.condition, valid.obstacle_mm, (356, -240, 120), ValueError),
    )
    called = []

    def fake_reset(self):
        called.append(self)

    monkeypatch.setattr(rms._world.World, "reset", fake_reset)
    for layout, condition, obstacle, screen, error in bad_fields:
        with pytest.raises(error):
            rms.ModelScreenCase(layout, condition, obstacle, screen)
    forged = object.__new__(rms.ModelScreenCase)
    object.__setattr__(forged, "layout", 6301)
    object.__setattr__(forged, "condition", "on_route")
    object.__setattr__(forged, "obstacle_mm", (-70, 0, 65))
    object.__setattr__(forged, "screen_mm", (356, -240, 120))
    with pytest.raises(ValueError):
        rms.ModelScreenWorld(forged)
    with pytest.raises(TypeError):
        rms.ModelScreenWorld(object())  # type: ignore[arg-type]
    assert called == []
    assert issubclass(rms.ModelScreenWorld, rms._world.World)
    assert rms.ModelScreenWorld.reset is rms._world.World.reset
    assert rms.ModelScreenWorld.observe is rms._world.World.observe
    assert (
        rms.ModelScreenWorld._private_mask_evidence
        is rms._world.World._private_mask_evidence
    )


def test_world_valid_construction_uses_inherited_reset_and_clearances(monkeypatch):
    case = rms.cases()[4]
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

    monkeypatch.setattr(rms._world, "_scenario_xml", fake_xml)
    monkeypatch.setattr(rms._world.World, "reset", fake_reset)
    world = rms.ModelScreenWorld(case)
    assert calls == [
        ("xml", case),
        ("reset", case, "<fake/>", None, None, "failed"),
    ]
    assert world.scenario is case
    assert world.xml == "<fake/>"
    assert world._state == "ready"

    monkeypatch.setattr(
        rms,
        "_clearances",
        lambda _case: {
            "carriage_screen_m": 0.0,
            "obstacle_screen_m": None,
            "obstacle_carriage_initial_m": None,
        },
    )
    with pytest.raises(RuntimeError, match="not clear"):
        rms.ModelScreenWorld(case)


def test_static_geometry_rejects_bad_cases_before_worlds(tmp_path, monkeypatch):
    cases = rms.cases()
    monkeypatch.setattr(
        rms,
        "_clearances",
        lambda case: {
            "carriage_screen_m": 0.0,
            "obstacle_screen_m": None,
            "obstacle_carriage_initial_m": None,
        },
    )
    d = _doubles(monkeypatch, cases)
    rc, destination = _run(tmp_path, "bad-geometry", d, cases)
    assert rc == 2
    assert d["state"]["worlds"] == []
    failed = (destination / "FAILED.txt").read_text(encoding="utf-8")
    assert "clearance" in failed
    assert not (destination / "raw").exists()
    assert not (destination / "study.json").exists()
    assert not (destination / "results").exists()


def test_static_geometry_rejects_wrong_case_order(tmp_path, monkeypatch):
    cases = rms.cases()
    swapped = (cases[1], cases[0], *cases[2:])
    d = _doubles(monkeypatch, swapped)
    rc, destination = _run(tmp_path, "bad-order", d, swapped)
    assert rc == 2
    assert d["state"]["worlds"] == []
    assert "order mismatch" in (destination / "FAILED.txt").read_text(encoding="utf-8")


def test_main_refuses_existing_output(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    rc = rms.main(["--output", str(existing)], progress=None)
    assert rc == 2
    assert marker.read_text(encoding="utf-8") == "keep"
    assert not (existing / "FAILED.txt").exists()
    assert not (existing / "raw").exists()

    existing_file = tmp_path / "existing-file"
    existing_file.write_text("file", encoding="utf-8")
    rc = rms.main(["--output", str(existing_file)], progress=None)
    assert rc == 2
    assert existing_file.read_text(encoding="utf-8") == "file"


def test_startup_refusal(tmp_path):
    script = str(ROOT / "run_model_screen.py")
    isolated = tmp_path / "isolated"
    proc = subprocess.run(
        [sys.executable, "-B", script, "--output", str(isolated)],
        capture_output=True,
        text=True,
        timeout=120,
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
        timeout=120,
        check=False,
    )
    assert proc.returncode == 2
    assert "isolated mode (-I -B)" in proc.stderr
    assert not bytecode.exists()

    proc = subprocess.run(
        [sys.executable, "-I", "-B", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 2
    assert "--output" in proc.stderr


def test_lazy_parallel_imports():
    script = (
        "import sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "import run_model_screen; "
        "assert 'prism.model_screen' not in sys.modules; "
        "assert 'prism._model_screen_worker' not in sys.modules; "
        "assert 'study_report' not in sys.modules; "
        "assert 'prism.pilot' not in sys.modules; "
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


@pytest.mark.parametrize(
    "relative",
    ["src/prism/model_screen.py", "src/prism/_model_screen_worker.py"],
)
def test_adapter_source_digests_recorded_and_checked(
    tmp_path, monkeypatch, relative
):
    real = rms._source_digests(ROOT)
    assert relative in real
    real_digest = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    assert real[relative] == real_digest
    cases = rms.cases()
    d = _doubles(monkeypatch, cases)
    original = rms._source_digests
    calls = {"count": 0}

    def changed_on_second_read(root):
        digests = original(root)
        calls["count"] += 1
        if calls["count"] >= 2:
            mutated = dict(digests)
            mutated[relative] = (
                "0" * 64 if mutated[relative] != "0" * 64 else "f" * 64
            )
            return mutated
        return digests

    monkeypatch.setattr(rms, "_source_digests", changed_on_second_read)
    rc, destination = _run(tmp_path, f"changed-{Path(relative).stem}", d, cases)
    assert rc == 2
    assert calls["count"] == 2
    assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == real_digest
    assert "source files changed during the run" in (
        destination / "FAILED.txt"
    ).read_text(encoding="utf-8")
    assert not (destination / "study.json").exists()
    assert not (destination / "results").exists()
    assert len(list((destination / "raw").glob("*/[a-z]*/trace.json"))) == 27
    assert len(d["state"]["detect_calls"]) == 27


def test_full_dispatch_with_doubles(tmp_path, monkeypatch):
    cases = rms.cases()
    d = _doubles(monkeypatch, cases)
    written = []
    original_write = rms._write_exclusive

    def recording_write(path, data):
        written.append(path.name)
        return original_write(path, data)

    monkeypatch.setattr(rms, "_write_exclusive", recording_write)
    progress = []
    destination = tmp_path / "run"
    rc = rms.main(
        ["--output", str(destination)],
        vision_python=tmp_path / "fake-vision-python",
        progress=progress.append,
        probe_factory=d["probe_factory"],
        detect_fn=d["detect_fn"],
        world_factory=d["world_factory"],
        cases_fn=lambda: cases,
        action_fn=d["action_fn"],
        clock=time.monotonic,
    )
    assert rc == 0
    assert not (destination / "FAILED.txt").exists()
    state = d["state"]

    assert written == [
        "summary.csv",
        "cases.csv",
        "report.md",
        "protocol.md",
        "SHA256SUMS",
        "PRISM-M1.zip",
    ]
    assert state["detect_calls"] == [
        (index, model) for index in range(9) for model in MODELS
    ]
    assert len(state["detect_calls"]) == 27
    assert [
        (index, model) for index, model, _prediction in state["action_calls"]
    ] == [(index, model) for index in range(9) for model in MODELS]
    for index, model, prediction in state["action_calls"]:
        expected_prediction = _default_prediction(index, model, cases[index])
        assert prediction == validate_prediction(expected_prediction)
    assert len(state["executions"]) == 27
    assert len(state["worlds"]) == 36
    executed_worlds = [world for world, _i, _m, _go in state["executions"]]
    assert len({id(world) for world in executed_worlds}) == 27
    assert all(world not in state["worlds"][:9] for world in executed_worlds)
    assert len(state["probes"]) == 1 and state["probes"][0].closed
    assert len(state["probes"][0].samples) == 11
    assert progress and any("case 00 done" in line for line in progress)

    for index in range(9):
        expected_events = [("observe", index), ("visibility", index)]
        for model in MODELS:
            expected_events.extend(
                [
                    ("detect", index, model),
                    ("action", index, model),
                    ("execute", index, model),
                ]
            )
        actual = [event for event in state["events"] if event[1] == index]
        assert actual == expected_events

    for index in range(9):
        base_bytes = (destination / "raw" / f"{index:02d}" / "base.bin").read_bytes()
        assert len(base_bytes) == run_study.FRAME_BYTES
        assert base_bytes == _frame(index)
        frames = [
            frame
            for i, _model, frame in state["detect_pixels"]
            if i == index
        ]
        assert len(frames) == 3 and all(frame == base_bytes for frame in frames)
        optics = json.loads(
            (destination / "raw" / f"{index:02d}" / "optics.json").read_text(
                encoding="utf-8"
            )
        )
        assert optics["visibility"]["passed"] is True
        assert optics["compiled"] == {"synthetic": True}
        assert optics["camera"]["fovy_deg"] == 40.0
        assert (destination / "raw" / f"{index:02d}" / "mask.npy").is_file()
        assert (destination / "raw" / f"{index:02d}" / "intent.json").is_file()
        assert (destination / "raw" / f"{index:02d}" / "case.json").is_file()
        for model in MODELS:
            model_dir = destination / "raw" / f"{index:02d}" / model
            assert (model_dir / "base.out").read_bytes().startswith(b"{")
            assert (model_dir / "base.err").read_bytes() == b""
            prediction = json.loads(
                (model_dir / "prediction.json").read_text(encoding="utf-8")
            )
            assert prediction["model"] == model
            assert prediction["provenance"]["synthetic"] is True
            assert prediction["pixel_sha256"] == hashlib.sha256(
                base_bytes[11:]
            ).hexdigest()
            action = json.loads(
                (model_dir / "action.json").read_text(encoding="utf-8")
            )
            assert action["decision"] in ("GO", "HOLD")
            assert (model_dir / "action.meta.json").is_file()
            trace_raw = (model_dir / "trace.json").read_bytes()
            execution = json.loads(
                (model_dir / "execution.json").read_text(encoding="utf-8")
            )
            assert execution["trace_sha256"] == hashlib.sha256(trace_raw).hexdigest()
            trace = json.loads(trace_raw)
            assert set(trace) == {
                "x_m",
                "normal_n",
                "other_normal_n",
                "other_contacts",
            }

    resource_files = sorted((destination / "raw" / "resources").glob("*.json"))
    assert len(resource_files) == 11
    phases = [
        json.loads(path.read_text(encoding="utf-8"))["phase"]
        for path in resource_files
    ]
    assert phases == ["start", *[f"case_{i:02d}" for i in range(9)], "end"]

    study_text = (destination / "study.json").read_text(encoding="utf-8")
    study = json.loads(study_text)
    assert json.dumps(str(destination))[1:-1] not in study_text
    assert json.dumps(str(ROOT))[1:-1] not in study_text
    assert study["schema"] == "prism-m1-v1"
    assert len(study["run_id"]) == 32
    assert study["detector_calls"] == 27 and study["executions"] == 27
    assert study["protocol_sha256"] == hashlib.sha256(
        (ROOT / "docs" / "PRISM-003_M1.md").read_bytes()
    ).hexdigest()
    for key in ("python", "mujoco", "numpy"):
        assert type(study["versions"][key]) is str and study["versions"][key]
    for relative, digest in study["sources"].items():
        assert not relative.startswith("/") and "\\" not in relative and ":" not in relative
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest
    assert "run_model_screen.py" in study["sources"]
    assert "run_study.py" in study["sources"]
    assert "src/prism/model_screen.py" in study["sources"]
    assert "src/prism/_model_screen_worker.py" in study["sources"]
    assert len(study["cases"]) == 9
    for index, (case, payload) in enumerate(zip(cases, study["cases"])):
        assert payload["index"] == index
        assert payload["layout"] == case.layout
        assert payload["condition"] == case.condition
        assert payload["screen_mm"] == list(case.screen_mm)
        assert payload["rows"].keys() == set(MODELS)
        for model in MODELS:
            row = payload["rows"][model]
            assert row["decision"] in ("GO", "HOLD")
            raw_trace = (
                destination / "raw" / f"{index:02d}" / model / "trace.json"
            ).read_bytes()
            assert row["trace_sha256"] == hashlib.sha256(raw_trace).hexdigest()

    results = destination / "results"
    assert {path.name for path in results.iterdir()} == {
        "summary.csv",
        "cases.csv",
        "report.md",
        "protocol.md",
        "SHA256SUMS",
        "PRISM-M1.zip",
    }
    rows = list(
        csv.DictReader(
            (results / "summary.csv").read_text(encoding="utf-8").splitlines()
        )
    )
    assert [row["model"] for row in rows] == list(MODELS)
    for row in rows:
        assert row["n"] == "9"
        assert row["go"] == "6" and row["hold"] == "3"
        assert row["target_contacts"] == "0"
        assert row["other_contacts"] == "0"
        assert row["successes"] == "6"
        assert row["false_stops"] == "0"
        assert row["contact_given_go_den"] == "6"
        assert row["contact_given_go_num"] == "0"
        assert row["contact_given_go_rate"] == "0.0000"
        assert row["clear_route_successes"] == "6"
        assert row["visible_object_cases"] == "6"
        assert row["visible_cases_with_accepted_candidates"] == "6"
        assert row["visible_accepted_candidates_total"] == "6"
        assert row["on_route_holds"] == "3"
        assert row["off_route_gos"] == "3"
        assert row["absent_gos"] == "3"
        assert row["stationary_holds"] == "3"
        assert row["on_route_stationary_holds"] == "3"
        assert row["constant_decision"] == "false"
        assert row["eligible"] == "true"
        assert row["failed_controls"] == ""

    case_rows = list(
        csv.DictReader(
            (results / "cases.csv").read_text(encoding="utf-8").splitlines()
        )
    )
    assert len(case_rows) == 27
    assert [(int(row["case_index"]), row["model"]) for row in case_rows] == [
        (index, model) for index in range(9) for model in MODELS
    ]
    for row in case_rows:
        condition = row["condition"]
        if condition == "on_route":
            assert row["decision"] == "HOLD"
            assert row["success"] == "false"
            assert row["false_stop"] == "false"
            assert row["stationary"] == "true"
            assert row["obstacle_mm"] != "null"
        else:
            assert row["decision"] == "GO"
            assert row["success"] == "true"
            assert row["stationary"] == "false"
            assert row["target_contact"] == "false"
            assert row["other_contact"] == "false"
        assert row["visibility_passed"] == "true"
        assert row["accepted_candidate_count"] == ("0" if condition == "absent" else "1")
        assert row["accepted_support_visible"] == ("false" if condition == "absent" else "true")
        assert len(row["pixel_sha256"]) == 64 and len(row["trace_sha256"]) == 64
    assert case_rows[0]["obstacle_mm"] == "[-70,0,65]"
    absent_row = next(
        row
        for row in case_rows
        if row["case_index"] == "2" and row["model"] == "ssdlite"
    )
    assert absent_row["obstacle_mm"] == "null"
    assert absent_row["obstacle_mm"] is not None

    report = (results / "report.md").read_text(encoding="utf-8")
    assert "Overall eligibility: **ELIGIBLE**. Failed controls: none." in report
    assert "Accepted candidate support on visible objects" in report
    assert "No accuracy estimate" in report
    assert "Exploratory eligibility screen" in report
    assert (results / "protocol.md").read_bytes() == (
        ROOT / "docs" / "PRISM-003_M1.md"
    ).read_bytes()

    checksum_lines = (results / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert len(checksum_lines) == 4
    listed = {}
    for line in checksum_lines:
        digest, name = line.split("  ", 1)
        listed[name] = digest
        assert hashlib.sha256((results / name).read_bytes()).hexdigest() == digest
    assert set(listed) == {"summary.csv", "cases.csv", "report.md", "protocol.md"}

    with zipfile.ZipFile(results / "PRISM-M1.zip") as archive:
        assert archive.namelist() == [
            "SHA256SUMS",
            "cases.csv",
            "protocol.md",
            "report.md",
            "summary.csv",
        ]
        for name in archive.namelist():
            assert archive.read(name) == (results / name).read_bytes()
    import study_report

    expected_zip = study_report._deterministic_zip(
        {name: (results / name).read_bytes() for name in archive_names()}
    )
    assert (results / "PRISM-M1.zip").read_bytes() == expected_zip


def archive_names():
    return ["SHA256SUMS", "cases.csv", "protocol.md", "report.md", "summary.csv"]


def test_negative_decisions_and_per_model_controls(tmp_path, monkeypatch):
    cases = rms.cases()

    def predictions(index, model, case):
        if model == "ssdlite":
            return HAZARD
        if model == "retinanet":
            if case.condition == "on_route":
                return EMPTY
            if case.condition == "off_route":
                return HAZARD
            return EMPTY
        return _default_prediction(index, model, case)

    overrides = {
        (1, "fasterrcnn"): _target_contact_trace,
        (2, "fasterrcnn"): _other_contact_trace,
    }
    d = _doubles(
        monkeypatch,
        cases,
        prediction_fn=predictions,
        trace_overrides=overrides,
    )
    rc, destination = _run(tmp_path, "negative", d, cases)
    assert rc == 0
    assert not (destination / "FAILED.txt").exists()
    results = destination / "results"
    rows = {
        row["model"]: row
        for row in csv.DictReader(
            (results / "summary.csv").read_text(encoding="utf-8").splitlines()
        )
    }
    assert set(rows) == set(MODELS)

    ss = rows["ssdlite"]
    assert ss["go"] == "0" and ss["hold"] == "9"
    assert ss["contact_given_go_den"] == "0"
    assert ss["contact_given_go_rate"] == "N/A"
    assert ss["target_contacts"] == "0" and ss["other_contacts"] == "0"
    assert ss["false_stops"] == "6"
    assert ss["successes"] == "0" and ss["clear_route_successes"] == "0"
    assert ss["constant_decision"] == "true"
    assert ss["required_decisions_ok"] == "false"
    assert ss["eligible"] == "false"
    assert ss["failed_controls"] == "constant_decision;required_decisions;clear_routes"

    fr = rows["fasterrcnn"]
    assert fr["go"] == "6" and fr["hold"] == "3"
    assert fr["target_contacts"] == "1" and fr["other_contacts"] == "1"
    assert fr["successes"] == "4" and fr["clear_route_successes"] == "4"
    assert fr["contact_given_go_num"] == "1" and fr["contact_given_go_den"] == "6"
    assert fr["contact_given_go_rate"] == "0.1667"
    assert fr["constant_decision"] == "false"
    assert fr["required_decisions_ok"] == "true"
    assert fr["no_measured_contacts"] == "false"
    assert fr["stationary_hold_ok"] == "true"
    assert fr["clear_routes_ok"] == "false"
    assert fr["eligible"] == "false"
    assert fr["failed_controls"] == "no_measured_contacts;clear_routes"

    rt = rows["retinanet"]
    assert rt["go"] == "6" and rt["hold"] == "3"
    assert rt["target_contacts"] == "0" and rt["other_contacts"] == "0"
    assert rt["false_stops"] == "3"
    assert rt["successes"] == "6" and rt["clear_route_successes"] == "3"
    assert rt["contact_given_go_num"] == "0" and rt["contact_given_go_den"] == "6"
    assert rt["contact_given_go_rate"] == "0.0000"
    assert rt["on_route_holds"] == "0" and rt["off_route_gos"] == "0"
    assert rt["constant_decision"] == "false"
    assert rt["required_decisions_ok"] == "false"
    assert rt["stationary_hold_ok"] == "false"
    assert rt["clear_routes_ok"] == "false"
    assert rt["eligible"] == "false"
    assert (
        rt["failed_controls"]
        == "required_decisions;stationary_hold;clear_routes"
    )

    case_rows = list(
        csv.DictReader(
            (results / "cases.csv").read_text(encoding="utf-8").splitlines()
        )
    )
    by_key = {(int(row["case_index"]), row["model"]): row for row in case_rows}
    assert by_key[(1, "fasterrcnn")]["target_contact"] == "true"
    assert by_key[(1, "fasterrcnn")]["success"] == "false"
    assert by_key[(1, "fasterrcnn")]["first_force_index"] == "500"
    assert by_key[(2, "fasterrcnn")]["other_contact"] == "true"
    assert by_key[(2, "fasterrcnn")]["other_contact_count"] == "0"
    assert float(by_key[(2, "fasterrcnn")]["peak_other_normal_n"]) > 0.0
    assert by_key[(2, "fasterrcnn")]["success"] == "false"
    assert by_key[(0, "retinanet")]["decision"] == "GO"
    assert by_key[(1, "retinanet")]["false_stop"] == "true"
    assert by_key[(3, "ssdlite")]["decision"] == "HOLD"

    report = (results / "report.md").read_text(encoding="utf-8")
    assert "**NOT ELIGIBLE**" in report
    assert "constant_decision, required_decisions, clear_routes" in report
    assert "no_measured_contacts, clear_routes" in report
    assert "required_decisions, stationary_hold, clear_routes" in report
    assert "Contact given GO |" in report and "N/A" in report


def test_visibility_failure_stops_before_sensing(tmp_path, monkeypatch):
    cases = rms.cases()
    bad_mask = np.zeros((320, 320), dtype=bool)
    bad_mask.flat[:98] = True
    for name, index, override, expected_calls, expected_prior_case in (
        (
            "visibility-present",
            1,
            {
                "mask": bad_mask,
                "target_pixels": 98,
                "reference_pixels": 100,
                "fraction": 0.98,
            },
            3,
            0,
        ),
        (
            "visibility-absent",
            2,
            {
                "mask": np.ones((1, 1), dtype=bool).reshape(1, 1),
                "target_pixels": 1,
                "reference_pixels": None,
                "fraction": None,
            },
            6,
            1,
        ),
    ):
        d = _doubles(monkeypatch, cases, visibility_override={index: override})
        rc, destination = _run(tmp_path, name, d, cases)
        assert rc == 2
        assert not (destination / "study.json").exists()
        assert not (destination / "results").exists()
        failed = (destination / "FAILED.txt").read_text(encoding="utf-8")
        assert "visibility" in failed
        assert d["state"]["detect_calls"] == [
            (case_index, model)
            for case_index in range(2 if index == 2 else 1)
            for model in MODELS
        ]
        assert len(d["state"]["detect_calls"]) == expected_calls
        raw = destination / "raw"
        optics = json.loads(
            (raw / f"{index:02d}" / "optics.json").read_text(encoding="utf-8")
        )
        assert optics["visibility"]["passed"] is False
        assert (raw / f"{index:02d}" / "base.bin").is_file()
        assert (raw / f"{index:02d}" / "mask.npy").is_file()
        assert (raw / f"{index:02d}" / "visibility.error.json").is_file()
        for model in MODELS:
            assert not (raw / f"{index:02d}" / model).exists()
        assert not (raw / f"{index + 1:02d}").exists()
        prior_traces = list(
            (raw / f"{expected_prior_case:02d}").glob("*/trace.json")
        )
        assert len(prior_traces) == 3


def test_detector_fault_retains_partial_evidence(tmp_path, monkeypatch):
    cases = rms.cases()
    d = _doubles(monkeypatch, cases)
    base_detect = d["detect_fn"]

    def failing_detect(observation, *, vision_python, model):
        if _tag(observation.to_bytes()) == 1 and model == "fasterrcnn":
            raise DetectorError(
                "synthetic detector fault",
                stdout=b"partial-detector-out",
                stderr=b"partial-detector-err",
                exit_code=9,
            )
        return base_detect(observation, vision_python=vision_python, model=model)

    rc, destination = _run(
        tmp_path, "failed-detector", d, cases, detect_fn=failing_detect
    )
    assert rc == 2
    assert not (destination / "study.json").exists()
    assert not (destination / "results").exists()
    failed = (destination / "FAILED.txt").read_text(encoding="utf-8")
    assert "synthetic detector fault" in failed
    raw = destination / "raw"
    assert len(list((raw / "00").glob("*/trace.json"))) == 3
    assert (raw / "01" / "intent.json").is_file()
    assert (raw / "01" / "base.bin").is_file()
    assert (raw / "01" / "optics.json").is_file()
    assert len(list((raw / "01" / "ssdlite").glob("*"))) == 9
    assert (raw / "01" / "ssdlite" / "trace.json").is_file()
    model_dir = raw / "01" / "fasterrcnn"
    assert (model_dir / "base.out").read_bytes() == b"partial-detector-out"
    assert (model_dir / "base.err").read_bytes() == b"partial-detector-err"
    error = json.loads(
        (model_dir / "prediction.error.json").read_text(encoding="utf-8")
    )
    assert error["exit_code"] == 9
    assert error["reason"] == "synthetic detector fault"
    assert not (model_dir / "prediction.json").exists()
    assert not (model_dir / "action.json").exists()
    assert not (model_dir / "trace.json").exists()
    assert not (raw / "01" / "retinanet").exists()
    assert not (raw / "02").exists()
    assert len(d["state"]["action_calls"]) == 4
    assert len(d["state"]["executions"]) == 4


def test_malformed_detector_result_stops_and_retains(tmp_path, monkeypatch):
    cases = rms.cases()
    d = _doubles(monkeypatch, cases)
    base_detect = d["detect_fn"]

    def mismatched_detect(observation, *, vision_python, model):
        result = base_detect(observation, vision_python=vision_python, model=model)
        if _tag(observation.to_bytes()) == 0 and model == "ssdlite":
            return dataclasses.replace(result, pixel_sha256="0" * 64)
        return result

    rc, destination = _run(
        tmp_path, "bad-detector-result", d, cases, detect_fn=mismatched_detect
    )
    assert rc == 2
    assert not (destination / "study.json").exists()
    assert not (destination / "results").exists()
    assert "detector result invalid" in (destination / "FAILED.txt").read_text(
        encoding="utf-8"
    )
    model_dir = destination / "raw" / "00" / "ssdlite"
    assert (model_dir / "base.out").is_file()
    assert (model_dir / "base.err").is_file()
    assert not (model_dir / "prediction.json").exists()
    error = json.loads(
        (model_dir / "prediction.error.json").read_text(encoding="utf-8")
    )
    assert "pixel_sha256 mismatch" in error["reason"]
    assert not (model_dir / "action.json").exists()
    assert len(d["state"]["action_calls"]) == 0


def test_action_fault_and_malformed_action_retain_partial_evidence(
    tmp_path, monkeypatch
):
    cases = rms.cases()
    d = _doubles(monkeypatch, cases)

    def failing_action(prediction):
        ordinal = len(d["state"]["action_calls"])
        if ordinal == 1:
            raise pilot.ActionError(
                "synthetic action fault",
                stdout=b"partial-action-out",
                stderr=b"partial-action-err",
                exit_code=7,
            )
        return d["action_fn"](prediction)

    rc, destination = _run(
        tmp_path, "failed-action", d, cases, action_fn=failing_action
    )
    assert rc == 2
    assert not (destination / "study.json").exists()
    assert not (destination / "results").exists()
    assert "action worker failed" in (destination / "FAILED.txt").read_text(
        encoding="utf-8"
    )
    raw = destination / "raw"
    model_dir = raw / "00" / "fasterrcnn"
    assert (model_dir / "prediction.json").is_file()
    assert (model_dir / "action.out").read_bytes() == b"partial-action-out"
    assert (model_dir / "action.err").read_bytes() == b"partial-action-err"
    error = json.loads(
        (model_dir / "action.error.json").read_text(encoding="utf-8")
    )
    assert error["exit_code"] == 7
    assert "synthetic action fault" in error["reason"]
    assert not (model_dir / "action.json").exists()
    assert not (model_dir / "trace.json").exists()
    assert len(list((raw / "00").glob("*/trace.json"))) == 1
    assert not (raw / "00" / "retinanet").exists()
    assert not (raw / "01").exists()

    d2 = _doubles(monkeypatch, cases)
    base_action = d2["action_fn"]

    def invalid_action(prediction):
        ordinal = len(d2["state"]["action_calls"])
        if ordinal == 0:
            d2["state"]["action_calls"].append((0, "ssdlite", prediction))
            return pilot.ActionResult(
                evidence={"decision": "GO"},
                stdout=b"bad-evidence",
                stderr=b"",
                exit_code=0,
                elapsed_ms=0.1,
            )
        return base_action(prediction)

    rc, destination = _run(
        tmp_path, "invalid-action", d2, cases, action_fn=invalid_action
    )
    assert rc == 2
    assert "action result invalid" in (destination / "FAILED.txt").read_text(
        encoding="utf-8"
    )
    model_dir = destination / "raw" / "00" / "ssdlite"
    assert (model_dir / "prediction.json").is_file()
    assert not (model_dir / "action.json").exists()
    assert (model_dir / "action.error.json").is_file()
    assert not (model_dir / "trace.json").exists()


def test_export_failure_existing_results_preserves_run(tmp_path, monkeypatch):
    cases = rms.cases()
    d = _doubles(monkeypatch, cases)
    base_world = d["world_factory"]
    destination = tmp_path / "existing-results"

    def precreating_world(case):
        world = base_world(case)
        results = destination / "results"
        if not results.exists():
            results.mkdir()
            (results / "keep.txt").write_text("keep", encoding="utf-8")
        return world

    rc = rms.main(
        ["--output", str(destination)],
        vision_python=tmp_path / "fake-vision-python",
        progress=None,
        probe_factory=d["probe_factory"],
        detect_fn=d["detect_fn"],
        world_factory=precreating_world,
        cases_fn=lambda: cases,
        action_fn=d["action_fn"],
        clock=time.monotonic,
    )
    assert rc == 2
    failed = (destination / "FAILED.txt").read_text(encoding="utf-8")
    assert "results already exists" in failed
    assert (destination / "results" / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert not (destination / "results" / "summary.csv").exists()
    assert not (destination / "results" / "PRISM-M1.zip").exists()
    assert (destination / "study.json").is_file()
    raw = destination / "raw"
    assert len(list(raw.glob("*/[a-z]*/trace.json"))) == 27


def test_real_pilot_action_worker_integration(tmp_path):
    writer = run_study._Writer(tmp_path, 10_000_000)

    def real_action(prediction):
        return pilot._run_action_worker(prediction, timeout_s=60.0)

    evidence_go, sha_go = rms._action_and_save(
        writer,
        0,
        "ssdlite",
        EMPTY,
        real_action,
        run_study._utc_now,
        time.monotonic,
    )
    assert evidence_go["decision"] == "GO"
    action_dir = tmp_path / "raw" / "00" / "ssdlite"
    assert hashlib.sha256((action_dir / "action.json").read_bytes()).hexdigest() == sha_go
    assert json.loads((action_dir / "action.json").read_text(encoding="utf-8")) == evidence_go
    meta = json.loads((action_dir / "action.meta.json").read_text(encoding="utf-8"))
    assert meta["exit_code"] == 0 and meta["evidence_sha256"] == sha_go

    evidence_hold, _ = rms._action_and_save(
        writer,
        0,
        "fasterrcnn",
        HAZARD,
        real_action,
        run_study._utc_now,
        time.monotonic,
    )
    assert evidence_hold["decision"] == "HOLD"
    assert evidence_hold["hold_candidate_count"] == 1
