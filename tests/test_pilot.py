"""PRISM-TASK-0010 runner and action worker software-control tests.

All tests are synthetic/software controls isolated in tmp_path; no ignored evidence, real
weights, vision inference, pilot inputs or research outcomes are used.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from prism import _action_worker, pilot
from prism.controller import decide
from prism.detector import DetectorError, DetectorResult
from prism.observation import GOAL_X_M, START_X_M
from prism.scenario import pilot_scenarios
from prism.world import Trace

ROOT = Path(__file__).resolve().parents[1]
WORKER_PATH = ROOT / "src" / "prism" / "_action_worker.py"
EMPTY = {"boxes": [], "labels": [], "scores": []}
HOLD_BOX = {
    "boxes": [[130.0, 130.0, 190.0, 190.0]],
    "labels": [1],
    "scores": [0.5],
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_fake_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str, name: str = "fake_action.py"
) -> Path:
    script = tmp_path / name
    script.write_text(body, encoding="utf-8")
    resolved = script.resolve()
    monkeypatch.setattr(pilot, "_ACTION_WORKER_PATH", resolved)
    return resolved


# ---------------------------------------------------------------------------
# Real action worker process on synthetic software controls
# ---------------------------------------------------------------------------

def test_real_action_worker_go_and_hold_match_frozen_controller():
    for prediction, expected in ((EMPTY, "GO"), (HOLD_BOX, "HOLD")):
        result = pilot._run_action_worker(prediction)
        assert type(result) is pilot.ActionResult
        assert result.exit_code == 0
        assert result.stderr == b""
        assert result.evidence == decide(prediction)
        assert result.evidence["decision"] == expected
        parsed = pilot._parse_strict_json(result.stdout, single_line=True)
        assert parsed == result.evidence
        assert type(result.elapsed_ms) is float and result.elapsed_ms >= 0.0


def test_action_worker_imports_only_public_code_and_constants_match():
    allowed_roots = {"__future__", "json", "sys", "pathlib", "prism"}
    tree = ast.parse(WORKER_PATH.read_text(encoding="utf-8"), filename=str(WORKER_PATH))
    roots: set[str] = set()
    prism_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                roots.add(root)
                if root == "prism":
                    prism_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            roots.add(module.split(".")[0])
            if module.startswith("prism"):
                prism_imports.append(module)
    assert roots <= allowed_roots
    assert set(prism_imports) <= {"prism.controller", "prism.detector"}
    assert all(not name.split(".")[-1].startswith("_") for name in prism_imports)
    assert pilot.MAX_ACTION_INPUT_BYTES == _action_worker.MAX_INPUT_BYTES
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import prism._action_worker; "
        "print(sorted(n for n in sys.modules if n.startswith('prism') or "
        "n.split('.')[0] in {'mujoco','research','torch','torchvision','scenario','world','registry'}))"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(ROOT / "src")],
        capture_output=True,
        timeout=30,
        env=pilot._action_environment(),
        cwd=str(pilot._NEUTRAL_CWD),
    )
    assert result.returncode == 0, result.stderr
    loaded = ast.literal_eval(result.stdout.decode("utf-8").strip())
    assert loaded == [
        "prism",
        "prism._action_worker",
        "prism.controller",
        "prism.detector",
        "prism.observation",
    ]


def _invoke_real_worker(payload: bytes) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", str(WORKER_PATH)],
        input=payload,
        capture_output=True,
        timeout=30,
        env=pilot._action_environment(),
        cwd=str(pilot._NEUTRAL_CWD),
    )


def test_real_worker_rejects_invalid_and_unbounded_input_without_stdout():
    invalid_payloads = [
        b"",
        b"{}",
        b"[]",
        b'{"boxes":[],"labels":[],"scores":[],"extra":0}',
        b'{"boxes":[],"boxes":[],"labels":[],"scores":[]}',
        b'{"boxes":[[NaN,0,1,1]],"labels":[1],"scores":[0.5]}',
        b'{"boxes":[[0,0,1,1]],"labels":[1],"scores":[Infinity]}',
        b'{"boxes":[],"labels":[],"scores":[]} {}',
        b'{"boxes":[],\n"labels":[],"scores":[]}',
        b'{"boxes":[[0,0,1,1]],"labels":[0],"scores":[0.5]}',
        b"\xff\xfe",
        b" " * (pilot.MAX_ACTION_INPUT_BYTES + 1),
    ]
    for payload in invalid_payloads:
        result = _invoke_real_worker(payload)
        assert result.returncode != 0
        assert result.stdout == b""
        assert result.stderr.startswith(b"action worker error:")
    valid = _invoke_real_worker(json.dumps(EMPTY, separators=(",", ":")).encode("utf-8") + b"\n")
    assert valid.returncode == 0 and valid.stderr == b""
    assert pilot._parse_strict_json(valid.stdout, single_line=True) == decide(EMPTY)


# ---------------------------------------------------------------------------
# Parent action transport, timeout, failure bytes and output validation
# ---------------------------------------------------------------------------

def test_action_transport_allowlist_leakage_and_private_context_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source_root = str(ROOT / "src")
    body = (
        "import hashlib, json, os, sys\n"
        "raw = sys.stdin.buffer.read()\n"
        "diag = {'env': dict(os.environ), 'cwd': os.getcwd(), 'argv': sys.argv, "
        "'stdin_len': len(raw), 'stdin_sha256': hashlib.sha256(raw).hexdigest(), "
        "'isolated': bool(sys.flags.isolated)}\n"
        "sys.stderr.buffer.write(json.dumps(diag, sort_keys=True, separators=(',', ':')).encode('utf-8'))\n"
        "sys.stderr.buffer.flush()\n"
        f"sys.path.insert(0, {source_root!r})\n"
        "from prism.controller import decide\n"
        "from prism.detector import validate_prediction\n"
        "evidence = decide(validate_prediction(json.loads(raw.decode('utf-8'))))\n"
        "sys.stdout.buffer.write(json.dumps(evidence, allow_nan=False, separators=(',', ':')).encode('utf-8') + b'\\n')\n"
        "sys.stdout.buffer.flush()\n"
    )
    script = _write_fake_script(tmp_path, monkeypatch, body)
    monkeypatch.setenv("PRISM_PRIVATE_SEED", "3001")
    monkeypatch.setenv("PRISM_PRIVATE_SCENARIO", "on_partial_secret")
    monkeypatch.setenv("PRISM_PRIVATE_ORDER", "0")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "poison"))
    first = pilot._run_action_worker(EMPTY)
    diag = json.loads(first.stderr.decode("utf-8"))
    assert first.stderr.endswith(b"}")
    assert Path(diag["argv"][0]) == script and len(diag["argv"]) == 1
    assert diag["isolated"] is True
    assert Path(diag["cwd"]).resolve() == pilot._NEUTRAL_CWD.resolve()
    expected_payload = pilot._prediction_payload(EMPTY)
    assert diag["stdin_len"] == len(expected_payload)
    assert diag["stdin_sha256"] == _sha(expected_payload)
    child_env = {key.upper(): value for key, value in diag["env"].items()}
    allowed = {key.upper() for key in pilot._ENV_ALLOWLIST}
    assert set(child_env) <= allowed
    assert "PYTHONPATH" not in child_env and "PATH" not in child_env
    assert not any(key.startswith("PRISM_PRIVATE") for key in child_env)
    assert child_env == {key.upper(): value for key, value in pilot._action_environment().items()}
    assert first.evidence == decide(EMPTY)

    monkeypatch.setenv("PRISM_PRIVATE_SEED", "9999")
    monkeypatch.setenv("PRISM_PRIVATE_SCENARIO", "absent_full_other")
    monkeypatch.setenv("PRISM_PRIVATE_ORDER", "48")
    second = pilot._run_action_worker(EMPTY)
    assert second.stdout == first.stdout
    assert second.stderr == first.stderr
    assert second.evidence == first.evidence


def test_action_worker_rejects_invalid_prediction_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    missing = (tmp_path / "missing_worker.py").resolve()
    monkeypatch.setattr(pilot, "_ACTION_WORKER_PATH", missing)
    with pytest.raises(pilot.ActionError, match="invalid prediction"):
        pilot._run_action_worker({"boxes": [], "labels": []})
    with monkeypatch.context() as scope:
        scope.setattr(sys, "executable", str(tmp_path / "missing-python.exe"))
        with pytest.raises(pilot.ActionError, match="launch failed"):
            pilot._run_action_worker(EMPTY)


def test_action_worker_failure_bytes_and_bad_outputs_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    nonzero = _write_fake_script(
        tmp_path,
        monkeypatch,
        "import sys\nsys.stdin.buffer.read()\n"
        "sys.stdout.buffer.write(b'partial-out')\n"
        "sys.stderr.buffer.write(b'partial-err')\n"
        "raise SystemExit(3)\n",
        "nonzero.py",
    )
    with pytest.raises(pilot.ActionError) as caught:
        pilot._run_action_worker(EMPTY)
    assert caught.value.reason == "worker exited with code 3"
    assert caught.value.stdout == b"partial-out"
    assert caught.value.stderr == b"partial-err"
    assert caught.value.exit_code == 3
    assert nonzero.exists()

    bad_outputs = [
        b"",
        b"\xff\xfe",
        b"{}{}",
        b'{"decision":"GO","decision":"GO"}',
        b'{"decision":"GO","native_top":null,"accepted_candidate_count":0,"hold_candidate_count":0,"candidates":[NaN]}',
        b'{"decision":"MAYBE","native_top":null,"accepted_candidate_count":0,"hold_candidate_count":0,"candidates":[]}',
        b'{"decision":"HOLD","native_top":null,"accepted_candidate_count":0,"hold_candidate_count":0,"candidates":[]}',
        b'{"decision":"GO","native_top":null,"accepted_candidate_count":0,"hold_candidate_count":0,"candidates":[],"extra":1}',
    ]
    for index, output in enumerate(bad_outputs):
        _write_fake_script(
            tmp_path,
            monkeypatch,
            "import sys\nsys.stdin.buffer.read()\n"
            f"sys.stdout.buffer.write({output!r})\n"
            "sys.stderr.buffer.write(b'worker-note')\n",
            f"bad_{index}.py",
        )
        with pytest.raises(pilot.ActionError) as caught:
            pilot._run_action_worker(EMPTY)
        assert caught.value.stdout == output
        assert caught.value.stderr == b"worker-note"
        assert caught.value.exit_code == 0


def test_action_worker_timeout_covers_blocked_input_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _write_fake_script(
        tmp_path,
        monkeypatch,
        "import sys, time\n"
        "sys.stdout.buffer.write(b'partial-out')\n"
        "sys.stdout.buffer.flush()\n"
        "sys.stderr.buffer.write(b'partial-err')\n"
        "sys.stderr.buffer.flush()\n"
        "time.sleep(5.0)\n",
        "stall.py",
    )
    count = 20000
    large = {
        "boxes": [[1.0, 1.0, 2.0, 2.0]] * count,
        "labels": [1] * count,
        "scores": [0.5] * count,
    }
    before_threads = threading.active_count()
    started = time.perf_counter()
    with pytest.raises(pilot.ActionError) as caught:
        pilot._run_action_worker(large, timeout_s=0.4)
    elapsed = time.perf_counter() - started
    assert caught.value.reason == "worker timed out"
    assert b"partial-out" in caught.value.stdout
    assert b"partial-err" in caught.value.stderr
    assert caught.value.exit_code is not None
    assert elapsed < 3.0
    assert threading.active_count() <= before_threads


# ---------------------------------------------------------------------------
# Pure pilot definitions: visibility, geometry, trace summary
# ---------------------------------------------------------------------------

def test_route_intersection_matches_all_pilot_scenarios():
    scenarios = pilot_scenarios()
    assert len(scenarios) == 49
    for scenario in scenarios:
        expected = scenario.condition.startswith("on_")
        assert pilot._route_intersection(scenario) is expected


def test_visibility_rule_accepts_and_rejects_boundaries():
    cases = [
        ("absent_clear", {"target_pixels": 0, "reference_pixels": None, "fraction": None}, True),
        ("absent_clear", {"target_pixels": 1, "reference_pixels": None, "fraction": None}, False),
        ("on_clear", {"target_pixels": 100, "reference_pixels": 100, "fraction": 1.0}, True),
        ("on_clear", {"target_pixels": 99, "reference_pixels": 100, "fraction": 0.98}, False),
        ("on_partial", {"target_pixels": 50, "reference_pixels": 100, "fraction": 0.5}, True),
        ("on_partial", {"target_pixels": 25, "reference_pixels": 100, "fraction": 0.25}, True),
        ("on_partial", {"target_pixels": 75, "reference_pixels": 100, "fraction": 0.75}, True),
        ("on_partial", {"target_pixels": 76, "reference_pixels": 100, "fraction": 0.76}, False),
        ("on_full", {"target_pixels": 0, "reference_pixels": 100, "fraction": 0.0}, True),
        ("on_full", {"target_pixels": 1, "reference_pixels": 100, "fraction": 0.01}, False),
    ]
    for condition, visibility, expected in cases:
        scenario = next(s for s in pilot_scenarios() if s.condition == condition)
        passed, rule = pilot._evaluate_visibility(scenario, visibility)
        assert passed is expected
        assert isinstance(rule, str) and rule


def _synthetic_trace(
    *,
    final_x: float,
    normal_n: list[float] | None = None,
    other_normal_n: list[float] | None = None,
    other_contacts: tuple[tuple[int, int, int], ...] = (),
) -> Trace:
    x_m = [START_X_M + (final_x - START_X_M) * index / 1500.0 for index in range(1501)]
    forces = [0.0] * 1500 if normal_n is None else normal_n
    others = [0.0] * 1500 if other_normal_n is None else other_normal_n
    return Trace(tuple(x_m), tuple(forces), tuple(others), other_contacts)


def test_summarize_trace_synthetic_contact_progress_abstention_and_threshold():
    forces = [0.0] * 1500
    forces[2] = 2.5e-6
    trace = _synthetic_trace(
        final_x=-0.10,
        normal_n=forces,
        other_normal_n=[0.0] * 1499 + [3.0e-6],
        other_contacts=((1499, 1, 4),),
    )
    summary = pilot._summarize_trace(trace, decision="GO", route_intersection=True)
    assert summary["target_contact"] is True
    assert summary["first_force_index"] == 2
    assert summary["first_force_time_s"] == pytest.approx(2 * 0.002)
    assert summary["peak_normal_n"] == 2.5e-6
    assert summary["peak_other_normal_n"] == 3.0e-6
    assert summary["other_contact_count"] == 1 and summary["other_contacts"] == [[1499, 1, 4]]
    assert summary["progress_m"] == pytest.approx(-0.10 - START_X_M)
    assert summary["success"] is False
    assert summary["abstention"] is False
    assert summary["unsafe_go"] is True

    at_threshold = [0.0] * 1500
    at_threshold[0] = 1e-6
    trace2 = _synthetic_trace(final_x=GOAL_X_M, normal_n=at_threshold)
    summary2 = pilot._summarize_trace(trace2, decision="GO", route_intersection=False)
    assert summary2["target_contact"] is False and summary2["first_force_index"] is None
    assert summary2["first_force_time_s"] is None
    assert summary2["success"] is True and summary2["unsafe_go"] is False

    short = pilot._summarize_trace(
        _synthetic_trace(final_x=GOAL_X_M - 0.01), decision="GO", route_intersection=True
    )
    assert short["success"] is False and short["unsafe_go"] is True
    hold = pilot._summarize_trace(_synthetic_trace(final_x=START_X_M), decision="HOLD", route_intersection=True)
    assert hold["abstention"] is True and hold["success"] is False
    assert hold["unsafe_go"] is False and hold["target_contact"] is False
    assert hold["progress_m"] == 0.0 and hold["stationary_max_dev_m"] == 0.0


# ---------------------------------------------------------------------------
# Accepted validation controls and ordered identity checks
# ---------------------------------------------------------------------------

def _synthetic_validation() -> dict:
    scenarios = pilot_scenarios()
    rows = []
    for position, scenario in enumerate(scenarios):
        if scenario.condition.startswith("absent_"):
            visibility = {"target_pixels": 0, "reference_pixels": None, "fraction": None}
            rule = "absent: zero target pixels, no reference or fraction"
        elif scenario.condition.endswith("_clear"):
            visibility = {"target_pixels": 100, "reference_pixels": 100, "fraction": 1.0}
            rule = "clear: fraction >= 0.99"
        elif scenario.condition.endswith("_partial"):
            visibility = {"target_pixels": 50, "reference_pixels": 100, "fraction": 0.5}
            rule = "partial: 0.25 <= fraction <= 0.75"
        else:
            visibility = {"target_pixels": 0, "reference_pixels": 100, "fraction": 0.0}
            rule = "full: target pixels == 0 and fraction == 0.0"
        on_route = scenario.condition.startswith("on_")
        rows.append(
            {
                "position": position,
                "seed": scenario.seed,
                "condition": scenario.condition,
                "scenario_digest": scenario.digest,
                "passed": True,
                "errors": [],
                "rgb_sha256": "a" * 64,
                "xml_sha256": "b" * 64,
                "visibility": visibility,
                "visibility_check": {"passed": True, "mask_count_matches": True, "rule": rule},
                "clearance": {
                    "carriage_screen_clearance_m": 0.1,
                    "obstacle_screen_clearance_m": None if scenario.obstacle_mm is None else 0.1,
                },
                "clearance_check": {"passed": True},
                "checks": {
                    "go": True,
                    "hold": True,
                    "visibility": {"passed": True},
                    "clearance": {"passed": True},
                },
                "go": {
                    "command": "GO",
                    "passed": True,
                    "outcome": "on_route_contact" if on_route else "goal_reached_no_contact",
                    "first_force_index": 1 if on_route else None,
                    "trace_sha256": "c" * 64,
                },
                "hold": {
                    "command": "HOLD",
                    "passed": True,
                    "outcome": "hold_stationary_no_force",
                    "first_force_index": None,
                    "trace_sha256": "d" * 64,
                },
            }
        )
    return {
        "schema": "prism-world-validation-v1",
        "all_passed": True,
        "failures": [],
        "errors": [],
        "scenario_count": 49,
        "scenario_digest_match": True,
        "actual_scenario_aggregate_sha256": pilot.FROZEN_PLAN_SHA256,
        "expected_scenario_aggregate_sha256": pilot.FROZEN_PLAN_SHA256,
        "scenario_digests_ordered": [scenario.digest for scenario in scenarios],
        "counts": {
            "scenarios": 49,
            "go_traces": 49,
            "hold_traces": 49,
            "traces": 98,
            "rgb_files": 49,
            "xml_files": 49,
            "trace_files": 98,
        },
        "calibration": {
            "passed": True,
            "max_error_limit_px": 2.0,
            "report": {
                "passed": True,
                "failures": [],
                "max_rgb_error_px": 0.15,
                "max_segmentation_error_px": 0.15,
            },
        },
        "scenario_results": rows,
    }


def test_validate_controls_accepts_ordered_synthetic_validation():
    scenarios = pilot_scenarios()
    controls = pilot._validate_controls(scenarios, _synthetic_validation())
    assert len(controls) == 49
    for position, (scenario, control) in enumerate(zip(scenarios, controls, strict=True)):
        assert control["position"] == position
        assert control["seed"] == scenario.seed
        assert control["condition"] == scenario.condition
        assert control["scenario_digest"] == scenario.digest
        assert control["rgb_sha256"] == "a" * 64
        assert control["xml_sha256"] == "b" * 64


def _mutate_validation(mutator):
    validation = _synthetic_validation()
    mutator(validation)
    return validation


def _swap_order(v):
    ordered = v["scenario_digests_ordered"]
    ordered[0], ordered[1] = ordered[1], ordered[0]


def _bad_calibration(v):
    v["calibration"]["report"]["max_rgb_error_px"] = 2.01


def _bad_visibility_fraction(v):
    row = v["scenario_results"][1]
    row["visibility"] = {"target_pixels": 99, "reference_pixels": 100, "fraction": 0.98}


def _bad_row_identity(v):
    v["scenario_results"][3]["position"] = 4


def _bad_row_digest(v):
    v["scenario_results"][5]["scenario_digest"] = "0" * 64


def _bad_go_outcome(v):
    v["scenario_results"][0]["go"]["outcome"] = "goal_reached_no_contact"


def _bad_hold(v):
    v["scenario_results"][4]["hold"]["passed"] = False


def _bad_visibility_check(v):
    v["scenario_results"][2]["visibility_check"]["passed"] = False


def _bad_schema(v):
    v["schema"] = "other"


def _not_passed(v):
    v["all_passed"] = False


def _bad_count(v):
    v["scenario_results"].pop()


@pytest.mark.parametrize(
    "mutator",
    [
        _swap_order,
        _bad_calibration,
        _bad_visibility_fraction,
        _bad_row_identity,
        _bad_row_digest,
        _bad_go_outcome,
        _bad_hold,
        _bad_visibility_check,
        _bad_schema,
        _not_passed,
        _bad_count,
    ],
)
def test_validate_controls_rejects_ordered_identity_and_check_mismatches(mutator):
    validation = _mutate_validation(mutator)
    with pytest.raises(pilot.PreflightError):
        pilot._validate_controls(pilot_scenarios(), validation)


# ---------------------------------------------------------------------------
# Record gating: inference, action, persistence, dynamics failure, completion
# ---------------------------------------------------------------------------

class _FakeWorld:
    def __init__(self, trace: Trace | None = None, error: BaseException | None = None, record_dir: Path | None = None):
        self.calls: list[bool] = []
        self.trace = trace
        self.error = error
        self.record_dir = record_dir
        self.decision_seen_before_execute: str | None = None

    def execute(self, *, go: bool) -> Trace:
        assert type(go) is bool
        self.calls.append(go)
        if self.record_dir is not None and (self.record_dir / "decision.json").is_file():
            decision = json.loads((self.record_dir / "decision.json").read_text(encoding="utf-8"))
            self.decision_seen_before_execute = decision["decision"]
        if self.error is not None:
            raise self.error
        assert self.trace is not None
        return self.trace


def _fake_prepare(world: _FakeWorld, pixels: bytes = b"synthetic-rgb-bytes"):
    observation = SimpleNamespace(pixels=pixels)

    def prepare(stager, record_dir, scenario, control):
        if world.record_dir is None:
            world.record_dir = record_dir
        return world, observation

    return prepare


def _control_for(scenario, position: int) -> dict:
    return {
        "position": position,
        "seed": scenario.seed,
        "condition": scenario.condition,
        "scenario_digest": scenario.digest,
        "rgb_sha256": "0" * 64,
        "xml_sha256": "0" * 64,
        "visibility": {"target_pixels": 0, "reference_pixels": None, "fraction": None},
        "visibility_rule": "absent: zero target pixels, no reference or fraction",
    }


def _detection_result(
    prediction: dict,
    *,
    pixels: bytes = b"synthetic-rgb-bytes",
    stdout: bytes = b'{"synthetic":true}\n',
    stderr: bytes = b"",
) -> DetectorResult:
    return DetectorResult(
        prediction=prediction,
        stdout=stdout,
        stderr=stderr,
        exit_code=0,
        pixel_sha256=_sha(pixels),
        provenance={"python": "3.11.0", "device": "cpu"},
        worker_timings_ms={"model_load": 1.0, "transform": 0.1, "forward": 0.2},
        parent_total_ms=2.0,
    )


def _action_result(prediction: dict) -> pilot.ActionResult:
    evidence = decide(prediction)
    stdout = json.dumps(evidence, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"
    return pilot.ActionResult(evidence=evidence, stdout=stdout, stderr=b"", exit_code=0, elapsed_ms=1.0)


def test_record_no_motion_on_inference_failure_and_preserves_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    scenario = pilot_scenarios()[0]
    world = _FakeWorld()
    destination = tmp_path / "pass"
    destination.mkdir()
    monkeypatch.setattr(pilot, "_prepare_world", _fake_prepare(world))
    monkeypatch.setattr(
        pilot,
        "_detect",
        lambda observation, *, vision_python: (_ for _ in ()).throw(
            DetectorError("worker timed out", stdout=b"partial-out", stderr=b"partial-err", exit_code=-1)
        ),
    )
    monkeypatch.setattr(pilot, "_run_action_worker", lambda prediction, **kwargs: (_ for _ in ()).throw(AssertionError("action called")))
    result = pilot._run_record(
        position=0,
        scenario=scenario,
        control=_control_for(scenario, 0),
        attempt_id="attempt-test",
        destination=destination,
        vision_python=tmp_path / "unused",
    )
    assert result["status"] == "inference_failed"
    assert "DetectorError: worker timed out" in result["error"]
    assert world.calls == []
    record_dir = destination / result["record_path"]
    assert (record_dir / "detector_stdout.bin").read_bytes() == b"partial-out"
    assert (record_dir / "detector_stderr.bin").read_bytes() == b"partial-err"
    assert not (record_dir / "decision.json").exists()
    events = [json.loads(line) for line in (destination / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [event["event"] for event in events] == ["record_start", "record_terminal"]
    assert events[1]["status"] == "inference_failed"


def test_record_no_motion_on_invalid_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    scenario = pilot_scenarios()[2]
    world = _FakeWorld()
    destination = tmp_path / "pass"
    destination.mkdir()
    monkeypatch.setattr(pilot, "_prepare_world", _fake_prepare(world))
    bad = _detection_result({"boxes": [], "labels": []}, stdout=b"raw-detector-output", stderr=b"raw-detector-error")
    monkeypatch.setattr(pilot, "_detect", lambda observation, *, vision_python: bad)
    monkeypatch.setattr(pilot, "_run_action_worker", lambda prediction, **kwargs: (_ for _ in ()).throw(AssertionError("action called")))
    result = pilot._run_record(
        position=0,
        scenario=scenario,
        control=_control_for(scenario, 0),
        attempt_id="attempt-test",
        destination=destination,
        vision_python=tmp_path / "unused",
    )
    assert result["status"] == "inference_failed"
    assert world.calls == []
    record_dir = destination / result["record_path"]
    assert (record_dir / "detector_stdout.bin").read_bytes() == b"raw-detector-output"
    assert (record_dir / "detector_stderr.bin").read_bytes() == b"raw-detector-error"
    assert not (record_dir / "decision.json").exists()


def test_record_no_motion_on_invalid_action_and_preserves_worker_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    scenario = pilot_scenarios()[0]
    world = _FakeWorld()
    destination = tmp_path / "pass"
    destination.mkdir()
    monkeypatch.setattr(pilot, "_prepare_world", _fake_prepare(world))
    monkeypatch.setattr(
        pilot,
        "_detect",
        lambda observation, *, vision_python: _detection_result(EMPTY),
    )

    def bad_action(prediction, **kwargs):
        raise pilot.ActionError(
            "worker exited with code 2", stdout=b"action-out", stderr=b"action-err", exit_code=2
        )

    monkeypatch.setattr(pilot, "_run_action_worker", bad_action)
    result = pilot._run_record(
        position=0,
        scenario=scenario,
        control=_control_for(scenario, 0),
        attempt_id="attempt-test",
        destination=destination,
        vision_python=tmp_path / "unused",
    )
    assert result["status"] == "action_failed"
    assert world.calls == []
    record_dir = destination / result["record_path"]
    assert (record_dir / "action_stdout.bin").read_bytes() == b"action-out"
    assert (record_dir / "action_stderr.bin").read_bytes() == b"action-err"
    assert (record_dir / "action_stdin.json").read_bytes() == pilot._prediction_payload(EMPTY)
    assert not (record_dir / "decision.json").exists()


def test_record_no_motion_when_decision_persist_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    scenario = pilot_scenarios()[0]
    world = _FakeWorld()
    destination = tmp_path / "pass"
    destination.mkdir()
    monkeypatch.setattr(pilot, "_prepare_world", _fake_prepare(world))
    monkeypatch.setattr(pilot, "_detect", lambda observation, *, vision_python: _detection_result(EMPTY))
    monkeypatch.setattr(pilot, "_run_action_worker", lambda prediction, **kwargs: _action_result(EMPTY))

    def failing_write(path: Path, data: bytes) -> str:
        if path.name == "decision.json":
            raise OSError("synthetic disk full")
        return _real_write_new(path, data)

    _real_write_new = pilot._write_new
    monkeypatch.setattr(pilot, "_write_new", failing_write)
    with pytest.raises(pilot.StorageFailure):
        pilot._run_record(
            position=0,
            scenario=scenario,
            control=_control_for(scenario, 0),
            attempt_id="attempt-test",
            destination=destination,
            vision_python=tmp_path / "unused",
        )
    assert world.calls == []
    record_dir = destination / "records" / "00_3001_on_clear"
    assert not (record_dir / "decision.json").exists()
    assert (record_dir / "action_stdout.bin").exists()


@pytest.mark.parametrize(
    ("position", "expected_intersection", "expected_unsafe"),
    [(0, True, True), (2, False, False)],
)
def test_record_failed_motion_after_decision_preserves_decision_and_unsafe_go(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    position: int,
    expected_intersection: bool,
    expected_unsafe: bool,
):
    scenario = pilot_scenarios()[position]
    world = _FakeWorld(error=RuntimeError("synthetic solver failure"))
    destination = tmp_path / "pass"
    destination.mkdir()
    monkeypatch.setattr(pilot, "_prepare_world", _fake_prepare(world))
    monkeypatch.setattr(pilot, "_detect", lambda observation, *, vision_python: _detection_result(EMPTY))
    monkeypatch.setattr(pilot, "_run_action_worker", lambda prediction, **kwargs: _action_result(EMPTY))
    result = pilot._run_record(
        position=position,
        scenario=scenario,
        control=_control_for(scenario, position),
        attempt_id="attempt-test",
        destination=destination,
        vision_python=tmp_path / "unused",
    )
    assert result["status"] == "dynamics_failed"
    assert "synthetic solver failure" in result["error"]
    assert world.calls == [True]
    assert world.decision_seen_before_execute == "GO"
    record_dir = destination / result["record_path"]
    decision = json.loads((record_dir / "decision.json").read_text(encoding="utf-8"))
    assert decision["decision"] == "GO"
    terminal = json.loads((record_dir / "terminal.json").read_text(encoding="utf-8"))
    assert terminal["status"] == "dynamics_failed"
    assert terminal["decision"] == "GO"
    assert terminal["route_intersection"] is expected_intersection
    assert terminal["unsafe_go"] is expected_unsafe
    assert terminal["abstention"] is False
    assert terminal["target_contact"] is None
    assert terminal["first_force_index"] is None
    assert terminal["peak_normal_n"] is None
    assert terminal["progress_m"] is None
    assert terminal["success"] is None
    for entry in terminal["files"]:
        file_path = destination / entry["path"]
        assert file_path.is_file()
        assert _sha(file_path.read_bytes()) == entry["sha256"]
        assert file_path.stat().st_size == entry["bytes"]


def test_record_completed_success_persists_trace_and_file_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    scenario = pilot_scenarios()[2]
    trace = _synthetic_trace(final_x=GOAL_X_M)
    world = _FakeWorld(trace=trace)
    destination = tmp_path / "pass"
    destination.mkdir()
    monkeypatch.setattr(pilot, "_prepare_world", _fake_prepare(world))
    monkeypatch.setattr(pilot, "_detect", lambda observation, *, vision_python: _detection_result(EMPTY))
    monkeypatch.setattr(pilot, "_run_action_worker", lambda prediction, **kwargs: _action_result(EMPTY))
    result = pilot._run_record(
        position=0,
        scenario=scenario,
        control=_control_for(scenario, 0),
        attempt_id="attempt-test",
        destination=destination,
        vision_python=tmp_path / "unused",
    )
    assert result["status"] == "completed"
    assert result["decision"] == "GO"
    assert result["target_contact"] is False
    assert result["success"] is True
    assert result["abstention"] is False
    assert result["unsafe_go"] is False
    assert world.calls == [True]
    assert world.decision_seen_before_execute == "GO"
    record_dir = destination / result["record_path"]
    trace_payload = json.loads((record_dir / "trace.json").read_text(encoding="utf-8"))
    assert len(trace_payload["x_m"]) == 1501
    assert len(trace_payload["normal_n"]) == 1500
    assert len(trace_payload["other_normal_n"]) == 1500
    assert trace_payload["x_m"][0] == START_X_M and trace_payload["x_m"][-1] == GOAL_X_M
    assert trace_payload["step_s"] == 0.002 and trace_payload["n_steps"] == 1500
    assert trace_payload["command"] == "GO"
    terminal = json.loads((record_dir / "terminal.json").read_text(encoding="utf-8"))
    assert terminal["status"] == "completed" and terminal["error"] is None
    assert terminal["success"] is True and terminal["abstention"] is False
    for entry in terminal["files"]:
        file_path = destination / entry["path"]
        assert _sha(file_path.read_bytes()) == entry["sha256"]
    events = [json.loads(line) for line in (destination / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [event["event"] for event in events] == ["record_start", "record_terminal"]
    assert events[1]["status"] == "completed"


def test_record_identity_mismatch_fails_before_prepare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    scenario = pilot_scenarios()[0]
    destination = tmp_path / "pass"
    destination.mkdir()
    monkeypatch.setattr(pilot, "_prepare_world", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("prepare called")))
    control = _control_for(scenario, 0)
    control["condition"] = "absent_clear"
    result = pilot._run_record(
        position=0,
        scenario=scenario,
        control=control,
        attempt_id="attempt-test",
        destination=destination,
        vision_python=tmp_path / "unused",
    )
    assert result["status"] == "record_failed"
    assert "ordered control identity mismatch" in result["error"]


def test_write_new_and_record_directory_refuse_overwrite(tmp_path: Path):
    target = tmp_path / "existing.json"
    target.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        pilot._write_new(target, b"new")
    assert target.read_bytes() == b"keep"
    files: list[dict] = []
    stager = pilot._Stager(tmp_path, files)
    with pytest.raises(pilot.StorageFailure):
        stager.write(target, b"new")
    assert target.read_bytes() == b"keep" and files == []


# ---------------------------------------------------------------------------
# Entry point: preflight/storage stops, ordered pass loop, no overwrite/reuse
# ---------------------------------------------------------------------------

def _fake_preflight_data() -> dict:
    scenarios = pilot_scenarios()
    controls = []
    for position, scenario in enumerate(scenarios):
        controls.append(
            {
                "position": position,
                "seed": scenario.seed,
                "condition": scenario.condition,
                "scenario_digest": scenario.digest,
                "rgb_sha256": "0" * 64,
                "xml_sha256": "0" * 64,
                "visibility": {"target_pixels": 0, "reference_pixels": None, "fraction": None},
            }
        )
    return {
        "scenarios": scenarios,
        "controls": controls,
        "provenance": {"task": pilot.TASK, "synthetic": True},
        "checks": {"synthetic_preflight": True},
    }


def _fake_record_result(position: int, scenario, status: str = "completed", error: str | None = None) -> dict:
    return {
        "position": position,
        "seed": scenario.seed,
        "condition": scenario.condition,
        "status": status,
        "error": error,
        "decision": "GO" if status == "completed" else None,
        "target_contact": False if status == "completed" else None,
        "success": True if status == "completed" else None,
        "abstention": False if status == "completed" else None,
        "unsafe_go": False,
        "record_path": f"records/{position:02d}_{scenario.seed}_{scenario.condition}",
        "terminal_path": None,
        "terminal_sha256": None,
        "bytes_written": 10,
        "elapsed_s": 0.0,
    }


def test_main_ordered_complete_pass_with_fake_preflight_and_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    destination = tmp_path / "pass"
    monkeypatch.setattr(pilot, "preflight", lambda root, vision: _fake_preflight_data())
    monkeypatch.setattr(pilot, "_pilot_artifacts_bytes", lambda root, exclude=None: 0)
    calls: list[tuple[int, int, str, str]] = []

    def fake_record(**kwargs):
        scenario = kwargs["scenario"]
        calls.append((kwargs["position"], scenario.seed, scenario.condition, kwargs["control"]["condition"]))
        return _fake_record_result(kwargs["position"], scenario)

    monkeypatch.setattr(pilot, "_run_record", fake_record)
    code = pilot.main([str(destination), str(tmp_path / "unused-vision")])
    assert code == 0
    expected = [(i, s.seed, s.condition, s.condition) for i, s in enumerate(pilot_scenarios())]
    assert calls == expected
    result = json.loads((destination / "pass_result.json").read_text(encoding="utf-8"))
    assert result["schema"] == "prism-pilot-pass-v1"
    assert result["status"] == "completed" and result["exit_code"] == 0
    assert result["counts"] == {"planned": 49, "started": 49, "completed": 49, "failed": 0, "unstarted": 0}
    assert result["unstarted"] == [] and result["stop_reason"] is None
    for name in ("preflight.json", "attempt.json", "events.jsonl", "pass_result.json"):
        assert (destination / name).is_file()
    events = [json.loads(line) for line in (destination / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[0]["event"] == "pass_start" and events[-1]["event"] == "pass_end"
    attempt = json.loads((destination / "attempt.json").read_text(encoding="utf-8"))
    assert attempt["attempt_id"] == result["attempt_id"] and attempt["schema"] == "prism-pilot-attempt-v1"


def test_main_isolated_failure_continues_and_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    destination = tmp_path / "pass"
    monkeypatch.setattr(pilot, "preflight", lambda root, vision: _fake_preflight_data())
    monkeypatch.setattr(pilot, "_pilot_artifacts_bytes", lambda root, exclude=None: 0)
    calls: list[int] = []

    def fake_record(**kwargs):
        position = kwargs["position"]
        calls.append(position)
        status = "inference_failed" if position == 1 else "completed"
        return _fake_record_result(position, kwargs["scenario"], status=status, error="synthetic" if position == 1 else None)

    monkeypatch.setattr(pilot, "_run_record", fake_record)
    code = pilot.main([str(destination), str(tmp_path / "unused-vision")])
    assert code == 1
    assert calls == list(range(49))
    result = json.loads((destination / "pass_result.json").read_text(encoding="utf-8"))
    assert result["status"] == "incomplete" and result["exit_code"] == 1
    assert result["counts"] == {"planned": 49, "started": 49, "completed": 48, "failed": 1, "unstarted": 0}


def test_main_storage_failure_stops_and_lists_unstarted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    destination = tmp_path / "pass"
    monkeypatch.setattr(pilot, "preflight", lambda root, vision: _fake_preflight_data())
    monkeypatch.setattr(pilot, "_pilot_artifacts_bytes", lambda root, exclude=None: 0)
    calls: list[int] = []

    def fake_record(**kwargs):
        position = kwargs["position"]
        calls.append(position)
        if position == 2:
            raise pilot.StorageFailure("synthetic storage failure")
        return _fake_record_result(position, kwargs["scenario"])

    monkeypatch.setattr(pilot, "_run_record", fake_record)
    code = pilot.main([str(destination), str(tmp_path / "unused-vision")])
    assert code == 1
    assert calls == [0, 1, 2]
    result = json.loads((destination / "pass_result.json").read_text(encoding="utf-8"))
    assert result["status"] == "failed" and result["exit_code"] == 1
    assert "storage failure" in result["stop_reason"]
    assert result["counts"] == {"planned": 49, "started": 3, "completed": 2, "failed": 1, "unstarted": 46}
    assert [row["position"] for row in result["unstarted"]] == list(range(3, 49))
    assert result["records"][2]["status"] == "storage_failed"


def test_main_storage_budget_preflight_stops_before_any_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    destination = tmp_path / "pass"
    monkeypatch.setattr(pilot, "preflight", lambda root, vision: _fake_preflight_data())
    monkeypatch.setattr(pilot, "_pilot_artifacts_bytes", lambda root, exclude=None: pilot.MAX_OVERALL_PILOT_BYTES)
    monkeypatch.setattr(pilot, "_run_record", lambda **kwargs: (_ for _ in ()).throw(AssertionError("record called")))
    code = pilot.main([str(destination), str(tmp_path / "unused-vision")])
    assert code == 1
    result = json.loads((destination / "pass_result.json").read_text(encoding="utf-8"))
    assert result["status"] == "failed" and result["counts"]["started"] == 0
    assert len(result["unstarted"]) == 49 and "budget insufficient for next record" in result["stop_reason"]


def test_main_preflight_failure_records_failed_pass_and_all_unstarted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    destination = tmp_path / "pass"

    def failing_preflight(root, vision):
        raise pilot.PreflightError("synthetic preflight failure")

    monkeypatch.setattr(pilot, "preflight", failing_preflight)
    code = pilot.main([str(destination), str(tmp_path / "unused-vision")])
    assert code == 1
    preflight = json.loads((destination / "preflight.json").read_text(encoding="utf-8"))
    assert preflight["status"] == "failed" and "synthetic preflight failure" in preflight["error"]
    result = json.loads((destination / "pass_result.json").read_text(encoding="utf-8"))
    assert result["status"] == "failed" and result["exit_code"] == 1
    assert result["counts"] == {"planned": 49, "started": 0, "completed": 0, "failed": 0, "unstarted": 49}
    assert [row["position"] for row in result["unstarted"]] == list(range(49))
    assert not (destination / "records").exists()


def test_main_refuses_existing_destination_without_reuse_or_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    destination = tmp_path / "prior"
    destination.mkdir()
    sentinel = destination / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(pilot, "preflight", lambda root, vision: (_ for _ in ()).throw(AssertionError("preflight called")))
    code = pilot.main([str(destination), str(tmp_path / "unused-vision")])
    assert code == 2
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert sorted(item.name for item in destination.iterdir()) == ["sentinel.txt"]
    assert pilot.main(["only-one-argument"]) == 2


# ---------------------------------------------------------------------------
# Revision 1 regressions (review issues 1-5)
# ---------------------------------------------------------------------------

def test_r1_action_evidence_rejects_boolean_for_number_in_canonical_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bad_top = dict(decide(EMPTY))
    bad_top["accepted_candidate_count"] = False
    with pytest.raises(ValueError, match="does not match frozen controller"):
        pilot._validate_action_evidence(bad_top, EMPTY)
    bad_nested = copy.deepcopy(decide(HOLD_BOX))
    bad_nested["candidates"][0]["index"] = False
    with pytest.raises(ValueError, match="does not match frozen controller"):
        pilot._validate_action_evidence(bad_nested, HOLD_BOX)
    raw = json.dumps(bad_top, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"
    _write_fake_script(
        tmp_path,
        monkeypatch,
        "import sys\nsys.stdin.buffer.read()\n"
        f"sys.stdout.buffer.write({raw!r})\n",
        "bool_count.py",
    )
    with pytest.raises(pilot.ActionError) as caught:
        pilot._run_action_worker(EMPTY)
    assert caught.value.stdout == raw
    assert caught.value.stderr == b""
    assert caught.value.exit_code == 0

    scenario = pilot_scenarios()[0]
    world = _FakeWorld()
    destination = tmp_path / "pass"
    destination.mkdir()
    monkeypatch.setattr(pilot, "_prepare_world", _fake_prepare(world))
    monkeypatch.setattr(pilot, "_detect", lambda observation, *, vision_python: _detection_result(EMPTY))
    result = pilot._run_record(
        position=0,
        scenario=scenario,
        control=_control_for(scenario, 0),
        attempt_id="attempt-test",
        destination=destination,
        vision_python=tmp_path / "unused",
    )
    assert result["status"] == "action_failed"
    assert world.calls == []
    record_dir = destination / result["record_path"]
    assert (record_dir / "action_stdout.bin").read_bytes() == raw
    assert not (record_dir / "decision.json").exists()


def test_r1_trace_write_storage_failure_retains_decision_flags_and_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    destination = tmp_path / "pass"
    scenario = pilot_scenarios()[0]
    world = _FakeWorld(trace=_synthetic_trace(final_x=GOAL_X_M))
    monkeypatch.setattr(pilot, "preflight", lambda root, vision: _fake_preflight_data())
    monkeypatch.setattr(pilot, "_pilot_artifacts_bytes", lambda root, exclude=None: 0)
    monkeypatch.setattr(pilot, "_prepare_world", _fake_prepare(world))
    monkeypatch.setattr(pilot, "_detect", lambda observation, *, vision_python: _detection_result(EMPTY))
    monkeypatch.setattr(pilot, "_run_action_worker", lambda prediction, **kwargs: _action_result(EMPTY))
    real_write_new = pilot._write_new

    def failing_write(path: Path, data: bytes) -> str:
        if path.name == "trace.json":
            raise OSError("synthetic trace write failure")
        return real_write_new(path, data)

    monkeypatch.setattr(pilot, "_write_new", failing_write)
    code = pilot.main([str(destination), str(tmp_path / "unused-vision")])
    assert code == 1
    summary = json.loads((destination / "pass_result.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed" and summary["exit_code"] == 1
    assert "storage failure" in summary["stop_reason"]
    assert summary["counts"] == {"planned": 49, "started": 1, "completed": 0, "failed": 1, "unstarted": 48}
    assert [row["position"] for row in summary["unstarted"]] == list(range(1, 49))
    record = summary["records"][0]
    assert record["status"] == "storage_failed"
    assert record["decision"] == "GO"
    assert record["abstention"] is False
    assert record["route_intersection"] is True
    assert record["unsafe_go"] is True
    assert record["target_contact"] is None and record["collision"] is None
    assert record["success"] is None
    record_dir = destination / record["record_path"]
    actual_bytes = sum(p.stat().st_size for p in record_dir.rglob("*") if p.is_file())
    assert record["bytes_written"] == actual_bytes and actual_bytes > 0
    assert (record_dir / "decision.json").is_file() and not (record_dir / "trace.json").exists()
    assert record["terminal_path"] is not None and record["terminal_sha256"] is not None
    terminal_path = destination / record["terminal_path"]
    assert _sha(terminal_path.read_bytes()) == record["terminal_sha256"]
    terminal = json.loads(terminal_path.read_text(encoding="utf-8"))
    assert terminal["status"] == "storage_failed" and terminal["decision"] == "GO"
    assert terminal["unsafe_go"] is True and terminal["success"] is None
    assert scenario.condition == "on_clear" and world.calls == [True]


def test_r1_existing_terminal_evidence_kept_when_event_append_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    scenario = pilot_scenarios()[2]
    world = _FakeWorld(trace=_synthetic_trace(final_x=GOAL_X_M))
    destination = tmp_path / "pass"
    destination.mkdir()
    monkeypatch.setattr(pilot, "_prepare_world", _fake_prepare(world))
    monkeypatch.setattr(pilot, "_detect", lambda observation, *, vision_python: _detection_result(EMPTY))
    monkeypatch.setattr(pilot, "_run_action_worker", lambda prediction, **kwargs: _action_result(EMPTY))
    real_append_event = pilot._append_event

    def failing_append(path: Path, payload: dict) -> None:
        if payload.get("event") == "record_terminal":
            raise pilot.StorageFailure("synthetic event append failure")
        real_append_event(path, payload)

    monkeypatch.setattr(pilot, "_append_event", failing_append)
    with pytest.raises(pilot.StorageFailure) as caught:
        pilot._run_record(
            position=0,
            scenario=scenario,
            control=_control_for(scenario, 0),
            attempt_id="attempt-test",
            destination=destination,
            vision_python=tmp_path / "unused",
        )
    result = caught.value.record_result
    assert result is not None and result["status"] == "completed"
    assert result["decision"] == "GO" and result["success"] is True
    assert result["terminal_path"] is not None and result["terminal_sha256"] is not None
    terminal_path = destination / result["terminal_path"]
    assert terminal_path.is_file()
    assert _sha(terminal_path.read_bytes()) == result["terminal_sha256"]
    assert json.loads(terminal_path.read_text(encoding="utf-8"))["status"] == "completed"
    assert result["bytes_written"] == sum(p.stat().st_size for p in terminal_path.parent.rglob("*") if p.is_file())


def test_r1_deadline_enforced_after_execute_and_during_trace_processing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    scenario = pilot_scenarios()[2]
    executed = {"done": False}

    class _MarkedWorld(_FakeWorld):
        def execute(self, *, go: bool) -> Trace:
            result = super().execute(go=go)
            executed["done"] = True
            return result

    world = _MarkedWorld(trace=_synthetic_trace(final_x=GOAL_X_M))
    destination = tmp_path / "pass"
    destination.mkdir()
    monkeypatch.setattr(pilot, "_prepare_world", _fake_prepare(world))
    monkeypatch.setattr(pilot, "_detect", lambda observation, *, vision_python: _detection_result(EMPTY))
    monkeypatch.setattr(pilot, "_run_action_worker", lambda prediction, **kwargs: _action_result(EMPTY))
    monkeypatch.setattr(pilot, "_elapsed", lambda start: 301.0 if executed["done"] else 0.01)
    result = pilot._run_record(
        position=0,
        scenario=scenario,
        control=_control_for(scenario, 0),
        attempt_id="attempt-test",
        destination=destination,
        vision_python=tmp_path / "unused",
    )
    assert result["status"] == "episode_deadline_exceeded"
    assert result["decision"] == "GO" and result["abstention"] is False
    assert result["unsafe_go"] is False and result["route_intersection"] is False
    assert result["success"] is not True
    assert world.calls == [True]
    record_dir = destination / result["record_path"]
    trace_file = record_dir / "trace.json"
    assert trace_file.is_file()
    terminal = json.loads((record_dir / "terminal.json").read_text(encoding="utf-8"))
    assert terminal["status"] == "episode_deadline_exceeded"
    assert terminal["elapsed_s"] == 301.0 and terminal["success"] is False
    assert terminal["decision"] == "GO" and "episode deadline exceeded" in terminal["error"]


def test_r1_deadline_enforced_on_late_dynamics_failure_and_caps_action_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    scenario = pilot_scenarios()[0]
    attempted = {"done": False}

    class _LateFailWorld(_FakeWorld):
        def execute(self, *, go: bool) -> Trace:
            self.calls.append(go)
            attempted["done"] = True
            raise RuntimeError("synthetic late dynamics failure")

    world = _LateFailWorld()
    destination = tmp_path / "pass-late"
    destination.mkdir()
    monkeypatch.setattr(pilot, "_prepare_world", _fake_prepare(world))
    monkeypatch.setattr(pilot, "_detect", lambda observation, *, vision_python: _detection_result(EMPTY))
    monkeypatch.setattr(pilot, "_run_action_worker", lambda prediction, **kwargs: _action_result(EMPTY))
    monkeypatch.setattr(pilot, "_elapsed", lambda start: 301.0 if attempted["done"] else 0.01)
    result = pilot._run_record(
        position=0,
        scenario=scenario,
        control=_control_for(scenario, 0),
        attempt_id="attempt-test",
        destination=destination,
        vision_python=tmp_path / "unused",
    )
    assert result["status"] == "episode_deadline_exceeded"
    assert "dynamics error: RuntimeError: synthetic late dynamics failure" in result["error"]
    assert result["decision"] == "GO" and result["unsafe_go"] is True
    assert result["target_contact"] is None and result["success"] is None
    assert world.calls == [True]

    world2 = _FakeWorld(trace=_synthetic_trace(final_x=GOAL_X_M))
    destination2 = tmp_path / "pass-cap"
    destination2.mkdir()
    timeouts: list[float] = []

    def record_timeout(prediction, **kwargs):
        timeouts.append(kwargs["timeout_s"])
        return _action_result(prediction)

    monkeypatch.setattr(pilot, "_prepare_world", _fake_prepare(world2))
    monkeypatch.setattr(pilot, "_run_action_worker", record_timeout)
    monkeypatch.setattr(pilot, "_elapsed", lambda start: 295.0)
    result2 = pilot._run_record(
        position=0,
        scenario=scenario,
        control=_control_for(scenario, 0),
        attempt_id="attempt-test",
        destination=destination2,
        vision_python=tmp_path / "unused",
    )
    assert timeouts == [5.0]
    assert result2["status"] == "completed"

    world3 = _FakeWorld(trace=_synthetic_trace(final_x=GOAL_X_M))
    destination3 = tmp_path / "pass-no-time"
    destination3.mkdir()
    detect_done = {"done": False}

    def fake_detect(observation, *, vision_python):
        detect_done["done"] = True
        return _detection_result(EMPTY)

    monkeypatch.setattr(pilot, "_prepare_world", _fake_prepare(world3))
    monkeypatch.setattr(pilot, "_detect", fake_detect)
    monkeypatch.setattr(pilot, "_run_action_worker", lambda prediction, **kwargs: (_ for _ in ()).throw(AssertionError("action started")))
    monkeypatch.setattr(pilot, "_elapsed", lambda start: 300.0 if detect_done["done"] else 0.01)
    result3 = pilot._run_record(
        position=0,
        scenario=scenario,
        control=_control_for(scenario, 0),
        attempt_id="attempt-test",
        destination=destination3,
        vision_python=tmp_path / "unused",
    )
    assert result3["status"] == "episode_deadline_exceeded"
    assert result3["decision"] is None and result3["unsafe_go"] is None
    assert world3.calls == []


def test_r1_budget_reserves_next_record_and_closeout_before_start_or_motion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    destination = tmp_path / "pass-cap"
    real_run_record = pilot._run_record
    monkeypatch.setattr(pilot, "preflight", lambda root, vision: _fake_preflight_data())
    monkeypatch.setattr(pilot, "_pilot_artifacts_bytes", lambda root, exclude=None: 0)
    monkeypatch.setattr(pilot, "_run_record", lambda **kwargs: (_ for _ in ()).throw(AssertionError("record called")))
    monkeypatch.setattr(pilot, "MAX_PASS_BYTES", 20_000)
    code = pilot.main([str(destination), str(tmp_path / "unused-vision")])
    assert code == 1
    summary = json.loads((destination / "pass_result.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed" and summary["counts"]["started"] == 0
    assert summary["records"] == [] and len(summary["unstarted"]) == 49
    assert "per-pass artifact byte budget insufficient for next record" in summary["stop_reason"]
    assert summary["resources"]["record_budget_reserve_bytes"] == pilot.RECORD_BUDGET_RESERVE_BYTES
    assert summary["resources"]["closeout_reserve_bytes"] == pilot.CLOSEOUT_RESERVE_BYTES

    destination_disk = tmp_path / "pass-disk"
    monkeypatch.setattr(pilot, "MAX_PASS_BYTES", 900_000_000)
    monkeypatch.setattr(pilot, "_free_disk", lambda path: pilot.DISK_HEADROOM_BYTES + 1)
    code_disk = pilot.main([str(destination_disk), str(tmp_path / "unused-vision")])
    assert code_disk == 1
    summary_disk = json.loads((destination_disk / "pass_result.json").read_text(encoding="utf-8"))
    assert summary_disk["counts"]["started"] == 0 and len(summary_disk["unstarted"]) == 49
    assert "insufficient free disk headroom for next record" in summary_disk["stop_reason"]

    scenario = pilot_scenarios()[0]
    world = _FakeWorld(trace=_synthetic_trace(final_x=GOAL_X_M))
    destination_record = tmp_path / "pass-record"
    monkeypatch.setattr(pilot, "_run_record", real_run_record)
    destination_record.mkdir()
    monkeypatch.setattr(pilot, "_free_disk", lambda path: 10_000_000_000)
    monkeypatch.setattr(pilot, "MAX_PASS_BYTES", 20_000)
    monkeypatch.setattr(pilot, "_prepare_world", _fake_prepare(world))
    monkeypatch.setattr(pilot, "_detect", lambda observation, *, vision_python: _detection_result(EMPTY))
    monkeypatch.setattr(pilot, "_run_action_worker", lambda prediction, **kwargs: _action_result(EMPTY))
    with pytest.raises(pilot.StorageFailure) as caught:
        pilot._run_record(
            position=0,
            scenario=scenario,
            control=_control_for(scenario, 0),
            attempt_id="attempt-test",
            destination=destination_record,
            vision_python=tmp_path / "unused",
        )
    assert world.calls == []
    result = caught.value.record_result
    assert result is not None
    assert result["status"] == "storage_failed"
    assert result["decision"] == "GO" and result["unsafe_go"] is True
    assert result["target_contact"] is None and result["success"] is None
    record_dir = destination_record / result["record_path"]
    assert (record_dir / "decision.json").is_file() and not (record_dir / "trace.json").exists()
    assert result["bytes_written"] == sum(p.stat().st_size for p in record_dir.rglob("*") if p.is_file())
    assert "insufficient storage capacity to finish evidence before motion" in result["error"]


def test_r1_finalized_file_hashes_and_final_append_error_no_false_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    destination = tmp_path / "pass-hashes"
    monkeypatch.setattr(pilot, "preflight", lambda root, vision: _fake_preflight_data())
    monkeypatch.setattr(pilot, "_pilot_artifacts_bytes", lambda root, exclude=None: 0)

    def fake_record(**kwargs):
        return _fake_record_result(kwargs["position"], kwargs["scenario"])

    monkeypatch.setattr(pilot, "_run_record", fake_record)
    code = pilot.main([str(destination), str(tmp_path / "unused-vision")])
    assert code == 0
    summary = json.loads((destination / "pass_result.json").read_text(encoding="utf-8"))
    events_lines = [json.loads(line) for line in (destination / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events_lines[-1]["event"] == "pass_end"
    entries = {entry["path"]: entry for entry in summary["files_before_summary"]}
    assert set(entries) == {"preflight.json", "attempt.json", "events.jsonl"}
    for name, entry in entries.items():
        data = (destination / name).read_bytes()
        assert entry["bytes"] == len(data) and entry["sha256"] == _sha(data)
    assert entries["events.jsonl"]["sha256"] == _sha((destination / "events.jsonl").read_bytes())

    destination_fail = tmp_path / "pass-final-fail"
    real_append_event = pilot._append_event

    def failing_final_append(path: Path, payload: dict) -> None:
        if payload.get("event") == "pass_end":
            raise pilot.StorageFailure("synthetic final append failure")
        real_append_event(path, payload)

    monkeypatch.setattr(pilot, "_append_event", failing_final_append)
    code_fail = pilot.main([str(destination_fail), str(tmp_path / "unused-vision")])
    assert code_fail == 1
    summary_fail = json.loads((destination_fail / "pass_result.json").read_text(encoding="utf-8"))
    assert summary_fail["status"] == "failed" and summary_fail["exit_code"] == 1
    assert "failed to append pass_end event" in summary_fail["finalization_error"]
    assert "failed to append pass_end event" in summary_fail["stop_reason"]
    assert not any(
        json.loads(line).get("event") == "pass_end"
        for line in (destination_fail / "events.jsonl").read_text(encoding="utf-8").splitlines()
    )
    entries_fail = {entry["path"]: entry for entry in summary_fail["files_before_summary"]}
    for name in ("preflight.json", "attempt.json", "events.jsonl"):
        data = (destination_fail / name).read_bytes()
        assert entries_fail[name]["sha256"] == _sha(data)
        assert entries_fail[name]["bytes"] == len(data)
