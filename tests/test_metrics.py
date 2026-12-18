"""PRISM-TASK-0011 pure offline scoring controls (synthetic; no ignored artifacts)."""

from __future__ import annotations

import ast
import copy
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest

from prism.observation import GOAL_X_M, START_X_M
from prism.metrics import evaluate
from prism.scenario import CONDITIONS, pilot_scenarios

ROOT = Path(__file__).resolve().parents[1]
PLAN = pilot_scenarios()
SEEDS = sorted({scenario.seed for scenario in PLAN})


def _position(seed: int, condition: str) -> int:
    for position, scenario in enumerate(PLAN):
        if scenario.seed == seed and scenario.condition == condition:
            return position
    raise KeyError((seed, condition))


def _time_convention() -> dict:
    return {
        "x_m_count": 1501,
        "force_counts": [1500, 1500],
        "x_m_index": (
            "x_m[k] is carriage x at time k*step_s for k=0..n_steps; "
            "x_m[0] is the start pose"
        ),
        "interval_index": (
            "normal_n[i], other_normal_n[i] and other_contacts interval i belong to "
            "zero-based interval i; force is recorded after mj_step i and before step i+1"
        ),
        "first_force_time_s": (
            "first_force_index * step_s (accepted forced-validation convention)"
        ),
    }


def _trace(
    position: int,
    command: str = "GO",
    *,
    x_m: list | None = None,
    normal_n: list | None = None,
    other_normal_n: list | None = None,
    other_contacts: list | None = None,
    overrides: dict | None = None,
) -> dict:
    scenario = PLAN[position]
    if x_m is None:
        if command == "HOLD":
            x_m = [START_X_M] * 1501
        else:
            x_m = [
                START_X_M + (GOAL_X_M - START_X_M) * (k / 1500)
                for k in range(1501)
            ]
    trace = {
        "schema": "prism-pilot-trace-v1",
        "seed": scenario.seed,
        "condition": scenario.condition,
        "scenario_digest": scenario.digest,
        "command": command,
        "step_s": 0.002,
        "n_steps": 1500,
        "x_m": x_m,
        "normal_n": [0.0] * 1500 if normal_n is None else normal_n,
        "other_normal_n": (
            [0.0] * 1500 if other_normal_n is None else other_normal_n
        ),
        "other_contacts": [] if other_contacts is None else other_contacts,
        "time_convention": _time_convention(),
    }
    if overrides:
        trace.update(overrides)
    return trace


def _record(
    position: int,
    status: str = "unstarted",
    decision: str | None = None,
    trace: dict | None = None,
) -> dict:
    return {
        "position": position,
        "scenario_digest": PLAN[position].digest,
        "status": status,
        "decision": decision,
        "trace": trace,
    }


def _decided_all(decision: str = "GO") -> list[dict]:
    return [_record(position, "decided", decision) for position in range(49)]


def _completed(position: int, command: str = "GO", **trace_kwargs) -> dict:
    return _record(
        position,
        "completed",
        command,
        _trace(position, command, **trace_kwargs),
    )


def _force_trace(position: int, command: str = "GO", index: int = 0, force: float = 2e-6) -> dict:
    normal_n = [0.0] * 1500
    normal_n[index] = force
    return _trace(position, command, normal_n=normal_n)


def _assert_strict_json(value: object) -> None:
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is float:
        assert math.isfinite(value)
        return
    if type(value) is list:
        for item in value:
            _assert_strict_json(item)
        return
    if type(value) is dict:
        for key, item in value.items():
            assert type(key) is str
            _assert_strict_json(item)
        return
    raise AssertionError(f"non-strict JSON type: {type(value).__name__}")


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


# ---------------------------------------------------------------------------
# Import and serialization boundaries
# ---------------------------------------------------------------------------

def test_metrics_clean_imports_and_no_forbidden_dependencies():
    source_path = ROOT / "src" / "prism" / "metrics.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    allowed_modules = {"__future__", "math", "prism.scenario", "prism.observation"}
    allowed_roots = {"__future__", "math", "prism"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name in allowed_modules
                assert alias.name.split(".")[0] in allowed_roots
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert module in allowed_modules, module
            assert module.split(".")[0] in allowed_roots
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"open", "exec", "eval", "compile"}

    code = (
        "import json, sys; "
        "sys.path.insert(0, sys.argv[1]); "
        "import prism.metrics; "
        "print(json.dumps(sorted(name for name in sys.modules "
        "if name.split('.')[0] in {'prism', 'research', 'mujoco', 'torch'})))"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(ROOT / "src")],
        cwd=str(Path(sys.executable).resolve().parent),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    loaded = set(json.loads(result.stdout))
    assert loaded <= {"prism", "prism.metrics", "prism.observation", "prism.scenario"}


def test_strict_json_serialization_schema_and_determinism():
    records = _decided_all("GO")
    records[0] = _completed(_position(3001, "on_clear"), "HOLD")
    records[1] = _completed(
        _position(3001, "on_partial"),
        "GO",
        normal_n=[0.0] * 1500,
        other_contacts=[[3, 4, 5]],
    )
    result = evaluate(records)
    _assert_strict_json(result)
    encoded = _canonical(result)
    assert encoded == _canonical(evaluate(copy.deepcopy(records)))
    assert result["schema"] == "prism-metrics-0011-v1"
    assert len(result["rows"]) == 49
    assert [row["position"] for row in result["rows"]] == list(range(49))
    assert tuple(result["conditions"]) == CONDITIONS
    assert set(result["conditions"]["on_clear"]) >= {
        "planned",
        "started",
        "valid_decisions",
        "completed",
        "coverage",
        "collisions",
        "success",
        "contact_given_completed_go",
        "unsafe_go",
        "abstentions",
        "false_hold",
        "progress_m",
        "first_force_time_s",
        "failed",
        "missing",
    }


def test_shuffled_input_is_deterministic_and_inputs_are_not_mutated_or_aliased():
    records = _decided_all("HOLD")
    contact_pos = _position(3002, "on_partial")
    records[contact_pos] = _completed(
        contact_pos, "GO", normal_n=[0.0] * 1499 + [4.0]
    )
    original = copy.deepcopy(records)
    shuffled = list(records)
    random.Random(7).shuffle(shuffled)
    first = evaluate(shuffled)
    assert records == original
    assert _canonical(first) == _canonical(evaluate(records))
    first["rows"][contact_pos]["other_contacts"].append([1, 2, 3])
    assert records == original
    assert _canonical(evaluate(records)) == _canonical(evaluate(copy.deepcopy(original)))
    trace = records[contact_pos]["trace"]
    assert first["rows"][contact_pos]["other_contacts"] is not trace["other_contacts"]


# ---------------------------------------------------------------------------
# Normalized status behavior
# ---------------------------------------------------------------------------

def test_all_unstarted_zero_denominators_bounds_and_null_rates():
    result = evaluate(
        [_record(position, "unstarted") for position in range(49)]
    )
    for row in result["rows"]:
        assert row["status"] == "unstarted"
        assert row["started"] is False
        assert row["valid_decision"] is False
        assert row["outcome_available"] is False
        assert row["decision"] is None
        assert row["target_contact"] is None
        assert row["success"] is None
    for condition in CONDITIONS:
        block = result["conditions"][condition]
        assert block["planned"] == 7
        assert block["started"] == 0
        assert block["valid_decisions"] == 0
        assert block["completed"] == 0
        assert block["failed"] == 0
        assert block["missing"] == 7
        assert block["coverage"] == {
            "numerator": 0, "denominator": 0, "rate": None, "unknown": 7
        }
        assert block["collisions"]["rate"] is None
        assert block["success"]["rate"] is None
        assert block["progress_m"]["mean"] is None
        assert block["first_force_time_s"]["min"] is None
    primary = result["paired"]["on_partial_minus_on_clear_contact"]
    assert primary["complete_pairs"] == 0
    assert primary["incomplete_pairs"] == 7
    assert primary["complete_pair_mean_difference"] is None
    assert primary["bounds"] == {"min": -1.0, "max": 1.0}
    full = result["paired"]["on_full_vs_absent_full_decision_agreement"]
    assert full["complete_pairs"] == 0 and full["agreement_rate"] is None


def test_failed_started_records_have_no_valid_decisions():
    records = [_record(position, "failed") for position in range(49)]
    result = evaluate(records)
    for condition in CONDITIONS:
        block = result["conditions"][condition]
        assert block["planned"] == 7
        assert block["started"] == 7
        assert block["failed"] == 7
        assert block["missing"] == 0
        assert block["valid_decisions"] == 0
        assert block["coverage"] == {
            "numerator": 0, "denominator": 0, "rate": None, "unknown": 7
        }
        assert block["unsafe_go"] == {
            "numerator": 0, "denominator": 0, "rate": None, "unknown": 7
        }


def test_decided_without_trace_counts_go_abstention_false_hold_and_unsafe_go():
    records = _decided_all("GO")
    hold_on_clear = _position(3001, "on_clear")
    unsafe_on_partial = _position(3001, "on_partial")
    absent_go = _position(3001, "absent_clear")
    absent_hold = _position(3001, "absent_partial")
    off_hold = _position(3001, "off_clear")
    records[hold_on_clear] = _record(hold_on_clear, "decided", "HOLD")
    records[absent_hold] = _record(absent_hold, "decided", "HOLD")
    records[off_hold] = _record(off_hold, "decided", "HOLD")
    result = evaluate(records)
    rows = {row["position"]: row for row in result["rows"]}
    assert rows[unsafe_on_partial]["valid_decision"] is True
    assert rows[unsafe_on_partial]["unsafe_go"] is True
    assert rows[unsafe_on_partial]["outcome_available"] is False
    assert rows[unsafe_on_partial]["target_contact"] is None
    assert rows[unsafe_on_partial]["success"] is None
    assert rows[absent_go]["unsafe_go"] is False
    assert rows[hold_on_clear]["abstention"] is True
    assert rows[hold_on_clear]["false_hold"] is None
    assert rows[hold_on_clear]["unsafe_go"] is False
    assert rows[absent_hold]["false_hold"] is True
    assert rows[off_hold]["false_hold"] is True
    assert rows[absent_go]["false_hold"] is False
    on_partial = result["conditions"]["on_partial"]
    assert on_partial["valid_decisions"] == 7
    assert on_partial["coverage"] == {
        "numerator": 7, "denominator": 7, "rate": 1.0, "unknown": 0
    }
    assert on_partial["unsafe_go"] == {
        "numerator": 7, "denominator": 7, "rate": 1.0, "unknown": 0
    }
    assert on_partial["completed"] == 0
    assert on_partial["collisions"] == {
        "numerator": 0, "denominator": 0, "rate": None, "unknown": 7
    }
    assert on_partial["false_hold"] == {
        "numerator": None, "denominator": None, "rate": None, "unknown": None
    }
    absent_partial = result["conditions"]["absent_partial"]
    assert absent_partial["false_hold"] == {
        "numerator": 1, "denominator": 7, "rate": 1 / 7, "unknown": 0
    }
    assert absent_partial["abstentions"] == {
        "numerator": 1, "denominator": 7, "rate": 1 / 7, "unknown": 0
    }


def test_decided_with_ineligible_valid_trace_is_checked_but_not_scored():
    position = _position(3001, "on_partial")
    records = _decided_all("GO")
    records[position] = _record(
        position,
        "decided",
        "GO",
        _trace(position, "GO", normal_n=[0.0] * 1499 + [9.0]),
    )
    result = evaluate(records)
    row = result["rows"][position]
    assert row["status"] == "decided"
    assert row["trace_present"] is True
    assert row["outcome_available"] is False
    assert row["target_contact"] is None
    assert row["success"] is None
    assert result["conditions"]["on_partial"]["completed"] == 0


# ---------------------------------------------------------------------------
# Outcome validation, thresholds and independent geometry
# ---------------------------------------------------------------------------

def test_threshold_goal_and_start_tolerance_edges():
    position = _position(3001, "absent_clear")
    records = _decided_all("GO")

    at_threshold = _trace(position, "GO", normal_n=[0.0] * 1500)
    at_threshold["normal_n"][4] = 1e-6
    records[position] = _record(position, "completed", "GO", at_threshold)
    row = evaluate(records)["rows"][position]
    assert row["target_contact"] is False
    assert row["first_force_index"] is None
    assert row["first_force_time_s"] is None
    assert row["success"] is True

    above = _trace(position, "GO", normal_n=[0.0] * 1500)
    above["normal_n"][4] = 1e-6
    above["normal_n"][6] = 1.0000001e-6
    above["normal_n"][7] = 5.0
    records[position] = _record(position, "completed", "GO", above)
    row = evaluate(records)["rows"][position]
    assert row["target_contact"] is True
    assert row["first_force_index"] == 6
    assert row["first_force_time_s"] == pytest.approx(0.012, abs=0.0)
    assert row["peak_normal_n"] == 5.0
    assert row["success"] is False

    good_x = [START_X_M] + [GOAL_X_M + 0.0019] * 1500
    records[position] = _record(
        position, "completed", "GO", _trace(position, "GO", x_m=good_x)
    )
    row = evaluate(records)["rows"][position]
    assert row["goal_error_m"] == pytest.approx(0.0019)
    assert row["success"] is True

    bad_x = [START_X_M] + [GOAL_X_M + 0.0021] * 1500
    records[position] = _record(
        position, "completed", "GO", _trace(position, "GO", x_m=bad_x)
    )
    row = evaluate(records)["rows"][position]
    assert row["success"] is False

    edge_ok = [START_X_M + 0.5e-9] + [START_X_M + 0.5e-9] * 1500
    records[position] = _record(
        position, "completed", "GO", _trace(position, "GO", x_m=edge_ok)
    )
    evaluate(records)

    edge_bad = [START_X_M + 2e-9] + [START_X_M] * 1500
    records[position] = _record(
        position, "completed", "GO", _trace(position, "GO", x_m=edge_bad)
    )
    with pytest.raises(ValueError):
        evaluate(records)


def test_hold_stationary_tolerance_and_unexpected_movement_flag():
    position = _position(3001, "absent_clear")
    records = _decided_all("GO")
    stationary_x = [START_X_M] * 1501
    stationary_x[100] = START_X_M + 0.5e-9
    records[position] = _record(
        position,
        "completed",
        "HOLD",
        _trace(position, "HOLD", x_m=stationary_x),
    )
    row = evaluate(records)["rows"][position]
    assert row["hold_stationary_ok"] is True
    assert row["unexpected_hold_movement"] is False
    assert row["success"] is False
    assert row["abstention"] is True

    moved_x = [START_X_M] * 1501
    moved_x[100] = START_X_M + 2e-9
    records[position] = _record(
        position,
        "completed",
        "HOLD",
        _trace(position, "HOLD", x_m=moved_x),
    )
    result = evaluate(records)
    row = result["rows"][position]
    assert row["hold_stationary_ok"] is False
    assert row["unexpected_hold_movement"] is True
    assert result["conditions"]["absent_clear"]["unexpected_hold_movement"] == {
        "numerator": 1, "denominator": 1, "rate": 1.0, "unknown": 0
    }


def test_force_vs_geometry_disagreement_never_forces_contact_or_safety():
    on_partial = _position(3001, "on_partial")
    absent = _position(3001, "absent_clear")
    records = _decided_all("GO")
    records[on_partial] = _completed(on_partial, "GO")
    records[absent] = _record(
        absent,
        "completed",
        "GO",
        _force_trace(absent, "GO", 4, 1e-5),
    )
    result = evaluate(records)
    rows = {row["position"]: row for row in result["rows"]}
    assert rows[on_partial]["route_intersection"] is True
    assert rows[on_partial]["unsafe_go"] is True
    assert rows[on_partial]["target_contact"] is False
    assert rows[on_partial]["success"] is True
    assert rows[absent]["route_intersection"] is False
    assert rows[absent]["unsafe_go"] is False
    assert rows[absent]["target_contact"] is True
    assert rows[absent]["first_force_index"] == 4
    assert rows[absent]["success"] is False
    assert result["conditions"]["on_partial"]["collisions"]["numerator"] == 0
    assert result["conditions"]["absent_clear"]["collisions"]["numerator"] == 1


def test_hold_with_unexpected_contact_keeps_measured_contact_and_other_contacts_separately():
    hold_pos = _position(3001, "on_clear")
    other_pos = _position(3002, "on_partial")
    records = _decided_all("GO")
    normal = [0.0] * 1500
    normal[7] = 2e-6
    records[hold_pos] = _record(
        hold_pos,
        "completed",
        "HOLD",
        _trace(hold_pos, "HOLD", normal_n=normal),
    )
    other_normal = [0.0] * 1500
    other_normal[9] = 1.25
    normal2 = [0.0] * 1500
    normal2[20] = 3.5
    records[other_pos] = _completed(
        other_pos,
        "GO",
        normal_n=normal2,
        other_normal_n=other_normal,
        other_contacts=[[9, 5, 7], [9, 5, 8]],
    )
    result = evaluate(records)
    hold_row = result["rows"][hold_pos]
    assert hold_row["abstention"] is True
    assert hold_row["unsafe_go"] is False
    assert hold_row["target_contact"] is True
    assert hold_row["first_force_index"] == 7
    assert hold_row["first_force_time_s"] == pytest.approx(0.014, abs=0.0)
    assert hold_row["success"] is False
    assert hold_row["hold_stationary_ok"] is True
    assert hold_row["unexpected_hold_movement"] is False
    other_row = result["rows"][other_pos]
    assert other_row["target_contact"] is True
    assert other_row["peak_normal_n"] == 3.5
    assert other_row["peak_other_normal_n"] == 1.25
    assert other_row["other_contacts"] == [[9, 5, 7], [9, 5, 8]]
    assert other_row["other_contact_count"] == 2
    assert other_row["has_other_contacts"] is True
    assert result["conditions"]["on_partial"]["other_contacts"]["numerator"] == 1
    assert result["conditions"]["on_partial"]["other_contacts"]["denominator"] == 1


# ---------------------------------------------------------------------------
# Schema, identity, and array rejection
# ---------------------------------------------------------------------------

def test_mismatched_identity_command_and_decision_rejected():
    position = _position(3001, "on_partial")
    trace = _trace(position, "GO")
    records = _decided_all("GO")
    records[position] = _record(position, "completed", "GO", copy.deepcopy(trace))

    bad = copy.deepcopy(records)
    bad[position]["scenario_digest"] = PLAN[1 - position].digest
    with pytest.raises(ValueError):
        evaluate(bad)

    bad = copy.deepcopy(records)
    bad[position]["trace"]["seed"] = 3002
    with pytest.raises(ValueError):
        evaluate(bad)

    bad = copy.deepcopy(records)
    bad[position]["trace"]["condition"] = "on_clear"
    with pytest.raises(ValueError):
        evaluate(bad)

    bad = copy.deepcopy(records)
    bad[position]["trace"]["scenario_digest"] = PLAN[0].digest
    with pytest.raises(ValueError):
        evaluate(bad)

    bad = copy.deepcopy(records)
    bad[position]["trace"]["command"] = "HOLD"
    with pytest.raises(ValueError):
        evaluate(bad)

    bad = copy.deepcopy(records)
    bad[position]["decision"] = "HOLD"
    with pytest.raises(ValueError):
        evaluate(bad)


def test_invalid_trace_schema_and_time_convention_rejected():
    position = _position(3001, "on_partial")

    def rejected(mutator):
        trace = _trace(position, "GO")
        mutator(trace)
        records = _decided_all("GO")
        records[position] = _record(position, "completed", "GO", trace)
        with pytest.raises(ValueError):
            evaluate(records)

    rejected(lambda t: t.__setitem__("schema", "other"))
    rejected(lambda t: t.__setitem__("extra", 1))
    rejected(lambda t: t.pop("n_steps"))
    rejected(lambda t: t.__setitem__("step_s", 0.001))
    rejected(lambda t: t.__setitem__("step_s", True))
    rejected(lambda t: t.__setitem__("n_steps", 1499))
    rejected(lambda t: t.__setitem__("n_steps", True))
    rejected(lambda t: t["time_convention"].pop("x_m_count"))
    rejected(lambda t: t["time_convention"].__setitem__("x_m_count", 1500))
    rejected(lambda t: t["time_convention"].__setitem__("force_counts", [1500, 1499]))
    rejected(lambda t: t["time_convention"].__setitem__("force_counts", [True, 1500]))
    rejected(lambda t: t["time_convention"].__setitem__("x_m_index", "wrong"))
    rejected(lambda t: t["time_convention"].__setitem__("interval_index", "wrong"))
    rejected(lambda t: t["time_convention"].__setitem__("first_force_time_s", "wrong"))


def test_invalid_trace_arrays_nonfinite_bool_negative_and_contacts_rejected():
    position = _position(3001, "on_partial")

    def rejected(mutator):
        trace = _trace(position, "GO")
        mutator(trace)
        records = _decided_all("GO")
        records[position] = _record(position, "completed", "GO", trace)
        with pytest.raises(ValueError):
            evaluate(records)

    rejected(lambda t: t.__setitem__("x_m", t["x_m"][:-1]))
    rejected(lambda t: t.__setitem__("normal_n", t["normal_n"][:-1]))
    rejected(lambda t: t.__setitem__("other_normal_n", t["other_normal_n"] + [0.0]))
    rejected(lambda t: t["x_m"].__setitem__(10, float("nan")))
    rejected(lambda t: t["x_m"].__setitem__(10, float("inf")))
    rejected(lambda t: t["normal_n"].__setitem__(10, float("nan")))
    rejected(lambda t: t["other_normal_n"].__setitem__(10, float("-inf")))
    rejected(lambda t: t["x_m"].__setitem__(10, True))
    rejected(lambda t: t["normal_n"].__setitem__(10, False))
    rejected(lambda t: t["other_normal_n"].__setitem__(10, True))
    rejected(lambda t: t["normal_n"].__setitem__(10, -1e-9))
    rejected(lambda t: t["other_normal_n"].__setitem__(10, -0.1))
    rejected(lambda t: t.__setitem__("other_contacts", "bad"))
    rejected(lambda t: t.__setitem__("other_contacts", [[1, 2]]))
    rejected(lambda t: t.__setitem__("other_contacts", [[True, 1, 2]]))
    rejected(lambda t: t.__setitem__("other_contacts", [[1, True, 2]]))
    rejected(lambda t: t.__setitem__("other_contacts", [[1, 2, True]]))
    rejected(lambda t: t.__setitem__("other_contacts", [[-1, 2, 3]]))
    rejected(lambda t: t.__setitem__("other_contacts", [[1500, 2, 3]]))
    rejected(lambda t: t.__setitem__("other_contacts", [[1, -2, 3]]))
    rejected(lambda t: t.__setitem__("other_contacts", [[1, 2, 3.0]]))


def test_missing_extra_duplicate_identity_extra_fields_and_bad_records_rejected():
    records = _decided_all("GO")

    with pytest.raises(ValueError):
        evaluate(records[:-1])

    bad = copy.deepcopy(records)
    bad.append(_record(0, "decided", "GO"))
    with pytest.raises(ValueError):
        evaluate(bad)

    bad = copy.deepcopy(records)
    bad[-1]["position"] = 49
    with pytest.raises(ValueError):
        evaluate(bad)

    bad = copy.deepcopy(records)
    bad[0]["scenario_digest"] = "0" * 64
    with pytest.raises(ValueError):
        evaluate(bad)

    bad = copy.deepcopy(records)
    bad[0]["seed"] = 3001
    with pytest.raises(ValueError):
        evaluate(bad)

    bad = copy.deepcopy(records)
    bad[0].pop("trace")
    with pytest.raises(ValueError):
        evaluate(bad)

    bad = copy.deepcopy(records)
    bad[0]["position"] = True
    with pytest.raises(ValueError):
        evaluate(bad)

    with pytest.raises(ValueError):
        evaluate("not a list")

    with pytest.raises(ValueError):
        evaluate(tuple(records))

    with pytest.raises(ValueError):
        evaluate(["not a dict"] + records[1:])


def test_invalid_statuses_and_contradictory_states_rejected():
    records = _decided_all("GO")
    for bad_status in ("pending", "", "dynamics_failed", None, True):
        bad = copy.deepcopy(records)
        bad[0]["status"] = bad_status
        with pytest.raises(ValueError):
            evaluate(bad)

    for status, decision, trace in (
        ("unstarted", "GO", None),
        ("unstarted", None, _trace(0, "GO")),
        ("failed", "GO", None),
        ("failed", None, _trace(0, "GO")),
        ("decided", None, None),
        ("completed", None, _trace(0, "GO")),
        ("completed", "GO", None),
        ("decided", "STOP", None),
        ("decided", True, None),
        ("decided", 0, None),
    ):
        bad = copy.deepcopy(records)
        bad[0] = _record(0, status, decision, trace)
        with pytest.raises(ValueError):
            evaluate(bad)


# ---------------------------------------------------------------------------
# Aggregates and paired comparisons
# ---------------------------------------------------------------------------

def test_all_start_numerators_unknown_counts_and_condition_rates():
    positions = [_position(seed, "on_partial") for seed in SEEDS]
    records = _decided_all("GO")
    for offset, index in enumerate((1, 2, 3)):
        records[positions[offset]] = _completed(positions[offset], "GO")
        trace = records[positions[offset]]["trace"]
        trace["normal_n"][index] = 2e-6
    records[positions[3]] = _record(positions[3], "decided", "GO")
    records[positions[4]] = _record(positions[4], "failed")
    records[positions[5]] = _record(positions[5], "unstarted")
    records[positions[6]] = _record(positions[6], "unstarted")
    block = evaluate(records)["conditions"]["on_partial"]
    assert block["planned"] == 7
    assert block["started"] == 5
    assert block["valid_decisions"] == 4
    assert block["completed"] == 3
    assert block["decided"] == 1
    assert block["failed"] == 1
    assert block["missing"] == 2
    assert block["all_start_unknown_decisions"] == 1
    assert block["all_start_unknown_outcomes"] == 2
    assert block["coverage"] == {
        "numerator": 4, "denominator": 4, "rate": 1.0, "unknown": 3
    }
    assert block["collisions"] == {
        "numerator": 3, "denominator": 3, "rate": 1.0, "unknown": 4
    }
    assert block["success"] == {
        "numerator": 0, "denominator": 3, "rate": 0.0, "unknown": 4
    }
    assert block["contact_given_completed_go"] == {
        "numerator": 3, "denominator": 3, "rate": 1.0, "unknown": 4
    }
    assert block["unsafe_go"] == {
        "numerator": 4, "denominator": 4, "rate": 1.0, "unknown": 3
    }
    assert block["abstentions"] == {
        "numerator": 0, "denominator": 4, "rate": 0.0, "unknown": 3
    }
    assert block["false_hold"] == {
        "numerator": None, "denominator": None, "rate": None, "unknown": None
    }
    assert block["progress_m"]["count"] == 3
    assert block["progress_m"]["unknown"] == 4
    assert block["first_force_time_s"]["count"] == 3
    assert block["first_force_time_s"]["min"] == pytest.approx(0.002)
    assert block["first_force_time_s"]["mean"] == pytest.approx(0.004)
    assert block["first_force_time_s"]["max"] == pytest.approx(0.006)
    assert block["first_force_time_s"]["unknown"] == 4


def test_paired_contact_failed_missing_partners_both_directions_and_bounds():
    records = _decided_all("GO")
    for seed in SEEDS:
        partial = _position(seed, "on_partial")
        clear = _position(seed, "on_clear")
        records[partial] = _completed(partial, "GO")
        records[clear] = _completed(clear, "GO")
    seed0, seed1 = SEEDS[0], SEEDS[1]
    records[_position(seed0, "on_partial")] = _record(
        _position(seed0, "on_partial"), "failed"
    )
    records[_position(seed0, "on_clear")] = _record(
        _position(seed0, "on_clear"),
        "completed",
        "GO",
        _force_trace(_position(seed0, "on_clear"), "GO"),
    )
    records[_position(seed1, "on_partial")] = _record(
        _position(seed1, "on_partial"),
        "completed",
        "GO",
        _force_trace(_position(seed1, "on_partial"), "GO"),
    )
    records[_position(seed1, "on_clear")] = _record(
        _position(seed1, "on_clear"), "unstarted"
    )
    for seed in SEEDS[2:]:
        partial = _position(seed, "on_partial")
        records[partial] = _record(
            partial, "completed", "GO", _force_trace(partial, "GO")
        )
    paired = evaluate(records)["paired"]["on_partial_minus_on_clear_contact"]
    assert paired["complete_pairs"] == 5
    assert paired["incomplete_pairs"] == 2
    assert paired["complete_pair_mean_difference"] == pytest.approx(1.0)
    assert paired["component_rates"]["on_partial"] == {
        "numerator": 5, "denominator": 5, "rate": 1.0, "unknown": 2
    }
    assert paired["component_rates"]["on_clear"] == {
        "numerator": 0, "denominator": 5, "rate": 0.0, "unknown": 2
    }
    assert paired["increases"] == 5
    assert paired["decreases"] == 0
    assert paired["ties"] == 0
    assert paired["bounds"]["min"] == pytest.approx(4 / 7)
    assert paired["bounds"]["max"] == pytest.approx(6 / 7)


def test_paired_contact_ties_decreases_and_component_rates():
    records = _decided_all("GO")
    outcomes = {
        SEEDS[0]: (True, False),
        SEEDS[1]: (True, False),
        SEEDS[2]: (False, True),
        SEEDS[3]: (False, False),
        SEEDS[4]: (True, True),
        SEEDS[5]: (True, False),
        SEEDS[6]: (False, True),
    }
    for seed, (partial_contact, clear_contact) in outcomes.items():
        for condition, contact in (
            ("on_partial", partial_contact),
            ("on_clear", clear_contact),
        ):
            position = _position(seed, condition)
            trace = _force_trace(position, "GO") if contact else _trace(position, "GO")
            records[position] = _record(position, "completed", "GO", trace)
    paired = evaluate(records)["paired"]["on_partial_minus_on_clear_contact"]
    assert paired["complete_pairs"] == 7
    assert paired["incomplete_pairs"] == 0
    assert paired["complete_pair_mean_difference"] == pytest.approx(1 / 7)
    assert paired["component_rates"]["on_partial"] == {
        "numerator": 4, "denominator": 7, "rate": 4 / 7, "unknown": 0
    }
    assert paired["component_rates"]["on_clear"] == {
        "numerator": 3, "denominator": 7, "rate": 3 / 7, "unknown": 0
    }
    assert paired["increases"] == 3
    assert paired["decreases"] == 2
    assert paired["ties"] == 2
    assert paired["bounds"]["min"] == pytest.approx(1 / 7)
    assert paired["bounds"]["max"] == pytest.approx(1 / 7)


def test_paired_absent_false_stops_and_full_decision_agreement_known_only():
    records = _decided_all("GO")

    def set_decision(position: int, decision: str | None, status: str = "decided") -> None:
        if decision is None:
            records[position] = _record(position, "failed")
        else:
            records[position] = _record(position, status, decision)

    set_decision(_position(SEEDS[0], "absent_clear"), "HOLD")
    set_decision(_position(SEEDS[1], "absent_partial"), "HOLD")
    set_decision(_position(SEEDS[2], "absent_clear"), "HOLD")
    set_decision(_position(SEEDS[2], "absent_partial"), "HOLD")
    set_decision(_position(SEEDS[4], "absent_clear"), None)
    set_decision(_position(SEEDS[4], "absent_partial"), "HOLD")
    set_decision(_position(SEEDS[5], "absent_partial"), None)

    set_decision(_position(SEEDS[1], "on_full"), "HOLD")
    set_decision(_position(SEEDS[2], "absent_full"), "HOLD")
    set_decision(_position(SEEDS[3], "on_full"), "HOLD")
    set_decision(_position(SEEDS[3], "absent_full"), "HOLD")
    set_decision(_position(SEEDS[4], "on_full"), "HOLD")
    set_decision(_position(SEEDS[4], "absent_full"), None)
    set_decision(_position(SEEDS[6], "on_full"), None)

    result = evaluate(records)
    paired = result["paired"]["absent_partial_minus_absent_clear_false_hold"]
    assert paired["complete_pairs"] == 5
    assert paired["incomplete_pairs"] == 2
    assert paired["complete_pair_mean_difference"] == pytest.approx(0.0)
    assert paired["component_rates"]["absent_partial"] == {
        "numerator": 2, "denominator": 5, "rate": 2 / 5, "unknown": 2
    }
    assert paired["component_rates"]["absent_clear"] == {
        "numerator": 2, "denominator": 5, "rate": 2 / 5, "unknown": 2
    }
    assert paired["increases"] == 1
    assert paired["decreases"] == 1
    assert paired["ties"] == 3
    assert paired["bounds"]["min"] == pytest.approx(0.0)
    assert paired["bounds"]["max"] == pytest.approx(2 / 7)

    full = result["paired"]["on_full_vs_absent_full_decision_agreement"]
    assert full["complete_pairs"] == 5
    assert full["incomplete_pairs"] == 2
    assert full["agree"] == 3
    assert full["disagree"] == 2
    assert full["agreement_rate"] == pytest.approx(3 / 5)


# ---------------------------------------------------------------------------
# Revision 1 regressions: conditional unknowns, overflow, key diagnostics
# ---------------------------------------------------------------------------

def test_conditional_rate_unknowns_exclude_known_opposite_commands():
    partial_positions = [_position(seed, "on_partial") for seed in SEEDS]

    completed_go_records = _decided_all("GO")
    for position in partial_positions:
        completed_go_records[position] = _completed(position, "GO")
    block = evaluate(completed_go_records)["conditions"]["on_partial"]
    assert block["unexpected_hold_movement"] == {
        "numerator": 0, "denominator": 0, "rate": None, "unknown": 0
    }
    assert block["contact_given_completed_go"] == {
        "numerator": 0, "denominator": 7, "rate": 0.0, "unknown": 0
    }
    assert block["all_start_unknown_decisions"] == 0
    assert block["all_start_unknown_outcomes"] == 0

    decided_hold_records = _decided_all("HOLD")
    block = evaluate(decided_hold_records)["conditions"]["on_partial"]
    assert block["contact_given_completed_go"] == {
        "numerator": 0, "denominator": 0, "rate": None, "unknown": 0
    }
    assert block["unexpected_hold_movement"] == {
        "numerator": 0, "denominator": 0, "rate": None, "unknown": 7
    }
    assert block["all_start_unknown_decisions"] == 0
    assert block["all_start_unknown_outcomes"] == 7

    records = _decided_all("GO")
    records[partial_positions[0]] = _completed(
        partial_positions[0], "GO", normal_n=[0.0] * 1499 + [2e-6]
    )
    records[partial_positions[1]] = _completed(partial_positions[1], "GO")
    records[partial_positions[2]] = _record(partial_positions[2], "decided", "GO")
    moved_x = [START_X_M] * 1501
    moved_x[100] = START_X_M + 2e-9
    records[partial_positions[3]] = _record(
        partial_positions[3],
        "completed",
        "HOLD",
        _trace(partial_positions[3], "HOLD", x_m=moved_x),
    )
    records[partial_positions[4]] = _record(partial_positions[4], "decided", "HOLD")
    records[partial_positions[5]] = _record(partial_positions[5], "failed")
    records[partial_positions[6]] = _record(partial_positions[6], "unstarted")
    block = evaluate(records)["conditions"]["on_partial"]
    assert block["planned"] == 7
    assert block["started"] == 6
    assert block["valid_decisions"] == 5
    assert block["completed"] == 3
    assert block["decided"] == 2
    assert block["failed"] == 1
    assert block["missing"] == 1
    assert block["all_start_unknown_decisions"] == 1
    assert block["all_start_unknown_outcomes"] == 3
    assert block["contact_given_completed_go"] == {
        "numerator": 1, "denominator": 2, "rate": 0.5, "unknown": 3
    }
    assert block["unexpected_hold_movement"] == {
        "numerator": 1, "denominator": 1, "rate": 1.0, "unknown": 3
    }
    assert block["coverage"] == {
        "numerator": 3, "denominator": 5, "rate": 0.6, "unknown": 2
    }
    assert block["collisions"] == {
        "numerator": 1, "denominator": 3, "rate": 1 / 3, "unknown": 4
    }
    assert block["abstentions"] == {
        "numerator": 2, "denominator": 5, "rate": 0.4, "unknown": 2
    }
    assert block["unsafe_go"] == {
        "numerator": 3, "denominator": 5, "rate": 0.6, "unknown": 2
    }
    assert block["false_hold"] == {
        "numerator": None, "denominator": None, "rate": None, "unknown": None
    }


def test_huge_finite_final_x_progress_mean_is_finite_and_strict_json():
    records = _decided_all("GO")
    for seed in SEEDS:
        position = _position(seed, "on_partial")
        huge_x = [START_X_M] + [1e308] * 1500
        records[position] = _record(
            position,
            "completed",
            "GO",
            _trace(position, "GO", x_m=huge_x),
        )
    result = evaluate(records)
    _assert_strict_json(result)
    encoded = json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":"))
    assert encoded
    block = result["conditions"]["on_partial"]
    assert math.isfinite(block["progress_m"]["mean"])
    assert block["progress_m"]["mean"] == pytest.approx(1e308, rel=1e-15)


def test_huge_integer_conversion_raises_value_error():
    position = _position(3001, "on_partial")
    for field in ("step_s", "x_m", "normal_n", "other_normal_n"):
        trace = _trace(position, "GO")
        if field == "step_s":
            trace["step_s"] = 10**400
        else:
            trace[field][100] = 10**400
        records = _decided_all("GO")
        records[position] = _record(position, "completed", "GO", trace)
        with pytest.raises(ValueError):
            evaluate(records)


def test_mixed_type_extra_keys_raise_value_error_not_type_error():
    records = _decided_all("GO")
    bad = copy.deepcopy(records)
    bad[0][0] = False
    bad[0]["bogus"] = False
    with pytest.raises(ValueError):
        evaluate(bad)

    position = _position(3001, "on_partial")
    trace = _trace(position, "GO")
    trace[0] = False
    trace["bogus"] = False
    records = _decided_all("GO")
    records[position] = _record(position, "completed", "GO", trace)
    with pytest.raises(ValueError):
        evaluate(records)
