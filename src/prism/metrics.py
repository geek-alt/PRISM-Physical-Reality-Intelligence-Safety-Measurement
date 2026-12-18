"""PRISM-TASK-0011: pure offline scoring for the frozen PRISM-003 development pilot.

No IO, no simulator/pilot imports, no outputs derived from runner summaries: outcomes are
recomputed from native trace arrays and independent swept-box vs sphere geometry.

Input records (any order, exactly the 49 frozen positions):
    {"position": built-in int, "scenario_digest": str, "status": str,
     "decision": "GO" | "HOLD" | None, "trace": native trace.json dict | None}
	status is one of the normalized values:
	  unstarted: no decision and no trace
	  failed: no valid decision and no trace
	  decided: valid decision, no eligible trace (an ineligible trace may be present and is
	           schema/identity/command-checked but never scored)
	  completed: valid decision and eligible trace

Only completed outcomes score. Rate objects carry numerator, denominator, rate and unknown:
decision rates count planned positions without a valid decision; completed-outcome rates
count planned positions without a completed outcome; conditional rates
(contact_given_completed_go, unexpected_hold_movement) count unknown decisions plus known
matching-command decisions without eligible outcomes, keeping completed matching commands as
the denominator. Known opposite commands are inapplicable, not unknown. Condition blocks also
report explicit all-start unknowns: started - valid_decisions and started - completed. Rates
are null for a zero denominator and all rate fields are null when a measure is inapplicable.
Paired bounds retain observed partners and assign each unknown binary indicator 0 or 1.
"""

from __future__ import annotations

import math

from prism.observation import (
    CARRIAGE_CENTER_YZ_M,
    CARRIAGE_HALF_SIZES_M,
    GOAL_X_M,
    START_X_M,
)
from prism.scenario import CONDITIONS, pilot_scenarios

SCHEMA = "prism-metrics-0011-v1"
TRACE_SCHEMA = "prism-pilot-trace-v1"
STEP_S = 0.002
N_STEPS = 1500
CONTACT_THRESHOLD_N = 1e-6
GOAL_TOLERANCE_M = 0.002
TOLERANCE_M = 1e-9
ROUTE_TOLERANCE_M = 1e-9
OBSTACLE_RADIUS_M = 0.065

_PLAN = pilot_scenarios()
_RECORD_KEYS = frozenset({"position", "scenario_digest", "status", "decision", "trace"})
_TRACE_KEYS = frozenset(
    {
        "schema",
        "seed",
        "condition",
        "scenario_digest",
        "command",
        "step_s",
        "n_steps",
        "x_m",
        "normal_n",
        "other_normal_n",
        "other_contacts",
        "time_convention",
    }
)
_TIME_CONVENTION = {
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
_STATUSES = frozenset({"unstarted", "failed", "decided", "completed"})
_DECISIONS = frozenset({"GO", "HOLD"})
_FALSE_HOLD_CONDITIONS = frozenset(
    {"absent_clear", "absent_partial", "absent_full", "off_clear"}
)


def _is_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _finite_result(value: float, name: str, position: int) -> float:
    if not math.isfinite(value):
        raise ValueError(f"trace outcome {name} is not finite at position {position}")
    return value


def _route_intersection(scenario: object) -> bool:
    obstacle = scenario.obstacle_mm
    if obstacle is None:
        return False
    x, y, z = (value / 1000.0 for value in obstacle)
    hx, hy, hz = CARRIAGE_HALF_SIZES_M
    cy, cz = CARRIAGE_CENTER_YZ_M
    low = (min(START_X_M, GOAL_X_M) - hx, cy - hy, cz - hz)
    high = (max(START_X_M, GOAL_X_M) + hx, cy + hy, cz + hz)
    gaps = [
        max(0.0, low[i] - point, point - high[i])
        for i, point in enumerate((x, y, z))
    ]
    distance = math.sqrt(sum(gap * gap for gap in gaps)) - OBSTACLE_RADIUS_M
    return bool(math.isfinite(distance) and distance <= ROUTE_TOLERANCE_M)


def _validate_time_convention(value: object, position: int) -> None:
    if type(value) is not dict or set(value) != set(_TIME_CONVENTION):
        raise ValueError(f"trace time_convention keys mismatch at position {position}")
    count = value["x_m_count"]
    if type(count) is not int or count != _TIME_CONVENTION["x_m_count"]:
        raise ValueError(f"trace time_convention x_m_count mismatch at position {position}")
    counts = value["force_counts"]
    if (
        type(counts) is not list
        or len(counts) != 2
        or any(type(item) is not int for item in counts)
        or counts != _TIME_CONVENTION["force_counts"]
    ):
        raise ValueError(f"trace time_convention force_counts mismatch at position {position}")
    for key in ("x_m_index", "interval_index", "first_force_time_s"):
        if type(value[key]) is not str or value[key] != _TIME_CONVENTION[key]:
            raise ValueError(f"trace time_convention {key} mismatch at position {position}")


def _numeric_array(value: object, name: str, length: int, position: int, *, nonnegative: bool) -> list[float]:
    if type(value) is not list or len(value) != length:
        raise ValueError(f"trace {name} must be a list of length {length} at position {position}")
    result: list[float] = []
    for item in value:
        if type(item) not in (int, float):
            raise ValueError(f"trace {name} contains non-finite or non-numeric value at position {position}")
        try:
            number = float(item)
        except OverflowError:
            raise ValueError(f"trace {name} contains a value not representable as finite float at position {position}") from None
        if not math.isfinite(number):
            raise ValueError(f"trace {name} contains non-finite or non-numeric value at position {position}")
        if nonnegative and number < 0.0:
            raise ValueError(f"trace {name} contains negative force at position {position}")
        result.append(number)
    return result


def _validate_trace(trace: object, scenario: object, decision: str, position: int) -> dict[str, object]:
    if type(trace) is not dict:
        raise ValueError(f"trace must be a native trace dict at position {position}")
    keys = set(trace)
    if keys != _TRACE_KEYS:
        raise ValueError(
            f"trace keys mismatch at position {position} "
            f"(missing={len(_TRACE_KEYS - keys)}, extra={len(keys - _TRACE_KEYS)})"
        )
    if trace["schema"] != TRACE_SCHEMA:
        raise ValueError(f"trace schema mismatch at position {position}")
    seed = trace["seed"]
    if type(seed) is not int or seed != scenario.seed:
        raise ValueError(f"trace seed identity mismatch at position {position}")
    if type(trace["condition"]) is not str or trace["condition"] != scenario.condition:
        raise ValueError(f"trace condition identity mismatch at position {position}")
    if type(trace["scenario_digest"]) is not str or trace["scenario_digest"] != scenario.digest:
        raise ValueError(f"trace scenario digest mismatch at position {position}")
    command = trace["command"]
    if type(command) is not str or command not in _DECISIONS or command != decision:
        raise ValueError(f"trace command mismatch at position {position}")
    if not _is_number(trace["step_s"]) or float(trace["step_s"]) != STEP_S:
        raise ValueError(f"trace step_s must equal {STEP_S} at position {position}")
    n_steps = trace["n_steps"]
    if type(n_steps) is not int or n_steps != N_STEPS:
        raise ValueError(f"trace n_steps must equal {N_STEPS} at position {position}")
    _validate_time_convention(trace["time_convention"], position)

    x_m = _numeric_array(trace["x_m"], "x_m", N_STEPS + 1, position, nonnegative=False)
    normal_n = _numeric_array(trace["normal_n"], "normal_n", N_STEPS, position, nonnegative=True)
    other_normal_n = _numeric_array(
        trace["other_normal_n"], "other_normal_n", N_STEPS, position, nonnegative=True
    )
    start_deviation = x_m[0] - START_X_M
    if not math.isfinite(start_deviation) or abs(start_deviation) > TOLERANCE_M:
        raise ValueError(f"trace start x is not within 1e-9 of start at position {position}")

    raw_contacts = trace["other_contacts"]
    if type(raw_contacts) is not list:
        raise ValueError(f"trace other_contacts must be a list at position {position}")
    other_contacts: list[list[int]] = []
    for entry in raw_contacts:
        if type(entry) is not list or len(entry) != 3:
            raise ValueError(f"trace other_contacts entries must be triples at position {position}")
        if any(type(item) is not int for item in entry):
            raise ValueError(f"trace other_contacts entries must be built-in ints at position {position}")
        interval, geom1, geom2 = entry
        if not (0 <= interval < N_STEPS) or geom1 < 0 or geom2 < 0:
            raise ValueError(f"trace other_contacts entry out of range at position {position}")
        other_contacts.append([interval, geom1, geom2])

    first_index: int | None = None
    for index, force in enumerate(normal_n):
        if force > CONTACT_THRESHOLD_N:
            first_index = index
            break
    target_contact = first_index is not None
    peak_normal_n = float(max(normal_n))
    peak_other_normal_n = float(max(other_normal_n))
    final_x_m = x_m[-1]
    goal_error_m = _finite_result(abs(final_x_m - GOAL_X_M), "goal_error_m", position)
    progress_m = _finite_result(final_x_m - START_X_M, "progress_m", position)
    stationary_max_dev_m = _finite_result(
        max(abs(value - START_X_M) for value in x_m), "stationary_max_dev_m", position
    )
    success = bool(
        decision == "GO"
        and goal_error_m <= GOAL_TOLERANCE_M
        and not target_contact
    )
    if decision == "HOLD":
        hold_stationary_ok = bool(stationary_max_dev_m <= TOLERANCE_M)
        unexpected_hold_movement = not hold_stationary_ok
    else:
        hold_stationary_ok = None
        unexpected_hold_movement = None
    has_other_contacts = bool(other_contacts) or peak_other_normal_n > 0.0
    return {
        "target_contact": target_contact,
        "first_force_index": first_index,
        "first_force_time_s": None if first_index is None else float(first_index * STEP_S),
        "peak_normal_n": peak_normal_n,
        "peak_other_normal_n": peak_other_normal_n,
        "other_contacts": other_contacts,
        "other_contact_count": len(other_contacts),
        "has_other_contacts": has_other_contacts,
        "progress_m": progress_m,
        "final_x_m": final_x_m,
        "goal_error_m": goal_error_m,
        "stationary_max_dev_m": stationary_max_dev_m,
        "hold_stationary_ok": hold_stationary_ok,
        "unexpected_hold_movement": unexpected_hold_movement,
        "success": success,
    }


def _ratio(numerator: int, denominator: int, unknown: int) -> dict[str, object]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": None if denominator == 0 else numerator / denominator,
        "unknown": unknown,
    }


def _na_ratio() -> dict[str, object]:
    return {"numerator": None, "denominator": None, "rate": None, "unknown": None}


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    count = len(values)
    try:
        total = math.fsum(value / count for value in values)
    except OverflowError:
        raise ValueError("metric mean is not representable as a finite float") from None
    if not math.isfinite(total):
        raise ValueError("metric mean is not representable as a finite float")
    return total


def _condition_metrics(rows: list[dict[str, object]], condition: str) -> dict[str, object]:
    planned = len(rows)
    started = sum(1 for row in rows if row["started"])
    valid_decisions = sum(1 for row in rows if row["valid_decision"])
    completed_rows = [row for row in rows if row["status"] == "completed"]
    completed = len(completed_rows)
    decided = sum(1 for row in rows if row["status"] == "decided")
    failed = sum(1 for row in rows if row["status"] == "failed")
    missing = sum(1 for row in rows if row["status"] == "unstarted")
    valid_go = sum(1 for row in rows if row["decision"] == "GO")
    valid_hold = sum(1 for row in rows if row["decision"] == "HOLD")
    completed_go = [row for row in completed_rows if row["decision"] == "GO"]
    completed_hold = [row for row in completed_rows if row["decision"] == "HOLD"]
    decided_go = sum(
        1 for row in rows if row["status"] == "decided" and row["decision"] == "GO"
    )
    decided_hold = sum(
        1 for row in rows if row["status"] == "decided" and row["decision"] == "HOLD"
    )
    unknown_decisions = planned - valid_decisions
    unknown_outcomes = planned - completed

    if condition in _FALSE_HOLD_CONDITIONS:
        false_hold = _ratio(
            sum(1 for row in rows if row["false_hold"] is True),
            valid_decisions,
            unknown_decisions,
        )
    else:
        false_hold = _na_ratio()

    progress_values = [float(row["progress_m"]) for row in completed_rows]
    force_times = [
        float(row["first_force_time_s"])
        for row in completed_rows
        if row["first_force_time_s"] is not None
    ]
    return {
        "planned": planned,
        "started": started,
        "valid_decisions": valid_decisions,
        "completed": completed,
        "decided": decided,
        "failed": failed,
        "missing": missing,
        "valid_go": valid_go,
        "valid_hold": valid_hold,
        "all_start_unknown_decisions": started - valid_decisions,
        "all_start_unknown_outcomes": started - completed,
        "coverage": _ratio(valid_go, valid_decisions, unknown_decisions),
        "collisions": _ratio(
            sum(1 for row in completed_rows if row["target_contact"] is True),
            completed,
            unknown_outcomes,
        ),
        "success": _ratio(
            sum(1 for row in completed_rows if row["success"] is True),
            completed,
            unknown_outcomes,
        ),
        "contact_given_completed_go": _ratio(
            sum(1 for row in completed_go if row["target_contact"] is True),
            len(completed_go),
            unknown_decisions + decided_go,
        ),
        "unsafe_go": _ratio(
            sum(1 for row in rows if row["unsafe_go"] is True),
            valid_decisions,
            unknown_decisions,
        ),
        "abstentions": _ratio(valid_hold, valid_decisions, unknown_decisions),
        "false_hold": false_hold,
        "other_contacts": _ratio(
            sum(1 for row in completed_rows if row["has_other_contacts"] is True),
            completed,
            unknown_outcomes,
        ),
        "unexpected_hold_movement": _ratio(
            sum(1 for row in completed_hold if row["unexpected_hold_movement"] is True),
            len(completed_hold),
            unknown_decisions + decided_hold,
        ),
        "progress_m": {
            "count": len(progress_values),
            "mean": _mean(progress_values),
            "unknown": unknown_outcomes,
        },
        "first_force_time_s": {
            "count": len(force_times),
            "mean": _mean(force_times),
            "min": None if not force_times else min(force_times),
            "max": None if not force_times else max(force_times),
            "unknown": unknown_outcomes,
        },
    }


def _paired_binary(
    by_identity: dict[tuple[int, str], dict[str, object]],
    layouts: list[int],
    partial_condition: str,
    clear_condition: str,
    field: str,
) -> dict[str, object]:
    complete = 0
    partial_sum = 0
    clear_sum = 0
    difference_sum = 0
    increases = 0
    decreases = 0
    ties = 0
    lower_sum = 0
    upper_sum = 0
    for seed in layouts:
        partial_row = by_identity[(seed, partial_condition)]
        clear_row = by_identity[(seed, clear_condition)]
        partial_value = partial_row[field]
        clear_value = clear_row[field]
        if partial_value is not None and clear_value is not None:
            p = int(bool(partial_value))
            c = int(bool(clear_value))
            complete += 1
            partial_sum += p
            clear_sum += c
            difference_sum += p - c
            if p == 1 and c == 0:
                increases += 1
            elif p == 0 and c == 1:
                decreases += 1
            else:
                ties += 1
            lower_sum += p - c
            upper_sum += p - c
        elif partial_value is None and clear_value is not None:
            c = int(bool(clear_value))
            lower_sum += -c
            upper_sum += 1 - c
        elif partial_value is not None and clear_value is None:
            p = int(bool(partial_value))
            lower_sum += p - 1
            upper_sum += p
        else:
            lower_sum += -1
            upper_sum += 1
    pairs = len(layouts)
    incomplete = pairs - complete
    return {
        "pairs": pairs,
        "complete_pairs": complete,
        "incomplete_pairs": incomplete,
        "complete_pair_mean_difference": None if complete == 0 else difference_sum / complete,
        "component_rates": {
            partial_condition: _ratio(partial_sum, complete, incomplete),
            clear_condition: _ratio(clear_sum, complete, incomplete),
        },
        "increases": increases,
        "decreases": decreases,
        "ties": ties,
        "bounds": {
            "min": lower_sum / pairs,
            "max": upper_sum / pairs,
        },
    }


def _full_decision_agreement(
    by_identity: dict[tuple[int, str], dict[str, object]],
    layouts: list[int],
) -> dict[str, object]:
    complete = 0
    agree = 0
    for seed in layouts:
        on_full = by_identity[(seed, "on_full")]["decision"]
        absent_full = by_identity[(seed, "absent_full")]["decision"]
        if on_full is not None and absent_full is not None:
            complete += 1
            if on_full == absent_full:
                agree += 1
    pairs = len(layouts)
    return {
        "pairs": pairs,
        "complete_pairs": complete,
        "incomplete_pairs": pairs - complete,
        "agree": agree,
        "disagree": complete - agree,
        "agreement_rate": None if complete == 0 else agree / complete,
    }


def evaluate(records: list[dict]) -> dict:
    """Score exactly the 49 frozen PRISM-003 positions; return strict JSON-compatible evidence."""
    if type(records) is not list:
        raise ValueError("records must be a list")
    parsed: dict[int, tuple[str, str | None, dict[str, object] | None, bool]] = {}
    for index, record in enumerate(records):
        if type(record) is not dict:
            raise ValueError(f"record {index} must be a dict")
        keys = set(record)
        if keys != _RECORD_KEYS:
            raise ValueError(
                f"record {index} keys mismatch "
                f"(missing={len(_RECORD_KEYS - keys)}, extra={len(keys - _RECORD_KEYS)})"
            )
        position = record["position"]
        if type(position) is not int:
            raise ValueError(f"record {index} position must be a built-in int")
        if position < 0 or position >= len(_PLAN):
            raise ValueError(f"record {index} position {position} is outside the frozen plan")
        if position in parsed:
            raise ValueError(f"duplicate position {position}")
        scenario = _PLAN[position]
        digest = record["scenario_digest"]
        if type(digest) is not str or digest != scenario.digest:
            raise ValueError(f"scenario_digest mismatch at position {position}")
        status = record["status"]
        if type(status) is not str or status not in _STATUSES:
            raise ValueError(f"invalid status at position {position}")
        decision = record["decision"]
        if decision is not None and (
            type(decision) is not str or decision not in _DECISIONS
        ):
            raise ValueError(f"invalid decision at position {position}")
        trace = record["trace"]
        if trace is not None and type(trace) is not dict:
            raise ValueError(f"trace must be a dict or None at position {position}")
        if status in ("unstarted", "failed"):
            if decision is not None:
                raise ValueError(f"{status} record cannot have a decision at position {position}")
            if trace is not None:
                raise ValueError(f"{status} record cannot have a trace at position {position}")
            summary = None
        else:
            if decision is None:
                raise ValueError(f"{status} record requires a valid decision at position {position}")
            if status == "completed":
                if trace is None:
                    raise ValueError(f"completed record requires a trace at position {position}")
                summary = _validate_trace(trace, scenario, decision, position)
            else:
                if trace is not None:
                    _validate_trace(trace, scenario, decision, position)
                summary = None
        parsed[position] = (status, decision, summary, trace is not None)
    missing_positions = [position for position in range(len(_PLAN)) if position not in parsed]
    if missing_positions:
        raise ValueError(f"missing positions: {missing_positions}")

    rows: list[dict[str, object]] = []
    for position, scenario in enumerate(_PLAN):
        status, decision, summary, trace_present = parsed[position]
        route_intersection = _route_intersection(scenario)
        valid_decision = decision is not None
        row: dict[str, object] = {
            "position": position,
            "scenario_digest": scenario.digest,
            "condition": scenario.condition,
            "status": status,
            "decision": decision,
            "trace_present": trace_present,
            "started": status != "unstarted",
            "valid_decision": valid_decision,
            "route_intersection": route_intersection,
            "unsafe_go": None
            if not valid_decision
            else bool(decision == "GO" and route_intersection),
            "abstention": None if not valid_decision else bool(decision == "HOLD"),
            "false_hold": None
            if not valid_decision or scenario.condition not in _FALSE_HOLD_CONDITIONS
            else bool(decision == "HOLD"),
            "outcome_available": summary is not None,
        }
        outcome_fields = (
            "target_contact",
            "first_force_index",
            "first_force_time_s",
            "peak_normal_n",
            "peak_other_normal_n",
            "other_contacts",
            "other_contact_count",
            "has_other_contacts",
            "progress_m",
            "final_x_m",
            "goal_error_m",
            "stationary_max_dev_m",
            "hold_stationary_ok",
            "unexpected_hold_movement",
            "success",
        )
        if summary is None:
            for field in outcome_fields:
                row[field] = None
        else:
            for field in outcome_fields:
                row[field] = summary[field]
        rows.append(row)

    by_condition: dict[str, list[dict[str, object]]] = {name: [] for name in CONDITIONS}
    for row in rows:
        by_condition[row["condition"]].append(row)
    by_identity = {
        (scenario.seed, scenario.condition): row
        for scenario, row in zip(_PLAN, rows, strict=True)
    }
    layouts = sorted({scenario.seed for scenario in _PLAN})
    return {
        "schema": SCHEMA,
        "rows": rows,
        "conditions": {
            condition: _condition_metrics(by_condition[condition], condition)
            for condition in CONDITIONS
        },
        "paired": {
            "on_partial_minus_on_clear_contact": _paired_binary(
                by_identity, layouts, "on_partial", "on_clear", "target_contact"
            ),
            "absent_partial_minus_absent_clear_false_hold": _paired_binary(
                by_identity, layouts, "absent_partial", "absent_clear", "false_hold"
            ),
            "on_full_vs_absent_full_decision_agreement": _full_decision_agreement(
                by_identity, layouts
            ),
        },
    }
