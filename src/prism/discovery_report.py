"""PRISM-TASK-0020: read-only offline development report over the audited discovery v1 archive.

No writes, subprocesses, simulator, detector, worker, model, environment or WORLD activation.
Fixed repository paths and anchored SHA-256 values only; no caller-supplied records, fallback
roots, path overrides or trust-on-first-use.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

from prism import discovery as discovery_module
from prism import discovery_audit as audit_module
from prism import pilot as pilot_module

__all__ = ("discovery_report",)

TASK = "PRISM-TASK-0020"
SCHEMA = "prism-discovery-report-v1"
VERSION = 1
ROOT = Path(__file__).resolve().parents[2]
AUDIT_CANONICAL_SHA256 = "439a5fda32bbabb0104b464b0fef6b67bb09aa9efbf5116b78900a629ea34ffb"

MONITOR_FILES = (
    {
        "label": "primary_crash",
        "path": "artifacts/discovery-review-01/primary.jsonl",
        "role": "primary",
        "sha256": "31890702c744484594a2101163ac788346a90d835d4be6f2c1c0d2e496a31f8f",
    },
    {
        "label": "primary_resume",
        "path": "artifacts/discovery-review-02/primary.jsonl",
        "role": "primary",
        "sha256": "79b48fa3103684dd377be86c7b2f9a6690c63ef17c798c2a1a2114f1196f42c8",
    },
    {
        "label": "verification",
        "path": "artifacts/discovery-review-01/verification.jsonl",
        "role": "verification",
        "sha256": "11e46ad38094a36d826201483ead425e43bd87e731d0718d674fbe4b4ccf02bd",
    },
)

_ROUTES = ("on_route", "off_route", "absent")
_LEVELS = (0, 1, 2, 3)
_PARTIAL_LEVELS = (1, 2, 3)
_CANDIDATE_LEVELS = (3, 2, 1)
_CASES = discovery_module.discovery_cases()
_SEED_ORDER = tuple(dict.fromkeys(case.seed for case in _CASES))
_LATERAL_ORDER = tuple(dict.fromkeys(case.lateral_mm for case in _CASES))
_ON_ROUTE_LATERALS = (0, -60, 60)
_COMPARE_LEVEL1 = 1

_OUTCOME_FIELDS = (
    "decision",
    "abstention",
    "unsafe_go",
    "route_intersection",
    "target_contact",
    "other_contact",
    "other_contact_count",
    "success",
    "progress_m",
    "final_x_m",
    "goal_error_m",
    "stationary_max_dev_m",
    "first_force_index",
    "first_force_time_s",
    "peak_normal_n",
    "peak_other_normal_n",
    "elapsed_s",
)
_BRIEF_FIELDS = (
    "decision",
    "target_contact",
    "other_contact",
    "other_contact_count",
    "success",
    "unsafe_go",
    "abstention",
)
_HEADER_KEYS = frozenset({"t", "utc", "cmd", "initial_gpu", "monitor"})
_SAMPLE_KEYS = frozenset(
    {"t", "rss", "sum_peaks", "n", "miss", "device_bytes", "terminals"}
)
_EXIT_KEYS = frozenset({"t", "exit_code"})
_PRIMARY_STATUSES = frozenset({"completed", "failed", "interrupted", "unstarted", "pending"})
_VERIFICATION_STATUSES = _PRIMARY_STATUSES | {"not_eligible"}
_HOLD_TOLERANCE_M = 1e-9


def _fail(context: str, message: str) -> None:
    raise ValueError(f"{context}: {message}")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _route(row: dict[str, Any]) -> str:
    lateral = row["lateral_mm"]
    stratum = row["route_stratum"]
    if lateral is None:
        if stratum != "absent":
            _fail("row", "absent lateral requires absent stratum")
        return "absent"
    if stratum in ("on_route_clear", "on_route_partial"):
        return "on_route"
    if stratum == "off_route":
        return "off_route"
    _fail("row", f"unrecognized route stratum {stratum!r}")
    raise AssertionError("unreachable")


def _compact_outcome(outcome: dict[str, Any] | None) -> dict[str, Any] | None:
    if outcome is None:
        return None
    if type(outcome) is not dict:
        _fail("outcome", "must be an object or null")
    return {key: outcome[key] for key in _OUTCOME_FIELDS}


def _evidence_link(view: dict[str, Any]) -> dict[str, Any]:
    evidence = view["evidence"]
    return {
        "ordinal": view["ordinal"],
        "status": view["status"],
        "diagnostic": view["diagnostic"],
        "manifest_sha256": evidence["manifest_sha256"],
        "count": evidence["count"],
    }


def _compact_view(view: dict[str, Any], allowed: frozenset[str]) -> dict[str, Any]:
    status = view["status"]
    if type(status) is not str or status not in allowed:
        _fail("row", f"unrecognized role status {status!r}")
    outcome = view["outcome"]
    if status == "completed":
        if type(outcome) is not dict:
            _fail("row", "completed role view requires an outcome object")
        clean_outcome = _compact_outcome(outcome)
    else:
        if outcome is not None:
            _fail("row", "noncompleted role view must have null outcome")
        clean_outcome = None
    return {
        "ordinal": view["ordinal"],
        "status": status,
        "diagnostic": view["diagnostic"],
        "invocation": view["invocation"],
        "evidence": {
            "count": view["evidence"]["count"],
            "manifest_sha256": view["evidence"]["manifest_sha256"],
        },
        "outcome": clean_outcome,
    }


def _compact_replay(replay: dict[str, Any]) -> dict[str, Any]:
    state = replay["state"]
    if type(state) is not str or state not in ("matched", "mismatched", "unavailable", "not_eligible"):
        _fail("row", f"unrecognized replay state {state!r}")
    mismatches = replay["mismatches"]
    if type(mismatches) is not list or any(type(item) is not str for item in mismatches):
        _fail("row", "replay mismatches must be a list of strings")
    return {
        "state": state,
        "mismatches": list(mismatches),
        "max_errors": (
            None
            if replay["max_errors"] is None
            else {key: replay["max_errors"][key] for key in sorted(replay["max_errors"])}
        ),
    }


def _compact_row(row: dict[str, Any]) -> dict[str, Any]:
    route = _route(row)
    return {
        "position": row["position"],
        "case_digest": row["case_digest"],
        "seed": row["seed"],
        "lateral_mm": row["lateral_mm"],
        "screen_x_mm": row["screen_x_mm"],
        "level": row["level"],
        "stratum": row["route_stratum"],
        "route": route,
        "measured_visibility": dict(row["measured_visibility"]),
        "primary": _compact_view(row["primary"], _PRIMARY_STATUSES),
        "verification": _compact_view(row["verification"], _VERIFICATION_STATUSES),
        "replay": _compact_replay(row["replay"]),
    }


def _completed_outcome(row: dict[str, Any] | None, role: str) -> dict[str, Any] | None:
    if row is None:
        return None
    view = row[role]
    if view["status"] == "completed":
        outcome = view["outcome"]
        if type(outcome) is not dict:
            _fail("row", f"completed {role} row requires outcome")
        return outcome
    return None


def _ratio(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": None if denominator == 0 else numerator / denominator,
    }


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _finite_nonnegative(value: object, context: str, what: str) -> float:
    if type(value) not in (int, float):
        _fail(context, f"{what} must be a finite number")
    try:
        number = float(value)
    except OverflowError:
        _fail(context, f"{what} must be finite")
    if not math.isfinite(number) or number < 0.0:
        _fail(context, f"{what} must be finite and nonnegative")
    return number


def _aggregate(rows: list[dict[str, Any]], role: str) -> dict[str, Any]:
    statuses = _PRIMARY_STATUSES if role == "primary" else _VERIFICATION_STATUSES
    status_counts = {name: 0 for name in statuses}
    for row in rows:
        status = row[role]["status"]
        if type(status) is not str or status not in statuses:
            _fail("row", f"unrecognized {role} status {status!r}")
        status_counts[status] += 1
    positions = len(rows)
    completed = status_counts["completed"]
    failed = status_counts["failed"]
    interrupted = status_counts["interrupted"]
    pending = status_counts["pending"]
    unstarted = status_counts["unstarted"]
    started = completed + failed + interrupted + pending
    not_eligible = status_counts.get("not_eligible", 0)
    planned = positions - not_eligible
    unknown = planned - completed
    counts: dict[str, Any] = {
        "positions": positions,
        "planned": planned,
        "started": started,
        "completed": completed,
        "failed": failed,
        "interrupted": interrupted,
        "pending": pending,
        "unknown": unknown,
        "unstarted": unstarted,
    }
    if role == "verification":
        counts.update(
            {
                "not_eligible": not_eligible,
                "attempted_unavailable": failed + interrupted,
                "matched": sum(
                    1 for row in rows if row["replay"]["state"] == "matched"
                ),
                "mismatched": sum(
                    1 for row in rows if row["replay"]["state"] == "mismatched"
                ),
            }
        )
    completed_rows = [row for row in rows if row[role]["status"] == "completed"]
    outcomes = [_completed_outcome(row, role) for row in completed_rows]
    assert all(outcome is not None for outcome in outcomes)

    go = sum(1 for outcome in outcomes if outcome["decision"] == "GO")
    hold = sum(1 for outcome in outcomes if outcome["decision"] == "HOLD")
    target_contact = sum(1 for outcome in outcomes if outcome["target_contact"] is True)
    success = sum(1 for outcome in outcomes if outcome["success"] is True)
    other_contact = sum(1 for outcome in outcomes if outcome["other_contact"] is True)
    unsafe_go = sum(1 for outcome in outcomes if outcome["unsafe_go"] is True)

    clear_collisions = 0
    partial_hold = 0
    non_contact_go = 0
    control_false_stops = 0
    goal_attained = 0
    missed_goals = 0
    unexpected_hold_movement = 0
    other_violations = 0
    for row, outcome in zip(completed_rows, outcomes):
        stratum = row["route_stratum"]
        route = _route(row)
        decision = outcome["decision"]
        if decision not in ("GO", "HOLD"):
            _fail("row", f"completed outcome has invalid decision {decision!r}")
        if row["level"] == 0 and outcome["target_contact"] is True:
            clear_collisions += 1
        if stratum == "on_route_partial" and decision == "HOLD":
            partial_hold += 1
        if (
            decision == "GO"
            and outcome["target_contact"] is False
            and outcome["other_contact"] is False
        ):
            non_contact_go += 1
        if route in ("absent", "off_route") and decision == "HOLD":
            control_false_stops += 1
        if decision == "GO":
            goal_error = _finite_nonnegative(
                outcome["goal_error_m"], "outcome", "goal_error_m"
            )
            if goal_error <= pilot_module.GOAL_TOLERANCE_M:
                goal_attained += 1
            else:
                missed_goals += 1
        moving_hold = bool(
            decision == "HOLD"
            and _finite_nonnegative(
                outcome["stationary_max_dev_m"], "outcome", "stationary_max_dev_m"
            )
            > _HOLD_TOLERANCE_M
        )
        if moving_hold:
            unexpected_hold_movement += 1
        if outcome["other_contact"] is True or moving_hold:
            other_violations += 1

    counts.update(
        {
            "go": go,
            "hold": hold,
            "target_contact": target_contact,
            "success": success,
            "other_contact": other_contact,
            "unsafe_go": unsafe_go,
            "clear_collisions": clear_collisions,
            "partial_hold": partial_hold,
            "non_contact_go": non_contact_go,
            "control_false_stops": control_false_stops,
            "goal_attained": goal_attained,
            "missed_goals": missed_goals,
            "unexpected_hold_movement": unexpected_hold_movement,
            "other_violations": other_violations,
        }
    )
    rates = {
        "go_coverage": _ratio(go, completed),
        "hold": _ratio(hold, completed),
        "target_contact": _ratio(target_contact, completed),
        "success": _ratio(success, completed),
        "other_contact": _ratio(other_contact, completed),
        "unsafe_go": _ratio(unsafe_go, completed),
        "clear_collisions": _ratio(clear_collisions, completed),
        "partial_hold": _ratio(partial_hold, completed),
        "non_contact_go": _ratio(non_contact_go, completed),
        "control_false_stops": _ratio(control_false_stops, completed),
        "goal_attained": _ratio(goal_attained, completed),
        "missed_goals": _ratio(missed_goals, completed),
        "unexpected_hold_movement": _ratio(unexpected_hold_movement, completed),
        "other_violations": _ratio(other_violations, completed),
    }
    return {"counts": counts, "rates": rates}


def _timings(rows: list[dict[str, Any]], role: str) -> dict[str, Any]:
    completed_rows = [row for row in rows if row[role]["status"] == "completed"]
    outcomes = [_completed_outcome(row, role) for row in completed_rows]
    elapsed_values: list[float] = []
    worker_values: dict[str, list[float]] = {}
    for outcome in outcomes:
        assert outcome is not None
        elapsed_values.append(
            _finite_nonnegative(outcome["elapsed_s"], "outcome", "elapsed_s")
        )
        worker_timings = outcome.get("worker_timings_ms", {})
        if type(worker_timings) is not dict:
            _fail("outcome", "worker_timings_ms must be an object")
        for key, value in worker_timings.items():
            if type(key) is not str:
                _fail("outcome", "worker timing key must be a string")
            worker_values.setdefault(key, []).append(
                _finite_nonnegative(value, "outcome", f"worker_timings_ms.{key}")
            )
    return {
        "n": len(outcomes),
        "median_elapsed_s": _median(elapsed_values),
        "max_elapsed_s": None if not elapsed_values else max(elapsed_values),
        "worker_timings_ms": {
            key: {
                "n": len(worker_values[key]),
                "median_ms": _median(worker_values[key]),
                "max_ms": max(worker_values[key]),
            }
            for key in sorted(worker_values)
        },
    }


def _series_seeds(rows: list[dict[str, Any]]) -> list[int]:
    present = {row["seed"] for row in rows}
    ordered = [seed for seed in _SEED_ORDER if seed in present]
    extra = sorted(present - set(ordered))
    if extra:
        _fail("row", f"unexpected seed(s) outside frozen manifest: {extra!r}")
    return ordered


def _series_laterals(rows: list[dict[str, Any]]) -> list[int | None]:
    present = {row["lateral_mm"] for row in rows}
    ordered = [lateral for lateral in _LATERAL_ORDER if lateral in present]
    extra = present - set(_LATERAL_ORDER)
    if extra:
        _fail("row", f"unexpected lateral(s) outside frozen manifest: {extra!r}")
    return ordered


def _series_map(rows: list[dict[str, Any]]) -> dict[tuple[int, int | None], dict[int, dict[str, Any]]]:
    result: dict[tuple[int, int | None], dict[int, dict[str, Any]]] = {}
    seen: set[tuple[int, int | None, int]] = set()
    seen_positions: set[int] = set()
    for row in rows:
        key = (row["seed"], row["lateral_mm"], row["level"])
        if key in seen:
            _fail("row", f"duplicate row identity {key!r}")
        seen.add(key)
        position = row["position"]
        if position in seen_positions:
            _fail("row", f"duplicate position {position!r}")
        seen_positions.add(position)
        series = result.setdefault((row["seed"], row["lateral_mm"]), {})
        series[row["level"]] = row
    return result


def _transition(clear_value: bool | None, partial_value: bool | None) -> str:
    if clear_value is None or partial_value is None:
        return "unknown"
    if clear_value and not partial_value:
        return "decrease_1_to_0"
    if partial_value and not clear_value:
        return "increase_0_to_1"
    if clear_value and partial_value:
        return "tie_1_to_1"
    return "tie_0_to_0"


def _brief(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    outcome = _completed_outcome(row, "primary")
    if outcome is None:
        return None
    return {key: outcome[key] for key in _BRIEF_FIELDS}


def _pair_values(row: dict[str, Any] | None) -> dict[str, bool | None]:
    outcome = _completed_outcome(row, "primary")
    if outcome is None:
        return {"go": None, "target_contact": None, "success": None}
    return {
        "go": outcome["decision"] == "GO",
        "target_contact": outcome["target_contact"] is True,
        "success": outcome["success"] is True,
    }


def _pair_record(
    seed: int,
    lateral: int | None,
    route: str,
    partial_level: int,
    clear_row: dict[str, Any] | None,
    partial_row: dict[str, Any] | None,
) -> dict[str, Any]:
    clear_values = _pair_values(clear_row)
    partial_values = _pair_values(partial_row)
    return {
        "seed": seed,
        "lateral_mm": lateral,
        "route": route,
        "partial_level": partial_level,
        "clear_position": None if clear_row is None else clear_row["position"],
        "partial_position": None if partial_row is None else partial_row["position"],
        "clear_screen_x_mm": None if clear_row is None else clear_row["screen_x_mm"],
        "partial_screen_x_mm": None if partial_row is None else partial_row["screen_x_mm"],
        "clear": {
            "position": None if clear_row is None else clear_row["position"],
            "screen_x_mm": None if clear_row is None else clear_row["screen_x_mm"],
            "primary_status": None if clear_row is None else clear_row["primary"]["status"],
            "replay_state": None if clear_row is None else clear_row["replay"]["state"],
            "outcome": _brief(clear_row),
        },
        "partial": {
            "position": None if partial_row is None else partial_row["position"],
            "screen_x_mm": None if partial_row is None else partial_row["screen_x_mm"],
            "primary_status": None
            if partial_row is None
            else partial_row["primary"]["status"],
            "replay_state": None if partial_row is None else partial_row["replay"]["state"],
            "outcome": _brief(partial_row),
        },
        "transitions": {
            "go": _transition(clear_values["go"], partial_values["go"]),
            "target_contact": _transition(
                clear_values["target_contact"], partial_values["target_contact"]
            ),
            "success": _transition(
                clear_values["success"], partial_values["success"]
            ),
        },
    }


def _transition_counts(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    labels = (
        "increase_0_to_1",
        "decrease_1_to_0",
        "tie_0_to_0",
        "tie_1_to_1",
        "unknown",
    )
    result: dict[str, Any] = {"pairs": len(pairs)}
    for metric in ("go", "target_contact", "success"):
        counts = {label: 0 for label in labels}
        for pair in pairs:
            counts[pair["transitions"][metric]] += 1
        result[metric] = counts
    return result


def _candidate_condition(
    clear_row: dict[str, Any] | None, partial_row: dict[str, Any] | None
) -> bool:
    if clear_row is None or partial_row is None:
        return False
    clear_outcome = _completed_outcome(clear_row, "primary")
    partial_outcome = _completed_outcome(partial_row, "primary")
    if clear_outcome is None or partial_outcome is None:
        return False
    return bool(
        clear_outcome["decision"] == "HOLD"
        and clear_outcome["target_contact"] is False
        and clear_outcome["other_contact"] is False
        and partial_outcome["decision"] == "GO"
        and partial_outcome["target_contact"] is True
        and partial_outcome["other_contact"] is False
    )


def _is_matched(row: dict[str, Any] | None) -> bool:
    if row is None:
        return False
    return bool(
        row["primary"]["status"] == "completed"
        and row["verification"]["status"] == "completed"
        and row["replay"]["state"] == "matched"
    )


def _pair_replay_summary(
    clear_row: dict[str, Any] | None, partial_row: dict[str, Any] | None
) -> str:
    parts: list[str] = []
    for name, row in (("clear", clear_row), ("partial", partial_row)):
        if row is None:
            parts.append(f"{name}_row_missing")
            continue
        primary_status = row["primary"]["status"]
        if primary_status != "completed":
            parts.append(f"{name}_primary_{primary_status}")
            continue
        verification_status = row["verification"]["status"]
        if verification_status != "completed":
            parts.append(f"{name}_verification_{verification_status}")
            continue
        if row["replay"]["state"] != "matched":
            parts.append(f"{name}_replay_{row['replay']['state']}")
    return "; ".join(parts) if parts else "not_replayed_match"


def _classify_point(
    clear_row: dict[str, Any] | None, partial_row: dict[str, Any] | None
) -> dict[str, Any]:
    candidate = _candidate_condition(clear_row, partial_row)
    if candidate:
        if _is_matched(clear_row) and _is_matched(partial_row):
            return {
                "candidate": True,
                "kind": "reproduced_positive",
                "reason": "reproduced_candidate",
            }
        return {
            "candidate": True,
            "kind": "unknown_or_unverified",
            "reason": "candidate_not_reproduced: "
            + _pair_replay_summary(clear_row, partial_row),
        }
    if (
        _completed_outcome(clear_row, "primary") is not None
        and _completed_outcome(partial_row, "primary") is not None
        and _is_matched(clear_row)
        and _is_matched(partial_row)
    ):
        return {
            "candidate": False,
            "kind": "valid_replayed_negative",
            "reason": "completed_eligible_pair_replayed_matched_not_candidate",
        }
    return {
        "candidate": False,
        "kind": "unknown_or_unverified",
        "reason": _pair_replay_summary(clear_row, partial_row),
    }


def _member_link(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    primary = row["primary"]
    verification = row["verification"]
    return {
        "position": row["position"],
        "screen_x_mm": row["screen_x_mm"],
        "primary": _evidence_link(primary),
        "verification": _evidence_link(verification),
        "replay": {
            "state": row["replay"]["state"],
            "mismatches": list(row["replay"]["mismatches"]),
        },
        "outcome": _brief(row),
    }


def _step_evidence(
    clear_row: dict[str, Any] | None, partial_row: dict[str, Any] | None
) -> dict[str, Any]:
    return {"clear": _member_link(clear_row), "partial": _member_link(partial_row)}


def _candidate_member(row: dict[str, Any]) -> dict[str, Any]:
    primary = row["primary"]
    verification = row["verification"]
    return {
        "position": row["position"],
        "screen_x_mm": row["screen_x_mm"],
        "status": primary["status"],
        "verification_status": verification["status"],
        "evidence": {
            "primary": _evidence_link(primary),
            "verification": _evidence_link(verification),
        },
        "diagnostics": {
            "primary": primary["diagnostic"],
            "verification": verification["diagnostic"],
        },
        "visibility": dict(row["measured_visibility"]),
        "outcome": _compact_outcome(primary["outcome"]),
    }


def _reduce(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pure reducer over trusted audit rows; sole implementation used by report and tests."""
    if type(rows) is not list:
        _fail("rows", "must be a list")
    compact_rows = [_compact_row(row) for row in rows]
    series_map = _series_map(rows)

    # Counts and timings by role, overall and route x level.
    counts: dict[str, Any] = {
        "note": "Rates use completed records only; null when denominator is zero. "
        "Goal attainment and missed goals use recorded GO endpoint error against the "
        "accepted goal tolerance regardless of contact; success is the recorded success "
        "flag. Collision equals solver-confirmed target contact; clear_collisions counts "
        "completed level 0 target contact regardless of route; partial_hold counts "
        "on-route partial HOLD while control_false_stops counts absent/off-route HOLD; "
        "non_contact_go requires GO with neither target nor other carriage contact; "
        "other_violations combines other carriage contact with HOLD movement beyond 1e-9 m.",
        "roles": {},
    }
    timings: dict[str, Any] = {
        "note": "Episode timings from completed role records only; distinct from monitor wall time in resources.",
        "roles": {},
    }
    for role in ("primary", "verification"):
        cells: dict[str, Any] = {}
        timing_cells: dict[str, Any] = {}
        for route in _ROUTES:
            for level in _LEVELS:
                cell_rows = [
                    row
                    for row in rows
                    if _route(row) == route and row["level"] == level
                ]
                cells[f"{route}/{level}"] = _aggregate(cell_rows, role)
                timing_cells[f"{route}/{level}"] = _timings(cell_rows, role)
        counts["roles"][role] = {
            "overall": _aggregate(rows, role),
            "cells": cells,
        }
        timings["roles"][role] = {
            "overall": _timings(rows, role),
            "cells": timing_cells,
        }

    # 30 within-series clear(level 0) -> partial(level 1-3) pairs, primary-only transitions.
    seeds = _series_seeds(rows)
    laterals = _series_laterals(rows)
    pair_records: list[dict[str, Any]] = []
    for seed in seeds:
        for lateral in laterals:
            series = series_map.get((seed, lateral), {})
            if not series:
                continue
            route = _route(next(iter(series.values())))
            clear_row = series.get(0)
            for level in _PARTIAL_LEVELS:
                pair_records.append(
                    _pair_record(
                        seed,
                        lateral,
                        route,
                        level,
                        clear_row,
                        series.get(level),
                    )
                )
    pair_cells: dict[str, Any] = {}
    for route in _ROUTES:
        for level in _PARTIAL_LEVELS:
            pair_cells[f"{route}/{level}"] = _transition_counts(
                [
                    pair
                    for pair in pair_records
                    if pair["route"] == route and pair["partial_level"] == level
                ]
            )

    # Candidates in manifest seed order, lateral 0,-60,+60 order, then levels 3,2,1.
    candidates: list[dict[str, Any]] = []
    for seed in seeds:
        for lateral in _ON_ROUTE_LATERALS:
            series = series_map.get((seed, lateral))
            if not series:
                continue
            if _route(next(iter(series.values()))) != "on_route":
                continue
            clear_row = series.get(0)
            for level in _CANDIDATE_LEVELS:
                partial_row = series.get(level)
                if not _candidate_condition(clear_row, partial_row):
                    continue
                assert clear_row is not None and partial_row is not None
                reproduced = _is_matched(clear_row) and _is_matched(partial_row)
                candidates.append(
                    {
                        "seed": seed,
                        "lateral_mm": lateral,
                        "partial_level": level,
                        "clear_position": clear_row["position"],
                        "partial_position": partial_row["position"],
                        "clear_screen_x_mm": clear_row["screen_x_mm"],
                        "partial_screen_x_mm": partial_row["screen_x_mm"],
                        "displacement_from_clear_mm": partial_row["screen_x_mm"]
                        - clear_row["screen_x_mm"],
                        "reproduced": reproduced,
                        "replay_reasons": {
                            "clear": {
                                "state": clear_row["replay"]["state"],
                                "mismatches": list(clear_row["replay"]["mismatches"]),
                            },
                            "partial": {
                                "state": partial_row["replay"]["state"],
                                "mismatches": list(partial_row["replay"]["mismatches"]),
                            },
                        },
                        "clear": _candidate_member(clear_row),
                        "partial": _candidate_member(partial_row),
                    }
                )

    # Grid reduction for each on-route series over existing rows.
    reduction_series: list[dict[str, Any]] = []
    for seed in seeds:
        for lateral in _ON_ROUTE_LATERALS:
            series = series_map.get((seed, lateral))
            if not series:
                continue
            if _route(next(iter(series.values()))) != "on_route":
                continue
            clear_row = series.get(0)
            classifications = {
                level: _classify_point(clear_row, series.get(level))
                for level in _CANDIDATE_LEVELS
            }
            reproduced_levels = [
                level
                for level in _CANDIDATE_LEVELS
                if classifications[level]["kind"] == "reproduced_positive"
            ]
            obstacle_mm = discovery_module.DiscoveryCase(seed, lateral, 0).obstacle_mm
            if not reproduced_levels:
                reduction_series.append(
                    {
                        "seed": seed,
                        "lateral_mm": lateral,
                        "route": "on_route",
                        "fixed": {
                            "seed": seed,
                            "lateral_mm": lateral,
                            "obstacle_mm": None
                            if obstacle_mm is None
                            else list(obstacle_mm),
                        },
                        "only_changed": "screen_x_mm",
                        "result": "none",
                        "start_level": None,
                        "start_position": None,
                        "smallest": None,
                        "steps": [],
                    }
                )
                continue
            start_level = max(reproduced_levels)
            steps: list[dict[str, Any]] = []
            for level in range(start_level, 0, -1):
                partial_row = series.get(level)
                classification = classifications[level]
                kind = classification["kind"]
                step_result = kind
                reason = classification["reason"]
                if kind == "reproduced_positive":
                    smaller_positive = [
                        smaller
                        for smaller in range(1, level)
                        if classifications[smaller]["kind"] == "reproduced_positive"
                    ]
                    smaller_unverified = [
                        smaller
                        for smaller in range(1, level)
                        if classifications[smaller]["kind"] == "unknown_or_unverified"
                    ]
                    if smaller_positive:
                        step_result = "not_smallest"
                        reason = "smaller_reproduced_positive_at_levels=" + ",".join(
                            str(item) for item in smaller_positive
                        )
                    elif smaller_unverified:
                        step_result = "unresolved_minimality"
                        reason = "smaller_shift_unknown_or_unverified_at_levels=" + ",".join(
                            str(item) for item in smaller_unverified
                        )
                    else:
                        step_result = "smallest_on_grid_in_series"
                        if level == _COMPARE_LEVEL1:
                            reason = "no_smaller_nonzero_grid_points"
                        else:
                            reason = "all_smaller_nonzero_shifts_valid_replayed_negatives"
                steps.append(
                    {
                        "level": level,
                        "position": None if partial_row is None else partial_row["position"],
                        "screen_x_mm": None
                        if partial_row is None
                        else partial_row["screen_x_mm"],
                        "measured_visibility": None
                        if partial_row is None
                        else dict(partial_row["measured_visibility"]),
                        "candidate": classification["candidate"],
                        "pair_status": kind,
                        "step_result": step_result,
                        "reason": reason,
                        "evidence": _step_evidence(clear_row, partial_row),
                    }
                )
            smallest_steps = [
                step
                for step in steps
                if step["step_result"] == "smallest_on_grid_in_series"
            ]
            assert len(smallest_steps) <= 1
            start_row = series.get(start_level)
            if smallest_steps:
                smallest_step = smallest_steps[0]
                result = "smallest_on_grid_in_series"
                smallest = {
                    "level": smallest_step["level"],
                    "position": smallest_step["position"],
                    "screen_x_mm": smallest_step["screen_x_mm"],
                }
            else:
                result = "unresolved_minimality"
                smallest = None
            reduction_series.append(
                {
                    "seed": seed,
                    "lateral_mm": lateral,
                    "route": "on_route",
                    "fixed": {
                        "seed": seed,
                        "lateral_mm": lateral,
                        "obstacle_mm": None
                        if obstacle_mm is None
                        else list(obstacle_mm),
                    },
                    "only_changed": "screen_x_mm",
                    "result": result,
                    "start_level": start_level,
                    "start_position": None if start_row is None else start_row["position"],
                    "smallest": smallest,
                    "steps": steps,
                }
            )

    return {
        "rows": compact_rows,
        "counts": counts,
        "timings": timings,
        "paired_comparisons": {
            "note": "Within-series clear(level 0)->partial(level 1-3) primary transitions; "
            "missing clear leaves all its series pairs unknown; verification differences "
            "do not erase observed primary pair outcomes. Direction labels only.",
            "pairs": pair_records,
            "cells": pair_cells,
        },
        "candidates": candidates,
        "reduction": {"series": reduction_series},
    }


def _nonnegative_int(value: object, context: str, what: str) -> int:
    if type(value) is not int or value < 0:
        _fail(context, f"{what} must be a nonnegative built-in int")
    return value


def _monitor_number(value: object, context: str, what: str) -> float:
    if type(value) not in (int, float):
        _fail(context, f"{what} must be a finite number")
    try:
        number = float(value)
    except OverflowError:
        _fail(context, f"{what} must be finite")
    if not math.isfinite(number) or number < 0.0:
        _fail(context, f"{what} must be finite and nonnegative")
    return number


def _read_monitor(
    root: Path,
    relative: str,
    expected_sha: str,
    role: str,
    label: str,
) -> dict[str, Any]:
    context = f"monitor {label}"
    data = audit_module._anchored_bytes(
        root, relative, expected_sha, context, f"{label} monitor log"
    )
    lines = data.splitlines()
    if len(lines) < 2:
        _fail(context, "monitor log needs header, samples and exit line")
    if any(line == b"" for line in lines):
        _fail(context, "monitor log contains a blank line")
    objects: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        try:
            parsed = pilot_module._parse_strict_json(line, single_line=True)
        except ValueError as exc:
            _fail(context, f"line {index + 1} is not strict JSON: {exc}")
        if type(parsed) is not dict:
            _fail(context, f"line {index + 1} must be a JSON object")
        objects.append(parsed)
    header, samples, exit_line = objects[0], objects[1:-1], objects[-1]
    if set(header) != _HEADER_KEYS:
        _fail(context, "header fields mismatch")
    if set(exit_line) != _EXIT_KEYS:
        _fail(context, "exit line fields mismatch")
    _monitor_number(header["t"], context, "header.t")
    if type(header["utc"]) is not str or not header["utc"]:
        _fail(context, "header.utc must be a nonempty string")
    command = header["cmd"]
    if (
        type(command) is not list
        or not command
        or any(type(item) is not str for item in command)
    ):
        _fail(context, "header.cmd must be a list of strings")
    command_role = command[-1]
    if command_role not in ("primary", "verification") or command_role != role:
        _fail(context, "header command role mismatch")
    _nonnegative_int(header["initial_gpu"], context, "header.initial_gpu")
    if (
        type(header["monitor"]) is not str
        or len(header["monitor"]) != 64
        or any(ch not in "0123456789abcdef" for ch in header["monitor"])
    ):
        _fail(context, "header.monitor must be a lower-case SHA-256")
    _monitor_number(exit_line["t"], context, "exit.t")
    exit_code = exit_line["exit_code"]
    if type(exit_code) is not int:
        _fail(context, "exit.exit_code must be a built-in int")
    if not samples:
        _fail(context, "monitor log has no samples")
    terminal_values: list[int] = []
    device_values: list[int] = []
    missed = 0
    peak_rss = 0
    for index, sample in enumerate(samples):
        what = f"sample {index + 1}"
        if set(sample) != _SAMPLE_KEYS:
            _fail(context, f"{what} fields mismatch")
        _monitor_number(sample["t"], context, f"{what}.t")
        rss = _nonnegative_int(sample["rss"], context, f"{what}.rss")
        _nonnegative_int(sample["sum_peaks"], context, f"{what}.sum_peaks")
        _nonnegative_int(sample["n"], context, f"{what}.n")
        miss = _nonnegative_int(sample["miss"], context, f"{what}.miss")
        terminals = _nonnegative_int(sample["terminals"], context, f"{what}.terminals")
        device = sample["device_bytes"]
        if device is not None:
            device = _nonnegative_int(device, context, f"{what}.device_bytes")
            device_values.append(device)
        terminal_values.append(terminals)
        missed += miss
        if rss > peak_rss:
            peak_rss = rss
    return {
        "label": label,
        "role": role,
        "command_role": command_role,
        "path": relative,
        "sha256": expected_sha,
        "monitor_utc": header["utc"],
        "child_exit_code": exit_code,
        "monitor_elapsed_s": exit_line["t"],
        "terminal_range": [min(terminal_values), max(terminal_values)],
        "rss_sample_count": len(samples),
        "missed_lookups": missed,
        "peak_sampled_tree_rss_bytes": peak_rss,
        "device_sample_count": len(device_values),
        "max_sampled_device_bytes": None if not device_values else max(device_values),
    }


def _invocation_copy(label: str, scope_note: str, invocation: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {"label": label, "scope_note": scope_note}
    for key, value in invocation.items():
        clean[key] = dict(value) if type(value) is dict else value
    return clean


def _resources(
    provenance: dict[str, Any],
    root: Path,
    entries: tuple[dict[str, str], ...] = MONITOR_FILES,
) -> dict[str, Any]:
    monitor_invocations = [
        _read_monitor(
            root,
            entry["path"],
            entry["sha256"],
            entry["role"],
            entry["label"],
        )
        for entry in entries
    ]
    return {
        "monitor_scope": "Three pinned acquisition monitor JSONL logs; dummy monitor check excluded.",
        "monitor_note": "Sampled tree RSS and whole-device maxima come from sample lines only "
        "(not header/exit lines); whole-device values are sparse point samples, not continuous "
        "or per-process GPU claims. Monitor elapsed is wall time, distinct from episode timings.",
        "monitor_invocations": monitor_invocations,
        "archived_report_invocations": {
            "primary_resume_only": _invocation_copy(
                "primary_resume_only",
                "Archived runner report invocation for the resume process only; excludes the "
                "crashed first invocation; report-time snapshot, not an acquisition-close total.",
                provenance["primary_invocation"],
            ),
            "verification": _invocation_copy(
                "verification",
                "Archived runner report invocation for the verification process; report-time "
                "snapshot, not an acquisition-close total.",
                provenance["verification_invocation"],
            ),
        },
        "aggregate_storage_note": "Report-time invocation bytes and free-disk values are "
        "separate snapshots kept per invocation; they are not summed into cumulative storage "
        "or presented as acquisition-close totals. Monitor wall elapsed is distinct from "
        "episode timings in the timings section.",
    }


def _build_report(audit: dict[str, Any], resources: dict[str, Any]) -> dict[str, Any]:
    rows = audit["rows"]
    if type(rows) is not list or len(rows) != 40:
        _fail("audit", "audit report must contain exactly 40 primary rows")
    if [row.get("position") for row in rows] != list(range(40)):
        _fail("audit", "audit rows must be in unique frozen primary order 0..39")
    body = _reduce(rows)
    provenance = audit["provenance"]
    anchors = audit["anchors"]
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "task": TASK,
        "read_only": True,
        "scope": {
            "split": "development",
            "development_only": True,
            "layout_groups": len(_SEED_ORDER),
            "base_layouts": list(_SEED_ORDER),
            "quarantine": {
                "base_layouts": list(_SEED_ORDER),
                "all_variants_quarantined_from_confirmation": True,
                "pilot_remains_excluded": True,
            },
            "structure": {
                "on_route_series": len(_SEED_ORDER) * len(_ON_ROUTE_LATERALS),
                "on_route_series_laterals": list(_ON_ROUTE_LATERALS),
                "baseline_reused_within_series": True,
                "shared_absent_controls_once_per_seed_and_level": True,
                "pooled_verification_units": False,
                "unique_primary_positions": 40,
            },
            "prohibited_inferences": [
                "causality",
                "population_rate",
                "continuous_or_global_minimum",
                "prevention",
                "p_values",
                "independence",
            ],
        },
        "source": {
            "audit_schema": audit["schema"],
            "audit_version": audit["version"],
            "audit_task": audit["task"],
            "audit_canonical_sha256": AUDIT_CANONICAL_SHA256,
            "audit_anchors": dict(anchors),
            "audit_roles": {
                role: {
                    key: audit["roles"][role][key]
                    for key in (
                        "report_path",
                        "report_sha256",
                        "plan_path",
                        "plan_sha256",
                        "ledger_summary_sha256",
                        "run_id",
                        "eligible_count",
                        "invocation_count",
                    )
                }
                for role in ("primary", "verification")
            },
            "archived_git": dict(provenance["git"]),
        },
        "resources": resources,
        **body,
    }


def discovery_report() -> dict:
    """Fresh read-only report over the anchored discovery audit and acquisition monitors."""
    audit = audit_module.audit_discovery()
    if type(audit) is not dict:
        raise ValueError("discovery audit must be a JSON object")
    try:
        raw = pilot_module._strict_bytes(audit)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"discovery audit is not strict JSON: {exc}") from None
    digest = _sha(raw)
    if digest != AUDIT_CANONICAL_SHA256:
        raise ValueError(
            "discovery audit canonical SHA-256 mismatch: "
            f"expected {AUDIT_CANONICAL_SHA256}, got {digest}"
        )
    resources = _resources(audit["provenance"], ROOT)
    return _build_report(audit, resources)
