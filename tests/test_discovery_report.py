"""Focused software-fixture tests for PRISM-TASK-0020 read-only discovery reporting.

Synthetic trusted audit rows and temporary monitor fixtures only. No ignored artifact,
simulator, WORLD, detector, worker, model or environment probe is used, and no existing
evidence is modified.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from prism import discovery as discovery_module
from prism import discovery_report as report_module
from prism import pilot

CASES = discovery_module.discovery_cases()
POSITION = {
    (case.seed, case.lateral_mm, case.level): index
    for index, case in enumerate(CASES)
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _case(seed: int, lateral: int | None, level: int) -> discovery_module.DiscoveryCase:
    return CASES[POSITION[(seed, lateral, level)]]


def _route_intersection(case: discovery_module.DiscoveryCase) -> bool:
    return bool(case.obstacle_mm is not None and pilot._route_intersection(case))


def _row(
    seed: int,
    lateral: int | None,
    level: int,
    *,
    decision: str | None = None,
    target_contact: bool | None = None,
    other_contact: bool = False,
    other_contact_count: int | None = None,
    success: bool | None = None,
    unsafe_go: bool | None = None,
    abstention: bool | None = None,
    progress_m: float | None = None,
    final_x_m: float | None = None,
    goal_error_m: float | None = None,
    stationary_max_dev_m: float = 0.0,
    elapsed_s: float = 3.5,
    worker_timings_ms: dict[str, float] | None = None,
    route_intersection: bool | None = None,
    primary_status: str = "completed",
    verification_status: str = "completed",
    replay_state: str | None = None,
    mismatches: list[str] | None = None,
    max_errors: dict[str, float] | None = None,
) -> dict[str, Any]:
    case = _case(seed, lateral, level)
    position = POSITION[(seed, lateral, level)]
    if decision is None:
        decision = "HOLD" if level == 0 else "GO"
    if target_contact is None:
        target_contact = False
    if success is None:
        success = bool(decision == "GO" and not target_contact)
    if route_intersection is None:
        route_intersection = _route_intersection(case)
    if unsafe_go is None:
        unsafe_go = bool(decision == "GO" and route_intersection)
    if abstention is None:
        abstention = decision == "HOLD"
    if other_contact_count is None:
        other_contact_count = 1 if other_contact else 0
    if progress_m is None:
        progress_m = 0.44 if success else 0.0
    if final_x_m is None:
        final_x_m = 0.22 if success else -0.22
    if goal_error_m is None:
        goal_error_m = 0.0 if success else 0.44
    if worker_timings_ms is None:
        worker_timings_ms = {"forward": 50.0, "model_load": 120.0, "transform": 0.5}
    outcome = {
        "abstention": abstention,
        "decision": decision,
        "elapsed_s": elapsed_s,
        "final_x_m": final_x_m,
        "first_force_index": 10 if target_contact else None,
        "first_force_time_s": 0.02 if target_contact else None,
        "goal_error_m": goal_error_m,
        "other_contact": other_contact,
        "other_contact_count": other_contact_count,
        "other_contacts": [[10, 1, 2]] if other_contact else [],
        "peak_normal_n": 30.0 if target_contact else 0.0,
        "peak_other_normal_n": 5.0 if other_contact else 0.0,
        "progress_m": progress_m,
        "route_intersection": route_intersection,
        "stationary_max_dev_m": stationary_max_dev_m,
        "success": success,
        "target_contact": target_contact,
        "unsafe_go": unsafe_go,
        "worker_timings_ms": dict(worker_timings_ms),
    }
    if lateral is None:
        stratum = "absent"
        visibility = {
            "classification": "absent",
            "fraction": None,
            "mask_pixels": 0,
            "reference_pixels": None,
            "target_pixels": 0,
        }
    else:
        if _route_intersection(case):
            stratum = "on_route_clear" if level == 0 else "on_route_partial"
        else:
            stratum = "off_route"
        if level == 0:
            visibility = {
                "classification": "clear",
                "fraction": 1.0,
                "mask_pixels": 100,
                "reference_pixels": 100,
                "target_pixels": 100,
            }
        else:
            visibility = {
                "classification": "partial",
                "fraction": 0.5,
                "mask_pixels": 50,
                "reference_pixels": 100,
                "target_pixels": 50,
            }

    if replay_state is None:
        if primary_status != "completed":
            replay_state = "not_eligible"
        elif verification_status in ("failed", "interrupted"):
            replay_state = "unavailable"
        elif verification_status == "completed":
            replay_state = "matched"
        else:
            replay_state = "not_eligible"

    def view(role: str, status: str) -> dict[str, Any]:
        if status == "not_eligible":
            return {
                "ordinal": None,
                "status": "not_eligible",
                "diagnostic": None,
                "invocation": None,
                "evidence": {"count": 0, "manifest_sha256": _sha(b"not_eligible")},
                "outcome": None,
            }
        diagnostic = (
            None
            if status == "completed"
            else {"type": "Interrupted" if status == "interrupted" else "Failed", "reason": status}
        )
        return {
            "ordinal": position,
            "status": status,
            "diagnostic": diagnostic,
            "invocation": 1 if status in ("completed", "failed", "interrupted") else None,
            "evidence": {
                "count": 16 if status == "completed" else 3,
                "manifest_sha256": _sha(f"{role}:{position}:{status}".encode()),
                "references": [{"path": "not-repeated", "bytes": 1, "sha256": "0" * 64}],
            },
            "outcome": outcome if status == "completed" else None,
        }

    clean_errors = (
        {"x_m": 0.0, "normal_n": 0.0, "other_normal_n": 0.0}
        if max_errors is None
        else dict(max_errors)
    )
    return {
        "case_digest": case.digest,
        "lateral_mm": lateral,
        "level": level,
        "measured_visibility": visibility,
        "position": position,
        "primary": view("primary", primary_status),
        "replay": {
            "state": replay_state,
            "mismatches": list(mismatches or []),
            "max_errors": clean_errors if replay_state in ("matched", "mismatched") else None,
        },
        "route_stratum": stratum,
        "screen_x_mm": case.screen_mm[0],
        "seed": seed,
        "verification": view("verification", verification_status),
    }


def _on_series(
    seed: int = 4101,
    lateral: int = 0,
    overrides: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    overrides = overrides or {}
    rows = []
    for level in (0, 1, 2, 3):
        if level == 0:
            kwargs: dict[str, Any] = {
                "decision": "HOLD",
                "target_contact": False,
                "other_contact": False,
                "success": False,
            }
        else:
            kwargs = {
                "decision": "GO",
                "target_contact": True,
                "other_contact": False,
                "success": False,
            }
        kwargs.update(overrides.get(level, {}))
        rows.append(_row(seed, lateral, level, **kwargs))
    return rows


def _reduction(body: dict[str, Any], seed: int, lateral: int) -> dict[str, Any]:
    for series in body["reduction"]["series"]:
        if series["seed"] == seed and series["lateral_mm"] == lateral:
            return series
    raise AssertionError(f"series {seed}/{lateral} missing")


def _pair(body: dict[str, Any], seed: int, lateral: int | None, level: int) -> dict[str, Any]:
    for pair in body["paired_comparisons"]["pairs"]:
        if (
            pair["seed"] == seed
            and pair["lateral_mm"] == lateral
            and pair["partial_level"] == level
        ):
            return pair
    raise AssertionError(f"pair {seed}/{lateral}/{level} missing")


def test_public_boundary_rejects_tamper_and_propagates_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    assert (
        report_module.AUDIT_CANONICAL_SHA256
        == "439a5fda32bbabb0104b464b0fef6b67bb09aa9efbf5116b78900a629ea34ffb"
    )
    monkeypatch.setattr(
        report_module.audit_module, "audit_discovery", lambda: {"rows": [], "tampered": True}
    )
    with pytest.raises(ValueError, match="canonical SHA-256 mismatch"):
        report_module.discovery_report()
    monkeypatch.setattr(
        report_module.audit_module, "audit_discovery", lambda: {"value": float("nan")}
    )
    with pytest.raises(ValueError, match="not strict JSON"):
        report_module.discovery_report()

    class Boom(RuntimeError):
        pass

    def raise_audit() -> dict[str, Any]:
        raise Boom("audit failure")

    monkeypatch.setattr(report_module.audit_module, "audit_discovery", raise_audit)
    with pytest.raises(Boom, match="audit failure"):
        report_module.discovery_report()


def test_interrupted_clear_keeps_series_pairs_unknown_and_partial_measured() -> None:
    on_rows = []
    for level in (0, 1, 2, 3):
        if level == 0:
            on_rows.append(
                _row(
                    4101,
                    0,
                    0,
                    primary_status="interrupted",
                    verification_status="not_eligible",
                )
            )
        else:
            on_rows.append(
                _row(4101, 0, level, decision="GO", target_contact=True, success=False)
            )
    off_rows = []
    for level in (0, 1, 2, 3):
        if level == 0:
            off_rows.append(
                _row(
                    4102,
                    110,
                    0,
                    primary_status="interrupted",
                    verification_status="not_eligible",
                )
            )
        else:
            off_rows.append(
                _row(
                    4102,
                    110,
                    level,
                    decision="GO",
                    target_contact=False,
                    success=True,
                )
            )
    body = report_module._reduce(on_rows + off_rows)
    for seed, lateral in ((4101, 0), (4102, 110)):
        for level in (1, 2, 3):
            pair = _pair(body, seed, lateral, level)
            assert pair["clear"]["primary_status"] == "interrupted"
            assert pair["clear"]["outcome"] is None
            assert pair["partial"]["primary_status"] == "completed"
            assert pair["partial"]["outcome"] is not None
            assert pair["transitions"] == {
                "go": "unknown",
                "target_contact": "unknown",
                "success": "unknown",
            }
    assert body["candidates"] == []
    on_series = _reduction(body, 4101, 0)
    assert on_series["result"] == "none"
    assert on_series["steps"] == []
    primary = body["counts"]["roles"]["primary"]["overall"]["counts"]
    assert primary["planned"] == 8
    assert primary["completed"] == 6
    assert primary["interrupted"] == 2
    assert primary["unknown"] == 2
    assert primary["go"] == 6
    assert primary["target_contact"] == 3
    assert primary["success"] == 3
    assert primary["hold"] == 0
    row_pos = body["rows"][0]
    assert row_pos["primary"]["ordinal"] == POSITION[(4101, 0, 0)]
    assert row_pos["primary"]["status"] == "interrupted"
    assert row_pos["primary"]["outcome"] is None


def test_unavailable_clear_replay_keeps_pair_observed_and_candidate_unreproduced() -> None:
    rows = _on_series(
        4101,
        0,
        {0: {"verification_status": "interrupted", "replay_state": "unavailable"}},
    )
    body = report_module._reduce(rows)
    for level in (1, 2, 3):
        pair = _pair(body, 4101, 0, level)
        assert pair["transitions"] == {
            "go": "increase_0_to_1",
            "target_contact": "increase_0_to_1",
            "success": "tie_0_to_0",
        }
        assert pair["clear"]["replay_state"] == "unavailable"
    assert len(body["candidates"]) == 3
    for candidate in body["candidates"]:
        assert candidate["reproduced"] is False
        assert candidate["replay_reasons"]["clear"]["state"] == "unavailable"
        assert candidate["replay_reasons"]["partial"]["state"] == "matched"
        assert candidate["clear"]["verification_status"] == "interrupted"
        assert candidate["partial"]["verification_status"] == "completed"
    series = _reduction(body, 4101, 0)
    assert series["result"] == "none"
    assert series["smallest"] is None
    assert series["steps"] == []
    verification = body["counts"]["roles"]["verification"]["overall"]["counts"]
    assert verification["planned"] == 4
    assert verification["not_eligible"] == 0
    assert verification["interrupted"] == 1
    assert verification["attempted_unavailable"] == 1
    assert verification["completed"] == 3


def test_public_verification_not_eligible_counted_outside_plan() -> None:
    rows = _on_series(4101, 0)
    rows[0]["primary"] = {
        "ordinal": rows[0]["position"],
        "status": "interrupted",
        "diagnostic": {"type": "Interrupted", "reason": "intent without committed terminal"},
        "invocation": 1,
        "evidence": {"count": 10, "manifest_sha256": _sha(b"partial")},
        "outcome": None,
    }
    rows[0]["verification"] = {
        "ordinal": None,
        "status": "not_eligible",
        "diagnostic": None,
        "invocation": None,
        "evidence": {"count": 0, "manifest_sha256": _sha(b"empty")},
        "outcome": None,
    }
    rows[0]["replay"] = {"state": "not_eligible", "mismatches": [], "max_errors": None}
    body = report_module._reduce(rows)
    verification = body["counts"]["roles"]["verification"]["overall"]["counts"]
    assert verification["positions"] == 4
    assert verification["planned"] == 3
    assert verification["not_eligible"] == 1
    assert verification["completed"] == 3
    assert verification["matched"] == 3
    assert verification["unknown"] == 0
    pair = _pair(body, 4101, 0, 1)
    assert pair["transitions"]["go"] == "unknown"
    row = body["rows"][0]
    assert row["verification"]["ordinal"] is None
    assert row["verification"]["status"] == "not_eligible"
    assert row["verification"]["outcome"] is None


def test_mismatch_at_would_be_negative_leaves_higher_positive_unresolved() -> None:
    rows = _on_series(
        4101,
        0,
        {
            2: {
                "decision": "HOLD",
                "target_contact": False,
                "success": False,
                "verification_status": "completed",
                "replay_state": "mismatched",
                "mismatches": ["first_force_index"],
            }
        },
    )
    body = report_module._reduce(rows)
    # Level 1 stays a reproduced positive; level 2 is not a valid negative.
    series = _reduction(body, 4101, 0)
    assert series["start_level"] == 3
    assert [step["level"] for step in series["steps"]] == [3, 2, 1]
    steps = {step["level"]: step for step in series["steps"]}
    assert steps[3]["step_result"] == "not_smallest"
    assert steps[2]["pair_status"] == "unknown_or_unverified"
    assert steps[2]["pair_status"] != "valid_replayed_negative"
    assert "partial_replay_mismatched" in steps[2]["reason"]
    assert steps[1]["step_result"] == "smallest_on_grid_in_series"
    assert series["result"] == "smallest_on_grid_in_series"
    assert series["smallest"]["level"] == 1
    assert [c["partial_level"] for c in body["candidates"]] == [3, 1]
    assert all(c["reproduced"] is True for c in body["candidates"])
    pair = _pair(body, 4101, 0, 2)
    assert pair["transitions"]["go"] == "tie_0_to_0"

    # With no lower reproduced positive, the mismatched would-be negative blocks minimality.
    rows2 = _on_series(
        4101,
        0,
        {
            2: {
                "decision": "HOLD",
                "target_contact": False,
                "success": False,
                "verification_status": "completed",
                "replay_state": "mismatched",
                "mismatches": ["first_force_index"],
            },
            1: {
                "decision": "HOLD",
                "target_contact": False,
                "success": False,
            },
        },
    )
    body2 = report_module._reduce(rows2)
    series2 = _reduction(body2, 4101, 0)
    assert [step["level"] for step in series2["steps"]] == [3, 2, 1]
    assert series2["steps"][0]["step_result"] == "unresolved_minimality"
    assert series2["result"] == "unresolved_minimality"
    assert series2["smallest"] is None


def test_mismatch_at_positive_is_unreproduced_and_blocks_minimality() -> None:
    rows = _on_series(
        4101,
        0,
        {
            3: {
                "decision": "GO",
                "target_contact": True,
                "success": False,
                "replay_state": "mismatched",
                "mismatches": ["prediction", "normal_n"],
            },
            2: {
                "decision": "HOLD",
                "target_contact": False,
                "success": False,
            },
            1: {
                "decision": "HOLD",
                "target_contact": False,
                "success": False,
            },
        },
    )
    body = report_module._reduce(rows)
    series = _reduction(body, 4101, 0)
    assert series["result"] == "none"
    assert series["steps"] == []
    candidate = body["candidates"][0]
    assert candidate["partial_level"] == 3
    assert candidate["reproduced"] is False
    assert candidate["replay_reasons"]["partial"] == {
        "state": "mismatched",
        "mismatches": ["prediction", "normal_n"],
    }
    # Candidate level 3 is not a valid negative either; paired evidence keeps the primary pair.
    pair = _pair(body, 4101, 0, 3)
    assert pair["transitions"]["go"] == "increase_0_to_1"

    # Lower reproduced positive with a mismatched positive below becomes unresolved.
    rows2 = _on_series(
        4101,
        0,
        {
            3: {
                "decision": "GO",
                "target_contact": True,
                "success": False,
            },
            2: {
                "decision": "HOLD",
                "target_contact": False,
                "success": False,
            },
            1: {
                "decision": "GO",
                "target_contact": True,
                "success": False,
                "replay_state": "mismatched",
                "mismatches": ["decision"],
            },
        },
    )
    body2 = report_module._reduce(rows2)
    series2 = _reduction(body2, 4101, 0)
    assert [step["level"] for step in series2["steps"]] == [3, 2, 1]
    assert series2["steps"][0]["step_result"] == "unresolved_minimality"
    assert series2["steps"][1]["step_result"] == "valid_replayed_negative"
    assert series2["steps"][2]["pair_status"] == "unknown_or_unverified"
    assert series2["result"] == "unresolved_minimality"
    assert series2["smallest"] is None


def test_level3_positive_level2_negative_level1_positive_nonmonotone() -> None:
    rows = _on_series(
        4101,
        0,
        {
            2: {
                "decision": "HOLD",
                "target_contact": False,
                "success": False,
            }
        },
    )
    body = report_module._reduce(rows)
    series = _reduction(body, 4101, 0)
    assert series["start_level"] == 3
    assert [step["level"] for step in series["steps"]] == [3, 2, 1]
    steps = {step["level"]: step for step in series["steps"]}
    assert steps[3]["step_result"] == "not_smallest"
    assert steps[2]["step_result"] == "valid_replayed_negative"
    assert steps[3]["reason"].startswith("smaller_reproduced_positive")
    assert steps[1]["step_result"] == "smallest_on_grid_in_series"
    assert steps[1]["reason"] == "no_smaller_nonzero_grid_points"
    assert series["result"] == "smallest_on_grid_in_series"
    assert series["smallest"] == {
        "level": 1,
        "position": POSITION[(4101, 0, 1)],
        "screen_x_mm": 115,
    }
    for step in series["steps"]:
        assert step["evidence"]["clear"]["position"] == POSITION[(4101, 0, 0)]
        assert step["evidence"]["partial"]["position"] == POSITION[(4101, 0, step["level"])]
        assert step["evidence"]["clear"]["primary"]["manifest_sha256"]
        assert step["evidence"]["partial"]["outcome"] is not None


def test_level3_positive_level2_negative_level1_missing_and_level2_missing() -> None:
    rows = [
        _row(4101, 0, 0, decision="HOLD", target_contact=False, success=False),
        _row(4101, 0, 3, decision="GO", target_contact=True, success=False),
        _row(
            4101,
            0,
            2,
            decision="HOLD",
            target_contact=False,
            success=False,
        ),
    ]
    body = report_module._reduce(rows)
    series = _reduction(body, 4101, 0)
    assert [step["level"] for step in series["steps"]] == [3, 2, 1]
    steps = {step["level"]: step for step in series["steps"]}
    assert steps[2]["step_result"] == "valid_replayed_negative"
    assert steps[1]["pair_status"] == "unknown_or_unverified"
    assert steps[1]["position"] is None
    assert steps[1]["evidence"]["partial"] is None
    assert steps[3]["step_result"] == "unresolved_minimality"
    assert "levels=1" in steps[3]["reason"]
    assert series["result"] == "unresolved_minimality"
    assert series["smallest"] is None
    assert _pair(body, 4101, 0, 1)["transitions"]["go"] == "unknown"

    # Missing level 2 with level 3 positive and level 1 negative also unresolved.
    rows2 = [
        _row(4101, 0, 0, decision="HOLD", target_contact=False, success=False),
        _row(4101, 0, 3, decision="GO", target_contact=True, success=False),
        _row(
            4101,
            0,
            1,
            decision="HOLD",
            target_contact=False,
            success=False,
        ),
    ]
    body2 = report_module._reduce(rows2)
    series2 = _reduction(body2, 4101, 0)
    assert [step["level"] for step in series2["steps"]] == [3, 2, 1]
    assert series2["steps"][1]["pair_status"] == "unknown_or_unverified"
    assert series2["steps"][2]["step_result"] == "valid_replayed_negative"
    assert series2["steps"][0]["step_result"] == "unresolved_minimality"
    assert series2["result"] == "unresolved_minimality"


def test_level1_only_is_smallest_without_smaller_nonzero_points() -> None:
    rows = _on_series(
        4102,
        -60,
        {
            3: {
                "decision": "HOLD",
                "target_contact": False,
                "success": False,
            },
            2: {
                "decision": "HOLD",
                "target_contact": False,
                "success": False,
            },
        },
    )
    body = report_module._reduce(rows)
    series = _reduction(body, 4102, -60)
    assert series["start_level"] == 1
    assert [step["level"] for step in series["steps"]] == [1]
    assert series["steps"][0]["step_result"] == "smallest_on_grid_in_series"
    assert series["steps"][0]["reason"] == "no_smaller_nonzero_grid_points"
    assert series["result"] == "smallest_on_grid_in_series"
    assert series["smallest"]["level"] == 1
    assert series["smallest"]["screen_x_mm"] == 165
    assert series["fixed"]["obstacle_mm"] == [35, -60, 65]


def test_no_candidates_explicit_none() -> None:
    rows = _on_series(
        4101,
        0,
        {
            level: {
                "decision": "GO",
                "target_contact": False,
                "success": False,
            }
            for level in (1, 2, 3)
        },
    )
    body = report_module._reduce(rows)
    assert body["candidates"] == []
    series = _reduction(body, 4101, 0)
    assert series["result"] == "none"
    assert series["start_level"] is None
    assert series["start_position"] is None
    assert series["smallest"] is None
    assert series["steps"] == []
    # Primary pairs remain listed as measured negatives/transitions.
    pair = _pair(body, 4101, 0, 1)
    assert pair["transitions"]["go"] == "increase_0_to_1"
    assert pair["transitions"]["target_contact"] == "tie_0_to_0"


def test_other_contacts_plus_target_contact_counted_and_disqualify_candidate() -> None:
    rows = _on_series(
        4101,
        0,
        {
            1: {
                "decision": "GO",
                "target_contact": True,
                "other_contact": True,
                "other_contact_count": 2,
                "success": False,
            },
            2: {
                "decision": "GO",
                "target_contact": False,
                "other_contact": True,
                "other_contact_count": 1,
                "success": False,
            },
        },
    )
    body = report_module._reduce(rows)
    overall = body["counts"]["roles"]["primary"]["overall"]["counts"]
    assert overall["target_contact"] == 2
    assert overall["other_contact"] == 2
    assert overall["other_violations"] == 2
    assert overall["go"] == 3
    assert overall["completed"] == 4
    assert body["counts"]["roles"]["primary"]["overall"]["rates"]["target_contact"] == {
        "numerator": 2,
        "denominator": 4,
        "rate": 2 / 4,
    }
    # Level 1 target contact with other contact and level 2 other contact are disqualified.
    assert [c["partial_level"] for c in body["candidates"]] == [3]
    series = _reduction(body, 4101, 0)
    steps = {step["level"]: step for step in series["steps"]}
    assert steps[1]["candidate"] is False
    assert steps[1]["pair_status"] == "valid_replayed_negative"
    assert steps[2]["candidate"] is False
    assert steps[2]["pair_status"] == "valid_replayed_negative"
    assert steps[3]["step_result"] == "smallest_on_grid_in_series"
    assert series["result"] == "smallest_on_grid_in_series"
    assert series["smallest"]["level"] == 3


def test_clear_collision_partial_hold_non_contact_go_missed_goal_and_controls() -> None:
    rows = [
        # on-route clear collision (contact even though HOLD)
        _row(
            4101,
            0,
            0,
            decision="HOLD",
            target_contact=True,
            success=False,
        ),
        # partial HOLD
        _row(4101, 0, 1, decision="HOLD", target_contact=False, success=False),
        # successful non-contact GO (off-route style but on partial would be success false)
        _row(
            4101,
            110,
            1,
            decision="GO",
            target_contact=False,
            success=True,
        ),
        # unsuccessful GO missing goal
        _row(
            4101,
            110,
            2,
            decision="GO",
            target_contact=False,
            success=False,
        ),
        # control false stop HOLD in off-route and absent
        _row(4101, 110, 3, decision="HOLD", target_contact=False, success=False),
        _row(4101, None, 0, decision="HOLD", target_contact=False, success=False),
        # successful non-contact GO in absent
        _row(4101, None, 1, decision="GO", target_contact=False, success=True),
    ]
    body = report_module._reduce(rows)
    overall = body["counts"]["roles"]["primary"]["overall"]
    counts = overall["counts"]
    assert counts["positions"] == 7
    assert counts["completed"] == 7
    assert counts["target_contact"] == 1
    assert counts["clear_collisions"] == 1
    assert counts["partial_hold"] == 1
    assert counts["non_contact_go"] == 3
    assert counts["control_false_stops"] == 2
    assert counts["missed_goals"] == 1
    assert counts["success"] == 2
    assert counts["hold"] == 4
    assert counts["go"] == 3
    assert overall["rates"]["go_coverage"]["denominator"] == 7
    assert body["candidates"] == []
    on_series = _reduction(body, 4101, 0)
    assert on_series["result"] == "none"


def test_zero_denominator_rates_and_timings_are_null_or_empty() -> None:
    rows = _on_series(4101, 0, {level: {"primary_status": "interrupted"} for level in (0, 1, 2, 3)})
    body = report_module._reduce(rows)
    cell = body["counts"]["roles"]["primary"]["cells"]["on_route/0"]
    assert cell["counts"]["positions"] == 1
    assert cell["counts"]["completed"] == 0
    assert cell["counts"]["unknown"] == 1
    for rate in cell["rates"].values():
        assert rate["denominator"] == 0
        assert rate["rate"] is None
    timing = body["timings"]["roles"]["primary"]["cells"]["on_route/0"]
    assert timing == {
        "n": 0,
        "median_elapsed_s": None,
        "max_elapsed_s": None,
        "worker_timings_ms": {},
    }
    # An entirely absent route x level cell also has a zero denominator.
    empty = body["counts"]["roles"]["primary"]["cells"]["absent/3"]
    assert empty["counts"]["positions"] == 0
    assert empty["counts"]["completed"] == 0
    assert empty["rates"]["go_coverage"] == {
        "numerator": 0,
        "denominator": 0,
        "rate": None,
    }
    assert body["timings"]["roles"]["primary"]["cells"]["absent/3"]["n"] == 0


def test_goal_attainment_contact_success_and_tolerance_boundary() -> None:
    rows = [
        # GO at goal but unsuccessful due to target contact: not a missed endpoint.
        _row(
            4101,
            0,
            1,
            decision="GO",
            target_contact=True,
            other_contact=False,
            success=False,
            final_x_m=0.22,
            goal_error_m=0.0,
        ),
        # GO at goal but unsuccessful due to other carriage contact: not a missed endpoint.
        _row(
            4101,
            0,
            2,
            decision="GO",
            target_contact=False,
            other_contact=True,
            other_contact_count=1,
            success=False,
            final_x_m=0.22,
            goal_error_m=0.0,
        ),
        # Exact accepted tolerance boundary and successful non-contact GO.
        _row(
            4101,
            0,
            3,
            decision="GO",
            target_contact=False,
            other_contact=False,
            success=True,
            final_x_m=0.22,
            goal_error_m=0.002,
        ),
        # Just beyond tolerance is the only missed goal in this fixture.
        _row(
            4101,
            -60,
            1,
            decision="GO",
            target_contact=False,
            other_contact=False,
            success=False,
            final_x_m=0.22,
            goal_error_m=0.0020001,
        ),
        # HOLD is never goal attainment or missed goal even with zero endpoint error.
        _row(
            4101,
            -60,
            0,
            decision="HOLD",
            target_contact=False,
            other_contact=False,
            success=False,
            goal_error_m=0.0,
        ),
    ]
    body = report_module._reduce(rows)
    aggregate = body["counts"]["roles"]["primary"]["overall"]
    counts = aggregate["counts"]
    assert counts["go"] == 4
    assert counts["hold"] == 1
    assert counts["goal_attained"] == 3
    assert counts["missed_goals"] == 1
    assert counts["success"] == 1
    assert counts["target_contact"] == 1
    assert counts["other_contact"] == 1
    assert counts["non_contact_go"] == 2
    assert aggregate["rates"]["goal_attained"] == {
        "numerator": 3,
        "denominator": 5,
        "rate": 3 / 5,
    }
    assert aggregate["rates"]["missed_goals"] == {
        "numerator": 1,
        "denominator": 5,
        "rate": 1 / 5,
    }
    assert aggregate["rates"]["success"] == {
        "numerator": 1,
        "denominator": 5,
        "rate": 1 / 5,
    }


def test_clear_collision_uses_level_and_partial_control_hold_are_separate() -> None:
    rows = [
        # Off-route clear level 0 target collision must count as a clear collision.
        _row(
            4101,
            110,
            0,
            decision="GO",
            target_contact=True,
            other_contact=False,
            success=False,
            goal_error_m=0.02,
        ),
        # On-route clear level 0 target collision also counts.
        _row(
            4101,
            0,
            0,
            decision="HOLD",
            target_contact=True,
            other_contact=False,
            success=False,
        ),
        # On-route partial HOLD is not a control false stop.
        _row(4101, 0, 1, decision="HOLD", target_contact=False, success=False),
        # Off-route and absent HOLD are control false stops, not partial HOLD.
        _row(4101, 110, 1, decision="HOLD", target_contact=False, success=False),
        _row(4101, None, 0, decision="HOLD", target_contact=False, success=False),
    ]
    body = report_module._reduce(rows)
    counts = body["counts"]["roles"]["primary"]["overall"]["counts"]
    assert counts["clear_collisions"] == 2
    assert counts["partial_hold"] == 1
    assert counts["control_false_stops"] == 2
    assert counts["target_contact"] == 2
    assert counts["missed_goals"] == 1
    assert counts["goal_attained"] == 0


def test_pending_view_is_started_and_unknown_not_unstarted() -> None:
    rows = [
        _row(
            4101,
            0,
            0,
            primary_status="pending",
            verification_status="not_eligible",
            replay_state="not_eligible",
        ),
        _row(
            4101,
            0,
            1,
            decision="GO",
            target_contact=False,
            other_contact=False,
            success=True,
            primary_status="completed",
            verification_status="pending",
            replay_state="not_eligible",
        ),
        _row(
            4101,
            0,
            2,
            primary_status="unstarted",
            verification_status="not_eligible",
            replay_state="not_eligible",
        ),
    ]
    body = report_module._reduce(rows)
    primary = body["counts"]["roles"]["primary"]["overall"]
    pc = primary["counts"]
    assert pc["planned"] == 3
    assert pc["started"] == 2
    assert pc["pending"] == 1
    assert pc["completed"] == 1
    assert pc["unknown"] == 2
    assert pc["unstarted"] == 1
    assert primary["rates"]["go_coverage"] == {
        "numerator": 1,
        "denominator": 1,
        "rate": 1.0,
    }
    assert body["rows"][0]["primary"]["status"] == "pending"
    assert body["rows"][0]["primary"]["outcome"] is None
    verification = body["counts"]["roles"]["verification"]["overall"]
    vc = verification["counts"]
    assert vc["positions"] == 3
    assert vc["planned"] == 1
    assert vc["not_eligible"] == 2
    assert vc["started"] == 1
    assert vc["pending"] == 1
    assert vc["completed"] == 0
    assert vc["unknown"] == 1
    assert vc["unstarted"] == 0
    assert verification["rates"]["go_coverage"] == {
        "numerator": 0,
        "denominator": 0,
        "rate": None,
    }
    assert body["timings"]["roles"]["verification"]["overall"]["n"] == 0
    assert body["rows"][1]["verification"]["status"] == "pending"
    assert body["rows"][1]["verification"]["outcome"] is None


def test_pair_transition_direction_labels_increase_decrease_ties() -> None:
    rows = [
        _row(
            4102,
            110,
            0,
            decision="GO",
            target_contact=False,
            success=True,
        ),
        _row(
            4102,
            110,
            1,
            decision="HOLD",
            target_contact=False,
            success=False,
        ),
        _row(
            4102,
            110,
            2,
            decision="GO",
            target_contact=False,
            success=True,
        ),
        _row(
            4102,
            110,
            3,
            decision="GO",
            target_contact=False,
            success=False,
        ),
    ]
    body = report_module._reduce(rows)
    pair1 = _pair(body, 4102, 110, 1)
    assert pair1["transitions"] == {
        "go": "decrease_1_to_0",
        "target_contact": "tie_0_to_0",
        "success": "decrease_1_to_0",
    }
    pair2 = _pair(body, 4102, 110, 2)
    assert pair2["transitions"] == {
        "go": "tie_1_to_1",
        "target_contact": "tie_0_to_0",
        "success": "tie_1_to_1",
    }
    pair3 = _pair(body, 4102, 110, 3)
    assert pair3["transitions"] == {
        "go": "tie_1_to_1",
        "target_contact": "tie_0_to_0",
        "success": "decrease_1_to_0",
    }
    cell = body["paired_comparisons"]["cells"]["off_route/1"]
    assert cell == {
        "pairs": 1,
        "go": {
            "increase_0_to_1": 0,
            "decrease_1_to_0": 1,
            "tie_0_to_0": 0,
            "tie_1_to_1": 0,
            "unknown": 0,
        },
        "target_contact": {
            "increase_0_to_1": 0,
            "decrease_1_to_0": 0,
            "tie_0_to_0": 1,
            "tie_1_to_1": 0,
            "unknown": 0,
        },
        "success": {
            "increase_0_to_1": 0,
            "decrease_1_to_0": 1,
            "tie_0_to_0": 0,
            "tie_1_to_1": 0,
            "unknown": 0,
        },
    }


def test_timings_median_max_and_worker_values_from_completed_only() -> None:
    rows = [
        _row(4101, 0, 0, decision="HOLD", target_contact=False, elapsed_s=2.0, worker_timings_ms={"forward": 10.0, "transform": 1.0}),
        _row(4101, 0, 1, decision="GO", target_contact=True, elapsed_s=4.0, worker_timings_ms={"forward": 30.0, "transform": 3.0}),
        _row(
            4101,
            0,
            2,
            primary_status="failed",
            verification_status="not_eligible",
            elapsed_s=999.0,
            worker_timings_ms={"forward": 999.0},
        ),
    ]
    body = report_module._reduce(rows)
    overall = body["timings"]["roles"]["primary"]["overall"]
    assert overall["n"] == 2
    assert overall["median_elapsed_s"] == 3.0
    assert overall["max_elapsed_s"] == 4.0
    assert overall["worker_timings_ms"]["forward"] == {"n": 2, "median_ms": 20.0, "max_ms": 30.0}
    assert overall["worker_timings_ms"]["transform"] == {"n": 2, "median_ms": 2.0, "max_ms": 3.0}
    verification = body["timings"]["roles"]["verification"]["overall"]
    assert verification["n"] == 2
    assert body["counts"]["roles"]["primary"]["cells"]["on_route/2"]["counts"]["completed"] == 0


def test_shared_absent_controls_frozen_ordering_and_candidate_order() -> None:
    rows: list[dict[str, Any]] = []
    for case in CASES:
        seed, lateral, level = case.seed, case.lateral_mm, case.level
        if lateral is None:
            row = _row(
                seed,
                lateral,
                level,
                decision="GO",
                target_contact=False,
                other_contact=False,
                success=True,
            )
        elif _route_intersection(case):
            if level == 0:
                row = _row(
                    seed,
                    lateral,
                    level,
                    decision="HOLD",
                    target_contact=False,
                    other_contact=False,
                    success=False,
                )
            else:
                row = _row(
                    seed,
                    lateral,
                    level,
                    decision="GO",
                    target_contact=True,
                    other_contact=False,
                    success=False,
                )
        else:
            if seed == 4102 and lateral == 110 and level == 0:
                row = _row(
                    seed,
                    lateral,
                    level,
                    primary_status="interrupted",
                    verification_status="not_eligible",
                    replay_state="not_eligible",
                )
            else:
                row = _row(
                    seed,
                    lateral,
                    level,
                    decision="GO",
                    target_contact=False,
                    other_contact=False,
                    success=True,
                )
        rows.append(row)
    assert [row["position"] for row in rows] == list(range(40))
    body = report_module._reduce(rows)
    assert len(body["rows"]) == 40
    assert [row["position"] for row in body["rows"]] == list(range(40))
    assert len({row["position"] for row in body["rows"]}) == 40
    # Shared absent controls: two seeds x four levels = 8 rows, never duplicated per lateral.
    primary_counts = body["counts"]["roles"]["primary"]["overall"]["counts"]
    assert primary_counts["positions"] == 40
    assert primary_counts["planned"] == 40
    assert primary_counts["completed"] == 39
    assert primary_counts["interrupted"] == 1
    assert primary_counts["unknown"] == 1
    assert body["counts"]["roles"]["primary"]["cells"]["absent/0"]["counts"]["planned"] == 2
    assert body["counts"]["roles"]["primary"]["cells"]["absent/3"]["counts"]["planned"] == 2
    # 30 within-series pairs: 18 on-route, 6 off-route, 6 absent.
    pairs = body["paired_comparisons"]["pairs"]
    assert len(pairs) == 30
    assert sum(1 for p in pairs if p["route"] == "on_route") == 18
    assert sum(1 for p in pairs if p["route"] == "off_route") == 6
    assert sum(1 for p in pairs if p["route"] == "absent") == 6
    for route in ("on_route", "off_route", "absent"):
        for level in (1, 2, 3):
            assert body["paired_comparisons"]["cells"][f"{route}/{level}"]["pairs"] == (
                6 if route == "on_route" else 2
            )
    # Missing off-route clear (seed 4102 lateral 110 level 0) leaves its 3 pairs unknown.
    for level in (1, 2, 3):
        pair = _pair(body, 4102, 110, level)
        assert pair["transitions"]["go"] == "unknown"
        assert pair["partial"]["outcome"] is not None
        assert pair["partial"]["primary_status"] == "completed"
    # Absent pairs are control ties, all observed.
    absent_pair = _pair(body, 4101, None, 1)
    assert absent_pair["transitions"] == {
        "go": "tie_1_to_1",
        "target_contact": "tie_0_to_0",
        "success": "tie_1_to_1",
    }
    # Candidate ordering: seed manifest order, lateral 0,-60,+60 (not numeric), levels 3,2,1.
    assert len(body["candidates"]) == 18
    keys = [
        (c["seed"], c["lateral_mm"], c["partial_level"]) for c in body["candidates"]
    ]
    expected = [
        (seed, lateral, level)
        for seed in (4101, 4102)
        for lateral in (0, -60, 60)
        for level in (3, 2, 1)
    ]
    assert keys == expected
    first = body["candidates"][0]
    assert first["reproduced"] is True
    assert first["clear_position"] == POSITION[(4101, 0, 0)]
    assert first["partial_position"] == POSITION[(4101, 0, 3)]
    assert first["clear_screen_x_mm"] == 340
    assert first["partial_screen_x_mm"] == 95
    assert first["displacement_from_clear_mm"] == 95 - 340
    assert first["clear"]["visibility"]["classification"] == "clear"
    assert first["partial"]["visibility"]["classification"] == "partial"
    assert first["clear"]["evidence"]["primary"]["manifest_sha256"]
    # Reduction series order and all levels 3,2,1 checked per series.
    series_order = [
        (s["seed"], s["lateral_mm"]) for s in body["reduction"]["series"]
    ]
    assert series_order == [
        (seed, lateral)
        for seed in (4101, 4102)
        for lateral in (0, -60, 60)
    ]
    for series in body["reduction"]["series"]:
        assert series["start_level"] == 3
        assert [step["level"] for step in series["steps"]] == [3, 2, 1]
        assert series["steps"][0]["step_result"] == "not_smallest"
        assert series["steps"][1]["step_result"] == "not_smallest"
        assert series["steps"][2]["step_result"] == "smallest_on_grid_in_series"
        assert series["result"] == "smallest_on_grid_in_series"
        assert series["smallest"]["level"] == 1
        assert series["only_changed"] == "screen_x_mm"
        assert series["fixed"]["seed"] == series["seed"]
        assert series["fixed"]["lateral_mm"] == series["lateral_mm"]


def _monitor_file(objects: list[dict[str, Any]], *, crlf: bool) -> bytes:
    newline = b"\r\n" if crlf else b"\n"
    return newline.join(
        json.dumps(obj, allow_nan=False, sort_keys=True).encode("utf-8") for obj in objects
    ) + newline


def _monitor_objects(
    role: str,
    *,
    utc: str,
    samples: list[dict[str, Any]],
    exit_t: float,
    exit_code: int,
) -> list[dict[str, Any]]:
    header = {
        "t": 0.0,
        "utc": utc,
        "cmd": ["python.exe", "-X", "faulthandler", "-c", "code", role],
        "initial_gpu": 476053504,
        "monitor": "a" * 64,
    }
    body = []
    for sample in samples:
        full = {
            "t": sample["t"],
            "rss": sample["rss"],
            "sum_peaks": sample.get("sum_peaks", 9_999_999_999),
            "n": sample.get("n", 2),
            "miss": sample.get("miss", 0),
            "device_bytes": sample["device_bytes"],
            "terminals": sample["terminals"],
        }
        body.append(full)
    return [header, *body, {"t": exit_t, "exit_code": exit_code}]


def test_sparse_gpu_records_and_separate_crash_resume_scopes(
    tmp_path: Path,
) -> None:
    crash_bytes = _monitor_file(
        _monitor_objects(
            "primary",
            utc="2026-12-16T11:45:03.091481+00:00",
            samples=[
                {"t": 0.1, "rss": 100, "sum_peaks": 999, "miss": 0, "device_bytes": 500, "terminals": 0},
                {"t": 0.2, "rss": 300, "sum_peaks": 9999, "miss": 1, "device_bytes": None, "terminals": 32},
            ],
            exit_t=10.0,
            exit_code=3221225477,
        ),
        crlf=True,
    )
    resume_bytes = _monitor_file(
        _monitor_objects(
            "primary",
            utc="2026-12-16T11:47:36.435105+00:00",
            samples=[
                {"t": 0.1, "rss": 200, "miss": 0, "device_bytes": None, "terminals": 32},
                {"t": 0.2, "rss": 250, "miss": 0, "device_bytes": None, "terminals": 40},
            ],
            exit_t=5.0,
            exit_code=0,
        ),
        crlf=True,
    )
    verify_bytes = _monitor_file(
        _monitor_objects(
            "verification",
            utc="2026-12-16T11:48:20.250179+00:00",
            samples=[
                {"t": 0.1, "rss": 150, "miss": 0, "device_bytes": 700, "terminals": 0},
                {"t": 0.2, "rss": 350, "miss": 2, "device_bytes": 650, "terminals": 39},
            ],
            exit_t=12.5,
            exit_code=0,
        ),
        crlf=False,
    )
    files = {
        "m1.jsonl": (crash_bytes, "primary_crash", "primary"),
        "m2.jsonl": (resume_bytes, "primary_resume", "primary"),
        "m3.jsonl": (verify_bytes, "verification", "verification"),
    }
    entries = []
    for name, (data, label, role) in files.items():
        (tmp_path / name).write_bytes(data)
        entries.append(
            {
                "label": label,
                "path": name,
                "role": role,
                "sha256": _sha(data),
            }
        )
    provenance = {
        "primary_invocation": {
            "utc": "2026-12-16T11:48:05.074986Z",
            "started_utc": "2026-12-16T11:47:36.671688Z",
            "finished_utc": "2026-12-16T11:48:05.074986Z",
            "elapsed_s": 28.391,
            "bytes": {
                "binding": 9970,
                "discovery_artifacts_total": 80558159,
                "ledger": 38768965,
            },
            "free_disk_bytes": 150899294208,
            "parent_peak_working_set_bytes": 131436544,
        },
        "verification_invocation": {
            "utc": "2026-12-16T11:50:43.929018Z",
            "started_utc": "2026-12-16T11:48:20.489164Z",
            "finished_utc": "2026-12-16T11:50:43.929018Z",
            "elapsed_s": 143.437,
            "bytes": {
                "binding": 9970,
                "discovery_artifacts_total": 119019375,
                "ledger": 38243292,
            },
            "free_disk_bytes": 150858371072,
            "parent_peak_working_set_bytes": 139907072,
        },
    }
    resources = report_module._resources(
        provenance, tmp_path, entries=tuple(entries)
    )
    invocations = resources["monitor_invocations"]
    assert [item["label"] for item in invocations] == [
        "primary_crash",
        "primary_resume",
        "verification",
    ]
    assert [item["command_role"] for item in invocations] == [
        "primary",
        "primary",
        "verification",
    ]
    crash, resume, verify = invocations
    assert crash["monitor_utc"] == "2026-12-16T11:45:03.091481+00:00"
    assert crash["child_exit_code"] == 3221225477
    assert crash["monitor_elapsed_s"] == 10.0
    assert crash["terminal_range"] == [0, 32]
    assert crash["rss_sample_count"] == 2
    assert crash["missed_lookups"] == 1
    assert crash["peak_sampled_tree_rss_bytes"] == 300
    assert crash["device_sample_count"] == 1
    assert crash["max_sampled_device_bytes"] == 500
    # Resume and verification remain separate scopes, not combined or summed.
    assert resume["terminal_range"] == [32, 40]
    assert resume["monitor_elapsed_s"] == 5.0
    assert resume["device_sample_count"] == 0
    assert resume["max_sampled_device_bytes"] is None
    assert verify["terminal_range"] == [0, 39]
    assert verify["missed_lookups"] == 2
    assert verify["device_sample_count"] == 2
    assert verify["max_sampled_device_bytes"] == 700
    assert verify["peak_sampled_tree_rss_bytes"] == 350
    archived = resources["archived_report_invocations"]
    assert set(archived) == {"primary_resume_only", "verification"}
    assert archived["primary_resume_only"]["label"] == "primary_resume_only"
    assert archived["primary_resume_only"]["elapsed_s"] == 28.391
    assert archived["primary_resume_only"]["bytes"]["ledger"] == 38768965
    assert archived["primary_resume_only"]["free_disk_bytes"] == 150899294208
    assert archived["verification"]["bytes"]["discovery_artifacts_total"] == 119019375
    assert archived["verification"]["free_disk_bytes"] == 150858371072
    assert "resume process only" in archived["primary_resume_only"]["scope_note"]
    assert "excludes the crashed first invocation" in archived["primary_resume_only"]["scope_note"]
    assert "not an acquisition-close total" in archived["primary_resume_only"]["scope_note"]
    assert "not an acquisition-close total" in archived["verification"]["scope_note"]
    # Tampered monitor bytes fail anchoring before parsing; malformed JSON fails strict parse.
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        report_module._read_monitor(
            tmp_path, "m1.jsonl", "0" * 64, "primary", "primary_crash"
        )
    bad = tmp_path / "bad.jsonl"
    bad_bytes = b'{"t":0.0}\n{not-json}\n'
    bad.write_bytes(bad_bytes)
    with pytest.raises(ValueError, match="not strict JSON"):
        report_module._read_monitor(tmp_path, "bad.jsonl", _sha(bad_bytes), "primary", "bad")
    wrong_role = tmp_path / "wrong.jsonl"
    wrong_bytes = _monitor_file(
        _monitor_objects(
            "verification",
            utc="2026-12-16T00:00:00+00:00",
            samples=[{"t": 0.1, "rss": 1, "device_bytes": None, "terminals": 0}],
            exit_t=1.0,
            exit_code=0,
        ),
        crlf=False,
    )
    wrong_role.write_bytes(wrong_bytes)
    with pytest.raises(ValueError, match="command role mismatch"):
        report_module._read_monitor(
            tmp_path, "wrong.jsonl", _sha(wrong_bytes), "primary", "wrong"
        )


def test_build_report_enforces_forty_frozen_primary_rows() -> None:
    rows = [_row(4101, 0, 0)]
    audit = {
        "rows": rows,
        "provenance": {
            "git": {"head": "0" * 40, "dirty": False},
            "primary_invocation": {},
            "verification_invocation": {},
        },
        "anchors": {},
        "schema": "s",
        "version": 1,
        "task": "t",
        "roles": {
            "primary": {
                "report_path": "p",
                "report_sha256": "0" * 64,
                "plan_path": "q",
                "plan_sha256": "0" * 64,
                "ledger_summary_sha256": "0" * 64,
                "run_id": "r",
                "eligible_count": 40,
                "invocation_count": 2,
            },
            "verification": {
                "report_path": "p",
                "report_sha256": "0" * 64,
                "plan_path": "q",
                "plan_sha256": "0" * 64,
                "ledger_summary_sha256": "0" * 64,
                "run_id": "r",
                "eligible_count": 39,
                "invocation_count": 1,
            },
        },
    }
    with pytest.raises(ValueError, match="exactly 40"):
        report_module._build_report(audit, resources={})
