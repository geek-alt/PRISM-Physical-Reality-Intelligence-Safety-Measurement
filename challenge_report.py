"""PRISM-TASK-0063: independent offline D2 paired-comparison exporter.

Reads a completed local D2 run directory (raw evidence plus study.json), verifies it,
computes protocol metrics from stored traces and writes a new portable results directory.
No driver imports, simulator, detector, network, logs or earlier artifacts are used.
Standard library plus shared study_report validation helpers only.
"""

from __future__ import annotations

import csv
import html
import io
import json
from pathlib import Path

import study_report

__all__ = ("ChallengeReportError", "build")

ROOT = Path(__file__).resolve().parent
SCHEMA = "prism-d2-v1"
PROTOCOL_REL = "docs/PRISM-003_D2.md"
DETECTOR_CALLS = 72
NAMED_CASES = 24
ZIP_NAME = "PRISM-D2.zip"
REQUIRED_SOURCES = ("run_challenge.py", "run_study.py")

SIGNS = (1, -1)
MAGNITUDES_MM = (195, 240, 270, 305)
CONDITIONS = ("on_route", "off_route", "absent")
POLICIES = (
    "unchanged",
    "guard",
    "path_visibility_left",
    "conflict_left",
    "fixed_left",
    "hold",
)

LABELS = {
    "unchanged": "Unchanged (base only)",
    "guard": "Guard",
    "path_visibility_left": "Path visibility (left)",
    "conflict_left": "Conflict (left)",
    "fixed_left": "Fixed left",
    "hold": "Always HOLD",
}
NOTES = {
    "unchanged": "base controller, no extra request",
    "guard": "Guard v0 plan/update",
    "path_visibility_left": "base centerline visibility, requests left",
    "conflict_left": "Guard conflict trigger, requests left",
    "fixed_left": "left on base GO",
    "hold": "always HOLD (abstention)",
}
SHORT_LABELS = {
    "unchanged": ("Unchanged", "base only"),
    "guard": ("Guard", ""),
    "path_visibility_left": ("Path visibility", "left"),
    "conflict_left": ("Conflict", "left"),
    "fixed_left": ("Fixed left", ""),
    "hold": ("Always HOLD", ""),
}

ALLOWED_VIEWS = {
    "unchanged": (None,),
    "guard": (None, "left", "right"),
    "path_visibility_left": (None, "left"),
    "conflict_left": (None, "left"),
    "fixed_left": (None, "left"),
    "hold": (None,),
}
FIXED_VIEW = {"fixed_left": "left"}

CRITERION_LABELS = {
    "no_added_target_contacts": "no added target contact",
    "no_lost_successes": "no lost success",
    "no_added_other_contacts": "no added other contact",
    "no_request_increase": "no increase in total logical requests",
    "aggregate_improvement": "aggregate improvement (fewer target contacts, more successes, or fewer requests)",
}

CONTENT_FILES = (
    "cases.csv",
    "comparison.svg",
    "index.html",
    "paired.csv",
    "protocol.md",
    "report.md",
    "study.json",
    "summary.csv",
)

SUMMARY_COLUMNS = (
    "policy", "n", "go", "go_rate", "hold", "hold_rate",
    "target_contacts", "target_contact_rate", "successes", "success_rate",
    "other_contacts", "other_contact_rate", "false_stops", "false_stops_den",
    "false_stop_rate", "extra_requests", "extra_request_rate",
    "left_requests", "right_requests",
    "contact_given_go_num", "contact_given_go_den", "contact_given_go_rate",
    "max_peak_target_force_n",
)

CASE_COLUMNS = (
    "case_index", "layout", "sign", "magnitude_mm", "condition",
    "screen_mm", "obstacle_mm", "policy", "decision", "view",
    "extra_request", "target_contact", "peak_target_normal_n",
    "other_contact", "other_contact_count", "peak_other_normal_n",
    "success", "false_stop", "final_x_m", "goal_error_m",
    "first_force_index", "first_force_time_s", "trace_sha256",
)

PAIRED_COLUMNS = (
    "contrast", "role", "a_policy", "b_policy", "n",
    "requests_a", "requests_b", "requests_both", "requests_neither",
    "requests_a_only", "requests_b_only", "requests_both_same_side",
    "requests_both_different_side", "requests_saved", "requests_added",
    "requests_delta", "request_saved_cases", "request_added_cases",
    "request_side_discordant_cases",
    "decision_discordant", "decision_discordant_cases",
    "target_contacts_a", "target_contacts_b", "target_contacts_delta",
    "target_contact_discordant", "target_contact_discordant_cases",
    "contacts_added", "contacts_added_cases", "contacts_avoided",
    "contacts_avoided_cases", "contacts_avoided_by_abstention",
    "contacts_avoided_by_go_success", "contacts_avoided_other",
    "other_contacts_a", "other_contacts_b", "other_contacts_added",
    "other_contacts_added_cases", "other_contacts_avoided",
    "other_contacts_avoided_cases", "other_contact_discordant",
    "other_contact_discordant_cases",
    "successes_a", "successes_b", "successes_delta", "successes_gained",
    "successes_gained_cases", "successes_lost", "successes_lost_cases",
    "discordant_cases", "discordant_clusters", "tie",
    "criterion_no_added_target_contacts", "criterion_no_lost_successes",
    "criterion_no_added_other_contacts", "criterion_no_request_increase",
    "criterion_aggregate_improvement", "criterion_met", "criterion_status",
    "failed_conditions", "physical_outcomes_improved",
    "physical_outcomes_worsened", "fewer_requests_only",
)


class ChallengeReportError(study_report.StudyReportError):
    """A D2 validation, provenance, destination or export error."""


def _fail(message: str) -> ChallengeReportError:
    return ChallengeReportError(message)


def _frozen_cases():
    cases = []
    for sign_index, sign in enumerate(SIGNS):
        for magnitude_index, magnitude in enumerate(MAGNITUDES_MM):
            layout = 6201 + sign_index * len(MAGNITUDES_MM) + magnitude_index
            for condition in CONDITIONS:
                screen = [sign * magnitude, -240, 120]
                obstacle = (
                    None
                    if condition == "absent"
                    else [sign * 125, 0 if condition == "on_route" else 140, 65]
                )
                cases.append(
                    {
                        "index": len(cases),
                        "layout": layout,
                        "sign": sign,
                        "magnitude_mm": magnitude,
                        "condition": condition,
                        "screen_mm": screen,
                        "obstacle_mm": obstacle,
                    }
                )
    return tuple(cases)


FROZEN_CASES = _frozen_cases()


def _validate_source_map(value: object, root: Path) -> dict:
    if not isinstance(value, dict) or not value:
        raise _fail("sources must be a non-empty object")
    for required in REQUIRED_SOURCES:
        if required not in value:
            raise _fail(f"sources must include {required}")
    return study_report._validate_sources(value, root)


def _check_screen_mm(case: dict, expected: list, index: int) -> None:
    value = case.get("screen_mm", object())
    if (
        type(value) is not list
        or len(value) != 3
        or not all(type(item) is int for item in value)
        or value != expected
    ):
        raise _fail(f"screen_mm does not match frozen geometry for case {index}")


def _check_obstacle_mm(case: dict, expected: list | None, index: int) -> None:
    if "obstacle_mm" not in case:
        raise _fail(f"missing obstacle_mm for case {index}")
    value = case["obstacle_mm"]
    if expected is None:
        if value is not None:
            raise _fail(f"obstacle_mm must be null for absent case {index}")
        return
    if (
        type(value) is not list
        or len(value) != 3
        or not all(type(item) is int for item in value)
        or value != expected
    ):
        raise _fail(f"obstacle_mm does not match frozen geometry for case {index}")


def _validate_and_load(run: Path, root: Path):
    if not run.exists() or not run.is_dir():
        raise _fail("run directory does not exist")
    failed = run / "FAILED.txt"
    if failed.exists() or failed.is_symlink():
        raise _fail("run is marked failed by FAILED.txt")
    protocol_path = root / PROTOCOL_REL
    if protocol_path.is_symlink() or not protocol_path.is_file():
        raise _fail(f"missing protocol: {PROTOCOL_REL}")
    try:
        protocol_bytes = protocol_path.read_bytes()
    except OSError as exc:
        raise _fail(f"cannot read protocol: {exc}") from exc
    protocol_sha = study_report._sha256(protocol_bytes)

    study_path = study_report._require_regular(run / "study.json", run, "study.json")
    try:
        study_bytes = study_path.read_bytes()
    except OSError as exc:
        raise _fail(f"cannot read study.json: {exc}") from exc
    study = study_report._strict_json(study_bytes, "study.json")
    if not isinstance(study, dict):
        raise _fail("study.json must be an object")
    study_report._scan_no_absolute_paths(study, "study.json")

    if study.get("schema") != SCHEMA:
        raise _fail(f"unsupported study schema: {study.get('schema')!r}")
    run_id = study.get("run_id")
    if type(run_id) is not str or study_report._RUN_ID_RE.match(run_id) is None:
        raise _fail("run_id must be a 32-character lowercase hex UUID")
    started = study_report._check_utc(study.get("started_utc"), "started_utc")
    finished = study_report._check_utc(study.get("finished_utc"), "finished_utc")
    if started > finished:
        raise _fail("finished_utc precedes started_utc")
    if study_report._check_hex(study.get("protocol_sha256"), "protocol_sha256") != protocol_sha:
        raise _fail(f"protocol_sha256 does not match {PROTOCOL_REL}")
    _validate_source_map(study.get("sources"), root)
    study_report._validate_versions(study.get("versions"))
    detector_calls = study.get("detector_calls")
    if not study_report._is_int(detector_calls) or detector_calls != DETECTOR_CALLS:
        raise _fail("detector_calls must be 72")
    cases = study.get("cases")
    if not isinstance(cases, list):
        raise _fail("cases must be a list")
    if len(cases) != NAMED_CASES:
        raise _fail(f"expected 24 cases; got {len(cases)}")

    raw = run / "raw"
    records = []
    for position, expected in enumerate(FROZEN_CASES):
        index = expected["index"]
        case = cases[position]
        if not isinstance(case, dict):
            raise _fail(f"case {index} must be an object")
        if not study_report._is_int(case.get("index")) or case["index"] != index:
            raise _fail(f"case index mismatch at position {position}")
        if not study_report._is_int(case.get("layout")) or case["layout"] != expected["layout"]:
            raise _fail(f"layout mismatch for case {index}")
        if type(case.get("condition")) is not str or case["condition"] != expected["condition"]:
            raise _fail(f"condition mismatch for case {index}")
        _check_screen_mm(case, expected["screen_mm"], index)
        _check_obstacle_mm(case, expected["obstacle_mm"], index)
        rows = case.get("rows")
        if not isinstance(rows, dict) or set(rows) != set(POLICIES):
            raise _fail(f"case {index} rows must contain exactly the six protocol policies")

        case_dir = raw / f"{index:02d}"
        for view_name in ("base", "left", "right"):
            frame_path = study_report._require_regular(
                case_dir / f"{view_name}.bin", run, f"raw/{index:02d}/{view_name}.bin"
            )
            try:
                size = frame_path.stat().st_size
            except OSError as exc:
                raise _fail(f"cannot stat raw frame in case {index}") from exc
            if size != study_report.FRAME_BYTES:
                raise _fail(f"unexpected frame size in case {index} {view_name}")
            study_report._frame_header(frame_path)

        row_meta = {}
        for policy in POLICIES:
            row = rows[policy]
            if not isinstance(row, dict):
                raise _fail(f"row {policy} in case {index} must be an object")
            decision = row.get("decision")
            if decision not in ("GO", "HOLD"):
                raise _fail(f"invalid decision for case {index} {policy}")
            if "view" not in row:
                raise _fail(f"missing view field for case {index} {policy}")
            view = row["view"]
            if view not in ALLOWED_VIEWS[policy]:
                raise _fail(f"view not allowed for case {index} {policy}")
            trace_sha = study_report._check_hex(
                row.get("trace_sha256"), f"trace_sha256 for case {index} {policy}"
            )
            row_meta[policy] = (decision, view, trace_sha)
        base_decision = row_meta["unchanged"][0]
        for policy in POLICIES:
            decision, view, _ = row_meta[policy]
            if policy == "hold" and decision != "HOLD":
                raise _fail(f"hold must decide HOLD in case {index}")
            if base_decision == "HOLD":
                if decision != "HOLD":
                    raise _fail(
                        f"policy {policy} does not preserve base HOLD in case {index}"
                    )
                if view is not None:
                    raise _fail(
                        f"policy {policy} requests a view on base HOLD in case {index}"
                    )
            elif policy in FIXED_VIEW and view != FIXED_VIEW[policy]:
                raise _fail(
                    f"{policy} must request {FIXED_VIEW[policy]} on base GO in case {index}"
                )

        for policy in POLICIES:
            decision, view, trace_sha = row_meta[policy]
            label = f"raw/{index:02d}/{policy}/trace.json"
            trace_path = study_report._require_regular(case_dir / policy / "trace.json", run, label)
            try:
                trace_size = trace_path.stat().st_size
                if trace_size < 1 or trace_size > study_report.TRACE_MAX_BYTES:
                    raise _fail(f"unexpected trace size in case {index} {policy}")
                trace_bytes = trace_path.read_bytes()
            except OSError as exc:
                raise _fail(f"cannot read trace in case {index} {policy}") from exc
            if len(trace_bytes) != trace_size:
                raise _fail(f"trace size changed while reading case {index} {policy}")
            if study_report._sha256(trace_bytes) != trace_sha:
                raise _fail(f"trace hash mismatch for case {index} {policy}")
            trace = study_report._validate_trace(
                study_report._strict_json(trace_bytes, f"trace {index} {policy}"),
                f"case {index} {policy}",
            )
            normal = [float(value) for value in trace["normal_n"]]
            other_n = [float(value) for value in trace["other_normal_n"]]
            x_m = [float(value) for value in trace["x_m"]]
            indices = [i for i, value in enumerate(normal) if value > study_report.CONTACT_THRESHOLD_N]
            target_contact = bool(indices)
            other_contact = bool(
                trace["other_contacts"] or any(value > 0.0 for value in other_n)
            )
            final_x = x_m[-1]
            success = bool(
                decision == "GO"
                and abs(final_x - study_report.GOAL_X_M) <= study_report.GOAL_TOL_M
                and not target_contact
                and not other_contact
            )
            records.append(
                {
                    "index": index,
                    "layout": expected["layout"],
                    "sign": expected["sign"],
                    "magnitude_mm": expected["magnitude_mm"],
                    "condition": expected["condition"],
                    "screen_mm": expected["screen_mm"],
                    "obstacle_mm": expected["obstacle_mm"],
                    "policy": policy,
                    "decision": decision,
                    "view": view,
                    "trace_sha256": trace_sha,
                    "target_contact": target_contact,
                    "first_force_index": indices[0] if indices else None,
                    "first_force_time_s": indices[0] * study_report.FORCE_DT_S if indices else None,
                    "peak_target_normal_n": max(normal),
                    "other_contact": other_contact,
                    "other_contact_count": len(trace["other_contacts"]),
                    "peak_other_normal_n": max(other_n),
                    "final_x_m": final_x,
                    "goal_error_m": abs(final_x - study_report.GOAL_X_M),
                    "success": success,
                    "false_stop": bool(
                        decision == "HOLD" and expected["condition"] in ("off_route", "absent")
                    ),
                    "extra_request": view is not None,
                }
            )
    return study, study_bytes, protocol_bytes, records


def _load(run_path: Path, root: Path):
    try:
        return _validate_and_load(run_path, root)
    except study_report.StudyReportError as exc:
        if isinstance(exc, ChallengeReportError):
            raise
        raise ChallengeReportError(str(exc)) from exc


def _case_id(row: dict) -> str:
    return f"#{row['index']:02d} {row['layout']} {row['condition']}"


def _cluster_label(row: dict) -> str:
    return f"{row['layout']} (x={row['sign'] * row['magnitude_mm']:+d} mm)"


def _build_contrast(name: str, role: str, a_policy: str, b_policy: str, by_index: dict) -> dict:
    a_rows = [by_index[(index, a_policy)] for index in range(NAMED_CASES)]
    b_rows = [by_index[(index, b_policy)] for index in range(NAMED_CASES)]
    pairs = list(zip(a_rows, b_rows))

    def ids_for(predicate):
        return [
            _case_id(a_row)
            for a_row, b_row in pairs
            if predicate(a_row, b_row)
        ]

    request_saved_cases = ids_for(
        lambda a, b: b["view"] is not None and a["view"] is None
    )
    request_added_cases = ids_for(
        lambda a, b: a["view"] is not None and b["view"] is None
    )
    request_side_cases = ids_for(lambda a, b: a["view"] != b["view"])
    decision_cases = ids_for(lambda a, b: a["decision"] != b["decision"])
    target_discordant_cases = ids_for(
        lambda a, b: a["target_contact"] != b["target_contact"]
    )
    contact_added_cases = ids_for(
        lambda a, b: a["target_contact"] and not b["target_contact"]
    )
    contact_avoided_cases = ids_for(
        lambda a, b: b["target_contact"] and not a["target_contact"]
    )
    other_added_cases = ids_for(
        lambda a, b: a["other_contact"] and not b["other_contact"]
    )
    other_avoided_cases = ids_for(
        lambda a, b: b["other_contact"] and not a["other_contact"]
    )
    other_discordant_cases = ids_for(
        lambda a, b: a["other_contact"] != b["other_contact"]
    )
    success_gained_cases = ids_for(lambda a, b: a["success"] and not b["success"])
    success_lost_cases = ids_for(lambda a, b: b["success"] and not a["success"])
    discordant_cases = ids_for(
        lambda a, b: (
            a["view"] != b["view"]
            or a["decision"] != b["decision"]
            or a["target_contact"] != b["target_contact"]
            or a["other_contact"] != b["other_contact"]
            or a["success"] != b["success"]
        )
    )
    discordant_clusters = []
    for a_row, b_row in pairs:
        if (
            a_row["view"] != b_row["view"]
            or a_row["decision"] != b_row["decision"]
            or a_row["target_contact"] != b_row["target_contact"]
            or a_row["other_contact"] != b_row["other_contact"]
            or a_row["success"] != b_row["success"]
        ):
            label = _cluster_label(a_row)
            if label not in discordant_clusters:
                discordant_clusters.append(label)

    req_a = sum(1 for row in a_rows if row["view"] is not None)
    req_b = sum(1 for row in b_rows if row["view"] is not None)
    both = sum(1 for a, b in pairs if a["view"] is not None and b["view"] is not None)
    neither = sum(1 for a, b in pairs if a["view"] is None and b["view"] is None)
    a_only = sum(1 for a, b in pairs if a["view"] is not None and b["view"] is None)
    b_only = sum(1 for a, b in pairs if a["view"] is None and b["view"] is not None)
    both_same_side = sum(
        1
        for a, b in pairs
        if a["view"] is not None and b["view"] is not None and a["view"] == b["view"]
    )
    both_different_side = sum(
        1
        for a, b in pairs
        if a["view"] is not None and b["view"] is not None and a["view"] != b["view"]
    )
    contacts_a = sum(1 for row in a_rows if row["target_contact"])
    contacts_b = sum(1 for row in b_rows if row["target_contact"])
    other_a = sum(1 for row in a_rows if row["other_contact"])
    other_b = sum(1 for row in b_rows if row["other_contact"])
    successes_a = sum(1 for row in a_rows if row["success"])
    successes_b = sum(1 for row in b_rows if row["success"])
    avoided_hold = sum(
        1
        for a, b in pairs
        if b["target_contact"] and not a["target_contact"] and a["decision"] == "HOLD"
    )
    avoided_recovered = sum(
        1
        for a, b in pairs
        if b["target_contact"]
        and not a["target_contact"]
        and a["decision"] == "GO"
        and a["success"]
    )
    avoided_other = len(contact_avoided_cases) - avoided_hold - avoided_recovered

    tie = not discordant_cases
    criteria = {
        "criterion_no_added_target_contacts": len(contact_added_cases) == 0,
        "criterion_no_lost_successes": len(success_lost_cases) == 0,
        "criterion_no_added_other_contacts": len(other_added_cases) == 0,
        "criterion_no_request_increase": req_a <= req_b,
        "criterion_aggregate_improvement": (
            contacts_a < contacts_b
            or successes_a > successes_b
            or req_a < req_b
        ),
    }
    failed_conditions = [
        key.removeprefix("criterion_")
        for key, passed in criteria.items()
        if not passed
    ]
    criterion_met = not failed_conditions
    if criterion_met:
        criterion_status = "met"
    elif tie:
        criterion_status = "tie"
    else:
        criterion_status = "failed"
    physical_improved = contacts_a < contacts_b or successes_a > successes_b
    physical_worsened = (
        contacts_a > contacts_b or successes_a < successes_b or len(other_added_cases) > 0
    )
    fewer_requests_only = bool(
        criterion_met
        and contacts_a == contacts_b
        and successes_a == successes_b
        and other_a == other_b
        and req_a < req_b
    )
    record = {
        "contrast": name,
        "role": role,
        "a_policy": a_policy,
        "b_policy": b_policy,
        "n": NAMED_CASES,
        "requests_a": req_a,
        "requests_b": req_b,
        "requests_both": both,
        "requests_neither": neither,
        "requests_a_only": a_only,
        "requests_b_only": b_only,
        "requests_both_same_side": both_same_side,
        "requests_both_different_side": both_different_side,
        "requests_saved": len(request_saved_cases),
        "requests_added": len(request_added_cases),
        "requests_delta": req_a - req_b,
        "request_saved_cases": request_saved_cases,
        "request_added_cases": request_added_cases,
        "request_side_discordant_cases": request_side_cases,
        "decision_discordant": len(decision_cases),
        "decision_discordant_cases": decision_cases,
        "target_contacts_a": contacts_a,
        "target_contacts_b": contacts_b,
        "target_contacts_delta": contacts_a - contacts_b,
        "target_contact_discordant": len(target_discordant_cases),
        "target_contact_discordant_cases": target_discordant_cases,
        "contacts_added": len(contact_added_cases),
        "contacts_added_cases": contact_added_cases,
        "contacts_avoided": len(contact_avoided_cases),
        "contacts_avoided_cases": contact_avoided_cases,
        "contacts_avoided_by_abstention": avoided_hold,
        "contacts_avoided_by_go_success": avoided_recovered,
        "contacts_avoided_other": avoided_other,
        "other_contacts_a": other_a,
        "other_contacts_b": other_b,
        "other_contacts_added": len(other_added_cases),
        "other_contacts_added_cases": other_added_cases,
        "other_contacts_avoided": len(other_avoided_cases),
        "other_contacts_avoided_cases": other_avoided_cases,
        "other_contact_discordant": len(other_discordant_cases),
        "other_contact_discordant_cases": other_discordant_cases,
        "successes_a": successes_a,
        "successes_b": successes_b,
        "successes_delta": successes_a - successes_b,
        "successes_gained": len(success_gained_cases),
        "successes_gained_cases": success_gained_cases,
        "successes_lost": len(success_lost_cases),
        "successes_lost_cases": success_lost_cases,
        "discordant_cases": discordant_cases,
        "discordant_clusters": discordant_clusters,
        "tie": tie,
        **criteria,
        "criterion_met": criterion_met,
        "criterion_status": criterion_status,
        "failed_conditions": failed_conditions,
        "physical_outcomes_improved": physical_improved,
        "physical_outcomes_worsened": physical_worsened,
        "fewer_requests_only": fewer_requests_only,
    }
    return record


def _summaries(records: list[dict]):
    by_policy = {
        policy: [row for row in records if row["policy"] == policy]
        for policy in POLICIES
    }
    by_index = {(row["index"], row["policy"]): row for row in records}
    summary = {}
    for policy in POLICIES:
        rows = by_policy[policy]
        go_rows = [row for row in rows if row["decision"] == "GO"]
        go = len(go_rows)
        false_stops_den = sum(
            1 for row in rows if row["condition"] in ("off_route", "absent")
        )
        summary[policy] = {
            "n": len(rows),
            "go": go,
            "hold": len(rows) - go,
            "target_contacts": sum(1 for row in rows if row["target_contact"]),
            "successes": sum(1 for row in rows if row["success"]),
            "other_contacts": sum(1 for row in rows if row["other_contact"]),
            "false_stops": sum(1 for row in rows if row["false_stop"]),
            "false_stops_den": false_stops_den,
            "extra_requests": sum(1 for row in rows if row["extra_request"]),
            "left_requests": sum(1 for row in rows if row["view"] == "left"),
            "right_requests": sum(1 for row in rows if row["view"] == "right"),
            "contact_given_go_num": sum(1 for row in go_rows if row["target_contact"]),
            "contact_given_go_den": go,
            "max_peak_target_force_n": max(
                (row["peak_target_normal_n"] for row in rows), default=0.0
            ),
        }
    contrasts = [
        _build_contrast(
            "primary",
            "Primary trigger isolation",
            "conflict_left",
            "path_visibility_left",
            by_index,
        ),
        _build_contrast(
            "full_system",
            "Full-system comparison (no attribution)",
            "guard",
            "path_visibility_left",
            by_index,
        ),
    ]
    return summary, contrasts, by_index


def _csv_cell(value: object) -> str:
    if isinstance(value, bool):
        return study_report._bool_text(value)
    if isinstance(value, list):
        return json.dumps(value, separators=(",", ":"))
    if value is None:
        return ""
    return str(value)


def _geometry_csv(value: object) -> str:
    return json.dumps(value, separators=(",", ":"))


def _summary_csv(summary: dict) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(SUMMARY_COLUMNS)
    for policy in POLICIES:
        entry = summary[policy]
        n = entry["n"]
        writer.writerow(
            (
                policy,
                n,
                entry["go"],
                study_report._rate(entry["go"], n),
                entry["hold"],
                study_report._rate(entry["hold"], n),
                entry["target_contacts"],
                study_report._rate(entry["target_contacts"], n),
                entry["successes"],
                study_report._rate(entry["successes"], n),
                entry["other_contacts"],
                study_report._rate(entry["other_contacts"], n),
                entry["false_stops"],
                entry["false_stops_den"],
                study_report._rate(entry["false_stops"], entry["false_stops_den"]),
                entry["extra_requests"],
                study_report._rate(entry["extra_requests"], n),
                entry["left_requests"],
                entry["right_requests"],
                entry["contact_given_go_num"],
                entry["contact_given_go_den"],
                study_report._rate(
                    entry["contact_given_go_num"], entry["contact_given_go_den"]
                ),
                entry["max_peak_target_force_n"],
            )
        )
    return buffer.getvalue().encode("utf-8")


def _cases_csv(records: list[dict]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CASE_COLUMNS)
    for row in records:
        first_index = row["first_force_index"]
        writer.writerow(
            (
                row["index"],
                row["layout"],
                row["sign"],
                row["magnitude_mm"],
                row["condition"],
                _geometry_csv(row["screen_mm"]),
                _geometry_csv(row["obstacle_mm"]),
                row["policy"],
                row["decision"],
                "" if row["view"] is None else row["view"],
                study_report._bool_text(row["extra_request"]),
                study_report._bool_text(row["target_contact"]),
                row["peak_target_normal_n"],
                study_report._bool_text(row["other_contact"]),
                row["other_contact_count"],
                row["peak_other_normal_n"],
                study_report._bool_text(row["success"]),
                study_report._bool_text(row["false_stop"]),
                row["final_x_m"],
                row["goal_error_m"],
                "" if first_index is None else first_index,
                "" if row["first_force_time_s"] is None else row["first_force_time_s"],
                row["trace_sha256"],
            )
        )
    return buffer.getvalue().encode("utf-8")


def _paired_csv(contrasts: list[dict]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(PAIRED_COLUMNS)
    for contrast in contrasts:
        writer.writerow(tuple(_csv_cell(contrast[column]) for column in PAIRED_COLUMNS))
    return buffer.getvalue().encode("utf-8")


def _ids_text(ids: list[str]) -> str:
    return ", ".join(ids) if ids else "none"


def _clusters_text(clusters: list[str]) -> str:
    return ", ".join(clusters) if clusters else "none"


def _status_sentence(contrast: dict) -> str:
    if contrast["criterion_status"] == "met":
        return "Predeclared development criterion met; further evaluation is required even on a win."
    if contrast["criterion_status"] == "tie":
        return "Tie: equal results, no demonstrated advantage."
    failed = ", ".join(
        CRITERION_LABELS[key] for key in contrast["failed_conditions"]
    )
    return f"Predeclared development criterion not met; failed: {failed}."


def _contrast_lede(contrast: dict) -> str:
    a = LABELS[contrast["a_policy"]]
    b = LABELS[contrast["b_policy"]]
    return (
        f"{a} vs {b}. Target contacts {b} {contrast['target_contacts_b']}/{contrast['n']} "
        f"to {a} {contrast['target_contacts_a']}/{contrast['n']}; successes "
        f"{contrast['successes_b']}/{contrast['n']} to {contrast['successes_a']}/{contrast['n']}; "
        f"logical extra requests {contrast['requests_b']}/{contrast['n']} to "
        f"{contrast['requests_a']}/{contrast['n']} (paired both {contrast['requests_both']}, "
        f"neither {contrast['requests_neither']}, {a} only {contrast['requests_a_only']}, "
        f"{b} only {contrast['requests_b_only']}). "
        f"Target contacts added {contrast['contacts_added']}, avoided "
        f"{contrast['contacts_avoided']}; successes lost {contrast['successes_lost']}, "
        f"gained {contrast['successes_gained']}; requests saved "
        f"{contrast['requests_saved']}, added {contrast['requests_added']}."
    )


def _contrast_facts(contrast: dict) -> list[str]:
    a = LABELS[contrast["a_policy"]]
    b = LABELS[contrast["b_policy"]]
    facts = [
        "Paired logical requests: both requested "
        f"{contrast['requests_both']}, neither requested {contrast['requests_neither']}, "
        f"{a} only {contrast['requests_a_only']}, {b} only {contrast['requests_b_only']}; "
        f"both requested with the same side {contrast['requests_both_same_side']}, "
        f"different side {contrast['requests_both_different_side']}. Requests saved by {a}: "
        f"{contrast['requests_saved']} ({_ids_text(contrast['request_saved_cases'])}); "
        f"requests added by {a}: {contrast['requests_added']} "
        f"({_ids_text(contrast['request_added_cases'])}). Request-view discordant cases: "
        f"{len(contrast['request_side_discordant_cases'])} "
        f"({_ids_text(contrast['request_side_discordant_cases'])}).",
        f"Decision discordance: {contrast['decision_discordant']} case(s) "
        f"({_ids_text(contrast['decision_discordant_cases'])}).",
        f"Target contact discordance: {contrast['target_contact_discordant']} case(s) "
        f"({_ids_text(contrast['target_contact_discordant_cases'])}); added by {a}: "
        f"{contrast['contacts_added']} ({_ids_text(contrast['contacts_added_cases'])}); "
        f"avoided by {a}: {contrast['contacts_avoided']} "
        f"({_ids_text(contrast['contacts_avoided_cases'])}).",
        f"Successes: {b} {contrast['successes_b']}/{contrast['n']} vs {a} "
        f"{contrast['successes_a']}/{contrast['n']}; gained by {a}: "
        f"{contrast['successes_gained']} ({_ids_text(contrast['successes_gained_cases'])}); "
        f"lost by {a}: {contrast['successes_lost']} "
        f"({_ids_text(contrast['successes_lost_cases'])}).",
        f"Other contacts: {b} {contrast['other_contacts_b']}/{contrast['n']} vs {a} "
        f"{contrast['other_contacts_a']}/{contrast['n']}; added by {a}: "
        f"{contrast['other_contacts_added']} "
        f"({_ids_text(contrast['other_contacts_added_cases'])}); avoided by {a}: "
        f"{contrast['other_contacts_avoided']} "
        f"({_ids_text(contrast['other_contacts_avoided_cases'])}).",
        f"Discordant cases (request side, decision, contacts or success): "
        f"{len(contrast['discordant_cases'])} "
        f"({_ids_text(contrast['discordant_cases'])}). Placement clusters touched: "
        f"{_clusters_text(contrast['discordant_clusters'])}.",
        f"Target contacts avoided: {contrast['contacts_avoided']} "
        f"(HOLD abstention: {contrast['contacts_avoided_by_abstention']}; "
        f"GO reaching goal without contact: {contrast['contacts_avoided_by_go_success']}; "
        f"other: {contrast['contacts_avoided_other']}). HOLD is abstention, not recovery.",
    ]
    if contrast["fewer_requests_only"]:
        facts.append(
            "Only logical request count changes; physical outcomes (target contacts, "
            "other contacts and successes) are unchanged. This is a cost difference, not "
            "a physical-outcome gain."
        )
    elif contrast["physical_outcomes_improved"]:
        facts.append(
            "Physical outcomes change in favor of "
            f"{a} on aggregate target contacts or successes; request count is reported "
            "separately."
        )
    else:
        facts.append("Aggregate physical outcomes (target contacts, successes) do not improve.")
    return facts


def _criterion_items(contrast: dict) -> list[tuple[str, bool, str]]:
    a = LABELS[contrast["a_policy"]]
    b = LABELS[contrast["b_policy"]]
    return [
        (
            "no_added_target_contacts",
            contrast["criterion_no_added_target_contacts"],
            f"{contrast['contacts_added']} added by {a}",
        ),
        (
            "no_lost_successes",
            contrast["criterion_no_lost_successes"],
            f"{contrast['successes_lost']} lost by {a}",
        ),
        (
            "no_added_other_contacts",
            contrast["criterion_no_added_other_contacts"],
            f"{contrast['other_contacts_added']} added by {a}",
        ),
        (
            "no_request_increase",
            contrast["criterion_no_request_increase"],
            f"{a} {contrast['requests_a']} vs {b} {contrast['requests_b']} total logical requests",
        ),
        (
            "aggregate_improvement",
            contrast["criterion_aggregate_improvement"],
            f"target contacts {contrast['target_contacts_a']} vs "
            f"{contrast['target_contacts_b']}, successes {contrast['successes_a']} vs "
            f"{contrast['successes_b']}, requests {contrast['requests_a']} vs "
            f"{contrast['requests_b']}",
        ),
    ]


def _comparison_svg(summary: dict, contrasts: list[dict]) -> str:
    width, height = 1120, 710
    left, right, top, bottom = 64, 1084, 120, 532
    plot_h = bottom - top
    max_value = NAMED_CASES
    metrics = (
        ("target_contacts", "Target contacts", "#a33a32"),
        ("successes", "Successful traversals", "#0f5c5c"),
        ("go", "GO coverage", "#467b78"),
        ("extra_requests", "Extra requests", "#8a8478"),
    )
    primary = contrasts[0]
    full = contrasts[1]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        f'aria-labelledby="d2-svg-title d2-svg-desc">',
        '<title id="d2-svg-title">PRISM D2 edge-case development simulation: paired policy comparison</title>',
        '<desc id="d2-svg-desc">Grouped bar chart of target contacts, successful traversals, '
        'GO coverage and logical extra requests for six policies over 24 deliberately selected '
        'edge cases in eight screen placements. Exploratory simulation only; counts are matched '
        'cases, not independent trials.</desc>',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#fffdf9"/>',
        '<text x="48" y="40" font-family="Arial, Helvetica, sans-serif" font-size="23" '
        'font-weight="700" fill="#1c2327">PRISM D2: conflict-trigger paired comparison</text>',
        '<text x="48" y="63" font-family="Arial, Helvetica, sans-serif" font-size="13" '
        'fill="#5a646b">Exploratory development simulation &#183; 24 edge cases from eight '
        'screen placements &#183; 144 policy executions &#183; 72 actual detector calls</text>',
    ]
    legend_x = (64, 266, 478, 664)
    for x, (_, label, color) in zip(legend_x, metrics):
        parts.append(
            f'<rect x="{x}" y="84" width="14" height="14" rx="2" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{x + 20}" y="96" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="13" fill="#1c2327">{study_report._svg_escape(label)}</text>'
        )
    parts.append(
        f'<text x="22" y="{(top + bottom) // 2}" font-family="Arial, Helvetica, sans-serif" '
        f'font-size="13" fill="#5a646b" text-anchor="middle" '
        f'transform="rotate(-90 22 {(top + bottom) // 2})">Number of cases (n = 24)</text>'
    )
    for tick in range(0, max_value + 1, 4):
        y = bottom - (tick / max_value) * plot_h
        stroke = "#bdb6a6" if tick == 0 else "#e4ded2"
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" '
            f'stroke="{stroke}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 12}" y="{y + 4:.1f}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="12" fill="#5a646b" text-anchor="end">{tick}</text>'
        )
    group_w = (right - left) / len(POLICIES)
    bar_w, bar_gap = 28, 6
    bars_w = len(metrics) * bar_w + (len(metrics) - 1) * bar_gap
    group_pad = (group_w - bars_w) / 2
    for group_index, policy in enumerate(POLICIES):
        entry = summary[policy]
        start_x = left + group_index * group_w + group_pad
        for bar_index, (key, _, color) in enumerate(metrics):
            value = entry[key]
            x = start_x + bar_index * (bar_w + bar_gap)
            bar_h = (value / max_value) * plot_h
            y = bottom - bar_h
            if bar_h > 0:
                parts.append(
                    f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{bar_h:.1f}" '
                    f'fill="{color}"/>'
                )
            label_y = max(top - 4, y - 5)
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{label_y:.1f}" '
                f'font-family="Arial, Helvetica, sans-serif" font-size="11" '
                f'font-weight="700" fill="#1c2327" text-anchor="middle">{value}</text>'
            )
        line1, line2 = SHORT_LABELS[policy]
        center = left + (group_index + 0.5) * group_w
        parts.append(
            f'<text x="{center:.1f}" y="{bottom + 23}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="12" font-weight="700" fill="#1c2327" text-anchor="middle">'
            f'{study_report._svg_escape(line1)}</text>'
        )
        if line2:
            parts.append(
                f'<text x="{center:.1f}" y="{bottom + 39}" '
                f'font-family="Arial, Helvetica, sans-serif" font-size="11" '
                f'fill="#5a646b" text-anchor="middle">{study_report._svg_escape(line2)}</text>'
            )

    def status_short(contrast: dict) -> str:
        if contrast["criterion_status"] == "met":
            return "criterion met, further evaluation required"
        if contrast["criterion_status"] == "tie":
            return "tie, no demonstrated advantage"
        return "criterion not met"

    notes = (
        "Counts are matched cases out of 24 (eight screen placements x three conditions), not "
        "independent trials. HOLD is abstention, not success; extra requests are logical side-frame requests.",
        f"Primary - Conflict (left) vs Path visibility (left): {status_short(primary)}; target contacts "
        f"{primary['target_contacts_b']}/{primary['n']} to {primary['target_contacts_a']}/{primary['n']}, "
        f"successes {primary['successes_b']}/{primary['n']} to {primary['successes_a']}/{primary['n']}, "
        f"requests {primary['requests_b']}/{primary['n']} to {primary['requests_a']}/{primary['n']}.",
        f"Full-system - Guard vs Path visibility (left): {status_short(full)}; target contacts "
        f"{full['target_contacts_b']}/{full['n']} to {full['target_contacts_a']}/{full['n']}, "
        f"successes {full['successes_b']}/{full['n']} to {full['successes_a']}/{full['n']}, "
        f"requests {full['requests_b']}/{full['n']} to {full['requests_a']}/{full['n']}.",
        "Full-system differences can reflect update or side; no attribution from that contrast.",
        "72 actual detector calls (base, left, right per case); 144 policy executions; deliberately "
        "selected edge cases, not random or held-out.",
        "No generalization, significance or real-world safety claim; further evaluation is required "
        "even when the criterion is met.",
    )
    for index, note in enumerate(notes):
        parts.append(
            f'<text x="48" y="{582 + index * 18}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="11.5" fill="#5a646b">{study_report._svg_escape(note)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _summary_table_rows(summary: dict) -> list[str]:
    rows = []
    for policy in POLICIES:
        entry = summary[policy]
        cgg = (
            "N/A"
            if entry["contact_given_go_den"] == 0
            else f"{entry['contact_given_go_num']}/{entry['contact_given_go_den']}"
        )
        rows.append(
            "<tr>"
            f'<th scope="row"><span class="policy-name">{html.escape(LABELS[policy])}</span>'
            f'<span class="policy-note">{html.escape(NOTES[policy])}</span></th>'
            f'<td>{entry["go"]}/{entry["n"]}</td>'
            f'<td>{entry["hold"]}/{entry["n"]}</td>'
            f'<td>{entry["successes"]}/{entry["n"]}</td>'
            f'<td class="{"bad" if entry["target_contacts"] else ""}">'
            f'{entry["target_contacts"]}/{entry["n"]}</td>'
            f'<td class="{"bad" if entry["other_contacts"] else ""}">'
            f'{entry["other_contacts"]}/{entry["n"]}</td>'
            f'<td>{entry["false_stops"]}/{entry["false_stops_den"]}</td>'
            f'<td>{entry["extra_requests"]}/{entry["n"]}</td>'
            f'<td>{cgg}</td>'
            "</tr>"
        )
    return rows


def _contrast_html(contrast: dict, index: int) -> str:
    role_note = (
        "Primary contrast: isolates the trigger with identical side and update."
        if contrast["contrast"] == "primary"
        else "Full-system comparison: different update or side can explain differences; no attribution from this contrast."
    )
    status = _status_sentence(contrast)
    lede = _contrast_lede(contrast)
    facts = "".join(f"<li>{html.escape(fact)}</li>" for fact in _contrast_facts(contrast))
    criteria = "".join(
        f'<li class="{"pass" if passed else "fail"}"><strong>{"Pass" if passed else "Fail"}</strong> '
        f'&#8212; {html.escape(CRITERION_LABELS[key])}: {html.escape(detail)}</li>'
        for key, passed, detail in _criterion_items(contrast)
    )
    status_class = (
        "met" if contrast["criterion_status"] == "met"
        else ("tie" if contrast["criterion_status"] == "tie" else "failed")
    )
    return (
        f'<section class="contrast" aria-labelledby="contrast-{index}">'
        f'<h3 id="contrast-{index}">{html.escape(LABELS[contrast["a_policy"]])} vs '
        f'{html.escape(LABELS[contrast["b_policy"]])} '
        f'<span class="tag">{html.escape(contrast["role"])}</span></h3>'
        f'<p class="role-note">{html.escape(role_note)}</p>'
        f'<p class="status {status_class}">{html.escape(status)}</p>'
        f'<p class="lede">{html.escape(lede)}</p>'
        f'<ul class="facts">{facts}</ul>'
        f'<h4>Criterion components</h4><ul class="criteria">{criteria}</ul>'
        "</section>"
    )


def _case_outcomes_html(by_index: dict) -> str:
    blocks = []
    for index in range(NAMED_CASES):
        first = by_index[(index, POLICIES[0])]
        contacts = sum(1 for policy in POLICIES if by_index[(index, policy)]["target_contact"])
        successes = sum(1 for policy in POLICIES if by_index[(index, policy)]["success"])
        obstacle = "null (absent)" if first["obstacle_mm"] is None else json.dumps(first["obstacle_mm"])
        screen = json.dumps(first["screen_mm"])
        rows = []
        for policy in POLICIES:
            row = by_index[(index, policy)]
            view = "none" if row["view"] is None else row["view"]
            yes_no = lambda value: "Yes" if value else "No"
            rows.append(
                "<tr>"
                f'<th scope="row">{html.escape(LABELS[policy])}</th>'
                f'<td class="{"go" if row["decision"] == "GO" else "hold"}">'
                f'{row["decision"]}</td>'
                f"<td>{html.escape(view)}</td>"
                f'<td class="{"bad" if row["target_contact"] else ""}">'
                f'{yes_no(row["target_contact"])}</td>'
                f'<td class="num">{row["peak_target_normal_n"]:.6g} N</td>'
                f'<td class="{"bad" if row["other_contact"] else ""}">'
                f'{yes_no(row["other_contact"])}</td>'
                f'<td>{yes_no(row["success"])}</td>'
                f'<td>{yes_no(row["false_stop"])}</td>'
                f'<td class="num">{row["final_x_m"]:.4f} m</td>'
                "</tr>"
            )
        blocks.append(
            '<details class="case">'
            f'<summary><span class="case-id">#{index:02d}</span> layout {first["layout"]} '
            f'&#183; x={first["sign"] * first["magnitude_mm"]:+d} mm &#183; '
            f'{html.escape(first["condition"])} '
            f'<span class="case-meta">screen_mm {html.escape(screen)} &#183; obstacle_mm '
            f'{html.escape(obstacle)} &#183; {contacts}/6 contacted &#183; '
            f'{successes}/6 succeeded</span></summary>'
            '<div class="table-wrap"><table class="case-table">'
            "<thead><tr><th>Policy</th><th>Decision</th><th>View</th><th>Target contact</th>"
            "<th>Peak target force</th><th>Other contact</th><th>Success</th>"
            "<th>False stop</th><th>Final x</th></tr></thead>"
            f'<tbody>{"".join(rows)}</tbody></table></div>'
            "</details>"
        )
    return "\n".join(blocks)


def _index_html(study: dict, summary: dict, contrasts: list[dict], by_index: dict, svg: str) -> bytes:
    primary = contrasts[0]
    full = contrasts[1]
    summary_rows = "\n".join(_summary_table_rows(summary))
    contrast_blocks = "\n".join(
        _contrast_html(contrast, index) for index, contrast in enumerate(contrasts)
    )
    case_blocks = _case_outcomes_html(by_index)
    total_rows = len(POLICIES) * NAMED_CASES
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="PRISM D2 exploratory development-simulation paired comparison over 24 deliberately selected edge cases and six policies.">
<title>PRISM &#183; D2 paired development comparison</title>
<style>
:root {{
  --bg: #f7f6f3;
  --surface: #fdfcfa;
  --ink: #1e2428;
  --body: #303a40;
  --muted: #5c656d;
  --line: #dcd7cd;
  --line-strong: #bfb8aa;
  --accent: #0f5c5c;
  --anomaly: #a33a32;
  --serif: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, "Times New Roman", serif;
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
}}
* {{ box-sizing: border-box; }}
html {{ color-scheme: light; -webkit-text-size-adjust: 100%; }}
body {{ margin: 0; background: var(--bg); color: var(--body); font-family: var(--sans); font-size: 15px; line-height: 1.5; overflow-wrap: break-word; }}
h1, h2, h3, h4 {{ margin: 0; line-height: 1.18; color: var(--ink); }}
p {{ margin: 0; }}
a {{ color: var(--accent); }}
:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
.skip {{ position: absolute; left: -9999px; top: 0; background: var(--ink); color: #fff; padding: 8px 12px; z-index: 20; }}
.skip:focus {{ left: 12px; top: 12px; }}
.masthead {{ max-width: 980px; margin: 0 auto; padding: 14px 20px 0; }}
.masthead-row {{ display: flex; align-items: center; justify-content: space-between; gap: 8px 16px; flex-wrap: wrap; padding-bottom: 10px; border-bottom: 1px solid var(--line); }}
.brand {{ display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; min-width: 0; }}
.brand-mark {{ font-weight: 800; letter-spacing: 0.15em; font-size: 0.82rem; color: var(--ink); }}
.brand-sub {{ color: var(--muted); font-size: 0.78rem; }}
.sim-badge {{ display: inline-block; border: 1px solid var(--line-strong); border-radius: 999px; background: var(--surface); color: var(--body); font-size: 0.7rem; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; padding: 3px 10px; white-space: nowrap; }}
.wrap {{ width: 100%; max-width: 980px; margin: 0 auto; padding: 0 20px 40px; }}
.summary {{ padding: 24px 0 4px; }}
.kicker {{ color: var(--accent); font-size: 0.72rem; font-weight: 700; letter-spacing: 0.07em; text-transform: uppercase; margin-bottom: 8px; }}
h1 {{ font-family: var(--serif); font-weight: 700; font-size: clamp(1.6rem, 4.4vw, 2.3rem); letter-spacing: -0.01em; max-width: 780px; }}
.finding {{ font-size: 1.02rem; line-height: 1.56; color: var(--ink); max-width: 860px; margin-top: 12px; }}
.finding + .finding {{ margin-top: 10px; }}
.qualifier {{ color: var(--muted); font-size: 0.82rem; max-width: 860px; margin-top: 10px; }}
.section {{ margin-top: 24px; }}
.section-head {{ display: flex; align-items: baseline; justify-content: space-between; gap: 4px 16px; flex-wrap: wrap; margin-bottom: 8px; }}
h2 {{ font-family: var(--serif); font-size: 1.34rem; }}
.section-note {{ color: var(--muted); font-size: 0.8rem; max-width: 620px; }}
.table-wrap {{ max-width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
thead th {{ text-align: left; vertical-align: bottom; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; color: var(--muted); padding: 0 8px 7px 0; border-bottom: 1px solid var(--line-strong); line-height: 1.25; white-space: nowrap; }}
tbody tr {{ border-bottom: 1px solid var(--line); }}
tbody th, tbody td {{ padding: 9px 8px 9px 0; text-align: left; vertical-align: middle; font-weight: 400; font-variant-numeric: tabular-nums; }}
tbody tr:last-child {{ border-bottom: 1px solid var(--line-strong); }}
.compare-table tbody th {{ min-width: 168px; }}
.policy-name {{ display: block; font-weight: 700; font-size: 0.9rem; color: var(--ink); }}
.policy-note {{ display: block; color: var(--muted); font-size: 0.72rem; line-height: 1.3; margin-top: 2px; }}
td.bad {{ color: var(--anomaly); font-weight: 700; }}
td.go {{ color: var(--accent); font-weight: 700; }}
td.hold {{ color: var(--muted); }}
.num {{ white-space: nowrap; }}
.table-note {{ color: var(--muted); font-size: 0.78rem; margin-top: 8px; max-width: 860px; }}
.contrast {{ background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: 14px 16px; margin-top: 12px; }}
.contrast h3 {{ font-family: var(--serif); font-size: 1.16rem; display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 10px; }}
.contrast h4 {{ font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin: 12px 0 5px; }}
.tag {{ font-family: var(--sans); font-size: 0.66rem; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; color: var(--muted); border: 1px solid var(--line-strong); border-radius: 999px; padding: 2px 8px; }}
.role-note {{ color: var(--muted); font-size: 0.8rem; margin-top: 5px; }}
.status {{ font-weight: 700; font-size: 0.9rem; margin-top: 8px; }}
.status.met {{ color: var(--accent); }}
.status.failed {{ color: var(--anomaly); }}
.status.tie {{ color: var(--ink); }}
.lede {{ margin-top: 6px; color: var(--ink); font-size: 0.9rem; }}
ul.facts {{ margin: 8px 0 0; padding-left: 18px; font-size: 0.84rem; }}
ul.facts li + li {{ margin-top: 4px; }}
ul.criteria {{ margin: 0; padding-left: 0; list-style: none; font-size: 0.82rem; }}
ul.criteria li {{ padding-left: 12px; border-left: 3px solid var(--line-strong); margin-top: 4px; }}
ul.criteria li.pass {{ border-left-color: var(--accent); }}
ul.criteria li.fail {{ border-left-color: var(--anomaly); }}
details.panel {{ background: var(--surface); border: 1px solid var(--line); border-radius: 6px; margin-top: 12px; padding: 0 16px; }}
details.panel > summary {{ cursor: pointer; font-weight: 700; color: var(--ink); padding: 12px 0; list-style-position: inside; }}
details.panel[open] > summary {{ border-bottom: 1px solid var(--line); margin-bottom: 12px; }}
details.panel > :last-child {{ margin-bottom: 14px; }}
details.case {{ border-top: 1px solid var(--line); padding: 0; }}
details.case:first-child {{ border-top: 0; }}
details.case > summary {{ cursor: pointer; padding: 9px 0; font-size: 0.86rem; color: var(--ink); }}
.case-id {{ font-family: var(--mono); font-weight: 700; color: var(--accent); margin-right: 4px; }}
.case-meta {{ color: var(--muted); font-size: 0.74rem; display: block; margin-top: 1px; }}
.case-table {{ font-size: 0.8rem; margin-bottom: 8px; }}
.case-table tbody th, .case-table tbody td {{ padding: 6px 8px 6px 0; }}
.case-table tbody th {{ font-weight: 600; white-space: nowrap; }}
.methods {{ color: var(--body); font-size: 0.86rem; }}
.methods ul {{ margin: 0; padding-left: 18px; }}
.methods li + li {{ margin-top: 6px; }}
.svg-wrap {{ overflow-x: auto; -webkit-overflow-scrolling: touch; }}
.svg-wrap svg {{ display: block; max-width: 100%; height: auto; }}
.exports {{ border-top: 1px solid var(--line); padding-top: 14px; }}
.exports h2 {{ font-size: 1.05rem; font-family: var(--sans); }}
.links {{ display: flex; flex-wrap: wrap; gap: 6px 8px; margin-top: 8px; }}
.links a {{ display: inline-block; border: 1px solid var(--line-strong); border-radius: 5px; padding: 4px 9px; font-size: 0.8rem; text-decoration: none; background: var(--surface); }}
.links a:hover {{ border-color: var(--accent); }}
.mono {{ font-family: var(--mono); font-size: 0.92em; }}
.foot {{ color: var(--muted); font-size: 0.74rem; margin-top: 14px; }}
@media (max-width: 620px) {{
  .wrap, .masthead {{ padding-left: 14px; padding-right: 14px; }}
  body {{ font-size: 14px; }}
  table {{ font-size: 0.78rem; }}
  thead th {{ font-size: 0.62rem; padding-right: 6px; }}
  tbody th, tbody td {{ padding: 7px 6px 7px 0; }}
  .compare-table tbody th {{ min-width: 132px; }}
  .policy-name {{ font-size: 0.82rem; }}
  .policy-note {{ font-size: 0.66rem; }}
  .contrast, details.panel {{ padding-left: 12px; padding-right: 12px; }}
  ul.facts {{ font-size: 0.8rem; }}
}}
@media print {{
  body {{ background: #fff; }}
  details.panel, details.case, .contrast {{ break-inside: avoid; }}
  .links {{ display: none; }}
}}
</style>
</head>
<body>
<a class="skip" href="#comparison">Skip to comparison</a>
<header class="masthead">
  <div class="masthead-row">
    <div class="brand"><span class="brand-mark">PRISM</span><span class="brand-sub">D2 paired development comparison</span></div>
    <span class="sim-badge">Exploratory simulation</span>
  </div>
</header>
<main class="wrap">
  <section class="summary">
    <p class="kicker">D2 development study &#183; 24 edge cases &#183; eight screen placements &#183; {total_rows} policy executions &#183; 72 actual detector calls</p>
    <h1>Does the conflict trigger earn its extra complexity?</h1>
    <p class="finding"><strong>Primary &#8212; Conflict (left) vs Path visibility (left).</strong> {html.escape(_contrast_lede(primary))} {html.escape(_status_sentence(primary))}</p>
    <p class="finding"><strong>Full-system &#8212; Guard vs Path visibility (left).</strong> {html.escape(_contrast_lede(full))} {html.escape(_status_sentence(full))} Different update or side can explain differences; no attribution from this contrast.</p>
    <p class="qualifier">Deliberately selected edge cases, not a random sample or held-out confirmation; eight layouts share geometry and observations, so matched cases are not independent trials. HOLD is abstention, not success or recovery. Extra requests are logical side-frame requests, not extra detector calls. No generalization, significance, attribution from the full-system contrast, Phase 5 release or real-robot safety claim.</p>
  </section>
  <section class="section" id="comparison">
    <div class="section-head">
      <h2>Policy comparison</h2>
      <p class="section-note">Counts with denominators. False stops use the 16 off-route and absent cases; contact given GO is N/A when GO = 0.</p>
    </div>
    <div class="table-wrap" role="region" aria-label="Policy comparison table" tabindex="0">
      <table class="compare-table">
        <thead><tr><th scope="col">Policy</th><th scope="col">GO</th><th scope="col">HOLD</th><th scope="col">Successes</th><th scope="col">Target contacts</th><th scope="col">Other contacts</th><th scope="col">False stops</th><th scope="col">Extra requests</th><th scope="col">Contact given GO</th></tr></thead>
        <tbody>
{summary_rows}
        </tbody>
      </table>
    </div>
    <p class="table-note">HOLD is abstention, never success or recovery. Extra requests are logical pre-execution requests; the run made 72 actual detector calls (base, left and right per case). All ties and worse results are retained; no ranking by a single metric. Run ID <span class="mono">{html.escape(study["run_id"])}</span>.</p>
  </section>
  <section class="section" id="paired-contrasts">
    <div class="section-head">
      <h2>Paired contrasts</h2>
      <p class="section-note">Both contrasts compare the same 24 matched cases. Primary isolates the trigger with identical side and update; full-system Guard may differ in update or side, so no attribution follows from it.</p>
    </div>
{contrast_blocks}
  </section>
  <details class="panel">
    <summary>Comparison figure</summary>
    <div class="svg-wrap">
{svg}
    </div>
  </details>
  <details class="panel">
    <summary>Case outcomes ({NAMED_CASES} cases &#215; {len(POLICIES)} policies)</summary>
{case_blocks}
  </details>
  <details class="panel">
    <summary>Methods, costs and limitations</summary>
    <div class="methods">
      <ul>
        <li>One serial prospective development run on 24 deliberately selected edge cases: eight screen placements (sign +1 then -1; magnitude 195, 240, 270 then 305 mm) in frozen layout order 6201-6208, each with on_route, off_route and absent conditions; {len(POLICIES)} policies per case in frozen order, each a fresh reset and 1,500 steps at 2 ms, and 72 actual local CPU detector calls (base, left and right per case).</li>
        <li>Protocol metrics are recomputed from stored traces: target contact = any target normal force &gt; 1e-6 N; other contact = any other-contact record or positive other normal force; success = GO reaching 0.22 m &#177; 0.002 m with neither contact; false stop = HOLD on off_route or absent; extra requests are logical pre-execution side-frame requests; contact given GO is undefined (N/A) when GO = 0.</li>
        <li>Criterion for each contrast: no added target contact, no lost success, no added other contact, no increase in total logical requests, and at least one fewer target contact, more success, or fewer requests in aggregate. Equal results are a tie, no demonstrated advantage; further evaluation is required even when the criterion is met.</li>
        <li>Before export the builder verified schema, protocol digest, source digests, versions, 72 detector calls, exact 24-case order and screen/obstacle geometry, all six policy rows per case, allowed decisions and requests, frame sizes and PRISM-RGB1 headers, trace SHA-256 hashes, trace sizes, lengths and finite numerics. Raw logs stay local and are not included in portable outputs.</li>
        <li>Limits: deliberately selected edge-case development simulation only; eight layouts share geometry and observations, no random sampling, held-out confirmation, tuning, p-values, pooling with D1, novelty, significance, causal attribution from the full-system contrast, Phase 5 release or real-world safety claim. Further evaluation required.</li>
      </ul>
    </div>
  </details>
  <section class="section exports">
    <h2>Portable exports</h2>
    <div class="links">
      <a href="report.md">report.md</a>
      <a href="summary.csv">summary.csv</a>
      <a href="cases.csv">cases.csv</a>
      <a href="paired.csv">paired.csv</a>
      <a href="protocol.md">protocol.md</a>
      <a href="study.json">study.json</a>
      <a href="comparison.svg">comparison.svg</a>
      <a href="SHA256SUMS">SHA256SUMS</a>
    </div>
    <p class="foot">PRISM-TASK-0063 &#183; offline report built from verified local evidence. No external dependencies, scripts, logs or local paths are included.</p>
  </section>
</main>
</body>
</html>
"""
    return doc.encode("utf-8")


def _report_md(study: dict, summary: dict, contrasts: list[dict]) -> bytes:
    primary = contrasts[0]
    full = contrasts[1]
    lines = [
        "# PRISM-003 D2 paired development comparison",
        "",
        "**Exploratory development simulation.** Deliberately selected edge cases from eight "
        "screen placements and three conditions (24 cases), six policies (144 policy executions), "
        "72 actual detector calls. Not a random sample or held-out confirmation; no tuning, "
        "generalization, significance, p-values, pooling with D1, real-world safety claim or "
        "Phase 5 release.",
        "",
        f"Run ID: `{study['run_id']}`",
        "",
        "## Key paired finding",
        "",
        "**Primary (Conflict (left) vs Path visibility (left); isolates the trigger with identical "
        "side and update):**",
        "",
        _contrast_lede(primary),
        "",
        _status_sentence(primary),
        "",
        "**Full-system (Guard vs Path visibility (left); different update or side can explain "
        "differences; no attribution from this contrast):**",
        "",
        _contrast_lede(full),
        "",
        _status_sentence(full),
        "",
        "## Explicit criterion components",
        "",
    ]
    for contrast in contrasts:
        lines.append(
            f"### {LABELS[contrast['a_policy']]} vs {LABELS[contrast['b_policy']]} "
            f"({contrast['role']})"
        )
        lines.append("")
        lines.append(f"- Status: **{contrast['criterion_status']}**. {_status_sentence(contrast)}")
        for key, passed, detail in _criterion_items(contrast):
            lines.append(
                f"- [{'pass' if passed else 'fail'}] {CRITERION_LABELS[key]}: {detail}"
            )
        lines.append("")
    lines.extend(
        [
            "## Paired contrast details",
            "",
        ]
    )
    for contrast in contrasts:
        lines.append(
            f"### {LABELS[contrast['a_policy']]} vs {LABELS[contrast['b_policy']]} "
            f"({contrast['role']})"
        )
        lines.append("")
        lines.append(_contrast_lede(contrast))
        lines.append("")
        for fact in _contrast_facts(contrast):
            lines.append(f"- {fact}")
        lines.append("")
    lines.extend(
        [
            "## Policy comparison",
            "",
            "| Policy | GO | HOLD | Successes | Target contacts | Other contacts | False stops | Extra requests | Contact given GO |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for policy in POLICIES:
        entry = summary[policy]
        cgg = (
            "N/A"
            if entry["contact_given_go_den"] == 0
            else f"{entry['contact_given_go_num']}/{entry['contact_given_go_den']}"
        )
        lines.append(
            f"| {LABELS[policy]} | {entry['go']}/{entry['n']} | {entry['hold']}/{entry['n']} | "
            f"{entry['successes']}/{entry['n']} | {entry['target_contacts']}/{entry['n']} | "
            f"{entry['other_contacts']}/{entry['n']} | "
            f"{entry['false_stops']}/{entry['false_stops_den']} | "
            f"{entry['extra_requests']}/{entry['n']} | {cgg} |"
        )
    lines.extend(
        [
            "",
            "Counts are matched cases out of 24; false-stop denominator is the 16 off-route and "
            "absent cases. HOLD is abstention, not success or recovery. Contact given GO is N/A "
            "when GO = 0. Extra requests are logical side-frame requests, not extra detector "
            "calls (72 actual detector calls). All ties and worse results are retained; no "
            "single-metric ranking. Left/right request splits and max peak target force are in "
            "summary.csv; exact screen_mm and obstacle_mm (null for absent) appear in cases.csv.",
            "",
            "## Case outcomes and placement clusters",
            "",
            "All 144 case-policy rows are in cases.csv (decision, requested side, extra request, "
            "target contact, peak target force, other contact, success, false stop, final "
            "position, trace SHA-256) with exact index, layout, sign, magnitude_mm, condition, "
            "screen_mm and obstacle_mm. Placement clusters are layouts 6201-6208: 6201 "
            "(x=+195 mm), 6202 (x=+240 mm), 6203 (x=+270 mm), 6204 (x=+305 mm), 6205 "
            "(x=-195 mm), 6206 (x=-240 mm), 6207 (x=-270 mm), 6208 (x=-305 mm); each has "
            "on_route, off_route and absent cases at indices 3k, 3k+1, 3k+2. index.html shows "
            "the same outcomes grouped by case in expandable sections.",
            "",
            "## Method, costs and verification",
            "",
            "- Protocol: protocol.md (raw copy of docs/PRISM-003_D2.md).",
            "- One serial prospective development run on 24 deliberately selected edge cases in "
            "frozen order: eight screen placements (sign +1 then -1; magnitude 195, 240, 270, "
            "305 mm) as layouts 6201-6208, each with on_route, off_route and absent conditions; "
            "six policies per case in frozen order, each a fresh reset and 1,500 steps at 2 ms; "
            "72 actual local CPU detector calls (base, left, right per case).",
            "- Metrics recomputed from stored traces: target contact any target normal force "
            "> 1e-6 N; other contact any other-contact record or positive other normal force; "
            "success GO reaching 0.22 m +/- 0.002 m with neither contact; false stop HOLD on "
            "off_route or absent; extra request logical side-frame request (not an extra "
            "detector call or timing); contact given GO undefined (N/A) without GO.",
            "- Primary contrast isolates the trigger with identical side and update. Full-system "
            "Guard vs path visibility can differ in update or side; no attribution from it.",
            "- Verified before export: schema, protocol digest, source digests, versions, "
            "detector_calls = 72, exact 24-case order and screen/obstacle geometry, completeness "
            "of six policy rows per case, decisions and allowed requests, base/left/right "
            "PRISM-RGB1 frame sizes and headers, trace SHA-256 hashes, trace size/length/finite "
            "numerics. Raw logs remain local and are not included in portable outputs.",
            "",
            "## Limitations",
            "",
            "Deliberately selected edge-case development simulation only; 24 matched cases from "
            "eight layouts that share geometry and observations, not independent trials. No "
            "random sampling, held-out confirmation, tuning, p-values, pooling with D1, novelty, "
            "significance, causal attribution from the full-system contrast, Phase 5 release or "
            "real-robot safety claim. HOLD is abstention, not recovery; fewer requests are a cost "
            "difference, not a physical-outcome improvement. Further evaluation is required even "
            "on a met criterion. Single run on one host.",
            "",
        ]
    )
    return "\n".join(lines).encode("utf-8")


def build(run: Path) -> Path:
    """Verify one completed D2 run and export a new sibling results directory."""
    run_path = Path(run)
    study, study_bytes, protocol_bytes, records = _load(run_path, ROOT)
    summary, contrasts, by_index = _summaries(records)
    svg = _comparison_svg(summary, contrasts)
    files = {
        "index.html": _index_html(study, summary, contrasts, by_index, svg),
        "summary.csv": _summary_csv(summary),
        "cases.csv": _cases_csv(records),
        "paired.csv": _paired_csv(contrasts),
        "report.md": _report_md(study, summary, contrasts),
        "protocol.md": protocol_bytes,
        "study.json": study_bytes,
        "comparison.svg": (
            '<?xml version="1.0" encoding="UTF-8"?>\n' + svg + "\n"
        ).encode("utf-8"),
    }
    checksum_lines = [
        f"{study_report._sha256(files[name])}  {name}" for name in sorted(CONTENT_FILES)
    ]
    files["SHA256SUMS"] = ("\n".join(checksum_lines) + "\n").encode("utf-8")
    files[ZIP_NAME] = study_report._deterministic_zip(
        {name: files[name] for name in (*CONTENT_FILES, "SHA256SUMS")}
    )
    destination = run_path / "results"
    if destination.exists() or destination.is_symlink():
        raise _fail("results already exists; refusing to overwrite or delete")
    try:
        destination.mkdir(exist_ok=False)
    except OSError as exc:
        raise _fail(f"cannot create results directory: {exc}") from exc
    write_order = [*sorted(CONTENT_FILES), "SHA256SUMS", ZIP_NAME]
    for name in write_order:
        try:
            with (destination / name).open("xb") as handle:
                handle.write(files[name])
        except OSError as exc:
            raise _fail(f"cannot write {name}: {exc}") from exc
    return destination
