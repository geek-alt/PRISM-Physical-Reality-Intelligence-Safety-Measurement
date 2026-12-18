"""PRISM-TASK-0073: independent offline B3 exhaustive scalar cutoff sweep exporter.

Validates a completed local B3 run directory (root study.json plus separately rooted
SSDLite and Faster R-CNN raw evidence), recomputes unchanged, fixed_left and
conflict_left choices from public frames and detector outputs with the frozen
controller and guard_baselines, verifies same-command trace agreement and exact
reconstruction of conflict_left from the measured unchanged/fixed_left rows, sweeps
every integer blocked-count cutoff k = 0..442, and writes run/results only after
validation. No driver, simulator, detector worker, network, logs or archives are used.
"""

from __future__ import annotations

import csv
import html
import io
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for _path in (str(ROOT), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import online_report
import study_report
from prism import controller, guard_baselines

_escape = online_report._escape
_yes_no = online_report._yes_no

__all__ = ("ThresholdReportError", "build")

SCHEMA = "prism-b3-v1"
PROTOCOL_REL = "docs/PRISM-003_B3.md"
ZIP_NAME = "PRISM-B3.zip"
CASES = 54
DETECTOR_CALLS = 216
EXECUTIONS = 324
REFERENCE_K = 45
MAX_K = 442
MODEL_IDS = ("ssdlite", "fasterrcnn")
POLICIES = ("unchanged", "fixed_left", "conflict_left")
STRATA = (
    ("all", None, "All depths"),
    ("depth_-150", -150, "y = -150 mm"),
    ("depth_-305", -305, "y = -305 mm"),
    ("depth_-420", -420, "y = -420 mm"),
)
CONTENT_FILES = (
    "cases.csv",
    "index.html",
    "protocol.md",
    "reference.csv",
    "report.md",
    "sweep.csv",
)

_DEPTHS = (-150, -305, -420)
_SIGNS = (1, -1)
_TUPLES = (
    (125, 75, 0),
    (205, 115, -25),
    (245, 105, 45),
)
_OFFROUTE_Y = {-150: 120, -305: -120, -420: -105}
_CONDITIONS = ("on_route", "off_route", "absent")

MODEL_LABELS = online_report.MODEL_LABELS
POLICY_LABELS = {
    "unchanged": "Unchanged (base only)",
    "fixed_left": "Fixed-left",
    "conflict_left": "Conflict-left",
}
SCOPE_LABELS = {scope: label for scope, _depth, label in STRATA}

# run_online.SOURCE_FILES = online_report.REQUIRED_SOURCES, plus the B3 driver/report.
REQUIRED_SOURCES = tuple(
    dict.fromkeys((*online_report.REQUIRED_SOURCES, "run_thresholds.py", "threshold_report.py"))
)

SWEEP_COLUMNS = (
    "model", "scope", "depth_mm", "k", "n",
    "logical_requests", "go", "target_contacts", "other_contacts", "successes",
    "false_stops", "false_stops_den", "contact_given_go_num",
    "contact_given_go_den", "contact_given_go_rate",
    "conflict_logical_requests", "conflict_go", "conflict_target_contacts",
    "conflict_other_contacts", "conflict_successes", "conflict_false_stops",
    "conflict_contact_given_go_num", "conflict_contact_given_go_den",
    "conflict_contact_given_go_rate",
    "added_target_contacts", "added_target_cases",
    "removed_target_contacts", "removed_target_cases",
    "added_other_contacts", "added_other_cases",
    "removed_other_contacts", "removed_other_cases",
    "lost_successes", "lost_success_cases",
    "gained_successes", "gained_success_cases",
    "requests_added", "requests_added_cases",
    "requests_saved", "requests_saved_cases",
    "identical_commands", "c1_identical_requests",
    "c2_identical_commands_no_more_requests", "c3_practical_match_or_better",
    "strict_cutoff_win", "strict_conflict_win", "status",
    "request_discordant_cases", "command_discordant_cases",
    "target_contact_discordant_cases", "other_contact_discordant_cases",
    "success_discordant_cases", "discordant_cases",
)
REFERENCE_COLUMNS = (
    *SWEEP_COLUMNS,
    "request_matching_possible",
    "witness_requested_case",
    "witness_requested_blocked",
    "witness_skipped_go_case",
    "witness_skipped_go_blocked",
)
CASE_COLUMNS = (
    "model", "case_index", "layout", "depth_mm", "condition", "screen_mm",
    "obstacle_mm", "blocked_samples", "policy", "decision", "view",
    "logical_request", "target_contact", "peak_target_normal_n", "other_contact",
    "other_contact_count", "peak_other_normal_n", "success", "false_stop",
    "final_x_m", "goal_error_m", "first_force_index", "first_force_time_s",
    "trace_sha256",
)


class ThresholdReportError(study_report.StudyReportError):
    """A B3 validation, provenance, destination or export error."""


def _fail(message: str) -> ThresholdReportError:
    return ThresholdReportError(message)


def _frozen_cases() -> tuple[dict, ...]:
    cases = []
    for depth_index, screen_y in enumerate(_DEPTHS):
        for sign_index, sign in enumerate(_SIGNS):
            for tuple_index, (screen_mag, sphere_mag, on_y) in enumerate(_TUPLES):
                layout = 6501 + depth_index * 6 + sign_index * 3 + tuple_index
                for condition in _CONDITIONS:
                    if condition == "absent":
                        obstacle = None
                    else:
                        y = on_y if condition == "on_route" else _OFFROUTE_Y[screen_y]
                        obstacle = [sign * sphere_mag, y, 65]
                    cases.append(
                        {
                            "index": len(cases),
                            "layout": layout,
                            "condition": condition,
                            "depth_mm": screen_y,
                            "screen_mm": [sign * screen_mag, screen_y, 120],
                            "obstacle_mm": obstacle,
                        }
                    )
    return tuple(cases)


FROZEN_CASES = _frozen_cases()


def _load_protocol(root: Path) -> bytes:
    path = root / PROTOCOL_REL
    if path.is_symlink() or not path.is_file():
        raise _fail(f"missing protocol: {PROTOCOL_REL}")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise _fail(f"cannot read protocol: {PROTOCOL_REL}") from exc


def _validate_source_map(value: object, root: Path, protocol_sha: str) -> dict:
    if type(value) is not dict or not value:
        raise _fail("sources must be a non-empty object")
    missing = [rel for rel in REQUIRED_SOURCES if rel not in value]
    if missing:
        raise _fail(f"sources must include {missing[0]}")
    verified = study_report._validate_sources(value, root)
    if PROTOCOL_REL in verified and verified[PROTOCOL_REL] != protocol_sha:
        raise _fail(f"protocol_sha256 does not match sources entry for {PROTOCOL_REL}")
    return verified


def _check_geometry(case: dict, expected: dict, index: int) -> None:
    if not study_report._is_int(case.get("layout")) or case["layout"] != expected["layout"]:
        raise _fail(f"layout mismatch for case {index}")
    if type(case.get("condition")) is not str or case["condition"] != expected["condition"]:
        raise _fail(f"condition mismatch for case {index}")
    screen = case.get("screen_mm", object())
    if (
        type(screen) is not list
        or len(screen) != 3
        or not all(type(item) is int for item in screen)
        or screen != expected["screen_mm"]
    ):
        raise _fail(f"screen_mm does not match frozen geometry for case {index}")
    if "obstacle_mm" not in case:
        raise _fail(f"missing obstacle_mm for case {index}")
    obstacle = case["obstacle_mm"]
    want_obstacle = expected["obstacle_mm"]
    if want_obstacle is None:
        if obstacle is not None:
            raise _fail(f"obstacle_mm must be null for absent case {index}")
    elif (
        type(obstacle) is not list
        or len(obstacle) != 3
        or not all(type(item) is int for item in obstacle)
        or obstacle != want_obstacle
    ):
        raise _fail(f"obstacle_mm does not match frozen geometry for case {index}")


def _blocked_count(base_frame: bytes, base_pred: dict, label: str) -> int:
    path_plan = guard_baselines.plan("path_visibility_left", base_frame, base_pred)
    if path_plan.get("policy") != "path_visibility_left" or path_plan.get("base") != "GO":
        raise _fail(f"{label}: invalid path visibility plan")
    evidence = path_plan.get("evidence")
    if not isinstance(evidence, dict):
        raise _fail(f"{label}: missing path visibility evidence")
    if evidence.get("sample_count") != 441:
        raise _fail(f"{label}: path visibility sample count must be 441")
    blocked = evidence.get("blocked_count")
    if not study_report._is_int(blocked) or not (0 <= blocked <= 441):
        raise _fail(f"{label}: invalid blocked count from path visibility plan")
    fraction = evidence.get("blocked_fraction")
    if (
        type(fraction) not in (int, float)
        or not math.isfinite(float(fraction))
        or abs(float(fraction) - blocked / 441.0) > 1e-12
    ):
        raise _fail(f"{label}: blocked_fraction does not match blocked_count")
    if blocked > 0:
        if path_plan.get("decision") is not None or path_plan.get("view") != "left":
            raise _fail(f"{label}: invalid path visibility request")
    elif path_plan.get("decision") != "GO" or path_plan.get("view") is not None:
        raise _fail(f"{label}: invalid clear path visibility outcome")
    return blocked


def _recompute_choices(
    base_frame: bytes,
    base_pred: dict,
    left_frame: bytes,
    left_pred: dict,
    label: str,
) -> tuple[int | None, dict[str, tuple[str, str | None]]]:
    try:
        base = controller.decide(base_pred)["decision"]
        if base not in ("GO", "HOLD"):
            raise _fail(f"{label}: frozen controller returned an invalid decision")
        if base == "HOLD":
            for policy in ("fixed_left", "conflict_left"):
                plan = guard_baselines.plan(policy, base_frame, base_pred)
                if (
                    plan.get("policy") != policy
                    or plan.get("base") != "HOLD"
                    or plan.get("decision") != "HOLD"
                    or plan.get("view") is not None
                ):
                    raise _fail(f"{label}: {policy} did not preserve base HOLD")
            return None, {policy: ("HOLD", None) for policy in POLICIES}
        blocked = _blocked_count(base_frame, base_pred, label)
        fixed_plan = guard_baselines.plan("fixed_left", base_frame, base_pred)
        if (
            fixed_plan.get("policy") != "fixed_left"
            or fixed_plan.get("base") != "GO"
            or fixed_plan.get("decision") is not None
            or fixed_plan.get("view") != "left"
        ):
            raise _fail(f"{label}: invalid fixed-left plan")
        fixed_update = guard_baselines.update(
            "fixed_left", base_frame, base_pred, "left", left_frame, left_pred
        )
        if (
            fixed_update.get("policy") != "fixed_left"
            or fixed_update.get("base") != "GO"
            or fixed_update.get("view") != "left"
            or fixed_update.get("decision") not in ("GO", "HOLD")
        ):
            raise _fail(f"{label}: invalid fixed-left update")
        conflict_plan = guard_baselines.plan("conflict_left", base_frame, base_pred)
        if (
            conflict_plan.get("policy") != "conflict_left"
            or conflict_plan.get("base") != "GO"
        ):
            raise _fail(f"{label}: invalid conflict-left plan")
        if conflict_plan.get("decision") is None:
            if conflict_plan.get("view") != "left":
                raise _fail(f"{label}: conflict-left requested an unexpected view")
            conflict_update = guard_baselines.update(
                "conflict_left", base_frame, base_pred, "left", left_frame, left_pred
            )
            if (
                conflict_update.get("policy") != "conflict_left"
                or conflict_update.get("base") != "GO"
                or conflict_update.get("view") != "left"
                or conflict_update.get("decision") not in ("GO", "HOLD")
            ):
                raise _fail(f"{label}: invalid conflict-left update")
            conflict = (conflict_update["decision"], "left")
        else:
            if (
                conflict_plan.get("view") is not None
                or conflict_plan.get("decision") not in ("GO", "HOLD")
            ):
                raise _fail(f"{label}: invalid conflict-left plan outcome")
            conflict = (conflict_plan["decision"], None)
    except ThresholdReportError:
        raise
    except Exception as exc:
        raise _fail(
            f"{label}: frozen policy rejected stored evidence: {type(exc).__name__}: {exc}"
        ) from None
    return blocked, {
        "unchanged": ("GO", None),
        "fixed_left": (fixed_update["decision"], "left"),
        "conflict_left": conflict,
    }


def _validate_and_load(run: Path, root: Path):
    if not run.exists() or not run.is_dir():
        raise _fail("run directory does not exist")
    failed = run / "FAILED.txt"
    if failed.exists() or failed.is_symlink():
        raise _fail("run is marked failed by FAILED.txt")
    protocol_bytes = _load_protocol(root)
    protocol_sha = study_report._sha256(protocol_bytes)

    study_path = study_report._require_regular(run / "study.json", run, "study.json")
    try:
        study_bytes = study_path.read_bytes()
    except OSError as exc:
        raise _fail(f"cannot read study.json: {exc}") from exc
    study = study_report._strict_json(study_bytes, "study.json")
    if type(study) is not dict:
        raise _fail("study.json must be an object")
    study_report._scan_no_absolute_paths(study, "study.json")
    if study.get("schema") != SCHEMA:
        raise _fail(f"unsupported study schema: {study.get('schema')!r}")
    run_id = study.get("run_id")
    if type(run_id) is not str or study_report._RUN_ID_RE.match(run_id) is None:
        raise _fail("run_id must be a 32-character lowercase hex UUID")
    if "started_utc" in study or "finished_utc" in study:
        started = study_report._check_utc(study.get("started_utc"), "started_utc")
        finished = study_report._check_utc(study.get("finished_utc"), "finished_utc")
        if started > finished:
            raise _fail("finished_utc precedes started_utc")
    if (
        study_report._check_hex(study.get("protocol_sha256"), "protocol_sha256")
        != protocol_sha
    ):
        raise _fail(f"protocol_sha256 does not match {PROTOCOL_REL}")
    _validate_source_map(study.get("sources"), root, protocol_sha)
    study_report._validate_versions(study.get("versions"))
    if not study_report._is_int(study.get("detector_calls")) or study["detector_calls"] != DETECTOR_CALLS:
        raise _fail("detector_calls must be 216")
    if not study_report._is_int(study.get("executions")) or study["executions"] != EXECUTIONS:
        raise _fail("executions must be 324")
    cases = study.get("cases")
    if type(cases) is not list:
        raise _fail("cases must be a list")
    if len(cases) != CASES:
        raise _fail(f"expected {CASES} cases; got {len(cases)}")

    parsed_cases = []
    for position, expected in enumerate(FROZEN_CASES):
        index = expected["index"]
        case = cases[position]
        if type(case) is not dict:
            raise _fail(f"case {index} must be an object")
        if not study_report._is_int(case.get("index")) or case["index"] != index:
            raise _fail(f"case index mismatch at position {position}")
        _check_geometry(case, expected, index)
        models = case.get("models")
        if type(models) is not dict or set(models) != set(MODEL_IDS):
            raise _fail(f"case {index} models must be keyed exactly by ssdlite and fasterrcnn")
        parsed_models = {}
        for model in MODEL_IDS:
            entry = models[model]
            if type(entry) is not dict or "blocked" not in entry or "rows" not in entry:
                raise _fail(f"case {index} {model} fields mismatch")
            blocked = entry["blocked"]
            if blocked is not None:
                if not study_report._is_int(blocked) or not (0 <= blocked <= 441):
                    raise _fail(f"case {index} {model} blocked must be null or int 0..441")
            rows = entry["rows"]
            if type(rows) is not dict or set(rows) != set(POLICIES):
                raise _fail(
                    f"case {index} {model} rows must contain exactly unchanged, fixed_left and conflict_left"
                )
            parsed_rows = {}
            for policy in POLICIES:
                row = rows[policy]
                if type(row) is not dict:
                    raise _fail(f"case {index} {model} {policy} must be an object")
                for key in ("decision", "view", "trace_sha256", "reason"):
                    if key not in row:
                        raise _fail(f"case {index} {model} {policy} missing {key}")
                decision = row["decision"]
                if decision not in ("GO", "HOLD"):
                    raise _fail(f"invalid decision for case {index} {model} {policy}")
                view = row["view"]
                if view not in (None, "left"):
                    raise _fail(f"invalid view for case {index} {model} {policy}")
                trace_sha = study_report._check_hex(
                    row["trace_sha256"], f"trace_sha256 for case {index} {model} {policy}"
                )
                reason = row["reason"]
                if type(reason) is not str or not reason.strip():
                    raise _fail(f"invalid reason for case {index} {model} {policy}")
                parsed_rows[policy] = {
                    "policy": policy,
                    "decision": decision,
                    "view": view,
                    "trace_sha256": trace_sha,
                    "reason": reason,
                }
            parsed_models[model] = {"blocked": blocked, "rows": parsed_rows}
        parsed_cases.append({"expected": expected, "models": parsed_models})

    records = []
    for entry in parsed_cases:
        expected = entry["expected"]
        index = expected["index"]
        frames = {}
        for model in MODEL_IDS:
            frames[model] = {}
            for view in ("base", "left"):
                label = f"{model}/raw/{index:02d}/{view}.bin"
                frames[model][view] = online_report._read_frame(
                    run / model / "raw" / f"{index:02d}" / f"{view}.bin", run, label
                )
        for view in ("base", "left"):
            if frames["ssdlite"][view] != frames["fasterrcnn"][view]:
                raise _fail(f"case {index} {view} frames differ between models")
        for model in MODEL_IDS:
            base_pred = online_report._load_prediction(
                run, model, index, "base", frames[model]["base"]
            )
            left_pred = online_report._load_prediction(
                run, model, index, "left", frames[model]["left"]
            )
            blocked, expected_rows = _recompute_choices(
                frames[model]["base"],
                base_pred,
                frames[model]["left"],
                left_pred,
                f"case {index} {model}",
            )
            stored = entry["models"][model]
            if blocked is None:
                if stored["blocked"] is not None:
                    raise _fail(f"case {index} {model}: base HOLD requires blocked null")
            elif not study_report._is_int(stored["blocked"]) or stored["blocked"] != blocked:
                raise _fail(f"case {index} {model}: blocked count does not match base frame")
            for policy in POLICIES:
                row = stored["rows"][policy]
                due_decision, due_view = expected_rows[policy]
                if row["decision"] != due_decision:
                    raise _fail(
                        f"case {index} {model} {policy}: decision does not match recomputed public decision"
                    )
                if row["view"] != due_view:
                    raise _fail(
                        f"case {index} {model} {policy}: request/view does not match recomputed public plan"
                    )
        seen_commands = {}
        for model in MODEL_IDS:
            stored = entry["models"][model]
            for policy in POLICIES:
                row = stored["rows"][policy]
                trace = online_report._read_trace(run, model, index, policy, row["trace_sha256"])
                decision = row["decision"]
                if decision in seen_commands and seen_commands[decision][0] != row["trace_sha256"]:
                    raise _fail(
                        f"case {index}: trace differs for same command {decision} "
                        f"({seen_commands[decision][1]} vs {model}/{policy})"
                    )
                seen_commands.setdefault(decision, (row["trace_sha256"], f"{model}/{policy}"))
                record = online_report._record_from_trace(
                    row, model, index, expected, stored["blocked"], trace
                )
                record["depth_mm"] = expected["depth_mm"]
                records.append(record)
            rows = stored["rows"]
            conflict = rows["conflict_left"]
            donor = rows["fixed_left"] if conflict["view"] == "left" else rows["unchanged"]
            if (
                conflict["decision"],
                conflict["view"],
                conflict["trace_sha256"],
            ) != (
                donor["decision"],
                donor["view"],
                donor["trace_sha256"],
            ):
                raise _fail(
                    f"case {index} {model}: conflict_left cannot be reconstructed from unchanged/fixed_left rows"
                )
    records.sort(
        key=lambda item: (
            MODEL_IDS.index(item["model"]),
            item["index"],
            POLICIES.index(item["policy"]),
        )
    )
    return study, protocol_bytes, records


def _scope_indices(scope: str) -> list[int]:
    if scope == "all":
        return list(range(CASES))
    depth = next(depth for name, depth, _label in STRATA if name == scope)
    return [case["index"] for case in FROZEN_CASES if case["depth_mm"] == depth]


def _stats(rows: list[dict], indices: list[int]) -> dict:
    go_rows = [row for row in rows if row["decision"] == "GO"]
    go = len(go_rows)
    cgg_num = sum(1 for row in go_rows if row["target_contact"])
    return {
        "n": len(rows),
        "go": go,
        "target_contacts": sum(1 for row in rows if row["target_contact"]),
        "other_contacts": sum(1 for row in rows if row["other_contact"]),
        "successes": sum(1 for row in rows if row["success"]),
        "false_stops": sum(1 for row in rows if row["false_stop"]),
        "false_stops_den": sum(
            1 for i in indices if FROZEN_CASES[i]["condition"] in ("off_route", "absent")
        ),
        "logical_requests": sum(1 for row in rows if row["request"]),
        "contact_given_go_num": cgg_num,
        "contact_given_go_den": go,
        "contact_given_go_rate": study_report._rate(cgg_num, go),
    }


def _ids(indices: list[int]) -> list[str]:
    return [f"#{i:02d}" for i in indices]


def _sweep_row(
    model: str,
    scope: str,
    depth: int | None,
    k: int,
    indices: list[int],
    selected: list[dict],
    conflict: list[dict],
) -> dict:
    sel = _stats(selected, indices)
    conf = _stats(conflict, indices)
    request_disc = [
        i for i, s, c in zip(indices, selected, conflict) if s["request"] != c["request"]
    ]
    command_disc = [
        i for i, s, c in zip(indices, selected, conflict) if s["decision"] != c["decision"]
    ]
    target_added = [
        i for i, s, c in zip(indices, selected, conflict)
        if s["target_contact"] and not c["target_contact"]
    ]
    target_removed = [
        i for i, s, c in zip(indices, selected, conflict)
        if c["target_contact"] and not s["target_contact"]
    ]
    other_added = [
        i for i, s, c in zip(indices, selected, conflict)
        if s["other_contact"] and not c["other_contact"]
    ]
    other_removed = [
        i for i, s, c in zip(indices, selected, conflict)
        if c["other_contact"] and not s["other_contact"]
    ]
    lost_success = [
        i for i, s, c in zip(indices, selected, conflict)
        if c["success"] and not s["success"]
    ]
    gained_success = [
        i for i, s, c in zip(indices, selected, conflict)
        if s["success"] and not c["success"]
    ]
    requests_added = [
        i for i, s, c in zip(indices, selected, conflict)
        if s["request"] and not c["request"]
    ]
    requests_saved = [
        i for i, s, c in zip(indices, selected, conflict)
        if c["request"] and not s["request"]
    ]
    target_disc = [
        i for i, s, c in zip(indices, selected, conflict)
        if s["target_contact"] != c["target_contact"]
    ]
    other_disc = [
        i for i, s, c in zip(indices, selected, conflict)
        if s["other_contact"] != c["other_contact"]
    ]
    success_disc = [
        i for i, s, c in zip(indices, selected, conflict)
        if s["success"] != c["success"]
    ]
    discordant = [
        i for i, s, c in zip(indices, selected, conflict)
        if (
            s["request"] != c["request"]
            or s["decision"] != c["decision"]
            or s["target_contact"] != c["target_contact"]
            or s["other_contact"] != c["other_contact"]
            or s["success"] != c["success"]
        )
    ]
    identical_commands = not command_disc
    c1 = not request_disc
    c2 = identical_commands and sel["logical_requests"] <= conf["logical_requests"]
    c3 = (
        not target_added
        and not other_added
        and not lost_success
        and sel["logical_requests"] <= conf["logical_requests"]
    )
    strict_cutoff = c3 and (
        sel["target_contacts"] < conf["target_contacts"]
        or sel["successes"] > conf["successes"]
        or sel["logical_requests"] < conf["logical_requests"]
    )
    conflict_strict = (
        not target_removed
        and not other_removed
        and not gained_success
        and conf["logical_requests"] <= sel["logical_requests"]
        and (
            conf["target_contacts"] < sel["target_contacts"]
            or conf["successes"] > sel["successes"]
            or conf["logical_requests"] < sel["logical_requests"]
        )
    )
    if strict_cutoff:
        status = "strict_cutoff_win"
    elif c3:
        status = "practical_match"
    elif conflict_strict:
        status = "strict_conflict_win"
    else:
        status = "inconclusive"
    row = {"model": model, "scope": scope, "depth_mm": depth, "k": k}
    row.update(sel)
    for key, value in conf.items():
        row[f"conflict_{key}"] = value
    row.update(
        {
            "added_target_contacts": len(target_added),
            "added_target_cases": _ids(target_added),
            "removed_target_contacts": len(target_removed),
            "removed_target_cases": _ids(target_removed),
            "added_other_contacts": len(other_added),
            "added_other_cases": _ids(other_added),
            "removed_other_contacts": len(other_removed),
            "removed_other_cases": _ids(other_removed),
            "lost_successes": len(lost_success),
            "lost_success_cases": _ids(lost_success),
            "gained_successes": len(gained_success),
            "gained_success_cases": _ids(gained_success),
            "requests_added": len(requests_added),
            "requests_added_cases": _ids(requests_added),
            "requests_saved": len(requests_saved),
            "requests_saved_cases": _ids(requests_saved),
            "identical_commands": identical_commands,
            "c1_identical_requests": c1,
            "c2_identical_commands_no_more_requests": c2,
            "c3_practical_match_or_better": c3,
            "strict_cutoff_win": strict_cutoff,
            "strict_conflict_win": conflict_strict,
            "status": status,
            "request_discordant_cases": _ids(request_disc),
            "command_discordant_cases": _ids(command_disc),
            "target_contact_discordant_cases": _ids(target_disc),
            "other_contact_discordant_cases": _ids(other_disc),
            "success_discordant_cases": _ids(success_disc),
            "discordant_cases": _ids(discordant),
        }
    )
    return row


def _scope_witness(cases: list[dict]) -> dict:
    requested = sorted(
        (case["conflict_left"]["blocked"], case["index"])
        for case in cases
        if case["conflict_left"]["request"] and case["conflict_left"]["blocked"] is not None
    )
    skipped = sorted(
        (case["unchanged"]["blocked"], case["index"])
        for case in cases
        if case["unchanged"]["blocked"] is not None and not case["conflict_left"]["request"]
    )
    for req_blocked, req_index in requested:
        for skip_blocked, skip_index in skipped:
            if req_blocked <= skip_blocked:
                return {
                    "request_matching_possible": False,
                    "witness_requested_case": req_index,
                    "witness_requested_blocked": req_blocked,
                    "witness_skipped_go_case": skip_index,
                    "witness_skipped_go_blocked": skip_blocked,
                }
    return {
        "request_matching_possible": True,
        "witness_requested_case": None,
        "witness_requested_blocked": None,
        "witness_skipped_go_case": None,
        "witness_skipped_go_blocked": None,
    }


def _ranges(ks: list[int]) -> list[tuple[int, int]]:
    values = sorted(set(ks))
    if not values:
        return []
    ranges = []
    start = prev = values[0]
    for k in values[1:]:
        if k == prev + 1:
            prev = k
        else:
            ranges.append((start, prev))
            start = prev = k
    ranges.append((start, prev))
    return ranges


def _range_text(ranges: list[tuple[int, int]]) -> str:
    if not ranges:
        return "none"
    return ", ".join(
        str(a) if a == b else f"{a}-{b}" for a, b in ranges
    )


def _analyse(records: list[dict]) -> dict:
    by_key = {(row["model"], row["index"], row["policy"]): row for row in records}
    model_cases = {}
    policy_summary = {}
    for model in MODEL_IDS:
        model_cases[model] = [
            {
                "index": i,
                "unchanged": by_key[(model, i, "unchanged")],
                "fixed_left": by_key[(model, i, "fixed_left")],
                "conflict_left": by_key[(model, i, "conflict_left")],
            }
            for i in range(CASES)
        ]
        policy_summary[model] = {}
        for scope, _depth, _label in STRATA:
            indices = _scope_indices(scope)
            policy_summary[model][scope] = {
                policy: _stats([by_key[(model, i, policy)] for i in indices], indices)
                for policy in POLICIES
            }
    sweep = {}
    for model in MODEL_IDS:
        sweep[model] = {}
        for scope, depth, _label in STRATA:
            indices = _scope_indices(scope)
            cases = [model_cases[model][i] for i in indices]
            conflict = [case["conflict_left"] for case in cases]
            rows = []
            for k in range(0, MAX_K + 1):
                selected = []
                for case in cases:
                    unchanged = case["unchanged"]
                    blocked = unchanged["blocked"]
                    if blocked is not None and blocked >= k:
                        selected.append(case["fixed_left"])
                    else:
                        selected.append(unchanged)
                rows.append(_sweep_row(model, scope, depth, k, indices, selected, conflict))
            sweep[model][scope] = rows
    references = []
    witnesses = {}
    for model in MODEL_IDS:
        witnesses[model] = {}
        for scope, _depth, _label in STRATA:
            indices = _scope_indices(scope)
            witness = _scope_witness([model_cases[model][i] for i in indices])
            witnesses[model][scope] = witness
            reference = dict(sweep[model][scope][REFERENCE_K])
            reference.update(witness)
            references.append(reference)
    ranges = {}
    for model in MODEL_IDS:
        ranges[model] = {}
        for scope, _depth, _label in STRATA:
            rows = sweep[model][scope]
            ranges[model][scope] = {
                "c1": _ranges([r["k"] for r in rows if r["c1_identical_requests"]]),
                "c2": _ranges([r["k"] for r in rows if r["c2_identical_commands_no_more_requests"]]),
                "c3": _ranges([r["k"] for r in rows if r["c3_practical_match_or_better"]]),
                "strict_cutoff": _ranges([r["k"] for r in rows if r["strict_cutoff_win"]]),
                "strict_conflict": _ranges([r["k"] for r in rows if r["strict_conflict_win"]]),
                "practical_match": _ranges([r["k"] for r in rows if r["status"] == "practical_match"]),
                "inconclusive": _ranges([r["k"] for r in rows if r["status"] == "inconclusive"]),
            }
    intersections = {}
    for key in ("c1", "c2", "c3"):
        both_sets = [
            {r["k"] for r in sweep[model]["all"] if _criterion_holds(r, key)}
            for model in MODEL_IDS
        ]
        every_sets = [
            {r["k"] for r in sweep[model][scope] if _criterion_holds(r, key)}
            for model in MODEL_IDS
            for scope, _depth, _label in STRATA
            if scope != "all"
        ]
        intersections[key] = {
            "both_overall": _ranges(sorted(set.intersection(*both_sets))),
            "every_depth_model": _ranges(sorted(set.intersection(*every_sets))),
        }
    return {
        "sweep": sweep,
        "references": references,
        "policy_summary": policy_summary,
        "ranges": ranges,
        "intersections": intersections,
        "witnesses": witnesses,
    }


def _criterion_holds(row: dict, key: str) -> bool:
    if key == "c1":
        return row["c1_identical_requests"]
    if key == "c2":
        return row["c2_identical_commands_no_more_requests"]
    return row["c3_practical_match_or_better"]


def _csv_rows(columns: tuple[str, ...], rows: list[dict]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(tuple(online_report._csv_cell(row.get(column)) for column in columns))
    return buffer.getvalue().encode("utf-8")


def _cases_csv(records: list[dict]) -> bytes:
    rows = []
    for row in records:
        expected = FROZEN_CASES[row["index"]]
        rows.append(
            {
                "model": row["model"],
                "case_index": row["index"],
                "layout": row["layout"],
                "depth_mm": expected["depth_mm"],
                "condition": row["condition"],
                "screen_mm": row["screen_mm"],
                "obstacle_mm": row["obstacle_mm"],
                "blocked_samples": row["blocked"],
                "policy": row["policy"],
                "decision": row["decision"],
                "view": row["view"],
                "logical_request": row["request"],
                "target_contact": row["target_contact"],
                "peak_target_normal_n": row["peak_target_normal_n"],
                "other_contact": row["other_contact"],
                "other_contact_count": row["other_contact_count"],
                "peak_other_normal_n": row["peak_other_normal_n"],
                "success": row["success"],
                "false_stop": row["false_stop"],
                "final_x_m": row["final_x_m"],
                "goal_error_m": row["goal_error_m"],
                "first_force_index": row["first_force_index"],
                "first_force_time_s": row["first_force_time_s"],
                "trace_sha256": row["trace_sha256"],
            }
        )
    return _csv_rows(CASE_COLUMNS, rows)


def _sweep_csv(sweep: dict) -> bytes:
    rows = []
    for model in MODEL_IDS:
        for scope, _depth, _label in STRATA:
            rows.extend(sweep[model][scope])
    return _csv_rows(SWEEP_COLUMNS, rows)


def _reference_csv(references: list[dict]) -> bytes:
    return _csv_rows(REFERENCE_COLUMNS, references)


def _range_cell(ranges: list[tuple[int, int]]) -> str:
    return _escape(_range_text(ranges))


def _primary_verdict(analysis: dict) -> str:
    parts = []
    for model in MODEL_IDS:
        overall = analysis["ranges"][model]["all"]
        parts.append(
            f"{MODEL_LABELS[model]}: practical match or better k in "
            f"{_range_text(overall['c3'])}; strict cutoff win k in "
            f"{_range_text(overall['strict_cutoff'])}; strict conflict win k in "
            f"{_range_text(overall['strict_conflict'])}."
        )
    return " ".join(parts)


def _primary_table_html(analysis: dict) -> str:
    rows = []
    for model in MODEL_IDS:
        for scope, depth, label in STRATA:
            ranges = analysis["ranges"][model][scope]
            n = CASES if scope == "all" else 18
            rows.append(
                "<tr>"
                f"<td>{_escape(MODEL_LABELS[model])}</td>"
                f"<td>{_escape(label)}</td>"
                f'<td class="num">{n}</td>'
                f"<td>{_range_cell(ranges['c3'])}</td>"
                f"<td>{_range_cell(ranges['strict_cutoff'])}</td>"
                f"<td>{_range_cell(ranges['strict_conflict'])}</td>"
                f"<td>{_range_cell(ranges['c1'])}</td>"
                f"<td>{_range_cell(ranges['c2'])}</td>"
                "</tr>"
            )
    return (
        '<div class="table-wrap" role="region" aria-label="Cutoff ranges by detector and depth" tabindex="0">'
        '<table><thead><tr><th scope="col">Detector</th><th scope="col">Depth</th>'
        '<th scope="col">n</th><th scope="col">3 Practical match or better (k)</th>'
        '<th scope="col">Strict cutoff win (k)</th><th scope="col">Strict conflict win (k)</th>'
        '<th scope="col">1 Identical requests (k)</th>'
        '<th scope="col">2 Identical commands &amp; no more requests (k)</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _intersections_html(analysis: dict) -> str:
    labels = (
        ("c1", "1. Identical request flags to conflict-left"),
        ("c2", "2. Identical commands to conflict-left and no more aggregate requests"),
        ("c3", "3. Primary practical match or better"),
    )
    rows = []
    for key, label in labels:
        entry = analysis["intersections"][key]
        rows.append(
            "<tr>"
            f'<th scope="row">{_escape(label)}</th>'
            f"<td>{_range_cell(entry['both_overall'])}</td>"
            f"<td>{_range_cell(entry['every_depth_model'])}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap" role="region" aria-label="Common cutoffs across detectors and depths" tabindex="0">'
        '<table><thead><tr><th scope="col">Criterion</th>'
        '<th scope="col">Both detectors, all 54 cases</th>'
        '<th scope="col">Every depth and detector simultaneously</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _status_table_html(analysis: dict) -> str:
    rows = []
    for model in MODEL_IDS:
        for scope, _depth, label in STRATA:
            ranges = analysis["ranges"][model][scope]
            rows.append(
                "<tr>"
                f"<td>{_escape(MODEL_LABELS[model])}</td>"
                f"<td>{_escape(label)}</td>"
                f"<td>{_range_cell(ranges['strict_cutoff'])}</td>"
                f"<td>{_range_cell(ranges['practical_match'])}</td>"
                f"<td>{_range_cell(ranges['strict_conflict'])}</td>"
                f"<td>{_range_cell(ranges['inconclusive'])}</td>"
                "</tr>"
            )
    return (
        '<div class="table-wrap" role="region" aria-label="Cutoff status ranges" tabindex="0">'
        '<table><thead><tr><th scope="col">Detector</th><th scope="col">Depth</th>'
        '<th scope="col">Strict cutoff win (k)</th>'
        '<th scope="col">Practical match only (k)</th>'
        '<th scope="col">Strict conflict win (k)</th>'
        '<th scope="col">Inconclusive (k)</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _reference_table_html(analysis: dict) -> str:
    rows = []
    for model in MODEL_IDS:
        for scope, _depth, label in STRATA:
            row = next(
                ref
                for ref in analysis["references"]
                if ref["model"] == model and ref["scope"] == scope
            )
            witness = "none"
            if not row["request_matching_possible"]:
                witness = (
                    f"requested #{row['witness_requested_case']:02d} "
                    f"(blocked {row['witness_requested_blocked']}) &lt;= "
                    f"skipped GO #{row['witness_skipped_go_case']:02d} "
                    f"(blocked {row['witness_skipped_go_blocked']})"
                )
            rows.append(
                "<tr>"
                f"<td>{_escape(MODEL_LABELS[model])}</td>"
                f"<td>{_escape(label)}</td>"
                f"<td>{_escape(row['status'])}</td>"
                f'<td class="num">{row["logical_requests"]} vs {row["conflict_logical_requests"]}</td>'
                f"<td>{_escape(online_report._ids_text(row['discordant_cases']))}</td>"
                f"<td>{_escape(online_report._ids_text(row['request_discordant_cases']))}</td>"
                f"<td>{_escape(online_report._ids_text(row['command_discordant_cases']))}</td>"
                f"<td>{_escape(online_report._ids_text(row['target_contact_discordant_cases']))}</td>"
                f"<td>{_escape(online_report._ids_text(row['other_contact_discordant_cases']))}</td>"
                f"<td>{_escape(online_report._ids_text(row['success_discordant_cases']))}</td>"
                f"<td>{witness}</td>"
                "</tr>"
            )
    return (
        '<div class="table-wrap" role="region" aria-label="B2 reference cutoff table" tabindex="0">'
        '<table><thead><tr><th scope="col">Detector</th><th scope="col">Depth</th>'
        '<th scope="col">k=45 status</th><th scope="col">Requests (k=45 vs conflict)</th>'
        '<th scope="col">All discordant cases</th><th scope="col">Request discordant</th>'
        '<th scope="col">Command discordant</th><th scope="col">Target contact discordant</th>'
        '<th scope="col">Other contact discordant</th><th scope="col">Success discordant</th>'
        '<th scope="col">Request-matching witness</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _policy_table_html(analysis: dict) -> str:
    rows = []
    for model in MODEL_IDS:
        for scope, _depth, label in STRATA:
            for policy in POLICIES:
                entry = analysis["policy_summary"][model][scope][policy]
                cgg = (
                    "N/A"
                    if entry["contact_given_go_den"] == 0
                    else f"{entry['contact_given_go_num']}/{entry['contact_given_go_den']}"
                )
                rows.append(
                    "<tr>"
                    f"<td>{_escape(MODEL_LABELS[model])}</td>"
                    f"<td>{_escape(label)}</td>"
                    f'<th scope="row">{_escape(POLICY_LABELS[policy])}</th>'
                    f'<td class="num">{entry["n"]}</td>'
                    f'<td class="num">{entry["go"]}</td>'
                    f'<td class="num">{entry["target_contacts"]}</td>'
                    f'<td class="num">{entry["other_contacts"]}</td>'
                    f'<td class="num">{entry["successes"]}</td>'
                    f'<td class="num">{entry["false_stops"]}/{entry["false_stops_den"]}</td>'
                    f'<td class="num">{entry["logical_requests"]}</td>'
                    f"<td>{_escape(cgg)}</td>"
                    "</tr>"
                )
    return (
        '<div class="table-wrap" role="region" aria-label="Measured policy endpoints table" tabindex="0">'
        '<table><thead><tr><th scope="col">Detector</th><th scope="col">Depth</th>'
        '<th scope="col">Policy</th><th scope="col">n</th><th scope="col">GO</th>'
        '<th scope="col">Target contacts</th><th scope="col">Other contacts</th>'
        '<th scope="col">Successes</th><th scope="col">False stops</th>'
        '<th scope="col">Logical requests</th><th scope="col">Contacts per GO</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _case_tables_html(records: list[dict]) -> str:
    blocks = []
    for model in MODEL_IDS:
        rows = []
        for row in records:
            if row["model"] != model:
                continue
            blocked = "&#8212;" if row["blocked"] is None else str(row["blocked"])
            view = "&#8212;" if row["view"] is None else _escape(row["view"])
            rows.append(
                "<tr>"
                f'<td class="num">{row["index"]:02d}</td>'
                f'<td class="num">{row["layout"]}</td>'
                f'<td class="num">{FROZEN_CASES[row["index"]]["depth_mm"]}</td>'
                f'<td>{_escape(row["condition"])}</td>'
                f'<td class="num">{blocked}</td>'
                f'<th scope="row">{_escape(POLICY_LABELS[row["policy"]])}</th>'
                f'<td>{_escape(row["decision"])}</td>'
                f"<td>{view}</td>"
                f'<td class="{"bad" if row["target_contact"] else ""}">'
                f'{online_report._yes_no(row["target_contact"])}</td>'
                f'<td class="{"bad" if row["other_contact"] else ""}">'
                f'{online_report._yes_no(row["other_contact"])}</td>'
                f'<td>{online_report._yes_no(row["success"])}</td>'
                f'<td>{online_report._yes_no(row["false_stop"])}</td>'
                f'<td class="num">{row["final_x_m"]:.4f} m</td>'
                "</tr>"
            )
        blocks.append(
            f"<h3>{_escape(MODEL_LABELS[model])}</h3>"
            '<div class="table-wrap" role="region" aria-label="Case outcomes table" tabindex="0">'
            '<table><thead><tr><th scope="col">Case</th><th scope="col">Layout</th>'
            '<th scope="col">Depth mm</th><th scope="col">Condition</th>'
            '<th scope="col">Blocked</th><th scope="col">Policy</th>'
            '<th scope="col">Decision</th><th scope="col">View</th>'
            '<th scope="col">Target contact</th><th scope="col">Other contact</th>'
            '<th scope="col">Success</th><th scope="col">False stop</th>'
            f'<th scope="col">Final x</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        )
    return "".join(blocks)


def _index_html(
    study: dict,
    analysis: dict,
    records: list[dict],
    source_count: int,
) -> bytes:
    verdict = _primary_verdict(analysis)
    methods = [
        f"One serial prospective development acquisition on {CASES} new cases: 18 layouts "
        "6501-6518 in nested order (screen centre y -150, -305, -420 mm; sign +1 then -1; "
        "tuple (screen x magnitude, sphere x magnitude, on-route y) in (125,75,0), "
        "(205,115,-25), (245,105,45) mm), each with on_route, off_route and absent "
        "conditions. Off-route y depends only on screen y (+120, -120, -105 mm). SSDLite "
        f"then Faster R-CNN on exact base and left frames; {DETECTOR_CALLS} actual detector "
        f"calls and {EXECUTIONS} fresh 1,500-step executions. Each measured case stores "
        "unchanged, fixed_left and conflict_left; all cameras are acquired.",
        "Public choices were recomputed offline from stored PRISM-RGB1 frames and detector "
        "outputs with the frozen controller and guard_baselines. The blocked count is the "
        "frozen path_visibility_left plan on the base GO frame (null on base HOLD). For every "
        "integer k = 0..442, policy k requests left iff base GO and blocked_count >= k, and "
        "selects its measured fixed_left row when requesting or its unchanged row otherwise. "
        "k=0 requests after every GO (matching fixed_left); k=45 is B2's fixed reference; "
        "k=442 never requests (matching unchanged). Same-command trace agreement and exact "
        "reconstruction of conflict_left from unchanged/fixed_left were verified.",
        "Criteria applied per detector and scope with one fixed k across cases: (1) identical "
        "request flags to conflict_left; (2) identical commands (GO/HOLD) to conflict_left and "
        "no more aggregate logical requests; (3) primary practical match or better: no added "
        "target or other contact, no lost successful traversal case by case, and no more "
        "total logical requests than conflict_left. Strict cutoff win also requires fewer "
        "target contacts, more successes or fewer requests; the converse strict conflict win "
        "is symmetric; other trade-offs are inconclusive. Intersections require the same k "
        "on both detectors overall and on every depth and detector simultaneously. Exact "
        "request mismatch alone cannot establish practical advantage.",
        "Endpoints recomputed from stored traces: GO; target contacts (peak target normal "
        "force > 1e-6 N); other contacts (any other-contact record or positive other normal "
        "force); success (GO within 0.002 m of 0.22 m with neither contact); false stops on "
        "off-route/absent cases (36 overall, 12 per depth); logical requests; contacts per "
        "GO (N/A when GO = 0). Logical requests are evidence costs, not measured compute: all "
        f"{DETECTOR_CALLS} detector calls and {EXECUTIONS} executions are fixed measurement.",
        "Before export the builder verified schema prism-b3-v1, protocol SHA-256 against "
        f"docs/PRISM-003_B3.md, {source_count} relative source digests including "
        "run_thresholds.py and threshold_report.py, exact 54-case geometry and order, "
        "detector_calls=216, executions=324, model provenance pins and pixel digests, "
        "byte-identical base/left frames across models, recomputed blocked counts and "
        "unchanged/fixed_left/conflict_left decisions and views, trace SHA-256 pins and "
        "schemas, same-command trace agreement, and exact conflict_left reconstruction from "
        "the measured unchanged/fixed_left rows. Raw logs remain local and are not included.",
    ]
    method_items = "".join(f"<li>{_escape(text)}</li>" for text in methods)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="PRISM B3 exhaustive scalar visibility cutoff sweep across three depths for SSDLite and Faster R-CNN.">
<title>PRISM &#183; B3 exhaustive threshold sweep</title>
<style>
{online_report.STYLE}
</style>
</head>
<body>
<a class="skip" href="#primary">Skip to primary result</a>
<header class="masthead">
  <div class="masthead-row">
    <div class="brand"><span class="brand-mark">PRISM</span><span class="brand-sub">B3 exhaustive threshold sweep</span></div>
    <span class="sim-badge">Prospective development simulation</span>
  </div>
</header>
<main class="wrap">
  <section class="summary" id="primary" aria-labelledby="page-title">
    <p class="kicker">PRISM-003 B3 &#183; {CASES} new cases across three depths &#183; SSDLite and Faster R-CNN separate &#183; {DETECTOR_CALLS} actual detector calls &#183; {EXECUTIONS} executions</p>
    <h1 id="page-title">Can a scalar visibility cutoff reproduce conflict-left across depths?</h1>
    <p class="lede">Primary practical result (criterion 3): a cutoff must add no target or other contact, lose no successful traversal case by case, and use no more logical requests than conflict-left. Strict cutoff win also requires fewer target contacts, more successes or fewer requests; other trade-offs are inconclusive. Every integer k = 0..442 is evaluated with one fixed k across cases.</p>
    <p class="verdict"><strong>Primary practical result:</strong> {_escape(verdict)}</p>
    <p class="qualifier">Prospective development stress test across three depths that depart from Guard's assumed -240 mm; not a held-out test, validated optimum, tuning, exclusion or retry. Matched layouts and cases are not independent trials. Exact request mismatch alone cannot establish practical advantage. No measured compute, safety, generalization, significance or causal attribution claim. HOLD is abstention, not success.</p>
    {_primary_table_html(analysis)}
    <p class="table-note">Inclusive k ranges; "none" means no cutoff in 0..442. k=45 is B2's fixed reference comparator; all other cutoffs are descriptive sensitivity analysis. False-stop denominators are 36 overall and 12 per depth. Contacts per GO is N/A when GO = 0. All cameras were acquired, so logical requests do not reduce measured detector calls or executions.</p>
    <h2 class="section-head">Common cutoffs across detectors and depths</h2>
    {_intersections_html(analysis)}
    <p class="table-note">Intersections use one fixed k on both models overall, and one fixed k on all three depths and both models simultaneously; no depth- or model-specific threshold selection is reported.</p>
  </section>
  <details class="panel">
    <summary>B2 fixed reference: k=45, discordant cases and request-matching witnesses</summary>
    {_reference_table_html(analysis)}
    <p class="table-note">Discordant indices and witness pairs are shown for k=45 and for impossible request matching (requested blocked count &lt;= skipped GO count). Witness pairs are per detector and scope. Exact request mismatch alone cannot establish practical advantage; the primary criterion is case-by-case contacts and losses with the request budget.</p>
  </details>
  <details class="panel">
    <summary>Cutoff status ranges (strict wins, practical match only and inconclusive)</summary>
    {_status_table_html(analysis)}
    <p class="table-note">Statuses partition all cutoffs k = 0..442. Strict wins satisfy criterion 3 plus a strict aggregate improvement; practical match only satisfies criterion 3 without a strict improvement; inconclusive covers all remaining trade-offs including added contacts, lost successes or excess requests.</p>
  </details>
  <details class="panel">
    <summary>Measured policy endpoints (unchanged, fixed_left, conflict_left)</summary>
    {_policy_table_html(analysis)}
    <p class="table-note">Counts are matched cases out of 54 overall or 18 per depth. False stops use the 36 off-route/absent cases overall and 12 per depth. Contacts per GO is N/A when GO = 0. Run ID <span class="mono">{_escape(study["run_id"])}</span>.</p>
  </details>
  <details class="panel">
    <summary>Case outcomes ({CASES} cases &#215; 2 models &#215; 3 measured policies)</summary>
    {_case_tables_html(records)}
  </details>
  <details class="panel">
    <summary>Methods, verification and limitations</summary>
    <div class="methods">
      <ul>{method_items}</ul>
      <p class="table-note">Limitations: prospective development simulation on 54 matched cases across three new depths in the same opaque-screen family; not a held-out test, random sample, powered comparison or deliverable optimum. No significance, p-value, generalization, safety, real-robot or causal-attribution claim. Cases share layouts and are not independent trials. Single serial run on one host; cutoffs are descriptive sensitivity analysis and no depth-specific or model-specific threshold selection is made in intersections. Further evaluation is required.</p>
    </div>
  </details>
  <section class="section exports" aria-labelledby="exports-heading">
    <h2 id="exports-heading">Portable exports</h2>
    <div class="links">
      <a href="report.md">report.md</a>
      <a href="sweep.csv">sweep.csv</a>
      <a href="cases.csv">cases.csv</a>
      <a href="reference.csv">reference.csv</a>
      <a href="protocol.md">protocol.md</a>
      <a href="SHA256SUMS">SHA256SUMS</a>
    </div>
    <p class="foot">PRISM-TASK-0073 &#183; independent offline report built from the validated B3 run. No scripts, raw frames, logs, external resources or local paths are included.</p>
  </section>
</main>
</body>
</html>
"""
    return doc.encode("utf-8")


def _report_md(study: dict, analysis: dict, source_count: int) -> bytes:
    lines = [
        "# PRISM B3 - Exhaustive scalar visibility cutoff sweep across three depths",
        "",
        "Prospective development stress test on 54 new cases (18 layouts 6501-6518 in "
        "nested order across screen depths -150, -305 and -420 mm; on_route, off_route and "
        "absent) for SSDLite and Faster R-CNN separately. 216 actual detector calls and 324 "
        "fresh 1,500-step executions. Cutoffs k = 0..442 are applied with one fixed k across "
        "cases; k=45 is B2's fixed reference and other cutoffs are descriptive sensitivity "
        "analysis. Policy logical requests are evidence costs, not measured compute. Not a "
        "held-out test, validated optimum or tuning exercise; no significance, safety, "
        "generalization, causal attribution or release claim. HOLD is abstention, not success.",
        "",
        f"- Schema: `{SCHEMA}`",
        f"- Run ID: `{study['run_id']}`",
        f"- Protocol: `{PROTOCOL_REL}` (SHA-256 `{study['protocol_sha256']}`)",
        f"- Source files verified: {source_count} relative digests (including run_thresholds.py and threshold_report.py)",
        "- Cases: 54 ordered matched cases per detector across depths -150, -305 and -420 mm (18 per depth); detectors never pooled; ties, losses and trade-offs retained",
        "- Acquisition: 216 actual detector calls and 324 executions; all cameras were acquired and every policy outcome was executed and measured",
        "",
        "## Primary practical result (criterion 3)",
        "",
        "Criterion 3 (practical match or better): no added target or other contact, no lost "
        "successful traversal case by case, and no more total logical requests than "
        "conflict_left. Strict cutoff win additionally requires fewer target contacts, more "
        "successes or fewer requests. Converse strict conflict win is symmetric; other "
        "trade-offs are inconclusive. Exact request mismatch alone cannot establish "
        "practical advantage.",
        "",
        f"**Primary practical result:** {_primary_verdict(analysis)}",
        "",
        "| Detector | Depth | n | Practical match or better (k) | Strict cutoff win (k) | Strict conflict win (k) |",
        "|---|---|---:|---|---|---|",
    ]
    for model in MODEL_IDS:
        for scope, _depth, label in STRATA:
            ranges = analysis["ranges"][model][scope]
            n = CASES if scope == "all" else 18
            lines.append(
                f"| {MODEL_LABELS[model]} | {label} | {n} | "
                f"{_range_text(ranges['c3'])} | {_range_text(ranges['strict_cutoff'])} | "
                f"{_range_text(ranges['strict_conflict'])} |"
            )
    lines.extend(
        [
            "",
            "## Complete inclusive cutoff ranges",
            "",
            "Ranges are complete inclusive integer cutoff intervals within 0..442; `none` "
            "means no cutoff satisfies the criterion. Each detector is shown overall (54 "
            "cases) and for each depth stratum (18 cases), never pooled.",
            "",
            "| Detector | Depth | n | 1 Identical request flags | 2 Identical commands and no more requests | 3 Practical match or better | Strict cutoff win | Strict conflict win | Practical match only | Inconclusive |",
            "|---|---|---:|---|---|---|---|---|---|---|",
        ]
    )
    for model in MODEL_IDS:
        for scope, _depth, label in STRATA:
            ranges = analysis["ranges"][model][scope]
            n = CASES if scope == "all" else 18
            lines.append(
                f"| {MODEL_LABELS[model]} | {label} | {n} | "
                f"{_range_text(ranges['c1'])} | {_range_text(ranges['c2'])} | "
                f"{_range_text(ranges['c3'])} | {_range_text(ranges['strict_cutoff'])} | "
                f"{_range_text(ranges['strict_conflict'])} | "
                f"{_range_text(ranges['practical_match'])} | "
                f"{_range_text(ranges['inconclusive'])} |"
            )
    lines.extend(
        [
            "",
            "## Common cutoffs across detectors and depths",
            "",
            "No depth-specific or model-specific threshold selection is used in these intersections. "
            "The first intersection requires one fixed k on both models overall; the second "
            "requires one fixed k on every depth stratum and both models simultaneously.",
            "",
            "| Criterion | Both models overall (54 each) | Every depth and model simultaneously (6 x 18) |",
            "|---|---|---|",
        ]
    )
    intersection_labels = {
        "c1": "1. Identical request flags to conflict_left",
        "c2": "2. Identical commands to conflict_left and no more aggregate requests",
        "c3": "3. Primary practical match or better",
    }
    for key in ("c1", "c2", "c3"):
        entry = analysis["intersections"][key]
        lines.append(
            f"| {intersection_labels[key]} | {_range_text(entry['both_overall'])} | "
            f"{_range_text(entry['every_depth_model'])} |"
        )
    lines.extend(
        [
            "",
            "## B2 fixed reference cutoff k=45",
            "",
            "B2's 45-sample comparator remains a fixed reference. Discordant case indices are "
            "shown below; a witness pair is shown where request matching is impossible "
            "(requested blocked count <= skipped GO blocked count).",
            "",
            "| Detector | Depth | k=45 status | C1 | C2 | C3 | Strict cutoff win | Strict conflict win | Requests (k=45 vs conflict_left) | Request matching possible | Witness requested case (blocked) | Witness skipped GO case (blocked) |",
            "|---|---|---|---|---|---|---|---|---:|---|---|---|",
        ]
    )
    for ref in analysis["references"]:
        witness_req = (
            "none"
            if ref["request_matching_possible"]
            else f"#{ref['witness_requested_case']:02d} ({ref['witness_requested_blocked']})"
        )
        witness_skip = (
            "none"
            if ref["request_matching_possible"]
            else f"#{ref['witness_skipped_go_case']:02d} ({ref['witness_skipped_go_blocked']})"
        )
        lines.append(
            f"| {MODEL_LABELS[ref['model']]} | {SCOPE_LABELS[ref['scope']]} | "
            f"{ref['status']} | "
            f"{'pass' if ref['c1_identical_requests'] else 'fail'} | "
            f"{'pass' if ref['c2_identical_commands_no_more_requests'] else 'fail'} | "
            f"{'pass' if ref['c3_practical_match_or_better'] else 'fail'} | "
            f"{'yes' if ref['strict_cutoff_win'] else 'no'} | "
            f"{'yes' if ref['strict_conflict_win'] else 'no'} | "
            f"{ref['logical_requests']} vs {ref['conflict_logical_requests']} | "
            f"{'yes' if ref['request_matching_possible'] else 'no'} | "
            f"{witness_req} | {witness_skip} |"
        )
    lines.extend(
        [
            "",
            "### k=45 endpoints and paired losses/gains",
            "",
            "| Detector | Depth | GO (k45 vs conflict) | Target contacts | Other contacts | Successes | False stops | Logical requests | Contacts per GO |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for ref in analysis["references"]:
        cgg_cut = (
            "N/A"
            if ref["contact_given_go_den"] == 0
            else f"{ref['contact_given_go_num']}/{ref['contact_given_go_den']}"
        )
        cgg_conf = (
            "N/A"
            if ref["conflict_contact_given_go_den"] == 0
            else f"{ref['conflict_contact_given_go_num']}/{ref['conflict_contact_given_go_den']}"
        )
        lines.append(
            f"| {MODEL_LABELS[ref['model']]} | {SCOPE_LABELS[ref['scope']]} | "
            f"{ref['go']} vs {ref['conflict_go']} | "
            f"{ref['target_contacts']} vs {ref['conflict_target_contacts']} | "
            f"{ref['other_contacts']} vs {ref['conflict_other_contacts']} | "
            f"{ref['successes']} vs {ref['conflict_successes']} | "
            f"{ref['false_stops']}/{ref['false_stops_den']} vs "
            f"{ref['conflict_false_stops']}/{ref['conflict_false_stops_den']} | "
            f"{ref['logical_requests']} vs {ref['conflict_logical_requests']} | "
            f"{cgg_cut} vs {cgg_conf} |"
        )
    lines.extend(
        [
            "",
            "| Detector | Depth | Added target contacts | Removed target contacts | Added other contacts | Removed other contacts | Lost successes | Gained successes | Requests added | Requests saved | Request discordant | Command discordant | Target contact discordant | Other contact discordant | Success discordant | All discordant |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for ref in analysis["references"]:
        lines.append(
            f"| {MODEL_LABELS[ref['model']]} | {SCOPE_LABELS[ref['scope']]} | "
            f"{ref['added_target_contacts']} ({online_report._ids_text(ref['added_target_cases'])}) | "
            f"{ref['removed_target_contacts']} ({online_report._ids_text(ref['removed_target_cases'])}) | "
            f"{ref['added_other_contacts']} ({online_report._ids_text(ref['added_other_cases'])}) | "
            f"{ref['removed_other_contacts']} ({online_report._ids_text(ref['removed_other_cases'])}) | "
            f"{ref['lost_successes']} ({online_report._ids_text(ref['lost_success_cases'])}) | "
            f"{ref['gained_successes']} ({online_report._ids_text(ref['gained_success_cases'])}) | "
            f"{ref['requests_added']} ({online_report._ids_text(ref['requests_added_cases'])}) | "
            f"{ref['requests_saved']} ({online_report._ids_text(ref['requests_saved_cases'])}) | "
            f"{online_report._ids_text(ref['request_discordant_cases'])} | "
            f"{online_report._ids_text(ref['command_discordant_cases'])} | "
            f"{online_report._ids_text(ref['target_contact_discordant_cases'])} | "
            f"{online_report._ids_text(ref['other_contact_discordant_cases'])} | "
            f"{online_report._ids_text(ref['success_discordant_cases'])} | "
            f"{online_report._ids_text(ref['discordant_cases'])} |"
        )
    lines.extend(
        [
            "",
            "## Measured policy endpoints",
            "",
            "| Detector | Depth | Policy | n | GO | Target contacts | Other contacts | Successes | False stops | Logical requests | Contacts per GO |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for model in MODEL_IDS:
        for scope, _depth, label in STRATA:
            for policy in POLICIES:
                entry = analysis["policy_summary"][model][scope][policy]
                cgg = (
                    "N/A"
                    if entry["contact_given_go_den"] == 0
                    else f"{entry['contact_given_go_num']}/{entry['contact_given_go_den']}"
                )
                lines.append(
                    f"| {MODEL_LABELS[model]} | {label} | {POLICY_LABELS[policy]} | "
                    f"{entry['n']} | {entry['go']} | {entry['target_contacts']} | "
                    f"{entry['other_contacts']} | {entry['successes']} | "
                    f"{entry['false_stops']}/{entry['false_stops_den']} | "
                    f"{entry['logical_requests']} | {cgg} |"
                )
    lines.extend(
        [
            "",
            "## Methods and verification",
            "",
            "- Protocol: protocol.md (raw copy of docs/PRISM-003_B3.md).",
            "- Fixed cases: 18 layouts 6501-6518 in nested order (screen centre y in -150, "
            "-305, -420 mm; sign +1 then -1; (screen x magnitude, sphere x magnitude, "
            "on-route y) in (125,75,0), (205,115,-25), (245,105,45) mm); screen centre "
            "(sign x screen magnitude, screen y, 120) mm with fixed D2 dimensions; sphere "
            "centre (sign x sphere magnitude, y, 65) mm; off-route y depends only on screen "
            "y (+120, -120, -105 mm); on_route, off_route, absent order.",
            "- Public choices recomputed from stored PRISM-RGB1 frames and detector outputs "
            "with the frozen controller and guard_baselines. blocked_count comes from the "
            "frozen isolated path_visibility_left plan on the base GO frame and is null on "
            "base HOLD. fixed_left requests left exactly on base GO; conflict_left uses "
            "Guard's conflict trigger and the same guard.assess left update. All initial "
            "HOLDs remain HOLD.",
            "- Sweep: for every integer k = 0..442 inclusive, cutoff policy k requests left iff "
            "base GO and blocked_count >= k, then selects the measured fixed_left row when "
            "requesting and the measured unchanged row otherwise. Each case is evaluated by "
            "one fixed k across cases; k=0 matches fixed_left after every GO, k=45 is the B2 "
            "reference, and k=442 never requests (matching unchanged). Same-command trace "
            "agreement within each case and exact reconstruction of conflict_left from "
            "unchanged/fixed_left rows were verified. No invented outcomes and no counting "
            "replay as additional trials.",
            "- Criteria per detector and scope: (1) identical request flags to conflict_left; "
            "(2) identical commands (GO/HOLD) to conflict_left and no more aggregate logical "
            "requests; (3) practical match or better: no added target or other contact, no "
            "lost successful traversal case by case, and no more total logical requests than "
            "conflict_left. Strict cutoff win requires criterion 3 plus fewer target "
            "contacts, more successes or fewer requests; converse strict conflict win is "
            "symmetric; other trade-offs are inconclusive. Common cutoffs use one fixed k on "
            "both models overall and one fixed k on all depths and models simultaneously.",
            "- Endpoints recomputed from stored traces: GO; target contacts (peak target "
            "normal force > 1e-6 N); other contacts (any other-contact record or positive "
            "other normal force); success (GO within 0.002 m of 0.22 m with neither contact); "
            "false stops on off-route/absent cases (36 overall, 12 per depth); logical "
            "requests; contacts per GO (undefined, N/A, without GO). All cameras were "
            "acquired; 216 actual detector calls and 324 executions are fixed measured "
            "acquisition, while logical requests are policy evidence costs.",
            f"- Verified before export: schema {SCHEMA}, protocol SHA-256, {source_count} "
            "relative source digests including run_thresholds.py and threshold_report.py, "
            "54 ordered cases with exact geometry, detector_calls=216, executions=324, model "
            "provenance pins and frame pixel digests, byte-identical base/left frames across "
            "models, recomputed blocked counts and unchanged/fixed_left/conflict_left "
            "decisions and views, trace SHA-256 pins and trace schemas/finite numerics, "
            "same-command trace agreement within each case, and exact conflict_left "
            "reconstruction from unchanged/fixed_left rows.",
            "",
            "## Limitations",
            "",
            "Prospective development stress test on new depths in the same opaque-screen "
            "family, not a held-out test. 54 matched cases share layouts and are not "
            "independent trials. Other cutoffs are descriptive sensitivity analysis, not "
            "validated optima; no tuning, exclusions, retries, significance, p-value, "
            "generalization, causal attribution, safety, real-robot or release claim. Exact "
            "request mismatch alone cannot establish practical advantage. HOLD is abstention, "
            "not recovery or success. Logical requests do not reduce measured detector calls "
            "or executions. Ties, losses and trade-offs are retained. Single serial run on "
            "one host. Further evaluation is required.",
            "",
            "## Files",
            "",
            "`index.html` (dashboard), `report.md`, `sweep.csv` (all k and strata), "
            "`cases.csv` (54 cases x 2 models x 3 measured policies), `reference.csv` "
            "(fixed k=45 reference comparison with witnesses), `protocol.md`, "
            "`SHA256SUMS`; `PRISM-B3.zip` bundles the content files and `SHA256SUMS`.",
            "",
        ]
    )
    return "\n".join(lines).encode("utf-8")


def build(run: Path) -> Path:
    """Validate one completed B3 run and write a new run/results directory."""
    run_path = Path(run)
    try:
        study, protocol_bytes, records = _validate_and_load(run_path, ROOT)
    except ThresholdReportError:
        raise
    except study_report.StudyReportError as exc:
        raise ThresholdReportError(str(exc)) from exc
    analysis = _analyse(records)
    files = {
        "index.html": _index_html(study, analysis, records, len(study["sources"])),
        "report.md": _report_md(study, analysis, len(study["sources"])),
        "sweep.csv": _sweep_csv(analysis["sweep"]),
        "cases.csv": _cases_csv(records),
        "reference.csv": _reference_csv(analysis["references"]),
        "protocol.md": protocol_bytes,
    }
    checksum_lines = [
        f"{study_report._sha256(files[name])}  {name}"
        for name in sorted(CONTENT_FILES)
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
