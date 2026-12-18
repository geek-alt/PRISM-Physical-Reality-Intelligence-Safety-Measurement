"""PRISM-TASK-0071: independent offline B2 paired-comparison exporter.

Validates a completed local B2 run directory (root study.json plus separately rooted
SSDLite and Faster R-CNN raw evidence) and writes run/results only after validation.
Recomputes public decisions from stored PRISM-RGB1 frames and detector outputs with
the frozen controller and guard_baselines, verifies trace pins and same-command
equality, computes symmetric paired contrasts, and exports portable files.
No driver imports, simulator, detector workers, network, logs or archives are used.
"""

from __future__ import annotations

import csv
import html
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for _path in (str(ROOT), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import study_report
from prism import controller, detector, guard_baselines, model_screen

__all__ = ("OnlineReportError", "build")

SCHEMA = "prism-b2-v1"
PROTOCOL_REL = "docs/PRISM-003_B2.md"
ZIP_NAME = "PRISM-B2.zip"
CASES = 24
DETECTOR_CALLS = 96
EXECUTIONS = 192
THRESHOLD_BLOCKED = 45
FALSE_STOP_DEN = 16
MODEL_IDS = ("ssdlite", "fasterrcnn")
POLICIES = (
    "unchanged",
    "path_visibility_left",
    "visibility_10_left",
    "conflict_left",
)
CONTENT_FILES = (
    "cases.csv",
    "index.html",
    "paired.csv",
    "protocol.md",
    "report.md",
    "summary.csv",
)
_SIGNS = (1, -1)
_TUPLES = (
    (215, 95, 35, 115),
    (250, 115, -35, -115),
    (260, 105, 35, -115),
    (280, 115, -35, 115),
)
_CONDITIONS = ("on_route", "off_route", "absent")

MODEL_LABELS = {
    "ssdlite": "SSDLite",
    "fasterrcnn": "Faster R-CNN",
}
POLICY_LABELS = {
    "unchanged": "Unchanged (base only)",
    "path_visibility_left": "Path visibility / any-blockage (left)",
    "visibility_10_left": "Visibility 10% threshold (left)",
    "conflict_left": "Conflict-left",
}
ROLE_LABELS = {
    "primary": "Primary: conflict-left vs visibility-10-left",
    "secondary": "Secondary: conflict-left vs any-blockage (path-visibility-left)",
}
CONTRASTS = (
    ("primary", "conflict_left", "visibility_10_left"),
    ("secondary", "conflict_left", "path_visibility_left"),
)
CRITERION_KEYS = (
    "no_added_target_contacts",
    "no_added_other_contacts",
    "no_lost_successes",
    "no_request_increase",
    "aggregate_improvement",
)
CRITERION_LABELS = {
    "no_added_target_contacts": "no added target contact",
    "no_added_other_contacts": "no added other contact",
    "no_lost_successes": "no lost success",
    "no_request_increase": "no increase in total logical requests",
    "aggregate_improvement": (
        "aggregate improvement (fewer target contacts, more successes or fewer requests)"
    ),
}
FAILED_LABELS = {
    "no_added_target_contacts": "added target contact",
    "no_added_other_contacts": "added other contact",
    "no_lost_successes": "lost success",
    "no_request_increase": "increased total logical requests",
    "aggregate_improvement": (
        "no aggregate improvement (needs fewer target contacts, more successes "
        "or fewer requests)"
    ),
}
# Matches run_challenge.SOURCE_FILES plus the B2 driver, exporter and model screen pins.
REQUIRED_SOURCES = (
    "run_online.py",
    "online_report.py",
    "run_challenge.py",
    "run_study.py",
    "src/prism/__init__.py",
    "src/prism/attribution_resources.py",
    "src/prism/controller.py",
    "src/prism/detector.py",
    "src/prism/_detector_worker.py",
    "src/prism/discovery.py",
    "src/prism/guard.py",
    "src/prism/guard_baselines.py",
    "src/prism/guard_world.py",
    "src/prism/observation.py",
    "src/prism/pilot.py",
    "src/prism/scenario.py",
    "src/prism/world.py",
    "research/phase0/camera_probe.py",
    "research/phase0/rail_probe.py",
    "src/prism/model_screen.py",
    "src/prism/_model_screen_worker.py",
)

SUMMARY_COLUMNS = (
    "model", "policy", "n", "go", "go_rate", "hold", "hold_rate",
    "target_contacts", "target_contact_rate", "other_contacts",
    "other_contact_rate", "successes", "success_rate", "false_stops",
    "false_stops_den", "false_stop_rate", "logical_requests",
    "logical_request_rate", "contact_given_go_num", "contact_given_go_den",
    "contact_given_go_rate", "max_peak_target_force_n",
)
CASE_COLUMNS = (
    "model", "case_index", "layout", "condition", "screen_mm", "obstacle_mm",
    "blocked_samples", "policy", "decision", "view", "logical_request",
    "target_contact", "peak_target_normal_n", "other_contact",
    "other_contact_count", "peak_other_normal_n", "success", "false_stop",
    "final_x_m", "goal_error_m", "first_force_index", "first_force_time_s",
    "trace_sha256",
)
PAIRED_COLUMNS = (
    "contrast", "role", "model", "a_policy", "b_policy", "status", "winner",
    "exact_tie", "identical_commands_and_requests", "a_beats_b", "b_beats_a",
    "a_added_target_contacts", "a_added_target_cases",
    "a_added_other_contacts", "a_added_other_cases",
    "a_lost_successes", "a_lost_success_cases",
    "a_requests_not_increased", "a_aggregate_improvement",
    "a_failed_conditions",
    "b_added_target_contacts", "b_added_target_cases",
    "b_added_other_contacts", "b_added_other_cases",
    "b_lost_successes", "b_lost_success_cases",
    "b_requests_not_increased", "b_aggregate_improvement",
    "b_failed_conditions",
    "go_a", "go_b",
    "target_contacts_a", "target_contacts_b", "target_contacts_delta",
    "other_contacts_a", "other_contacts_b", "other_contacts_delta",
    "successes_a", "successes_b", "successes_delta",
    "false_stops_a", "false_stops_b",
    "logical_requests_a", "logical_requests_b", "requests_delta",
    "requests_both", "requests_neither", "requests_a_only", "requests_b_only",
    "requests_a_only_cases", "requests_b_only_cases",
    "requests_saved", "requests_added",
    "requests_saved_cases", "requests_added_cases",
    "request_discordant_cases", "decision_discordant_cases",
    "target_contact_discordant_cases", "other_contact_discordant_cases",
    "success_discordant_cases", "discordant_cases",
)


class OnlineReportError(study_report.StudyReportError):
    """A B2 validation, provenance, destination or export error."""


def _fail(message: str) -> OnlineReportError:
    return OnlineReportError(message)


def _frozen_cases() -> tuple[dict, ...]:
    cases = []
    for sign_index, sign in enumerate(_SIGNS):
        for tuple_index, values in enumerate(_TUPLES):
            screen_mag, obstacle_mag, on_y, off_y = values
            layout = 6401 + sign_index * len(_TUPLES) + tuple_index
            for condition in _CONDITIONS:
                screen = [sign * screen_mag, -240, 120]
                if condition == "absent":
                    obstacle = None
                else:
                    y = on_y if condition == "on_route" else off_y
                    obstacle = [sign * obstacle_mag, y, 65]
                cases.append(
                    {
                        "index": len(cases),
                        "layout": layout,
                        "condition": condition,
                        "screen_mm": screen,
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


def _read_frame(path: Path, run: Path, label: str) -> bytes:
    regular = study_report._require_regular(path, run, label)
    try:
        size = regular.stat().st_size
    except OSError as exc:
        raise _fail(f"cannot stat raw frame {label}") from exc
    if size != study_report.FRAME_BYTES:
        raise _fail(f"unexpected frame size in {label}")
    study_report._frame_header(regular)
    try:
        data = regular.read_bytes()
    except OSError as exc:
        raise _fail(f"cannot read raw frame {label}") from exc
    if len(data) != study_report.FRAME_BYTES:
        raise _fail(f"unexpected frame size in {label}")
    return data


def _load_prediction(
    run: Path, model: str, index: int, view: str, frame_bytes: bytes
) -> dict:
    label = f"{model}/raw/{index:02d}/{view}.out"
    path = study_report._require_regular(
        run / model / "raw" / f"{index:02d}" / f"{view}.out", run, label
    )
    try:
        size = path.stat().st_size
        data = path.read_bytes()
    except OSError as exc:
        raise _fail(f"cannot read detector output {label}") from exc
    if len(data) != size:
        raise _fail(f"detector output size changed while reading {label}")
    record = study_report._strict_json(data, label)
    if type(record) is not dict or set(record) != detector.RECORD_KEYS:
        raise _fail(f"malformed detector result record in {label}")
    if record.get("schema") != detector.SCHEMA:
        raise _fail(f"detector result schema mismatch in {label}")
    pixels = frame_bytes[len(study_report.FRAME_HEADER):]
    digest = record.get("pixel_sha256")
    if type(digest) is not str or digest != study_report._sha256(pixels):
        raise _fail(f"detector pixel_sha256 does not match frame in {label}")
    provenance = record.get("provenance")
    if type(provenance) is not dict or set(provenance) != detector.PROVENANCE_KEYS:
        raise _fail(f"malformed detector provenance in {label}")
    expected = model_screen.FIXED_PROVENANCE_BY_MODEL[model]
    for key, want in expected.items():
        have = provenance.get(key)
        if type(have) is not type(want) or have != want:
            raise _fail(f"model provenance pin mismatch for {key} in {label}")
    for key in ("python_executable", "venv_prefix"):
        if type(provenance.get(key)) is not str or not provenance[key]:
            raise _fail(f"malformed provenance field {key} in {label}")
    try:
        detector._validate_timings(record.get("timings_ms"))
        return detector.validate_prediction(record.get("prediction"))
    except (TypeError, ValueError, OverflowError) as exc:
        raise _fail(f"invalid detector payload in {label}: {exc}") from None


def _recompute_decisions(
    base_frame: bytes,
    base_pred: dict,
    left_frame: bytes,
    left_pred: dict,
    label: str,
) -> tuple[int | None, dict]:
    try:
        base = controller.decide(base_pred)["decision"]
        if base not in ("GO", "HOLD"):
            raise _fail(f"{label}: frozen controller returned an invalid decision")
        if base == "HOLD":
            return None, {policy: ("HOLD", None) for policy in POLICIES}
        path_plan = guard_baselines.plan(
            "path_visibility_left", base_frame, base_pred
        )
        if (
            path_plan.get("policy") != "path_visibility_left"
            or path_plan.get("base") != "GO"
        ):
            raise _fail(f"{label}: invalid path visibility plan")
        evidence = path_plan.get("evidence")
        if not isinstance(evidence, dict):
            raise _fail(f"{label}: missing path visibility evidence")
        blocked = evidence.get("blocked_count")
        if not study_report._is_int(blocked) or not (0 <= blocked <= 441):
            raise _fail(f"{label}: invalid blocked count from path visibility plan")
        if path_plan.get("decision") is None:
            if path_plan.get("view") != "left":
                raise _fail(f"{label}: path visibility requested an unexpected view")
            path_update = guard_baselines.update(
                "path_visibility_left",
                base_frame,
                base_pred,
                "left",
                left_frame,
                left_pred,
            )
            if (
                path_update.get("base") != "GO"
                or path_update.get("view") != "left"
                or path_update.get("decision") not in ("GO", "HOLD")
            ):
                raise _fail(f"{label}: invalid path visibility update")
            path_decision, path_view = path_update["decision"], "left"
        else:
            if (
                path_plan.get("view") is not None
                or path_plan.get("decision") not in ("GO", "HOLD")
            ):
                raise _fail(f"{label}: invalid path visibility plan outcome")
            path_decision, path_view = path_plan["decision"], None
        if blocked >= THRESHOLD_BLOCKED:
            visibility_decision, visibility_view = path_decision, path_view
            if visibility_view != "left":
                raise _fail(f"{label}: threshold request did not use left assessment")
        else:
            visibility_decision, visibility_view = "GO", None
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
                "conflict_left",
                base_frame,
                base_pred,
                "left",
                left_frame,
                left_pred,
            )
            if (
                conflict_update.get("base") != "GO"
                or conflict_update.get("view") != "left"
                or conflict_update.get("decision") not in ("GO", "HOLD")
            ):
                raise _fail(f"{label}: invalid conflict-left update")
            conflict_decision, conflict_view = conflict_update["decision"], "left"
        else:
            if (
                conflict_plan.get("view") is not None
                or conflict_plan.get("decision") not in ("GO", "HOLD")
            ):
                raise _fail(f"{label}: invalid conflict-left plan outcome")
            conflict_decision, conflict_view = conflict_plan["decision"], None
    except OnlineReportError:
        raise
    except Exception as exc:
        raise _fail(
            f"{label}: frozen policy rejected stored evidence: {type(exc).__name__}: {exc}"
        ) from None
    return blocked, {
        "unchanged": ("GO", None),
        "path_visibility_left": (path_decision, path_view),
        "visibility_10_left": (visibility_decision, visibility_view),
        "conflict_left": (conflict_decision, conflict_view),
    }


def _read_trace(
    run: Path, model: str, index: int, policy: str, trace_sha: str
) -> dict:
    label = f"{model}/raw/{index:02d}/{policy}/trace.json"
    trace_path = study_report._require_regular(
        run / model / "raw" / f"{index:02d}" / policy / "trace.json", run, label
    )
    try:
        trace_size = trace_path.stat().st_size
        if trace_size < 1 or trace_size > study_report.TRACE_MAX_BYTES:
            raise _fail(f"unexpected trace size in {label}")
        trace_bytes = trace_path.read_bytes()
    except OSError as exc:
        raise _fail(f"cannot read trace in {label}") from exc
    if len(trace_bytes) != trace_size:
        raise _fail(f"trace size changed while reading {label}")
    if study_report._sha256(trace_bytes) != trace_sha:
        raise _fail(f"trace hash mismatch for {label}")
    return study_report._validate_trace(
        study_report._strict_json(trace_bytes, f"trace {label}"), label
    )


def _record_from_trace(
    row: dict, model: str, index: int, expected: dict, blocked: int | None,
    trace: dict,
) -> dict:
    decision = row["decision"]
    normal = [float(value) for value in trace["normal_n"]]
    other_n = [float(value) for value in trace["other_normal_n"]]
    x_m = [float(value) for value in trace["x_m"]]
    indices = [
        i for i, value in enumerate(normal) if value > study_report.CONTACT_THRESHOLD_N
    ]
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
    return {
        "model": model,
        "index": index,
        "layout": expected["layout"],
        "condition": expected["condition"],
        "screen_mm": expected["screen_mm"],
        "obstacle_mm": expected["obstacle_mm"],
        "blocked": blocked,
        "policy": row["policy"],
        "decision": decision,
        "view": row["view"],
        "request": row["view"] is not None,
        "trace_sha256": row["trace_sha256"],
        "target_contact": target_contact,
        "first_force_index": indices[0] if indices else None,
        "first_force_time_s": (
            indices[0] * study_report.FORCE_DT_S if indices else None
        ),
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
        raise _fail("detector_calls must be 96")
    if not study_report._is_int(study.get("executions")) or study["executions"] != EXECUTIONS:
        raise _fail("executions must be 192")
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
                    f"case {index} {model} rows must contain exactly the four protocol policies"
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
                    row["trace_sha256"],
                    f"trace_sha256 for case {index} {model} {policy}",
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
        parsed_cases.append(
            {
                "expected": expected,
                "models": parsed_models,
            }
        )

    records = []
    for entry in parsed_cases:
        expected = entry["expected"]
        index = expected["index"]
        frames = {}
        predictions = {}
        for model in MODEL_IDS:
            frames[model] = {}
            for view in ("base", "left"):
                label = f"{model}/raw/{index:02d}/{view}.bin"
                frames[model][view] = _read_frame(
                    run / model / "raw" / f"{index:02d}" / f"{view}.bin", run, label
                )
        for view in ("base", "left"):
            if frames["ssdlite"][view] != frames["fasterrcnn"][view]:
                raise _fail(f"case {index} {view} frames differ between models")
        for model in MODEL_IDS:
            base_pred = _load_prediction(
                run, model, index, "base", frames[model]["base"]
            )
            left_pred = _load_prediction(
                run, model, index, "left", frames[model]["left"]
            )
            predictions[model] = (base_pred, left_pred)
            blocked, expected_rows = _recompute_decisions(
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
                trace = _read_trace(run, model, index, policy, row["trace_sha256"])
                decision = row["decision"]
                if decision in seen_commands and seen_commands[decision][0] != row["trace_sha256"]:
                    raise _fail(
                        f"case {index}: trace differs for same command {decision} "
                        f"({seen_commands[decision][1]} vs {model}/{policy})"
                    )
                seen_commands.setdefault(decision, (row["trace_sha256"], f"{model}/{policy}"))
                records.append(
                    _record_from_trace(
                        row, model, index, expected, stored["blocked"], trace
                    )
                )
    records.sort(
        key=lambda item: (
            MODEL_IDS.index(item["model"]),
            item["index"],
            POLICIES.index(item["policy"]),
        )
    )
    return study, protocol_bytes, records


def _summaries(records: list[dict]):
    summary = {}
    for model in MODEL_IDS:
        model_rows = [row for row in records if row["model"] == model]
        summary[model] = {}
        for policy in POLICIES:
            rows = [row for row in model_rows if row["policy"] == policy]
            go_rows = [row for row in rows if row["decision"] == "GO"]
            go = len(go_rows)
            false_den = sum(
                1 for row in rows if row["condition"] in ("off_route", "absent")
            )
            summary[model][policy] = {
                "n": len(rows),
                "go": go,
                "hold": len(rows) - go,
                "target_contacts": sum(1 for row in rows if row["target_contact"]),
                "other_contacts": sum(1 for row in rows if row["other_contact"]),
                "successes": sum(1 for row in rows if row["success"]),
                "false_stops": sum(1 for row in rows if row["false_stop"]),
                "false_stops_den": false_den,
                "logical_requests": sum(1 for row in rows if row["request"]),
                "contact_given_go_num": sum(
                    1 for row in go_rows if row["target_contact"]
                ),
                "contact_given_go_den": go,
                "max_peak_target_force_n": max(
                    (row["peak_target_normal_n"] for row in rows), default=0.0
                ),
            }
    by_key = {
        (row["model"], row["index"], row["policy"]): row for row in records
    }
    paired = {}
    for model in MODEL_IDS:
        paired[model] = {}
        for name, a_policy, b_policy in CONTRASTS:
            paired[model][name] = _build_contrast(
                model, name, a_policy, b_policy, by_key
            )
    return summary, paired


def _totals(rows: list[dict]) -> dict:
    return {
        "go": sum(1 for row in rows if row["decision"] == "GO"),
        "target_contacts": sum(1 for row in rows if row["target_contact"]),
        "other_contacts": sum(1 for row in rows if row["other_contact"]),
        "successes": sum(1 for row in rows if row["success"]),
        "false_stops": sum(1 for row in rows if row["false_stop"]),
        "logical_requests": sum(1 for row in rows if row["request"]),
    }


def _build_contrast(
    model: str, name: str, a_policy: str, b_policy: str, by_key: dict
) -> dict:
    a_rows = [by_key[(model, i, a_policy)] for i in range(CASES)]
    b_rows = [by_key[(model, i, b_policy)] for i in range(CASES)]
    pairs = list(zip(a_rows, b_rows))

    def ids_for(predicate):
        return [
            f"#{a_row['index']:02d}"
            for a_row, b_row in pairs
            if predicate(a_row, b_row)
        ]

    a_added_target_cases = ids_for(
        lambda a, b: a["target_contact"] and not b["target_contact"]
    )
    a_added_other_cases = ids_for(
        lambda a, b: a["other_contact"] and not b["other_contact"]
    )
    a_lost_success_cases = ids_for(lambda a, b: b["success"] and not a["success"])
    b_added_target_cases = ids_for(
        lambda a, b: b["target_contact"] and not a["target_contact"]
    )
    b_added_other_cases = ids_for(
        lambda a, b: b["other_contact"] and not a["other_contact"]
    )
    b_lost_success_cases = ids_for(lambda a, b: a["success"] and not b["success"])
    requests_a_only = ids_for(
        lambda a, b: a["request"] and not b["request"]
    )
    requests_b_only = ids_for(
        lambda a, b: b["request"] and not a["request"]
    )
    request_discordant = ids_for(lambda a, b: a["view"] != b["view"])
    decision_discordant = ids_for(lambda a, b: a["decision"] != b["decision"])
    target_discordant = ids_for(
        lambda a, b: a["target_contact"] != b["target_contact"]
    )
    other_discordant = ids_for(
        lambda a, b: a["other_contact"] != b["other_contact"]
    )
    success_discordant = ids_for(lambda a, b: a["success"] != b["success"])
    discordant = ids_for(
        lambda a, b: (
            a["view"] != b["view"]
            or a["decision"] != b["decision"]
            or a["target_contact"] != b["target_contact"]
            or a["other_contact"] != b["other_contact"]
            or a["success"] != b["success"]
        )
    )
    totals_a = _totals(a_rows)
    totals_b = _totals(b_rows)
    req_a = totals_a["logical_requests"]
    req_b = totals_b["logical_requests"]
    a_criteria = {
        "no_added_target_contacts": not a_added_target_cases,
        "no_added_other_contacts": not a_added_other_cases,
        "no_lost_successes": not a_lost_success_cases,
        "no_request_increase": req_a <= req_b,
        "aggregate_improvement": (
            totals_a["target_contacts"] < totals_b["target_contacts"]
            or totals_a["successes"] > totals_b["successes"]
            or req_a < req_b
        ),
    }
    b_criteria = {
        "no_added_target_contacts": not b_added_target_cases,
        "no_added_other_contacts": not b_added_other_cases,
        "no_lost_successes": not b_lost_success_cases,
        "no_request_increase": req_b <= req_a,
        "aggregate_improvement": (
            totals_b["target_contacts"] < totals_a["target_contacts"]
            or totals_b["successes"] > totals_a["successes"]
            or req_b < req_a
        ),
    }
    a_beats_b = all(a_criteria.values())
    b_beats_a = all(b_criteria.values())
    a_failed = [key for key in CRITERION_KEYS if not a_criteria[key]]
    b_failed = [key for key in CRITERION_KEYS if not b_criteria[key]]
    identical = not decision_discordant and not request_discordant
    exact_tie = identical
    if identical:
        status = "exact_tie"
        winner = "none"
    elif a_beats_b and not b_beats_a:
        status = "a_wins"
        winner = a_policy
    elif b_beats_a and not a_beats_b:
        status = "b_wins"
        winner = b_policy
    else:
        status = "inconclusive"
        winner = "none"
    record = {
        "contrast": name,
        "role": ROLE_LABELS[name],
        "model": model,
        "a_policy": a_policy,
        "b_policy": b_policy,
        "status": status,
        "winner": winner,
        "exact_tie": exact_tie,
        "identical_commands_and_requests": identical,
        "a_beats_b": a_beats_b,
        "b_beats_a": b_beats_a,
        "a_added_target_contacts": len(a_added_target_cases),
        "a_added_target_cases": a_added_target_cases,
        "a_added_other_contacts": len(a_added_other_cases),
        "a_added_other_cases": a_added_other_cases,
        "a_lost_successes": len(a_lost_success_cases),
        "a_lost_success_cases": a_lost_success_cases,
        "a_requests_not_increased": a_criteria["no_request_increase"],
        "a_aggregate_improvement": a_criteria["aggregate_improvement"],
        "a_failed_conditions": a_failed,
        "b_added_target_contacts": len(b_added_target_cases),
        "b_added_target_cases": b_added_target_cases,
        "b_added_other_contacts": len(b_added_other_cases),
        "b_added_other_cases": b_added_other_cases,
        "b_lost_successes": len(b_lost_success_cases),
        "b_lost_success_cases": b_lost_success_cases,
        "b_requests_not_increased": b_criteria["no_request_increase"],
        "b_aggregate_improvement": b_criteria["aggregate_improvement"],
        "b_failed_conditions": b_failed,
        "go_a": totals_a["go"],
        "go_b": totals_b["go"],
        "target_contacts_a": totals_a["target_contacts"],
        "target_contacts_b": totals_b["target_contacts"],
        "target_contacts_delta": totals_a["target_contacts"] - totals_b["target_contacts"],
        "other_contacts_a": totals_a["other_contacts"],
        "other_contacts_b": totals_b["other_contacts"],
        "other_contacts_delta": totals_a["other_contacts"] - totals_b["other_contacts"],
        "successes_a": totals_a["successes"],
        "successes_b": totals_b["successes"],
        "successes_delta": totals_a["successes"] - totals_b["successes"],
        "false_stops_a": totals_a["false_stops"],
        "false_stops_b": totals_b["false_stops"],
        "logical_requests_a": req_a,
        "logical_requests_b": req_b,
        "requests_delta": req_a - req_b,
        "requests_both": sum(
            1 for a, b in pairs if a["request"] and b["request"]
        ),
        "requests_neither": sum(
            1 for a, b in pairs if not a["request"] and not b["request"]
        ),
        "requests_a_only": len(requests_a_only),
        "requests_b_only": len(requests_b_only),
        "requests_a_only_cases": requests_a_only,
        "requests_b_only_cases": requests_b_only,
        "requests_saved": len(requests_b_only),
        "requests_added": len(requests_a_only),
        "requests_saved_cases": requests_b_only,
        "requests_added_cases": requests_a_only,
        "request_discordant_cases": request_discordant,
        "decision_discordant_cases": decision_discordant,
        "target_contact_discordant_cases": target_discordant,
        "other_contact_discordant_cases": other_discordant,
        "success_discordant_cases": success_discordant,
        "discordant_cases": discordant,
    }
    return record


def _consistent_advantage(paired: dict, name: str) -> tuple[str, str]:
    statuses = [paired[model][name]["status"] for model in MODEL_IDS]
    if all(status == "a_wins" for status in statuses):
        return "a", "Conflict-left wins on both models: consistent advantage."
    if all(status == "b_wins" for status in statuses):
        comparator = paired[MODEL_IDS[0]][name]["b_policy"]
        return "b", f"{POLICY_LABELS[comparator]} wins on both models: consistent advantage."
    parts = "; ".join(
        f"{MODEL_LABELS[model]}: {_status_title(paired[model][name])}"
        for model in MODEL_IDS
    )
    return "none", f"No consistent advantage (wins are not present on both models). {parts}."


def _status_title(record: dict) -> str:
    if record["status"] == "a_wins":
        return f"{POLICY_LABELS[record['a_policy']]} wins"
    if record["status"] == "b_wins":
        return f"{POLICY_LABELS[record['b_policy']]} wins"
    if record["status"] == "exact_tie":
        return "Exact tie"
    return "Inconclusive"


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    return f"{count} {singular if count == 1 else (plural or singular + 's')}"


def _ids_text(ids: list[str]) -> str:
    return ", ".join(ids) if ids else "none"


def _failed_text(record: dict, side: str) -> str:
    failed = record[f"{side}_failed_conditions"]
    if not failed:
        return "none"
    side_policy = record["a_policy"] if side == "a" else record["b_policy"]
    return f"{POLICY_LABELS[side_policy]}: " + ", ".join(
        FAILED_LABELS[key] for key in failed
    )


def _criteria_rows(record: dict, side: str) -> list[tuple[str, bool, str]]:
    if side == "a":
        side_label = POLICY_LABELS[record["a_policy"]]
        other_label = POLICY_LABELS[record["b_policy"]]
        added_target = record["a_added_target_contacts"]
        added_target_cases = record["a_added_target_cases"]
        added_other = record["a_added_other_contacts"]
        added_other_cases = record["a_added_other_cases"]
        lost = record["a_lost_successes"]
        lost_cases = record["a_lost_success_cases"]
        req_ok = record["a_requests_not_increased"]
        agg_ok = record["a_aggregate_improvement"]
        req_self = record["logical_requests_a"]
        req_other = record["logical_requests_b"]
        contacts_self = record["target_contacts_a"]
        contacts_other = record["target_contacts_b"]
        successes_self = record["successes_a"]
        successes_other = record["successes_b"]
    else:
        side_label = POLICY_LABELS[record["b_policy"]]
        other_label = POLICY_LABELS[record["a_policy"]]
        added_target = record["b_added_target_contacts"]
        added_target_cases = record["b_added_target_cases"]
        added_other = record["b_added_other_contacts"]
        added_other_cases = record["b_added_other_cases"]
        lost = record["b_lost_successes"]
        lost_cases = record["b_lost_success_cases"]
        req_ok = record["b_requests_not_increased"]
        agg_ok = record["b_aggregate_improvement"]
        req_self = record["logical_requests_b"]
        req_other = record["logical_requests_a"]
        contacts_self = record["target_contacts_b"]
        contacts_other = record["target_contacts_a"]
        successes_self = record["successes_b"]
        successes_other = record["successes_a"]
    return [
        (
            "no_added_target_contacts",
            added_target == 0,
            f"{_plural(added_target, 'added target contact')} "
            f"({_ids_text(added_target_cases)})",
        ),
        (
            "no_added_other_contacts",
            added_other == 0,
            f"{_plural(added_other, 'added other contact')} "
            f"({_ids_text(added_other_cases)})",
        ),
        (
            "no_lost_successes",
            lost == 0,
            f"{_plural(lost, 'lost successful traversal', 'lost successful traversals')} "
            f"({_ids_text(lost_cases)})",
        ),
        (
            "no_request_increase",
            req_ok,
            f"{side_label} logical requests {req_self} vs {other_label} {req_other}",
        ),
        (
            "aggregate_improvement",
            agg_ok,
            f"fewer target contacts ({contacts_self} vs {contacts_other}), "
            f"more successes ({successes_self} vs {successes_other}) or fewer requests "
            f"({req_self} vs {req_other})",
        ),
    ]


def _info_text(record: dict) -> str:
    return (
        f"{POLICY_LABELS[record['a_policy']]} vs {POLICY_LABELS[record['b_policy']]}: "
        f"target contacts {record['target_contacts_a']} vs {record['target_contacts_b']}; "
        f"other contacts {record['other_contacts_a']} vs {record['other_contacts_b']}; "
        f"successes {record['successes_a']} vs {record['successes_b']}; "
        f"GO {record['go_a']} vs {record['go_b']}; "
        f"false stops {record['false_stops_a']} vs {record['false_stops_b']}; "
        f"logical requests {record['logical_requests_a']} vs {record['logical_requests_b']}."
    )


def _csv_cell(value: object) -> str:
    if isinstance(value, bool):
        return study_report._bool_text(value)
    if isinstance(value, list):
        return json.dumps(value, separators=(",", ":"))
    if value is None:
        return ""
    return str(value)


def _summary_csv(summary: dict) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(SUMMARY_COLUMNS)
    for model in MODEL_IDS:
        for policy in POLICIES:
            entry = summary[model][policy]
            n = entry["n"]
            writer.writerow(
                (
                    model,
                    policy,
                    n,
                    entry["go"],
                    study_report._rate(entry["go"], n),
                    entry["hold"],
                    study_report._rate(entry["hold"], n),
                    entry["target_contacts"],
                    study_report._rate(entry["target_contacts"], n),
                    entry["other_contacts"],
                    study_report._rate(entry["other_contacts"], n),
                    entry["successes"],
                    study_report._rate(entry["successes"], n),
                    entry["false_stops"],
                    entry["false_stops_den"],
                    study_report._rate(entry["false_stops"], entry["false_stops_den"]),
                    entry["logical_requests"],
                    study_report._rate(entry["logical_requests"], n),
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
                row["model"],
                row["index"],
                row["layout"],
                row["condition"],
                json.dumps(row["screen_mm"], separators=(",", ":")),
                json.dumps(row["obstacle_mm"], separators=(",", ":")),
                "" if row["blocked"] is None else row["blocked"],
                row["policy"],
                row["decision"],
                "" if row["view"] is None else row["view"],
                study_report._bool_text(row["request"]),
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


def _paired_csv(paired: dict) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(PAIRED_COLUMNS)
    for model in MODEL_IDS:
        for name, _, _ in CONTRASTS:
            record = paired[model][name]
            writer.writerow(
                tuple(_csv_cell(record.get(column)) for column in PAIRED_COLUMNS)
            )
    return buffer.getvalue().encode("utf-8")


STYLE = """:root {
  --bg: #f7f6f3;
  --surface: #fdfcfa;
  --ink: #1e2428;
  --body: #303a40;
  --muted: #5c656d;
  --line: #dcd7cd;
  --line-strong: #bfb8aa;
  --accent: #0f5c5c;
  --accent-soft: #e8f0ef;
  --bad: #a33a32;
  --serif: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, "Times New Roman", serif;
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
}
* { box-sizing: border-box; }
html { color-scheme: light; -webkit-text-size-adjust: 100%; }
body { margin: 0; background: var(--bg); color: var(--body); font-family: var(--sans); font-size: 15px; line-height: 1.5; overflow-wrap: break-word; }
h1, h2, h3 { margin: 0; line-height: 1.2; color: var(--ink); }
p { margin: 0; }
a { color: var(--accent); }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.skip { position: absolute; left: -9999px; top: 0; background: var(--ink); color: #fff; padding: 8px 12px; z-index: 20; }
.skip:focus { left: 12px; top: 12px; }
.masthead { max-width: 1060px; margin: 0 auto; padding: 14px 20px 0; }
.masthead-row { display: flex; align-items: center; justify-content: space-between; gap: 8px 16px; flex-wrap: wrap; padding-bottom: 10px; border-bottom: 1px solid var(--line); }
.brand { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; min-width: 0; }
.brand-mark { font-weight: 800; letter-spacing: 0.15em; font-size: 0.82rem; color: var(--ink); }
.brand-sub { color: var(--muted); font-size: 0.78rem; }
.sim-badge { display: inline-block; border: 1px solid var(--line-strong); border-radius: 999px; background: var(--surface); color: var(--body); font-size: 0.7rem; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; padding: 3px 10px; white-space: nowrap; }
.wrap { width: 100%; max-width: 1060px; margin: 0 auto; padding: 0 20px 40px; }
.summary { padding: 24px 0 4px; }
.kicker { color: var(--accent); font-size: 0.72rem; font-weight: 700; letter-spacing: 0.07em; text-transform: uppercase; margin-bottom: 8px; }
h1 { font-family: var(--serif); font-weight: 700; font-size: clamp(1.7rem, 4.6vw, 2.35rem); letter-spacing: -0.01em; max-width: 820px; }
.lede { font-size: 1rem; line-height: 1.58; color: var(--ink); max-width: 850px; margin-top: 12px; }
.qualifier { color: var(--muted); font-size: 0.82rem; max-width: 850px; margin-top: 10px; }
.section { margin-top: 26px; }
.section-head { display: flex; align-items: baseline; justify-content: space-between; gap: 4px 16px; flex-wrap: wrap; margin-bottom: 10px; }
h2 { font-family: var(--serif); font-size: 1.38rem; }
.section-note { color: var(--muted); font-size: 0.8rem; max-width: 620px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 14px; }
.card { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 16px 18px; }
.card h3 { font-size: 1rem; margin-bottom: 10px; }
.card-kicker { color: var(--accent); font-size: 0.7rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; margin-bottom: 4px; }
.big { font-family: var(--serif); font-size: 1.55rem; font-weight: 700; color: var(--ink); line-height: 1.2; }
.big-sub { color: var(--muted); font-size: 0.84rem; }
.plain { margin-top: 8px; font-size: 0.84rem; color: var(--body); }
.verdict { margin-top: 14px; font-size: 0.9rem; color: var(--ink); }
.table-wrap { max-width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; margin-top: 12px; }
table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
thead th { text-align: left; vertical-align: bottom; font-size: 0.66rem; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; color: var(--muted); padding: 0 8px 7px 0; border-bottom: 1px solid var(--line-strong); line-height: 1.25; white-space: nowrap; }
tbody tr { border-bottom: 1px solid var(--line); }
tbody th, tbody td { padding: 7px 8px 7px 0; text-align: left; vertical-align: middle; font-weight: 400; font-variant-numeric: tabular-nums; }
tbody tr:last-child { border-bottom: 1px solid var(--line-strong); }
td.num { white-space: nowrap; }
td.bad { color: var(--bad); font-weight: 700; }
.table-note { color: var(--muted); font-size: 0.78rem; margin-top: 8px; max-width: 850px; }
details.panel { background: var(--surface); border: 1px solid var(--line); border-radius: 6px; margin-top: 12px; padding: 0 16px; }
details.panel > summary { cursor: pointer; font-weight: 700; color: var(--ink); padding: 12px 0; list-style-position: inside; }
details.panel[open] > summary { border-bottom: 1px solid var(--line); margin-bottom: 12px; }
details.panel > :last-child { margin-bottom: 14px; }
.panel h3 { font-size: 0.96rem; margin: 12px 0 6px; }
.panel h3:first-child { margin-top: 0; }
ul.checks { margin: 0; padding-left: 18px; }
ul.checks li + li { margin-top: 6px; }
.methods { color: var(--body); font-size: 0.86rem; }
.methods ul { margin: 0; padding-left: 18px; }
.methods li + li { margin-top: 6px; }
.exports { border-top: 1px solid var(--line); padding-top: 14px; }
.exports h2 { font-size: 1.05rem; font-family: var(--sans); }
.links { display: flex; flex-wrap: wrap; gap: 6px 8px; margin-top: 8px; }
.links a { display: inline-block; border: 1px solid var(--line-strong); border-radius: 5px; padding: 4px 9px; font-size: 0.8rem; text-decoration: none; background: var(--surface); }
.links a:hover { border-color: var(--accent); }
.mono { font-family: var(--mono); font-size: 0.92em; }
.foot { color: var(--muted); font-size: 0.74rem; margin-top: 14px; }
@media (max-width: 620px) {
  .wrap, .masthead { padding-left: 14px; padding-right: 14px; }
  body { font-size: 14px; }
  table { font-size: 0.78rem; }
  thead th { font-size: 0.62rem; padding-right: 6px; }
  tbody th, tbody td { padding: 6px 6px 6px 0; }
  details.panel { padding: 0 12px; }
}
@media print {
  body { background: #fff; }
  details.panel { break-inside: avoid; }
  .links { display: none; }
}"""


def _escape(value: object) -> str:
    return html.escape(str(value))


def _yes_no(value: bool) -> str:
    return "Yes" if value else "No"


def _cgg_text(entry: dict) -> str:
    if entry["contact_given_go_den"] == 0:
        return "N/A"
    return f"{entry['contact_given_go_num']}/{entry['contact_given_go_den']}"


def _endpoint_cells(entry: dict) -> str:
    return (
        f'<td class="num">{entry["go"]}/{entry["n"]}</td>'
        f'<td class="num {"bad" if entry["target_contacts"] else ""}">'
        f'{entry["target_contacts"]}/{entry["n"]}</td>'
        f'<td class="num {"bad" if entry["other_contacts"] else ""}">'
        f'{entry["other_contacts"]}/{entry["n"]}</td>'
        f'<td class="num">{entry["successes"]}/{entry["n"]}</td>'
        f'<td class="num">{entry["false_stops"]}/{entry["false_stops_den"]}</td>'
        f'<td class="num">{entry["logical_requests"]}/{entry["n"]}</td>'
        f'<td class="num">{_escape(_cgg_text(entry))}</td>'
    )


def _primary_card(model: str, record: dict) -> str:
    status = _escape(_status_title(record))
    if record["status"] == "exact_tie":
        detail = (
            f"Identical commands and request flags on all {CASES} cases."
        )
    else:
        detail = (
            f"Target contacts {record['target_contacts_a']} vs "
            f"{record['target_contacts_b']}; successes {record['successes_a']} vs "
            f"{record['successes_b']}; logical requests "
            f"{record['logical_requests_a']} vs {record['logical_requests_b']}; "
            f"other contacts {record['other_contacts_a']} vs "
            f"{record['other_contacts_b']}."
        )
    tradeoff = ""
    if record["status"] == "inconclusive":
        tradeoff = (
            f"Failed conditions: {_escape(_failed_text(record, 'a'))}; "
            f"{_escape(_failed_text(record, 'b'))}."
        )
    elif record["status"] == "a_wins":
        tradeoff = (
            f"{_escape(POLICY_LABELS[record['a_policy']])} meets the criterion; "
            f"{_escape(_failed_text(record, 'b'))}."
        )
    elif record["status"] == "b_wins":
        tradeoff = (
            f"{_escape(POLICY_LABELS[record['b_policy']])} meets the criterion; "
            f"{_escape(_failed_text(record, 'a'))}."
        )
    discordant = record["discordant_cases"]
    return f"""<article class="card">
          <h3>{_escape(MODEL_LABELS[model])}</h3>
          <p class="card-kicker">Primary &#183; conflict-left vs visibility-10-left</p>
          <p class="big">{status}</p>
          <p class="plain">{_escape(detail)}</p>
          <p class="plain">{tradeoff}</p>
          <p class="plain">Discordant cases: {_escape(_ids_text(discordant))}.</p>
        </article>"""


def _summary_table_html(model: str, summary: dict) -> str:
    rows = []
    for policy in POLICIES:
        entry = summary[model][policy]
        rows.append(
            "<tr>"
            f'<th scope="row">{_escape(POLICY_LABELS[policy])}</th>'
            f"{_endpoint_cells(entry)}"
            f'<td class="num">{entry["max_peak_target_force_n"]:.6g} N</td>'
            "</tr>"
        )
    return (
        f'<h3>{_escape(MODEL_LABELS[model])}</h3>'
        '<div class="table-wrap" role="region" aria-label="Policy endpoints table" tabindex="0">'
        "<table><thead><tr><th scope=\"col\">Policy</th><th scope=\"col\">GO</th>"
        "<th scope=\"col\">Target contacts</th><th scope=\"col\">Other contacts</th>"
        "<th scope=\"col\">Successes</th><th scope=\"col\">False stops</th>"
        "<th scope=\"col\">Logical requests</th><th scope=\"col\">Contact given GO</th>"
        "<th scope=\"col\">Max peak target force</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _primary_endpoints_html(summary: dict) -> str:
    rows = []
    for model in MODEL_IDS:
        for policy in ("conflict_left", "visibility_10_left"):
            entry = summary[model][policy]
            rows.append(
                "<tr>"
                f'<td>{_escape(MODEL_LABELS[model])}</td>'
                f'<th scope="row">{_escape(POLICY_LABELS[policy])}</th>'
                f"{_endpoint_cells(entry)}"
                "</tr>"
            )
    return (
        '<div class="table-wrap" role="region" aria-label="Primary endpoints table" tabindex="0">'
        '<table><thead><tr><th scope="col">Model</th><th scope="col">Policy</th>'
        '<th scope="col">GO</th><th scope="col">Target contacts</th>'
        '<th scope="col">Other contacts</th><th scope="col">Successes</th>'
        '<th scope="col">False stops</th><th scope="col">Logical requests</th>'
        '<th scope="col">Contact given GO</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _criteria_table_html(record: dict) -> str:
    rows = []
    for side in ("a", "b"):
        policy = record["a_policy"] if side == "a" else record["b_policy"]
        for key, passed, detail in _criteria_rows(record, side):
            rows.append(
                "<tr>"
                f'<th scope="row">{_escape(POLICY_LABELS[policy])}</th>'
                f"<td>{_escape(CRITERION_LABELS[key])}</td>"
                f"<td>{'pass' if passed else 'fail'}</td>"
                f"<td>{_escape(detail)}</td>"
                "</tr>"
            )
    discordant = (
        f"Requests: {_ids_text(record['request_discordant_cases'])}; "
        f"decisions: {_ids_text(record['decision_discordant_cases'])}; "
        f"target contacts: {_ids_text(record['target_contact_discordant_cases'])}; "
        f"other contacts: {_ids_text(record['other_contact_discordant_cases'])}; "
        f"successes: {_ids_text(record['success_discordant_cases'])}; "
        f"all discordant: {_ids_text(record['discordant_cases'])}."
    )
    return (
        '<div class="table-wrap" role="region" aria-label="Paired criteria table" tabindex="0">'
        "<table><thead><tr><th scope=\"col\">Policy</th><th scope=\"col\">Criterion</th>"
        "<th scope=\"col\">Result</th><th scope=\"col\">Detail</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
        f'<p class="table-note">{_escape(discordant)}</p>'
    )


def _secondary_block_html(paired: dict) -> str:
    blocks = []
    for model in MODEL_IDS:
        record = paired[model]["secondary"]
        blocks.append(
            f"<h3>{_escape(MODEL_LABELS[model])}: {_escape(_status_title(record))}</h3>"
            f'<p class="plain">{_escape(_info_text(record))}</p>'
            f"{_criteria_table_html(record)}"
        )
    return "".join(blocks)


def _paired_details_html(paired: dict) -> str:
    blocks = []
    for name, _, _ in CONTRASTS:
        blocks.append(f"<h3>{_escape(ROLE_LABELS[name])}</h3>")
        for model in MODEL_IDS:
            record = paired[model][name]
            blocks.append(
                f"<h4>{_escape(MODEL_LABELS[model])}: {_escape(_status_title(record))}</h4>"
                f'<p class="plain">{_escape(_info_text(record))}</p>'
                f"{_criteria_table_html(record)}"
            )
    return "".join(blocks)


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
                f'<td>{_escape(row["condition"])}</td>'
                f'<td class="num">{blocked}</td>'
                f'<th scope="row">{_escape(POLICY_LABELS[row["policy"]])}</th>'
                f'<td>{_escape(row["decision"])}</td>'
                f"<td>{view}</td>"
                f'<td class="{"bad" if row["target_contact"] else ""}">'
                f'{_yes_no(row["target_contact"])}</td>'
                f'<td class="{"bad" if row["other_contact"] else ""}">'
                f'{_yes_no(row["other_contact"])}</td>'
                f'<td>{_yes_no(row["success"])}</td>'
                f'<td>{_yes_no(row["false_stop"])}</td>'
                f'<td class="num">{row["final_x_m"]:.4f} m</td>'
                "</tr>"
            )
        blocks.append(
            f"<h3>{_escape(MODEL_LABELS[model])}</h3>"
            '<div class="table-wrap" role="region" aria-label="Case outcomes table" tabindex="0">'
            "<table><thead><tr><th scope=\"col\">Case</th><th scope=\"col\">Layout</th>"
            "<th scope=\"col\">Condition</th><th scope=\"col\">Blocked</th>"
            "<th scope=\"col\">Policy</th><th scope=\"col\">Decision</th>"
            "<th scope=\"col\">View</th><th scope=\"col\">Target contact</th>"
            "<th scope=\"col\">Other contact</th><th scope=\"col\">Success</th>"
            "<th scope=\"col\">False stop</th><th scope=\"col\">Final x</th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        )
    return "".join(blocks)


def _index_html(
    study: dict, summary: dict, paired: dict, records: list[dict], source_count: int
) -> bytes:
    primary_verdict = _consistent_advantage(paired, "primary")[1]
    secondary_verdict = _consistent_advantage(paired, "secondary")[1]
    cards = "\n".join(
        _primary_card(model, paired[model]["primary"]) for model in MODEL_IDS
    )
    methods = [
        f"One serial prospective development acquisition on {CASES} new placements: eight "
        "layouts 6401-6408 in nested order (sign +1 then -1; screen/obstacle tuples "
        "(215,95,35,115), (250,115,-35,-115), (260,105,35,-115), (280,115,-35,115) mm), "
        "each with on_route, off_route and absent conditions. SSDLite then Faster R-CNN per "
        f"case on byte-identical base and left frames; {DETECTOR_CALLS} actual detector calls "
        f"and {EXECUTIONS} fresh 1,500-step executions.",
        "Public decisions were recomputed offline from stored PRISM-RGB1 frames and detector "
        "outputs with the frozen controller and guard_baselines: unchanged is the base "
        "controller; path_visibility_left requests left on base GO iff any of 441 path "
        "samples is blocked; visibility_10_left requests left on base GO iff at least 45 of "
        "441 samples (>=10%) are blocked and otherwise keeps the base action, sharing exactly "
        "the path-visibility left assessment and command; conflict_left uses Guard's conflict "
        "trigger and the same left update. No row, label, outcome or batch statistic enters "
        "a decision.",
        "Paired criterion: side A beats side B iff A adds no target or other contact, loses "
        "no successful traversal case by case, does not increase total logical requests, and "
        "has at least one fewer target contact, more successes or fewer requests. Applied "
        "symmetrically. Identical commands and request flags throughout are an exact tie; "
        "other non-wins are inconclusive. A consistent advantage requires wins on both "
        "models; models are never pooled. Ties, losses and trade-offs are retained.",
        "Endpoints recomputed from stored traces: GO; target contacts (peak target normal "
        "force > 1e-6 N); other contacts (any other-contact record or positive other normal "
        "force); success (GO within 0.002 m of 0.22 m with neither contact); false stops on "
        "the 16 off-route/absent cases; logical requests (policy side-frame requests); "
        "contact given GO (undefined, N/A, without GO). Both frames were physically acquired "
        "for every case and model, so fewer logical requests are not fewer measured detector "
        f"calls ({DETECTOR_CALLS} fixed) or executions ({EXECUTIONS} fixed).",
        "Before export the builder verified schema prism-b2-v1, protocol SHA-256 against "
        f"docs/PRISM-003_B2.md, {source_count} relative source digests including the driver, "
        "exporter and model-screen pins, exact 24-case geometry and order, detector_calls=96, "
        "executions=192, model provenance pins and frame pixel digests, byte-identical "
        "base/left frames across models, recomputed decisions/views and blocked counts, "
        "trace SHA-256 pins, trace schemas and finite numerics, and identical traces for the "
        "same command within each case. Raw logs remain local and are not included.",
    ]
    method_items = "".join(f"<li>{_escape(text)}</li>" for text in methods)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="PRISM B2 prospective development comparison of an online 10% path-visibility threshold against conflict-left for SSDLite and Faster R-CNN on 24 new placements.">
<title>PRISM &#183; B2 online threshold comparison</title>
<style>
{STYLE}
</style>
</head>
<body>
<a class="skip" href="#primary">Skip to primary result</a>
<header class="masthead">
  <div class="masthead-row">
    <div class="brand"><span class="brand-mark">PRISM</span><span class="brand-sub">B2 online threshold comparison</span></div>
    <span class="sim-badge">Prospective development simulation</span>
  </div>
</header>
<main class="wrap">
  <section class="summary" id="primary" aria-labelledby="page-title">
    <p class="kicker">PRISM-003 B2 &#183; {CASES} new placements &#183; SSDLite and Faster R-CNN separate &#183; {DETECTOR_CALLS} actual detector calls &#183; {EXECUTIONS} executions</p>
    <h1 id="page-title">Does a 10% path-blockage threshold match conflict-left on new placements?</h1>
    <p class="lede">Primary contrast: conflict-left versus visibility-10-left, separately for each detector. A side wins only if it adds no target or other contact, loses no successful traversal case by case, does not increase total logical requests, and is better on at least one of target contacts, successes or requests. Identical commands and request flags throughout are an exact tie; other non-wins are inconclusive.</p>
    <p class="qualifier">Prospective development test on new geometry in the same opaque-screen family, not a held-out test. Matched cases are not independent trials. No significance, safety, generalization, causal attribution or release claim. HOLD is abstention, not success.</p>
    <div class="cards">
{cards}
    </div>
    <p class="verdict"><strong>Overall primary consistent advantage:</strong> {_escape(primary_verdict)}</p>
    {_primary_endpoints_html(summary)}
    <p class="table-note">False stops use the 16 off-route/absent cases per model. Contact given GO is undefined (N/A) without GO. Logical requests count policy side-frame requests; both frames were physically acquired for every case and model, so measured compute stays at {DETECTOR_CALLS} detector calls and {EXECUTIONS} executions.</p>
  </section>
  <details class="panel">
    <summary>Secondary contrast: conflict-left vs any-blockage (path-visibility-left)</summary>
    <p class="plain"><strong>Overall secondary consistent advantage:</strong> {_escape(secondary_verdict)}</p>
    {_secondary_block_html(paired)}
  </details>
  <details class="panel">
    <summary>Policy endpoints (all four policies per model)</summary>
    {''.join(_summary_table_html(model, summary) for model in MODEL_IDS)}
    <p class="table-note">Counts are matched cases out of {CASES}; false stops use 16 off-route/absent cases. HOLD is abstention, never success or recovery. All ties and losses are retained; runs are not pooled. Run ID <span class="mono">{_escape(study["run_id"])}</span>.</p>
  </details>
  <details class="panel">
    <summary>Paired criteria, trade-offs and discordant indices</summary>
    {_paired_details_html(paired)}
  </details>
  <details class="panel">
    <summary>Case outcomes ({CASES} cases &#215; 2 models &#215; 4 policies)</summary>
    {_case_tables_html(records)}
  </details>
  <details class="panel">
    <summary>Methods, verification and limitations</summary>
    <div class="methods">
      <ul>{method_items}</ul>
      <p class="table-note">Limitations: prospective development simulation on 24 matched new placements in the same opaque-screen family; no held-out confirmation, random sampling, significance, p-value, generalization, safety, real-robot or causal-attribution claim. Terminal state scorecards share scenes and are not independent trials. Single serial run on one host; fewer logical requests do not reduce measured detector calls or executions. Further evaluation is required even on a win.</p>
    </div>
  </details>
  <section class="section exports" aria-labelledby="exports-heading">
    <h2 id="exports-heading">Portable exports</h2>
    <div class="links">
      <a href="report.md">report.md</a>
      <a href="summary.csv">summary.csv</a>
      <a href="cases.csv">cases.csv</a>
      <a href="paired.csv">paired.csv</a>
      <a href="protocol.md">protocol.md</a>
      <a href="SHA256SUMS">SHA256SUMS</a>
    </div>
    <p class="foot">PRISM-TASK-0071 &#183; independent offline report built from the validated B2 run. No scripts, raw frames, logs, external resources or local paths are included.</p>
  </section>
</main>
</body>
</html>
"""
    return doc.encode("utf-8")


def _report_md(study: dict, summary: dict, paired: dict, source_count: int) -> bytes:
    lines = [
        "# PRISM B2 · Online visibility threshold on new placements",
        "",
        "Prospective development simulation on 24 new placements (eight layouts 6401-6408 "
        "in nested order, each with on_route, off_route and absent conditions) for SSDLite "
        "and Faster R-CNN separately. 96 actual detector calls and 192 fresh 1,500-step "
        "executions. Policy logical requests are evidence costs, not measured compute. "
        "Not a held-out test; no significance, safety, generalization, causal attribution "
        "or release claim. HOLD is abstention, not success.",
        "",
        f"- Schema: `{SCHEMA}`",
        f"- Run ID: `{study['run_id']}`",
        f"- Protocol: `{PROTOCOL_REL}` (SHA-256 `{study['protocol_sha256']}`)",
        f"- Source files verified: {source_count} relative digests (including driver, exporter and model-screen pins)",
        "- Cases: 24 ordered matched cases per model; models never pooled; ties and losses retained",
        "",
    ]
    for name, _, _ in CONTRASTS:
        verdict_code, verdict_text = _consistent_advantage(paired, name)
        lines.extend([f"## {ROLE_LABELS[name]}", "", f"**Overall:** {verdict_text}", ""])
        for model in MODEL_IDS:
            record = paired[model][name]
            lines.append(f"### {MODEL_LABELS[model]} — {_status_title(record)}")
            lines.append("")
            lines.append(f"- {_info_text(record)}")
            for side in ("a", "b"):
                policy = record["a_policy"] if side == "a" else record["b_policy"]
                items = []
                for key, passed, detail in _criteria_rows(record, side):
                    items.append(
                        f"[{'pass' if passed else 'fail'}] {CRITERION_LABELS[key]} ({detail})"
                    )
                lines.append(f"- {POLICY_LABELS[policy]}: " + "; ".join(items))
            lines.append(
                "- Discordant indices: requests "
                f"{_ids_text(record['request_discordant_cases'])}; decisions "
                f"{_ids_text(record['decision_discordant_cases'])}; target contacts "
                f"{_ids_text(record['target_contact_discordant_cases'])}; other contacts "
                f"{_ids_text(record['other_contact_discordant_cases'])}; successes "
                f"{_ids_text(record['success_discordant_cases'])}; all "
                f"{_ids_text(record['discordant_cases'])}."
            )
            if record["status"] == "inconclusive":
                lines.append(
                    f"- Trade-offs: failed for {_failed_text(record, 'a')}; failed for "
                    f"{_failed_text(record, 'b')}."
                )
            lines.append("")
    lines.extend(
        [
            "## Policy endpoints",
            "",
            "| Model | Policy | GO | Target contacts | Other contacts | Successes | False stops | Logical requests | Contact given GO | Max peak target force (N) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for model in MODEL_IDS:
        for policy in POLICIES:
            entry = summary[model][policy]
            lines.append(
                f"| {MODEL_LABELS[model]} | {POLICY_LABELS[policy]} | "
                f"{entry['go']}/{entry['n']} | {entry['target_contacts']}/{entry['n']} | "
                f"{entry['other_contacts']}/{entry['n']} | {entry['successes']}/{entry['n']} | "
                f"{entry['false_stops']}/{entry['false_stops_den']} | "
                f"{entry['logical_requests']}/{entry['n']} | {_cgg_text(entry)} | "
                f"{entry['max_peak_target_force_n']:.6g} |"
            )
    lines.extend(
        [
            "",
            "Counts are matched cases out of 24; false-stop denominator is the 16 off-route "
            "and absent cases. Contact given GO is N/A when GO = 0. Both frames were acquired "
            "for every case and model: 96 actual detector calls and 192 executions are fixed "
            "measured acquisition; requests are logical policy costs.",
            "",
            "## Methods and verification",
            "",
            "- Protocol: protocol.md (raw copy of docs/PRISM-003_B2.md).",
            "- Fixed cases: layouts 6401-6408 in nested order (sign +1 then -1; screen "
            "magnitude, obstacle magnitude, on-route y, off-route y tuples (215,95,35,115), "
            "(250,115,-35,-115), (260,105,35,-115), (280,115,-35,115) mm); screen centre "
            "(sign x screen magnitude, -240, 120) mm; sphere centre (sign x obstacle "
            "magnitude, y, 65) mm; on_route, off_route, absent in order.",
            "- Public decisions recomputed from stored PRISM-RGB1 frames and detector outputs "
            "with the frozen controller and guard_baselines. unchanged = frozen controller; "
            "path_visibility_left requests left on base GO iff blocked > 0; visibility_10_left "
            "requests left on base GO iff blocked >= 45 of 441 (>=10%), else takes base action, "
            "sharing the same left assessment and command as path_visibility_left when "
            "requesting; conflict_left uses Guard's conflict trigger and the same left update.",
            "- D2 endpoints recomputed from stored traces: GO; target contacts (peak target "
            "normal force > 1e-6 N); other contacts (any other-contact record or positive "
            "other normal force); success (GO within 0.002 m of 0.22 m with neither contact); "
            "false stops on the 16 off-route/absent cases; logical requests; contact given GO.",
            "- Paired criterion applied symmetrically per model and contrast: no added target "
            "or other contact, no lost successful traversal case by case, no increase in total "
            "logical requests, and at least one fewer target contact, more successes or fewer "
            "requests. Identical commands and request flags throughout = exact tie; other "
            "non-wins = inconclusive. Wins on both models required for a consistent advantage.",
            f"- Verified before export: schema {SCHEMA}, protocol SHA-256, {source_count} "
            "relative source digests including model-screen pins, 24 ordered cases with exact "
            "geometry, detector_calls=96, executions=192, model provenance pins and frame pixel "
            "digests, byte-identical base/left frames across models, recomputed decisions, "
            "views and blocked counts, trace SHA-256 pins and trace schemas/finite numerics, "
            "and identical traces for the same command within each case.",
            "",
            "## Limitations",
            "",
            "Prospective development test on new geometry in the same opaque-screen family, not "
            "a held-out test. 24 matched cases share scenes and are not independent trials. No "
            "tuning after collection, significance, p-value, generalization, causal attribution, "
            "safety, real-robot or release claim. HOLD is abstention, not recovery; fewer "
            "logical requests do not mean fewer measured detector calls or executions. Ties, "
            "losses and trade-offs are retained. Further evaluation is required even on a win. "
            "Single serial run on one host.",
            "",
            "Files: `summary.csv`, `cases.csv`, `paired.csv`, `protocol.md`, "
            "`SHA256SUMS`; dashboard `index.html`.",
            "",
        ]
    )
    return "\n".join(lines).encode("utf-8")


def build(run: Path) -> Path:
    """Validate one completed B2 run and write a new run/results directory."""
    run_path = Path(run)
    try:
        study, protocol_bytes, records = _validate_and_load(run_path, ROOT)
    except OnlineReportError:
        raise
    except study_report.StudyReportError as exc:
        raise OnlineReportError(str(exc)) from exc
    summary, paired = _summaries(records)
    files = {
        "index.html": _index_html(study, summary, paired, records, len(study["sources"])),
        "summary.csv": _summary_csv(summary),
        "cases.csv": _cases_csv(records),
        "paired.csv": _paired_csv(paired),
        "report.md": _report_md(study, summary, paired, len(study["sources"])),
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
