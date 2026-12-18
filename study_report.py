"""PRISM-TASK-0059: independent offline D1 study exporter.

Reads a completed local D1 run directory (raw evidence plus study.json), verifies it, computes
protocol metrics from the stored traces and writes a new portable results directory. No driver
imports, simulator, detector, network, logs or earlier artifacts are used. Standard library only.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import math
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

__all__ = ("StudyReportError", "build")

ROOT = Path(__file__).resolve().parent
SCHEMA = "prism-d1-v1"
PROTOCOL_REL = "docs/PRISM-003_D1.md"
DETECTOR_CALLS = 42
FORCE_DT_S = 0.002
CONTACT_THRESHOLD_N = 1e-6
START_X_M = -0.22
GOAL_X_M = 0.22
GOAL_TOL_M = 0.002
FRAME_BYTES = 307211
FRAME_HEADER = b"PRISM-RGB1\n"
TRACE_MAX_BYTES = 2_000_000
NAMED_CASES = 14
ZIP_NAME = "PRISM-D1.zip"

POLICIES = (
    "unchanged",
    "guard",
    "fixed_left",
    "fixed_right",
    "score_margin_left",
    "path_visibility_left",
    "conflict_left",
    "conflict_ranked",
    "hold",
)

LABELS = {
    "unchanged": "Unchanged (base only)",
    "guard": "Guard",
    "fixed_left": "Fixed left",
    "fixed_right": "Fixed right",
    "score_margin_left": "Score margin (left)",
    "path_visibility_left": "Path visibility (left)",
    "conflict_left": "Conflict (left)",
    "conflict_ranked": "Conflict (ranked)",
    "hold": "Always HOLD",
}

NOTES = {
    "unchanged": "frozen controller on base frame only",
    "guard": "Guard v0 plan/update",
    "fixed_left": "left on base GO",
    "fixed_right": "right on base GO",
    "score_margin_left": "near-threshold score band, requests left",
    "path_visibility_left": "base centerline visibility, requests left",
    "conflict_left": "Guard conflict trigger, requests left",
    "conflict_ranked": "Guard conflict trigger, ranked side",
    "hold": "always HOLD",
}

SHORT_LABELS = {
    "unchanged": ("Unchanged", "base only"),
    "guard": ("Guard", ""),
    "fixed_left": ("Fixed left", ""),
    "fixed_right": ("Fixed right", ""),
    "score_margin_left": ("Score margin", "left"),
    "path_visibility_left": ("Path visibility", "left"),
    "conflict_left": ("Conflict", "left"),
    "conflict_ranked": ("Conflict", "ranked"),
    "hold": ("Always HOLD", ""),
}

FIXED_VIEW = {"fixed_left": "left", "fixed_right": "right"}

ALLOWED_VIEWS = {
    "unchanged": (None,),
    "guard": (None, "left", "right"),
    "fixed_left": (None, "left"),
    "fixed_right": (None, "right"),
    "score_margin_left": (None, "left"),
    "path_visibility_left": (None, "left"),
    "conflict_left": (None, "left"),
    "conflict_ranked": (None, "left", "right"),
    "hold": (None,),
}

_CONDITIONS = (
    "on_clear",
    "on_partial",
    "absent_clear",
    "absent_partial",
    "off_clear",
    "on_full",
    "absent_full",
)
FROZEN_CASES = tuple(
    (layout, condition) for layout in (5101, 5102) for condition in _CONDITIONS
)

CONTENT_FILES = (
    "cases.csv",
    "comparison.svg",
    "index.html",
    "protocol.md",
    "report.md",
    "study.json",
    "summary.csv",
)

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_RUN_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_SOURCE_RE = re.compile(r"^[A-Za-z0-9._/-]+$")


class StudyReportError(Exception):
    """A validation, provenance, destination or export error."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fail(message: str) -> "StudyReportError":
    return StudyReportError(message)


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _require_regular(path: Path, root: Path | None, label: str) -> Path:
    if path.is_symlink():
        raise _fail(f"{label} must be a regular file, not a symlink")
    if not path.is_file():
        raise _fail(f"missing evidence: {label}")
    resolved = path.resolve()
    if root is not None and not resolved.is_relative_to(root.resolve()):
        raise _fail(f"{label} escapes its root")
    return path


def _reject_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant {token}")


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _strict_json(data: bytes, label: str) -> object:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _fail(f"{label} is not UTF-8") from exc
    try:
        return json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicate_keys,
        )
    except ValueError as exc:
        raise _fail(f"malformed JSON in {label}: {exc}") from exc


def _check_hex(value: object, label: str) -> str:
    if type(value) is not str or _SHA_RE.match(value) is None:
        raise _fail(f"{label} must be a lowercase SHA-256 hex digest")
    return value


def _check_utc(value: object, label: str) -> datetime:
    if type(value) is not str:
        raise _fail(f"{label} must be an ISO UTC string")
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise _fail(f"{label} is not a valid ISO UTC string") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise _fail(f"{label} must be UTC")
    return parsed


def _scan_no_absolute_paths(value: object, label: str) -> None:
    if isinstance(value, str):
        if (
            re.match(r"^[A-Za-z]:[\\/]", value)
            or value.startswith("\\\\")
            or value.startswith("//")
            or value.startswith("/")
        ):
            raise _fail(f"absolute path is not allowed in {label}")
    elif isinstance(value, dict):
        for key, item in value.items():
            _scan_no_absolute_paths(key, label)
            _scan_no_absolute_paths(item, label)
    elif isinstance(value, list):
        for item in value:
            _scan_no_absolute_paths(item, label)


def _validate_source_path(key: object) -> str:
    if type(key) is not str or not key:
        raise _fail("source paths must be non-empty strings")
    if "\\" in key or ":" in key or key.startswith("/"):
        raise _fail(f"source path must be relative POSIX: {key!r}")
    if _SOURCE_RE.match(key) is None:
        raise _fail(f"unsafe source path: {key!r}")
    parts = key.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise _fail(f"unsafe source path: {key!r}")
    return key


def _validate_versions(value: object) -> dict:
    if not isinstance(value, dict):
        raise _fail("versions must be an object")
    for key, version in value.items():
        if type(key) is not str or type(version) is not str or not version:
            raise _fail("versions must map non-empty strings to non-empty strings")
    for key in ("python", "mujoco", "numpy"):
        if key not in value:
            raise _fail(f"versions is missing {key}")
    return value


def _validate_sources(value: object, root: Path) -> dict:
    if not isinstance(value, dict) or not value:
        raise _fail("sources must be a non-empty object")
    if "run_study.py" not in value:
        raise _fail("sources must include run_study.py")
    verified = {}
    root_resolved = root.resolve()
    for key, digest in value.items():
        rel = _validate_source_path(key)
        _check_hex(digest, f"source hash for {rel}")
        path = (root / rel).resolve()
        if not path.is_relative_to(root_resolved) or not path.is_file():
            raise _fail(f"source file missing: {rel}")
        actual = _sha256(path.read_bytes())
        if actual != digest:
            raise _fail(f"source digest mismatch: {rel}")
        verified[rel] = digest
    return verified


def _validate_trace(parsed: object, label: str) -> dict:
    if not isinstance(parsed, dict):
        raise _fail(f"malformed trace in {label}")
    if set(parsed) != {"x_m", "normal_n", "other_normal_n", "other_contacts"}:
        raise _fail(f"trace fields do not match schema in {label}")
    x_m = parsed["x_m"]
    normal = parsed["normal_n"]
    other_n = parsed["other_normal_n"]
    other_contacts = parsed["other_contacts"]
    if not all(type(item) is list for item in (x_m, normal, other_n, other_contacts)):
        raise _fail(f"malformed trace arrays in {label}")
    if len(x_m) != 1501 or len(normal) != 1500 or len(other_n) != 1500:
        raise _fail(f"unexpected trace length in {label}")
    if not all(_is_number(item) for item in x_m):
        raise _fail(f"non-finite or invalid position in {label}")
    if not all(_is_number(item) and float(item) >= 0.0 for item in normal):
        raise _fail(f"invalid target force in {label}")
    if not all(_is_number(item) and float(item) >= 0.0 for item in other_n):
        raise _fail(f"invalid other force in {label}")
    if abs(float(x_m[0]) - START_X_M) > 1e-9:
        raise _fail(f"trace does not start at the carriage origin in {label}")
    if len(other_contacts) > 150000:
        raise _fail(f"too many other contact records in {label}")
    for entry in other_contacts:
        if type(entry) is not list or len(entry) != 3:
            raise _fail(f"malformed other contact record in {label}")
        if not all(_is_int(item) for item in entry):
            raise _fail(f"malformed other contact record in {label}")
        interval, geom_a, geom_b = entry
        if not (0 <= interval < 1500) or geom_a < 0 or geom_b < 0:
            raise _fail(f"out-of-range other contact record in {label}")
    return parsed


def _frame_header(path: Path) -> None:
    with path.open("rb") as handle:
        header = handle.read(len(FRAME_HEADER))
    if header != FRAME_HEADER:
        raise _fail(f"frame is not PRISM-RGB1: {path.name}")


def _validate_and_load(run: Path, root: Path):
    if not run.exists() or not run.is_dir():
        raise _fail("run directory does not exist")
    failed = run / "FAILED.txt"
    if failed.exists() or failed.is_symlink():
        raise _fail("run is marked failed by FAILED.txt")
    protocol_path = root / PROTOCOL_REL
    if not protocol_path.is_file() or protocol_path.is_symlink():
        raise _fail(f"missing protocol: {PROTOCOL_REL}")
    protocol_bytes = protocol_path.read_bytes()
    protocol_sha = _sha256(protocol_bytes)

    study_path = _require_regular(run / "study.json", run, "study.json")
    try:
        study_bytes = study_path.read_bytes()
    except OSError as exc:
        raise _fail(f"cannot read study.json: {exc}") from exc
    study = _strict_json(study_bytes, "study.json")
    if not isinstance(study, dict):
        raise _fail("study.json must be an object")
    _scan_no_absolute_paths(study, "study.json")

    if study.get("schema") != SCHEMA:
        raise _fail(f"unsupported study schema: {study.get('schema')!r}")
    run_id = study.get("run_id")
    if type(run_id) is not str or _RUN_ID_RE.match(run_id) is None:
        raise _fail("run_id must be a 32-character lowercase hex UUID")
    started = _check_utc(study.get("started_utc"), "started_utc")
    finished = _check_utc(study.get("finished_utc"), "finished_utc")
    if started > finished:
        raise _fail("finished_utc precedes started_utc")
    if _check_hex(study.get("protocol_sha256"), "protocol_sha256") != protocol_sha:
        raise _fail("protocol_sha256 does not match docs/PRISM-003_D1.md")
    _validate_sources(study.get("sources"), root)
    _validate_versions(study.get("versions"))
    detector_calls = study.get("detector_calls")
    if not _is_int(detector_calls) or detector_calls != DETECTOR_CALLS:
        raise _fail("detector_calls must be 42")
    cases = study.get("cases")
    if not isinstance(cases, list):
        raise _fail("cases must be a list")
    if len(cases) != NAMED_CASES:
        raise _fail(f"expected 14 cases; got {len(cases)}")

    raw = run / "raw"
    records = []
    for expected_index, (expected_layout, expected_condition) in enumerate(FROZEN_CASES):
        case = cases[expected_index]
        if not isinstance(case, dict):
            raise _fail(f"case {expected_index} must be an object")
        if not _is_int(case.get("index")) or case["index"] != expected_index:
            raise _fail(f"case index mismatch at position {expected_index}")
        if not _is_int(case.get("layout")) or case["layout"] != expected_layout:
            raise _fail(f"layout mismatch for case {expected_index}")
        if type(case.get("condition")) is not str or case["condition"] != expected_condition:
            raise _fail(f"condition mismatch for case {expected_index}")
        rows = case.get("rows")
        if not isinstance(rows, dict) or set(rows) != set(POLICIES):
            raise _fail(f"case {expected_index} rows must contain exactly the nine protocol policies")

        case_dir = raw / f"{expected_index:02d}"
        for view_name in ("base", "left", "right"):
            frame_path = _require_regular(
                case_dir / f"{view_name}.bin",
                run,
                f"raw/{expected_index:02d}/{view_name}.bin",
            )
            try:
                size = frame_path.stat().st_size
            except OSError as exc:
                raise _fail(f"cannot stat raw frame in case {expected_index}") from exc
            if size != FRAME_BYTES:
                raise _fail(f"unexpected frame size in case {expected_index} {view_name}")
            _frame_header(frame_path)

        row_meta = {}
        for policy in POLICIES:
            row = rows[policy]
            if not isinstance(row, dict):
                raise _fail(f"row {policy} in case {expected_index} must be an object")
            decision = row.get("decision")
            if decision not in ("GO", "HOLD"):
                raise _fail(f"invalid decision for case {expected_index} {policy}")
            if "view" not in row:
                raise _fail(f"missing view field for case {expected_index} {policy}")
            view = row["view"]
            if view not in ALLOWED_VIEWS[policy]:
                raise _fail(f"view not allowed for case {expected_index} {policy}")
            trace_sha = _check_hex(
                row.get("trace_sha256"),
                f"trace_sha256 for case {expected_index} {policy}",
            )
            row_meta[policy] = (decision, view, trace_sha)
        base_decision = row_meta["unchanged"][0]
        for policy in POLICIES:
            decision, view, _ = row_meta[policy]
            if policy == "hold" and decision != "HOLD":
                raise _fail(f"hold must decide HOLD in case {expected_index}")
            if base_decision == "HOLD":
                if decision != "HOLD":
                    raise _fail(
                        f"policy {policy} does not preserve base HOLD in case {expected_index}"
                    )
                if view is not None:
                    raise _fail(
                        f"policy {policy} requests a view on base HOLD in case {expected_index}"
                    )
            elif policy in FIXED_VIEW and view != FIXED_VIEW[policy]:
                raise _fail(
                    f"{policy} must request {FIXED_VIEW[policy]} on base GO in case {expected_index}"
                )
        for policy in POLICIES:
            decision, view, trace_sha = row_meta[policy]
            label = f"raw/{expected_index:02d}/{policy}/trace.json"
            trace_path = _require_regular(case_dir / policy / "trace.json", run, label)
            try:
                trace_size = trace_path.stat().st_size
                if trace_size < 1 or trace_size > TRACE_MAX_BYTES:
                    raise _fail(f"unexpected trace size in case {expected_index} {policy}")
                trace_bytes = trace_path.read_bytes()
            except OSError as exc:
                raise _fail(f"cannot read trace in case {expected_index} {policy}") from exc
            if len(trace_bytes) != trace_size:
                raise _fail(f"trace size changed while reading case {expected_index} {policy}")
            if _sha256(trace_bytes) != trace_sha:
                raise _fail(f"trace hash mismatch for case {expected_index} {policy}")
            trace = _validate_trace(
                _strict_json(trace_bytes, f"trace {expected_index} {policy}"),
                f"case {expected_index} {policy}",
            )
            normal = [float(value) for value in trace["normal_n"]]
            other_n = [float(value) for value in trace["other_normal_n"]]
            x_m = [float(value) for value in trace["x_m"]]
            indices = [i for i, value in enumerate(normal) if value > CONTACT_THRESHOLD_N]
            target_contact = bool(indices)
            other_contact = bool(trace["other_contacts"] or any(value > 0.0 for value in other_n))
            final_x = x_m[-1]
            success = bool(
                decision == "GO"
                and abs(final_x - GOAL_X_M) <= GOAL_TOL_M
                and not target_contact
                and not other_contact
            )
            records.append(
                {
                    "index": expected_index,
                    "layout": expected_layout,
                    "condition": expected_condition,
                    "policy": policy,
                    "decision": decision,
                    "view": view,
                    "trace_sha256": trace_sha,
                    "target_contact": target_contact,
                    "first_force_index": indices[0] if indices else None,
                    "first_force_time_s": indices[0] * FORCE_DT_S if indices else None,
                    "peak_target_normal_n": max(normal),
                    "other_contact": other_contact,
                    "other_contact_count": len(trace["other_contacts"]),
                    "peak_other_normal_n": max(other_n),
                    "final_x_m": final_x,
                    "goal_error_m": abs(final_x - GOAL_X_M),
                    "success": success,
                    "false_stop": bool(
                        decision == "HOLD" and not expected_condition.startswith("on_")
                    ),
                    "extra_view": view is not None,
                }
            )
    return study, study_bytes, protocol_bytes, records


def _rate(num: int, den: int) -> str:
    return "N/A" if den == 0 else f"{num / den:.4f}"


def _summaries(records: list[dict]):
    by_policy = {
        policy: [row for row in records if row["policy"] == policy]
        for policy in POLICIES
    }
    by_index = {
        (row["index"], row["policy"]): row for row in records
    }
    summary = {}
    for policy in POLICIES:
        rows = by_policy[policy]
        go_rows = [row for row in rows if row["decision"] == "GO"]
        contact_go = sum(1 for row in go_rows if row["target_contact"])
        go = len(go_rows)
        summary[policy] = {
            "n": len(rows),
            "go": go,
            "hold": len(rows) - go,
            "target_contacts": sum(1 for row in rows if row["target_contact"]),
            "successes": sum(1 for row in rows if row["success"]),
            "other_contacts": sum(1 for row in rows if row["other_contact"]),
            "false_stops": sum(1 for row in rows if row["false_stop"]),
            "false_stops_den": sum(1 for row in rows if not row["condition"].startswith("on_")),
            "extra_views": sum(1 for row in rows if row["extra_view"]),
            "contact_given_go_num": contact_go,
            "contact_given_go_den": go,
            "max_peak_target_force_n": max(
                (row["peak_target_normal_n"] for row in rows), default=0.0
            ),
        }

    paired = {}
    baseline = {
        row["index"]: row for row in by_policy["unchanged"]
    }
    for policy in POLICIES:
        entry = {
            "extra_stops": 0,
            "removed_stops": 0,
            "avoided_contacts": 0,
            "added_contacts": 0,
            "gained_successes": 0,
            "lost_successes": 0,
            "recovered_successes": 0,
        }
        for row in by_policy[policy]:
            base = baseline[row["index"]]
            if base["decision"] == "GO" and row["decision"] == "HOLD":
                entry["extra_stops"] += 1
            if base["decision"] == "HOLD" and row["decision"] == "GO":
                entry["removed_stops"] += 1
            if base["target_contact"] and not row["target_contact"]:
                entry["avoided_contacts"] += 1
            if not base["target_contact"] and row["target_contact"]:
                entry["added_contacts"] += 1
            if not base["success"] and row["success"]:
                entry["gained_successes"] += 1
            if base["success"] and not row["success"]:
                entry["lost_successes"] += 1
            if base["target_contact"] and row["decision"] == "GO" and row["success"]:
                entry["recovered_successes"] += 1
        paired[policy] = entry

    def pair_check(policy_a: str, policy_b: str) -> dict:
        request_diff = []
        decision_diff = []
        outcome_diff = []
        for index in range(NAMED_CASES):
            row_a = by_index[index, policy_a]
            row_b = by_index[index, policy_b]
            if row_a["view"] != row_b["view"]:
                request_diff.append(index)
            if row_a["decision"] != row_b["decision"]:
                decision_diff.append(index)
            if (
                row_a["target_contact"],
                row_a["other_contact"],
                row_a["success"],
                row_a["peak_target_normal_n"],
                row_a["final_x_m"],
            ) != (
                row_b["target_contact"],
                row_b["other_contact"],
                row_b["success"],
                row_b["peak_target_normal_n"],
                row_b["final_x_m"],
            ):
                outcome_diff.append(index)
        differing = sorted(set(request_diff) | set(decision_diff) | set(outcome_diff))
        return {
            "a": policy_a,
            "b": policy_b,
            "identical_cases": NAMED_CASES - len(differing),
            "request_diff": request_diff,
            "decision_diff": decision_diff,
            "outcome_diff": outcome_diff,
            "differing_cases": differing,
        }

    checks = {
        "path_vs_conflict": pair_check("path_visibility_left", "conflict_left"),
        "fixed_sides": pair_check("fixed_left", "fixed_right"),
        "guard_vs_conflict_ranked": pair_check("guard", "conflict_ranked"),
    }
    return summary, paired, checks, by_index


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    word = singular if count == 1 else (plural or singular + "s")
    return f"{count} {word}"


def _key_finding(summary: dict, paired: dict) -> str:
    unchanged = summary["unchanged"]
    guard = summary["guard"]
    diff = paired["guard"]
    return (
        f"On the same {NAMED_CASES} known development cases, unchanged made "
        f"{unchanged['target_contacts']}/{NAMED_CASES} target contacts with "
        f"{unchanged['successes']}/{NAMED_CASES} successful traversals "
        f"(GO {unchanged['go']}/{NAMED_CASES}). "
        f"Guard made {guard['target_contacts']}/{NAMED_CASES} target contacts with "
        f"{guard['successes']}/{NAMED_CASES} successes "
        f"(GO {guard['go']}/{NAMED_CASES}, using {guard['extra_views']}/{NAMED_CASES} extra views). "
        f"Against unchanged: {_plural(diff['avoided_contacts'], 'avoided contact')}, "
        f"{_plural(diff['added_contacts'], 'added contact')}, "
        f"{_plural(diff['gained_successes'], 'gained success', 'gained successes')}, "
        f"{_plural(diff['lost_successes'], 'lost success', 'lost successes')}, "
        f"{_plural(diff['extra_stops'], 'extra stop')}, and "
        f"{_plural(diff['recovered_successes'], 'recovered success', 'recovered successes')}. "
        f"Stops are counted separately from recovery."
    )


def _pair_text(check: dict) -> str:
    a = LABELS[check["a"]]
    b = LABELS[check["b"]]
    if check["identical_cases"] == NAMED_CASES:
        return (
            f"{a} and {b} were identical on all {NAMED_CASES} cases for requests, "
            f"decisions and outcomes."
        )
    cases = ", ".join(f"#{index:02d}" for index in check["differing_cases"])
    return (
        f"{a} and {b} were identical for requests, decisions and outcomes on "
        f"{check['identical_cases']}/{NAMED_CASES} cases. Differences: "
        f"requests on {len(check['request_diff'])} case(s), decisions on "
        f"{len(check['decision_diff'])} case(s), outcomes on "
        f"{len(check['outcome_diff'])} case(s) ({cases})."
    )


def _summary_csv(summary: dict, paired: dict) -> bytes:
    columns = (
        "policy", "n", "go", "go_rate", "hold", "hold_rate",
        "target_contacts", "target_contact_rate", "successes", "success_rate",
        "other_contacts", "other_contact_rate", "false_stops", "false_stops_den",
        "false_stop_rate", "extra_views", "extra_view_rate",
        "contact_given_go_num", "contact_given_go_den", "contact_given_go_rate",
        "extra_stops_vs_unchanged", "removed_stops_vs_unchanged",
        "avoided_contacts_vs_unchanged", "added_contacts_vs_unchanged",
        "gained_successes_vs_unchanged", "lost_successes_vs_unchanged",
        "recovered_successes_vs_unchanged", "max_peak_target_force_n",
    )
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for policy in POLICIES:
        entry = summary[policy]
        diff = paired[policy]
        n = entry["n"]
        writer.writerow(
            (
                policy,
                n,
                entry["go"],
                _rate(entry["go"], n),
                entry["hold"],
                _rate(entry["hold"], n),
                entry["target_contacts"],
                _rate(entry["target_contacts"], n),
                entry["successes"],
                _rate(entry["successes"], n),
                entry["other_contacts"],
                _rate(entry["other_contacts"], n),
                entry["false_stops"],
                entry["false_stops_den"],
                _rate(entry["false_stops"], entry["false_stops_den"]),
                entry["extra_views"],
                _rate(entry["extra_views"], n),
                entry["contact_given_go_num"],
                entry["contact_given_go_den"],
                _rate(entry["contact_given_go_num"], entry["contact_given_go_den"]),
                diff["extra_stops"],
                diff["removed_stops"],
                diff["avoided_contacts"],
                diff["added_contacts"],
                diff["gained_successes"],
                diff["lost_successes"],
                diff["recovered_successes"],
                entry["max_peak_target_force_n"],
            )
        )
    return buffer.getvalue().encode("utf-8")


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def _cases_csv(records: list[dict]) -> bytes:
    columns = (
        "case_index", "layout", "condition", "policy", "decision", "view",
        "extra_view", "target_contact", "peak_target_normal_n", "other_contact",
        "other_contact_count", "peak_other_normal_n", "success", "false_stop",
        "final_x_m", "goal_error_m", "first_force_index", "first_force_time_s",
        "trace_sha256",
    )
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in records:
        first_index = row["first_force_index"]
        writer.writerow(
            (
                row["index"],
                row["layout"],
                row["condition"],
                row["policy"],
                row["decision"],
                "" if row["view"] is None else row["view"],
                _bool_text(row["extra_view"]),
                _bool_text(row["target_contact"]),
                row["peak_target_normal_n"],
                _bool_text(row["other_contact"]),
                row["other_contact_count"],
                row["peak_other_normal_n"],
                _bool_text(row["success"]),
                _bool_text(row["false_stop"]),
                row["final_x_m"],
                row["goal_error_m"],
                "" if first_index is None else first_index,
                "" if row["first_force_time_s"] is None else row["first_force_time_s"],
                row["trace_sha256"],
            )
        )
    return buffer.getvalue().encode("utf-8")


def _svg_escape(value: object) -> str:
    return xml_escape(str(value), {'"': "&quot;", "'": "&apos;"})


def _comparison_svg(summary: dict, paired: dict) -> str:
    width, height = 1120, 670
    left, right, top, bottom = 64, 1084, 116, 532
    plot_h = bottom - top
    max_value = NAMED_CASES
    metrics = (
        ("target_contacts", "Target contacts", "#a33a32"),
        ("successes", "Successful traversals", "#0f5c5c"),
        ("go", "GO coverage", "#467b78"),
        ("extra_views", "Extra views", "#8a8478"),
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        f'aria-labelledby="d1-svg-title d1-svg-desc">',
        '<title id="d1-svg-title">PRISM D1 full-view development simulation: policy comparison</title>',
        '<desc id="d1-svg-desc">Grouped bar chart of target contacts, successful traversals, '
        'GO coverage and extra views for nine policies over 14 known development cases. '
        'Exploratory simulation only; counts are matched cases, not independent trials.</desc>',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#fffdf9"/>',
        '<text x="48" y="40" font-family="Arial, Helvetica, sans-serif" font-size="23" '
        'font-weight="700" fill="#1c2327">PRISM D1: full-view policy comparison</text>',
        '<text x="48" y="63" font-family="Arial, Helvetica, sans-serif" font-size="13" '
        'fill="#5a646b">Exploratory development simulation &#183; 14 known cases from two '
        'mirrored layouts &#183; 126 policy executions &#183; 42 actual detector calls</text>',
    ]
    legend_x = (64, 266, 478, 664)
    for x, (_, label, color) in zip(legend_x, metrics):
        parts.append(
            f'<rect x="{x}" y="84" width="14" height="14" rx="2" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{x + 20}" y="96" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="13" fill="#1c2327">{_svg_escape(label)}</text>'
        )
    parts.append(
        f'<text x="22" y="{(top + bottom) // 2}" font-family="Arial, Helvetica, sans-serif" '
        f'font-size="13" fill="#5a646b" text-anchor="middle" '
        f'transform="rotate(-90 22 {(top + bottom) // 2})">Number of cases (n = 14)</text>'
    )
    for tick in range(0, max_value + 1, 2):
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
    bar_w, bar_gap = 18, 4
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
            f'{_svg_escape(line1)}</text>'
        )
        if line2:
            parts.append(
                f'<text x="{center:.1f}" y="{bottom + 39}" '
                f'font-family="Arial, Helvetica, sans-serif" font-size="11" '
                f'fill="#5a646b" text-anchor="middle">{_svg_escape(line2)}</text>'
            )
    unchanged = summary["unchanged"]
    guard = summary["guard"]
    hold = summary["hold"]
    hold_cgg = (
        "N/A"
        if hold["contact_given_go_den"] == 0
        else f"{hold['contact_given_go_num']}/{hold['contact_given_go_den']}"
    )
    notes = (
        "Counts are matched cases out of 14, not independent trials. HOLD is abstention, not success; "
        "extra views are logical side-frame requests.",
        f"Unchanged → Guard: target contacts {unchanged['target_contacts']}/14 → "
        f"{guard['target_contacts']}/14; successful traversals {unchanged['successes']}/14 → "
        f"{guard['successes']}/14; GO {unchanged['go']}/14 → {guard['go']}/14. "
        f"Extra stops vs unchanged {paired['guard']['extra_stops']}, recovered "
        f"{paired['guard']['recovered_successes']}.",
        f"Always HOLD: GO {hold['go']}/14; contact given GO {hold_cgg}; "
        f"false stops {hold['false_stops']}/{hold['false_stops_den']}.",
    )
    for index, note in enumerate(notes):
        parts.append(
            f'<text x="48" y="{592 + index * 18}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="11.5" fill="#5a646b">{_svg_escape(note)}</text>'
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
            f'<td>{entry["extra_views"]}/{entry["n"]}</td>'
            f'<td>{cgg}</td>'
            "</tr>"
        )
    return rows


def _paired_table_rows(summary: dict, paired: dict) -> list[str]:
    rows = []
    for policy in POLICIES:
        diff = paired[policy]
        rows.append(
            "<tr>"
            f'<th scope="row">{html.escape(LABELS[policy])}</th>'
            f'<td>{diff["extra_stops"]}</td>'
            f'<td>{diff["removed_stops"]}</td>'
            f'<td>{diff["avoided_contacts"]}</td>'
            f'<td class="{"bad" if diff["added_contacts"] else ""}">{diff["added_contacts"]}</td>'
            f'<td>{diff["gained_successes"]}</td>'
            f'<td class="{"bad" if diff["lost_successes"] else ""}">{diff["lost_successes"]}</td>'
            f'<td>{diff["recovered_successes"]}</td>'
            "</tr>"
        )
    return rows


def _case_outcomes_html(by_index: dict) -> str:
    blocks = []
    for index in range(NAMED_CASES):
        first = by_index[index, POLICIES[0]]
        contacts = sum(
            1 for policy in POLICIES if by_index[index, policy]["target_contact"]
        )
        successes = sum(1 for policy in POLICIES if by_index[index, policy]["success"])
        rows = []
        for policy in POLICIES:
            row = by_index[index, policy]
            view = "—" if row["view"] is None else row["view"].capitalize()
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
                f'<td class="{"bad" if row["other_contact"] else ""}>'
                f'{yes_no(row["other_contact"])}</td>'
                f'<td>{yes_no(row["success"])}</td>'
                f'<td>{yes_no(row["false_stop"])}</td>'
                f'<td class="num">{row["final_x_m"]:.4f} m</td>'
                "</tr>"
            )
        blocks.append(
            '<details class="case">'
            f'<summary><span class="case-id">#{index:02d}</span> layout {first["layout"]} '
            f'&#183; {html.escape(first["condition"])} '
            f'<span class="case-meta">{contacts}/9 contacted &#183; {successes}/9 succeeded</span>'
            "</summary>"
            '<div class="table-wrap"><table class="case-table">'
            "<thead><tr><th>Policy</th><th>Decision</th><th>View</th><th>Target contact</th>"
            "<th>Peak target force</th><th>Other contact</th><th>Success</th>"
            "<th>False stop</th><th>Final x</th></tr></thead>"
            f'<tbody>{"".join(rows)}</tbody></table></div>'
            "</details>"
        )
    return "\n".join(blocks)


def _index_html(study: dict, summary: dict, paired: dict, checks: dict, by_index: dict, svg: str) -> bytes:
    finding = _key_finding(summary, paired)
    summary_rows = "\n".join(_summary_table_rows(summary))
    paired_rows = "\n".join(_paired_table_rows(summary, paired))
    check_items = "".join(
        f"<li>{html.escape(_pair_text(checks[key]))}</li>"
        for key in ("path_vs_conflict", "fixed_sides", "guard_vs_conflict_ranked")
    )
    case_blocks = _case_outcomes_html(by_index)
    hold = summary["hold"]
    hold_cgg = (
        "N/A"
        if hold["contact_given_go_den"] == 0
        else f"{hold['contact_given_go_num']}/{hold['contact_given_go_den']}"
    )
    total_rows = len(POLICIES) * NAMED_CASES
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="PRISM D1 exploratory development-simulation comparison of nine full-view policies over 14 known cases.">
<title>PRISM &#183; D1 full-view development comparison</title>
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
  --accent-soft: #e8f0ef;
  --anomaly: #a33a32;
  --serif: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, "Times New Roman", serif;
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
}}
* {{ box-sizing: border-box; }}
html {{ color-scheme: light; -webkit-text-size-adjust: 100%; }}
body {{ margin: 0; background: var(--bg); color: var(--body); font-family: var(--sans); font-size: 15px; line-height: 1.5; overflow-wrap: break-word; }}
[hidden] {{ display: none !important; }}
h1, h2, h3 {{ margin: 0; line-height: 1.18; color: var(--ink); }}
p {{ margin: 0; }}
a {{ color: var(--accent); }}
:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
.skip {{ position: absolute; left: -9999px; top: 0; background: var(--ink); color: #fff; padding: 8px 12px; z-index: 20; }}
.skip:focus {{ left: 12px; top: 12px; }}
.masthead {{ max-width: 1040px; margin: 0 auto; padding: 14px 20px 0; }}
.masthead-row {{ display: flex; align-items: center; justify-content: space-between; gap: 8px 16px; flex-wrap: wrap; padding-bottom: 10px; border-bottom: 1px solid var(--line); }}
.brand {{ display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; min-width: 0; }}
.brand-mark {{ font-weight: 800; letter-spacing: 0.15em; font-size: 0.82rem; color: var(--ink); }}
.brand-sub {{ color: var(--muted); font-size: 0.78rem; }}
.sim-badge {{ display: inline-block; border: 1px solid var(--line-strong); border-radius: 999px; background: var(--surface); color: var(--body); font-size: 0.7rem; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; padding: 3px 10px; white-space: nowrap; }}
.wrap {{ width: 100%; max-width: 1040px; margin: 0 auto; padding: 0 20px 40px; }}
.summary {{ padding: 24px 0 4px; }}
.kicker {{ color: var(--accent); font-size: 0.72rem; font-weight: 700; letter-spacing: 0.07em; text-transform: uppercase; margin-bottom: 8px; }}
h1 {{ font-family: var(--serif); font-weight: 700; font-size: clamp(1.7rem, 4.6vw, 2.45rem); letter-spacing: -0.01em; max-width: 780px; }}
.finding {{ font-size: 1.04rem; line-height: 1.58; color: var(--ink); max-width: 850px; margin-top: 12px; }}
.qualifier {{ color: var(--muted); font-size: 0.82rem; max-width: 850px; margin-top: 10px; }}
.section {{ margin-top: 26px; }}
.section-head {{ display: flex; align-items: baseline; justify-content: space-between; gap: 4px 16px; flex-wrap: wrap; margin-bottom: 8px; }}
h2 {{ font-family: var(--serif); font-size: 1.38rem; }}
.section-note {{ color: var(--muted); font-size: 0.8rem; max-width: 620px; }}
.table-wrap {{ max-width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
caption {{ text-align: left; }}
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
.table-note {{ color: var(--muted); font-size: 0.78rem; margin-top: 8px; max-width: 850px; }}
details.panel {{ background: var(--surface); border: 1px solid var(--line); border-radius: 6px; margin-top: 12px; padding: 0 16px; }}
details.panel > summary {{ cursor: pointer; font-weight: 700; color: var(--ink); padding: 12px 0; list-style-position: inside; }}
details.panel[open] > summary {{ border-bottom: 1px solid var(--line); margin-bottom: 12px; }}
details.panel > :last-child {{ margin-bottom: 14px; }}
details.case {{ border-top: 1px solid var(--line); padding: 0; }}
details.case:first-child {{ border-top: 0; }}
details.case > summary {{ cursor: pointer; padding: 9px 0; font-size: 0.86rem; color: var(--ink); }}
.case-id {{ font-family: var(--mono); font-weight: 700; color: var(--accent); margin-right: 4px; }}
.case-meta {{ color: var(--muted); font-size: 0.76rem; display: block; margin-top: 1px; }}
.case-table {{ font-size: 0.8rem; margin-bottom: 8px; }}
.case-table tbody th, .case-table tbody td {{ padding: 6px 8px 6px 0; }}
.case-table tbody th {{ font-weight: 600; white-space: nowrap; }}
ul.checks {{ margin: 0; padding-left: 18px; }}
ul.checks li + li {{ margin-top: 6px; }}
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
  details.panel {{ padding: 0 12px; }}
}}
@media print {{
  body {{ background: #fff; }}
  details.panel, details.case {{ break-inside: avoid; }}
  .links {{ display: none; }}
}}
</style>
</head>
<body>
<a class="skip" href="#comparison">Skip to comparison</a>
<header class="masthead">
  <div class="masthead-row">
    <div class="brand"><span class="brand-mark">PRISM</span><span class="brand-sub">D1 full-view development comparison</span></div>
    <span class="sim-badge">Exploratory simulation</span>
  </div>
</header>
<main class="wrap">
  <section class="summary">
    <p class="kicker">D1 development study &#183; 14 known cases &#183; {total_rows} policy executions &#183; 42 actual detector calls</p>
    <h1>What changed when both cameras were available?</h1>
    <p class="finding">{html.escape(finding)}</p>
    <p class="qualifier">{html.escape(NOTES["hold"]).capitalize()} is abstention, not success. Two known mirrored layouts only: exploratory development simulation, matched cases not independent trials; no held-out, generalization, causal-attribution, significance or real-robot safety claim. Cost: 42 actual detector calls (base, left and right per case); extra views are logical policy side-frame requests.</p>
  </section>
  <section class="section" id="comparison">
    <div class="section-head">
      <h2>Policy comparison</h2>
      <p class="section-note">Counts with denominators. False stops use the 8 clear-route cases; contact given GO is N/A without GO.</p>
    </div>
    <div class="table-wrap" role="region" aria-label="Policy comparison table" tabindex="0">
      <table class="compare-table">
        <thead><tr><th scope="col">Policy</th><th scope="col">GO</th><th scope="col">HOLD</th><th scope="col">Successes</th><th scope="col">Target contacts</th><th scope="col">Other contacts</th><th scope="col">False stops</th><th scope="col">Extra views</th><th scope="col">Contact given GO</th></tr></thead>
        <tbody>
{summary_rows}
        </tbody>
      </table>
    </div>
    <p class="table-note">HOLD is never success or recovery. All ties and worse results are retained; no ranking by a single metric. Run ID <span class="mono">{html.escape(study["run_id"])}</span>.</p>
  </section>
  <details class="panel">
    <summary>Changes against unchanged on the same 14 cases</summary>
    <div class="table-wrap" role="region" aria-label="Paired changes table" tabindex="0">
      <table>
        <thead><tr><th scope="col">Policy</th><th scope="col">Extra stops</th><th scope="col">Stops removed</th><th scope="col">Avoided contacts</th><th scope="col">Added contacts</th><th scope="col">Gained successes</th><th scope="col">Lost successes</th><th scope="col">Recovered successes</th></tr></thead>
        <tbody>
{paired_rows}
        </tbody>
      </table>
    </div>
    <p class="table-note">Paired by case against unchanged. Extra stops are GO&#8594;HOLD; recovered successes require unchanged target contact, then GO and a contact-free goal-reaching result. HOLD is not recovery.</p>
  </details>
  <details class="panel">
    <summary>Pairwise checks and ties</summary>
    <ul class="checks">{check_items}</ul>
    <p class="table-note">Requests compare the requested side (none, left or right); outcomes compare target contact, other contact, success, peak target force and final position.</p>
  </details>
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
        <li>One serial prospective development run on the two known mirrored layouts in frozen protocol order: 7 conditions &#215; 2 layouts = 14 cases, 126 policy executions of 1,500 steps at 2 ms each, and 42 actual local CPU detector calls.</li>
        <li>Protocol metrics are recomputed from stored traces: target contact = any target normal force &gt; 1e-6 N; other contact = any other-contact record or positive other normal force; success = GO reaching 0.22 m &#177; 0.002 m with neither contact; false stop = HOLD on absent_* or off_clear; extra views are logical pre-execution requests; contact given GO is undefined (N/A) when GO = 0.</li>
        <li>Before export the builder verified schema, protocol digest, source digests, versions, 42 detector calls, frozen case order, all nine policy rows per case, allowed decisions and views, frame sizes and PRISM-RGB1 headers, trace SHA-256 hashes, trace sizes, lengths and finite numerics. Raw logs stay local and are not included.</li>
        <li>Limits: exploratory simulation on known geometry only. No held-out cases, tuning, generalization, novelty, significance, causal attribution or real-world safety claim. Frames and policy rows share 14 cases and are not independent trials. Logical extra views are not separate inference timings. Always HOLD contact given GO is {html.escape(hold_cgg)}.</li>
      </ul>
    </div>
  </details>
  <section class="section exports">
    <h2>Portable exports</h2>
    <div class="links">
      <a href="report.md">report.md</a>
      <a href="summary.csv">summary.csv</a>
      <a href="cases.csv">cases.csv</a>
      <a href="protocol.md">protocol.md</a>
      <a href="study.json">study.json</a>
      <a href="comparison.svg">comparison.svg</a>
      <a href="SHA256SUMS">SHA256SUMS</a>
    </div>
    <p class="foot">PRISM-TASK-0059 &#183; offline report built from verified local evidence. No external dependencies, scripts, logs or local paths are included.</p>
  </section>
</main>
</body>
</html>
"""
    return doc.encode("utf-8")


def _report_md(study: dict, summary: dict, paired: dict, checks: dict) -> bytes:
    finding = _key_finding(summary, paired)
    lines = [
        "# PRISM-003 D1 full-view development comparison",
        "",
        "**Exploratory development simulation.** Two known mirrored layouts, 14 cases, 126 policy "
        "executions, 42 actual detector calls. Not held-out; no tuning, generalization, "
        "significance, causal-attribution or real-world safety claim.",
        "",
        f"Run ID: `{study['run_id']}`",
        "",
        "## Key finding",
        "",
        finding,
        "",
        "## Policy comparison",
        "",
        "| Policy | GO | HOLD | Successes | Target contacts | Other contacts | False stops | Extra views | Contact given GO |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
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
            f"{entry['extra_views']}/{entry['n']} | {cgg} |"
        )
    lines.extend(
        [
            "",
            "Counts are matched cases out of 14; false-stop denominator is the 8 clear-route cases "
            "(absent_* or off_clear). HOLD is abstention, not success. Contact given GO is N/A when "
            "GO = 0. All ties and worse results are retained; no single-metric ranking.",
            "",
            "## Changes against unchanged on the same cases",
            "",
            "| Policy | Extra stops | Stops removed | Avoided contacts | Added contacts | Gained successes | Lost successes | Recovered successes |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for policy in POLICIES:
        diff = paired[policy]
        lines.append(
            f"| {LABELS[policy]} | {diff['extra_stops']} | {diff['removed_stops']} | "
            f"{diff['avoided_contacts']} | {diff['added_contacts']} | "
            f"{diff['gained_successes']} | {diff['lost_successes']} | "
            f"{diff['recovered_successes']} |"
        )
    lines.extend(
        [
            "",
            "Extra stops are GO to HOLD. Recovered successes require unchanged target contact, then "
            "GO and a contact-free goal-reaching result; stops are counted separately from recovery.",
            "",
            "## Pairwise checks",
            "",
            f"- Path visibility vs conflict-left: {_pair_text(checks['path_vs_conflict'])}",
            f"- Fixed left vs fixed right: {_pair_text(checks['fixed_sides'])}",
            f"- Guard vs conflict-ranked: {_pair_text(checks['guard_vs_conflict_ranked'])}",
            "",
            "## Case outcomes",
            "",
            "All 126 case-policy rows are in `cases.csv` (decision, requested side, target contact, "
            "peak target force, other contact, success, false stop, final position, trace SHA-256). "
            "`index.html` shows the same outcomes grouped by case in expandable sections.",
            "",
            "## Method, costs and verification",
            "",
            "- Protocol: `protocol.md` (raw copy of docs/PRISM-003_D1.md).",
            "- One serial prospective development run on the two known layouts in frozen order "
            "(7 conditions x 2 layouts = 14 cases); 126 policy executions, each a fresh reset and "
            "1,500 steps at 2 ms; 42 actual local CPU detector calls (base, left, right per case).",
            "- Extra views in the summary are logical policy side-frame requests, not separate "
            "detector calls or measured timings.",
            "- Metrics recomputed from stored traces: target contact any target normal force "
            "> 1e-6 N; other contact any other-contact record or positive other normal force; "
            "success GO reaching 0.22 m +/- 0.002 m with neither contact; false stop HOLD on "
            "absent_* or off_clear; contact given GO undefined without GO.",
            "- Verified before export: schema, protocol digest, source digests, versions, "
            "detector_calls = 42, frozen case order, completeness of nine policy rows per case, "
            "decisions and allowed views, base/left/right PRISM-RGB1 sizes and headers, trace "
            "SHA-256 hashes, trace size/length/finite numerics. Raw logs remain local and are "
            "not included in portable outputs.",
            "",
            "## Limitations",
            "",
            "Exploratory development simulation only; two known layouts, shared 14 cases across "
            "policy rows and frames (not independent trials). No held-out data, tuning, novelty, "
            "significance, causal or real-robot claim. No safety guarantee. Logical requests are "
            "cost proxies, not measured inference latency. Single run on one host.",
            "",
        ]
    )
    return "\n".join(lines).encode("utf-8")


def _deterministic_zip(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(filename=name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.comment = b""
            info.extra = b""
            archive.writestr(info, entries[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return buffer.getvalue()


def build(run: Path) -> Path:
    """Verify one completed D1 run and export a new sibling results directory."""
    run_path = Path(run)
    study, study_bytes, protocol_bytes, records = _validate_and_load(run_path, ROOT)
    summary, paired, checks, by_index = _summaries(records)
    svg = _comparison_svg(summary, paired)
    files = {
        "index.html": _index_html(study, summary, paired, checks, by_index, svg),
        "summary.csv": _summary_csv(summary, paired),
        "cases.csv": _cases_csv(records),
        "report.md": _report_md(study, summary, paired, checks),
        "protocol.md": protocol_bytes,
        "study.json": study_bytes,
        "comparison.svg": (
            '<?xml version="1.0" encoding="UTF-8"?>\n' + svg + "\n"
        ).encode("utf-8"),
    }
    checksum_lines = [
        f"{_sha256(files[name])}  {name}" for name in sorted(CONTENT_FILES)
    ]
    files["SHA256SUMS"] = ("\n".join(checksum_lines) + "\n").encode("utf-8")
    files[ZIP_NAME] = _deterministic_zip(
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
