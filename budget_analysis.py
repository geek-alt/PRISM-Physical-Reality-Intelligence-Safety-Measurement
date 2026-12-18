"""PRISM-TASK-0068: PRISM-003 B1 equal-budget offline analysis producer.

Reads the completed local D2-01 and M2-01 archives (validated by unchanged
replication_report/challenge_report checks and the public path-visibility plan),
computes the exact B1 payload, writes private analysis.json, then lazily calls
budget_report.build(run, payload) to create run/results.

CLI (review sim CPython 3.12, -I -B -u):
    .venv-p0-review-sim/Scripts/python.exe -I -B -u budget_analysis.py --output <new directory>
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
for _path in (str(ROOT), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import challenge_report
import replication_report
import run_study
import study_report
from prism import guard_baselines

__all__ = ("BudgetAnalysisError", "main")

SCHEMA = "prism-b1-v1"
PROTOCOL_REL = "docs/PRISM-003_B1.md"
D2_RUN_REL = "artifacts/PRISM-D2-01"
M2_RUN_REL = "artifacts/PRISM-M2-01"
SSDLITE_STUDY_SHA256 = "ffc0f53effdedb180bac6a68770b85bac99f81b5929ac30917fa716f11aea90d"
FASTERRCNN_STUDY_SHA256 = "baf89b37965919aaa30ecd6f1341f32c7c1f9fa99c0ccdb15842413d37dd301e"
POLICIES = challenge_report.POLICIES
SOURCE_FILES = ("budget_analysis.py", "budget_report.py")
NAMED_CASES = challenge_report.NAMED_CASES
ELIGIBLE_GO = 19
REQUEST_BUDGET = 11
METRICS = (
    "go",
    "contact",
    "other",
    "success",
    "false_stop",
    "requests",
    "changed",
    "new_contact",
    "new_other",
    "lost",
    "gained",
    "avoided",
)
BIN_FIELDS = ("count",) + METRICS
OUTPUT_LIMIT_BYTES = 50_000_000
ANALYSIS_TIMEOUT_S = 600.0


class BudgetAnalysisError(Exception):
    """A B1 validation, evidence, source, destination or analysis error."""


def _fail(message: str) -> BudgetAnalysisError:
    return BudgetAnalysisError(message)


def _read_bytes(path: Path, root: Path, label: str) -> bytes:
    try:
        regular = study_report._require_regular(path, root, label)
        return regular.read_bytes()
    except study_report.StudyReportError as exc:
        raise BudgetAnalysisError(str(exc)) from None
    except OSError as exc:
        raise _fail(f"cannot read {label}: {exc}") from None


def _protocol_sha256(root: Path) -> str:
    return study_report._sha256(
        _read_bytes(root / PROTOCOL_REL, root, PROTOCOL_REL)
    )


def _source_digests(root: Path) -> dict:
    digests = {}
    for relative in SOURCE_FILES:
        digests[relative] = study_report._sha256(
            _read_bytes(root / relative, root, relative)
        )
    return digests


def _study_sha256(root: Path, relative_run: str) -> str:
    return study_report._sha256(
        _read_bytes(root / relative_run / "study.json", root, f"{relative_run}/study.json")
    )


def _case_evidence(model_key: str, records: list[dict]):
    by_index: dict[int, dict[str, dict]] = {}
    for row in records:
        index = row.get("index")
        policy = row.get("policy")
        if index not in range(NAMED_CASES) or policy not in POLICIES:
            raise _fail(f"{model_key}: unexpected evidence row")
        if policy in by_index.setdefault(index, {}):
            raise _fail(f"{model_key}: duplicate evidence for case {index} {policy}")
        by_index[index][policy] = row
    if set(by_index) != set(range(NAMED_CASES)):
        raise _fail(f"{model_key}: expected all 24 cases")

    evidence = []
    eligible = []
    requested_indices = []
    for index in range(NAMED_CASES):
        rows = by_index[index]
        if set(rows) != set(POLICIES):
            raise _fail(f"{model_key}: missing policy rows for case {index}")
        traces: dict[str, str] = {}
        for policy in POLICIES:
            row = rows[policy]
            decision = row.get("decision")
            if decision not in ("GO", "HOLD"):
                raise _fail(f"{model_key} case {index} {policy}: invalid decision")
            trace = row.get("trace_sha256")
            if decision in traces and traces[decision] != trace:
                raise _fail(
                    f"{model_key} case {index}: trace differs for same command {decision}"
                )
            traces[decision] = trace

        base = rows["unchanged"].get("decision")
        if base not in ("GO", "HOLD"):
            raise _fail(f"{model_key} case {index}: invalid base decision")
        requested = rows["conflict_left"].get("view") is not None
        if base == "HOLD":
            if requested:
                raise _fail(f"{model_key} case {index}: base HOLD cannot request a view")
            if rows["fixed_left"].get("decision") != "HOLD":
                raise _fail(f"{model_key} case {index}: base HOLD must remain HOLD")
            left = None
        else:
            if rows["fixed_left"].get("view") != "left":
                raise _fail(f"{model_key} case {index}: fixed_left must request left on base GO")
            left = rows["fixed_left"].get("decision")
            if left not in ("GO", "HOLD"):
                raise _fail(f"{model_key} case {index}: invalid fixed_left decision")

        combo = rows["fixed_left"] if requested else rows["unchanged"]
        for field in (
            "decision",
            "view",
            "trace_sha256",
            "target_contact",
            "other_contact",
            "success",
        ):
            if rows["conflict_left"].get(field) != combo.get(field):
                raise _fail(
                    f"{model_key} case {index}: conflict_left does not reproduce "
                    f"selected combination ({field})"
                )

        condition = rows["unchanged"].get("condition")
        if condition not in ("on_route", "off_route", "absent"):
            raise _fail(f"{model_key} case {index}: invalid condition")
        conflict = rows["conflict_left"]
        case = {
            "index": index,
            "base": base,
            "blocked": None,
            "requested": bool(requested),
            "left": left,
            "clear": condition in ("off_route", "absent"),
            "unchanged": {
                "contact": bool(rows["unchanged"]["target_contact"]),
                "other": bool(rows["unchanged"]["other_contact"]),
                "success": bool(rows["unchanged"]["success"]),
            },
            "fixed_left": {
                "contact": bool(rows["fixed_left"]["target_contact"]),
                "other": bool(rows["fixed_left"]["other_contact"]),
                "success": bool(rows["fixed_left"]["success"]),
            },
        }
        evidence.append(
            {
                "case": case,
                "conflict": {
                    "decision": conflict["decision"],
                    "contact": bool(conflict["target_contact"]),
                    "other": bool(conflict["other_contact"]),
                    "success": bool(conflict["success"]),
                },
            }
        )
        if base == "GO":
            eligible.append(index)
        if requested:
            requested_indices.append(index)

    if len(eligible) != ELIGIBLE_GO:
        raise _fail(f"{model_key}: expected {ELIGIBLE_GO} base GO cases; got {len(eligible)}")
    if len(requested_indices) != REQUEST_BUDGET:
        raise _fail(
            f"{model_key}: expected {REQUEST_BUDGET} conflict_left requests; "
            f"got {len(requested_indices)}"
        )
    return evidence, eligible, requested_indices


def _base_blocked(
    run_root: Path, model_key: str, index: int, base: str
) -> int | None:
    relative = f"raw/{index:02d}/base"
    frame = _read_bytes(run_root / f"{relative}.bin", run_root, f"{relative}.bin")
    if len(frame) != study_report.FRAME_BYTES or not frame.startswith(study_report.FRAME_HEADER):
        raise _fail(f"{model_key} case {index}: invalid base PRISM-RGB1 frame")
    out_bytes = _read_bytes(run_root / f"{relative}.out", run_root, f"{relative}.out")
    try:
        parsed = study_report._strict_json(
            out_bytes, f"{model_key} case {index} base detector output"
        )
    except study_report.StudyReportError as exc:
        raise BudgetAnalysisError(str(exc)) from None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("prediction"), dict):
        raise _fail(f"{model_key} case {index}: base detector output lacks prediction")
    try:
        plan = guard_baselines.plan("path_visibility_left", frame, parsed["prediction"])
    except Exception as exc:
        raise _fail(
            f"{model_key} case {index}: public baseline plan rejected base inputs: "
            f"{type(exc).__name__}: {exc}"
        ) from None
    if plan.get("policy") != "path_visibility_left" or plan.get("base") != base:
        raise _fail(
            f"{model_key} case {index}: public baseline base decision differs from evidence"
        )
    evidence = plan.get("evidence")
    blocked = evidence.get("blocked_count") if isinstance(evidence, dict) else None
    if type(blocked) is not int or not (0 <= blocked <= 441):
        raise _fail(f"{model_key} case {index}: invalid blocked_count from public plan")
    return None if base == "HOLD" else blocked


def _case_vectors(case: dict, conflict: dict):
    def vector(decision: str, outcome: dict, selected: bool) -> tuple[int, ...]:
        contact = bool(outcome["contact"])
        other = bool(outcome["other"])
        success = bool(outcome["success"])
        return (
            int(decision == "GO"),
            int(contact),
            int(other),
            int(success),
            int(decision == "HOLD" and case["clear"]),
            int(selected),
            int(decision != conflict["decision"]),
            int(contact and not conflict["contact"]),
            int(other and not conflict["other"]),
            int(conflict["success"] and not success),
            int(success and not conflict["success"]),
            int(conflict["contact"] and not contact),
        )

    unselected = vector(case["base"], case["unchanged"], False)
    if case["base"] == "GO":
        selected = vector(case["left"], case["fixed_left"], True)
    else:
        selected = unselected
    return unselected, selected


def _visibility_subsets(eligible: list[int], blocked: dict):
    values = sorted((blocked[index] for index in eligible), reverse=True)
    cutoff = values[REQUEST_BUDGET - 1]
    above = tuple(index for index in eligible if blocked[index] > cutoff)
    tied = tuple(index for index in eligible if blocked[index] == cutoff)
    need = REQUEST_BUDGET - len(above)
    if need < 1 or need > len(tied):
        raise _fail("invalid visibility cutoff")
    for combo in itertools.combinations(tied, need):
        yield above + combo


def _histogram(
    base_total: tuple[int, ...],
    deltas: dict[int, tuple[int, ...]],
    subsets,
) -> dict:
    hist: dict[tuple[int, ...], int] = {}
    size = len(METRICS)
    for subset in subsets:
        values = list(base_total)
        for index in subset:
            delta = deltas[index]
            for position in range(size):
                values[position] += delta[position]
        key = tuple(values)
        hist[key] = hist.get(key, 0) + 1
    if not hist:
        raise _fail("empty allocation histogram")
    return hist


def _bins(hist: dict) -> list[dict]:
    bins = []
    for key in sorted(hist):
        record = {"count": int(hist[key])}
        for name, value in zip(METRICS, key):
            record[name] = int(value)
        bins.append(record)
    return bins


def _strategies(
    model_key: str,
    cases: list[dict],
    evidence: list[dict],
    eligible: list[int],
    requested_indices: list[int],
) -> dict:
    blocked = {case["index"]: case["blocked"] for case in cases}
    unselected: dict[int, tuple[int, ...]] = {}
    selected: dict[int, tuple[int, ...]] = {}
    for entry in evidence:
        index = entry["case"]["index"]
        unselected[index], selected[index] = _case_vectors(
            entry["case"], entry["conflict"]
        )
    base_total = tuple(
        sum(unselected[index][position] for index in range(NAMED_CASES))
        for position in range(len(METRICS))
    )
    deltas = {
        index: tuple(
            selected[index][position] - unselected[index][position]
            for position in range(len(METRICS))
        )
        for index in eligible
    }
    hist_conflict = _histogram(base_total, deltas, (tuple(requested_indices),))
    reference_key, reference_count = next(iter(hist_conflict.items()))
    if reference_count != 1 or any(
        reference_key[METRICS.index(name)] != 0
        for name in ("changed", "new_contact", "new_other", "lost", "gained", "avoided")
    ):
        raise _fail(f"{model_key}: conflict_left failed to reproduce its reference")
    hist_visibility = _histogram(
        base_total, deltas, _visibility_subsets(eligible, blocked)
    )
    hist_uniform = _histogram(
        base_total, deltas, itertools.combinations(eligible, REQUEST_BUDGET)
    )
    return {
        "conflict_left": _bins(hist_conflict),
        "visibility": _bins(hist_visibility),
        "uniform": _bins(hist_uniform),
    }


def _build_model(
    model_key: str, run_root: Path, records: list[dict], study_sha: str
) -> dict:
    evidence, eligible, requested_indices = _case_evidence(model_key, records)
    for entry in evidence:
        case = entry["case"]
        case["blocked"] = _base_blocked(
            run_root, model_key, case["index"], case["base"]
        )
    cases = [entry["case"] for entry in evidence]
    return {
        "study_sha256": study_sha,
        "cases": cases,
        "strategies": _strategies(
            model_key, cases, evidence, eligible, requested_indices
        ),
    }


def _compute_payload(root: Path) -> dict:
    protocol_sha = _protocol_sha256(root)
    sources = _source_digests(root)
    try:
        validated = replication_report._validate_sources_and_evidence(
            root / M2_RUN_REL, root
        )
    except Exception as exc:
        raise _fail(f"archive validation failed: {exc}") from None
    ssdlite_sha = _study_sha256(root, D2_RUN_REL)
    faster_sha = _study_sha256(root, f"{M2_RUN_REL}/acquisition")
    if ssdlite_sha != SSDLITE_STUDY_SHA256:
        raise _fail("SSDLite study.json digest does not match the frozen pin")
    if faster_sha != FASTERRCNN_STUDY_SHA256:
        raise _fail("Faster R-CNN study.json digest does not match the frozen pin")
    models = {
        "ssdlite": _build_model(
            "ssdlite",
            root / D2_RUN_REL,
            validated["orig_records"],
            ssdlite_sha,
        ),
        "fasterrcnn": _build_model(
            "fasterrcnn",
            root / M2_RUN_REL / "acquisition",
            validated["new_records"],
            faster_sha,
        ),
    }
    if _protocol_sha256(root) != protocol_sha or _source_digests(root) != sources:
        raise _fail("B1 protocol or source files changed during analysis")
    payload = {
        "schema": SCHEMA,
        "protocol_sha256": protocol_sha,
        "sources": sources,
        "models": models,
    }
    try:
        study_report._scan_no_absolute_paths(payload, "analysis.json")
    except study_report.StudyReportError as exc:
        raise BudgetAnalysisError(str(exc)) from None
    return payload


def _write_exclusive(path: Path, data: bytes) -> None:
    if type(data) is not bytes:
        raise TypeError("export data must be built-in bytes")
    try:
        with path.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise _fail(f"cannot write {path.name}: {type(exc).__name__}") from None


def _load_report_builder(root: Path) -> Callable[[Path, dict], Path]:
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    import budget_report

    builder = getattr(budget_report, "build", None)
    if not callable(builder):
        raise _fail("budget_report.build is not callable")
    return builder


def _check_output_limit(destination: Path) -> None:
    total = 0
    for item in destination.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                continue
            if total > OUTPUT_LIMIT_BYTES:
                raise _fail("retained output exceeds the 50 MB budget")


def _execute(
    destination: Path,
    *,
    root: Path,
    report_build: Callable[[Path, dict], Path] | None = None,
) -> tuple[dict, Path]:
    started = time.monotonic()
    payload = _compute_payload(root)
    _write_exclusive(destination / "analysis.json", run_study._study_bytes(payload))
    builder = _load_report_builder(root) if report_build is None else report_build
    if not callable(builder):
        raise _fail("report builder is not callable")
    if time.monotonic() - started > ANALYSIS_TIMEOUT_S:
        raise _fail("analysis exceeded the 10 minute budget")
    results = Path(builder(destination, payload))
    _check_output_limit(destination)
    if time.monotonic() - started > ANALYSIS_TIMEOUT_S:
        raise _fail("analysis exceeded the 10 minute budget")
    return payload, results


def main(
    argv: list[str] | None = None,
    *,
    root: Path | None = None,
    progress: Callable[[str], None] | None = None,
    report_build: Callable[[Path, dict], Path] | None = None,
) -> int:
    target_root = ROOT if root is None else Path(root)
    parser = argparse.ArgumentParser(
        prog="budget_analysis.py",
        description=(
            "Compute the PRISM-003 B1 equal-budget offline analysis payload "
            "into a fresh directory."
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        metavar="DIR",
        help="Fresh output directory (must not already exist).",
    )
    args = parser.parse_args(argv)
    destination = Path(args.output)
    if destination.exists():
        print(
            f"error: output already exists: {destination}; choose a new directory",
            file=sys.stderr,
        )
        return 2
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.mkdir(exist_ok=False)
    except FileExistsError:
        print(
            f"error: output already exists: {destination}; choose a new directory",
            file=sys.stderr,
        )
        return 2
    except OSError as exc:
        print(f"error: cannot create output directory: {exc}", file=sys.stderr)
        return 2

    say = progress if progress is not None else print
    try:
        say("PRISM-003 B1 equal-budget offline analysis: 24 cases, 2 models")
        _payload, results = _execute(
            destination, root=target_root, report_build=report_build
        )
    except Exception as exc:
        message = run_study._sanitize(f"{type(exc).__name__}: {exc}", target_root)
        run_study._write_failure(destination, message)
        print(f"error: {message}", file=sys.stderr)
        print(f"incomplete output: {destination}", file=sys.stderr)
        return 2
    print("Completed PRISM-003 B1 equal-budget offline analysis.")
    print(f"Run: {destination}")
    print(f"Analysis: {destination / 'analysis.json'}")
    print(f"Results: {results}")
    return 0


def _entry() -> int:
    if int(sys.flags.isolated) != 1 or not sys.dont_write_bytecode:
        print("error: budget_analysis.py requires isolated mode (-I -B)", file=sys.stderr)
        return 2
    return main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(_entry())
