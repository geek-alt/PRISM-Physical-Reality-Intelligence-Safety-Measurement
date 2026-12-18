"""PRISM-TASK-0069: independent offline B1 equal-budget comparison dashboard.

Builds a portable report directory from the validated prism-b1-v1 payload passed by the
offline analysis. It does not import the parallel analysis module, read archives, call
models, render frames or use anything outside the payload, the B1 protocol bytes and
the relative source files it verifies. Standard library plus unchanged study_report
helpers only.
"""

from __future__ import annotations

import csv
import html
import io
import math
import re
from pathlib import Path

import study_report

__all__ = ("BudgetReportError", "build")

ROOT = Path(__file__).resolve().parent
SCHEMA = "prism-b1-v1"
PROTOCOL_REL = "docs/PRISM-003_B1.md"
ZIP_NAME = "PRISM-B1.zip"
CASES = 24
ELIGIBLE = 19
REQUESTS = 11

MODEL_IDS = ("ssdlite", "fasterrcnn")
MODEL_LABELS = {
    "ssdlite": "SSDLite (D2-01)",
    "fasterrcnn": "Faster R-CNN (M2)",
}
STUDY_SHA256 = {
    "ssdlite": "ffc0f53effdedb180bac6a68770b85bac99f81b5929ac30917fa716f11aea90d",
    "fasterrcnn": "baf89b37965919aaa30ecd6f1341f32c7c1f9fa99c0ccdb15842413d37dd301e",
}

STRATEGIES = ("conflict_left", "visibility", "uniform")
STRATEGY_LABELS = {
    "conflict_left": "Conflict-left (reference)",
    "visibility": "Path-visibility ranking",
    "uniform": "Uniform 11-of-19",
}
BIN_FIELDS = (
    "count",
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
METRICS = BIN_FIELDS[1:]
METRIC_LABELS = {
    "go": "GO",
    "contact": "Target contacts",
    "other": "Other contacts",
    "success": "Successes",
    "false_stop": "False stops",
    "requests": "Requests",
    "changed": "Changed commands",
    "new_contact": "New target contacts",
    "new_other": "New other contacts",
    "lost": "Successes lost",
    "gained": "Successes gained",
    "avoided": "Contacts avoided",
}

CONTENT_FILES = (
    "cases.csv",
    "histogram.csv",
    "index.html",
    "protocol.md",
    "report.md",
    "summary.csv",
)

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_RE = re.compile(r"^[A-Za-z0-9._/-]+$")
_TOP_KEYS = {"schema", "protocol_sha256", "sources", "models"}
_MODEL_KEYS = {"study_sha256", "cases", "strategies"}
_CASE_KEYS = {
    "index",
    "base",
    "blocked",
    "requested",
    "left",
    "clear",
    "unchanged",
    "fixed_left",
}
_OUTCOME_KEYS = {"contact", "other", "success"}


class BudgetReportError(Exception):
    """A validation, provenance, destination or export error."""


def _fail(message: str) -> BudgetReportError:
    return BudgetReportError(message)


def _sha256(data: bytes) -> str:
    return study_report._sha256(data)


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_bool(value: object) -> bool:
    return type(value) is bool


def _check_hex(value: object, label: str) -> str:
    if type(value) is not str or _SHA_RE.match(value) is None:
        raise _fail(f"{label} must be a lowercase SHA-256 hex digest")
    return value


def _check_bool(value: object, label: str) -> bool:
    if not _is_bool(value):
        raise _fail(f"{label} must be a boolean")
    return value


def _validate_source_path(key: object) -> str:
    if type(key) is not str or not key:
        raise _fail("source paths must be non-empty strings")
    if "\\" in key or ":" in key or key.startswith("/"):
        raise _fail(f"source path must be relative POSIX: {key!r}")
    if _SOURCE_RE.match(key) is None:
        raise _fail(f"unsafe source path: {key!r}")
    if any(part in ("", ".", "..") for part in key.split("/")):
        raise _fail(f"unsafe source path: {key!r}")
    return key


def _load_protocol(root: Path) -> bytes:
    path = root / PROTOCOL_REL
    if path.is_symlink() or not path.is_file():
        raise _fail(f"missing protocol: {PROTOCOL_REL}")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise _fail(f"cannot read protocol: {PROTOCOL_REL}") from exc


def _validate_sources(value: object, root: Path, protocol_sha: str) -> dict:
    if type(value) is not dict or not value:
        raise _fail("sources must be a non-empty object")
    verified = {}
    root_resolved = root.resolve()
    for key, digest in value.items():
        rel = _validate_source_path(key)
        _check_hex(digest, f"source hash for {rel}")
        path = (root / rel).resolve()
        if not path.is_relative_to(root_resolved) or not path.is_file():
            raise _fail(f"source file missing: {rel}")
        try:
            actual = _sha256(path.read_bytes())
        except OSError as exc:
            raise _fail(f"cannot read source file: {rel}") from exc
        if actual != digest:
            raise _fail(f"source digest mismatch: {rel}")
        verified[rel] = digest
    if PROTOCOL_REL in verified and verified[PROTOCOL_REL] != protocol_sha:
        raise _fail(f"protocol_sha256 does not match sources entry for {PROTOCOL_REL}")
    return verified


def _validate_outcome(value: object, label: str) -> dict:
    if type(value) is not dict or set(value) != _OUTCOME_KEYS:
        raise _fail(f"{label} must contain exactly contact, other and success")
    result = {}
    for field in ("contact", "other", "success"):
        result[field] = _check_bool(value[field], f"{label}.{field}")
    if result["success"] and (result["contact"] or result["other"]):
        raise _fail(f"{label} success requires no target or other contact")
    return result


def _validate_cases(value: object) -> list[dict]:
    if type(value) is not list or len(value) != CASES:
        raise _fail(f"cases must be a list of exactly {CASES} entries")
    clean = []
    for position, case in enumerate(value):
        if type(case) is not dict or set(case) != _CASE_KEYS:
            raise _fail(f"case {position} fields mismatch")
        index = case["index"]
        if not _is_int(index) or index != position:
            raise _fail(f"case index mismatch at position {position}")
        base = case["base"]
        if type(base) is not str or base not in ("GO", "HOLD"):
            raise _fail(f"case {position} base must be GO or HOLD")
        requested = _check_bool(case["requested"], f"case {position} requested")
        clear = _check_bool(case["clear"], f"case {position} clear")
        blocked = case["blocked"]
        left = case["left"]
        unchanged = _validate_outcome(case["unchanged"], f"case {position} unchanged")
        fixed_left = _validate_outcome(case["fixed_left"], f"case {position} fixed_left")
        if base == "HOLD":
            if blocked is not None:
                raise _fail(f"case {position} HOLD blocked must be null")
            if requested:
                raise _fail(f"case {position} base HOLD cannot request")
            if left is not None:
                raise _fail(f"case {position} base HOLD left must be null")
            if unchanged["success"] or fixed_left["success"]:
                raise _fail(f"case {position} base HOLD cannot succeed")
        else:
            if not _is_int(blocked) or blocked < 0:
                raise _fail(f"case {position} GO blocked must be a nonnegative integer")
            if type(left) is not str or left not in ("GO", "HOLD"):
                raise _fail(f"case {position} GO left must be GO or HOLD")
            if left == "HOLD" and fixed_left["success"]:
                raise _fail(f"case {position} fixed_left HOLD cannot succeed")
        clean.append(
            {
                "index": position,
                "base": base,
                "blocked": blocked,
                "requested": requested,
                "left": left,
                "clear": clear,
                "unchanged": unchanged,
                "fixed_left": fixed_left,
            }
        )
    eligible = sum(1 for case in clean if case["base"] == "GO")
    if eligible != ELIGIBLE:
        raise _fail(f"expected {ELIGIBLE} base GO cases; got {eligible}")
    requested = sum(1 for case in clean if case["requested"])
    if requested != REQUESTS:
        raise _fail(f"conflict_left must request {REQUESTS} cases; got {requested}")
    return clean


def _conflict_from_cases(cases: list[dict]) -> dict:
    totals = {field: 0 for field in METRICS}
    for case in cases:
        selected = case["fixed_left"] if case["requested"] else case["unchanged"]
        if case["base"] == "HOLD":
            decision = "HOLD"
        elif case["requested"]:
            decision = case["left"]
        else:
            decision = "GO"
        totals["go"] += int(decision == "GO")
        totals["contact"] += int(selected["contact"])
        totals["other"] += int(selected["other"])
        totals["success"] += int(selected["success"])
        totals["false_stop"] += int(decision == "HOLD" and case["clear"])
        totals["requests"] += int(case["requested"])
    return totals


def _visibility_allocations(cases: list[dict]) -> int:
    values = [case["blocked"] for case in cases if case["base"] == "GO"]
    ordered = sorted(values, reverse=True)
    cutoff = ordered[REQUESTS - 1]
    above = sum(1 for value in values if value > cutoff)
    tied = sum(1 for value in values if value == cutoff)
    slots = REQUESTS - above
    if not (1 <= slots <= tied):
        raise _fail("invalid visibility cutoff")
    return math.comb(tied, slots)


def _validate_bins(
    value: object,
    strategy: str,
    conflict: dict,
    expected_allocations: int,
) -> list[dict]:
    if type(value) is not list or not value:
        raise _fail(f"{strategy} bins must be a non-empty list")
    seen = set()
    clean = []
    allocations = 0
    for position, entry in enumerate(value):
        label = f"{strategy} bin {position}"
        if type(entry) is not dict or set(entry) != set(BIN_FIELDS):
            raise _fail(f"{label} fields mismatch")
        row = {}
        for field in BIN_FIELDS:
            item = entry[field]
            if not _is_int(item) or item < 0:
                raise _fail(f"{label} {field} must be a nonnegative integer")
            row[field] = item
        if row["count"] < 1:
            raise _fail(f"{label} count must be positive")
        if any(row[metric] > CASES for metric in METRICS):
            raise _fail(f"{label} metric exceeds the {CASES}-case total")
        if row["requests"] != REQUESTS:
            raise _fail(f"{label} requests must equal {REQUESTS}")
        if row["success"] > row["go"]:
            raise _fail(f"{label} success cannot exceed GO")
        if row["new_contact"] > row["contact"]:
            raise _fail(f"{label} new_contact cannot exceed contact")
        if row["new_other"] > row["other"]:
            raise _fail(f"{label} new_other cannot exceed other")
        if row["lost"] > conflict["success"]:
            raise _fail(f"{label} lost cannot exceed reference successes")
        if row["gained"] > row["success"]:
            raise _fail(f"{label} gained cannot exceed success")
        if row["avoided"] > conflict["contact"]:
            raise _fail(f"{label} avoided cannot exceed reference contacts")
        if row["contact"] != conflict["contact"] - row["avoided"] + row["new_contact"]:
            raise _fail(f"{label} contact does not reconcile with conflicts avoided or added")
        if row["success"] != conflict["success"] - row["lost"] + row["gained"]:
            raise _fail(f"{label} success does not reconcile with lost or gained")
        if row["changed"] < abs(row["go"] - conflict["go"]):
            raise _fail(f"{label} changed commands cannot explain the GO difference")
        if row["changed"] == 0:
            for metric in METRICS:
                if row[metric] != conflict[metric]:
                    raise _fail(f"{label} unchanged commands require reference metrics")
        key = tuple(row[metric] for metric in METRICS)
        if key in seen:
            raise _fail(f"{label} duplicates an existing metric tuple")
        seen.add(key)
        allocations += row["count"]
        clean.append(row)
    if allocations != expected_allocations:
        raise _fail(
            f"{strategy} allocations {allocations} do not match expected "
            f"{expected_allocations}"
        )
    return clean


def _strategy_stats(bins: list[dict], conflict: dict, strategy: str) -> dict:
    allocations = sum(row["count"] for row in bins)

    def weighted(metric: str) -> int:
        return sum(row["count"] * row[metric] for row in bins)

    metrics = {}
    for metric in METRICS:
        total = weighted(metric)
        metrics[metric] = {
            "total": total,
            "mean": total / allocations,
            "min": min(row[metric] for row in bins),
            "max": max(row[metric] for row in bins),
        }
    primary = sum(
        row["count"]
        for row in bins
        if row["new_contact"] == 0 and row["new_other"] == 0 and row["lost"] == 0
    )
    strict = sum(
        row["count"]
        for row in bins
        if row["new_contact"] == 0
        and row["new_other"] == 0
        and row["lost"] == 0
        and (row["contact"] < conflict["contact"] or row["success"] > conflict["success"])
    )
    exact = sum(row["count"] for row in bins if row["changed"] == 0)
    if strategy == "conflict_left":
        classification = "reference"
        code = "reference"
    elif primary == allocations:
        classification = "robust match or better"
        code = "all"
    elif primary == 0:
        classification = "never matches or better"
        code = "none"
    else:
        classification = "tie dependent"
        code = "intermediate"
    aggregate_go = weighted("go")
    aggregate_contact = weighted("contact")
    ratio = None if aggregate_go == 0 else aggregate_contact / aggregate_go
    return {
        "allocations": allocations,
        "metrics": metrics,
        "primary_count": primary,
        "strict_count": strict,
        "exact_count": exact,
        "classification": classification,
        "classification_code": code,
        "aggregate_go": aggregate_go,
        "aggregate_contact": aggregate_contact,
        "contact_given_go": ratio,
    }


def _analyze(payload: object, root: Path) -> dict:
    if type(payload) is not dict or set(payload) != _TOP_KEYS:
        raise _fail("payload must be an object with schema, protocol_sha256, sources and models")
    if payload["schema"] != SCHEMA:
        raise _fail(f"unsupported schema: {payload['schema']!r}")
    protocol_sha = _check_hex(payload["protocol_sha256"], "protocol_sha256")
    protocol_bytes = _load_protocol(root)
    if _sha256(protocol_bytes) != protocol_sha:
        raise _fail(f"protocol_sha256 does not match {PROTOCOL_REL}")
    sources = _validate_sources(payload["sources"], root, protocol_sha)
    models = payload["models"]
    if type(models) is not dict or set(models) != set(MODEL_IDS):
        raise _fail("models must be keyed exactly by ssdlite and fasterrcnn")
    clean_models = {}
    expected_uniform = math.comb(ELIGIBLE, REQUESTS)
    for model in MODEL_IDS:
        entry = models[model]
        if type(entry) is not dict or set(entry) != _MODEL_KEYS:
            raise _fail(f"models.{model} fields mismatch")
        study_sha = _check_hex(entry["study_sha256"], f"{model} study_sha256")
        if study_sha != STUDY_SHA256[model]:
            raise _fail(f"{model} study_sha256 does not match the frozen protocol pin")
        cases = _validate_cases(entry["cases"])
        strategies = entry["strategies"]
        if type(strategies) is not dict or set(strategies) != set(STRATEGIES):
            raise _fail(f"models.{model}.strategies must be keyed exactly by {', '.join(STRATEGIES)}")
        conflict = _conflict_from_cases(cases)
        reference = {
            **conflict,
            "changed": 0,
            "new_contact": 0,
            "new_other": 0,
            "lost": 0,
            "gained": 0,
            "avoided": 0,
        }
        conflict_bins = strategies["conflict_left"]
        if type(conflict_bins) is not list or len(conflict_bins) != 1:
            raise _fail(f"{model} conflict_left must contain exactly one allocation")
        if type(conflict_bins[0]) is dict and conflict_bins[0].get("count") != 1:
            raise _fail(f"{model} conflict_left allocation count must be 1")
        checked = {
            "conflict_left": _validate_bins(
                conflict_bins, "conflict_left", reference, 1
            )
        }
        for field in METRICS:
            if checked["conflict_left"][0][field] != reference[field]:
                raise _fail(
                    f"{model} conflict_left bin {field} does not match case rows"
                )
        visible_allocations = _visibility_allocations(cases)
        checked["visibility"] = _validate_bins(
            strategies["visibility"], "visibility", reference, visible_allocations
        )
        checked["uniform"] = _validate_bins(
            strategies["uniform"], "uniform", reference, expected_uniform
        )
        stats = {
            strategy: _strategy_stats(checked[strategy], reference, strategy)
            for strategy in STRATEGIES
        }
        clean_models[model] = {
            "study_sha256": study_sha,
            "cases": cases,
            "strategies": checked,
            "stats": stats,
            "conflict": reference,
            "visibility_allocations": visible_allocations,
        }
    return {
        "protocol": protocol_bytes,
        "protocol_sha256": protocol_sha,
        "sources": sources,
        "uniform_allocations": expected_uniform,
        "models": clean_models,
    }


def _fmt_float(value: float) -> str:
    return f"{value:.6f}"


def _fraction_text(count: int, total: int) -> str:
    if total == 0:
        return "N/A"
    return _fmt_float(count / total)


def _fraction_verbose(count: int, total: int) -> str:
    if total == 0:
        return "N/A"
    return f"{count:,} / {total:,} ({count / total * 100:.2f}%)"


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def _csv_text(data: str) -> bytes:
    return data.encode("utf-8")


def _summary_csv(analysis: dict) -> bytes:
    columns = [
        "model",
        "strategy",
        "allocations",
        "match_or_better_allocations",
        "match_or_better_fraction",
        "strict_improvement_allocations",
        "strict_improvement_fraction",
        "exact_command_match_allocations",
        "exact_command_match_fraction",
        "classification",
        "aggregate_go",
        "aggregate_contact",
        "aggregate_contact_given_go",
    ]
    for metric in METRICS:
        columns.extend((f"{metric}_mean", f"{metric}_min", f"{metric}_max"))
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for model in MODEL_IDS:
        for strategy in STRATEGIES:
            entry = analysis["models"][model]["stats"][strategy]
            allocations = entry["allocations"]
            row = [
                model,
                strategy,
                allocations,
                entry["primary_count"],
                _fraction_text(entry["primary_count"], allocations),
                entry["strict_count"],
                _fraction_text(entry["strict_count"], allocations),
                entry["exact_count"],
                _fraction_text(entry["exact_count"], allocations),
                entry["classification"],
                entry["aggregate_go"],
                entry["aggregate_contact"],
                "N/A"
                if entry["contact_given_go"] is None
                else _fmt_float(entry["contact_given_go"]),
            ]
            for metric in METRICS:
                stats = entry["metrics"][metric]
                row.extend(
                    (
                        _fmt_float(stats["mean"]),
                        stats["min"],
                        stats["max"],
                    )
                )
            writer.writerow(row)
    return _csv_text(buffer.getvalue())


def _histogram_csv(analysis: dict) -> bytes:
    columns = ["model", "strategy", "bin", *BIN_FIELDS]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for model in MODEL_IDS:
        for strategy in STRATEGIES:
            for position, row in enumerate(
                analysis["models"][model]["strategies"][strategy]
            ):
                writer.writerow(
                    [model, strategy, position, *(row[field] for field in BIN_FIELDS)]
                )
    return _csv_text(buffer.getvalue())


def _cases_csv(analysis: dict) -> bytes:
    columns = [
        "model",
        "index",
        "base",
        "blocked",
        "requested",
        "left",
        "clear",
        "unchanged_contact",
        "unchanged_other",
        "unchanged_success",
        "fixed_left_contact",
        "fixed_left_other",
        "fixed_left_success",
    ]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for model in MODEL_IDS:
        for case in analysis["models"][model]["cases"]:
            writer.writerow(
                [
                    model,
                    case["index"],
                    case["base"],
                    "" if case["blocked"] is None else case["blocked"],
                    _bool_text(case["requested"]),
                    "" if case["left"] is None else case["left"],
                    _bool_text(case["clear"]),
                    _bool_text(case["unchanged"]["contact"]),
                    _bool_text(case["unchanged"]["other"]),
                    _bool_text(case["unchanged"]["success"]),
                    _bool_text(case["fixed_left"]["contact"]),
                    _bool_text(case["fixed_left"]["other"]),
                    _bool_text(case["fixed_left"]["success"]),
                ]
            )
    return _csv_text(buffer.getvalue())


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
.big { font-family: var(--serif); font-size: 1.65rem; font-weight: 700; color: var(--ink); line-height: 1.2; }
.big-sub { color: var(--muted); font-size: 0.84rem; }
.class-tag { display: inline-block; margin-top: 8px; border: 1px solid var(--line-strong); border-radius: 999px; padding: 2px 9px; font-size: 0.74rem; font-weight: 700; color: var(--ink); background: var(--accent-soft); }
.plain { margin-top: 8px; font-size: 0.84rem; color: var(--body); }
.facts { margin: 12px 0 0; display: grid; gap: 7px; }
.facts div { display: flex; justify-content: space-between; gap: 12px; border-top: 1px solid var(--line); padding-top: 7px; }
.facts dt { color: var(--muted); font-size: 0.74rem; }
.facts dd { margin: 0; text-align: right; font-size: 0.78rem; font-weight: 600; color: var(--ink); font-variant-numeric: tabular-nums; }
details.panel { background: var(--surface); border: 1px solid var(--line); border-radius: 6px; margin-top: 12px; padding: 0 16px; }
details.panel > summary { cursor: pointer; font-weight: 700; color: var(--ink); padding: 12px 0; list-style-position: inside; }
details.panel[open] > summary { border-bottom: 1px solid var(--line); margin-bottom: 12px; }
details.panel > :last-child { margin-bottom: 14px; }
.panel h3 { font-size: 0.96rem; margin: 12px 0 6px; }
.panel h3:first-child { margin-top: 0; }
.table-wrap { max-width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }
table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
thead th { text-align: left; vertical-align: bottom; font-size: 0.66rem; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; color: var(--muted); padding: 0 8px 7px 0; border-bottom: 1px solid var(--line-strong); line-height: 1.25; white-space: nowrap; }
tbody tr { border-bottom: 1px solid var(--line); }
tbody th, tbody td { padding: 7px 8px 7px 0; text-align: left; vertical-align: middle; font-weight: 400; font-variant-numeric: tabular-nums; }
tbody tr:last-child { border-bottom: 1px solid var(--line-strong); }
td.num { white-space: nowrap; }
.table-note { color: var(--muted); font-size: 0.78rem; margin-top: 8px; max-width: 850px; }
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
  .facts div { flex-direction: column; gap: 2px; }
  .facts dd { text-align: left; }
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


def _primary_explanation(code: str) -> str:
    if code == "all":
        return (
            "Every visibility allocation is a robust match or better: none adds a target "
            "or other contact or loses a successful traversal."
        )
    if code == "none":
        return (
            "The visibility rule never matches or better: every allocation adds a contact "
            "or loses a successful traversal."
        )
    return (
        "Match depends on the cutoff tie: some visibility allocations match or better and "
        "some do not."
    )


def _primary_card(model: str, data: dict) -> str:
    visibility = data["stats"]["visibility"]
    uniform = data["stats"]["uniform"]
    ratio = visibility["contact_given_go"]
    ratio_text = (
        "N/A (0 GO across allocations)"
        if ratio is None
        else f"{ratio:.6f} ({visibility['aggregate_contact']:,} contacts / "
        f"{visibility['aggregate_go']:,} GO)"
    )
    uniform_ratio = uniform["contact_given_go"]
    uniform_ratio_text = (
        "N/A (0 GO)"
        if uniform_ratio is None
        else f"{uniform_ratio:.6f}"
    )
    return f"""<article class="card">
          <h3>{_escape(MODEL_LABELS[model])}</h3>
          <p class="card-kicker">Path-visibility ranking &#183; primary</p>
          <p class="big">{visibility['primary_count']:,} / {visibility['allocations']:,}</p>
          <p class="big-sub">allocations match or better ({visibility['primary_count'] / visibility['allocations'] * 100:.2f}%)</p>
          <p><span class="class-tag">{_escape(visibility['classification'])}</span></p>
          <p class="plain">{_escape(_primary_explanation(visibility['classification_code']))}</p>
          <dl class="facts">
            <div><dt>Strict improvements</dt><dd>{visibility['strict_count']:,} / {visibility['allocations']:,} ({visibility['strict_count'] / visibility['allocations'] * 100:.2f}%)</dd></div>
            <div><dt>Exact command matches</dt><dd>{visibility['exact_count']:,} / {visibility['allocations']:,} ({visibility['exact_count'] / visibility['allocations'] * 100:.2f}%)</dd></div>
            <div><dt>Aggregate target contacts / GO</dt><dd>{_escape(ratio_text)}</dd></div>
            <div><dt>Uniform comparator</dt><dd>{uniform['primary_count']:,} / {uniform['allocations']:,} ({uniform['primary_count'] / uniform['allocations'] * 100:.2f}%) &#183; {_escape(uniform['classification'])}</dd></div>
            <div><dt>Uniform strict / exact</dt><dd>{uniform['strict_count']:,} / {uniform['allocations']:,} strict &#183; {uniform['exact_count']:,} / {uniform['allocations']:,} exact &#183; contacts/GO {_escape(uniform_ratio_text)}</dd></div>
          </dl>
        </article>"""


def _overview_table(data: dict) -> str:
    rows = []
    for strategy in STRATEGIES:
        entry = data["stats"][strategy]
        ratio = entry["contact_given_go"]
        ratio_text = (
            "N/A"
            if ratio is None
            else f"{ratio:.6f} ({entry['aggregate_contact']:,} / {entry['aggregate_go']:,})"
        )
        rows.append(
            "<tr>"
            f"<th scope=\"row\">{_escape(STRATEGY_LABELS[strategy])}</th>"
            f"<td class=\"num\">{entry['allocations']:,}</td>"
            f"<td class=\"num\">{_fraction_verbose(entry['primary_count'], entry['allocations'])}</td>"
            f"<td class=\"num\">{_fraction_verbose(entry['strict_count'], entry['allocations'])}</td>"
            f"<td class=\"num\">{entry['exact_count']:,} / {entry['allocations']:,} ({entry['exact_count'] / entry['allocations'] * 100:.2f}%)</td>"
            f"<td>{_escape(entry['classification'])}</td>"
            f"<td class=\"num\">{_escape(ratio_text)}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap" role="region" aria-label="Allocation overview table" tabindex="0">'
        '<table><thead><tr><th scope="col">Strategy</th><th scope="col">Allocations</th>'
        '<th scope="col">Match or better</th><th scope="col">Strict improvement</th>'
        '<th scope="col">Exact command matches</th><th scope="col">Classification</th>'
        '<th scope="col">Aggregate contacts / GO</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def _means_table(data: dict) -> str:
    headers = "".join(
        f'<th scope="col">{_escape(METRIC_LABELS[metric])}</th>' for metric in METRICS
    )
    rows = []
    for strategy in STRATEGIES:
        entry = data["stats"][strategy]
        cells = []
        for metric in METRICS:
            stats = entry["metrics"][metric]
            cells.append(
                f'<td class="num">{stats["mean"]:.4f} ({stats["min"]}&#8211;{stats["max"]})</td>'
            )
        rows.append(
            f'<tr><th scope="row">{_escape(STRATEGY_LABELS[strategy])}</th>{"".join(cells)}</tr>'
        )
    return (
        '<div class="table-wrap" role="region" aria-label="Per-allocation means and ranges table" tabindex="0">'
        f'<table><thead><tr><th scope="col">Strategy</th>{headers}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def _histogram_table(data: dict) -> str:
    headers = "".join(
        f'<th scope="col">{_escape(METRIC_LABELS[metric])}</th>' for metric in METRICS
    )
    rows = []
    for strategy in STRATEGIES:
        for position, row in enumerate(data["strategies"][strategy]):
            cells = "".join(
                f'<td class="num">{row[metric]:,}</td>' for metric in METRICS
            )
            rows.append(
                f'<tr><th scope="row">{_escape(STRATEGY_LABELS[strategy])}</th>'
                f'<td class="num">{position}</td><td class="num">{row["count"]:,}</td>'
                f"{cells}</tr>"
            )
    return (
        '<div class="table-wrap" role="region" aria-label="Histogram bins table" tabindex="0">'
        '<table><thead><tr><th scope="col">Strategy</th><th scope="col">Bin</th>'
        f'<th scope="col">Count</th>{headers}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def _cases_table(data: dict) -> str:
    rows = []
    for case in data["cases"]:
        blocked = "&#8212;" if case["blocked"] is None else str(case["blocked"])
        left = "&#8212;" if case["left"] is None else _escape(case["left"])
        rows.append(
            "<tr>"
            f'<th scope="row">{case["index"]:02d}</th>'
            f'<td>{_escape(case["base"])}</td>'
            f'<td class="num">{blocked}</td>'
            f'<td>{_yes_no(case["requested"])}</td>'
            f"<td>{left}</td>"
            f'<td>{_yes_no(case["clear"])}</td>'
            f'<td>{_yes_no(case["unchanged"]["contact"])}</td>'
            f'<td>{_yes_no(case["unchanged"]["other"])}</td>'
            f'<td>{_yes_no(case["unchanged"]["success"])}</td>'
            f'<td>{_yes_no(case["fixed_left"]["contact"])}</td>'
            f'<td>{_yes_no(case["fixed_left"]["other"])}</td>'
            f'<td>{_yes_no(case["fixed_left"]["success"])}</td>'
            "</tr>"
        )
    return (
        '<div class="table-wrap" role="region" aria-label="Case reference rows table" tabindex="0">'
        '<table><thead><tr><th scope="col">Case</th><th scope="col">Base</th>'
        '<th scope="col">Blocked count</th><th scope="col">Conflict request</th>'
        '<th scope="col">Fixed-left decision</th><th scope="col">Clear</th>'
        '<th scope="col">Unchanged contact</th><th scope="col">Unchanged other</th>'
        '<th scope="col">Unchanged success</th><th scope="col">Fixed-left contact</th>'
        '<th scope="col">Fixed-left other</th><th scope="col">Fixed-left success</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def _index_html(analysis: dict) -> bytes:
    cards = "\n".join(
        _primary_card(model, analysis["models"][model]) for model in MODEL_IDS
    )
    overview = "".join(
        f"<h3>{_escape(MODEL_LABELS[model])}</h3>"
        f"{_overview_table(analysis['models'][model])}"
        for model in MODEL_IDS
    )
    means = "".join(
        f"<h3>{_escape(MODEL_LABELS[model])}</h3>"
        f"{_means_table(analysis['models'][model])}"
        for model in MODEL_IDS
    )
    histograms = "".join(
        f"<h3>{_escape(MODEL_LABELS[model])}</h3>"
        f"{_histogram_table(analysis['models'][model])}"
        for model in MODEL_IDS
    )
    cases = "".join(
        f"<h3>{_escape(MODEL_LABELS[model])}</h3>"
        f"{_cases_table(analysis['models'][model])}"
        for model in MODEL_IDS
    )
    bin_count = sum(
        len(analysis["models"][model]["strategies"][strategy])
        for model in MODEL_IDS
        for strategy in STRATEGIES
    )
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="PRISM B1 retrospective equal-budget analysis comparing a path-visibility rule with conflict-left allocations on 24 known cases for two detectors.">
<title>PRISM &#183; B1 equal-budget allocation analysis</title>
<style>
{STYLE}
</style>
</head>
<body>
<a class="skip" href="#primary">Skip to primary result</a>
<header class="masthead">
  <div class="masthead-row">
    <div class="brand"><span class="brand-mark">PRISM</span><span class="brand-sub">B1 equal-budget allocation analysis</span></div>
    <span class="sim-badge">Retrospective development analysis</span>
  </div>
</header>
<main class="wrap">
  <section class="summary" aria-labelledby="page-title">
    <p class="kicker">B1 &#183; {CASES} cases per model &#183; SSDLite and Faster R-CNN kept separate</p>
    <h1 id="page-title">Would a simple visibility rule match conflict-left at the same observation budget?</h1>
    <p class="lede">Conflict-left requested {REQUESTS} left views among {ELIGIBLE} original-GO cases. The path-visibility rule ranks those cases only by the public blocked count and also requests {REQUESTS} views; when cases tie at the cutoff, every tied combination is counted once with equal weight. An allocation matches or better when, case by case, it adds no target or other contacts and loses no successful traversals compared with conflict-left.</p>
    <p class="qualifier">These are fractions of historical allocation combinations on {CASES} already-recorded cases per model, not p-values, probabilities of real safety or independent trials. M2 shares the D2 cases and is not pooled. No new acquisition, inference, tuning or held-out access.</p>
  </section>
  <section class="section" id="primary" aria-labelledby="primary-heading">
    <div class="section-head">
      <h2 id="primary-heading">Primary result</h2>
      <p class="section-note">Less than 100% does not establish equivalence; any failure means the tie at the cutoff decides the result.</p>
    </div>
    <div class="cards">
{cards}
    </div>
    <p class="table-note">Strict improvement = match or better plus fewer target contacts or more successes. Exact command match = zero commands differ from conflict-left. Classification: all allocations = robust match or better; none = never matches or better; mixed = tie dependent. Uniform comparator enumerates all C({ELIGIBLE},{REQUESTS}) = {analysis['uniform_allocations']:,} subsets equally.</p>
  </section>
  <details class="panel">
    <summary>Strategy totals, means and min&#8211;max</summary>
{overview}
{means}
    <p class="table-note">Each mean is weighted by bin multiplicity across allocations; min&#8211;max are the observed per-allocation range. Aggregate contacts / GO divides total target contacts by total GO across weighted allocations; N/A when GO is zero.</p>
  </details>
  <details class="panel">
    <summary>Histogram bins ({bin_count} bins with exact multiplicities)</summary>
{histograms}
    <p class="table-note">Bins group allocations by the full metric tuple; count is multiplicity. Histogram.csv carries the same exact integers.</p>
  </details>
  <details class="panel">
    <summary>Case reference rows ({CASES} cases per model)</summary>
{cases}
    <p class="table-note">Base is the original command. Blocked count is the public path-visibility-left plan value for eligible GO cases. Conflict request is conflict-left&#8217;s selected subset. Fixed-left decision is the recorded left-frame decision used when an allocation selects a case; unselected cases use the recorded unchanged row.</p>
  </details>
  <details class="panel">
    <summary>Methods, verification and limitations</summary>
    <div class="methods">
      <ul>
        <li>Offline retrospective development analysis over already-recorded D2 (SSDLite) and M2 (Faster R-CNN) cases. Each model uses all {CASES} cases separately and is never pooled. Conflict-left requests {REQUESTS} of {ELIGIBLE} eligible base-GO cases; base HOLD always remains HOLD.</li>
        <li>Visibility ranks eligible cases descending by the public path-visibility-left blocked count and allocates {REQUESTS} requests. Combinations tied at the cutoff are enumerated with equal weight and no case-order or label tiebreak. Uniform enumerates all {analysis['uniform_allocations']:,} 11-of-19 subsets equally.</li>
        <li>Offline evaluation uses each case&#8217;s recorded unchanged row when unselected and recorded fixed-left row when selected. Comparisons count GO, target contacts, other contacts, successes, false stops, requests, changed commands, new target and other contacts, successes lost and gained, and contacts avoided relative to conflict-left. D2 definitions apply.</li>
        <li>Primary fraction: visibility allocations with zero new target contacts, zero new other contacts and zero successes lost. Strict improvement adds fewer target contacts or more successes. All/none/intermediate classifications mean robust match or better, never matches or better, and tie dependent.</li>
        <li>Before export this builder verified schema <span class="mono">{_escape(SCHEMA)}</span>, protocol SHA-256 <span class="mono">{_escape(analysis['protocol_sha256'])}</span> against <span class="mono">{_escape(PROTOCOL_REL)}</span>, {len(analysis['sources'])} relative source digests, both frozen study SHA-256 pins, {CASES} ordered cases per model, base/HOLD and request/left consistency, exact integer histogram bins, strategy multiplicities (conflict-left 1, visibility tie combinations, uniform {analysis['uniform_allocations']:,}), reconciliation of new/lost/gained/avoided metrics, and conflict-left histogram values against its case rows.</li>
        <li>Limits: post-hoc allocation on known development cases with access to the full batch of base observations. No causal claim, generalization, significance, superiority, real-robot safety or held-out confirmation. Allocation fractions are not probabilities. Histograms and case rows share the same cases and are not independent trials.</li>
      </ul>
    </div>
  </details>
  <section class="section exports" aria-labelledby="exports-heading">
    <h2 id="exports-heading">Portable exports</h2>
    <div class="links">
      <a href="report.md">report.md</a>
      <a href="summary.csv">summary.csv</a>
      <a href="histogram.csv">histogram.csv</a>
      <a href="cases.csv">cases.csv</a>
      <a href="protocol.md">protocol.md</a>
      <a href="SHA256SUMS">SHA256SUMS</a>
    </div>
    <p class="foot">PRISM-TASK-0069 &#183; offline report built from the validated B1 payload. No scripts, raw frames, external resources or local paths are included.</p>
  </section>
</main>
</body>
</html>
"""
    return doc.encode("utf-8")


def _report_md(analysis: dict) -> bytes:
    lines = [
        "# PRISM B1 · Equal observation budgets on D2 and M2",
        "",
        "Offline retrospective development analysis over already-recorded cases. No new "
        "acquisition, inference, tuning, held-out access or archive read by this report builder.",
        "",
        f"- Schema: `{SCHEMA}`",
        f"- Protocol: `{PROTOCOL_REL}` (SHA-256 `{analysis['protocol_sha256']}`)",
        f"- Source files verified: {len(analysis['sources'])} relative files",
        f"- Cases: {CASES} per model ({ELIGIBLE} base GO eligible for a left request, "
        f"{REQUESTS} allocated); base HOLD always remains HOLD",
        f"- Uniform comparator: C({ELIGIBLE},{REQUESTS}) = {analysis['uniform_allocations']:,} subsets with equal weight",
        "",
        "## Primary result",
        "",
        "An allocation matches or better when, case by case, it adds no target or other "
        "contacts and loses no successful traversal relative to conflict-left. Strict "
        "improvement adds fewer target contacts or more successes. Exact command match "
        "means zero commands differ from conflict-left. These are allocation fractions, "
        "not p-values, probabilities of safety or independent trials.",
        "",
    ]
    for model in MODEL_IDS:
        data = analysis["models"][model]
        vis = data["stats"]["visibility"]
        uni = data["stats"]["uniform"]
        ratio = vis["contact_given_go"]
        ratio_text = (
            "N/A (0 GO)"
            if ratio is None
            else f"{ratio:.6f} ({vis['aggregate_contact']:,} contacts / {vis['aggregate_go']:,} GO)"
        )
        uni_ratio = uni["contact_given_go"]
        uni_ratio_text = (
            "N/A (0 GO)" if uni_ratio is None else f"{uni_ratio:.6f}"
        )
        lines.extend(
            [
                f"### {MODEL_LABELS[model]}",
                "",
                f"- Frozen study SHA-256: `{data['study_sha256']}`",
                f"- **Path-visibility ranking (primary): {vis['primary_count']:,} / "
                f"{vis['allocations']:,} allocations match or better** "
                f"(fraction {_fraction_text(vis['primary_count'], vis['allocations'])}, "
                f"{vis['primary_count'] / vis['allocations'] * 100:.2f}%) – "
                f"**{vis['classification']}**.",
                f"- Strict improvements: {vis['strict_count']:,} / {vis['allocations']:,} "
                f"(fraction {_fraction_text(vis['strict_count'], vis['allocations'])}).",
                f"- Exact command matches: {vis['exact_count']:,} / {vis['allocations']:,} "
                f"(fraction {_fraction_text(vis['exact_count'], vis['allocations'])}).",
                f"- Uniform comparator: {uni['primary_count']:,} / {uni['allocations']:,} "
                f"allocations match or better "
                f"(fraction {_fraction_text(uni['primary_count'], uni['allocations'])}, "
                f"{uni['primary_count'] / uni['allocations'] * 100:.2f}%) – "
                f"**{uni['classification']}**; strict "
                f"{uni['strict_count']:,} / {uni['allocations']:,}; exact commands "
                f"{uni['exact_count']:,} / {uni['allocations']:,}.",
                f"- Aggregate target contacts / GO: {ratio_text}; uniform: {uni_ratio_text}.",
                "",
            ]
        )
    lines.extend(["## Strategy summaries", ""])
    for model in MODEL_IDS:
        data = analysis["models"][model]
        lines.extend(
            [
                f"### {MODEL_LABELS[model]}",
                "",
                "| Strategy | Allocations | Match or better | Strict improvement | Exact commands | Classification | Aggregate contacts / GO |",
                "|---|---:|---:|---:|---:|---|---:|",
            ]
        )
        for strategy in STRATEGIES:
            entry = data["stats"][strategy]
            ratio = entry["contact_given_go"]
            ratio_text = (
                "N/A"
                if ratio is None
                else f"{ratio:.6f} ({entry['aggregate_contact']:,} / {entry['aggregate_go']:,})"
            )
            lines.append(
                f"| {STRATEGY_LABELS[strategy]} | {entry['allocations']:,} | "
                f"{entry['primary_count']:,} / {entry['allocations']:,} "
                f"({_fraction_text(entry['primary_count'], entry['allocations'])}) | "
                f"{entry['strict_count']:,} / {entry['allocations']:,} | "
                f"{entry['exact_count']:,} / {entry['allocations']:,} | "
                f"{entry['classification']} | {ratio_text} |"
            )
        lines.extend(["", "Weighted per-allocation means (min–max):", ""])
        lines.append(
            "| Strategy | " + " | ".join(METRIC_LABELS[m] for m in METRICS) + " |"
        )
        lines.append("|---|" + "---:|" * len(METRICS))
        for strategy in STRATEGIES:
            entry = data["stats"][strategy]
            cells = []
            for metric in METRICS:
                stats = entry["metrics"][metric]
                cells.append(
                    f"{stats['mean']:.4f} ({stats['min']}–{stats['max']})"
                )
            lines.append(
                f"| {STRATEGY_LABELS[strategy]} | " + " | ".join(cells) + " |"
            )
        lines.append("")
    lines.extend(
        [
            "## Verification",
            "",
            f"The builder validated schema, protocol SHA-256 against `{PROTOCOL_REL}`, "
            "all listed relative source digests, both frozen study SHA-256 pins, ordered "
            f"{CASES}-case envelopes with {ELIGIBLE} base-GO cases and {REQUESTS} conflict-left "
            "requests per model, exact nonnegative integer bins with unique metric tuples, "
            f"strategy multiplicities (conflict-left 1, visibility cutoff-tie combinations, "
            f"uniform {analysis['uniform_allocations']:,}), reconciliation of new/lost/gained/"
            "avoided metrics, and conflict-left histogram values against its case rows. "
            "No raw frames, scripts, external resources or local paths are included.",
            "",
            "## Limitations",
            "",
            "- Post-hoc allocation on known development cases with access to the full batch "
            "of base observations; not an online policy and not a new experiment.",
            "- Fractions describe historical allocation combinations, never p-values, "
            "probabilities of real safety, independent trials or generalization.",
            "- D2 and M2 share cases and are reported separately; no pooling.",
            "- No causal, superiority, held-out or real-robot safety claim.",
            "",
            "Histogram bins are in `histogram.csv`; weighted summaries in `summary.csv`; "
            "case reference rows in `cases.csv`; the dashboard is `index.html`.",
            "",
        ]
    )
    return _csv_text("\n".join(lines))


def build(run: Path, payload: dict) -> Path:
    """Validate the B1 payload and write a new portable results directory."""
    run_path = Path(run)
    if not run_path.exists() or not run_path.is_dir():
        raise _fail("run directory does not exist")
    failed = run_path / "FAILED.txt"
    if failed.exists() or failed.is_symlink():
        raise _fail("run is marked failed by FAILED.txt")
    analysis = _analyze(payload, ROOT)
    files = {
        "index.html": _index_html(analysis),
        "summary.csv": _summary_csv(analysis),
        "histogram.csv": _histogram_csv(analysis),
        "cases.csv": _cases_csv(analysis),
        "report.md": _report_md(analysis),
        "protocol.md": analysis["protocol"],
    }
    checksum_lines = [
        f"{_sha256(files[name])}  {name}" for name in sorted(CONTENT_FILES)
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
