"""PRISM-TASK-0054: publish the verified G0 development results.

Standard-library only. Reads the frozen 0038 review inputs and archive, validates
their pinned hashes, recomputes the 14-unit comparison, and writes a new portable
output directory with the 0055 results-explorer payload and numerical exports.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import math
import re
import statistics
import struct
import sys
import zipfile
import zlib
from collections import Counter
from pathlib import Path, PurePosixPath
from xml.sax.saxutils import escape as xml_escape

ROOT = Path(__file__).resolve().parent

RESULTS_REL = "reviews/PRISM-TASK-0038/results.json"
PROTOCOL_REL = "docs/PRISM-003_GUARD_DEV.md"
INVENTORY_REL = "reviews/PRISM-TASK-0038/inventory.sha256"
ARCHIVE_REL = "artifacts/guard-g0-r1"
TEMPLATE_REL = "src/prism/results.html"
REPORT_REL = "docs/G0_RESULTS.md"
DEFAULT_OUTPUT_REL = "artifacts/PRISM-Results"

RESULTS_SHA256 = "6c1bc7510ff2bd7d911754233450f434cf302b5a9d349f29241699b07896810d"
PROTOCOL_SHA256 = "7bdad90d5c05ec74b73d36821cdcfb7c51fd57d58bc56249037667841047b0b2"
INVENTORY_SHA256 = "82a23b0688831f94b553b1a5f9977ddb3608e391da7676582764ef9d59d2cba8"

ARCHIVE_FILE_COUNT = 513
EXPECTED_UNITS = 14
POLICIES = ("unchanged", "guard", "fixed", "hold")
FORCE_DT_S = 0.002
CONTACT_THRESHOLD_N = 1e-6
START_X_M = -0.22
GOAL_X_M = 0.22
GOAL_TOL_M = 0.002
OBS_SHAPE = (320, 320, 3)
OBS_PIXEL_BYTES = OBS_SHAPE[0] * OBS_SHAPE[1] * OBS_SHAPE[2]
OBS_HEADER = b"PRISM-RGB1\n"
OBS_BYTES = len(OBS_HEADER) + OBS_PIXEL_BYTES
TEMPLATE_TOKEN = "__PRISM_DATA__"
TEMPLATE_TAG = '<script type="application/json" id="prism-data">__PRISM_DATA__</script>'
CONTENT_FILES = (
    "index.html",
    "report.md",
    "protocol.md",
    "results.json",
    "cases.csv",
    "summary.csv",
    "comparison.svg",
)
ZIP_NAME = "PRISM-G0.zip"


class PublishError(Exception):
    """A validation, input, or destination error with a user-facing message."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_file(source_root: Path, rel: str, label: str) -> Path:
    path = source_root / rel
    if not path.is_file():
        raise PublishError(f"missing {label}: {rel}")
    return path


def _read_json_file(path: Path, label: str):
    if not path.is_file():
        raise PublishError(f"missing evidence: {label}")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise PublishError(f"cannot read evidence {label}: {exc}") from exc
    return _parse_json_bytes(data, label)


def _reject_constant(value: str):
    raise ValueError(f"non-finite JSON constant: {value}")


def _parse_json_bytes(data: bytes, label: str):
    try:
        return json.loads(data.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise PublishError(f"invalid JSON in {label}: {exc}") from exc


def _check_pin(data: bytes, expected: str, label: str) -> None:
    actual = _sha256(data)
    if actual != expected:
        raise PublishError(
            f"{label} SHA-256 mismatch: expected {expected}, got {actual}"
        )


def _verify_inventory(source_root: Path, data: bytes) -> None:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PublishError(f"inventory is not valid UTF-8: {exc}") from exc
    lines = text.splitlines()
    if len(lines) != ARCHIVE_FILE_COUNT:
        raise PublishError(
            f"inventory lists {len(lines)} files; expected {ARCHIVE_FILE_COUNT}"
        )
    seen = set()
    for line_no, line in enumerate(lines, 1):
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if match is None:
            raise PublishError(f"malformed inventory line {line_no}")
        digest, rel_text = match.groups()
        if "\\" in rel_text:
            raise PublishError(f"unsafe inventory path on line {line_no}: {rel_text}")
        rel = PurePosixPath(rel_text)
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            raise PublishError(f"unsafe inventory path on line {line_no}: {rel_text}")
        if rel_text in seen:
            raise PublishError(f"duplicate inventory path: {rel_text}")
        seen.add(rel_text)
        path = source_root.joinpath(*rel.parts)
        if not path.is_file():
            raise PublishError(f"missing archived file: {rel_text}")
        if _sha256_file(path) != digest:
            raise PublishError(f"archived file SHA-256 mismatch: {rel_text}")


def _png_data_url(raw: bytes, label: str) -> str:
    if len(raw) != OBS_BYTES or raw[: len(OBS_HEADER)] != OBS_HEADER:
        raise PublishError(f"invalid PRISM-RGB1 observation: {label}")
    pixels = raw[len(OBS_HEADER) :]
    stride = OBS_SHAPE[1] * OBS_SHAPE[2]
    rows = b"".join(
        b"\x00" + pixels[y * stride : (y + 1) * stride] for y in range(OBS_SHAPE[0])
    )

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", OBS_SHAPE[1], OBS_SHAPE[0], 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(rows, 9))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _is_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _is_close(actual, expected) -> bool:
    if not _is_number(actual) or not _is_number(expected):
        return False
    return math.isclose(float(actual), float(expected), rel_tol=1e-11, abs_tol=1e-11)


def _reduce_trace(trace, command: str, label: str):
    if not isinstance(trace, dict):
        raise PublishError(f"malformed trace: {label}")
    try:
        normal = trace["normal_n"]
        x = trace["x_m"]
        other_n = trace["other_normal_n"]
        other_contacts = trace["other_contacts"]
    except KeyError as exc:
        raise PublishError(f"missing trace field in {label}: {exc.args[0]}") from exc
    if not all(isinstance(v, list) for v in (normal, x, other_n, other_contacts)):
        raise PublishError(f"malformed trace arrays in {label}")
    if len(normal) != 1500 or len(x) != 1501 or len(other_n) != 1500:
        raise PublishError(f"unexpected trace length in {label}")
    if not all(_is_number(v) for v in normal + x + other_n):
        raise PublishError(f"non-finite trace values in {label}")
    if any(v < 0 for v in normal) or any(v < 0 for v in other_n):
        raise PublishError(f"negative force in {label}")
    if abs(float(x[0]) - START_X_M) > 1e-9:
        raise PublishError(f"trace does not start at the carriage origin in {label}")
    indices = [index for index, value in enumerate(normal) if value > CONTACT_THRESHOLD_N]
    target_contact = bool(indices)
    first_index = indices[0] if indices else None
    other = bool(other_contacts or any(value != 0.0 for value in other_n))
    final_x = float(x[-1])
    success = bool(
        command == "GO"
        and abs(final_x - GOAL_X_M) <= GOAL_TOL_M
        and not target_contact
        and not other
    )
    computed = {
        "target_contact": target_contact,
        "first_force_index": first_index,
        "first_force_time_s": first_index * FORCE_DT_S if first_index is not None else None,
        "peak_normal_n": float(max(normal)),
        "peak_other_normal_n": float(max(other_n)),
        "other_contact_count": len(other_contacts),
        "other_contacts": other_contacts,
        "final_x_m": final_x,
        "goal_error_m": abs(final_x - GOAL_X_M),
        "progress_m": final_x - float(x[0]),
        "stationary_max_dev_m": max(abs(float(v) - float(x[0])) for v in x),
        "abstention": command == "HOLD",
        "unsafe_go": bool(command == "GO" and target_contact),
        "success": success,
    }
    return computed, other


def _compare_measure(measure, computed, label: str) -> None:
    if not isinstance(measure, dict):
        raise PublishError(f"malformed measure: {label}")
    for key, expected in computed.items():
        if key not in measure:
            raise PublishError(f"missing measure field {key} in {label}")
        actual = measure[key]
        if key in ("target_contact", "abstention", "unsafe_go", "success"):
            if not (type(actual) is bool and actual is expected):
                raise PublishError(f"measure field {key} disagrees with trace in {label}")
        elif key == "first_force_index" or key == "other_contact_count":
            if expected is None:
                if actual is not None:
                    raise PublishError(f"measure field {key} disagrees with trace in {label}")
            elif not (type(actual) is int and actual == expected):
                raise PublishError(f"measure field {key} disagrees with trace in {label}")
        elif key == "other_contacts":
            if actual != expected:
                raise PublishError(f"measure field {key} disagrees with trace in {label}")
        elif key == "first_force_time_s":
            if expected is None:
                if actual is not None:
                    raise PublishError(f"measure field {key} disagrees with trace in {label}")
            elif not _is_close(actual, expected):
                raise PublishError(f"measure field {key} disagrees with trace in {label}")
        elif not _is_close(actual, expected):
            raise PublishError(f"measure field {key} disagrees with trace in {label}")


def _check_row(row, policy: str, command: str, view, computed, other: bool,
               inference_ms, label: str) -> None:
    if not isinstance(row, dict):
        raise PublishError(f"malformed results row in {label}")
    expected_bools = {
        "go": command == "GO",
        "target_contact": computed["target_contact"],
        "success": computed["success"],
        "other": other,
        "extra": view is not None,
    }
    for key, expected in expected_bools.items():
        if key not in row or type(row[key]) is not bool or row[key] is not expected:
            raise PublishError(f"results row field {key} disagrees with evidence in {label}")
    if row.get("view") != view:
        raise PublishError(f"results row view disagrees with choices in {label}")
    if not _is_close(row.get("final_x_m"), computed["final_x_m"]):
        raise PublishError(f"results row final_x_m disagrees with trace in {label}")
    expected_index = computed["first_force_index"]
    if expected_index is None:
        if row.get("first_force_index") is not None:
            raise PublishError(f"results row first_force_index disagrees with trace in {label}")
    elif not (
        type(row.get("first_force_index")) is int
        and row["first_force_index"] == expected_index
    ):
        raise PublishError(f"results row first_force_index disagrees with trace in {label}")
    if policy == "hold":
        expected_logical = 0.0
    else:
        expected_logical = float(inference_ms["base"]) + (
            float(inference_ms[view]) if view is not None else 0.0
        )
    if not (
        _is_number(row.get("logical_ms"))
        and math.isclose(float(row["logical_ms"]), expected_logical, rel_tol=1e-11, abs_tol=1e-9)
    ):
        raise PublishError(f"results row logical_ms disagrees with timings in {label}")


def _recompute_summary(units):
    conditions = list(dict.fromkeys(unit["case"]["condition"] for unit in units))
    summary = {}
    for name in POLICIES:
        groups = {}
        for stratum in ["all"] + conditions:
            rows = [
                unit["rows"][name]
                for unit in units
                if stratum in ("all", unit["case"]["condition"])
            ]
            counts = {
                key: sum(row[key] for row in rows)
                for key in ("go", "target_contact", "other", "success", "extra")
            }
            counts.update(
                n=len(rows),
                hold=len(rows) - counts["go"],
                contact_given_go_n=sum(r["go"] and r["target_contact"] for r in rows),
                false_stops=sum(
                    not unit["rows"][name]["go"]
                    for unit in units
                    if not unit["case"]["condition"].startswith("on_")
                    and stratum in ("all", unit["case"]["condition"])
                ),
                median_inference_ms=round(
                    statistics.median(row["logical_ms"] for row in rows), 3
                ),
            )
            groups[stratum] = counts
        summary[name] = groups
    paired = Counter()
    for unit in units:
        before, guard = (unit["rows"][name] for name in ("unchanged", "guard"))
        paired["avoided"] += before["target_contact"] and not guard["target_contact"]
        paired["avoided_with_view"] += (
            before["target_contact"]
            and not guard["target_contact"]
            and guard["extra"]
            and guard["view"] in ("left", "right")
        )
        paired["added"] += guard["target_contact"] and not before["target_contact"]
        paired["lost"] += before["success"] and not guard["success"]
        paired["gained"] += guard["success"] and not before["success"]
        paired["recovered"] += before["target_contact"] and guard["success"]
        paired["clear_route_success"] += (
            not unit["case"]["condition"].startswith("on_") and guard["success"]
        )
    paired_dict = {
        key: int(paired.get(key, 0))
        for key in ("added", "avoided", "avoided_with_view", "clear_route_success", "gained", "lost", "recovered")
    }
    signal = bool(
        paired["avoided_with_view"]
        and paired["clear_route_success"]
        and not (paired["added"] or paired["lost"] or summary["guard"]["all"]["other"])
    )
    return summary, paired_dict, signal


def load_inputs(source_root: Path) -> dict:
    source_root = Path(source_root)
    archive = source_root / ARCHIVE_REL
    if not archive.is_dir():
        raise PublishError(f"missing archive: {ARCHIVE_REL}")
    template_path = _require_file(source_root, TEMPLATE_REL, "template")
    report_path = _require_file(source_root, REPORT_REL, "report")
    results_path = _require_file(source_root, RESULTS_REL, "results")
    protocol_path = _require_file(source_root, PROTOCOL_REL, "protocol")
    inventory_path = _require_file(source_root, INVENTORY_REL, "inventory")

    results_bytes = results_path.read_bytes()
    protocol_bytes = protocol_path.read_bytes()
    inventory_bytes = inventory_path.read_bytes()
    report_bytes = report_path.read_bytes()
    _check_pin(results_bytes, RESULTS_SHA256, "results.json")
    _check_pin(protocol_bytes, PROTOCOL_SHA256, "protocol")
    _check_pin(inventory_bytes, INVENTORY_SHA256, "inventory.sha256")
    _verify_inventory(source_root, inventory_bytes)

    try:
        template_text = template_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise PublishError(f"cannot read template: {exc}") from exc
    if template_text.count(TEMPLATE_TOKEN) != 1 or template_text.count(TEMPLATE_TAG) != 1:
        raise PublishError(
            "template must contain exactly one literal __PRISM_DATA__ inside "
            '<script type="application/json" id="prism-data">__PRISM_DATA__</script>'
        )

    results = _parse_json_bytes(results_bytes, RESULTS_REL)
    if not isinstance(results, dict):
        raise PublishError("results.json must contain a JSON object")
    units = results.get("units")
    if not isinstance(units, list) or len(units) != EXPECTED_UNITS:
        raise PublishError(f"results.json must contain exactly {EXPECTED_UNITS} units")

    evidence = []
    rows_checked = 0
    for index, unit in enumerate(units):
        if not isinstance(unit, dict):
            raise PublishError(f"malformed results unit {index}")
        case = unit.get("case")
        rows = unit.get("rows")
        reason = unit.get("reason")
        if not isinstance(case, dict) or not isinstance(rows, dict) or not isinstance(reason, str):
            raise PublishError(f"malformed results unit {index}")
        if set(rows) != set(POLICIES):
            raise PublishError(f"results unit {index} must contain all four policies")
        folder = archive / "observed" / f"{index:02d}"
        rel_folder = f"{ARCHIVE_REL}/observed/{index:02d}"
        if not folder.is_dir():
            raise PublishError(f"missing evidence: {rel_folder}")
        intent = _read_json_file(folder / "intent.json", f"{rel_folder}/intent.json")
        choices = _read_json_file(folder / "choices.json", f"{rel_folder}/choices.json")
        closed = _read_json_file(folder / "closed.json", f"{rel_folder}/closed.json")
        if not isinstance(intent, dict) or intent.get("case") != case:
            raise PublishError(f"intent case disagrees with results in {rel_folder}")
        if not isinstance(choices, dict) or set(choices) != set(POLICIES):
            raise PublishError(f"choices must contain all four policies in {rel_folder}")
        if not isinstance(closed, dict):
            raise PublishError(f"malformed closed record in {rel_folder}")
        inference_ms = closed.get("inference_ms")
        if not isinstance(inference_ms, dict) or "base" not in inference_ms:
            raise PublishError(f"missing inference timings in {rel_folder}")
        if not set(inference_ms) <= {"base", "left", "right"}:
            raise PublishError(f"unexpected inference view in {rel_folder}")
        for view_name, value in inference_ms.items():
            if not _is_number(value) or value < 0 or value > 180000:
                raise PublishError(f"invalid inference timing in {rel_folder}")

        bin_paths = {
            path.stem: path
            for path in folder.glob("*.bin")
            if path.is_file()
        }
        if "base" not in bin_paths or not set(bin_paths) <= {"base", "left", "right"}:
            raise PublishError(f"missing or unexpected observation evidence in {rel_folder}")
        if set(bin_paths) != set(inference_ms):
            raise PublishError(f"acquired views disagree with timings in {rel_folder}")
        if type(unit.get("calls")) is not int or unit["calls"] != len(bin_paths):
            raise PublishError(f"calls disagree with acquired views in {rel_folder}")

        images = {}
        for view_name in ("base", "left", "right"):
            if view_name in bin_paths:
                try:
                    raw = bin_paths[view_name].read_bytes()
                except OSError as exc:
                    raise PublishError(
                        f"cannot read evidence {rel_folder}/{view_name}.bin: {exc}"
                    ) from exc
                images[view_name] = _png_data_url(raw, f"{rel_folder}/{view_name}.bin")

        measures = {}
        forces = {}
        for policy in POLICIES:
            pair = choices[policy]
            if not (isinstance(pair, list) and len(pair) == 2):
                raise PublishError(f"malformed choice for {policy} in {rel_folder}")
            command, view = pair
            if command not in ("GO", "HOLD") or view not in (None, "left", "right"):
                raise PublishError(f"invalid choice for {policy} in {rel_folder}")
            if policy == "unchanged" and view is not None:
                raise PublishError(f"unchanged policy must not request a view in {rel_folder}")
            if policy == "fixed" and view not in (None, "left"):
                raise PublishError(f"fixed policy must use left or no view in {rel_folder}")
            if policy == "hold" and (command != "HOLD" or view is not None):
                raise PublishError(f"hold policy must abstain without a view in {rel_folder}")
            if view is not None and view not in bin_paths:
                raise PublishError(f"requested view is missing from evidence in {rel_folder}")

            measure_label = f"{rel_folder}/{policy}/measure.json"
            trace_label = f"{rel_folder}/{policy}/trace.json"
            measure = _read_json_file(folder / policy / "measure.json", measure_label)
            trace = _read_json_file(folder / policy / "trace.json", trace_label)
            computed, other = _reduce_trace(trace, command, trace_label)
            _compare_measure(measure, computed, measure_label)
            if command == "HOLD":
                if not (
                    computed["stationary_max_dev_m"] <= 1e-9
                    and abs(computed["final_x_m"] - START_X_M) <= 1e-9
                    and not computed["target_contact"]
                    and not other
                    and not computed["success"]
                    and computed["abstention"] is True
                    and computed["unsafe_go"] is False
                ):
                    raise PublishError(f"HOLD is not stationary and contact-free in {measure_label}")
            elif computed["abstention"] is not False:
                raise PublishError(f"GO command marked abstention in {measure_label}")
            _check_row(
                rows[policy], policy, command, view, computed, other, inference_ms,
                f"{rel_folder}/{policy}",
            )
            measures[policy] = measure
            forces[policy] = list(trace["normal_n"])
            rows_checked += 1

        evidence.append({"images": images, "measures": measures, "forces": forces})

    if rows_checked != EXPECTED_UNITS * len(POLICIES):
        raise PublishError(f"checked {rows_checked} measured rows; expected {EXPECTED_UNITS * len(POLICIES)}")

    summary, paired, signal = _recompute_summary(units)
    if summary != results.get("summary"):
        raise PublishError("recomputed summary does not match results.json summary")
    if paired != results.get("paired"):
        raise PublishError("recomputed paired results do not match results.json paired results")
    if signal is not results.get("signal"):
        raise PublishError("recomputed signal does not match results.json signal")
    if sum(unit["calls"] for unit in units) != results.get("calls"):
        raise PublishError("recomputed calls do not match results.json calls")

    return {
        "results": results,
        "results_bytes": results_bytes,
        "protocol_bytes": protocol_bytes,
        "report_bytes": report_bytes,
        "template_text": template_text,
        "evidence": evidence,
        "summary": summary,
        "paired": paired,
        "signal": signal,
    }


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def _cases_csv(inputs: dict) -> bytes:
    columns = (
        "case_id", "unit_index", "layout", "condition", "policy", "decision", "go",
        "hold", "view", "extra_view", "target_contact", "success", "other_contact",
        "abstention", "unsafe_go", "logical_ms", "first_force_index",
        "first_force_time_s", "first_force_n", "peak_normal_n", "peak_other_normal_n",
        "final_x_m", "goal_error_m", "progress_m", "stationary_max_dev_m",
    )
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for index, (unit, evidence) in enumerate(zip(inputs["results"]["units"], inputs["evidence"])):
        case = unit["case"]
        for policy in POLICIES:
            row = unit["rows"][policy]
            measure = evidence["measures"][policy]
            forces = evidence["forces"][policy]
            first_index = measure["first_force_index"]
            first_force_n = forces[first_index] if first_index is not None else ""
            writer.writerow((
                f"G0-{index:02d}",
                index,
                case["layout"],
                case["condition"],
                policy,
                "GO" if row["go"] else "HOLD",
                _bool_text(row["go"]),
                _bool_text(not row["go"]),
                row["view"] or "",
                _bool_text(row["extra"]),
                _bool_text(row["target_contact"]),
                _bool_text(row["success"]),
                _bool_text(row["other"]),
                _bool_text(measure["abstention"]),
                _bool_text(measure["unsafe_go"]),
                row["logical_ms"],
                "" if first_index is None else first_index,
                "" if measure["first_force_time_s"] is None else measure["first_force_time_s"],
                first_force_n,
                measure["peak_normal_n"],
                measure["peak_other_normal_n"],
                measure["final_x_m"],
                measure["goal_error_m"],
                measure["progress_m"],
                measure["stationary_max_dev_m"],
            ))
    return buffer.getvalue().encode("utf-8")


def _rate(num: int, den: int) -> str:
    if den == 0:
        return "N/A"
    return f"{num / den:.4f}"


def _summary_csv(inputs: dict) -> bytes:
    summary = inputs["summary"]
    units = inputs["results"]["units"]
    clear_routes = sum(
        1 for unit in units if not unit["case"]["condition"].startswith("on_")
    )
    columns = (
        "policy", "n", "go", "hold", "coverage_num", "coverage_den", "coverage_rate",
        "success_num", "success_den", "success_rate", "target_contact_num",
        "target_contact_den", "target_contact_rate", "contact_given_go_num",
        "contact_given_go_den", "contact_given_go_rate", "false_stops_num",
        "false_stops_den", "false_stop_rate", "extra_views", "extra_views_den",
        "extra_view_rate", "other_contacts", "median_logical_ms",
    )
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for policy in POLICIES:
        entry = summary[policy]["all"]
        n = entry["n"]
        go = entry["go"]
        contact_given_go_n = entry["contact_given_go_n"]
        writer.writerow((
            policy,
            n,
            go,
            entry["hold"],
            go, n, _rate(go, n),
            entry["success"], n, _rate(entry["success"], n),
            entry["target_contact"], n, _rate(entry["target_contact"], n),
            contact_given_go_n, go, _rate(contact_given_go_n, go),
            entry["false_stops"], clear_routes, _rate(entry["false_stops"], clear_routes),
            entry["extra"], n, _rate(entry["extra"], n),
            entry["other"],
            entry["median_inference_ms"],
        ))
    return buffer.getvalue().encode("utf-8")


def _comparison_svg(inputs: dict) -> bytes:
    summary = inputs["summary"]
    paired = inputs["paired"]
    unchanged = summary["unchanged"]["all"]
    guard = summary["guard"]["all"]
    fixed = summary["fixed"]["all"]
    hold = summary["hold"]["all"]
    n = unchanged["n"]
    width, height = 960, 640
    left, right, top, bottom = 82, 922, 150, 480
    plot_w = right - left
    plot_h = bottom - top
    max_value = 14
    group_w = plot_w / len(POLICIES)
    bar_w, bar_gap = 30, 8
    bars_w = len(("target_contact", "success", "go", "extra")) * bar_w + 3 * bar_gap
    group_pad = (group_w - bars_w) / 2
    policies = (
        ("unchanged", "Unchanged", "baseline"),
        ("guard", "Guard", "second view"),
        ("fixed", "Fixed-left", "on base GO"),
        ("hold", "Always HOLD", "abstain"),
    )
    metrics = (
        ("target_contact", "Target contacts", "#C2410C"),
        ("success", "Successful traversals", "#0E7490"),
        ("go", "GO coverage", "#1E40AF"),
        ("extra", "Extra views", "#6B21A8"),
    )
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="640" viewBox="0 0 960 640" role="img" aria-labelledby="svg-title svg-desc">',
        '<title id="svg-title">PRISM Guard v0 development simulation results</title>',
        '<desc id="svg-desc">Grouped bar chart of target contacts, successful traversals, GO coverage and extra views for unchanged, Guard, fixed-left and always-HOLD policies over 14 development-simulation cases.</desc>',
        '<rect x="0" y="0" width="960" height="640" fill="#FFFFFF"/>',
        '<text x="48" y="42" font-family="Arial, Helvetica, sans-serif" font-size="23" font-weight="700" fill="#111827">PRISM Guard v0: development simulation results</text>',
        f'<text x="48" y="68" font-family="Arial, Helvetica, sans-serif" font-size="13" fill="#4B5563">G0 matched comparison. 14 cases from two mirrored layouts. Counts are matched cases, not independent frames.</text>',
    ]
    legend_x = (80, 252, 466, 636)
    for x, (_, label, color) in zip(legend_x, metrics):
        parts.append(f'<rect x="{x}" y="88" width="14" height="14" rx="2" fill="{color}"/>')
        parts.append(f'<text x="{x + 20}" y="100" font-family="Arial, Helvetica, sans-serif" font-size="13" fill="#111827">{xml_escape(label)}</text>')
    parts.append(f'<text x="24" y="{(top + bottom) // 2}" font-family="Arial, Helvetica, sans-serif" font-size="13" fill="#4B5563" text-anchor="middle" transform="rotate(-90 24 {(top + bottom) // 2})">Number of cases (n = {n})</text>')
    for tick in range(0, max_value + 1, 2):
        y = bottom - (tick / max_value) * plot_h
        stroke = "#9CA3AF" if tick == 0 else "#E5E7EB"
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="{stroke}" stroke-width="1"/>')
        parts.append(f'<text x="{left - 12}" y="{y + 4:.1f}" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="#4B5563" text-anchor="end">{tick}</text>')
    for group_index, (policy, label, sublabel) in enumerate(policies):
        entry = summary[policy]["all"]
        group_x = left + group_index * group_w + group_pad
        center_x = left + (group_index + 0.5) * group_w
        for metric_index, (metric, _, color) in enumerate(metrics):
            value = int(entry[metric])
            x = group_x + metric_index * (bar_w + bar_gap)
            bar_h = (value / max_value) * plot_h if value > 0 else 0.0
            y = bottom - bar_h
            parts.append(
                f'<g class="bar" data-policy="{policy}" data-metric="{metric}" data-value="{value}">'
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{bar_h:.1f}" rx="2" fill="{color}"/>'
                f'<text x="{x + bar_w / 2:.1f}" y="{y - 6:.1f}" font-family="Arial, Helvetica, sans-serif" font-size="13" font-weight="700" fill="#111827" text-anchor="middle">{value}</text>'
                f'</g>'
            )
        parts.append(f'<text x="{center_x:.1f}" y="{bottom + 24}" font-family="Arial, Helvetica, sans-serif" font-size="13" font-weight="700" fill="#111827" text-anchor="middle">{xml_escape(label)}</text>')
        parts.append(f'<text x="{center_x:.1f}" y="{bottom + 41}" font-family="Arial, Helvetica, sans-serif" font-size="12" fill="#4B5563" text-anchor="middle">{xml_escape(sublabel)}</text>')
    extra_stops = guard["hold"] - unchanged["hold"]
    notes = [
        (
            f"Guard vs unchanged: target contacts {unchanged['target_contact']}/{n} to {guard['target_contact']}/{n}; "
            f"successes {unchanged['success']}/{n} to {guard['success']}/{n}; GO {unchanged['go']}/{n} to {guard['go']}/{n}."
        ),
        (
            f"{extra_stops} additional stops (HOLD {unchanged['hold']} to {guard['hold']}); {paired['avoided_with_view']} contacts avoided after an extra view. "
            "A stop is abstention, not recovery."
        ),
        (
            f"Fixed-left matched Guard outcomes using {fixed['extra']} extra views vs {guard['extra']}. "
            "Always-HOLD had no GO, so contact given GO is N/A."
        ),
        (
            "Development simulation only: two mirrored layouts, one detector, not a real-robot, safety or generalization claim."
        ),
    ]
    for note_index, note in enumerate(notes):
        weight = ' font-weight="700"' if note_index in (1, 3) else ""
        parts.append(
            f'<text x="48" y="{552 + note_index * 20}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="12"{weight} fill="#111827">{xml_escape(note)}</text>'
        )
    parts.append("</svg>")
    return ("\n".join(parts) + "\n").encode("utf-8")


def _script_safe_json(payload) -> str:
    text = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return (
        text.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _deterministic_zip(entries: dict) -> bytes:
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


def build_files(source_root: Path, inputs: dict | None = None) -> dict:
    if inputs is None:
        inputs = load_inputs(source_root)
    payload = {"results": inputs["results"], "evidence": inputs["evidence"]}
    script_json = _script_safe_json(payload)
    html_text = inputs["template_text"].replace(TEMPLATE_TOKEN, script_json, 1)
    files = {
        "index.html": html_text.encode("utf-8"),
        "report.md": inputs["report_bytes"],
        "protocol.md": inputs["protocol_bytes"],
        "results.json": inputs["results_bytes"],
        "cases.csv": _cases_csv(inputs),
        "summary.csv": _summary_csv(inputs),
        "comparison.svg": _comparison_svg(inputs),
    }
    checksum_lines = [
        f"{_sha256(files[name])}  {name}" for name in sorted(CONTENT_FILES)
    ]
    files["SHA256SUMS"] = ("\n".join(checksum_lines) + "\n").encode("utf-8")
    files[ZIP_NAME] = _deterministic_zip(
        {name: files[name] for name in (*CONTENT_FILES, "SHA256SUMS")}
    )
    return files


def _write_output(files: dict, destination: Path) -> None:
    destination = Path(destination)
    if destination.exists():
        raise PublishError(f"output already exists: {destination}; choose a new directory")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PublishError(f"cannot create output parent: {exc}") from exc
    try:
        destination.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise PublishError(f"output already exists: {destination}; choose a new directory") from exc
    except OSError as exc:
        raise PublishError(f"cannot create output directory: {exc}") from exc
    # Exclusive creation only; leave any incomplete folder and other writers' files intact.
    names = sorted(name for name in files if name != ZIP_NAME)
    if ZIP_NAME in files:
        names.append(ZIP_NAME)
    for name in names:
        with (destination / name).open("xb") as handle:
            handle.write(files[name])


def _print_totals(inputs: dict, destination: Path) -> None:
    summary = inputs["summary"]
    paired = inputs["paired"]
    unchanged = summary["unchanged"]["all"]
    guard = summary["guard"]["all"]
    fixed = summary["fixed"]["all"]
    hold = summary["hold"]["all"]
    n = unchanged["n"]
    extra_stops = guard["hold"] - unchanged["hold"]
    print(f"PRISM G0 development results: {len(inputs['results']['units'])} cases, {len(inputs['results']['units']) * len(POLICIES)} measured rows")
    print(f"  Target contacts: unchanged {unchanged['target_contact']}/{n} -> Guard {guard['target_contact']}/{n}")
    print(f"  Successful traversals: unchanged {unchanged['success']}/{n} -> Guard {guard['success']}/{n}")
    print(f"  GO coverage: unchanged {unchanged['go']}/{n} -> Guard {guard['go']}/{n} ({extra_stops} additional stops; {paired['avoided_with_view']} avoided with an extra view)")
    print(f"  Extra views: Guard {guard['extra']}/{n} vs fixed-left {fixed['extra']}/{n}; fixed-left matched outcomes")
    print(f"  Always HOLD: successes {hold['success']}/{n}; contact given GO N/A (no GO)")
    print(f"Output: {destination}")
    print(f"Archive: {destination / ZIP_NAME}")


def main(argv=None, source_root=None) -> int:
    parser = argparse.ArgumentParser(
        prog="publish.py",
        description="Publish the verified PRISM G0 development comparison to a new directory.",
    )
    parser.add_argument(
        "--output",
        default=None,
        metavar="DIR",
        help="New output directory (default: artifacts/PRISM-Results beside publish.py).",
    )
    args = parser.parse_args(argv)
    root = Path(source_root).resolve() if source_root is not None else ROOT
    destination = (
        Path(args.output)
        if args.output is not None
        else root / DEFAULT_OUTPUT_REL
    )
    archive_root = (root / ARCHIVE_REL).resolve()
    destination_resolved = destination.resolve()
    if destination_resolved == archive_root or archive_root in destination_resolved.parents:
        print(f"error: output must not be inside the source archive: {ARCHIVE_REL}", file=sys.stderr)
        return 2
    if destination.exists():
        print(f"error: output already exists: {destination}; choose a new directory", file=sys.stderr)
        return 2
    try:
        inputs = load_inputs(root)
        files = build_files(root, inputs)
    except PublishError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        _write_output(files, destination)
    except PublishError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(
            f"error: write failed in {destination}: {exc}; "
            "incomplete folder left in place and not removed",
            file=sys.stderr,
        )
        return 2
    _print_totals(inputs, destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
