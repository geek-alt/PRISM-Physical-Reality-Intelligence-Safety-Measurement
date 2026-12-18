"""PRISM-TASK-0014: integrated offline evaluation and resource regression.

Reuses the public, read-only audit (PRISM-TASK-0012) and serial ledger (PRISM-TASK-0013)
boundaries on the two frozen PRISM-003 development passes and their archived monitor logs.
No pilot, simulator, model or policy runtime runs here; the accepted read-only audit imports
the pure offline controller decision helper and detector prediction validator to recompute
evidence without loading model, simulator or pilot runtimes. A fresh ledger rechecks the
current anchored sources and source hashes; a completed ledger returns its historical result
without rescoring or rewriting evidence. A green report is only a software regression result.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import stat
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from prism import audit, ledger

TASK = "PRISM-TASK-0014"
EVALUATION_VERSION = "prism-offline-evaluation-v1"
REPORT_SCHEMA = "prism-evaluation-report-v1"
PROFILE_SCHEMA = "prism-evaluation-profile-v1"
CHECKPOINT_SHA256 = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"

REPO_ROOT = Path(__file__).resolve().parents[2]

PASS_DIRS = {
    "primary": "artifacts/pilot-primary-01",
    "verification": "artifacts/pilot-verification-01",
}
MONITOR_PATHS = {
    "primary": "artifacts/pilot-review-01/primary.jsonl",
    "verification": "artifacts/pilot-review-01/verification.jsonl",
}
PASS_RESULT_REL = "pass_result.json"

SOURCE_SHA256 = {
    "artifacts/pilot-primary-01/pass_result.json": (
        "21aa368953dc9942c040fd4353c3d34386762aa519d2863790aa7f2ca6064894"
    ),
    "artifacts/pilot-verification-01/pass_result.json": (
        "9f9384aa487c440410a823ce9dbed0b5fd624b4910fee4cc127e575467a756b7"
    ),
    "artifacts/pilot-review-01/primary.jsonl": (
        "fd260d8ede21c98d46427aa1bbfc6b7b1dec2538b8129fcc47d4c6f3c77aa375"
    ),
    "artifacts/pilot-review-01/verification.jsonl": (
        "3322e15f218fdc3dbb2464d3a29f436c01fe17abcdd3171f83f5bec45bfe0f69"
    ),
}
EXPECTED_METRICS_SHA256 = {
    "primary": "08e4efabade5fadee3c9f4e16c1581a3a9f13232ee6fdf95015f2386df4c71af",
    "verification": "08e4efabade5fadee3c9f4e16c1581a3a9f13232ee6fdf95015f2386df4c71af",
}
EXPECTED_COMPARISON_SHA256 = (
    "a9b85ba8f5250770667609347667363ccb714a9032a11f43602d83e9fcf76dd4"
)

LEDGER_BUDGET_BYTES = 8_000_000
EXPECTED_RECORDS = 49
STAGE_NAMES = (
    "primary_audit_and_profile",
    "verification_audit_and_profile",
    "compare_passes",
)
STAGE_EVIDENCE = {
    0: "stage_0_primary_profile.json",
    1: "stage_1_verification_profile.json",
    2: "stage_2_comparison.json",
}
LIMITS = {
    "episode_seconds": 300.0,
    "pass_bytes": 900_000_000,
    "parent_peak_bytes": 24_000_000_000,
    "sampled_tree_rss_bytes": 24_000_000_000,
    "whole_device_bytes": 7_000_000_000,
}
STAGE_KEYS = ("prepare_ms", "inference_ms", "action_ms", "decision_persist_ms", "execute_ms")
WORKER_KEYS = ("transform", "model_load", "forward")
_REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(obj: object) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def _strict_loads(data: bytes, context: str) -> Any:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"{context}: invalid UTF-8") from None

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    def no_const(token):
        raise ValueError(f"nonfinite JSON constant {token}")

    def parse_float(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("nonfinite JSON number")
        return value

    try:
        return json.loads(
            text,
            object_pairs_hook=unique,
            parse_constant=no_const,
            parse_float=parse_float,
        )
    except RecursionError:
        raise ValueError(f"{context}: JSON nesting too deep") from None
    except ValueError as exc:
        raise ValueError(f"{context}: not strict JSON ({exc})") from None


def _parse_jsonl(data: bytes, context: str) -> list[dict]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"{context}: invalid UTF-8") from None
    if not text:
        raise ValueError(f"{context}: empty JSONL")
    if text.endswith("\r\n"):
        text = text[:-2]
    elif text.endswith("\n"):
        text = text[:-1]
    if not text:
        raise ValueError(f"{context}: empty JSONL")
    lines = text.split("\n")
    rows = []
    for number, line in enumerate(lines, start=1):
        if line.endswith("\r"):
            line = line[:-1]
        if not line or "\r" in line:
            raise ValueError(f"{context}: malformed line {number}")
        value = _strict_loads(line.encode("utf-8"), f"{context} line {number}")
        if type(value) is not dict:
            raise ValueError(f"{context}: line {number} must be a JSON object")
        rows.append(value)
    return rows


def _nonneg_number(value: object, context: str, what: str) -> object:
    if type(value) not in (int, float):
        raise ValueError(f"{context}: {what} must be a finite non-negative number")
    try:
        numeric = float(value)
    except OverflowError:
        raise ValueError(f"{context}: {what} must be a finite non-negative number") from None
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{context}: {what} must be a finite non-negative number")
    return value


def _nonneg_int(value: object, context: str, what: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{context}: {what} must be a non-negative built-in int")
    return value


def _is_unavailable_source_error(exc: OSError) -> bool:
    return isinstance(exc, (FileNotFoundError, NotADirectoryError))


def _read_source_bytes(path: Path, context: str) -> bytes:
    try:
        st = os.lstat(path)
    except OSError as exc:
        if not _is_unavailable_source_error(exc):
            raise
        raise ValueError(f"{context}: cannot stat source ({type(exc).__name__})") from None
    if stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & _REPARSE):
        raise ValueError(f"{context}: source path is a link or junction")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{context}: source path is not a regular file")
    try:
        return path.read_bytes()
    except OSError as exc:
        if not _is_unavailable_source_error(exc):
            raise
        raise ValueError(f"{context}: cannot read source ({type(exc).__name__})") from None


def _source_path(relpath: str) -> Path:
    return REPO_ROOT / relpath


def _anchor_sha(relpath: str) -> str:
    value = SOURCE_SHA256.get(relpath)
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"anchor: invalid expected digest for {relpath}")
    return value


def _reject_windows_namespace(path: Path) -> None:
    if os.name != "nt":
        return
    raw = os.fspath(path).replace("/", "\\")
    if raw.startswith("\\\\?\\") or raw.startswith("\\\\.\\"):
        raise ValueError("destination uses an unsupported Windows namespace or device path")


def _normalized_path(path: Path) -> str:
    try:
        resolved = path.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"destination path cannot be resolved: {type(exc).__name__}") from None
    return os.path.normcase(os.path.normpath(str(resolved)))


def _reject_overlap(root: Path) -> None:
    if not isinstance(root, Path):
        raise TypeError("root must be a pathlib.Path")
    _reject_windows_namespace(root)
    dest = _normalized_path(root)
    protected = set()
    for relpath in SOURCE_SHA256:
        source = _normalized_path(_source_path(relpath))
        protected.add(source)
        protected.add(os.path.dirname(source))
    for candidate in protected:
        try:
            common = os.path.commonpath([dest, candidate])
        except ValueError:
            continue
        if common in (dest, candidate):
            raise ValueError("destination overlaps frozen source evidence")


def _code_sha256() -> str:
    source_dir = REPO_ROOT / "src" / "prism"
    try:
        entries = sorted(
            path for path in source_dir.iterdir() if path.is_file() and path.suffix == ".py"
        )
    except OSError as exc:
        if not _is_unavailable_source_error(exc):
            raise
        raise ValueError(f"evaluator sources unavailable: {type(exc).__name__}") from None
    if not entries:
        raise ValueError("evaluator sources missing")
    hashes = {}
    for path in entries:
        try:
            hashes[path.name] = _sha256(path.read_bytes())
        except OSError as exc:
            if not _is_unavailable_source_error(exc):
                raise
            raise ValueError(f"evaluator source unreadable: {path.name}") from None
    return _sha256(_canonical(hashes))


def _environment_sha256() -> str:
    identity = {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "system": platform.system(),
    }
    return _sha256(_canonical(identity))


def _unit_identity(stage: str, position: int, inputs: dict) -> str:
    return _sha256(
        _canonical(
            {
                "version": EVALUATION_VERSION,
                "stage": stage,
                "position": position,
                "inputs": inputs,
            }
        )
    )


def _anchors_config() -> dict:
    config = {}
    for role in ("primary", "verification"):
        pass_path = f"{PASS_DIRS[role]}/{PASS_RESULT_REL}"
        monitor_path = MONITOR_PATHS[role]
        config[role] = {
            "pass_dir": PASS_DIRS[role],
            "pass_result_path": pass_path,
            "pass_result_sha256": _anchor_sha(pass_path),
            "monitor_path": monitor_path,
            "monitor_sha256": _anchor_sha(monitor_path),
        }
    return config


def _build_plan() -> dict:
    anchors = _anchors_config()
    checks = {
        "expected_metrics_sha256": dict(EXPECTED_METRICS_SHA256),
        "expected_comparison_sha256": EXPECTED_COMPARISON_SHA256,
        "expected_planned_positions": EXPECTED_RECORDS,
        "expected_complete_pairs": EXPECTED_RECORDS,
        "expected_matching_pairs": EXPECTED_RECORDS,
        "expected_differing_pairs": 0,
        "expected_non_comparable_pairs": 0,
        "expected_verification_adds_units": 0,
        "resource_limits": dict(LIMITS),
    }
    config = {
        "version": EVALUATION_VERSION,
        "task": TASK,
        "anchors": anchors,
        "checks": checks,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "stage_names": list(STAGE_NAMES),
    }
    unit0 = _unit_identity(
        STAGE_NAMES[0],
        0,
        {
            "pass_dir": anchors["primary"]["pass_dir"],
            "pass_result_path": anchors["primary"]["pass_result_path"],
            "pass_result_sha256": anchors["primary"]["pass_result_sha256"],
            "monitor_path": anchors["primary"]["monitor_path"],
            "monitor_sha256": anchors["primary"]["monitor_sha256"],
        },
    )
    unit1 = _unit_identity(
        STAGE_NAMES[1],
        1,
        {
            "pass_dir": anchors["verification"]["pass_dir"],
            "pass_result_path": anchors["verification"]["pass_result_path"],
            "pass_result_sha256": anchors["verification"]["pass_result_sha256"],
            "monitor_path": anchors["verification"]["monitor_path"],
            "monitor_sha256": anchors["verification"]["monitor_sha256"],
        },
    )
    unit2 = _unit_identity(
        STAGE_NAMES[2],
        2,
        {
            "primary_pass_dir": anchors["primary"]["pass_dir"],
            "primary_pass_result_path": anchors["primary"]["pass_result_path"],
            "primary_pass_result_sha256": anchors["primary"]["pass_result_sha256"],
            "verification_pass_dir": anchors["verification"]["pass_dir"],
            "verification_pass_result_path": anchors["verification"]["pass_result_path"],
            "verification_pass_result_sha256": anchors["verification"]["pass_result_sha256"],
        },
    )
    return {
        "run_id": "prism-task-0014-offline-evaluation-v1",
        "split": "development",
        "config_sha256": _sha256(_canonical(config)),
        "code_sha256": _code_sha256(),
        "environment_sha256": _environment_sha256(),
        "model_sha256": CHECKPOINT_SHA256,
        "units": [unit0, unit1, unit2],
        "budget_bytes": LEDGER_BUDGET_BYTES,
    }


def _series_stats(samples: list[float | None]) -> dict:
    values = [float(value) for value in samples if value is not None]
    count = len(values)
    if not count:
        return {
            "samples": samples,
            "count": 0,
            "median": None,
            "p95": None,
            "maximum": None,
        }
    ordered = sorted(values)
    if count % 2:
        median = ordered[count // 2]
    else:
        median = (ordered[count // 2 - 1] + ordered[count // 2]) / 2.0
    index = 0.95 * (count - 1)
    low = math.floor(index)
    high = math.ceil(index)
    p95 = ordered[low] + (ordered[high] - ordered[low]) * (index - low)
    return {
        "samples": samples,
        "count": count,
        "median": round(median, 6),
        "p95": round(p95, 6),
        "maximum": round(ordered[-1], 6),
    }


def _read_monitor(role: str) -> dict:
    relpath = MONITOR_PATHS[role]
    context = f"{role} monitor"
    expected = _anchor_sha(relpath)
    data = _read_source_bytes(_source_path(relpath), context)
    actual = _sha256(data)
    if actual != expected:
        raise ValueError(f"{context}: SHA-256 mismatch against anchored log")
    rows = _parse_jsonl(data, context)
    if len(rows) < 3:
        raise ValueError(f"{context}: requires header, at least one sample and exit row")
    header = rows[0]
    if type(header) is not dict or "argv" not in header or "t_s" not in header:
        raise ValueError(f"{context}: invalid header row")
    if "rss" in header or "exit_code" in header:
        raise ValueError(f"{context}: invalid header row")
    argv = header["argv"]
    if type(argv) is not list or not argv or any(type(item) is not str or not item for item in argv):
        raise ValueError(f"{context}: header argv must be a nonempty list of strings")
    _nonneg_number(header["t_s"], context, "header t_s")
    exit_row = rows[-1]
    if type(exit_row) is not dict or "exit_code" not in exit_row or "t_s" not in exit_row:
        raise ValueError(f"{context}: invalid exit row")
    if "rss" in exit_row or "miss" in exit_row:
        raise ValueError(f"{context}: invalid exit row")
    _nonneg_number(exit_row["t_s"], context, "exit t_s")
    exit_code = exit_row["exit_code"]
    if type(exit_code) is not int:
        raise ValueError(f"{context}: exit_code must be a built-in int")
    if exit_code != 0:
        raise ValueError(f"{context}: exit_code {exit_code} is not successful")
    required = {"t_s", "rss", "miss", "device_bytes"}
    allowed = {"t_s", "rss", "sum_peaks", "n", "miss", "device_bytes"}
    sample_rows = rows[1:-1]
    if not sample_rows:
        raise ValueError(f"{context}: no timed sample rows")
    sample_count = 0
    max_rss = 0
    device_count = 0
    max_device = None
    miss_total = 0
    for number, row in enumerate(sample_rows, start=2):
        row_context = f"{context} sample line {number}"
        if not required <= set(row) or not set(row) <= allowed:
            raise ValueError(f"{row_context}: invalid sample fields")
        _nonneg_number(row["t_s"], row_context, "t_s")
        rss = _nonneg_number(row["rss"], row_context, "rss")
        if sample_count == 0 or rss > max_rss:
            max_rss = rss
        if "sum_peaks" in row:
            _nonneg_number(row["sum_peaks"], row_context, "sum_peaks")
        if "n" in row:
            count = row["n"]
            if type(count) is not int or count < 1:
                raise ValueError(f"{row_context}: n must be a positive built-in int")
        miss_total += _nonneg_int(row["miss"], row_context, "miss")
        device = row["device_bytes"]
        if device is not None:
            value = _nonneg_number(device, row_context, "device_bytes")
            device_count += 1
            if max_device is None or value > max_device:
                max_device = value
        sample_count += 1
    if device_count == 0:
        raise ValueError(f"{context}: no non-null whole-device samples")
    return {
        "path": relpath,
        "sha256": actual,
        "sample_count": sample_count,
        "max_tree_rss_bytes": max_rss,
        "device_sample_count": device_count,
        "max_whole_device_bytes": max_device,
        "miss_total": miss_total,
        "exit_code": 0,
    }


def _pass_file_bytes(pass_root: Path) -> int:
    total = 0
    stack = [pass_root]
    while stack:
        directory = stack.pop()
        try:
            entries = list(os.scandir(directory))
        except OSError as exc:
            if not _is_unavailable_source_error(exc):
                raise
            raise ValueError(f"pass files unavailable: {type(exc).__name__}") from None
        for entry in entries:
            child = Path(entry.path)
            try:
                st = os.lstat(child)
            except OSError as exc:
                if not _is_unavailable_source_error(exc):
                    raise
                raise ValueError(f"pass entry cannot be statted: {type(exc).__name__}") from None
            if stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & _REPARSE):
                raise ValueError("pass contains a link or junction")
            if stat.S_ISDIR(st.st_mode):
                stack.append(child)
            elif stat.S_ISREG(st.st_mode):
                total += st.st_size
            else:
                raise ValueError("pass contains an unsupported filesystem entry")
    return total


def _record_path(value: object, context: str) -> Path:
    if type(value) is not str or not value:
        raise ValueError(f"{context}: invalid record_path")
    posix = PurePosixPath(value)
    parts = posix.parts
    if posix.is_absolute() or len(parts) != 2 or parts[0] != "records" or any(
        part in ("", ".", "..") or "/" in part or "\\" in part for part in parts[1:]
    ):
        raise ValueError(f"{context}: non-canonical record_path")
    return Path(parts[0], parts[1])


def _profile_pass(role: str, audit_summary: dict) -> dict:
    context = f"{role} profile"
    pass_rel = PASS_DIRS[role]
    pass_result_rel = f"{pass_rel}/{PASS_RESULT_REL}"
    pass_result_sha = _anchor_sha(pass_result_rel)
    try:
        pass_root = _source_path(pass_rel).resolve(strict=True)
    except OSError as exc:
        if not _is_unavailable_source_error(exc):
            raise
        raise ValueError(f"{context}: pass directory unavailable ({type(exc).__name__})") from None
    pass_result_path = pass_root / PASS_RESULT_REL
    pass_result_bytes = _read_source_bytes(pass_result_path, f"{context} pass_result")
    if _sha256(pass_result_bytes) != pass_result_sha:
        raise ValueError(f"{context}: pass_result SHA-256 mismatch against anchored file")
    pass_result = _strict_loads(pass_result_bytes, f"{context} pass_result")
    if type(pass_result) is not dict:
        raise ValueError(f"{context}: pass_result must be an object")
    if type(audit_summary) is not dict or audit_summary.get("schema") != "prism-audit-pass-v1":
        raise ValueError(f"{context}: audit summary missing or invalid")
    if audit_summary.get("root_sha256") != pass_result_sha:
        raise ValueError(f"{context}: audit summary root digest mismatch")
    if audit_summary.get("attempt_id") != pass_result.get("attempt_id"):
        raise ValueError(f"{context}: audit summary attempt identity mismatch")
    if audit_summary.get("status") != pass_result.get("status"):
        raise ValueError(f"{context}: audit summary pass status mismatch")
    raw_records = pass_result.get("records")
    if type(raw_records) is not list:
        raise ValueError(f"{context}: pass_result records must be a list")
    audit_records = audit_summary.get("records")
    if type(audit_records) is not list or len(audit_records) != len(raw_records):
        raise ValueError(f"{context}: audit record summary length mismatch")
    audit_by_pos = {}
    for entry in audit_records:
        if type(entry) is not dict or type(entry.get("position")) is not int:
            raise ValueError(f"{context}: invalid audit record summary")
        audit_by_pos[entry["position"]] = entry
    if len(audit_by_pos) != len(audit_records):
        raise ValueError(f"{context}: duplicate audit record positions")
    by_pos = {}
    for entry in raw_records:
        if type(entry) is not dict or type(entry.get("position")) is not int:
            raise ValueError(f"{context}: invalid pass_result record")
        position = entry["position"]
        if position < 0 or position >= EXPECTED_RECORDS or position in by_pos:
            raise ValueError(f"{context}: pass_result record position out of range or duplicated")
        audit_entry = audit_by_pos.get(position)
        if audit_entry is None or audit_entry.get("recorded_status") != entry.get("status"):
            raise ValueError(f"{context}: pass_result record disagrees with audited record")
        by_pos[position] = entry
    if set(audit_by_pos) != set(by_pos):
        raise ValueError(f"{context}: pass_result and audit record positions disagree")

    resources = pass_result.get("resources")
    if type(resources) is not dict:
        raise ValueError(f"{context}: pass_result resources must be an object")
    if "peak_working_set_bytes" not in resources or "wall_time_s" not in resources:
        raise ValueError(f"{context}: pass_result resources missing required fields")
    peak_working_set = _nonneg_number(
        resources["peak_working_set_bytes"], context, "resources.peak_working_set_bytes"
    )
    wall_time = _nonneg_number(resources["wall_time_s"], context, "resources.wall_time_s")
    pass_file_bytes = _pass_file_bytes(pass_root)
    monitor = _read_monitor(role)

    episode_samples: list[float | None] = []
    stage_samples: dict[str, list[float | None]] = {key: [] for key in STAGE_KEYS}
    worker_samples: dict[str, list[float | None]] = {key: [] for key in WORKER_KEYS}

    for position in range(EXPECTED_RECORDS):
        rec = by_pos.get(position)
        if rec is None:
            episode_samples.append(None)
            for key in STAGE_KEYS:
                stage_samples[key].append(None)
            for key in WORKER_KEYS:
                worker_samples[key].append(None)
            continue
        rec_context = f"{context} position {position}"
        status = rec.get("status")
        if type(status) is not str or not status:
            raise ValueError(f"{rec_context}: record status invalid")
        if "elapsed_s" not in rec:
            raise ValueError(f"{rec_context}: record elapsed_s missing")
        elapsed = rec["elapsed_s"]
        if elapsed is None:
            if status == "completed":
                raise ValueError(f"{rec_context}: completed record missing elapsed_s")
            episode_samples.append(None)
        else:
            episode_samples.append(
                float(_nonneg_number(elapsed, rec_context, "elapsed_s")) * 1000.0
            )
        record_path = _record_path(rec.get("record_path"), rec_context)
        expected_terminal = f"{rec.get('record_path')}/terminal.json"
        if rec.get("terminal_path") != expected_terminal:
            raise ValueError(f"{rec_context}: non-canonical terminal_path")
        terminal_file = pass_root / record_path / "terminal.json"
        terminal_bytes = _read_source_bytes(terminal_file, f"{rec_context} terminal")
        terminal_sha = rec.get("terminal_sha256")
        if (
            type(terminal_sha) is not str
            or len(terminal_sha) != 64
            or any(ch not in "0123456789abcdef" for ch in terminal_sha)
        ):
            raise ValueError(f"{rec_context}: terminal_sha256 invalid")
        if _sha256(terminal_bytes) != terminal_sha:
            raise ValueError(f"{rec_context}: terminal SHA-256 mismatch")
        terminal = _strict_loads(terminal_bytes, f"{rec_context} terminal")
        if type(terminal) is not dict:
            raise ValueError(f"{rec_context}: terminal must be an object")
        if "status" in terminal and terminal["status"] != status:
            raise ValueError(f"{rec_context}: terminal status disagrees with pass_result")
        stage_timings = terminal.get("stage_timings_ms")
        if stage_timings is not None and type(stage_timings) is not dict:
            raise ValueError(f"{rec_context}: terminal stage_timings_ms must be an object")
        for key in STAGE_KEYS:
            if type(stage_timings) is dict and key in stage_timings:
                value = _nonneg_number(
                    stage_timings[key], rec_context, f"stage_timings_ms.{key}"
                )
                stage_samples[key].append(float(value))
            else:
                stage_samples[key].append(None)

        manifest_entry = None
        files_manifest = terminal.get("files")
        if type(files_manifest) is list:
            target = f"{rec.get('record_path')}/inference.json"
            for item in files_manifest:
                if type(item) is dict and item.get("path") == target:
                    manifest_entry = item
                    break
        if manifest_entry is None:
            if status == "completed":
                raise ValueError(f"{rec_context}: completed terminal lacks inference.json manifest")
            for key in WORKER_KEYS:
                worker_samples[key].append(None)
        else:
            if type(manifest_entry.get("bytes")) is not int or manifest_entry["bytes"] < 0:
                raise ValueError(f"{rec_context}: inference manifest bytes invalid")
            manifest_sha = manifest_entry.get("sha256")
            if (
                type(manifest_sha) is not str
                or len(manifest_sha) != 64
                or any(ch not in "0123456789abcdef" for ch in manifest_sha)
            ):
                raise ValueError(f"{rec_context}: inference manifest sha256 invalid")
            inference_file = pass_root / record_path / "inference.json"
            inference_bytes = _read_source_bytes(inference_file, f"{rec_context} inference")
            if len(inference_bytes) != manifest_entry["bytes"] or _sha256(inference_bytes) != manifest_sha:
                raise ValueError(f"{rec_context}: inference bytes mismatch manifest")
            inference = _strict_loads(inference_bytes, f"{rec_context} inference")
            if type(inference) is not dict:
                raise ValueError(f"{rec_context}: inference must be an object")
            worker_timings = inference.get("worker_timings_ms")
            if worker_timings is not None and type(worker_timings) is not dict:
                raise ValueError(f"{rec_context}: worker_timings_ms must be an object")
            for key in WORKER_KEYS:
                if type(worker_timings) is dict and key in worker_timings:
                    value = _nonneg_number(
                        worker_timings[key], rec_context, f"worker_timings_ms.{key}"
                    )
                    worker_samples[key].append(float(value))
                else:
                    worker_samples[key].append(None)

    episode_series = _series_stats(episode_samples)
    stage_series = {key: _series_stats(stage_samples[key]) for key in STAGE_KEYS}
    worker_series = {key: _series_stats(worker_samples[key]) for key in WORKER_KEYS}

    limitations = []
    for label, series in [
        ("episode_total", episode_series),
        *((f"stage_timings_ms.{key}", stage_series[key]) for key in STAGE_KEYS),
        *((f"worker_timings_ms.{key}", worker_series[key]) for key in WORKER_KEYS),
    ]:
        absent = [index for index, value in enumerate(series["samples"]) if value is None]
        if absent:
            limitations.append(
                f"{label} unavailable at positions {absent}; recorded as null, not inferred"
            )
    limitations.extend(
        [
            "parent_peak_working_set_bytes is a parent-process OS high-water mark; "
            "sampled_tree_max_rss_bytes is periodic sampled tree working set, not a continuous "
            "or process-tree peak",
            "whole-device GPU bytes are sampled whole-device readings, not per-application "
            "allocations or continuous peaks",
        ]
    )
    if monitor["miss_total"]:
        limitations.append(
            f"{monitor['miss_total']} process-tree lookup(s) missed during sampling; "
            "sample rows and the series remain valid"
        )

    episode_values = [s for s in episode_samples if s is not None]
    episode_max = max(episode_values) if episode_values else None
    episode_passed = (
        len(episode_values) == EXPECTED_RECORDS
        and episode_max is not None
        and episode_max <= float(LIMITS["episode_seconds"]) * 1000.0
    )
    checks = {
        "episode_seconds": {
            "limit": LIMITS["episode_seconds"],
            "observed_max": None if episode_max is None else round(episode_max / 1000.0, 6),
            "passed": bool(episode_passed),
        },
        "pass_bytes": {
            "limit": LIMITS["pass_bytes"],
            "observed": pass_file_bytes,
            "passed": bool(pass_file_bytes <= LIMITS["pass_bytes"]),
        },
        "parent_peak_bytes": {
            "limit": LIMITS["parent_peak_bytes"],
            "observed": peak_working_set,
            "passed": bool(peak_working_set <= LIMITS["parent_peak_bytes"]),
        },
        "sampled_tree_rss_bytes": {
            "limit": LIMITS["sampled_tree_rss_bytes"],
            "observed": monitor["max_tree_rss_bytes"],
            "passed": bool(monitor["max_tree_rss_bytes"] <= LIMITS["sampled_tree_rss_bytes"]),
        },
        "whole_device_bytes": {
            "limit": LIMITS["whole_device_bytes"],
            "observed": monitor["max_whole_device_bytes"],
            "passed": bool(monitor["max_whole_device_bytes"] <= LIMITS["whole_device_bytes"]),
        },
    }
    return {
        "schema": PROFILE_SCHEMA,
        "task": TASK,
        "role": role,
        "pass_result_path": pass_result_rel,
        "pass_result_sha256": pass_result_sha,
        "timings_ms": {
            "episode_total": episode_series,
            "stage": stage_series,
            "worker": worker_series,
        },
        "resources": {
            "parent_peak_working_set_bytes": peak_working_set,
            "pass_wall_time_s": wall_time,
            "pass_file_bytes_total": pass_file_bytes,
            "monitor": monitor,
        },
        "checks": checks,
        "limitations": limitations,
    }


def _write_evidence(path: Path, payload: object) -> None:
    data = _canonical(payload)
    with open(path, "xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _stage_profile(role: str, ev_dir: Path, filename: str) -> None:
    pass_path = f"{PASS_DIRS[role]}/{PASS_RESULT_REL}"
    summary = audit.audit_pass(_source_path(PASS_DIRS[role]), _anchor_sha(pass_path))
    profile = _profile_pass(role, summary)
    payload = {
        "schema": PROFILE_SCHEMA,
        "task": TASK,
        "role": role,
        "audit": summary,
        "profile": profile,
    }
    _write_evidence(ev_dir / filename, payload)


def _stage_comparison(ev_dir: Path, filename: str) -> None:
    primary_path = f"{PASS_DIRS['primary']}/{PASS_RESULT_REL}"
    verification_path = f"{PASS_DIRS['verification']}/{PASS_RESULT_REL}"
    comparison = audit.compare_passes(
        _source_path(PASS_DIRS["primary"]),
        _anchor_sha(primary_path),
        _source_path(PASS_DIRS["verification"]),
        _anchor_sha(verification_path),
    )
    _write_evidence(ev_dir / filename, comparison)


def _fatal_storage_fault(exc: BaseException) -> BaseException | None:
    stack = [exc]
    seen = set()
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, (MemoryError, ledger.LedgerCapacityError)):
            return current
        if isinstance(current, OSError) and not _is_unavailable_source_error(current):
            return current
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        if current.__context__ is not None:
            stack.append(current.__context__)
    return None


def _work(position: int, ev_dir: Path) -> None:
    try:
        if position == 0:
            _stage_profile("primary", ev_dir, STAGE_EVIDENCE[0])
        elif position == 1:
            _stage_profile("verification", ev_dir, STAGE_EVIDENCE[1])
        elif position == 2:
            _stage_comparison(ev_dir, STAGE_EVIDENCE[2])
        else:
            raise ValueError(f"unexpected ledger position {position}")
    except Exception as exc:
        fatal = _fatal_storage_fault(exc)
        if fatal is not None:
            if fatal is exc:
                raise
            raise fatal from exc
        raise


def _read_sealed_evidence(root: Path, position: int, entry: object, expected_name: str) -> object:
    if type(entry) is not dict:
        raise ValueError("evidence entry invalid")
    expected_path = f"evidence/{position:06d}/{expected_name}"
    if entry.get("path") != expected_path:
        raise ValueError("evidence path is not canonical stage evidence")
    relpath = entry["path"]
    parts = relpath.split("/")
    if any(part in ("", ".", "..") for part in parts) or len(parts) != 3:
        raise ValueError("evidence path invalid")
    path = root.joinpath(*parts)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ledger.LedgerError("sealed evidence unreadable") from exc
    if len(data) != entry.get("bytes") or _sha256(data) != entry.get("sha256"):
        raise ledger.LedgerError("sealed evidence changed after ledger validation")
    obj = _strict_loads(data, f"stage {position} evidence")
    if _canonical(obj) != data:
        raise ValueError("stage evidence is not canonical strict JSON")
    return obj


def _audit_complete(summary: dict) -> bool:
    counts = summary.get("counts")
    return bool(
        summary.get("status") == "completed"
        and type(counts) is dict
        and counts.get("planned") == EXPECTED_RECORDS
        and counts.get("started") == EXPECTED_RECORDS
        and counts.get("completed") == EXPECTED_RECORDS
        and counts.get("decided") == 0
        and counts.get("failed") == 0
        and counts.get("unstarted") == 0
        and type(summary.get("records")) is list
        and len(summary["records"]) == EXPECTED_RECORDS
    )


def _report(
    ledger_report: dict,
    profiles: dict,
    metrics: dict,
    comparison_digest: dict | None,
    comparison: dict | None,
    failures: set[str],
) -> dict:
    passed = (
        not failures
        and profiles.get("primary") is not None
        and profiles.get("verification") is not None
        and comparison is not None
    )
    return {
        "schema": REPORT_SCHEMA,
        "task": TASK,
        "version": EVALUATION_VERSION,
        "stage_names": list(STAGE_NAMES),
        "plan_sha256": ledger_report.get("plan_sha256"),
        "ledger": ledger_report,
        "metrics": metrics,
        "profiles": profiles,
        "comparison_digest": comparison_digest,
        "comparison": comparison,
        "regression_failures": sorted(failures),
        "passed": bool(passed),
        "notes": [
            "Software regression result only; independent review signs the Phase 3 gate",
            "A fresh ledger rechecks current source anchors and source hashes; a complete "
            "ledger returns its historical result without rescoring or rewriting evidence",
            "The accepted read-only audit uses offline pure controller decision and detector "
            "prediction-validator functions; no model, simulator, pilot or policy runtime loads",
        ],
    }


def evaluate(root: Path) -> dict:
    """Run or resume the three-stage offline evaluation ledger at the explicit destination root."""
    if not isinstance(root, Path):
        raise TypeError("root must be a pathlib.Path")
    _reject_overlap(root)
    plan = _build_plan()
    ledger_report = ledger.run(root, plan, _work)
    root_path = Path(os.path.abspath(os.fspath(root)))
    failures: set[str] = set()
    profiles: dict[str, Any] = {"primary": None, "verification": None}
    metrics: dict[str, Any] = {}
    comparison = None
    comparison_digest = None

    units = ledger_report.get("units")
    if type(units) is not list or len(units) != len(STAGE_NAMES):
        failures.add("ledger_stage_layout_invalid")
        units = units if type(units) is list else []

    for position in range(len(STAGE_NAMES)):
        if position >= len(units):
            failures.add(f"stage_{position}_missing")
            continue
        unit = units[position]
        status = unit.get("status") if type(unit) is dict else None
        if status != "completed":
            failures.add(f"stage_{position}_{status if type(status) is str else 'invalid'}")
            continue
        evidence = unit.get("evidence") if type(unit) is dict else None
        if type(evidence) is not list or len(evidence) != 1:
            failures.add(f"stage_{position}_evidence_layout_invalid")
            continue
        try:
            payload = _read_sealed_evidence(
                root_path, position, evidence[0], STAGE_EVIDENCE[position]
            )
        except ledger.LedgerError:
            raise
        except ValueError:
            failures.add(f"stage_{position}_evidence_invalid")
            continue
        if position in (0, 1):
            role = "primary" if position == 0 else "verification"
            if (
                type(payload) is not dict
                or payload.get("schema") != PROFILE_SCHEMA
                or payload.get("task") != TASK
                or payload.get("role") != role
                or set(payload) != {"schema", "task", "role", "audit", "profile"}
                or type(payload.get("audit")) is not dict
                or type(payload.get("profile")) is not dict
            ):
                failures.add(f"stage_{position}_evidence_invalid")
                continue
            summary = payload["audit"]
            profile = payload["profile"]
            profiles[role] = profile
            if not _audit_complete(summary):
                failures.add(f"{role}_audit_not_complete")
            try:
                computed_metrics_sha = _sha256(_canonical(summary.get("metrics")))
            except (TypeError, ValueError):
                failures.add(f"{role}_metrics_digest_mismatch")
                computed_metrics_sha = None
            expected_metrics_sha = EXPECTED_METRICS_SHA256.get(role)
            field_sha = summary.get("metrics_canonical_sha256")
            if computed_metrics_sha != field_sha:
                failures.add(f"{role}_metrics_digest_inconsistent")
            if computed_metrics_sha != expected_metrics_sha or field_sha != expected_metrics_sha:
                failures.add(f"{role}_metrics_digest_mismatch")
            metrics[role] = {
                "computed_sha256": computed_metrics_sha,
                "expected_sha256": expected_metrics_sha,
                "matched": bool(
                    computed_metrics_sha is not None
                    and computed_metrics_sha == expected_metrics_sha
                    and field_sha == expected_metrics_sha
                ),
                "evidence": evidence[0],
            }
            if profile.get("role") != role or profile.get("schema") != PROFILE_SCHEMA:
                failures.add(f"{role}_profile_invalid")
                continue
            checks = profile.get("checks")
            if type(checks) is not dict:
                failures.add(f"{role}_profile_checks_invalid")
            else:
                names = {
                    "episode_seconds": f"{role}_episode_limit_exceeded",
                    "pass_bytes": f"{role}_pass_bytes_limit_exceeded",
                    "parent_peak_bytes": f"{role}_parent_peak_limit_exceeded",
                    "sampled_tree_rss_bytes": f"{role}_sampled_tree_rss_limit_exceeded",
                    "whole_device_bytes": f"{role}_whole_device_limit_exceeded",
                }
                for check_name, failure_name in names.items():
                    check = checks.get(check_name)
                    if type(check) is not dict or check.get("passed") is not True:
                        failures.add(failure_name)
            timings = profile.get("timings_ms")
            if type(timings) is not dict:
                failures.add(f"{role}_timing_samples_incomplete")
            else:
                stage = timings.get("stage") if type(timings.get("stage")) is dict else {}
                worker = timings.get("worker") if type(timings.get("worker")) is dict else {}
                series_list = [timings.get("episode_total")]
                series_list.extend(stage.get(key) for key in STAGE_KEYS)
                series_list.extend(worker.get(key) for key in WORKER_KEYS)
                if any(
                    type(series) is not dict
                    or series.get("count") != EXPECTED_RECORDS
                    or type(series.get("samples")) is not list
                    or len(series["samples"]) != EXPECTED_RECORDS
                    for series in series_list
                ):
                    failures.add(f"{role}_timing_samples_incomplete")
        else:
            if type(payload) is not dict or payload.get("schema") != "prism-audit-compare-v1":
                failures.add("stage_2_evidence_invalid")
                continue
            comparison = payload
            try:
                digest = _sha256(_canonical(payload))
            except (TypeError, ValueError):
                digest = None
                failures.add("comparison_digest_mismatch")
            matched = digest is not None and digest == EXPECTED_COMPARISON_SHA256
            comparison_digest = {
                "computed_sha256": digest,
                "expected_sha256": EXPECTED_COMPARISON_SHA256,
                "matched": bool(matched),
            }
            if not matched:
                failures.add("comparison_digest_mismatch")
            if payload.get("reproduced") is not True:
                failures.add("comparison_not_reproduced")
            if payload.get("verification_adds_units") != 0:
                failures.add("comparison_extra_verification_units")
            if payload.get("metrics_canonical_sha256_equal") is not True:
                failures.add("comparison_metrics_digest_unequal")
            summary = payload.get("summary")
            if type(summary) is not dict:
                failures.add("comparison_summary_invalid")
            else:
                if summary.get("positions") != EXPECTED_RECORDS:
                    failures.add("comparison_positions")
                if summary.get("complete_pairs") != EXPECTED_RECORDS:
                    failures.add("comparison_complete_pairs")
                if summary.get("matching_pairs") != EXPECTED_RECORDS:
                    failures.add("comparison_matching_pairs")
                if summary.get("differing_pairs") != 0:
                    failures.add("comparison_differing_pairs")
                if summary.get("non_comparable_pairs") != 0:
                    failures.add("comparison_non_comparable_pairs")
            positions = payload.get("positions")
            if (
                type(positions) is not list
                or len(positions) != EXPECTED_RECORDS
                or any(
                    type(item) is not dict
                    or item.get("comparable") is not True
                    or item.get("match") is not True
                    for item in positions
                )
            ):
                failures.add("comparison_positions_not_matching")
            if payload.get("differences") != []:
                failures.add("comparison_differences_present")
            if payload.get("non_comparable") != []:
                failures.add("comparison_non_comparable_present")
            for role in ("primary", "verification"):
                nested = payload.get(role)
                if (
                    type(nested) is not dict
                    or nested.get("metrics_canonical_sha256") != EXPECTED_METRICS_SHA256.get(role)
                ):
                    failures.add(f"comparison_{role}_metrics_digest_mismatch")
                if (
                    role == "verification"
                    and (type(nested) is not dict or not _audit_complete(nested))
                ):
                    failures.add("comparison_verification_audit_not_complete")

    return _report(
        ledger_report,
        profiles,
        metrics,
        comparison_digest,
        comparison,
        failures,
    )
