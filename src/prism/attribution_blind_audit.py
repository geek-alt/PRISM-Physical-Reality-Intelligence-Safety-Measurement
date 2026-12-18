"""PRISM-TASK-0031: read-only offline blind ledger and disposition audit.

One synchronous keyword-only entry point, `audit_blind(*, root, plan, index_bytes,
index_sha256) -> dict`, over a trusted caller-supplied plan, authenticated 0029 frame index
bytes/digest and an absolute quiescent ledger root. A bounded metadata walk runs before
generic ledger inspection or file reads. Completed terminals require exactly the five D67
files, strict canonical records, authenticated packet bytes through 0029 and independent
reconstruction of the 0026 Exchange, 0030 transport-failure priority and pure 0027 reference
validation. No assessment, fitting, worker launch, ledger write, recovery or prediction join
occurs here.

Trust assumptions: the caller authenticates plan, index, code, environment, protocol,
supervisor evidence and the exclusive immutable ledger tree. This module opens no packet
other than through 0029 read_packet for completed units and never opens primary position 32.
Ledger UTC/monotonic evidence proves only internal record consistency, not physical write
order, monitor health, live deadline enforcement or scientific usability.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from datetime import datetime
from pathlib import Path

from prism import attribution_frames as _frames
from prism import attribution_response as _response
from prism import attribution_transport as _transport
from prism import ledger as _ledger

__all__ = ("audit_blind",)

REPORT_SCHEMA = "prism-attribution-blind-audit-v1"
START_SCHEMA = "prism-attribution-blind-start-v1"
EXCHANGE_SCHEMA = "prism-attribution-blind-exchange-v1"
RESULT_SCHEMA = "prism-attribution-blind-result-v1"
KIND = "reference"
MAX_EXCHANGE_S = 60.0
MAX_STDOUT_BYTES = 2_000_000
MAX_STDERR_BYTES = 65_536
MAX_METADATA_BYTES = 65_536
MAX_UNIT_BYTES = 2_131_072
MAX_DESCENDANTS = 1_024
MAX_STRUCT_BYTES = 65_536
MAX_LOCK_BYTES = 1
BLIND_PLAN_BUDGET = 100_000_000
ENTRY_COUNT = 39
PRIMARY_GAP = 32

_EXCHANGE_STATUSES = frozenset(
    {"ok", "timeout", "output_overflow", "io_error", "input_pipe_closed", "nonzero_exit"}
)
_SEMANTIC_STATES = frozenset({"unique", "ambiguous", "unsupported"})
_DISPOSITIONS = _SEMANTIC_STATES | {"unavailable_transport", "unavailable_reply_invalid"}
_VALIDATION_CATEGORIES = frozenset(
    {"transport", "packet", "framing", "schema", "digest", "state", "component/metric"}
)
_TRANSPORT_CATEGORIES = frozenset(
    {"deadline", "status", "overflow", "stderr", "exit_code", "input", "diagnostic", "elapsed"}
)
_ALL_CATEGORIES = _VALIDATION_CATEGORIES | _TRANSPORT_CATEGORIES

_ROOT_NAMES = frozenset(
    {".lock", "plan.json", "invocations", "intents", "terminals", "evidence", ".staging"}
)
_STRUCT_DIRS = ("invocations", "intents", "terminals")
_UNIT_NAMES = ("start.json", "stdout.bin", "stderr.bin", "exchange.json", "result.json")
_UNIT_SET = frozenset(_UNIT_NAMES)
_META_NAMES = frozenset({"start.json", "exchange.json", "result.json"})

_START_KEYS = frozenset(
    {
        "schema",
        "kind",
        "ledger_index",
        "primary_position",
        "index_sha256",
        "unit_sha256",
        "packet_size",
        "packet_sha256",
        "started_utc",
        "monotonic_start",
        "effective_deadline",
    }
)
_EXCHANGE_KEYS = frozenset(
    {
        "schema",
        "status",
        "stdout_overflow",
        "stderr_overflow",
        "input_bytes_sent",
        "exit_code",
        "elapsed",
        "diagnostic",
        "stdout_size",
        "stdout_sha256",
        "stderr_size",
        "stderr_sha256",
        "start_sha256",
        "returned_monotonic",
        "returned_before_cutoff",
    }
)
_RESULT_KEYS = frozenset(
    {"schema", "exchange_sha256", "disposition", "validation_category", "diagnostic", "box"}
)
_INTENT_KEYS = frozenset(
    {
        "schema",
        "plan_sha256",
        "position",
        "unit_sha256",
        "invocation",
        "invocation_sha256",
        "started_utc",
    }
)
_TERMINAL_KEYS = frozenset(
    {
        "schema",
        "plan_sha256",
        "position",
        "unit_sha256",
        "invocation",
        "invocation_sha256",
        "intent_sha256",
        "status",
        "started_utc",
        "finished_utc",
        "diagnostic",
        "evidence",
    }
)
_PLAN_KEYS = frozenset(
    {
        "run_id",
        "split",
        "config_sha256",
        "code_sha256",
        "environment_sha256",
        "model_sha256",
        "units",
        "budget_bytes",
    }
)

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_UTC = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z$")
_NUM_NAME = re.compile(r"^[0-9]{6,}\.json$")
_POS_NAME = re.compile(r"^[0-9]{6,}$")
_REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_PATH_TYPE = type(Path("."))


class _BlindAuditError(ValueError):
    """Contextual, bounded audit rejection."""


def _fail(what: str, message: str) -> None:
    raise _BlindAuditError(f"blind audit: {what}: {message}")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_hex64(value: object) -> bool:
    return type(value) is str and bool(_HEX64.fullmatch(value))


def _canonical(obj: object) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _reject_constant(token: str) -> None:
    raise ValueError(f"nonfinite constant {token}")


def _parse_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("nonfinite number")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _parse_canonical(raw: bytes, what: str) -> dict:
    if type(raw) is not bytes:
        _fail(what, "record must be built-in bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _fail(what, "record is not valid UTF-8")
    try:
        parsed = json.loads(
            text,
            parse_constant=_reject_constant,
            parse_float=_parse_float,
            object_pairs_hook=_unique_object,
        )
    except (ValueError, RecursionError):
        _fail(what, "record is not strict JSON")
    if type(parsed) is not dict:
        _fail(what, "record must be a JSON object")
    try:
        encoded = _canonical(parsed)
    except (TypeError, ValueError, OverflowError, RecursionError):
        _fail(what, "record is not canonical strict JSON")
    if encoded != raw:
        _fail(what, "record is not canonical compact sorted ASCII JSON")
    return parsed


def _parse_utc(value: object, what: str) -> datetime:
    if type(value) is not str or not _UTC.fullmatch(value):
        _fail(what, "invalid UTC timestamp")
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
    except ValueError:
        _fail(what, "invalid UTC timestamp")


def _exact_int(value: object) -> bool:
    return type(value) is int


def _exact_float(value: object) -> bool:
    return type(value) is float and math.isfinite(value)


def _require_keys(obj: dict, keys: frozenset[str], what: str) -> None:
    if set(obj.keys()) != keys:
        _fail(what, "unexpected or missing fields")


def _is_linklike(st: os.stat_result | object) -> bool:
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & _REPARSE)


def _valid_filename(name: str) -> bool:
    if type(name) is not str or name in ("", ".", ".."):
        return False
    if any(ch in name for ch in ("/", "\\", ":", "\x00")):
        return False
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        return False
    if name.endswith((" ", ".")):
        return False
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _validate_root_syntax(root: object) -> Path:
    if type(root) is not _PATH_TYPE:
        _fail("root", "must be an exact pathlib.Path")
    if not root.is_absolute():
        _fail("root", "must be absolute")
    if "\x00" in str(root):
        _fail("root", "contains NUL")
    parts = root.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        _fail("root", "contains path traversal")
    return root


def _validate_root_chain(root: Path) -> None:
    parts = root.parts
    current = Path(parts[0])
    chain = [current]
    for part in parts[1:]:
        current = current / part
        chain.append(current)
    for item in chain:
        try:
            st = os.lstat(item)
        except FileNotFoundError:
            _fail("root", "missing directory")
        if _is_linklike(st) or not stat.S_ISDIR(st.st_mode):
            _fail("root", "path component must be a non-link directory")


def _validate_index(index_bytes: object, index_sha256: object):
    if not _is_hex64(index_sha256):
        _fail("index", "digest must be lowercase 64-hex")
    return _frames.parse_frame_index(index_bytes, expected_sha256=index_sha256)


def _validate_plan(plan: object, index_sha256: str, entries) -> dict:
    if type(plan) is not dict or set(plan.keys()) != _PLAN_KEYS:
        _fail("plan", "exact keys required")
    run_id = plan["run_id"]
    if type(run_id) is not str or run_id == "":
        _fail("plan", "run_id must be a nonempty string")
    if type(plan["split"]) is not str or plan["split"] != "development":
        _fail("plan", "split must be 'development'")
    for key in ("config_sha256", "code_sha256", "environment_sha256", "model_sha256"):
        if not _is_hex64(plan[key]):
            _fail("plan", f"{key} must be lowercase 64-hex")
    if plan["config_sha256"] != index_sha256:
        _fail("plan", "config_sha256 must match index_sha256")
    units = plan["units"]
    if type(units) is not list or len(units) != ENTRY_COUNT:
        _fail("plan", "units must be exactly 39 ordered identities")
    for item in units:
        if not _is_hex64(item):
            _fail("plan", "each unit must be lowercase 64-hex")
    if len(set(units)) != ENTRY_COUNT:
        _fail("plan", "units contain duplicates")
    expected = [entry.unit_sha256 for entry in entries]
    if units != expected:
        _fail("plan", "unit identities do not match authenticated index order")
    budget = plan["budget_bytes"]
    if not _exact_int(budget) or budget != BLIND_PLAN_BUDGET:
        _fail("plan", "budget_bytes must be an int equal to 100000000")
    return plan


class _Walk:
    __slots__ = ("root", "sizes", "total", "count", "entry_limit", "budget", "unit_limit")

    def __init__(self, root: Path, budget: int) -> None:
        self.root = root
        self.sizes: dict[str, int] = {}
        self.total = 0
        self.count = 0
        self.entry_limit = MAX_DESCENDANTS
        self.budget = budget
        self.unit_limit = ENTRY_COUNT

    def count_entry(self) -> None:
        self.count += 1
        if self.count > self.entry_limit:
            _fail("metadata", "descendant entry cap exceeded")

    def add_bytes(self, rel: str, size: int) -> None:
        self.total += size
        if self.total > self.budget:
            _fail("metadata", "ledger tree byte cap exceeded")
        self.sizes[rel] = size

    def lstat_entry(self, path: Path, what: str):
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            _fail("metadata", f"{what} vanished")
        if _is_linklike(st):
            _fail("metadata", f"{what} is a link or reparse point")
        return st

    def require_dir(self, path: Path, what: str) -> None:
        st = self.lstat_entry(path, what)
        if not stat.S_ISDIR(st.st_mode):
            _fail("metadata", f"{what} must be a directory")

    def require_file(self, path: Path, what: str, max_bytes: int):
        st = self.lstat_entry(path, what)
        if not stat.S_ISREG(st.st_mode):
            _fail("metadata", f"{what} must be a regular file")
        if getattr(st, "st_nlink", 1) != 1:
            _fail("metadata", f"{what} must not be multiply linked")
        if not _exact_int(st.st_size) or st.st_size < 0:
            _fail("metadata", f"{what} has invalid size")
        if st.st_size > max_bytes:
            _fail("metadata", f"{what} exceeds size bound")
        return st.st_size

    def scan_dir(self, path: Path, what: str):
        try:
            iterator = os.scandir(path)
        except FileNotFoundError:
            _fail("metadata", f"{what} missing")
        with iterator as entries:
            for entry in entries:
                self.count_entry()
                yield entry.name, entry.path

    def walk_root(self) -> None:
        found: dict[str, str] = {}
        for name, path_text in self.scan_dir(self.root, "root"):
            if name not in _ROOT_NAMES:
                _fail("metadata", "unexpected ledger root entry")
            found[name] = path_text
        if "plan.json" not in found or ".lock" not in found:
            _fail("metadata", "missing committed plan or lock")
        for name in sorted(found):
            path = Path(found[name])
            if name in _STRUCT_DIRS:
                self.walk_struct(Path(path), name)
            elif name == "evidence":
                self.walk_evidence(Path(path))
            elif name == ".staging":
                self.walk_staging(Path(path))
            else:
                cap = MAX_LOCK_BYTES if name == ".lock" else MAX_STRUCT_BYTES
                size = self.require_file(path, name, cap)
                self.add_bytes(name, size)

    def walk_struct(self, directory: Path, name: str) -> None:
        self.require_dir(directory, name)
        seen: set[str] = set()
        for entry_name, path_text in self.scan_dir(directory, name):
            if not _NUM_NAME.fullmatch(entry_name):
                _fail("metadata", f"{name} contains an unexpected entry")
            idx_text = entry_name[:-5]
            if entry_name != f"{int(idx_text):06d}.json":
                _fail("metadata", f"{name} contains a non-canonical record name")
            folded = entry_name.casefold()
            if folded in seen:
                _fail("metadata", f"{name} contains conflicting names")
            seen.add(folded)
            size = self.require_file(Path(path_text), f"{name} record", MAX_STRUCT_BYTES)
            self.add_bytes(f"{name}/{entry_name}", size)

    def walk_staging(self, directory: Path) -> None:
        self.require_dir(directory, ".staging")
        seen: set[str] = set()
        for entry_name, path_text in self.scan_dir(directory, ".staging"):
            if not _valid_filename(entry_name):
                _fail("metadata", "staging contains an invalid entry name")
            folded = entry_name.casefold()
            if folded in seen:
                _fail("metadata", "staging contains conflicting names")
            seen.add(folded)
            size = self.require_file(Path(path_text), "staging entry", MAX_STRUCT_BYTES)
            self.add_bytes(f".staging/{entry_name}", size)

    def walk_evidence(self, directory: Path) -> None:
        self.require_dir(directory, "evidence")
        seen: set[str] = set()
        for entry_name, path_text in self.scan_dir(directory, "evidence"):
            if not _POS_NAME.fullmatch(entry_name):
                _fail("metadata", "evidence contains an unexpected entry")
            idx = int(entry_name)
            if idx >= self.unit_limit or entry_name != f"{idx:06d}":
                _fail("metadata", "evidence contains a non-canonical unit directory")
            folded = entry_name.casefold()
            if folded in seen:
                _fail("metadata", "evidence contains conflicting names")
            seen.add(folded)
            unit_dir = Path(path_text)
            self.require_dir(unit_dir, "evidence unit directory")
            self.walk_unit(unit_dir, entry_name)

    def walk_unit(self, directory: Path, pos_name: str) -> None:
        metadata_used = 0
        unit_total = 0
        seen: set[str] = set()
        for entry_name, path_text in self.scan_dir(directory, "evidence unit"):
            if entry_name not in _UNIT_SET:
                _fail("metadata", "evidence unit contains an unexpected entry")
            folded = entry_name.casefold()
            if folded in seen:
                _fail("metadata", "evidence unit contains conflicting names")
            seen.add(folded)
            if entry_name in _META_NAMES:
                size = self.require_file(Path(path_text), "unit metadata", MAX_METADATA_BYTES)
                metadata_used += size
                if metadata_used > MAX_METADATA_BYTES:
                    _fail("metadata", "unit metadata cap exceeded")
            elif entry_name == "stdout.bin":
                size = self.require_file(Path(path_text), "stdout.bin", MAX_STDOUT_BYTES)
            else:
                size = self.require_file(Path(path_text), "stderr.bin", MAX_STDERR_BYTES)
            unit_total += size
            if unit_total > MAX_UNIT_BYTES:
                _fail("metadata", "unit total byte cap exceeded")
            self.add_bytes(f"evidence/{pos_name}/{entry_name}", size)


def _read_bound(path: Path, expected_size: int, cap: int, what: str) -> bytes:
    if expected_size < 0 or expected_size > cap:
        _fail(what, "size outside bound")
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        _fail(what, "missing file")
    if _is_linklike(st) or not stat.S_ISREG(st.st_mode):
        _fail(what, "requires a regular non-link file")
    if getattr(st, "st_nlink", 1) != 1:
        _fail(what, "must not be multiply linked")
    if st.st_size != expected_size:
        _fail(what, "file size changed during audit")
    with open(path, "rb") as handle:
        data = handle.read(expected_size + 1)
    if type(data) is not bytes or len(data) != expected_size:
        _fail(what, "file bytes changed during audit")
    return data


def _read_ledger_record(path: Path, expected_size: int | None, keys: frozenset[str], what: str) -> dict:
    if expected_size is None:
        _fail(what, "missing from metadata walk")
    if expected_size > MAX_STRUCT_BYTES:
        _fail(what, "exceeds structural size bound")
    raw = _read_bound(path, expected_size, MAX_STRUCT_BYTES, what)
    obj = _parse_canonical(raw, what)
    _require_keys(obj, keys, what)
    return obj


def _validate_completed_ledger_times(root: Path, walk: _Walk, plan: dict, pos: int, report_unit: dict) -> tuple[datetime, datetime]:
    size_name = f"{pos:06d}.json"
    intent_path = root / "intents" / size_name
    terminal_path = root / "terminals" / size_name
    intent = _read_ledger_record(
        intent_path,
        walk.sizes.get(f"intents/{size_name}"),
        _INTENT_KEYS,
        f"position {pos} intent",
    )
    terminal = _read_ledger_record(
        terminal_path,
        walk.sizes.get(f"terminals/{size_name}"),
        _TERMINAL_KEYS,
        f"position {pos} terminal",
    )
    if type(intent["schema"]) is not str or intent["schema"] != "prism-ledger-intent-v1":
        _fail(f"position {pos} intent", "schema mismatch")
    if type(terminal["schema"]) is not str or terminal["schema"] != "prism-ledger-terminal-v1":
        _fail(f"position {pos} terminal", "schema mismatch")
    if not _exact_int(intent["position"]) or intent["position"] != pos:
        _fail(f"position {pos} intent", "position mismatch")
    if not _exact_int(terminal["position"]) or terminal["position"] != pos:
        _fail(f"position {pos} terminal", "position mismatch")
    unit_sha = plan["units"][pos]
    if intent["unit_sha256"] != unit_sha or terminal["unit_sha256"] != unit_sha:
        _fail(f"position {pos}", "ledger unit identity mismatch")
    if terminal["status"] != "completed" or terminal["diagnostic"] is not None:
        _fail(f"position {pos} terminal", "not a completed terminal")
    intent_started = _parse_utc(intent["started_utc"], f"position {pos} intent")
    terminal_started = _parse_utc(terminal["started_utc"], f"position {pos} terminal")
    terminal_finished = _parse_utc(terminal["finished_utc"], f"position {pos} terminal")
    if intent_started != terminal_started:
        _fail(f"position {pos}", "ledger intent/terminal start times differ")
    if terminal_finished < terminal_started:
        _fail(f"position {pos}", "ledger terminal finish predates start")
    if terminal["evidence"] != report_unit["evidence"]:
        _fail(f"position {pos}", "terminal evidence differs from reported sealed evidence")
    return intent_started, terminal_finished


def _validate_start(
    raw: bytes,
    *,
    pos: int,
    entry,
    index_sha256: str,
    intent_started: datetime,
    terminal_finished: datetime,
) -> dict:
    what = f"position {pos} start"
    obj = _parse_canonical(raw, what)
    _require_keys(obj, _START_KEYS, what)
    if type(obj["schema"]) is not str or obj["schema"] != START_SCHEMA:
        _fail(what, "schema mismatch")
    if type(obj["kind"]) is not str or obj["kind"] != KIND:
        _fail(what, "kind mismatch")
    if not _exact_int(obj["ledger_index"]) or obj["ledger_index"] != entry.ledger_index:
        _fail(what, "ledger index mismatch")
    if not _exact_int(obj["primary_position"]) or obj["primary_position"] != entry.primary_position:
        _fail(what, "primary position mismatch")
    if obj["index_sha256"] != index_sha256:
        _fail(what, "index digest mismatch")
    if obj["unit_sha256"] != entry.unit_sha256:
        _fail(what, "unit digest mismatch")
    if not _exact_int(obj["packet_size"]) or obj["packet_size"] != entry.size:
        _fail(what, "packet size mismatch")
    if obj["packet_sha256"] != entry.sha256:
        _fail(what, "packet digest mismatch")
    started_dt = _parse_utc(obj["started_utc"], what)
    if started_dt < intent_started or started_dt > terminal_finished:
        _fail(what, "start UTC is outside matching ledger intent/terminal times")
    start_mono = obj["monotonic_start"]
    effective = obj["effective_deadline"]
    if not _exact_float(start_mono) or not _exact_float(effective):
        _fail(what, "monotonic fields must be finite built-in floats")
    if not (start_mono < effective <= start_mono + MAX_EXCHANGE_S):
        _fail(what, "monotonic cutoff relation invalid")
    return obj


def _validate_exchange(
    raw: bytes,
    *,
    pos: int,
    entry,
    start: dict,
    start_raw: bytes,
    stdout_bytes: bytes,
    stderr_bytes: bytes,
    evidence: dict[str, dict],
) -> dict:
    what = f"position {pos} exchange"
    obj = _parse_canonical(raw, what)
    _require_keys(obj, _EXCHANGE_KEYS, what)
    if type(obj["schema"]) is not str or obj["schema"] != EXCHANGE_SCHEMA:
        _fail(what, "schema mismatch")
    if type(obj["status"]) is not str or obj["status"] not in _EXCHANGE_STATUSES:
        _fail(what, "status is not in documented set")
    if type(obj["stdout_overflow"]) is not bool or type(obj["stderr_overflow"]) is not bool:
        _fail(what, "overflow flags must be built-in bool")
    sent = obj["input_bytes_sent"]
    if not _exact_int(sent) or not (0 <= sent <= entry.size):
        _fail(what, "input_bytes_sent out of range")
    if obj["exit_code"] is not None and not _exact_int(obj["exit_code"]):
        _fail(what, "exit_code must be built-in int or null")
    elapsed = obj["elapsed"]
    if not _exact_float(elapsed) or elapsed < 0.0:
        _fail(what, "elapsed must be finite nonnegative float")
    if obj["diagnostic"] is not None and type(obj["diagnostic"]) is not str:
        _fail(what, "diagnostic must be built-in str or null")
    stdout_ev = evidence["stdout.bin"]
    stderr_ev = evidence["stderr.bin"]
    if len(stdout_bytes) > MAX_STDOUT_BYTES or len(stderr_bytes) > MAX_STDERR_BYTES:
        _fail(what, "raw stream exceeds cap")
    if stdout_ev["bytes"] != len(stdout_bytes) or stdout_ev["sha256"] != _sha(stdout_bytes):
        _fail(what, "stdout bytes do not match sealed evidence reference")
    if stderr_ev["bytes"] != len(stderr_bytes) or stderr_ev["sha256"] != _sha(stderr_bytes):
        _fail(what, "stderr bytes do not match sealed evidence reference")
    if not _exact_int(obj["stdout_size"]) or obj["stdout_size"] != len(stdout_bytes):
        _fail(what, "stdout_size mismatch")
    if obj["stdout_sha256"] != _sha(stdout_bytes):
        _fail(what, "stdout_sha256 mismatch")
    if not _exact_int(obj["stderr_size"]) or obj["stderr_size"] != len(stderr_bytes):
        _fail(what, "stderr_size mismatch")
    if obj["stderr_sha256"] != _sha(stderr_bytes):
        _fail(what, "stderr_sha256 mismatch")
    if obj["start_sha256"] != _sha(start_raw):
        _fail(what, "start digest mismatch")
    returned = obj["returned_monotonic"]
    if not _exact_float(returned):
        _fail(what, "returned_monotonic must be finite built-in float")
    if returned < start["monotonic_start"]:
        _fail(what, "monotonic return predates callback start")
    expected_timely = returned < start["effective_deadline"]
    if type(obj["returned_before_cutoff"]) is not bool or obj["returned_before_cutoff"] is not expected_timely:
        _fail(what, "returned_before_cutoff does not match cutoff relation")
    if elapsed > returned - start["monotonic_start"]:
        _fail(what, "elapsed exceeds callback start-to-return interval")
    return obj


def _transport_failures(result, *, timely: bool, packet_size: int) -> list[tuple[str, str]]:
    failures: list[tuple[str, str]] = []
    if not timely:
        failures.append(("deadline", "returned at or after effective cutoff"))
        failures.append(("status", result.status))
    elif result.status != "ok":
        failures.append(("status", result.status))
    if result.stdout_overflow:
        failures.append(("overflow", "stdout_overflow=true"))
    if result.stderr_overflow:
        failures.append(("overflow", "stderr_overflow=true"))
    if result.stderr != b"":
        failures.append(("stderr", f"stderr_bytes={len(result.stderr)}"))
    if result.exit_code != 0:
        failures.append(("exit_code", f"exit_code={result.exit_code}"))
    if result.input_bytes_sent != packet_size:
        failures.append(
            ("input", f"input_bytes_sent={result.input_bytes_sent} expected={packet_size}")
        )
    if result.diagnostic is not None:
        failures.append(("diagnostic", result.diagnostic))
    if result.elapsed > MAX_EXCHANGE_S:
        failures.append(("elapsed", f"elapsed={result.elapsed}"))
    return failures


def _parse_validation_category(message: str) -> str | None:
    prefix = "reference response "
    if not message.startswith(prefix):
        return None
    rest = message[len(prefix) :]
    separator = rest.find(": ")
    if separator <= 0:
        return None
    category = rest[:separator]
    if category not in _VALIDATION_CATEGORIES:
        return None
    return category


def _validate_box_field(box: object, what: str) -> None:
    if box is None:
        return
    if type(box) is not list or len(box) != 4:
        _fail(what, "box must be null or four-float list")
    for value in box:
        if not _exact_float(value):
            _fail(what, "box coordinates must be finite built-in floats")


def _independent_result(
    packet: bytes,
    result: _transport.Exchange,
    *,
    pos: int,
    packet_size: int,
    returned_before_cutoff: bool,
    reported: dict,
) -> tuple[str, str | None, str | None, list[float] | None, bool]:
    """Return derived disposition/category/diagnostic/box and reply-invalid flag."""
    failures = _transport_failures(
        result, timely=returned_before_cutoff, packet_size=packet_size
    )
    if failures:
        category = failures[0][0]
        diagnostic = "; ".join(f"{cat}: {detail}" for cat, detail in failures)
        return "unavailable_transport", category, diagnostic, None, False
    try:
        parsed = _response.validate_reference(packet, result)
    except ValueError as exc:
        if type(exc) is not ValueError:
            raise
        message = str(exc)
        category = _parse_validation_category(message)
        if category is None:
            _fail(f"position {pos} reply validation", "error lacks expected category prefix")
        return "unavailable_reply_invalid", category, None, None, True
    if type(parsed) is not dict:
        _fail(f"position {pos} reply validation", "validator returned non-object")
    state = parsed.get("state")
    if type(state) is not str or state not in _SEMANTIC_STATES:
        _fail(f"position {pos} reply validation", "validated state is invalid")
    box = None
    if state == "unique":
        cached = parsed.get("box")
        if type(cached) is not list:
            _fail(f"position {pos} reply validation", "unique box is missing")
        box = list(cached)
        for value in box:
            if not _exact_float(value):
                _fail(f"position {pos} reply validation", "unique box is not finite floats")
    return state, None, None, box, False


def _validate_result(
    raw: bytes,
    *,
    pos: int,
    exchange_raw: bytes,
    derived_disposition: str,
    derived_category: str | None,
    derived_diagnostic: str | None,
    derived_box: list[float] | None,
    reply_invalid: bool,
) -> dict:
    what = f"position {pos} result"
    obj = _parse_canonical(raw, what)
    _require_keys(obj, _RESULT_KEYS, what)
    if type(obj["schema"]) is not str or obj["schema"] != RESULT_SCHEMA:
        _fail(what, "schema mismatch")
    if obj["exchange_sha256"] != _sha(exchange_raw):
        _fail(what, "exchange digest mismatch")
    disposition = obj["disposition"]
    if type(disposition) is not str or disposition not in _DISPOSITIONS:
        _fail(what, "disposition is invalid")
    category = obj["validation_category"]
    if category is not None and (
        type(category) is not str or category not in _ALL_CATEGORIES
    ):
        _fail(what, "validation_category is invalid")
    diagnostic = obj["diagnostic"]
    if diagnostic is not None and type(diagnostic) is not str:
        _fail(what, "diagnostic must be built-in str or null")
    _validate_box_field(obj["box"], what)

    if disposition != derived_disposition:
        _fail(what, "disposition disagrees with independent derivation")
    if category != derived_category:
        _fail(what, "validation category disagrees with independent derivation")
    if reply_invalid:
        prefix = f"reference response {derived_category}: "
        if (
            type(diagnostic) is not str
            or not diagnostic.startswith(prefix)
            or not diagnostic[len(prefix) :].strip()
        ):
            _fail(what, "preserved diagnostic is not category-prefixed and nonempty")
    elif diagnostic != derived_diagnostic:
        _fail(what, "diagnostic disagrees with independent derivation")
    if derived_box is None:
        if obj["box"] is not None:
            _fail(what, "invalid or non-unique result must have null box")
    else:
        sealed_box = obj["box"]
        if sealed_box is None or len(sealed_box) != len(derived_box):
            _fail(what, "unique box disagrees with independent derivation")
        for left, right in zip(sealed_box, derived_box):
            if left != right:
                _fail(what, "unique box disagrees with independent derivation")
    return obj


def _evidence_map(pos: int, report_unit: dict, walked: dict[str, int]) -> dict[str, dict]:
    evidence = report_unit.get("evidence")
    if type(evidence) is not list:
        _fail(f"position {pos}", "evidence list missing")
    if len(evidence) != 5:
        _fail(f"position {pos}", "completed unit requires exactly five sealed files")
    result: dict[str, dict] = {}
    seen: set[str] = set()
    for item in evidence:
        if type(item) is not dict or set(item.keys()) != {"path", "bytes", "sha256"}:
            _fail(f"position {pos}", "invalid sealed evidence reference")
        path_value = item["path"]
        if type(path_value) is not str:
            _fail(f"position {pos}", "invalid sealed evidence path")
        prefix = f"evidence/{pos:06d}/"
        if not path_value.startswith(prefix):
            _fail(f"position {pos}", "sealed evidence path outside canonical layout")
        name = path_value[len(prefix) :]
        if name not in _UNIT_SET or path_value != prefix + name:
            _fail(f"position {pos}", "unexpected sealed evidence filename")
        if name in result:
            _fail(f"position {pos}", "duplicate sealed evidence filename")
        if not _exact_int(item["bytes"]) or item["bytes"] < 0:
            _fail(f"position {pos}", "invalid sealed evidence size")
        if not _is_hex64(item["sha256"]):
            _fail(f"position {pos}", "invalid sealed evidence digest")
        expected_size = walked.get(path_value)
        if expected_size is None or expected_size != item["bytes"]:
            _fail(f"position {pos}", "sealed evidence size differs from metadata walk")
        result[name] = {"path": path_value, "bytes": item["bytes"], "sha256": item["sha256"]}
        seen.add(name)
    if seen != _UNIT_SET:
        _fail(f"position {pos}", "completed unit requires exactly the five D67 files")
    return result


def _audit_completed(
    root: Path,
    walk: _Walk,
    plan: dict,
    pos: int,
    report_unit: dict,
    entry,
    index_sha256: str,
) -> dict:
    evidence = _evidence_map(pos, report_unit, walk.sizes)
    intent_started, terminal_finished = _validate_completed_ledger_times(
        root, walk, plan, pos, report_unit
    )
    directory = root / "evidence" / f"{pos:06d}"
    raw: dict[str, bytes] = {}
    for name in _UNIT_NAMES:
        item = evidence[name]
        cap = (
            MAX_STDOUT_BYTES
            if name == "stdout.bin"
            else MAX_STDERR_BYTES
            if name == "stderr.bin"
            else MAX_METADATA_BYTES
        )
        data = _read_bound(directory / name, item["bytes"], cap, f"position {pos} {name}")
        if _sha(data) != item["sha256"]:
            _fail(f"position {pos} {name}", "sealed evidence digest mismatch")
        raw[name] = data
    metadata_total = sum(len(raw[name]) for name in _META_NAMES)
    if metadata_total > MAX_METADATA_BYTES:
        _fail(f"position {pos}", "metadata cap exceeded")
    start = _validate_start(
        raw["start.json"],
        pos=pos,
        entry=entry,
        index_sha256=index_sha256,
        intent_started=intent_started,
        terminal_finished=terminal_finished,
    )
    exchange_obj = _validate_exchange(
        raw["exchange.json"],
        pos=pos,
        entry=entry,
        start=start,
        start_raw=raw["start.json"],
        stdout_bytes=raw["stdout.bin"],
        stderr_bytes=raw["stderr.bin"],
        evidence=evidence,
    )
    packet = _frames.read_packet(entry)
    if (
        type(packet) is not bytes
        or len(packet) != entry.size
        or _sha(packet) != entry.sha256
    ):
        _fail(f"position {pos} packet", "read_packet returned unverified packet bytes")
    result_record = _transport.Exchange(
        status=exchange_obj["status"],
        stdout=raw["stdout.bin"],
        stderr=raw["stderr.bin"],
        stdout_overflow=exchange_obj["stdout_overflow"],
        stderr_overflow=exchange_obj["stderr_overflow"],
        input_bytes_sent=exchange_obj["input_bytes_sent"],
        exit_code=exchange_obj["exit_code"],
        elapsed=exchange_obj["elapsed"],
        diagnostic=exchange_obj["diagnostic"],
    )
    derived_state, derived_category, derived_diagnostic, derived_box, reply_invalid = (
        _independent_result(
            packet,
            result_record,
            pos=pos,
            packet_size=entry.size,
            returned_before_cutoff=exchange_obj["returned_before_cutoff"],
            reported=exchange_obj,
        )
    )
    result = _validate_result(
        raw["result.json"],
        pos=pos,
        exchange_raw=raw["exchange.json"],
        derived_disposition=derived_state,
        derived_category=derived_category,
        derived_diagnostic=derived_diagnostic,
        derived_box=derived_box,
        reply_invalid=reply_invalid,
    )
    box = None if result["box"] is None else list(result["box"])
    return {
        "disposition": result["disposition"],
        "validation_category": result["validation_category"],
        "diagnostic": result["diagnostic"],
        "box": box,
    }


def _detach_evidence(items: list) -> list[dict]:
    detached = []
    for item in items:
        detached.append(
            {"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]}
        )
    return detached


def _detach_ledger_diagnostic(value: object) -> object:
    if value is None:
        return None
    if type(value) is dict:
        return {"type": value.get("type"), "reason": value.get("reason")}
    return value


def _validate_report_shape(report: object, plan: dict) -> dict:
    if type(report) is not dict:
        _fail("ledger report", "unexpected report type")
    if report.get("schema") != "prism-ledger-report-v1":
        _fail("ledger report", "schema mismatch")
    if report.get("plan_sha256") != _sha(_canonical(plan)):
        _fail("ledger report", "plan digest mismatch")
    if type(report.get("invocation_count")) is not int or report["invocation_count"] < 0:
        _fail("ledger report", "invalid invocation count")
    counts = report.get("counts")
    names = ("planned", "started", "completed", "failed", "interrupted", "pending", "unstarted")
    if type(counts) is not dict or set(counts.keys()) != set(names):
        _fail("ledger report", "invalid counts")
    for name in names:
        if not _exact_int(counts[name]) or counts[name] < 0:
            _fail("ledger report", "invalid counts")
    units = report.get("units")
    if type(units) is not list or len(units) != ENTRY_COUNT:
        _fail("ledger report", "must contain 39 ordered units")
    planned = counts["planned"]
    if planned != ENTRY_COUNT:
        _fail("ledger report", "planned count mismatch")
    started = counts["started"]
    terminal = counts["completed"] + counts["failed"] + counts["interrupted"]
    if started != terminal + counts["pending"]:
        _fail("ledger report", "started count mismatch")
    if planned != started + counts["unstarted"]:
        _fail("ledger report", "unstarted count mismatch")
    statuses = ("completed", "failed", "interrupted", "pending", "unstarted")
    seen_counts = {name: 0 for name in statuses}
    for pos, item in enumerate(units):
        if type(item) is not dict:
            _fail("ledger report", "invalid unit row")
        if not _exact_int(item.get("position")) or item["position"] != pos:
            _fail("ledger report", "unit position mismatch")
        if item.get("unit_sha256") != plan["units"][pos]:
            _fail("ledger report", "unit identity mismatch")
        status = item.get("status")
        if type(status) is not str or status not in seen_counts:
            _fail("ledger report", "invalid unit status")
        seen_counts[status] += 1
        if status == "unstarted":
            if item.get("invocation") is not None:
                _fail("ledger report", "unstarted invocation must be null")
            if item.get("evidence") != []:
                _fail("ledger report", "unstarted evidence must be empty")
        elif status == "pending":
            if item.get("evidence") != []:
                _fail("ledger report", "pending evidence must be unsealed empty")
        else:
            if type(item.get("evidence")) is not list:
                _fail("ledger report", "terminal evidence missing")
    for name in ("completed", "failed", "interrupted", "pending", "unstarted"):
        if seen_counts[name] != counts[name]:
            _fail("ledger report", "unit status counts mismatch")
    return report


def audit_blind(*, root, plan, index_bytes, index_sha256) -> dict:
    """Audit one immutable blind ledger tree without writes, recovery or worker launch."""
    root = _validate_root_syntax(root)
    entries = _validate_index(index_bytes, index_sha256)
    plan = _validate_plan(plan, index_sha256, entries)
    _validate_root_chain(root)
    walk = _Walk(root, plan["budget_bytes"])
    walk.walk_root()
    report = _ledger.inspect_run(root, plan)
    report = _validate_report_shape(report, plan)
    rows: list[dict] = []
    valid_states = {"unique": 0, "ambiguous": 0, "unsupported": 0}
    unavailable = {"unavailable_transport": 0, "unavailable_reply_invalid": 0}
    all_terminal = True
    for pos, report_unit in enumerate(report["units"]):
        entry = entries[pos]
        status = report_unit["status"]
        row = {
            "ledger_index": entry.ledger_index,
            "primary_position": entry.primary_position,
            "unit_sha256": entry.unit_sha256,
            "packet_sha256": entry.sha256,
            "ledger_status": status,
            "ledger_diagnostic": _detach_ledger_diagnostic(report_unit.get("diagnostic")),
            "evidence": _detach_evidence(report_unit["evidence"]),
            "disposition": None,
            "validation_category": None,
            "diagnostic": None,
            "box": None,
        }
        if status in ("pending", "unstarted"):
            all_terminal = False
        if status == "completed":
            sealed = _audit_completed(
                root, walk, plan, pos, report_unit, entry, index_sha256
            )
            row.update(sealed)
            disposition = sealed["disposition"]
            if disposition in valid_states:
                valid_states[disposition] += 1
            else:
                unavailable[disposition] += 1
        rows.append(row)
    return {
        "schema": REPORT_SCHEMA,
        "plan_sha256": report["plan_sha256"],
        "index_sha256": index_sha256,
        "invocation_count": report["invocation_count"],
        "accounted_bytes": walk.total,
        "ledger_counts": {
            key: report["counts"][key]
            for key in (
                "planned",
                "started",
                "completed",
                "failed",
                "interrupted",
                "pending",
                "unstarted",
            )
        },
        "valid_image_states": valid_states,
        "unavailable_counts": unavailable,
        "all_positions_terminal": all_terminal,
        "rows": rows,
    }
