"""PRISM-TASK-0013: interruption-safe serial attempt ledger (standard library only).

Public API: run(root, plan, work) and inspect_run(root, plan).  The caller supplies the trusted
complete plan on every call.  A single exclusive OS file lock guards each operation, released by
the OS on process exit.  Intent, evidence and terminal records are published atomically without
replace; orphan staging files are preserved and ignored.  A committed intent without terminal is
an interrupted start sealed on the next run and never redelivered.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import stat
import uuid
from datetime import datetime, timezone
from pathlib import Path

__all__ = ["run", "inspect_run", "LedgerError", "LedgerBusy", "LedgerCapacityError"]

INVOCATION_SCHEMA = "prism-ledger-invocation-v1"
INTENT_SCHEMA = "prism-ledger-intent-v1"
TERMINAL_SCHEMA = "prism-ledger-terminal-v1"
REPORT_SCHEMA = "prism-ledger-report-v1"

LOCK_NAME = ".lock"
STAGING_DIR = ".staging"
PLAN_NAME = "plan.json"
INVOCATIONS_DIR = "invocations"
INTENTS_DIR = "intents"
TERMINALS_DIR = "terminals"
EVIDENCE_DIR = "evidence"
INTERRUPTED_REASON = "intent without committed terminal"
NO_EVIDENCE_REASON = "work returned without creating any evidence file"

CLOSEOUT_RESERVE = 4096
MAX_BUDGET_BYTES = 900_000_000

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_UTC = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z$")
_NUM_NAME = re.compile(r"^[0-9]{6,}$")
_POS_DIR = re.compile(r"^[0-9]{6,}$")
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
_ROOT_NAMES = frozenset(
    {LOCK_NAME, PLAN_NAME, INVOCATIONS_DIR, INTENTS_DIR, TERMINALS_DIR, EVIDENCE_DIR, STAGING_DIR}
)
_O_BINARY = getattr(os, "O_BINARY", 0)
_REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


class LedgerError(ValueError):
    """Invalid plan, unrecognized ledger, busy/integrity failure or forbidden layout."""


class LedgerBusy(LedgerError):
    """Another process holds the exclusive writer lock."""


class LedgerCapacityError(LedgerError):
    """Ledger storage/budget capacity stops further work."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_utc(value: object, what: str) -> datetime:
    if type(value) is not str or not _UTC.fullmatch(value):
        raise LedgerError(f"{what}: invalid UTC timestamp")
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
    except ValueError as exc:
        raise LedgerError(f"{what}: invalid UTC timestamp") from exc


def _is_hex64(value: object) -> bool:
    return type(value) is str and bool(_HEX64.fullmatch(value))


def _is_int(value: object) -> bool:
    return type(value) is int


def _require_keys(obj: object, keys: frozenset[str], what: str) -> None:
    if type(obj) is not dict or set(obj.keys()) != keys:
        raise LedgerError(f"{what}: unexpected keys or type")


def _loads_strict(data: bytes, what: str) -> object:
    def no_dupes(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate key {key!r}")
            result[key] = value
        return result

    def no_const(token):
        raise ValueError(f"nonfinite constant {token}")

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise LedgerError(f"{what}: invalid UTF-8") from exc
    try:
        return json.loads(text, object_pairs_hook=no_dupes, parse_constant=no_const)
    except RecursionError as exc:
        raise LedgerError(f"{what}: JSON nesting too deep") from exc
    except (ValueError, json.JSONDecodeError) as exc:
        raise LedgerError(f"{what}: malformed strict JSON") from exc


def _validate_plan(plan: object) -> tuple[dict, bytes, str]:
    if type(plan) is not dict or set(plan.keys()) != _PLAN_KEYS:
        raise LedgerError("plan: exact keys required")
    run_id = plan["run_id"]
    if type(run_id) is not str or run_id == "":
        raise LedgerError("plan: run_id must be a nonempty string")
    split = plan["split"]
    if type(split) is not str or split != "development":
        raise LedgerError("plan: split must be 'development'")
    digests = {}
    for key in ("config_sha256", "code_sha256", "environment_sha256", "model_sha256"):
        value = plan[key]
        if not _is_hex64(value):
            raise LedgerError(f"plan: {key} must be lower-case SHA-256 hex")
        digests[key] = value
    units = plan["units"]
    if type(units) is not list or not units:
        raise LedgerError("plan: units must be a nonempty ordered list")
    for item in units:
        if not _is_hex64(item):
            raise LedgerError("plan: each unit must be a lower-case SHA-256 identity")
    if len(set(units)) != len(units):
        raise LedgerError("plan: units contain duplicates")
    budget = plan["budget_bytes"]
    if not _is_int(budget) or budget <= 0 or budget > MAX_BUDGET_BYTES:
        raise LedgerError("plan: budget_bytes must be a positive built-in int <= 900000000")
    clean = {
        "run_id": run_id,
        "split": split,
        "config_sha256": digests["config_sha256"],
        "code_sha256": digests["code_sha256"],
        "environment_sha256": digests["environment_sha256"],
        "model_sha256": digests["model_sha256"],
        "units": list(units),
        "budget_bytes": budget,
    }
    raw = _canonical(clean)
    return clean, raw, _sha(raw)


def _is_linklike(st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & _REPARSE)


def _lstat(path: Path, what: str) -> os.stat_result:
    try:
        return os.lstat(path)
    except FileNotFoundError as exc:
        raise LedgerError(f"{what}: missing path") from exc
    except OSError as exc:
        raise LedgerError(f"{what}: cannot stat path") from exc


def _require_file(path: Path, what: str) -> os.stat_result:
    st = _lstat(path, what)
    if _is_linklike(st) or not stat.S_ISREG(st.st_mode):
        raise LedgerError(f"{what}: requires a regular non-link file")
    return st


def _require_dir(path: Path, what: str) -> os.stat_result:
    st = _lstat(path, what)
    if _is_linklike(st) or not stat.S_ISDIR(st.st_mode):
        raise LedgerError(f"{what}: requires a non-link directory")
    return st


def _read_file(path: Path, what: str) -> bytes:
    _require_file(path, what)
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except OSError as exc:
        raise LedgerError(f"{what}: cannot read file") from exc


def _parse_committed(path: Path, what: str) -> tuple[object, bytes, str]:
    data = _read_file(path, what)
    obj = _loads_strict(data, what)
    try:
        canonical = _canonical(obj)
    except RecursionError as exc:
        raise LedgerError(f"{what}: JSON nesting too deep") from exc
    if canonical != data:
        raise LedgerError(f"{what}: committed JSON is not canonical")
    return obj, data, _sha(data)


def _valid_filename(name: object) -> bool:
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


def _entry_names(directory: Path) -> list[str]:
    try:
        with os.scandir(directory) as it:
            return sorted(entry.name for entry in it)
    except OSError as exc:
        raise LedgerError(f"{directory.name}: cannot list directory") from exc


def _ensure_dir(path: Path) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        try:
            os.mkdir(path)
        except FileExistsError:
            pass
        except OSError as exc:
            raise LedgerError(f"{path.name}: cannot create directory") from exc
        st = _lstat(path, path.name)
    if _is_linklike(st) or not stat.S_ISDIR(st.st_mode):
        raise LedgerError(f"{path.name}: requires a non-link directory")


def _validate_staging(root: Path) -> None:
    path = root / STAGING_DIR
    if not os.path.lexists(path):
        return
    _require_dir(path, "staging")
    for name in _entry_names(path):
        st = _lstat(path / name, "staging entry")
        if _is_linklike(st) or not stat.S_ISREG(st.st_mode):
            raise LedgerError("staging: only regular orphan files are allowed")


def _tree_bytes(root: Path) -> int:
    total = 0

    def walk(directory: Path) -> None:
        nonlocal total
        with os.scandir(directory) as it:
            for entry in it:
                st = os.lstat(entry.path)
                if _is_linklike(st):
                    raise LedgerError("ledger contains a link/junction")
                if stat.S_ISDIR(st.st_mode):
                    walk(Path(entry.path))
                elif stat.S_ISREG(st.st_mode):
                    total += st.st_size
                else:
                    raise LedgerError("ledger contains a non-regular entry")

    walk(root)
    return total


def _build_invocation(ordinal: int, started_utc: str, plan_sha: str, prior_int, prior_sha) -> bytes:
    return _canonical(
        {
            "schema": INVOCATION_SCHEMA,
            "ordinal": ordinal,
            "started_utc": started_utc,
            "plan_sha256": plan_sha,
            "prior_invocation": prior_int,
            "prior_digest": prior_sha,
        }
    )


def _build_intent(plan_sha: str, pos: int, unit_sha: str, invocation: int, inv_sha: str, started_utc: str) -> bytes:
    return _canonical(
        {
            "schema": INTENT_SCHEMA,
            "plan_sha256": plan_sha,
            "position": pos,
            "unit_sha256": unit_sha,
            "invocation": invocation,
            "invocation_sha256": inv_sha,
            "started_utc": started_utc,
        }
    )


def _build_terminal(
    plan_sha: str,
    intent: dict,
    intent_sha: str,
    status: str,
    finished_utc: str,
    diagnostic,
    evidence: list[dict],
) -> dict:
    return {
        "schema": TERMINAL_SCHEMA,
        "plan_sha256": plan_sha,
        "position": intent["position"],
        "unit_sha256": intent["unit_sha256"],
        "invocation": intent["invocation"],
        "invocation_sha256": intent["invocation_sha256"],
        "intent_sha256": intent_sha,
        "status": status,
        "started_utc": intent["started_utc"],
        "finished_utc": finished_utc,
        "diagnostic": diagnostic,
        "evidence": evidence,
    }


def _write_staging(root: Path, data: bytes) -> Path:
    staging = root / STAGING_DIR
    _ensure_dir(staging)
    while True:
        path = staging / f"{os.getpid()}-{uuid.uuid4().hex}.tmp"
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY, 0o600)
            break
        except FileExistsError:
            continue
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)
    return path


def _commit_no_replace(staging: Path, target: Path) -> None:
    if os.path.lexists(target):
        raise LedgerError(f"{target.name}: refusing to overwrite committed artifact")
    try:
        if os.name == "nt":
            os.rename(staging, target)
        else:
            os.link(staging, target)
            os.unlink(staging)
    except FileExistsError as exc:
        raise LedgerError(f"{target.name}: refusing to overwrite committed artifact") from exc
    except OSError:
        raise
    if os.name != "nt":
        try:
            dfd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass


def _publish(root: Path, target: Path, data: bytes) -> None:
    staging = _write_staging(root, data)
    _commit_no_replace(staging, target)


def _acquire_lock(lock_path: Path, create: bool, modify: bool) -> int:
    while True:
        if os.path.lexists(lock_path):
            st = _lstat(lock_path, "lock")
            if _is_linklike(st) or not stat.S_ISREG(st.st_mode):
                raise LedgerError("lock: requires a regular non-link file")
            try:
                fd = os.open(lock_path, os.O_RDWR | _O_BINARY)
                break
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise LedgerError("lock: cannot open") from exc
        if not create:
            raise LedgerError("lock: missing in recognized ledger")
        try:
            fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_EXCL | _O_BINARY, 0o600)
            break
        except FileExistsError:
            continue
        except OSError as exc:
            raise LedgerError("lock: cannot create") from exc
    try:
        st = os.fstat(fd)
        if st.st_size > 1:
            raise LedgerError("lock: invalid content")
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise LedgerBusy("ledger is locked by another active process") from exc
        if st.st_size == 0 and modify:
            os.write(fd, b"\x00")
            st = os.fstat(fd)
        if st.st_size == 1:
            os.lseek(fd, 0, os.SEEK_SET)
            if os.read(fd, 1) != b"\x00":
                raise LedgerError("lock: invalid content")
        return fd
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def _release_lock(fd: int) -> None:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        os.close(fd)


def _is_fatal_work_exception(exc: BaseException) -> bool:
    return isinstance(exc, (OSError, MemoryError, LedgerCapacityError))


def _diagnostic(exc: BaseException) -> dict:
    return {"type": type(exc).__name__, "reason": str(exc)}


def _remember_evidence_identity(seen: set[str], name: str, what: str) -> None:
    folded = name.casefold()
    if folded in seen:
        raise LedgerError(f"{what}: conflicting filename identity")
    seen.add(folded)


def _scan_evidence_names(path: Path, allow_missing: bool, what: str = "evidence") -> list[str] | None:
    if not os.path.lexists(path):
        if allow_missing:
            return None
        raise LedgerError(f"{what}: missing evidence directory")
    _require_dir(path, what)
    names = []
    seen = set()
    for name in _entry_names(path):
        if not _valid_filename(name):
            raise LedgerError(f"{what}: forbidden filename")
        st = _lstat(path / name, f"{what} entry")
        if _is_linklike(st) or not stat.S_ISREG(st.st_mode):
            raise LedgerError(f"{what}: only regular flat files are allowed")
        _remember_evidence_identity(seen, name, what)
        names.append(name)
    return names


def _evidence_entries(root: Path, pos: int) -> list[dict]:
    dir_path = root / EVIDENCE_DIR / f"{pos:06d}"
    names = _scan_evidence_names(dir_path, allow_missing=True, what=f"evidence/{pos:06d}")
    if names is None:
        return []
    entries = []
    for name in names:
        file_path = dir_path / name
        data = _read_file(file_path, "evidence file")
        entries.append(
            {
                "path": f"{EVIDENCE_DIR}/{pos:06d}/{name}",
                "bytes": len(data),
                "sha256": _sha(data),
            }
        )
    return entries


def _validate_evidence_dir(path: Path, allow_missing: bool) -> list[str] | None:
    return _scan_evidence_names(path, allow_missing)


def _scan_evidence_for_seal(root: Path, pos: int) -> list[dict]:
    return _evidence_entries(root, pos)


def _publish_terminal(root: Path, pos: int, terminal: dict) -> None:
    _ensure_dir(root / TERMINALS_DIR)
    _publish(root, root / TERMINALS_DIR / f"{pos:06d}.json", _canonical(terminal))


def _publish_terminal_if_capacity(root: Path, pos: int, terminal: dict, budget_bytes: int) -> bool:
    raw = _canonical(terminal)
    if _tree_bytes(root) + len(raw) > budget_bytes:
        return False
    _publish_terminal(root, pos, terminal)
    return True


def _json_record_paths(directory: Path, start: int, expected_prefix: str) -> list[Path]:
    if not os.path.lexists(directory):
        return []
    _require_dir(directory, expected_prefix)
    items = []
    for name in _entry_names(directory):
        if not name.endswith(".json") or not _NUM_NAME.fullmatch(name[:-5]):
            raise LedgerError(f"{expected_prefix}: unexpected entry")
        idx = int(name[:-5])
        if name != f"{idx:06d}.json" or idx < start:
            raise LedgerError(f"{expected_prefix}: non-canonical record name")
        items.append((idx, name))
    items.sort()
    for offset, (idx, _name) in enumerate(items):
        if idx != start + offset:
            raise LedgerError(f"{expected_prefix}: gap or duplicate record ordinal")
    return [directory / name for _idx, name in items]


def _validate_evidence_root(root: Path, intent_count: int) -> dict[int, Path]:
    ev_root = root / EVIDENCE_DIR
    if not os.path.lexists(ev_root):
        return {}
    _require_dir(ev_root, "evidence root")
    found = {}
    for name in _entry_names(ev_root):
        if not _POS_DIR.fullmatch(name):
            raise LedgerError("evidence root: unexpected entry")
        idx = int(name)
        if name != f"{idx:06d}" or idx >= intent_count:
            raise LedgerError("evidence root: non-canonical or unexpected unit directory")
        p = ev_root / name
        _require_dir(p, "evidence unit directory")
        found[idx] = p
    return found


def _read_and_validate(root: Path, plan_raw: bytes, plan_sha: str, supplied_plan: dict) -> dict:
    names = set(_entry_names(root))
    if not names <= _ROOT_NAMES:
        raise LedgerError("unrecognized ledger root: unexpected entry")
    if LOCK_NAME not in names:
        raise LedgerError("unrecognized ledger root: missing lock")
    st_lock = _require_file(root / LOCK_NAME, "lock")
    if st_lock.st_size > 1:
        raise LedgerError("lock: invalid content")
    if PLAN_NAME not in names:
        raise LedgerError("unrecognized ledger root: missing plan")
    plan_obj, plan_bytes, stored_plan_sha = _parse_committed(root / PLAN_NAME, "plan")
    stored_clean, stored_raw, recomputed_plan_sha = _validate_plan(plan_obj)
    if stored_clean != plan_obj or stored_raw != plan_bytes:
        raise LedgerError("plan: stored plan is not canonical valid plan")
    if stored_plan_sha != recomputed_plan_sha or stored_plan_sha != plan_sha:
        raise LedgerError("plan: stored plan digest mismatch")
    if stored_raw != plan_raw or stored_clean != supplied_plan:
        raise LedgerError("plan: supplied plan changed or conflicts with ledger")
    _validate_staging(root)
    plan = stored_clean
    units = plan["units"]
    unit_count = len(units)
    budget = plan["budget_bytes"]

    inv_paths = _json_record_paths(root / INVOCATIONS_DIR, 1, "invocations")
    invocations = []
    prev_sha = None
    for index, path in enumerate(inv_paths, start=1):
        what = f"invocation {index}"
        obj, raw, obj_sha = _parse_committed(path, what)
        _require_keys(
            obj,
            frozenset({"schema", "ordinal", "started_utc", "plan_sha256", "prior_invocation", "prior_digest"}),
            what,
        )
        if type(obj["schema"]) is not str or obj["schema"] != INVOCATION_SCHEMA:
            raise LedgerError(f"{what}: invalid schema")
        if not _is_int(obj["ordinal"]) or obj["ordinal"] != index:
            raise LedgerError(f"{what}: ordinal mismatch")
        started_dt = _parse_utc(obj["started_utc"], what)
        if not _is_hex64(obj["plan_sha256"]) or obj["plan_sha256"] != plan_sha:
            raise LedgerError(f"{what}: plan digest mismatch")
        if index == 1:
            if obj["prior_invocation"] is not None or obj["prior_digest"] is not None:
                raise LedgerError(f"{what}: first invocation must have null prior")
        else:
            if not _is_int(obj["prior_invocation"]) or obj["prior_invocation"] != index - 1:
                raise LedgerError(f"{what}: prior invocation ordinal mismatch")
            if not _is_hex64(obj["prior_digest"]) or obj["prior_digest"] != prev_sha:
                raise LedgerError(f"{what}: prior invocation digest mismatch")
        prev_sha = obj_sha
        invocations.append({"data": obj, "sha": obj_sha, "started_dt": started_dt})
    inv_count = len(invocations)

    intent_paths = _json_record_paths(root / INTENTS_DIR, 0, "intents")
    if len(intent_paths) > unit_count:
        raise LedgerError("intents: more starts than planned units")
    intents = []
    prev_intent_inv = 0
    for pos, path in enumerate(intent_paths):
        what = f"intent {pos}"
        obj, raw, obj_sha = _parse_committed(path, what)
        _require_keys(
            obj,
            frozenset(
                {
                    "schema",
                    "plan_sha256",
                    "position",
                    "unit_sha256",
                    "invocation",
                    "invocation_sha256",
                    "started_utc",
                }
            ),
            what,
        )
        if type(obj["schema"]) is not str or obj["schema"] != INTENT_SCHEMA:
            raise LedgerError(f"{what}: invalid schema")
        if not _is_hex64(obj["plan_sha256"]) or obj["plan_sha256"] != plan_sha:
            raise LedgerError(f"{what}: plan digest mismatch")
        if not _is_int(obj["position"]) or obj["position"] != pos:
            raise LedgerError(f"{what}: position/ordinal mismatch")
        if not _is_hex64(obj["unit_sha256"]) or obj["unit_sha256"] != units[pos]:
            raise LedgerError(f"{what}: unit identity mismatch")
        inv_ord = obj["invocation"]
        if not _is_int(inv_ord) or inv_ord < 1 or inv_ord > inv_count:
            raise LedgerError(f"{what}: invocation ordinal mismatch")
        if inv_ord < prev_intent_inv:
            raise LedgerError(f"{what}: non-monotonic invocation chain")
        if not _is_hex64(obj["invocation_sha256"]) or obj["invocation_sha256"] != invocations[inv_ord - 1]["sha"]:
            raise LedgerError(f"{what}: invocation digest mismatch")
        started_dt = _parse_utc(obj["started_utc"], what)
        if started_dt < invocations[inv_ord - 1]["started_dt"]:
            raise LedgerError(f"{what}: intent predates its invocation")
        prev_intent_inv = inv_ord
        intents.append({"data": obj, "sha": obj_sha, "started_dt": started_dt})
    intent_count = len(intents)

    term_paths = _json_record_paths(root / TERMINALS_DIR, 0, "terminals")
    if len(term_paths) not in (intent_count, intent_count - 1):
        raise LedgerError("terminals: missing or contradictory terminal records")
    terminals = []
    found_ev_dirs = _validate_evidence_root(root, intent_count)
    prev_term_inv = 0
    for pos, path in enumerate(term_paths):
        what = f"terminal {pos}"
        obj, raw, obj_sha = _parse_committed(path, what)
        _require_keys(
            obj,
            frozenset(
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
            ),
            what,
        )
        if type(obj["schema"]) is not str or obj["schema"] != TERMINAL_SCHEMA:
            raise LedgerError(f"{what}: invalid schema")
        if not _is_hex64(obj["plan_sha256"]) or obj["plan_sha256"] != plan_sha:
            raise LedgerError(f"{what}: plan digest mismatch")
        if not _is_int(obj["position"]) or obj["position"] != pos:
            raise LedgerError(f"{what}: position mismatch")
        intent = intents[pos]
        if not _is_hex64(obj["unit_sha256"]) or obj["unit_sha256"] != units[pos]:
            raise LedgerError(f"{what}: unit identity mismatch")
        if not _is_int(obj["invocation"]) or obj["invocation"] != intent["data"]["invocation"]:
            raise LedgerError(f"{what}: invocation mismatch")
        if obj["invocation"] < prev_term_inv:
            raise LedgerError(f"{what}: non-monotonic invocation chain")
        if not _is_hex64(obj["invocation_sha256"]) or obj["invocation_sha256"] != intent["data"]["invocation_sha256"]:
            raise LedgerError(f"{what}: invocation digest mismatch")
        if not _is_hex64(obj["intent_sha256"]) or obj["intent_sha256"] != intent["sha"]:
            raise LedgerError(f"{what}: intent digest mismatch")
        if type(obj["started_utc"]) is not str or obj["started_utc"] != intent["data"]["started_utc"]:
            raise LedgerError(f"{what}: start timestamp mismatch")
        finished_dt = _parse_utc(obj["finished_utc"], what)
        if finished_dt < intent["started_dt"]:
            raise LedgerError(f"{what}: finish timestamp predates start")
        status = obj["status"]
        if type(status) is not str or status not in ("completed", "failed", "interrupted"):
            raise LedgerError(f"{what}: invalid status")
        diag = obj["diagnostic"]
        if status == "completed":
            if diag is not None:
                raise LedgerError(f"{what}: completed terminal must have null diagnostic")
        else:
            _require_keys(diag, frozenset({"type", "reason"}), f"{what} diagnostic")
            if type(diag["type"]) is not str or diag["type"] == "" or type(diag["reason"]) is not str:
                raise LedgerError(f"{what}: invalid diagnostic")
            if status == "interrupted" and (
                diag["type"] != "Interrupted" or diag["reason"] != INTERRUPTED_REASON
            ):
                raise LedgerError(f"{what}: invalid interrupted diagnostic")
        raw_evidence = obj["evidence"]
        if type(raw_evidence) is not list:
            raise LedgerError(f"{what}: evidence must be a list")
        parsed_evidence = []
        seen_names = set()
        last_path = None
        for entry in raw_evidence:
            _require_keys(entry, frozenset({"path", "bytes", "sha256"}), f"{what} evidence entry")
            p = entry["path"]
            if type(p) is not str:
                raise LedgerError(f"{what}: forbidden evidence path")
            prefix = f"{EVIDENCE_DIR}/{pos:06d}/"
            if not p.startswith(prefix):
                raise LedgerError(f"{what}: forbidden evidence path outside canonical layout")
            name = p[len(prefix) :]
            if not _valid_filename(name) or p != prefix + name:
                raise LedgerError(f"{what}: forbidden evidence path or filename")
            if last_path is not None and p <= last_path:
                raise LedgerError(f"{what}: evidence entries not canonically ordered or duplicated")
            last_path = p
            if not _is_int(entry["bytes"]) or entry["bytes"] < 0:
                raise LedgerError(f"{what}: invalid evidence length")
            if not _is_hex64(entry["sha256"]):
                raise LedgerError(f"{what}: invalid evidence digest")
            _remember_evidence_identity(seen_names, name, what)
            parsed_evidence.append({"path": p, "bytes": entry["bytes"], "sha256": entry["sha256"], "name": name})
        if status == "completed" and not parsed_evidence:
            raise LedgerError(f"{what}: success requires at least one evidence file")
        ev_dir = found_ev_dirs.get(pos)
        if ev_dir is None:
            if parsed_evidence:
                raise LedgerError(f"{what}: missing evidence directory")
            actual_names = []
        else:
            actual_names = _validate_evidence_dir(ev_dir, allow_missing=False)
        if sorted(actual_names) != sorted(item["name"] for item in parsed_evidence):
            raise LedgerError(f"{what}: extra or missing sealed evidence")
        for item in parsed_evidence:
            file_path = ev_dir / item["name"]
            st = _require_file(file_path, f"{what} evidence file")
            data = _read_file(file_path, f"{what} evidence file")
            if len(data) != item["bytes"] or st.st_size != item["bytes"]:
                raise LedgerError(f"{what}: evidence length mismatch")
            if _sha(data) != item["sha256"]:
                raise LedgerError(f"{what}: evidence digest mismatch")
        prev_term_inv = obj["invocation"]
        clean_evidence = [
            {"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]} for item in parsed_evidence
        ]
        terminals.append(
            {
                "data": {**obj, "evidence": clean_evidence},
                "sha": obj_sha,
            }
        )

    pending = intent_count - 1 if len(term_paths) == intent_count - 1 else None
    if pending is not None:
        ev_dir = found_ev_dirs.get(pending)
        if ev_dir is not None:
            _validate_evidence_dir(ev_dir, allow_missing=False)
    for pos in found_ev_dirs:
        if pos >= intent_count:
            raise LedgerError("evidence root: directory for unstarted unit")
        if pos == pending:
            continue
        if pos >= len(term_paths):
            raise LedgerError("evidence root: unexpected unit directory")

    return {
        "plan": plan,
        "plan_raw": plan_raw,
        "plan_sha": plan_sha,
        "invocations": invocations,
        "intents": intents,
        "terminals": terminals,
        "intent_count": intent_count,
        "terminal_count": len(term_paths),
        "pending": pending,
    }


def _build_report(state: dict) -> dict:
    plan = state["plan"]
    units = plan["units"]
    invocations = state["invocations"]
    intents = state["intents"]
    terminals = state["terminals"]
    pending = state["pending"]
    reports_units = []
    counts = {
        "planned": len(units),
        "started": state["intent_count"],
        "completed": 0,
        "failed": 0,
        "interrupted": 0,
        "pending": 0 if pending is None else 1,
        "unstarted": len(units) - state["intent_count"],
    }
    for pos, unit_sha in enumerate(units):
        if pos < len(terminals):
            term = terminals[pos]["data"]
            status = term["status"]
            counts[status] += 1
            entry = {
                "position": pos,
                "unit_sha256": unit_sha,
                "status": status,
                "invocation": term["invocation"],
                "diagnostic": term["diagnostic"],
                "evidence": [
                    {"path": e["path"], "bytes": e["bytes"], "sha256": e["sha256"]} for e in term["evidence"]
                ],
            }
        elif pending is not None and pos == pending:
            entry = {
                "position": pos,
                "unit_sha256": unit_sha,
                "status": "pending",
                "invocation": intents[pos]["data"]["invocation"],
                "diagnostic": None,
                "evidence": [],
            }
        else:
            entry = {
                "position": pos,
                "unit_sha256": unit_sha,
                "status": "unstarted",
                "invocation": None,
                "diagnostic": None,
                "evidence": [],
            }
        reports_units.append(entry)
    return {
        "schema": REPORT_SCHEMA,
        "run_id": plan["run_id"],
        "split": plan["split"],
        "plan": {
            "config_sha256": plan["config_sha256"],
            "code_sha256": plan["code_sha256"],
            "environment_sha256": plan["environment_sha256"],
            "model_sha256": plan["model_sha256"],
            "budget_bytes": plan["budget_bytes"],
            "units": list(plan["units"]),
        },
        "plan_sha256": state["plan_sha"],
        "invocation_count": len(invocations),
        "counts": counts,
        "units": reports_units,
    }


def _fresh_report(plan: dict, plan_sha: str) -> dict:
    return {
        "schema": REPORT_SCHEMA,
        "run_id": plan["run_id"],
        "split": plan["split"],
        "plan": {
            "config_sha256": plan["config_sha256"],
            "code_sha256": plan["code_sha256"],
            "environment_sha256": plan["environment_sha256"],
            "model_sha256": plan["model_sha256"],
            "budget_bytes": plan["budget_bytes"],
            "units": list(plan["units"]),
        },
        "plan_sha256": plan_sha,
        "invocation_count": 0,
        "counts": {
            "planned": len(plan["units"]),
            "started": 0,
            "completed": 0,
            "failed": 0,
            "interrupted": 0,
            "pending": 0,
            "unstarted": len(plan["units"]),
        },
        "units": [
            {
                "position": pos,
                "unit_sha256": unit_sha,
                "status": "unstarted",
                "invocation": None,
                "diagnostic": None,
                "evidence": [],
            }
            for pos, unit_sha in enumerate(plan["units"])
        ],
    }


def _recognized_root_entries(names: set[str]) -> bool:
    if not names <= _ROOT_NAMES:
        return False
    if not names:
        return True
    return LOCK_NAME in names


def _normalize_root(root: os.PathLike | str) -> Path:
    return Path(os.path.abspath(os.fspath(root)))


def _lock_for_inspect(root_path: Path, entries: set[str]) -> int | None:
    if LOCK_NAME not in entries:
        raise LedgerError("unrecognized ledger root: missing lock")
    return _acquire_lock(root_path / LOCK_NAME, create=False, modify=False)


def inspect_run(root: Path, plan: dict) -> dict:
    plan_data, plan_raw, plan_sha = _validate_plan(plan)
    root_path = _normalize_root(root)
    if not os.path.lexists(root_path):
        return _fresh_report(plan_data, plan_sha)
    _require_dir(root_path, "root")
    entries = set(_entry_names(root_path))
    if not entries:
        return _fresh_report(plan_data, plan_sha)
    if not _recognized_root_entries(entries):
        raise LedgerError("unrecognized ledger root")
    fd = _lock_for_inspect(root_path, entries)
    assert fd is not None
    try:
        entries_after = set(_entry_names(root_path))
        if PLAN_NAME not in entries_after:
            if not entries_after <= {LOCK_NAME, STAGING_DIR}:
                raise LedgerError("unrecognized ledger root")
            _validate_staging(root_path)
            return _fresh_report(plan_data, plan_sha)
        state = _read_and_validate(root_path, plan_raw, plan_sha, plan_data)
        return _build_report(state)
    finally:
        _release_lock(fd)


def run(root: Path, plan: dict, work) -> dict:
    if not callable(work):
        raise LedgerError("work callback must be callable")
    plan_data, plan_raw, plan_sha = _validate_plan(plan)
    plan = plan_data
    units = plan["units"]
    unit_count = len(units)
    budget = plan["budget_bytes"]
    root_path = _normalize_root(root)

    if not os.path.lexists(root_path):
        try:
            os.makedirs(root_path, exist_ok=False)
        except FileExistsError:
            pass
        except OSError as exc:
            raise LedgerError("root: cannot create directory") from exc
    else:
        _require_dir(root_path, "root")
        pre_entries = set(_entry_names(root_path))
        if pre_entries and (not _recognized_root_entries(pre_entries) or LOCK_NAME not in pre_entries):
            raise LedgerError("unrecognized ledger root")

    fd = _acquire_lock(root_path / LOCK_NAME, create=True, modify=True)
    try:
        entries = set(_entry_names(root_path))
        if not _recognized_root_entries(entries):
            raise LedgerError("unrecognized ledger root")
        if PLAN_NAME not in entries:
            if not entries <= {LOCK_NAME, STAGING_DIR}:
                raise LedgerError("unrecognized ledger root")
            _validate_staging(root_path)
            total_now = _tree_bytes(root_path)
            if total_now + len(plan_raw) + CLOSEOUT_RESERVE > budget:
                raise LedgerCapacityError("insufficient budget for plan and closeout reserve")
            _publish(root_path, root_path / PLAN_NAME, plan_raw)
            state = None
            sealed_count = 0
            pending = None
            inv_count = 0
            last_inv_sha = None
        else:
            state = _read_and_validate(root_path, plan_raw, plan_sha, plan_data)
            sealed_count = state["terminal_count"]
            pending = state["pending"]
            inv_count = len(state["invocations"])
            last_inv_sha = state["invocations"][-1]["sha"] if inv_count else None
            if pending is None and state["intent_count"] == unit_count:
                return _build_report(state)

        start_pos = sealed_count + (1 if pending is not None else 0)
        next_inv = inv_count + 1
        inv_sha = None
        invocation_committed = False
        invocation_started = None

        def commit_invocation(started_utc: str) -> str:
            nonlocal inv_count, last_inv_sha, inv_sha, invocation_committed, invocation_started
            _ensure_dir(root_path / INVOCATIONS_DIR)
            raw = _build_invocation(next_inv, started_utc, plan_sha, inv_count if inv_count else None, last_inv_sha)
            target = root_path / INVOCATIONS_DIR / f"{next_inv:06d}.json"
            _publish(root_path, target, raw)
            inv_count += 1
            inv_sha = _sha(raw)
            last_inv_sha = inv_sha
            invocation_committed = True
            invocation_started = started_utc
            return inv_sha

        if pending is not None:
            pos = pending
            intent = state["intents"][pos]
            evidence = _scan_evidence_for_seal(root_path, pos)
            inv_started = _now()
            inv_raw = _build_invocation(
                next_inv, inv_started, plan_sha, inv_count if inv_count else None, last_inv_sha
            )
            term = _build_terminal(
                plan_sha,
                intent["data"],
                intent["sha"],
                "interrupted",
                _now(),
                {"type": "Interrupted", "reason": INTERRUPTED_REASON},
                evidence,
            )
            term_raw = _canonical(term)
            total_now = _tree_bytes(root_path)
            if total_now + len(inv_raw) + len(term_raw) > budget:
                raise LedgerCapacityError("insufficient budget for linked invocation and interrupted closeout")
            _ensure_dir(root_path / INVOCATIONS_DIR)
            _publish(root_path, root_path / INVOCATIONS_DIR / f"{next_inv:06d}.json", inv_raw)
            inv_count += 1
            inv_sha = _sha(inv_raw)
            last_inv_sha = inv_sha
            invocation_committed = True
            invocation_started = inv_started
            if not _publish_terminal_if_capacity(root_path, pos, term, budget):
                raise LedgerCapacityError("insufficient budget for interrupted terminal closeout")
            sealed_count += 1
            pending = None
            start_pos = sealed_count

        if start_pos < unit_count and not invocation_committed:
            total_now = _tree_bytes(root_path)
            probe_inv = _build_invocation(
                next_inv, _now(), plan_sha, inv_count if inv_count else None, last_inv_sha
            )
            probe_intent = _build_intent(
                plan_sha,
                start_pos,
                units[start_pos],
                next_inv,
                _sha(probe_inv),
                _now(),
            )
            if total_now + len(probe_inv) + len(probe_intent) + CLOSEOUT_RESERVE > budget:
                raise LedgerCapacityError("insufficient budget for next invocation and closeout reserve")
            commit_invocation(_now())

        for pos in range(start_pos, unit_count):
            intent_started = _now()
            intent_raw = _build_intent(plan_sha, pos, units[pos], next_inv, inv_sha, intent_started)
            intent_sha = _sha(intent_raw)
            intent = _loads_strict(intent_raw, "intent")
            total_now = _tree_bytes(root_path)
            if total_now + len(intent_raw) + CLOSEOUT_RESERVE > budget:
                raise LedgerCapacityError("insufficient budget before starting next unit")
            _ensure_dir(root_path / INTENTS_DIR)
            _publish(root_path, root_path / INTENTS_DIR / f"{pos:06d}.json", intent_raw)
            _ensure_dir(root_path / EVIDENCE_DIR)
            ev_dir = root_path / EVIDENCE_DIR / f"{pos:06d}"
            try:
                os.mkdir(ev_dir)
            except FileExistsError as exc:
                raise LedgerError("evidence directory already exists for fresh start") from exc
            work_exc: Exception | None = None
            try:
                work(pos, ev_dir)
            except Exception as exc:
                if _is_fatal_work_exception(exc):
                    try:
                        evidence = _scan_evidence_for_seal(root_path, pos)
                    except LedgerError as ledger_exc:
                        raise ledger_exc from exc
                    term = _build_terminal(
                        plan_sha, intent, intent_sha, "failed", _now(), _diagnostic(exc), evidence
                    )
                    if _publish_terminal_if_capacity(root_path, pos, term, budget):
                        raise
                    raise LedgerCapacityError(
                        f"insufficient budget to seal failed terminal for position {pos}"
                    ) from exc
                work_exc = exc
            total_after = _tree_bytes(root_path)
            if total_after > budget - CLOSEOUT_RESERVE:
                try:
                    evidence = _scan_evidence_for_seal(root_path, pos)
                except LedgerError as ledger_exc:
                    if work_exc is not None:
                        raise ledger_exc from work_exc
                    raise
                diag = {"type": "LedgerCapacityError", "reason": "budget allowance exceeded after callback"}
                term = _build_terminal(plan_sha, intent, intent_sha, "failed", _now(), diag, evidence)
                message = "budget allowance exceeded after callback"
                if _publish_terminal_if_capacity(root_path, pos, term, budget):
                    if work_exc is not None:
                        raise LedgerCapacityError(message) from work_exc
                    raise LedgerCapacityError(message)
                message = "budget allowance exceeded after callback; failed terminal does not fit remaining budget"
                if work_exc is not None:
                    raise LedgerCapacityError(message) from work_exc
                raise LedgerCapacityError(message)
            if work_exc is not None:
                try:
                    evidence = _scan_evidence_for_seal(root_path, pos)
                except LedgerError as ledger_exc:
                    raise ledger_exc from work_exc
                term = _build_terminal(
                    plan_sha, intent, intent_sha, "failed", _now(), _diagnostic(work_exc), evidence
                )
                if _publish_terminal_if_capacity(root_path, pos, term, budget):
                    continue
                raise LedgerCapacityError(
                    f"insufficient budget to seal failed terminal for position {pos}"
                ) from work_exc
            evidence = _scan_evidence_for_seal(root_path, pos)
            if not evidence:
                diag = {"type": "NoEvidence", "reason": NO_EVIDENCE_REASON}
                term = _build_terminal(plan_sha, intent, intent_sha, "failed", _now(), diag, evidence)
                if _publish_terminal_if_capacity(root_path, pos, term, budget):
                    continue
                raise LedgerCapacityError(
                    f"insufficient budget to seal failed terminal for position {pos}"
                )
            term = _build_terminal(plan_sha, intent, intent_sha, "completed", _now(), None, evidence)
            if not _publish_terminal_if_capacity(root_path, pos, term, budget):
                raise LedgerCapacityError(
                    "terminal metadata closeout exceeds remaining budget; pending start preserved"
                )
        state = _read_and_validate(root_path, plan_raw, plan_sha, plan_data)
        return _build_report(state)
    finally:
        _release_lock(fd)
