"""PRISM-TASK-0030: one durable blind-reference callback.

One synchronous keyword-only callback for one authenticated frame entry. The future trusted
runner owns index authentication, ledger invocation, directory creation, capacity, outer
clocks and monitoring. This module validates its arguments and exclusive unit directory,
reads the fixed packet once through 0029, performs at most one bounded 0026 reference
exchange, persists the five fixed evidence files synchronously before 0027 validation and
returns only after a complete disposition. No CLI, runner, monitor, batch, audit, edits or
policy is implemented here.
"""

from __future__ import annotations

import math
import os
import stat
import time
from pathlib import Path

from prism import attribution_frames as _frames
from prism import attribution_response as _response
from prism import attribution_transport as _transport
from prism import ledger as _ledger

__all__ = ("record_blind",)

KIND = "reference"
START_SCHEMA = "prism-attribution-blind-start-v1"
EXCHANGE_SCHEMA = "prism-attribution-blind-exchange-v1"
RESULT_SCHEMA = "prism-attribution-blind-result-v1"
MAX_EXCHANGE_S = 60.0
MAX_STDOUT_BYTES = 2_000_000
MAX_STDERR_BYTES = 65_536
MAX_METADATA_BYTES = 65_536
MAX_UNIT_BYTES = 2_131_072

_START_NAME = "start.json"
_STDOUT_NAME = "stdout.bin"
_STDERR_NAME = "stderr.bin"
_EXCHANGE_NAME = "exchange.json"
_RESULT_NAME = "result.json"
_NAMES = (_START_NAME, _STDOUT_NAME, _STDERR_NAME, _EXCHANGE_NAME, _RESULT_NAME)
_O_BINARY = getattr(os, "O_BINARY", 0)
_PATH_TYPE = type(Path("."))
_STATUSES = frozenset(
    {"ok", "timeout", "output_overflow", "io_error", "input_pipe_closed", "nonzero_exit"}
)
_SEMANTIC_STATES = frozenset({"unique", "ambiguous", "unsupported"})
_VALIDATION_CATEGORIES = frozenset(
    {"transport", "packet", "framing", "schema", "digest", "state", "component/metric"}
)


def _monotonic() -> float:
    return time.monotonic()


def _short_detail(value: object) -> str:
    return " ".join(str(value).split())[:240]


def _validate_deadline(deadline: object) -> float:
    if type(deadline) not in (int, float):
        raise ValueError("deadline must be a finite built-in number")
    try:
        value = float(deadline)
    except OverflowError:
        raise ValueError("deadline must be finite") from None
    if not math.isfinite(value):
        raise ValueError("deadline must be finite")
    return value


def _validate_index_sha256(index_sha256: object) -> str:
    if not _ledger._is_hex64(index_sha256):
        raise ValueError("index_sha256 must be lowercase 64-hex")
    return index_sha256


def _validate_entry(entry: object) -> str:
    if type(entry) is not _frames.FrameEntry:
        raise ValueError("entry must be an exact FrameEntry")
    _frames._validate_entry(entry)
    unit_sha = entry.unit_sha256
    if not _ledger._is_hex64(unit_sha):
        raise ValueError("entry unit digest is invalid")
    return unit_sha


def _validate_directory(directory: object, ledger_index: int) -> Path:
    if type(directory) is not _PATH_TYPE:
        raise ValueError("directory must be an exact pathlib.Path")
    if not directory.is_absolute():
        raise ValueError("directory must be absolute")
    if "\x00" in str(directory):
        raise ValueError("directory contains NUL")
    parts = directory.parts
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("directory must not contain traversal")
    expected = f"{ledger_index:06d}"
    if len(parts) < 3 or parts[-2] != "evidence" or parts[-1] != expected:
        raise ValueError(f"directory must be under evidence/{expected}")
    current = Path(parts[0])
    chain = [current]
    for part in parts[1:]:
        current = current / part
        chain.append(current)
    for item in chain:
        st = os.lstat(item)
        if _ledger._is_linklike(st) or not stat.S_ISDIR(st.st_mode):
            raise ValueError("directory path component must be a non-link directory")
    with os.scandir(directory) as entries:
        if next(entries, None) is not None:
            raise ValueError("unit directory must be empty")
    return directory


def _write_exclusive(path: Path, data: bytes) -> None:
    if type(data) is not bytes:
        raise OSError(f"blind callback: {path.name} payload must be built-in bytes")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError as exc:
        raise OSError(f"blind callback: refusing to overwrite {path.name}") from exc
    failure: BaseException | None = None
    try:
        view = memoryview(data)
        offset = 0
        while offset < len(data):
            written = os.write(fd, view[offset:])
            if type(written) is not int or written <= 0 or written > len(data) - offset:
                raise OSError(f"blind callback: short or invalid write for {path.name}")
            offset += written
        if os.fstat(fd).st_size != len(data):
            raise OSError(f"blind callback: incomplete write for {path.name}")
        os.fsync(fd)
    except BaseException as exc:
        failure = exc
        raise
    finally:
        try:
            os.close(fd)
        except BaseException:
            if failure is None:
                raise


def _encode(obj: object) -> bytes:
    return _ledger._canonical(obj)


def _validate_exchange_record(result: object, packet_size: int) -> None:
    if type(result) is not _transport.Exchange:
        raise ValueError("transport must return an exact Exchange")
    if type(result.status) is not str or result.status not in _STATUSES:
        raise ValueError("exchange status is invalid")
    if type(result.stdout) is not bytes:
        raise ValueError("exchange stdout must be built-in bytes")
    if len(result.stdout) > MAX_STDOUT_BYTES:
        raise ValueError("exchange stdout exceeds cap")
    if type(result.stderr) is not bytes:
        raise ValueError("exchange stderr must be built-in bytes")
    if len(result.stderr) > MAX_STDERR_BYTES:
        raise ValueError("exchange stderr exceeds cap")
    if type(result.stdout_overflow) is not bool:
        raise ValueError("exchange stdout_overflow must be built-in bool")
    if type(result.stderr_overflow) is not bool:
        raise ValueError("exchange stderr_overflow must be built-in bool")
    if type(result.input_bytes_sent) is not int:
        raise ValueError("exchange input_bytes_sent must be built-in int")
    if not (0 <= result.input_bytes_sent <= packet_size):
        raise ValueError("exchange input_bytes_sent out of range")
    if result.exit_code is not None and type(result.exit_code) is not int:
        raise ValueError("exchange exit_code must be built-in int or None")
    if type(result.elapsed) is not float or not math.isfinite(result.elapsed):
        raise ValueError("exchange elapsed must be finite built-in float")
    if result.elapsed < 0.0:
        raise ValueError("exchange elapsed must be nonnegative")
    if result.diagnostic is not None and type(result.diagnostic) is not str:
        raise ValueError("exchange diagnostic must be built-in str or None")


def _transport_failures(
    result: _transport.Exchange, *, timely: bool, packet_size: int
) -> list[tuple[str, str]]:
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


def _record_blind(
    entry: object,
    index_sha256: object,
    directory: object,
    deadline: object,
    callback_entry: float,
) -> None:
    if type(callback_entry) not in (int, float):
        raise ValueError("monotonic entry reading is invalid")
    callback_entry = float(callback_entry)
    if not math.isfinite(callback_entry):
        raise ValueError("monotonic entry reading is invalid")
    deadline_value = _validate_deadline(deadline)
    _validate_entry(entry)
    unit_sha = entry.unit_sha256
    index_sha = _validate_index_sha256(index_sha256)
    unit_dir = _validate_directory(directory, entry.ledger_index)
    effective = min(deadline_value, callback_entry + MAX_EXCHANGE_S)
    if not math.isfinite(effective):
        raise ValueError("effective cutoff is not finite")
    started_utc = _ledger._now()
    if type(started_utc) is not str:
        raise ValueError("start UTC timestamp is invalid")
    metadata_used = 0
    total_used = 0

    def write_file(name: str, data: bytes, *, metadata: bool, cap: int) -> None:
        nonlocal metadata_used, total_used
        if metadata and metadata_used + len(data) > MAX_METADATA_BYTES:
            raise OSError("blind callback: metadata bound exceeded")
        if len(data) > cap:
            raise OSError(f"blind callback: {name} exceeds size bound")
        if total_used + len(data) > MAX_UNIT_BYTES:
            raise OSError("blind callback: unit size bound exceeded")
        _write_exclusive(unit_dir / name, data)
        if metadata:
            metadata_used += len(data)
        total_used += len(data)

    start_bytes = _encode(
        {
            "schema": START_SCHEMA,
            "kind": KIND,
            "ledger_index": entry.ledger_index,
            "primary_position": entry.primary_position,
            "index_sha256": index_sha,
            "unit_sha256": unit_sha,
            "packet_size": entry.size,
            "packet_sha256": entry.sha256,
            "started_utc": started_utc,
            "monotonic_start": callback_entry,
            "effective_deadline": effective,
        }
    )
    start_sha = _ledger._sha(start_bytes)
    write_file(_START_NAME, start_bytes, metadata=True, cap=MAX_METADATA_BYTES)
    if _monotonic() >= effective:
        raise OSError("blind callback: precondition failed: deadline expired before launch")

    packet = _frames.read_packet(entry)
    if (
        type(packet) is not bytes
        or len(packet) != entry.size
        or _ledger._sha(packet) != entry.sha256
    ):
        raise ValueError("read_packet returned unverified packet bytes")
    if _monotonic() >= effective:
        raise OSError("blind callback: precondition failed: deadline expired before launch")

    result = _transport.exchange(KIND, packet, deadline=effective)
    returned_at = _monotonic()
    if type(returned_at) not in (int, float):
        raise ValueError("monotonic return reading is invalid")
    returned_at = float(returned_at)
    if not math.isfinite(returned_at):
        raise ValueError("monotonic return reading is invalid")
    _validate_exchange_record(result, len(packet))
    timely = returned_at < effective
    failures = _transport_failures(result, timely=timely, packet_size=len(packet))

    stdout_bytes = result.stdout
    stderr_bytes = result.stderr
    write_file(_STDOUT_NAME, stdout_bytes, metadata=False, cap=MAX_STDOUT_BYTES)
    write_file(_STDERR_NAME, stderr_bytes, metadata=False, cap=MAX_STDERR_BYTES)
    exchange_bytes = _encode(
        {
            "schema": EXCHANGE_SCHEMA,
            "status": result.status,
            "stdout_overflow": result.stdout_overflow,
            "stderr_overflow": result.stderr_overflow,
            "input_bytes_sent": result.input_bytes_sent,
            "exit_code": result.exit_code,
            "elapsed": result.elapsed,
            "diagnostic": result.diagnostic,
            "stdout_size": len(stdout_bytes),
            "stdout_sha256": _ledger._sha(stdout_bytes),
            "stderr_size": len(stderr_bytes),
            "stderr_sha256": _ledger._sha(stderr_bytes),
            "start_sha256": start_sha,
            "returned_monotonic": returned_at,
            "returned_before_cutoff": timely,
        }
    )
    write_file(_EXCHANGE_NAME, exchange_bytes, metadata=True, cap=MAX_METADATA_BYTES)
    exchange_sha = _ledger._sha(exchange_bytes)

    if failures:
        disposition = "unavailable_transport"
        validation_category = failures[0][0]
        diagnostic = "; ".join(f"{category}: {detail}" for category, detail in failures)
        box = None
    else:
        try:
            parsed = _response.validate_reference(packet, result)
        except ValueError as exc:
            if type(exc) is not ValueError:
                raise
            message = str(exc)
            category = _parse_validation_category(message)
            if category is None:
                raise
            disposition = "unavailable_reply_invalid"
            validation_category = category
            diagnostic = message
            box = None
        else:
            state = parsed.get("state") if type(parsed) is dict else None
            if state not in _SEMANTIC_STATES:
                raise ValueError("validated reference reply state is invalid")
            disposition = state
            validation_category = None
            diagnostic = None
            box = list(parsed["box"]) if state == "unique" else None

    result_bytes = _encode(
        {
            "schema": RESULT_SCHEMA,
            "exchange_sha256": exchange_sha,
            "disposition": disposition,
            "validation_category": validation_category,
            "diagnostic": diagnostic,
            "box": box,
        }
    )
    if _monotonic() >= deadline_value:
        raise OSError("blind callback: caller deadline expired before completion")
    write_file(_RESULT_NAME, result_bytes, metadata=True, cap=MAX_METADATA_BYTES)
    if _monotonic() >= deadline_value:
        raise OSError("blind callback: caller deadline expired before completion")


def record_blind(*, entry, index_sha256, directory, deadline) -> None:
    """Record one durable blind-reference disposition for one authenticated frame entry."""
    try:
        callback_entry = _monotonic()
        _record_blind(entry, index_sha256, directory, deadline, callback_entry)
    except (OSError, MemoryError, _ledger.LedgerCapacityError):
        raise
    except Exception as exc:
        raise OSError(
            f"blind callback failed: {type(exc).__name__}: {_short_detail(exc)}"
        ) from exc
