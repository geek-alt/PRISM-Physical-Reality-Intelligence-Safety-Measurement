"""PRISM-TASK-0040 Part E: bounded supervision event journal.

Standard-library-only single event stream per attempt for D108 with a compact
closed-schema binary record and read-only prefix inspection. It has no sample
writer, observer, watchdog/process integration, ledger/archive access or CLI.

Each attempt owns one deterministic file `<kind>-<ordinal:03d>.events` in an
existing trusted dedicated local real directory. Identity is bound to the
verified AttemptReservation fields (kind, ordinal, manifest SHA-256 and slot
record SHA-256) and the same charged AttemptAllowance: writer and inspector
require a matching allowance kind and charge/verify every record against the
allowance event stream. A caller must obtain the AttemptReservation from the
verified quota primitive; this module validates its fields and exact dataclass
types but cannot re-read the separate attempt-slot directory. Blocking writes
belong to the observer side in integration, never to the deadline thread.

Record schema (fixed 137 bytes, big-endian, all framing included):
  magic 4s b"PEVT", version u8=1, record_type u8 (1..10), binding 32s,
  ordinal u32 (0..event_limit-1), time binary64 (finite >=0, shared monotonic,
  nondecreasing), channel_sequence u64 (0=null, else 1..2^64-1, contiguous
  requests from 1 and echoed by their matching reply), event u8 (0=null,
  1..8 for the channel names), position u8 (0=null, else 1..allowance.positions),
  sample_sequence u32 (0=null, else 1..allowance.sample_limit), deadline
  binary64 (0.0=null, else finite >0), code u8 (0=null; disposition code on
  gate_disposition, fault code on fault marker), previous_hash 32s and
  current_hash 32s = SHA-256 of the preceding 105 bytes. The first previous
  hash is 32 zero bytes and each later one is the prior current hash. The
  binding is SHA-256 of the ASCII domain "prism-attribution-event-binding-v1\n"
  plus "kind|ordinal:03d|manifest|slot_record_sha256\n".

Record types: attempt markers start, release, finish_request, finish_response,
exit, drain, fault and closure; plus gate_request and gate_disposition
for position, unit_exit, worker_start, worker_ready, worker_return, reconstruct
and motion. finish_request/finish_response are the D108 attempt markers (with
event "finish", channel sequence and matching deadline); other gate traffic
uses gate_request followed by gate_disposition with matching event, sequence,
position and deadline. An unanswered finish_request is preserved explicitly as
`pending_finish` and leaves a structurally complete result false, like an
unanswered gate; early fault paths without a finish request remain valid.
There is no header or trailer outside the charged records.

Writer precondition: before creating the deterministic file, the supplied
AttemptAllowance's public usage snapshot must show `reservation_attempted`
and at least the 75-byte slot-record supervisor framing charge, proving it was
charged for a slot reservation. The public quota API exposes no reservation
identity, so exact reservation/allowance pairing remains the trusted
integration caller's responsibility; this check only rejects fresh uncharged
allowances and is not a cryptographic scope proof.

Limitations: structural inspection cannot prove durable acknowledgement after
a failed fsync or authorization/successful execution. A complete-looking last
record may have been written before an fsync failure; only the writer's
returned record is an acknowledgement, and external final digests, stage
grammar, sample correlation, release and recovery belong to integration.
An explicit closure record is required: EOF alone never marks a stream
closed, structurally complete or successful. Without an external anchor,
arbitrary truncation at a record boundary is indistinguishable from an intact
unclosed prefix; trailing partial bytes are reported as torn, interior
corruption and bytes after closure are rejected.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import stat
import struct
import threading
from dataclasses import dataclass
from pathlib import Path

from .attribution_quota import (
    ACTION_POSITION_EVENT_SLOTS,
    ATTEMPT_EVENT_SLOTS,
    MAX_ACTION_ATTEMPTS,
    MAX_ATTEMPTS,
    MAX_EVENT_BYTES,
    MAX_POSITIONS,
    MAX_REFERENCE_ATTEMPTS,
    MAX_SAMPLES,
    RECORD_BYTES as SLOT_RECORD_BYTES,
    AttemptAllowance,
    AttemptReservation,
    QuotaError,
)

__all__ = (
    "ATTEMPT_MARKERS",
    "DISPOSITION_CODES",
    "EVENT_RECORD_BYTES",
    "FAULT_CODES",
    "GATE_EVENTS",
    "MAGIC",
    "VERSION",
    "EventJournalInventory",
    "EventJournalWriter",
    "EventRecord",
    "inspect_event_journal",
    "journal_name",
)

MAGIC = b"PEVT"
VERSION = 1
EVENT_RECORD_BYTES = 137
_BODY_BYTES = EVENT_RECORD_BYTES - 32

ATTEMPT_MARKERS = (
    "start",
    "release",
    "finish_request",
    "finish_response",
    "exit",
    "drain",
    "fault",
    "closure",
)
GATE_EVENTS = (
    "position",
    "unit_exit",
    "worker_start",
    "worker_ready",
    "worker_return",
    "reconstruct",
    "motion",
)
_EVENT_NAMES = GATE_EVENTS + ("finish",)
_RECORD_TYPES = ATTEMPT_MARKERS + ("gate_request", "gate_disposition")
DISPOSITION_CODES = ("approved", "denied", "interrupted", "expired", "faulted")
FAULT_CODES = (
    "startup_timeout",
    "position_timeout",
    "worker_timeout",
    "transition_timeout",
    "finish_timeout",
    "exit_timeout",
    "invalid_order",
    "invalid_sequence",
    "wrong_kind",
    "channel_fault",
    "containment_fault",
    "admission_fault",
    "time_regression",
    "cleanup_failed",
    "memory_error",
    "interrupted",
    "os_error",
    "unexpected_error",
    "watchdog_fault",
)

_RECORD_TO_CODE = {name: index + 1 for index, name in enumerate(_RECORD_TYPES)}
_CODE_TO_RECORD = {code: name for name, code in _RECORD_TO_CODE.items()}
_EVENT_TO_CODE = {name: index + 1 for index, name in enumerate(_EVENT_NAMES)}
_CODE_TO_EVENT = {code: name for name, code in _EVENT_TO_CODE.items()}
_DISPOSITION_TO_CODE = {
    name: index + 1 for index, name in enumerate(DISPOSITION_CODES)
}
_CODE_TO_DISPOSITION = {code: name for name, code in _DISPOSITION_TO_CODE.items()}
_FAULT_TO_CODE = {name: index + 1 for index, name in enumerate(FAULT_CODES)}
_CODE_TO_FAULT = {code: name for name, code in _FAULT_TO_CODE.items()}

_BODY = struct.Struct("!4sBB32sIdQBBIdB32s")
_ZERO_HASH = b"\x00" * 32
_MAX_SEQUENCE = (1 << 64) - 1
_MAX_ORDINAL = (1 << 32) - 1
_MAX_JOURNAL_RECORDS = ATTEMPT_EVENT_SLOTS + MAX_POSITIONS * ACTION_POSITION_EVENT_SLOTS
_MAX_JOURNAL_BYTES = _MAX_JOURNAL_RECORDS * EVENT_RECORD_BYTES
_BINDING_DOMAIN = b"prism-attribution-event-binding-v1\n"
_JOURNAL_NAME = re.compile(r"^(reference|action)-([0-9]{3})\.events$")
_SLOT_NAME = re.compile(r"^(reference|action)-([0-9]{3})\.slot$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_PATH_TYPE = type(Path("."))
_O_BINARY = getattr(os, "O_BINARY", 0)
_REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_SPARSE = getattr(stat, "FILE_ATTRIBUTE_SPARSE_FILE", 0x200)


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #


def _builtin_int(value: object, what: str, minimum: int, maximum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{what} must be a built-in int")
    if value < minimum or value > maximum:
        raise ValueError(f"{what} is out of range")
    return value


def _kind(value: object) -> str:
    if type(value) is not str:
        raise TypeError("kind must be a built-in str")
    if value not in ("reference", "action"):
        raise ValueError("kind must be reference or action")
    return value


def _kind_limit(kind: str) -> int:
    return MAX_REFERENCE_ATTEMPTS if kind == "reference" else MAX_ACTION_ATTEMPTS


def _hex64(value: object, what: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{what} must be a built-in str")
    if not _HEX64.fullmatch(value):
        raise ValueError(f"{what} must be lowercase 64-hex")
    return value


def _finite_time(value: object) -> float:
    if type(value) not in (int, float):
        raise TypeError("time must be a built-in int or float")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError("time must be finite") from None
    if not math.isfinite(number) or number < 0.0:
        raise ValueError("time must be finite and nonnegative")
    return number


def _optional_deadline(value: object) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float):
        raise TypeError("deadline must be a built-in int or float or None")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError("deadline must be finite") from None
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError("deadline must be finite and positive")
    return number


def _optional_sequence(value: object) -> int | None:
    if value is None:
        return None
    if type(value) is not int:
        raise TypeError("channel_sequence must be a built-in int or None")
    if value < 1 or value > _MAX_SEQUENCE:
        raise ValueError("channel_sequence is out of range")
    return value


def _optional_position(value: object, allowance: AttemptAllowance) -> int | None:
    if value is None:
        return None
    if type(value) is not int:
        raise TypeError("position must be a built-in int or None")
    if value < 1 or value > MAX_POSITIONS:
        raise ValueError("position is out of range")
    if value > allowance.positions:
        raise ValueError("position exceeds allowance scope")
    return value


def _optional_sample(value: object, allowance: AttemptAllowance) -> int | None:
    if value is None:
        return None
    if type(value) is not int:
        raise TypeError("sample_sequence must be a built-in int or None")
    if value < 1 or value > MAX_SAMPLES or value > allowance.sample_limit:
        raise ValueError("sample_sequence is out of range")
    return value


def _optional_code(value: object, allowed: tuple[str, ...], what: str) -> str | None:
    if value is None:
        return None
    if type(value) is not str:
        raise TypeError(f"{what} must be a built-in str or None")
    if value not in allowed:
        raise ValueError(f"{what} is not a bounded code")
    return value


def _optional_event(value: object) -> str | None:
    if value is None:
        return None
    if type(value) is not str:
        raise TypeError("event must be a built-in str or None")
    if value not in _EVENT_TO_CODE:
        raise ValueError("event is not a bounded event name")
    return value


def _is_linklike(st: os.stat_result | object) -> bool:
    return stat.S_ISLNK(st.st_mode) or bool(
        getattr(st, "st_file_attributes", 0) & _REPARSE
    )


def _validate_directory(directory: object) -> Path:
    if type(directory) is not _PATH_TYPE:
        raise ValueError("directory must be an exact pathlib.Path")
    if not directory.is_absolute():
        raise ValueError("directory must be absolute")
    if "\x00" in str(directory):
        raise ValueError("directory contains NUL")
    parts = directory.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError("directory must not contain traversal")
    current = Path(parts[0])
    chain = [current]
    for part in parts[1:]:
        current = current / part
        chain.append(current)
    for item in chain:
        try:
            st = os.lstat(item)
        except FileNotFoundError:
            raise QuotaError("directory_missing") from None
        if _is_linklike(st):
            raise QuotaError("directory_link")
        if not stat.S_ISDIR(st.st_mode):
            raise QuotaError("directory_not_directory")
    return directory


def journal_name(kind: object, ordinal: object) -> str:
    """Deterministic event journal filename for one attempt scope."""
    checked_kind = _kind(kind)
    checked_ordinal = _builtin_int(
        ordinal, "ordinal", 0, _kind_limit(checked_kind) - 1
    )
    return f"{checked_kind}-{checked_ordinal:03d}.events"


def _validate_reservation(reservation: object) -> tuple[str, int, str, str]:
    if type(reservation) is not AttemptReservation:
        raise TypeError("reservation must be an exact AttemptReservation")
    kind = _kind(reservation.kind)
    ordinal = _builtin_int(
        reservation.ordinal, "reservation.ordinal", 0, _kind_limit(kind) - 1
    )
    manifest = _hex64(reservation.manifest_sha256, "reservation.manifest_sha256")
    record_sha = _hex64(reservation.record_sha256, "reservation.record_sha256")
    _hex64(reservation.prior_inventory_digest, "reservation.prior_inventory_digest")
    if (
        type(reservation.name) is not str
        or reservation.name != f"{kind}-{ordinal:03d}.slot"
    ):
        raise QuotaError("reservation_invalid")
    if (
        type(reservation.record_bytes) is not int
        or reservation.record_bytes != SLOT_RECORD_BYTES
    ):
        raise QuotaError("reservation_invalid")
    return kind, ordinal, manifest, record_sha


def _scope(
    directory: object, reservation: object, allowance: object
) -> tuple[Path, str, bytes, AttemptAllowance]:
    root = _validate_directory(directory)
    kind, ordinal, manifest, record_sha = _validate_reservation(reservation)
    if type(allowance) is not AttemptAllowance:
        raise TypeError("allowance must be an exact AttemptAllowance")
    if allowance.kind != kind:
        raise QuotaError("allowance_kind_mismatch")
    canonical = f"{kind}|{ordinal:03d}|{manifest}|{record_sha}".encode("ascii")
    binding = hashlib.sha256(_BINDING_DOMAIN + canonical).digest()
    return root, journal_name(kind, ordinal), binding, allowance


def _require_reserved_allowance(allowance: AttemptAllowance) -> None:
    usage = allowance.usage()
    if (
        usage.kind != allowance.kind
        or usage.reservation_attempted is not True
        or usage.supervisor_framing_used < SLOT_RECORD_BYTES
    ):
        raise QuotaError("allowance_unreserved")


def _entry_size(path: Path, max_bytes: int) -> int:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise QuotaError("journal_missing") from None
    if _is_linklike(st):
        raise QuotaError("link_or_reparse")
    if not stat.S_ISREG(st.st_mode):
        raise QuotaError("non_regular_entry")
    if st.st_nlink != 1:
        raise QuotaError("multiply_linked_entry")
    if getattr(st, "st_file_attributes", 0) & _SPARSE:
        raise QuotaError("sparse_entry")
    if type(st.st_size) is not int or st.st_size < 0 or st.st_size > max_bytes:
        raise QuotaError("journal_oversized")
    return st.st_size


def _scan_directory(root: Path, target_name: str, target_max_bytes: int) -> None:
    names: list[str] = []
    with os.scandir(root) as entries:
        for entry in entries:
            names.append(entry.name)
            if len(names) > MAX_ATTEMPTS:
                raise QuotaError("directory_file_bound")
    for name in names:
        match = _JOURNAL_NAME.fullmatch(name)
        if match is None:
            raise QuotaError("unexpected_entry")
        kind = match.group(1)
        ordinal = int(match.group(2))
        if ordinal >= _kind_limit(kind):
            raise QuotaError("unexpected_entry")
        limit = target_max_bytes if name == target_name else _MAX_JOURNAL_BYTES
        _entry_size(root / name, limit)


# --------------------------------------------------------------------------- #
# Closed-schema record and structural state
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class EventRecord:
    """Decoded immutable event record; no payloads or arbitrary messages."""

    ordinal: int
    binding: str
    time: float
    record_type: str
    event: str | None
    channel_sequence: int | None
    position: int | None
    sample_sequence: int | None
    deadline: float | None
    code: str | None
    previous_hash: str
    current_hash: str


@dataclass(frozen=True, slots=True)
class EventJournalInventory:
    """Immutable read-only inspection of one attempt event stream prefix."""

    kind: str
    ordinal: int
    name: str
    manifest_sha256: str
    record_sha256: str
    binding: str
    positions: int
    size: int
    state: str
    records: tuple[EventRecord, ...]
    complete_records: int
    torn: bool
    partial_bytes: int
    charged_event_slots: int
    charged_event_bytes: int
    allowance_events_used: int
    allowance_event_bytes_used: int
    chain_head: str | None
    closed: bool
    markers: tuple[str, ...]
    pending_gate: EventRecord | None
    pending_finish: EventRecord | None
    structurally_complete: bool


class _State:
    __slots__ = (
        "last_time",
        "markers",
        "pending_gate",
        "finish_seq",
        "finish_deadline",
        "finish_requested",
        "pending_finish",
        "faulted",
        "closed",
        "next_sequence",
    )

    def __init__(self) -> None:
        self.last_time: float | None = None
        self.markers: set[str] = set()
        self.pending_gate: tuple[str, int, int | None, float] | None = None
        self.finish_seq: int | None = None
        self.finish_deadline: float | None = None
        self.finish_requested = False
        self.pending_finish = False
        self.faulted = False
        self.closed = False
        self.next_sequence = 1

    def clone(self) -> "_State":
        other = _State()
        other.last_time = self.last_time
        other.markers = set(self.markers)
        other.pending_gate = self.pending_gate
        other.finish_seq = self.finish_seq
        other.finish_deadline = self.finish_deadline
        other.finish_requested = self.finish_requested
        other.pending_finish = self.pending_finish
        other.faulted = self.faulted
        other.closed = self.closed
        other.next_sequence = self.next_sequence
        return other


def _fields_none(*values: object) -> bool:
    return all(value is None for value in values)


def _advance(
    state: _State,
    *,
    ordinal: int,
    record_type: str,
    time_value: float,
    event: str | None,
    channel_sequence: int | None,
    position: int | None,
    sample_sequence: int | None,
    deadline: float | None,
    code: str | None,
    allowance: AttemptAllowance,
) -> None:
    if state.closed:
        raise QuotaError("traffic_after_closure")
    if not math.isfinite(time_value) or time_value < 0.0:
        raise QuotaError("invalid_time")
    if state.last_time is not None and time_value < state.last_time:
        raise QuotaError("time_regression")
    first = ordinal == 0
    if first and record_type != "start":
        raise QuotaError("start_required")
    if not first and record_type == "start":
        raise QuotaError("duplicate_marker")
    if record_type in ATTEMPT_MARKERS and record_type in state.markers:
        raise QuotaError("duplicate_marker")
    if state.faulted and record_type not in ("exit", "drain", "closure"):
        raise QuotaError("traffic_after_fault")
    if state.finish_requested and record_type in ("gate_request", "gate_disposition"):
        raise QuotaError("traffic_after_finish")

    if record_type in ("start", "release", "exit", "drain", "closure"):
        if not _fields_none(
            event, channel_sequence, position, sample_sequence, deadline, code
        ):
            raise QuotaError("schema_invalid")
    elif record_type == "fault":
        if not _fields_none(
            event, channel_sequence, position, sample_sequence, deadline
        ):
            raise QuotaError("schema_invalid")
        if type(code) is not str or code not in _FAULT_TO_CODE:
            raise QuotaError("schema_invalid")
        state.faulted = True
    elif record_type in ("finish_request", "finish_response"):
        if event != "finish" or position is not None:
            raise QuotaError("schema_invalid")
        if code is not None:
            raise QuotaError("schema_invalid")
        if channel_sequence is None:
            raise QuotaError("schema_invalid")
        if deadline is None:
            raise QuotaError("schema_invalid")
        if sample_sequence is not None and not (
            1 <= sample_sequence <= allowance.sample_limit
        ):
            raise QuotaError("schema_invalid")
        if record_type == "finish_request":
            if state.pending_gate is not None:
                raise QuotaError("gate_already_pending")
            if channel_sequence != state.next_sequence:
                raise QuotaError("invalid_sequence")
            state.next_sequence += 1
            state.finish_requested = True
            state.pending_finish = True
            state.finish_seq = channel_sequence
            state.finish_deadline = deadline
        else:
            if not state.finish_requested:
                raise QuotaError("finish_order")
            if (
                channel_sequence != state.finish_seq
                or deadline != state.finish_deadline
            ):
                raise QuotaError("finish_mismatch")
            state.pending_finish = False
    elif record_type == "gate_request":
        if event not in GATE_EVENTS:
            raise QuotaError("schema_invalid")
        if code is not None:
            raise QuotaError("schema_invalid")
        if deadline is None or channel_sequence is None:
            raise QuotaError("schema_invalid")
        if position is not None and not (1 <= position <= allowance.positions):
            raise QuotaError("schema_invalid")
        if sample_sequence is not None and not (
            1 <= sample_sequence <= allowance.sample_limit
        ):
            raise QuotaError("schema_invalid")
        if state.pending_gate is not None:
            raise QuotaError("gate_already_pending")
        if channel_sequence != state.next_sequence:
            raise QuotaError("invalid_sequence")
        state.next_sequence += 1
        state.pending_gate = (event, channel_sequence, position, deadline)
    elif record_type == "gate_disposition":
        pending = state.pending_gate
        if pending is None:
            raise QuotaError("gate_mismatch")
        if event not in GATE_EVENTS:
            raise QuotaError("schema_invalid")
        if type(code) is not str or code not in _DISPOSITION_TO_CODE:
            raise QuotaError("schema_invalid")
        if sample_sequence is not None and not (
            1 <= sample_sequence <= allowance.sample_limit
        ):
            raise QuotaError("schema_invalid")
        expected_event, expected_seq, expected_position, expected_deadline = pending
        if (
            event != expected_event
            or channel_sequence != expected_seq
            or position != expected_position
            or deadline != expected_deadline
        ):
            raise QuotaError("gate_mismatch")
        state.pending_gate = None
    else:
        raise QuotaError("schema_invalid")

    if record_type in ATTEMPT_MARKERS:
        state.markers.add(record_type)
    state.last_time = time_value
    if record_type == "closure":
        state.closed = True


def _normalize_writer_fields(
    record_type: object,
    time_value: object,
    event: object,
    channel_sequence: object,
    position: object,
    sample_sequence: object,
    deadline: object,
    disposition: object,
    fault: object,
    allowance: AttemptAllowance,
) -> dict[str, object]:
    if type(record_type) is not str:
        raise TypeError("record_type must be a built-in str")
    if record_type not in _RECORD_TO_CODE:
        raise ValueError("record_type is not a bounded record type")
    checked_time = _finite_time(time_value)
    checked_event = _optional_event(event)
    checked_sequence = _optional_sequence(channel_sequence)
    checked_position = _optional_position(position, allowance)
    checked_sample = _optional_sample(sample_sequence, allowance)
    checked_deadline = _optional_deadline(deadline)
    checked_disposition = _optional_code(disposition, DISPOSITION_CODES, "disposition")
    checked_fault = _optional_code(fault, FAULT_CODES, "fault")
    if record_type == "gate_disposition":
        if checked_disposition is None or checked_fault is not None:
            raise ValueError("gate_disposition requires only a disposition code")
        checked_code: str | None = checked_disposition
    elif record_type == "fault":
        if checked_fault is None or checked_disposition is not None:
            raise ValueError("fault marker requires only a fault code")
        checked_code = checked_fault
    else:
        if checked_disposition is not None or checked_fault is not None:
            raise ValueError("this record type does not carry a disposition/fault code")
        checked_code = None
    return {
        "record_type": record_type,
        "time": checked_time,
        "event": checked_event,
        "channel_sequence": checked_sequence,
        "position": checked_position,
        "sample_sequence": checked_sample,
        "deadline": checked_deadline,
        "code": checked_code,
    }


def _encode_raw(
    *,
    ordinal: int,
    binding: bytes,
    previous_hash: bytes,
    record_type: str,
    time_value: float,
    event: str | None,
    channel_sequence: int | None,
    position: int | None,
    sample_sequence: int | None,
    deadline: float | None,
    code: str | None,
) -> bytes:
    if code is None:
        code_num = 0
    elif record_type == "gate_disposition":
        code_num = _DISPOSITION_TO_CODE[code]
    else:
        code_num = _FAULT_TO_CODE[code]
    body = _BODY.pack(
        MAGIC,
        VERSION,
        _RECORD_TO_CODE[record_type],
        binding,
        ordinal,
        time_value,
        channel_sequence if channel_sequence is not None else 0,
        _EVENT_TO_CODE[event] if event is not None else 0,
        position if position is not None else 0,
        sample_sequence if sample_sequence is not None else 0,
        deadline if deadline is not None else 0.0,
        code_num,
        previous_hash,
    )
    if len(body) != _BODY_BYTES:
        raise QuotaError("record_corrupt")
    return body + hashlib.sha256(body).digest()


def _decode_raw(
    raw: bytes,
    *,
    expected_ordinal: int,
    binding: bytes,
    previous_hash: bytes,
) -> tuple[dict[str, object], bytes]:
    if len(raw) != EVENT_RECORD_BYTES:
        raise QuotaError("record_corrupt")
    body = raw[:-32]
    if hashlib.sha256(body).digest() != raw[-32:]:
        raise QuotaError("record_corrupt")
    try:
        (
            magic,
            version,
            type_code,
            bind_raw,
            ordinal,
            time_raw,
            seq_raw,
            event_code,
            position_raw,
            sample_raw,
            deadline_raw,
            code_raw,
            prev_raw,
        ) = _BODY.unpack(body)
    except struct.error:
        raise QuotaError("record_corrupt") from None
    if magic != MAGIC or version != VERSION:
        raise QuotaError("record_corrupt")
    record_type = _CODE_TO_RECORD.get(type_code)
    if record_type is None:
        raise QuotaError("record_corrupt")
    if bind_raw != binding:
        raise QuotaError("binding_mismatch")
    if ordinal != expected_ordinal:
        raise QuotaError("ordinal_mismatch")
    if prev_raw != previous_hash:
        raise QuotaError("chain_mismatch")
    if event_code == 0:
        event = None
    else:
        event = _CODE_TO_EVENT.get(event_code)
        if event is None:
            raise QuotaError("record_corrupt")
    if not math.isfinite(time_raw) or time_raw < 0.0:
        raise QuotaError("invalid_time")
    if deadline_raw == 0.0:
        if math.copysign(1.0, deadline_raw) < 0.0:
            raise QuotaError("schema_invalid")
        deadline: float | None = None
    else:
        if not math.isfinite(deadline_raw) or deadline_raw <= 0.0:
            raise QuotaError("schema_invalid")
        deadline = deadline_raw
    if code_raw == 0:
        code: str | None = None
    elif record_type == "gate_disposition":
        code = _CODE_TO_DISPOSITION.get(code_raw)
        if code is None:
            raise QuotaError("record_corrupt")
    elif record_type == "fault":
        code = _CODE_TO_FAULT.get(code_raw)
        if code is None:
            raise QuotaError("record_corrupt")
    else:
        raise QuotaError("schema_invalid")
    fields: dict[str, object] = {
        "record_type": record_type,
        "time": time_raw,
        "event": event,
        "channel_sequence": seq_raw if seq_raw != 0 else None,
        "position": position_raw if position_raw != 0 else None,
        "sample_sequence": sample_raw if sample_raw != 0 else None,
        "deadline": deadline,
        "code": code,
    }
    return fields, raw[-32:]


def _slice_matches(tail: bytes, offset: int, data: bytes) -> bool:
    end = min(len(tail), offset + len(data))
    if end <= offset:
        return True
    return tail[offset:end] == data[: end - offset]


def _validate_partial_prefix(
    tail: bytes,
    *,
    next_ordinal: int,
    binding: bytes,
    previous_hash: bytes,
) -> None:
    if not _slice_matches(tail, 0, MAGIC):
        raise QuotaError("record_corrupt")
    if len(tail) > 4 and tail[4] != VERSION:
        raise QuotaError("record_corrupt")
    if len(tail) > 5 and tail[5] not in _CODE_TO_RECORD:
        raise QuotaError("record_corrupt")
    if not _slice_matches(tail, 6, binding):
        raise QuotaError("binding_mismatch")
    if not _slice_matches(tail, 38, next_ordinal.to_bytes(4, "big")):
        raise QuotaError("ordinal_mismatch")
    if not _slice_matches(tail, 73, previous_hash):
        raise QuotaError("chain_mismatch")


# --------------------------------------------------------------------------- #
# Writer
# --------------------------------------------------------------------------- #


class EventJournalWriter:
    """Single-use serialized owner of one exclusively created event journal."""

    __slots__ = (
        "_root",
        "_name",
        "_path",
        "_binding",
        "_allowance",
        "_fd",
        "_owner_thread",
        "_busy",
        "_poisoned",
        "_closed",
        "_count",
        "_previous_hash",
        "_state",
    )

    def __init__(
        self,
        directory: object,
        reservation: object,
        allowance: object,
    ) -> None:
        root, name, binding, checked_allowance = _scope(
            directory, reservation, allowance
        )
        _require_reserved_allowance(checked_allowance)
        state = _State()
        owner_thread = threading.get_ident()
        target_max = min(
            checked_allowance.event_limit * EVENT_RECORD_BYTES,
            checked_allowance.event_byte_limit,
        )
        _scan_directory(root, name, target_max)
        path = root / name
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY
        self._root = root
        self._name = name
        self._path = path
        self._binding = binding
        self._allowance = checked_allowance
        self._fd: int | None = None
        self._owner_thread = owner_thread
        self._busy = False
        self._poisoned = False
        self._closed = False
        self._count = 0
        self._previous_hash = _ZERO_HASH
        self._state = state
        try:
            fd = os.open(path, flags, 0o600)
        except FileExistsError as exc:
            raise QuotaError("journal_exists") from exc
        try:
            self._fd = fd
        except BaseException:
            try:
                os.close(fd)
            except BaseException:
                pass
            raise

    @property
    def name(self) -> str:
        return self._name

    @property
    def binding(self) -> str:
        return self._binding.hex()

    @property
    def poisoned(self) -> bool:
        return self._poisoned

    @property
    def closed(self) -> bool:
        return self._closed

    def __enter__(self) -> "EventJournalWriter":
        if self._closed or self._poisoned:
            raise QuotaError("journal_closed")
        if threading.get_ident() != self._owner_thread:
            raise QuotaError("journal_wrong_thread")
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        if exc_type is None:
            self.close()
        else:
            try:
                self.close()
            except BaseException as close_exc:
                if isinstance(exc, BaseException):
                    try:
                        exc.add_note(
                            f"journal close failed: {type(close_exc).__name__}"
                        )
                    except BaseException:
                        pass
        return False

    def append(
        self,
        record_type: object,
        time: object,
        *,
        event: object = None,
        channel_sequence: object = None,
        position: object = None,
        sample_sequence: object = None,
        deadline: object = None,
        disposition: object = None,
        fault: object = None,
    ) -> EventRecord:
        """Charge, write exactly, fsync and only then acknowledge one record."""
        if self._poisoned:
            raise QuotaError("journal_poisoned")
        if self._closed:
            raise QuotaError("journal_closed")
        if threading.get_ident() != self._owner_thread:
            raise QuotaError("journal_wrong_thread")
        if self._busy:
            raise QuotaError("journal_reentry")
        self._busy = True
        try:
            fields = _normalize_writer_fields(
                record_type,
                time,
                event,
                channel_sequence,
                position,
                sample_sequence,
                deadline,
                disposition,
                fault,
                self._allowance,
            )
            ordinal = self._count
            next_state = self._state.clone()
            _advance(
                next_state,
                ordinal=ordinal,
                record_type=fields["record_type"],  # type: ignore[arg-type]
                time_value=fields["time"],  # type: ignore[arg-type]
                event=fields["event"],  # type: ignore[arg-type]
                channel_sequence=fields["channel_sequence"],  # type: ignore[arg-type]
                position=fields["position"],  # type: ignore[arg-type]
                sample_sequence=fields["sample_sequence"],  # type: ignore[arg-type]
                deadline=fields["deadline"],  # type: ignore[arg-type]
                code=fields["code"],  # type: ignore[arg-type]
                allowance=self._allowance,
            )
            raw = _encode_raw(
                ordinal=ordinal,
                binding=self._binding,
                previous_hash=self._previous_hash,
                record_type=fields["record_type"],  # type: ignore[arg-type]
                time_value=fields["time"],  # type: ignore[arg-type]
                event=fields["event"],  # type: ignore[arg-type]
                channel_sequence=fields["channel_sequence"],  # type: ignore[arg-type]
                position=fields["position"],  # type: ignore[arg-type]
                sample_sequence=fields["sample_sequence"],  # type: ignore[arg-type]
                deadline=fields["deadline"],  # type: ignore[arg-type]
                code=fields["code"],  # type: ignore[arg-type]
            )
            record = EventRecord(
                ordinal=ordinal,
                binding=self._binding.hex(),
                time=fields["time"],  # type: ignore[arg-type]
                record_type=fields["record_type"],  # type: ignore[arg-type]
                event=fields["event"],  # type: ignore[arg-type]
                channel_sequence=fields["channel_sequence"],  # type: ignore[arg-type]
                position=fields["position"],  # type: ignore[arg-type]
                sample_sequence=fields["sample_sequence"],  # type: ignore[arg-type]
                deadline=fields["deadline"],  # type: ignore[arg-type]
                code=fields["code"],  # type: ignore[arg-type]
                previous_hash=self._previous_hash.hex(),
                current_hash=raw[-32:].hex(),
            )
            try:
                self._allowance.charge_event(EVENT_RECORD_BYTES)
                self._write_all(raw, expected_total=(ordinal + 1) * EVENT_RECORD_BYTES)
            except BaseException:
                self._poisoned = True
                raise
            self._state = next_state
            self._count = ordinal + 1
            self._previous_hash = raw[-32:]
            return record
        finally:
            self._busy = False

    def _write_all(self, raw: bytes, *, expected_total: int) -> None:
        fd = self._fd
        if fd is None:
            raise QuotaError("journal_closed")
        view = memoryview(raw)
        offset = 0
        while offset < len(raw):
            written = os.write(fd, view[offset:])
            if (
                type(written) is not int
                or written <= 0
                or written > len(raw) - offset
            ):
                raise QuotaError("journal_write_incomplete")
            offset += written
        st = os.fstat(fd)
        if type(st.st_size) is not int or st.st_size != expected_total:
            raise QuotaError("journal_write_incomplete")
        os.fsync(fd)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        fd = self._fd
        self._fd = None
        if fd is None:
            return
        try:
            os.close(fd)
        except BaseException:
            self._poisoned = True
            raise


# --------------------------------------------------------------------------- #
# Read-only inspection
# --------------------------------------------------------------------------- #


def _read_journal(path: Path, size: int) -> bytes:
    try:
        fd = os.open(path, os.O_RDONLY | _O_BINARY)
    except FileNotFoundError:
        raise QuotaError("journal_missing") from None
    failure: BaseException | None = None
    try:
        chunks: list[bytes] = []
        remaining = size
        while remaining:
            chunk = os.read(fd, remaining)
            if (
                type(chunk) is not bytes
                or not chunk
                or len(chunk) > remaining
            ):
                raise QuotaError("journal_read_invalid")
            chunks.append(chunk)
            remaining -= len(chunk)
        extra = os.read(fd, 1)
        if type(extra) is not bytes or extra:
            raise QuotaError("journal_oversized")
        return b"".join(chunks)
    except BaseException as exc:
        failure = exc
        raise
    finally:
        try:
            os.close(fd)
        except BaseException:
            if failure is None:
                raise


def inspect_event_journal(
    directory: object,
    reservation: object,
    allowance: object,
) -> EventJournalInventory:
    """Read-only bounded prefix inspection; never creates, repairs or deletes."""
    root, name, binding, checked_allowance = _scope(directory, reservation, allowance)
    kind, ordinal, manifest, record_sha = _validate_reservation(reservation)
    target_max = min(
        checked_allowance.event_limit * EVENT_RECORD_BYTES,
        checked_allowance.event_byte_limit,
    )
    _scan_directory(root, name, target_max)
    path = root / name
    size = _entry_size(path, target_max)
    raw = _read_journal(path, size)

    state = _State()
    records: list[EventRecord] = []
    previous_hash = _ZERO_HASH
    pending_record: EventRecord | None = None
    pending_finish_record: EventRecord | None = None
    count = len(raw) // EVENT_RECORD_BYTES
    tail_bytes = len(raw) % EVENT_RECORD_BYTES
    if count > checked_allowance.event_limit:
        raise QuotaError("journal_oversized")
    for index in range(count):
        raw_record = raw[index * EVENT_RECORD_BYTES : (index + 1) * EVENT_RECORD_BYTES]
        fields, current_hash = _decode_raw(
            raw_record,
            expected_ordinal=index,
            binding=binding,
            previous_hash=previous_hash,
        )
        _advance(
            state,
            ordinal=index,
            record_type=fields["record_type"],  # type: ignore[arg-type]
            time_value=fields["time"],  # type: ignore[arg-type]
            event=fields["event"],  # type: ignore[arg-type]
            channel_sequence=fields["channel_sequence"],  # type: ignore[arg-type]
            position=fields["position"],  # type: ignore[arg-type]
            sample_sequence=fields["sample_sequence"],  # type: ignore[arg-type]
            deadline=fields["deadline"],  # type: ignore[arg-type]
            code=fields["code"],  # type: ignore[arg-type]
            allowance=checked_allowance,
        )
        record = EventRecord(
            ordinal=index,
            binding=binding.hex(),
            time=fields["time"],  # type: ignore[arg-type]
            record_type=fields["record_type"],  # type: ignore[arg-type]
            event=fields["event"],  # type: ignore[arg-type]
            channel_sequence=fields["channel_sequence"],  # type: ignore[arg-type]
            position=fields["position"],  # type: ignore[arg-type]
            sample_sequence=fields["sample_sequence"],  # type: ignore[arg-type]
            deadline=fields["deadline"],  # type: ignore[arg-type]
            code=fields["code"],  # type: ignore[arg-type]
            previous_hash=previous_hash.hex(),
            current_hash=current_hash.hex(),
        )
        records.append(record)
        if record.record_type == "gate_request":
            pending_record = record
        elif record.record_type == "gate_disposition":
            pending_record = None
        elif record.record_type == "finish_request":
            pending_finish_record = record
        elif record.record_type == "finish_response":
            pending_finish_record = None
        previous_hash = current_hash

    torn = tail_bytes > 0
    if torn:
        if state.closed:
            raise QuotaError("trailing_after_closure")
        tail = raw[count * EVENT_RECORD_BYTES :]
        _validate_partial_prefix(
            tail,
            next_ordinal=count,
            binding=binding,
            previous_hash=previous_hash,
        )
    charged_slots = count + (1 if torn else 0)
    if charged_slots > checked_allowance.event_limit:
        raise QuotaError("journal_oversized")
    usage = checked_allowance.usage()
    if (
        usage.events_used < charged_slots
        or usage.event_bytes_used < charged_slots * EVENT_RECORD_BYTES
    ):
        raise QuotaError("allowance_mismatch")

    if size == 0:
        state_name = "empty"
    elif torn:
        state_name = "torn"
    else:
        state_name = "intact"
    closed = state.closed
    markers = tuple(marker for marker in ATTEMPT_MARKERS if marker in state.markers)
    structurally_complete = bool(
        state_name == "intact"
        and closed
        and state.pending_gate is None
        and not state.pending_finish
    )
    return EventJournalInventory(
        kind=kind,
        ordinal=ordinal,
        name=name,
        manifest_sha256=manifest,
        record_sha256=record_sha,
        binding=binding.hex(),
        positions=checked_allowance.positions,
        size=size,
        state=state_name,
        records=tuple(records),
        complete_records=count,
        torn=torn,
        partial_bytes=tail_bytes if torn else 0,
        charged_event_slots=charged_slots,
        charged_event_bytes=charged_slots * EVENT_RECORD_BYTES,
        allowance_events_used=usage.events_used,
        allowance_event_bytes_used=usage.event_bytes_used,
        chain_head=previous_hash.hex() if count else None,
        closed=closed,
        markers=markers,
        pending_gate=pending_record if state.pending_gate is not None else None,
        pending_finish=(
            pending_finish_record if state.pending_finish else None
        ),
        structurally_complete=structurally_complete,
    )
