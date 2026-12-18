"""PRISM-TASK-0040 Part D: supervision storage accounting and attempt slots.

Standard-library-only storage accountant for D104/D108 and an exclusive local
attempt-slot reservation. The module has no telemetry content or writer, no
process/observer/ledger access and no CLI.

Trust boundary and limitations: callers supply an existing trusted local real
directory dedicated to attempt slots on a local NTFS filesystem, and a single
serialized owner invokes reservations. Validation rejects path links/reparse
points, entry links, aliases, extras, gaps, sparse flags and malformed records,
but there is no cross-host locking, directory lock, recovery, release or
rotation. Exclusive create (O_CREAT|O_EXCL) bounds same-slot contenders to one
success; callers must not run concurrent different-slot reservations from a
stale inventory. A crash leaves the created file, including a zero-length or
torn final record; inventory reports it consumed and refuses further
reservation until independent disposition. Bytes that look complete after a
write/flush/close fault are not authorization: only a returned, verified
AttemptReservation is success, and external recovery/release is separate.

The per-attempt allowance is a frozen scope with monotonic consumption. Callers
must charge an exact encoded length (including all framing) before writing and
never receive a refund; a partial or failed write keeps its full charge.
Reservation record bytes are charged to the attempt's supervisor framing
allowance before the record is written. No API retries, resets, releases or
re-enters an attempt.

The low-level ``reserve_attempt`` primitive checks only one slot and one
allowance. Integrating callers must first pass the explicit frozen prior
charges, the authenticated remaining suffix (including the upcoming attempt),
and the caller's required future common report bytes via the keyword-only
``remaining_common_report_bytes`` argument through
``check_pre_reservation_capacity``; it is the mandatory combined capacity guard
before using the reservation primitive. The two-argument call preserves earlier
calculations as estimates only and is not an admission check for integration.
The check is pure arithmetic over explicit categories; it does not parse files
or reconcile history. Failed/torn append charges and orphan reservation bytes
have their own fields and count in their corresponding
sample/event/supervisor-framing categories; unknown bytes are not accepted.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import threading
from dataclasses import dataclass, field
from pathlib import Path

__all__ = (
    "ACTION_POSITION_EVENT_SLOTS",
    "ACTION_POSITION_SAMPLE_SLOTS",
    "ATTEMPT_EVENT_SLOTS",
    "ATTEMPT_SAMPLE_SLOTS",
    "AttemptAllowance",
    "AttemptReservation",
    "AttemptUsage",
    "BINDING_BYTES",
    "COMMON_REPORT_BYTES",
    "D104_EVENT_CAP",
    "D104_EVENT_BYTES",
    "D55_CAPACITY_BYTES",
    "D55_UNASSIGNED_BYTES",
    "INVOCATION_LOG_BYTES",
    "MAX_ACTION_ATTEMPTS",
    "MAX_ALLOCATED_EVENTS",
    "MAX_ATTEMPTS",
    "MAX_POSITIONS",
    "MAX_REFERENCE_ATTEMPTS",
    "MAX_SAMPLE_BYTES",
    "MAX_SAMPLES",
    "MAX_EVENT_BYTES",
    "MAX_SUPERVISION_BYTES",
    "PreReservationCheck",
    "PriorCharges",
    "RECORD_BYTES",
    "REFERENCE_POSITION_EVENT_SLOTS",
    "REFERENCE_POSITION_SAMPLE_SLOTS",
    "RemainingSuffix",
    "SUPERVISOR_FRAMING_BYTES",
    "SlotEntry",
    "SlotInventory",
    "SuffixAccounting",
    "UNASSIGNED_D108_EVENTS",
    "QuotaError",
    "check_pre_reservation_capacity",
    "inventory_slots",
    "reserve_attempt",
)

# D106 durations in seconds. Samples may arrive at most twice per second.
_STARTUP_AND_EXIT_S = 20 + 20
_REFERENCE_POSITION_AND_TRANSITION_S = 70 + 10
_ACTION_POSITION_AND_TRANSITION_S = 300 + 20
_SAMPLES_PER_SECOND = 2

MAX_REFERENCE_ATTEMPTS = 64
MAX_ACTION_ATTEMPTS = 128
MAX_POSITIONS = 39
MAX_ATTEMPTS = MAX_REFERENCE_ATTEMPTS + MAX_ACTION_ATTEMPTS

ATTEMPT_SAMPLE_SLOTS = _SAMPLES_PER_SECOND * _STARTUP_AND_EXIT_S + 1 + 6
REFERENCE_POSITION_SAMPLE_SLOTS = (
    _SAMPLES_PER_SECOND * _REFERENCE_POSITION_AND_TRANSITION_S + 5
)
ACTION_POSITION_SAMPLE_SLOTS = (
    _SAMPLES_PER_SECOND * _ACTION_POSITION_AND_TRANSITION_S + 27
)
ATTEMPT_EVENT_SLOTS = 8
REFERENCE_POSITION_EVENT_SLOTS = 10
ACTION_POSITION_EVENT_SLOTS = 54

MAX_SAMPLES = 49_152
MAX_ALLOCATED_EVENTS = 4_032
D104_EVENT_CAP = 4_096
UNASSIGNED_D108_EVENTS = D104_EVENT_CAP - MAX_ALLOCATED_EVENTS

MAX_SAMPLE_BYTES = 4_096
MAX_EVENT_BYTES = 1_024
SUPERVISOR_FRAMING_BYTES = 65_536
INVOCATION_LOG_BYTES = 65_536
BINDING_BYTES = 262_144
COMMON_REPORT_BYTES = 16_777_216
D55_UNASSIGNED_BYTES = 2_204_416

D104_EVENT_BYTES = D104_EVENT_CAP * MAX_EVENT_BYTES
MAX_SUPERVISION_BYTES = 230_686_720
D55_CAPACITY_BYTES = 69_313_280

_KINDS = ("reference", "action")
_KIND_LIMITS = {"reference": MAX_REFERENCE_ATTEMPTS, "action": MAX_ACTION_ATTEMPTS}
_KIND_CODE = {"reference": 1, "action": 2}
_RECORD_MAGIC = b"PRISMQ01"
_RECORD_BODY_BYTES = len(_RECORD_MAGIC) + 1 + 2 + 32
RECORD_BYTES = _RECORD_BODY_BYTES + 32
_SLOT_NAME = re.compile(r"^(reference|action)-([0-9]{3})\.slot$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_PATH_TYPE = type(Path("."))
_O_BINARY = getattr(os, "O_BINARY", 0)
_REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_SPARSE = getattr(stat, "FILE_ATTRIBUTE_SPARSE_FILE", 0x200)
_UNSET = object()


class QuotaError(OSError):
    """Bounded quota or reservation fault with a fixed classification."""

    def __init__(self, classification: str) -> None:
        super().__init__(f"attribution quota: {classification}")
        self.classification = classification


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _builtin_int(value: object, what: str, minimum: int, maximum: int | None) -> int:
    if type(value) is not int:
        raise TypeError(f"{what} must be a built-in int")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{what} is out of range")
    return value


def _kind(value: object) -> str:
    if type(value) is not str:
        raise TypeError("kind must be a built-in str")
    if value not in _KINDS:
        raise ValueError("kind must be reference or action")
    return value


def _hex64(value: object, what: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{what} must be a built-in str")
    if not _HEX64.fullmatch(value):
        raise ValueError(f"{what} must be lowercase 64-hex")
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


def _slot_name(kind: str, ordinal: int) -> str:
    return f"{kind}-{ordinal:03d}.slot"


def _encode_record(kind: str, ordinal: int, manifest_sha256: str) -> bytes:
    body = (
        _RECORD_MAGIC
        + bytes((_KIND_CODE[kind],))
        + ordinal.to_bytes(2, "big")
        + bytes.fromhex(manifest_sha256)
    )
    return body + hashlib.sha256(body).digest()


def _decode_record(raw: bytes, kind: str, ordinal: int) -> str:
    if len(raw) != RECORD_BYTES:
        raise QuotaError("record_size")
    body = raw[:-32]
    if hashlib.sha256(body).digest() != raw[-32:]:
        raise QuotaError("ambiguous_record")
    if body[: len(_RECORD_MAGIC)] != _RECORD_MAGIC:
        raise QuotaError("ambiguous_record")
    offset = len(_RECORD_MAGIC)
    if body[offset] != _KIND_CODE[kind]:
        raise QuotaError("ambiguous_record")
    if int.from_bytes(body[offset + 1 : offset + 3], "big") != ordinal:
        raise QuotaError("ambiguous_record")
    return body[offset + 3 :].hex()


@dataclass(frozen=True, slots=True)
class RemainingSuffix:
    """Frozen remaining attempt/position counts; validates itself strictly."""

    reference_attempts: int
    action_attempts: int
    reference_positions: int
    action_positions: int

    def __post_init__(self) -> None:
        _builtin_int(
            self.reference_attempts, "reference_attempts", 0, MAX_REFERENCE_ATTEMPTS
        )
        _builtin_int(self.action_attempts, "action_attempts", 0, MAX_ACTION_ATTEMPTS)
        _builtin_int(self.reference_positions, "reference_positions", 0, MAX_POSITIONS)
        _builtin_int(self.action_positions, "action_positions", 0, MAX_POSITIONS)
        if self.reference_positions and not self.reference_attempts:
            raise ValueError("reference positions require reference attempt capacity")
        if self.action_positions and not self.action_attempts:
            raise ValueError("action positions require action attempt capacity")

    def accounting(self) -> "SuffixAccounting":
        """Return and independently verify the full remaining suffix envelope."""
        return _account_suffix(self)


@dataclass(frozen=True, slots=True)
class SuffixAccounting:
    """Category counts and encoded bytes for one remaining suffix."""

    reference_attempts: int
    action_attempts: int
    reference_positions: int
    action_positions: int
    attempts: int
    attempt_samples: int
    reference_position_samples: int
    action_position_samples: int
    samples: int
    sample_bytes: int
    attempt_events: int
    reference_position_events: int
    action_position_events: int
    events: int
    event_bytes: int
    unassigned_event_slots: int
    unassigned_event_bytes: int
    supervisor_framing_bytes: int
    invocation_log_bytes: int
    binding_bytes: int
    supervision_allocated_bytes: int

    def verify(self) -> None:
        """Independently recheck categories, bytes and immutable ceilings."""
        for field_name in self.__dataclass_fields__:
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise QuotaError("accounting_invalid")
        if not (0 <= self.reference_attempts <= MAX_REFERENCE_ATTEMPTS):
            raise QuotaError("accounting_invalid")
        if not (0 <= self.action_attempts <= MAX_ACTION_ATTEMPTS):
            raise QuotaError("accounting_invalid")
        if not (0 <= self.reference_positions <= MAX_POSITIONS):
            raise QuotaError("accounting_invalid")
        if not (0 <= self.action_positions <= MAX_POSITIONS):
            raise QuotaError("accounting_invalid")
        if self.reference_positions and not self.reference_attempts:
            raise QuotaError("accounting_invalid")
        if self.action_positions and not self.action_attempts:
            raise QuotaError("accounting_invalid")
        if self.attempts != self.reference_attempts + self.action_attempts:
            raise QuotaError("accounting_invalid")
        if self.attempt_samples != self.attempts * ATTEMPT_SAMPLE_SLOTS:
            raise QuotaError("accounting_invalid")
        if self.reference_position_samples != (
            self.reference_positions * REFERENCE_POSITION_SAMPLE_SLOTS
        ):
            raise QuotaError("accounting_invalid")
        if self.action_position_samples != (
            self.action_positions * ACTION_POSITION_SAMPLE_SLOTS
        ):
            raise QuotaError("accounting_invalid")
        if self.samples != (
            self.attempt_samples
            + self.reference_position_samples
            + self.action_position_samples
        ):
            raise QuotaError("accounting_invalid")
        if self.sample_bytes != self.samples * MAX_SAMPLE_BYTES:
            raise QuotaError("accounting_invalid")
        if self.attempt_events != self.attempts * ATTEMPT_EVENT_SLOTS:
            raise QuotaError("accounting_invalid")
        if self.reference_position_events != (
            self.reference_positions * REFERENCE_POSITION_EVENT_SLOTS
        ):
            raise QuotaError("accounting_invalid")
        if self.action_position_events != (
            self.action_positions * ACTION_POSITION_EVENT_SLOTS
        ):
            raise QuotaError("accounting_invalid")
        if self.events != (
            self.attempt_events
            + self.reference_position_events
            + self.action_position_events
        ):
            raise QuotaError("accounting_invalid")
        if self.event_bytes != self.events * MAX_EVENT_BYTES:
            raise QuotaError("accounting_invalid")
        if self.unassigned_event_slots != D104_EVENT_CAP - self.events:
            raise QuotaError("accounting_invalid")
        if self.unassigned_event_bytes != self.unassigned_event_slots * MAX_EVENT_BYTES:
            raise QuotaError("accounting_invalid")
        if self.supervisor_framing_bytes != self.attempts * SUPERVISOR_FRAMING_BYTES:
            raise QuotaError("accounting_invalid")
        if self.invocation_log_bytes != self.attempts * INVOCATION_LOG_BYTES:
            raise QuotaError("accounting_invalid")
        if self.binding_bytes != self.attempts * BINDING_BYTES:
            raise QuotaError("accounting_invalid")
        if self.supervision_allocated_bytes != (
            self.sample_bytes
            + self.event_bytes
            + self.supervisor_framing_bytes
            + self.invocation_log_bytes
        ):
            raise QuotaError("accounting_invalid")
        if self.samples > MAX_SAMPLES:
            raise QuotaError("sample_cap")
        if self.events > MAX_ALLOCATED_EVENTS:
            raise QuotaError("event_cap")
        if self.unassigned_event_slots < UNASSIGNED_D108_EVENTS:
            raise QuotaError("event_cap")
        if self.supervision_allocated_bytes > MAX_SUPERVISION_BYTES:
            raise QuotaError("supervision_cap")
        if self.binding_bytes > MAX_ATTEMPTS * BINDING_BYTES:
            raise QuotaError("binding_cap")
        if MAX_ALLOCATED_EVENTS + UNASSIGNED_D108_EVENTS != D104_EVENT_CAP:
            raise QuotaError("event_cap")
        if MAX_SUPERVISION_BYTES != (
            MAX_SAMPLES * MAX_SAMPLE_BYTES
            + D104_EVENT_BYTES
            + MAX_ATTEMPTS * SUPERVISOR_FRAMING_BYTES
            + MAX_ATTEMPTS * INVOCATION_LOG_BYTES
        ):
            raise QuotaError("supervision_cap")
        if (
            MAX_ATTEMPTS * BINDING_BYTES
            + COMMON_REPORT_BYTES
            + D55_UNASSIGNED_BYTES
            != D55_CAPACITY_BYTES
        ):
            raise QuotaError("d55_cap")


def _account_suffix(suffix: RemainingSuffix) -> SuffixAccounting:
    attempts = suffix.reference_attempts + suffix.action_attempts
    attempt_samples = attempts * ATTEMPT_SAMPLE_SLOTS
    reference_position_samples = (
        suffix.reference_positions * REFERENCE_POSITION_SAMPLE_SLOTS
    )
    action_position_samples = suffix.action_positions * ACTION_POSITION_SAMPLE_SLOTS
    samples = attempt_samples + reference_position_samples + action_position_samples
    sample_bytes = samples * MAX_SAMPLE_BYTES
    attempt_events = attempts * ATTEMPT_EVENT_SLOTS
    reference_position_events = suffix.reference_positions * REFERENCE_POSITION_EVENT_SLOTS
    action_position_events = suffix.action_positions * ACTION_POSITION_EVENT_SLOTS
    events = attempt_events + reference_position_events + action_position_events
    event_bytes = events * MAX_EVENT_BYTES
    unassigned_event_slots = D104_EVENT_CAP - events
    unassigned_event_bytes = unassigned_event_slots * MAX_EVENT_BYTES
    framing = attempts * SUPERVISOR_FRAMING_BYTES
    invocation = attempts * INVOCATION_LOG_BYTES
    binding = attempts * BINDING_BYTES
    allocated = sample_bytes + event_bytes + framing + invocation
    result = SuffixAccounting(
        reference_attempts=suffix.reference_attempts,
        action_attempts=suffix.action_attempts,
        reference_positions=suffix.reference_positions,
        action_positions=suffix.action_positions,
        attempts=attempts,
        attempt_samples=attempt_samples,
        reference_position_samples=reference_position_samples,
        action_position_samples=action_position_samples,
        samples=samples,
        sample_bytes=sample_bytes,
        attempt_events=attempt_events,
        reference_position_events=reference_position_events,
        action_position_events=action_position_events,
        events=events,
        event_bytes=event_bytes,
        unassigned_event_slots=unassigned_event_slots,
        unassigned_event_bytes=unassigned_event_bytes,
        supervisor_framing_bytes=framing,
        invocation_log_bytes=invocation,
        binding_bytes=binding,
        supervision_allocated_bytes=allocated,
    )
    result.verify()
    if samples > MAX_SAMPLES or events > MAX_ALLOCATED_EVENTS:
        raise QuotaError("suffix_cap")
    if allocated > MAX_SUPERVISION_BYTES:
        raise QuotaError("suffix_cap")
    if (
        framing > MAX_ATTEMPTS * SUPERVISOR_FRAMING_BYTES
        or invocation > MAX_ATTEMPTS * INVOCATION_LOG_BYTES
        or binding > MAX_ATTEMPTS * BINDING_BYTES
    ):
        raise QuotaError("suffix_cap")
    if event_bytes + unassigned_event_bytes != D104_EVENT_BYTES:
        raise QuotaError("accounting_invalid")
    return result


class _AllowanceState:
    __slots__ = (
        "lock",
        "samples_used",
        "sample_bytes_used",
        "events_used",
        "event_bytes_used",
        "supervisor_framing_used",
        "invocation_log_used",
        "binding_used",
        "reservation_attempted",
    )

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.samples_used = 0
        self.sample_bytes_used = 0
        self.events_used = 0
        self.event_bytes_used = 0
        self.supervisor_framing_used = 0
        self.invocation_log_used = 0
        self.binding_used = 0
        self.reservation_attempted = False


@dataclass(frozen=True, slots=True)
class AttemptUsage:
    """Immutable snapshot of monotonic consumption and fixed ceilings."""

    kind: str
    positions: int
    samples_used: int
    sample_limit: int
    sample_bytes_used: int
    sample_byte_limit: int
    events_used: int
    event_limit: int
    event_bytes_used: int
    event_byte_limit: int
    supervisor_framing_used: int
    supervisor_framing_limit: int
    invocation_log_used: int
    invocation_log_limit: int
    binding_used: int
    binding_limit: int
    reservation_attempted: bool


@dataclass(frozen=True, slots=True)
class AttemptAllowance:
    """Frozen per-attempt envelope; consumption is monotonic and never refunded."""

    kind: str
    positions: int
    sample_limit: int = field(init=False)
    sample_byte_limit: int = field(init=False)
    event_limit: int = field(init=False)
    event_byte_limit: int = field(init=False)
    supervisor_framing_limit: int = field(init=False)
    invocation_log_limit: int = field(init=False)
    binding_limit: int = field(init=False)
    _state: _AllowanceState = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        kind = _kind(self.kind)
        positions = _builtin_int(self.positions, "positions", 0, MAX_POSITIONS)
        per_position_samples = (
            REFERENCE_POSITION_SAMPLE_SLOTS
            if kind == "reference"
            else ACTION_POSITION_SAMPLE_SLOTS
        )
        per_position_events = (
            REFERENCE_POSITION_EVENT_SLOTS
            if kind == "reference"
            else ACTION_POSITION_EVENT_SLOTS
        )
        samples = ATTEMPT_SAMPLE_SLOTS + positions * per_position_samples
        events = ATTEMPT_EVENT_SLOTS + positions * per_position_events
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "sample_limit", samples)
        object.__setattr__(self, "sample_byte_limit", samples * MAX_SAMPLE_BYTES)
        object.__setattr__(self, "event_limit", events)
        object.__setattr__(self, "event_byte_limit", events * MAX_EVENT_BYTES)
        object.__setattr__(
            self, "supervisor_framing_limit", SUPERVISOR_FRAMING_BYTES
        )
        object.__setattr__(self, "invocation_log_limit", INVOCATION_LOG_BYTES)
        object.__setattr__(self, "binding_limit", BINDING_BYTES)
        object.__setattr__(self, "_state", _AllowanceState())

    def usage(self) -> AttemptUsage:
        state = self._state
        with state.lock:
            return AttemptUsage(
                kind=self.kind,
                positions=self.positions,
                samples_used=state.samples_used,
                sample_limit=self.sample_limit,
                sample_bytes_used=state.sample_bytes_used,
                sample_byte_limit=self.sample_byte_limit,
                events_used=state.events_used,
                event_limit=self.event_limit,
                event_bytes_used=state.event_bytes_used,
                event_byte_limit=self.event_byte_limit,
                supervisor_framing_used=state.supervisor_framing_used,
                supervisor_framing_limit=self.supervisor_framing_limit,
                invocation_log_used=state.invocation_log_used,
                invocation_log_limit=self.invocation_log_limit,
                binding_used=state.binding_used,
                binding_limit=self.binding_limit,
                reservation_attempted=state.reservation_attempted,
            )

    def charge_sample(self, encoded_bytes: object) -> None:
        """Charge one sample slot and its exact encoded bytes before writing."""
        length = _builtin_int(encoded_bytes, "encoded_bytes", 1, MAX_SAMPLE_BYTES)
        state = self._state
        with state.lock:
            if state.samples_used >= self.sample_limit:
                raise QuotaError("sample_slots_exhausted")
            if state.sample_bytes_used + length > self.sample_byte_limit:
                raise QuotaError("sample_bytes_exceeded")
            state.samples_used += 1
            state.sample_bytes_used += length

    def charge_event(self, encoded_bytes: object) -> None:
        """Charge one event slot and its exact encoded bytes before writing."""
        length = _builtin_int(encoded_bytes, "encoded_bytes", 1, MAX_EVENT_BYTES)
        state = self._state
        with state.lock:
            if state.events_used >= self.event_limit:
                raise QuotaError("event_slots_exhausted")
            if state.event_bytes_used + length > self.event_byte_limit:
                raise QuotaError("event_bytes_exceeded")
            state.events_used += 1
            state.event_bytes_used += length

    def _charge_stream(
        self, attr: str, limit: int, encoded_bytes: object, classification: str
    ) -> None:
        length = _builtin_int(encoded_bytes, "encoded_bytes", 1, None)
        state = self._state
        with state.lock:
            used = getattr(state, attr)
            if used + length > limit:
                raise QuotaError(classification)
            setattr(state, attr, used + length)

    def charge_supervisor_framing(self, encoded_bytes: object) -> None:
        """Charge exact framing bytes before writing; no refund on failure."""
        self._charge_stream(
            "supervisor_framing_used",
            self.supervisor_framing_limit,
            encoded_bytes,
            "supervisor_framing_exceeded",
        )

    def charge_invocation_log(self, encoded_bytes: object) -> None:
        """Charge exact invocation-log bytes before writing; no refund."""
        self._charge_stream(
            "invocation_log_used",
            self.invocation_log_limit,
            encoded_bytes,
            "invocation_log_exceeded",
        )

    def charge_binding(self, encoded_bytes: object) -> None:
        """Charge exact binding/check bytes before writing; no refund."""
        self._charge_stream(
            "binding_used",
            self.binding_limit,
            encoded_bytes,
            "binding_exceeded",
        )

    def _begin_reservation(self) -> None:
        state = self._state
        with state.lock:
            if state.reservation_attempted:
                raise QuotaError("reservation_reentry")
            if (
                self.supervisor_framing_limit - state.supervisor_framing_used
                < RECORD_BYTES
            ):
                raise QuotaError("supervisor_framing_exceeded")
            state.reservation_attempted = True
            state.supervisor_framing_used += RECORD_BYTES


@dataclass(frozen=True, slots=True)
class SlotEntry:
    """One read-only inventory entry; zero/torn entries are consumed but incomplete."""

    kind: str
    ordinal: int
    name: str
    size: int
    state: str
    manifest_sha256: str | None
    file_sha256: str
    consumed: bool = True


@dataclass(frozen=True, slots=True)
class SlotInventory:
    """Immutable read-only snapshot of a dedicated attempt-slot directory."""

    entries: tuple[SlotEntry, ...]
    reference_count: int
    action_count: int
    total_count: int
    next_reference_ordinal: int
    next_action_ordinal: int
    incomplete: tuple[SlotEntry, ...]
    requires_disposition: bool
    actual_bytes: int
    reserved_bytes: int
    digest: str

    def next_ordinal(self, kind: object) -> int:
        checked = _kind(kind)
        if checked == "reference":
            return self.next_reference_ordinal
        return self.next_action_ordinal


@dataclass(frozen=True, slots=True)
class AttemptReservation:
    """Verified completed reservation returned only after exact write and close."""

    kind: str
    ordinal: int
    name: str
    manifest_sha256: str
    prior_inventory_digest: str
    record_sha256: str
    record_bytes: int


def _read_bounded(path: Path, size: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | _O_BINARY)
    failure: BaseException | None = None
    try:
        chunks: list[bytes] = []
        remaining = size
        while remaining:
            chunk = os.read(fd, remaining)
            if type(chunk) is not bytes or not chunk or len(chunk) > remaining:
                raise QuotaError("read_invalid")
            chunks.append(chunk)
            remaining -= len(chunk)
        extra = os.read(fd, 1)
        if type(extra) is not bytes or extra:
            raise QuotaError("record_size")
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


def _entry_metadata(path: Path) -> int:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise QuotaError("entry_vanished") from None
    if _is_linklike(st):
        raise QuotaError("link_or_reparse")
    if not stat.S_ISREG(st.st_mode):
        raise QuotaError("non_regular_entry")
    if st.st_nlink != 1:
        raise QuotaError("multiply_linked_entry")
    if getattr(st, "st_file_attributes", 0) & _SPARSE:
        raise QuotaError("sparse_entry")
    if type(st.st_size) is not int or st.st_size < 0 or st.st_size > RECORD_BYTES:
        raise QuotaError("oversized_or_invalid_record")
    return st.st_size


def _parse_slot_name(name: object) -> tuple[str, int]:
    if type(name) is not str:
        raise QuotaError("unexpected_entry")
    match = _SLOT_NAME.fullmatch(name)
    if match is None:
        raise QuotaError("unexpected_entry")
    kind = match.group(1)
    ordinal = int(match.group(2))
    if ordinal >= _KIND_LIMITS[kind]:
        raise QuotaError("unexpected_entry")
    if name != _slot_name(kind, ordinal):
        raise QuotaError("unexpected_entry")
    return kind, ordinal


def inventory_slots(directory: object) -> SlotInventory:
    """Read-only validation and inventory; never creates, repairs or deletes."""
    root = _validate_directory(directory)
    names: list[str] = []
    with os.scandir(root) as entries:
        for entry in entries:
            names.append(entry.name)
            if len(names) > MAX_ATTEMPTS:
                raise QuotaError("directory_file_bound")
    names.sort()
    parsed: dict[tuple[str, int], tuple[str, int]] = {}
    for name in names:
        kind, ordinal = _parse_slot_name(name)
        key = (kind, ordinal)
        if key in parsed:
            raise QuotaError("duplicate_slot")
        size = _entry_metadata(root / name)
        parsed[key] = (name, size)

    entries_out: list[SlotEntry] = []
    incomplete: list[SlotEntry] = []
    for kind in _KINDS:
        ordinals = sorted(ordinal for k, ordinal in parsed if k == kind)
        expected = 0
        for ordinal in ordinals:
            if ordinal != expected:
                raise QuotaError("slot_hole")
            expected += 1
        last = ordinals[-1] if ordinals else -1
        for ordinal in ordinals:
            name, size = parsed[(kind, ordinal)]
            raw = _read_bounded(root / name, size)
            if size < RECORD_BYTES:
                if ordinal != last:
                    raise QuotaError("torn_non_final")
                state = "zero" if size == 0 else "torn"
                entry = SlotEntry(
                    kind=kind,
                    ordinal=ordinal,
                    name=name,
                    size=size,
                    state=state,
                    manifest_sha256=None,
                    file_sha256=_sha256(raw),
                    consumed=True,
                )
                incomplete.append(entry)
            else:
                manifest = _decode_record(raw, kind, ordinal)
                entry = SlotEntry(
                    kind=kind,
                    ordinal=ordinal,
                    name=name,
                    size=RECORD_BYTES,
                    state="complete",
                    manifest_sha256=manifest,
                    file_sha256=_sha256(raw),
                    consumed=True,
                )
            entries_out.append(entry)

    digest = hashlib.sha256()
    digest.update(b"prism-attribution-quota-inventory-v1\n")
    for entry in entries_out:
        line = (
            f"{entry.name}|{entry.kind}|{entry.ordinal}|{entry.size}|"
            f"{entry.state}|{entry.manifest_sha256 or '-'}|{entry.file_sha256}\n"
        )
        digest.update(line.encode("ascii"))
    reference_count = sum(1 for entry in entries_out if entry.kind == "reference")
    action_count = sum(1 for entry in entries_out if entry.kind == "action")
    return SlotInventory(
        entries=tuple(entries_out),
        reference_count=reference_count,
        action_count=action_count,
        total_count=len(entries_out),
        next_reference_ordinal=reference_count,
        next_action_ordinal=action_count,
        incomplete=tuple(incomplete),
        requires_disposition=bool(incomplete),
        actual_bytes=sum(entry.size for entry in entries_out),
        reserved_bytes=len(entries_out) * RECORD_BYTES,
        digest=digest.hexdigest(),
    )


def _write_new_slot(path: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError as exc:
        raise QuotaError("slot_exists") from exc
    failure: BaseException | None = None
    try:
        view = memoryview(data)
        offset = 0
        while offset < len(data):
            written = os.write(fd, view[offset:])
            if type(written) is not int or written <= 0 or written > len(data) - offset:
                raise QuotaError("write_incomplete")
            offset += written
        st = os.fstat(fd)
        if type(st.st_size) is not int or st.st_size != len(data):
            raise QuotaError("write_incomplete")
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


def reserve_attempt(
    directory: object,
    *,
    kind: object,
    ordinal: object,
    manifest_sha256: object,
    expected_inventory_digest: object,
    allowance: object,
) -> AttemptReservation:
    """Reserve one caller-pinned next slot exclusively; fail closed, no retry.

    Low-level primitive: integration must call check_pre_reservation_capacity
    with explicit prior charges, the authenticated remaining suffix and the
    keyword-only required future common report bytes first.
    """
    checked_kind = _kind(kind)
    checked_ordinal = _builtin_int(
        ordinal, "ordinal", 0, _KIND_LIMITS[checked_kind] - 1
    )
    checked_manifest = _hex64(manifest_sha256, "manifest_sha256")
    checked_expected = _hex64(expected_inventory_digest, "expected_inventory_digest")
    if type(allowance) is not AttemptAllowance:
        raise TypeError("allowance must be an exact AttemptAllowance")
    if allowance.kind != checked_kind:
        raise QuotaError("allowance_kind_mismatch")
    root = _validate_directory(directory)
    inventory = inventory_slots(root)
    if inventory.requires_disposition:
        raise QuotaError("pending_disposition")
    if inventory.digest != checked_expected:
        raise QuotaError("stale_inventory")
    if inventory.next_ordinal(checked_kind) != checked_ordinal:
        raise QuotaError("ordinal_conflict")
    data = _encode_record(checked_kind, checked_ordinal, checked_manifest)
    name = _slot_name(checked_kind, checked_ordinal)
    allowance._begin_reservation()
    path = root / name
    _write_new_slot(path, data)
    size = _entry_metadata(path)
    if size != RECORD_BYTES:
        raise QuotaError("reservation_unverified")
    raw = _read_bounded(path, RECORD_BYTES)
    if raw != data or _decode_record(raw, checked_kind, checked_ordinal) != checked_manifest:
        raise QuotaError("reservation_unverified")
    return AttemptReservation(
        kind=checked_kind,
        ordinal=checked_ordinal,
        name=name,
        manifest_sha256=checked_manifest,
        prior_inventory_digest=checked_expected,
        record_sha256=_sha256(data),
        record_bytes=RECORD_BYTES,
    )



# --------------------------------------------------------------------------- #
# Revision 1: combined prior charges + remaining suffix capacity guard
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class PriorCharges:
    """Explicit frozen historical charges and consumed entitlements.

    Counting rules (each charge appears in exactly one field; unknown bytes are
    not accepted):
    - consumed_*_attempts counts every consumed attempt slot, including torn
      reservations, pre-ledger failures and zero-work closure invocations.
      consumed_*_positions counts every consumed/started position index. The
      upcoming attempt belongs in RemainingSuffix, not here.
    - sample_slots/sample_bytes and event_slots/event_bytes are successful
      append charges. failed_torn_sample_slots/failed_torn_sample_bytes and
      failed_torn_event_slots/failed_torn_event_bytes hold failed, partial or
      torn attempted appends in their own fields; each attempted append costs
      one slot and its full proposed encoded byte length including framing.
    - supervisor_framing_bytes is acknowledged framing/start/closeout and
      completed reservation-record bytes. orphan_bytes is orphan, partial or
      temporary supervisor framing/reservation bytes in its own field. Both
      consume the supervisor framing category.
    - invocation_log_bytes, binding_bytes and common_report_bytes are their
      separate D104/D108 categories.
    """

    consumed_reference_attempts: int
    consumed_action_attempts: int
    consumed_reference_positions: int
    consumed_action_positions: int
    sample_slots: int
    sample_bytes: int
    event_slots: int
    event_bytes: int
    failed_torn_sample_slots: int
    failed_torn_sample_bytes: int
    failed_torn_event_slots: int
    failed_torn_event_bytes: int
    supervisor_framing_bytes: int
    invocation_log_bytes: int
    binding_bytes: int
    common_report_bytes: int
    orphan_bytes: int


@dataclass(frozen=True, slots=True)
class PreReservationCheck:
    """Immutable result of a successful combined capacity check."""

    prior: PriorCharges
    suffix: RemainingSuffix
    combined_reference_attempts: int
    combined_action_attempts: int
    combined_reference_positions: int
    combined_action_positions: int
    prior_sample_slots: int
    prior_sample_bytes: int
    prior_event_slots: int
    prior_event_bytes: int
    prior_supervisor_framing_bytes: int
    combined_sample_slots: int
    combined_sample_bytes: int
    combined_event_slots: int
    combined_event_bytes: int
    combined_supervisor_framing_bytes: int
    combined_invocation_log_bytes: int
    combined_binding_bytes: int
    remaining_common_report_bytes: int


def _check_prior_pair(
    slots: int, charged_bytes: int, max_item_bytes: int, classification: str
) -> None:
    if slots == 0:
        if charged_bytes != 0:
            raise QuotaError(classification)
        return
    if charged_bytes < slots or charged_bytes > slots * max_item_bytes:
        raise QuotaError(classification)


def check_pre_reservation_capacity(
    prior: object,
    suffix: object,
    *,
    remaining_common_report_bytes: object = _UNSET,
) -> PreReservationCheck:
    """Pure mandatory guard combining prior charges with the remaining suffix.

    Low-level storage primitives remain unchanged, but integrating callers must
    run this check with explicit prior charges, the authenticated remaining
    suffix (including the upcoming attempt) and the keyword-only required future
    common report bytes before using reserve_attempt or charging a new allowance.
    Two-argument calls omit the requirement and remain estimates only; the
    returned remaining_common_report_bytes is the available balance, not proof
    that a future report fits. No file parsing, history reconstruction, ledger
    access or state is performed here.
    """
    if type(prior) is not PriorCharges:
        raise TypeError("prior must be an exact PriorCharges")
    if type(suffix) is not RemainingSuffix:
        raise TypeError("suffix must be an exact RemainingSuffix")
    for field_name in prior.__dataclass_fields__:
        value = getattr(prior, field_name)
        if type(value) is not int:
            raise TypeError(f"prior.{field_name} must be a built-in int")
        if value < 0:
            raise ValueError(f"prior.{field_name} is out of range")
    required_common_report_bytes: int | None = None
    if remaining_common_report_bytes is not _UNSET:
        if type(remaining_common_report_bytes) is not int:
            raise TypeError("remaining_common_report_bytes must be a built-in int")
        if remaining_common_report_bytes < 0:
            raise ValueError("remaining_common_report_bytes is out of range")
        required_common_report_bytes = remaining_common_report_bytes
    future = suffix.accounting()

    if (
        prior.consumed_reference_positions
        > prior.consumed_reference_attempts * MAX_POSITIONS
    ):
        raise QuotaError("inconsistent_prior_positions")
    if (
        prior.consumed_action_positions
        > prior.consumed_action_attempts * MAX_POSITIONS
    ):
        raise QuotaError("inconsistent_prior_positions")

    _check_prior_pair(
        prior.sample_slots,
        prior.sample_bytes,
        MAX_SAMPLE_BYTES,
        "inconsistent_prior_charges",
    )
    _check_prior_pair(
        prior.event_slots,
        prior.event_bytes,
        MAX_EVENT_BYTES,
        "inconsistent_prior_charges",
    )
    _check_prior_pair(
        prior.failed_torn_sample_slots,
        prior.failed_torn_sample_bytes,
        MAX_SAMPLE_BYTES,
        "inconsistent_prior_charges",
    )
    _check_prior_pair(
        prior.failed_torn_event_slots,
        prior.failed_torn_event_bytes,
        MAX_EVENT_BYTES,
        "inconsistent_prior_charges",
    )

    prior_sample_slots = prior.sample_slots + prior.failed_torn_sample_slots
    prior_sample_bytes = prior.sample_bytes + prior.failed_torn_sample_bytes
    prior_event_slots = prior.event_slots + prior.failed_torn_event_slots
    prior_event_bytes = prior.event_bytes + prior.failed_torn_event_bytes
    consumed_attempts = (
        prior.consumed_reference_attempts + prior.consumed_action_attempts
    )
    entitled_sample_slots = (
        consumed_attempts * ATTEMPT_SAMPLE_SLOTS
        + prior.consumed_reference_positions * REFERENCE_POSITION_SAMPLE_SLOTS
        + prior.consumed_action_positions * ACTION_POSITION_SAMPLE_SLOTS
    )
    if prior_sample_slots > entitled_sample_slots:
        raise QuotaError("inconsistent_prior_charges")
    entitled_event_slots = (
        consumed_attempts * ATTEMPT_EVENT_SLOTS
        + prior.consumed_reference_positions * REFERENCE_POSITION_EVENT_SLOTS
        + prior.consumed_action_positions * ACTION_POSITION_EVENT_SLOTS
    )
    if prior_event_slots > entitled_event_slots:
        raise QuotaError("inconsistent_prior_charges")
    if prior_sample_bytes > entitled_sample_slots * MAX_SAMPLE_BYTES:
        raise QuotaError("inconsistent_prior_charges")
    if prior_event_bytes > entitled_event_slots * MAX_EVENT_BYTES:
        raise QuotaError("inconsistent_prior_charges")

    prior_supervisor_framing_bytes = (
        prior.supervisor_framing_bytes + prior.orphan_bytes
    )
    if prior_supervisor_framing_bytes > consumed_attempts * SUPERVISOR_FRAMING_BYTES:
        raise QuotaError("inconsistent_prior_framing")
    if prior.invocation_log_bytes > consumed_attempts * INVOCATION_LOG_BYTES:
        raise QuotaError("inconsistent_prior_invocation_log")
    if prior.binding_bytes > consumed_attempts * BINDING_BYTES:
        raise QuotaError("inconsistent_prior_binding")
    if prior.common_report_bytes > COMMON_REPORT_BYTES:
        raise QuotaError("common_report_cap")

    combined_reference_attempts = (
        prior.consumed_reference_attempts + future.reference_attempts
    )
    combined_action_attempts = (
        prior.consumed_action_attempts + future.action_attempts
    )
    combined_reference_positions = (
        prior.consumed_reference_positions + future.reference_positions
    )
    combined_action_positions = (
        prior.consumed_action_positions + future.action_positions
    )
    if combined_reference_attempts > MAX_REFERENCE_ATTEMPTS:
        raise QuotaError("attempt_cap")
    if combined_action_attempts > MAX_ACTION_ATTEMPTS:
        raise QuotaError("attempt_cap")
    if combined_reference_positions > MAX_POSITIONS:
        raise QuotaError("position_cap")
    if combined_action_positions > MAX_POSITIONS:
        raise QuotaError("position_cap")

    combined_sample_slots = prior_sample_slots + future.samples
    combined_sample_bytes = prior_sample_bytes + future.sample_bytes
    if combined_sample_slots > MAX_SAMPLES:
        raise QuotaError("sample_slot_cap")
    if combined_sample_bytes > MAX_SAMPLES * MAX_SAMPLE_BYTES:
        raise QuotaError("sample_byte_cap")

    combined_event_slots = prior_event_slots + future.events
    combined_event_bytes = prior_event_bytes + future.event_bytes
    if combined_event_slots > MAX_ALLOCATED_EVENTS:
        raise QuotaError("event_slot_cap")
    if combined_event_bytes > MAX_ALLOCATED_EVENTS * MAX_EVENT_BYTES:
        raise QuotaError("event_byte_cap")

    combined_supervisor_framing_bytes = (
        prior_supervisor_framing_bytes + future.supervisor_framing_bytes
    )
    combined_invocation_log_bytes = (
        prior.invocation_log_bytes + future.invocation_log_bytes
    )
    combined_binding_bytes = prior.binding_bytes + future.binding_bytes
    if combined_supervisor_framing_bytes > MAX_ATTEMPTS * SUPERVISOR_FRAMING_BYTES:
        raise QuotaError("supervisor_framing_cap")
    if combined_invocation_log_bytes > MAX_ATTEMPTS * INVOCATION_LOG_BYTES:
        raise QuotaError("invocation_log_cap")
    if combined_binding_bytes > MAX_ATTEMPTS * BINDING_BYTES:
        raise QuotaError("binding_cap")

    available_common_report_bytes = COMMON_REPORT_BYTES - prior.common_report_bytes
    if (
        required_common_report_bytes is not None
        and prior.common_report_bytes + required_common_report_bytes
        > COMMON_REPORT_BYTES
    ):
        raise QuotaError("common_report_cap")
    if (
        combined_binding_bytes
        + COMMON_REPORT_BYTES
        + D55_UNASSIGNED_BYTES
        > D55_CAPACITY_BYTES
    ):
        raise QuotaError("d55_cap")

    allocated_supervision_cap = (
        MAX_SUPERVISION_BYTES - UNASSIGNED_D108_EVENTS * MAX_EVENT_BYTES
    )
    combined_supervision = (
        combined_sample_bytes
        + combined_event_bytes
        + combined_supervisor_framing_bytes
        + combined_invocation_log_bytes
    )
    if combined_supervision > allocated_supervision_cap:
        raise QuotaError("supervision_cap")

    return PreReservationCheck(
        prior=prior,
        suffix=suffix,
        combined_reference_attempts=combined_reference_attempts,
        combined_action_attempts=combined_action_attempts,
        combined_reference_positions=combined_reference_positions,
        combined_action_positions=combined_action_positions,
        prior_sample_slots=prior_sample_slots,
        prior_sample_bytes=prior_sample_bytes,
        prior_event_slots=prior_event_slots,
        prior_event_bytes=prior_event_bytes,
        prior_supervisor_framing_bytes=prior_supervisor_framing_bytes,
        combined_sample_slots=combined_sample_slots,
        combined_sample_bytes=combined_sample_bytes,
        combined_event_slots=combined_event_slots,
        combined_event_bytes=combined_event_bytes,
        combined_supervisor_framing_bytes=combined_supervisor_framing_bytes,
        combined_invocation_log_bytes=combined_invocation_log_bytes,
        combined_binding_bytes=combined_binding_bytes,
        remaining_common_report_bytes=available_common_report_bytes,
    )
