"""PRISM-TASK-0040 Part I: isolated observer-side service.

Integrates the verified Part H observer channel client, 0046 read-only HostProbe,
0048 sample stream writer, 0040E event journal writer and 0040D attempt allowance
into one bounded synchronous observer service. Standard library plus those verified
primitives only; no production launch, CLI, admission policy, ledger/archive access,
real-world inference or granting authority. Blocking provider and persistent writes
stay here; the owner keeps its deadline enforcement path independent.

Wire payloads are small deterministic binary records (no pickle or arbitrary values),
each within the Part H 4096-byte payload ceiling:

- sample request: 10-byte header (magic PRISMOS1, version 1, marker 0xA5) followed by
  a canonical 0047 ResourceSample whose host is omitted with the request-only
  missing-host marker (host=None, host_failure="unavailable", collection_end equal to
  collection_start). That placeholder exists only on the wire; the observer collects
  the host once and persists a canonical 0047 sample with the real host or a bounded
  failed-host component. The owner supplies actual invocation/observer/owner
  observations, attempt identity, request correlation, reason, contiguous sequence,
  previous trailer digest and collection_start taken before job sampling.
- event request: fixed 42-byte closed 0040E field record (magic PRISMOS2).
- close request: fixed 9-byte magic/version marker (PRISMOS3).
- sample reply: canonical 0047 sample bytes, returned only after durable exact append.
- event reply: fixed 141-byte immutable acknowledgement (magic PRISMOR2) carrying the
  acknowledged EventRecord fields and hashes.
- close reply: fixed 222-byte immutable summary (magic PRISMOR3) of both streams,
  binding, counts, final chain digests and charged bytes, sent only after both writers
  and the host probe are closed; success additionally requires the explicit Part H
  terminal receipt.

Trust boundary: the caller must be the trusted isolated observer process and supply an
active Part H ObserverChannelClient, a verified AttemptReservation, the same charged
AttemptAllowance, dedicated existing local sample/event directories and one explicit
finite shared-monotonic absolute service deadline. Exact reservation/allowance pairing
beyond public usage fields and cross-process reservation handoff remain caller duties.
A caller may pass one unentered HostProbe (for example with a synthetic provider in
tests); otherwise the service creates the read-only probe. The service owns entering
and closing the probe and creating/closing both writers. It never duplicates or
transfers handles, accepts arbitrary paths/callbacks or retries after any fault.
"""

from __future__ import annotations

import math
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any

from . import attribution_events as _events
from . import attribution_quota as _quota
from . import attribution_sample as _sample
from . import attribution_sample_stream as _stream
from .attribution_resources import HostProbe

__all__ = (
    "CloseSummary",
    "EventRequest",
    "ObserverService",
    "decode_close_reply",
    "decode_event_ack",
    "decode_event_request",
    "decode_sample_request",
    "encode_close_request",
    "encode_event_request",
    "encode_sample_request",
)

_MAX_PAYLOAD = 4096
_REQUEST_VERSION = 1
_REPLY_VERSION = 1
_SAMPLE_REQUEST_TAG = 0xA5
_SAMPLE_REQUEST_MAGIC = b"PRISMOS1"
_EVENT_REQUEST_MAGIC = b"PRISMOS2"
_CLOSE_REQUEST_MAGIC = b"PRISMOS3"
_EVENT_ACK_MAGIC = b"PRISMOR2"
_CLOSE_REPLY_MAGIC = b"PRISMOR3"
_SAMPLE_REQUEST_HEADER = struct.Struct("!8sBB")
_EVENT_REQUEST = struct.Struct("!8sBBBBBQBIdd")
_EVENT_ACK = struct.Struct("!8sBB32sIdBQBIdB32s32s")
_CLOSE_REQUEST = struct.Struct("!8sB")
_CLOSE_REPLY = struct.Struct("!8sBBI32s32s32sIQ32sIQIQ32sIQ")
_ZERO_HASH = b"\x00" * 32
_MAX_U32 = 0xFFFFFFFF
_MAX_U64 = 0xFFFFFFFFFFFFFFFF
_HEX_DIGITS = frozenset("0123456789abcdef")
_RECORD_TYPES = _events.ATTEMPT_MARKERS + ("gate_request", "gate_disposition")
_EVENT_NAMES = _events.GATE_EVENTS + ("finish",)
_RECORD_TO_CODE = {name: index + 1 for index, name in enumerate(_RECORD_TYPES)}
_CODE_TO_RECORD = {code: name for name, code in _RECORD_TO_CODE.items()}
_EVENT_TO_CODE = {name: index + 1 for index, name in enumerate(_EVENT_NAMES)}
_CODE_TO_EVENT = {code: name for name, code in _EVENT_TO_CODE.items()}
_DISPOSITION_TO_CODE = {
    name: index + 1 for index, name in enumerate(_events.DISPOSITION_CODES)
}
_CODE_TO_DISPOSITION = {
    code: name for name, code in _DISPOSITION_TO_CODE.items()
}
_FAULT_TO_CODE = {name: index + 1 for index, name in enumerate(_events.FAULT_CODES)}
_CODE_TO_FAULT = {code: name for name, code in _FAULT_TO_CODE.items()}
_KIND_CODES = {"reference": 1, "action": 2}
_CODE_KIND = {1: "reference", 2: "action"}
_KIND_ORDINAL_LIMITS = {
    "reference": _quota.MAX_REFERENCE_ATTEMPTS - 1,
    "action": _quota.MAX_ACTION_ATTEMPTS - 1,
}
_POLL_INTERVAL = 0.002


# --------------------------------------------------------------------------- #
# Bounded validation helpers
# --------------------------------------------------------------------------- #


def _is_fatal(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or not isinstance(exc, Exception)


def _safe_label(exc: BaseException) -> str:
    try:
        if isinstance(exc, MemoryError):
            return "MemoryError"
        if isinstance(exc, OSError):
            return "OSError"
        if isinstance(exc, KeyboardInterrupt):
            return "KeyboardInterrupt"
        if isinstance(exc, SystemExit):
            return "SystemExit"
        if not isinstance(exc, Exception):
            return "BaseException"
        return "Exception"
    except BaseException:
        return "BaseException"


def _add_note_safe(exc: BaseException, text: str) -> None:
    try:
        BaseException.add_note(exc, text)
    except BaseException:
        pass


def _exact_int(value: object, label: str, low: int, high: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{label} must be a built-in int")
    if value < low or value > high:
        raise ValueError(f"{label} is out of range")
    return value


def _finite_number(
    value: object, label: str, *, positive: bool = False
) -> float:
    if type(value) not in (int, float):
        raise TypeError(f"{label} must be a built-in int or float")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{label} must be finite") from None
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    if number == 0.0 and math.copysign(1.0, number) < 0.0:
        raise ValueError(f"{label} must not be negative zero")
    if positive:
        if number <= 0.0:
            raise ValueError(f"{label} must be positive")
    elif number < 0.0:
        raise ValueError(f"{label} must be nonnegative")
    return number


def _hex64(value: object, label: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{label} must be a built-in str")
    if len(value) != 64 or any(char not in _HEX_DIGITS for char in value):
        raise ValueError(f"{label} must be lowercase 64-hex")
    return value


def _optional_deadline(value: object) -> float | None:
    if value is None:
        return None
    return _finite_number(value, "deadline", positive=True)


def _optional_sequence(value: object) -> int | None:
    if value is None:
        return None
    return _exact_int(value, "channel_sequence", 1, _MAX_U64)


def _optional_position(value: object) -> int | None:
    if value is None:
        return None
    return _exact_int(value, "position", 1, _quota.MAX_POSITIONS)


def _optional_sample_sequence(value: object) -> int | None:
    if value is None:
        return None
    return _exact_int(value, "sample_sequence", 1, _quota.MAX_SAMPLES)


def _optional_event(value: object) -> str | None:
    if value is None:
        return None
    if type(value) is not str:
        raise TypeError("event must be a built-in str or None")
    if value not in _EVENT_TO_CODE:
        raise ValueError("event is not a bounded event name")
    return value


def _optional_code(
    value: object, allowed: dict[str, int], label: str
) -> str | None:
    if value is None:
        return None
    if type(value) is not str:
        raise TypeError(f"{label} must be a built-in str or None")
    if value not in allowed:
        raise ValueError(f"{label} is not a bounded code")
    return value


def _validate_sample_scope(sample: _sample.ResourceSample) -> None:
    if sample.reason == "gate":
        if sample.request is None or sample.request.event == "finish":
            raise ValueError("sample request correlation does not match gate reason")
    elif sample.reason == "finish":
        if sample.request is None or sample.request.event != "finish":
            raise ValueError("sample request correlation does not match finish reason")
    elif sample.request is not None:
        raise ValueError("this sample reason does not carry a request correlation")


# --------------------------------------------------------------------------- #
# Closed deterministic payloads
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class EventRequest:
    """Validated closed-schema 0040E event record request fields."""

    record_type: str
    time: float
    event: str | None = None
    channel_sequence: int | None = None
    position: int | None = None
    sample_sequence: int | None = None
    deadline: float | None = None
    disposition: str | None = None
    fault: str | None = None

    def __post_init__(self) -> None:
        if type(self.record_type) is not str or self.record_type not in _RECORD_TO_CODE:
            raise TypeError("record_type must be a bounded built-in str")
        time_value = _finite_number(self.time, "time")
        event_value = _optional_event(self.event)
        sequence_value = _optional_sequence(self.channel_sequence)
        position_value = _optional_position(self.position)
        sample_value = _optional_sample_sequence(self.sample_sequence)
        deadline_value = _optional_deadline(self.deadline)
        disposition_value = _optional_code(
            self.disposition, _DISPOSITION_TO_CODE, "disposition"
        )
        fault_value = _optional_code(self.fault, _FAULT_TO_CODE, "fault")
        if self.record_type == "gate_disposition":
            if disposition_value is None or fault_value is not None:
                raise ValueError(
                    "gate_disposition requires only a disposition code"
                )
        elif self.record_type == "fault":
            if fault_value is None or disposition_value is not None:
                raise ValueError("fault marker requires only a fault code")
        elif disposition_value is not None or fault_value is not None:
            raise ValueError(
                "this record type does not carry a disposition or fault code"
            )
        object.__setattr__(self, "time", time_value)
        object.__setattr__(self, "event", event_value)
        object.__setattr__(self, "channel_sequence", sequence_value)
        object.__setattr__(self, "position", position_value)
        object.__setattr__(self, "sample_sequence", sample_value)
        object.__setattr__(self, "deadline", deadline_value)
        object.__setattr__(self, "disposition", disposition_value)
        object.__setattr__(self, "fault", fault_value)


@dataclass(frozen=True, slots=True)
class CloseSummary:
    """Immutable final summary of both streams for one observer attempt."""

    kind: str
    ordinal: int
    manifest_sha256: str
    slot_sha256: str
    event_binding: str
    sample_count: int
    sample_bytes: int
    sample_head: str | None
    sample_charged_slots: int
    sample_charged_bytes: int
    event_count: int
    event_bytes: int
    event_head: str | None
    event_charged_slots: int
    event_charged_bytes: int

    def __post_init__(self) -> None:
        if type(self.kind) is not str or self.kind not in _KIND_ORDINAL_LIMITS:
            raise ValueError("invalid kind")
        _exact_int(self.ordinal, "ordinal", 0, _KIND_ORDINAL_LIMITS[self.kind])
        _hex64(self.manifest_sha256, "manifest_sha256")
        _hex64(self.slot_sha256, "slot_sha256")
        _hex64(self.event_binding, "event_binding")
        sample_count = _exact_int(self.sample_count, "sample_count", 0, _quota.MAX_SAMPLES)
        sample_bytes = _exact_int(
            self.sample_bytes,
            "sample_bytes",
            0,
            _quota.MAX_SAMPLES * _quota.MAX_SAMPLE_BYTES,
        )
        if sample_count == 0:
            if self.sample_head is not None or sample_bytes != 0:
                raise ValueError("empty sample stream summary is inconsistent")
        else:
            _hex64(self.sample_head, "sample_head")
        sample_charged_slots = _exact_int(
            self.sample_charged_slots, "sample_charged_slots", 0, _quota.MAX_SAMPLES
        )
        sample_charged_bytes = _exact_int(
            self.sample_charged_bytes,
            "sample_charged_bytes",
            0,
            _quota.MAX_SAMPLES * _quota.MAX_SAMPLE_BYTES,
        )
        if sample_charged_slots < sample_count or sample_charged_bytes < sample_bytes:
            raise ValueError("sample charges are below acknowledged bytes")
        event_count = _exact_int(
            self.event_count, "event_count", 0, _quota.MAX_ALLOCATED_EVENTS
        )
        event_bytes = _exact_int(
            self.event_bytes,
            "event_bytes",
            0,
            _quota.MAX_ALLOCATED_EVENTS * _events.EVENT_RECORD_BYTES,
        )
        if event_bytes != event_count * _events.EVENT_RECORD_BYTES:
            raise ValueError("event byte summary does not match record count")
        if event_count == 0:
            if self.event_head is not None:
                raise ValueError("empty event stream summary is inconsistent")
        else:
            _hex64(self.event_head, "event_head")
        event_charged_slots = _exact_int(
            self.event_charged_slots,
            "event_charged_slots",
            0,
            _quota.MAX_ALLOCATED_EVENTS,
        )
        event_charged_bytes = _exact_int(
            self.event_charged_bytes,
            "event_charged_bytes",
            0,
            _quota.MAX_ALLOCATED_EVENTS * _quota.MAX_EVENT_BYTES,
        )
        if event_charged_slots < event_count or event_charged_bytes < event_bytes:
            raise ValueError("event charges are below acknowledged bytes")


def encode_sample_request(sample: object) -> bytes:
    """Encode a request-only 0047 sample with the explicit missing-host marker."""
    if type(sample) is not _sample.ResourceSample:
        raise TypeError("sample must be an exact ResourceSample")
    if (
        sample.host is not None
        or sample.host_failure != "unavailable"
        or sample.collection_end != sample.collection_start
    ):
        raise ValueError(
            "sample request requires the request-only missing-host marker"
        )
    _validate_sample_scope(sample)
    raw = _sample.encode_sample(sample)
    payload = _SAMPLE_REQUEST_HEADER.pack(
        _SAMPLE_REQUEST_MAGIC, _REQUEST_VERSION, _SAMPLE_REQUEST_TAG
    ) + raw
    if len(payload) > _MAX_PAYLOAD:
        raise ValueError("sample request exceeds payload bound")
    return payload


def decode_sample_request(
    data: object,
    *,
    reservation: object,
    sequence: object,
    previous_sha256: object,
) -> _sample.ResourceSample:
    """Validate one wire sample request against the exact attempt/sequence scope."""
    if type(reservation) is not _quota.AttemptReservation:
        raise TypeError("reservation must be an exact AttemptReservation")
    checked_sequence = _exact_int(sequence, "sequence", 1, _sample.MAX_SEQUENCE)
    if checked_sequence == 1:
        if previous_sha256 is not None:
            raise ValueError("sequence 1 previous digest must be None")
    else:
        _hex64(previous_sha256, "previous_sha256")
    if type(data) is not bytes:
        raise OSError("invalid observer sample request")
    if (
        len(data) <= _SAMPLE_REQUEST_HEADER.size
        or len(data) > _MAX_PAYLOAD
    ):
        raise OSError("invalid observer sample request")
    magic, version, marker = _SAMPLE_REQUEST_HEADER.unpack_from(data, 0)
    if (
        magic != _SAMPLE_REQUEST_MAGIC
        or version != _REQUEST_VERSION
        or marker != _SAMPLE_REQUEST_TAG
    ):
        raise OSError("invalid observer sample request")
    raw = data[_SAMPLE_REQUEST_HEADER.size :]
    try:
        sample = _sample.decode_sample(
            raw,
            expected_kind=reservation.kind,
            expected_ordinal=reservation.ordinal,
            expected_manifest_sha256=reservation.manifest_sha256,
            expected_slot_sha256=reservation.record_sha256,
            expected_sequence=checked_sequence,
            expected_previous_sha256=previous_sha256,
        )
    except (TypeError, ValueError):
        raise OSError("invalid observer sample request") from None
    if (
        sample.host is not None
        or sample.host_failure != "unavailable"
        or sample.collection_end != sample.collection_start
    ):
        raise OSError("invalid observer sample request")
    try:
        _validate_sample_scope(sample)
    except (TypeError, ValueError):
        raise OSError("invalid observer sample request") from None
    return sample


def encode_event_request(
    record_type: object,
    *,
    time: object,
    event: object = None,
    channel_sequence: object = None,
    position: object = None,
    sample_sequence: object = None,
    deadline: object = None,
    disposition: object = None,
    fault: object = None,
) -> bytes:
    """Encode one closed-schema 0040E event request payload."""
    request = EventRequest(
        record_type=record_type,  # type: ignore[arg-type]
        time=time,  # type: ignore[arg-type]
        event=event,  # type: ignore[arg-type]
        channel_sequence=channel_sequence,  # type: ignore[arg-type]
        position=position,  # type: ignore[arg-type]
        sample_sequence=sample_sequence,  # type: ignore[arg-type]
        deadline=deadline,  # type: ignore[arg-type]
        disposition=disposition,  # type: ignore[arg-type]
        fault=fault,  # type: ignore[arg-type]
    )
    event_code = _EVENT_TO_CODE[request.event] if request.event is not None else 0
    sequence_code = request.channel_sequence if request.channel_sequence is not None else 0
    position_code = request.position if request.position is not None else 0
    sample_code = request.sample_sequence if request.sample_sequence is not None else 0
    deadline_code = request.deadline if request.deadline is not None else 0.0
    disposition_code = (
        _DISPOSITION_TO_CODE[request.disposition]
        if request.disposition is not None
        else 0
    )
    fault_code = _FAULT_TO_CODE[request.fault] if request.fault is not None else 0
    payload = _EVENT_REQUEST.pack(
        _EVENT_REQUEST_MAGIC,
        _REQUEST_VERSION,
        _RECORD_TO_CODE[request.record_type],
        event_code,
        disposition_code,
        fault_code,
        sequence_code,
        position_code,
        sample_code,
        request.time,
        deadline_code,
    )
    if len(payload) > _MAX_PAYLOAD:
        raise ValueError("event request exceeds payload bound")
    return payload


def decode_event_request(data: object) -> EventRequest:
    """Decode one exact closed-schema event request payload."""
    if type(data) is not bytes or len(data) != _EVENT_REQUEST.size:
        raise OSError("invalid observer event request")
    (
        magic,
        version,
        type_code,
        event_code,
        disposition_code,
        fault_code,
        sequence_code,
        position_code,
        sample_code,
        time_value,
        deadline_code,
    ) = _EVENT_REQUEST.unpack(data)
    if magic != _EVENT_REQUEST_MAGIC or version != _REQUEST_VERSION:
        raise OSError("invalid observer event request")
    record_type = _CODE_TO_RECORD.get(type_code)
    if record_type is None:
        raise OSError("invalid observer event request")
    event = None if event_code == 0 else _CODE_TO_EVENT.get(event_code)
    if event_code != 0 and event is None:
        raise OSError("invalid observer event request")
    disposition = (
        None if disposition_code == 0 else _CODE_TO_DISPOSITION.get(disposition_code)
    )
    if disposition_code != 0 and disposition is None:
        raise OSError("invalid observer event request")
    fault = None if fault_code == 0 else _CODE_TO_FAULT.get(fault_code)
    if fault_code != 0 and fault is None:
        raise OSError("invalid observer event request")
    if deadline_code == 0.0:
        if math.copysign(1.0, deadline_code) < 0.0:
            raise OSError("invalid observer event request")
        deadline = None
    else:
        deadline = deadline_code
    if not math.isfinite(time_value) or time_value < 0.0:
        raise OSError("invalid observer event request")
    try:
        return EventRequest(
            record_type=record_type,
            time=time_value,
            event=event,
            channel_sequence=sequence_code if sequence_code != 0 else None,
            position=position_code if position_code != 0 else None,
            sample_sequence=sample_code if sample_code != 0 else None,
            deadline=deadline,
            disposition=disposition,
            fault=fault,
        )
    except (TypeError, ValueError):
        raise OSError("invalid observer event request") from None


def encode_close_request() -> bytes:
    """Encode the fixed close request marker."""
    return _CLOSE_REQUEST.pack(_CLOSE_REQUEST_MAGIC, _REQUEST_VERSION)


def _decode_close_request(data: object) -> None:
    if type(data) is not bytes or len(data) != _CLOSE_REQUEST.size:
        raise OSError("invalid observer close request")
    magic, version = _CLOSE_REQUEST.unpack(data)
    if magic != _CLOSE_REQUEST_MAGIC or version != _REQUEST_VERSION:
        raise OSError("invalid observer close request")


def _validate_event_shape(
    *,
    record_type: str,
    event: str | None,
    channel_sequence: int | None,
    position: int | None,
    sample_sequence: int | None,
    deadline: float | None,
    code: str | None,
) -> None:
    if record_type in ("start", "release", "exit", "drain", "closure"):
        if not all(
            value is None
            for value in (
                event,
                channel_sequence,
                position,
                sample_sequence,
                deadline,
                code,
            )
        ):
            raise ValueError("record type carries no additional fields")
    elif record_type == "fault":
        if not all(
            value is None
            for value in (
                event,
                channel_sequence,
                position,
                sample_sequence,
                deadline,
            )
        ) or code not in _FAULT_TO_CODE:
            raise ValueError("invalid fault marker fields")
    elif record_type == "gate_request":
        if (
            event not in _events.GATE_EVENTS
            or code is not None
            or channel_sequence is None
            or deadline is None
        ):
            raise ValueError("invalid gate request fields")
    elif record_type == "gate_disposition":
        if (
            event not in _events.GATE_EVENTS
            or code not in _DISPOSITION_TO_CODE
            or channel_sequence is None
            or deadline is None
        ):
            raise ValueError("invalid gate disposition fields")
    elif record_type in ("finish_request", "finish_response"):
        if (
            event != "finish"
            or position is not None
            or code is not None
            or channel_sequence is None
            or deadline is None
        ):
            raise ValueError("invalid finish record fields")


def _encode_event_ack(record: _events.EventRecord) -> bytes:
    if type(record) is not _events.EventRecord:
        raise TypeError("record must be an exact EventRecord")
    try:
        binding = bytes.fromhex(_hex64(record.binding, "binding"))
        type_code = _RECORD_TO_CODE[record.record_type]
        time_value = _finite_number(record.time, "time")
        event_code = (
            _EVENT_TO_CODE[record.event] if record.event is not None else 0
        )
        sequence_code = (
            record.channel_sequence if record.channel_sequence is not None else 0
        )
        position_code = record.position if record.position is not None else 0
        sample_code = (
            record.sample_sequence if record.sample_sequence is not None else 0
        )
        deadline_code = record.deadline if record.deadline is not None else 0.0
        if record.code is None:
            code = 0
        elif record.record_type == "gate_disposition":
            code = _DISPOSITION_TO_CODE[record.code]
        elif record.record_type == "fault":
            code = _FAULT_TO_CODE[record.code]
        else:
            raise ValueError("record type cannot carry a code")
        _validate_event_shape(
            record_type=record.record_type,
            event=record.event,
            channel_sequence=record.channel_sequence,
            position=record.position,
            sample_sequence=record.sample_sequence,
            deadline=record.deadline,
            code=record.code,
        )
        previous = bytes.fromhex(_hex64(record.previous_hash, "previous_hash"))
        current = bytes.fromhex(_hex64(record.current_hash, "current_hash"))
    except (KeyError, TypeError, ValueError) as exc:
        raise OSError("invalid event acknowledgement record") from exc
    payload = _EVENT_ACK.pack(
        _EVENT_ACK_MAGIC,
        _REPLY_VERSION,
        type_code,
        binding,
        record.ordinal,
        time_value,
        event_code,
        sequence_code,
        position_code,
        sample_code,
        deadline_code,
        code,
        previous,
        current,
    )
    if len(payload) > _MAX_PAYLOAD:
        raise OSError("event acknowledgement exceeds payload bound")
    return payload


def decode_event_ack(data: object) -> _events.EventRecord:
    """Decode one immutable bounded event acknowledgement."""
    if type(data) is not bytes or len(data) != _EVENT_ACK.size:
        raise OSError("invalid observer event acknowledgement")
    (
        magic,
        version,
        type_code,
        binding_raw,
        ordinal,
        time_value,
        event_code,
        sequence_code,
        position_code,
        sample_code,
        deadline_code,
        code,
        previous_raw,
        current_raw,
    ) = _EVENT_ACK.unpack(data)
    if magic != _EVENT_ACK_MAGIC or version != _REPLY_VERSION:
        raise OSError("invalid observer event acknowledgement")
    record_type = _CODE_TO_RECORD.get(type_code)
    if record_type is None:
        raise OSError("invalid observer event acknowledgement")
    event = None if event_code == 0 else _CODE_TO_EVENT.get(event_code)
    if event_code != 0 and event is None:
        raise OSError("invalid observer event acknowledgement")
    if deadline_code == 0.0:
        if math.copysign(1.0, deadline_code) < 0.0:
            raise OSError("invalid observer event acknowledgement")
        deadline = None
    else:
        if not math.isfinite(deadline_code) or deadline_code <= 0.0:
            raise OSError("invalid observer event acknowledgement")
        deadline = deadline_code
    if (
        not math.isfinite(time_value)
        or time_value < 0.0
        or ordinal > _MAX_U32
    ):
        raise OSError("invalid observer event acknowledgement")
    if position_code > _quota.MAX_POSITIONS or sample_code > _quota.MAX_SAMPLES:
        raise OSError("invalid observer event acknowledgement")
    if record_type == "gate_disposition":
        code_value = None if code == 0 else _CODE_TO_DISPOSITION.get(code)
        if code_value is None or event not in _events.GATE_EVENTS:
            raise OSError("invalid observer event acknowledgement")
    elif record_type == "fault":
        code_value = None if code == 0 else _CODE_TO_FAULT.get(code)
        if code_value is None:
            raise OSError("invalid observer event acknowledgement")
    else:
        if code != 0:
            raise OSError("invalid observer event acknowledgement")
        code_value = None
    try:
        _validate_event_shape(
            record_type=record_type,
            event=event,
            channel_sequence=sequence_code if sequence_code != 0 else None,
            position=position_code if position_code != 0 else None,
            sample_sequence=sample_code if sample_code != 0 else None,
            deadline=deadline,
            code=code_value,
        )
        return _events.EventRecord(
            ordinal=ordinal,
            binding=binding_raw.hex(),
            time=time_value,
            record_type=record_type,
            event=event,
            channel_sequence=sequence_code if sequence_code != 0 else None,
            position=position_code if position_code != 0 else None,
            sample_sequence=sample_code if sample_code != 0 else None,
            deadline=deadline,
            code=code_value,
            previous_hash=previous_raw.hex(),
            current_hash=current_raw.hex(),
        )
    except (TypeError, ValueError):
        raise OSError("invalid observer event acknowledgement") from None


def _encode_close_reply(summary: CloseSummary) -> bytes:
    if type(summary) is not CloseSummary:
        raise TypeError("summary must be an exact CloseSummary")
    kind_code = _KIND_CODES[summary.kind]
    manifest = bytes.fromhex(summary.manifest_sha256)
    slot = bytes.fromhex(summary.slot_sha256)
    binding = bytes.fromhex(summary.event_binding)
    sample_head = (
        _ZERO_HASH if summary.sample_head is None else bytes.fromhex(summary.sample_head)
    )
    event_head = (
        _ZERO_HASH if summary.event_head is None else bytes.fromhex(summary.event_head)
    )
    payload = _CLOSE_REPLY.pack(
        _CLOSE_REPLY_MAGIC,
        _REPLY_VERSION,
        kind_code,
        summary.ordinal,
        manifest,
        slot,
        binding,
        summary.sample_count,
        summary.sample_bytes,
        sample_head,
        summary.sample_charged_slots,
        summary.sample_charged_bytes,
        summary.event_count,
        summary.event_bytes,
        event_head,
        summary.event_charged_slots,
        summary.event_charged_bytes,
    )
    if len(payload) > _MAX_PAYLOAD:
        raise OSError("close reply exceeds payload bound")
    return payload


def decode_close_reply(data: object) -> CloseSummary:
    """Decode one exact immutable close summary reply."""
    if type(data) is not bytes or len(data) != _CLOSE_REPLY.size:
        raise OSError("invalid observer close reply")
    (
        magic,
        version,
        kind_code,
        ordinal,
        manifest_raw,
        slot_raw,
        binding_raw,
        sample_count,
        sample_bytes,
        sample_head_raw,
        sample_charged_slots,
        sample_charged_bytes,
        event_count,
        event_bytes,
        event_head_raw,
        event_charged_slots,
        event_charged_bytes,
    ) = _CLOSE_REPLY.unpack(data)
    if magic != _CLOSE_REPLY_MAGIC or version != _REPLY_VERSION:
        raise OSError("invalid observer close reply")
    kind = _CODE_KIND.get(kind_code)
    if kind is None:
        raise OSError("invalid observer close reply")
    sample_head = None if sample_count == 0 else sample_head_raw.hex()
    if sample_count == 0 and sample_head_raw != _ZERO_HASH:
        raise OSError("invalid observer close reply")
    event_head = None if event_count == 0 else event_head_raw.hex()
    if event_count == 0 and event_head_raw != _ZERO_HASH:
        raise OSError("invalid observer close reply")
    try:
        return CloseSummary(
            kind=kind,
            ordinal=ordinal,
            manifest_sha256=manifest_raw.hex(),
            slot_sha256=slot_raw.hex(),
            event_binding=binding_raw.hex(),
            sample_count=sample_count,
            sample_bytes=sample_bytes,
            sample_head=sample_head,
            sample_charged_slots=sample_charged_slots,
            sample_charged_bytes=sample_charged_bytes,
            event_count=event_count,
            event_bytes=event_bytes,
            event_head=event_head,
            event_charged_slots=event_charged_slots,
            event_charged_bytes=event_charged_bytes,
        )
    except (TypeError, ValueError):
        raise OSError("invalid observer close reply") from None


# --------------------------------------------------------------------------- #
# Observer-side service
# --------------------------------------------------------------------------- #


def _classification(
    *,
    host_present: bool,
    invocation: Any,
    invocation_failure: str | None,
    observer: Any,
    observer_failure: str | None,
    owner: Any,
    owner_failure: str | None,
) -> str:
    present = (
        int(host_present)
        + sum(
            item is not None
            for item in (invocation, observer, owner)
        )
    )
    failures = (
        int(not host_present)
        + sum(
            failure is not None
            for failure in (
                invocation_failure,
                observer_failure,
                owner_failure,
            )
        )
    )
    if failures == 0:
        return "complete"
    if present == 0:
        return "failed"
    return "partial"


class ObserverService:
    """Single-use synchronous observer service over one active Part H client."""

    __slots__ = (
        "_client",
        "_reservation",
        "_allowance",
        "_sample_directory",
        "_event_directory",
        "_deadline",
        "_probe_arg",
        "_owner_thread",
        "_entered",
        "_closed",
        "_faulted",
        "_done",
        "_busy",
        "_probe",
        "_probe_entered",
        "_sample_writer",
        "_event_writer",
        "_event_binding",
        "_request_count",
        "_sample_count",
        "_sample_bytes",
        "_sample_head",
        "_last_sample_end",
        "_event_count",
        "_event_bytes",
        "_event_head",
        "_last_event_time",
        "_started",
        "_closure_recorded",
    )

    def __init__(
        self,
        client: object,
        reservation: object,
        allowance: object,
        sample_directory: object,
        event_directory: object,
        deadline: object,
        *,
        probe: object = None,
    ) -> None:
        for name in ("try_receive", "reply", "poll_receipt"):
            if not callable(getattr(client, name, None)):
                raise TypeError("client must expose observer channel operations")
        if probe is not None and type(probe) is not HostProbe:
            raise TypeError("probe must be an exact HostProbe")
        deadline_value = _finite_number(deadline, "deadline", positive=True)
        self._client = client
        self._reservation = reservation
        self._allowance = allowance
        self._sample_directory = sample_directory
        self._event_directory = event_directory
        self._deadline = deadline_value
        self._probe_arg = probe
        self._owner_thread: int | None = None
        self._entered = False
        self._closed = False
        self._faulted = False
        self._done = False
        self._busy = False
        self._probe: HostProbe | None = None
        self._probe_entered = False
        self._sample_writer: _stream.SampleStreamWriter | None = None
        self._event_writer: _events.EventJournalWriter | None = None
        self._event_binding: str | None = None
        self._request_count = 0
        self._sample_count = 0
        self._sample_bytes = 0
        self._sample_head: str | None = None
        self._last_sample_end: float | None = None
        self._event_count = 0
        self._event_bytes = 0
        self._event_head: str | None = None
        self._last_event_time: float | None = None
        self._started = False
        self._closure_recorded = False

    def __enter__(self) -> "ObserverService":
        if self._entered or self._closed or self._faulted:
            raise RuntimeError("observer service is single-use")
        try:
            self._owner_thread = threading.get_ident()
            if not (time.monotonic() < self._deadline):
                raise OSError("observer service deadline expired")
            probe = self._probe_arg
            if probe is None:
                probe = HostProbe()
            probe.__enter__()
            self._probe = probe
            self._probe_entered = True
            self._sample_writer = _stream.SampleStreamWriter(
                self._sample_directory, self._reservation, self._allowance
            )
            self._event_writer = _events.EventJournalWriter(
                self._event_directory, self._reservation, self._allowance
            )
            self._event_binding = self._event_writer.binding
        except BaseException as exc:
            self._closed = True
            self._entered = False
            self._faulted = True
            errors, fatal_labels, fatal, first_error = self._attempt_close_resources()
            self._apply_cleanup(exc, errors, fatal_labels, fatal, first_error)
            raise
        self._entered = True
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        if not self._entered:
            return False
        self._entered = False
        self._closed = True
        errors, fatal_labels, fatal, first_error = self._attempt_close_resources()
        return self._apply_cleanup(exc, errors, fatal_labels, fatal, first_error)

    def _attempt_close_resources(
        self,
    ) -> tuple[list[str], list[str], BaseException | None, BaseException | None]:
        errors: list[str] = []
        fatal_labels: list[str] = []
        fatal: BaseException | None = None
        first_error: BaseException | None = None
        for name in ("_sample_writer", "_event_writer"):
            writer = getattr(self, name)
            if writer is None:
                continue
            setattr(self, name, None)
            try:
                writer.close()
            except BaseException as exc:
                label = _safe_label(exc)
                if _is_fatal(exc):
                    if fatal is None:
                        fatal = exc
                    fatal_labels.append(label)
                else:
                    if first_error is None:
                        first_error = exc
                    errors.append(f"{name[1:]} cleanup failed: {label}")
        if self._probe_entered:
            self._probe_entered = False
            probe = self._probe
            self._probe = None
            if probe is not None:
                try:
                    probe.__exit__(None, None, None)
                except BaseException as exc:
                    label = _safe_label(exc)
                    if _is_fatal(exc):
                        if fatal is None:
                            fatal = exc
                        fatal_labels.append(label)
                    else:
                        if first_error is None:
                            first_error = exc
                        errors.append(f"probe cleanup failed: {label}")
        return errors, fatal_labels, fatal, first_error

    def _apply_cleanup(
        self,
        primary: BaseException | None,
        errors: list[str],
        fatal_labels: list[str],
        fatal: BaseException | None,
        first_error: BaseException | None,
    ) -> bool:
        if primary is not None:
            if _is_fatal(primary):
                for message in errors:
                    _add_note_safe(primary, f"cleanup failed: {message}")
                for label in fatal_labels:
                    _add_note_safe(primary, f"cleanup raised {label}")
                return False
            if fatal is not None:
                for message in errors:
                    _add_note_safe(fatal, f"cleanup failed: {message}")
                for label in fatal_labels:
                    _add_note_safe(fatal, f"cleanup raised {label}")
                raise fatal from primary
            if errors:
                raise OSError("observer service cleanup failed") from primary
            return False
        if fatal is not None:
            for message in errors:
                _add_note_safe(fatal, f"cleanup failed: {message}")
            for label in fatal_labels:
                _add_note_safe(fatal, f"cleanup raised {label}")
            raise fatal
        if errors:
            cause = first_error if first_error is not None else None
            raise OSError("observer service cleanup failed") from cause
        return False

    def _raise_close_failure(
        self,
        errors: list[str],
        fatal_labels: list[str],
        fatal: BaseException | None,
        first_error: BaseException | None,
    ) -> None:
        if fatal is not None:
            for message in errors:
                _add_note_safe(fatal, f"cleanup failed: {message}")
            for label in fatal_labels:
                _add_note_safe(fatal, f"cleanup raised {label}")
            raise fatal
        if errors:
            cause = first_error if first_error is not None else None
            raise OSError("observer service close failed") from cause

    def _check_deadline(self, deadline: float) -> None:
        if not (time.monotonic() < deadline):
            raise OSError("observer deadline expired")

    def _validate_wire_request(
        self, request: object
    ) -> tuple[int, str, float, bytes]:
        try:
            sequence = request.sequence  # type: ignore[attr-defined]
            operation = request.operation  # type: ignore[attr-defined]
            deadline = request.deadline  # type: ignore[attr-defined]
            payload = request.payload  # type: ignore[attr-defined]
        except AttributeError:
            raise OSError("invalid observer request") from None
        if type(sequence) is not int or not (1 <= sequence <= _MAX_U64):
            raise OSError("invalid observer request")
        if sequence != self._request_count + 1:
            raise OSError("observer request sequence invalid")
        if type(operation) is not str or operation not in (
            "sample",
            "event",
            "close",
        ):
            raise OSError("invalid observer operation")
        if type(deadline) not in (int, float):
            raise OSError("invalid observer request")
        try:
            deadline_value = float(deadline)
        except OverflowError:
            raise OSError("invalid observer request") from None
        if not math.isfinite(deadline_value) or deadline_value <= 0.0:
            raise OSError("invalid observer request")
        if type(payload) is not bytes or len(payload) > _MAX_PAYLOAD:
            raise OSError("invalid observer request")
        self._request_count = sequence
        return sequence, operation, deadline_value, payload

    def _client_call(self, name: str, *args: Any) -> Any:
        method = getattr(self._client, name)
        try:
            return method(*args)
        except BaseException as exc:
            if _is_fatal(exc) or isinstance(exc, OSError):
                raise
            raise OSError("observer channel operation failed") from exc

    def _append_sample(
        self, sample: _sample.ResourceSample, deadline: float
    ) -> bytes:
        raw = _sample.encode_sample(sample)
        writer = self._sample_writer
        if writer is None:
            raise OSError("observer sample writer is closed")
        self._check_deadline(deadline)
        try:
            frame = writer.append(sample)
        except BaseException as exc:
            if _is_fatal(exc) or isinstance(exc, OSError):
                raise
            raise OSError("observer sample append failed") from exc
        self._check_deadline(deadline)
        if (
            frame.sequence != sample.sequence
            or frame.encoded_bytes != len(raw)
            or frame.sha256 != raw[-32:].hex()
            or frame.previous_sha256 != self._sample_head
        ):
            raise OSError("observer sample acknowledgement invalid")
        self._sample_count += 1
        self._sample_bytes += len(raw)
        self._sample_head = frame.sha256
        self._last_sample_end = sample.collection_end
        self._check_deadline(deadline)
        return raw

    def _handle_sample(self, request: Any, payload: bytes, deadline: float) -> None:
        if not self._started or self._closure_recorded:
            raise OSError("observer sample requires open journal interval")
        writer = self._sample_writer
        if writer is None:
            raise OSError("observer sample writer is closed")
        sample = decode_sample_request(
            payload,
            reservation=self._reservation,
            sequence=writer.next_sequence,
            previous_sha256=self._sample_head,
        )
        start = sample.collection_start
        now = time.monotonic()
        if start > now:
            raise OSError("observer sample collection start is in the future")
        if self._last_sample_end is not None and start < self._last_sample_end:
            raise OSError("observer sample time order invalid")
        self._check_deadline(deadline)

        probe = self._probe
        if probe is None or not self._probe_entered:
            raise OSError("observer host probe is unavailable")
        try:
            host = probe.sample(sample.sequence)
        except BaseException as exc:
            if _is_fatal(exc):
                raise
            if not isinstance(exc, OSError):
                raise OSError("observer host probe failed") from exc
            if not (time.monotonic() < deadline):
                raise OSError("observer deadline expired") from exc
            failed_end = time.monotonic()
            if failed_end < start:
                raise OSError("observer sample time order invalid") from exc
            try:
                failed = _sample.ResourceSample(
                    kind=sample.kind,
                    ordinal=sample.ordinal,
                    manifest_sha256=sample.manifest_sha256,
                    slot_sha256=sample.slot_sha256,
                    sequence=sample.sequence,
                    reason=sample.reason,
                    classification=_classification(
                        host_present=False,
                        invocation=sample.invocation,
                        invocation_failure=sample.invocation_failure,
                        observer=sample.observer,
                        observer_failure=sample.observer_failure,
                        owner=sample.owner,
                        owner_failure=sample.owner_failure,
                    ),
                    request=sample.request,
                    collection_start=start,
                    collection_end=failed_end,
                    previous_sha256=sample.previous_sha256,
                    host=None,
                    host_failure="unavailable",
                    invocation=sample.invocation,
                    invocation_failure=sample.invocation_failure,
                    observer=sample.observer,
                    observer_failure=sample.observer_failure,
                    owner=sample.owner,
                    owner_failure=sample.owner_failure,
                )
            except (TypeError, ValueError):
                raise OSError("observer failed host sample invalid") from exc
            raw = self._append_sample(failed, deadline)
            self._check_deadline(deadline)
            self._client_call("reply", request, raw)
            self._check_deadline(deadline)
            raise OSError("observer host probe failed") from exc

        end = time.monotonic()
        if not (end < deadline):
            raise OSError("observer deadline expired")
        if end < host.collection_end:
            raise OSError("observer host collection time invalid")
        try:
            canonical = _sample.ResourceSample(
                kind=sample.kind,
                ordinal=sample.ordinal,
                manifest_sha256=sample.manifest_sha256,
                slot_sha256=sample.slot_sha256,
                sequence=sample.sequence,
                reason=sample.reason,
                classification=_classification(
                    host_present=True,
                    invocation=sample.invocation,
                    invocation_failure=sample.invocation_failure,
                    observer=sample.observer,
                    observer_failure=sample.observer_failure,
                    owner=sample.owner,
                    owner_failure=sample.owner_failure,
                ),
                request=sample.request,
                collection_start=start,
                collection_end=end,
                previous_sha256=sample.previous_sha256,
                host=host,
                host_failure=None,
                invocation=sample.invocation,
                invocation_failure=sample.invocation_failure,
                observer=sample.observer,
                observer_failure=sample.observer_failure,
                owner=sample.owner,
                owner_failure=sample.owner_failure,
            )
        except (TypeError, ValueError) as exc:
            raise OSError("observer sample collection invalid") from exc
        raw = self._append_sample(canonical, deadline)
        self._check_deadline(deadline)
        self._client_call("reply", request, raw)
        self._check_deadline(deadline)

    def _handle_event(self, request: Any, payload: bytes, deadline: float) -> None:
        event_request = decode_event_request(payload)
        if (
            self._last_event_time is not None
            and event_request.time < self._last_event_time
        ):
            raise OSError("observer event time order invalid")
        writer = self._event_writer
        if writer is None:
            raise OSError("observer event writer is closed")
        self._check_deadline(deadline)
        try:
            record = writer.append(
                event_request.record_type,
                event_request.time,
                event=event_request.event,
                channel_sequence=event_request.channel_sequence,
                position=event_request.position,
                sample_sequence=event_request.sample_sequence,
                deadline=event_request.deadline,
                disposition=event_request.disposition,
                fault=event_request.fault,
            )
        except BaseException as exc:
            if _is_fatal(exc) or isinstance(exc, OSError):
                raise
            raise OSError("observer event append failed") from exc
        self._check_deadline(deadline)
        if (
            record.ordinal != self._event_count
            or record.binding != self._event_binding
            or record.previous_hash
            != (_ZERO_HASH.hex() if self._event_head is None else self._event_head)
        ):
            raise OSError("observer event acknowledgement invalid")
        self._event_count += 1
        self._event_bytes += _events.EVENT_RECORD_BYTES
        self._event_head = record.current_hash
        self._last_event_time = record.time
        if record.record_type == "start":
            self._started = True
        elif record.record_type == "closure":
            self._closure_recorded = True
        ack = _encode_event_ack(record)
        self._check_deadline(deadline)
        self._client_call("reply", request, ack)
        self._check_deadline(deadline)

    def _handle_close(
        self, request: Any, payload: bytes, deadline: float
    ) -> CloseSummary:
        _decode_close_request(payload)
        if not self._closure_recorded:
            raise OSError("observer close requires closure")
        self._check_deadline(deadline)
        errors, fatal_labels, fatal, first_error = self._attempt_close_resources()
        if fatal is not None or errors:
            self._raise_close_failure(errors, fatal_labels, fatal, first_error)
        self._check_deadline(deadline)
        if self._event_binding is None:
            raise OSError("observer event binding unavailable")
        usage = self._allowance.usage()
        try:
            summary = CloseSummary(
                kind=self._reservation.kind,
                ordinal=self._reservation.ordinal,
                manifest_sha256=self._reservation.manifest_sha256,
                slot_sha256=self._reservation.record_sha256,
                event_binding=self._event_binding,
                sample_count=self._sample_count,
                sample_bytes=self._sample_bytes,
                sample_head=self._sample_head,
                sample_charged_slots=usage.samples_used,
                sample_charged_bytes=usage.sample_bytes_used,
                event_count=self._event_count,
                event_bytes=self._event_bytes,
                event_head=self._event_head,
                event_charged_slots=usage.events_used,
                event_charged_bytes=usage.event_bytes_used,
            )
        except (TypeError, ValueError) as exc:
            raise OSError("observer close summary invalid") from exc
        reply_payload = _encode_close_reply(summary)
        self._check_deadline(deadline)
        self._client_call("reply", request, reply_payload)
        self._check_deadline(deadline)
        while True:
            self._check_deadline(deadline)
            confirmed = self._client_call("poll_receipt")
            if confirmed is True:
                self._check_deadline(deadline)
                return summary
            if confirmed is not None:
                raise OSError("observer receipt invalid")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise OSError("observer receipt deadline expired")
            time.sleep(min(_POLL_INTERVAL, remaining))

    def serve(self) -> CloseSummary:
        """Serve requests until one acknowledged close exchange completes."""
        if not self._entered or self._closed:
            raise OSError("observer service is not active")
        if self._faulted or self._done:
            raise OSError("observer service finished")
        if self._busy:
            self._faulted = True
            raise OSError("observer service reentrant call")
        if self._owner_thread is None or threading.get_ident() != self._owner_thread:
            self._faulted = True
            raise OSError("observer service wrong thread")
        self._busy = True
        try:
            while True:
                if self._faulted:
                    raise OSError("observer service faulted")
                self._check_deadline(self._deadline)
                request = self._client_call("try_receive")
                if request is None:
                    remaining = self._deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise OSError("observer service deadline expired")
                    time.sleep(min(_POLL_INTERVAL, remaining))
                    continue
                _, operation, request_deadline, payload = self._validate_wire_request(
                    request
                )
                deadline = min(request_deadline, self._deadline)
                self._check_deadline(deadline)
                if operation == "sample":
                    self._handle_sample(request, payload, deadline)
                elif operation == "event":
                    self._handle_event(request, payload, deadline)
                else:
                    summary = self._handle_close(request, payload, deadline)
                    self._done = True
                    return summary
        except BaseException:
            self._faulted = True
            raise
        finally:
            self._busy = False
