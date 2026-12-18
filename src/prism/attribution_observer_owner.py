"""PRISM-TASK-0040 Part J: nonblocking owner-side observer exchanges.

Owner counterpart to the isolated observer service (Part I) over the authenticated
Part H local transport. The trusted serialized owner supplies an active Part H
H server endpoint, a verified 0050 HandoffBinding, one explicit finite shared
monotonic absolute deadline and, when sampling, an actual validated 0049
SampleRequest plus the caller-collected job/owner snapshots. This component does
not read or write files, create writers or allowances, probe the host, sample Job
Objects, approve grants, call back or sleep. It validates every outgoing offer and
returned reply, enforces the independent 0049 periodic, gate and once-only special
sample budgets as well as total count/bytes, tracks bounded counts, byte totals,
hash-chain heads and exact attempt scope, and latches faults without retry.

Public result objects are frozen, slots-only immutable values. A successful poll
verifies the exchange and evidence fields; it is not a health, policy, grant,
cleanup or process-exit verdict. Failed component diagnostics and partial/failed
classification are preserved and are never reclassified as complete/healthy.
For close, the Part H server may already have sent its transport receipt when the
close reply is polled; success is reported only after all summary fields match
owner observations, and process exit plus cold evidence remain caller duties.
"""

from __future__ import annotations

import hashlib
import math
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from . import attribution_events as _events
from . import attribution_handoff as _handoff
from . import attribution_observer as _observer
from . import attribution_observer_channel as _observer_channel
from . import attribution_quota as _quota
from . import attribution_sample as _sample
from . import attribution_schedule as _schedule

__all__ = (
    "ObserverOwner",
    "OwnerCloseResult",
    "OwnerEventResult",
    "OwnerSampleResult",
)

_MAX_SEQUENCE = (1 << 64) - 1
_EVENT_BINDING_DOMAIN = getattr(_events, "_BINDING_DOMAIN", None)
if _EVENT_BINDING_DOMAIN is None:
    raise RuntimeError("event binding domain unavailable")


def _is_fatal(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or not isinstance(exc, Exception)


def _builtin_int(value: object, what: str, low: int, high: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{what} must be a built-in int")
    if value < low or value > high:
        raise ValueError(f"{what} is out of range")
    return value


def _validate_binding(binding: object) -> tuple[str, int, int, str, str, str]:
    if type(binding) is not _handoff.HandoffBinding:
        raise TypeError("binding must be an exact HandoffBinding")
    kind = binding.kind
    if type(kind) is not str or kind not in ("reference", "action"):
        raise ValueError("invalid binding kind")
    limit = _quota.MAX_REFERENCE_ATTEMPTS if kind == "reference" else _quota.MAX_ACTION_ATTEMPTS
    ordinal = _builtin_int(binding.ordinal, "binding.ordinal", 0, limit - 1)
    positions = _builtin_int(
        binding.planned_positions, "binding.planned_positions", 0, _quota.MAX_POSITIONS
    )
    manifest = _observer._hex64(binding.manifest_sha256, "binding.manifest_sha256")
    record_sha = _observer._hex64(binding.record_sha256, "binding.record_sha256")
    _observer._hex64(binding.prior_inventory_digest, "binding.prior_inventory_digest")
    _observer._hex64(binding.post_inventory_digest, "binding.post_inventory_digest")
    digest = _observer._hex64(binding.digest, "binding.digest")
    if (
        type(binding.name) is not str
        or binding.name != f"{kind}-{ordinal:03d}.slot"
        or type(binding.record_bytes) is not int
        or binding.record_bytes != _quota.RECORD_BYTES
    ):
        raise ValueError("binding scope is not canonical")
    raw = binding.to_bytes()
    if type(raw) is not bytes or len(raw) != _handoff.HANDOFF_BYTES:
        raise ValueError("binding bytes are not canonical")
    if raw[-32:].hex() != digest or hashlib.sha256(raw[:-32]).hexdigest() != digest:
        raise ValueError("binding digest mismatch")
    return kind, ordinal, positions, manifest, record_sha, digest


class _EventBounds:
    """Read-only position/sample bounds for the verified 0040E grammar check."""

    __slots__ = ("positions", "sample_limit")

    def __init__(self, positions: int, sample_limit: int) -> None:
        self.positions = positions
        self.sample_limit = sample_limit


@dataclass(frozen=True, slots=True)
class _PendingSample:
    request: _schedule.SampleRequest
    collection_start: float
    invocation: Any
    invocation_failure: str | None
    observer: Any
    observer_failure: str | None
    owner: Any
    owner_failure: str | None


@dataclass(frozen=True, slots=True)
class _PendingEvent:
    request: Any
    code: str | None
    ordinal: int
    previous_hash: str
    next_state: Any


@dataclass(frozen=True, slots=True)
class _Outstanding:
    operation: str
    wire_request: Any
    cutoff: float
    detail: Any


@dataclass(frozen=True, slots=True)
class OwnerSampleResult:
    """Verified canonical 0047 sample reply; classification is preserved as-is."""

    request: _schedule.SampleRequest
    sample: _sample.ResourceSample
    payload: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.request) is not _schedule.SampleRequest:
            raise TypeError("request must be an exact SampleRequest")
        if type(self.sample) is not _sample.ResourceSample:
            raise TypeError("sample must be an exact ResourceSample")
        if type(self.payload) is not bytes or len(self.payload) > _sample.MAX_SAMPLE_BYTES:
            raise TypeError("payload must be bounded built-in bytes")
        if _sample.encode_sample(self.sample) != self.payload:
            raise ValueError("sample payload does not match the decoded sample")


@dataclass(frozen=True, slots=True)
class OwnerEventResult:
    """Verified 0040E event acknowledgement and its bounded 141-byte wire reply."""

    record: _events.EventRecord
    payload: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.record) is not _events.EventRecord:
            raise TypeError("record must be an exact EventRecord")
        if type(self.payload) is not bytes or len(self.payload) > _observer_channel.MAX_PAYLOAD:
            raise TypeError("payload must be bounded built-in bytes")


@dataclass(frozen=True, slots=True)
class OwnerCloseResult:
    """Verified Part I close summary after every field matched owner observations."""

    summary: Any
    payload: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.summary) is not _observer.CloseSummary:
            raise TypeError("summary must be an exact CloseSummary")
        if type(self.payload) is not bytes or len(self.payload) > _observer_channel.MAX_PAYLOAD:
            raise TypeError("payload must be bounded built-in bytes")


class ObserverOwner:
    """Single-use nonblocking owner endpoint for one authenticated Part H server."""

    __slots__ = (
        "_server",
        "_binding",
        "_deadline",
        "_event_binding",
        "_sample_limit",
        "_event_limit",
        "_sample_byte_limit",
        "_event_byte_limit",
        "_periodic_limit",
        "_gate_limit",
        "_periodic_used",
        "_gate_used",
        "_special_used",
        "_bounds",
        "_event_state",
        "_owner_thread",
        "_busy",
        "_faulted",
        "_closed",
        "_next_sequence",
        "_outstanding",
        "_sample_count",
        "_sample_bytes",
        "_sample_head",
        "_last_sample_end",
        "_event_count",
        "_event_bytes",
        "_event_head",
    )

    def __init__(self, server: object, binding: object, deadline: object) -> None:
        if not callable(getattr(server, "offer", None)) or not callable(
            getattr(server, "poll_reply", None)
        ):
            raise TypeError("server must expose offer and poll_reply")
        kind, ordinal, positions, manifest, record_sha, _ = _validate_binding(binding)
        deadline_value = _observer._finite_number(deadline, "deadline", positive=True)
        per_position_samples = (
            _quota.REFERENCE_POSITION_SAMPLE_SLOTS
            if kind == "reference"
            else _quota.ACTION_POSITION_SAMPLE_SLOTS
        )
        per_position_events = (
            _quota.REFERENCE_POSITION_EVENT_SLOTS
            if kind == "reference"
            else _quota.ACTION_POSITION_EVENT_SLOTS
        )
        sample_limit = _quota.ATTEMPT_SAMPLE_SLOTS + positions * per_position_samples
        event_limit = _quota.ATTEMPT_EVENT_SLOTS + positions * per_position_events
        periodic_limit = _schedule.PERIODIC_BASE + positions * _schedule._PERIODIC_PER_POSITION[kind]
        gate_limit = positions * _schedule._GATE_PER_POSITION[kind]
        if (
            periodic_limit + gate_limit + len(_schedule.SPECIAL_REASONS)
            != sample_limit
        ):
            raise ValueError("per-reason sample quota disagrees with total sample bound")
        if (
            sample_limit > _quota.MAX_SAMPLES
            or event_limit > _quota.MAX_ALLOCATED_EVENTS
        ):
            raise ValueError("binding quota bounds disagree with verified ceilings")
        canonical = f"{kind}|{ordinal:03d}|{manifest}|{record_sha}".encode("ascii")
        self._server = server
        self._binding = binding  # type: ignore[assignment]
        self._deadline = deadline_value
        self._event_binding = hashlib.sha256(
            _EVENT_BINDING_DOMAIN + canonical
        ).hexdigest()
        self._sample_limit = sample_limit
        self._event_limit = event_limit
        self._sample_byte_limit = sample_limit * _sample.MAX_SAMPLE_BYTES
        self._event_byte_limit = event_limit * _quota.MAX_EVENT_BYTES
        self._periodic_limit = periodic_limit
        self._gate_limit = gate_limit
        self._periodic_used = 0
        self._gate_used = 0
        self._special_used: set[str] = set()
        self._bounds = _EventBounds(positions, sample_limit)
        self._event_state = _events._State()
        self._owner_thread = threading.get_ident()
        self._busy = False
        self._faulted = False
        self._closed = False
        self._next_sequence = 1
        self._outstanding: _Outstanding | None = None
        self._sample_count = 0
        self._sample_bytes = 0
        self._sample_head: str | None = None
        self._last_sample_end: float | None = None
        self._event_count = 0
        self._event_bytes = 0
        self._event_head: str | None = None

    # ------------------------------------------------------------------
    # Internal guards and helpers
    # ------------------------------------------------------------------

    def _enter_call(self) -> None:
        if self._faulted:
            raise OSError("observer owner exchange faulted")
        if self._closed:
            raise OSError("observer owner exchange closed")
        if threading.get_ident() != self._owner_thread:
            self._faulted = True
            raise OSError("observer owner wrong thread")
        if self._busy:
            self._faulted = True
            raise OSError("observer owner reentrant call")

    def _ensure_not_faulted(self) -> None:
        if self._faulted:
            raise OSError("observer owner exchange faulted")

    def _check_deadline(self, cutoff: float) -> None:
        if not (time.monotonic() < cutoff):
            raise OSError("observer owner deadline expired")

    def _check_sample_category(self, reason: str) -> None:
        if reason == "periodic":
            if self._periodic_used >= self._periodic_limit:
                raise OSError("observer owner sample quota exceeded")
        elif reason == "gate":
            if self._gate_used >= self._gate_limit:
                raise OSError("observer owner sample quota exceeded")
        elif reason in _schedule.SPECIAL_REASONS:
            if reason in self._special_used:
                raise OSError("observer owner sample quota exceeded")
        else:
            raise OSError("observer owner invalid sample reason")

    def _validate_wire_request(
        self,
        wire: object,
        *,
        operation: str,
        payload: bytes,
        cutoff: float,
        expected_sequence: int,
    ) -> None:
        try:
            sequence = wire.sequence  # type: ignore[attr-defined]
            wire_operation = wire.operation  # type: ignore[attr-defined]
            deadline = wire.deadline  # type: ignore[attr-defined]
            wire_payload = wire.payload  # type: ignore[attr-defined]
        except AttributeError:
            raise OSError("observer owner invalid wire request") from None
        if (
            type(sequence) is not int
            or sequence != expected_sequence
            or not (1 <= sequence <= _MAX_SEQUENCE)
            or type(wire_operation) is not str
            or wire_operation != operation
            or type(deadline) not in (int, float)
            or type(deadline) is bool
        ):
            raise OSError("observer owner wire request mismatch")
        try:
            deadline_float = float(deadline)
        except OverflowError:
            raise OSError("observer owner wire request mismatch") from None
        if (
            not math.isfinite(deadline_float)
            or deadline_float <= 0.0
            or struct.pack("!d", deadline_float) != struct.pack("!d", cutoff)
        ):
            raise OSError("observer owner wire request deadline mismatch")
        if type(wire_payload) is not bytes or wire_payload != payload:
            raise OSError("observer owner wire request payload mismatch")

    def _send_offer(
        self,
        operation: str,
        payload: bytes,
        cutoff: float,
        detail: object,
    ) -> None:
        self._check_deadline(cutoff)
        self._ensure_not_faulted()
        wire = self._server.offer(operation, payload, cutoff)
        self._check_deadline(cutoff)
        self._ensure_not_faulted()
        self._validate_wire_request(
            wire,
            operation=operation,
            payload=payload,
            cutoff=cutoff,
            expected_sequence=self._next_sequence,
        )
        self._check_deadline(cutoff)
        self._ensure_not_faulted()
        self._outstanding = _Outstanding(
            operation=operation,
            wire_request=wire,
            cutoff=cutoff,
            detail=detail,
        )
        self._next_sequence += 1

    def _validate_reply_envelope(self, reply: object, pending: _Outstanding) -> bytes:
        if reply is None:
            raise OSError("observer owner invalid observer reply")
        try:
            request = reply.request  # type: ignore[attr-defined]
            payload = reply.payload  # type: ignore[attr-defined]
        except AttributeError:
            raise OSError("observer owner invalid observer reply") from None
        if request is not pending.wire_request:
            raise OSError("observer owner reply request mismatch")
        if (
            type(payload) is not bytes
            or len(payload) > _observer_channel.MAX_PAYLOAD
        ):
            raise OSError("observer owner invalid observer reply payload")
        return payload

    # ------------------------------------------------------------------
    # Typed offers
    # ------------------------------------------------------------------

    def offer_sample(
        self,
        request: object,
        *,
        collection_start: object,
        invocation: object = None,
        invocation_failure: object = None,
        observer: object = None,
        observer_failure: object = None,
        owner: object = None,
        owner_failure: object = None,
    ) -> None:
        try:
            self._enter_call()
            self._busy = True
            try:
                if self._outstanding is not None:
                    raise OSError("observer owner exchange already outstanding")
                if type(request) is not _schedule.SampleRequest:
                    raise OSError("observer owner invalid sample request")
                self._check_deadline(self._deadline)
                if (
                    request.kind != self._binding.kind
                    or request.ordinal != self._binding.ordinal
                ):
                    raise OSError("observer owner sample request scope mismatch")
                if request.sequence != self._sample_count + 1:
                    raise OSError("observer owner sample sequence mismatch")
                if (
                    request.sequence > self._sample_limit
                    or self._sample_count >= self._sample_limit
                ):
                    raise OSError("observer owner sample quota exceeded")
                self._check_sample_category(request.reason)
                if "start" not in self._event_state.markers:
                    raise OSError("observer owner sample requires verified start")
                if self._event_state.closed:
                    raise OSError("observer owner sample after closure")
                start = _observer._finite_number(collection_start, "collection_start")
                cutoff = min(self._deadline, request.deadline)
                if request.issued_at > start:
                    raise OSError("observer owner sample precedes issue")
                if not (start < cutoff):
                    raise OSError("observer owner sample deadline expired")
                now = time.monotonic()
                if not (now < cutoff):
                    raise OSError("observer owner deadline expired")
                if start > now:
                    raise OSError("observer owner sample collection start in future")
                if self._last_sample_end is not None and start < self._last_sample_end:
                    raise OSError("observer owner sample time order invalid")
                classification = _observer._classification(
                    host_present=False,
                    invocation=invocation,
                    invocation_failure=invocation_failure,
                    observer=observer,
                    observer_failure=observer_failure,
                    owner=owner,
                    owner_failure=owner_failure,
                )
                placeholder = _sample.ResourceSample(
                    kind=self._binding.kind,
                    ordinal=self._binding.ordinal,
                    manifest_sha256=self._binding.manifest_sha256,
                    slot_sha256=self._binding.record_sha256,
                    sequence=request.sequence,
                    reason=request.reason,
                    classification=classification,
                    request=request.request,
                    collection_start=float(start),
                    collection_end=float(start),
                    previous_sha256=self._sample_head,
                    host=None,
                    host_failure="unavailable",
                    invocation=invocation,
                    invocation_failure=invocation_failure,
                    observer=observer,
                    observer_failure=observer_failure,
                    owner=owner,
                    owner_failure=owner_failure,
                )
                payload = _observer.encode_sample_request(placeholder)
                if self._sample_bytes + len(payload) > self._sample_byte_limit:
                    raise OSError("observer owner sample quota exceeded")
                self._check_deadline(cutoff)
                self._ensure_not_faulted()
                detail = _PendingSample(
                    request=request,
                    collection_start=float(start),
                    invocation=invocation,
                    invocation_failure=invocation_failure,
                    observer=observer,
                    observer_failure=observer_failure,
                    owner=owner,
                    owner_failure=owner_failure,
                )
                self._send_offer("sample", payload, cutoff, detail)
                return None
            finally:
                self._busy = False
        except BaseException as exc:
            self._faulted = True
            if _is_fatal(exc) or isinstance(exc, OSError):
                raise
            raise OSError("observer owner sample offer failed") from exc

    def offer_event(
        self,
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
    ) -> None:
        try:
            self._enter_call()
            self._busy = True
            try:
                if self._outstanding is not None:
                    raise OSError("observer owner exchange already outstanding")
                cutoff = self._deadline
                self._check_deadline(cutoff)
                try:
                    raw_payload = _observer.encode_event_request(
                        record_type,
                        time=time,
                        event=event,
                        channel_sequence=channel_sequence,
                        position=position,
                        sample_sequence=sample_sequence,
                        deadline=deadline,
                        disposition=disposition,
                        fault=fault,
                    )
                    request = _observer.decode_event_request(raw_payload)
                except BaseException as exc:
                    if _is_fatal(exc) or isinstance(exc, OSError):
                        raise
                    raise OSError("observer owner invalid event request") from exc
                if request.record_type == "gate_disposition":
                    code = request.disposition
                elif request.record_type == "fault":
                    code = request.fault
                else:
                    code = None
                next_state = self._event_state.clone()
                try:
                    _events._advance(
                        next_state,
                        ordinal=self._event_count,
                        record_type=request.record_type,
                        time_value=request.time,
                        event=request.event,
                        channel_sequence=request.channel_sequence,
                        position=request.position,
                        sample_sequence=request.sample_sequence,
                        deadline=request.deadline,
                        code=code,
                        allowance=self._bounds,
                    )
                except BaseException as exc:
                    if _is_fatal(exc) or isinstance(exc, OSError):
                        raise
                    raise OSError("observer owner invalid event order") from exc
                if self._event_count >= self._event_limit:
                    raise OSError("observer owner event quota exceeded")
                if self._event_bytes + _events.EVENT_RECORD_BYTES > self._event_byte_limit:
                    raise OSError("observer owner event quota exceeded")
                previous = (
                    self._event_head
                    if self._event_head is not None
                    else _events._ZERO_HASH.hex()
                )
                detail = _PendingEvent(
                    request=request,
                    code=code,
                    ordinal=self._event_count,
                    previous_hash=previous,
                    next_state=next_state,
                )
                self._check_deadline(cutoff)
                self._ensure_not_faulted()
                self._send_offer("event", raw_payload, cutoff, detail)
                return None
            finally:
                self._busy = False
        except BaseException as exc:
            self._faulted = True
            if _is_fatal(exc) or isinstance(exc, OSError):
                raise
            raise OSError("observer owner event offer failed") from exc

    def offer_close(self) -> None:
        try:
            self._enter_call()
            self._busy = True
            try:
                if self._outstanding is not None:
                    raise OSError("observer owner exchange already outstanding")
                if not self._event_state.closed:
                    raise OSError("observer owner close requires verified closure")
                cutoff = self._deadline
                self._check_deadline(cutoff)
                payload = _observer.encode_close_request()
                self._check_deadline(cutoff)
                self._ensure_not_faulted()
                self._send_offer("close", payload, cutoff, None)
                return None
            finally:
                self._busy = False
        except BaseException as exc:
            self._faulted = True
            if _is_fatal(exc) or isinstance(exc, OSError):
                raise
            raise OSError("observer owner close offer failed") from exc

    # ------------------------------------------------------------------
    # Validation of returned replies
    # ------------------------------------------------------------------

    def _validate_sample_reply(
        self, payload: bytes, pending: _Outstanding
    ) -> tuple[OwnerSampleResult, float]:
        detail: _PendingSample = pending.detail
        try:
            sample = _sample.decode_sample(
                payload,
                expected_kind=self._binding.kind,
                expected_ordinal=self._binding.ordinal,
                expected_manifest_sha256=self._binding.manifest_sha256,
                expected_slot_sha256=self._binding.record_sha256,
                expected_sequence=detail.request.sequence,
                expected_previous_sha256=self._sample_head,
            )
        except BaseException as exc:
            if _is_fatal(exc) or isinstance(exc, OSError):
                raise
            raise OSError("observer owner invalid sample reply") from exc
        if (
            sample.reason != detail.request.reason
            or sample.request != detail.request.request
        ):
            raise OSError("observer owner sample reply reason mismatch")
        try:
            _observer._validate_sample_scope(sample)
        except BaseException as exc:
            if _is_fatal(exc):
                raise
            raise OSError("observer owner invalid sample reply scope") from exc
        if sample.collection_start != detail.collection_start:
            raise OSError("observer owner sample reply start mismatch")
        if (
            sample.host is None
            and sample.host_failure == "unavailable"
            and sample.collection_end == sample.collection_start
        ):
            raise OSError("observer owner sample reply repeated placeholder")
        if (
            sample.invocation != detail.invocation
            or sample.invocation_failure != detail.invocation_failure
            or sample.observer != detail.observer
            or sample.observer_failure != detail.observer_failure
            or sample.owner != detail.owner
            or sample.owner_failure != detail.owner_failure
        ):
            raise OSError("observer owner sample reply modified submitted component")
        expected_classification = _observer._classification(
            host_present=sample.host is not None,
            invocation=sample.invocation,
            invocation_failure=sample.invocation_failure,
            observer=sample.observer,
            observer_failure=sample.observer_failure,
            owner=sample.owner,
            owner_failure=sample.owner_failure,
        )
        if sample.classification != expected_classification:
            raise OSError("observer owner sample classification mismatch")
        decision = time.monotonic()
        if not (decision < pending.cutoff):
            raise OSError("observer owner deadline expired")
        if sample.collection_end > decision:
            raise OSError("observer owner sample ended after decision")
        next_count = self._sample_count + 1
        next_bytes = self._sample_bytes + len(payload)
        if (
            next_count > self._sample_limit
            or next_bytes > self._sample_byte_limit
        ):
            raise OSError("observer owner sample quota exceeded")
        result = OwnerSampleResult(
            request=detail.request,
            sample=sample,
            payload=payload,
        )
        return result, sample.collection_end

    def _validate_event_reply(
        self, payload: bytes, pending: _Outstanding
    ) -> tuple[OwnerEventResult, str]:
        detail: _PendingEvent = pending.detail
        try:
            ack = _observer.decode_event_ack(payload)
        except BaseException as exc:
            if _is_fatal(exc) or isinstance(exc, OSError):
                raise
            raise OSError("observer owner invalid event acknowledgement") from exc
        request = detail.request
        if (
            ack.binding != self._event_binding
            or ack.ordinal != detail.ordinal
            or ack.previous_hash != detail.previous_hash
            or ack.record_type != request.record_type
            or ack.event != request.event
            or ack.channel_sequence != request.channel_sequence
            or ack.position != request.position
            or ack.sample_sequence != request.sample_sequence
            or ack.deadline != request.deadline
            or ack.code != detail.code
            or ack.time != request.time
        ):
            raise OSError("observer owner event acknowledgement mismatch")
        try:
            raw = _events._encode_raw(
                ordinal=detail.ordinal,
                binding=bytes.fromhex(self._event_binding),
                previous_hash=bytes.fromhex(detail.previous_hash),
                record_type=request.record_type,
                time_value=request.time,
                event=request.event,
                channel_sequence=request.channel_sequence,
                position=request.position,
                sample_sequence=request.sample_sequence,
                deadline=request.deadline,
                code=detail.code,
            )
        except BaseException as exc:
            if _is_fatal(exc):
                raise
            raise OSError("observer owner event hash recompute failed") from exc
        if raw[-32:].hex() != ack.current_hash:
            raise OSError("observer owner event acknowledgement hash mismatch")
        next_count = self._event_count + 1
        next_bytes = self._event_bytes + _events.EVENT_RECORD_BYTES
        if next_count > self._event_limit or next_bytes > self._event_byte_limit:
            raise OSError("observer owner event quota exceeded")
        result = OwnerEventResult(record=ack, payload=payload)
        return result, ack.current_hash

    def _verify_close_summary(self, summary: object) -> None:
        if type(summary) is not _observer.CloseSummary:
            raise OSError("observer owner invalid close summary")
        expected = (
            ("kind", summary.kind, self._binding.kind),
            ("ordinal", summary.ordinal, self._binding.ordinal),
            ("manifest_sha256", summary.manifest_sha256, self._binding.manifest_sha256),
            ("slot_sha256", summary.slot_sha256, self._binding.record_sha256),
            ("event_binding", summary.event_binding, self._event_binding),
            ("sample_count", summary.sample_count, self._sample_count),
            ("sample_bytes", summary.sample_bytes, self._sample_bytes),
            ("sample_head", summary.sample_head, self._sample_head),
            ("sample_charged_slots", summary.sample_charged_slots, self._sample_count),
            ("sample_charged_bytes", summary.sample_charged_bytes, self._sample_bytes),
            ("event_count", summary.event_count, self._event_count),
            ("event_bytes", summary.event_bytes, self._event_bytes),
            ("event_head", summary.event_head, self._event_head),
            ("event_charged_slots", summary.event_charged_slots, self._event_count),
            ("event_charged_bytes", summary.event_charged_bytes, self._event_bytes),
        )
        for _field, actual, wanted in expected:
            if type(actual) is not type(wanted) or actual != wanted:
                raise OSError("observer owner close summary mismatch")

    def _validate_close_reply(
        self, payload: bytes
    ) -> OwnerCloseResult:
        try:
            summary = _observer.decode_close_reply(payload)
        except BaseException as exc:
            if _is_fatal(exc) or isinstance(exc, OSError):
                raise
            raise OSError("observer owner invalid close reply") from exc
        self._verify_close_summary(summary)
        return OwnerCloseResult(summary=summary, payload=payload)

    # ------------------------------------------------------------------
    # Nonblocking reply poll
    # ------------------------------------------------------------------

    def poll(self) -> OwnerSampleResult | OwnerEventResult | OwnerCloseResult | None:
        try:
            self._enter_call()
            self._busy = True
            try:
                pending = self._outstanding
                if pending is None:
                    raise OSError("observer owner no outstanding exchange")
                self._check_deadline(pending.cutoff)
                self._ensure_not_faulted()
                reply = self._server.poll_reply()
                self._check_deadline(pending.cutoff)
                self._ensure_not_faulted()
                if reply is None:
                    return None
                payload = self._validate_reply_envelope(reply, pending)
                if pending.operation == "sample":
                    result, last_end = self._validate_sample_reply(payload, pending)
                    self._check_deadline(pending.cutoff)
                    self._ensure_not_faulted()
                    self._outstanding = None
                    self._sample_count += 1
                    self._sample_bytes += len(payload)
                    self._sample_head = payload[-32:].hex()
                    self._last_sample_end = last_end
                    reason = pending.detail.request.reason
                    if reason == "periodic":
                        self._periodic_used += 1
                    elif reason == "gate":
                        self._gate_used += 1
                    else:
                        self._special_used.add(reason)
                    return result
                if pending.operation == "event":
                    result, current_hash = self._validate_event_reply(payload, pending)
                    self._check_deadline(pending.cutoff)
                    self._ensure_not_faulted()
                    self._outstanding = None
                    self._event_count += 1
                    self._event_bytes += _events.EVENT_RECORD_BYTES
                    self._event_head = current_hash
                    self._event_state = pending.detail.next_state
                    return result
                if pending.operation == "close":
                    result = self._validate_close_reply(payload)
                    self._check_deadline(pending.cutoff)
                    self._ensure_not_faulted()
                    self._outstanding = None
                    self._closed = True
                    return result
                raise OSError("observer owner invalid outstanding operation")
            finally:
                self._busy = False
        except BaseException as exc:
            self._faulted = True
            if _is_fatal(exc) or isinstance(exc, OSError):
                raise
            raise OSError("observer owner poll failed") from exc
