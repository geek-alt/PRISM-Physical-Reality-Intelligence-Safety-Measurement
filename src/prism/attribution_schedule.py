"""PRISM-TASK-0049 deterministic observer sampling schedule and correlation.

Pure timing and correlation state machine for the owner. The caller supplies every
shared monotonic timestamp as a finite float (or built-in number) and supplies
already-verified PRISM-TASK-0040 AdmissionTicket objects. No clock is read, no I/O
is performed, no process is started and no production setting or threshold lives
here: freshness_timeout, heartbeat_timeout and owner_deadline are required budget
arguments.

The attempt owns at most one outstanding sample. Each issued request is an
immutable SampleRequest tied to the attempt (kind and zero-based ordinal in
0..63 reference or 0..127 action), reason, contiguous one-based sample sequence,
optional 0047 RequestCorrelation, issue time and exclusive deadline. A request's deadline is the minimum of the applicable absolute
ticket/owner deadline and the heartbeat expiry at issue. Serial completion
requires the exact outstanding (sequence, reason, request) identity, a collection
that begins no earlier than issue and ends by the decision time, and a decision
strictly before the exclusive cutoff. The completion cutoff is the minimum of the
applicable absolute ticket/owner deadline, freshness from the measured collection
start, the independent heartbeat expiry and the frozen request deadline; later
heartbeats never extend a frozen request deadline.

Watchdog ticket sequence 1 is the suspended release: its sample reason is
suspended_release and its wire request is null. Later tickets map to the exact
0047 RequestCorrelation(sequence=ticket.sequence - 1, event=ticket.stage),
including finish. Opaque ticket tokens are never copied into a request identity or
returned to a wire. The full D106 stage grammar remains in the watchdog; this
module checks only offer contiguity, expected kind, stage membership and exact
outstanding identity.

Sample reasons are D108 periodic, gate and the six distinct once-per-attempt
special slots (prelaunch, suspended_release, finish, drain, fault, closeout).
Independent per-attempt ceilings are periodic <= 81 + positions * (160 reference,
640 action), gates <= positions * (5 reference, 27 action), and one per special
reason. Each category is denied before issue and never borrows another category.
Periodic ticks are anchored to attempt_start + 0.5 s * k (k >= 1), enforce at
least 0.5 s between periodic requests, never accumulate skipped credits and never
borrow or replace gate slots. Periods and gates are separate counters. Per-attempt
sample quantity is checked against the verified AttemptAllowance bounds without
calling any writer charge method.

Failures latch for normal activity. failure_report() remains available as a
bounded immutable snapshot without granting authority. health() is a pure timing
poll and freshness_cutoff is the explicit exclusive cutoff for subsequent
grant-time freshness rechecks. Neither is resource eligibility, authenticated
binding, durable writing, execution authority or release.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from prism.attribution_quota import (
    ACTION_POSITION_EVENT_SLOTS,
    ACTION_POSITION_SAMPLE_SLOTS,
    ATTEMPT_EVENT_SLOTS,
    ATTEMPT_SAMPLE_SLOTS,
    MAX_ACTION_ATTEMPTS,
    MAX_ALLOCATED_EVENTS,
    MAX_POSITIONS,
    MAX_REFERENCE_ATTEMPTS,
    MAX_SAMPLES,
    REFERENCE_POSITION_EVENT_SLOTS,
    REFERENCE_POSITION_SAMPLE_SLOTS,
    AttemptAllowance,
)
from prism.attribution_sample import (
    MAX_SEQUENCE,
    REASONS,
    REQUEST_EVENTS,
    RequestCorrelation,
)
from prism.attribution_watchdog import AdmissionTicket

__all__ = (
    "CompletedSample",
    "FAULT_CLASSIFICATIONS",
    "FailureReport",
    "HealthStatus",
    "PERIODIC_STEP_S",
    "SAMPLE_REASONS",
    "SPECIAL_REASONS",
    "SampleRequest",
    "SampleSchedule",
    "ScheduleFault",
)

PERIODIC_STEP_S = 0.5
PERIODIC_BASE = 81
_PERIODIC_PER_POSITION = {"reference": 160, "action": 640}
_GATE_PER_POSITION = {"reference": 5, "action": 27}
SAMPLE_REASONS = REASONS
SPECIAL_REASONS = (
    "prelaunch",
    "suspended_release",
    "finish",
    "drain",
    "fault",
    "closeout",
)
_SPECIAL_INPUT_REASONS = ("prelaunch", "drain", "fault", "closeout")
_KINDS = ("reference", "action")
_FAULT_CLASSIFICATIONS = (
    "schedule_faulted",
    "invalid_time",
    "invalid_argument",
    "time_regression",
    "heartbeat_expired",
    "owner_deadline_expired",
    "deadline_expired",
    "request_outstanding",
    "request_not_due",
    "quota_denied",
    "duplicate_slot",
    "invalid_order",
    "ticket_invalid",
    "ticket_kind",
    "ticket_sequence",
    "ticket_after_finish",
    "no_outstanding",
    "sample_mismatch",
    "failed_collection",
    "collection_before_issue",
    "collection_after_decision",
    "evidence_regression",
    "stale_evidence",
)
FAULT_CLASSIFICATIONS = _FAULT_CLASSIFICATIONS
_FAULT_SET = frozenset(_FAULT_CLASSIFICATIONS)
_MAX_ORDINAL = {
    "reference": MAX_REFERENCE_ATTEMPTS - 1,
    "action": MAX_ACTION_ATTEMPTS - 1,
}

if set(SPECIAL_REASONS) | {"periodic", "gate"} != set(SAMPLE_REASONS):
    raise RuntimeError("sample reason sets disagree with 0047 codec")


class ScheduleFault(OSError):
    """Bounded schedule fault carrying a fixed classification and cutoff."""

    def __init__(
        self,
        classification: str,
        *,
        cutoff: float | None = None,
        detected: float | None = None,
    ) -> None:
        super().__init__(f"observer schedule: {classification}")
        self.classification = classification
        self.cutoff = cutoff
        self.detected = detected


def _exact_str(value: Any, label: str, choices: tuple[str, ...]) -> str:
    if type(value) is not str:
        raise TypeError(f"{label} must be a built-in str")
    if value not in choices:
        raise ValueError(f"{label} is not a known code")
    return value


def _exact_int(value: Any, label: str, low: int, high: int | None) -> int:
    if type(value) is not int:
        raise TypeError(f"{label} must be a built-in int")
    if value < low or (high is not None and value > high):
        raise ValueError(f"{label} is out of range")
    return value


def _positive_number(value: Any, label: str) -> float:
    if type(value) not in (int, float):
        raise TypeError(f"{label} must be a built-in number")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{label} must be finite") from None
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{label} must be finite and positive")
    return result


def _time(value: Any, label: str) -> float:
    """Strict built-in float time for immutable records and result values."""
    if type(value) is not float:
        raise TypeError(f"{label} must be a built-in float")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{label} must be finite and nonnegative")
    if value == 0.0 and math.copysign(1.0, value) < 0.0:
        raise ValueError(f"{label} must not be negative zero")
    return value


def _input_time(value: Any, label: str) -> float:
    """Validate a caller-supplied shared monotonic timestamp without latching."""
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a built-in number")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{label} must be finite") from None
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{label} must be finite and nonnegative")
    if result == 0.0 and math.copysign(1.0, result) < 0.0:
        raise ValueError(f"{label} must not be negative zero")
    return result


@dataclass(frozen=True, slots=True)
class SampleRequest:
    """Immutable per-sample request identity; never contains ticket tokens."""

    kind: str
    ordinal: int
    reason: str
    sequence: int
    request: RequestCorrelation | None
    issued_at: float
    deadline: float

    def __post_init__(self) -> None:
        _exact_str(self.kind, "kind", _KINDS)
        _exact_int(self.ordinal, "ordinal", 0, _MAX_ORDINAL[self.kind])
        _exact_str(self.reason, "reason", SAMPLE_REASONS)
        _exact_int(self.sequence, "sequence", 1, MAX_SEQUENCE)
        if self.request is not None and type(self.request) is not RequestCorrelation:
            raise TypeError("request must be an exact RequestCorrelation or None")
        _time(self.issued_at, "issued_at")
        _time(self.deadline, "deadline")
        if self.deadline <= self.issued_at:
            raise ValueError("deadline must be later than issue time")


@dataclass(frozen=True, slots=True)
class CompletedSample:
    """Immutable timing result for one successful serial sample completion.

    This result is timing evidence only. It says nothing about resource
    eligibility, authenticated binding, durable writing, execution or release.
    """

    request: SampleRequest
    collection_start: float
    collection_end: float
    decided_at: float
    freshness_cutoff: float

    def __post_init__(self) -> None:
        if type(self.request) is not SampleRequest:
            raise TypeError("request must be an exact SampleRequest")
        _time(self.collection_start, "collection_start")
        _time(self.collection_end, "collection_end")
        _time(self.decided_at, "decided_at")
        _time(self.freshness_cutoff, "freshness_cutoff")
        if self.collection_start < self.request.issued_at:
            raise ValueError("collection started before issue")
        if self.collection_end < self.collection_start:
            raise ValueError("collection end precedes start")
        if self.collection_end > self.decided_at:
            raise ValueError("collection ended after decision")
        if self.freshness_cutoff <= self.collection_start:
            raise ValueError("freshness cutoff must follow measured start")
        if self.decided_at >= self.request.deadline:
            raise ValueError("decision is not before the request deadline")
        if self.decided_at >= self.freshness_cutoff:
            raise ValueError("decision is not before the freshness cutoff")


@dataclass(frozen=True, slots=True)
class HealthStatus:
    """Pure timing health poll result; grants no resource or execution authority."""

    healthy: bool
    classification: str | None
    cutoff: float | None
    freshness_cutoff: float | None
    heartbeat_cutoff: float
    owner_deadline: float
    outstanding: bool
    samples_issued: int
    samples_completed: int

    def __post_init__(self) -> None:
        if type(self.healthy) is not bool:
            raise TypeError("healthy must be a built-in bool")
        if self.classification is not None:
            _exact_str(self.classification, "classification", _FAULT_CLASSIFICATIONS)
        elif not self.healthy:
            raise ValueError("unhealthy status requires a classification")
        if self.healthy and self.classification is not None:
            raise ValueError("healthy status carries no classification")
        if self.cutoff is not None:
            _time(self.cutoff, "cutoff")
        if self.freshness_cutoff is not None:
            _time(self.freshness_cutoff, "freshness_cutoff")
        _time(self.heartbeat_cutoff, "heartbeat_cutoff")
        _time(self.owner_deadline, "owner_deadline")
        if type(self.outstanding) is not bool:
            raise TypeError("outstanding must be a built-in bool")
        _exact_int(self.samples_issued, "samples_issued", 0, None)
        _exact_int(self.samples_completed, "samples_completed", 0, None)
        if self.samples_completed > self.samples_issued:
            raise ValueError("completed count exceeds issued count")


@dataclass(frozen=True, slots=True)
class FailureReport:
    """Bounded immutable timing snapshot; carries no authority or free text."""

    classification: str | None
    detected_at: float | None
    cutoff: float | None
    owner_deadline: float
    heartbeat_cutoff: float
    freshness_cutoff: float | None
    samples_issued: int
    samples_completed: int
    periodic_count: int
    gate_count: int
    special_counts: tuple[int, ...]
    outstanding: bool

    def __post_init__(self) -> None:
        if self.classification is not None:
            _exact_str(self.classification, "classification", _FAULT_CLASSIFICATIONS)
        if self.detected_at is not None:
            _time(self.detected_at, "detected_at")
        if self.cutoff is not None:
            _time(self.cutoff, "cutoff")
        if self.classification is None and (
            self.detected_at is not None or self.cutoff is not None
        ):
            raise ValueError("healthy report carries no failure time or cutoff")
        _time(self.owner_deadline, "owner_deadline")
        _time(self.heartbeat_cutoff, "heartbeat_cutoff")
        if self.freshness_cutoff is not None:
            _time(self.freshness_cutoff, "freshness_cutoff")
        _exact_int(self.samples_issued, "samples_issued", 0, None)
        _exact_int(self.samples_completed, "samples_completed", 0, None)
        _exact_int(self.periodic_count, "periodic_count", 0, None)
        _exact_int(self.gate_count, "gate_count", 0, None)
        if type(self.special_counts) is not tuple or len(self.special_counts) != len(
            SPECIAL_REASONS
        ):
            raise TypeError("special_counts must be a 6-tuple of ints")
        for count in self.special_counts:
            _exact_int(count, "special slot count", 0, 1)
        if type(self.outstanding) is not bool:
            raise TypeError("outstanding must be a built-in bool")
        total = self.periodic_count + self.gate_count + sum(self.special_counts)
        if total != self.samples_issued:
            raise ValueError("slot counts do not sum to issued samples")
        if self.samples_completed > self.samples_issued:
            raise ValueError("completed count exceeds issued count")


class SampleSchedule:
    """Deterministic owner-side timing and correlation for one attempt."""

    __slots__ = (
        "_kind",
        "_ordinal",
        "_positions",
        "_attempt_start",
        "_owner_deadline",
        "_freshness_timeout",
        "_heartbeat_timeout",
        "_sample_limit",
        "_event_limit",
        "_periodic_limit",
        "_gate_limit",
        "_last_now",
        "_last_heartbeat",
        "_outstanding",
        "_outstanding_source",
        "_samples_issued",
        "_samples_completed",
        "_reason_counts",
        "_tickets_seen",
        "_finish_seen",
        "_next_periodic_index",
        "_last_periodic_at",
        "_freshness_cutoff",
        "_fault",
        "_fault_detected",
        "_fault_cutoff",
    )

    def __init__(
        self,
        *,
        kind: str,
        ordinal: int,
        positions: int,
        attempt_start: float,
        owner_deadline: float,
        freshness_timeout: float,
        heartbeat_timeout: float,
        allowance: AttemptAllowance,
    ) -> None:
        kind = _exact_str(kind, "kind", _KINDS)
        ordinal = _exact_int(ordinal, "ordinal", 0, _MAX_ORDINAL[kind])
        positions = _exact_int(positions, "positions", 0, MAX_POSITIONS)
        start = _input_time(attempt_start, "attempt_start")
        owner = _input_time(owner_deadline, "owner_deadline")
        if owner <= start:
            raise ValueError("owner_deadline must be later than attempt_start")
        freshness = _positive_number(freshness_timeout, "freshness_timeout")
        heartbeat = _positive_number(heartbeat_timeout, "heartbeat_timeout")
        if start + PERIODIC_STEP_S <= start:
            raise ValueError("attempt_start is too large for anchored cadence")
        if not math.isfinite(start + heartbeat) or not math.isfinite(start + freshness):
            raise ValueError("budget sum must remain finite")
        if type(allowance) is not AttemptAllowance:
            raise TypeError("allowance must be an exact AttemptAllowance")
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
        expected_samples = ATTEMPT_SAMPLE_SLOTS + positions * per_position_samples
        expected_events = ATTEMPT_EVENT_SLOTS + positions * per_position_events
        periodic_limit = PERIODIC_BASE + positions * _PERIODIC_PER_POSITION[kind]
        gate_limit = positions * _GATE_PER_POSITION[kind]
        if (
            periodic_limit + gate_limit + len(SPECIAL_REASONS)
            != expected_samples
        ):
            raise ValueError("category ceilings disagree with verified quota bounds")
        usage = allowance.usage()
        if (
            allowance.kind != kind
            or allowance.positions != positions
            or allowance.sample_limit != expected_samples
            or allowance.event_limit != expected_events
            or usage.kind != kind
            or usage.positions != positions
            or usage.sample_limit != expected_samples
            or usage.event_limit != expected_events
            or expected_samples > MAX_SAMPLES
            or expected_events > MAX_ALLOCATED_EVENTS
        ):
            raise ValueError("allowance bounds do not match verified per-attempt quota")
        self._kind = kind
        self._ordinal = ordinal
        self._positions = positions
        self._attempt_start = start
        self._owner_deadline = owner
        self._freshness_timeout = freshness
        self._heartbeat_timeout = heartbeat
        self._sample_limit = expected_samples
        self._event_limit = expected_events
        self._periodic_limit = periodic_limit
        self._gate_limit = gate_limit
        self._last_now = start
        self._last_heartbeat = start
        self._outstanding: SampleRequest | None = None
        self._outstanding_source: str | None = None
        self._samples_issued = 0
        self._samples_completed = 0
        self._reason_counts = {reason: 0 for reason in SAMPLE_REASONS}
        self._tickets_seen = 0
        self._finish_seen = False
        self._next_periodic_index = 1
        self._last_periodic_at: float | None = None
        self._freshness_cutoff: float | None = None
        self._fault: str | None = None
        self._fault_detected: float | None = None
        self._fault_cutoff: float | None = None

    # ------------------------------------------------------------------
    # Read-only accessors
    # ------------------------------------------------------------------

    @property
    def kind(self) -> str:
        return self._kind

    @property
    def ordinal(self) -> int:
        return self._ordinal

    @property
    def positions(self) -> int:
        return self._positions

    @property
    def owner_deadline(self) -> float:
        return self._owner_deadline

    @property
    def sample_limit(self) -> int:
        return self._sample_limit

    @property
    def event_limit(self) -> int:
        return self._event_limit

    @property
    def periodic_limit(self) -> int:
        return self._periodic_limit

    @property
    def gate_limit(self) -> int:
        return self._gate_limit

    @property
    def samples_issued(self) -> int:
        return self._samples_issued

    @property
    def samples_completed(self) -> int:
        return self._samples_completed

    @property
    def outstanding(self) -> SampleRequest | None:
        return self._outstanding

    @property
    def freshness_cutoff(self) -> float | None:
        """Exclusive cutoff for grant-time rechecks after the last success."""
        return self._freshness_cutoff

    @property
    def heartbeat_cutoff(self) -> float:
        return self._last_heartbeat + self._heartbeat_timeout

    @property
    def periodic_count(self) -> int:
        return self._reason_counts["periodic"]

    @property
    def gate_count(self) -> int:
        return self._reason_counts["gate"]

    @property
    def special_counts(self) -> tuple[int, ...]:
        return tuple(self._reason_counts[reason] for reason in SPECIAL_REASONS)

    @property
    def slot_counts(self) -> tuple[int, ...]:
        """Periodic, gate, then the six special slot counts in REASONS order."""
        return (
            self._reason_counts["periodic"],
            self._reason_counts["gate"],
            self.special_counts[0],
            self.special_counts[1],
            self.special_counts[2],
            self.special_counts[3],
            self.special_counts[4],
            self.special_counts[5],
        )

    @property
    def faulted(self) -> bool:
        return self._fault is not None

    @property
    def fault_classification(self) -> str | None:
        return self._fault

    # ------------------------------------------------------------------
    # Internal validation and fault latching
    # ------------------------------------------------------------------

    def _require_open(self) -> None:
        if self._fault is not None:
            raise ScheduleFault(
                "schedule_faulted",
                cutoff=self._fault_cutoff,
                detected=self._fault_detected,
            )

    def _fail(
        self,
        classification: str,
        *,
        now: float | None = None,
        cutoff: float | None = None,
    ) -> Any:
        if classification not in _FAULT_SET:
            raise AssertionError("classification must be bounded")
        if self._fault is None:
            self._fault = classification
            self._fault_detected = self._last_now if now is None else now
            self._fault_cutoff = cutoff
        raise ScheduleFault(
            classification,
            cutoff=cutoff,
            detected=self._fault_detected,
        )

    def _now(self, now: Any) -> float:
        try:
            value = _input_time(now, "now")
        except (TypeError, ValueError):
            self._fail("invalid_time")
        if value < self._attempt_start:
            self._fail("invalid_time", now=self._last_now)
        if value < self._last_now:
            self._fail("time_regression", now=self._last_now, cutoff=self._last_now)
        self._last_now = value
        return value

    def _expiry_candidates(self) -> list[tuple[float, str]]:
        candidates: list[tuple[float, str]] = [
            (self.heartbeat_cutoff, "heartbeat_expired"),
            (self._owner_deadline, "owner_deadline_expired"),
        ]
        if self._outstanding is not None:
            label = (
                "heartbeat_expired"
                if self._outstanding_source == "heartbeat"
                else "deadline_expired"
            )
            candidates.append((self._outstanding.deadline, label))
        return candidates

    def _check_expiry(self, value: float) -> None:
        candidates = self._expiry_candidates()
        expired = [(cutoff, label) for cutoff, label in candidates if value >= cutoff]
        if not expired:
            return
        cutoff = min(item[0] for item in expired)
        label = next(
            candidate_label
            for candidate_cutoff, candidate_label in candidates
            if candidate_cutoff == cutoff and value >= candidate_cutoff
        )
        self._fail(label, now=value, cutoff=cutoff)

    def _begin(self, now: Any) -> float:
        self._require_open()
        value = self._now(now)
        self._check_expiry(value)
        return value

    def _issue_at(
        self,
        value: float,
        reason: str,
        request: RequestCorrelation | None,
        ticket_deadline: float | None,
    ) -> SampleRequest:
        if self._outstanding is not None:
            self._fail("request_outstanding", now=value)
        if reason == "periodic" and self._reason_counts["periodic"] >= self._periodic_limit:
            self._fail("quota_denied", now=value)
        if reason == "gate" and self._reason_counts["gate"] >= self._gate_limit:
            self._fail("quota_denied", now=value)
        if self._samples_issued >= self._sample_limit:
            self._fail("quota_denied", now=value)
        if reason in SPECIAL_REASONS and self._reason_counts[reason] >= 1:
            self._fail("duplicate_slot", now=value)
        sequence = self._samples_issued + 1
        if sequence > MAX_SEQUENCE or sequence > self._sample_limit:
            self._fail("quota_denied", now=value)
        applicable = (
            self._owner_deadline
            if ticket_deadline is None
            else min(self._owner_deadline, ticket_deadline)
        )
        heartbeat_cutoff = self.heartbeat_cutoff
        deadline = min(applicable, heartbeat_cutoff)
        source = "heartbeat" if heartbeat_cutoff <= applicable else "deadline"
        if not math.isfinite(deadline):
            self._fail("invalid_argument", now=value)
        if value >= deadline:
            label = "heartbeat_expired" if source == "heartbeat" else "deadline_expired"
            self._fail(label, now=value, cutoff=deadline)
        record = SampleRequest(
            kind=self._kind,
            ordinal=self._ordinal,
            reason=reason,
            sequence=sequence,
            request=request,
            issued_at=float(value),
            deadline=float(deadline),
        )
        self._reason_counts[reason] += 1
        self._samples_issued = sequence
        self._outstanding = record
        self._outstanding_source = source
        return record

    # ------------------------------------------------------------------
    # Mutating schedule operations
    # ------------------------------------------------------------------

    def heartbeat(self, now: Any) -> None:
        """Record one trusted observer heartbeat strictly before expiry."""
        value = self._begin(now)
        self._last_heartbeat = value

    def issue_periodic(self, now: Any) -> SampleRequest:
        """Issue the one outstanding periodic sample for the current D108 tick."""
        value = self._begin(now)
        due = self._attempt_start + PERIODIC_STEP_S * self._next_periodic_index
        if value < due:
            self._fail("request_not_due", now=value, cutoff=due)
        if (
            self._last_periodic_at is not None
            and value - self._last_periodic_at < PERIODIC_STEP_S
        ):
            self._fail(
                "request_not_due",
                now=value,
                cutoff=self._last_periodic_at + PERIODIC_STEP_S,
            )
        record = self._issue_at(value, "periodic", None, None)
        elapsed_steps = math.floor((value - self._attempt_start) / PERIODIC_STEP_S)
        next_index = elapsed_steps + 1
        if next_index <= self._next_periodic_index:
            next_index = self._next_periodic_index + 1
        if self._attempt_start + PERIODIC_STEP_S * next_index < value + PERIODIC_STEP_S:
            next_index += 1
        self._next_periodic_index = next_index
        self._last_periodic_at = value
        return record

    def issue_special(self, now: Any, reason: str) -> SampleRequest:
        """Issue one non-ticket special slot: prelaunch, drain, fault or closeout."""
        value = self._begin(now)
        if type(reason) is not str or reason not in _SPECIAL_INPUT_REASONS:
            self._fail("invalid_argument", now=value)
        if reason == "prelaunch" and self._tickets_seen != 0:
            self._fail("invalid_order", now=value)
        if reason in ("drain", "closeout") and not self._finish_seen:
            self._fail("invalid_order", now=value)
        return self._issue_at(value, reason, None, None)

    def issue_ticket(self, now: Any, ticket: AdmissionTicket) -> SampleRequest:
        """Issue the sample correlated to one contiguous verified watchdog ticket."""
        value = self._begin(now)
        if type(ticket) is not AdmissionTicket:
            self._fail("ticket_invalid", now=value)
        if type(ticket.kind) is not str or ticket.kind != self._kind:
            self._fail("ticket_kind", now=value)
        if type(ticket.sequence) is not int:
            self._fail("ticket_invalid", now=value)
        if self._finish_seen:
            self._fail("ticket_after_finish", now=value)
        if ticket.sequence != self._tickets_seen + 1:
            self._fail("ticket_sequence", now=value)
        if type(ticket.stage) is not str:
            self._fail("ticket_invalid", now=value)
        if type(ticket.deadline) not in (int, float):
            self._fail("ticket_invalid", now=value)
        try:
            ticket_deadline = float(ticket.deadline)
        except OverflowError:
            self._fail("ticket_invalid", now=value)
        if not math.isfinite(ticket_deadline) or ticket_deadline <= 0.0:
            self._fail("ticket_invalid", now=value)
        if ticket.sequence == 1:
            if ticket.stage != "release":
                self._fail("ticket_invalid", now=value)
            reason = "suspended_release"
            request: RequestCorrelation | None = None
        else:
            if ticket.stage not in REQUEST_EVENTS:
                self._fail("ticket_invalid", now=value)
            try:
                request = RequestCorrelation(
                    sequence=ticket.sequence - 1,
                    event=ticket.stage,
                )
            except (TypeError, ValueError):
                self._fail("ticket_invalid", now=value)
            reason = "finish" if ticket.stage == "finish" else "gate"
        record = self._issue_at(value, reason, request, ticket_deadline)
        self._tickets_seen += 1
        if ticket.stage == "finish":
            self._finish_seen = True
        return record

    def complete(
        self,
        now: Any,
        *,
        sequence: int,
        reason: str,
        request: RequestCorrelation | None,
        collection_start: float,
        collection_end: float,
        collection_ok: bool,
    ) -> CompletedSample:
        """Complete the single outstanding sample serially with exact identity."""
        value = self._begin(now)
        current = self._outstanding
        if current is None:
            self._fail("no_outstanding", now=value)
        exact_request = request is None or type(request) is RequestCorrelation
        if (
            type(sequence) is not int
            or type(reason) is not str
            or not exact_request
            or sequence != current.sequence
            or reason != current.reason
            or request != current.request
        ):
            self._fail("sample_mismatch", now=value)
        if type(collection_ok) is not bool:
            self._fail("invalid_argument", now=value)
        if not collection_ok:
            self._fail("failed_collection", now=value)
        try:
            start = _input_time(collection_start, "collection_start")
            end = _input_time(collection_end, "collection_end")
        except (TypeError, ValueError):
            self._fail("invalid_argument", now=value)
        if end < start:
            self._fail("evidence_regression", now=value)
        if start < current.issued_at:
            self._fail("collection_before_issue", now=value)
        if end > value:
            self._fail("collection_after_decision", now=value)
        freshness_cutoff = start + self._freshness_timeout
        if not math.isfinite(freshness_cutoff):
            self._fail("invalid_argument", now=value)
        cutoff = min(current.deadline, freshness_cutoff)
        if value >= cutoff:
            if freshness_cutoff <= current.deadline and value >= freshness_cutoff:
                self._fail("stale_evidence", now=value, cutoff=freshness_cutoff)
            label = (
                "heartbeat_expired"
                if self._outstanding_source == "heartbeat"
                else "deadline_expired"
            )
            self._fail(label, now=value, cutoff=current.deadline)
        result = CompletedSample(
            request=current,
            collection_start=float(start),
            collection_end=float(end),
            decided_at=float(value),
            freshness_cutoff=float(freshness_cutoff),
        )
        self._outstanding = None
        self._outstanding_source = None
        self._samples_completed += 1
        self._freshness_cutoff = float(freshness_cutoff)
        return result

    # ------------------------------------------------------------------
    # Pure polls and bounded reporting
    # ------------------------------------------------------------------

    def health(self, now: Any) -> HealthStatus:
        """Pure timing poll; does not latch faults or advance the time baseline."""
        heartbeat_cutoff = self.heartbeat_cutoff
        freshness_cutoff = self._freshness_cutoff
        outstanding = self._outstanding is not None
        if self._fault is not None:
            return HealthStatus(
                healthy=False,
                classification=self._fault,
                cutoff=self._fault_cutoff,
                freshness_cutoff=freshness_cutoff,
                heartbeat_cutoff=heartbeat_cutoff,
                owner_deadline=self._owner_deadline,
                outstanding=outstanding,
                samples_issued=self._samples_issued,
                samples_completed=self._samples_completed,
            )
        try:
            value = _input_time(now, "now")
        except (TypeError, ValueError):
            return HealthStatus(
                healthy=False,
                classification="invalid_time",
                cutoff=None,
                freshness_cutoff=freshness_cutoff,
                heartbeat_cutoff=heartbeat_cutoff,
                owner_deadline=self._owner_deadline,
                outstanding=outstanding,
                samples_issued=self._samples_issued,
                samples_completed=self._samples_completed,
            )
        if value < self._attempt_start:
            classification = "invalid_time"
            cutoff = None
        elif value < self._last_now:
            classification = "time_regression"
            cutoff = self._last_now
        else:
            candidates = self._expiry_candidates()
            nearest = min(cutoff for cutoff, _ in candidates)
            expired = [
                (cutoff, label)
                for cutoff, label in candidates
                if value >= cutoff
            ]
            if expired:
                cutoff = min(item[0] for item in expired)
                classification = next(
                    label
                    for candidate_cutoff, label in candidates
                    if candidate_cutoff == cutoff and value >= candidate_cutoff
                )
            else:
                classification = None
                cutoff = nearest
        return HealthStatus(
            healthy=classification is None,
            classification=classification,
            cutoff=cutoff,
            freshness_cutoff=freshness_cutoff,
            heartbeat_cutoff=heartbeat_cutoff,
            owner_deadline=self._owner_deadline,
            outstanding=outstanding,
            samples_issued=self._samples_issued,
            samples_completed=self._samples_completed,
        )

    def failure_report(self) -> FailureReport:
        """Bounded immutable timing snapshot; grants no authority in any state."""
        return FailureReport(
            classification=self._fault,
            detected_at=self._fault_detected,
            cutoff=self._fault_cutoff,
            owner_deadline=self._owner_deadline,
            heartbeat_cutoff=self.heartbeat_cutoff,
            freshness_cutoff=self._freshness_cutoff,
            samples_issued=self._samples_issued,
            samples_completed=self._samples_completed,
            periodic_count=self._reason_counts["periodic"],
            gate_count=self._reason_counts["gate"],
            special_counts=self.special_counts,
            outstanding=self._outstanding is not None,
        )
