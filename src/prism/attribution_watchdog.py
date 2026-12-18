"""PRISM-TASK-0040 Part C: external stage watchdog and D106 deadlines.

Small standard-library-only owner loop around an already-entered PRISM-TASK-0039
JobOwner, one suspended trusted invocation and an unconnected PRISM-TASK-0040 Part B
ChannelServer. The caller owns those contexts and launches the invocation suspended
under the original absolute startup deadline. This module never creates, scans,
resets, reconnects or relaunches processes; it only uses the supplied job/server
operations and their held identities.

The deterministic WatchdogState below separates exact order, ceilings, exclusive
absolute cutoffs and failure classification from OS I/O. The Watchdog drives it with
time.monotonic(), bounded sleeps/native waits and asynchronous Part B polling. It has
no implicit automatic approval: every release/request stage requires an explicitly
supplied Admission implementation whose methods are trusted, synchronous and
nonblocking by contract:

    offer(ticket) -> None             called exactly once per pending stage
    healthy() -> bool                 checked continuously; anything but True stops
    poll(ticket) -> AdmissionGrant|None
                                      nonblocking readiness matching this exact ticket

An AdmissionGrant must carry the exact ticket object and its opaque token. Stale,
duplicate, malformed or delayed grants are rejected; a stalled producer simply leaves
poll at None and cannot extend any cutoff. The future observer/probe/evidence and
durable attempt-slot integration belongs to separate work.

No production data, simulator, inference, ledger, archive or command launch is touched.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from itertools import product
from typing import Any

__all__ = (
    "AdmissionGrant",
    "AdmissionTicket",
    "BLIND_POSITION_S",
    "BLIND_TRANSITION_S",
    "BUNDLE_POSITION_S",
    "BUNDLE_TRANSITION_S",
    "EXIT_S",
    "MAX_POSITIONS",
    "STARTUP_S",
    "WORKER_S",
    "Watchdog",
    "WatchdogFault",
    "WatchdogState",
    "WatchdogSummary",
)

STARTUP_S = 20.0
BLIND_POSITION_S = 70.0
BUNDLE_POSITION_S = 300.0
WORKER_S = 60.0
BLIND_TRANSITION_S = 10.0
BUNDLE_TRANSITION_S = 20.0
EXIT_S = 20.0
MAX_POSITIONS = 39
_POLL_S = 0.005

_EVENTS = (
    "position",
    "reconstruct",
    "worker_start",
    "worker_ready",
    "worker_return",
    "motion",
    "unit_exit",
    "finish",
)
_KINDS = ("action", "reference")

# D106/Part C: C in {R, RSAT, RSATM}, F = RSATM. Exact bounded action arm grammar.
_C_ARM = ("R", "RSAT", "RSATM")
_F_ARM = "RSATM"
_ACTION_STRINGS = frozenset(
    {
        *_C_ARM,
        *(_F_ARM + arm for arm in _C_ARM),
        *(
            _F_ARM + _F_ARM + "".join(arms)
            for count in (1, 2, 3)
            for arms in product(_C_ARM, repeat=count)
        ),
    }
)
_ACTION_PREFIXES = frozenset(
    {""} | {text[:index] for text in _ACTION_STRINGS for index in range(1, len(text) + 1)}
)
_BLIND_PREFIXES = frozenset({""} | {text[:index] for text in ("SAT",) for index in range(1, 4)})
_BLIND_FINAL = "SAT"
_EVENT_SYMBOL = {
    "reconstruct": "R",
    "worker_start": "S",
    "worker_ready": "A",
    "worker_return": "T",
    "motion": "M",
}


@dataclass(frozen=True, slots=True)
class AdmissionTicket:
    """Immutable stage offer handed once to the Admission implementation."""

    sequence: int
    stage: str
    kind: str
    position: int | None
    deadline: float
    token: object = field(repr=False)


@dataclass(frozen=True, slots=True)
class AdmissionGrant:
    """Matching readiness for one exact AdmissionTicket; owner checks identity."""

    ticket: AdmissionTicket
    token: object


class WatchdogFault(OSError):
    """Bounded global watchdog fault; carries a fixed classification and cutoff."""

    def __init__(self, classification: str, *, cutoff: float | None = None) -> None:
        super().__init__(f"watchdog fault: {classification}")
        self.classification = classification
        self.cutoff = cutoff


@dataclass(frozen=True, slots=True)
class WatchdogSummary:
    """Small immutable completion/failure summary; no payloads or diagnostics text."""

    kind: str
    positions_expected: int
    positions_completed: int
    events_approved: int
    admission_offers: int
    clean: bool
    classification: str
    startup_deadline: float
    finish_wire_deadline: float | None
    exit_started: float | None
    exit_deadline: float | None
    fault_cutoff: float | None
    fault_detected: float | None
    cleanup_completed: float | None
    termination_lag_s: float | None
    exit_baseline_total_processes: int | None
    exit_max_total_processes: int
    exit_samples: int
    exit_transient_samples: int
    exit_peak_members: int


@dataclass(frozen=True, slots=True)
class _Pending:
    sequence: int
    event: str
    kind: str
    deadline: float
    position: int | None
    ticket: AdmissionTicket


def _finite_number(value: object, what: str) -> float:
    if type(value) not in (int, float):
        raise TypeError(f"{what} must be a finite number")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{what} must be finite") from None
    if not math.isfinite(result):
        raise ValueError(f"{what} must be finite")
    return result


def _safe_add_note(exc: BaseException, text: str) -> None:
    try:
        exc.add_note(text)
    except Exception:
        pass


def _safe_monotonic() -> float | None:
    try:
        return time.monotonic()
    except BaseException:
        return None


class WatchdogState:
    """Deterministic order and exclusive-deadline state; all times supplied by caller."""

    __slots__ = (
        "_kind",
        "_positions",
        "_attempt_start",
        "_startup_deadline",
        "_released",
        "_release_started",
        "_phase",
        "_gate_deadline",
        "_gate_source",
        "_position_deadline",
        "_worker_deadline",
        "_stream_prefix",
        "_positions_completed",
        "_events_approved",
        "_next_wire_sequence",
        "_ticket_sequence",
        "_finish_wire_deadline",
        "_exit_started",
        "_exit_deadline",
        "_completed_at",
        "_pending",
        "_fault",
        "_fault_cutoff",
        "_fault_detected",
        "_last_now",
    )

    def __init__(
        self,
        *,
        kind: str,
        positions: int,
        attempt_start: float,
        closure_only: bool = False,
    ) -> None:
        if type(kind) is not str or kind not in _KINDS:
            raise ValueError("kind must be 'action' or 'reference'")
        if type(positions) is not int or not (0 <= positions <= MAX_POSITIONS):
            raise ValueError("positions must be a built-in int in 0..39")
        if type(closure_only) is not bool:
            raise TypeError("closure_only must be a built-in bool")
        if positions == 0 and not closure_only:
            raise ValueError("zero positions requires explicit closure authorization")
        if closure_only and positions != 0:
            raise ValueError("closure authorization requires zero positions")
        start = _finite_number(attempt_start, "attempt_start")
        startup = start + STARTUP_S
        if not math.isfinite(startup):
            raise ValueError("startup deadline must be finite")
        self._kind = kind
        self._positions = positions
        self._attempt_start = start
        self._startup_deadline = startup
        self._released = False
        self._release_started = False
        self._phase = "startup"
        self._gate_deadline: float | None = startup
        self._gate_source: str | None = "startup"
        self._position_deadline: float | None = None
        self._worker_deadline: float | None = None
        self._stream_prefix = ""
        self._positions_completed = 0
        self._events_approved = 0
        self._next_wire_sequence = 1
        self._ticket_sequence = 0
        self._finish_wire_deadline: float | None = None
        self._exit_started: float | None = None
        self._exit_deadline: float | None = None
        self._completed_at: float | None = None
        self._pending: _Pending | None = None
        self._fault: str | None = None
        self._fault_cutoff: float | None = None
        self._fault_detected: float | None = None
        self._last_now: float | None = None

    @property
    def kind(self) -> str:
        return self._kind

    @property
    def positions(self) -> int:
        return self._positions

    @property
    def attempt_start(self) -> float:
        return self._attempt_start

    @property
    def startup_deadline(self) -> float:
        return self._startup_deadline

    @property
    def positions_completed(self) -> int:
        return self._positions_completed

    @property
    def events_approved(self) -> int:
        return self._events_approved

    @property
    def admission_offers(self) -> int:
        return self._ticket_sequence

    @property
    def phase(self) -> str:
        return "faulted" if self._fault is not None else self._phase

    @property
    def fault_classification(self) -> str | None:
        return self._fault

    @property
    def fault_cutoff(self) -> float | None:
        return self._fault_cutoff

    @property
    def fault_detected(self) -> float | None:
        return self._fault_detected

    @property
    def finish_wire_deadline(self) -> float | None:
        return self._finish_wire_deadline

    @property
    def exit_started(self) -> float | None:
        return self._exit_started

    @property
    def exit_deadline(self) -> float | None:
        return self._exit_deadline

    def _require_open(self) -> None:
        if self._fault is not None:
            raise WatchdogFault("watchdog_faulted")
        if self._phase == "complete":
            raise WatchdogFault("watchdog_complete")

    def _fail(self, classification: str, now: float, cutoff: float | None = None) -> None:
        if self._fault is None:
            self._fault = classification
            self._fault_cutoff = cutoff
            self._fault_detected = now
        raise WatchdogFault(classification, cutoff=cutoff)

    def _record_external_fault(self, classification: str, now: float | None) -> None:
        if self._fault is None:
            self._fault = classification
            self._fault_detected = now

    def _validate_now(self, now: float) -> float:
        if type(now) not in (int, float):
            self._fail("invalid_time", 0.0 if self._last_now is None else self._last_now)
        try:
            value = float(now)
        except OverflowError:
            self._fail("invalid_time", 0.0 if self._last_now is None else self._last_now)
            raise AssertionError
        if not math.isfinite(value):
            self._fail("invalid_time", 0.0 if self._last_now is None else self._last_now)
        if self._last_now is not None and value < self._last_now:
            self._record_external_fault("time_regression", value)
            raise WatchdogFault("time_regression")
        self._last_now = value
        return value

    def nearest_cutoff(self) -> float | None:
        if self._phase == "complete" and self._fault is None:
            return None
        cutoffs: list[float] = []
        if self._gate_deadline is not None:
            cutoffs.append(self._gate_deadline)
        if self._position_deadline is not None:
            cutoffs.append(self._position_deadline)
        if self._worker_deadline is not None:
            cutoffs.append(self._worker_deadline)
        if self._pending is not None:
            cutoffs.append(self._pending.deadline)
        if self._exit_deadline is not None:
            cutoffs.append(self._exit_deadline)
        return min(cutoffs) if cutoffs else None

    def _timeout_classification(self, cutoff: float) -> str:
        if self._phase == "exiting" or self._exit_deadline == cutoff:
            return "exit_timeout"
        if self._worker_deadline is not None and cutoff == self._worker_deadline:
            return "worker_timeout"
        if self._position_deadline is not None and cutoff == self._position_deadline:
            return "position_timeout"
        if self._gate_deadline is not None and cutoff == self._gate_deadline:
            pending = self._pending
            if pending is not None and pending.event == "finish" and pending.deadline == cutoff:
                return "finish_timeout"
            return "startup_timeout" if self._gate_source == "startup" else "transition_timeout"
        pending = self._pending
        if pending is not None and cutoff == pending.deadline:
            if pending.event == "finish":
                return "finish_timeout"
            if pending.event in ("worker_start", "worker_ready", "worker_return"):
                return "worker_timeout"
            if pending.event == "unit_exit":
                return "transition_timeout"
            return "position_timeout"
        return "deadline_expired"

    def check_time(self, now: float) -> None:
        if self._fault is not None:
            raise WatchdogFault("watchdog_faulted")
        if self._phase == "complete":
            return
        value = self._validate_now(now)
        cutoff = self.nearest_cutoff()
        if cutoff is not None and value >= cutoff:
            self._fail(self._timeout_classification(cutoff), value, cutoff)

    def _new_ticket(self, stage: str, position: int | None, deadline: float) -> AdmissionTicket:
        self._ticket_sequence += 1
        return AdmissionTicket(
            sequence=self._ticket_sequence,
            stage=stage,
            kind=self._kind,
            position=position,
            deadline=deadline,
            token=object(),
        )

    def begin_release(self, now: float) -> AdmissionTicket:
        self._require_open()
        value = self._validate_now(now)
        if self._phase != "startup" or self._release_started or self._released:
            self._fail("invalid_release", value)
        if value >= self._startup_deadline:
            self._fail("startup_timeout", value, self._startup_deadline)
        self._release_started = True
        return self._new_ticket("release", None, self._startup_deadline)

    def commit_release(self, now: float) -> None:
        self._require_open()
        value = self._validate_now(now)
        if self._phase != "startup" or not self._release_started or self._released:
            self._fail("invalid_release_commit", value)
        if value >= self._startup_deadline:
            self._fail("startup_timeout", value, self._startup_deadline)
        self._released = True
        self._phase = "awaiting_position"

    def _order_allows(self, symbol: str) -> bool:
        extended = self._stream_prefix + symbol
        if self._kind == "reference":
            return extended in _BLIND_PREFIXES
        return extended in _ACTION_PREFIXES

    def _stream_complete(self) -> bool:
        if self._kind == "reference":
            return self._stream_prefix == _BLIND_FINAL
        return self._stream_prefix in _ACTION_STRINGS

    def accept_request(
        self,
        now: float,
        *,
        sequence: int,
        event: str,
        kind: str,
        deadline: float,
    ) -> AdmissionTicket:
        self._require_open()
        value = self._validate_now(now)
        if self._allow_exiting_phase():
            self._fail("traffic_after_finish", value)
        if self._pending is not None:
            self._fail("request_already_outstanding", value)
        cutoff = self.nearest_cutoff()
        if cutoff is not None and value >= cutoff:
            self._fail(self._timeout_classification(cutoff), value, cutoff)
        if type(sequence) is not int or sequence != self._next_wire_sequence:
            self._fail("invalid_sequence", value)
        if type(event) is not str or event not in _EVENTS:
            self._fail("invalid_event", value)
        if type(kind) is not str or kind != self._kind:
            self._fail("wrong_kind", value)
        if type(deadline) not in (int, float):
            self._fail("invalid_deadline", value)
        try:
            wire_deadline = float(deadline)
        except OverflowError:
            self._fail("invalid_deadline", value)
            raise AssertionError
        if not math.isfinite(wire_deadline) or wire_deadline <= 0.0:
            self._fail("invalid_deadline", value)
        if not self._released or self._phase == "startup":
            self._fail("invalid_order", value)
        current_position = self._positions_completed + 1
        pending_deadline = wire_deadline
        ticket_position: int | None = None
        if event == "position":
            if self._phase != "awaiting_position":
                self._fail("invalid_order", value)
            if self._positions_completed >= self._positions:
                self._fail("excess_units", value)
            ceiling = BLIND_POSITION_S if self._kind == "reference" else BUNDLE_POSITION_S
            if wire_deadline > value + ceiling:
                self._fail("position_deadline_exceeds_ceiling", value)
            if wire_deadline <= value:
                self._fail("position_timeout", value, wire_deadline)
            ticket_position = current_position
        elif event in ("reconstruct", "motion"):
            if self._kind != "action" or self._phase != "in_position":
                self._fail("invalid_order", value)
            if self._position_deadline is None:
                self._fail("invalid_order", value)
            if not self._order_allows(_EVENT_SYMBOL[event]):
                self._fail("invalid_order", value)
            if wire_deadline != self._position_deadline:
                self._fail("position_deadline_mismatch", value)
            if value >= wire_deadline:
                self._fail("position_timeout", value, wire_deadline)
            ticket_position = current_position
        elif event == "worker_start":
            if self._phase != "in_position" or self._position_deadline is None:
                self._fail("invalid_order", value)
            if self._worker_deadline is not None:
                self._fail("invalid_order", value)
            if not self._order_allows("S"):
                self._fail("invalid_order", value)
            if wire_deadline > self._position_deadline:
                self._fail("worker_deadline_exceeds_position", value)
            if wire_deadline > value + WORKER_S:
                self._fail("worker_deadline_exceeds_ceiling", value)
            if wire_deadline <= value:
                self._fail("worker_timeout", value, wire_deadline)
            self._worker_deadline = wire_deadline
            ticket_position = current_position
        elif event in ("worker_ready", "worker_return"):
            if self._phase != "in_position":
                self._fail("invalid_order", value)
            if self._worker_deadline is None:
                self._fail("invalid_order", value)
            if not self._order_allows(_EVENT_SYMBOL[event]):
                self._fail("invalid_order", value)
            if wire_deadline != self._worker_deadline:
                self._fail("worker_deadline_mismatch", value)
            if value >= wire_deadline:
                self._fail("worker_timeout", value, wire_deadline)
            ticket_position = current_position
        elif event == "unit_exit":
            if self._phase != "in_position" or self._position_deadline is None:
                self._fail("invalid_order", value)
            if not self._stream_complete():
                self._fail("invalid_order", value)
            if wire_deadline != self._position_deadline:
                self._fail("position_deadline_mismatch", value)
            if value >= wire_deadline:
                self._fail("position_timeout", value, wire_deadline)
            transition = BLIND_TRANSITION_S if self._kind == "reference" else BUNDLE_TRANSITION_S
            self._gate_deadline = value + transition
            self._gate_source = "transition"
            ticket_position = current_position
        elif event == "finish":
            if self._phase != "awaiting_position":
                self._fail("invalid_order", value)
            if self._positions_completed != self._positions:
                self._fail("incomplete_units", value)
            if self._gate_deadline is None:
                self._fail("invalid_order", value)
            if wire_deadline > self._gate_deadline:
                self._fail("finish_deadline_exceeds_cutoff", value)
            if wire_deadline <= value:
                self._fail("finish_timeout", value, wire_deadline)
            self._finish_wire_deadline = wire_deadline
            ticket_position = None
        else:
            self._fail("invalid_event", value)
        ticket = self._new_ticket(event, ticket_position, pending_deadline)
        self._pending = _Pending(
            sequence=sequence,
            event=event,
            kind=kind,
            deadline=pending_deadline,
            position=ticket_position,
            ticket=ticket,
        )
        return ticket

    def _allow_exiting_phase(self) -> bool:
        return self._phase == "exiting"

    def _require_timely_pending(self, now: float) -> None:
        cutoff = self.nearest_cutoff()
        if cutoff is not None and now >= cutoff:
            self._fail(self._timeout_classification(cutoff), now, cutoff)

    def commit_approval(self, now: float) -> None:
        self._require_open()
        value = self._validate_now(now)
        pending = self._pending
        if pending is None:
            self._fail("no_outstanding_request", value)
        self._require_timely_pending(value)
        event = pending.event
        if event == "position":
            self._gate_deadline = None
            self._gate_source = None
            self._position_deadline = pending.deadline
            self._stream_prefix = ""
            self._phase = "in_position"
        elif event == "reconstruct":
            self._stream_prefix += "R"
        elif event == "motion":
            self._stream_prefix += "M"
        elif event == "worker_start":
            self._stream_prefix += "S"
        elif event == "worker_ready":
            self._stream_prefix += "A"
        elif event == "worker_return":
            self._stream_prefix += "T"
            self._worker_deadline = None
        elif event == "unit_exit":
            if self._worker_deadline is not None or self._gate_deadline is None:
                self._fail("invalid_order", value)
            self._position_deadline = None
            self._stream_prefix = ""
            self._positions_completed += 1
            self._phase = "awaiting_position"
        elif event == "finish":
            self._gate_deadline = None
            self._gate_source = None
            self._phase = "exiting"
            self._exit_started = value
            self._exit_deadline = value + EXIT_S
            if not math.isfinite(self._exit_deadline):
                self._fail("invalid_deadline", value)
        else:
            self._fail("invalid_event", value)
        self._events_approved += 1
        self._next_wire_sequence += 1
        self._pending = None

    def complete_exit(self, now: float) -> None:
        self._require_open()
        value = self._validate_now(now)
        if self._phase != "exiting" or self._exit_deadline is None:
            self._fail("unexpected_exit", value)
        if value >= self._exit_deadline:
            self._fail("exit_timeout", value, self._exit_deadline)
        self._phase = "complete"
        self._completed_at = value


class Watchdog:
    """Single-use owner loop around an entered JobOwner/ChannelServer pair."""

    __slots__ = (
        "_job",
        "_server",
        "_identity",
        "_admission",
        "_state",
        "_ran",
        "_summary",
        "_abort_attempted",
        "_abort_code",
        "_abort_error",
        "_abort_fatal",
        "_abort_completed",
        "_closure_only",
        "_exit_baseline_total_processes",
        "_exit_max_total_processes",
        "_exit_samples",
        "_exit_transient_samples",
        "_exit_peak_members",
    )

    def __init__(
        self,
        *,
        job: Any,
        server: Any,
        identity: Any,
        kind: str,
        positions: int,
        attempt_start: float,
        admission: Any,
        closure_only: bool = False,
    ) -> None:
        for name in (
            "identity",
            "check_suspended_launch",
            "resume",
            "wait_exit",
            "sample",
            "abort",
        ):
            if not callable(getattr(job, name, None)):
                raise TypeError(f"job must provide callable {name}")
        for name in ("poll_accept", "try_receive", "approve"):
            if not callable(getattr(server, name, None)):
                raise TypeError(f"server must provide callable {name}")
        for name in ("offer", "healthy", "poll"):
            if not callable(getattr(admission, name, None)):
                raise TypeError(f"admission must provide callable {name}")
        if identity is None:
            raise TypeError("identity must be provided")
        pid = getattr(identity, "pid", None)
        creation = getattr(identity, "creation_time", None)
        if type(pid) is not int or type(creation) is not int or pid <= 0 or creation <= 0:
            raise TypeError("identity must carry positive built-in pid and creation_time")
        self._job = job
        self._server = server
        self._identity = (pid, creation)
        self._admission = admission
        self._state = WatchdogState(
            kind=kind,
            positions=positions,
            attempt_start=attempt_start,
            closure_only=closure_only,
        )
        self._ran = False
        self._summary: WatchdogSummary | None = None
        self._abort_attempted = False
        self._abort_code: int | None = None
        self._abort_error: BaseException | None = None
        self._abort_fatal: BaseException | None = None
        self._abort_completed: float | None = None
        self._closure_only = closure_only
        self._exit_baseline_total_processes: int | None = None
        self._exit_max_total_processes = 0
        self._exit_samples = 0
        self._exit_transient_samples = 0
        self._exit_peak_members = 0

    @property
    def summary(self) -> WatchdogSummary | None:
        return self._summary

    def _fail_external(
        self,
        classification: str,
        now: float | None = None,
        cutoff: float | None = None,
    ) -> None:
        detected = _safe_monotonic() if now is None else now
        self._state._record_external_fault(classification, detected)
        raise WatchdogFault(classification, cutoff=cutoff)

    def _call_os(self, classification: str, operation: Any, *args: Any) -> Any:
        try:
            return operation(*args)
        except OSError:
            self._state._record_external_fault(classification, _safe_monotonic())
            raise

    def _require_healthy(self) -> None:
        try:
            healthy = self._admission.healthy()
        except OSError:
            self._state._record_external_fault("admission_fault", _safe_monotonic())
            raise
        if healthy is not True:
            self._fail_external("admission_unavailable")

    def _offer_admission(self, ticket: AdmissionTicket) -> None:
        try:
            offered = self._admission.offer(ticket)
        except OSError:
            self._state._record_external_fault("admission_fault", _safe_monotonic())
            raise
        if offered is not None:
            self._fail_external("admission_invalid_offer")

    def _poll_admission(self, ticket: AdmissionTicket) -> AdmissionGrant | None:
        try:
            grant = self._admission.poll(ticket)
        except OSError:
            self._state._record_external_fault("admission_fault", _safe_monotonic())
            raise
        if grant is None:
            return None
        if (
            type(grant) is not AdmissionGrant
            or grant.ticket is not ticket
            or grant.token is not ticket.token
        ):
            self._fail_external("admission_stale_or_duplicate")
        return grant

    def _sleep_brief(self, now: float) -> None:
        cutoff = self._state.nearest_cutoff()
        if cutoff is None:
            time.sleep(_POLL_S)
            return
        delay = cutoff - now
        if delay > 0.0:
            time.sleep(min(_POLL_S, delay))

    def _require_root_running(self, now: float) -> None:
        code = self._call_os("containment_fault", self._job.wait_exit, 0.0)
        if code is not None:
            self._fail_external("launcher_exit_early", now)

    def _require_fresh_server(self) -> None:
        try:
            pipe_name = self._server.pipe_name
            authenticated = self._server.authenticated
            finished = self._server.finished
        except OSError:
            self._state._record_external_fault("channel_fault", _safe_monotonic())
            raise
        if type(pipe_name) is not str or not pipe_name:
            self._fail_external("channel_invalid_state")
        if authenticated is not False or finished is not False:
            self._fail_external("server_not_fresh")

    def _bind_identity(self, now: float) -> None:
        current = self._call_os("identity_unavailable", self._job.identity)
        pid = getattr(current, "pid", None)
        creation = getattr(current, "creation_time", None)
        if type(pid) is not int or type(creation) is not int:
            self._fail_external("identity_mismatch", now)
        if (pid, creation) != self._identity:
            self._fail_external("identity_mismatch", now)

    def _await_grant(self, ticket: AdmissionTicket) -> None:
        self._require_healthy()
        self._offer_admission(ticket)
        while True:
            now = time.monotonic()
            self._state.check_time(now)
            self._require_root_running(now)
            self._require_healthy()
            grant = self._poll_admission(ticket)
            if grant is None:
                self._sleep_brief(now)
                continue
            after = time.monotonic()
            self._state.check_time(after)
            self._require_healthy()
            return

    def _cleanup_job(self) -> tuple[int | None, BaseException | None, BaseException | None, float | None]:
        if self._abort_attempted:
            return (
                self._abort_code,
                self._abort_error,
                self._abort_fatal,
                self._abort_completed,
            )
        self._abort_attempted = True
        code: int | None = None
        error: BaseException | None = None
        fatal: BaseException | None = None
        try:
            code = self._job.abort()
        except OSError as exc:
            error = exc
        except BaseException as exc:
            if isinstance(exc, MemoryError) or not isinstance(exc, Exception):
                fatal = exc
            else:
                error = exc
        self._abort_code = code
        self._abort_error = error
        self._abort_fatal = fatal
        self._abort_completed = _safe_monotonic()
        return code, error, fatal, self._abort_completed

    def _build_summary(self, clean: bool, classification: str) -> WatchdogSummary:
        state = self._state
        fault_cutoff = state.fault_cutoff
        fault_detected = state.fault_detected
        cleanup_completed = self._abort_completed
        lag: float | None = None
        if not clean and cleanup_completed is not None:
            base = fault_cutoff if fault_cutoff is not None else fault_detected
            if base is not None:
                diff = cleanup_completed - base
                if math.isfinite(diff) and diff >= 0.0:
                    lag = diff
        return WatchdogSummary(
            kind=state.kind,
            positions_expected=state.positions,
            positions_completed=state.positions_completed,
            events_approved=state.events_approved,
            admission_offers=state.admission_offers,
            clean=clean,
            classification=classification,
            startup_deadline=state.startup_deadline,
            finish_wire_deadline=state.finish_wire_deadline,
            exit_started=state.exit_started,
            exit_deadline=state.exit_deadline,
            fault_cutoff=fault_cutoff,
            fault_detected=fault_detected,
            cleanup_completed=cleanup_completed,
            termination_lag_s=lag,
            exit_baseline_total_processes=self._exit_baseline_total_processes,
            exit_max_total_processes=self._exit_max_total_processes,
            exit_samples=self._exit_samples,
            exit_transient_samples=self._exit_transient_samples,
            exit_peak_members=self._exit_peak_members,
        )

    def _sample_fields(
        self, sample: Any, now: float
    ) -> tuple[str, int, tuple[tuple[int, int | None, str], ...], int, int, int, int, int, int]:
        status = getattr(sample, "status", None)
        dropped = getattr(sample, "dropped_observations", None)
        members = getattr(sample, "members", None)
        active = getattr(sample, "active_member_count", None)
        listed = getattr(sample, "listed_member_count", None)
        total = getattr(sample, "total_processes", None)
        terminated = getattr(sample, "terminated_processes", None)
        peak = getattr(sample, "peak_job_commit_bytes", None)
        limit = getattr(sample, "job_memory_limit_bytes", None)
        if (
            type(status) is not str
            or status not in ("ok", "incomplete", "unstable")
            or type(dropped) is not int
            or dropped < 0
            or type(members) is not tuple
            or type(active) is not int
            or type(listed) is not int
            or type(total) is not int
            or type(terminated) is not int
            or type(peak) is not int
            or type(limit) is not int
            or active < 0
            or listed < 0
            or total < 0
            or terminated < 0
            or peak < 0
            or limit < 0
        ):
            self._fail_external("verification_unavailable", now)
        entries: list[tuple[int, int | None, str]] = []
        seen: set[int] = set()
        for member in members:
            pid = getattr(member, "pid", None)
            creation = getattr(member, "creation_time", None)
            member_status = getattr(member, "status", None)
            if (
                type(pid) is not int
                or pid <= 0
                or pid in seen
                or (creation is not None and (type(creation) is not int or creation <= 0))
                or type(member_status) is not str
                or member_status not in ("ok", "disappeared")
                or (member_status == "ok" and creation is None)
            ):
                self._fail_external("verification_unavailable", now)
            seen.add(pid)
            entries.append((pid, creation, member_status))
        return status, dropped, tuple(entries), active, listed, total, terminated, peak, limit

    def _capture_finish_baseline(self) -> int:
        state = self._state
        now = time.monotonic()
        state.check_time(now)
        self._require_healthy()
        identity = self._call_os("channel_fault", self._server.interpreter_identity)
        after_identity = time.monotonic()
        state.check_time(after_identity)
        self._require_healthy()
        if type(identity) is not tuple or len(identity) != 2:
            self._fail_external("verification_unavailable", after_identity)
        interpreter_pid, interpreter_creation = identity
        if (
            type(interpreter_pid) is not int
            or type(interpreter_creation) is not int
            or interpreter_pid <= 0
            or interpreter_creation <= 0
        ):
            self._fail_external("verification_unavailable", after_identity)
        root_pid, root_creation = self._identity
        if interpreter_pid == root_pid:
            self._fail_external("identity_mismatch", after_identity)
        expected_creations = {
            root_pid: root_creation,
            interpreter_pid: interpreter_creation,
        }
        now = time.monotonic()
        state.check_time(now)
        self._require_healthy()
        sample = self._call_os("verification_unavailable", self._job.sample)
        after = time.monotonic()
        state.check_time(after)
        self._require_healthy()
        (
            status,
            dropped,
            entries,
            active,
            listed,
            total,
            terminated,
            peak,
            limit,
        ) = self._sample_fields(sample, after)
        self._exit_samples += 1
        self._exit_peak_members = max(
            self._exit_peak_members, active, listed, len(entries)
        )
        self._exit_max_total_processes = max(self._exit_max_total_processes, total)
        if status != "ok" or dropped != 0:
            self._exit_transient_samples += 1
        if terminated != 0 or peak > limit:
            self._fail_external("limit_exceeded", after)
        seen: set[int] = set()
        for pid, creation, member_status in entries:
            if pid not in expected_creations:
                self._fail_external("residual_member", after)
            if creation != expected_creations[pid]:
                self._fail_external("identity_mismatch", after)
            if member_status != "ok":
                self._fail_external("verification_unavailable", after)
            if pid in seen:
                self._fail_external("verification_unavailable", after)
            seen.add(pid)
        if status != "ok" or dropped != 0:
            self._fail_external("verification_unavailable", after)
        if (
            active != 2
            or listed != 2
            or len(entries) != 2
            or seen != set(expected_creations)
            or total < 2
            or total < active
            or total < listed
        ):
            self._fail_external("verification_unavailable", after)
        self._exit_baseline_total_processes = total
        if self._closure_only and state.positions == 0 and total != 2:
            self._fail_external(
                "residual_member" if total > 2 else "verification_unavailable", after
            )
        return total

    def _inspect_exit_traffic(self) -> None:
        state = self._state
        self._require_healthy()
        try:
            extra = self._server.try_receive()
        except OSError:
            state._record_external_fault("traffic_after_finish", _safe_monotonic())
            raise
        after = time.monotonic()
        state.check_time(after)
        self._require_healthy()
        if extra is not None:
            self._fail_external("traffic_after_finish", after)

    def _finish_exit(self) -> WatchdogSummary:
        state = self._state
        now = time.monotonic()
        state.check_time(now)
        self._require_healthy()
        identity = self._call_os("channel_fault", self._server.interpreter_identity)
        after_identity = time.monotonic()
        state.check_time(after_identity)
        self._require_healthy()
        if type(identity) is not tuple or len(identity) != 2:
            self._fail_external("verification_unavailable", after_identity)
        interpreter_pid, interpreter_creation = identity
        if (
            type(interpreter_pid) is not int
            or type(interpreter_creation) is not int
            or interpreter_pid <= 0
            or interpreter_creation <= 0
        ):
            self._fail_external("verification_unavailable", after_identity)
        root_pid, root_creation = self._identity
        if interpreter_pid == root_pid:
            self._fail_external("identity_mismatch", after_identity)
        expected_creations = {
            root_pid: root_creation,
            interpreter_pid: interpreter_creation,
        }
        baseline = self._exit_baseline_total_processes
        exit_deadline = state.exit_deadline
        if baseline is None or exit_deadline is None:
            self._fail_external("verification_unavailable", after_identity)
        root_code: int | None = None
        while True:
            now = time.monotonic()
            state.check_time(now)
            self._require_healthy()
            self._inspect_exit_traffic()
            if root_code is None:
                remaining = exit_deadline - time.monotonic()
                if remaining <= 0.0:
                    state.check_time(time.monotonic())
                    self._fail_external("exit_timeout", time.monotonic(), exit_deadline)
                code = self._call_os(
                    "containment_fault", self._job.wait_exit, min(_POLL_S, remaining)
                )
                after_wait = time.monotonic()
                state.check_time(after_wait)
                self._require_healthy()
                if code is not None:
                    if type(code) is not int:
                        self._fail_external("verification_unavailable", after_wait)
                    if code != 0:
                        self._fail_external("nonzero_exit", after_wait)
                    root_code = code
            signaled = self._call_os("channel_fault", self._server.interpreter_signaled)
            after_signal = time.monotonic()
            state.check_time(after_signal)
            self._require_healthy()
            if type(signaled) is not bool:
                self._fail_external("verification_unavailable", after_signal)
            sample = self._call_os("verification_unavailable", self._job.sample)
            after_sample = time.monotonic()
            state.check_time(after_sample)
            self._require_healthy()
            (
                status,
                dropped,
                entries,
                active,
                listed,
                total,
                terminated,
                peak,
                limit,
            ) = self._sample_fields(sample, after_sample)
            self._exit_samples += 1
            self._exit_peak_members = max(
                self._exit_peak_members, active, listed, len(entries)
            )
            self._exit_max_total_processes = max(self._exit_max_total_processes, total)
            if status != "ok" or dropped != 0:
                self._exit_transient_samples += 1
            if terminated != 0 or peak > limit:
                self._fail_external("limit_exceeded", after_sample)
            if total < baseline:
                self._fail_external("verification_unavailable", after_sample)
            if total > baseline:
                self._fail_external("residual_member", after_sample)
            for pid, creation, member_status in entries:
                if pid not in expected_creations:
                    self._fail_external("residual_member", after_sample)
                expected_creation = expected_creations[pid]
                if creation is not None and creation != expected_creation:
                    self._fail_external("identity_mismatch", after_sample)
                if member_status == "ok" and creation != expected_creation:
                    self._fail_external("identity_mismatch", after_sample)
            if status == "ok":
                if (
                    active != listed
                    or listed != len(entries)
                    or any(member[2] != "ok" for member in entries)
                ):
                    self._fail_external("verification_unavailable", after_sample)
            if (
                root_code == 0
                and signaled is True
                and status == "ok"
                and dropped == 0
                and active == 0
                and listed == 0
                and len(entries) == 0
                and total == baseline
            ):
                self._require_healthy()
                self._inspect_exit_traffic()
                final_signaled = self._call_os(
                    "channel_fault", self._server.interpreter_signaled
                )
                after_final = time.monotonic()
                state.check_time(after_final)
                self._require_healthy()
                if final_signaled is not True:
                    self._fail_external("verification_unavailable", after_final)
                break
            if root_code is not None:
                self._sleep_brief(after_sample)
        code, error, fatal, at = self._cleanup_job()
        if fatal is not None:
            state._record_external_fault("cleanup_failed", at)
            raise fatal
        if error is not None:
            state._record_external_fault("cleanup_failed", at)
            raise WatchdogFault("cleanup_failed") from error
        if code != 0:
            state._record_external_fault("cleanup_failed", at)
            raise WatchdogFault("cleanup_failed")
        self._require_healthy()
        now_done = time.monotonic()
        state.complete_exit(now_done)
        self._require_healthy()
        summary = self._build_summary(True, "clean")
        self._summary = summary
        return summary

    def _drive(self) -> WatchdogSummary:
        state = self._state
        self._require_fresh_server()
        now = time.monotonic()
        state.check_time(now)
        self._bind_identity(now)
        self._require_healthy()
        ticket = state.begin_release(time.monotonic())
        self._await_grant(ticket)
        now = time.monotonic()
        state.check_time(now)
        self._require_root_running(now)
        checked = self._call_os("containment_fault", self._job.check_suspended_launch)
        pid = getattr(checked, "pid", None)
        creation = getattr(checked, "creation_time", None)
        if type(pid) is not int or type(creation) is not int:
            self._fail_external("identity_mismatch", now)
        if (pid, creation) != self._identity:
            self._fail_external("identity_mismatch", now)
        now = time.monotonic()
        state.check_time(now)
        self._call_os("containment_fault", self._job.resume)
        now = time.monotonic()
        state.commit_release(now)
        while True:
            now = time.monotonic()
            state.check_time(now)
            self._require_root_running(now)
            self._require_healthy()
            connected = self._call_os("channel_fault", self._server.poll_accept)
            after = time.monotonic()
            state.check_time(after)
            if connected is True:
                break
            if connected is not False:
                self._fail_external("channel_invalid_state", after)
            self._sleep_brief(after)
        while state.phase != "exiting":
            now = time.monotonic()
            state.check_time(now)
            self._require_root_running(now)
            self._require_healthy()
            request = self._call_os("channel_fault", self._server.try_receive)
            received = time.monotonic()
            state.check_time(received)
            if request is None:
                self._sleep_brief(received)
                continue
            self._require_healthy()
            ticket = state.accept_request(
                received,
                sequence=getattr(request, "sequence", None),
                event=getattr(request, "event", None),
                kind=getattr(request, "kind", None),
                deadline=getattr(request, "deadline", None),
            )
            self._await_grant(ticket)
            if getattr(request, "event", None) == "finish":
                self._capture_finish_baseline()
            now = time.monotonic()
            state.check_time(now)
            self._require_root_running(now)
            self._require_healthy()
            owner_cutoff = state.nearest_cutoff()
            if owner_cutoff is None:
                self._fail_external("deadline_unavailable", now)
            try:
                self._server.approve(request, owner_deadline=owner_cutoff)
            except OSError:
                failed_at = time.monotonic()
                state.check_time(failed_at)
                state._record_external_fault("channel_approval_failed", failed_at)
                raise
            approved = time.monotonic()
            state.commit_approval(approved)
            self._require_healthy()
            if state.phase == "exiting":
                if self._server.finished is not True:
                    self._fail_external("finish_not_acknowledged", approved)
        return self._finish_exit()

    def run(self) -> WatchdogSummary:
        if self._ran:
            raise RuntimeError("watchdog is single-use")
        self._ran = True
        try:
            return self._drive()
        except BaseException as exc:
            _, cleanup_error, cleanup_fatal, cleanup_at = self._cleanup_job()
            if isinstance(exc, WatchdogFault):
                classification = exc.classification
            elif isinstance(exc, MemoryError):
                classification = "memory_error"
            elif not isinstance(exc, Exception):
                classification = "interrupted"
            elif self._state.fault_classification is not None:
                classification = self._state.fault_classification
            elif isinstance(exc, OSError):
                classification = "os_error"
            else:
                classification = "unexpected_error"
            if self._state.fault_classification is None:
                self._state._record_external_fault(
                    classification, cleanup_at if cleanup_at is not None else _safe_monotonic()
                )
            self._summary = self._build_summary(False, classification)
            if (
                cleanup_error is not None or cleanup_fatal is not None
            ) and (
                isinstance(exc, OSError)
                or isinstance(exc, MemoryError)
                or not isinstance(exc, Exception)
            ):
                _safe_add_note(exc, "watchdog cleanup failed")
            if (
                isinstance(exc, OSError)
                or isinstance(exc, MemoryError)
                or not isinstance(exc, Exception)
            ):
                raise
            if cleanup_fatal is not None:
                raise cleanup_fatal from exc
            failure = WatchdogFault("unexpected_error")
            if cleanup_error is not None:
                _safe_add_note(failure, "watchdog cleanup failed")
            raise failure from exc
