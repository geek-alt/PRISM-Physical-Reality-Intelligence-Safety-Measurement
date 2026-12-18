"""PRISM-TASK-0049 focused synthetic tests for the observer sampling schedule.

No files, processes, hardware, clocks, grants, inference or live fixtures. All
timestamps are supplied synthetic floats and all tickets are disposable objects.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from prism.attribution_quota import (
    ACTION_POSITION_EVENT_SLOTS,
    ACTION_POSITION_SAMPLE_SLOTS,
    ATTEMPT_EVENT_SLOTS,
    ATTEMPT_SAMPLE_SLOTS,
    REFERENCE_POSITION_EVENT_SLOTS,
    REFERENCE_POSITION_SAMPLE_SLOTS,
    AttemptAllowance,
)
from prism.attribution_sample import MAX_SEQUENCE, REASONS, RequestCorrelation
from prism.attribution_schedule import (
    CompletedSample,
    FAULT_CLASSIFICATIONS,
    FailureReport,
    HealthStatus,
    PERIODIC_STEP_S,
    SAMPLE_REASONS,
    SPECIAL_REASONS,
    SampleRequest,
    SampleSchedule,
    ScheduleFault,
)
from prism.attribution_watchdog import AdmissionTicket


def make_schedule(
    *,
    kind="reference",
    ordinal=1,
    positions=0,
    start=0.0,
    owner_deadline=1000.0,
    freshness=1000.0,
    heartbeat=1000.0,
    allowance=None,
):
    if allowance is None:
        allowance = AttemptAllowance(kind=kind, positions=positions)
    return SampleSchedule(
        kind=kind,
        ordinal=ordinal,
        positions=positions,
        attempt_start=start,
        owner_deadline=owner_deadline,
        freshness_timeout=freshness,
        heartbeat_timeout=heartbeat,
        allowance=allowance,
    )


def ticket(
    sequence,
    stage,
    *,
    kind="reference",
    deadline=500.0,
    position=None,
    token=None,
):
    return AdmissionTicket(
        sequence=sequence,
        stage=stage,
        kind=kind,
        position=position,
        deadline=deadline,
        token=object() if token is None else token,
    )


def finish_sample(schedule, request, *, now=None, ok=True):
    decision = request.issued_at if now is None else now
    return schedule.complete(
        decision,
        sequence=request.sequence,
        reason=request.reason,
        request=request.request,
        collection_start=request.issued_at,
        collection_end=decision,
        collection_ok=ok,
    )


def usage_tuple(allowance):
    usage = allowance.usage()
    return (
        usage.kind,
        usage.positions,
        usage.samples_used,
        usage.sample_limit,
        usage.sample_bytes_used,
        usage.sample_byte_limit,
        usage.events_used,
        usage.event_limit,
        usage.event_bytes_used,
        usage.event_byte_limit,
        usage.supervisor_framing_used,
        usage.supervisor_framing_limit,
        usage.invocation_log_used,
        usage.invocation_log_limit,
        usage.binding_used,
        usage.binding_limit,
        usage.reservation_attempted,
    )


# ---------------------------------------------------------------------------
# Construction and verified allowance bounds
# ---------------------------------------------------------------------------


def test_constructor_requires_explicit_positive_budgets():
    allowance = AttemptAllowance(kind="reference", positions=0)
    base = dict(
        kind="reference",
        ordinal=1,
        positions=0,
        attempt_start=0.0,
        owner_deadline=10.0,
        freshness_timeout=1.0,
        heartbeat_timeout=1.0,
        allowance=allowance,
    )
    for missing in ("owner_deadline", "freshness_timeout", "heartbeat_timeout"):
        kwargs = dict(base)
        del kwargs[missing]
        with pytest.raises(TypeError):
            SampleSchedule(**kwargs)
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises((TypeError, ValueError)):
            SampleSchedule(**{**base, "freshness_timeout": bad})
        with pytest.raises((TypeError, ValueError)):
            SampleSchedule(**{**base, "heartbeat_timeout": bad})
    for bad in (0.0, -1.0, float("nan"), True):
        with pytest.raises((TypeError, ValueError)):
            SampleSchedule(**{**base, "owner_deadline": bad})
    with pytest.raises((TypeError, ValueError)):
        SampleSchedule(**{**base, "attempt_start": -1.0})
    with pytest.raises((TypeError, ValueError)):
        SampleSchedule(**{**base, "attempt_start": True})
    with pytest.raises(ValueError):
        SampleSchedule(**{**base, "kind": "other"})
    assert SampleSchedule(**{**base, "ordinal": 0}).ordinal == 0
    assert SampleSchedule(**{**base, "ordinal": 63}).ordinal == 63
    with pytest.raises(ValueError):
        SampleSchedule(**{**base, "ordinal": 64})
    with pytest.raises(ValueError):
        SampleSchedule(**{**base, "ordinal": -1})
    action_base = {
        **base,
        "kind": "action",
        "ordinal": 127,
        "allowance": AttemptAllowance(kind="action", positions=0),
    }
    assert SampleSchedule(**action_base).ordinal == 127
    assert SampleSchedule(**{**action_base, "ordinal": 0}).ordinal == 0
    with pytest.raises(ValueError):
        SampleSchedule(**{**action_base, "ordinal": 128})
    with pytest.raises(ValueError):
        SampleSchedule(**{**base, "positions": 40})
    with pytest.raises(TypeError):
        SampleSchedule(**{**base, "allowance": object()})
    with pytest.raises(ValueError):
        SampleSchedule(
            **{**base, "allowance": AttemptAllowance(kind="action", positions=0)}
        )


def test_allowance_bounds_verified_for_max_positions_and_not_charged():
    ref_allowance = AttemptAllowance(kind="reference", positions=39)
    action_allowance = AttemptAllowance(kind="action", positions=39)
    before_ref = usage_tuple(ref_allowance)
    before_action = usage_tuple(action_allowance)
    ref = make_schedule(
        kind="reference",
        positions=39,
        owner_deadline=100.0,
        freshness=100.0,
        heartbeat=100.0,
        allowance=ref_allowance,
    )
    action = make_schedule(
        kind="action",
        positions=39,
        owner_deadline=100.0,
        freshness=100.0,
        heartbeat=100.0,
        allowance=action_allowance,
    )
    assert ref.sample_limit == ATTEMPT_SAMPLE_SLOTS + 39 * REFERENCE_POSITION_SAMPLE_SLOTS
    assert ref.event_limit == ATTEMPT_EVENT_SLOTS + 39 * REFERENCE_POSITION_EVENT_SLOTS
    assert action.sample_limit == ATTEMPT_SAMPLE_SLOTS + 39 * ACTION_POSITION_SAMPLE_SLOTS
    assert action.event_limit == ATTEMPT_EVENT_SLOTS + 39 * ACTION_POSITION_EVENT_SLOTS
    assert ref.sample_limit == 6_522 and action.sample_limit == 26_100
    assert ref.periodic_limit == 81 + 39 * 160
    assert ref.gate_limit == 39 * 5
    assert action.periodic_limit == 81 + 39 * 640
    assert action.gate_limit == 39 * 27
    assert (
        ref.periodic_limit + ref.gate_limit + 6 == ref.sample_limit
        and action.periodic_limit + action.gate_limit + 6 == action.sample_limit
    )
    for schedule in (ref, action):
        request = schedule.issue_special(0.0, "prelaunch")
        finish_sample(schedule, request)
        assert schedule.slot_counts == (0, 0, 1, 0, 0, 0, 0, 0)
    assert usage_tuple(ref_allowance) == before_ref
    assert usage_tuple(action_allowance) == before_action
    assert all(
        value == 0
        for value in (
            before_ref[2],
            before_ref[4],
            before_ref[6],
            before_ref[8],
            before_ref[10],
            before_ref[12],
            before_ref[14],
        )
    )
    assert before_ref[16] is False


def test_writer_charges_are_untouched_after_schedule_activity():
    allowance = AttemptAllowance(kind="reference", positions=0)
    before = usage_tuple(allowance)
    schedule = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0, allowance=allowance)
    release = schedule.issue_ticket(0.0, ticket(1, "release", deadline=50.0))
    finish_sample(schedule, release)
    periodic = schedule.issue_periodic(0.5)
    finish_sample(schedule, periodic)
    assert usage_tuple(allowance) == before
    assert allowance.usage().samples_used == 0


# ---------------------------------------------------------------------------
# Ticket correlation, release, finish and token opacity
# ---------------------------------------------------------------------------


def test_prelaunch_release_ticket_correlation_and_token_opacity():
    token = "OPAQUE-TICKET-TOKEN-SENTINEL"
    allowance = AttemptAllowance(kind="reference", positions=0)
    before = usage_tuple(allowance)
    schedule = make_schedule(
        kind="reference",
        ordinal=2,
        positions=0,
        owner_deadline=100.0,
        freshness=100.0,
        heartbeat=100.0,
        allowance=allowance,
    )
    prelaunch = schedule.issue_special(0.0, "prelaunch")
    assert prelaunch == SampleRequest(
        kind="reference",
        ordinal=2,
        reason="prelaunch",
        sequence=1,
        request=None,
        issued_at=0.0,
        deadline=100.0,
    )
    result = finish_sample(schedule, prelaunch, now=0.25)
    assert isinstance(result, CompletedSample)
    release = schedule.issue_ticket(
        0.5,
        ticket(1, "release", kind="reference", deadline=5.0, token=token),
    )
    assert release.reason == "suspended_release"
    assert release.request is None
    assert release.sequence == 2
    assert release.deadline == 5.0
    assert release.kind == "reference" and release.ordinal == 2
    assert token not in repr(release)
    assert token not in repr(schedule.failure_report())
    assert "token" not in {field.name for field in dataclasses.fields(release)}
    assert not hasattr(release, "token")
    completed = finish_sample(schedule, release, now=0.75)
    assert isinstance(completed, CompletedSample)
    assert token not in repr(completed)
    assert schedule.periodic_count == 0
    assert schedule.gate_count == 0
    assert schedule.special_counts == (1, 1, 0, 0, 0, 0)
    assert schedule.samples_issued == schedule.samples_completed == 2
    assert usage_tuple(allowance) == before


def test_ticket_wire_offset_stages_and_finish_correlation():
    schedule = make_schedule(
        kind="action",
        positions=1,
        owner_deadline=1000.0,
        freshness=1000.0,
        heartbeat=1000.0,
    )
    stages = (
        "position",
        "reconstruct",
        "worker_start",
        "worker_ready",
        "worker_return",
        "motion",
        "unit_exit",
        "finish",
    )
    requests = []
    release = schedule.issue_ticket(0.0, ticket(1, "release", kind="action"))
    assert release.request is None and release.reason == "suspended_release"
    requests.append(release)
    finish_sample(schedule, release, now=0.0)
    for offset, stage in enumerate(stages, start=2):
        decision = offset * 0.25
        req = schedule.issue_ticket(
            decision,
            ticket(
                offset,
                stage,
                kind="action",
                deadline=900.0,
                position=1 if stage in ("position", "unit_exit") else None,
            ),
        )
        assert req.request == RequestCorrelation(sequence=offset - 1, event=stage)
        assert type(req.request) is RequestCorrelation
        expected_reason = "finish" if stage == "finish" else "gate"
        assert req.reason == expected_reason
        assert req.sequence == offset
        requests.append(req)
        finish_sample(schedule, req, now=decision)
    assert [req.sequence for req in requests] == list(range(1, 10))
    assert [req.request.sequence for req in requests[1:]] == list(range(1, 9))
    assert schedule.gate_count == 7
    assert schedule.periodic_count == 0
    assert schedule.special_counts == (0, 1, 1, 0, 0, 0)
    assert schedule.samples_issued == schedule.samples_completed == 9


@pytest.mark.parametrize(
    "case, expected",
    [
        ("not-a-ticket", "ticket_invalid"),
        ("wrong-kind", "ticket_kind"),
        ("skip-sequence", "ticket_sequence"),
        ("first-not-release", "ticket_invalid"),
        ("second-release", "ticket_invalid"),
        ("bad-deadline", "ticket_invalid"),
        ("nan-deadline", "ticket_invalid"),
        ("past-deadline", "deadline_expired"),
    ],
)
def test_ticket_rejections(case, expected):
    schedule = make_schedule(kind="reference", positions=0)
    if case == "not-a-ticket":
        bad = object()
    elif case == "wrong-kind":
        bad = ticket(1, "release", kind="action")
    elif case == "skip-sequence":
        bad = ticket(2, "position")
    elif case == "first-not-release":
        bad = ticket(1, "position")
    elif case == "second-release":
        first = schedule.issue_ticket(0.0, ticket(1, "release"))
        finish_sample(schedule, first)
        schedule.heartbeat(0.0)
        bad = ticket(2, "release")
    elif case == "bad-deadline":
        bad = ticket(1, "release", deadline=0.0)
    elif case == "nan-deadline":
        bad = ticket(1, "release", deadline=float("nan"))
    else:
        bad = ticket(1, "release", deadline=0.5)
        schedule.heartbeat(1.0)
    now = 1.0 if case == "past-deadline" else 0.0
    with pytest.raises(ScheduleFault) as info:
        schedule.issue_ticket(now, bad)
    assert info.value.classification == expected
    assert schedule.health(now).healthy is False
    if case != "second-release":
        assert schedule.samples_issued == 0


def test_ticket_after_finish_rejected_without_consuming_another_slot():
    schedule = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    release = schedule.issue_ticket(0.0, ticket(1, "release", deadline=50.0))
    finish_sample(schedule, release)
    finish_req = schedule.issue_ticket(0.0, ticket(2, "finish", deadline=50.0))
    finish_sample(schedule, finish_req)
    with pytest.raises(ScheduleFault) as info:
        schedule.issue_ticket(0.0, ticket(3, "position", deadline=50.0))
    assert info.value.classification == "ticket_after_finish"
    assert schedule.samples_issued == 2
    assert schedule.special_counts == (0, 1, 1, 0, 0, 0)


def test_ticket_while_sample_outstanding_faults_and_preserves_consumed_slot():
    schedule = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    pending = schedule.issue_periodic(0.5)
    with pytest.raises(ScheduleFault) as info:
        schedule.issue_ticket(0.5, ticket(1, "release", deadline=50.0))
    assert info.value.classification == "request_outstanding"
    report = schedule.failure_report()
    assert isinstance(report, FailureReport)
    assert report.classification == "request_outstanding"
    assert report.samples_issued == 1 and report.samples_completed == 0
    assert report.periodic_count == 1 and report.gate_count == 0
    assert report.outstanding is True
    assert schedule.outstanding == pending
    assert schedule.health(0.5).healthy is False


# ---------------------------------------------------------------------------
# D108 periodic cadence, no catch-up, gate separation
# ---------------------------------------------------------------------------


def test_periodic_ticks_are_anchored_and_early_request_denied():
    schedule = make_schedule(
        owner_deadline=100.0,
        freshness=100.0,
        heartbeat=100.0,
        start=10.0,
    )
    with pytest.raises(ScheduleFault) as info:
        schedule.issue_periodic(math.nextafter(10.5, -math.inf))
    assert info.value.classification == "request_not_due"
    assert info.value.cutoff == 10.5
    assert schedule.samples_issued == 0
    assert schedule.health(10.4).healthy is False

    ticks = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0, start=10.0)
    issued = []
    for tick in (10.5, 11.0, 11.5):
        req = ticks.issue_periodic(tick)
        assert req.reason == "periodic" and req.request is None
        assert req.issued_at == tick
        assert req.deadline == 100.0
        issued.append(req)
        finish_sample(ticks, req, now=tick)
    assert [req.sequence for req in issued] == [1, 2, 3]
    assert ticks.periodic_count == 3
    assert PERIODIC_STEP_S == 0.5


def test_periodic_no_catch_up_burst_and_minimum_spacing():
    anchor = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    first = anchor.issue_periodic(0.5)
    finish_sample(anchor, first)
    second = anchor.issue_periodic(1.0)
    finish_sample(anchor, second)
    third = anchor.issue_periodic(1.5)
    finish_sample(anchor, third)
    assert [first.sequence, second.sequence, third.sequence] == [1, 2, 3]

    late = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    req = late.issue_periodic(3.2)
    finish_sample(late, req)
    with pytest.raises(ScheduleFault) as info:
        late.issue_periodic(3.5)
    assert info.value.classification == "request_not_due"
    assert late.samples_issued == 1

    late_next = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    req = late_next.issue_periodic(3.2)
    finish_sample(late_next, req)
    with pytest.raises(ScheduleFault) as info:
        late_next.issue_periodic(3.9)
    assert info.value.classification == "request_not_due"
    late_ok = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    req = late_ok.issue_periodic(3.2)
    finish_sample(late_ok, req)
    nxt = late_ok.issue_periodic(4.0)
    assert nxt.sequence == 2
    finish_sample(late_ok, nxt)
    assert late_ok.samples_issued == 2

    spacing = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    req = spacing.issue_periodic(0.7)
    finish_sample(spacing, req)
    with pytest.raises(ScheduleFault) as info:
        spacing.issue_periodic(1.0)
    assert info.value.classification == "request_not_due"
    spacing_ok = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    req = spacing_ok.issue_periodic(0.7)
    finish_sample(spacing_ok, req)
    nxt = spacing_ok.issue_periodic(1.5)
    assert nxt.sequence == 2
    finish_sample(spacing_ok, nxt)


def test_skipped_periods_never_become_credits():
    schedule = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    first = schedule.issue_periodic(10.2)
    finish_sample(schedule, first)
    assert first.sequence == 1
    for blocked in (10.5, 10.9):
        probe = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
        probe_first = probe.issue_periodic(10.2)
        finish_sample(probe, probe_first)
        with pytest.raises(ScheduleFault) as info:
            probe.issue_periodic(blocked)
        assert info.value.classification == "request_not_due"
        assert probe.samples_issued == 1
    second = schedule.issue_periodic(11.0)
    assert second.sequence == 2
    finish_sample(schedule, second)
    assert schedule.periodic_count == 2
    assert schedule.samples_issued == 2


def test_gate_and_periodic_requests_never_substitute():
    schedule = make_schedule(
        positions=1, owner_deadline=100.0, freshness=100.0, heartbeat=100.0
    )
    release = schedule.issue_ticket(0.0, ticket(1, "release", deadline=50.0))
    finish_sample(schedule, release)
    periodic = schedule.issue_periodic(0.5)
    assert periodic.reason == "periodic" and periodic.request is None
    finish_sample(schedule, periodic)
    gate = schedule.issue_ticket(
        0.6, ticket(2, "position", deadline=50.0, position=1)
    )
    assert gate.reason == "gate"
    assert gate.request == RequestCorrelation(1, "position")
    finish_sample(schedule, gate)
    assert schedule.periodic_count == 1 and schedule.gate_count == 1
    next_periodic = schedule.issue_periodic(1.0)
    assert next_periodic.reason == "periodic"
    assert next_periodic.sequence == 4
    finish_sample(schedule, next_periodic)
    assert schedule.gate_count == 1 and schedule.periodic_count == 2


# ---------------------------------------------------------------------------
# Deadlines, freshness, heartbeats, evidence and completion
# ---------------------------------------------------------------------------


def test_request_deadline_is_minimum_of_applicable_deadline_and_heartbeat_at_issue():
    owner_schedule = make_schedule(
        owner_deadline=3.0, freshness=100.0, heartbeat=100.0
    )
    periodic = owner_schedule.issue_periodic(0.5)
    assert periodic.deadline == 3.0
    ticket_schedule = make_schedule(
        owner_deadline=3.0, freshness=100.0, heartbeat=100.0
    )
    release = ticket_schedule.issue_ticket(0.5, ticket(1, "release", deadline=2.5))
    assert release.deadline == 2.5
    late_ticket = make_schedule(
        owner_deadline=3.0, freshness=100.0, heartbeat=100.0
    )
    release2 = late_ticket.issue_ticket(0.5, ticket(1, "release", deadline=10.0))
    assert release2.deadline == 3.0
    heartbeat_schedule = make_schedule(
        owner_deadline=100.0, freshness=100.0, heartbeat=2.0
    )
    periodic2 = heartbeat_schedule.issue_periodic(0.5)
    assert periodic2.deadline == 2.0
    with pytest.raises(ScheduleFault) as info:
        finish_sample(heartbeat_schedule, periodic2, now=2.0)
    assert info.value.classification == "heartbeat_expired"
    assert info.value.cutoff == 2.0


def test_floating_boundaries_and_expiry_equality():
    schedule = make_schedule(owner_deadline=5.0, freshness=10.0, heartbeat=10.0)
    req = schedule.issue_ticket(0.5, ticket(1, "release", deadline=1.0))
    before = math.nextafter(1.0, -math.inf)
    done = schedule.complete(
        before,
        sequence=req.sequence,
        reason=req.reason,
        request=req.request,
        collection_start=0.5,
        collection_end=before,
        collection_ok=True,
    )
    assert done.decided_at == before

    expired = make_schedule(owner_deadline=5.0, freshness=10.0, heartbeat=10.0)
    req = expired.issue_ticket(0.5, ticket(1, "release", deadline=1.0))
    with pytest.raises(ScheduleFault) as info:
        finish_sample(expired, req, now=1.0)
    assert info.value.classification == "deadline_expired"
    assert info.value.cutoff == 1.0
    assert expired.samples_issued == 1 and expired.samples_completed == 0

    fresh = make_schedule(owner_deadline=100.0, freshness=2.0, heartbeat=100.0)
    req = fresh.issue_periodic(0.5)
    with pytest.raises(ScheduleFault) as info:
        fresh.complete(
            2.5,
            sequence=req.sequence,
            reason=req.reason,
            request=req.request,
            collection_start=0.5,
            collection_end=0.6,
            collection_ok=True,
        )
    assert info.value.classification == "stale_evidence"
    assert info.value.cutoff == 2.5
    fresh_ok = make_schedule(owner_deadline=100.0, freshness=2.0, heartbeat=100.0)
    req = fresh_ok.issue_periodic(0.5)
    done = fresh_ok.complete(
        math.nextafter(2.5, -math.inf),
        sequence=req.sequence,
        reason=req.reason,
        request=req.request,
        collection_start=0.5,
        collection_end=0.6,
        collection_ok=True,
    )
    assert done.freshness_cutoff == 2.5


def test_heartbeat_expiry_observer_loss_and_no_implicit_success():
    schedule = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=2.0)
    at_expiry = schedule.health(2.0)
    assert isinstance(at_expiry, HealthStatus)
    assert at_expiry.healthy is False
    assert at_expiry.classification == "heartbeat_expired"
    assert at_expiry.cutoff == 2.0
    # Pure health polling neither advanced the time baseline nor latched.
    pending = schedule.issue_periodic(0.5)
    assert schedule.samples_issued == 1 and schedule.samples_completed == 0
    assert schedule.health(1.999).healthy is True
    with pytest.raises(ScheduleFault) as info:
        schedule.complete(
            2.0,
            sequence=pending.sequence,
            reason=pending.reason,
            request=pending.request,
            collection_start=0.5,
            collection_end=1.0,
            collection_ok=True,
        )
    assert info.value.classification == "heartbeat_expired"
    assert schedule.samples_completed == 0
    report = schedule.failure_report()
    assert report.samples_issued == 1 and report.samples_completed == 0
    assert report.classification == "heartbeat_expired"

    late_hb = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=2.0)
    with pytest.raises(ScheduleFault) as info:
        late_hb.heartbeat(2.0)
    assert info.value.classification == "heartbeat_expired"

    renew = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=2.0)
    assert renew.health(0.0).healthy is True
    renew.heartbeat(1.5)
    assert renew.heartbeat_cutoff == 3.5
    assert renew.health(3.499).healthy is True
    assert renew.health(3.5).healthy is False


def test_heartbeat_renewal_never_extends_frozen_request_deadline():
    schedule = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=2.0)
    req = schedule.issue_periodic(0.5)
    assert req.deadline == 2.0
    schedule.heartbeat(1.5)
    assert schedule.heartbeat_cutoff == 3.5
    assert req.deadline == 2.0
    with pytest.raises(ScheduleFault) as info:
        finish_sample(schedule, req, now=2.0)
    assert info.value.classification == "heartbeat_expired"
    assert info.value.cutoff == 2.0
    assert schedule.samples_issued == 1 and schedule.samples_completed == 0


def test_freshness_cutoff_is_explicit_for_grant_time_rechecks():
    schedule = make_schedule(owner_deadline=100.0, freshness=2.0, heartbeat=100.0)
    req = schedule.issue_periodic(0.5)
    done = schedule.complete(
        1.5,
        sequence=req.sequence,
        reason=req.reason,
        request=req.request,
        collection_start=1.2,
        collection_end=1.4,
        collection_ok=True,
    )
    assert schedule.freshness_cutoff == 3.2
    assert done.freshness_cutoff == 3.2
    assert schedule.health(3.199).freshness_cutoff == 3.2
    cutoff = schedule.freshness_cutoff
    assert math.nextafter(cutoff, -math.inf) < cutoff
    assert not (cutoff < cutoff)

    stale = make_schedule(owner_deadline=100.0, freshness=2.0, heartbeat=100.0)
    req = stale.issue_periodic(0.5)
    with pytest.raises(ScheduleFault) as info:
        stale.complete(
            3.2,
            sequence=req.sequence,
            reason=req.reason,
            request=req.request,
            collection_start=1.2,
            collection_end=1.4,
            collection_ok=True,
        )
    assert info.value.classification == "stale_evidence"
    assert info.value.cutoff == 3.2


def test_stale_collection_and_decision_contracts():
    def issued():
        schedule = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
        req = schedule.issue_periodic(0.5)
        return schedule, req

    for kwargs, expected in (
        (
            dict(now=0.5, collection_start=0.4, collection_end=0.5),
            "collection_before_issue",
        ),
        (
            dict(now=0.75, collection_start=0.5, collection_end=1.0),
            "collection_after_decision",
        ),
        (
            dict(now=0.8, collection_start=0.7, collection_end=0.6),
            "evidence_regression",
        ),
    ):
        schedule, req = issued()
        with pytest.raises(ScheduleFault) as info:
            schedule.complete(
                kwargs["now"],
                sequence=req.sequence,
                reason=req.reason,
                request=req.request,
                collection_start=kwargs["collection_start"],
                collection_end=kwargs["collection_end"],
                collection_ok=True,
            )
        assert info.value.classification == expected
        assert schedule.samples_completed == 0

    schedule, req = issued()
    ok = schedule.complete(
        0.5,
        sequence=req.sequence,
        reason=req.reason,
        request=req.request,
        collection_start=0.5,
        collection_end=0.5,
        collection_ok=True,
    )
    assert isinstance(ok, CompletedSample)
    assert ok.collection_start == req.issued_at and ok.collection_end == ok.decided_at


def test_slow_completion_and_expired_pending_work_fail():
    schedule = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    release = schedule.issue_ticket(0.5, ticket(1, "release", deadline=2.0))
    with pytest.raises(ScheduleFault) as info:
        finish_sample(schedule, release, now=2.5)
    assert info.value.classification == "deadline_expired"
    assert info.value.cutoff == 2.0
    assert schedule.samples_issued == 1 and schedule.samples_completed == 0
    assert schedule.failure_report().outstanding is True
    assert schedule.health(1.0).healthy is False


@pytest.mark.parametrize(
    "mutate",
    [
        lambda req: dict(sequence=req.sequence + 1, reason=req.reason, request=req.request),
        lambda req: dict(sequence=req.sequence, reason="periodic", request=req.request),
        lambda req: dict(
            sequence=req.sequence,
            reason=req.reason,
            request=RequestCorrelation(1, "motion"),
        ),
        lambda req: dict(sequence=req.sequence, reason=req.reason, request=object()),
        lambda req: dict(sequence=True, reason=req.reason, request=req.request),
    ],
)
def test_wrong_sample_identity_rejected_without_success(mutate):
    schedule = make_schedule(
        positions=1, owner_deadline=100.0, freshness=100.0, heartbeat=100.0
    )
    release = schedule.issue_ticket(0.0, ticket(1, "release", deadline=50.0))
    finish_sample(schedule, release)
    gate = schedule.issue_ticket(0.5, ticket(2, "position", deadline=50.0))
    fields = mutate(gate)
    with pytest.raises(ScheduleFault) as info:
        schedule.complete(
            0.5,
            sequence=fields["sequence"],
            reason=fields["reason"],
            request=fields["request"],
            collection_start=0.5,
            collection_end=0.5,
            collection_ok=True,
        )
    assert info.value.classification == "sample_mismatch"
    assert schedule.samples_completed == 1
    assert schedule.outstanding == gate


def test_duplicate_completion_has_no_success():
    schedule = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    req = schedule.issue_periodic(0.5)
    finish_sample(schedule, req)
    with pytest.raises(ScheduleFault) as info:
        finish_sample(schedule, req)
    assert info.value.classification == "no_outstanding"
    assert schedule.samples_completed == 1
    fresh = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    with pytest.raises(ScheduleFault) as info:
        fresh.complete(
            0.0,
            sequence=1,
            reason="prelaunch",
            request=None,
            collection_start=0.0,
            collection_end=0.0,
            collection_ok=True,
        )
    assert info.value.classification == "no_outstanding"
    assert fresh.samples_completed == 0


def test_failed_collection_latches_and_preserves_consumed_slot():
    allowance = AttemptAllowance(kind="reference", positions=0)
    before = usage_tuple(allowance)
    schedule = make_schedule(
        owner_deadline=100.0, freshness=100.0, heartbeat=100.0, allowance=allowance
    )
    req = schedule.issue_periodic(0.5)
    with pytest.raises(ScheduleFault) as info:
        finish_sample(schedule, req, ok=False)
    assert info.value.classification == "failed_collection"
    report = schedule.failure_report()
    assert report.samples_issued == 1 and report.samples_completed == 0
    assert report.periodic_count == 1
    assert report.outstanding is True
    for call in (
        lambda: schedule.heartbeat(0.6),
        lambda: schedule.issue_periodic(1.0),
        lambda: schedule.issue_special(1.0, "prelaunch"),
        lambda: schedule.issue_ticket(1.0, ticket(1, "release")),
        lambda: finish_sample(schedule, req, now=0.6),
    ):
        with pytest.raises(ScheduleFault) as later:
            call()
        assert later.value.classification == "schedule_faulted"
    assert schedule.samples_issued == 1 and schedule.samples_completed == 0
    assert usage_tuple(allowance) == before


def test_one_outstanding_sample_blocks_issues_but_heartbeat_is_allowed():
    schedule = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    req = schedule.issue_periodic(0.5)
    schedule.heartbeat(0.6)
    assert schedule.heartbeat_cutoff == 100.6
    assert schedule.outstanding == req
    assert schedule.samples_completed == 0
    with pytest.raises(ScheduleFault) as info:
        schedule.issue_periodic(1.0)
    assert info.value.classification == "request_outstanding"
    assert schedule.samples_issued == 1


# ---------------------------------------------------------------------------
# Special slots, lifecycle and shutdown accounting
# ---------------------------------------------------------------------------


def test_prelaunch_fault_and_shutdown_slots_accounted_once():
    schedule = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    prelaunch = schedule.issue_special(0.0, "prelaunch")
    finish_sample(schedule, prelaunch)
    release = schedule.issue_ticket(0.0, ticket(1, "release", deadline=50.0))
    finish_sample(schedule, release)
    fault_sample = schedule.issue_special(0.0, "fault")
    finish_sample(schedule, fault_sample)
    finish_req = schedule.issue_ticket(0.0, ticket(2, "finish", deadline=50.0))
    assert finish_req.request == RequestCorrelation(1, "finish")
    assert finish_req.reason == "finish"
    finish_sample(schedule, finish_req)
    drain = schedule.issue_special(0.0, "drain")
    finish_sample(schedule, drain)
    closeout = schedule.issue_special(0.0, "closeout")
    finish_sample(schedule, closeout)
    assert schedule.slot_counts == (0, 0, 1, 1, 1, 1, 1, 1)
    assert schedule.special_counts == (1, 1, 1, 1, 1, 1)
    assert schedule.samples_issued == schedule.samples_completed == 6
    report = schedule.failure_report()
    assert report.classification is None and report.detected_at is None
    assert report.samples_issued == 6 and report.samples_completed == 6
    assert report.special_counts == (1, 1, 1, 1, 1, 1)
    assert report.periodic_count == 0 and report.gate_count == 0
    with pytest.raises(ScheduleFault) as info:
        schedule.issue_special(0.0, "drain")
    assert info.value.classification == "duplicate_slot"
    assert schedule.samples_issued == 6
    assert schedule.failure_report().classification == "duplicate_slot"


@pytest.mark.parametrize(
    "reason, expected",
    [
        ("drain", "invalid_order"),
        ("closeout", "invalid_order"),
        ("suspended_release", "invalid_argument"),
        ("finish", "invalid_argument"),
        ("gate", "invalid_argument"),
        ("periodic", "invalid_argument"),
        (1, "invalid_argument"),
    ],
)
def test_special_slot_input_and_order_denials(reason, expected):
    schedule = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    with pytest.raises(ScheduleFault) as info:
        schedule.issue_special(0.0, reason)
    assert info.value.classification == expected
    assert schedule.samples_issued == 0
    assert schedule.health(0.0).healthy is False


def test_prelaunch_after_release_rejected():
    schedule = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    release = schedule.issue_ticket(0.0, ticket(1, "release", deadline=50.0))
    finish_sample(schedule, release)
    with pytest.raises(ScheduleFault) as info:
        schedule.issue_special(0.0, "prelaunch")
    assert info.value.classification == "invalid_order"
    assert schedule.samples_issued == 1 and schedule.samples_completed == 1


def test_zero_work_attempt_for_both_kinds():
    for kind in ("reference", "action"):
        allowance = AttemptAllowance(kind=kind, positions=0)
        before = usage_tuple(allowance)
        schedule = make_schedule(
            kind=kind,
            positions=0,
            owner_deadline=100.0,
            freshness=100.0,
            heartbeat=100.0,
            allowance=allowance,
        )
        release = schedule.issue_ticket(
            0.0, ticket(1, "release", kind=kind, deadline=50.0)
        )
        finish_sample(schedule, release)
        finish_req = schedule.issue_ticket(
            0.0, ticket(2, "finish", kind=kind, deadline=50.0)
        )
        assert finish_req.request == RequestCorrelation(1, "finish")
        assert finish_req.reason == "finish"
        finish_sample(schedule, finish_req)
        assert schedule.samples_issued == schedule.samples_completed == 2
        assert schedule.gate_count == 0
        assert schedule.special_counts == (0, 1, 1, 0, 0, 0)
        assert schedule.health(0.0).healthy is True
        assert usage_tuple(allowance) == before


def test_39_position_maximum_for_both_kinds():
    for kind in ("reference", "action"):
        allowance = AttemptAllowance(kind=kind, positions=39)
        before = usage_tuple(allowance)
        schedule = make_schedule(
            kind=kind,
            positions=39,
            owner_deadline=1000.0,
            freshness=1000.0,
            heartbeat=1000.0,
            allowance=allowance,
        )
        sequences = []
        release = schedule.issue_ticket(
            0.0, ticket(1, "release", kind=kind, deadline=900.0)
        )
        sequences.append(release.sequence)
        finish_sample(schedule, release)
        for position in range(1, 40):
            position_ticket = 2 * position
            position_req = schedule.issue_ticket(
                position_ticket - 1,
                ticket(
                    position_ticket,
                    "position",
                    kind=kind,
                    deadline=900.0,
                    position=position,
                ),
            )
            assert position_req.request == RequestCorrelation(
                position_ticket - 1, "position"
            )
            sequences.append(position_req.sequence)
            finish_sample(schedule, position_req, now=position_ticket - 1)
            exit_ticket = position_ticket + 1
            exit_req = schedule.issue_ticket(
                exit_ticket - 1,
                ticket(
                    exit_ticket,
                    "unit_exit",
                    kind=kind,
                    deadline=900.0,
                    position=position,
                ),
            )
            assert exit_req.request == RequestCorrelation(
                exit_ticket - 1, "unit_exit"
            )
            sequences.append(exit_req.sequence)
            finish_sample(schedule, exit_req, now=exit_ticket - 1)
        finish_req = schedule.issue_ticket(
            79.0, ticket(80, "finish", kind=kind, deadline=900.0)
        )
        assert finish_req.request == RequestCorrelation(79, "finish")
        sequences.append(finish_req.sequence)
        finish_sample(schedule, finish_req, now=79.0)
        assert sequences == list(range(1, 81))
        assert schedule.samples_issued == schedule.samples_completed == 80
        assert schedule.gate_count == 78
        assert schedule.special_counts == (0, 1, 1, 0, 0, 0)
        assert schedule.health(79.0).classification is None
        assert usage_tuple(allowance) == before


# ---------------------------------------------------------------------------
# Quota denial, regression, invalid state and bounded reporting
# ---------------------------------------------------------------------------


def test_quota_denial_preserves_counts_and_writer_charges():
    allowance = AttemptAllowance(kind="reference", positions=0)
    before = usage_tuple(allowance)
    schedule = make_schedule(
        kind="reference",
        positions=0,
        owner_deadline=1000.0,
        freshness=1000.0,
        heartbeat=1000.0,
        allowance=allowance,
    )
    limit = 81
    assert schedule.periodic_limit == limit
    assert allowance.sample_limit == ATTEMPT_SAMPLE_SLOTS == limit + 6
    for index in range(limit):
        tick = (index + 1) * PERIODIC_STEP_S
        req = schedule.issue_periodic(tick)
        assert req.sequence == index + 1
        finish_sample(schedule, req, now=tick)
    assert schedule.samples_issued == schedule.samples_completed == limit
    assert schedule.periodic_count == limit
    next_tick = (limit + 1) * PERIODIC_STEP_S
    with pytest.raises(ScheduleFault) as info:
        schedule.issue_periodic(next_tick)
    assert info.value.classification == "quota_denied"
    assert schedule.samples_issued == schedule.samples_completed == limit
    report = schedule.failure_report()
    assert report.classification == "quota_denied"
    assert report.samples_issued == limit and report.samples_completed == limit
    assert report.periodic_count == limit and report.gate_count == 0
    assert report.special_counts == (0, 0, 0, 0, 0, 0)
    assert usage_tuple(allowance) == before


def test_zero_based_attempt_ordinals_match_quota_and_codec():
    for kind, count in (("reference", 64), ("action", 128)):
        for ordinal in range(count):
            schedule = make_schedule(kind=kind, ordinal=ordinal)
            request = schedule.issue_special(0.0, "prelaunch")
            assert request.ordinal == ordinal
            record = SampleRequest(
                kind=kind,
                ordinal=ordinal,
                reason="prelaunch",
                sequence=1,
                request=None,
                issued_at=0.0,
                deadline=1.0,
            )
            assert record.ordinal == ordinal
        with pytest.raises(ValueError):
            make_schedule(kind=kind, ordinal=count)
        with pytest.raises(ValueError):
            SampleRequest(
                kind=kind,
                ordinal=count,
                reason="prelaunch",
                sequence=1,
                request=None,
                issued_at=0.0,
                deadline=1.0,
            )


@pytest.mark.parametrize("kind", ("reference", "action"))
def test_periodic_category_ceiling_denies_before_issue_both_kinds(kind):
    allowance = AttemptAllowance(kind=kind, positions=0)
    before = usage_tuple(allowance)
    schedule = make_schedule(
        kind=kind,
        positions=0,
        owner_deadline=1000.0,
        freshness=1000.0,
        heartbeat=1000.0,
        allowance=allowance,
    )
    assert schedule.periodic_limit == 81
    for index in range(81):
        tick = (index + 1) * PERIODIC_STEP_S
        request = schedule.issue_periodic(tick)
        finish_sample(schedule, request, now=tick)
    assert schedule.periodic_count == 81
    assert schedule.samples_issued == schedule.samples_completed == 81
    with pytest.raises(ScheduleFault) as info:
        schedule.issue_periodic(41.0)
    assert info.value.classification == "quota_denied"
    report = schedule.failure_report()
    assert report.classification == "quota_denied"
    assert report.periodic_count == 81 and report.gate_count == 0
    assert report.special_counts == (0, 0, 0, 0, 0, 0)
    assert report.samples_issued == report.samples_completed == 81
    assert report.outstanding is False
    assert usage_tuple(allowance) == before


@pytest.mark.parametrize("kind, gate_limit", [("reference", 5), ("action", 27)])
def test_gate_category_ceiling_denies_before_issue_both_kinds(kind, gate_limit):
    allowance = AttemptAllowance(kind=kind, positions=1)
    before = usage_tuple(allowance)
    schedule = make_schedule(
        kind=kind,
        positions=1,
        owner_deadline=100.0,
        freshness=100.0,
        heartbeat=100.0,
        allowance=allowance,
    )
    assert schedule.gate_limit == gate_limit
    release = schedule.issue_ticket(
        0.0, ticket(1, "release", kind=kind, deadline=50.0)
    )
    finish_sample(schedule, release)
    for index in range(gate_limit):
        gate = schedule.issue_ticket(
            0.0,
            ticket(
                index + 2,
                "position",
                kind=kind,
                deadline=50.0,
                position=1,
            ),
        )
        assert gate.reason == "gate"
        assert gate.request == RequestCorrelation(index + 1, "position")
        finish_sample(schedule, gate, now=0.0)
    assert schedule.gate_count == gate_limit
    assert schedule.periodic_count == 0
    assert schedule.samples_issued == schedule.samples_completed == gate_limit + 1
    with pytest.raises(ScheduleFault) as info:
        schedule.issue_ticket(
            0.0,
            ticket(
                gate_limit + 2,
                "position",
                kind=kind,
                deadline=50.0,
                position=1,
            ),
        )
    assert info.value.classification == "quota_denied"
    report = schedule.failure_report()
    assert report.classification == "quota_denied"
    assert report.gate_count == gate_limit and report.periodic_count == 0
    assert report.special_counts == (0, 1, 0, 0, 0, 0)
    assert report.samples_issued == report.samples_completed == gate_limit + 1
    assert report.outstanding is False
    assert usage_tuple(allowance) == before


@pytest.mark.parametrize("kind", ("reference", "action"))
def test_zero_position_gate_denied_before_issue(kind):
    allowance = AttemptAllowance(kind=kind, positions=0)
    before = usage_tuple(allowance)
    schedule = make_schedule(
        kind=kind,
        positions=0,
        owner_deadline=100.0,
        freshness=100.0,
        heartbeat=100.0,
        allowance=allowance,
    )
    assert schedule.gate_limit == 0
    release = schedule.issue_ticket(
        0.0, ticket(1, "release", kind=kind, deadline=50.0)
    )
    finish_sample(schedule, release)
    with pytest.raises(ScheduleFault) as info:
        schedule.issue_ticket(
            0.0,
            ticket(2, "position", kind=kind, deadline=50.0, position=1),
        )
    assert info.value.classification == "quota_denied"
    report = schedule.failure_report()
    assert report.classification == "quota_denied"
    assert report.gate_count == 0 and report.periodic_count == 0
    assert report.special_counts == (0, 1, 0, 0, 0, 0)
    assert report.samples_issued == report.samples_completed == 1
    assert report.outstanding is False
    assert usage_tuple(allowance) == before


@pytest.mark.parametrize(
    "kind, periodic_limit, gate_limit",
    [
        ("reference", 81 + 39 * 160, 39 * 5),
        ("action", 81 + 39 * 640, 39 * 27),
    ],
)
def test_full_legal_maxima_both_kinds_and_category_denial(
    kind, periodic_limit, gate_limit
):
    allowance = AttemptAllowance(kind=kind, positions=39)
    before = usage_tuple(allowance)
    schedule = make_schedule(
        kind=kind,
        positions=39,
        owner_deadline=20000.0,
        freshness=20000.0,
        heartbeat=20000.0,
        allowance=allowance,
    )
    assert schedule.periodic_limit == periodic_limit
    assert schedule.gate_limit == gate_limit
    assert schedule.sample_limit == periodic_limit + gate_limit + 6
    prelaunch = schedule.issue_special(0.0, "prelaunch")
    finish_sample(schedule, prelaunch)
    release = schedule.issue_ticket(
        0.0, ticket(1, "release", kind=kind, deadline=20000.0)
    )
    finish_sample(schedule, release)
    for index in range(1, periodic_limit + 1):
        tick = index * PERIODIC_STEP_S
        request = schedule.issue_periodic(tick)
        finish_sample(schedule, request, now=tick)
    last_tick = periodic_limit * PERIODIC_STEP_S
    for index in range(gate_limit):
        stage = "position" if index % 2 == 0 else "unit_exit"
        gate = schedule.issue_ticket(
            last_tick,
            ticket(
                index + 2,
                stage,
                kind=kind,
                deadline=20000.0,
                position=1,
            ),
        )
        assert gate.reason == "gate"
        finish_sample(schedule, gate, now=last_tick)
    fault_sample = schedule.issue_special(last_tick, "fault")
    finish_sample(schedule, fault_sample, now=last_tick)
    finish_ticket = gate_limit + 2
    finish_req = schedule.issue_ticket(
        last_tick,
        ticket(finish_ticket, "finish", kind=kind, deadline=20000.0),
    )
    assert finish_req.request == RequestCorrelation(finish_ticket - 1, "finish")
    finish_sample(schedule, finish_req, now=last_tick)
    drain = schedule.issue_special(last_tick, "drain")
    finish_sample(schedule, drain, now=last_tick)
    closeout = schedule.issue_special(last_tick, "closeout")
    finish_sample(schedule, closeout, now=last_tick)
    assert schedule.slot_counts == (
        periodic_limit,
        gate_limit,
        1,
        1,
        1,
        1,
        1,
        1,
    )
    assert schedule.samples_issued == schedule.samples_completed == schedule.sample_limit
    report = schedule.failure_report()
    assert report.classification is None
    assert report.samples_issued == schedule.sample_limit
    assert report.periodic_count == periodic_limit
    assert report.gate_count == gate_limit
    assert report.special_counts == (1, 1, 1, 1, 1, 1)
    assert schedule.health(last_tick).healthy is True
    with pytest.raises(ScheduleFault) as info:
        schedule.issue_periodic(last_tick + PERIODIC_STEP_S)
    assert info.value.classification == "quota_denied"
    final_report = schedule.failure_report()
    assert final_report.periodic_count == periodic_limit
    assert final_report.samples_issued == schedule.sample_limit
    assert final_report.samples_completed == schedule.sample_limit
    assert final_report.outstanding is False
    assert usage_tuple(allowance) == before


def test_time_regression_and_invalid_time_latch():
    schedule = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    req = schedule.issue_periodic(1.0)
    with pytest.raises(ScheduleFault) as info:
        schedule.heartbeat(0.9)
    assert info.value.classification == "time_regression"
    assert schedule.health(1.0).healthy is False
    assert schedule.health(1.0).classification == "time_regression"
    with pytest.raises(ScheduleFault) as later:
        schedule.heartbeat(1.1)
    assert later.value.classification == "schedule_faulted"
    assert schedule.failure_report().classification == "time_regression"
    assert schedule.samples_issued == 1 and schedule.samples_completed == 0

    for bad in (float("nan"), float("inf"), -1.0, -0.0, True, "1.0", None):
        fresh = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
        with pytest.raises(ScheduleFault) as info:
            fresh.issue_special(bad, "prelaunch")
        assert info.value.classification == "invalid_time"
        assert fresh.samples_issued == 0
    before_start = make_schedule(
        owner_deadline=100.0, freshness=100.0, heartbeat=100.0, start=5.0
    )
    with pytest.raises(ScheduleFault) as info:
        before_start.heartbeat(4.999)
    assert info.value.classification == "invalid_time"


def test_health_is_pure_failure_report_is_bounded_and_owner_deadline_exclusive():
    schedule = make_schedule(
        owner_deadline=10.0, freshness=5.0, heartbeat=100.0
    )
    future = schedule.health(10.0)
    assert future.healthy is False
    assert future.classification == "owner_deadline_expired"
    assert future.cutoff == 10.0
    # Pure polling did not latch or advance shared time.
    req = schedule.issue_special(0.0, "prelaunch")
    assert schedule.faulted is False
    finish_sample(schedule, req)
    schedule.heartbeat(0.5)
    early = schedule.health(0.4)
    assert early.healthy is False and early.classification == "time_regression"
    # Pure time-regression polling did not latch or advance time either.
    schedule.heartbeat(0.6)
    invalid = schedule.health(float("nan"))
    assert invalid.healthy is False and invalid.classification == "invalid_time"
    schedule.heartbeat(0.7)
    healthy = schedule.health(0.8)
    assert healthy.healthy is True
    assert healthy.classification is None
    assert healthy.cutoff == 10.0
    assert healthy.freshness_cutoff == 5.0
    assert healthy.heartbeat_cutoff == 100.7
    assert healthy.owner_deadline == 10.0
    assert healthy.outstanding is False
    assert healthy.samples_issued == healthy.samples_completed == 1

    failing = make_schedule(owner_deadline=100.0, freshness=100.0, heartbeat=100.0)
    before = failing.failure_report()
    assert before.classification is None and before.detected_at is None
    assert before.special_counts == (0, 0, 0, 0, 0, 0)
    with pytest.raises(ScheduleFault) as info:
        failing.issue_periodic(0.1)
    assert info.value.classification == "request_not_due"
    report = failing.failure_report()
    assert report.classification in FAULT_CLASSIFICATIONS
    assert report.classification == "request_not_due"
    assert report.detected_at == 0.1 and report.cutoff == 0.5
    assert report.samples_issued == 0 and report.samples_completed == 0
    assert set(var.name for var in dataclasses.fields(report)) == {
        "classification",
        "detected_at",
        "cutoff",
        "owner_deadline",
        "heartbeat_cutoff",
        "freshness_cutoff",
        "samples_issued",
        "samples_completed",
        "periodic_count",
        "gate_count",
        "special_counts",
        "outstanding",
    }
    assert SAMPLE_REASONS == REASONS
    assert set(SPECIAL_REASONS) | {"periodic", "gate"} == set(SAMPLE_REASONS)
    assert "token" not in " ".join(FAULT_CLASSIFICATIONS)
    assert MAX_SEQUENCE == 49_152
