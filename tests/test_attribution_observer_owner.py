"""Temp-only synthetic tests for PRISM-TASK-0040 Part J owner observer exchanges.

Real 0050 handoff bindings/claims, real 0049 SampleSchedule requests, actual
0040I ObserverService with the synthetic 0046 provider, bounded in-memory Part H
fixtures and scripted in-memory H doubles. No live processes, host probes, disks
outside tmp_path, real ledger/archive, CLI, network, WORLD or inference. Fixture
readings are never experimental episodes or outcomes.
"""

from __future__ import annotations

import dataclasses
import hashlib
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import pytest

from prism import attribution_events as events
from prism import attribution_observer as observer
from prism import attribution_observer_channel as observer_channel
from prism import attribution_observer_owner as owner_mod
from prism import attribution_quota as quota
from prism import attribution_sample as sample_codec
from prism import attribution_sample_stream as stream
from prism import attribution_schedule as schedule

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
import test_attribution_handoff as handoff_fixtures  # noqa: E402
import test_attribution_observer as observer_fixtures  # noqa: E402

_CANCEL = type("Cancel", (BaseException,), {})
_DEFAULT = object()


# --------------------------------------------------------------------------- #
# Fixture helpers
# --------------------------------------------------------------------------- #


def _scope(
    tmp_path: Path,
    label: str,
    *,
    kind: str = "reference",
    positions: int = 0,
) -> tuple[dict[str, Path], Any, Any]:
    base = tmp_path / label
    dirs = handoff_fixtures._dirs(base)
    binding = handoff_fixtures._owner(dirs, kind=kind, positions=positions)
    authority = handoff_fixtures._claim(dirs, binding)
    return dirs, binding, authority


def _event_binding(binding: Any) -> str:
    canonical = (
        f"{binding.kind}|{binding.ordinal:03d}|"
        f"{binding.manifest_sha256}|{binding.record_sha256}"
    ).encode("ascii")
    return hashlib.sha256(events._BINDING_DOMAIN + canonical).hexdigest()


def _schedule(binding: Any, authority: Any, *, now: float | None = None) -> Any:
    if now is None:
        now = time.monotonic()
    start = now - 1.0
    return schedule.SampleSchedule(
        kind=binding.kind,
        ordinal=binding.ordinal,
        positions=binding.planned_positions,
        attempt_start=start,
        owner_deadline=start + 120.0,
        freshness_timeout=60.0,
        heartbeat_timeout=60.0,
        allowance=authority.allowance,
    )


def _sample_payload(
    binding: Any,
    request: Any,
    *,
    previous: str | None,
    collection_start: float,
    collection_end: float,
    host: Any = _DEFAULT,
    host_failure: str | None = None,
    invocation: Any = _DEFAULT,
    invocation_failure: str | None = None,
    observer_job: Any = _DEFAULT,
    observer_failure: str | None = None,
    owner_member: Any = _DEFAULT,
    owner_failure: str | None = None,
    kind: str | None = None,
    ordinal: int | None = None,
    manifest: str | None = None,
    slot: str | None = None,
    sequence: int | None = None,
    reason: str | None = None,
    request_corr: Any = _DEFAULT,
    classification: str | None = None,
) -> bytes:
    seq = request.sequence if sequence is None else sequence
    use_kind = binding.kind if kind is None else kind
    use_ordinal = binding.ordinal if ordinal is None else ordinal
    use_manifest = binding.manifest_sha256 if manifest is None else manifest
    use_slot = binding.record_sha256 if slot is None else slot
    use_reason = request.reason if reason is None else reason
    use_request = request.request if request_corr is _DEFAULT else request_corr
    if invocation is _DEFAULT:
        invocation = None
    if observer_job is _DEFAULT:
        observer_job = observer_fixtures._job((observer_fixtures._member(20),))
    if owner_member is _DEFAULT:
        owner_member = observer_fixtures._member(30)
    if host is _DEFAULT:
        host = observer_fixtures._host(
            sequence=seq, start=collection_start, end=collection_end
        )
    if classification is None:
        classification = observer_fixtures._classify(
            host is not None,
            invocation,
            invocation_failure,
            observer_job,
            observer_failure,
            owner_member,
            owner_failure,
        )
    sample = sample_codec.ResourceSample(
        kind=use_kind,
        ordinal=use_ordinal,
        manifest_sha256=use_manifest,
        slot_sha256=use_slot,
        sequence=seq,
        reason=use_reason,
        classification=classification,
        request=use_request,
        collection_start=collection_start,
        collection_end=collection_end,
        previous_sha256=previous,
        host=host,
        host_failure=host_failure,
        invocation=invocation,
        invocation_failure=invocation_failure,
        observer=observer_job,
        observer_failure=observer_failure,
        owner=owner_member,
        owner_failure=owner_failure,
    )
    return sample_codec.encode_sample(sample)


def _ack_payload(
    *,
    binding_hex: str,
    ordinal: int,
    previous_hash: str,
    record_type: str,
    time_value: float,
    event: str | None = None,
    channel_sequence: int | None = None,
    position: int | None = None,
    sample_sequence: int | None = None,
    deadline: float | None = None,
    disposition: str | None = None,
    fault: str | None = None,
    record_previous: str | None = None,
    record_current: str | None = None,
    record_time: float | None = None,
    record_event: Any = _DEFAULT,
    record_type_override: str | None = None,
) -> bytes:
    code = (
        disposition
        if record_type == "gate_disposition"
        else fault
        if record_type == "fault"
        else None
    )
    raw = events._encode_raw(
        ordinal=ordinal,
        binding=bytes.fromhex(binding_hex),
        previous_hash=bytes.fromhex(previous_hash),
        record_type=record_type,
        time_value=time_value,
        event=event,
        channel_sequence=channel_sequence,
        position=position,
        sample_sequence=sample_sequence,
        deadline=deadline,
        code=code,
    )
    current = raw[-32:].hex() if record_current is None else record_current
    record = events.EventRecord(
        ordinal=ordinal,
        binding=binding_hex,
        time=time_value if record_time is None else record_time,
        record_type=record_type if record_type_override is None else record_type_override,
        event=event if record_event is _DEFAULT else record_event,
        channel_sequence=channel_sequence,
        position=position,
        sample_sequence=sample_sequence,
        deadline=deadline,
        code=code,
        previous_hash=previous_hash if record_previous is None else record_previous,
        current_hash=current,
    )
    return observer._encode_event_ack(record)


def _valid_ack(binding: Any, ordinal: int, previous_hash: str | None, **fields: Any) -> bytes:
    fields.setdefault("previous_hash", "0" * 64 if previous_hash is None else previous_hash)
    return _ack_payload(
        binding_hex=_event_binding(binding),
        ordinal=ordinal,
        **fields,
    )


class _ScriptServer:
    """Scripted nonblocking in-memory H server double."""

    def __init__(self) -> None:
        self.plans: list[list[Any]] = []
        self.current: deque[Any] = deque()
        self.offers: list[tuple[str, bytes, float]] = []
        self.sent_requests: list[Any] = []
        self.offer_calls = 0
        self.poll_calls = 0
        self.next_sequence = 1
        self.outstanding: Any = None
        self.finished = False
        self.fail_offer: BaseException | None = None
        self.fail_poll: BaseException | None = None
        self.custom_offer: Any = None
        self.on_offer: Any = None

    def add_plan(self, *responses: Any) -> None:
        self.plans.append(list(responses))

    def offer(self, operation: str, payload: bytes, deadline: float) -> Any:
        self.offer_calls += 1
        if self.fail_offer is not None:
            raise self.fail_offer
        if self.on_offer is not None:
            self.on_offer(self, operation, payload, deadline)
        request = observer_channel.ObserverRequest(
            sequence=self.next_sequence,
            operation=operation,
            deadline=deadline,
            payload=payload,
        )
        self.next_sequence += 1
        returned = request if self.custom_offer is None else self.custom_offer(request)
        self.outstanding = returned
        self.sent_requests.append(returned)
        self.offers.append((operation, payload, deadline))
        self.current = deque(self.plans.pop(0) if self.plans else [])
        return returned

    def poll_reply(self) -> Any:
        self.poll_calls += 1
        if self.fail_poll is not None:
            raise self.fail_poll
        if self.outstanding is None:
            raise OSError("script server has no outstanding request")
        if not self.current:
            return None
        action = self.current.popleft()
        if callable(action):
            action = action(self, self.outstanding)
        if action is None:
            return None
        if isinstance(action, BaseException):
            raise action
        if isinstance(action, bytes):
            reply = observer_channel.ObserverReply(
                request=self.outstanding, payload=action
            )
        else:
            reply = action
        self.outstanding = None
        req = getattr(reply, "request", None)
        if getattr(req, "operation", None) == "close":
            self.finished = True
        return reply


def _start_owner(owner: Any, server: _ScriptServer, binding: Any, *, at: float | None = None):
    when = time.monotonic() if at is None else at
    server.add_plan(
        _valid_ack(binding, 0, None, record_type="start", time_value=when)
    )
    owner.offer_event("start", time=when)
    result = owner.poll()
    assert type(result) is owner_mod.OwnerEventResult
    assert result.record.record_type == "start"
    assert result.record.ordinal == 0
    return result


def _started_owner(
    tmp_path: Path,
    label: str,
    *,
    kind: str = "reference",
    positions: int = 0,
    deadline_offset: float = 20.0,
):
    dirs, binding, authority = _scope(
        tmp_path, label, kind=kind, positions=positions
    )
    server = _ScriptServer()
    owner = owner_mod.ObserverOwner(
        server, binding, time.monotonic() + deadline_offset
    )
    start = _start_owner(owner, server, binding)
    return dirs, binding, authority, server, owner, start


# --------------------------------------------------------------------------- #
# Bounded in-memory H pipe and actual Part I service integration
# --------------------------------------------------------------------------- #


class _MemoryServer:
    def __init__(self, pipe: "_MemoryPipe") -> None:
        self._pipe = pipe

    @property
    def authenticated(self) -> bool:
        return True

    @property
    def finished(self) -> bool:
        with self._pipe._cond:
            return self._pipe.server_finished

    def offer(self, operation: str, payload: bytes, deadline: float) -> Any:
        with self._pipe._cond:
            if self._pipe.server_finished or self._pipe.server_outstanding is not None:
                raise OSError("memory server offer invalid")
            request = observer_channel.ObserverRequest(
                sequence=self._pipe.server_sequence,
                operation=operation,
                deadline=deadline,
                payload=payload,
            )
            self._pipe.server_sequence += 1
            self._pipe.server_outstanding = request
            self._pipe.requests.append(request)
            self._pipe._cond.notify_all()
            return request

    def poll_reply(self) -> Any:
        with self._pipe._cond:
            if not self._pipe.server_replies:
                return None
            request, payload = self._pipe.server_replies.popleft()
            if request is not self._pipe.server_outstanding:
                raise OSError("memory reply identity mismatch")
            self._pipe.server_outstanding = None
            reply = observer_channel.ObserverReply(request=request, payload=payload)
            if request.operation == "close":
                self._pipe.receipt_ready = True
                self._pipe.server_finished = True
            self._pipe._cond.notify_all()
            return reply


class _MemoryClient:
    def __init__(self, pipe: "_MemoryPipe") -> None:
        self._pipe = pipe
        self._outstanding: Any = None
        self._finished = False
        self._receipt_confirmed = False

    @property
    def receipt_confirmed(self) -> bool:
        with self._pipe._cond:
            return self._receipt_confirmed

    def try_receive(self) -> Any:
        with self._pipe._cond:
            if self._pipe.client_error is not None:
                raise self._pipe.client_error
            if self._finished or self._outstanding is not None:
                raise OSError("memory client receive invalid")
            if not self._pipe.requests:
                return None
            request = self._pipe.requests.popleft()
            self._outstanding = request
            return request

    def reply(self, request: Any, payload: bytes) -> None:
        with self._pipe._cond:
            if self._pipe.client_error is not None:
                raise self._pipe.client_error
            if self._finished or self._outstanding is not request:
                raise OSError("memory client reply invalid")
            self._pipe.server_replies.append((request, payload))
            self._outstanding = None
            if request.operation == "close":
                self._finished = True
            self._pipe._cond.notify_all()

    def poll_receipt(self) -> bool | None:
        with self._pipe._cond:
            if self._pipe.client_error is not None:
                raise self._pipe.client_error
            if not self._finished:
                raise OSError("memory client not finished")
            if self._receipt_confirmed:
                raise OSError("memory receipt already confirmed")
            if not self._pipe.receipt_ready:
                return None
            self._receipt_confirmed = True
            return True

    def fail(self, error: BaseException) -> None:
        with self._pipe._cond:
            self._pipe.client_error = error
            self._pipe._cond.notify_all()


class _MemoryPipe:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self.requests: deque[Any] = deque()
        self.server_replies: deque[tuple[Any, bytes]] = deque()
        self.server_sequence = 1
        self.server_outstanding: Any = None
        self.server_finished = False
        self.client_error: BaseException | None = None
        self.receipt_ready = False
        self.server = _MemoryServer(self)
        self.client = _MemoryClient(self)


def _poll_until(owner: Any, *, timeout: float = 8.0) -> Any:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = owner.poll()
        if result is not None:
            return result
        time.sleep(0.001)
    raise AssertionError("owner poll timed out")


def _memory_flow(
    tmp_path: Path,
    label: str,
    *,
    kind: str,
    positions: int,
    sample_work: bool = True,
    observer_failure: str | None = None,
) -> dict[str, Any]:
    dirs, binding, authority = _scope(
        tmp_path, label, kind=kind, positions=positions
    )
    pipe = _MemoryPipe()
    owner = owner_mod.ObserverOwner(pipe.server, binding, time.monotonic() + 20.0)
    native = observer_fixtures._FakeNative()
    service_deadline = time.monotonic() + 18.0
    service_summary: list[Any] = []
    service_errors: list[BaseException] = []

    def run_service() -> None:
        try:
            with observer.ObserverService(
                pipe.client,
                authority.reservation,
                authority.allowance,
                dirs["samples"],
                dirs["events"],
                service_deadline,
                probe=observer_fixtures._synth_probe(native),
            ) as service:
                service_summary.append(service.serve())
        except BaseException as exc:  # pragma: no cover - surfaced by assertions
            service_errors.append(exc)

    thread = threading.Thread(target=run_service, name="memory-observer-service")
    thread.start()
    sample_request = None
    sample_result = None
    schedule_obj = None
    response: dict[str, Any] = {
        "dirs": dirs,
        "binding": binding,
        "authority": authority,
        "pipe": pipe,
        "owner": owner,
        "native": native,
    }
    try:
        start_result = None
        owner.offer_event("start", time=time.monotonic())
        start_result = _poll_until(owner)
        assert type(start_result) is owner_mod.OwnerEventResult
        assert start_result.record.record_type == "start"
        response["start_result"] = start_result

        if sample_work:
            schedule_obj = _schedule(binding, authority, now=time.monotonic())
            sample_request = schedule_obj.issue_special(
                time.monotonic(), "prelaunch"
            )
            collection_start = time.monotonic()
            observer_job = (
                None if observer_failure is not None else observer_fixtures._job((observer_fixtures._member(20),))
            )
            owner.offer_sample(
                sample_request,
                collection_start=collection_start,
                invocation=None,
                invocation_failure=None,
                observer=observer_job,
                observer_failure=observer_failure,
                owner=observer_fixtures._member(30),
                owner_failure=None,
            )
            sample_result = _poll_until(owner)
            assert type(sample_result) is owner_mod.OwnerSampleResult
            decoded = sample_result.sample
            assert decoded.kind == kind
            assert decoded.ordinal == binding.ordinal
            assert decoded.manifest_sha256 == binding.manifest_sha256
            assert decoded.slot_sha256 == binding.record_sha256
            assert decoded.sequence == 1
            assert decoded.reason == "prelaunch"
            assert decoded.request is None
            assert decoded.invocation is None
            assert decoded.invocation_failure is None
            assert decoded.observer == observer_job
            assert decoded.observer_failure == observer_failure
            assert decoded.owner == observer_fixtures._member(30)
            assert decoded.owner_failure is None
            expected_class = "partial" if observer_failure is not None else "complete"
            assert decoded.classification == expected_class
            if observer_failure is None:
                assert decoded.host is not None
                assert decoded.host.host_memory.total_physical_bytes == 34_000_000_000
                assert decoded.host.nvidia[0].total_bytes == 8_000_000_000
                assert decoded.host.volume.total_bytes == 2_048_000_000_000
                schedule_obj.complete(
                    time.monotonic(),
                    sequence=sample_request.sequence,
                    reason=sample_request.reason,
                    request=sample_request.request,
                    collection_start=decoded.collection_start,
                    collection_end=decoded.collection_end,
                    collection_ok=True,
                )
            response["sample_request"] = sample_request
            response["sample_result"] = sample_result
            response["schedule"] = schedule_obj

        closure_time = time.monotonic()
        owner.offer_event("closure", time=closure_time)
        closure_result = _poll_until(owner)
        assert type(closure_result) is owner_mod.OwnerEventResult
        assert closure_result.record.record_type == "closure"
        response["closure_result"] = closure_result

        owner.offer_close()
        close_result = _poll_until(owner)
        assert type(close_result) is owner_mod.OwnerCloseResult
        thread.join(5.0)
        assert not thread.is_alive()
        assert service_errors == []
        assert len(service_summary) == 1
        assert service_summary[0] == close_result.summary
        assert pipe.client.receipt_confirmed is True
        assert pipe.server.finished is True
        response["close_result"] = close_result
        response["service_summary"] = service_summary[0]
        return response
    finally:
        if thread.is_alive():
            pipe.client.fail(OSError("test cleanup"))
            thread.join(5.0)
        assert not thread.is_alive()


# --------------------------------------------------------------------------- #
# Public surface and constructor contract
# --------------------------------------------------------------------------- #


def test_public_surface_constructor_validation_and_immutability(tmp_path: Path) -> None:
    assert owner_mod.__all__ == (
        "ObserverOwner",
        "OwnerCloseResult",
        "OwnerEventResult",
        "OwnerSampleResult",
    )
    dirs, binding, authority = _scope(tmp_path, "public", kind="reference", positions=0)
    server = _ScriptServer()
    deadline = time.monotonic() + 10.0
    owner = owner_mod.ObserverOwner(server, binding, deadline)
    assert owner is not None
    for result_type in (
        owner_mod.OwnerSampleResult,
        owner_mod.OwnerEventResult,
        owner_mod.OwnerCloseResult,
    ):
        assert result_type.__dataclass_params__.frozen is True
    with pytest.raises(TypeError):
        owner_mod.ObserverOwner(object(), binding, deadline)
    with pytest.raises(TypeError):
        owner_mod.ObserverOwner(server, object(), deadline)
    for bad_deadline in (0, 0.0, -1.0, True, float("nan"), float("inf"), "5"):
        with pytest.raises((TypeError, ValueError)):
            owner_mod.ObserverOwner(server, binding, bad_deadline)
    # Tampered non-canonical binding is rejected by recomputed digest checks.
    forged = dataclasses.replace(binding, planned_positions=39)
    object.__setattr__(forged, "digest", "0" * 64)
    with pytest.raises(ValueError):
        owner_mod.ObserverOwner(server, forged, deadline)


# --------------------------------------------------------------------------- #
# Real 0050/0049/0047/0040E/0040I integration through bounded memory H pipe
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("kind", ["reference", "action"])
@pytest.mark.parametrize("positions", [0, 39])
def test_real_components_memory_service_both_kinds_zero_and_full_positions(
    tmp_path: Path, kind: str, positions: int
) -> None:
    response = _memory_flow(
        tmp_path,
        f"real-{kind}-{positions}",
        kind=kind,
        positions=positions,
        sample_work=True,
    )
    binding = response["binding"]
    authority = response["authority"]
    dirs = response["dirs"]
    start_result = response["start_result"]
    sample_request = response["sample_request"]
    sample_result = response["sample_result"]
    closure_result = response["closure_result"]
    close_result = response["close_result"]
    summary = close_result.summary
    expected_binding = _event_binding(binding)

    assert start_result.record.ordinal == 0
    assert start_result.record.time >= 0.0
    assert start_result.record.binding == expected_binding
    assert closure_result.record.ordinal == 1
    assert closure_result.record.previous_hash == start_result.record.current_hash
    assert closure_result.record.binding == expected_binding
    assert sample_result.request is sample_request
    assert sample_result.sample.classification == "complete"
    assert len(sample_result.payload) <= sample_codec.MAX_SAMPLE_BYTES
    assert close_result.payload == observer._encode_close_reply(summary)
    assert summary.kind == kind
    assert summary.ordinal == binding.ordinal
    assert summary.manifest_sha256 == binding.manifest_sha256
    assert summary.slot_sha256 == binding.record_sha256
    assert summary.event_binding == expected_binding
    assert summary.sample_count == 1
    assert summary.sample_bytes == len(sample_result.payload)
    assert summary.sample_head == sample_result.payload[-32:].hex()
    assert summary.sample_charged_slots == 1
    assert summary.sample_charged_bytes == len(sample_result.payload)
    assert summary.event_count == 2
    assert summary.event_bytes == 2 * events.EVENT_RECORD_BYTES
    assert summary.event_head == closure_result.record.current_hash
    assert summary.event_charged_slots == 2
    assert summary.event_charged_bytes == 2 * events.EVENT_RECORD_BYTES

    usage = authority.allowance.usage()
    assert usage.samples_used == 1
    assert usage.sample_bytes_used == len(sample_result.payload)
    assert usage.events_used == 2
    assert usage.event_bytes_used == 2 * events.EVENT_RECORD_BYTES
    assert usage.reservation_attempted is True

    sample_inventory = stream.inspect_sample_stream(
        dirs["samples"],
        authority.reservation,
        positions=positions,
        expected_count=1,
        expected_final_sha256=summary.sample_head,
    )
    assert sample_inventory.state == "intact"
    assert sample_inventory.complete_count == 1
    assert sample_inventory.size == len(sample_result.payload)
    assert sample_inventory.last_verified_sha256 == summary.sample_head
    journal = events.inspect_event_journal(
        dirs["events"], authority.reservation, authority.allowance
    )
    assert journal.structurally_complete is True
    assert journal.closed is True
    assert journal.complete_records == 2
    assert journal.size == 2 * events.EVENT_RECORD_BYTES
    assert journal.binding == expected_binding
    assert journal.chain_head == closure_result.record.current_hash
    assert journal.markers == ("start", "closure")
    assert journal.pending_gate is None and journal.pending_finish is None
    assert (dirs["samples"] / stream.sample_stream_name(kind, binding.ordinal)).stat().st_size == len(sample_result.payload)
    assert (dirs["events"] / events.journal_name(kind, binding.ordinal)).stat().st_size == 2 * events.EVENT_RECORD_BYTES


@pytest.mark.parametrize("kind", ["reference", "action"])
def test_real_components_memory_service_zero_work(tmp_path: Path, kind: str) -> None:
    response = _memory_flow(
        tmp_path,
        f"zero-work-{kind}",
        kind=kind,
        positions=0,
        sample_work=False,
    )
    binding = response["binding"]
    authority = response["authority"]
    dirs = response["dirs"]
    close_result = response["close_result"]
    closure_result = response["closure_result"]
    summary = close_result.summary
    assert summary.sample_count == 0
    assert summary.sample_bytes == 0
    assert summary.sample_head is None
    assert summary.sample_charged_slots == 0
    assert summary.sample_charged_bytes == 0
    assert summary.event_count == 2
    assert summary.event_bytes == 2 * events.EVENT_RECORD_BYTES
    assert summary.event_head == closure_result.record.current_hash
    assert authority.allowance.usage().samples_used == 0
    assert authority.allowance.usage().events_used == 2
    sample_inventory = stream.inspect_sample_stream(
        dirs["samples"],
        authority.reservation,
        positions=0,
        expected_count=0,
        expected_final_sha256=None,
    )
    assert sample_inventory.state == "empty"
    assert sample_inventory.complete_count == 0
    assert sample_inventory.size == 0
    journal = events.inspect_event_journal(
        dirs["events"], authority.reservation, authority.allowance
    )
    assert journal.structurally_complete is True
    assert journal.complete_records == 2
    assert journal.markers == ("start", "closure")


def test_real_components_partial_reading_diagnostics_preserved(tmp_path: Path) -> None:
    response = _memory_flow(
        tmp_path,
        "partial-reading",
        kind="reference",
        positions=0,
        sample_work=True,
        observer_failure="timeout",
    )
    sample_result = response["sample_result"]
    assert type(sample_result) is owner_mod.OwnerSampleResult
    assert sample_result.sample.classification == "partial"
    assert sample_result.sample.classification != "complete"
    assert sample_result.sample.observer is None
    assert sample_result.sample.observer_failure == "timeout"
    assert sample_result.sample.host is not None
    summary = response["close_result"].summary
    assert summary.sample_count == 1
    assert summary.event_count == 2


# --------------------------------------------------------------------------- #
# Pending poll behavior and request validation
# --------------------------------------------------------------------------- #


def test_pending_poll_returns_none_only_without_reply(tmp_path: Path) -> None:
    _, binding, authority, server, owner, start = _started_owner(tmp_path, "pending")
    sched = _schedule(binding, authority, now=time.monotonic())
    request = sched.issue_special(time.monotonic(), "prelaunch")
    collection_start = time.monotonic()
    collection_end = time.monotonic()
    payload = _sample_payload(
        binding,
        request,
        previous=None,
        collection_start=collection_start,
        collection_end=collection_end,
    )
    before_polls = server.poll_calls
    server.add_plan(None, None, payload)
    owner.offer_sample(
        request,
        collection_start=collection_start,
        invocation=None,
        observer=observer_fixtures._job((observer_fixtures._member(20),)),
        owner=observer_fixtures._member(30),
    )
    started = time.monotonic()
    assert owner.poll() is None
    assert owner.poll() is None
    assert time.monotonic() - started < 0.5
    assert server.poll_calls == before_polls + 2
    result = owner.poll()
    assert type(result) is owner_mod.OwnerSampleResult
    assert server.poll_calls == before_polls + 3
    assert result.request is request
    assert result.sample.sequence == 1
    assert result.payload == payload
    assert [op for op, _, _ in server.offers] == ["event", "sample"]


def test_poll_without_outstanding_raises_and_latches(tmp_path: Path) -> None:
    dirs, binding, authority = _scope(tmp_path, "no-outstanding")
    server = _ScriptServer()
    owner = owner_mod.ObserverOwner(server, binding, time.monotonic() + 5.0)
    with pytest.raises(OSError):
        owner.poll()
    assert server.poll_calls == 0
    with pytest.raises(OSError):
        owner.offer_event("start", time=time.monotonic())
    assert server.offer_calls == 0


def test_sample_submission_validation_scope_sequence_issue_and_deadlines(
    tmp_path: Path,
) -> None:
    dirs, binding, authority = _scope(tmp_path, "submit", kind="reference", positions=0)

    def request_for(**overrides: Any) -> schedule.SampleRequest:
        now = time.monotonic()
        values: dict[str, Any] = {
            "kind": "reference",
            "ordinal": 0,
            "reason": "prelaunch",
            "sequence": 1,
            "request": None,
            "issued_at": now - 0.1,
            "deadline": now + 30.0,
        }
        values.update(overrides)
        return schedule.SampleRequest(**values)

    # Sample before any verified start event is denied without wire traffic.
    server = _ScriptServer()
    owner = owner_mod.ObserverOwner(server, binding, time.monotonic() + 10.0)
    with pytest.raises(OSError):
        owner.offer_sample(
            request_for(),
            collection_start=time.monotonic(),
            invocation=None,
            observer=observer_fixtures._job(),
            owner=observer_fixtures._member(30),
        )
    assert server.offer_calls == 0

    bad_cases = [
        ("wrong-kind", request_for(kind="action"), None),
        ("wrong-ordinal", request_for(ordinal=1), None),
        ("wrong-sequence", request_for(sequence=2), None),
        ("gate-without-request", request_for(reason="gate"), None),
        (
            "periodic-with-request",
            request_for(
                reason="periodic",
                request=sample_codec.RequestCorrelation(1, "position"),
            ),
            None,
        ),
        ("start-before-issue", request_for(), time.monotonic() - 1.0),
        ("start-in-future", request_for(), time.monotonic() + 2.0),
    ]
    for label, bad_request, bad_start in bad_cases:
        server = _ScriptServer()
        owner = owner_mod.ObserverOwner(server, binding, time.monotonic() + 10.0)
        _start_owner(owner, server, binding)
        offers_before = server.offer_calls
        start_value = time.monotonic() if bad_start is None else bad_start
        with pytest.raises(OSError):
            owner.offer_sample(
                bad_request,
                collection_start=start_value,
                invocation=None,
                observer=observer_fixtures._job(),
                owner=observer_fixtures._member(30),
            )
        assert server.offer_calls == offers_before, label
        # sticky after any rejection
        with pytest.raises(OSError):
            owner.offer_sample(
                request_for(),
                collection_start=time.monotonic(),
                invocation=None,
                observer=observer_fixtures._job(),
                owner=observer_fixtures._member(30),
            )

    # A request deadline equal to the current monotonic cutoff is expired:
    # equality is not accepted as a live deadline.
    boundary = time.monotonic()
    boundary_request = schedule.SampleRequest(
        kind="reference",
        ordinal=0,
        reason="prelaunch",
        sequence=1,
        request=None,
        issued_at=boundary - 1.0,
        deadline=boundary,
    )
    server = _ScriptServer()
    owner = owner_mod.ObserverOwner(server, binding, time.monotonic() + 10.0)
    _start_owner(owner, server, binding)
    before = server.offer_calls
    with pytest.raises(OSError):
        owner.offer_sample(
            boundary_request,
            collection_start=boundary - 0.5,
            invocation=None,
            observer=observer_fixtures._job(),
            owner=observer_fixtures._member(30),
        )
    assert server.offer_calls == before

    # Invalid component types are rejected before any offer.
    server = _ScriptServer()
    owner = owner_mod.ObserverOwner(server, binding, time.monotonic() + 10.0)
    _start_owner(owner, server, binding)
    before = server.offer_calls
    with pytest.raises(OSError):
        owner.offer_sample(
            object(),
            collection_start=time.monotonic(),
            invocation=None,
            observer=observer_fixtures._job(),
            owner=observer_fixtures._member(30),
        )
    assert server.offer_calls == before


# --------------------------------------------------------------------------- #
# Sample reply verification attacks and preserved partial diagnostics
# --------------------------------------------------------------------------- #


def test_sample_reply_validation_rehashed_substitutions_scope_end_and_echo(
    tmp_path: Path,
) -> None:
    dirs, binding, authority = _scope(tmp_path, "sample-attacks", kind="reference", positions=0)
    submitted_observer = observer_fixtures._job((observer_fixtures._member(20),))
    submitted_owner = observer_fixtures._member(30)

    def attack_run(
        *,
        make_payload: Any,
        observer_failure: str | None = None,
        submitted_observer_job: Any = submitted_observer,
        accepted: bool = False,
    ):
        server = _ScriptServer()
        owner = owner_mod.ObserverOwner(server, binding, time.monotonic() + 15.0)
        _start_owner(owner, server, binding)
        issued = time.monotonic() - 0.05
        request = schedule.SampleRequest(
            kind=binding.kind,
            ordinal=binding.ordinal,
            reason="prelaunch",
            sequence=1,
            request=None,
            issued_at=issued,
            deadline=issued + 30.0,
        )
        collection_start = time.monotonic()
        payload = make_payload(request, collection_start)
        server.add_plan(payload if not isinstance(payload, dict) else payload["response"])
        owner.offer_sample(
            request,
            collection_start=collection_start,
            invocation=None,
            invocation_failure=None,
            observer=submitted_observer_job if observer_failure is None else None,
            observer_failure=observer_failure,
            owner=submitted_owner,
            owner_failure=None,
        )
        if accepted:
            result = owner.poll()
            assert type(result) is owner_mod.OwnerSampleResult
            return result, server, owner
        with pytest.raises(OSError):
            owner.poll()
        offers_after = server.offer_calls
        with pytest.raises(OSError):
            owner.poll()
        with pytest.raises(OSError):
            owner.offer_event("release", time=time.monotonic())
        assert server.offer_calls == offers_after
        return None, server, owner

    def base_kwargs(request, collection_start, collection_end=None):
        if collection_end is None:
            collection_end = time.monotonic()
        return {
            "previous": None,
            "collection_start": collection_start,
            "collection_end": collection_end,
            "observer_job": submitted_observer,
            "owner_member": submitted_owner,
        }

    # Rehashed modified submitted components (decode succeeds; owner compare fails).
    attacks = [
        (
            "owner-reading",
            lambda req, cs: _sample_payload(
                binding,
                req,
                **{
                    **base_kwargs(req, cs),
                    "owner_member": observer_fixtures._member(31),
                },
            ),
        ),
        (
            "observer-reading",
            lambda req, cs: _sample_payload(
                binding,
                req,
                **{
                    **base_kwargs(req, cs),
                    "observer_job": observer_fixtures._job((observer_fixtures._member(21),)),
                },
            ),
        ),
        (
            "invocation-substitution",
            lambda req, cs: _sample_payload(
                binding,
                req,
                **{
                    **base_kwargs(req, cs),
                    "invocation": observer_fixtures._job(),
                },
            ),
        ),
        (
            "wrong-kind",
            lambda req, cs: _sample_payload(
                binding, req, **{**base_kwargs(req, cs), "kind": "action"}
            ),
        ),
        (
            "wrong-ordinal",
            lambda req, cs: _sample_payload(
                binding, req, **{**base_kwargs(req, cs), "ordinal": 1}
            ),
        ),
        (
            "wrong-manifest",
            lambda req, cs: _sample_payload(
                binding,
                req,
                **{**base_kwargs(req, cs), "manifest": "a" * 64},
            ),
        ),
        (
            "wrong-slot",
            lambda req, cs: _sample_payload(
                binding, req, **{**base_kwargs(req, cs), "slot": "b" * 64}
            ),
        ),
        (
            "wrong-sequence",
            lambda req, cs: _sample_payload(
                binding,
                req,
                previous="c" * 64,
                collection_start=cs,
                collection_end=time.monotonic(),
                sequence=2,
                observer_job=submitted_observer,
                owner_member=submitted_owner,
            ),
        ),
        (
            "start-mismatch",
            lambda req, cs: _sample_payload(
                binding,
                req,
                previous=None,
                collection_start=cs + 0.001,
                collection_end=max(time.monotonic(), cs + 0.002),
                observer_job=submitted_observer,
                owner_member=submitted_owner,
            ),
        ),
        (
            "end-after-decision",
            lambda req, cs: _sample_payload(
                binding,
                req,
                previous=None,
                collection_start=cs,
                collection_end=time.monotonic() + 5.0,
                observer_job=submitted_observer,
                owner_member=submitted_owner,
            ),
        ),
        (
            "echo-placeholder",
            lambda req, cs: _sample_payload(
                binding,
                req,
                previous=None,
                collection_start=cs,
                collection_end=cs,
                host=None,
                host_failure="unavailable",
                observer_job=submitted_observer,
                owner_member=submitted_owner,
            ),
        ),
        (
            "malformed-empty",
            lambda req, cs: b"",
        ),
        (
            "malformed-oversized",
            lambda req, cs: b"x" * (observer_channel.MAX_PAYLOAD + 1),
        ),
    ]
    for label, maker in attacks:
        _result, _server, _owner = attack_run(make_payload=maker)
        assert label

    # Full request payload echo (includes the 10-byte request header) is not a reply.
    server = _ScriptServer()
    owner = owner_mod.ObserverOwner(server, binding, time.monotonic() + 15.0)
    _start_owner(owner, server, binding)
    issued = time.monotonic() - 0.05
    request = schedule.SampleRequest(
        kind="reference",
        ordinal=0,
        reason="prelaunch",
        sequence=1,
        request=None,
        issued_at=issued,
        deadline=issued + 30.0,
    )
    collection_start = time.monotonic()
    placeholder = sample_codec.ResourceSample(
        kind=binding.kind,
        ordinal=binding.ordinal,
        manifest_sha256=binding.manifest_sha256,
        slot_sha256=binding.record_sha256,
        sequence=1,
        reason="prelaunch",
        classification="partial",
        request=None,
        collection_start=collection_start,
        collection_end=collection_start,
        previous_sha256=None,
        host=None,
        host_failure="unavailable",
        invocation=None,
        invocation_failure=None,
        observer=submitted_observer,
        observer_failure=None,
        owner=submitted_owner,
        owner_failure=None,
    )
    request_header_payload = observer.encode_sample_request(placeholder)
    server.add_plan(request_header_payload)
    owner.offer_sample(
        request,
        collection_start=collection_start,
        invocation=None,
        observer=submitted_observer,
        owner=submitted_owner,
    )
    with pytest.raises(OSError):
        owner.poll()

    # Failure diagnostics are preserved, never reported complete/healthy.
    partial_result, _server, _owner = attack_run(
        make_payload=lambda req, cs: _sample_payload(
            binding,
            req,
            previous=None,
            collection_start=cs,
            collection_end=time.monotonic(),
            observer_job=None,
            observer_failure="timeout",
            owner_member=submitted_owner,
        ),
        observer_failure="timeout",
        submitted_observer_job=None,
        accepted=True,
    )
    assert partial_result.sample.classification == "partial"
    assert partial_result.sample.classification != "complete"
    assert partial_result.sample.observer is None
    assert partial_result.sample.observer_failure == "timeout"

    # A failed host result is also preserved as partial, not healthy.
    server = _ScriptServer()
    owner = owner_mod.ObserverOwner(server, binding, time.monotonic() + 15.0)
    _start_owner(owner, server, binding)
    req = schedule.SampleRequest(
        kind="reference",
        ordinal=0,
        reason="prelaunch",
        sequence=1,
        request=None,
        issued_at=time.monotonic() - 0.05,
        deadline=time.monotonic() + 30.0,
    )
    cs = time.monotonic()
    failed_host = _sample_payload(
        binding,
        req,
        previous=None,
        collection_start=cs,
        collection_end=time.monotonic(),
        host=None,
        host_failure="timeout",
        observer_job=submitted_observer,
        owner_member=submitted_owner,
    )
    server.add_plan(failed_host)
    owner.offer_sample(
        req,
        collection_start=cs,
        invocation=None,
        observer=submitted_observer,
        owner=submitted_owner,
    )
    result = owner.poll()
    assert result.sample.classification == "partial"
    assert result.sample.host is None and result.sample.host_failure == "timeout"

    # Modified failure diagnostic is rejected.
    attack_run(
        make_payload=lambda req, cs: _sample_payload(
            binding,
            req,
            previous=None,
            collection_start=cs,
            collection_end=time.monotonic(),
            observer_job=None,
            observer_failure="invalid",
            owner_member=submitted_owner,
        ),
        observer_failure="timeout",
        submitted_observer_job=None,
    )


def test_second_sample_previous_trailer_wrong_is_rejected(tmp_path: Path) -> None:
    _, binding, authority, server, owner, start = _started_owner(tmp_path, "trailer")
    # First sample valid.
    issued1 = time.monotonic() - 0.05
    req1 = schedule.SampleRequest(
        kind="reference",
        ordinal=0,
        reason="prelaunch",
        sequence=1,
        request=None,
        issued_at=issued1,
        deadline=issued1 + 30.0,
    )
    cs1 = time.monotonic()
    reply1 = _sample_payload(
        binding,
        req1,
        previous=None,
        collection_start=cs1,
        collection_end=time.monotonic(),
        observer_job=observer_fixtures._job((observer_fixtures._member(20),)),
        owner_member=observer_fixtures._member(30),
    )
    server.add_plan(reply1)
    owner.offer_sample(
        req1,
        collection_start=cs1,
        invocation=None,
        observer=observer_fixtures._job((observer_fixtures._member(20),)),
        owner=observer_fixtures._member(30),
    )
    result1 = owner.poll()
    assert result1.payload == reply1
    first_head = reply1[-32:].hex()

    issued2 = time.monotonic() - 0.05
    req2 = schedule.SampleRequest(
        kind="reference",
        ordinal=0,
        reason="periodic",
        sequence=2,
        request=None,
        issued_at=issued2,
        deadline=issued2 + 30.0,
    )
    cs2 = time.monotonic()
    # Wrong previous digest is still a canonical 0047 record; expected trailer check rejects.
    reply2_bad = _sample_payload(
        binding,
        req2,
        previous="0" * 64,
        collection_start=cs2,
        collection_end=time.monotonic(),
        observer_job=observer_fixtures._job((observer_fixtures._member(20),)),
        owner_member=observer_fixtures._member(30),
    )
    server.add_plan(reply2_bad)
    owner.offer_sample(
        req2,
        collection_start=cs2,
        invocation=None,
        observer=observer_fixtures._job((observer_fixtures._member(20),)),
        owner=observer_fixtures._member(30),
    )
    with pytest.raises(OSError):
        owner.poll()
    assert first_head != "0" * 64
    # sticky
    with pytest.raises(OSError):
        owner.poll()


# --------------------------------------------------------------------------- #
# Event acknowledgement verification, grammar, order and quota
# --------------------------------------------------------------------------- #


def test_event_ack_verification_and_rehashed_substitutions(tmp_path: Path) -> None:
    dirs, binding, authority = _scope(tmp_path, "event-attacks", kind="reference", positions=0)
    event_time = time.monotonic() + 0.5
    deadline = event_time + 10.0
    fields = {
        "event": "worker_start",
        "channel_sequence": 1,
        "position": None,
        "sample_sequence": None,
        "deadline": deadline,
    }

    # Valid gate request + disposition pair both verify, including recomputed hash.
    server = _ScriptServer()
    owner = owner_mod.ObserverOwner(server, binding, time.monotonic() + 20.0)
    start = _start_owner(owner, server, binding)
    req_ack = _valid_ack(
        binding,
        1,
        start.record.current_hash,
        record_type="gate_request",
        time_value=event_time,
        **fields,
    )
    server.add_plan(req_ack)
    owner.offer_event("gate_request", time=event_time, **fields)
    result_req = owner.poll()
    assert type(result_req) is owner_mod.OwnerEventResult
    assert result_req.record.record_type == "gate_request"
    assert result_req.record.channel_sequence == 1
    assert result_req.record.current_hash == events._encode_raw(
        ordinal=1,
        binding=bytes.fromhex(_event_binding(binding)),
        previous_hash=bytes.fromhex(start.record.current_hash),
        record_type="gate_request",
        time_value=event_time,
        event="worker_start",
        channel_sequence=1,
        position=None,
        sample_sequence=None,
        deadline=deadline,
        code=None,
    )[-32:].hex()
    disp_time = event_time
    disp_ack = _valid_ack(
        binding,
        2,
        result_req.record.current_hash,
        record_type="gate_disposition",
        time_value=disp_time,
        event="worker_start",
        channel_sequence=1,
        position=None,
        sample_sequence=None,
        deadline=deadline,
        disposition="approved",
    )
    server.add_plan(disp_ack)
    owner.offer_event(
        "gate_disposition",
        time=disp_time,
        event="worker_start",
        channel_sequence=1,
        deadline=deadline,
        disposition="approved",
    )
    result_disp = owner.poll()
    assert result_disp.record.record_type == "gate_disposition"
    assert result_disp.record.code == "approved"
    assert result_disp.record.ordinal == 2

    # Attack matrix: each fresh owner is started and then receives one bad ack.
    attack_cases: list[tuple[str, Any]] = []
    good = lambda **over: _valid_ack(
        binding, 1, start.record.current_hash, record_type="gate_request",
        time_value=event_time, **fields, **over
    )
    attack_cases.extend(
        [
            ("empty", b""),
            ("short", b"x" * 140),
            ("long", good() + b"x"),
            ("wrong-magic", b"PRISMORX" + good()[8:]),
        ]
    )

    def make_attack(label: str, maker: Any) -> None:
        srv = _ScriptServer()
        own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 20.0)
        st = _start_owner(own, srv, binding)
        payload = maker(st)
        srv.add_plan(payload)
        own.offer_event("gate_request", time=event_time, **fields)
        offers_before = srv.offer_calls
        with pytest.raises(OSError):
            own.poll()
        with pytest.raises(OSError):
            own.poll()
        with pytest.raises(OSError):
            own.offer_event("release", time=time.monotonic())
        assert srv.offer_calls == offers_before, label

    for label, payload in attack_cases:
        make_attack(label, lambda _st, p=payload: p)

    def wrong_binding(st):
        return _ack_payload(
            binding_hex="cd" * 32,
            ordinal=1,
            previous_hash=st.record.current_hash,
            record_type="gate_request",
            time_value=event_time,
            **fields,
        )

    make_attack("wrong-binding", wrong_binding)
    make_attack(
        "wrong-ordinal",
        lambda st: _valid_ack(
            binding, 2, st.record.current_hash,
            record_type="gate_request", time_value=event_time, **fields
        ),
    )
    make_attack(
        "wrong-previous",
        lambda st: _ack_payload(
            binding_hex=_event_binding(binding),
            ordinal=1,
            previous_hash="a" * 64,
            record_type="gate_request",
            time_value=event_time,
            **fields,
        ),
    )
    make_attack(
        "rehashed-time",
        lambda st: _valid_ack(
            binding, 1, st.record.current_hash,
            record_type="gate_request", time_value=event_time + 0.001,
            event="worker_start",
            channel_sequence=1,
            deadline=deadline,
        ),
    )
    make_attack(
        "rehashed-event",
        lambda st: _valid_ack(
            binding, 1, st.record.current_hash,
            record_type="gate_request", time_value=event_time,
            event="unit_exit",
            channel_sequence=1,
            deadline=deadline,
        ),
    )
    make_attack(
        "rehashed-sequence",
        lambda st: _valid_ack(
            binding, 1, st.record.current_hash,
            record_type="gate_request", time_value=event_time,
            event="worker_start",
            channel_sequence=2,
            deadline=deadline,
        ),
    )
    make_attack(
        "wrong-current-hash",
        lambda st: _valid_ack(
            binding, 1, st.record.current_hash,
            record_type="gate_request", time_value=event_time,
            **fields, record_current="ef" * 32,
        ),
    )


def test_event_grammar_order_and_quota_bounds(tmp_path: Path) -> None:
    dirs, binding, authority = _scope(tmp_path, "event-order", kind="reference", positions=0)

    # No wire on locally invalid order.
    cases = [
        ("non-start-first", lambda own, srv: own.offer_event("release", time=time.monotonic())),
        ("close-before-closure", lambda own, srv: own.offer_close()),
    ]
    for label, action in cases:
        srv = _ScriptServer()
        own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 10.0)
        with pytest.raises(OSError):
            action(own, srv)
        assert srv.offer_calls == 0, label
        with pytest.raises(OSError):
            own.poll()

    # Duplicate start after verification is denied before the wire.
    srv = _ScriptServer()
    own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 15.0)
    _start_owner(own, srv, binding)
    before = srv.offer_calls
    with pytest.raises(OSError):
        own.offer_event("start", time=time.monotonic())
    assert srv.offer_calls == before

    # Unmatched gate disposition is denied before the wire.
    srv = _ScriptServer()
    own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 15.0)
    _start_owner(own, srv, binding)
    before = srv.offer_calls
    with pytest.raises(OSError):
        own.offer_event(
            "gate_disposition",
            time=time.monotonic(),
            event="worker_start",
            channel_sequence=1,
            deadline=time.monotonic() + 10.0,
            disposition="approved",
        )
    assert srv.offer_calls == before

    # After closure no event/sample is allowed; close remains available.
    srv = _ScriptServer()
    own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 15.0)
    start = _start_owner(own, srv, binding)
    t_closure = time.monotonic()
    srv.add_plan(
        _valid_ack(
            binding, 1, start.record.current_hash,
            record_type="closure", time_value=t_closure,
        )
    )
    own.offer_event("closure", time=t_closure)
    closure = own.poll()
    assert closure.record.record_type == "closure"
    before = srv.offer_calls
    with pytest.raises(OSError):
        own.offer_event("release", time=time.monotonic())
    assert srv.offer_calls == before
    # A fresh owner tests sample after closure separately (above owner is sticky).
    srv2 = _ScriptServer()
    own2 = owner_mod.ObserverOwner(srv2, binding, time.monotonic() + 15.0)
    st2 = _start_owner(own2, srv2, binding)
    t_cl2 = time.monotonic()
    srv2.add_plan(
        _valid_ack(
            binding, 1, st2.record.current_hash,
            record_type="closure", time_value=t_cl2,
        )
    )
    own2.offer_event("closure", time=t_cl2)
    own2.poll()
    sample_req = schedule.SampleRequest(
        kind="reference",
        ordinal=0,
        reason="prelaunch",
        sequence=1,
        request=None,
        issued_at=time.monotonic() - 0.05,
        deadline=time.monotonic() + 10.0,
    )
    with pytest.raises(OSError):
        own2.offer_sample(
            sample_req,
            collection_start=time.monotonic(),
            invocation=None,
            observer=observer_fixtures._job(),
            owner=observer_fixtures._member(30),
        )
    assert srv2.offer_calls == before  # only start+closure = 2; no sample wire

    # Event count quota at positions 0: event_limit == 8.
    srv = _ScriptServer()
    own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 20.0)
    start = _start_owner(own, srv, binding)
    prev = start.record.current_hash
    t_event = time.monotonic()
    gate_deadline = t_event + 10.0
    ordinal = 1
    # start(1), three complete gate pairs (6) => 7 events.
    for channel_seq in (1, 2, 3):
        req_ack = _valid_ack(
            binding, ordinal, prev,
            record_type="gate_request", time_value=t_event,
            event="worker_start", channel_sequence=channel_seq,
            deadline=gate_deadline,
        )
        srv.add_plan(req_ack)
        own.offer_event(
            "gate_request", time=t_event, event="worker_start",
            channel_sequence=channel_seq, deadline=gate_deadline,
        )
        res = own.poll()
        prev = res.record.current_hash
        ordinal += 1
        disp_ack = _valid_ack(
            binding, ordinal, prev,
            record_type="gate_disposition", time_value=t_event,
            event="worker_start", channel_sequence=channel_seq,
            deadline=gate_deadline, disposition="approved",
        )
        srv.add_plan(disp_ack)
        own.offer_event(
            "gate_disposition", time=t_event, event="worker_start",
            channel_sequence=channel_seq, deadline=gate_deadline,
            disposition="approved",
        )
        res = own.poll()
        prev = res.record.current_hash
        ordinal += 1
    assert ordinal == 7
    # One more gate request fills slot 8; its matching disposition is slot 9 and denied.
    req_ack = _valid_ack(
        binding, ordinal, prev,
        record_type="gate_request", time_value=t_event,
        event="worker_start", channel_sequence=4,
        deadline=gate_deadline,
    )
    srv.add_plan(req_ack)
    own.offer_event(
        "gate_request", time=t_event, event="worker_start",
        channel_sequence=4, deadline=gate_deadline,
    )
    res = own.poll()
    assert res.record.ordinal == 7  # zero-based eighth event
    offers_now = srv.offer_calls
    with pytest.raises(OSError):
        own.offer_event(
            "gate_disposition", time=t_event, event="worker_start",
            channel_sequence=4, deadline=gate_deadline,
            disposition="approved",
        )
    assert srv.offer_calls == offers_now == 8


def _sample_request_for(
    kind: str,
    reason: str,
    sequence: int,
    *,
    correlation: Any = None,
) -> Any:
    now = time.monotonic()
    return schedule.SampleRequest(
        kind=kind,
        ordinal=0,
        reason=reason,
        sequence=sequence,
        request=correlation,
        issued_at=now,
        deadline=now + 30.0,
    )


def _offer_and_poll_sample(
    owner: Any,
    server: _ScriptServer,
    binding: Any,
    request: Any,
    *,
    previous: str | None,
    last_end: float,
    observer_job: Any,
    owner_member: Any,
) -> tuple[str, float, int]:
    collection_start = max(time.monotonic(), last_end)
    collection_end = max(time.monotonic(), collection_start)
    payload = _sample_payload(
        binding,
        request,
        previous=previous,
        collection_start=collection_start,
        collection_end=collection_end,
        observer_job=observer_job,
        owner_member=owner_member,
    )
    server.add_plan(payload)
    owner.offer_sample(
        request,
        collection_start=collection_start,
        invocation=None,
        observer=observer_job,
        owner=owner_member,
    )
    result = owner.poll()
    assert type(result) is owner_mod.OwnerSampleResult
    assert result.sample.sequence == request.sequence
    assert result.sample.reason == request.reason
    assert result.sample.previous_sha256 == previous
    assert result.payload == payload
    return payload[-32:].hex(), collection_end, len(payload)


def test_sample_quota_boundary_mixed_reasons_full_budget(tmp_path: Path) -> None:
    dirs, binding, authority = _scope(tmp_path, "sample-quota", kind="reference", positions=0)
    assert dirs and authority
    periodic_limit = schedule.PERIODIC_BASE + 0 * schedule._PERIODIC_PER_POSITION["reference"]
    gate_limit = 0 * schedule._GATE_PER_POSITION["reference"]
    sample_limit = quota.ATTEMPT_SAMPLE_SLOTS
    assert periodic_limit == 81 and gate_limit == 0 and sample_limit == 87
    assert periodic_limit + gate_limit + len(schedule.SPECIAL_REASONS) == sample_limit
    # Legal mixed maxima at zero positions: 81 periodic + one of each six specials.
    reasons = ["periodic"] * periodic_limit + list(schedule.SPECIAL_REASONS)
    assert len(reasons) == sample_limit
    server = _ScriptServer()
    owner = owner_mod.ObserverOwner(server, binding, time.monotonic() + 40.0)
    _start_owner(owner, server, binding)
    observer_job = observer_fixtures._job((observer_fixtures._member(20),))
    owner_member = observer_fixtures._member(30)
    total_bytes = 0
    head: str | None = None
    last_end = 0.0
    for sequence, reason in enumerate(reasons, start=1):
        correlation = (
            sample_codec.RequestCorrelation(1, "finish")
            if reason == "finish"
            else None
        )
        req = _sample_request_for(
            "reference", reason, sequence, correlation=correlation
        )
        head, last_end, encoded = _offer_and_poll_sample(
            owner,
            server,
            binding,
            req,
            previous=head,
            last_end=last_end,
            observer_job=observer_job,
            owner_member=owner_member,
        )
        total_bytes += encoded
    assert server.offer_calls == 1 + sample_limit
    assert head is not None and total_bytes > sample_limit
    # Total count is full: one more sample is denied before any wire traffic.
    extra = _sample_request_for("reference", "periodic", sample_limit + 1)
    before = server.offer_calls
    with pytest.raises(OSError):
        owner.offer_sample(
            extra,
            collection_start=time.monotonic(),
            invocation=None,
            observer=observer_job,
            owner=owner_member,
        )
    assert server.offer_calls == before == 1 + sample_limit
    with pytest.raises(OSError):
        owner.poll()


def test_sample_category_budgets_four_faults_specials_and_gate_limits(
    tmp_path: Path,
) -> None:
    observer_job = observer_fixtures._job((observer_fixtures._member(20),))
    owner_member = observer_fixtures._member(30)

    def fresh(
        label: str, *, kind: str, positions: int
    ) -> tuple[Any, _ScriptServer, Any]:
        _, binding, _ = _scope(tmp_path, label, kind=kind, positions=positions)
        server = _ScriptServer()
        owner = owner_mod.ObserverOwner(server, binding, time.monotonic() + 45.0)
        _start_owner(owner, server, binding)
        return owner, server, binding

    def consume(
        owner: Any,
        server: _ScriptServer,
        binding: Any,
        *,
        kind: str,
        reason: str,
        count: int,
        correlation_factory: Any = None,
        start_sequence: int = 1,
        head: str | None = None,
        last_end: float = 0.0,
    ) -> tuple[str, float, int]:
        for index in range(count):
            sequence = start_sequence + index
            correlation = (
                correlation_factory(sequence) if correlation_factory else None
            )
            req = _sample_request_for(
                kind, reason, sequence, correlation=correlation
            )
            head, last_end, _ = _offer_and_poll_sample(
                owner,
                server,
                binding,
                req,
                previous=head,
                last_end=last_end,
                observer_job=observer_job,
                owner_member=owner_member,
            )
        return head, last_end, start_sequence + count

    def assert_excess_rejected(
        owner: Any,
        server: _ScriptServer,
        *,
        kind: str,
        reason: str,
        sequence: int,
        correlation: Any = None,
    ) -> None:
        req = _sample_request_for(kind, reason, sequence, correlation=correlation)
        before = server.offer_calls
        with pytest.raises(OSError):
            owner.offer_sample(
                req,
                collection_start=time.monotonic(),
                invocation=None,
                observer=observer_job,
                owner=owner_member,
            )
        assert server.offer_calls == before
        with pytest.raises(OSError):
            owner.poll()

    # All four control-j excesses: 82nd periodic and second prelaunch for both kinds.
    for kind in ("reference", "action"):
        periodic_limit = schedule.PERIODIC_BASE + 0 * schedule._PERIODIC_PER_POSITION[kind]
        assert periodic_limit == 81
        owner, server, binding = fresh(
            f"periodic-{kind}", kind=kind, positions=0
        )
        head, last_end, next_seq = consume(
            owner,
            server,
            binding,
            kind=kind,
            reason="periodic",
            count=periodic_limit,
        )
        assert next_seq == 82
        assert server.offer_calls == 1 + periodic_limit
        assert_excess_rejected(
            owner, server, kind=kind, reason="periodic", sequence=next_seq
        )

        owner, server, binding = fresh(f"prelaunch-{kind}", kind=kind, positions=0)
        head, last_end, next_seq = consume(
            owner,
            server,
            binding,
            kind=kind,
            reason="prelaunch",
            count=1,
        )
        assert next_seq == 2
        assert server.offer_calls == 2
        assert_excess_rejected(
            owner, server, kind=kind, reason="prelaunch", sequence=next_seq
        )

    # All six once-only special reasons accept once and reject a duplicate before wire.
    for index, reason in enumerate(schedule.SPECIAL_REASONS):
        owner, server, binding = fresh(
            f"special-{reason}", kind="reference", positions=0
        )
        correlation = (
            sample_codec.RequestCorrelation(1, "finish")
            if reason == "finish"
            else None
        )
        req1 = _sample_request_for(
            "reference", reason, 1, correlation=correlation
        )
        _offer_and_poll_sample(
            owner,
            server,
            binding,
            req1,
            previous=None,
            last_end=0.0,
            observer_job=observer_job,
            owner_member=owner_member,
        )
        assert_excess_rejected(
            owner,
            server,
            kind="reference",
            reason=reason,
            sequence=2,
            correlation=correlation,
        )

    # Independent gate budgets at one position, with periodic remaining available.
    for kind, gate_limit in (("reference", 5), ("action", 27)):
        assert gate_limit == schedule._GATE_PER_POSITION[kind]
        owner, server, binding = fresh(
            f"gate-{kind}", kind=kind, positions=1
        )

        def gate_correlation(sequence: int) -> Any:
            return sample_codec.RequestCorrelation(sequence, "position")

        head, last_end, next_seq = consume(
            owner,
            server,
            binding,
            kind=kind,
            reason="gate",
            count=gate_limit,
            correlation_factory=gate_correlation,
        )
        assert next_seq == gate_limit + 1
        assert server.offer_calls == 1 + gate_limit
        # Periodic budget is separate and still available after gate exhaustion.
        periodic_req = _sample_request_for(kind, "periodic", next_seq)
        head, last_end, _ = _offer_and_poll_sample(
            owner,
            server,
            binding,
            periodic_req,
            previous=head,
            last_end=last_end,
            observer_job=observer_job,
            owner_member=owner_member,
        )
        next_seq += 1
        assert server.offer_calls == 2 + gate_limit
        # Next gate is denied solely by the gate category budget before wire.
        assert_excess_rejected(
            owner,
            server,
            kind=kind,
            reason="gate",
            sequence=next_seq,
            correlation=gate_correlation(next_seq),
        )


# --------------------------------------------------------------------------- #
# Close summary field comparison and order
# --------------------------------------------------------------------------- #


def _one_sample_close_summary(
    tmp_path: Path,
    label: str,
) -> tuple[Path, Any, Any, bytes, dict[str, Any]]:
    dirs, binding, authority = _scope(tmp_path, label, kind="reference", positions=0)
    server = _ScriptServer()
    owner = owner_mod.ObserverOwner(server, binding, time.monotonic() + 20.0)
    start = _start_owner(owner, server, binding)
    issued = time.monotonic() - 0.05
    req = schedule.SampleRequest(
        kind="reference",
        ordinal=0,
        reason="prelaunch",
        sequence=1,
        request=None,
        issued_at=issued,
        deadline=issued + 30.0,
    )
    cs = time.monotonic()
    ce = time.monotonic()
    sample_reply = _sample_payload(
        binding,
        req,
        previous=None,
        collection_start=cs,
        collection_end=ce,
        observer_job=observer_fixtures._job((observer_fixtures._member(20),)),
        owner_member=observer_fixtures._member(30),
    )
    server.add_plan(sample_reply)
    owner.offer_sample(
        req,
        collection_start=cs,
        invocation=None,
        observer=observer_fixtures._job((observer_fixtures._member(20),)),
        owner=observer_fixtures._member(30),
    )
    sample_result = owner.poll()
    assert sample_result.payload == sample_reply
    closure_time = time.monotonic()
    server.add_plan(
        _valid_ack(
            binding,
            1,
            start.record.current_hash,
            record_type="closure",
            time_value=closure_time,
        )
    )
    owner.offer_event("closure", time=closure_time)
    closure_result = owner.poll()
    fields = {
        "kind": binding.kind,
        "ordinal": binding.ordinal,
        "manifest_sha256": binding.manifest_sha256,
        "slot_sha256": binding.record_sha256,
        "event_binding": _event_binding(binding),
        "sample_count": 1,
        "sample_bytes": len(sample_reply),
        "sample_head": sample_reply[-32:].hex(),
        "sample_charged_slots": 1,
        "sample_charged_bytes": len(sample_reply),
        "event_count": 2,
        "event_bytes": 2 * events.EVENT_RECORD_BYTES,
        "event_head": closure_result.record.current_hash,
        "event_charged_slots": 2,
        "event_charged_bytes": 2 * events.EVENT_RECORD_BYTES,
    }
    valid_summary = observer.CloseSummary(**fields)
    valid_payload = observer._encode_close_reply(valid_summary)
    server.add_plan(valid_payload)
    owner.offer_close()
    valid_result = owner.poll()
    assert type(valid_result) is owner_mod.OwnerCloseResult
    assert valid_result.summary == valid_summary
    assert valid_result.payload == valid_payload
    # After a clean close no further offer or poll succeeds.
    with pytest.raises(OSError):
        owner.poll()
    with pytest.raises(OSError):
        owner.offer_event("release", time=time.monotonic())
    return dirs, binding, authority, valid_payload, fields


def test_close_summary_all_fields_and_after_close_rejection(tmp_path: Path) -> None:
    # Clean baseline tested by _one_sample_close_summary.
    _one_sample_close_summary(tmp_path, "close-baseline")

    def flipped_hash(value: bytes) -> bytes:
        return bytes([value[0] ^ 1]) + value[1:]

    def run_one_mutation(index: int) -> None:
        _, bind, _ = _scope(tmp_path, f"mut-{index}", kind="reference", positions=0)
        srv = _ScriptServer()
        own = owner_mod.ObserverOwner(srv, bind, time.monotonic() + 20.0)
        st = _start_owner(own, srv, bind)
        issued = time.monotonic() - 0.05
        req = schedule.SampleRequest(
            kind="reference",
            ordinal=0,
            reason="prelaunch",
            sequence=1,
            request=None,
            issued_at=issued,
            deadline=issued + 30.0,
        )
        cs = time.monotonic()
        ce = max(time.monotonic(), cs)
        ob = observer_fixtures._job((observer_fixtures._member(20),))
        om = observer_fixtures._member(30)
        reply = _sample_payload(
            bind,
            req,
            previous=None,
            collection_start=cs,
            collection_end=ce,
            observer_job=ob,
            owner_member=om,
        )
        srv.add_plan(reply)
        own.offer_sample(req, collection_start=cs, invocation=None, observer=ob, owner=om)
        assert own.poll().payload == reply
        closure_t = max(time.monotonic(), ce)
        srv.add_plan(
            _valid_ack(
                bind,
                1,
                st.record.current_hash,
                record_type="closure",
                time_value=closure_t,
            )
        )
        own.offer_event("closure", time=closure_t)
        closure = own.poll()
        summary = observer.CloseSummary(
            kind=bind.kind,
            ordinal=bind.ordinal,
            manifest_sha256=bind.manifest_sha256,
            slot_sha256=bind.record_sha256,
            event_binding=_event_binding(bind),
            sample_count=1,
            sample_bytes=len(reply),
            sample_head=reply[-32:].hex(),
            sample_charged_slots=1,
            sample_charged_bytes=len(reply),
            event_count=2,
            event_bytes=2 * events.EVENT_RECORD_BYTES,
            event_head=closure.record.current_hash,
            event_charged_slots=2,
            event_charged_bytes=2 * events.EVENT_RECORD_BYTES,
        )
        base = list(observer._CLOSE_REPLY.unpack(observer._encode_close_reply(summary)))
        raw = list(base)
        if index == 0:
            raw[0] = b"XXXXXXXX"
        elif index == 1:
            raw[1] = base[1] + 1
        elif index == 2:
            raw[2] = 2 if base[2] == 1 else 1
        elif index == 3:
            raw[3] = base[3] + 1
        elif index == 4:
            raw[4] = flipped_hash(base[4])
        elif index == 5:
            raw[5] = flipped_hash(base[5])
        elif index == 6:
            raw[6] = flipped_hash(base[6])
        elif index == 7:
            raw[7] = base[7] + 1
        elif index == 8:
            raw[8] = 0
        elif index == 9:
            raw[9] = flipped_hash(base[9])
        elif index == 10:
            raw[10] = base[10] + 1
        elif index == 11:
            raw[11] = base[11] + 1
        elif index == 12:
            raw[12] = base[12] + 1
        elif index == 13:
            raw[13] = base[13] + 1
        elif index == 14:
            raw[14] = flipped_hash(base[14])
        elif index == 15:
            raw[15] = base[15] + 1
        elif index == 16:
            raw[16] = base[16] + 1
        forged = observer._CLOSE_REPLY.pack(*raw)
        assert forged != observer._CLOSE_REPLY.pack(*base)
        srv.add_plan(forged)
        own.offer_close()
        with pytest.raises(OSError):
            own.poll()
        with pytest.raises(OSError):
            own.poll()

    for index in range(17):
        run_one_mutation(index)


# --------------------------------------------------------------------------- #
# Deadlines, wire echoes, sticky/reentrant/thread and fatal identity
# --------------------------------------------------------------------------- #


def test_deadline_boundaries_pending_expiry_and_wire_echoes(tmp_path: Path) -> None:
    dirs, binding, authority = _scope(tmp_path, "deadline", kind="reference", positions=0)

    # Expired at construction boundary (equality is exclusive) denies before wire.
    for bad_deadline in (time.monotonic() - 0.01, time.monotonic()):
        srv = _ScriptServer()
        own = owner_mod.ObserverOwner(srv, binding, bad_deadline)
        with pytest.raises(OSError):
            own.offer_event("start", time=time.monotonic())
        assert srv.offer_calls == 0

    # Pending reply then deadline expiry: second poll raises, never returns None.
    srv = _ScriptServer()
    own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 0.06)
    srv.add_plan(None)
    own.offer_event("start", time=time.monotonic())
    assert own.poll() is None
    time.sleep(0.08)
    with pytest.raises(OSError):
        own.poll()
    with pytest.raises(OSError):
        own.poll()

    # A server poll that consumes time across the cutoff is rejected after transfer.
    srv = _ScriptServer()
    own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 0.05)
    event_time = time.monotonic()
    ack = _valid_ack(binding, 0, None, record_type="start", time_value=event_time)

    def slow_reply(_server, _request):
        time.sleep(0.07)
        return ack

    srv.add_plan(slow_reply)
    own.offer_event("start", time=event_time)
    with pytest.raises(OSError):
        own.poll()
    with pytest.raises(OSError):
        own.poll()

    # Wrong wire request returned by server.offer (sequence/operation/deadline/payload).
    request_mods = [
        ("sequence", lambda r: observer_channel.ObserverRequest(
            sequence=r.sequence + 1, operation=r.operation, deadline=r.deadline, payload=r.payload
        )),
        ("operation", lambda r: observer_channel.ObserverRequest(
            sequence=r.sequence, operation="sample", deadline=r.deadline, payload=r.payload
        )),
        ("deadline", lambda r: observer_channel.ObserverRequest(
            sequence=r.sequence, operation=r.operation, deadline=r.deadline + 1.0, payload=r.payload
        )),
        ("payload", lambda r: observer_channel.ObserverRequest(
            sequence=r.sequence, operation=r.operation, deadline=r.deadline, payload=r.payload + b"x"
        )),
        ("none", lambda r: None),
    ]
    for label, modifier in request_mods:
        srv = _ScriptServer()
        srv.custom_offer = modifier
        own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 10.0)
        with pytest.raises(OSError):
            own.offer_event("start", time=time.monotonic())
        assert srv.offer_calls == 1, label
        with pytest.raises(OSError):
            own.poll()

    # Reply request identity mismatch and malformed envelope payload.
    srv = _ScriptServer()
    own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 10.0)
    t0 = time.monotonic()
    wrong_request = observer_channel.ObserverRequest(
        sequence=2, operation="event", deadline=t0 + 10.0, payload=b"x"
    )
    srv.add_plan(
        lambda _srv, req: observer_channel.ObserverReply(
            request=wrong_request, payload=b"x" * 141
        )
    )
    own.offer_event("start", time=t0)
    with pytest.raises(OSError):
        own.poll()

    srv = _ScriptServer()
    own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 10.0)
    srv.add_plan(
        lambda _srv, req: observer_channel.ObserverReply(
            request=req, payload=bytearray(observer._EVENT_ACK.size)
        )
    )
    own.offer_event("start", time=t0)
    with pytest.raises(OSError):
        own.poll()

    # Future reply end (after decision) is rejected even when canonical/rehashed.
    srv = _ScriptServer()
    own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 15.0)
    _start_owner(own, srv, binding)
    req = schedule.SampleRequest(
        kind="reference",
        ordinal=0,
        reason="prelaunch",
        sequence=1,
        request=None,
        issued_at=time.monotonic() - 0.05,
        deadline=time.monotonic() + 30.0,
    )
    cs = time.monotonic()
    future_reply = _sample_payload(
        binding,
        req,
        previous=None,
        collection_start=cs,
        collection_end=time.monotonic() + 2.0,
        observer_job=observer_fixtures._job((observer_fixtures._member(20),)),
        owner_member=observer_fixtures._member(30),
    )
    srv.add_plan(future_reply)
    own.offer_sample(
        req,
        collection_start=cs,
        invocation=None,
        observer=observer_fixtures._job((observer_fixtures._member(20),)),
        owner=observer_fixtures._member(30),
    )
    with pytest.raises(OSError):
        own.poll()


def test_sticky_reentrant_wrong_thread_and_fatal_identity(tmp_path: Path) -> None:
    dirs, binding, authority = _scope(tmp_path, "guards", kind="reference", positions=0)

    # Sticky after bad acknowledgement; no retry/poll after fault.
    srv = _ScriptServer()
    own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 10.0)
    srv.add_plan(b"bad")
    own.offer_event("start", time=time.monotonic())
    poll_calls = srv.poll_calls
    with pytest.raises(OSError):
        own.poll()
    assert srv.poll_calls == poll_calls + 1
    offers = srv.offer_calls
    with pytest.raises(OSError):
        own.poll()
    with pytest.raises(OSError):
        own.offer_event("release", time=time.monotonic())
    assert srv.poll_calls == poll_calls + 1
    assert srv.offer_calls == offers

    # Reentrant poll from inside offer latches fault and never succeeds.
    srv = _ScriptServer()
    own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 10.0)

    def reenter_offer(_srv, _op, _payload, _deadline):
        own.poll()

    srv.on_offer = reenter_offer
    with pytest.raises(OSError):
        own.offer_event("start", time=time.monotonic())
    with pytest.raises(OSError):
        own.poll()
    with pytest.raises(OSError):
        own.offer_event("start", time=time.monotonic())

    # Reentrant call from inside poll also fails closed.
    srv = _ScriptServer()
    own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 10.0)
    t0 = time.monotonic()
    srv.add_plan(lambda _srv, _req: own.offer_event("release", time=t0))
    own.offer_event("start", time=t0)
    with pytest.raises(OSError):
        own.poll()
    with pytest.raises(OSError):
        own.poll()

    # Wrong-thread use fails closed without wire traffic.
    srv = _ScriptServer()
    own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 10.0)
    caught: list[BaseException] = []

    def worker() -> None:
        try:
            own.offer_event("start", time=time.monotonic())
        except BaseException as exc:
            caught.append(exc)

    thread = threading.Thread(target=worker, name="wrong-thread-owner")
    thread.start()
    thread.join(2.0)
    assert not thread.is_alive()
    assert len(caught) == 1 and isinstance(caught[0], OSError)
    assert srv.offer_calls == 0
    with pytest.raises(OSError):
        own.offer_event("start", time=time.monotonic())

    # Fatal identities are preserved, not wrapped, and leave sticky state.
    fatal = MemoryError("synthetic fatal")
    srv = _ScriptServer()
    srv.fail_offer = fatal
    own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 10.0)
    with pytest.raises(MemoryError) as caught_fatal:
        own.offer_event("start", time=time.monotonic())
    assert caught_fatal.value is fatal
    with pytest.raises(OSError):
        own.offer_event("start", time=time.monotonic())

    cancel = _CANCEL("synthetic cancel")
    srv = _ScriptServer()
    own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 10.0)
    srv.fail_poll = cancel
    own.offer_event("start", time=time.monotonic())
    with pytest.raises(_CANCEL) as caught_cancel:
        own.poll()
    assert caught_cancel.value is cancel
    with pytest.raises(OSError):
        own.poll()

    injected = OSError("synthetic server failure")
    srv = _ScriptServer()
    srv.fail_offer = injected
    own = owner_mod.ObserverOwner(srv, binding, time.monotonic() + 10.0)
    with pytest.raises(OSError) as caught_os:
        own.offer_event("start", time=time.monotonic())
    assert caught_os.value is injected
