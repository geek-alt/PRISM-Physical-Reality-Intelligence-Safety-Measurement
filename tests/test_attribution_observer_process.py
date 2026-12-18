"""Disposable Windows fixtures for PRISM-TASK-0052 fixed observer launch.

Real 0050 owner reservation, 0040F dual containment (invocation never launched), 0040H
authenticated channel, fixed observer module child and actual Part I service with one
read-only host prelaunch sample using real job/owner readings. Also focused failure
controls for malformed binding, non-start, deadlines, denied duplicate claim,
disconnect and cleanup. No production workload, archives, installs or delegation.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pytest

from prism import attribution_channel as channel
from prism import attribution_events as events
from prism import attribution_handoff as handoff
from prism import attribution_job as jobs
from prism import attribution_observer as observer
from prism import attribution_observer_channel as observer_channel
from prism import attribution_observer_process as process
from prism import attribution_quota as quota
from prism import attribution_reconciliation as recon
from prism import attribution_sample as sample_codec
from prism import attribution_sample_stream as stream
from prism import attribution_supervisor as supervisor

CAP = 4 * 1024 ** 3
_SCRIPT = Path(process.__file__).resolve()

_K = ctypes.WinDLL("kernel32", use_last_error=True)
_K.GlobalMemoryStatusEx.argtypes = [ctypes.c_void_p]
_K.GlobalMemoryStatusEx.restype = wintypes.BOOL


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


@pytest.fixture(autouse=True)
def _headroom() -> None:
    status = _MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    assert _K.GlobalMemoryStatusEx(ctypes.byref(status))
    assert status.ullAvailPhys >= CAP, "insufficient free physical memory"
    assert status.ullAvailPageFile >= CAP, "insufficient available commit"


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _dirs(tmp_path: Path, label: str = "attempt") -> dict[str, Path]:
    base = tmp_path / label
    base.mkdir()
    result: dict[str, Path] = {}
    for name in ("slots", "claims", "samples", "events"):
        path = base / name
        path.mkdir()
        result[name] = path
    return result


def _prior(
    reference_attempts: int = 0, action_attempts: int = 0
) -> quota.PriorCharges:
    return quota.PriorCharges(
        consumed_reference_attempts=reference_attempts,
        consumed_action_attempts=action_attempts,
        consumed_reference_positions=0,
        consumed_action_positions=0,
        sample_slots=0,
        sample_bytes=0,
        event_slots=0,
        event_bytes=0,
        failed_torn_sample_slots=0,
        failed_torn_sample_bytes=0,
        failed_torn_event_slots=0,
        failed_torn_event_bytes=0,
        supervisor_framing_bytes=0,
        invocation_log_bytes=0,
        binding_bytes=0,
        common_report_bytes=0,
        orphan_bytes=0,
    )


def _suffix(kind: str = "reference", positions: int = 1) -> quota.RemainingSuffix:
    return quota.RemainingSuffix(
        reference_attempts=1 if kind == "reference" else 0,
        action_attempts=1 if kind == "action" else 0,
        reference_positions=positions if kind == "reference" else 0,
        action_positions=positions if kind == "action" else 0,
    )


def _owner_reserve(
    dirs: dict[str, Path],
    *,
    kind: str = "reference",
    positions: int = 1,
    ordinal: int = 0,
    label: str = "manifest",
) -> handoff.HandoffBinding:
    inventory = quota.inventory_slots(dirs["slots"])
    binding = handoff.reserve_observer_handoff(
        dirs["slots"],
        prior=_prior(inventory.reference_count, inventory.action_count),
        suffix=_suffix(kind, positions),
        remaining_common_report_bytes=0,
        kind=kind,
        ordinal=ordinal,
        planned_positions=positions,
        manifest_sha256=_digest(f"{label}:{kind}:{ordinal}"),
        expected_inventory_digest=inventory.digest,
    )
    assert type(binding) is handoff.HandoffBinding
    return binding


def _reservation(binding: handoff.HandoffBinding) -> quota.AttemptReservation:
    return quota.AttemptReservation(
        kind=binding.kind,
        ordinal=binding.ordinal,
        name=binding.name,
        manifest_sha256=binding.manifest_sha256,
        prior_inventory_digest=binding.prior_inventory_digest,
        record_sha256=binding.record_sha256,
        record_bytes=binding.record_bytes,
    )


def _valid_pipe_name() -> str:
    return channel._PIPE_PREFIX + "0" * 32


def _make_token(
    binding: handoff.HandoffBinding,
    dirs: dict[str, Path],
    *,
    startup: float | None = None,
    service: float | None = None,
    pipe_name: str | None = None,
) -> str:
    if startup is None:
        startup = time.monotonic() + 20.0
    if service is None:
        service = time.monotonic() + 30.0
    launch_binding = handoff.LaunchBinding(
        kind=binding.kind,
        ordinal=binding.ordinal,
        planned_positions=binding.planned_positions,
        manifest_sha256=binding.manifest_sha256,
    )
    bootstrap = process._Bootstrap(
        handoff_bytes=binding.to_bytes(),
        expected_digest=binding.digest,
        launch_binding=launch_binding,
        pipe_name=pipe_name if pipe_name is not None else _valid_pipe_name(),
        slot_directory=dirs["slots"],
        claims_directory=dirs["claims"],
        samples_directory=dirs["samples"],
        events_directory=dirs["events"],
        startup_deadline=startup,
        service_deadline=service,
    )
    return process._encode_bootstrap(bootstrap)


def _snapshot(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            result[str(path.relative_to(root))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return result


def _assert_empty_failure_dirs(
    dirs: dict[str, Path], binding: handoff.HandoffBinding, slot_snapshot: dict[str, str]
) -> None:
    assert _snapshot(dirs["slots"]) == slot_snapshot
    assert list(dirs["slots"].iterdir()) == [dirs["slots"] / binding.name]
    assert list(dirs["claims"].iterdir()) == []
    assert list(dirs["samples"].iterdir()) == []
    assert list(dirs["events"].iterdir()) == []


def _assert_empty_jobs(dual: supervisor.DualJobOwner) -> None:
    observer_sample = dual.observer.sample()
    invocation_sample = dual.invocation.sample()
    assert observer_sample.members == ()
    assert observer_sample.active_member_count == 0
    assert observer_sample.listed_member_count == 0
    assert observer_sample.status == "ok"
    assert invocation_sample.members == ()
    assert invocation_sample.active_member_count == 0
    assert invocation_sample.listed_member_count == 0
    assert invocation_sample.total_processes == 0


def _wait_accepted(server: observer_channel.ObserverChannelServer, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if server.authenticated:
            return
        if server.poll_accept():
            return
        time.sleep(0.002)
    pytest.fail("observer channel authentication timed out")


def _wait_reply(server: observer_channel.ObserverChannelServer, timeout: float = 10.0) -> Any:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        reply = server.poll_reply()
        if reply is not None:
            return reply
        time.sleep(0.002)
    pytest.fail("observer reply timed out")


def _offer_and_reply(
    server: observer_channel.ObserverChannelServer,
    operation: str,
    payload: bytes,
    timeout: float = 10.0,
) -> bytes:
    request = server.offer(operation, payload, time.monotonic() + timeout)
    reply = _wait_reply(server, timeout)
    assert reply.request is request
    return reply.payload


def _wait_exit(owner: jobs.JobOwner, timeout: float = 10.0) -> int:
    code = owner.wait_exit(timeout)
    assert code is not None, "fixed observer child did not exit within bound"
    return code


def _prelaunch_sample(
    reservation: quota.AttemptReservation,
    observer_snapshot: Any,
    owner_snapshot: Any,
    start: float,
) -> sample_codec.ResourceSample:
    return sample_codec.ResourceSample(
        kind=reservation.kind,
        ordinal=reservation.ordinal,
        manifest_sha256=reservation.manifest_sha256,
        slot_sha256=reservation.record_sha256,
        sequence=1,
        reason="prelaunch",
        classification="partial",
        request=None,
        collection_start=start,
        collection_end=start,
        previous_sha256=None,
        host=None,
        host_failure="unavailable",
        invocation=None,
        invocation_failure=None,
        observer=observer_snapshot,
        observer_failure=None,
        owner=owner_snapshot,
        owner_failure=None,
    )


def test_success_fixed_child_prelaunch_cold_reconciliation_and_no_members(
    tmp_path: Path, record_property: Any
) -> None:
    dirs = _dirs(tmp_path, "success")
    binding = _owner_reserve(dirs, label="success")
    reservation = _reservation(binding)
    slot_snapshot = _snapshot(dirs["slots"])
    metrics: dict[str, Any] = {}
    with supervisor.DualJobOwner(
        observer_commit_limit=CAP,
        invocation_commit_limit=CAP,
        owner_reserve=1,
    ) as dual:
        with observer_channel.ObserverChannelServer(dual.observer) as server:
            t_start = time.monotonic()
            startup_deadline = t_start + 20.0
            service_deadline = t_start + 30.0
            identity = process.launch_observer(
                dual.observer,
                server,
                binding,
                slot_directory=dirs["slots"],
                claims_directory=dirs["claims"],
                samples_directory=dirs["samples"],
                events_directory=dirs["events"],
                startup_deadline=startup_deadline,
                service_deadline=service_deadline,
            )
            t_launched = time.monotonic()
            assert identity.pid > 0 and identity.creation_time > 0
            assert t_launched < startup_deadline
            _wait_accepted(server, 15.0)
            t_accepted = time.monotonic()
            assert t_accepted < startup_deadline
            assert server.authenticated

            assert dual.invocation._launch_attempted is False
            owner_reading = dual.owner_observation()
            observer_snapshot = dual.observer.sample()
            assert observer_snapshot.active_member_count >= 1
            assert observer_snapshot.job_memory_limit_bytes == CAP

            start_time = time.monotonic()
            start_payload = observer.encode_event_request("start", time=start_time)
            start_reply = _offer_and_reply(server, "event", start_payload, 15.0)
            start_ack = observer.decode_event_ack(start_reply)
            assert start_ack.ordinal == 0
            assert start_ack.record_type == "start"
            assert start_ack.previous_hash == "0" * 64
            assert start_ack.current_hash != start_ack.previous_hash
            assert start_ack.event is None

            sample_start = time.monotonic()
            sample = _prelaunch_sample(
                reservation, observer_snapshot, owner_reading, sample_start
            )
            sample_payload = observer.encode_sample_request(sample)
            sample_reply = _offer_and_reply(server, "sample", sample_payload, 15.0)
            decoded = sample_codec.decode_sample(
                sample_reply,
                expected_kind=reservation.kind,
                expected_ordinal=reservation.ordinal,
                expected_manifest_sha256=reservation.manifest_sha256,
                expected_slot_sha256=reservation.record_sha256,
                expected_sequence=1,
                expected_previous_sha256=None,
            )
            assert decoded.reason == "prelaunch"
            assert decoded.request is None
            assert decoded.classification == "complete"
            assert decoded.invocation is None and decoded.invocation_failure is None
            assert decoded.observer == observer_snapshot
            assert decoded.owner == owner_reading
            assert decoded.host is not None and decoded.host_failure is None
            assert decoded.host.host_memory.total_physical_bytes > 0
            assert decoded.host.volume.total_bytes > 0
            assert decoded.host.nvidia[0].total_bytes > 0
            assert decoded.collection_start == sample_start
            assert decoded.collection_end >= decoded.collection_start

            closure_time = time.monotonic()
            closure_payload = observer.encode_event_request("closure", time=closure_time)
            closure_reply = _offer_and_reply(server, "event", closure_payload, 15.0)
            closure_ack = observer.decode_event_ack(closure_reply)
            assert closure_ack.ordinal == 1
            assert closure_ack.record_type == "closure"
            assert closure_ack.previous_hash == start_ack.current_hash
            assert closure_ack.binding == start_ack.binding

            close_reply = _offer_and_reply(
                server, "close", observer.encode_close_request(), 15.0
            )
            summary = observer.decode_close_reply(close_reply)
            assert server.finished is True
            exit_code = _wait_exit(dual.observer, 15.0)
            t_exited = time.monotonic()
            assert exit_code == 0
            _assert_empty_jobs(dual)

            metrics.update(
                {
                    "launch_seconds": round(t_launched - t_start, 6),
                    "startup_auth_seconds": round(t_accepted - t_start, 6),
                    "total_seconds": round(t_exited - t_start, 6),
                    "observer_members_at_sample": observer_snapshot.active_member_count,
                    "observer_peak_job_commit_bytes": observer_snapshot.peak_job_commit_bytes,
                    "owner_working_set_bytes": owner_reading.working_set_bytes,
                    "owner_private_bytes": owner_reading.private_bytes,
                }
            )

    # Cold post-process verification and independent 0051 reconciliation.
    slot_entries = list(dirs["slots"].iterdir())
    assert [entry.name for entry in slot_entries] == ["reference-000.slot"]
    assert slot_entries[0].stat().st_size == quota.RECORD_BYTES == 75
    assert (
        hashlib.sha256(slot_entries[0].read_bytes()).hexdigest()
        == slot_snapshot["reference-000.slot"]
    )
    claim_entries = list(dirs["claims"].iterdir())
    assert [entry.name for entry in claim_entries] == ["reference-000.claim"]
    assert claim_entries[0].stat().st_size == handoff.HANDOFF_BYTES == 174
    assert claim_entries[0].read_bytes() == binding.to_bytes()
    sample_name = stream.sample_stream_name(reservation.kind, reservation.ordinal)
    event_name = events.journal_name(reservation.kind, reservation.ordinal)
    assert [entry.name for entry in dirs["samples"].iterdir()] == [sample_name]
    assert [entry.name for entry in dirs["events"].iterdir()] == [event_name]
    assert (dirs["samples"] / sample_name).read_bytes() == sample_reply
    assert (dirs["events"] / event_name).stat().st_size == 2 * events.EVENT_RECORD_BYTES

    inventory = quota.inventory_slots(dirs["slots"])
    assert inventory.reference_count == 1 and inventory.action_count == 0
    assert inventory.total_count == 1
    assert inventory.digest == binding.post_inventory_digest
    assert inventory.requires_disposition is False
    assert binding.prior_inventory_digest == recon.EMPTY_INVENTORY_DIGEST

    assert summary.kind == "reference" and summary.ordinal == 0
    assert summary.manifest_sha256 == binding.manifest_sha256
    assert summary.slot_sha256 == binding.record_sha256
    assert summary.event_binding == start_ack.binding
    assert summary.sample_count == 1
    assert summary.sample_bytes == len(sample_reply)
    assert summary.sample_head == sample_reply[-32:].hex()
    assert summary.sample_charged_slots == 1
    assert summary.sample_charged_bytes == len(sample_reply)
    assert summary.event_count == 2
    assert summary.event_bytes == 2 * events.EVENT_RECORD_BYTES
    assert summary.event_charged_slots == 2
    assert summary.event_charged_bytes == summary.event_bytes
    assert summary.event_head == closure_ack.current_hash

    sample_inventory = stream.inspect_sample_stream(
        dirs["samples"],
        reservation,
        positions=1,
        expected_count=1,
        expected_final_sha256=summary.sample_head,
    )
    assert sample_inventory.state == "intact"
    assert sample_inventory.complete_count == 1
    assert sample_inventory.size == summary.sample_bytes
    assert sample_inventory.last_verified_sha256 == summary.sample_head

    fresh_allowance = quota.AttemptAllowance("reference", 1)
    for _ in range(summary.event_count):
        fresh_allowance.charge_event(events.EVENT_RECORD_BYTES)
    journal = events.inspect_event_journal(dirs["events"], reservation, fresh_allowance)
    assert journal.structurally_complete is True
    assert journal.closed is True
    assert journal.complete_records == summary.event_count
    assert journal.size == summary.event_bytes
    assert journal.binding == start_ack.binding
    assert journal.chain_head == summary.event_head
    assert journal.markers == ("start", "closure")
    assert journal.pending_gate is None and journal.pending_finish is None

    before_reconcile = {
        "slots": _snapshot(dirs["slots"]),
        "claims": _snapshot(dirs["claims"]),
        "samples": _snapshot(dirs["samples"]),
        "events": _snapshot(dirs["events"]),
    }
    expectation = recon.TransferExpectation(
        handoff_digest=binding.digest,
        kind="reference",
        ordinal=0,
        manifest_sha256=binding.manifest_sha256,
        planned_positions=1,
        sample_directory=dirs["samples"],
        event_directory=dirs["events"],
        sample_count=1,
        sample_head=summary.sample_head,
        event_count=2,
        event_head=summary.event_head,
    )
    result = recon.reconcile_transfer_history(
        dirs["slots"],
        dirs["claims"],
        expected_final_inventory_digest=inventory.digest,
        expectations=(expectation,),
    )
    assert result.reference.attempts == 1
    assert result.reference.sample_count == 1
    assert result.reference.sample_bytes == len(sample_reply)
    assert result.reference.event_count == 2
    assert result.reference.event_bytes == 2 * events.EVENT_RECORD_BYTES
    assert result.reference.supervisor_framing_bytes == 249
    assert result.action.attempts == 0
    assert result.total_attempts == 1
    assert result.final_inventory_digest == inventory.digest
    after_reconcile = {
        "slots": _snapshot(dirs["slots"]),
        "claims": _snapshot(dirs["claims"]),
        "samples": _snapshot(dirs["samples"]),
        "events": _snapshot(dirs["events"]),
    }
    assert after_reconcile == before_reconcile
    for name, value in metrics.items():
        record_property(name, value)
    print("PRISM-TASK-0052 success metrics " + json.dumps(metrics, sort_keys=True))


def test_malformed_binding_real_child_rejected_before_h_and_claim(tmp_path: Path) -> None:
    for label, offset_delta in (("digest", 64), ("scope", 32)):
        dirs = _dirs(tmp_path, f"malformed-{label}")
        binding = _owner_reserve(dirs, label=f"malformed-{label}")
        slot_snapshot = _snapshot(dirs["slots"])
        base = bytes.fromhex(_make_token(binding, dirs))
        raw = bytearray(base)
        raw[process._HEADER.size - offset_delta] ^= 0x01
        tampered = bytes(raw).hex()
        with jobs.JobOwner(CAP) as owner:
            owner.launch_suspended(
                str(_SCRIPT), (tampered,), deadline=time.monotonic() + 20.0
            )
            owner.resume()
            assert _wait_exit(owner, 10.0) == 1
        _assert_empty_failure_dirs(dirs, binding, slot_snapshot)


def test_bootstrap_strict_validation_and_silent_nonzero_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dirs = _dirs(tmp_path, "bootstrap")
    binding = _owner_reserve(dirs, label="bootstrap")
    slot_snapshot = _snapshot(dirs["slots"])
    token = _make_token(binding, dirs)
    decoded = process._decode_bootstrap(token)
    assert decoded.handoff_bytes == binding.to_bytes()
    assert decoded.expected_digest == binding.digest
    assert decoded.launch_binding.kind == binding.kind
    assert decoded.launch_binding.ordinal == binding.ordinal
    assert decoded.launch_binding.planned_positions == binding.planned_positions
    assert decoded.launch_binding.manifest_sha256 == binding.manifest_sha256
    assert decoded.slot_directory == dirs["slots"]
    assert decoded.claims_directory == dirs["claims"]
    assert decoded.samples_directory == dirs["samples"]
    assert decoded.events_directory == dirs["events"]
    assert decoded.pipe_name == _valid_pipe_name()

    raw = bytes.fromhex(token)
    header_size = process._HEADER.size
    mutated_raws = [
        b"\x00" * len(raw),
        raw[:-1],
        raw + b"\x00",
        bytes([raw[0] ^ 1]) + raw[1:],
        raw[:8] + bytes([raw[8] ^ 1]) + raw[9:],
        raw[:9] + b"\x09" + raw[10:],
        raw[:header_size - 64] + bytes([raw[header_size - 64] ^ 1]) + raw[header_size - 63:],
        raw[:header_size - 32] + bytes([raw[header_size - 32] ^ 1]) + raw[header_size - 31:],
        raw[:13] + b"\x7f\xf8\x00\x00\x00\x00\x00\x00" + raw[21:],
    ]
    for bad_raw in mutated_raws:
        with pytest.raises(ValueError):
            process._decode_bootstrap(bad_raw.hex())
    for bad_token in (
        None,
        123,
        b"00",
        "",
        "0",
        "zz",
        "ABCD",
        token.upper(),
        token + "00",
        "00" * (process._MAX_BOOTSTRAP_BYTES + 1),
    ):
        with pytest.raises((TypeError, ValueError)):
            process._decode_bootstrap(bad_token)

    def make_bootstrap(**overrides: Any) -> process._Bootstrap:
        values: dict[str, Any] = {
            "handoff_bytes": binding.to_bytes(),
            "expected_digest": binding.digest,
            "launch_binding": handoff.LaunchBinding(
                kind=binding.kind,
                ordinal=binding.ordinal,
                planned_positions=binding.planned_positions,
                manifest_sha256=binding.manifest_sha256,
            ),
            "pipe_name": _valid_pipe_name(),
            "slot_directory": dirs["slots"],
            "claims_directory": dirs["claims"],
            "samples_directory": dirs["samples"],
            "events_directory": dirs["events"],
            "startup_deadline": time.monotonic() + 20.0,
            "service_deadline": time.monotonic() + 30.0,
        }
        values.update(overrides)
        return process._Bootstrap(**values)

    (tmp_path / "plain-file").write_text("x", encoding="utf-8")
    for field, bad in (
        ("handoff_bytes", b"short"),
        ("expected_digest", "0" * 64),
        ("launch_binding", object()),
        ("pipe_name", "invalid"),
        ("slot_directory", "relative"),
        ("slot_directory", Path("relative")),
        ("slot_directory", tmp_path / "missing"),
        ("slot_directory", tmp_path / "plain-file"),
        ("startup_deadline", True),
        ("startup_deadline", float("nan")),
        ("startup_deadline", float("inf")),
        ("startup_deadline", 0.0),
        ("startup_deadline", -1.0),
        ("service_deadline", "later"),
    ):
        with pytest.raises(Exception):
            make_bootstrap(**{field: bad})

    # In-process script entry rejects malformed args/tokens silently.
    capsys.readouterr()
    assert process._script_main([]) == 1
    assert process._script_main([str(_SCRIPT)]) == 1
    assert process._script_main([str(_SCRIPT), "not-hex"]) == 1
    assert process._script_main([str(_SCRIPT), token, "extra"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
    _assert_empty_failure_dirs(dirs, binding, slot_snapshot)


@pytest.mark.parametrize("variant", ["release", "close"])
def test_non_start_first_request_rejected_without_claim(
    tmp_path: Path, variant: str
) -> None:
    dirs = _dirs(tmp_path, f"nonstart-{variant}")
    binding = _owner_reserve(dirs, label=f"nonstart-{variant}")
    slot_snapshot = _snapshot(dirs["slots"])
    with supervisor.DualJobOwner(
        observer_commit_limit=CAP, invocation_commit_limit=CAP, owner_reserve=1
    ) as dual:
        with observer_channel.ObserverChannelServer(dual.observer) as server:
            process.launch_observer(
                dual.observer,
                server,
                binding,
                slot_directory=dirs["slots"],
                claims_directory=dirs["claims"],
                samples_directory=dirs["samples"],
                events_directory=dirs["events"],
                startup_deadline=time.monotonic() + 20.0,
                service_deadline=time.monotonic() + 30.0,
            )
            _wait_accepted(server, 15.0)
            if variant == "release":
                server.offer(
                    "event",
                    observer.encode_event_request("release", time=time.monotonic()),
                    time.monotonic() + 10.0,
                )
            else:
                server.offer(
                    "close", observer.encode_close_request(), time.monotonic() + 10.0
                )
            assert _wait_exit(dual.observer, 15.0) == 1
            _assert_empty_jobs(dual)
    _assert_empty_failure_dirs(dirs, binding, slot_snapshot)


def test_startup_deadline_expiry_before_start_leaves_no_claim(tmp_path: Path) -> None:
    dirs = _dirs(tmp_path, "deadline")
    binding = _owner_reserve(dirs, label="deadline")
    slot_snapshot = _snapshot(dirs["slots"])
    with supervisor.DualJobOwner(
        observer_commit_limit=CAP, invocation_commit_limit=CAP, owner_reserve=1
    ) as dual:
        with observer_channel.ObserverChannelServer(dual.observer) as server:
            t0 = time.monotonic()
            process.launch_observer(
                dual.observer,
                server,
                binding,
                slot_directory=dirs["slots"],
                claims_directory=dirs["claims"],
                samples_directory=dirs["samples"],
                events_directory=dirs["events"],
                startup_deadline=t0 + 2.5,
                service_deadline=t0 + 20.0,
            )
            _wait_accepted(server, 8.0)
            assert _wait_exit(dual.observer, 10.0) == 1
            elapsed = time.monotonic() - t0
            assert elapsed >= 1.0
            _assert_empty_jobs(dual)
    _assert_empty_failure_dirs(dirs, binding, slot_snapshot)


def test_expired_first_request_deadline_leaves_no_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dirs = _dirs(tmp_path, "request-deadline")
    binding = _owner_reserve(dirs, label="request-deadline")
    slot_snapshot = _snapshot(dirs["slots"])
    token = _make_token(binding, dirs)
    expired = time.monotonic() - 1.0
    if expired <= 0.0:
        expired = 1e-9
    first = observer_channel.ObserverRequest(
        sequence=1,
        operation="event",
        deadline=expired,
        payload=observer.encode_event_request("start", time=time.monotonic()),
    )

    class _ExpiredClient:
        def __enter__(self) -> "_ExpiredClient":
            return self

        def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
            return False

        def try_receive(self) -> Any:
            return first

    monkeypatch.setattr(
        process._observer_channel,
        "ObserverChannelClient",
        lambda pipe_name: _ExpiredClient(),
    )
    assert process._run_child(token) == 1
    _assert_empty_failure_dirs(dirs, binding, slot_snapshot)


def test_denied_duplicate_claim_preserves_existing_claim_and_writes_nothing(
    tmp_path: Path,
) -> None:
    dirs = _dirs(tmp_path, "duplicate")
    binding = _owner_reserve(dirs, label="duplicate")
    slot_snapshot = _snapshot(dirs["slots"])
    existing_claim = dirs["claims"] / "reference-000.claim"
    claim_bytes = binding.to_bytes()
    existing_claim.write_bytes(claim_bytes)
    claim_snapshot = _snapshot(dirs["claims"])
    with supervisor.DualJobOwner(
        observer_commit_limit=CAP, invocation_commit_limit=CAP, owner_reserve=1
    ) as dual:
        with observer_channel.ObserverChannelServer(dual.observer) as server:
            process.launch_observer(
                dual.observer,
                server,
                binding,
                slot_directory=dirs["slots"],
                claims_directory=dirs["claims"],
                samples_directory=dirs["samples"],
                events_directory=dirs["events"],
                startup_deadline=time.monotonic() + 20.0,
                service_deadline=time.monotonic() + 30.0,
            )
            _wait_accepted(server, 15.0)
            server.offer(
                "event",
                observer.encode_event_request("start", time=time.monotonic()),
                time.monotonic() + 10.0,
            )
            assert _wait_exit(dual.observer, 15.0) == 1
            _assert_empty_jobs(dual)
    assert existing_claim.read_bytes() == claim_bytes
    assert _snapshot(dirs["claims"]) == claim_snapshot
    assert _snapshot(dirs["slots"]) == slot_snapshot
    assert list(dirs["samples"].iterdir()) == []
    assert list(dirs["events"].iterdir()) == []


def test_disconnect_before_start_leaves_no_claim(tmp_path: Path) -> None:
    dirs = _dirs(tmp_path, "disconnect")
    binding = _owner_reserve(dirs, label="disconnect")
    slot_snapshot = _snapshot(dirs["slots"])
    with supervisor.DualJobOwner(
        observer_commit_limit=CAP, invocation_commit_limit=CAP, owner_reserve=1
    ) as dual:
        server = observer_channel.ObserverChannelServer(dual.observer)
        with server:
            process.launch_observer(
                dual.observer,
                server,
                binding,
                slot_directory=dirs["slots"],
                claims_directory=dirs["claims"],
                samples_directory=dirs["samples"],
                events_directory=dirs["events"],
                startup_deadline=time.monotonic() + 20.0,
                service_deadline=time.monotonic() + 30.0,
            )
            _wait_accepted(server, 15.0)
        assert _wait_exit(dual.observer, 15.0) == 1
        _assert_empty_jobs(dual)
    _assert_empty_failure_dirs(dirs, binding, slot_snapshot)


def test_launch_helper_validation_single_use_and_cleanup(tmp_path: Path) -> None:
    dirs = _dirs(tmp_path, "helper")
    binding = _owner_reserve(dirs, label="helper")
    slot_snapshot = _snapshot(dirs["slots"])
    common = {
        "slot_directory": dirs["slots"],
        "claims_directory": dirs["claims"],
        "samples_directory": dirs["samples"],
        "events_directory": dirs["events"],
        "startup_deadline": time.monotonic() + 20.0,
        "service_deadline": time.monotonic() + 30.0,
    }
    with supervisor.DualJobOwner(
        observer_commit_limit=CAP, invocation_commit_limit=CAP, owner_reserve=1
    ) as dual:
        with observer_channel.ObserverChannelServer(dual.observer) as server:
            with pytest.raises(ValueError):
                process.launch_observer(dual.invocation, server, binding, **common)
            with pytest.raises(TypeError):
                process.launch_observer(dual.observer, object(), binding, **common)
            with pytest.raises(TypeError):
                process.launch_observer(dual.observer, server, object(), **common)
            with pytest.raises(TypeError):
                process.launch_observer(
                    dual.observer, server, binding, **{**common, "slot_directory": str(dirs["slots"])}
                )
            with pytest.raises(ValueError):
                process.launch_observer(
                    dual.observer, server, binding, **{**common, "claims_directory": Path("relative")}
                )
            with pytest.raises(ValueError):
                process.launch_observer(
                    dual.observer, server, binding, **{**common, "samples_directory": tmp_path / "missing"}
                )
            with pytest.raises(TypeError):
                process.launch_observer(
                    dual.observer, server, binding, **{**common, "startup_deadline": True}
                )
            with pytest.raises(ValueError):
                process.launch_observer(
                    dual.observer, server, binding, **{**common, "service_deadline": float("nan")}
                )
            with pytest.raises(TimeoutError):
                process.launch_observer(
                    dual.observer,
                    server,
                    binding,
                    **{**common, "startup_deadline": time.monotonic() - 1.0},
                )
            assert dual.observer._launch_attempted is False
            assert dual.invocation._launch_attempted is False
            assert list(dirs["claims"].iterdir()) == []
            process.launch_observer(dual.observer, server, binding, **common)
            with pytest.raises(RuntimeError):
                process.launch_observer(dual.observer, server, binding, **common)
        assert _wait_exit(dual.observer, 15.0) == 1
        _assert_empty_jobs(dual)
    _assert_empty_failure_dirs(dirs, binding, slot_snapshot)


def test_child_requires_receipt_and_cleanup_failures_are_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakeClient:
        def __init__(
            self,
            first: observer_channel.ObserverRequest,
            *,
            receipt_confirmed: bool = True,
            finished: bool = True,
            exit_error: bool = False,
        ) -> None:
            self._first = first
            self.receipt_confirmed = receipt_confirmed
            self.finished = finished
            self.exit_error = exit_error

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
            if self.exit_error:
                raise OSError("client cleanup failure")
            return False

        def try_receive(self) -> Any:
            return self._first

        def reply(self, request: Any, payload: bytes) -> None:
            return None

        def poll_receipt(self) -> bool:
            return True

    class _FakeService:
        def __init__(self, exit_error: bool = False) -> None:
            self.exit_error = exit_error

        def __enter__(self) -> "_FakeService":
            return self

        def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
            if self.exit_error:
                raise OSError("service cleanup failure")
            return False

        def serve(self) -> None:
            return None

    cases = (
        ("success-control", True, True, False, False, 0),
        ("missing-receipt", False, True, False, False, 1),
        ("service-cleanup", True, True, True, False, 1),
        ("client-cleanup", True, True, False, True, 1),
    )
    for label, receipt, finished, service_error, client_error, expected in cases:
        dirs = _dirs(tmp_path, label)
        binding = _owner_reserve(dirs, label=label)
        token = _make_token(binding, dirs)
        first = observer_channel.ObserverRequest(
            sequence=1,
            operation="event",
            deadline=time.monotonic() + 10.0,
            payload=observer.encode_event_request("start", time=time.monotonic()),
        )
        fake_client = _FakeClient(
            first,
            receipt_confirmed=receipt,
            finished=finished,
            exit_error=client_error,
        )
        monkeypatch.setattr(
            process._observer_channel,
            "ObserverChannelClient",
            lambda pipe_name: fake_client,
        )
        monkeypatch.setattr(
            process._observer,
            "ObserverService",
            lambda *args, **kwargs: _FakeService(exit_error=service_error),
        )
        assert process._run_child(token) == expected
        assert (dirs["claims"] / "reference-000.claim").read_bytes() == binding.to_bytes()
        assert list(dirs["samples"].iterdir()) == []
        assert list(dirs["events"].iterdir()) == []

def _run_deterministic_child(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    label: str,
    *,
    setup_at: float = 10.0,
    before_first_reply_at: float | None = None,
    after_first_reply_at: float | None = None,
    later_at: float | None = None,
    service_exit_at: float | None = None,
    client_cleanup_at: float | None = None,
) -> dict[str, Any]:
    dirs = _dirs(tmp_path, label)
    binding = _owner_reserve(dirs, label=label)
    token = _make_token(binding, dirs, startup=20.0, service=50.0)
    clock = [10.0]
    replies: list[tuple[Any, bytes]] = []

    class Probe:
        def __enter__(self) -> "Probe":
            clock[0] = setup_at
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

    class Client:
        receipt_confirmed = True
        finished = True

        def __init__(self) -> None:
            self.requests = [
                observer_channel.ObserverRequest(
                    sequence=1,
                    operation="event",
                    deadline=40.0,
                    payload=observer.encode_event_request("start", time=10.0),
                ),
                observer_channel.ObserverRequest(
                    sequence=2,
                    operation="event",
                    deadline=40.0,
                    payload=observer.encode_event_request("closure", time=21.0),
                ),
                observer_channel.ObserverRequest(
                    sequence=3,
                    operation="close",
                    deadline=40.0,
                    payload=observer.encode_close_request(),
                ),
            ]
            self.index = 0

        def __enter__(self) -> "Client":
            return self

        def __exit__(self, *args: Any) -> bool:
            if client_cleanup_at is not None:
                clock[0] = client_cleanup_at
            return False

        def try_receive(self) -> Any:
            if replies and later_at is not None:
                clock[0] = later_at
            if self.index >= len(self.requests):
                return None
            request = self.requests[self.index]
            self.index += 1
            return request

        def reply(self, request: Any, payload: bytes) -> None:
            replies.append((request, payload))
            if request is self.requests[0] and after_first_reply_at is not None:
                clock[0] = after_first_reply_at

        def poll_receipt(self) -> bool:
            return True

    client = Client()
    original_append = events.EventJournalWriter.append
    original_service_exit = observer.ObserverService.__exit__

    def append(self: Any, record_type: Any, time_value: Any, **kwargs: Any) -> Any:
        record = original_append(self, record_type, time_value, **kwargs)
        if record_type == "start" and before_first_reply_at is not None:
            clock[0] = before_first_reply_at
        return record

    def service_exit(self: Any, *args: Any) -> Any:
        result = original_service_exit(self, *args)
        if service_exit_at is not None:
            clock[0] = service_exit_at
        return result

    with monkeypatch.context() as patch:
        patch.setattr(time, "monotonic", lambda: clock[0])
        patch.setattr(observer, "HostProbe", Probe)
        patch.setattr(observer_channel, "ObserverChannelClient", lambda name: client)
        patch.setattr(events.EventJournalWriter, "append", append)
        patch.setattr(observer.ObserverService, "__exit__", service_exit)
        result = process._run_child(token)
    return {
        "result": result,
        "dirs": dirs,
        "binding": binding,
        "client": client,
        "replies": replies,
    }


def test_deterministic_setup_rollover_and_valid_later_closure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    valid = _run_deterministic_child(
        monkeypatch, tmp_path, "setup-pass", setup_at=19.99, later_at=21.0
    )
    assert valid["result"] == 0
    assert len(valid["replies"]) == 3
    first, closure, close = valid["replies"]
    assert first[0] is valid["client"].requests[0]
    assert closure[0] is valid["client"].requests[1]
    assert close[0] is valid["client"].requests[2]
    assert first[0].deadline == closure[0].deadline == close[0].deadline == 40.0
    assert [request.operation for request, _ in valid["replies"]] == [
        "event",
        "event",
        "close",
    ]
    summary = observer.decode_close_reply(close[1])
    assert summary.sample_count == 0
    assert summary.event_count == 2
    dirs = valid["dirs"]
    binding = valid["binding"]
    assert (dirs["claims"] / "reference-000.claim").read_bytes() == binding.to_bytes()
    reservation = _reservation(binding)
    fresh_allowance = quota.AttemptAllowance("reference", 1)
    for _ in range(2):
        fresh_allowance.charge_event(events.EVENT_RECORD_BYTES)
    journal = events.inspect_event_journal(dirs["events"], reservation, fresh_allowance)
    assert journal.closed is True and journal.structurally_complete is True
    assert journal.markers == ("start", "closure")
    assert journal.complete_records == 2

    for index, at in enumerate((20.0, 20.01)):
        failed = _run_deterministic_child(
            monkeypatch, tmp_path, f"setup-late-{index}", setup_at=at
        )
        assert failed["result"] == 1
        assert failed["replies"] == []
        failed_dirs = failed["dirs"]
        failed_binding = failed["binding"]
        assert (failed_dirs["claims"] / "reference-000.claim").read_bytes() == failed_binding.to_bytes()
        for name in ("samples", "events"):
            for path in failed_dirs[name].iterdir():
                assert path.stat().st_size == 0


def test_deterministic_first_ack_rollover_and_service_cleanup_expiry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    before = _run_deterministic_child(
        monkeypatch,
        tmp_path,
        "ack-before",
        setup_at=10.0,
        before_first_reply_at=20.0,
    )
    assert before["result"] == 1
    assert before["replies"] == []
    before_dirs = before["dirs"]
    assert (
        before_dirs["claims"] / "reference-000.claim"
    ).read_bytes() == before["binding"].to_bytes()
    event_path = before_dirs["events"] / events.journal_name("reference", 0)
    assert event_path.stat().st_size == events.EVENT_RECORD_BYTES

    after = _run_deterministic_child(
        monkeypatch,
        tmp_path,
        "ack-after",
        setup_at=10.0,
        after_first_reply_at=20.0,
    )
    assert after["result"] == 1
    assert len(after["replies"]) == 1
    assert after["replies"][0][0] is after["client"].requests[0]
    assert after["replies"][0][0].deadline == 40.0
    after_dirs = after["dirs"]
    assert (
        after_dirs["claims"] / "reference-000.claim"
    ).read_bytes() == after["binding"].to_bytes()
    event_path = after_dirs["events"] / events.journal_name("reference", 0)
    assert event_path.stat().st_size == events.EVENT_RECORD_BYTES

    for label, option in (
        ("service-exit-expiry", {"service_exit_at": 50.0}),
        ("client-exit-expiry", {"client_cleanup_at": 50.0}),
    ):
        expired = _run_deterministic_child(
            monkeypatch,
            tmp_path,
            label,
            setup_at=19.99,
            later_at=21.0,
            **option,
        )
        assert expired["result"] == 1
        assert len(expired["replies"]) == 3
        assert expired["replies"][2][0].operation == "close"
        expired_dirs = expired["dirs"]
        expired_binding = expired["binding"]
        assert (
            expired_dirs["claims"] / "reference-000.claim"
        ).read_bytes() == expired_binding.to_bytes()
        allowance = quota.AttemptAllowance("reference", 1)
        for _ in range(2):
            allowance.charge_event(events.EVENT_RECORD_BYTES)
        journal = events.inspect_event_journal(
            expired_dirs["events"], _reservation(expired_binding), allowance
        )
        assert journal.closed is True and journal.structurally_complete is True
        assert journal.markers == ("start", "closure")

