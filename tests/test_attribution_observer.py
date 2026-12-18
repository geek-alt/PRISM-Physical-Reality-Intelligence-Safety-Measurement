"""Temp-only synthetic tests for PRISM-TASK-0040 Part I observer service.

Synthetic provider and in-process fake H client tests with actual 0048/0040E writers and
0040D reservations, plus one disposable authenticated Part H observer fixture in a 0039
job using the real read-only HostProbe, parent owner/observer job readings and explicit
prelaunch invocation absence. No invocation launch, real workload, ledger, archive,
WORLD, inference, network or experiment input is used. Fixture readings are never
episodes.
"""

from __future__ import annotations

import ast
import ctypes
import ctypes.wintypes as wintypes
import gc
import hashlib
import json
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import pytest

from prism import attribution_events as events
from prism import attribution_job as jobs
from prism import attribution_observer as observer
from prism import attribution_observer_channel as observer_channel
from prism import attribution_quota as quota
from prism import attribution_resources as resources
from prism import attribution_sample as sample_codec
from prism import attribution_sample_stream as stream
from prism import attribution_supervisor as supervisor
from prism.attribution_job import JobSample, MemberObservation
from prism.attribution_resources import (
    GpuAdapter,
    HostMemory,
    HostObservation,
    HostProbe,
    NvidiaMemory,
    VolumeSpace,
    WddmReading,
)

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
CAP = 4 * 1024 ** 3
_FLAGS = 0x2200
_SAMPLE_HEADER_MAGIC = b"PRISMOS1"
_EVENT_MAGIC = b"PRISMOS2"
_BINDING_DOMAIN = b"prism-attribution-event-binding-v1\n"

_K = ctypes.WinDLL("kernel32", use_last_error=True)
_K.GetCurrentProcess.restype = wintypes.HANDLE
_K.GetProcessHandleCount.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
_K.GetProcessHandleCount.restype = wintypes.BOOL
_K.GlobalMemoryStatusEx.argtypes = [ctypes.c_void_p]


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


def _assert_headroom() -> None:
    status = _MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    assert _K.GlobalMemoryStatusEx(ctypes.byref(status))
    assert status.ullAvailPhys >= CAP, "insufficient free physical memory"
    assert status.ullAvailPageFile >= CAP, "insufficient available commit"


def _handle_count() -> int:
    count = wintypes.DWORD(0)
    assert _K.GetProcessHandleCount(_K.GetCurrentProcess(), ctypes.byref(count))
    return int(count.value)


def _fixture_threads() -> list[str]:
    return [thread.name for thread in threading.enumerate() if thread.name.startswith("prism-")]


@pytest.fixture(scope="session", autouse=True)
def _warm_one_time_setup(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Absorb verified-primitive one-time handles before per-test balance checks."""
    _assert_headroom()
    base = tmp_path_factory.mktemp("observer-service-warm")
    sample_dir, event_dir, reservation, allowance = _scope(
        base, "warm", kind="reference", positions=0
    )
    clock = _SteppingClock()
    steps: list[Any] = []
    _event_step(steps, clock, "start")
    _event_step(steps, clock, "closure")
    _close_step(steps)
    client = _FakeClient(steps)
    with observer.ObserverService(
        client, reservation, allowance, sample_dir, event_dir,
        time.monotonic() + 5.0, probe=HostProbe(_native=_FakeNative()),
    ) as service:
        summary = service.serve()
    stream.inspect_sample_stream(
        sample_dir, reservation, positions=0, expected_count=0,
        expected_final_sha256=None,
    )
    events.inspect_event_journal(event_dir, reservation, allowance)
    assert summary.event_count == 2
    # Warm one-time JobOwner/channel handle setup used by the real H fixture.
    script = base / "warm-child.py"
    script.write_text("import time\ntime.sleep(0.02)\n", encoding="utf-8")
    with jobs.JobOwner(CAP) as owner:
        with observer_channel.ObserverChannelServer(owner) as server:
            assert server.pipe_name
            from prism import attribution_channel as channel

            channel._current_user_sddl()
        owner.launch_suspended(str(script), (), deadline=time.monotonic() + 20.0)
        owner.resume()
        assert owner.wait_exit(10.0) == 0


@pytest.fixture(autouse=True)
def _balance_and_headroom(_warm_one_time_setup: None) -> object:
    _assert_headroom()
    gc.collect()
    before = _handle_count()
    yield
    gc.collect()
    assert _handle_count() == before
    assert _fixture_threads() == []


class _Cancel(BaseException):
    pass


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _clock() -> float:
    return time.monotonic()


class _SteppingClock:
    def __init__(self) -> None:
        self.value = time.monotonic()
        self.step = 0.001

    def __call__(self) -> float:
        self.value += self.step
        return self.value


class _FakePdhApi:
    def __init__(self, owner: "_FakeNative") -> None:
        self.owner = owner
        self._current = None
        self._count = 0

    def open_query(self) -> int:
        self.owner.pdh_open += 1
        return 11

    def add_counter(self, query: int, path: str) -> int:
        self.owner.pdh_aded.append(path)
        self._count += 1
        return 20 + self._count

    def close_query(self, query: int) -> None:
        self.owner.pdh_close += 1

    def take_bracket(self) -> None:
        return None

    def _snapshot(self):
        adapters = resources._validate_adapters(self.owner.adapters_reply)
        stamp = 700
        dedicated = {a.pdh_instance: 10_000 + index for index, a in enumerate(adapters)}
        shared = {a.pdh_instance: 2_000 + index for index, a in enumerate(adapters)}
        committed = {a.pdh_instance: 30_000 + index for index, a in enumerate(adapters)}

        def fmt(values):
            return tuple(
                resources._PdhItem(name=name, status=0, value=value)
                for name, value in values.items()
            )

        def raw(values):
            return tuple(
                resources._PdhRawItem(name=name, status=0, timestamp=stamp, value=value)
                for name, value in values.items()
            )

        return resources._PdhSnapshot(
            timestamp=stamp,
            dedicated_formatted=fmt(dedicated),
            shared_formatted=fmt(shared),
            committed_formatted=fmt(committed),
            dedicated_raw=raw(dedicated),
            shared_raw=raw(shared),
            committed_raw=raw(committed),
            bracket=None,
        )

    def collect_time(self, query: int) -> int:
        self.owner.pdh_collect += 1
        if self.owner.host_memory_delay:
            time.sleep(self.owner.host_memory_delay)
        if self.owner.pdh_collect_error is not None:
            raise self.owner.pdh_collect_error
        self._current = self._snapshot()
        return self._current.timestamp

    def formatted(self, handle: int):
        snapshot = self._current
        assert snapshot is not None
        return (
            snapshot.dedicated_formatted,
            snapshot.shared_formatted,
            snapshot.committed_formatted,
        )[handle - 21]

    def raw(self, handle: int):
        snapshot = self._current
        assert snapshot is not None
        return (
            snapshot.dedicated_raw,
            snapshot.shared_raw,
            snapshot.committed_raw,
        )[handle - 21]


class _FakeNvmlApi:
    def __init__(self, owner: "_FakeNative") -> None:
        self.owner = owner

    def init(self) -> None:
        self.owner.nvml_init += 1
        if self.owner.nvml_error is not None:
            raise self.owner.nvml_error

    def shutdown(self) -> None:
        self.owner.nvml_shutdown += 1

    def count(self) -> int:
        self.owner.nvml_count += 1
        return 1

    def handle(self, index: int) -> int:
        return 100 + index

    def pci(self, handle: int):
        return (0, 1, 0, (0x2820 << 16) | 0x10DE, 0x13DA1462)

    def memory(self, handle: int):
        return (
            resources._NVML_MEMORY_V2_VERSION,
            8_000_000_000,
            250_000_000,
            5_000_000_000,
            2_750_000_000,
        )


class _FakeNative:
    """Minimal synthetic 0046 provider native; never touches devices."""

    def __init__(self) -> None:
        self.adapters_reply = (
            resources._AdapterRecord(
                luid_low=0x100,
                luid_high=0,
                vendor_id=0x10DE,
                device_id=0x2820,
                subsystem_id=0x13DA1462,
                revision=0,
                dedicated_video_bytes=8_000_000_000,
                dedicated_system_bytes=0,
                shared_system_bytes=4_000_000_000,
                flags=0,
            ),
        )
        self.host_memory_reply = (
            20_000_000_000,
            34_000_000_000,
            24_000_000_000,
            40_000_000_000,
        )
        self.volume_reply = (150_000_000_000, 2_048_000_000_000, 160_000_000_000)
        self.host_memory_error: BaseException | None = None
        self.volume_error: BaseException | None = None
        self.adapter_error: BaseException | None = None
        self.pdh_collect_error: BaseException | None = None
        self.nvml_error: BaseException | None = None
        self.host_memory_delay = 0.0
        self.host_memory_calls = 0
        self.volume_calls = 0
        self.adapter_calls = 0
        self.pdh_session_calls = 0
        self.pdh_open = 0
        self.pdh_aded: list[str] = []
        self.pdh_collect = 0
        self.pdh_close = 0
        self.nvml_session_calls = 0
        self.nvml_init = 0
        self.nvml_count = 0
        self.nvml_shutdown = 0

    def host_memory(self):
        self.host_memory_calls += 1
        if self.host_memory_delay:
            time.sleep(self.host_memory_delay)
        if self.host_memory_error is not None:
            raise self.host_memory_error
        return self.host_memory_reply

    def volume_space(self):
        self.volume_calls += 1
        if self.volume_error is not None:
            raise self.volume_error
        return self.volume_reply

    def adapters(self):
        self.adapter_calls += 1
        if self.adapter_error is not None:
            raise self.adapter_error
        return self.adapters_reply

    def pdh_session(self):
        self.pdh_session_calls += 1
        return resources._PdhSession(_FakePdhApi(self))

    def nvml_session(self):
        self.nvml_session_calls += 1
        return resources._NvmlSession(_FakeNvmlApi(self))


def _member(
    pid: int = 10,
    *,
    status: str = "ok",
    diagnostic: str | None = None,
    creation: int | None = 100,
    working: int | None = 1000,
    private: int | None = 500,
) -> MemberObservation:
    if status == "ok":
        creation = 100 if creation is None else creation
        working = 1000 if working is None else working
        private = 500 if private is None else private
    else:
        working = None
        private = None
    return MemberObservation(
        pid=pid,
        creation_time=creation,
        working_set_bytes=working,
        private_bytes=private,
        status=status,
        diagnostic=diagnostic,
    )


def _job(members: tuple[MemberObservation, ...] | None = None, **overrides: Any) -> JobSample:
    members = (_member(10),) if members is None else tuple(members)
    disappeared = sum(member.status == "disappeared" for member in members)
    dropped = overrides.pop("dropped", disappeared)
    active = overrides.pop("active", len(members))
    listed = overrides.pop("listed", len(members))
    total = overrides.pop("total", max(active, listed))
    terminated = overrides.pop("terminated", 0)
    if "status" in overrides:
        status = overrides.pop("status")
    else:
        status = "incomplete" if dropped > 0 else "unstable" if active != listed else "ok"
    values = {
        "status": status,
        "dropped_observations": dropped,
        "members": members,
        "active_member_count": active,
        "total_processes": total,
        "terminated_processes": terminated,
        "listed_member_count": listed,
        "peak_job_commit_bytes": overrides.pop("peak", 1234),
        "job_memory_limit_bytes": overrides.pop("limit", 1 << 30),
        "limit_flags": overrides.pop("flags", _FLAGS),
    }
    values.update(overrides)
    return JobSample(**values)


def _host(sequence: int = 1, start: float = 1.0, end: float = 2.0) -> HostObservation:
    adapter = GpuAdapter(
        luid_high=0,
        luid_low=0x100,
        pdh_instance="luid_0x00000000_0x00000100_phys_0",
        vendor_id=0x10DE,
        device_id=0x2820,
        subsystem_id=0x13DA1462,
        revision=0,
        flags=0,
        dedicated_video_bytes=8_000_000_000,
        dedicated_system_bytes=0,
        shared_system_bytes=4_000_000_000,
    )
    return HostObservation(
        sequence=sequence,
        collection_start=start,
        collection_end=end,
        pdh_query_timestamp=700,
        pdh_raw_timestamp=700,
        host_memory=HostMemory(20_000, 34_000, 24_000, 40_000),
        volume=VolumeSpace(150_000, 2_000_000, 160_000),
        wddm=(
            WddmReading(
                adapter=adapter,
                dedicated_usage_bytes=111,
                shared_usage_bytes=222,
                total_committed_bytes=333,
            ),
        ),
        nvidia=(
            NvidiaMemory(
                vendor_id=0x10DE,
                device_id=0x2820,
                subsystem_id=0x13DA1462,
                pci_domain=0,
                pci_bus=1,
                pci_device=2,
                luid_high=0,
                luid_low=0x100,
                total_bytes=1000,
                reserved_bytes=100,
                free_bytes=400,
                used_bytes=500,
            ),
        ),
    )


def _classify(
    host_present: bool,
    invocation: Any,
    invocation_failure: str | None,
    observer_job: Any,
    observer_failure: str | None,
    owner: Any,
    owner_failure: str | None,
) -> str:
    present = int(host_present) + sum(
        item is not None for item in (invocation, observer_job, owner)
    )
    failures = int(not host_present) + sum(
        failure is not None
        for failure in (invocation_failure, observer_failure, owner_failure)
    )
    return "complete" if failures == 0 else "failed" if present == 0 else "partial"


def _request_sample(
    reservation: quota.AttemptReservation,
    sequence: int,
    previous: str | None,
    *,
    reason: str = "periodic",
    request: sample_codec.RequestCorrelation | None = None,
    start: float | None = None,
    end: float | None = None,
    invocation: Any = "default",
    invocation_failure: str | None = None,
    observer_job: Any = "default",
    observer_failure: str | None = None,
    owner: Any = "default",
    owner_failure: str | None = None,
    host_marker: bool = True,
    host: Any = None,
    host_failure: str | None = None,
    kind: str | None = None,
    ordinal: int | None = None,
    manifest: str | None = None,
    slot: str | None = None,
) -> sample_codec.ResourceSample:
    if start is None:
        start = time.monotonic()
    if end is None:
        end = start
    if invocation == "default":
        invocation = _job()
    if observer_job == "default":
        observer_job = _job((_member(20),))
    if owner == "default":
        owner = _member(30)
    if host_marker:
        host = None
        host_failure = "unavailable"
    return sample_codec.ResourceSample(
        kind=reservation.kind if kind is None else kind,
        ordinal=reservation.ordinal if ordinal is None else ordinal,
        manifest_sha256=reservation.manifest_sha256 if manifest is None else manifest,
        slot_sha256=reservation.record_sha256 if slot is None else slot,
        sequence=sequence,
        reason=reason,
        classification=_classify(
            host is not None,
            invocation,
            invocation_failure,
            observer_job,
            observer_failure,
            owner,
            owner_failure,
        ),
        request=request,
        collection_start=start,
        collection_end=end,
        previous_sha256=previous,
        host=host,
        host_failure=host_failure,
        invocation=invocation,
        invocation_failure=invocation_failure,
        observer=observer_job,
        observer_failure=observer_failure,
        owner=owner,
        owner_failure=owner_failure,
    )


def _scope(
    tmp_path: Path,
    label: str,
    *,
    kind: str = "reference",
    positions: int = 1,
    ordinal: int = 0,
) -> tuple[Path, Path, quota.AttemptReservation, quota.AttemptAllowance]:
    slot_dir = tmp_path / f"{label}-slots"
    sample_dir = tmp_path / f"{label}-samples"
    event_dir = tmp_path / f"{label}-events"
    slot_dir.mkdir()
    sample_dir.mkdir()
    event_dir.mkdir()
    allowance = quota.AttemptAllowance(kind, positions)
    for prior in range(ordinal):
        quota.reserve_attempt(
            slot_dir,
            kind=kind,
            ordinal=prior,
            manifest_sha256=_digest(f"{label}:prior:{prior}"),
            expected_inventory_digest=quota.inventory_slots(slot_dir).digest,
            allowance=quota.AttemptAllowance(kind, 0),
        )
    inventory = quota.inventory_slots(slot_dir)
    reservation = quota.reserve_attempt(
        slot_dir,
        kind=kind,
        ordinal=ordinal,
        manifest_sha256=_digest(f"{label}:{kind}:{ordinal}"),
        expected_inventory_digest=inventory.digest,
        allowance=allowance,
    )
    return sample_dir, event_dir, reservation, allowance


def _req(sequence: int, operation: str, payload: bytes, *, deadline: float | None = None):
    if deadline is None:
        deadline = time.monotonic() + 10.0
    return observer_channel.ObserverRequest(
        sequence=sequence, operation=operation, deadline=deadline, payload=payload
    )


class _FakeClient:
    """In-process structural H-client double for deterministic service tests."""

    def __init__(
        self,
        steps: list[Any] | None = None,
        *,
        receive_error: BaseException | None = None,
        reply_error: BaseException | None = None,
        receipt_error: BaseException | None = None,
        receipt_plan: list[Any] | None = None,
    ) -> None:
        self.steps = deque(steps or [])
        self.replies: list[tuple[Any, bytes]] = []
        self.try_receive_calls = 0
        self.reply_calls = 0
        self.poll_receipt_calls = 0
        self.receipt_confirmed = False
        self.finished = False
        self.receive_error = receive_error
        self.reply_error = reply_error
        self.receipt_error = receipt_error
        self.receipt_plan = deque(receipt_plan) if receipt_plan is not None else None
        self._issued = 0
        self.on_reply: Any = None

    def try_receive(self):
        self.try_receive_calls += 1
        if self.receive_error is not None:
            raise self.receive_error
        if not self.steps:
            return None
        step = self.steps.popleft()
        self._issued += 1
        if callable(step):
            request = step(self, self._issued)
        else:
            request = step
        return request

    def reply(self, request, payload: bytes) -> None:
        self.reply_calls += 1
        if self.reply_error is not None:
            raise self.reply_error
        assert type(payload) is bytes and len(payload) <= observer_channel.MAX_PAYLOAD
        self.replies.append((request, payload))
        if request.operation == "close":
            self.finished = True
        if self.on_reply is not None:
            self.on_reply(self, request, payload)

    def poll_receipt(self):
        self.poll_receipt_calls += 1
        if self.receipt_error is not None:
            raise self.receipt_error
        if not self.finished:
            raise OSError("observer channel not finished")
        if self.receipt_plan is None:
            self.receipt_confirmed = True
            return True
        value = self.receipt_plan.popleft() if self.receipt_plan else None
        if value is True:
            self.receipt_confirmed = True
        return value


def _synth_probe(native: _FakeNative) -> HostProbe:
    return HostProbe(_native=native)


def _event_step(steps: list[Any], clock: _SteppingClock, record_type: str, **kwargs: Any) -> None:
    payload = observer.encode_event_request(record_type, time=clock(), **kwargs)
    steps.append(lambda _client, sequence, payload=payload: _req(sequence, "event", payload))


def _sample_steps(scope_info, steps, *, reason="periodic", request=None, invocation="default", start=None, previous=None, sequence=1, deadline=None):
    sample_dir, event_dir, reservation, allowance = scope_info
    if start is None:
        start = time.monotonic()
    sample = _request_sample(
        reservation,
        sequence,
        previous,
        reason=reason,
        request=request,
        start=start,
        end=start,
        invocation=invocation,
    )
    payload = observer.encode_sample_request(sample)
    steps.append(lambda _client, seq, payload=payload: _req(seq, "sample", payload, deadline=deadline))
    return sample


def _close_step(steps: list[Any], deadline: float | None = None) -> None:
    payload = observer.encode_close_request()
    steps.append(lambda _client, sequence, payload=payload: _req(sequence, "close", payload, deadline=deadline))


def _assert_quota(call: Any, classification: str | None = None) -> quota.QuotaError:
    with pytest.raises(quota.QuotaError) as caught:
        call()
    if classification is not None:
        assert caught.value.classification == classification
    return caught.value


# --------------------------------------------------------------------------- #
# Source contract and payload arithmetic
# --------------------------------------------------------------------------- #


def test_source_contract_and_payload_helpers(tmp_path: Path) -> None:
    assert observer.__all__ == (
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
    assert observer._SAMPLE_REQUEST_HEADER.size == 10
    assert observer._EVENT_REQUEST.size == 42
    assert observer._EVENT_ACK.size == 141
    assert observer._CLOSE_REQUEST.size == 9
    assert observer._CLOSE_REPLY.size == 222
    assert observer._MAX_PAYLOAD == 4096
    assert observer._SAMPLE_REQUEST_MAGIC == _SAMPLE_HEADER_MAGIC
    assert observer._EVENT_REQUEST_MAGIC == _EVENT_MAGIC
    assert observer._RECORD_TYPES == events.ATTEMPT_MARKERS + ("gate_request", "gate_disposition")
    assert observer._EVENT_NAMES == events.GATE_EVENTS + ("finish",)
    assert observer.encode_close_request() == b"PRISMOS3" + b"\x01"
    assert len(observer.encode_close_request()) == 9

    source = (SRC_ROOT / "prism" / "attribution_observer.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 1:
                if node.module is None:
                    for alias in node.names:
                        imported.add(alias.name)
                else:
                    imported.add(node.module.split(".")[0])
                continue
            assert node.module is not None
            imported.add(node.module.split(".")[0])
    assert imported <= set(sys.stdlib_module_names) | {
        "attribution_events",
        "attribution_quota",
        "attribution_sample",
        "attribution_sample_stream",
        "attribution_resources",
    }
    for forbidden in ("pickle", "json", "subprocess", "socket", "numpy", "attribution_transport"):
        assert forbidden not in imported

    # Event request round-trip and malformed variants.
    payload = observer.encode_event_request(
        "gate_request",
        time=1.0,
        event="position",
        channel_sequence=1,
        position=1,
        sample_sequence=2,
        deadline=10.0,
    )
    decoded = observer.decode_event_request(payload)
    assert decoded == observer.EventRequest(
        record_type="gate_request",
        time=1.0,
        event="position",
        channel_sequence=1,
        position=1,
        sample_sequence=2,
        deadline=10.0,
    )
    assert len(payload) == 42
    disposition = observer.encode_event_request(
        "gate_disposition",
        time=2.0,
        event="position",
        channel_sequence=1,
        position=1,
        sample_sequence=2,
        deadline=10.0,
        disposition="approved",
    )
    assert observer.decode_event_request(disposition).disposition == "approved"
    fault = observer.encode_event_request("fault", time=3.0, fault="worker_timeout")
    assert observer.decode_event_request(fault).fault == "worker_timeout"
    with pytest.raises(OSError):
        observer.decode_event_request(payload[:-1])
    with pytest.raises(OSError):
        observer.decode_event_request(payload + b"\x00")
    with pytest.raises(OSError):
        observer.decode_event_request(b"X" * 42)
    bad_version = bytearray(payload)
    bad_version[8] = 2
    with pytest.raises(OSError):
        observer.decode_event_request(bytes(bad_version))
    bad_type = bytearray(payload)
    bad_type[9] = 99
    with pytest.raises(OSError):
        observer.decode_event_request(bytes(bad_type))
    bad_event = bytearray(payload)
    bad_event[10] = 99
    with pytest.raises(OSError):
        observer.decode_event_request(bytes(bad_event))
    bad_deadline = bytearray(payload)
    bad_deadline[34:42] = b"\xff\xff\xff\xff\xff\xff\xff\xff"
    with pytest.raises(OSError):
        observer.decode_event_request(bytes(bad_deadline))
    for bad_kwargs in (
        {"record_type": "unknown", "time": 1.0},
        {"record_type": "start", "time": -1.0},
        {"record_type": "start", "time": 1.0, "position": 0},
        {"record_type": "start", "time": True},
        {"record_type": "gate_disposition", "time": 1.0, "disposition": "bogus"},
        {"record_type": "gate_disposition", "time": 1.0},
        {"record_type": "fault", "time": 1.0, "fault": "bogus"},
        {"record_type": "start", "time": 1.0, "disposition": "approved"},
        {"record_type": "start", "time": 1.0, "deadline": -1.0},
        {"record_type": "start", "time": float("nan")},
        {"record_type": "start", "time": 1.0, "channel_sequence": True},
        {"record_type": "start", "time": 1.0, "sample_sequence": 49153},
        {"record_type": "start", "time": 1.0, "position": 40},
    ):
        with pytest.raises((TypeError, ValueError)):
            observer.encode_event_request(**bad_kwargs)

    # Sample request round-trip, placeholder and scope checks.
    sample_dir, event_dir, reservation, allowance = _scope(
        tmp_path, "contract", kind="reference", positions=1
    )
    try:
        sample = _request_sample(reservation, 1, None, reason="prelaunch", invocation=None)
        encoded = observer.encode_sample_request(sample)
        assert encoded[:10] == _SAMPLE_HEADER_MAGIC + b"\x01\xa5"
        assert len(encoded) <= 4096
        decoded_sample = observer.decode_sample_request(
            encoded, reservation=reservation, sequence=1, previous_sha256=None
        )
        assert decoded_sample == sample
        assert decoded_sample.host is None and decoded_sample.host_failure == "unavailable"
        assert decoded_sample.collection_start == decoded_sample.collection_end
        with pytest.raises(ValueError):
            observer.encode_sample_request(
                _request_sample(reservation, 1, None, host=_host(1, 1.0, 2.0), host_marker=False, end=2.0)
            )
        with pytest.raises(ValueError):
            observer.encode_sample_request(
                _request_sample(reservation, 1, None, reason="gate", request=None, invocation=None)
            )
        with pytest.raises(ValueError):
            observer.encode_sample_request(
                _request_sample(
                    reservation,
                    1,
                    None,
                    reason="finish",
                    request=sample_codec.RequestCorrelation(1, "position"),
                    invocation=None,
                )
            )
        with pytest.raises(ValueError):
            observer.encode_sample_request(
                _request_sample(
                    reservation,
                    1,
                    None,
                    reason="periodic",
                    request=sample_codec.RequestCorrelation(1, "position"),
                )
            )
        with pytest.raises(ValueError):
            observer.encode_sample_request(
                _request_sample(reservation, 1, None, end=time.monotonic() + 1.0)
            )
        with pytest.raises(OSError):
            observer.decode_sample_request(
                encoded + b"x", reservation=reservation, sequence=1, previous_sha256=None
            )
        with pytest.raises(OSError):
            observer.decode_sample_request(
                encoded, reservation=reservation, sequence=2, previous_sha256="a" * 64
            )
        bad_header = bytearray(encoded)
        bad_header[8] = 2
        with pytest.raises(OSError):
            observer.decode_sample_request(
                bytes(bad_header), reservation=reservation, sequence=1, previous_sha256=None
            )
        with pytest.raises(TypeError):
            observer.decode_sample_request(encoded, reservation="bad", sequence=1, previous_sha256=None)
        with pytest.raises(ValueError):
            observer.decode_sample_request(encoded, reservation=reservation, sequence=1, previous_sha256="a" * 64)
    finally:
        pass

    # Event acknowledgement exact schema, round-trip and closed-shape corruption checks.
    valid_record = events.EventRecord(
        ordinal=0,
        binding="d" * 64,
        time=1.0,
        record_type="start",
        event=None,
        channel_sequence=None,
        position=None,
        sample_sequence=None,
        deadline=None,
        code=None,
        previous_hash="0" * 64,
        current_hash="1" * 64,
    )
    ack = observer._encode_event_ack(valid_record)
    assert len(ack) == 141
    assert observer.decode_event_ack(ack) == valid_record
    bad_ack_event = bytearray(ack)
    bad_ack_event[54] = 1
    with pytest.raises(OSError):
        observer.decode_event_ack(bytes(bad_ack_event))
    with pytest.raises(OSError):
        observer.decode_event_ack(ack[:-1])
    with pytest.raises(OSError):
        observer.decode_event_ack(ack + b"x")

    # Close summary exact schema/reply round-trip and corruption checks.
    summary = observer.CloseSummary(
        kind="reference",
        ordinal=0,
        manifest_sha256="a" * 64,
        slot_sha256="b" * 64,
        event_binding="c" * 64,
        sample_count=0,
        sample_bytes=0,
        sample_head=None,
        sample_charged_slots=0,
        sample_charged_bytes=0,
        event_count=0,
        event_bytes=0,
        event_head=None,
        event_charged_slots=0,
        event_charged_bytes=0,
    )
    reply = observer._encode_close_reply(summary)
    assert len(reply) == 222
    assert observer.decode_close_reply(reply) == summary
    for mutated in (
        b"",
        reply + b"x",
        b"X" + reply[1:],
        reply[:9] + b"\x03" + reply[10:],
        bytes(reply[:8]) + b"\x02" + reply[9:],
    ):
        with pytest.raises(OSError):
            observer.decode_close_reply(mutated)
    with pytest.raises((TypeError, ValueError)):
        observer.CloseSummary(
            kind="reference",
            ordinal=0,
            manifest_sha256="a" * 64,
            slot_sha256="b" * 64,
            event_binding="c" * 64,
            sample_count=1,
            sample_bytes=100,
            sample_head=None,
            sample_charged_slots=1,
            sample_charged_bytes=100,
            event_count=0,
            event_bytes=0,
            event_head=None,
            event_charged_slots=0,
            event_charged_bytes=0,
        )


# --------------------------------------------------------------------------- #
# Synthetic provider + actual writers success paths
# --------------------------------------------------------------------------- #


def test_synthetic_provider_clean_reference_sequence_and_cold_readback(tmp_path: Path) -> None:
    sample_dir, event_dir, reservation, allowance = _scope(
        tmp_path, "clean", kind="reference", positions=1
    )
    native = _FakeNative()
    clock = _SteppingClock()
    steps: list[Any] = []

    _event_step(steps, clock, "start")
    _event_step(steps, clock, "release")
    first_start = time.monotonic()
    _sample_steps(
        (sample_dir, event_dir, reservation, allowance),
        steps,
        reason="prelaunch",
        invocation=None,
        start=first_start,
        sequence=1,
    )

    def second_sample(client: _FakeClient, sequence: int):
        first_payload = client.replies[-1][1]
        previous = first_payload[-32:].hex()
        request = _request_sample(
            reservation,
            2,
            previous,
            reason="periodic",
            start=time.monotonic(),
            invocation=_job((_member(11),)),
        )
        return _req(sequence, "sample", observer.encode_sample_request(request))

    steps.append(second_sample)
    _event_step(
        steps, clock, "gate_request", event="position", channel_sequence=1,
        position=1, sample_sequence=1, deadline=100.5,
    )
    _event_step(
        steps, clock, "gate_disposition", event="position", channel_sequence=1,
        position=1, sample_sequence=2, deadline=100.5, disposition="approved",
    )
    _event_step(
        steps, clock, "finish_request", event="finish", channel_sequence=2,
        deadline=110.5,
    )
    _event_step(
        steps, clock, "finish_response", event="finish", channel_sequence=2,
        deadline=110.5,
    )
    _event_step(steps, clock, "exit")
    _event_step(steps, clock, "drain")
    _event_step(steps, clock, "closure")
    _close_step(steps)

    client = _FakeClient(steps)
    with observer.ObserverService(
        client,
        reservation,
        allowance,
        sample_dir,
        event_dir,
        time.monotonic() + 10.0,
        probe=_synth_probe(native),
    ) as service:
        summary = service.serve()
        with pytest.raises(OSError):
            service.serve()

    assert client.finished is True and client.receipt_confirmed is True
    assert len(client.replies) == len(steps)
    sample_replies = [payload for req, payload in client.replies if req.operation == "sample"]
    event_acks = [
        observer.decode_event_ack(payload)
        for req, payload in client.replies
        if req.operation == "event"
    ]
    close_replies = [payload for req, payload in client.replies if req.operation == "close"]
    assert len(sample_replies) == 2 and len(event_acks) == 9 and len(close_replies) == 1
    assert all(len(payload) == 141 for req, payload in client.replies if req.operation == "event")

    decoded_samples = []
    previous = None
    for index, raw in enumerate(sample_replies, start=1):
        decoded = sample_codec.decode_sample(
            raw,
            expected_kind=reservation.kind,
            expected_ordinal=reservation.ordinal,
            expected_manifest_sha256=reservation.manifest_sha256,
            expected_slot_sha256=reservation.record_sha256,
            expected_sequence=index,
            expected_previous_sha256=previous,
        )
        decoded_samples.append(decoded)
        previous = raw[-32:].hex()
    assert decoded_samples[0].reason == "prelaunch"
    assert decoded_samples[0].invocation is None and decoded_samples[0].invocation_failure is None
    assert decoded_samples[0].host is not None and decoded_samples[0].host.sequence == 1
    assert decoded_samples[0].observer == _job((_member(20),))
    assert decoded_samples[0].owner == _member(30)
    assert decoded_samples[0].classification == "complete"
    assert decoded_samples[1].previous_sha256 == sample_replies[0][-32:].hex()
    assert decoded_samples[1].invocation == _job((_member(11),))
    assert decoded_samples[1].host is not None and decoded_samples[1].host.sequence == 2

    expected_binding = hashlib.sha256(
        _BINDING_DOMAIN
        + f"{reservation.kind}|{reservation.ordinal:03d}|{reservation.manifest_sha256}|{reservation.record_sha256}".encode(
            "ascii"
        )
    ).hexdigest()
    assert [ack.record_type for ack in event_acks] == [
        "start",
        "release",
        "gate_request",
        "gate_disposition",
        "finish_request",
        "finish_response",
        "exit",
        "drain",
        "closure",
    ]
    assert all(ack.binding == expected_binding for ack in event_acks)
    assert [ack.ordinal for ack in event_acks] == list(range(9))
    for index, ack in enumerate(event_acks):
        if index:
            assert ack.previous_hash == event_acks[index - 1].current_hash
    usage = allowance.usage()
    assert summary.kind == "reference" and summary.ordinal == 0
    assert summary.manifest_sha256 == reservation.manifest_sha256
    assert summary.slot_sha256 == reservation.record_sha256
    assert summary.event_binding == expected_binding
    assert summary.sample_count == 2
    assert summary.sample_bytes == sum(len(raw) for raw in sample_replies)
    assert summary.sample_head == sample_replies[-1][-32:].hex()
    assert summary.sample_charged_slots == usage.samples_used == 2
    assert summary.sample_charged_bytes == usage.sample_bytes_used
    assert summary.event_count == 9
    assert summary.event_bytes == 9 * events.EVENT_RECORD_BYTES == usage.event_bytes_used
    assert summary.event_head == event_acks[-1].current_hash
    assert summary.event_charged_slots == usage.events_used == 9
    assert summary.event_charged_bytes == usage.event_bytes_used
    assert observer.decode_close_reply(close_replies[0]) == summary

    # Cold independent read back of persisted streams.
    persisted = (sample_dir / stream.sample_stream_name(reservation.kind, reservation.ordinal)).read_bytes()
    assert persisted == b"".join(sample_replies)
    inventory = stream.inspect_sample_stream(
        sample_dir,
        reservation,
        positions=1,
        expected_count=2,
        expected_final_sha256=summary.sample_head,
    )
    assert inventory.state == "intact"
    assert inventory.complete_count == 2
    assert inventory.size == summary.sample_bytes
    assert inventory.last_verified_sha256 == summary.sample_head
    with pytest.raises(OSError):
        service.serve()

    journal = events.inspect_event_journal(event_dir, reservation, allowance)
    assert journal.structurally_complete is True and journal.closed is True
    assert journal.complete_records == 9 and journal.chain_head == summary.event_head
    assert journal.binding == expected_binding
    assert journal.size == summary.event_bytes
    assert journal.markers == (
        "start", "release", "finish_request", "finish_response",
        "exit", "drain", "closure",
    )
    assert journal.pending_gate is None and journal.pending_finish is None


def test_synthetic_action_zero_work_and_incomplete_job_preservation(tmp_path: Path) -> None:
    # Zero-work action closure: no position, no sample, explicit closure.
    sample_dir, event_dir, reservation, allowance = _scope(
        tmp_path, "zero", kind="action", positions=0
    )
    native = _FakeNative()
    clock = _SteppingClock()
    steps: list[Any] = []
    _event_step(steps, clock, "start")
    _event_step(steps, clock, "closure")
    _close_step(steps)
    client = _FakeClient(steps)
    with observer.ObserverService(
        client, reservation, allowance, sample_dir, event_dir,
        time.monotonic() + 5.0, probe=_synth_probe(native),
    ) as service:
        summary = service.serve()
    assert native.host_memory_calls == 0
    assert summary.sample_count == 0 and summary.sample_bytes == 0
    assert summary.sample_head is None and summary.sample_charged_slots == 0
    assert summary.event_count == 2 and summary.event_bytes == 2 * events.EVENT_RECORD_BYTES
    inventory = stream.inspect_sample_stream(
        sample_dir,
        reservation,
        positions=0,
        expected_count=0,
        expected_final_sha256=None,
    )
    assert inventory.state == "empty" and inventory.complete_count == 0
    journal = events.inspect_event_journal(event_dir, reservation, allowance)
    assert journal.structurally_complete is True
    assert journal.markers == ("start", "closure")

    # Incomplete observer job diagnostics preserved through the wire and persistence.
    sample_dir2, event_dir2, reservation2, allowance2 = _scope(
        tmp_path, "incomplete", kind="action", positions=1
    )
    incomplete_observer = _job(
        (
            _member(10),
            _member(11, status="disappeared", diagnostic="process exited during resource query", creation=101),
        ),
        dropped=1,
        active=1,
        listed=2,
        total=2,
        terminated=0,
        status="incomplete",
    )
    clock2 = _SteppingClock()
    steps2: list[Any] = []
    _event_step(steps2, clock2, "start")
    sample2 = _request_sample(
        reservation2,
        1,
        None,
        reason="periodic",
        observer_job=incomplete_observer,
        start=time.monotonic(),
    )
    payload2 = observer.encode_sample_request(sample2)
    steps2.append(lambda _client, sequence: _req(sequence, "sample", payload2))
    _event_step(steps2, clock2, "closure")
    _close_step(steps2)
    client2 = _FakeClient(steps2)
    with observer.ObserverService(
        client2, reservation2, allowance2, sample_dir2, event_dir2,
        time.monotonic() + 5.0, probe=_synth_probe(_FakeNative()),
    ) as service2:
        summary2 = service2.serve()
    raw2 = [payload for req, payload in client2.replies if req.operation == "sample"][0]
    decoded2 = sample_codec.decode_sample(
        raw2,
        expected_kind=reservation2.kind,
        expected_ordinal=reservation2.ordinal,
        expected_manifest_sha256=reservation2.manifest_sha256,
        expected_slot_sha256=reservation2.record_sha256,
        expected_sequence=1,
        expected_previous_sha256=None,
    )
    assert decoded2.observer == incomplete_observer
    assert decoded2.observer is not None
    assert decoded2.observer.status == "incomplete"
    assert decoded2.observer.dropped_observations == 1
    assert decoded2.observer.members[1].diagnostic == "process exited during resource query"
    assert summary2.sample_count == 1
    inventory2 = stream.inspect_sample_stream(
        sample_dir2, reservation2, positions=1,
        expected_count=1, expected_final_sha256=summary2.sample_head,
    )
    assert inventory2.complete_count == 1 and inventory2.state == "intact"


def test_service_requires_sample_within_open_journal_interval(tmp_path: Path) -> None:
    # Sample before any successful start is rejected before probe, append or charge
    # and the failure is latched with no later request consumed.
    info_before = _scope(tmp_path, "before", kind="reference", positions=1)
    sample_dir, event_dir, reservation, allowance = info_before
    steps: list[Any] = []
    _sample_steps(
        info_before, steps, reason="prelaunch", invocation=None,
        start=time.monotonic(), sequence=1,
    )
    _event_step(steps, _SteppingClock(), "start")
    _event_step(steps, _SteppingClock(), "closure")
    _close_step(steps)
    native = _FakeNative()
    client = _FakeClient(steps)
    with observer.ObserverService(
        client, reservation, allowance, sample_dir, event_dir,
        time.monotonic() + 5.0, probe=_synth_probe(native),
    ) as service:
        with pytest.raises(OSError) as caught:
            service.serve()
        assert str(caught.value) == "observer sample requires open journal interval"
        with pytest.raises(OSError):
            service.serve()
    assert native.host_memory_calls == 0
    assert client.replies == []
    assert client.try_receive_calls == 1
    usage = allowance.usage()
    assert usage.samples_used == 0 and usage.events_used == 0
    assert (sample_dir / stream.sample_stream_name(reservation.kind, reservation.ordinal)).stat().st_size == 0
    assert (event_dir / events.journal_name(reservation.kind, reservation.ordinal)).stat().st_size == 0

    # Sample after closure is rejected before probe or append while prior journal
    # evidence remains intact and no close reply is produced.
    info_after = _scope(tmp_path, "after", kind="reference", positions=1)
    sample_dir, event_dir, reservation, allowance = info_after
    clock = _SteppingClock()
    steps = []
    _event_step(steps, clock, "start")
    _event_step(steps, clock, "closure")
    _sample_steps(
        info_after, steps, reason="prelaunch", invocation=None,
        start=time.monotonic(), sequence=1,
    )
    _close_step(steps)
    native = _FakeNative()
    client = _FakeClient(steps)
    with observer.ObserverService(
        client, reservation, allowance, sample_dir, event_dir,
        time.monotonic() + 5.0, probe=_synth_probe(native),
    ) as service:
        with pytest.raises(OSError) as caught:
            service.serve()
        assert str(caught.value) == "observer sample requires open journal interval"
        with pytest.raises(OSError):
            service.serve()
    assert native.host_memory_calls == 0
    assert [req.operation for req, _ in client.replies] == ["event", "event"]
    acks = [observer.decode_event_ack(payload) for _, payload in client.replies]
    assert [ack.record_type for ack in acks] == ["start", "closure"]
    assert client.try_receive_calls == 3
    usage = allowance.usage()
    assert usage.samples_used == 0
    assert usage.events_used == 2 and usage.event_bytes_used == 2 * events.EVENT_RECORD_BYTES
    assert (sample_dir / stream.sample_stream_name(reservation.kind, reservation.ordinal)).stat().st_size == 0
    inventory = stream.inspect_sample_stream(
        sample_dir, reservation, positions=1, expected_count=0,
        expected_final_sha256=None,
    )
    assert inventory.state == "empty" and inventory.complete_count == 0
    journal = events.inspect_event_journal(event_dir, reservation, allowance)
    assert journal.structurally_complete is True and journal.closed is True
    assert journal.complete_records == 2 and journal.chain_head == acks[-1].current_hash
    assert journal.markers == ("start", "closure")

    # Close while the journal is open (started, not yet closed) is rejected and
    # preserves the start evidence without a close reply.
    info_close = _scope(tmp_path, "close-open", kind="reference", positions=1)
    sample_dir, event_dir, reservation, allowance = info_close
    clock = _SteppingClock()
    steps = []
    _event_step(steps, clock, "start")
    _close_step(steps)
    native = _FakeNative()
    client = _FakeClient(steps)
    with observer.ObserverService(
        client, reservation, allowance, sample_dir, event_dir,
        time.monotonic() + 5.0, probe=_synth_probe(native),
    ) as service:
        with pytest.raises(OSError) as caught:
            service.serve()
        assert str(caught.value) == "observer close requires closure"
        with pytest.raises(OSError):
            service.serve()
    assert native.host_memory_calls == 0
    assert [req.operation for req, _ in client.replies] == ["event"]
    assert allowance.usage().events_used == 1
    journal = events.inspect_event_journal(event_dir, reservation, allowance)
    assert journal.complete_records == 1 and journal.markers == ("start",)
    assert journal.closed is False and journal.structurally_complete is False

    # Valid boundaries: sample directly inside the open start..closure interval.
    info_valid = _scope(tmp_path, "valid", kind="reference", positions=1)
    sample_dir, event_dir, reservation, allowance = info_valid
    clock = _SteppingClock()
    steps = []
    _event_step(steps, clock, "start")
    _sample_steps(
        info_valid, steps, reason="prelaunch", invocation=None,
        start=time.monotonic(), sequence=1,
    )
    _event_step(steps, clock, "closure")
    _close_step(steps)
    native = _FakeNative()
    client = _FakeClient(steps)
    with observer.ObserverService(
        client, reservation, allowance, sample_dir, event_dir,
        time.monotonic() + 5.0, probe=_synth_probe(native),
    ) as service:
        summary = service.serve()
    assert native.host_memory_calls == 1
    assert [req.operation for req, _ in client.replies] == [
        "event", "sample", "event", "close"
    ]
    assert summary.sample_count == 1 and summary.event_count == 2
    sample_raw = client.replies[1][1]
    decoded = sample_codec.decode_sample(
        sample_raw,
        expected_kind=reservation.kind,
        expected_ordinal=reservation.ordinal,
        expected_manifest_sha256=reservation.manifest_sha256,
        expected_slot_sha256=reservation.record_sha256,
        expected_sequence=1,
        expected_previous_sha256=None,
    )
    assert decoded.host is not None and decoded.host.sequence == 1
    inventory = stream.inspect_sample_stream(
        sample_dir, reservation, positions=1, expected_count=1,
        expected_final_sha256=summary.sample_head,
    )
    assert inventory.state == "intact" and inventory.complete_count == 1
    journal = events.inspect_event_journal(event_dir, reservation, allowance)
    assert journal.structurally_complete is True and journal.closed is True
    assert journal.markers == ("start", "closure")


# --------------------------------------------------------------------------- #
# Host failure, fatal/cancellation and partial writes
# --------------------------------------------------------------------------- #


def test_synthetic_provider_host_failure_records_partial_sample_and_stops(tmp_path: Path) -> None:
    sample_dir, event_dir, reservation, allowance = _scope(
        tmp_path, "hostfail", kind="reference", positions=1
    )
    native = _FakeNative()
    native.host_memory_error = OSError("injected real provider failure")
    steps: list[Any] = []
    _event_step(steps, _SteppingClock(), "start")
    _sample_steps(
        (sample_dir, event_dir, reservation, allowance),
        steps,
        reason="prelaunch",
        invocation=None,
        start=time.monotonic(),
        sequence=1,
    )
    client = _FakeClient(steps)
    with observer.ObserverService(
        client, reservation, allowance, sample_dir, event_dir,
        time.monotonic() + 5.0, probe=_synth_probe(native),
    ) as service:
        with pytest.raises(OSError) as caught:
            service.serve()
        assert isinstance(caught.value.__cause__, OSError)
        with pytest.raises(OSError):
            service.serve()
    assert native.host_memory_calls == 1
    assert len(client.replies) == 2
    assert client.replies[0][0].operation == "event"
    assert observer.decode_event_ack(client.replies[0][1]).record_type == "start"
    assert client.replies[1][0].operation == "sample"
    raw = client.replies[1][1]
    decoded = sample_codec.decode_sample(
        raw,
        expected_kind=reservation.kind,
        expected_ordinal=reservation.ordinal,
        expected_manifest_sha256=reservation.manifest_sha256,
        expected_slot_sha256=reservation.record_sha256,
        expected_sequence=1,
        expected_previous_sha256=None,
    )
    assert decoded.host is None and decoded.host_failure == "unavailable"
    assert decoded.classification == "partial"
    assert decoded.collection_end >= decoded.collection_start
    assert decoded.invocation is None and decoded.invocation_failure is None
    assert decoded.observer == _job((_member(20),)) and decoded.owner == _member(30)
    usage = allowance.usage()
    assert usage.samples_used == 1 and usage.sample_bytes_used == len(raw)
    assert usage.events_used == 1 and usage.event_bytes_used == events.EVENT_RECORD_BYTES
    inventory = stream.inspect_sample_stream(
        sample_dir, reservation, positions=1,
        expected_count=1, expected_final_sha256=raw[-32:].hex(),
    )
    assert inventory.complete_count == 1 and inventory.state == "intact"


@pytest.mark.parametrize("fatal_factory", [lambda: MemoryError("fatal"), lambda: _Cancel()])
def test_synthetic_provider_fatal_and_cancellation_preserve_identity(
    tmp_path: Path, fatal_factory: Any
) -> None:
    sample_dir, event_dir, reservation, allowance = _scope(
        tmp_path, "fatal", kind="reference", positions=1
    )
    native = _FakeNative()
    fatal = fatal_factory()
    native.host_memory_error = fatal
    steps: list[Any] = []
    _event_step(steps, _SteppingClock(), "start")
    _sample_steps(
        (sample_dir, event_dir, reservation, allowance),
        steps,
        reason="periodic",
        start=time.monotonic(),
        sequence=1,
    )
    client = _FakeClient(steps)
    with observer.ObserverService(
        client, reservation, allowance, sample_dir, event_dir,
        time.monotonic() + 5.0, probe=_synth_probe(native),
    ) as service:
        with pytest.raises(BaseException) as caught:
            service.serve()
        assert caught.value is fatal
        assert len(client.replies) == 1
        assert client.replies[0][0].operation == "event"
        assert observer.decode_event_ack(client.replies[0][1]).record_type == "start"
    assert allowance.usage().samples_used == 0
    assert allowance.usage().events_used == 1
    # Writers and probe were closed on exit: start evidence retained, sample empty.
    sample_path = sample_dir / stream.sample_stream_name(reservation.kind, reservation.ordinal)
    event_path = event_dir / events.journal_name(reservation.kind, reservation.ordinal)
    assert sample_path.exists() and sample_path.stat().st_size == 0
    assert event_path.stat().st_size == events.EVENT_RECORD_BYTES
    os.unlink(sample_path)
    os.unlink(event_path)

    # Cancellation raised by the writer append path preserves identity too.
    sample_dir2, event_dir2, reservation2, allowance2 = _scope(
        tmp_path, "cancel", kind="reference", positions=1
    )
    cancel = _Cancel()
    original_append = stream.SampleStreamWriter.append

    def cancelling_append(self, sample):
        raise cancel

    stream.SampleStreamWriter.append = cancelling_append
    try:
        steps2: list[Any] = []
        _event_step(steps2, _SteppingClock(), "start")
        _sample_steps(
            (sample_dir2, event_dir2, reservation2, allowance2),
            steps2,
            reason="periodic",
            start=time.monotonic(),
            sequence=1,
        )
        client2 = _FakeClient(steps2)
        with observer.ObserverService(
            client2, reservation2, allowance2, sample_dir2, event_dir2,
            time.monotonic() + 5.0, probe=_synth_probe(_FakeNative()),
        ) as service2:
            with pytest.raises(BaseException) as caught2:
                service2.serve()
            assert caught2.value is cancel
            assert len(client2.replies) == 1
            assert client2.replies[0][0].operation == "event"
            assert observer.decode_event_ack(client2.replies[0][1]).record_type == "start"
    finally:
        stream.SampleStreamWriter.append = original_append
    assert allowance2.usage().samples_used == 0
    assert allowance2.usage().events_used == 1


def test_service_partial_sample_write_and_event_write_preserve_evidence(tmp_path: Path) -> None:
    sample_dir, event_dir, reservation, allowance = _scope(
        tmp_path, "partial", kind="reference", positions=1
    )
    steps: list[Any] = []
    _event_step(steps, _SteppingClock(), "start")
    _sample_steps(
        (sample_dir, event_dir, reservation, allowance),
        steps,
        reason="periodic",
        start=time.monotonic(),
        sequence=1,
    )
    client = _FakeClient(steps)
    original_write_all = stream.SampleStreamWriter._write_all

    def partial_write(self, raw, *, expected_total):
        os.write(self._fd, raw[:5])
        raise OSError("injected partial sample write")

    stream.SampleStreamWriter._write_all = partial_write
    try:
        with observer.ObserverService(
            client, reservation, allowance, sample_dir, event_dir,
            time.monotonic() + 5.0, probe=_synth_probe(_FakeNative()),
        ) as service:
            with pytest.raises(OSError) as caught:
                service.serve()
            assert "injected partial sample write" in str(caught.value)
            assert len(client.replies) == 1
            assert client.replies[0][0].operation == "event"
            assert observer.decode_event_ack(client.replies[0][1]).record_type == "start"
    finally:
        stream.SampleStreamWriter._write_all = original_write_all
    usage = allowance.usage()
    assert usage.samples_used == 1 and usage.sample_bytes_used > 0
    assert usage.events_used == 1 and usage.event_bytes_used == events.EVENT_RECORD_BYTES
    inventory = stream.inspect_sample_stream(sample_dir, reservation, positions=1)
    assert inventory.state == "torn" and inventory.partial_bytes == 5
    assert inventory.charged_slots == 1 and inventory.charged_bytes == 4096

    # Partial event write: charge retained, torn record reported, no acknowledgement.
    sample_dir2, event_dir2, reservation2, allowance2 = _scope(
        tmp_path, "partial-event", kind="reference", positions=1
    )
    clock2 = _SteppingClock()
    steps2: list[Any] = []
    _event_step(steps2, clock2, "start")
    client2 = _FakeClient(steps2)
    original_event_write_all = events.EventJournalWriter._write_all

    def partial_event_write(self, raw, *, expected_total):
        os.write(self._fd, raw[:10])
        raise OSError("injected partial event write")

    events.EventJournalWriter._write_all = partial_event_write
    try:
        with observer.ObserverService(
            client2, reservation2, allowance2, sample_dir2, event_dir2,
            time.monotonic() + 5.0, probe=_synth_probe(_FakeNative()),
        ) as service2:
            with pytest.raises(OSError) as caught2:
                service2.serve()
            assert "injected partial event write" in str(caught2.value)
            assert client2.replies == []
    finally:
        events.EventJournalWriter._write_all = original_event_write_all
    usage2 = allowance2.usage()
    assert usage2.events_used == 1 and usage2.event_bytes_used == events.EVENT_RECORD_BYTES
    journal = events.inspect_event_journal(event_dir2, reservation2, allowance2)
    assert journal.state == "torn" and journal.partial_bytes == 10
    assert journal.charged_event_slots == 1 and journal.charged_event_bytes == events.EVENT_RECORD_BYTES


# --------------------------------------------------------------------------- #
# Malformed, mismatched, stale, deadline and receipt controls
# --------------------------------------------------------------------------- #


def _base_valid_sample(reservation, **kwargs):
    return _request_sample(
        reservation, 1, None, reason="periodic", start=time.monotonic(), **kwargs
    )


def _malformed_sample_payload(reservation, mode: str) -> bytes:
    sample = _base_valid_sample(reservation)
    payload = observer.encode_sample_request(sample)
    header = payload[:10]
    if mode == "short":
        return header + b"short"
    if mode == "trailing":
        return payload + b"x"
    if mode == "wrong_magic":
        bad = bytearray(payload)
        bad[0] = ord("X")
        return bytes(bad)
    if mode == "wrong_version":
        bad = bytearray(payload)
        bad[8] = 2
        return bytes(bad)
    if mode == "wrong_marker":
        bad = bytearray(payload)
        bad[9] = 0
        return bytes(bad)
    if mode == "wrong_kind":
        sample = _request_sample(reservation, 1, None, kind="action", start=time.monotonic())
        return observer._SAMPLE_REQUEST_HEADER.pack(_SAMPLE_HEADER_MAGIC, 1, 0xA5) + sample_codec.encode_sample(sample)
    if mode == "wrong_manifest":
        sample = _request_sample(reservation, 1, None, manifest="f" * 64, start=time.monotonic())
        return header + sample_codec.encode_sample(sample)
    if mode == "wrong_slot":
        sample = _request_sample(reservation, 1, None, slot="f" * 64, start=time.monotonic())
        return header + sample_codec.encode_sample(sample)
    if mode == "wrong_sequence":
        sample = _request_sample(reservation, 2, "a" * 64, start=time.monotonic())
        return header + sample_codec.encode_sample(sample)
    if mode == "wrong_previous":
        sample = _request_sample(reservation, 2, "a" * 64, start=time.monotonic())
        return header + sample_codec.encode_sample(sample)
    if mode == "host_present":
        now = time.monotonic()
        start = now - 1.0
        end = now + 1.0
        sample = _request_sample(
            reservation, 1, None, host=_host(1, start + 0.1, start + 0.2),
            host_marker=False, start=start, end=end,
        )
        return header + sample_codec.encode_sample(sample)
    if mode == "end_not_start":
        now = time.monotonic()
        sample = _request_sample(
            reservation, 1, None, host=_host(1, now, now), host_marker=False,
            start=now - 0.5, end=now,
        )
        return header + sample_codec.encode_sample(sample)
    if mode == "scope_gate":
        sample = _request_sample(reservation, 1, None, reason="gate", request=None, start=time.monotonic())
        return header + sample_codec.encode_sample(sample)
    if mode == "scope_finish":
        sample = _request_sample(
            reservation, 1, None, reason="finish",
            request=sample_codec.RequestCorrelation(1, "position"), start=time.monotonic(),
        )
        return header + sample_codec.encode_sample(sample)
    if mode == "scope_periodic":
        sample = _request_sample(
            reservation, 1, None, reason="periodic",
            request=sample_codec.RequestCorrelation(1, "position"), start=time.monotonic(),
        )
        return header + sample_codec.encode_sample(sample)
    if mode == "oversize":
        return payload + b"x" * (4097 - len(payload))
    raise AssertionError(mode)


@pytest.mark.parametrize(
    "mode",
    [
        "short",
        "trailing",
        "wrong_magic",
        "wrong_version",
        "wrong_marker",
        "wrong_kind",
        "wrong_manifest",
        "wrong_slot",
        "wrong_sequence",
        "wrong_previous",
        "host_present",
        "end_not_start",
        "scope_gate",
        "scope_finish",
        "scope_periodic",
        "oversize",
    ],
)
def test_service_rejects_malformed_sample_requests_before_probe(tmp_path: Path, mode: str) -> None:
    sample_dir, event_dir, reservation, allowance = _scope(
        tmp_path, f"bad-{mode}", kind="reference", positions=1
    )
    payload = _malformed_sample_payload(reservation, mode)
    native = _FakeNative()
    steps: list[Any] = []
    _event_step(steps, _SteppingClock(), "start")
    steps.append(lambda _client, sequence, payload=payload: _req(sequence, "sample", payload))
    client = _FakeClient(steps)
    with observer.ObserverService(
        client, reservation, allowance, sample_dir, event_dir,
        time.monotonic() + 5.0, probe=_synth_probe(native),
    ) as service:
        with pytest.raises(OSError) as caught:
            service.serve()
    assert str(caught.value) == (
        "invalid observer request"
        if mode == "oversize"
        else "invalid observer sample request"
    )
    assert native.host_memory_calls == 0
    assert len(client.replies) == 1
    assert client.replies[0][0].operation == "event"
    assert observer.decode_event_ack(client.replies[0][1]).record_type == "start"
    assert allowance.usage().samples_used == 0
    assert allowance.usage().events_used == 1


def test_service_rejects_time_order_future_start_and_wrong_wire_inputs(tmp_path: Path) -> None:
    # Second sample collection_start precedes the first sample's end: no second probe.
    sample_dir, event_dir, reservation, allowance = _scope(
        tmp_path, "order", kind="reference", positions=1
    )
    native = _FakeNative()
    steps: list[Any] = []
    _event_step(steps, _SteppingClock(), "start")
    _sample_steps(
        (sample_dir, event_dir, reservation, allowance),
        steps,
        reason="periodic",
        start=time.monotonic(),
        sequence=1,
    )

    def stale_second(client: _FakeClient, sequence: int):
        first_raw = client.replies[-1][1]
        first_sample = sample_codec.decode_sample(
            first_raw,
            expected_kind=reservation.kind,
            expected_ordinal=reservation.ordinal,
            expected_manifest_sha256=reservation.manifest_sha256,
            expected_slot_sha256=reservation.record_sha256,
            expected_sequence=1,
            expected_previous_sha256=None,
        )
        assert first_sample is not None
        stale_start = first_sample.collection_end - 0.001
        sample = _request_sample(
            reservation, 2, first_raw[-32:].hex(), reason="periodic", start=stale_start
        )
        return _req(sequence, "sample", observer.encode_sample_request(sample))

    steps.append(stale_second)
    client = _FakeClient(steps)
    with observer.ObserverService(
        client, reservation, allowance, sample_dir, event_dir,
        time.monotonic() + 5.0, probe=_synth_probe(native),
    ) as service:
        with pytest.raises(OSError) as caught:
            service.serve()
    assert str(caught.value) == "observer sample time order invalid"
    assert native.host_memory_calls == 1
    assert len(client.replies) == 2
    assert [req.operation for req, _ in client.replies] == ["event", "sample"]
    assert allowance.usage().samples_used == 1
    assert allowance.usage().events_used == 1

    # Future collection_start rejected before probing.
    sample_dir2, event_dir2, reservation2, allowance2 = _scope(
        tmp_path, "future", kind="reference", positions=1
    )
    native2 = _FakeNative()
    sample = _request_sample(
        reservation2, 1, None, reason="periodic", start=time.monotonic() + 5.0
    )
    payload = observer.encode_sample_request(sample)
    steps2: list[Any] = []
    _event_step(steps2, _SteppingClock(), "start")
    steps2.append(lambda _c, s, payload=payload: _req(s, "sample", payload))
    client2 = _FakeClient(steps2)
    with observer.ObserverService(
        client2, reservation2, allowance2, sample_dir2, event_dir2,
        time.monotonic() + 5.0, probe=_synth_probe(native2),
    ) as service2:
        with pytest.raises(OSError) as caught2:
            service2.serve()
    assert str(caught2.value) == "observer sample collection start is in the future"
    assert native2.host_memory_calls == 0
    assert [req.operation for req, _ in client2.replies] == ["event"]
    assert allowance2.usage().samples_used == 0
    assert allowance2.usage().events_used == 1

    # Wrong operation, expired/invalid deadline, replay sequence rejected before probe.
    bad_requests = [
        lambda s: _req(s, "unknown", b"x"),
        lambda s: _req(s, "sample", b"x", deadline=time.monotonic() - 1.0),
        lambda s: observer_channel.ObserverRequest(
            sequence=s, operation="sample", deadline=float("nan"), payload=b"x"
        ),
        lambda s: _req(s + 1, "sample", b"x"),
    ]
    expected_wire_errors = (
        "invalid observer operation",
        "observer deadline expired",
        "invalid observer request",
        "observer request sequence invalid",
    )
    for index, builder in enumerate(bad_requests):
        sdir, edir, res, allow = _scope(tmp_path, f"wire-{index}", kind="reference", positions=1)
        native3 = _FakeNative()
        bad_steps: list[Any] = []
        _event_step(bad_steps, _SteppingClock(), "start")
        bad_steps.append(lambda _client, seq, b=builder: b(seq))
        client3 = _FakeClient(bad_steps)
        with observer.ObserverService(
            client3, res, allow, sdir, edir, time.monotonic() + 5.0,
            probe=_synth_probe(native3),
        ) as service3:
            with pytest.raises(OSError) as caught3:
                service3.serve()
        assert str(caught3.value) == expected_wire_errors[index]
        assert native3.host_memory_calls == 0
        assert [req.operation for req, _ in client3.replies] == ["event"]
        assert allow.usage().samples_used == 0
        assert allow.usage().events_used == 1

    # Event order/state errors: missing start, time regression, traffic after closure.
    sdir, edir, res, allow = _scope(tmp_path, "event-errors", kind="reference", positions=1)
    clock = _SteppingClock()
    steps3: list[Any] = []
    _event_step(steps3, clock, "release")
    client3 = _FakeClient(steps3)
    with observer.ObserverService(
        client3, res, allow, sdir, edir, time.monotonic() + 5.0,
        probe=_synth_probe(_FakeNative()),
    ) as service3:
        with pytest.raises(OSError):
            service3.serve()
    assert client3.replies == [] and allow.usage().events_used == 0

    sdir, edir, res, allow = _scope(tmp_path, "event-stale", kind="reference", positions=1)
    clock = _SteppingClock()
    steps4: list[Any] = []
    t_start = time.monotonic() - 0.01
    steps4.append(
        lambda _c, s: _req(s, "event", observer.encode_event_request("start", time=t_start))
    )
    steps4.append(
        lambda _c, s: _req(s, "event", observer.encode_event_request("release", time=t_start - 1.0))
    )
    client4 = _FakeClient(steps4)
    with observer.ObserverService(
        client4, res, allow, sdir, edir, time.monotonic() + 5.0,
        probe=_synth_probe(_FakeNative()),
    ) as service4:
        with pytest.raises(OSError):
            service4.serve()
    assert len(client4.replies) == 1
    assert allow.usage().events_used == 1

    # Close before closure and malformed close request are rejected without a reply.
    for label, include_events, close_payload in (
        ("close-early", False, observer.encode_close_request()),
        ("close-bad", True, b"bad"),
    ):
        sdir, edir, res, allow = _scope(tmp_path, label, kind="reference", positions=1)
        clock = _SteppingClock()
        steps5: list[Any] = []
        if include_events:
            _event_step(steps5, clock, "start")
            _event_step(steps5, clock, "closure")
        steps5.append(lambda _c, s, p=close_payload: _req(s, "close", p))
        client5 = _FakeClient(steps5)
        with observer.ObserverService(
            client5, res, allow, sdir, edir, time.monotonic() + 5.0,
            probe=_synth_probe(_FakeNative()),
        ) as service5:
            with pytest.raises(OSError):
                service5.serve()
        assert not any(req.operation == "close" for req, _ in client5.replies)


def test_service_event_payload_malformed_variants_rejected_before_append(tmp_path: Path) -> None:
    valid = observer.encode_event_request(
        "start", time=time.monotonic() - 0.01
    )
    variants = [
        b"",
        valid[:-1],
        valid + b"\x00",
        b"X" + valid[1:],
        valid[:8] + b"\x02" + valid[9:],
        valid[:9] + b"\xff" + valid[10:],
        valid[:10] + b"\xff" + valid[11:],
    ]
    for index, payload in enumerate(variants):
        sdir, edir, res, allow = _scope(
            tmp_path, f"event-bad-{index}", kind="reference", positions=1
        )
        client = _FakeClient([lambda _c, s, payload=payload: _req(s, "event", payload)])
        with observer.ObserverService(
            client, res, allow, sdir, edir, time.monotonic() + 5.0,
            probe=_synth_probe(_FakeNative()),
        ) as service:
            with pytest.raises(OSError):
                service.serve()
        assert client.replies == []
        assert allow.usage().events_used == 0


def test_service_deadlines_late_receipt_and_reentry_controls(tmp_path: Path) -> None:
    # Slow probe crosses the request deadline: no append, no reply.
    sample_dir, event_dir, reservation, allowance = _scope(
        tmp_path, "slow", kind="reference", positions=1
    )
    native = _FakeNative()
    native.host_memory_delay = 0.4
    steps: list[Any] = []
    _event_step(steps, _SteppingClock(), "start")
    short_deadline = time.monotonic() + 0.25
    _sample_steps(
        (sample_dir, event_dir, reservation, allowance),
        steps,
        reason="periodic",
        start=time.monotonic(),
        sequence=1,
        deadline=short_deadline,
    )
    client = _FakeClient(steps)
    started = time.monotonic()
    with observer.ObserverService(
        client, reservation, allowance, sample_dir, event_dir,
        time.monotonic() + 5.0, probe=_synth_probe(native),
    ) as service:
        with pytest.raises(OSError) as caught:
            service.serve()
    assert str(caught.value) == "observer deadline expired"
    assert time.monotonic() - started < 2.0
    assert native.host_memory_calls == 1
    assert [req.operation for req, _ in client.replies] == ["event"]
    assert allowance.usage().samples_used == 0
    assert allowance.usage().events_used == 1
    assert (sample_dir / stream.sample_stream_name(reservation.kind, reservation.ordinal)).stat().st_size == 0

    # Service absolute ceiling tighter than the wire deadline behaves the same.
    sample_dir2, event_dir2, reservation2, allowance2 = _scope(
        tmp_path, "ceiling", kind="reference", positions=1
    )
    native2 = _FakeNative()
    native2.host_memory_delay = 0.4
    steps2: list[Any] = []
    _event_step(steps2, _SteppingClock(), "start")
    _sample_steps(
        (sample_dir2, event_dir2, reservation2, allowance2),
        steps2,
        reason="periodic",
        start=time.monotonic(),
        sequence=1,
        deadline=time.monotonic() + 5.0,
    )
    client2 = _FakeClient(steps2)
    with observer.ObserverService(
        client2, reservation2, allowance2, sample_dir2, event_dir2,
        time.monotonic() + 0.25, probe=_synth_probe(native2),
    ) as service2:
        with pytest.raises(OSError) as caught2:
            service2.serve()
    assert str(caught2.value) == "observer deadline expired"
    assert native2.host_memory_calls == 1
    assert [req.operation for req, _ in client2.replies] == ["event"]
    assert allowance2.usage().samples_used == 0
    assert allowance2.usage().events_used == 1

    # Missing receipt: close reply sent and evidence closed, but no successful closure.
    sample_dir3, event_dir3, reservation3, allowance3 = _scope(
        tmp_path, "receipt", kind="reference", positions=1
    )
    clock3 = _SteppingClock()
    steps3: list[Any] = []
    _event_step(steps3, clock3, "start")
    _event_step(steps3, clock3, "closure")
    _close_step(steps3, deadline=time.monotonic() + 0.05)
    client3 = _FakeClient(steps3, receipt_plan=[None] * 1000)
    with observer.ObserverService(
        client3, reservation3, allowance3, sample_dir3, event_dir3,
        time.monotonic() + 5.0, probe=_synth_probe(_FakeNative()),
    ) as service3:
        with pytest.raises(OSError):
            service3.serve()
    assert client3.finished is True and client3.receipt_confirmed is False
    assert client3.poll_receipt_calls >= 1
    assert client3.replies[-1][0].operation == "close"
    assert allowance3.usage().events_used == 2
    journal = events.inspect_event_journal(event_dir3, reservation3, allowance3)
    assert journal.structurally_complete is True and journal.closed is True
    with pytest.raises(OSError):
        service3.serve()

    # Receipt poll error is a failure, never success.
    sample_dir4, event_dir4, reservation4, allowance4 = _scope(
        tmp_path, "receipt-error", kind="reference", positions=1
    )
    clock4 = _SteppingClock()
    steps4: list[Any] = []
    _event_step(steps4, clock4, "start")
    _event_step(steps4, clock4, "closure")
    _close_step(steps4)
    client4 = _FakeClient(steps4, receipt_error=OSError("injected receipt failure"))
    with observer.ObserverService(
        client4, reservation4, allowance4, sample_dir4, event_dir4,
        time.monotonic() + 5.0, probe=_synth_probe(_FakeNative()),
    ) as service4:
        with pytest.raises(OSError):
            service4.serve()

    # Expired service deadline at enter creates nothing and consumes the service.
    sample_dir5 = tmp_path / "expired-samples"
    event_dir5 = tmp_path / "expired-events"
    sample_dir5.mkdir()
    event_dir5.mkdir()
    reservation5 = reservation
    allowance5 = quota.AttemptAllowance("reference", 1)
    probe5 = _synth_probe(_FakeNative())
    service5 = observer.ObserverService(
        _FakeClient(), reservation5, allowance5, sample_dir5, event_dir5,
        time.monotonic() - 1.0, probe=probe5,
    )
    with pytest.raises(OSError):
        with service5:
            pass
    assert list(sample_dir5.iterdir()) == [] and list(event_dir5.iterdir()) == []
    with pytest.raises(RuntimeError):
        with service5:
            pass
    assert probe5._entered is False and probe5._closed is False

    # Bounded wait when no request ever arrives.
    sample_dir6, event_dir6, reservation6, allowance6 = _scope(
        tmp_path, "idle", kind="reference", positions=1
    )
    client6 = _FakeClient([])
    started = time.monotonic()
    with observer.ObserverService(
        client6, reservation6, allowance6, sample_dir6, event_dir6,
        time.monotonic() + 0.05, probe=_synth_probe(_FakeNative()),
    ) as service6:
        with pytest.raises(OSError):
            service6.serve()
    assert time.monotonic() - started < 1.0
    assert client6.try_receive_calls >= 1 and client6.replies == []


def test_service_wrong_thread_client_failures_and_reentry_guards(tmp_path: Path) -> None:
    sample_dir, event_dir, reservation, allowance = _scope(
        tmp_path, "guards", kind="reference", positions=1
    )
    clock = _SteppingClock()
    steps: list[Any] = []
    _event_step(steps, clock, "start")
    _event_step(steps, clock, "closure")
    _close_step(steps)
    client = _FakeClient(steps)
    service = observer.ObserverService(
        client, reservation, allowance, sample_dir, event_dir,
        time.monotonic() + 5.0, probe=_synth_probe(_FakeNative()),
    )
    with service:
        seen: list[str] = []

        def worker() -> None:
            try:
                service.serve()
            except OSError:
                seen.append("OSError")
            else:
                seen.append("accepted")

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join(5.0)
        assert seen == ["OSError"]
        with pytest.raises(OSError):
            service.serve()

    # Non-fatal client failures are chained into fixed OSError; fatal identity preserved.
    sdir2, edir2, res2, allow2 = _scope(tmp_path, "client-fail", kind="reference", positions=1)
    client2 = _FakeClient([], receive_error=ValueError("raw failure"))
    with observer.ObserverService(
        client2, res2, allow2, sdir2, edir2, time.monotonic() + 5.0,
        probe=_synth_probe(_FakeNative()),
    ) as service2:
        with pytest.raises(OSError) as caught2:
            service2.serve()
        assert isinstance(caught2.value.__cause__, ValueError)

    fatal = _Cancel()
    sdir3, edir3, res3, allow3 = _scope(tmp_path, "client-fatal", kind="reference", positions=1)
    client3 = _FakeClient([], receive_error=fatal)
    with observer.ObserverService(
        client3, res3, allow3, sdir3, edir3, time.monotonic() + 5.0,
        probe=_synth_probe(_FakeNative()),
    ) as service3:
        with pytest.raises(BaseException) as caught3:
            service3.serve()
        assert caught3.value is fatal

    # Reentrant serve from a reply callback is rejected sticky and stops outer loop.
    sdir4, edir4, res4, allow4 = _scope(tmp_path, "reentry", kind="reference", positions=1)
    clock4 = _SteppingClock()
    steps4: list[Any] = []
    _event_step(steps4, clock4, "start")
    _event_step(steps4, clock4, "closure")
    _close_step(steps4)
    client4 = _FakeClient(steps4)
    observed: list[str] = []

    def hook(cli, request, payload):
        if request.operation == "event" and not observed:
            try:
                service4.serve()
            except OSError:
                observed.append("reentrant_rejected")

    client4.on_reply = hook
    service4 = observer.ObserverService(
        client4, res4, allow4, sdir4, edir4, time.monotonic() + 5.0,
        probe=_synth_probe(_FakeNative()),
    )
    with service4:
        with pytest.raises(OSError):
            service4.serve()
    assert observed == ["reentrant_rejected"]


# --------------------------------------------------------------------------- #
# Setup, exit cleanup, close failure and precedence
# --------------------------------------------------------------------------- #


def test_service_setup_validation_partial_setup_and_exit_close_failures(tmp_path: Path) -> None:
    sample_dir, event_dir, reservation, allowance = _scope(
        tmp_path, "setup", kind="reference", positions=1
    )
    for bad_client in (None, object()):
        with pytest.raises(TypeError):
            observer.ObserverService(
                bad_client, reservation, allowance, sample_dir, event_dir,
                time.monotonic() + 5.0,
            )
    with pytest.raises(TypeError):
        observer.ObserverService(
            _FakeClient(), reservation, allowance, sample_dir, event_dir,
            time.monotonic() + 5.0, probe=object(),
        )
    for bad_deadline in (True, "1.0", None, float("nan"), float("inf"), 0.0, -1.0):
        with pytest.raises((TypeError, ValueError)):
            observer.ObserverService(
                _FakeClient(), reservation, allowance, sample_dir, event_dir, bad_deadline
            )

    # Invalid reservation fails after probe entry; probe is closed and service consumed.
    sdir2, edir2, _res2, allow2 = _scope(tmp_path, "bad-res", kind="reference", positions=1)
    probe2 = _synth_probe(_FakeNative())
    service2 = observer.ObserverService(
        _FakeClient(), "bad-reservation", allow2, sdir2, edir2,
        time.monotonic() + 5.0, probe=probe2,
    )
    with pytest.raises(TypeError):
        with service2:
            pass
    assert probe2._closed is True and probe2._entered is True
    assert list(sdir2.iterdir()) == [] and list(edir2.iterdir()) == []
    with pytest.raises(RuntimeError):
        with service2:
            pass

    # Event writer setup failure after sample writer creation closes sample writer/probe.
    sdir3, edir3, res3, allow3 = _scope(tmp_path, "partial-setup", kind="reference", positions=1)
    existing_event_file = edir3 / events.journal_name(res3.kind, res3.ordinal)
    existing_event_file.write_bytes(b"existing")
    probe3 = _synth_probe(_FakeNative())
    service3 = observer.ObserverService(
        _FakeClient(), res3, allow3, sdir3, edir3,
        time.monotonic() + 5.0, probe=probe3,
    )
    with pytest.raises(quota.QuotaError) as caught3:
        with service3:
            pass
    assert caught3.value.classification == "journal_exists"
    assert existing_event_file.read_bytes() == b"existing"
    sample_file3 = sdir3 / stream.sample_stream_name(res3.kind, res3.ordinal)
    assert sample_file3.exists() and sample_file3.stat().st_size == 0
    os.unlink(sample_file3)  # sample writer handle was closed during unwind
    assert probe3._closed is True

    # Normal exit close failure: other resources still close, cleanup raises OSError.
    sdir4, edir4, res4, allow4 = _scope(tmp_path, "exit-fail", kind="reference", positions=1)
    probe4 = _synth_probe(_FakeNative())
    service4 = observer.ObserverService(
        _FakeClient(), res4, allow4, sdir4, edir4,
        time.monotonic() + 5.0, probe=probe4,
    )
    original_close = stream.SampleStreamWriter.close
    close_calls: list[int] = []

    def failing_close(self):
        close_calls.append(1)
        original_close(self)
        raise OSError("injected close failure")

    stream.SampleStreamWriter.close = failing_close
    try:
        with pytest.raises(OSError) as caught4:
            with service4:
                pass
        assert str(caught4.value) == "observer service cleanup failed"
        assert isinstance(caught4.value.__cause__, OSError)
    finally:
        stream.SampleStreamWriter.close = original_close
    assert len(close_calls) == 1
    assert probe4._closed is True
    event_file4 = edir4 / events.journal_name(res4.kind, res4.ordinal)
    assert event_file4.exists()
    os.unlink(event_file4)  # event writer was still closed despite sample close failure

    # Fatal primary exception plus fatal cleanup: primary identity preserved with note.
    sdir5, edir5, res5, allow5 = _scope(tmp_path, "fatal-cleanup", kind="reference", positions=1)
    cancel = _Cancel()
    native5 = _FakeNative()
    native5.host_memory_error = cancel
    steps5: list[Any] = []
    _event_step(steps5, _SteppingClock(), "start")
    _sample_steps(
        (sdir5, edir5, res5, allow5), steps5, reason="periodic",
        start=time.monotonic(), sequence=1,
    )
    client5 = _FakeClient(steps5)
    cleanup_fatal = MemoryError("cleanup fatal")
    original_close2 = stream.SampleStreamWriter.close
    close_calls2: list[int] = []

    def fatal_close(self):
        close_calls2.append(1)
        original_close2(self)
        raise cleanup_fatal

    stream.SampleStreamWriter.close = fatal_close
    try:
        with pytest.raises(BaseException) as caught5:
            with observer.ObserverService(
                client5, res5, allow5, sdir5, edir5,
                time.monotonic() + 5.0, probe=_synth_probe(native5),
            ) as service5:
                service5.serve()
        assert caught5.value is cancel
        assert any("cleanup raised MemoryError" in note for note in getattr(caught5.value, "__notes__", []))
    finally:
        stream.SampleStreamWriter.close = original_close2
    assert len(close_calls2) == 1


def test_service_close_request_cleanup_failure_never_yields_success(tmp_path: Path) -> None:
    sample_dir, event_dir, reservation, allowance = _scope(
        tmp_path, "close-fail", kind="reference", positions=1
    )
    clock = _SteppingClock()
    steps: list[Any] = []
    _event_step(steps, clock, "start")
    _event_step(steps, clock, "closure")
    _close_step(steps)
    client = _FakeClient(steps)
    original_close = stream.SampleStreamWriter.close
    close_calls: list[int] = []

    def failing_close(self):
        close_calls.append(1)
        original_close(self)
        raise OSError("injected close failure")

    stream.SampleStreamWriter.close = failing_close
    try:
        with pytest.raises(OSError) as caught:
            with observer.ObserverService(
                client, reservation, allowance, sample_dir, event_dir,
                time.monotonic() + 5.0, probe=_synth_probe(_FakeNative()),
            ) as service:
                service.serve()
        assert str(caught.value) == "observer service close failed"
        assert isinstance(caught.value.__cause__, OSError)
    finally:
        stream.SampleStreamWriter.close = original_close
    assert len(close_calls) == 1
    assert [req.operation for req, _ in client.replies] == ["event", "event"]
    assert client.finished is False and client.receipt_confirmed is False
    event_file = event_dir / events.journal_name(reservation.kind, reservation.ordinal)
    assert event_file.exists()
    os.unlink(event_file)  # writers closed during failed close despite error


# --------------------------------------------------------------------------- #
# One disposable authenticated Part H observer fixture with real HostProbe
# --------------------------------------------------------------------------- #


def _wait_file(path: Path, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if path.exists():
            try:
                data = path.read_bytes()
            except OSError:
                data = b""
            if data:
                return
        time.sleep(0.002)
    pytest.fail(f"fixture marker timed out: {path.name}")


def _wait_accepted(server: Any, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if server.authenticated:
            return
        if server.poll_accept():
            return
        time.sleep(0.002)
    pytest.fail("observer channel authentication timed out")


def _wait_close_reply(server: Any, timeout: float = 15.0) -> Any:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        reply = server.poll_reply()
        if reply is not None:
            return reply
        time.sleep(0.002)
    pytest.fail("observer reply timed out")


def test_real_h_observer_service_host_probe_prelaunch_and_cold_readback(tmp_path: Path) -> None:
    slot_dir = tmp_path / "slots"
    sample_dir = tmp_path / "samples"
    event_dir = tmp_path / "events"
    slot_dir.mkdir()
    sample_dir.mkdir()
    event_dir.mkdir()
    result_path = tmp_path / "child-result.json"
    ready_path = tmp_path / "child-ready.json"
    manifest = _digest("observer-service-h-fixture:reference:0")
    script = tmp_path / "observer_service_child.py"
    script.write_text(
        f"""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, {str(SRC_ROOT)!r})
from prism import attribution_observer as observer
from prism import attribution_observer_channel as channel_obs
from prism import attribution_quota as quota
from prism.attribution_resources import HostProbe

RESULT = Path({str(result_path)!r})
READY = Path({str(ready_path)!r})
SLOT_DIR = Path({str(slot_dir)!r})
SAMPLE_DIR = Path({str(sample_dir)!r})
EVENT_DIR = Path({str(event_dir)!r})
MANIFEST = {manifest!r}
PIPE_NAME = sys.argv[1]

def write_json(path, data):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, sort_keys=True)
    os.replace(tmp, path)

def main():
    summary_data = None
    error_name = None
    receipt = False
    finished = False
    with channel_obs.ObserverChannelClient(PIPE_NAME) as client:
        allowance = quota.AttemptAllowance("reference", 1)
        inventory = quota.inventory_slots(SLOT_DIR)
        reservation = quota.reserve_attempt(
            SLOT_DIR,
            kind="reference",
            ordinal=0,
            manifest_sha256=MANIFEST,
            expected_inventory_digest=inventory.digest,
            allowance=allowance,
        )
        write_json(READY, {{
            "kind": reservation.kind,
            "ordinal": reservation.ordinal,
            "manifest_sha256": reservation.manifest_sha256,
            "prior_inventory_digest": reservation.prior_inventory_digest,
            "record_sha256": reservation.record_sha256,
            "record_bytes": reservation.record_bytes,
            "name": reservation.name,
        }})
        deadline = time.monotonic() + 25.0
        try:
            with observer.ObserverService(
                client, reservation, allowance, SAMPLE_DIR, EVENT_DIR, deadline,
                probe=HostProbe(),
            ) as service:
                summary = service.serve()
            summary_data = {{
                "kind": summary.kind,
                "ordinal": summary.ordinal,
                "manifest_sha256": summary.manifest_sha256,
                "slot_sha256": summary.slot_sha256,
                "event_binding": summary.event_binding,
                "sample_count": summary.sample_count,
                "sample_bytes": summary.sample_bytes,
                "sample_head": summary.sample_head,
                "sample_charged_slots": summary.sample_charged_slots,
                "sample_charged_bytes": summary.sample_charged_bytes,
                "event_count": summary.event_count,
                "event_bytes": summary.event_bytes,
                "event_head": summary.event_head,
                "event_charged_slots": summary.event_charged_slots,
                "event_charged_bytes": summary.event_charged_bytes,
            }}
        except BaseException as exc:
            error_name = type(exc).__name__
        receipt = bool(client.receipt_confirmed)
        finished = bool(client.finished)
    write_json(RESULT, {{
        "ok": summary_data is not None,
        "error": error_name,
        "receipt": receipt,
        "finished": finished,
        "summary": summary_data,
    }})

main()
""",
        encoding="utf-8",
    )

    with supervisor.DualJobOwner(
        observer_commit_limit=CAP,
        invocation_commit_limit=CAP,
        owner_reserve=1,
    ) as dual:
        observer_job = dual.observer
        with observer_channel.ObserverChannelServer(observer_job) as server:
            observer_job.launch_suspended(
                str(script), (server.pipe_name,), deadline=time.monotonic() + 20.0
            )
            observer_job.resume()
            _wait_accepted(server)
            _wait_file(ready_path)
            ready = json.loads(ready_path.read_text(encoding="utf-8"))
            reservation = quota.AttemptReservation(
                kind=ready["kind"],
                ordinal=ready["ordinal"],
                name=ready["name"],
                manifest_sha256=ready["manifest_sha256"],
                prior_inventory_digest=ready["prior_inventory_digest"],
                record_sha256=ready["record_sha256"],
                record_bytes=ready["record_bytes"],
            )
            assert reservation.kind == "reference" and reservation.ordinal == 0
            assert reservation.manifest_sha256 == manifest

            expected_binding = hashlib.sha256(
                _BINDING_DOMAIN
                + f"{reservation.kind}|{reservation.ordinal:03d}|{reservation.manifest_sha256}|{reservation.record_sha256}".encode(
                    "ascii"
                )
            ).hexdigest()

            start = time.monotonic()
            owner_member = dual.owner_observation()
            observer_snapshot = observer_job.sample()
            assert observer_snapshot.active_member_count >= 1
            prelaunch = _request_sample(
                reservation,
                1,
                None,
                reason="prelaunch",
                invocation=None,
                invocation_failure=None,
                observer_job=observer_snapshot,
                owner=owner_member,
                start=start,
            )
            sample_payload = observer.encode_sample_request(prelaunch)
            clock = _SteppingClock()

            def offer_and_wait(operation: str, payload: bytes, deadline_seconds: float = 15.0):
                request = server.offer(operation, payload, time.monotonic() + deadline_seconds)
                reply = _wait_close_reply(server)
                assert reply.request is request
                return reply.payload

            acks: list[events.EventRecord] = []
            acks.append(
                observer.decode_event_ack(
                    offer_and_wait(
                        "event",
                        observer.encode_event_request("start", time=clock()),
                    )
                )
            )
            acks.append(
                observer.decode_event_ack(
                    offer_and_wait(
                        "event",
                        observer.encode_event_request("release", time=clock()),
                    )
                )
            )
            sample_payload_reply = offer_and_wait("sample", sample_payload)
            decoded_sample = sample_codec.decode_sample(
                sample_payload_reply,
                expected_kind=reservation.kind,
                expected_ordinal=reservation.ordinal,
                expected_manifest_sha256=reservation.manifest_sha256,
                expected_slot_sha256=reservation.record_sha256,
                expected_sequence=1,
                expected_previous_sha256=None,
            )
            assert decoded_sample.reason == "prelaunch"
            assert decoded_sample.host is not None
            assert decoded_sample.host.sequence == 1
            assert decoded_sample.host.host_memory.total_physical_bytes > 0
            assert decoded_sample.host.volume.total_bytes > 0
            assert decoded_sample.host.nvidia[0].total_bytes > 0
            physical_nvidia = [
                reading.adapter
                for reading in decoded_sample.host.wddm
                if reading.adapter.vendor_id == 0x10DE and reading.adapter.flags == 0
            ]
            assert len(physical_nvidia) == 1
            assert physical_nvidia[0].device_id == decoded_sample.host.nvidia[0].device_id
            assert physical_nvidia[0].luid_low == decoded_sample.host.nvidia[0].luid_low
            assert decoded_sample.observer == observer_snapshot
            assert decoded_sample.owner == owner_member
            assert decoded_sample.invocation is None
            assert decoded_sample.invocation_failure is None
            assert decoded_sample.classification == "complete"

            acks.append(
                observer.decode_event_ack(
                    offer_and_wait(
                        "event",
                        observer.encode_event_request(
                            "gate_request", time=clock(), event="position",
                            channel_sequence=1, position=1, sample_sequence=1,
                            deadline=start + 70.0,
                        ),
                    )
                )
            )
            acks.append(
                observer.decode_event_ack(
                    offer_and_wait(
                        "event",
                        observer.encode_event_request(
                            "gate_disposition", time=clock(), event="position",
                            channel_sequence=1, position=1, sample_sequence=2,
                            deadline=start + 70.0, disposition="approved",
                        ),
                    )
                )
            )
            acks.append(
                observer.decode_event_ack(
                    offer_and_wait(
                        "event",
                        observer.encode_event_request(
                            "finish_request", time=clock(), event="finish",
                            channel_sequence=2, deadline=start + 90.0,
                        ),
                    )
                )
            )
            acks.append(
                observer.decode_event_ack(
                    offer_and_wait(
                        "event",
                        observer.encode_event_request(
                            "finish_response", time=clock(), event="finish",
                            channel_sequence=2, deadline=start + 90.0,
                        ),
                    )
                )
            )
            acks.append(
                observer.decode_event_ack(
                    offer_and_wait(
                        "event", observer.encode_event_request("exit", time=clock())
                    )
                )
            )
            acks.append(
                observer.decode_event_ack(
                    offer_and_wait(
                        "event", observer.encode_event_request("drain", time=clock())
                    )
                )
            )
            acks.append(
                observer.decode_event_ack(
                    offer_and_wait(
                        "event", observer.encode_event_request("closure", time=clock())
                    )
                )
            )
            close_reply_payload = offer_and_wait("close", observer.encode_close_request())
            summary = observer.decode_close_reply(close_reply_payload)
            assert server.finished is True

            assert observer_job.wait_exit(15.0) == 0
            result = json.loads(result_path.read_text(encoding="utf-8"))
            assert result == {
                "ok": True,
                "error": None,
                "receipt": True,
                "finished": True,
                "summary": {
                    "kind": summary.kind,
                    "ordinal": summary.ordinal,
                    "manifest_sha256": summary.manifest_sha256,
                    "slot_sha256": summary.slot_sha256,
                    "event_binding": summary.event_binding,
                    "sample_count": summary.sample_count,
                    "sample_bytes": summary.sample_bytes,
                    "sample_head": summary.sample_head,
                    "sample_charged_slots": summary.sample_charged_slots,
                    "sample_charged_bytes": summary.sample_charged_bytes,
                    "event_count": summary.event_count,
                    "event_bytes": summary.event_bytes,
                    "event_head": summary.event_head,
                    "event_charged_slots": summary.event_charged_slots,
                    "event_charged_bytes": summary.event_charged_bytes,
                },
            }

            empty_observer = observer_job.sample()
            assert empty_observer.members == ()
            assert empty_observer.active_member_count == 0
            assert empty_observer.listed_member_count == 0
            assert empty_observer.status == "ok"
            empty_invocation = dual.invocation.sample()
            assert empty_invocation.members == ()
            assert empty_invocation.active_member_count == 0
            assert empty_invocation.listed_member_count == 0
            assert empty_invocation.total_processes == 0

            assert summary.kind == "reference" and summary.ordinal == 0
            assert summary.manifest_sha256 == reservation.manifest_sha256
            assert summary.slot_sha256 == reservation.record_sha256
            assert summary.event_binding == expected_binding
            assert summary.sample_count == 1
            assert summary.sample_bytes == len(sample_payload_reply)
            assert summary.sample_head == sample_payload_reply[-32:].hex()
            assert summary.sample_charged_slots == 1
            assert summary.sample_charged_bytes == len(sample_payload_reply)
            assert summary.event_count == len(acks) == 9
            assert summary.event_bytes == 9 * events.EVENT_RECORD_BYTES
            assert summary.event_charged_slots == 9
            assert summary.event_charged_bytes == 9 * events.EVENT_RECORD_BYTES
            assert summary.event_head == acks[-1].current_hash
            assert [ack.record_type for ack in acks] == [
                "start", "release", "gate_request", "gate_disposition",
                "finish_request", "finish_response", "exit", "drain", "closure",
            ]
            assert all(ack.binding == expected_binding for ack in acks)

            sample_file = sample_dir / stream.sample_stream_name(
                reservation.kind, reservation.ordinal
            )
            assert sample_file.read_bytes() == sample_payload_reply
            sample_inventory = stream.inspect_sample_stream(
                sample_dir,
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
            journal = events.inspect_event_journal(
                event_dir, reservation, fresh_allowance
            )
            assert journal.structurally_complete is True
            assert journal.closed is True
            assert journal.complete_records == summary.event_count
            assert journal.size == summary.event_bytes
            assert journal.binding == expected_binding
            assert journal.chain_head == summary.event_head
            assert journal.markers == (
                "start", "release", "finish_request", "finish_response",
                "exit", "drain", "closure",
            )
            assert journal.pending_gate is None and journal.pending_finish is None
            assert journal.records[-1].record_type == "closure"
            assert journal.records[-1].current_hash == summary.event_head
            assert (event_dir / events.journal_name(reservation.kind, reservation.ordinal)).stat().st_size == summary.event_bytes
