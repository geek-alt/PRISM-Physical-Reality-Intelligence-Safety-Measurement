"""PRISM-TASK-0047 offline resource sample codec.

Pure standard-library binary codec for one bounded resource sample. It carries the
verified 0046 HostObservation, separate 0039 JobSample invocation and observer
observations, and the owner MemberObservation. No file I/O, provider calls, event
journal access, admission decisions or cross-sample reconciliation live here.

Record format v1 is fixed big-endian with an explicit total length and a trailing
SHA-256 digest over every preceding byte. Null component states use bounded failure
codes; an absent invocation JobSample with no failure code is explicit pre-launch
absence. Structural classification is complete/partial/failed only and makes no
health, freshness or policy claim. The documented worst-case record is 1,703 bytes,
within the 4,096-byte sample envelope.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Any

from prism.attribution_job import JobSample, MemberObservation
from prism.attribution_resources import (
    GpuAdapter,
    HostMemory,
    HostObservation,
    NvidiaMemory,
    VolumeSpace,
    WddmReading,
)

__all__ = (
    "FAILURE_CODES",
    "FORMAT_VERSION",
    "MAX_SAMPLE_BYTES",
    "MAX_SEQUENCE",
    "REASONS",
    "REQUEST_EVENTS",
    "RequestCorrelation",
    "ResourceSample",
    "decode_sample",
    "encode_sample",
)

FORMAT_VERSION = 1
MAX_SAMPLE_BYTES = 4_096
MAX_SEQUENCE = 49_152
REASONS = (
    "periodic",
    "gate",
    "prelaunch",
    "suspended_release",
    "finish",
    "drain",
    "fault",
    "closeout",
)
FAILURE_CODES = ("unavailable", "timeout", "invalid", "overflow")
REQUEST_EVENTS = (
    "position",
    "unit_exit",
    "worker_start",
    "worker_ready",
    "worker_return",
    "reconstruct",
    "motion",
    "finish",
)

_MAGIC = b"PRISMREC"
_MAX_MEMBERS = 16
_MAX_ADAPTERS = 4
_MAX_NVIDIA = 1
_MAX_U32 = 0xFFFFFFFF
_MAX_U64 = 0xFFFFFFFFFFFFFFFF
_MAX_I64 = 0x7FFFFFFFFFFFFFFF
_JOB_LIMIT_FLAGS = 0x00000200 | 0x00002000
_KINDS = ("reference", "action")
_KIND_CODE = {"reference": 1, "action": 2}
_CODE_KIND = {1: "reference", 2: "action"}
_KIND_MAX_ORDINAL = {"reference": 63, "action": 127}
_REASON_CODE = {value: index + 1 for index, value in enumerate(REASONS)}
_CODE_REASON = {value: key for key, value in _REASON_CODE.items()}
_EVENT_CODE = {value: index + 1 for index, value in enumerate(REQUEST_EVENTS)}
_CODE_EVENT = {value: key for key, value in _EVENT_CODE.items()}
_FAILURE_TAG = {value: index + 2 for index, value in enumerate(FAILURE_CODES)}
_TAG_FAILURE = {value: key for key, value in _FAILURE_TAG.items()}
_CLASSIFICATIONS = ("complete", "partial", "failed")
_CLASSIFICATION_CODE = {value: index + 1 for index, value in enumerate(_CLASSIFICATIONS)}
_CODE_CLASSIFICATION = {value: key for key, value in _CLASSIFICATION_CODE.items()}
_JOB_STATUSES = ("ok", "incomplete", "unstable")
_JOB_STATUS_CODE = {value: index + 1 for index, value in enumerate(_JOB_STATUSES)}
_CODE_JOB_STATUS = {value: key for key, value in _JOB_STATUS_CODE.items()}
_MEMBER_CODES = (
    ("ok", None),
    ("disappeared", "root process exited before observation"),
    ("disappeared", "root process exited during resource query"),
    ("disappeared", "process no longer exists"),
    ("disappeared", "process exited during identity query"),
    ("disappeared", "process exited before observation"),
    ("disappeared", "process exited during resource query"),
)
_MEMBER_TO_CODE = {value: index + 1 for index, value in enumerate(_MEMBER_CODES)}
_CODE_MEMBER = {value: key for key, value in _MEMBER_TO_CODE.items()}
_TAG_PRESENT = 0
_TAG_ABSENT = 1
_FIXED_BYTES = 175
_HEX_DIGITS = frozenset("0123456789abcdef")
_ZERO_DIGEST = bytes(32)


def _exact_int(value: Any, label: str, low: int, high: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{label} must be a built-in int")
    if not low <= value <= high:
        raise ValueError(f"{label} is out of range")
    return value


def _choice(value: Any, label: str, choices: tuple[str, ...]) -> str:
    if type(value) is not str:
        raise TypeError(f"{label} must be a built-in str")
    if value not in choices:
        raise ValueError(f"{label} is not a known code")
    return value


def _hex64(value: Any, label: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{label} must be a built-in str")
    if len(value) != 64 or any(char not in _HEX_DIGITS for char in value):
        raise ValueError(f"{label} must be lowercase 64-hex")
    return value


def _time(value: Any, label: str) -> float:
    if type(value) is not float:
        raise TypeError(f"{label} must be a built-in float")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{label} must be finite and nonnegative")
    if value == 0.0 and math.copysign(1.0, value) < 0.0:
        raise ValueError("monotonic times must not encode negative zero")
    return value


@dataclass(frozen=True, slots=True)
class RequestCorrelation:
    """Optional channel request correlation: sequence in 1..2^64-1 and event."""

    sequence: int
    event: str

    def __post_init__(self) -> None:
        _exact_int(self.sequence, "request sequence", 1, _MAX_U64)
        _choice(self.event, "request event", REQUEST_EVENTS)


@dataclass(frozen=True, slots=True)
class ResourceSample:
    """One immutable resource sample and its component observations.

    host, observer and owner are present when their failure field is None; when
    absent they must carry a failure code. invocation may also be None with no
    failure code, which is explicit pre-launch absence. classification is derived
    from component presence (complete/partial/failed), never from health.
    """

    kind: str
    ordinal: int
    manifest_sha256: str
    slot_sha256: str
    sequence: int
    reason: str
    classification: str
    request: RequestCorrelation | None
    collection_start: float
    collection_end: float
    previous_sha256: str | None
    host: HostObservation | None
    host_failure: str | None
    invocation: JobSample | None
    invocation_failure: str | None
    observer: JobSample | None
    observer_failure: str | None
    owner: MemberObservation | None
    owner_failure: str | None

    def __post_init__(self) -> None:
        _validate_sample(self)

    def to_bytes(self) -> bytes:
        return encode_sample(self)

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        *,
        expected_kind: str,
        expected_ordinal: int,
        expected_manifest_sha256: str,
        expected_slot_sha256: str,
        expected_sequence: int,
        expected_previous_sha256: str | None,
    ) -> "ResourceSample":
        return decode_sample(
            data,
            expected_kind=expected_kind,
            expected_ordinal=expected_ordinal,
            expected_manifest_sha256=expected_manifest_sha256,
            expected_slot_sha256=expected_slot_sha256,
            expected_sequence=expected_sequence,
            expected_previous_sha256=expected_previous_sha256,
        )


def _pdh_instance(luid_high: int, luid_low: int) -> str:
    return f"luid_0x{luid_high:08X}_0x{luid_low:08X}_phys_0"


def _failure(value: Any, label: str) -> str | None:
    if value is None:
        return None
    return _choice(value, label, FAILURE_CODES)


def _validate_member(member: Any) -> None:
    if type(member) is not MemberObservation:
        raise TypeError("member observation must be an exact MemberObservation")
    _exact_int(member.pid, "member pid", 1, _MAX_U32)
    if type(member.status) is not str or (
        member.diagnostic is not None and type(member.diagnostic) is not str
    ):
        raise TypeError("member status and diagnostic must be built-in strings or null")
    key = (member.status, member.diagnostic)
    if key not in _MEMBER_TO_CODE:
        raise ValueError("invalid member status or diagnostic")
    if member.status == "ok":
        _exact_int(member.creation_time, "member creation time", 1, _MAX_U64)
        _exact_int(member.working_set_bytes, "member working set", 0, _MAX_U64)
        _exact_int(member.private_bytes, "member private bytes", 0, _MAX_U64)
    else:
        if member.creation_time is not None:
            _exact_int(member.creation_time, "member creation time", 1, _MAX_U64)
        if member.working_set_bytes is not None or member.private_bytes is not None:
            raise ValueError("disappeared member cannot carry memory readings")


def _validate_job(job: Any) -> None:
    if type(job) is not JobSample:
        raise TypeError("job observation must be an exact JobSample")
    _choice(job.status, "job status", _JOB_STATUSES)
    dropped = _exact_int(job.dropped_observations, "dropped observations", 0, _MAX_MEMBERS)
    if type(job.members) is not tuple:
        raise TypeError("job members must be an exact tuple")
    if len(job.members) > _MAX_MEMBERS:
        raise ValueError("job member list exceeds 16 entries")
    pids: set[int] = set()
    disappeared = 0
    for member in job.members:
        _validate_member(member)
        if member.pid in pids:
            raise ValueError("duplicate job member pid")
        pids.add(member.pid)
        if member.status == "disappeared":
            disappeared += 1
    if dropped != disappeared:
        raise ValueError("dropped count does not match disappeared members")
    active = _exact_int(job.active_member_count, "active member count", 0, _MAX_MEMBERS)
    total = _exact_int(job.total_processes, "total processes", 0, _MAX_U32)
    terminated = _exact_int(job.terminated_processes, "terminated processes", 0, _MAX_U32)
    listed = _exact_int(job.listed_member_count, "listed member count", 0, _MAX_MEMBERS)
    if listed != len(job.members):
        raise ValueError("listed count does not match members")
    # total/active/terminated come from the accounting query; listed comes from a later
    # process-list query, so a newly appeared member can legitimately make listed > total.
    if total < active or terminated > total:
        raise ValueError("inconsistent job process counts")
    expected_status = (
        "incomplete"
        if dropped > 0
        else "unstable"
        if active != listed
        else "ok"
    )
    if job.status != expected_status:
        raise ValueError("job status contradicts member evidence")
    _exact_int(job.peak_job_commit_bytes, "peak job commit", 0, _MAX_U64)
    _exact_int(job.job_memory_limit_bytes, "job memory limit", 1, _MAX_I64)
    flags = _exact_int(job.limit_flags, "limit flags", 0, _MAX_U32)
    if flags != _JOB_LIMIT_FLAGS:
        raise ValueError("unexpected job limit flags")


def _validate_host(
    host: Any, sequence: int, sample_start: float, sample_end: float
) -> None:
    if type(host) is not HostObservation:
        raise TypeError("host observation must be an exact HostObservation")
    host_sequence = _exact_int(host.sequence, "host sequence", 1, MAX_SEQUENCE)
    if host_sequence != sequence:
        raise ValueError("host sequence does not match sample sequence")
    start = _time(host.collection_start, "host collection start")
    end = _time(host.collection_end, "host collection end")
    if end < start:
        raise ValueError("host collection clock regressed")
    if not (sample_start <= start <= end <= sample_end):
        raise ValueError("host collection time is outside sample bracket")
    query = _exact_int(host.pdh_query_timestamp, "PDH query timestamp", 1, _MAX_I64)
    raw = _exact_int(host.pdh_raw_timestamp, "PDH raw timestamp", 1, _MAX_I64)
    if raw < query:
        raise ValueError("PDH raw timestamp precedes query timestamp")

    memory = host.host_memory
    if type(memory) is not HostMemory:
        raise TypeError("host memory must be an exact HostMemory")
    available_physical = _exact_int(
        memory.available_physical_bytes, "available physical bytes", 0, _MAX_U64
    )
    total_physical = _exact_int(
        memory.total_physical_bytes, "total physical bytes", 1, _MAX_U64
    )
    available_commit = _exact_int(
        memory.available_commit_bytes, "available commit bytes", 0, _MAX_U64
    )
    total_commit = _exact_int(memory.total_commit_bytes, "total commit bytes", 1, _MAX_U64)
    if available_physical > total_physical or available_commit > total_commit:
        raise ValueError("host memory availability exceeds total")

    volume = host.volume
    if type(volume) is not VolumeSpace:
        raise TypeError("volume must be an exact VolumeSpace")
    volume_available = _exact_int(
        volume.available_to_caller_bytes, "volume available bytes", 0, _MAX_U64
    )
    volume_total = _exact_int(volume.total_bytes, "volume total bytes", 1, _MAX_U64)
    volume_free = _exact_int(volume.free_bytes, "volume free bytes", 0, _MAX_U64)
    if volume_available > volume_total or volume_free > volume_total:
        raise ValueError("volume availability exceeds total")

    if type(host.wddm) is not tuple:
        raise TypeError("WDDM readings must be an exact tuple")
    if not 1 <= len(host.wddm) <= _MAX_ADAPTERS:
        raise ValueError("WDDM adapter count is out of range")
    previous_luid: tuple[int, int] | None = None
    seen_luids: set[tuple[int, int]] = set()
    nvidia_adapter: GpuAdapter | None = None
    for reading in host.wddm:
        if type(reading) is not WddmReading:
            raise TypeError("WDDM reading must be an exact WddmReading")
        adapter = reading.adapter
        if type(adapter) is not GpuAdapter:
            raise TypeError("adapter must be an exact GpuAdapter")
        luid_high = _exact_int(adapter.luid_high, "adapter LUID high", 0, _MAX_U32)
        luid_low = _exact_int(adapter.luid_low, "adapter LUID low", 0, _MAX_U32)
        luid = (luid_high, luid_low)
        if luid in seen_luids:
            raise ValueError("duplicate adapter LUID")
        if previous_luid is not None and luid <= previous_luid:
            raise ValueError("WDDM adapters are not in canonical LUID order")
        previous_luid = luid
        seen_luids.add(luid)
        if type(adapter.pdh_instance) is not str:
            raise TypeError("PDH instance must be a built-in str")
        if adapter.pdh_instance != _pdh_instance(luid_high, luid_low):
            raise ValueError("PDH instance does not match adapter LUID")
        _exact_int(adapter.vendor_id, "adapter vendor id", 0, _MAX_U32)
        _exact_int(adapter.device_id, "adapter device id", 0, _MAX_U32)
        _exact_int(adapter.subsystem_id, "adapter subsystem id", 0, _MAX_U32)
        _exact_int(adapter.revision, "adapter revision", 0, _MAX_U32)
        flags = _exact_int(adapter.flags, "adapter flags", 0, _MAX_U32)
        if flags not in (0, 2):
            raise ValueError("unsupported adapter flags")
        if adapter.vendor_id == 0x10DE:
            if flags != 0:
                raise ValueError("nonphysical NVIDIA adapter is unsupported")
            if nvidia_adapter is not None:
                raise ValueError("exactly one physical NVIDIA adapter is required")
            nvidia_adapter = adapter
        _exact_int(adapter.dedicated_video_bytes, "adapter dedicated video bytes", 0, _MAX_U64)
        _exact_int(adapter.dedicated_system_bytes, "adapter dedicated system bytes", 0, _MAX_U64)
        _exact_int(adapter.shared_system_bytes, "adapter shared system bytes", 0, _MAX_U64)
        _exact_int(reading.dedicated_usage_bytes, "WDDM dedicated usage", 0, _MAX_I64)
        _exact_int(reading.shared_usage_bytes, "WDDM shared usage", 0, _MAX_I64)
        _exact_int(reading.total_committed_bytes, "WDDM total committed", 0, _MAX_I64)
    if nvidia_adapter is None:
        raise ValueError("exactly one physical NVIDIA adapter is required")

    if type(host.nvidia) is not tuple:
        raise TypeError("NVIDIA readings must be an exact tuple")
    if len(host.nvidia) != _MAX_NVIDIA:
        raise ValueError("exactly one NVIDIA reading is required")
    nvidia = host.nvidia[0]
    if type(nvidia) is not NvidiaMemory:
        raise TypeError("NVIDIA reading must be an exact NvidiaMemory")
    vendor_id = _exact_int(nvidia.vendor_id, "NVIDIA vendor id", 0, 0xFFFF)
    device_id = _exact_int(nvidia.device_id, "NVIDIA device id", 0, 0xFFFF)
    subsystem_id = _exact_int(nvidia.subsystem_id, "NVIDIA subsystem id", 0, _MAX_U32)
    _exact_int(nvidia.pci_domain, "NVIDIA PCI domain", 0, _MAX_U32)
    _exact_int(nvidia.pci_bus, "NVIDIA PCI bus", 0, _MAX_U32)
    _exact_int(nvidia.pci_device, "NVIDIA PCI device", 0, _MAX_U32)
    nvidia_luid_high = _exact_int(nvidia.luid_high, "NVIDIA LUID high", 0, _MAX_U32)
    nvidia_luid_low = _exact_int(nvidia.luid_low, "NVIDIA LUID low", 0, _MAX_U32)
    total = _exact_int(nvidia.total_bytes, "NVIDIA total bytes", 1, _MAX_U64)
    reserved = _exact_int(nvidia.reserved_bytes, "NVIDIA reserved bytes", 0, _MAX_U64)
    free = _exact_int(nvidia.free_bytes, "NVIDIA free bytes", 0, _MAX_U64)
    used = _exact_int(nvidia.used_bytes, "NVIDIA used bytes", 0, _MAX_U64)
    if total != free + used + reserved:
        raise ValueError("NVML v2 memory accounting does not sum to total")
    if (
        vendor_id != nvidia_adapter.vendor_id
        or device_id != nvidia_adapter.device_id
        or subsystem_id != nvidia_adapter.subsystem_id
        or (nvidia_luid_high, nvidia_luid_low)
        != (nvidia_adapter.luid_high, nvidia_adapter.luid_low)
    ):
        raise ValueError("NVIDIA reading does not match the physical adapter")


def _validate_sample(sample: Any) -> None:
    if type(sample) is not ResourceSample:
        raise TypeError("sample must be an exact ResourceSample")
    kind = _choice(sample.kind, "invocation kind", _KINDS)
    _exact_int(sample.ordinal, "invocation ordinal", 0, _KIND_MAX_ORDINAL[kind])
    _hex64(sample.manifest_sha256, "manifest digest")
    _hex64(sample.slot_sha256, "slot digest")
    sequence = _exact_int(sample.sequence, "sample sequence", 1, MAX_SEQUENCE)
    _choice(sample.reason, "sample reason", REASONS)
    _choice(sample.classification, "sample classification", _CLASSIFICATIONS)
    if sample.request is not None:
        if type(sample.request) is not RequestCorrelation:
            raise TypeError("request must be an exact RequestCorrelation or None")
        _exact_int(sample.request.sequence, "request sequence", 1, _MAX_U64)
        _choice(sample.request.event, "request event", REQUEST_EVENTS)
    start = _time(sample.collection_start, "sample collection start")
    end = _time(sample.collection_end, "sample collection end")
    if end < start:
        raise ValueError("sample collection clock regressed")
    if sequence == 1:
        if sample.previous_sha256 is not None:
            raise ValueError("sequence 1 previous digest must be null")
    else:
        if sample.previous_sha256 is None:
            raise ValueError("later sequence requires a previous digest")
        _hex64(sample.previous_sha256, "previous digest")

    host_failure = _failure(sample.host_failure, "host failure")
    invocation_failure = _failure(sample.invocation_failure, "invocation failure")
    observer_failure = _failure(sample.observer_failure, "observer failure")
    owner_failure = _failure(sample.owner_failure, "owner failure")

    if sample.host is None:
        if host_failure is None:
            raise ValueError("missing host observation requires a failure code")
    else:
        if host_failure is not None:
            raise ValueError("present host observation cannot carry a failure code")
        _validate_host(sample.host, sequence, start, end)

    if sample.observer is None:
        if observer_failure is None:
            raise ValueError("missing observer observation requires a failure code")
    else:
        if observer_failure is not None:
            raise ValueError("present observer observation cannot carry a failure code")
        _validate_job(sample.observer)

    if sample.owner is None:
        if owner_failure is None:
            raise ValueError("missing owner observation requires a failure code")
    else:
        if owner_failure is not None:
            raise ValueError("present owner observation cannot carry a failure code")
        _validate_member(sample.owner)

    if invocation_failure is not None:
        if sample.invocation is not None:
            raise ValueError("present invocation observation cannot carry a failure code")
    elif sample.invocation is not None:
        _validate_job(sample.invocation)
    # invocation None with no failure is explicit absence before launch.

    present = sum(
        item is not None
        for item in (sample.host, sample.invocation, sample.observer, sample.owner)
    )
    failures = sum(
        item is not None
        for item in (host_failure, invocation_failure, observer_failure, owner_failure)
    )
    expected = (
        "complete"
        if failures == 0
        else "failed"
        if present == 0
        else "partial"
    )
    if sample.classification != expected:
        raise ValueError("sample classification contradicts component presence")


class _Reader:
    __slots__ = ("_data", "offset")

    def __init__(self, data: bytes) -> None:
        self._data = data
        self.offset = 0

    def take(self, size: int) -> bytes:
        end = self.offset + size
        if size < 0 or end > len(self._data):
            raise ValueError("truncated sample record")
        chunk = self._data[self.offset:end]
        self.offset = end
        return chunk

    def u8(self) -> int:
        return self.take(1)[0]

    def u16(self) -> int:
        return int.from_bytes(self.take(2), "big")

    def u32(self) -> int:
        return int.from_bytes(self.take(4), "big")

    def u64(self) -> int:
        return int.from_bytes(self.take(8), "big")

    def f64(self) -> float:
        return struct.unpack(">d", self.take(8))[0]


def _pack_u32(value: int) -> bytes:
    return value.to_bytes(4, "big")


def _pack_u64(value: int) -> bytes:
    return value.to_bytes(8, "big")


def _encode_member(member: MemberObservation) -> bytes:
    _validate_member(member)
    code = _MEMBER_TO_CODE[(member.status, member.diagnostic)]
    parts = [
        _pack_u32(member.pid),
        bytes((code,)),
        bytes((0 if member.creation_time is None else 1,)),
    ]
    if member.creation_time is not None:
        parts.append(_pack_u64(member.creation_time))
    if member.status == "ok":
        parts.append(_pack_u64(member.working_set_bytes))
        parts.append(_pack_u64(member.private_bytes))
    return b"".join(parts)


def _encode_job(job: JobSample) -> bytes:
    _validate_job(job)
    parts = [
        bytes((_JOB_STATUS_CODE[job.status],)),
        bytes((job.dropped_observations,)),
        bytes((len(job.members),)),
        _pack_u32(job.active_member_count),
        _pack_u32(job.total_processes),
        _pack_u32(job.terminated_processes),
        _pack_u32(job.listed_member_count),
        _pack_u64(job.peak_job_commit_bytes),
        _pack_u64(job.job_memory_limit_bytes),
        _pack_u32(job.limit_flags),
    ]
    parts.extend(_encode_member(member) for member in job.members)
    return b"".join(parts)


def _encode_host(host: HostObservation) -> bytes:
    parts = [
        host.sequence.to_bytes(2, "big"),
        struct.pack(">d", host.collection_start),
        struct.pack(">d", host.collection_end),
        _pack_u64(host.pdh_query_timestamp),
        _pack_u64(host.pdh_raw_timestamp),
        _pack_u64(host.host_memory.available_physical_bytes),
        _pack_u64(host.host_memory.total_physical_bytes),
        _pack_u64(host.host_memory.available_commit_bytes),
        _pack_u64(host.host_memory.total_commit_bytes),
        _pack_u64(host.volume.available_to_caller_bytes),
        _pack_u64(host.volume.total_bytes),
        _pack_u64(host.volume.free_bytes),
        bytes((len(host.wddm),)),
    ]
    for reading in host.wddm:
        adapter = reading.adapter
        parts.extend(
            (
                _pack_u32(adapter.luid_high),
                _pack_u32(adapter.luid_low),
                _pack_u32(adapter.vendor_id),
                _pack_u32(adapter.device_id),
                _pack_u32(adapter.subsystem_id),
                _pack_u32(adapter.revision),
                _pack_u32(adapter.flags),
                _pack_u64(adapter.dedicated_video_bytes),
                _pack_u64(adapter.dedicated_system_bytes),
                _pack_u64(adapter.shared_system_bytes),
                _pack_u64(reading.dedicated_usage_bytes),
                _pack_u64(reading.shared_usage_bytes),
                _pack_u64(reading.total_committed_bytes),
            )
        )
    parts.append(bytes((len(host.nvidia),)))
    for nvidia in host.nvidia:
        parts.extend(
            (
                _pack_u32(nvidia.vendor_id),
                _pack_u32(nvidia.device_id),
                _pack_u32(nvidia.subsystem_id),
                _pack_u32(nvidia.pci_domain),
                _pack_u32(nvidia.pci_bus),
                _pack_u32(nvidia.pci_device),
                _pack_u32(nvidia.luid_high),
                _pack_u32(nvidia.luid_low),
                _pack_u64(nvidia.total_bytes),
                _pack_u64(nvidia.reserved_bytes),
                _pack_u64(nvidia.free_bytes),
                _pack_u64(nvidia.used_bytes),
            )
        )
    return b"".join(parts)


def _encode_payload(sample: ResourceSample) -> bytes:
    parts: list[bytes] = []
    if sample.host is not None:
        parts.append(_encode_host(sample.host))
    if sample.invocation is not None:
        parts.append(_encode_job(sample.invocation))
    if sample.observer is not None:
        parts.append(_encode_job(sample.observer))
    if sample.owner is not None:
        parts.append(_encode_member(sample.owner))
    return b"".join(parts)


def _component_tag(observation: Any, failure: str | None, allow_absent: bool) -> int:
    if failure is not None:
        return _FAILURE_TAG[failure]
    if observation is not None:
        return _TAG_PRESENT
    if allow_absent:
        return _TAG_ABSENT
    raise ValueError("missing component without a failure code")


def encode_sample(sample: ResourceSample) -> bytes:
    """Encode one validated sample to canonical bytes, including all framing."""
    _validate_sample(sample)
    payload = _encode_payload(sample)
    total = _FIXED_BYTES + len(payload)
    if total > MAX_SAMPLE_BYTES:
        raise ValueError("encoded sample exceeds 4096 bytes")
    if sample.request is None:
        event_code = 0
        request_sequence = 0
    else:
        event_code = _EVENT_CODE[sample.request.event]
        request_sequence = sample.request.sequence
    previous = (
        _ZERO_DIGEST
        if sample.previous_sha256 is None
        else bytes.fromhex(sample.previous_sha256)
    )
    tags = (
        _component_tag(sample.host, sample.host_failure, False),
        _component_tag(sample.invocation, sample.invocation_failure, True),
        _component_tag(sample.observer, sample.observer_failure, False),
        _component_tag(sample.owner, sample.owner_failure, False),
    )
    body = b"".join(
        (
            _MAGIC,
            bytes((FORMAT_VERSION,)),
            total.to_bytes(2, "big"),
            bytes((_KIND_CODE[sample.kind],)),
            sample.ordinal.to_bytes(2, "big"),
            bytes.fromhex(sample.manifest_sha256),
            bytes.fromhex(sample.slot_sha256),
            sample.sequence.to_bytes(2, "big"),
            bytes((_REASON_CODE[sample.reason],)),
            bytes((_CLASSIFICATION_CODE[sample.classification],)),
            bytes((event_code,)),
            _pack_u64(request_sequence),
            struct.pack(">d", sample.collection_start),
            struct.pack(">d", sample.collection_end),
            previous,
            bytes(tags),
            payload,
        )
    )
    encoded = body + hashlib.sha256(body).digest()
    if len(encoded) != total:
        raise ValueError("internal sample framing length mismatch")
    return encoded


def _decode_member(reader: _Reader) -> MemberObservation:
    pid = reader.u32()
    code = reader.u8()
    row = _CODE_MEMBER.get(code)
    if row is None:
        raise ValueError("unknown member status code")
    status, diagnostic = row
    creation_flag = reader.u8()
    if creation_flag not in (0, 1):
        raise ValueError("noncanonical member creation flag")
    creation_time = reader.u64() if creation_flag else None
    if status == "ok":
        if creation_flag != 1:
            raise ValueError("ok member observation requires creation time")
        working_set = reader.u64()
        private = reader.u64()
    else:
        working_set = None
        private = None
    return MemberObservation(
        pid=pid,
        creation_time=creation_time,
        working_set_bytes=working_set,
        private_bytes=private,
        status=status,
        diagnostic=diagnostic,
    )


def _decode_job(reader: _Reader) -> JobSample:
    status_code = reader.u8()
    status = _CODE_JOB_STATUS.get(status_code)
    if status is None:
        raise ValueError("unknown job status code")
    dropped = reader.u8()
    count = reader.u8()
    if count > _MAX_MEMBERS:
        raise ValueError("encoded job member count exceeds 16")
    active = reader.u32()
    total = reader.u32()
    terminated = reader.u32()
    listed = reader.u32()
    peak = reader.u64()
    limit = reader.u64()
    flags = reader.u32()
    members = tuple(_decode_member(reader) for _ in range(count))
    return JobSample(
        status=status,
        dropped_observations=dropped,
        members=members,
        active_member_count=active,
        total_processes=total,
        terminated_processes=terminated,
        listed_member_count=listed,
        peak_job_commit_bytes=peak,
        job_memory_limit_bytes=limit,
        limit_flags=flags,
    )


def _decode_host(reader: _Reader) -> HostObservation:
    sequence = reader.u16()
    start = reader.f64()
    end = reader.f64()
    query = reader.u64()
    raw = reader.u64()
    memory = HostMemory(
        available_physical_bytes=reader.u64(),
        total_physical_bytes=reader.u64(),
        available_commit_bytes=reader.u64(),
        total_commit_bytes=reader.u64(),
    )
    volume = VolumeSpace(
        available_to_caller_bytes=reader.u64(),
        total_bytes=reader.u64(),
        free_bytes=reader.u64(),
    )
    adapter_count = reader.u8()
    if not 1 <= adapter_count <= _MAX_ADAPTERS:
        raise ValueError("encoded WDDM adapter count is out of range")
    readings: list[WddmReading] = []
    for _ in range(adapter_count):
        luid_high = reader.u32()
        luid_low = reader.u32()
        adapter = GpuAdapter(
            luid_high=luid_high,
            luid_low=luid_low,
            pdh_instance=_pdh_instance(luid_high, luid_low),
            vendor_id=reader.u32(),
            device_id=reader.u32(),
            subsystem_id=reader.u32(),
            revision=reader.u32(),
            flags=reader.u32(),
            dedicated_video_bytes=reader.u64(),
            dedicated_system_bytes=reader.u64(),
            shared_system_bytes=reader.u64(),
        )
        readings.append(
            WddmReading(
                adapter=adapter,
                dedicated_usage_bytes=reader.u64(),
                shared_usage_bytes=reader.u64(),
                total_committed_bytes=reader.u64(),
            )
        )
    nvidia_count = reader.u8()
    if nvidia_count != _MAX_NVIDIA:
        raise ValueError("encoded NVIDIA reading count must be one")
    nvidia = NvidiaMemory(
        vendor_id=reader.u32(),
        device_id=reader.u32(),
        subsystem_id=reader.u32(),
        pci_domain=reader.u32(),
        pci_bus=reader.u32(),
        pci_device=reader.u32(),
        luid_high=reader.u32(),
        luid_low=reader.u32(),
        total_bytes=reader.u64(),
        reserved_bytes=reader.u64(),
        free_bytes=reader.u64(),
        used_bytes=reader.u64(),
    )
    return HostObservation(
        sequence=sequence,
        collection_start=start,
        collection_end=end,
        pdh_query_timestamp=query,
        pdh_raw_timestamp=raw,
        host_memory=memory,
        volume=volume,
        wddm=tuple(readings),
        nvidia=(nvidia,),
    )


def _decode_component(
    reader: _Reader, tag: int, label: str, allow_absent: bool
) -> tuple[Any, str | None]:
    if tag == _TAG_PRESENT:
        if label == "host":
            return _decode_host(reader), None
        if label in ("invocation", "observer"):
            return _decode_job(reader), None
        return _decode_member(reader), None
    if tag == _TAG_ABSENT and allow_absent:
        return None, None
    failure = _TAG_FAILURE.get(tag)
    if failure is None:
        raise ValueError("unknown component state code")
    return None, failure


def _validate_expected(
    *,
    expected_kind: Any,
    expected_ordinal: Any,
    expected_manifest_sha256: Any,
    expected_slot_sha256: Any,
    expected_sequence: Any,
    expected_previous_sha256: Any,
) -> None:
    kind = _choice(expected_kind, "expected kind", _KINDS)
    _exact_int(expected_ordinal, "expected ordinal", 0, _KIND_MAX_ORDINAL[kind])
    _hex64(expected_manifest_sha256, "expected manifest digest")
    _hex64(expected_slot_sha256, "expected slot digest")
    sequence = _exact_int(expected_sequence, "expected sequence", 1, MAX_SEQUENCE)
    if sequence == 1:
        if expected_previous_sha256 is not None:
            raise ValueError("expected previous digest must be null for sequence 1")
    else:
        _hex64(expected_previous_sha256, "expected previous digest")


def decode_sample(
    data: bytes,
    *,
    expected_kind: str,
    expected_ordinal: int,
    expected_manifest_sha256: str,
    expected_slot_sha256: str,
    expected_sequence: int,
    expected_previous_sha256: str | None,
) -> ResourceSample:
    """Decode one canonical sample and verify its expected binding and chain."""
    _validate_expected(
        expected_kind=expected_kind,
        expected_ordinal=expected_ordinal,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_slot_sha256=expected_slot_sha256,
        expected_sequence=expected_sequence,
        expected_previous_sha256=expected_previous_sha256,
    )
    if type(data) is not bytes:
        raise TypeError("sample record must be exact bytes")
    if not _FIXED_BYTES <= len(data) <= MAX_SAMPLE_BYTES:
        raise ValueError("sample record length is out of range")
    body = data[:-32]
    if hashlib.sha256(body).digest() != data[-32:]:
        raise ValueError("sample integrity check failed")
    reader = _Reader(body)
    if reader.take(8) != _MAGIC:
        raise ValueError("unknown sample magic")
    if reader.u8() != FORMAT_VERSION:
        raise ValueError("unknown sample version")
    if reader.u16() != len(data):
        raise ValueError("sample length field mismatch")
    kind = _CODE_KIND.get(reader.u8())
    if kind is None:
        raise ValueError("unknown invocation kind code")
    ordinal = reader.u16()
    manifest = reader.take(32).hex()
    slot = reader.take(32).hex()
    sequence = reader.u16()
    reason = _CODE_REASON.get(reader.u8())
    if reason is None:
        raise ValueError("unknown sample reason code")
    classification = _CODE_CLASSIFICATION.get(reader.u8())
    if classification is None:
        raise ValueError("unknown sample classification code")
    event_code = reader.u8()
    request_sequence = reader.u64()
    if event_code == 0:
        if request_sequence != 0:
            raise ValueError("noncanonical absent request correlation")
        request = None
    else:
        event = _CODE_EVENT.get(event_code)
        if event is None or request_sequence == 0:
            raise ValueError("invalid request correlation")
        request = RequestCorrelation(sequence=request_sequence, event=event)
    start = reader.f64()
    end = reader.f64()
    previous_bytes = reader.take(32)
    if sequence == 1:
        if previous_bytes != _ZERO_DIGEST:
            raise ValueError("sequence 1 previous digest must be zero")
        previous = None
    else:
        previous = previous_bytes.hex()
    host_tag = reader.u8()
    invocation_tag = reader.u8()
    observer_tag = reader.u8()
    owner_tag = reader.u8()
    host, host_failure = _decode_component(reader, host_tag, "host", False)
    invocation, invocation_failure = _decode_component(
        reader, invocation_tag, "invocation", True
    )
    observer, observer_failure = _decode_component(reader, observer_tag, "observer", False)
    owner, owner_failure = _decode_component(reader, owner_tag, "owner", False)
    if reader.offset != len(body):
        raise ValueError("trailing bytes in sample payload")
    try:
        sample = ResourceSample(
            kind=kind,
            ordinal=ordinal,
            manifest_sha256=manifest,
            slot_sha256=slot,
            sequence=sequence,
            reason=reason,
            classification=classification,
            request=request,
            collection_start=start,
            collection_end=end,
            previous_sha256=previous,
            host=host,
            host_failure=host_failure,
            invocation=invocation,
            invocation_failure=invocation_failure,
            observer=observer,
            observer_failure=observer_failure,
            owner=owner,
            owner_failure=owner_failure,
        )
    except TypeError as exc:
        raise ValueError("malformed decoded sample value") from exc
    if (
        sample.kind != expected_kind
        or sample.ordinal != expected_ordinal
        or sample.manifest_sha256 != expected_manifest_sha256
        or sample.slot_sha256 != expected_slot_sha256
        or sample.sequence != expected_sequence
        or sample.previous_sha256 != expected_previous_sha256
    ):
        raise ValueError("sample identity, sequence or previous digest mismatch")
    if encode_sample(sample) != data:
        raise ValueError("noncanonical sample encoding")
    return sample
