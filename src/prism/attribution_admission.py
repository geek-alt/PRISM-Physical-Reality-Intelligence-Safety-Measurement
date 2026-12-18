"""PRISM-TASK-0040 Part G: pure per-reading resource eligibility checks.

Deterministic standard-library-only validator for one verified PRISM-TASK-0047
ResourceSample against explicit trusted expectations and caller-supplied resource
requirements. No I/O, clocks, processes, providers, watchdog changes, grant issuance,
production configuration or cross-sample history live here.

The result is an eligibility classification only, never an AdmissionGrant. The caller
must supply authenticated expectations and a validated ResourceSample, and remains
responsible for cross-sample sequence/order, replay prevention and issuing any grant.

All numbers use decimal bytes/second floats in the shared time.monotonic() domain.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from prism.attribution_job import JobSample, MemberObservation, ProcessIdentity
from prism.attribution_resources import GpuAdapter, HostObservation, NvidiaMemory
from prism.attribution_sample import (
    MAX_SEQUENCE,
    REASONS,
    REQUEST_EVENTS,
    RequestCorrelation,
    ResourceSample,
)

__all__ = (
    "AdmissionCheck",
    "AdmissionError",
    "AdmissionExpectation",
    "APPLICATION_MEMORY_CEILING_BYTES",
    "ELIGIBLE",
    "EXPERIMENT_STORAGE_CEILING_BYTES",
    "ExpectedNvidia",
    "FAILURE_CLASSIFICATIONS",
    "INPUT_ERROR_CLASSIFICATIONS",
    "ResourceRequirements",
    "VRAM_CEILING_BYTES",
    "check_admission",
)

APPLICATION_MEMORY_CEILING_BYTES = 24_000_000_000
VRAM_CEILING_BYTES = 7_000_000_000
EXPERIMENT_STORAGE_CEILING_BYTES = 100_000_000_000

ELIGIBLE = "eligible"
FAILURE_CLASSIFICATIONS = (
    "binding_mismatch",
    "request_mismatch",
    "evidence_only",
    "time_order_invalid",
    "deadline_exceeded",
    "sample_too_old",
    "incomplete_observation",
    "invocation_mismatch",
    "job_unstable",
    "member_mismatch",
    "owner_mismatch",
    "duplicate_identity",
    "process_total_mismatch",
    "job_limit_mismatch",
    "commit_budget_exceeded",
    "aggregate_private_exceeded",
    "aggregate_working_set_exceeded",
    "owner_reserve_exceeded",
    "host_memory_insufficient",
    "disk_insufficient",
    "adapter_inventory_mismatch",
    "nvidia_mismatch",
    "wddm_vram_exceeded",
    "nvidia_vram_exceeded",
    "nvidia_free_insufficient",
)
INPUT_ERROR_CLASSIFICATIONS = (
    "invalid_sample",
    "invalid_expectation",
    "invalid_requirements",
)
_INPUT_MESSAGES = {
    "invalid_sample": "admission input error: invalid_sample",
    "invalid_expectation": "admission input error: invalid_expectation",
    "invalid_requirements": "admission input error: invalid_requirements",
}

_MAX_U32 = 0xFFFFFFFF
_MAX_U64 = 0xFFFFFFFFFFFFFFFF
_MAX_I64 = 0x7FFFFFFFFFFFFFFF
_HEX_DIGITS = frozenset("0123456789abcdef")
_KINDS = ("reference", "action")
_KIND_MAX_ORDINAL = {"reference": 63, "action": 127}
_NVIDIA_VENDOR_ID = 0x10DE
_MAX_MEMBERS = 16


class AdmissionError(ValueError):
    """Typed invalid-input error with one fixed bounded classification."""

    def __init__(self, classification: str) -> None:
        if classification not in _INPUT_MESSAGES:
            raise ValueError("unknown admission error classification")
        self.classification = classification
        super().__init__(_INPUT_MESSAGES[classification])


@dataclass(frozen=True, slots=True)
class ExpectedNvidia:
    """Trusted NVIDIA identity/capacity; variable runtime usage is excluded."""

    vendor_id: int
    device_id: int
    subsystem_id: int
    pci_domain: int
    pci_bus: int
    pci_device: int
    luid_high: int
    luid_low: int
    total_bytes: int

    def __post_init__(self) -> None:
        _nvidia_identity(self, "invalid_expectation")


@dataclass(frozen=True, slots=True, kw_only=True)
class AdmissionExpectation:
    """Trusted expected bindings, stage, timing, identities and GPU inventory.

    Times are shared monotonic seconds. request is the exact wire correlation
    (never a watchdog ticket identity); request_time is the wire request monotonic
    time when a gate or finish request exists.
    """

    kind: str
    ordinal: int
    manifest_sha256: str
    slot_sha256: str
    sequence: int
    previous_sha256: str | None
    reason: str
    request: RequestCorrelation | None
    request_time: float | None
    decision_time: float
    deadline: float
    max_age_s: float
    invocation_members: tuple[ProcessIdentity, ...] | None
    invocation_total_processes: int | None
    invocation_limit_bytes: int | None
    observer_members: tuple[ProcessIdentity, ...]
    observer_total_processes: int
    observer_limit_bytes: int
    owner: ProcessIdentity
    expected_adapters: tuple[GpuAdapter, ...]
    expected_nvidia: ExpectedNvidia

    def __post_init__(self) -> None:
        _validate_expectation(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class ResourceRequirements:
    """Explicit caller-supplied budgets, required bytes and positive headrooms."""

    invocation_peak_commit_budget_bytes: int
    observer_peak_commit_budget_bytes: int
    aggregate_private_budget_bytes: int
    aggregate_working_set_budget_bytes: int
    owner_reserve_bytes: int
    required_physical_bytes: int
    required_commit_bytes: int
    memory_headroom_bytes: int
    required_storage_bytes: int
    storage_headroom_bytes: int
    required_vram_growth_bytes: int
    vram_headroom_bytes: int

    def __post_init__(self) -> None:
        _validate_requirements(self)


@dataclass(frozen=True, slots=True)
class AdmissionCheck:
    """Fixed classification result; eligible is not a grant or authorization."""

    eligible: bool
    classification: str


def _int(value: Any, low: int, high: int, code: str) -> int:
    if type(value) is not int or not (low <= value <= high):
        raise AdmissionError(code)
    return value


def _time_value(value: Any, code: str, *, positive: bool = False) -> float:
    if type(value) is not float or not math.isfinite(value) or value < 0.0:
        raise AdmissionError(code)
    if value == 0.0 and math.copysign(1.0, value) < 0.0:
        raise AdmissionError(code)
    if positive and value == 0.0:
        raise AdmissionError(code)
    return value


def _hex64(value: Any, code: str) -> str:
    if type(value) is not str or len(value) != 64 or any(
        char not in _HEX_DIGITS for char in value
    ):
        raise AdmissionError(code)
    return value


def _request(value: Any, code: str) -> RequestCorrelation:
    if type(value) is not RequestCorrelation:
        raise AdmissionError(code)
    _int(value.sequence, 1, _MAX_U64, code)
    if type(value.event) is not str or value.event not in REQUEST_EVENTS:
        raise AdmissionError(code)
    return value


def _process_identity(value: Any, code: str) -> tuple[int, int]:
    if type(value) is not ProcessIdentity:
        raise AdmissionError(code)
    pid = _int(value.pid, 1, _MAX_U32, code)
    creation = _int(value.creation_time, 1, _MAX_U64, code)
    return (pid, creation)


def _adapter_luid(value: Any, code: str) -> tuple[int, int]:
    if type(value) is not GpuAdapter:
        raise AdmissionError(code)
    high = _int(value.luid_high, 0, _MAX_U32, code)
    low = _int(value.luid_low, 0, _MAX_U32, code)
    if (
        type(value.pdh_instance) is not str
        or value.pdh_instance != f"luid_0x{high:08X}_0x{low:08X}_phys_0"
    ):
        raise AdmissionError(code)
    _int(value.vendor_id, 0, _MAX_U32, code)
    _int(value.device_id, 0, _MAX_U32, code)
    _int(value.subsystem_id, 0, _MAX_U32, code)
    _int(value.revision, 0, _MAX_U32, code)
    flags = _int(value.flags, 0, _MAX_U32, code)
    if flags not in (0, 2):
        raise AdmissionError(code)
    if value.vendor_id == _NVIDIA_VENDOR_ID and flags != 0:
        raise AdmissionError(code)
    _int(value.dedicated_video_bytes, 0, _MAX_U64, code)
    _int(value.dedicated_system_bytes, 0, _MAX_U64, code)
    _int(value.shared_system_bytes, 0, _MAX_U64, code)
    return (high, low)


def _nvidia_identity(value: Any, code: str) -> tuple[int, int, int, int, int]:
    if type(value) is not ExpectedNvidia:
        raise AdmissionError(code)
    vendor = _int(value.vendor_id, 0, 0xFFFF, code)
    device = _int(value.device_id, 0, 0xFFFF, code)
    subsystem = _int(value.subsystem_id, 0, _MAX_U32, code)
    _int(value.pci_domain, 0, _MAX_U32, code)
    _int(value.pci_bus, 0, _MAX_U32, code)
    _int(value.pci_device, 0, _MAX_U32, code)
    high = _int(value.luid_high, 0, _MAX_U32, code)
    low = _int(value.luid_low, 0, _MAX_U32, code)
    _int(value.total_bytes, 1, _MAX_U64, code)
    return (vendor, device, subsystem, high, low)


def _member_pairs(
    members: Any,
    code: str,
    *,
    allow_empty: bool,
    seen_pids: dict[int, str],
) -> tuple[tuple[int, int], ...]:
    if type(members) is not tuple or len(members) > _MAX_MEMBERS:
        raise AdmissionError(code)
    if not allow_empty and not members:
        raise AdmissionError(code)
    pairs: list[tuple[int, int]] = []
    for item in members:
        pair = _process_identity(item, code)
        if pair[0] in seen_pids:
            raise AdmissionError(code)
        seen_pids[pair[0]] = "expected"
        pairs.append(pair)
    return tuple(pairs)


def _validate_expectation(expectation: Any) -> None:
    code = "invalid_expectation"
    if type(expectation) is not AdmissionExpectation:
        raise AdmissionError(code)
    if type(expectation.kind) is not str or expectation.kind not in _KINDS:
        raise AdmissionError(code)
    _int(expectation.ordinal, 0, _KIND_MAX_ORDINAL[expectation.kind], code)
    _hex64(expectation.manifest_sha256, code)
    _hex64(expectation.slot_sha256, code)
    _int(expectation.sequence, 1, MAX_SEQUENCE, code)
    if expectation.sequence == 1:
        if expectation.previous_sha256 is not None:
            raise AdmissionError(code)
    else:
        _hex64(expectation.previous_sha256, code)
    if type(expectation.reason) is not str or expectation.reason not in REASONS:
        raise AdmissionError(code)

    if expectation.request is not None:
        _request(expectation.request, code)
    if expectation.reason == "gate":
        if expectation.request is None or expectation.request.event == "finish":
            raise AdmissionError(code)
        if expectation.request_time is None:
            raise AdmissionError(code)
    elif expectation.reason == "finish":
        if expectation.request is None or expectation.request.event != "finish":
            raise AdmissionError(code)
        if expectation.request_time is None:
            raise AdmissionError(code)
    else:
        if expectation.request is not None or expectation.request_time is not None:
            raise AdmissionError(code)

    _time_value(expectation.decision_time, code)
    _time_value(expectation.deadline, code)
    _time_value(expectation.max_age_s, code, positive=True)
    if expectation.request_time is not None:
        _time_value(expectation.request_time, code)

    seen_pids: dict[int, str] = {}
    if expectation.invocation_members is None:
        if expectation.reason != "prelaunch":
            raise AdmissionError(code)
        if (
            expectation.invocation_total_processes is not None
            or expectation.invocation_limit_bytes is not None
        ):
            raise AdmissionError(code)
    else:
        if expectation.reason == "drain":
            allow_empty = True
        else:
            allow_empty = False
        invocation_pairs = _member_pairs(
            expectation.invocation_members,
            code,
            allow_empty=allow_empty,
            seen_pids=seen_pids,
        )
        if expectation.invocation_total_processes is None:
            raise AdmissionError(code)
        _int(expectation.invocation_total_processes, 0, _MAX_U32, code)
        if expectation.invocation_total_processes < len(invocation_pairs):
            raise AdmissionError(code)
        if expectation.invocation_limit_bytes is None:
            raise AdmissionError(code)
        _int(expectation.invocation_limit_bytes, 1, _MAX_I64, code)

    observer_pairs = _member_pairs(
        expectation.observer_members,
        code,
        allow_empty=False,
        seen_pids=seen_pids,
    )
    _int(expectation.observer_total_processes, 0, _MAX_U32, code)
    if expectation.observer_total_processes < len(observer_pairs):
        raise AdmissionError(code)
    _int(expectation.observer_limit_bytes, 1, _MAX_I64, code)

    owner_pair = _process_identity(expectation.owner, code)
    if owner_pair[0] in seen_pids:
        raise AdmissionError(code)

    if type(expectation.expected_adapters) is not tuple:
        raise AdmissionError(code)
    if not 1 <= len(expectation.expected_adapters) <= 4:
        raise AdmissionError(code)
    previous_luid: tuple[int, int] | None = None
    nvidia_adapter: GpuAdapter | None = None
    for adapter in expectation.expected_adapters:
        luid = _adapter_luid(adapter, code)
        if previous_luid is not None and luid <= previous_luid:
            raise AdmissionError(code)
        previous_luid = luid
        if adapter.vendor_id == _NVIDIA_VENDOR_ID:
            if nvidia_adapter is not None or adapter.flags != 0:
                raise AdmissionError(code)
            nvidia_adapter = adapter
    if nvidia_adapter is None:
        raise AdmissionError(code)

    nvidia_identity = _nvidia_identity(expectation.expected_nvidia, code)
    if nvidia_identity != (
        nvidia_adapter.vendor_id,
        nvidia_adapter.device_id,
        nvidia_adapter.subsystem_id,
        nvidia_adapter.luid_high,
        nvidia_adapter.luid_low,
    ):
        raise AdmissionError(code)


def _validate_requirements(requirements: Any) -> None:
    code = "invalid_requirements"
    if type(requirements) is not ResourceRequirements:
        raise AdmissionError(code)
    _int(requirements.invocation_peak_commit_budget_bytes, 1, _MAX_U64, code)
    _int(requirements.observer_peak_commit_budget_bytes, 1, _MAX_U64, code)
    _int(requirements.aggregate_private_budget_bytes, 1, _MAX_U64, code)
    _int(requirements.aggregate_working_set_budget_bytes, 1, _MAX_U64, code)
    _int(requirements.owner_reserve_bytes, 1, APPLICATION_MEMORY_CEILING_BYTES, code)
    physical = _int(requirements.required_physical_bytes, 0, _MAX_U64, code)
    commit = _int(requirements.required_commit_bytes, 0, _MAX_U64, code)
    memory_headroom = _int(requirements.memory_headroom_bytes, 1, _MAX_U64, code)
    if physical + memory_headroom > _MAX_U64 or commit + memory_headroom > _MAX_U64:
        raise AdmissionError(code)
    storage = _int(
        requirements.required_storage_bytes, 0, EXPERIMENT_STORAGE_CEILING_BYTES, code
    )
    storage_headroom = _int(requirements.storage_headroom_bytes, 1, _MAX_U64, code)
    if storage + storage_headroom > _MAX_U64:
        raise AdmissionError(code)
    growth = _int(requirements.required_vram_growth_bytes, 0, VRAM_CEILING_BYTES, code)
    vram_headroom = _int(requirements.vram_headroom_bytes, 1, _MAX_U64, code)
    if growth + vram_headroom > _MAX_U64:
        raise AdmissionError(code)


def _job_stable(job: JobSample) -> bool:
    if (
        job.status != "ok"
        or job.dropped_observations != 0
        or job.terminated_processes != 0
        or job.active_member_count != job.listed_member_count
        or job.listed_member_count != len(job.members)
    ):
        return False
    for member in job.members:
        if (
            member.status != "ok"
            or member.creation_time is None
            or member.private_bytes is None
            or member.working_set_bytes is None
        ):
            return False
    return True


def _job_pairs(job: JobSample) -> tuple[tuple[int, int], ...]:
    pairs: list[tuple[int, int]] = []
    for member in job.members:
        pairs.append((member.pid, member.creation_time))
    return tuple(pairs)


def _observed_owner_ok(owner: MemberObservation) -> bool:
    return (
        owner.status == "ok"
        and owner.creation_time is not None
        and owner.private_bytes is not None
        and owner.working_set_bytes is not None
    )


def _fail(classification: str) -> AdmissionCheck:
    return AdmissionCheck(eligible=False, classification=classification)


def check_admission(
    sample: ResourceSample,
    *,
    expectation: AdmissionExpectation,
    requirements: ResourceRequirements,
) -> AdmissionCheck:
    """Evaluate one verified sample against trusted expectations and requirements."""
    if type(sample) is not ResourceSample:
        raise AdmissionError("invalid_sample")
    if type(expectation) is not AdmissionExpectation:
        raise AdmissionError("invalid_expectation")
    if type(requirements) is not ResourceRequirements:
        raise AdmissionError("invalid_requirements")
    _validate_expectation(expectation)
    _validate_requirements(requirements)
    for budget in (
        requirements.invocation_peak_commit_budget_bytes,
        requirements.observer_peak_commit_budget_bytes,
        requirements.aggregate_private_budget_bytes,
        requirements.aggregate_working_set_budget_bytes,
    ):
        if budget > APPLICATION_MEMORY_CEILING_BYTES:
            raise AdmissionError("invalid_requirements")

    configured_limits = expectation.observer_limit_bytes + requirements.owner_reserve_bytes
    if expectation.invocation_limit_bytes is not None:
        configured_limits += expectation.invocation_limit_bytes
    if configured_limits > APPLICATION_MEMORY_CEILING_BYTES:
        raise AdmissionError("invalid_requirements")
    application_envelope = (
        APPLICATION_MEMORY_CEILING_BYTES - requirements.owner_reserve_bytes
    )
    if application_envelope <= 0:
        raise AdmissionError("invalid_requirements")

    if (
        sample.kind != expectation.kind
        or sample.ordinal != expectation.ordinal
        or sample.manifest_sha256 != expectation.manifest_sha256
        or sample.slot_sha256 != expectation.slot_sha256
        or sample.sequence != expectation.sequence
        or sample.previous_sha256 != expectation.previous_sha256
        or sample.reason != expectation.reason
    ):
        return _fail("binding_mismatch")
    if sample.reason in ("fault", "closeout"):
        return _fail("evidence_only")
    if sample.request != expectation.request:
        return _fail("request_mismatch")

    start = sample.collection_start
    end = sample.collection_end
    decision = expectation.decision_time
    if end < start or end > decision:
        return _fail("time_order_invalid")
    if expectation.request_time is not None and expectation.request_time > start:
        return _fail("time_order_invalid")
    if decision >= expectation.deadline:
        return _fail("deadline_exceeded")
    if decision - start >= expectation.max_age_s:
        return _fail("sample_too_old")

    if (
        sample.classification != "complete"
        or sample.host_failure is not None
        or sample.invocation_failure is not None
        or sample.observer_failure is not None
        or sample.owner_failure is not None
        or sample.host is None
        or sample.observer is None
        or sample.owner is None
    ):
        return _fail("incomplete_observation")
    if expectation.invocation_members is None:
        if sample.invocation is not None:
            return _fail("invocation_mismatch")
    elif sample.invocation is None:
        return _fail("invocation_mismatch")

    invocation = sample.invocation
    observer = sample.observer
    if not _job_stable(observer):
        return _fail("job_unstable")
    if invocation is not None and not _job_stable(invocation):
        return _fail("job_unstable")

    invocation_pairs = _job_pairs(invocation) if invocation is not None else ()
    observer_pairs = _job_pairs(observer)
    invocation_pids = [pid for pid, _ in invocation_pairs]
    observer_pids = [pid for pid, _ in observer_pairs]
    if (
        len(set(invocation_pids)) != len(invocation_pids)
        or len(set(observer_pids)) != len(observer_pids)
        or bool(set(invocation_pids) & set(observer_pids))
    ):
        return _fail("duplicate_identity")

    owner = sample.owner
    if not _observed_owner_ok(owner):
        return _fail("owner_mismatch")
    if owner.pid in set(invocation_pids) | set(observer_pids):
        return _fail("duplicate_identity")
    if (owner.pid, owner.creation_time) != (expectation.owner.pid, expectation.owner.creation_time):
        return _fail("owner_mismatch")

    if invocation is not None:
        expected_invocation = {
            (identity.pid, identity.creation_time)
            for identity in expectation.invocation_members
        }
        if set(invocation_pairs) != expected_invocation:
            return _fail("member_mismatch")
    expected_observer = {
        (identity.pid, identity.creation_time) for identity in expectation.observer_members
    }
    if set(observer_pairs) != expected_observer:
        return _fail("member_mismatch")

    if invocation is not None:
        if invocation.total_processes != expectation.invocation_total_processes:
            return _fail("process_total_mismatch")
        if invocation.job_memory_limit_bytes != expectation.invocation_limit_bytes:
            return _fail("job_limit_mismatch")
    if observer.total_processes != expectation.observer_total_processes:
        return _fail("process_total_mismatch")
    if observer.job_memory_limit_bytes != expectation.observer_limit_bytes:
        return _fail("job_limit_mismatch")

    if invocation is not None:
        if (
            invocation.peak_job_commit_bytes > invocation.job_memory_limit_bytes
            or invocation.peak_job_commit_bytes
            > requirements.invocation_peak_commit_budget_bytes
        ):
            return _fail("commit_budget_exceeded")
    if (
        observer.peak_job_commit_bytes > observer.job_memory_limit_bytes
        or observer.peak_job_commit_bytes
        > requirements.observer_peak_commit_budget_bytes
    ):
        return _fail("commit_budget_exceeded")

    live_members: list[MemberObservation] = list(observer.members)
    if invocation is not None:
        live_members.extend(invocation.members)
    aggregate_private = sum(member.private_bytes for member in live_members)
    aggregate_working_set = sum(member.working_set_bytes for member in live_members)
    private_budget = min(
        requirements.aggregate_private_budget_bytes, application_envelope
    )
    working_set_budget = min(
        requirements.aggregate_working_set_budget_bytes, application_envelope
    )
    if aggregate_private > private_budget:
        return _fail("aggregate_private_exceeded")
    if aggregate_working_set > working_set_budget:
        return _fail("aggregate_working_set_exceeded")
    if (
        owner.private_bytes > requirements.owner_reserve_bytes
        or owner.working_set_bytes > requirements.owner_reserve_bytes
    ):
        return _fail("owner_reserve_exceeded")

    host = sample.host
    memory = host.host_memory
    required_memory_headroom = requirements.memory_headroom_bytes
    if memory.available_physical_bytes < (
        requirements.required_physical_bytes + required_memory_headroom
    ):
        return _fail("host_memory_insufficient")
    if memory.available_commit_bytes < (
        requirements.required_commit_bytes + required_memory_headroom
    ):
        return _fail("host_memory_insufficient")
    required_disk = (
        requirements.required_storage_bytes + requirements.storage_headroom_bytes
    )
    if host.volume.available_to_caller_bytes < required_disk:
        return _fail("disk_insufficient")
    if host.volume.free_bytes < required_disk:
        return _fail("disk_insufficient")

    observed_adapters = tuple(reading.adapter for reading in host.wddm)
    if observed_adapters != expectation.expected_adapters:
        return _fail("adapter_inventory_mismatch")
    observed_nvidia: NvidiaMemory = host.nvidia[0]
    expected_nvidia = expectation.expected_nvidia
    if (
        observed_nvidia.vendor_id != expected_nvidia.vendor_id
        or observed_nvidia.device_id != expected_nvidia.device_id
        or observed_nvidia.subsystem_id != expected_nvidia.subsystem_id
        or observed_nvidia.pci_domain != expected_nvidia.pci_domain
        or observed_nvidia.pci_bus != expected_nvidia.pci_bus
        or observed_nvidia.pci_device != expected_nvidia.pci_device
        or observed_nvidia.luid_high != expected_nvidia.luid_high
        or observed_nvidia.luid_low != expected_nvidia.luid_low
        or observed_nvidia.total_bytes != expected_nvidia.total_bytes
    ):
        return _fail("nvidia_mismatch")

    growth = requirements.required_vram_growth_bytes
    wddm_dedicated = sum(reading.dedicated_usage_bytes for reading in host.wddm)
    if wddm_dedicated + growth > VRAM_CEILING_BYTES:
        return _fail("wddm_vram_exceeded")
    if observed_nvidia.used_bytes + observed_nvidia.reserved_bytes + growth > VRAM_CEILING_BYTES:
        return _fail("nvidia_vram_exceeded")
    if observed_nvidia.free_bytes < growth + requirements.vram_headroom_bytes:
        return _fail("nvidia_free_insufficient")

    return AdmissionCheck(eligible=True, classification=ELIGIBLE)
