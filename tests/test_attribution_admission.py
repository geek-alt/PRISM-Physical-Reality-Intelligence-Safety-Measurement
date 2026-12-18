"""PRISM-TASK-0040 Part G synthetic tests for pure eligibility checks.

No hardware, files, clocks, processes, live readings or real workloads. All samples
and expectations are synthetic immutable fixture values built in memory.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import math
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from prism import attribution_admission as admission
from prism import attribution_sample as codec
from prism.attribution_job import JobSample, MemberObservation, ProcessIdentity
from prism.attribution_resources import (
    GpuAdapter,
    HostMemory,
    HostObservation,
    NvidiaMemory,
    VolumeSpace,
    WddmReading,
)
from prism.attribution_sample import RequestCorrelation, ResourceSample

_SOURCE = Path(admission.__file__).resolve()

MANIFEST = "a" * 64
SLOT = "b" * 64
PREV = "c" * 64
OTHER_DIGEST = "d" * 64
FLAGS = 0x2200
MAX_U32 = 0xFFFFFFFF
MAX_U64 = 0xFFFFFFFFFFFFFFFF
MAX_I64 = 0x7FFFFFFFFFFFFFFF


def _adapter(
    luid_low,
    *,
    luid_high=0,
    vendor=0x10DE,
    device=0x2820,
    subsystem=0x13DA1462,
    revision=0,
    flags=0,
    video=8_000_000_000,
    system=0,
    shared=4_000_000_000,
):
    return GpuAdapter(
        luid_high=luid_high,
        luid_low=luid_low,
        pdh_instance=f"luid_0x{luid_high:08X}_0x{luid_low:08X}_phys_0",
        vendor_id=vendor,
        device_id=device,
        subsystem_id=subsystem,
        revision=revision,
        flags=flags,
        dedicated_video_bytes=video,
        dedicated_system_bytes=system,
        shared_system_bytes=shared,
    )


def _nvidia_adapter():
    return _adapter(0x100)


def _intel_adapter():
    return _adapter(
        0x200,
        vendor=0x8086,
        device=0xA7A0,
        subsystem=0x1234,
        revision=1,
        video=0,
        system=0,
        shared=128_000_000,
    )


def _software_adapter():
    return _adapter(
        0x300,
        vendor=0x1414,
        device=0x008C,
        subsystem=0x5678,
        revision=2,
        flags=2,
        video=0,
        system=0,
        shared=64_000_000,
    )


def _adapters():
    return (_nvidia_adapter(), _intel_adapter(), _software_adapter())


def _wddm(adapter, *, dedicated=10_000, shared=20_000, committed=30_000):
    return WddmReading(
        adapter=adapter,
        dedicated_usage_bytes=dedicated,
        shared_usage_bytes=shared,
        total_committed_bytes=committed,
    )


def _nvidia_memory(
    *,
    adapter=None,
    domain=0,
    bus=1,
    device=0,
    total=8_000_000_000,
    reserved=50_000,
    used=100_000,
    free=None,
):
    if adapter is None:
        adapter = _nvidia_adapter()
    if free is None:
        free = total - reserved - used
    return NvidiaMemory(
        vendor_id=adapter.vendor_id,
        device_id=adapter.device_id,
        subsystem_id=adapter.subsystem_id,
        pci_domain=domain,
        pci_bus=bus,
        pci_device=device,
        luid_high=adapter.luid_high,
        luid_low=adapter.luid_low,
        total_bytes=total,
        reserved_bytes=reserved,
        free_bytes=free,
        used_bytes=used,
    )


def _host(
    *,
    sequence=1,
    start=100.2,
    end=100.8,
    query=700,
    raw=700,
    memory=None,
    volume=None,
    adapters=None,
    wddm=None,
    nvidia=None,
):
    if memory is None:
        memory = HostMemory(1_000_000, 2_000_000, 1_500_000, 3_000_000)
    if volume is None:
        volume = VolumeSpace(5_000_000, 10_000_000, 6_000_000)
    if adapters is None:
        adapters = _adapters()
    if wddm is None:
        wddm = (
            _wddm(adapters[0], dedicated=100_000),
            _wddm(adapters[1], dedicated=20_000),
            _wddm(adapters[2], dedicated=0),
        )
    if nvidia is None:
        nvidia = (_nvidia_memory(adapter=adapters[0]),)
    return HostObservation(
        sequence=sequence,
        collection_start=start,
        collection_end=end,
        pdh_query_timestamp=query,
        pdh_raw_timestamp=raw,
        host_memory=memory,
        volume=volume,
        wddm=wddm,
        nvidia=nvidia,
    )


def _member(
    pid=1000,
    creation=111,
    *,
    working=200_000,
    private=150_000,
    status="ok",
    diagnostic=None,
):
    return MemberObservation(
        pid=pid,
        creation_time=creation,
        working_set_bytes=working,
        private_bytes=private,
        status=status,
        diagnostic=diagnostic,
    )


def _job(
    members=None,
    *,
    status="ok",
    dropped=0,
    active=None,
    total=None,
    terminated=0,
    listed=None,
    peak=400_000,
    limit=1_000_000,
):
    if members is None:
        members = (_member(),)
    if active is None:
        active = len(members)
    if listed is None:
        listed = len(members)
    if total is None:
        total = max(len(members), 1) if members else 1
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
        limit_flags=FLAGS,
    )


def _invocation():
    return _job(
        (_member(1000, 111, working=200_000, private=150_000),),
        peak=400_000,
    )


def _observer():
    return _job(
        (_member(2000, 222, working=100_000, private=80_000),),
        peak=300_000,
    )


def _owner():
    return _member(3000, 333, working=50_000, private=40_000)


def _sample(**overrides):
    values = {
        "kind": "reference",
        "ordinal": 3,
        "manifest_sha256": MANIFEST,
        "slot_sha256": SLOT,
        "sequence": 1,
        "reason": "periodic",
        "classification": "complete",
        "request": None,
        "collection_start": 100.0,
        "collection_end": 101.0,
        "previous_sha256": None,
        "host": _host(),
        "host_failure": None,
        "invocation": _invocation(),
        "invocation_failure": None,
        "observer": _observer(),
        "observer_failure": None,
        "owner": _owner(),
        "owner_failure": None,
    }
    if "host" not in overrides and overrides.get("sequence", 1) != 1:
        values["host"] = _host(sequence=overrides["sequence"])
    values.update(overrides)
    return ResourceSample(**values)


def _expected_nvidia(
    *,
    adapter=None,
    domain=0,
    bus=1,
    device=0,
    total=8_000_000_000,
):
    if adapter is None:
        adapter = _nvidia_adapter()
    return admission.ExpectedNvidia(
        vendor_id=adapter.vendor_id,
        device_id=adapter.device_id,
        subsystem_id=adapter.subsystem_id,
        pci_domain=domain,
        pci_bus=bus,
        pci_device=device,
        luid_high=adapter.luid_high,
        luid_low=adapter.luid_low,
        total_bytes=total,
    )


def _expectation(**overrides):
    values = {
        "kind": "reference",
        "ordinal": 3,
        "manifest_sha256": MANIFEST,
        "slot_sha256": SLOT,
        "sequence": 1,
        "previous_sha256": None,
        "reason": "periodic",
        "request": None,
        "request_time": None,
        "decision_time": 102.0,
        "deadline": 200.0,
        "max_age_s": 10.0,
        "invocation_members": (ProcessIdentity(1000, 111),),
        "invocation_total_processes": 1,
        "invocation_limit_bytes": 1_000_000,
        "observer_members": (ProcessIdentity(2000, 222),),
        "observer_total_processes": 1,
        "observer_limit_bytes": 1_000_000,
        "owner": ProcessIdentity(3000, 333),
        "expected_adapters": _adapters(),
        "expected_nvidia": _expected_nvidia(),
    }
    values.update(overrides)
    return admission.AdmissionExpectation(**values)


def _requirements(**overrides):
    values = {
        "invocation_peak_commit_budget_bytes": 1_000_000,
        "observer_peak_commit_budget_bytes": 1_000_000,
        "aggregate_private_budget_bytes": 500_000,
        "aggregate_working_set_budget_bytes": 500_000,
        "owner_reserve_bytes": 100_000,
        "required_physical_bytes": 200_000,
        "required_commit_bytes": 300_000,
        "memory_headroom_bytes": 100_000,
        "required_storage_bytes": 1_000_000,
        "storage_headroom_bytes": 500_000,
        "required_vram_growth_bytes": 50_000,
        "vram_headroom_bytes": 100_000,
    }
    values.update(overrides)
    return admission.ResourceRequirements(**values)


def _check(sample=None, expectation=None, requirements=None):
    return admission.check_admission(
        _sample() if sample is None else sample,
        expectation=_expectation() if expectation is None else expectation,
        requirements=_requirements() if requirements is None else requirements,
    )


def _assert_fail(code, sample=None, expectation=None, requirements=None):
    result = _check(sample=sample, expectation=expectation, requirements=requirements)
    assert result == admission.AdmissionCheck(False, code)
    assert result.eligible is False


# ---------------------------------------------------------------------------
# Source contract, API, input validation
# ---------------------------------------------------------------------------


def test_source_contract_imports_and_public_surface():
    tree = ast.parse(_SOURCE.read_text(encoding="utf-8"))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add(node.module)
    assert imports == {
        "__future__",
        "dataclasses",
        "math",
        "typing",
        "prism.attribution_job",
        "prism.attribution_resources",
        "prism.attribution_sample",
    }
    assert set(admission.__all__) == {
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
    }
    assert admission.APPLICATION_MEMORY_CEILING_BYTES == 24_000_000_000
    assert admission.VRAM_CEILING_BYTES == 7_000_000_000
    assert admission.EXPERIMENT_STORAGE_CEILING_BYTES == 100_000_000_000
    assert admission.ELIGIBLE == "eligible"
    assert len(admission.FAILURE_CLASSIFICATIONS) == len(
        set(admission.FAILURE_CLASSIFICATIONS)
    )
    assert admission.ELIGIBLE not in admission.FAILURE_CLASSIFICATIONS
    assert len(admission.INPUT_ERROR_CLASSIFICATIONS) == 3


def test_api_has_no_defaults_and_results_are_immutable():
    signature = inspect.signature(admission.check_admission)
    assert list(signature.parameters) == ["sample", "expectation", "requirements"]
    assert signature.parameters["expectation"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["requirements"].kind is inspect.Parameter.KEYWORD_ONLY
    for parameter in signature.parameters.values():
        assert parameter.default is inspect.Parameter.empty
    for cls in (admission.AdmissionExpectation, admission.ResourceRequirements):
        for field in dataclasses.fields(cls):
            assert field.default is dataclasses.MISSING
            assert field.default_factory is dataclasses.MISSING
        cls_signature = inspect.signature(cls)
        assert all(
            parameter.kind is inspect.Parameter.KEYWORD_ONLY
            for parameter in cls_signature.parameters.values()
        )
        assert all(
            parameter.default is inspect.Parameter.empty
            for parameter in cls_signature.parameters.values()
        )
    for field in dataclasses.fields(admission.ExpectedNvidia):
        assert field.default is dataclasses.MISSING
        assert field.default_factory is dataclasses.MISSING

    sample = _sample()
    expectation = _expectation()
    requirements = _requirements()
    result = _check(sample, expectation, requirements)
    assert result == admission.AdmissionCheck(True, "eligible")
    assert result.eligible is True
    assert {field.name for field in dataclasses.fields(result)} == {
        "eligible",
        "classification",
    }
    with pytest.raises(dataclasses.FrozenInstanceError):
        expectation.decision_time = 103.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        requirements.owner_reserve_bytes = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        sample.reason = "gate"
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.eligible = False
    assert _check(sample, expectation, requirements) == result


def test_sample_is_a_verified_0047_record():
    sample = _sample()
    encoded = codec.encode_sample(sample)
    assert len(encoded) <= codec.MAX_SAMPLE_BYTES
    decoded = codec.decode_sample(
        encoded,
        expected_kind=sample.kind,
        expected_ordinal=sample.ordinal,
        expected_manifest_sha256=sample.manifest_sha256,
        expected_slot_sha256=sample.slot_sha256,
        expected_sequence=sample.sequence,
        expected_previous_sha256=sample.previous_sha256,
    )
    assert decoded == sample
    assert _check(decoded) == admission.AdmissionCheck(True, "eligible")


def test_malformed_sample_expectation_and_requirements_types():
    with pytest.raises(admission.AdmissionError) as caught:
        admission.check_admission(
            object(), expectation=_expectation(), requirements=_requirements()
        )
    assert caught.value.classification == "invalid_sample"
    assert str(caught.value) == "admission input error: invalid_sample"
    assert isinstance(caught.value, ValueError)

    with pytest.raises(admission.AdmissionError) as caught:
        admission.check_admission(
            _sample(), expectation={}, requirements=_requirements()
        )
    assert caught.value.classification == "invalid_expectation"

    with pytest.raises(admission.AdmissionError) as caught:
        admission.check_admission(_sample(), expectation=_expectation(), requirements=object())
    assert caught.value.classification == "invalid_requirements"
    assert str(caught.value) == "admission input error: invalid_requirements"

    with pytest.raises(ValueError):
        admission.AdmissionError("not_a_code")


# ---------------------------------------------------------------------------
# Binding, stage and request correlation
# ---------------------------------------------------------------------------


def test_binding_mismatches_include_replayed_sequence_and_previous_digest():
    variants = [
        {"kind": "action"},
        {"ordinal": 4},
        {"manifest_sha256": OTHER_DIGEST},
        {"slot_sha256": OTHER_DIGEST},
        {"sequence": 2, "previous_sha256": PREV},
        {"reason": "prelaunch"},
    ]
    for override in variants:
        _assert_fail("binding_mismatch", expectation=_expectation(**override))

    sample2 = _sample(sequence=2, previous_sha256=PREV)
    expectation2 = _expectation(sequence=2, previous_sha256=PREV)
    assert _check(sample2, expectation2) == admission.AdmissionCheck(True, "eligible")
    _assert_fail(
        "binding_mismatch",
        expectation=_expectation(sequence=2, previous_sha256=OTHER_DIGEST),
        sample=sample2,
    )
    _assert_fail("binding_mismatch", sample=sample2, expectation=_expectation())


def test_stage_reason_request_correlation_rules():
    non_finish_events = ("position", "unit_exit", "worker_start", "worker_ready", "worker_return", "reconstruct", "motion")
    for event in non_finish_events:
        request = RequestCorrelation(77, event)
        expectation = _expectation(
            reason="gate", request=request, request_time=99.5
        )
        sample = _sample(reason="gate", request=request)
        assert _check(sample, expectation) == admission.AdmissionCheck(True, "eligible")

    finish = RequestCorrelation(88, "finish")
    assert _check(
        _sample(reason="finish", request=finish),
        _expectation(reason="finish", request=finish, request_time=99.5),
    ) == admission.AdmissionCheck(True, "eligible")

    release = _sample(reason="suspended_release", request=None)
    assert _check(
        release, _expectation(reason="suspended_release")
    ) == admission.AdmissionCheck(True, "eligible")

    for reason in ("periodic", "drain", "fault", "closeout"):
        expectation = _expectation(reason=reason)
        sample = _sample(reason=reason)
        result = _check(sample, expectation)
        if reason in ("fault", "closeout"):
            assert result == admission.AdmissionCheck(False, "evidence_only")
        else:
            assert result == admission.AdmissionCheck(True, "eligible")


def test_invalid_stage_expectation_rules_raise_typed_error():
    bad = [
        {"reason": "gate", "request": None, "request_time": None},
        {
            "reason": "gate",
            "request": RequestCorrelation(1, "finish"),
            "request_time": 99.5,
        },
        {"reason": "gate", "request": RequestCorrelation(1, "position"), "request_time": None},
        {"reason": "finish", "request": None, "request_time": None},
        {"reason": "finish", "request": RequestCorrelation(1, "position"), "request_time": 99.5},
        {"reason": "finish", "request": RequestCorrelation(1, "finish"), "request_time": None},
        {"reason": "suspended_release", "request": RequestCorrelation(1, "position")},
        {"reason": "periodic", "request": RequestCorrelation(1, "position")},
        {"reason": "periodic", "request_time": 99.5},
        {"reason": "prelaunch", "request_time": 99.5},
        {"reason": "drain", "request": RequestCorrelation(1, "unit_exit")},
        {"reason": "fault", "request": RequestCorrelation(1, "position")},
        {"reason": "closeout", "request_time": 99.5},
    ]
    for override in bad:
        with pytest.raises(admission.AdmissionError) as caught:
            _expectation(**override)
        assert caught.value.classification == "invalid_expectation"


def test_request_mismatches_and_wire_sequence_not_ticket_number():
    request = RequestCorrelation(77, "position")
    expectation = _expectation(reason="gate", request=request, request_time=99.5)
    _assert_fail(
        "request_mismatch",
        sample=_sample(reason="gate", request=None),
        expectation=expectation,
    )
    _assert_fail(
        "request_mismatch",
        sample=_sample(
            reason="gate", request=RequestCorrelation(78, "position")
        ),
        expectation=expectation,
    )
    _assert_fail(
        "request_mismatch",
        sample=_sample(reason="gate", request=RequestCorrelation(77, "motion")),
        expectation=expectation,
    )
    finish = RequestCorrelation(9, "finish")
    _assert_fail(
        "request_mismatch",
        sample=_sample(reason="finish", request=RequestCorrelation(9, "position")),
        expectation=_expectation(reason="finish", request=finish, request_time=99.5),
    )
    _assert_fail(
        "request_mismatch",
        sample=_sample(reason="periodic", request=request),
        expectation=_expectation(reason="periodic"),
    )
    _assert_fail(
        "request_mismatch",
        sample=_sample(reason="suspended_release", request=request),
        expectation=_expectation(reason="suspended_release"),
    )
    assert _check(
        _sample(reason="gate", request=request),
        _expectation(reason="gate", request=request, request_time=99.5, sequence=1),
    ) == admission.AdmissionCheck(True, "eligible")


def test_prelaunch_invocation_absence_and_ordering():
    absent_sample = _sample(
        reason="prelaunch", invocation=None, invocation_failure=None
    )
    expectation = _expectation(
        reason="prelaunch",
        invocation_members=None,
        invocation_total_processes=None,
        invocation_limit_bytes=None,
    )
    assert _check(absent_sample, expectation) == admission.AdmissionCheck(True, "eligible")
    _assert_fail(
        "invocation_mismatch",
        sample=_sample(reason="prelaunch"),
        expectation=expectation,
    )
    _assert_fail(
        "invocation_mismatch",
        sample=absent_sample,
        expectation=_expectation(
            reason="prelaunch",
            invocation_members=(ProcessIdentity(1000, 111),),
        ),
    )
    _assert_fail(
        "invocation_mismatch",
        sample=_sample(invocation=None, invocation_failure=None),
        expectation=_expectation(reason="periodic"),
    )
    with pytest.raises(admission.AdmissionError):
        _expectation(
            reason="periodic",
            invocation_members=None,
            invocation_total_processes=None,
            invocation_limit_bytes=None,
        )
    with pytest.raises(admission.AdmissionError):
        _expectation(
            reason="prelaunch",
            invocation_members=None,
            invocation_total_processes=0,
            invocation_limit_bytes=1_000_000,
        )


def test_drain_permits_expected_empty_invocation_only():
    empty_job = _job(
        (),
        status="ok",
        dropped=0,
        active=0,
        total=2,
        terminated=0,
        listed=0,
        peak=10_000,
        limit=1_000_000,
    )
    sample = _sample(reason="drain", invocation=empty_job)
    expectation = _expectation(
        reason="drain",
        invocation_members=(),
        invocation_total_processes=2,
        invocation_limit_bytes=1_000_000,
    )
    assert _check(sample, expectation) == admission.AdmissionCheck(True, "eligible")
    _assert_fail(
        "process_total_mismatch",
        sample=sample,
        expectation=_expectation(
            reason="drain",
            invocation_members=(),
            invocation_total_processes=1,
            invocation_limit_bytes=1_000_000,
        ),
    )
    with pytest.raises(admission.AdmissionError):
        _expectation(
            reason="periodic",
            invocation_members=(),
            invocation_total_processes=2,
            invocation_limit_bytes=1_000_000,
        )


# ---------------------------------------------------------------------------
# Time ordering, exclusive deadline and exclusive age
# ---------------------------------------------------------------------------


def test_time_ordering_deadline_and_age_boundaries():
    assert _check() == admission.AdmissionCheck(True, "eligible")

    # Exclusive absolute deadline: equality fails, just before passes.
    _assert_fail(
        "deadline_exceeded",
        expectation=_expectation(deadline=102.0),
    )
    assert _check(
        _sample(),
        _expectation(deadline=math.nextafter(102.0, math.inf)),
    ) == admission.AdmissionCheck(True, "eligible")

    # Exclusive max age from collection_start including all latency.
    _assert_fail("sample_too_old", expectation=_expectation(max_age_s=2.0))
    assert _check(
        _sample(),
        _expectation(max_age_s=math.nextafter(2.0, math.inf)),
    ) == admission.AdmissionCheck(True, "eligible")

    # collection_end equal to decision_time is ordered; greater is not.
    assert _check(
        _sample(collection_start=99.0, collection_end=101.0),
        _expectation(decision_time=101.0, max_age_s=2.5),
    ) == admission.AdmissionCheck(True, "eligible")
    _assert_fail(
        "time_order_invalid",
        sample=_sample(collection_start=100.0, collection_end=101.5),
        expectation=_expectation(decision_time=101.0, max_age_s=10.0),
    )

    # Request time may equal collection_start, but not exceed it.
    request = RequestCorrelation(5, "position")
    gate_expectation = _expectation(
        reason="gate", request=request, request_time=100.0
    )
    assert _check(
        _sample(reason="gate", request=request), gate_expectation
    ) == admission.AdmissionCheck(True, "eligible")
    _assert_fail(
        "time_order_invalid",
        sample=_sample(reason="gate", request=request),
        expectation=_expectation(
            reason="gate", request=request, request_time=100.000001
        ),
    )


def test_invalid_time_expectations_rejected():
    for field in ("decision_time", "deadline"):
        for value in (-1.0, float("nan"), float("inf"), float("-inf"), -0.0, 1, True, "1.0"):
            with pytest.raises(admission.AdmissionError) as caught:
                _expectation(**{field: value})
            assert caught.value.classification == "invalid_expectation"
    for value in (0.0, -1.0, float("nan"), float("inf"), -0.0, 1, True):
        with pytest.raises(admission.AdmissionError) as caught:
            _expectation(max_age_s=value)
        assert caught.value.classification == "invalid_expectation"
    request = RequestCorrelation(1, "position")
    for value in (-1.0, float("nan"), float("inf"), -0.0, 1, True):
        with pytest.raises(admission.AdmissionError) as caught:
            _expectation(reason="gate", request=request, request_time=value)
        assert caught.value.classification == "invalid_expectation"


# ---------------------------------------------------------------------------
# Observation completeness and job stability
# ---------------------------------------------------------------------------


def test_partial_and_failed_observations_are_incomplete():
    partial = _sample(
        host=None,
        host_failure="unavailable",
        classification="partial",
    )
    _assert_fail("incomplete_observation", sample=partial)

    failed = ResourceSample(
        kind="reference",
        ordinal=3,
        manifest_sha256=MANIFEST,
        slot_sha256=SLOT,
        sequence=1,
        reason="periodic",
        classification="failed",
        request=None,
        collection_start=100.0,
        collection_end=101.0,
        previous_sha256=None,
        host=None,
        host_failure="timeout",
        invocation=None,
        invocation_failure="timeout",
        observer=None,
        observer_failure="timeout",
        owner=None,
        owner_failure="invalid",
    )
    _assert_fail("incomplete_observation", sample=failed)

    partial_observer = _sample(
        observer=None,
        observer_failure="overflow",
        classification="partial",
    )
    _assert_fail("incomplete_observation", sample=partial_observer)


def test_0047_r1_unstable_and_incomplete_job_readings_are_ineligible():
    # Valid 0047 R1 shape: accounting active=1, later list has two ok members.
    unstable = _job(
        (
            _member(1000, 111, working=200_000, private=150_000),
            _member(1001, 112, working=10_000, private=5_000),
        ),
        status="unstable",
        dropped=0,
        active=1,
        total=2,
        terminated=0,
        listed=2,
        peak=400_000,
    )
    sample = _sample(invocation=unstable)
    codec.encode_sample(sample)
    _assert_fail("job_unstable", sample=sample)

    unstable_listed_gt_total = _job(
        (
            _member(1000, 111, working=200_000, private=150_000),
            _member(1001, 112, working=10_000, private=5_000),
        ),
        status="unstable",
        dropped=0,
        active=1,
        total=1,
        terminated=0,
        listed=2,
        peak=400_000,
    )
    sample2 = _sample(invocation=unstable_listed_gt_total)
    codec.encode_sample(sample2)
    _assert_fail("job_unstable", sample=sample2)

    disappeared = _member(
        1001,
        112,
        working=None,
        private=None,
        status="disappeared",
        diagnostic="process no longer exists",
    )
    incomplete_job = _job(
        (_member(1000, 111, working=200_000, private=150_000), disappeared),
        status="incomplete",
        dropped=1,
        active=1,
        total=2,
        terminated=0,
        listed=2,
        peak=400_000,
    )
    sample3 = _sample(observer=incomplete_job)
    codec.encode_sample(sample3)
    _assert_fail("job_unstable", sample=sample3)

    terminated = _job(
        (_member(1000, 111, working=200_000, private=150_000),),
        status="ok",
        dropped=0,
        active=1,
        total=2,
        terminated=1,
        listed=1,
        peak=400_000,
    )
    sample4 = _sample(invocation=terminated)
    codec.encode_sample(sample4)
    _assert_fail("job_unstable", sample=sample4)


# ---------------------------------------------------------------------------
# Identities, members, totals and job limits
# ---------------------------------------------------------------------------


def test_member_and_owner_identity_checks_and_order_independence():
    expectation = _expectation()
    _assert_fail(
        "member_mismatch",
        sample=_sample(
            invocation=_job(
                (_member(1000, 999, working=200_000, private=150_000),),
                peak=400_000,
            )
        ),
        expectation=expectation,
    )
    extra_observer = _job(
        (
            _member(2000, 222, working=100_000, private=80_000),
            _member(2001, 223, working=1_000, private=500),
        ),
        peak=300_000,
    )
    _assert_fail(
        "member_mismatch", sample=_sample(observer=extra_observer), expectation=expectation
    )
    _assert_fail(
        "owner_mismatch",
        expectation=_expectation(owner=ProcessIdentity(3001, 333)),
    )
    _assert_fail(
        "owner_mismatch",
        expectation=_expectation(owner=ProcessIdentity(3000, 334)),
    )
    disappeared_owner = MemberObservation(
        pid=3000,
        creation_time=None,
        working_set_bytes=None,
        private_bytes=None,
        status="disappeared",
        diagnostic="process no longer exists",
    )
    _assert_fail("owner_mismatch", sample=_sample(owner=disappeared_owner))

    # Observed kernel member order is a set, not a sequence.
    two_members = (
        _member(1000, 111, working=200_000, private=150_000),
        _member(1001, 112, working=50_000, private=40_000),
    )
    reversed_job = _job(tuple(reversed(two_members)), peak=400_000)
    expectation_two = _expectation(
        invocation_members=(ProcessIdentity(1000, 111), ProcessIdentity(1001, 112)),
        invocation_total_processes=2,
    )
    assert _check(
        _sample(invocation=reversed_job), expectation_two
    ) == admission.AdmissionCheck(True, "eligible")


def test_duplicate_identities_across_jobs_and_owner():
    duplicate_observer = _job(
        (_member(1000, 222, working=100_000, private=80_000),),
        peak=300_000,
    )
    _assert_fail("duplicate_identity", sample=_sample(observer=duplicate_observer))

    duplicate_owner = _member(1000, 333, working=50_000, private=40_000)
    _assert_fail("duplicate_identity", sample=_sample(owner=duplicate_owner))


def test_invalid_expected_identities_rejected():
    with pytest.raises(admission.AdmissionError) as caught:
        _expectation(
            invocation_members=(ProcessIdentity(1000, 111), ProcessIdentity(1000, 112))
        )
    assert caught.value.classification == "invalid_expectation"
    with pytest.raises(admission.AdmissionError):
        _expectation(
            invocation_members=(ProcessIdentity(2000, 222),)
        )
    with pytest.raises(admission.AdmissionError):
        _expectation(observer_members=())
    with pytest.raises(admission.AdmissionError):
        _expectation(owner=ProcessIdentity(2000, 222))
    with pytest.raises(admission.AdmissionError):
        _expectation(
            invocation_members=tuple(
                ProcessIdentity(1000 + index, 100) for index in range(17)
            )
        )
    with pytest.raises(admission.AdmissionError):
        _expectation(owner=(3000, 333))
    with pytest.raises(admission.AdmissionError):
        _expectation(observer_members=[ProcessIdentity(2000, 222)])


def test_process_totals_and_job_limits():
    bigger_total = _job(
        (_member(1000, 111, working=200_000, private=150_000),),
        total=2,
        peak=400_000,
    )
    _assert_fail("process_total_mismatch", sample=_sample(invocation=bigger_total))
    _assert_fail(
        "process_total_mismatch",
        sample=_sample(
            observer=_job(
                (_member(2000, 222, working=100_000, private=80_000),),
                total=2,
                peak=300_000,
            )
        ),
    )
    _assert_fail(
        "job_limit_mismatch",
        sample=_sample(
            invocation=_job(
                (_member(1000, 111, working=200_000, private=150_000),),
                peak=400_000,
                limit=999_999,
            )
        ),
    )
    _assert_fail(
        "job_limit_mismatch",
        sample=_sample(
            observer=_job(
                (_member(2000, 222, working=100_000, private=80_000),),
                peak=300_000,
                limit=999_999,
            )
        ),
    )
    _assert_fail(
        "job_limit_mismatch",
        expectation=_expectation(observer_limit_bytes=1_000_001),
    )


def test_configured_job_limit_sum_plus_owner_reserve_ceiling():
    invocation_limit = 10_000_000_000
    observer_limit = 13_899_999_000
    reserve = admission.APPLICATION_MEMORY_CEILING_BYTES - invocation_limit - observer_limit
    assert reserve == 100_001_000
    expectation = _expectation(
        invocation_limit_bytes=invocation_limit,
        observer_limit_bytes=observer_limit,
    )
    requirements = _requirements(owner_reserve_bytes=reserve)
    sample = _sample(
        invocation=_job(
            (_member(1000, 111, working=200_000, private=150_000),),
            peak=400_000,
            limit=invocation_limit,
        ),
        observer=_job(
            (_member(2000, 222, working=100_000, private=80_000),),
            peak=300_000,
            limit=observer_limit,
        ),
    )
    assert _check(sample, expectation, requirements) == admission.AdmissionCheck(
        True, "eligible"
    )
    with pytest.raises(admission.AdmissionError) as caught:
        _check(
            sample,
            expectation,
            _requirements(owner_reserve_bytes=reserve + 1),
        )
    assert caught.value.classification == "invalid_requirements"

    # Prelaunch omission sums only the configured observer limit.
    prelaunch = _expectation(
        reason="prelaunch",
        invocation_members=None,
        invocation_total_processes=None,
        invocation_limit_bytes=None,
        observer_limit_bytes=23_900_000_000,
    )
    prelaunch_sample = _sample(
        reason="prelaunch",
        invocation=None,
        invocation_failure=None,
        observer=_job(
            (_member(2000, 222, working=100_000, private=80_000),),
            peak=300_000,
            limit=23_900_000_000,
        ),
    )
    assert _check(
        prelaunch_sample,
        prelaunch,
        _requirements(owner_reserve_bytes=100_000_000),
    ) == admission.AdmissionCheck(True, "eligible")
    with pytest.raises(admission.AdmissionError):
        _check(
            prelaunch_sample,
            prelaunch,
            _requirements(owner_reserve_bytes=100_000_001),
        )


# ---------------------------------------------------------------------------
# RAM/owner budgets, host availability and disk
# ---------------------------------------------------------------------------


def test_memory_budget_exact_fit_and_one_over_separately():
    # Peak commits.
    assert _check(
        requirements=_requirements(invocation_peak_commit_budget_bytes=400_000)
    ) == admission.AdmissionCheck(True, "eligible")
    _assert_fail(
        "commit_budget_exceeded",
        requirements=_requirements(invocation_peak_commit_budget_bytes=399_999),
    )
    assert _check(
        requirements=_requirements(observer_peak_commit_budget_bytes=300_000)
    ) == admission.AdmissionCheck(True, "eligible")
    _assert_fail(
        "commit_budget_exceeded",
        requirements=_requirements(observer_peak_commit_budget_bytes=299_999),
    )

    # Aggregate sampled private and working set across both live jobs.
    assert _check(
        requirements=_requirements(aggregate_private_budget_bytes=230_000)
    ) == admission.AdmissionCheck(True, "eligible")
    _assert_fail(
        "aggregate_private_exceeded",
        requirements=_requirements(aggregate_private_budget_bytes=229_999),
    )
    assert _check(
        requirements=_requirements(aggregate_working_set_budget_bytes=300_000)
    ) == admission.AdmissionCheck(True, "eligible")
    _assert_fail(
        "aggregate_working_set_exceeded",
        requirements=_requirements(aggregate_working_set_budget_bytes=299_999),
    )

    # Owner private and working set each against reserve, never summed.
    assert _check(
        requirements=_requirements(owner_reserve_bytes=50_000)
    ) == admission.AdmissionCheck(True, "eligible")
    _assert_fail(
        "owner_reserve_exceeded",
        requirements=_requirements(owner_reserve_bytes=49_999),
    )
    owner_private_heavy = _member(3000, 333, working=50_000, private=70_000)
    assert _check(
        _sample(owner=owner_private_heavy),
        requirements=_requirements(owner_reserve_bytes=70_000),
    ) == admission.AdmissionCheck(True, "eligible")
    _assert_fail(
        "owner_reserve_exceeded",
        sample=_sample(owner=owner_private_heavy),
        requirements=_requirements(owner_reserve_bytes=69_999),
    )

    # Owner is excluded from aggregate job private/working budgets.
    huge_owner = _member(3000, 333, working=5_000_000, private=5_000_000)
    assert _check(
        _sample(owner=huge_owner),
        requirements=_requirements(
            owner_reserve_bytes=5_000_000,
            aggregate_private_budget_bytes=230_000,
            aggregate_working_set_budget_bytes=300_000,
        ),
    ) == admission.AdmissionCheck(True, "eligible")

    # Peak commit, private and working set are not added together.
    assert _check(
        requirements=_requirements(
            invocation_peak_commit_budget_bytes=400_000,
            observer_peak_commit_budget_bytes=300_000,
            aggregate_private_budget_bytes=230_000,
            aggregate_working_set_budget_bytes=300_000,
            owner_reserve_bytes=50_000,
        )
    ) == admission.AdmissionCheck(True, "eligible")


def test_requirements_validation_and_impossible_budgets():
    positive_fields = (
        "invocation_peak_commit_budget_bytes",
        "observer_peak_commit_budget_bytes",
        "aggregate_private_budget_bytes",
        "aggregate_working_set_budget_bytes",
        "owner_reserve_bytes",
        "memory_headroom_bytes",
        "storage_headroom_bytes",
        "vram_headroom_bytes",
    )
    for name in positive_fields:
        for value in (0, -1, True, 1.5, "1"):
            with pytest.raises(admission.AdmissionError) as caught:
                _requirements(**{name: value})
            assert caught.value.classification == "invalid_requirements"

    nonnegative_fields = (
        "required_physical_bytes",
        "required_commit_bytes",
        "required_storage_bytes",
        "required_vram_growth_bytes",
    )
    for name in nonnegative_fields:
        for value in (-1, True, 1.5, "1"):
            with pytest.raises(admission.AdmissionError) as caught:
                _requirements(**{name: value})
            assert caught.value.classification == "invalid_requirements"
        zero = _requirements(**{name: 0})
        assert getattr(zero, name) == 0

    with pytest.raises(admission.AdmissionError) as caught:
        _requirements(required_storage_bytes=admission.EXPERIMENT_STORAGE_CEILING_BYTES + 1)
    assert caught.value.classification == "invalid_requirements"
    assert _requirements(
        required_vram_growth_bytes=admission.VRAM_CEILING_BYTES
    ).required_vram_growth_bytes == admission.VRAM_CEILING_BYTES
    with pytest.raises(admission.AdmissionError):
        _requirements(required_vram_growth_bytes=admission.VRAM_CEILING_BYTES + 1)
    with pytest.raises(admission.AdmissionError):
        _requirements(owner_reserve_bytes=admission.APPLICATION_MEMORY_CEILING_BYTES + 1)
    ceiling_reserve = _requirements(
        owner_reserve_bytes=admission.APPLICATION_MEMORY_CEILING_BYTES
    )
    with pytest.raises(admission.AdmissionError) as caught:
        _check(requirements=ceiling_reserve)
    assert caught.value.classification == "invalid_requirements"
    for name in (
        "invocation_peak_commit_budget_bytes",
        "observer_peak_commit_budget_bytes",
        "aggregate_private_budget_bytes",
        "aggregate_working_set_budget_bytes",
    ):
        exact = _requirements(**{name: admission.APPLICATION_MEMORY_CEILING_BYTES})
        assert getattr(exact, name) == admission.APPLICATION_MEMORY_CEILING_BYTES
        assert _check(requirements=exact).eligible is True
        over = _requirements(**{name: admission.APPLICATION_MEMORY_CEILING_BYTES + 1})
        with pytest.raises(admission.AdmissionError) as caught:
            _check(requirements=over)
        assert caught.value.classification == "invalid_requirements"
    with pytest.raises(admission.AdmissionError):
        _requirements(required_physical_bytes=MAX_U64, memory_headroom_bytes=1)
    with pytest.raises(admission.AdmissionError):
        _requirements(required_commit_bytes=MAX_U64, memory_headroom_bytes=1)
    with pytest.raises(admission.AdmissionError):
        _requirements(
            required_storage_bytes=admission.EXPERIMENT_STORAGE_CEILING_BYTES,
            storage_headroom_bytes=MAX_U64,
        )
    with pytest.raises(admission.AdmissionError):
        _requirements(required_vram_growth_bytes=1, vram_headroom_bytes=MAX_U64)

    class IntLike(int):
        pass

    with pytest.raises(admission.AdmissionError):
        _requirements(owner_reserve_bytes=IntLike(100_000))
    with pytest.raises(TypeError):
        admission.ResourceRequirements(owner_reserve_bytes=100_000)


def test_host_memory_and_disk_exact_fit_and_one_over():
    # Physical availability.
    assert _check(
        requirements=_requirements(required_physical_bytes=900_000)
    ) == admission.AdmissionCheck(True, "eligible")
    _assert_fail(
        "host_memory_insufficient",
        requirements=_requirements(required_physical_bytes=900_001),
    )
    # Commit availability separately.
    assert _check(
        requirements=_requirements(required_commit_bytes=1_400_000)
    ) == admission.AdmissionCheck(True, "eligible")
    _assert_fail(
        "host_memory_insufficient",
        requirements=_requirements(required_commit_bytes=1_400_001),
    )
    # E: available_to_caller separately.
    assert _check(
        requirements=_requirements(
            required_storage_bytes=4_500_000, storage_headroom_bytes=500_000
        )
    ) == admission.AdmissionCheck(True, "eligible")
    _assert_fail(
        "disk_insufficient",
        requirements=_requirements(
            required_storage_bytes=4_500_001, storage_headroom_bytes=500_000
        ),
    )
    # E: free separately, with available_to_caller comfortably high.
    volume = VolumeSpace(10_000_000, 20_000_000, 5_000_000)
    sample = _sample(host=_host(volume=volume))
    assert _check(
        sample,
        requirements=_requirements(
            required_storage_bytes=4_500_000, storage_headroom_bytes=500_000
        ),
    ) == admission.AdmissionCheck(True, "eligible")
    _assert_fail(
        "disk_insufficient",
        sample=sample,
        requirements=_requirements(
            required_storage_bytes=4_500_001, storage_headroom_bytes=500_000
        ),
    )
    # Available_to_caller failure with free still sufficient.
    volume_low_avail = VolumeSpace(1_000_000, 20_000_000, 19_000_000)
    _assert_fail(
        "disk_insufficient",
        sample=_sample(host=_host(volume=volume_low_avail)),
    )
    # Requested storage cap exact and one over.
    huge_volume = VolumeSpace(100_000_000_001, 200_000_000_001, 100_000_000_001)
    huge_sample = _sample(host=_host(volume=huge_volume))
    assert _check(
        huge_sample,
        requirements=_requirements(
            required_storage_bytes=admission.EXPERIMENT_STORAGE_CEILING_BYTES,
            storage_headroom_bytes=1,
        ),
    ) == admission.AdmissionCheck(True, "eligible")
    with pytest.raises(admission.AdmissionError) as caught:
        _requirements(
            required_storage_bytes=admission.EXPERIMENT_STORAGE_CEILING_BYTES + 1,
            storage_headroom_bytes=1,
        )
    assert caught.value.classification == "invalid_requirements"


# ---------------------------------------------------------------------------
# GPU inventory, identity, cap and headroom checks
# ---------------------------------------------------------------------------


def test_adapter_inventory_and_nvidia_identity_mismatches():
    expectation = _expectation()
    # Excluding one adapter, changing a static field, or changing order.
    with pytest.raises(admission.AdmissionError):
        _expectation(expected_adapters=_adapters()[1:])
    _assert_fail(
        "adapter_inventory_mismatch",
        expectation=_expectation(
            expected_adapters=(_nvidia_adapter(), _intel_adapter())
        ),
    )
    changed_intel = _adapter(
        0x200,
        vendor=0x8086,
        device=0xA7A0,
        subsystem=0x1234,
        revision=9,
        video=0,
        system=0,
        shared=128_000_000,
    )
    _assert_fail(
        "adapter_inventory_mismatch",
        expectation=_expectation(
            expected_adapters=(_nvidia_adapter(), changed_intel, _software_adapter())
        ),
    )
    # Variable NVML usage is excluded from identity/capacity comparison.
    variable_usage = _nvidia_memory(reserved=100_000, used=200_000)
    sample = _sample(host=_host(nvidia=(variable_usage,)))
    assert _check(sample, expectation) == admission.AdmissionCheck(True, "eligible")
    # Capacity or identity changes still fail.
    for nvidia, override in [
        (_nvidia_memory(total=8_000_000_001), {}),
        (_nvidia_memory(bus=2), {}),
        (_nvidia_memory(device=9), {}),
        (_nvidia_memory(), {"expected_nvidia": _expected_nvidia(total=8_000_000_001)}),
        (_nvidia_memory(), {"expected_nvidia": _expected_nvidia(bus=2)}),
        (_nvidia_memory(), {"expected_nvidia": _expected_nvidia(domain=1)}),
    ]:
        _assert_fail(
            "nvidia_mismatch",
            sample=_sample(host=_host(nvidia=(nvidia,))),
            expectation=_expectation(**override),
        )


def test_wddm_and_nvidia_vram_caps_are_separate_not_added():
    growth = 50_000
    exact_wddm_dedicated = admission.VRAM_CEILING_BYTES - growth
    wddm = (
        _wddm(_nvidia_adapter(), dedicated=6_000_000_000),
        _wddm(_intel_adapter(), dedicated=999_950_000),
        _wddm(_software_adapter(), dedicated=0),
    )
    sample = _sample(host=_host(wddm=wddm))
    assert _check(
        sample,
        requirements=_requirements(required_vram_growth_bytes=growth),
    ) == admission.AdmissionCheck(True, "eligible")
    wddm_over = (
        _wddm(_nvidia_adapter(), dedicated=6_000_000_001),
        _wddm(_intel_adapter(), dedicated=999_950_000),
        _wddm(_software_adapter(), dedicated=0),
    )
    _assert_fail(
        "wddm_vram_exceeded",
        sample=_sample(host=_host(wddm=wddm_over)),
        requirements=_requirements(required_vram_growth_bytes=growth),
    )

    # WDDM shared and committed readings do not enter aggregate dedicated use.
    noisy_shared = (
        _wddm(_nvidia_adapter(), dedicated=100_000, shared=6_000_000_000, committed=6_000_000_000),
        _wddm(_intel_adapter(), dedicated=20_000, shared=6_000_000_000, committed=6_000_000_000),
        _wddm(_software_adapter(), dedicated=0, shared=6_000_000_000, committed=6_000_000_000),
    )
    assert _check(
        _sample(host=_host(wddm=noisy_shared)),
        requirements=_requirements(required_vram_growth_bytes=growth),
    ) == admission.AdmissionCheck(True, "eligible")

    # NVIDIA used + reserved + growth exact cap and one over, separate from WDDM.
    used_reserved = admission.VRAM_CEILING_BYTES - growth
    nvidia_exact = _nvidia_memory(
        total=10_000_000_000,
        used=4_000_000_000,
        reserved=used_reserved - 4_000_000_000,
        free=10_000_000_000 - used_reserved,
    )
    assert _check(
        _sample(host=_host(nvidia=(nvidia_exact,))),
        _expectation(expected_nvidia=_expected_nvidia(total=10_000_000_000)),
        _requirements(required_vram_growth_bytes=growth),
    ) == admission.AdmissionCheck(True, "eligible")
    nvidia_over = _nvidia_memory(
        total=10_000_000_000,
        used=4_000_000_000,
        reserved=used_reserved - 4_000_000_000 + 1,
        free=10_000_000_000 - used_reserved - 1,
    )
    _assert_fail(
        "nvidia_vram_exceeded",
        sample=_sample(host=_host(nvidia=(nvidia_over,))),
        expectation=_expectation(expected_nvidia=_expected_nvidia(total=10_000_000_000)),
        requirements=_requirements(required_vram_growth_bytes=growth),
    )

    # Both overlapping provider scopes may each sit at the 7e9 cap simultaneously.
    both_high = _nvidia_memory(
        total=20_000_000_000,
        used=4_000_000_000,
        reserved=used_reserved - 4_000_000_000,
        free=20_000_000_000 - used_reserved,
    )
    wddm_high = (
        _wddm(_nvidia_adapter(), dedicated=6_000_000_000),
        _wddm(_intel_adapter(), dedicated=999_950_000),
        _wddm(_software_adapter(), dedicated=0),
    )
    assert _check(
        _sample(host=_host(wddm=wddm_high, nvidia=(both_high,))),
        _expectation(expected_nvidia=_expected_nvidia(total=20_000_000_000)),
        _requirements(required_vram_growth_bytes=growth),
    ) == admission.AdmissionCheck(True, "eligible")

    # NVIDIA free against growth plus positive headroom.
    free_exact = _nvidia_memory(
        total=1_000_000, used=400_000, reserved=450_000, free=150_000
    )
    assert _check(
        _sample(host=_host(nvidia=(free_exact,))),
        _expectation(expected_nvidia=_expected_nvidia(total=1_000_000)),
        _requirements(required_vram_growth_bytes=50_000, vram_headroom_bytes=100_000),
    ) == admission.AdmissionCheck(True, "eligible")
    free_short = _nvidia_memory(
        total=1_000_000, used=400_000, reserved=450_001, free=149_999
    )
    _assert_fail(
        "nvidia_free_insufficient",
        sample=_sample(host=_host(nvidia=(free_short,))),
        expectation=_expectation(expected_nvidia=_expected_nvidia(total=1_000_000)),
        requirements=_requirements(required_vram_growth_bytes=50_000, vram_headroom_bytes=100_000),
    )


def test_gpu_expectation_validation_boundaries():
    with pytest.raises(admission.AdmissionError):
        _expectation(expected_adapters=())
    with pytest.raises(admission.AdmissionError):
        _expectation(expected_adapters=list(_adapters()))
    with pytest.raises(admission.AdmissionError):
        _expectation(expected_adapters=(_intel_adapter(), _nvidia_adapter(), _software_adapter()))  # unsorted LUID
    with pytest.raises(admission.AdmissionError):
        _expectation(expected_adapters=(_nvidia_adapter(), _nvidia_adapter()))
    with pytest.raises(admission.AdmissionError):
        _expectation(expected_adapters=(_intel_adapter(), _software_adapter()))
    bad_flags = _adapter(0x400, vendor=0x1414, device=0x1, subsystem=0x1, flags=1, video=0, system=0, shared=0)
    with pytest.raises(admission.AdmissionError):
        _expectation(
            expected_adapters=(_nvidia_adapter(), _intel_adapter(), bad_flags)
        )
    bad_nvidia_flags = _adapter(0x100, flags=2)
    with pytest.raises(admission.AdmissionError):
        _expectation(
            expected_adapters=(bad_nvidia_flags, _intel_adapter(), _software_adapter())
        )
    with pytest.raises(admission.AdmissionError):
        _expectation(expected_nvidia=_expected_nvidia(adapter=_nvidia_adapter(), total=0))
    with pytest.raises(admission.AdmissionError):
        _expectation(expected_nvidia=_expected_nvidia(adapter=_intel_adapter()))
    with pytest.raises(admission.AdmissionError):
        _expectation(expected_nvidia=object())
    with pytest.raises(admission.AdmissionError):
        admission.ExpectedNvidia(
            vendor_id=True,
            device_id=1,
            subsystem_id=1,
            pci_domain=0,
            pci_bus=1,
            pci_device=0,
            luid_high=0,
            luid_low=1,
            total_bytes=1,
        )


# ---------------------------------------------------------------------------
# Evidence-only reasons, malformed fields and fixed error messages
# ---------------------------------------------------------------------------


def test_fault_and_closeout_are_never_eligible():
    for reason in ("fault", "closeout"):
        sample = _sample(reason=reason)
        result = _check(sample, _expectation(reason=reason))
        assert result == admission.AdmissionCheck(False, "evidence_only")
        assert result.eligible is False


def test_expectation_field_validation_rejects_malformed_values():
    class IntLike(int):
        pass

    bad = [
        {"kind": "unknown"},
        {"kind": 1},
        {"ordinal": True},
        {"ordinal": 64},
        {"ordinal": -1},
        {"manifest_sha256": "A" * 64},
        {"manifest_sha256": "a" * 63},
        {"slot_sha256": 123},
        {"sequence": 0},
        {"sequence": 49_153},
        {"sequence": True},
        {"previous_sha256": OTHER_DIGEST},
        {"reason": "unknown"},
        {"invocation_members": "bad"},
        {"invocation_total_processes": None},
        {"invocation_limit_bytes": None},
        {"invocation_total_processes": True},
        {"invocation_limit_bytes": 0},
        {"observer_total_processes": True},
        {"observer_total_processes": 0},
        {"observer_limit_bytes": 0},
        {"owner": object()},
        {"decision_time": 102},
        {"deadline": 200},
        {"max_age_s": 10},
    ]
    # observer_total_processes=0 is impossible with one live observer member.
    for override in bad:
        with pytest.raises(admission.AdmissionError) as caught:
            _expectation(**override)
        assert caught.value.classification == "invalid_expectation"
        assert str(caught.value) == "admission input error: invalid_expectation"

    # Action ordinals allow 127, reference ordinals stop at 63.
    action = _expectation(kind="action", ordinal=127)
    assert action.ordinal == 127
    with pytest.raises(admission.AdmissionError):
        _expectation(kind="action", ordinal=128)
    with pytest.raises(admission.AdmissionError):
        _expectation(ordinal=IntLike(3))
    with pytest.raises(admission.AdmissionError):
        _expectation(sequence=2, previous_sha256=None)
    with pytest.raises(admission.AdmissionError):
        _expectation(invocation_limit_bytes=MAX_I64 + 1)
    with pytest.raises(admission.AdmissionError):
        _expectation(owner=ProcessIdentity(0, 333))
    with pytest.raises(admission.AdmissionError):
        _expectation(owner=ProcessIdentity(999, 0))
    with pytest.raises(admission.AdmissionError):
        _expectation(reason="gate", request=("position", 1), request_time=99.5)

# ---------------------------------------------------------------------------
# Revision 1 regressions: non-negotiable job and application ceilings
# ---------------------------------------------------------------------------


def test_observed_job_peaks_are_bounded_by_job_limit_and_budget():
    for role in ("invocation", "observer"):
        job = getattr(_sample(), role)
        limit = job.job_memory_limit_bytes
        budget_field = role + "_peak_commit_budget_bytes"
        for peak, budget, code in (
            (limit, limit, None),
            (limit + 1, limit + 1, "commit_budget_exceeded"),
            (limit + 1, limit, "commit_budget_exceeded"),
            (limit, limit + 1, None),
            (limit - 1, limit - 1, None),
            (limit - 1, limit - 2, "commit_budget_exceeded"),
        ):
            sample = _sample(
                **{
                    role: dataclasses.replace(
                        job, peak_job_commit_bytes=peak
                    )
                }
            )
            codec.encode_sample(sample)
            expectation = _expectation(**{role + "_limit_bytes": limit})
            requirements = _requirements(**{budget_field: max(budget, 1)})
            if code is None:
                assert _check(sample, expectation, requirements) == (
                    admission.AdmissionCheck(True, "eligible")
                )
            else:
                _assert_fail(code, sample, expectation, requirements)


def _envelope_fixture(*, private_values, working_values):
    invocation_limit = 400_000
    observer_limit = 300_000
    reserve = (
        admission.APPLICATION_MEMORY_CEILING_BYTES
        - invocation_limit
        - observer_limit
    )
    invocation_member = _member(
        1000,
        111,
        working=working_values[0],
        private=private_values[0],
    )
    observer_member = _member(
        2000,
        222,
        working=working_values[1],
        private=private_values[1],
    )
    sample = _sample(
        invocation=_job(
            (invocation_member,), peak=400_000, limit=invocation_limit
        ),
        observer=_job(
            (observer_member,), peak=300_000, limit=observer_limit
        ),
    )
    expectation = _expectation(
        invocation_limit_bytes=invocation_limit,
        observer_limit_bytes=observer_limit,
    )
    requirements = _requirements(
        owner_reserve_bytes=reserve,
        aggregate_private_budget_bytes=1_000_000,
        aggregate_working_set_budget_bytes=1_000_000,
    )
    assert (
        invocation_limit + observer_limit + reserve
        == admission.APPLICATION_MEMORY_CEILING_BYTES
    )
    assert admission.APPLICATION_MEMORY_CEILING_BYTES - reserve == 700_000
    return sample, expectation, requirements


def test_application_ceiling_minus_owner_reserve_bounds_each_aggregate():
    sample, expectation, requirements = _envelope_fixture(
        private_values=(400_000, 300_000),
        working_values=(1_000, 1_000),
    )
    codec.encode_sample(sample)
    assert _check(sample, expectation, requirements) == admission.AdmissionCheck(
        True, "eligible"
    )
    over_private = dataclasses.replace(
        sample.invocation.members[0], private_bytes=400_001
    )
    over_sample = dataclasses.replace(
        sample,
        invocation=dataclasses.replace(
            sample.invocation, members=(over_private,)
        ),
    )
    codec.encode_sample(over_sample)
    _assert_fail(
        "aggregate_private_exceeded",
        over_sample,
        expectation,
        requirements,
    )
    bigger_budget = dataclasses.replace(
        requirements,
        aggregate_private_budget_bytes=admission.APPLICATION_MEMORY_CEILING_BYTES,
    )
    _assert_fail(
        "aggregate_private_exceeded",
        over_sample,
        expectation,
        bigger_budget,
    )

    sample, expectation, requirements = _envelope_fixture(
        private_values=(1_000, 1_000),
        working_values=(400_000, 300_000),
    )
    codec.encode_sample(sample)
    assert _check(sample, expectation, requirements) == admission.AdmissionCheck(
        True, "eligible"
    )
    over_working = dataclasses.replace(
        sample.observer.members[0], working_set_bytes=300_001
    )
    over_sample = dataclasses.replace(
        sample,
        observer=dataclasses.replace(
            sample.observer, members=(over_working,)
        ),
    )
    codec.encode_sample(over_sample)
    _assert_fail(
        "aggregate_working_set_exceeded",
        over_sample,
        expectation,
        requirements,
    )
    bigger_budget = dataclasses.replace(
        requirements,
        aggregate_working_set_budget_bytes=admission.APPLICATION_MEMORY_CEILING_BYTES,
    )
    _assert_fail(
        "aggregate_working_set_exceeded",
        over_sample,
        expectation,
        bigger_budget,
    )


def test_owner_reserve_bounds_owner_measures_and_aggregate_envelope():
    owner_private_equal = _member(3000, 333, working=49_999, private=50_000)
    owner_working_equal = _member(3000, 333, working=50_000, private=49_999)
    assert _check(
        _sample(owner=owner_private_equal),
        requirements=_requirements(owner_reserve_bytes=50_000),
    ) == admission.AdmissionCheck(True, "eligible")
    assert _check(
        _sample(owner=owner_working_equal),
        requirements=_requirements(owner_reserve_bytes=50_000),
    ) == admission.AdmissionCheck(True, "eligible")
    owner_private_over = _member(3000, 333, working=1, private=50_001)
    _assert_fail(
        "owner_reserve_exceeded",
        sample=_sample(owner=owner_private_over),
        requirements=_requirements(owner_reserve_bytes=50_000),
    )
    owner_working_over = _member(3000, 333, working=50_001, private=1)
    _assert_fail(
        "owner_reserve_exceeded",
        sample=_sample(owner=owner_working_over),
        requirements=_requirements(owner_reserve_bytes=50_000),
    )

    sample, expectation, requirements = _envelope_fixture(
        private_values=(400_000, 300_000),
        working_values=(400_000, 300_000),
    )
    reserve = requirements.owner_reserve_bytes
    assert reserve == 23_999_300_000
    codec.encode_sample(sample)
    assert _check(sample, expectation, requirements) == admission.AdmissionCheck(
        True, "eligible"
    )
    with pytest.raises(admission.AdmissionError) as caught:
        _check(
            sample,
            expectation,
            dataclasses.replace(
                requirements, owner_reserve_bytes=reserve + 1
            ),
        )
    assert caught.value.classification == "invalid_requirements"

    for field, code in (
        ("private_bytes", "aggregate_private_exceeded"),
        ("working_set_bytes", "aggregate_working_set_exceeded"),
    ):
        changed_member = dataclasses.replace(
            sample.invocation.members[0], **{field: 400_001}
        )
        changed_job = dataclasses.replace(
            sample.invocation, members=(changed_member,)
        )
        changed_sample = dataclasses.replace(
            sample, invocation=changed_job
        )
        codec.encode_sample(changed_sample)
        _assert_fail(code, changed_sample, expectation, requirements)
        # Lowering owner reserve by one opens one more byte of envelope; the
        # same observation then meets the capacity limits.
        assert _check(
            changed_sample,
            expectation,
            dataclasses.replace(
                requirements, owner_reserve_bytes=reserve - 1
            ),
        ) == admission.AdmissionCheck(True, "eligible")
