"""PRISM-TASK-0047 focused synthetic tests for the offline resource sample codec.

No hardware, processes, files, experiments or model inputs. All records are built
from synthetic immutable observation values and local byte framing.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import struct
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from prism import attribution_sample as codec
from prism.attribution_job import JobSample, MemberObservation
from prism.attribution_resources import (
    GpuAdapter,
    HostMemory,
    HostObservation,
    NvidiaMemory,
    VolumeSpace,
    WddmReading,
)

_SOURCE = Path(codec.__file__).resolve()
_MAX_U32 = 0xFFFFFFFF
_MAX_U64 = 0xFFFFFFFFFFFFFFFF
_MAX_I64 = 0x7FFFFFFFFFFFFFFF
_FLAGS = 0x2200
_DISAPPEARED_DIAGNOSTICS = (
    "root process exited before observation",
    "root process exited during resource query",
    "process no longer exists",
    "process exited during identity query",
    "process exited before observation",
    "process exited during resource query",
)


# ---------------------------------------------------------------------------
# Synthetic observation builders
# ---------------------------------------------------------------------------


def _adapter(
    luid_low=0x100,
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


def _nvidia_adapter(luid_low=0x100):
    return _adapter(luid_low)


def _other_adapter(luid_low=0x200, *, flags=0):
    return _adapter(
        luid_low,
        vendor=0x8086 if flags == 0 else 0x1414,
        device=0x1111 if flags == 0 else 0x008C,
        subsystem=0x1234,
        revision=1,
        flags=flags,
        video=0,
        system=0,
        shared=128_000_000,
    )


def _max_adapters():
    return (
        _adapter(
            0x100,
            revision=_MAX_U32,
            video=_MAX_U64,
            system=_MAX_U64,
            shared=_MAX_U64,
        ),
        _adapter(
            0x200,
            vendor=_MAX_U32,
            device=_MAX_U32,
            subsystem=_MAX_U32,
            revision=_MAX_U32,
            video=_MAX_U64,
            system=_MAX_U64,
            shared=_MAX_U64,
        ),
        _adapter(
            0x300,
            vendor=0x1414,
            device=_MAX_U32,
            subsystem=_MAX_U32,
            revision=_MAX_U32,
            flags=2,
            video=_MAX_U64,
            system=_MAX_U64,
            shared=_MAX_U64,
        ),
        _adapter(
            _MAX_U32,
            luid_high=_MAX_U32,
            vendor=_MAX_U32,
            device=_MAX_U32,
            subsystem=_MAX_U32,
            revision=_MAX_U32,
            video=_MAX_U64,
            system=_MAX_U64,
            shared=_MAX_U64,
        ),
    )


def _wddm(adapter, *, dedicated=111, shared=222, committed=333):
    return WddmReading(
        adapter=adapter,
        dedicated_usage_bytes=dedicated,
        shared_usage_bytes=shared,
        total_committed_bytes=committed,
    )


def _nvidia(
    adapter,
    *,
    vendor=None,
    device=None,
    subsystem=None,
    domain=0,
    bus=1,
    pci_device=2,
    luid_high=None,
    luid_low=None,
    total=1_000,
    reserved=100,
    free=400,
    used=500,
):
    return NvidiaMemory(
        vendor_id=adapter.vendor_id if vendor is None else vendor,
        device_id=adapter.device_id if device is None else device,
        subsystem_id=adapter.subsystem_id if subsystem is None else subsystem,
        pci_domain=domain,
        pci_bus=bus,
        pci_device=pci_device,
        luid_high=adapter.luid_high if luid_high is None else luid_high,
        luid_low=adapter.luid_low if luid_low is None else luid_low,
        total_bytes=total,
        reserved_bytes=reserved,
        free_bytes=free,
        used_bytes=used,
    )


def _host(
    sequence=1,
    *,
    start=1.5,
    end=2.5,
    query=700,
    raw=700,
    memory=None,
    volume=None,
    readings=None,
    nvidia=None,
):
    if readings is None:
        adapter = _nvidia_adapter()
        other = _other_adapter()
        readings = (_wddm(adapter), _wddm(other, dedicated=5, shared=6, committed=7))
        nvidia = (_nvidia(adapter),) if nvidia is None else nvidia
    return HostObservation(
        sequence=sequence,
        collection_start=start,
        collection_end=end,
        pdh_query_timestamp=query,
        pdh_raw_timestamp=raw,
        host_memory=HostMemory(20_000, 34_000, 24_000, 40_000) if memory is None else memory,
        volume=VolumeSpace(150_000, 2_000_000, 160_000) if volume is None else volume,
        wddm=readings,
        nvidia=nvidia,
    )


def _max_host():
    adapters = _max_adapters()
    readings = tuple(
        _wddm(adapter, dedicated=_MAX_I64, shared=_MAX_I64, committed=_MAX_I64)
        for adapter in adapters
    )
    adapter = adapters[0]
    nvidia = _nvidia(
        adapter,
        domain=_MAX_U32,
        bus=_MAX_U32,
        pci_device=_MAX_U32,
        total=_MAX_U64,
        reserved=1,
        free=_MAX_I64,
        used=_MAX_I64,
    )
    return HostObservation(
        sequence=49_152,
        collection_start=0.0,
        collection_end=sys.float_info.max,
        pdh_query_timestamp=_MAX_I64 - 1,
        pdh_raw_timestamp=_MAX_I64,
        host_memory=HostMemory(_MAX_U64, _MAX_U64, _MAX_U64, _MAX_U64),
        volume=VolumeSpace(_MAX_U64, _MAX_U64, _MAX_U64),
        wddm=readings,
        nvidia=(nvidia,),
    )


def _member(
    pid=10,
    *,
    status="ok",
    diagnostic=None,
    creation=100,
    working=1_000,
    private=500,
):
    return MemberObservation(
        pid=pid,
        creation_time=creation,
        working_set_bytes=working,
        private_bytes=private,
        status=status,
        diagnostic=diagnostic,
    )


def _job(members=None, **overrides):
    if members is None:
        members = (_member(10),)
    members = tuple(members)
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
        "peak_job_commit_bytes": overrides.pop("peak", 1_234),
        "job_memory_limit_bytes": overrides.pop("limit", 1 << 30),
        "limit_flags": overrides.pop("flags", _FLAGS),
    }
    values.update(overrides)
    return JobSample(**values)


def _sample(**overrides):
    values = {
        "kind": "reference",
        "ordinal": 0,
        "manifest_sha256": "a" * 64,
        "slot_sha256": "b" * 64,
        "sequence": 1,
        "reason": "periodic",
        "classification": "complete",
        "request": None,
        "collection_start": 1.0,
        "collection_end": 3.0,
        "previous_sha256": None,
        "host": _host(),
        "host_failure": None,
        "invocation": _job(),
        "invocation_failure": None,
        "observer": _job((_member(20),)),
        "observer_failure": None,
        "owner": _member(30),
        "owner_failure": None,
    }
    values.update(overrides)
    if "sequence" in overrides and "host" not in overrides and values["host"] is not None:
        values["host"] = _host(overrides["sequence"])
    return codec.ResourceSample(**values)


def _max_sample():
    members = tuple(
        _member(
            0xFFFFFFF0 + index,
            creation=_MAX_U64,
            working=_MAX_U64,
            private=_MAX_U64,
        )
        for index in range(16)
    )
    job = _job(
        members,
        active=16,
        listed=16,
        total=_MAX_U32,
        terminated=_MAX_U32,
        peak=_MAX_U64,
        limit=_MAX_I64,
    )
    return codec.ResourceSample(
        kind="action",
        ordinal=127,
        manifest_sha256="c" * 64,
        slot_sha256="d" * 64,
        sequence=49_152,
        reason="gate",
        classification="complete",
        request=codec.RequestCorrelation(sequence=_MAX_U64, event="finish"),
        collection_start=0.0,
        collection_end=sys.float_info.max,
        previous_sha256="e" * 64,
        host=_max_host(),
        host_failure=None,
        invocation=job,
        invocation_failure=None,
        observer=job,
        observer_failure=None,
        owner=_member(
            0xFFFF0000,
            creation=_MAX_U64,
            working=_MAX_U64,
            private=_MAX_U64,
        ),
        owner_failure=None,
    )


def _decode(data, sample):
    return codec.decode_sample(
        data,
        expected_kind=sample.kind,
        expected_ordinal=sample.ordinal,
        expected_manifest_sha256=sample.manifest_sha256,
        expected_slot_sha256=sample.slot_sha256,
        expected_sequence=sample.sequence,
        expected_previous_sha256=sample.previous_sha256,
    )


def _resign(body):
    return body + hashlib.sha256(body).digest()


def _replace_resigned(data, offset, replacement):
    body = data[:-32]
    end = offset + len(replacement)
    return _resign(body[:offset] + replacement + body[end:])


def _invalid(fn):
    with pytest.raises((TypeError, ValueError)):
        fn()


# ---------------------------------------------------------------------------
# Source contract, format and independent size proof
# ---------------------------------------------------------------------------


def test_public_surface_and_source_contract():
    assert codec.__all__ == (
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
    assert codec.FORMAT_VERSION == 1
    assert codec.MAX_SAMPLE_BYTES == 4_096
    assert codec.MAX_SEQUENCE == 49_152
    assert codec.REASONS == (
        "periodic",
        "gate",
        "prelaunch",
        "suspended_release",
        "finish",
        "drain",
        "fault",
        "closeout",
    )
    assert codec.FAILURE_CODES == ("unavailable", "timeout", "invalid", "overflow")
    assert codec.REQUEST_EVENTS == (
        "position",
        "unit_exit",
        "worker_start",
        "worker_ready",
        "worker_return",
        "reconstruct",
        "motion",
        "finish",
    )
    tree = ast.parse(_SOURCE.read_text(encoding="utf-8"))
    allowed_imports = {"__future__", "hashlib", "math", "struct", "dataclasses", "typing", "prism"}
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    assert imports <= allowed_imports
    forbidden_calls = {
        "open",
        "read",
        "write",
        "read_bytes",
        "write_bytes",
        "remove",
        "unlink",
        "mkdir",
        "compress",
        "decompress",
        "eval",
        "exec",
        "compile",
        "__import__",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = ""
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            assert name not in forbidden_calls
    top_level = {
        ast.Import,
        ast.ImportFrom,
        ast.Assign,
        ast.AnnAssign,
        ast.ClassDef,
        ast.FunctionDef,
        ast.Expr,
    }
    for node in tree.body:
        assert type(node) in top_level
        if isinstance(node, ast.Expr):
            assert isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def test_maximum_cardinality_numeric_range_and_independent_size_proof():
    sample = _max_sample()
    encoded = sample.to_bytes()
    encoded_again = codec.encode_sample(sample)
    assert encoded == encoded_again
    # Independent layout proof: 175 fixed/framing + 460 max host + 2*(39 + 16*30) jobs + 30 owner.
    assert 175 + 460 + 2 * (39 + 16 * 30) + 30 == 1_703
    assert len(encoded) == 1_703
    assert len(encoded) <= codec.MAX_SAMPLE_BYTES
    assert int.from_bytes(encoded[9:11], "big") == len(encoded)
    assert encoded[-32:] == hashlib.sha256(encoded[:-32]).digest()
    decoded = _decode(encoded, sample)
    assert decoded == sample
    assert codec.ResourceSample.from_bytes(
        encoded,
        expected_kind=sample.kind,
        expected_ordinal=sample.ordinal,
        expected_manifest_sha256=sample.manifest_sha256,
        expected_slot_sha256=sample.slot_sha256,
        expected_sequence=sample.sequence,
        expected_previous_sha256=sample.previous_sha256,
    ) == sample
    assert codec.encode_sample(decoded) == encoded
    assert decoded.host is not None
    assert decoded.host.sequence == 49_152
    assert (decoded.host.pdh_query_timestamp, decoded.host.pdh_raw_timestamp) == (
        _MAX_I64 - 1,
        _MAX_I64,
    )
    assert len(decoded.host.wddm) == 4
    assert len(decoded.host.nvidia) == 1
    assert decoded.host.nvidia[0].total_bytes == _MAX_U64
    assert decoded.host.nvidia[0].free_bytes + decoded.host.nvidia[0].used_bytes + decoded.host.nvidia[0].reserved_bytes == _MAX_U64
    assert decoded.invocation is not None and len(decoded.invocation.members) == 16
    assert decoded.observer is not None and len(decoded.observer.members) == 16
    assert decoded.invocation.limit_flags == _FLAGS
    assert decoded.observer.peak_job_commit_bytes == _MAX_U64
    assert decoded.owner is not None and decoded.owner.pid == 0xFFFF0000


def test_minimum_failed_collection_has_no_manufactured_observations():
    sample = _sample(
        kind="action",
        ordinal=0,
        sequence=2,
        reason="fault",
        classification="failed",
        collection_start=5.0,
        collection_end=5.0,
        previous_sha256="f" * 64,
        host=None,
        host_failure="unavailable",
        invocation=None,
        invocation_failure="timeout",
        observer=None,
        observer_failure="invalid",
        owner=None,
        owner_failure="overflow",
    )
    encoded = codec.encode_sample(sample)
    assert len(encoded) == 175
    assert encoded[-32:] == hashlib.sha256(encoded[:-32]).digest()
    assert int.from_bytes(encoded[9:11], "big") == 175
    decoded = _decode(encoded, sample)
    assert decoded == sample
    assert decoded.host is None and decoded.host_failure == "unavailable"
    assert decoded.invocation is None and decoded.invocation_failure == "timeout"
    assert decoded.observer is None and decoded.observer_failure == "invalid"
    assert decoded.owner is None and decoded.owner_failure == "overflow"
    assert decoded.classification == "failed"


def test_previous_digest_chain_and_no_previous_reading_substitution():
    first = _sample()
    first_bytes = codec.encode_sample(first)
    first_digest = hashlib.sha256(first_bytes).hexdigest()
    second = _sample(
        sequence=2,
        previous_sha256=first_digest,
        reason="fault",
        host=None,
        host_failure="timeout",
        classification="partial",
    )
    second_bytes = codec.encode_sample(second)
    assert second.previous_sha256 == first_digest
    decoded = _decode(second_bytes, second)
    assert decoded == second
    assert decoded.host is None and decoded.host_failure == "timeout"
    assert _decode(first_bytes, first) == first
    with pytest.raises(ValueError):
        codec.decode_sample(
            second_bytes,
            expected_kind=second.kind,
            expected_ordinal=second.ordinal,
            expected_manifest_sha256=second.manifest_sha256,
            expected_slot_sha256=second.slot_sha256,
            expected_sequence=2,
            expected_previous_sha256="0" * 64,
        )


def test_partial_collection_explicit_invocation_absence_and_honest_classification():
    partial = _sample(
        host=None,
        host_failure="timeout",
        invocation=None,
        invocation_failure="overflow",
        classification="partial",
        reason="fault",
    )
    encoded = codec.encode_sample(partial)
    assert _decode(encoded, partial) == partial
    # Explicit absence before launch is not a failure or a manufactured zero sample.
    prelaunch = _sample(
        reason="prelaunch",
        invocation=None,
        invocation_failure=None,
        classification="complete",
    )
    encoded = codec.encode_sample(prelaunch)
    decoded = _decode(encoded, prelaunch)
    assert decoded.invocation is None
    assert decoded.invocation_failure is None
    assert decoded.classification == "complete"
    assert decoded.host == prelaunch.host
    assert decoded.observer == prelaunch.observer
    assert decoded.owner == prelaunch.owner
    _invalid(lambda: _sample(classification="partial"))
    _invalid(lambda: _sample(classification="failed"))
    _invalid(lambda: _sample(classification="complete", host=None, host_failure="invalid"))
    _invalid(lambda: _sample(classification="complete", host=None, host_failure=None))
    _invalid(lambda: _sample(classification="complete", observer=None, observer_failure=None))
    _invalid(lambda: _sample(classification="complete", owner=None, owner_failure=None))
    _invalid(lambda: _sample(classification="complete", invocation_failure="timeout"))
    _invalid(lambda: _sample(host_failure="invalid"))  # failure with present observation
    _invalid(lambda: _sample(observer_failure="invalid"))
    _invalid(lambda: _sample(owner_failure="invalid"))
    _invalid(lambda: _sample(host_failure="arbitrary"))
    _invalid(lambda: _sample(classification="healthy"))


def test_reasons_requests_kinds_and_sequence_chain():
    for index, reason in enumerate(codec.REASONS):
        request = codec.RequestCorrelation(
            sequence=index + 1, event=codec.REQUEST_EVENTS[index]
        )
        sample = _sample(reason=reason, request=request)
        assert _decode(codec.encode_sample(sample), sample) == sample
    sample = _sample(
        kind="reference",
        ordinal=63,
        sequence=2,
        previous_sha256="1" * 64,
        request=codec.RequestCorrelation(sequence=_MAX_U64, event="position"),
    )
    assert _decode(codec.encode_sample(sample), sample) == sample
    sample = _sample(kind="action", ordinal=127)
    assert _decode(codec.encode_sample(sample), sample) == sample
    _invalid(lambda: _sample(ordinal=64))
    _invalid(lambda: _sample(kind="action", ordinal=128))
    _invalid(lambda: _sample(ordinal=-1))
    _invalid(lambda: _sample(sequence=0))
    _invalid(lambda: _sample(sequence=49_153))
    _invalid(lambda: _sample(sequence=2, previous_sha256=None))
    _invalid(lambda: _sample(sequence=1, previous_sha256="1" * 64))
    _invalid(lambda: _sample(previous_sha256="A" * 64, sequence=2))
    _invalid(lambda: _sample(request=codec.RequestCorrelation(0, "position")))
    _invalid(lambda: codec.RequestCorrelation(1, "unknown"))
    _invalid(lambda: codec.RequestCorrelation(_MAX_U64 + 1, "position"))
    _invalid(lambda: codec.RequestCorrelation(True, "position"))
    _invalid(lambda: codec.RequestCorrelation(1.0, "position"))
    _invalid(lambda: _sample(request=object()))


# ---------------------------------------------------------------------------
# 0039 observation preservation and validation
# ---------------------------------------------------------------------------


def test_member_known_diagnostics_incomplete_and_unstable_roundtrip():
    members = [_member(100)]
    members.extend(
        _member(
            101 + index,
            status="disappeared",
            diagnostic=diagnostic,
            creation=None if index % 2 else 1_000 + index,
            working=None,
            private=None,
        )
        for index, diagnostic in enumerate(_DISAPPEARED_DIAGNOSTICS)
    )
    incomplete = _job(members, active=7, listed=7, total=9, terminated=0)
    assert incomplete.status == "incomplete"
    sample = _sample(observer=incomplete)
    decoded = _decode(codec.encode_sample(sample), sample)
    assert decoded.observer == incomplete
    assert decoded.observer is not None
    assert [member.diagnostic for member in decoded.observer.members] == [
        None,
        *_DISAPPEARED_DIAGNOSTICS,
    ]
    unstable = _job(
        (_member(10), _member(11)),
        active=3,
        listed=2,
        total=4,
        terminated=1,
    )
    assert unstable.status == "unstable"
    sample = _sample(observer=unstable)
    assert _decode(codec.encode_sample(sample), sample).observer == unstable
    empty = _job((), active=0, listed=0, total=0, terminated=0)
    sample = _sample(observer=empty)
    assert _decode(codec.encode_sample(sample), sample).observer == empty


def test_malformed_member_and_job_observations_rejected():
    ok = _member(10)
    bad_cases = [
        lambda: _sample(owner=_member(0)),
        lambda: _sample(owner=_member(True)),
        lambda: _sample(owner=_member(_MAX_U32 + 1)),
        lambda: _sample(owner=_member(creation=None)),
        lambda: _sample(owner=_member(creation=0)),
        lambda: _sample(owner=_member(working=-1)),
        lambda: _sample(owner=_member(private=None)),
        lambda: _sample(owner=_member(status="weird")),
        lambda: _sample(owner=_member(diagnostic="unexpected")),
        lambda: _sample(owner=_member(
            status="disappeared",
            diagnostic="arbitrary diagnostic",
            working=None,
            private=None,
        )),
        lambda: _sample(owner=_member(
            status="disappeared",
            diagnostic=_DISAPPEARED_DIAGNOSTICS[0],
            working=0,
            private=None,
        )),
        lambda: _sample(owner=_member(
            status="disappeared",
            diagnostic=None,
            working=None,
            private=None,
        )),
    ]
    for fn in bad_cases:
        _invalid(fn)

    members17 = tuple(_member(100 + index) for index in range(17))
    invalid_jobs = [
        _job((ok,), status="incomplete"),
        _job((ok,), status="unstable"),
        _job((_member(11, status="disappeared", diagnostic=_DISAPPEARED_DIAGNOSTICS[0], working=None, private=None),), dropped=0, status="incomplete"),
        _job((ok,), dropped=1, status="incomplete"),
        _job((ok,), active=2, listed=1, status="ok", total=2),
        _job((ok,), listed=2),
        _job((ok, _member(10))),
        _job((ok,), active=17, total=17),
        _job((ok,), total=0),
        _job((ok,), total=5, terminated=6),
        _job((ok,), flags=0x200),
        _job((ok,), flags=_FLAGS | 0x800),
        _job((ok,), limit=0),
        _job((ok,), limit=_MAX_I64 + 1),
        _job((ok,), peak=-1),
        _job((ok,), peak=_MAX_U64 + 1),
        _job(members17, active=17, listed=17, total=17),
    ]
    for job in invalid_jobs:
        _invalid(lambda job=job: _sample(observer=job))
    bad_list_job = JobSample(
        status="ok",
        dropped_observations=0,
        members=[ok],
        active_member_count=1,
        total_processes=1,
        terminated_processes=0,
        listed_member_count=1,
        peak_job_commit_bytes=1,
        job_memory_limit_bytes=1 << 30,
        limit_flags=_FLAGS,
    )
    _invalid(lambda: _sample(observer=bad_list_job))
    _invalid(lambda: _sample(observer=_job((ok,), dropped=True)))
    _invalid(lambda: _sample(observer=_job((ok,), active=True)))


def test_0039_cross_query_member_growth_roundtrips_without_normalization():
    # Accounting (active/total) is queried before process listing. A new member can
    # appear between those times, so listed can exceed total while the snapshot is
    # honestly unstable or incomplete. Exact counts must be preserved.
    for active in range(16):
        listed = active + 1
        for disappeared in (False, True):
            members = tuple(_member(pid) for pid in range(1, listed + 1))
            if disappeared:
                members = members[:-1] + (
                    _member(
                        listed,
                        status="disappeared",
                        diagnostic="process no longer exists",
                        creation=None,
                        working=None,
                        private=None,
                    ),
                )
            snap = JobSample(
                status="incomplete" if disappeared else "unstable",
                dropped_observations=1 if disappeared else 0,
                members=members,
                active_member_count=active,
                total_processes=active,
                terminated_processes=0,
                listed_member_count=listed,
                peak_job_commit_bytes=1_234,
                job_memory_limit_bytes=1 << 30,
                limit_flags=_FLAGS,
            )
            for field in ("invocation", "observer"):
                sample = _sample(**{field: snap})
                decoded = _decode(codec.encode_sample(sample), sample)
                decoded_job = getattr(decoded, field)
                assert decoded_job == snap
                assert decoded_job is not None
                assert decoded_job.status == ("incomplete" if disappeared else "unstable")
                assert decoded_job.active_member_count == active
                assert decoded_job.total_processes == active
                assert decoded_job.listed_member_count == listed
                assert len(decoded_job.members) == listed


def test_cross_query_exception_preserves_same_snapshot_counts_and_strict_status():
    ok = _member(1)
    two_ok = (_member(1), _member(2))
    disappeared = _member(
        2,
        status="disappeared",
        diagnostic="process no longer exists",
        creation=None,
        working=None,
        private=None,
    )
    invalid_jobs = [
        # total is from the accounting snapshot and must still cover active.
        _job(two_ok, active=2, listed=2, total=1, terminated=0, status="ok"),
        # terminated is from that same accounting snapshot and cannot exceed total.
        _job(two_ok, active=2, listed=2, total=5, terminated=6, status="ok"),
        # listed must match the actual returned member tuple.
        _job((ok,), active=1, listed=2, total=2, terminated=0, status="unstable"),
        # Cross-query listed > total does not make an unstable count stable.
        _job(two_ok, active=1, listed=2, total=1, terminated=0, status="ok"),
        # Cross-query incomplete evidence cannot be relabeled unstable or ok.
        _job((ok, disappeared), active=1, listed=2, total=1, terminated=0, status="unstable"),
        _job((ok, disappeared), active=1, listed=2, total=1, terminated=0, status="ok"),
    ]
    for job in invalid_jobs:
        _invalid(lambda job=job: _sample(invocation=job))


# ---------------------------------------------------------------------------
# 0046 host observation preservation and validation
# ---------------------------------------------------------------------------


def test_host_roundtrip_preserves_both_timestamps_and_identity_scopes():
    adapter = _nvidia_adapter(0x100)
    other = _other_adapter(0x200)
    software = _other_adapter(0x300, flags=2)
    nvidia = _nvidia(adapter, total=8_000_000_000, reserved=250_000_000, free=5_000_000_000, used=2_750_000_000)
    # D111 permits a unanimous raw stamp later than query inside the measured bracket.
    host = _host(
        query=700,
        raw=701,
        readings=(
            _wddm(adapter, dedicated=_MAX_I64, shared=0, committed=123),
            _wddm(other),
            _wddm(software, dedicated=0, shared=0, committed=0),
        ),
        nvidia=(nvidia,),
    )
    sample = _sample(host=host)
    decoded = _decode(codec.encode_sample(sample), sample)
    assert decoded.host == host
    assert decoded.host is not None
    assert (decoded.host.pdh_query_timestamp, decoded.host.pdh_raw_timestamp) == (700, 701)
    assert decoded.host.wddm[0].adapter.pdh_instance == "luid_0x00000000_0x00000100_phys_0"
    assert decoded.host.wddm[2].adapter.flags == 2
    assert decoded.host.nvidia[0].luid_low == 0x100
    assert decoded.host.nvidia[0].total_bytes == 8_000_000_000


def test_malformed_host_observation_rejected():
    host = _host()
    adapter = host.wddm[0].adapter
    other = host.wddm[1].adapter
    nvidia = host.nvidia[0]
    bad_hosts = [
        dataclasses.replace(host, sequence=2),
        dataclasses.replace(host, collection_start=0.5),
        dataclasses.replace(host, collection_end=3.5),
        dataclasses.replace(host, collection_start=2.6, collection_end=2.5),
        dataclasses.replace(host, collection_start=-1.0),
        dataclasses.replace(host, collection_start=float("nan")),
        dataclasses.replace(host, collection_end=float("inf")),
        dataclasses.replace(host, pdh_query_timestamp=0),
        dataclasses.replace(host, pdh_raw_timestamp=0),
        dataclasses.replace(host, pdh_query_timestamp=10, pdh_raw_timestamp=9),
        dataclasses.replace(host, pdh_raw_timestamp=_MAX_I64 + 1),
        dataclasses.replace(host, host_memory=HostMemory(101, 100, 0, 1)),
        dataclasses.replace(host, host_memory=HostMemory(0, 0, 0, 1)),
        dataclasses.replace(host, host_memory=HostMemory(0, 1, 2, 1)),
        dataclasses.replace(host, volume=VolumeSpace(11, 10, 0)),
        dataclasses.replace(host, volume=VolumeSpace(0, 0, 0)),
        dataclasses.replace(host, volume=VolumeSpace(0, 10, 11)),
        dataclasses.replace(host, wddm=()),
        dataclasses.replace(host, wddm=tuple(_wddm(_other_adapter(0x200 + index)) for index in range(5))),
        dataclasses.replace(host, wddm=(host.wddm[1], host.wddm[0])),
        dataclasses.replace(host, wddm=(_wddm(adapter), _wddm(dataclasses.replace(other, luid_low=adapter.luid_low, pdh_instance=adapter.pdh_instance)))),
        dataclasses.replace(host, wddm=(_wddm(dataclasses.replace(adapter, flags=1)), host.wddm[1])),
        dataclasses.replace(host, wddm=(_wddm(dataclasses.replace(adapter, pdh_instance="bad")), host.wddm[1])),
        dataclasses.replace(host, wddm=(_wddm(dataclasses.replace(adapter, vendor_id=_MAX_U32 + 1)), host.wddm[1])),
        dataclasses.replace(host, wddm=(_wddm(dataclasses.replace(adapter, dedicated_video_bytes=-1)), host.wddm[1])),
        dataclasses.replace(host, wddm=(dataclasses.replace(host.wddm[0], dedicated_usage_bytes=-1), host.wddm[1])),
        dataclasses.replace(host, wddm=(dataclasses.replace(host.wddm[0], shared_usage_bytes=_MAX_I64 + 1), host.wddm[1])),
        dataclasses.replace(host, wddm=(_wddm(adapter), _wddm(_adapter(0x200)))),  # second NVIDIA physical
        dataclasses.replace(host, wddm=(_wddm(dataclasses.replace(adapter, flags=2)), host.wddm[1])),
        dataclasses.replace(host, wddm=(_wddm(adapter), _wddm(_adapter(0x200, vendor=0x10DE, flags=2)))),
        dataclasses.replace(host, wddm=(_wddm(_other_adapter(0x200)),)),
        dataclasses.replace(host, nvidia=()),
        dataclasses.replace(host, nvidia=(nvidia, nvidia)),
        dataclasses.replace(host, nvidia=(dataclasses.replace(nvidia, total_bytes=1_001),)),
        dataclasses.replace(host, nvidia=(dataclasses.replace(nvidia, total_bytes=0, reserved_bytes=0, free_bytes=0, used_bytes=0),)),
        dataclasses.replace(host, nvidia=(dataclasses.replace(nvidia, vendor_id=0x10DF),)),
        dataclasses.replace(host, nvidia=(dataclasses.replace(nvidia, device_id=0x9999),)),
        dataclasses.replace(host, nvidia=(dataclasses.replace(nvidia, subsystem_id=0x9999),)),
        dataclasses.replace(host, nvidia=(dataclasses.replace(nvidia, luid_low=0x9999),)),
        dataclasses.replace(host, nvidia=(dataclasses.replace(nvidia, vendor_id=0x10000),)),
        dataclasses.replace(host, nvidia=(dataclasses.replace(nvidia, pci_bus=_MAX_U32 + 1),)),
        dataclasses.replace(host, nvidia=(dataclasses.replace(nvidia, reserved_bytes=-1),)),
        dataclasses.replace(host, nvidia=(dataclasses.replace(nvidia, total_bytes=_MAX_U64 + 1),)),
        dataclasses.replace(host, wddm=list(host.wddm)),
        dataclasses.replace(host, nvidia=list(host.nvidia)),
        dataclasses.replace(host, host_memory=(1, 2, 3, 4)),
        dataclasses.replace(host, volume=(1, 2, 3)),
    ]
    for bad in bad_hosts:
        _invalid(lambda bad=bad: _sample(host=bad))


# ---------------------------------------------------------------------------
# Decoding boundary, integrity, canonical form and truncation
# ---------------------------------------------------------------------------


def test_decode_expected_binding_sequence_and_previous_checks():
    sample = _sample(
        kind="action",
        ordinal=7,
        sequence=2,
        previous_sha256="9" * 64,
    )
    encoded = codec.encode_sample(sample)
    assert _decode(encoded, sample) == sample
    kwargs = {
        "expected_kind": sample.kind,
        "expected_ordinal": sample.ordinal,
        "expected_manifest_sha256": sample.manifest_sha256,
        "expected_slot_sha256": sample.slot_sha256,
        "expected_sequence": sample.sequence,
        "expected_previous_sha256": sample.previous_sha256,
    }
    mismatches = [
        {"expected_kind": "reference"},
        {"expected_ordinal": 8},
        {"expected_manifest_sha256": "7" * 64},
        {"expected_slot_sha256": "a" * 64},
        {"expected_sequence": 3},
        {"expected_previous_sha256": "8" * 64},
        {"expected_kind": "bundle"},
        {"expected_ordinal": True},
        {"expected_manifest_sha256": "A" * 64},
        {"expected_slot_sha256": "short"},
        {"expected_sequence": 0},
        {"expected_sequence": 49_153},
        {"expected_previous_sha256": None},
        {"expected_previous_sha256": "A" * 64},
    ]
    for change in mismatches:
        with pytest.raises((TypeError, ValueError)):
            codec.decode_sample(encoded, **{**kwargs, **change})
    first = _sample()
    first_encoded = codec.encode_sample(first)
    with pytest.raises(ValueError):
        codec.decode_sample(
            first_encoded,
            expected_kind=first.kind,
            expected_ordinal=first.ordinal,
            expected_manifest_sha256=first.manifest_sha256,
            expected_slot_sha256=first.slot_sha256,
            expected_sequence=1,
            expected_previous_sha256="0" * 64,
        )
    with pytest.raises(TypeError):
        codec.decode_sample(bytearray(first_encoded), **kwargs)
    with pytest.raises(TypeError):
        codec.decode_sample(memoryview(first_encoded), **kwargs)
    with pytest.raises(ValueError):
        codec.decode_sample(b"\x00" * (codec.MAX_SAMPLE_BYTES + 1), **{**kwargs, "expected_sequence": 1, "expected_previous_sha256": None})


def test_all_truncations_trailing_and_corrupt_bytes_rejected():
    sample = _max_sample()
    encoded = codec.encode_sample(sample)
    for length in range(len(encoded)):
        with pytest.raises(ValueError):
            _decode(encoded[:length], sample)
    with pytest.raises(ValueError):
        _decode(encoded + b"\x00", sample)
    with pytest.raises(ValueError):
        _decode(encoded + b"trailing", sample)
    base = _sample()
    data = codec.encode_sample(base)
    assert len(data) == 651
    for index in range(len(data)):
        mutated = data[:index] + bytes((data[index] ^ 0x01,)) + data[index + 1 :]
        with pytest.raises(ValueError):
            _decode(mutated, base)


def test_noncanonical_encodings_rejected_with_recomputed_integrity():
    sample = _sample()
    data = codec.encode_sample(sample)
    assert len(data) == 651
    rejected = [
        _replace_resigned(data, 0, b"X" * 8),  # magic
        _replace_resigned(data, 8, b"\x02"),  # version
        _replace_resigned(data, 9, (len(data) - 1).to_bytes(2, "big")),  # length mismatch
        _replace_resigned(data, 11, b"\x00"),  # kind code
        _replace_resigned(data, 11, b"\x03"),
        _replace_resigned(data, 12, (64).to_bytes(2, "big")),  # reference ordinal overflow
        _replace_resigned(data, 78, (0).to_bytes(2, "big")),  # sequence zero
        _replace_resigned(data, 80, b"\x00"),  # reason code
        _replace_resigned(data, 80, b"\x09"),
        _replace_resigned(data, 81, b"\x04"),  # classification code
        _replace_resigned(data, 81, b"\x02"),  # partial contradicts complete evidence
        _resign(
            data[:-32][:82] + b"\x00" + (1).to_bytes(8, "big") + data[:-32][91:]
        ),  # absent event with nonzero sequence
        _resign(
            data[:-32][:82] + b"\x01" + (0).to_bytes(8, "big") + data[:-32][91:]
        ),  # present event with zero sequence
        _resign(
            data[:-32][:82] + b"\x09" + (1).to_bytes(8, "big") + data[:-32][91:]
        ),  # unknown request event
        _replace_resigned(data, 91, struct.pack(">d", -0.0)),
        _replace_resigned(data, 99, struct.pack(">d", float("nan"))),
        _replace_resigned(data, 99, struct.pack(">d", float("inf"))),
        _replace_resigned(data, 107, b"\x01" + b"\x00" * 31),  # seq 1 previous nonzero
        _replace_resigned(data, 139, b"\x01"),  # host absent is not allowed
        _replace_resigned(data, 142, b"\x06"),  # unknown owner state
        _replace_resigned(data, 153, struct.pack(">d", 3.5)),  # host end outside sample bracket
        _replace_resigned(data, 233, b"\x05"),  # adapter count overflow
        _replace_resigned(data, 386, b"\x02"),  # nvidia count overflow
        _replace_resigned(data, 451, b"\x00"),  # job status code
        _replace_resigned(data, 453, b"\x11"),  # 17 members overflow
        _replace_resigned(data, 494, b"\x08"),  # unknown member code
        _replace_resigned(data, 495, b"\x02"),  # noncanonical creation flag
    ]
    # Extra payload byte before the trailer with refreshed length and digest.
    body = data[:-32]
    extra_body = body[:619] + b"\x00" + body[619:]
    extra_body = (
        extra_body[:9]
        + (len(extra_body) + 32).to_bytes(2, "big")
        + extra_body[11:]
    )
    rejected.append(_resign(extra_body))
    # Exact-fit failure sample with wrong classification and refreshed digest.
    failed = _sample(
        host=None,
        host_failure="unavailable",
        invocation=None,
        invocation_failure="timeout",
        observer=None,
        observer_failure="invalid",
        owner=None,
        owner_failure="overflow",
        classification="failed",
        sequence=2,
        reason="fault",
        previous_sha256="1" * 64,
    )
    failed_data = codec.encode_sample(failed)
    rejected.append(_replace_resigned(failed_data, 81, b"\x01"))
    for mutated in rejected:
        with pytest.raises(ValueError):
            _decode(mutated, sample)
    # The exact-fit failed record still decodes with honest classification.
    assert _decode(failed_data, failed) == failed


# ---------------------------------------------------------------------------
# Exact types and malformed encode inputs
# ---------------------------------------------------------------------------


def test_exact_builtin_types_and_malformed_encodings_rejected():
    _invalid(lambda: codec.encode_sample(object()))
    _invalid(lambda: _sample(ordinal=True))
    _invalid(lambda: _sample(ordinal=1.0))
    _invalid(lambda: _sample(sequence=True))
    _invalid(lambda: _sample(sequence=1.0))
    _invalid(lambda: _sample(collection_start=1))
    _invalid(lambda: _sample(collection_end=3))
    _invalid(lambda: _sample(collection_start=-0.0))
    _invalid(lambda: _sample(collection_start=-1.0))
    _invalid(lambda: _sample(collection_end=float("nan")))
    _invalid(lambda: _sample(collection_end=float("inf")))
    _invalid(lambda: _sample(collection_end=0.5))
    _invalid(lambda: _sample(manifest_sha256=bytes(32)))
    _invalid(lambda: _sample(manifest_sha256="a" * 63))
    _invalid(lambda: _sample(slot_sha256="g" * 64))
    _invalid(lambda: _sample(previous_sha256="A" * 64, sequence=2))
    _invalid(lambda: _sample(kind=1))
    _invalid(lambda: _sample(reason=1))
    _invalid(lambda: codec.RequestCorrelation(1, 1))
    # encode_sample cannot accept a forged non-dataclass or subtype.
    class FakeSample:
        pass

    _invalid(lambda: codec.encode_sample(FakeSample()))
    _invalid(lambda: _sample(host=object()))
    _invalid(lambda: _sample(invocation=object()))
    _invalid(lambda: _sample(observer=object()))
    _invalid(lambda: _sample(owner=object()))
