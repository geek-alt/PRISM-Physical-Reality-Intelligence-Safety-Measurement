"""Synthetic temporary-directory tests for PRISM-TASK-0048 sample streams."""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import os
import struct
import threading
from pathlib import Path
from typing import Any

import pytest

from prism import attribution_quota as quota
from prism import attribution_sample as codec
from prism import attribution_sample_stream as stream
from prism.attribution_job import JobSample, MemberObservation
from prism.attribution_resources import (
    GpuAdapter,
    HostMemory,
    HostObservation,
    NvidiaMemory,
    VolumeSpace,
    WddmReading,
)

_FLAGS = 0x2200


class _Cancel(BaseException):
    pass


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _adapter() -> GpuAdapter:
    return GpuAdapter(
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


def _host(sequence: int, start: float, end: float) -> HostObservation:
    adapter = _adapter()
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


def _sample(
    sequence: int,
    previous: str | None,
    *,
    kind: str = "reference",
    ordinal: int = 0,
    manifest: str = "a" * 64,
    slot: str = "b" * 64,
    start: float | None = None,
    end: float | None = None,
    **overrides: Any,
) -> codec.ResourceSample:
    if start is None and end is None:
        t0 = 10.0 * (sequence - 1)
        start = t0
        end = t0 + 3.0
    elif start is None:
        start = float(end) - 1.0  # type: ignore[arg-type]
    elif end is None:
        end = float(start) + 2.0
    assert start is not None and end is not None
    host = overrides.pop(
        "host",
        _host(
            sequence,
            start + (end - start) * 0.25,
            start + (end - start) * 0.5,
        ),
    )
    values: dict[str, Any] = {
        "kind": kind,
        "ordinal": ordinal,
        "manifest_sha256": manifest,
        "slot_sha256": slot,
        "sequence": sequence,
        "reason": "periodic",
        "classification": "complete",
        "request": None,
        "collection_start": start,
        "collection_end": end,
        "previous_sha256": previous,
        "host": host,
        "host_failure": None,
        "invocation": _job(),
        "invocation_failure": None,
        "observer": _job((_member(20),)),
        "observer_failure": None,
        "owner": _member(30),
        "owner_failure": None,
    }
    values.update(overrides)
    return codec.ResourceSample(**values)


def _failed_sample(
    sequence: int,
    previous: str | None,
    *,
    kind: str = "reference",
    ordinal: int = 0,
    manifest: str = "a" * 64,
    slot: str = "b" * 64,
    start: float | None = None,
    end: float | None = None,
) -> codec.ResourceSample:
    if start is None and end is None:
        t0 = 10.0 * (sequence - 1)
        start = t0
        end = t0 + 1.0
    elif start is None:
        start = float(end) - 1.0  # type: ignore[arg-type]
    elif end is None:
        end = float(start) + 1.0
    assert start is not None and end is not None
    return codec.ResourceSample(
        kind=kind,
        ordinal=ordinal,
        manifest_sha256=manifest,
        slot_sha256=slot,
        sequence=sequence,
        reason="fault",
        classification="failed",
        request=None,
        collection_start=start,
        collection_end=end,
        previous_sha256=previous,
        host=None,
        host_failure="unavailable",
        invocation=None,
        invocation_failure="timeout",
        observer=None,
        observer_failure="invalid",
        owner=None,
        owner_failure="overflow",
    )


def _partial_sample(
    sequence: int,
    previous: str | None,
    *,
    kind: str = "reference",
    ordinal: int = 0,
    manifest: str = "a" * 64,
    slot: str = "b" * 64,
    start: float | None = None,
    end: float | None = None,
) -> codec.ResourceSample:
    if start is None and end is None:
        t0 = 10.0 * (sequence - 1)
        start = t0
        end = t0 + 3.0
    elif start is None:
        start = float(end) - 1.0  # type: ignore[arg-type]
    elif end is None:
        end = float(start) + 3.0
    assert start is not None and end is not None
    return codec.ResourceSample(
        kind=kind,
        ordinal=ordinal,
        manifest_sha256=manifest,
        slot_sha256=slot,
        sequence=sequence,
        reason="gate",
        classification="partial",
        request=None,
        collection_start=start,
        collection_end=end,
        previous_sha256=previous,
        host=_host(
            sequence,
            start + (end - start) * 0.25,
            start + (end - start) * 0.5,
        ),
        host_failure=None,
        invocation=None,
        invocation_failure="timeout",
        observer=None,
        observer_failure="unavailable",
        owner=None,
        owner_failure="invalid",
    )


def _scope(
    tmp_path: Path,
    label: str,
    *,
    kind: str = "reference",
    positions: int = 1,
    ordinal: int = 0,
    manifest: str | None = None,
) -> tuple[Path, quota.AttemptReservation, quota.AttemptAllowance]:
    slot_dir = tmp_path / f"{label}-slots"
    stream_dir = tmp_path / f"{label}-samples"
    slot_dir.mkdir(parents=True)
    stream_dir.mkdir(parents=True)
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
        manifest_sha256=manifest or _digest(f"{label}:{kind}:{ordinal}"),
        expected_inventory_digest=inventory.digest,
        allowance=allowance,
    )
    return stream_dir, reservation, allowance


def _path(stream_dir: Path, reservation: quota.AttemptReservation) -> Path:
    return stream_dir / stream.sample_stream_name(reservation.kind, reservation.ordinal)


def _failed_chain_frames(
    reservation: quota.AttemptReservation, count: int
) -> list[bytes]:
    frames: list[bytes] = []
    previous: str | None = None
    for sequence in range(1, count + 1):
        sample = _failed_sample(
            sequence,
            previous,
            kind=reservation.kind,
            ordinal=reservation.ordinal,
            manifest=reservation.manifest_sha256,
            slot=reservation.record_sha256,
            start=float(sequence - 1),
            end=float(sequence),
        )
        raw = codec.encode_sample(sample)
        frames.append(raw)
        previous = raw[-32:].hex()
    return frames


def _expect_quota(call: Any, classification: str | None = None) -> quota.QuotaError:
    with pytest.raises(quota.QuotaError) as excinfo:
        call()
    if classification is not None:
        assert excinfo.value.classification == classification
    return excinfo.value


def _make_junction(link: Path, target: Path) -> None:
    made = False
    try:
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
        else:
            os.symlink(target, link, target_is_directory=True)
        made = True
    except (OSError, AttributeError, NotImplementedError):
        try:
            os.symlink(target, link, target_is_directory=True)
            made = True
        except (OSError, NotImplementedError):
            made = False
    if not made:
        pytest.fail("could not create a synthetic symlink or junction on this host")


# --------------------------------------------------------------------------- #
# Public surface, bounds arithmetic and clean streams
# --------------------------------------------------------------------------- #


def test_public_surface_source_contract_and_quota_bounds() -> None:
    assert stream.__all__ == (
        "SampleFrame",
        "SampleStreamInventory",
        "SampleStreamWriter",
        "inspect_sample_stream",
        "sample_stream_name",
    )
    assert codec.MAX_SAMPLE_BYTES == quota.MAX_SAMPLE_BYTES == 4_096
    assert stream._FRAME_VERSION == codec.FORMAT_VERSION == 1
    assert stream._FRAME_FIXED_BYTES == 175
    assert stream._FRAME_MAX_BYTES == 1_703
    assert stream._FRAME_MAGIC == b"PRISMREC"
    assert stream._MAX_STREAM_FRAMES == (
        quota.ATTEMPT_SAMPLE_SLOTS
        + quota.MAX_POSITIONS * quota.ACTION_POSITION_SAMPLE_SLOTS
    ) == 26_100
    assert stream._MAX_STREAM_BYTES == 26_100 * 4_096
    ref0 = quota.AttemptAllowance("reference", 0)
    ref39 = quota.AttemptAllowance("reference", 39)
    act0 = quota.AttemptAllowance("action", 0)
    act39 = quota.AttemptAllowance("action", 39)
    assert ref0.sample_limit == quota.ATTEMPT_SAMPLE_SLOTS == 87
    assert ref39.sample_limit == 87 + 39 * quota.REFERENCE_POSITION_SAMPLE_SLOTS
    assert act39.sample_limit == 26_100
    assert act0.sample_limit == 87
    assert act39.sample_byte_limit == 26_100 * 4_096
    assert stream.sample_stream_name("reference", 0) == "reference-000.samples"
    assert stream.sample_stream_name("reference", 63) == "reference-063.samples"
    assert stream.sample_stream_name("action", 127) == "action-127.samples"
    for call in (
        lambda: stream.sample_stream_name("action", 128),
        lambda: stream.sample_stream_name("reference", 64),
        lambda: stream.sample_stream_name("reference", True),
        lambda: stream.sample_stream_name("other", 0),
        lambda: stream.sample_stream_name(1, 0),
    ):
        with pytest.raises((TypeError, ValueError)):
            call()

    source = Path(stream.__file__).resolve()
    tree = ast.parse(source.read_text(encoding="utf-8"))
    allowed = {
        "__future__",
        "math",
        "os",
        "re",
        "stat",
        "struct",
        "threading",
        "dataclasses",
        "pathlib",
        "prism",
        "attribution_quota",
        "attribution_sample",
        "hashlib",
    }
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    assert imports <= allowed
    assert not any(
        name in imports
        for name in ("subprocess", "socket", "pickle", "http", "urllib", "ctypes")
    )
    top_level = [
        type(node).__name__
        for node in tree.body
        if not isinstance(
            node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.FunctionDef, ast.ClassDef)
        )
        and node.__class__.__name__ != "Expr"
    ]
    assert top_level == []


def test_both_kinds_clean_sequences_valid_failed_partial_and_diagnostics(
    tmp_path: Path,
) -> None:
    for label, kind, ordinal in (
        ("ref-clean", "reference", 2),
        ("act-clean", "action", 3),
    ):
        stream_dir, reservation, allowance = _scope(
            tmp_path, label, kind=kind, positions=1, ordinal=ordinal
        )
        manifest = reservation.manifest_sha256
        slot = reservation.record_sha256

        samples: list[codec.ResourceSample] = []
        acks: list[stream.SampleFrame] = []
        writer = stream.SampleStreamWriter(stream_dir, reservation, allowance)
        assert writer.name == f"{kind}-{ordinal:03d}.samples"
        assert writer.kind == kind
        assert writer.ordinal == ordinal
        assert writer.manifest_sha256 == manifest
        assert writer.slot_sha256 == slot
        assert writer.next_sequence == 1
        assert writer.head is None
        assert writer.poisoned is False and writer.closed is False
        with writer:
            s1 = _sample(1, None, kind=kind, ordinal=ordinal, manifest=manifest, slot=slot)
            ack1 = writer.append(s1)
            assert ack1 == stream.SampleFrame(
                sequence=1,
                encoded_bytes=len(codec.encode_sample(s1)),
                sha256=codec.encode_sample(s1)[-32:].hex(),
                previous_sha256=None,
            )
            assert writer.next_sequence == 2
            assert writer.head == ack1.sha256
            samples.append(s1)
            acks.append(ack1)

            # Valid failed diagnostic observation (all components failed).
            s2 = _failed_sample(
                2, ack1.sha256, kind=kind, ordinal=ordinal, manifest=manifest, slot=slot
            )
            ack2 = writer.append(s2)
            assert ack2.previous_sha256 == ack1.sha256
            samples.append(s2)
            acks.append(ack2)

            # Valid partial diagnostic observation (host present, others failed).
            s3 = _partial_sample(
                3,
                ack2.sha256,
                kind=kind,
                ordinal=ordinal,
                manifest=manifest,
                slot=slot,
            )
            ack3 = writer.append(s3)
            samples.append(s3)
            acks.append(ack3)

            # Valid unstable/incomplete job observations are preserved as-is.
            unstable = _job(members=(), active=1, listed=0, total=1)
            incomplete = _job(
                (
                    _member(
                        11,
                        status="disappeared",
                        diagnostic="process no longer exists",
                        creation=None,
                    ),
                ),
                dropped=1,
                active=0,
                listed=1,
                total=1,
            )
            s4 = _sample(
                4,
                ack3.sha256,
                kind=kind,
                ordinal=ordinal,
                manifest=manifest,
                slot=slot,
                reason="gate",
                invocation=unstable,
                observer=incomplete,
            )
            ack4 = writer.append(s4)
            samples.append(s4)
            acks.append(ack4)

            # Explicit pre-launch invocation absence with present host/observer/owner.
            s5 = _sample(
                5,
                ack4.sha256,
                kind=kind,
                ordinal=ordinal,
                manifest=manifest,
                slot=slot,
                reason="prelaunch",
                invocation=None,
                invocation_failure=None,
            )
            ack5 = writer.append(s5)
            samples.append(s5)
            acks.append(ack5)
        assert writer.closed is True
        assert writer.poisoned is False
        assert writer.next_sequence == 6
        assert writer.head == ack5.sha256

        raw_samples = [codec.encode_sample(sample) for sample in samples]
        assert [len(raw) for raw in raw_samples] == [ack.encoded_bytes for ack in acks]
        assert acks[0].sha256 == raw_samples[0][-32:].hex()
        assert _path(stream_dir, reservation).read_bytes() == b"".join(raw_samples)
        size = sum(len(raw) for raw in raw_samples)
        assert _path(stream_dir, reservation).stat().st_size == size
        usage = allowance.usage()
        assert usage.samples_used == 5
        assert usage.sample_bytes_used == size
        assert usage.supervisor_framing_used == quota.RECORD_BYTES
        assert usage.events_used == 0

        # Cold inspection without the live charged allowance argument.
        inventory = stream.inspect_sample_stream(
            stream_dir, reservation, positions=1
        )
        assert inventory.kind == kind
        assert inventory.ordinal == ordinal
        assert inventory.name == f"{kind}-{ordinal:03d}.samples"
        assert inventory.manifest_sha256 == manifest
        assert inventory.slot_sha256 == slot
        assert inventory.positions == 1
        assert inventory.size == size
        assert inventory.state == "intact"
        assert inventory.complete_count == 5
        assert inventory.complete_bytes == size
        assert inventory.partial_bytes == 0
        assert inventory.torn_intended_bytes is None
        assert inventory.charged_slots == 5
        assert inventory.charged_bytes == size
        assert inventory.last_verified_sha256 == ack5.sha256
        anchored = stream.inspect_sample_stream(
            stream_dir,
            reservation,
            positions=1,
            expected_count=5,
            expected_final_sha256=ack5.sha256,
        )
        assert anchored == inventory

        # Empty file (created zero-length, no frames) is reported honestly.
        empty_dir, empty_res, empty_allow = _scope(
            tmp_path, f"{label}-empty", kind=kind, positions=1
        )
        with stream.SampleStreamWriter(empty_dir, empty_res, empty_allow):
            pass
        empty_inv = stream.inspect_sample_stream(
            empty_dir, empty_res, positions=1
        )
        assert empty_inv.state == "empty"
        assert empty_inv.size == 0
        assert empty_inv.complete_count == 0
        assert empty_inv.complete_bytes == 0
        assert empty_inv.partial_bytes == 0
        assert empty_inv.torn_intended_bytes is None
        assert empty_inv.charged_slots == 0
        assert empty_inv.charged_bytes == 0
        assert empty_inv.last_verified_sha256 is None
        empty_anchor = stream.inspect_sample_stream(
            empty_dir,
            empty_res,
            positions=1,
            expected_count=0,
            expected_final_sha256=None,
        )
        assert empty_anchor == empty_inv
        with pytest.raises(ValueError):
            stream.inspect_sample_stream(
                empty_dir,
                empty_res,
                positions=1,
                expected_count=0,
                expected_final_sha256="a" * 64,
            )


def test_all_cuts_in_multi_record_history_and_anchor_rules(tmp_path: Path) -> None:
    stream_dir, reservation, allowance = _scope(
        tmp_path, "cuts", kind="reference", positions=1
    )
    manifest = reservation.manifest_sha256
    slot = reservation.record_sha256
    f1 = codec.encode_sample(
        _failed_sample(1, None, manifest=manifest, slot=slot)
    )
    p1 = f1[-32:].hex()
    f2 = codec.encode_sample(
        _partial_sample(2, p1, manifest=manifest, slot=slot)
    )
    p2 = f2[-32:].hex()
    f3 = codec.encode_sample(
        _failed_sample(3, p2, manifest=manifest, slot=slot)
    )
    frames = (f1, f2, f3)
    lengths = tuple(len(frame) for frame in frames)
    assert lengths == (175, 407, 175), lengths
    hashes = (
        None,
        f1[-32:].hex(),
        f2[-32:].hex(),
        f3[-32:].hex(),
    )
    raw = b"".join(frames)
    path = _path(stream_dir, reservation)
    path.write_bytes(raw)

    for cut in range(len(raw) + 1):
        path.write_bytes(raw[:cut])
        inventory = stream.inspect_sample_stream(
            stream_dir, reservation, positions=1
        )
        # Count how many full frames precede the cut.
        complete = 0
        position = 0
        for length in lengths:
            if cut >= position + length:
                complete += 1
                position += length
            else:
                break
        boundary_bytes = sum(lengths[:complete])
        if cut == 0:
            assert inventory.state == "empty"
            assert inventory.complete_count == 0
            assert inventory.complete_bytes == 0
            assert inventory.partial_bytes == 0
            assert inventory.torn_intended_bytes is None
            assert inventory.charged_slots == 0
            assert inventory.charged_bytes == 0
            assert inventory.last_verified_sha256 is None
            continue
        if cut == boundary_bytes:
            assert inventory.state == "intact", cut
            assert inventory.complete_count == complete
            assert inventory.complete_bytes == cut
            assert inventory.partial_bytes == 0
            assert inventory.torn_intended_bytes is None
            assert inventory.charged_slots == complete
            assert inventory.charged_bytes == cut
            assert inventory.last_verified_sha256 == hashes[complete]
            continue
        frame_index = complete
        partial = cut - boundary_bytes
        intended = lengths[frame_index]
        assert inventory.state == "torn", cut
        assert inventory.complete_count == complete
        assert inventory.complete_bytes == boundary_bytes
        assert inventory.partial_bytes == partial
        assert inventory.size == cut
        assert inventory.charged_slots == complete + 1
        if partial >= 11:
            assert inventory.torn_intended_bytes == intended
            assert inventory.charged_bytes == boundary_bytes + intended
        else:
            assert inventory.torn_intended_bytes is None
            assert inventory.charged_bytes == boundary_bytes + quota.MAX_SAMPLE_BYTES
        assert inventory.last_verified_sha256 == hashes[complete]

    # Anchor semantics: complete count + final digest detects boundary truncation.
    path.write_bytes(raw)
    full_hash = f3[-32:].hex()
    stream.inspect_sample_stream(
        stream_dir,
        reservation,
        positions=1,
        expected_count=3,
        expected_final_sha256=full_hash,
    )
    _expect_quota(
        lambda: stream.inspect_sample_stream(
            stream_dir,
            reservation,
            positions=1,
            expected_count=2,
            expected_final_sha256=f2[-32:].hex(),
        ),
        "anchor_mismatch",
    )
    _expect_quota(
        lambda: stream.inspect_sample_stream(
            stream_dir,
            reservation,
            positions=1,
            expected_count=4,
            expected_final_sha256=full_hash,
        ),
        "anchor_mismatch",
    )
    _expect_quota(
        lambda: stream.inspect_sample_stream(
            stream_dir,
            reservation,
            positions=1,
            expected_count=3,
            expected_final_sha256="f" * 64,
        ),
        "anchor_mismatch",
    )
    # Clean-boundary truncation (two intact frames) is rejected by the anchor.
    path.write_bytes(b"".join(frames[:2]))
    truncated = stream.inspect_sample_stream(
        stream_dir, reservation, positions=1
    )
    assert truncated.state == "intact"
    assert truncated.complete_count == 2
    _expect_quota(
        lambda: stream.inspect_sample_stream(
            stream_dir,
            reservation,
            positions=1,
            expected_count=3,
            expected_final_sha256=full_hash,
        ),
        "anchor_mismatch",
    )
    # A torn tail is never accepted under an anchor even if prefix digest matches.
    path.write_bytes(raw + frames[0][:20])
    _expect_quota(
        lambda: stream.inspect_sample_stream(
            stream_dir,
            reservation,
            positions=1,
            expected_count=3,
            expected_final_sha256=full_hash,
        ),
        "anchor_mismatch",
    )
    # Unanchored EOF never proves success; the torn prefix remains explicit.
    torn_tail = stream.inspect_sample_stream(
        stream_dir, reservation, positions=1
    )
    assert torn_tail.state == "torn"
    assert torn_tail.complete_count == 3
    assert torn_tail.partial_bytes == 20
    assert torn_tail.torn_intended_bytes == 175
    assert torn_tail.charged_slots == 4
    assert torn_tail.charged_bytes == len(raw) + 175


def test_malformed_lengths_chain_reorder_removal_trailing_and_binding(
    tmp_path: Path,
) -> None:
    stream_dir, reservation, allowance = _scope(
        tmp_path, "corrupt", kind="reference", positions=1
    )
    manifest = reservation.manifest_sha256
    slot = reservation.record_sha256
    s1 = _sample(1, None, manifest=manifest, slot=slot)
    f1 = codec.encode_sample(s1)
    p1 = f1[-32:].hex()
    s2 = _sample(2, p1, manifest=manifest, slot=slot)
    f2 = codec.encode_sample(s2)
    p2 = f2[-32:].hex()
    s3 = _sample(3, p2, manifest=manifest, slot=slot)
    f3 = codec.encode_sample(s3)
    path = _path(stream_dir, reservation)
    path.write_bytes(f1 + f2 + f3)

    def inspect() -> stream.SampleStreamInventory:
        return stream.inspect_sample_stream(stream_dir, reservation, positions=1)

    # Valid baseline first.
    inventory = inspect()
    assert inventory.state == "intact"
    assert inventory.complete_count == 3
    assert inventory.charged_bytes == len(f1) + len(f2) + len(f3)

    # Malformed length header: below fixed minimum and above maximum.
    for bad_length in (0, 174, 4_097, 65_535):
        mutated = bytearray(f1)
        mutated[9:11] = bad_length.to_bytes(2, "big")
        path.write_bytes(bytes(mutated) + f2 + f3)
        _expect_quota(inspect, "record_invalid")

    # Magic/version corruption at frame boundary.
    mutated = bytearray(f1)
    mutated[0] ^= 0xFF
    path.write_bytes(bytes(mutated) + f2 + f3)
    _expect_quota(inspect, "record_invalid")
    mutated = bytearray(f1)
    mutated[8] = 2
    path.write_bytes(bytes(mutated) + f2 + f3)
    _expect_quota(inspect, "record_invalid")

    # A length header shorter than the original frame reads a corrupt frame.
    mutated = bytearray(f1)
    mutated[9:11] = (len(f1) - 10).to_bytes(2, "big")
    path.write_bytes(bytes(mutated) + f2 + f3)
    _expect_quota(inspect, "record_invalid")

    # Interior corruption inside a complete frame.
    mutated = bytearray(f1 + f2 + f3)
    mutated[len(f1) + 200] ^= 0x01
    path.write_bytes(bytes(mutated))
    _expect_quota(inspect, "record_invalid")

    # Reordered, deleted and duplicated records break sequence/chain validation.
    path.write_bytes(f2 + f1 + f3)
    _expect_quota(inspect, "record_invalid")
    path.write_bytes(f1 + f3)
    _expect_quota(inspect, "record_invalid")
    path.write_bytes(f1 + f1 + f2 + f3)
    _expect_quota(inspect, "record_invalid")

    # Altered chain digest.
    bad_chain = _sample(2, "c" * 64, manifest=manifest, slot=slot)
    bad_chain_raw = codec.encode_sample(bad_chain)
    path.write_bytes(f1 + bad_chain_raw + f3)
    _expect_quota(inspect, "record_invalid")

    # Wrong shared monotonic interval ordering across frames.
    for time_s1, time_s2 in (
        ((10.0, 13.0), (9.0, 20.0)),  # start regresses
        ((10.0, 13.0), (10.0, 12.0)),  # end regresses
    ):
        t1 = codec.encode_sample(
            _sample(1, None, manifest=manifest, slot=slot, start=time_s1[0], end=time_s1[1])
        )
        tp1 = t1[-32:].hex()
        t2 = codec.encode_sample(
            _sample(2, tp1, manifest=manifest, slot=slot, start=time_s2[0], end=time_s2[1])
        )
        path.write_bytes(t1 + t2)
        _expect_quota(inspect, "time_regression")
    # Equal endpoints/contiguous intervals are accepted.
    t1 = codec.encode_sample(
        _sample(1, None, manifest=manifest, slot=slot, start=0.0, end=2.0)
    )
    tp1 = t1[-32:].hex()
    t2 = codec.encode_sample(
        _sample(2, tp1, manifest=manifest, slot=slot, start=2.0, end=2.0)
    )
    path.write_bytes(t1 + t2)
    equal = inspect()
    assert equal.state == "intact"
    assert equal.complete_count == 2

    # Altered attempt binding inside a valid frame is rejected by scope.
    path.write_bytes(
        codec.encode_sample(
            _sample(1, None, kind="action", manifest=manifest, slot=slot)
        )
    )
    _expect_quota(inspect, "record_invalid")
    path.write_bytes(
        codec.encode_sample(
            _sample(1, None, manifest="c" * 64, slot=slot)
        )
    )
    _expect_quota(inspect, "record_invalid")
    path.write_bytes(
        codec.encode_sample(
            _sample(1, None, ordinal=1, manifest=manifest, slot=slot)
        )
    )
    _expect_quota(inspect, "record_invalid")
    path.write_bytes(
        codec.encode_sample(
            _sample(1, None, manifest=manifest, slot="f" * 64)
        )
    )
    _expect_quota(inspect, "record_invalid")

    # Trailing evidence: arbitrary short bytes are impossible visible prefixes.
    path.write_bytes(f1 + f2 + f3 + b"junk!")
    _expect_quota(inspect, "partial_invalid")
    path.write_bytes(f1 + f2 + f3 + b"x")
    _expect_quota(inspect, "partial_invalid")

    # A syntactically possible partial header is a torn final frame.
    path.write_bytes(f1 + f2 + f3 + b"PRISMREC\x01")
    tail_short = inspect()
    assert tail_short.state == "torn"
    assert tail_short.complete_count == 3
    assert tail_short.partial_bytes == 9
    assert tail_short.torn_intended_bytes is None
    assert tail_short.charged_slots == 4
    assert tail_short.charged_bytes == len(f1) + len(f2) + len(f3) + 4_096

    # A valid length header makes the torn charge exact (11 header bytes enough).
    path.write_bytes(f1 + f2 + f3 + f1[:11])
    tail_head = inspect()
    assert tail_head.state == "torn"
    assert tail_head.partial_bytes == 11
    assert tail_head.torn_intended_bytes == len(f1)
    assert tail_head.charged_bytes == len(f1) + len(f2) + len(f3) + len(f1)

    # Invalid length in the 11-byte visible header is malformed, not torn.
    bad_header = bytearray(f1[:11])
    bad_header[9:11] = (0).to_bytes(2, "big")
    path.write_bytes(f1 + f2 + f3 + bytes(bad_header))
    _expect_quota(inspect, "record_invalid")

    # Removal of the stream file and directory.
    path.unlink()
    _expect_quota(inspect, "stream_missing")
    _expect_quota(
        lambda: stream.inspect_sample_stream(
            tmp_path / "missing-samples-dir", reservation, positions=1
        ),
        "directory_missing",
    )


def test_impossible_visible_partial_prefixes_rejected(tmp_path: Path) -> None:
    stream_dir, reservation, _ = _scope(
        tmp_path, "partials", kind="reference", positions=1
    )
    manifest = reservation.manifest_sha256
    slot = reservation.record_sha256
    s1 = _sample(1, None, manifest=manifest, slot=slot, start=50.0, end=53.0)
    f1 = codec.encode_sample(s1)
    p1 = f1[-32:].hex()
    s2 = _sample(2, p1, manifest=manifest, slot=slot, start=60.0, end=63.0)
    f2 = codec.encode_sample(s2)
    path = _path(stream_dir, reservation)

    def expect_partial(data: bytes) -> None:
        path.write_bytes(f1 + data)
        _expect_quota(
            lambda: stream.inspect_sample_stream(
                stream_dir, reservation, positions=1
            ),
            "partial_invalid",
        )

    # Corrupt visible magic/version with fewer than 11 bytes.
    expect_partial(b"X" + f2[1:5])
    expect_partial(f2[:8] + bytes((9,)))
    # Visible kind byte mismatch.
    expect_partial(f2[:11] + bytes((2,)) + f2[12:20])
    # Visible manifest byte mismatch.
    bad = bytearray(f2[:20])
    bad[14] ^= 0x01
    expect_partial(bytes(bad))
    # Visible slot byte mismatch.
    bad = bytearray(f2[:60])
    bad[46] ^= 0x01
    expect_partial(bytes(bad))
    # Visible sequence mismatch.
    bad = bytearray(f2[:85])
    bad[78] ^= 0x01
    expect_partial(bytes(bad))
    # Visible previous frame digest mismatch.
    bad = bytearray(f2[:118])
    bad[107] ^= 0x01
    expect_partial(bytes(bad))
    # Visible collection start regression against the prior frame.
    bad = bytearray(f2[:105])
    bad[91:99] = struct.pack(">d", 49.0)
    expect_partial(bytes(bad))
    # Visible collection end before start.
    bad = bytearray(f2[:110])
    bad[99:107] = struct.pack(">d", 40.0)
    expect_partial(bytes(bad))
    # Visible non-finite / negative-zero start is impossible.
    bad = bytearray(f2[:105])
    bad[91:99] = struct.pack(">d", float("nan"))
    expect_partial(bytes(bad))
    bad = bytearray(f2[:105])
    bad[91:99] = struct.pack(">d", -0.0)
    expect_partial(bytes(bad))

    # A consistent 10-byte prefix has no length header: conservative charge.
    path.write_bytes(f1 + f2[:10])
    conservative = stream.inspect_sample_stream(
        stream_dir, reservation, positions=1
    )
    assert conservative.state == "torn"
    assert conservative.complete_count == 1
    assert conservative.partial_bytes == 10
    assert conservative.torn_intended_bytes is None
    assert conservative.charged_bytes == len(f1) + 4_096

    # A consistent longer prefix uses its valid length header.
    path.write_bytes(f1 + f2[:150])
    exact = stream.inspect_sample_stream(
        stream_dir, reservation, positions=1
    )
    assert exact.state == "torn"
    assert exact.complete_count == 1
    assert exact.partial_bytes == 150
    assert exact.torn_intended_bytes == len(f2)
    assert exact.charged_bytes == len(f1) + len(f2)


# --------------------------------------------------------------------------- #
# Scope, unreserved budget, exclusive creation and directory safety
# --------------------------------------------------------------------------- #


def test_scope_unreserved_exclusive_create_and_directory_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream_dir, reservation, allowance = _scope(
        tmp_path, "scope", kind="reference", positions=1
    )
    manifest = reservation.manifest_sha256
    slot = reservation.record_sha256

    with pytest.raises(quota.QuotaError) as excinfo:
        stream.SampleStreamWriter(
            stream_dir, reservation, quota.AttemptAllowance("action", 1)
        )
    assert excinfo.value.classification == "allowance_kind_mismatch"
    with pytest.raises(TypeError):
        stream.SampleStreamWriter(stream_dir, reservation, "not-an-allowance")

    # Fresh uncharged allowance is rejected before any target open.
    fresh_dir = tmp_path / "fresh-samples"
    fresh_dir.mkdir()
    fresh = quota.AttemptAllowance("reference", 1)
    opened: list[object] = []
    real_open = os.open

    def tracking_open(path: Any, flags: int, *args: Any) -> int:
        opened.append(path)
        return real_open(path, flags, *args)

    with monkeypatch.context() as mp:
        mp.setattr(stream.os, "open", tracking_open)
        _expect_quota(
            lambda: stream.SampleStreamWriter(fresh_dir, reservation, fresh),
            "allowance_unreserved",
        )
    assert opened == []
    assert list(fresh_dir.iterdir()) == []
    fresh_usage = fresh.usage()
    assert fresh_usage.reservation_attempted is False
    assert fresh_usage.samples_used == 0
    assert fresh_usage.sample_bytes_used == 0
    assert fresh_usage.supervisor_framing_used == 0

    # Tampered or malformed reservations are rejected.
    tampered = dataclasses.replace(reservation, name="reference-999.slot")
    _expect_quota(
        lambda: stream.SampleStreamWriter(fresh_dir, tampered, allowance),
        "reservation_invalid",
    )
    with pytest.raises(TypeError):
        stream.SampleStreamWriter(fresh_dir, "not-a-reservation", allowance)
    with pytest.raises(TypeError):
        stream.inspect_sample_stream(fresh_dir, "not-a-reservation", positions=1)

    # Exclusive creation: one writer, then refuses overwrite/resume.
    sample = _sample(1, None, manifest=manifest, slot=slot)
    raw = codec.encode_sample(sample)
    with stream.SampleStreamWriter(stream_dir, reservation, allowance) as writer:
        writer.append(sample)
    target = _path(stream_dir, reservation)
    assert target.read_bytes() == raw
    _expect_quota(
        lambda: stream.SampleStreamWriter(stream_dir, reservation, allowance),
        "stream_exists",
    )
    assert target.read_bytes() == raw
    assert sorted(entry.name for entry in stream_dir.iterdir()) == [
        target.name
    ]

    # A pre-existing canonical file is never overwritten.
    pre_dir, pre_res, pre_allow = _scope(
        tmp_path, "preexisting", kind="reference", positions=1
    )
    pre_path = _path(pre_dir, pre_res)
    pre_path.write_bytes(b"preexisting")
    _expect_quota(
        lambda: stream.SampleStreamWriter(pre_dir, pre_res, pre_allow),
        "stream_exists",
    )
    assert pre_path.read_bytes() == b"preexisting"

    # Directory entry safety for both writer and inspector.
    extra_dir = tmp_path / "extra-samples"
    extra_dir.mkdir()
    (extra_dir / "notes.txt").write_text("x", encoding="ascii")
    _expect_quota(
        lambda: stream.inspect_sample_stream(extra_dir, reservation, positions=1),
        "unexpected_entry",
    )
    _expect_quota(
        lambda: stream.SampleStreamWriter(extra_dir, reservation, allowance),
        "unexpected_entry",
    )

    alias_dir = tmp_path / "alias-samples"
    alias_dir.mkdir()
    (alias_dir / "Reference-000.samples").write_bytes(b"")
    _expect_quota(
        lambda: stream.inspect_sample_stream(alias_dir, reservation, positions=1),
        "unexpected_entry",
    )
    _expect_quota(
        lambda: stream.SampleStreamWriter(alias_dir, reservation, allowance),
        "unexpected_entry",
    )

    subdir_dir = tmp_path / "subdir-samples"
    subdir_dir.mkdir()
    (subdir_dir / "reference-000.samples").mkdir()
    _expect_quota(
        lambda: stream.inspect_sample_stream(subdir_dir, reservation, positions=1),
        "non_regular_entry",
    )

    linked = _path(stream_dir, reservation)
    os.link(linked, tmp_path / "outside-hardlink")
    _expect_quota(
        lambda: stream.inspect_sample_stream(stream_dir, reservation, positions=1),
        "multiply_linked_entry",
    )
    os.unlink(tmp_path / "outside-hardlink")

    file_root = tmp_path / "not-a-directory"
    file_root.write_bytes(b"x")
    with pytest.raises(ValueError):
        stream.inspect_sample_stream(Path("relative-samples"), reservation, positions=1)
    _expect_quota(
        lambda: stream.inspect_sample_stream(file_root, reservation, positions=1),
        "directory_not_directory",
    )
    _expect_quota(
        lambda: stream.SampleStreamWriter(
            tmp_path / "missing-samples", reservation, allowance
        ),
        "directory_missing",
    )
    junction = tmp_path / "junction-samples"
    _make_junction(junction, stream_dir)
    _expect_quota(
        lambda: stream.inspect_sample_stream(junction, reservation, positions=1),
        "directory_link",
    )

    bounded_dir = tmp_path / "bounded-samples"
    bounded_dir.mkdir()
    for index in range(quota.MAX_ATTEMPTS + 1):
        (bounded_dir / f"x{index:03d}.tmp").write_bytes(b"")
    _expect_quota(
        lambda: stream.inspect_sample_stream(bounded_dir, reservation, positions=1),
        "directory_file_bound",
    )

    # Another reservation with same kind/name but different manifest conflicts.
    other_dir, other_res, other_allowance = _scope(
        tmp_path, "other-scope", kind="reference", positions=1
    )
    with stream.SampleStreamWriter(
        other_dir, other_res, other_allowance
    ) as other_writer:
        other_manifest = other_res.manifest_sha256
        other_slot = other_res.record_sha256
        other_writer.append(
            _sample(1, None, manifest=other_manifest, slot=other_slot)
        )
    _expect_quota(
        lambda: stream.inspect_sample_stream(stream_dir, other_res, positions=1),
        "record_invalid",
    )


def test_writer_bindings_sequence_time_types_and_no_charge_on_rejection(
    tmp_path: Path,
) -> None:
    stream_dir, reservation, allowance = _scope(
        tmp_path, "writer-reject", kind="reference", positions=1
    )
    manifest = reservation.manifest_sha256
    slot = reservation.record_sha256
    with stream.SampleStreamWriter(stream_dir, reservation, allowance) as writer:
        usage0 = allowance.usage()
        with pytest.raises(TypeError):
            writer.append(object())
        with pytest.raises(TypeError):
            writer.append(None)
        bad_binding_calls = (
            (
                _sample(1, None, kind="action", manifest=manifest, slot=slot),
                "kind_mismatch",
            ),
            (
                _sample(1, None, ordinal=1, manifest=manifest, slot=slot),
                "ordinal_mismatch",
            ),
            (
                _sample(1, None, manifest="c" * 64, slot=slot),
                "manifest_mismatch",
            ),
            (
                _sample(1, None, manifest=manifest, slot="f" * 64),
                "slot_mismatch",
            ),
            (
                _sample(2, "c" * 64, manifest=manifest, slot=slot),
                "sequence_mismatch",
            ),
        )
        for sample, classification in bad_binding_calls:
            _expect_quota(lambda sample=sample: writer.append(sample), classification)
        assert allowance.usage() == usage0
        assert writer.poisoned is False
        assert _path(stream_dir, reservation).stat().st_size == 0

        s1 = _sample(1, None, manifest=manifest, slot=slot, start=5.0, end=8.0)
        ack1 = writer.append(s1)
        usage1 = allowance.usage()
        assert usage1.samples_used == 1
        assert usage1.sample_bytes_used == ack1.encoded_bytes
        size1 = _path(stream_dir, reservation).stat().st_size
        assert size1 == ack1.encoded_bytes

        # Sequence and chain rejections after the first frame.
        _expect_quota(
            lambda: writer.append(
                _sample(1, None, manifest=manifest, slot=slot)
            ),
            "sequence_mismatch",
        )
        _expect_quota(
            lambda: writer.append(
                _sample(3, ack1.sha256, manifest=manifest, slot=slot)
            ),
            "sequence_mismatch",
        )
        _expect_quota(
            lambda: writer.append(
                _sample(2, "d" * 64, manifest=manifest, slot=slot)
            ),
            "chain_mismatch",
        )
        # Time regressions: start regresses; end regresses.
        _expect_quota(
            lambda: writer.append(
                _sample(
                    2,
                    ack1.sha256,
                    manifest=manifest,
                    slot=slot,
                    start=4.0,
                    end=9.0,
                )
            ),
            "time_regression",
        )
        _expect_quota(
            lambda: writer.append(
                _sample(
                    2,
                    ack1.sha256,
                    manifest=manifest,
                    slot=slot,
                    start=5.0,
                    end=7.0,
                )
            ),
            "time_regression",
        )
        assert allowance.usage() == usage1
        assert _path(stream_dir, reservation).stat().st_size == size1
        assert writer.poisoned is False
        assert writer.next_sequence == 2
        assert writer.head == ack1.sha256

        s2 = _sample(
            2,
            ack1.sha256,
            manifest=manifest,
            slot=slot,
            start=8.0,
            end=11.0,
        )
        ack2 = writer.append(s2)
        assert ack2.previous_sha256 == ack1.sha256
        assert allowance.usage().samples_used == 2
        assert writer.next_sequence == 3

    # Inspector argument validation and anchor pairing.
    for bad_positions in (True, 1.0, "1", None):
        with pytest.raises(TypeError):
            stream.inspect_sample_stream(
                stream_dir, reservation, positions=bad_positions
            )
    for bad_positions in (-1, 40):
        with pytest.raises(ValueError):
            stream.inspect_sample_stream(
                stream_dir, reservation, positions=bad_positions
            )
    stream.inspect_sample_stream(
        stream_dir,
        reservation,
        positions=1,
        expected_count=2,
        expected_final_sha256=ack2.sha256,
    )
    with pytest.raises(ValueError):
        stream.inspect_sample_stream(
            stream_dir,
            reservation,
            positions=1,
            expected_count=2,
        )
    with pytest.raises(ValueError):
        stream.inspect_sample_stream(
            stream_dir,
            reservation,
            positions=1,
            expected_final_sha256=ack2.sha256,
        )
    for call in (
        lambda: stream.inspect_sample_stream(
            stream_dir,
            reservation,
            positions=1,
            expected_count=True,
            expected_final_sha256=ack2.sha256,
        ),
        lambda: stream.inspect_sample_stream(
            stream_dir,
            reservation,
            positions=1,
            expected_count=-1,
            expected_final_sha256=ack2.sha256,
        ),
        lambda: stream.inspect_sample_stream(
            stream_dir,
            reservation,
            positions=1,
            expected_count=500,
            expected_final_sha256=ack2.sha256,
        ),
        lambda: stream.inspect_sample_stream(
            stream_dir,
            reservation,
            positions=1,
            expected_count=0,
            expected_final_sha256="a" * 64,
        ),
        lambda: stream.inspect_sample_stream(
            stream_dir,
            reservation,
            positions=1,
            expected_count=2,
            expected_final_sha256=None,
        ),
        lambda: stream.inspect_sample_stream(
            stream_dir,
            reservation,
            positions=1,
            expected_count=2,
            expected_final_sha256="not-hex",
        ),
    ):
        with pytest.raises((TypeError, ValueError)):
            call()


def test_reentry_wrong_thread_handle_cleanup_and_allowance_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, reservation, allowance = _scope(
        tmp_path, "reentry", kind="reference", positions=0
    )
    manifest = reservation.manifest_sha256
    slot = reservation.record_sha256
    writer = stream.SampleStreamWriter(directory, reservation, allowance)
    with writer:
        s1 = _failed_sample(1, None, manifest=manifest, slot=slot)
        writer.append(s1)
        nested: list[BaseException] = []
        real_write = os.write
        patched = False

        def reenter(fd: int, data: bytes) -> int:
            nonlocal patched
            if not patched:
                patched = True
                try:
                    writer.append(
                        _failed_sample(2, writer.head, manifest=manifest, slot=slot)
                    )
                except BaseException as exc:
                    nested.append(exc)
            return real_write(fd, data)

        with monkeypatch.context() as mp:
            mp.setattr(stream.os, "write", reenter)
            s2 = _failed_sample(2, writer.head, manifest=manifest, slot=slot)
            writer.append(s2)
        assert len(nested) == 1
        assert isinstance(nested[0], quota.QuotaError)
        assert nested[0].classification == "stream_reentry"
        assert allowance.usage().samples_used == 2

        thread_errors: list[BaseException] = []

        def other_thread() -> None:
            try:
                writer.append(
                    _failed_sample(3, writer.head, manifest=manifest, slot=slot)
                )
            except BaseException as exc:
                thread_errors.append(exc)

        thread = threading.Thread(target=other_thread)
        thread.start()
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert len(thread_errors) == 1
        assert isinstance(thread_errors[0], quota.QuotaError)
        assert thread_errors[0].classification == "stream_wrong_thread"
        assert allowance.usage().samples_used == 2
    assert writer.closed is True
    with pytest.raises(quota.QuotaError) as closed_exc:
        writer.append(_failed_sample(3, writer.head, manifest=manifest, slot=slot))
    assert closed_exc.value.classification == "stream_closed"

    # Wrong-thread __enter__ is also rejected.
    thread_enter: list[BaseException | bool] = []
    dir2, res2, allow2 = _scope(
        tmp_path, "enter-thread", kind="reference", positions=0
    )
    writer2 = stream.SampleStreamWriter(dir2, res2, allow2)

    def enter_other() -> None:
        try:
            writer2.__enter__()
        except BaseException as exc:
            thread_enter.append(exc)
        else:
            thread_enter.append(True)

    thread = threading.Thread(target=enter_other)
    thread.start()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert len(thread_enter) == 1
    assert isinstance(thread_enter[0], quota.QuotaError)
    assert thread_enter[0].classification == "stream_wrong_thread"
    writer2.close()

    # Repeated open/read/close leaves no owned handle open.
    scopes = [
        _scope(tmp_path, f"handles-{index}", kind="reference", positions=0)
        for index in range(3)
    ]
    opened: list[int] = []
    closed: list[int] = []
    real_open = os.open
    real_close = os.close

    def tracked_open(path: Any, flags: int, *args: Any) -> int:
        fd = real_open(path, flags, *args)
        opened.append(fd)
        return fd

    def tracked_close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)

    with monkeypatch.context() as mp:
        mp.setattr(stream.os, "open", tracked_open)
        mp.setattr(stream.os, "close", tracked_close)
        for stream_dir, res, allow in scopes:
            with stream.SampleStreamWriter(stream_dir, res, allow) as handle:
                handle.append(
                    _failed_sample(
                        1,
                        None,
                        manifest=res.manifest_sha256,
                        slot=res.record_sha256,
                    )
                )
            stream.inspect_sample_stream(stream_dir, res, positions=0)
    assert len(opened) == len(closed) == 6
    assert sorted(opened) == sorted(closed)

    # Exact allowance slot boundary at positions=0 (87 slots) without many fsyncs.
    boundary_dir, boundary_res, boundary_allow = _scope(
        tmp_path, "boundary", kind="reference", positions=0
    )
    assert boundary_allow.sample_limit == 87
    for _ in range(86):
        boundary_allow.charge_sample(1)
    b_manifest = boundary_res.manifest_sha256
    b_slot = boundary_res.record_sha256
    with stream.SampleStreamWriter(
        boundary_dir, boundary_res, boundary_allow
    ) as writer:
        first = _failed_sample(1, None, manifest=b_manifest, slot=b_slot)
        ack = writer.append(first)
        assert boundary_allow.usage().samples_used == 87
        assert boundary_allow.usage().sample_bytes_used == 86 * 1 + len(
            codec.encode_sample(first)
        )
        second = _failed_sample(2, ack.sha256, manifest=b_manifest, slot=b_slot)
        _expect_quota(
            lambda: writer.append(second), "sample_slots_exhausted"
        )
        assert writer.poisoned is True
        assert boundary_allow.usage().samples_used == 87
    boundary_inv = stream.inspect_sample_stream(
        boundary_dir, boundary_res, positions=0
    )
    assert boundary_inv.state == "intact"
    assert boundary_inv.complete_count == 1

    # Already exhausted allowance refuses before any write and is poisoned.
    fault_dir, fault_res, fault_allow = _scope(
        tmp_path, "exhausted", kind="reference", positions=0
    )
    for _ in range(87):
        fault_allow.charge_sample(1)
    with stream.SampleStreamWriter(fault_dir, fault_res, fault_allow) as writer:
        _expect_quota(
            lambda: writer.append(
                _failed_sample(
                    1,
                    None,
                    manifest=fault_res.manifest_sha256,
                    slot=fault_res.record_sha256,
                )
            ),
            "sample_slots_exhausted",
        )
        assert writer.poisoned is True
        assert fault_allow.usage().samples_used == 87
        with pytest.raises(quota.QuotaError) as poisoned:
            writer.append(
                _failed_sample(
                    2,
                    "a" * 64,
                    manifest=fault_res.manifest_sha256,
                    slot=fault_res.record_sha256,
                )
            )
        assert poisoned.value.classification == "stream_poisoned"
    assert _path(fault_dir, fault_res).stat().st_size == 0
    assert stream.inspect_sample_stream(
        fault_dir, fault_res, positions=0
    ).state == "empty"


def test_injected_partial_write_fsync_setup_close_faults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Setup failure before open: no file, no charge, primary identity preserved.
    setup_dir, setup_res, setup_allow = _scope(
        tmp_path, "setup", kind="reference", positions=0
    )
    fatal = MemoryError("setup state")
    calls: list[object] = []

    def bad_open(path: Any, flags: int, *args: Any) -> int:
        calls.append(path)
        raise fatal

    with monkeypatch.context() as mp:
        mp.setattr(stream.os, "open", bad_open)
        with pytest.raises(MemoryError) as excinfo:
            stream.SampleStreamWriter(setup_dir, setup_res, setup_allow)
        assert excinfo.value is fatal
    assert len(calls) == 1
    assert list(setup_dir.iterdir()) == []
    setup_usage = setup_allow.usage()
    assert setup_usage.samples_used == 0
    assert setup_usage.supervisor_framing_used == quota.RECORD_BYTES

    scan_fatal = MemoryError("scan fault")
    with monkeypatch.context() as mp:
        mp.setattr(
            stream,
            "_scan_directory",
            lambda *args, **kwargs: (_ for _ in ()).throw(scan_fatal),
        )
        with pytest.raises(MemoryError) as excinfo:
            stream.SampleStreamWriter(setup_dir, setup_res, setup_allow)
        assert excinfo.value is scan_fatal
    assert list(setup_dir.iterdir()) == []
    assert setup_allow.usage().samples_used == 0
    # Same scope still opens cleanly afterwards.
    with stream.SampleStreamWriter(setup_dir, setup_res, setup_allow) as writer:
        writer.append(
            _failed_sample(
                1,
                None,
                manifest=setup_res.manifest_sha256,
                slot=setup_res.record_sha256,
            )
        )

    # Partial write fault after a valid 11+ byte header: exact intended charge.
    partial_dir, partial_res, partial_allow = _scope(
        tmp_path, "partial-write", kind="reference", positions=0
    )
    partial_fault = OSError("injected partial write fault")
    state = {"calls": 0}
    real_write = os.write

    def partial_then_fail(fd: int, data: bytes) -> int:
        state["calls"] += 1
        if state["calls"] == 1:
            return real_write(fd, bytes(data)[:50])
        raise partial_fault

    partial_sample = _failed_sample(
        1,
        None,
        manifest=partial_res.manifest_sha256,
        slot=partial_res.record_sha256,
    )
    partial_raw = codec.encode_sample(partial_sample)
    writer = stream.SampleStreamWriter(partial_dir, partial_res, partial_allow)
    with writer:
        with monkeypatch.context() as mp:
            mp.setattr(stream.os, "write", partial_then_fail)
            with pytest.raises(OSError) as excinfo:
                writer.append(partial_sample)
            assert excinfo.value is partial_fault
        assert writer.poisoned is True
    assert partial_allow.usage().samples_used == 1
    assert partial_allow.usage().sample_bytes_used == len(partial_raw)
    assert _path(partial_dir, partial_res).stat().st_size == 50
    partial_inv = stream.inspect_sample_stream(
        partial_dir, partial_res, positions=0
    )
    assert partial_inv.state == "torn"
    assert partial_inv.complete_count == 0
    assert partial_inv.partial_bytes == 50
    assert partial_inv.torn_intended_bytes == len(partial_raw)
    assert partial_inv.charged_slots == 1
    assert partial_inv.charged_bytes == len(partial_raw)

    # Partial write shorter than the length header: conservative 4,096 B charge.
    short_dir, short_res, short_allow = _scope(
        tmp_path, "short-header", kind="reference", positions=0
    )
    short_fault = OSError("injected short write fault")
    short_state = {"calls": 0}

    def short_then_fail(fd: int, data: bytes) -> int:
        short_state["calls"] += 1
        if short_state["calls"] == 1:
            return real_write(fd, bytes(data)[:5])
        raise short_fault

    short_sample = _failed_sample(
        1,
        None,
        manifest=short_res.manifest_sha256,
        slot=short_res.record_sha256,
    )
    short_raw = codec.encode_sample(short_sample)
    with stream.SampleStreamWriter(short_dir, short_res, short_allow) as writer:
        with monkeypatch.context() as mp:
            mp.setattr(stream.os, "write", short_then_fail)
            with pytest.raises(OSError) as excinfo:
                writer.append(short_sample)
            assert excinfo.value is short_fault
        assert writer.poisoned is True
    assert short_allow.usage().samples_used == 1
    assert short_allow.usage().sample_bytes_used == len(short_raw)
    short_inv = stream.inspect_sample_stream(
        short_dir, short_res, positions=0
    )
    assert short_inv.state == "torn"
    assert short_inv.partial_bytes == 5
    assert short_inv.torn_intended_bytes is None
    assert short_inv.charged_slots == 1
    assert short_inv.charged_bytes == quota.MAX_SAMPLE_BYTES

    # Zero/over write returns are rejected without acknowledgement.
    for label, fake_return in (("zero", 0), ("over", None)):
        zero_dir, zero_res, zero_allow = _scope(
            tmp_path, f"write-{label}", kind="reference", positions=0
        )
        zero_sample = _failed_sample(
            1,
            None,
            manifest=zero_res.manifest_sha256,
            slot=zero_res.record_sha256,
        )
        with stream.SampleStreamWriter(zero_dir, zero_res, zero_allow) as writer:
            with monkeypatch.context() as mp:
                def bad_write(fd: int, data: bytes) -> int:
                    return 0 if fake_return == 0 else len(bytes(data)) + 1
                mp.setattr(stream.os, "write", bad_write)
                with pytest.raises(quota.QuotaError) as excinfo:
                    writer.append(zero_sample)
                assert excinfo.value.classification == "stream_write_incomplete"
            assert writer.poisoned is True
        assert zero_allow.usage().samples_used == 1
        assert _path(zero_dir, zero_res).stat().st_size == 0
        zero_inv = stream.inspect_sample_stream(
            zero_dir, zero_res, positions=0
        )
        assert zero_inv.state == "empty"
        assert zero_inv.complete_count == 0

    # fsync failure: complete-looking bytes exist but no acknowledgement.
    fsync_dir, fsync_res, fsync_allow = _scope(
        tmp_path, "fsync-fail", kind="reference", positions=0
    )
    injected = OSError("injected fsync fault")
    fsync_sample = _failed_sample(
        1,
        None,
        manifest=fsync_res.manifest_sha256,
        slot=fsync_res.record_sha256,
    )
    writer = stream.SampleStreamWriter(fsync_dir, fsync_res, fsync_allow)
    with writer:
        with monkeypatch.context() as mp:
            def bad_fsync(fd: int) -> None:
                raise injected
            mp.setattr(stream.os, "fsync", bad_fsync)
            with pytest.raises(OSError) as excinfo:
                writer.append(fsync_sample)
            assert excinfo.value is injected
        assert writer.poisoned is True
        assert fsync_allow.usage().samples_used == 1
        assert fsync_allow.usage().sample_bytes_used == len(
            codec.encode_sample(fsync_sample)
        )
        with pytest.raises(quota.QuotaError) as poisoned:
            writer.append(fsync_sample)
        assert poisoned.value.classification == "stream_poisoned"
    fsync_inv = stream.inspect_sample_stream(fsync_dir, fsync_res, positions=0)
    assert fsync_inv.state == "intact"
    assert fsync_inv.complete_count == 1

    # Close failure on normal exit propagates and retains evidence.
    close_dir, close_res, close_allow = _scope(
        tmp_path, "close-fail", kind="reference", positions=0
    )
    close_fault = OSError("injected close fault")
    real_close = os.close
    with monkeypatch.context() as mp:
        def bad_close(fd: int) -> None:
            real_close(fd)
            raise close_fault
        mp.setattr(stream.os, "close", bad_close)
        writer = stream.SampleStreamWriter(close_dir, close_res, close_allow)
        with pytest.raises(OSError) as excinfo:
            with writer:
                writer.append(
                    _failed_sample(
                        1,
                        None,
                        manifest=close_res.manifest_sha256,
                        slot=close_res.record_sha256,
                    )
                )
        assert excinfo.value is close_fault
    assert writer.poisoned is True
    assert writer.closed is True
    assert _path(close_dir, close_res).stat().st_size == 175

    # Primary exception preserved even when close also fails.
    primary_dir, primary_res, primary_allow = _scope(
        tmp_path, "primary-close", kind="reference", positions=0
    )
    primary = _Cancel("primary")
    close_fault2 = OSError("secondary close fault")
    real_close2 = os.close
    with monkeypatch.context() as mp:
        def bad_close2(fd: int) -> None:
            real_close2(fd)
            raise close_fault2
        mp.setattr(stream.os, "close", bad_close2)
        writer = stream.SampleStreamWriter(
            primary_dir, primary_res, primary_allow
        )
        with pytest.raises(_Cancel) as excinfo:
            with writer:
                writer.append(
                    _failed_sample(
                        1,
                        None,
                        manifest=primary_res.manifest_sha256,
                        slot=primary_res.record_sha256,
                    )
                )
                raise primary
        assert excinfo.value is primary
        assert any(
            "sample stream close failed" in note
            for note in getattr(excinfo.value, "__notes__", [])
        )
    assert _path(primary_dir, primary_res).stat().st_size == 175

    # MemoryError and cancellation preserve identity and poison the writer.
    for label, fault in (("memory", MemoryError("oom")), ("cancel", _Cancel())):
        fault_dir, fault_res, fault_allow = _scope(
            tmp_path, f"identity-{label}", kind="reference", positions=0
        )
        writer = stream.SampleStreamWriter(fault_dir, fault_res, fault_allow)
        sample = _failed_sample(
            1,
            None,
            manifest=fault_res.manifest_sha256,
            slot=fault_res.record_sha256,
        )
        with writer:
            with monkeypatch.context() as mp:
                def bad_fsync_identity(fd: int) -> None:
                    raise fault
                mp.setattr(stream.os, "fsync", bad_fsync_identity)
                with pytest.raises(type(fault)) as excinfo:
                    writer.append(sample)
                assert excinfo.value is fault
            assert writer.poisoned is True


def test_maximum_count_offline_fixture_and_oversized_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream_dir, reservation, allowance = _scope(
        tmp_path, "max-count", kind="reference", positions=0
    )
    assert allowance.sample_limit == 87
    manifest = reservation.manifest_sha256
    slot = reservation.record_sha256
    frames = _failed_chain_frames(reservation, 87)
    assert all(len(frame) == 175 for frame in frames)
    raw = b"".join(frames)
    path = _path(stream_dir, reservation)
    path.write_bytes(raw)
    full_hash = frames[-1][-32:].hex()
    inventory = stream.inspect_sample_stream(
        stream_dir,
        reservation,
        positions=0,
        expected_count=87,
        expected_final_sha256=full_hash,
    )
    assert inventory.state == "intact"
    assert inventory.complete_count == 87
    assert inventory.complete_bytes == len(raw) == 87 * 175
    assert inventory.partial_bytes == 0
    assert inventory.torn_intended_bytes is None
    assert inventory.charged_slots == 87
    assert inventory.charged_bytes == len(raw)
    assert inventory.last_verified_sha256 == full_hash

    # One frame beyond the planned maximum is overflow.
    path.write_bytes(b"".join(_failed_chain_frames(reservation, 88)))
    _expect_quota(
        lambda: stream.inspect_sample_stream(
            stream_dir, reservation, positions=0
        ),
        "stream_overflow",
    )
    # Even a torn partial frame beyond the maximum is rejected.
    path.write_bytes(raw + b"P")
    _expect_quota(
        lambda: stream.inspect_sample_stream(
            stream_dir, reservation, positions=0
        ),
        "stream_overflow",
    )

    # 86 frames plus a valid torn 87th prefix fits the slot budget.
    frames86 = _failed_chain_frames(reservation, 86)
    raw86 = b"".join(frames86)
    # Build the 87th chained frame directly from the 86th digest and use a
    # one-byte prefix to exercise the exact last-slot torn charge.
    prev86 = frames86[-1][-32:].hex()
    s87 = _failed_sample(
        87,
        prev86,
        manifest=manifest,
        slot=slot,
        start=86.0,
        end=87.0,
    )
    f87 = codec.encode_sample(s87)
    path.write_bytes(raw86 + f87[:1])
    torn = stream.inspect_sample_stream(stream_dir, reservation, positions=0)
    assert torn.state == "torn"
    assert torn.complete_count == 86
    assert torn.complete_bytes == len(raw86)
    assert torn.partial_bytes == 1
    assert torn.torn_intended_bytes is None
    assert torn.charged_slots == 87
    assert torn.charged_bytes == len(raw86) + quota.MAX_SAMPLE_BYTES
    assert torn.charged_bytes <= allowance.sample_byte_limit

    # Oversized target evidence is rejected before any read/open of the target.
    path.write_bytes(b"\x00" * (allowance.sample_byte_limit + 1))
    read_calls: list[int] = []
    open_calls: list[object] = []
    real_read = os.read
    real_open = os.open

    def tracked_read(fd: int, size: int) -> bytes:
        read_calls.append(size)
        return real_read(fd, size)

    def tracked_open(p: Any, flags: int, *args: Any) -> int:
        open_calls.append(p)
        return real_open(p, flags, *args)

    with monkeypatch.context() as mp:
        mp.setattr(stream.os, "read", tracked_read)
        mp.setattr(stream.os, "open", tracked_open)
        _expect_quota(
            lambda: stream.inspect_sample_stream(
                stream_dir, reservation, positions=0
            ),
            "stream_oversized",
        )
    assert read_calls == []
    assert open_calls == []

    # Streaming inspection reads bounded chunks, not the whole multi-frame file.
    path.write_bytes(raw + b"")  # 15,225 bytes > 4,096
    assert len(raw) > quota.MAX_SAMPLE_BYTES
    chunk_calls: list[int] = []

    def counting_read(fd: int, size: int) -> bytes:
        chunk_calls.append(size)
        return real_read(fd, size)

    with monkeypatch.context() as mp:
        mp.setattr(stream.os, "read", counting_read)
        streamed = stream.inspect_sample_stream(
            stream_dir, reservation, positions=0
        )
    assert streamed.complete_count == 87
    assert chunk_calls
    assert max(chunk_calls) <= quota.MAX_SAMPLE_BYTES
    assert len(chunk_calls) > 1


def test_revision1_overlap_impossible_visible_framing_and_length_contradictions(
    tmp_path: Path,
) -> None:
    stream_dir, reservation, allowance = _scope(
        tmp_path, "r1", kind="reference", positions=1
    )
    manifest = reservation.manifest_sha256
    slot = reservation.record_sha256
    path = _path(stream_dir, reservation)

    first = _failed_sample(
        1, None, manifest=manifest, slot=slot, start=1.0, end=3.0
    )
    f = codec.encode_sample(first)
    head = f[-32:].hex()
    second = _failed_sample(
        2, head, manifest=manifest, slot=slot, start=3.0, end=4.0
    )
    g = codec.encode_sample(second)
    overlap = _failed_sample(
        2, head, manifest=manifest, slot=slot, start=2.0, end=4.0
    )
    o = codec.encode_sample(overlap)
    assert len(f) == len(g) == len(o) == 175

    # Writer rejects overlap [1,3] followed by [2,4]; equal endpoint [3,4] works.
    with stream.SampleStreamWriter(stream_dir, reservation, allowance) as writer:
        writer.append(first)
        _expect_quota(lambda: writer.append(overlap), "time_regression")
        assert allowance.usage().samples_used == 1
        assert writer.poisoned is False
        assert writer.next_sequence == 2
        assert path.stat().st_size == len(f)
        ack = writer.append(second)
        assert ack.sequence == 2
        assert allowance.usage().samples_used == 2
        assert path.stat().st_size == len(f) + len(g)

    def inspect() -> stream.SampleStreamInventory:
        return stream.inspect_sample_stream(
            stream_dir, reservation, positions=1
        )

    # Complete reader overlap and visible torn tail overlap are rejected.
    path.write_bytes(f + o)
    _expect_quota(inspect, "time_regression")
    path.write_bytes(f + o[:100])
    _expect_quota(inspect, "partial_invalid")

    # Visible v1 framing/binding/enum/tag/null/digest contradictions rejected.
    cases: list[tuple[str, bytes, str]] = [
        ("oversize_1704", f[:9] + (1_704).to_bytes(2, "big"), "record_invalid"),
        ("ordinal_high", f[:12] + b"\x01", "partial_invalid"),
        ("unknown_reason", f[:80] + b"\xff", "partial_invalid"),
        ("invalid_classification", f[:81] + b"\x04" + f[82:143], "partial_invalid"),
        (
            "classification_mismatch",
            f[:81] + b"\x01" + f[82:143],
            "partial_invalid",
        ),
        ("invalid_host_tag", f[:139] + b"\xff", "partial_invalid"),
        ("absent_host_tag", f[:139] + b"\x01", "partial_invalid"),
        ("invalid_invocation_tag", f[:140] + b"\x06", "partial_invalid"),
        (
            "event_unknown",
            f[:82] + b"\x09" + f[83:91],
            "partial_invalid",
        ),
        (
            "event_nonzero_zero_sequence",
            f[:82] + b"\x01" + f[83:91],
            "partial_invalid",
        ),
        (
            "event_zero_nonzero_sequence",
            f[:83] + b"\x01" + f[84:91],
            "partial_invalid",
        ),
        (
            "bad_digest_prefix",
            f[:143] + bytes((f[143] ^ 1,)),
            "partial_invalid",
        ),
        (
            "hidden_second_record",
            f[:9] + (651).to_bytes(2, "big") + f[11:] + g,
            "partial_invalid",
        ),
    ]
    for mode, data, classification in cases:
        path.write_bytes(data)
        try:
            _expect_quota(inspect, classification)
        except AssertionError as exc:
            raise AssertionError(mode) from exc

    # A populated frame's genuine cuts remain accepted (visible payload bounds
    # and complete-body decoder path with computed digest for validation only).
    populated = _sample(1, None, manifest=manifest, slot=slot)
    p_raw = codec.encode_sample(populated)
    assert len(p_raw) == 575
    for cut, expected_partial, expected_charge in (
        (400, 400, 575),
        (500, 500, 575),
        (543, 543, 575),
        (550, 550, 575),
        (574, 574, 575),
    ):
        path.write_bytes(p_raw[:cut])
        torn = inspect()
        assert torn.state == "torn", cut
        assert torn.complete_count == 0
        assert torn.partial_bytes == expected_partial
        assert torn.torn_intended_bytes == 575
        assert torn.charged_bytes == expected_charge
        assert torn.last_verified_sha256 is None

    # Length contradiction on a populated frame (declared 651 vs exact 575).
    mutated = bytearray(p_raw)
    mutated[9:11] = (651).to_bytes(2, "big")
    path.write_bytes(bytes(mutated))
    _expect_quota(inspect, "partial_invalid")

    # Visible payload count/sequence contradictions are rejected too.
    prefix = bytearray(p_raw[:240])
    prefix[233] = 5  # host adapter_count out of 1..4
    path.write_bytes(bytes(prefix))
    _expect_quota(inspect, "partial_invalid")

    prefix = bytearray(p_raw[:240])
    prefix[143:145] = (2).to_bytes(2, "big")  # host sequence != sample sequence
    path.write_bytes(bytes(prefix))
    _expect_quota(inspect, "partial_invalid")

    prefix = bytearray(p_raw[:420])
    prefix[377] = 17  # invocation job member_count > 16 (job starts at 375)
    path.write_bytes(bytes(prefix))
    _expect_quota(inspect, "partial_invalid")


def test_revision2_early_visible_framing_and_nested_bounds(tmp_path: Path) -> None:
    stream_dir, reservation, _ = _scope(
        tmp_path, "r2", kind="reference", positions=1
    )
    manifest = reservation.manifest_sha256
    slot = reservation.record_sha256
    path = _path(stream_dir, reservation)
    populated = _sample(1, None, manifest=manifest, slot=slot)
    p_raw = codec.encode_sample(populated)
    failed = codec.encode_sample(
        _failed_sample(1, None, manifest=manifest, slot=slot)
    )
    assert len(p_raw) == 575 and len(failed) == 175

    def inspect() -> stream.SampleStreamInventory:
        return stream.inspect_sample_stream(
            stream_dir, reservation, positions=1
        )

    large_length = bytearray(p_raw[:378])
    large_length[9:11] = (1_400).to_bytes(2, "big")
    large_length[377] = 0  # invocation member_count zero lowers payload max

    priority = bytearray(p_raw[:400])
    priority[375] = 2  # job status incomplete while dropped/active/listed say ok

    flags = bytearray(p_raw[:411])
    flags[410] = 1  # first visible flag byte contradicts 0x2200

    cases: list[tuple[str, bytes]] = [
        ("length_high_byte", failed[:9] + b"\xff"),
        ("host_sequence_early", p_raw[:144] + b"\x02"),
        ("unknown_job_status", p_raw[:375] + b"\xff"),
        ("job_member_count_17", p_raw[:377] + b"\x11"),
        ("unknown_member_code", p_raw[:418] + b"\xff"),
        ("zero_count_large_length", bytes(large_length)),
        ("owner_member_code_early", p_raw[:517] + b"\xff"),
        ("job_status_mismatch_early", bytes(priority)),
        ("job_flags_mismatch_early", bytes(flags)),
    ]
    for mode, data in cases:
        path.write_bytes(data)
        try:
            _expect_quota(inspect, "partial_invalid")
        except AssertionError as exc:
            raise AssertionError(mode) from exc

    # Genuine short prefixes around those fields remain valid torn frames
    # with conservative charging until the length header is fully visible.
    path.write_bytes(failed[:10])
    short = inspect()
    assert short.state == "torn"
    assert short.partial_bytes == 10
    assert short.torn_intended_bytes is None
    assert short.charged_bytes == 4_096

    path.write_bytes(failed[:11])
    header = inspect()
    assert header.state == "torn"
    assert header.partial_bytes == 11
    assert header.torn_intended_bytes == 175
    assert header.charged_bytes == 175

    path.write_bytes(p_raw[:145])
    host_prefix = inspect()
    assert host_prefix.state == "torn"
    assert host_prefix.partial_bytes == 145
    assert host_prefix.torn_intended_bytes == 575
    assert host_prefix.charged_bytes == 575

    path.write_bytes(p_raw[:378])
    count_prefix = inspect()
    assert count_prefix.state == "torn"
    assert count_prefix.partial_bytes == 378
    assert count_prefix.torn_intended_bytes == 575
    assert count_prefix.charged_bytes == 575
