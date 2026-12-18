"""Synthetic temp-only tests for PRISM-TASK-0051 offline reconciliation."""

from __future__ import annotations

import dataclasses
import hashlib
import os
from pathlib import Path
from typing import Any

import pytest

from prism import attribution_events as events
from prism import attribution_handoff as handoff
from prism import attribution_quota as quota
from prism import attribution_reconciliation as recon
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


def _member(pid: int = 10) -> MemberObservation:
    return MemberObservation(
        pid=pid,
        creation_time=100,
        working_set_bytes=1000,
        private_bytes=500,
        status="ok",
        diagnostic=None,
    )


def _job(members: tuple[MemberObservation, ...] | None = None) -> JobSample:
    members = (_member(10),) if members is None else tuple(members)
    return JobSample(
        status="ok",
        dropped_observations=0,
        members=members,
        active_member_count=len(members),
        total_processes=len(members),
        terminated_processes=0,
        listed_member_count=len(members),
        peak_job_commit_bytes=1234,
        job_memory_limit_bytes=1 << 30,
        limit_flags=_FLAGS,
    )


def _sample(
    sequence: int,
    previous: str | None,
    *,
    kind: str,
    ordinal: int,
    manifest: str,
    slot: str,
    reason: str = "periodic",
) -> codec.ResourceSample:
    start = 10.0 * (sequence - 1)
    end = start + 3.0
    return codec.ResourceSample(
        kind=kind,
        ordinal=ordinal,
        manifest_sha256=manifest,
        slot_sha256=slot,
        sequence=sequence,
        reason=reason,
        classification="complete",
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
        invocation=_job(),
        invocation_failure=None,
        observer=_job((_member(20),)),
        observer_failure=None,
        owner=_member(30),
        owner_failure=None,
    )


def _snapshot(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            result[str(path.relative_to(root))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return result


def _write_events(
    writer: events.EventJournalWriter,
    *,
    positions: int,
    sample_count: int,
    plan: str,
) -> tuple[int, str | None]:
    state: dict[str, Any] = {
        "count": 0,
        "head": None,
        "time": 1.0,
        "sample_index": 0,
    }

    def add(record_type: str, **kwargs: Any) -> events.EventRecord:
        state["time"] += 0.01
        record = writer.append(record_type, state["time"], **kwargs)
        state["count"] += 1
        state["head"] = record.current_hash
        return record

    def ref() -> int | None:
        if sample_count == 0:
            return None
        value = 1 + (state["sample_index"] % sample_count)
        state["sample_index"] += 1
        return value

    def begin() -> None:
        add("start")
        add("release")

    def gate(
        seq: int,
        position: int | None,
        sample: int | None,
        *,
        disposition: str = "approved",
    ) -> None:
        add(
            "gate_request",
            event="position",
            channel_sequence=seq,
            position=position,
            sample_sequence=sample,
            deadline=500.0,
        )
        add(
            "gate_disposition",
            event="position",
            channel_sequence=seq,
            position=position,
            sample_sequence=sample,
            deadline=500.0,
            disposition=disposition,
        )

    if plan in ("clean", "no_closure", "wrong_sample_ref"):
        begin()
        seq = 1
        for position in range(1, positions + 1):
            gate(seq, position, ref())
            seq += 1
        if plan == "wrong_sample_ref":
            gate(seq, 1, sample_count + 1)
            seq += 1
        add(
            "finish_request",
            event="finish",
            channel_sequence=seq,
            deadline=410.0,
            sample_sequence=ref(),
        )
        add(
            "finish_response",
            event="finish",
            channel_sequence=seq,
            deadline=410.0,
            sample_sequence=ref(),
        )
        add("exit")
        add("drain")
        if plan != "no_closure":
            add("closure")
    elif plan == "pending_gate":
        begin()
        add(
            "gate_request",
            event="position",
            channel_sequence=1,
            position=1 if positions else None,
            sample_sequence=ref(),
            deadline=500.0,
        )
        add("closure")
    elif plan == "pending_finish":
        begin()
        add(
            "finish_request",
            event="finish",
            channel_sequence=1,
            deadline=410.0,
            sample_sequence=ref(),
        )
        add("closure")
    elif plan == "fault":
        begin()
        add("fault", fault="interrupted")
        add("exit")
        add("drain")
        add("closure")
    elif plan == "denied":
        begin()
        gate(1, 1 if positions else None, ref(), disposition="denied")
        add("exit")
        add("drain")
        add("closure")
    else:
        raise ValueError(f"unknown event plan: {plan}")
    return state["count"], state["head"]


@dataclasses.dataclass
class _Built:
    root: Path
    slots: Path
    claims: Path
    attempts: list[dict[str, Any]]
    expectations: tuple[recon.TransferExpectation, ...]
    final_digest: str


def _build_history(
    tmp_path: Path,
    specs: list[dict[str, Any]] | None = None,
    *,
    label: str = "history",
) -> _Built:
    base = tmp_path / label
    slots = base / "slots"
    claims = base / "claims"
    slots.mkdir(parents=True)
    claims.mkdir(parents=True)
    attempts: list[dict[str, Any]] = []
    expectations: list[recon.TransferExpectation] = []
    for index, spec in enumerate(specs or []):
        kind = spec.get("kind", "reference")
        positions = spec.get("positions", 0)
        sample_count = spec.get("samples", 0)
        reasons = spec.get("reasons")
        sample_factory = spec.get("sample_factory")
        plan = spec.get("plan", "clean")
        sample_dir = base / f"attempt-{index}-samples"
        event_dir = base / f"attempt-{index}-events"
        sample_dir.mkdir()
        event_dir.mkdir()
        inventory = quota.inventory_slots(slots)
        prior = quota.PriorCharges(
            consumed_reference_attempts=inventory.reference_count,
            consumed_action_attempts=inventory.action_count,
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
            supervisor_framing_bytes=(
                inventory.total_count * recon.TRANSFER_FRAMING_BYTES
            ),
            invocation_log_bytes=0,
            binding_bytes=0,
            common_report_bytes=0,
            orphan_bytes=0,
        )
        suffix = quota.RemainingSuffix(
            reference_attempts=1 if kind == "reference" else 0,
            action_attempts=1 if kind == "action" else 0,
            reference_positions=positions if kind == "reference" else 0,
            action_positions=positions if kind == "action" else 0,
        )
        ordinal = inventory.next_ordinal(kind)
        manifest = _digest(f"{label}:manifest:{index}:{kind}:{ordinal}")
        binding = handoff.reserve_observer_handoff(
            slots,
            prior=prior,
            suffix=suffix,
            remaining_common_report_bytes=0,
            kind=kind,
            ordinal=ordinal,
            planned_positions=positions,
            manifest_sha256=manifest,
            expected_inventory_digest=inventory.digest,
        )
        authority = handoff.claim_observer_handoff(
            binding.to_bytes(),
            expected_digest=binding.digest,
            launch_binding=handoff.LaunchBinding(
                kind=kind,
                ordinal=ordinal,
                planned_positions=positions,
                manifest_sha256=manifest,
            ),
            slot_directory=slots,
            claims_directory=claims,
            samples_directory=sample_dir,
            events_directory=event_dir,
        )
        reservation = authority.reservation
        allowance = authority.allowance

        sample_bytes = 0
        sample_head: str | None = None
        sample_writer = stream.SampleStreamWriter(
            sample_dir, reservation, allowance
        )
        try:
            for sequence in range(1, sample_count + 1):
                kwargs = {
                    "kind": kind,
                    "ordinal": ordinal,
                    "manifest": manifest,
                    "slot": reservation.record_sha256,
                }
                if sample_factory is not None:
                    sample = sample_factory(sequence, sample_head, **kwargs)
                elif reasons is not None:
                    sample = _sample(
                        sequence,
                        sample_head,
                        reason=reasons[sequence - 1],
                        **kwargs,
                    )
                else:
                    sample = _sample(sequence, sample_head, **kwargs)
                frame = sample_writer.append(sample)
                sample_bytes += frame.encoded_bytes
                sample_head = frame.sha256
        finally:
            sample_writer.close()

        event_writer = events.EventJournalWriter(
            event_dir, reservation, allowance
        )
        try:
            event_count, event_head = _write_events(
                event_writer,
                positions=positions,
                sample_count=sample_count,
                plan=plan,
            )
        finally:
            event_writer.close()

        expectation = recon.TransferExpectation(
            handoff_digest=binding.digest,
            kind=kind,
            ordinal=ordinal,
            manifest_sha256=manifest,
            planned_positions=positions,
            sample_directory=sample_dir,
            event_directory=event_dir,
            sample_count=sample_count,
            sample_head=sample_head,
            event_count=event_count,
            event_head=event_head,
        )
        expectations.append(expectation)
        attempts.append(
            {
                "binding": binding,
                "reservation": reservation,
                "expectation": expectation,
                "sample_dir": sample_dir,
                "event_dir": event_dir,
                "sample_file": sample_dir
                / stream.sample_stream_name(kind, ordinal),
                "event_file": event_dir / events.journal_name(kind, ordinal),
                "claim_file": claims / handoff._claim_name(kind, ordinal),
                "sample_bytes": sample_bytes,
                "event_bytes": event_count * events.EVENT_RECORD_BYTES,
            }
        )
    final_digest = quota.inventory_slots(slots).digest
    return _Built(
        root=base,
        slots=slots,
        claims=claims,
        attempts=attempts,
        expectations=tuple(expectations),
        final_digest=final_digest,
    )


def _reconcile(
    built: _Built,
    *,
    expectations: tuple[recon.TransferExpectation, ...] | None = None,
    digest: str | None = None,
    slots: Path | None = None,
    claims: Path | None = None,
) -> recon.ReconciliationResult:
    return recon.reconcile_transfer_history(
        built.slots if slots is None else slots,
        built.claims if claims is None else claims,
        expected_final_inventory_digest=(
            built.final_digest if digest is None else digest
        ),
        expectations=built.expectations if expectations is None else expectations,
    )


def test_mixed_interleaved_valid_history_returns_exact_totals(
    tmp_path: Path,
) -> None:
    built = _build_history(
        tmp_path,
        [
            {"kind": "reference", "positions": 0, "samples": 1},
            {"kind": "action", "positions": 2, "samples": 1},
            {"kind": "reference", "positions": 1, "samples": 0},
        ],
    )
    before = _snapshot(tmp_path)
    result = _reconcile(built)
    assert _snapshot(tmp_path) == before

    ref_attempts = [
        attempt for attempt in built.attempts if attempt["binding"].kind == "reference"
    ]
    action_attempts = [
        attempt for attempt in built.attempts if attempt["binding"].kind == "action"
    ]
    assert result.reference.attempts == 2
    assert result.reference.sample_count == 1
    assert result.reference.sample_bytes == sum(
        attempt["sample_bytes"] for attempt in ref_attempts
    )
    assert result.reference.event_count == sum(
        attempt["expectation"].event_count for attempt in ref_attempts
    )
    assert result.reference.event_bytes == sum(
        attempt["event_bytes"] for attempt in ref_attempts
    )
    assert result.reference.supervisor_framing_bytes == 2 * 249 == 498
    assert result.action.attempts == 1
    assert result.action.sample_count == 1
    assert result.action.sample_bytes == action_attempts[0]["sample_bytes"]
    assert result.action.event_count == action_attempts[0]["expectation"].event_count
    assert result.action.event_bytes == action_attempts[0]["event_bytes"]
    assert result.action.supervisor_framing_bytes == 249
    assert result.total_attempts == 3
    assert result.total_sample_count == 2
    assert result.total_sample_bytes == (
        result.reference.sample_bytes + result.action.sample_bytes
    )
    assert result.total_event_count == (
        result.reference.event_count + result.action.event_count
    )
    assert result.total_event_bytes == (
        result.reference.event_bytes + result.action.event_bytes
    )
    assert result.total_supervisor_framing_bytes == 3 * 249 == 747
    assert result.final_inventory_digest == built.final_digest
    assert recon.TRANSFER_FRAMING_BYTES == quota.RECORD_BYTES + handoff.HANDOFF_BYTES
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.total_attempts = 0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.reference.attempts = 0  # type: ignore[misc]


def test_empty_history_is_valid_with_zero_totals(tmp_path: Path) -> None:
    built = _build_history(tmp_path, [], label="empty")
    assert built.final_digest == recon.EMPTY_INVENTORY_DIGEST
    assert built.expectations == ()
    assert list(built.slots.iterdir()) == []
    assert list(built.claims.iterdir()) == []
    before = _snapshot(tmp_path)
    result = _reconcile(built)
    assert _snapshot(tmp_path) == before
    assert result.reference == recon.KindTotals(0, 0, 0, 0, 0, 0)
    assert result.action == recon.KindTotals(0, 0, 0, 0, 0, 0)
    assert result.total_attempts == 0
    assert result.total_sample_count == 0
    assert result.total_sample_bytes == 0
    assert result.total_event_count == 0
    assert result.total_event_bytes == 0
    assert result.total_supervisor_framing_bytes == 0
    assert result.final_inventory_digest == recon.EMPTY_INVENTORY_DIGEST


@pytest.mark.parametrize("kind", ["reference", "action"])
def test_both_kinds_valid_with_empty_sample_stream(tmp_path: Path, kind: str) -> None:
    built = _build_history(
        tmp_path, [{"kind": kind, "positions": 0, "samples": 0}], label=kind
    )
    attempt = built.attempts[0]
    assert attempt["sample_file"].stat().st_size == 0
    before = _snapshot(tmp_path)
    result = _reconcile(built)
    assert _snapshot(tmp_path) == before
    assert result.total_attempts == 1
    assert result.total_sample_count == 0
    assert result.total_event_count == attempt["expectation"].event_count
    assert result.total_supervisor_framing_bytes == 249


def test_missing_extra_duplicate_and_reordered_expectations_rejected(
    tmp_path: Path,
) -> None:
    built = _build_history(
        tmp_path,
        [
            {"kind": "reference", "positions": 0, "samples": 1},
            {"kind": "action", "positions": 1, "samples": 1},
            {"kind": "reference", "positions": 1, "samples": 1},
        ],
    )
    before = _snapshot(tmp_path)
    with pytest.raises(quota.QuotaError) as exc:
        _reconcile(built, expectations=built.expectations[:-1])
    assert exc.value.classification == "unexpected_claim"
    with pytest.raises(quota.QuotaError) as exc:
        _reconcile(
            built,
            expectations=built.expectations + (built.expectations[0],),
        )
    assert exc.value.classification == "duplicate_expectation"
    reordered = (
        built.expectations[1],
        built.expectations[0],
        built.expectations[2],
    )
    with pytest.raises(quota.QuotaError) as exc:
        _reconcile(built, expectations=reordered)
    assert exc.value.classification == "inventory_chain_mismatch"
    assert _snapshot(tmp_path) == before


def test_anchor_and_identity_mismatches_rejected(tmp_path: Path) -> None:
    built = _build_history(
        tmp_path,
        [{"kind": "reference", "positions": 1, "samples": 1}],
        label="anchors",
    )
    expectation = built.expectations[0]
    before = _snapshot(tmp_path)
    cases: list[tuple[tuple[recon.TransferExpectation, ...], str, str]] = [
        (
            built.expectations,
            _digest("other-final-inventory"),
            "final_inventory_mismatch",
        ),
        (
            (
                dataclasses.replace(
                    expectation, handoff_digest=_digest("wrong-handoff")
                ),
            ),
            built.final_digest,
            "handoff_digest_mismatch",
        ),
        (
            (
                dataclasses.replace(
                    expectation, manifest_sha256=_digest("wrong-manifest")
                ),
            ),
            built.final_digest,
            "claim_mismatch",
        ),
        (
            (
                dataclasses.replace(
                    expectation, planned_positions=2
                ),
            ),
            built.final_digest,
            "claim_mismatch",
        ),
        (
            (
                dataclasses.replace(
                    expectation, sample_head=_digest("wrong-sample-head")
                ),
            ),
            built.final_digest,
            "anchor_mismatch",
        ),
        (
            (
                dataclasses.replace(
                    expectation, sample_count=2
                ),
            ),
            built.final_digest,
            "anchor_mismatch",
        ),
        (
            (
                dataclasses.replace(
                    expectation, event_head=_digest("wrong-event-head")
                ),
            ),
            built.final_digest,
            "journal_mismatch",
        ),
        (
            (
                dataclasses.replace(
                    expectation, event_count=expectation.event_count + 1
                ),
            ),
            built.final_digest,
            "journal_mismatch",
        ),
        (
            (
                dataclasses.replace(expectation, ordinal=2),
            ),
            built.final_digest,
            "unexpected_claim",
        ),
    ]
    for expectations, digest, classification in cases:
        with pytest.raises(quota.QuotaError) as exc:
            _reconcile(built, expectations=expectations, digest=digest)
        assert exc.value.classification == classification
        assert _snapshot(tmp_path) == before


def test_partial_missing_and_extra_files_rejected(tmp_path: Path) -> None:
    cases = {
        "torn_sample_append": "partial_invalid",
        "truncated_sample": "anchor_mismatch",
        "missing_sample": "stream_missing",
        "torn_event_append": "trailing_after_closure",
        "truncated_event": "journal_incomplete",
        "missing_event": "journal_missing",
        "missing_claim": "claim_missing",
        "truncated_claim": "malformed_claim",
        "substituted_claim": "handoff_digest_mismatch",
        "extra_claim_entry": "unexpected_entry",
        "extra_claim_name": "unexpected_claim",
        "extra_sample_file": "unexpected_entry",
        "extra_event_file": "unexpected_entry",
        "wrong_sample_name": "unexpected_entry",
    }
    for case, classification in cases.items():
        built = _build_history(
            tmp_path,
            [{"kind": "reference", "positions": 1, "samples": 1}],
            label=case,
        )
        attempt = built.attempts[0]
        if case == "torn_sample_append":
            with attempt["sample_file"].open("ab") as handle:
                handle.write(b"\x00")
        elif case == "truncated_sample":
            raw = attempt["sample_file"].read_bytes()
            attempt["sample_file"].write_bytes(raw[: len(raw) // 2])
        elif case == "missing_sample":
            attempt["sample_file"].unlink()
        elif case == "torn_event_append":
            with attempt["event_file"].open("ab") as handle:
                handle.write(b"PEVT\x01\x00\x00")
        elif case == "truncated_event":
            raw = attempt["event_file"].read_bytes()
            attempt["event_file"].write_bytes(raw[:-100])
        elif case == "missing_event":
            attempt["event_file"].unlink()
        elif case == "missing_claim":
            attempt["claim_file"].unlink()
        elif case == "truncated_claim":
            raw = attempt["claim_file"].read_bytes()
            attempt["claim_file"].write_bytes(raw[:100])
        elif case == "extra_claim_entry":
            (built.claims / "unexpected.txt").write_bytes(b"x")
        elif case == "extra_claim_name":
            (built.claims / "reference-009.claim").write_bytes(
                attempt["binding"].to_bytes()
            )
        elif case == "substituted_claim":
            second = _build_history(
                tmp_path,
                [{"kind": "reference", "positions": 1, "samples": 1}],
                label="substitute-source",
            )
            attempt["claim_file"].write_bytes(
                second.attempts[0]["binding"].to_bytes()
            )
        elif case == "extra_sample_file":
            (attempt["sample_dir"] / "extra.txt").write_bytes(b"x")
        elif case == "extra_event_file":
            (attempt["event_dir"] / "extra").write_bytes(b"x")
        elif case == "wrong_sample_name":
            (attempt["sample_dir"] / "reference-001.samples").write_bytes(b"")
        before = _snapshot(tmp_path / case)
        with pytest.raises(quota.QuotaError):
            _reconcile(built)
        assert _snapshot(tmp_path / case) == before


def _make_junction(link: Path, target: Path) -> None:
    try:
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
        else:
            os.symlink(target, link, target_is_directory=True)
    except (OSError, AttributeError, NotImplementedError):
        try:
            os.symlink(target, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("cannot create a synthetic directory junction on this host")


def test_directory_aliases_and_unsafe_paths_rejected(tmp_path: Path) -> None:
    built = _build_history(
        tmp_path,
        [
            {"kind": "reference", "positions": 0, "samples": 0},
            {"kind": "action", "positions": 0, "samples": 0},
        ],
        label="aliases",
    )
    before = _snapshot(tmp_path)
    first, second = built.expectations
    alias_cases = [
        (
            built.expectations,
            built.slots,
            built.slots,
            built.final_digest,
        ),
        (
            (dataclasses.replace(first, event_directory=first.sample_directory), second),
            built.slots,
            built.claims,
            built.final_digest,
        ),
        (
            (first, dataclasses.replace(second, sample_directory=first.sample_directory)),
            built.slots,
            built.claims,
            built.final_digest,
        ),
        (
            (dataclasses.replace(first, sample_directory=built.claims), second),
            built.slots,
            built.claims,
            built.final_digest,
        ),
    ]
    for expectations, slots, claims, digest in alias_cases:
        with pytest.raises(quota.QuotaError) as exc:
            _reconcile(
                built,
                expectations=expectations,
                slots=slots,
                claims=claims,
                digest=digest,
            )
        assert exc.value.classification == "directory_alias"
    assert _snapshot(tmp_path) == before

    dot_slots = Path(str(built.slots) + ".")
    dot_samples = Path(str(first.sample_directory) + ".")
    if os.path.samefile(built.slots, dot_slots):
        with pytest.raises(quota.QuotaError) as exc:
            _reconcile(built, claims=dot_slots)
        assert exc.value.classification == "directory_alias"
        with pytest.raises(quota.QuotaError) as exc:
            _reconcile(
                built,
                expectations=(
                    first,
                    dataclasses.replace(second, sample_directory=dot_samples),
                ),
            )
        assert exc.value.classification == "directory_alias"
        assert _snapshot(tmp_path) == before

    with pytest.raises(ValueError):
        dataclasses.replace(first, sample_directory=Path("relative"))
    with pytest.raises(ValueError):
        dataclasses.replace(
            first, sample_directory=Path(str(first.sample_directory), "..", "x")
        )
    with pytest.raises(TypeError):
        dataclasses.replace(
            first, event_directory=str(first.event_directory)
        )

    link = tmp_path / "junction-alias"
    _make_junction(link, first.sample_directory)
    junction_before = _snapshot(tmp_path)
    with pytest.raises(quota.QuotaError) as exc:
        _reconcile(
            built,
            expectations=(dataclasses.replace(first, sample_directory=link), second),
        )
    assert exc.value.classification == "directory_link"
    assert _snapshot(tmp_path) == junction_before


def test_over_limit_per_attempt_global_and_streams_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _build_history(
        tmp_path,
        [{"kind": "reference", "positions": 0, "samples": 1}],
        label="limits",
    )
    expectation = base.expectations[0]
    with pytest.raises(ValueError):
        dataclasses.replace(
            expectation, sample_count=88, sample_head=_digest("too-many-samples")
        )
    with pytest.raises(ValueError):
        dataclasses.replace(
            expectation, event_count=9, event_head=_digest("too-many-events")
        )

    # Actual stream with 88 complete frames exceeds the 87-frame attempt limit.
    binding = base.attempts[0]["binding"]
    frames: list[bytes] = []
    previous: str | None = None
    for sequence in range(1, 89):
        sample = _sample(
            sequence,
            previous,
            kind="reference",
            ordinal=0,
            manifest=binding.manifest_sha256,
            slot=binding.record_sha256,
        )
        raw = codec.encode_sample(sample)
        frames.append(raw)
        previous = raw[-32:].hex()
    base.attempts[0]["sample_file"].write_bytes(b"".join(frames))
    before = _snapshot(tmp_path)
    with pytest.raises(quota.QuotaError) as exc:
        _reconcile(base)
    assert exc.value.classification == "stream_overflow"
    assert _snapshot(tmp_path) == before

    two = _build_history(
        tmp_path,
        [
            {"kind": "reference", "positions": 0, "samples": 1},
            {"kind": "reference", "positions": 0, "samples": 1},
        ],
        label="global",
    )
    before_two = _snapshot(tmp_path / "global")
    monkeypatch.setattr(recon, "MAX_SAMPLES", 1)
    with pytest.raises(quota.QuotaError) as exc:
        _reconcile(two)
    assert exc.value.classification == "sample_cap"
    monkeypatch.setattr(recon, "MAX_SAMPLES", quota.MAX_SAMPLES)
    monkeypatch.setattr(
        recon,
        "MAX_ALLOCATED_EVENTS",
        two.expectations[0].event_count + two.expectations[1].event_count - 1,
    )
    with pytest.raises(quota.QuotaError) as exc:
        _reconcile(two)
    assert exc.value.classification == "event_cap"
    monkeypatch.setattr(recon, "MAX_ALLOCATED_EVENTS", quota.MAX_ALLOCATED_EVENTS)
    monkeypatch.setattr(recon, "MAX_ATTEMPTS", 1)
    with pytest.raises(quota.QuotaError) as exc:
        _reconcile(two)
    assert exc.value.classification == "attempt_cap"
    monkeypatch.setattr(recon, "MAX_ATTEMPTS", quota.MAX_ATTEMPTS)
    assert _snapshot(tmp_path / "global") == before_two


def test_unresolved_closure_pending_and_failed_journals_rejected(
    tmp_path: Path,
) -> None:
    cases = [
        ("no_closure", "journal_incomplete"),
        ("pending_gate", "journal_incomplete"),
        ("pending_finish", "journal_incomplete"),
        ("fault", "failed_history"),
        ("denied", "failed_history"),
    ]
    for plan, classification in cases:
        built = _build_history(
            tmp_path,
            [
                {
                    "kind": "reference",
                    "positions": 1,
                    "samples": 1,
                    "plan": plan,
                }
            ],
            label=plan,
        )
        before = _snapshot(tmp_path / plan)
        with pytest.raises(quota.QuotaError) as exc:
            _reconcile(built)
        assert exc.value.classification == classification
        assert _snapshot(tmp_path / plan) == before


def test_event_sample_references_must_fall_in_complete_sample_range(
    tmp_path: Path,
) -> None:
    built = _build_history(
        tmp_path,
        [
            {
                "kind": "reference",
                "positions": 1,
                "samples": 1,
                "plan": "wrong_sample_ref",
            }
        ],
        label="wrong-ref",
    )
    before = _snapshot(tmp_path)
    with pytest.raises(quota.QuotaError) as exc:
        _reconcile(built)
    assert exc.value.classification == "sample_reference_out_of_range"
    assert _snapshot(tmp_path) == before


def test_missing_slot_file_rejected(tmp_path: Path) -> None:
    built = _build_history(
        tmp_path,
        [
            {"kind": "reference", "positions": 0, "samples": 0},
            {"kind": "reference", "positions": 0, "samples": 0},
        ],
        label="missing-slot",
    )
    last_slot = built.slots / "reference-001.slot"
    last_slot.unlink()
    new_digest = quota.inventory_slots(built.slots).digest
    before = _snapshot(tmp_path)
    with pytest.raises(quota.QuotaError) as exc:
        _reconcile(built, digest=new_digest)
    assert exc.value.classification == "slot_missing"
    assert _snapshot(tmp_path) == before


def test_periodic_budget_boundary_both_kinds(tmp_path: Path) -> None:
    for kind in ("reference", "action"):
        valid = _build_history(
            tmp_path,
            [{"kind": kind, "positions": 0, "samples": 81}],
            label=f"periodic-{kind}-valid",
        )
        valid_dir = tmp_path / f"periodic-{kind}-valid"
        before = _snapshot(valid_dir)
        result = _reconcile(valid)
        assert result.total_attempts == 1
        assert result.total_sample_count == 81
        assert _snapshot(valid_dir) == before

        over = _build_history(
            tmp_path,
            [{"kind": kind, "positions": 0, "samples": 82}],
            label=f"periodic-{kind}-over",
        )
        over_dir = tmp_path / f"periodic-{kind}-over"
        before_over = _snapshot(over_dir)
        with pytest.raises(quota.QuotaError) as exc:
            _reconcile(over)
        assert exc.value.classification == "periodic_budget"
        assert _snapshot(over_dir) == before_over


def test_gate_budget_boundary_both_kinds(tmp_path: Path) -> None:
    for kind, limit in (("reference", 5), ("action", 27)):
        valid = _build_history(
            tmp_path,
            [
                {
                    "kind": kind,
                    "positions": 1,
                    "samples": limit,
                    "reasons": ["gate"] * limit,
                }
            ],
            label=f"gate-{kind}-valid",
        )
        valid_dir = tmp_path / f"gate-{kind}-valid"
        before = _snapshot(valid_dir)
        result = _reconcile(valid)
        assert result.total_sample_count == limit
        assert _snapshot(valid_dir) == before

        over = _build_history(
            tmp_path,
            [
                {
                    "kind": kind,
                    "positions": 1,
                    "samples": limit + 1,
                    "reasons": ["gate"] * (limit + 1),
                }
            ],
            label=f"gate-{kind}-over",
        )
        over_dir = tmp_path / f"gate-{kind}-over"
        before_over = _snapshot(over_dir)
        with pytest.raises(quota.QuotaError) as exc:
            _reconcile(over)
        assert exc.value.classification == "gate_budget"
        assert _snapshot(over_dir) == before_over


def test_special_reason_uniqueness_both_kinds(tmp_path: Path) -> None:
    special_reasons = [
        "prelaunch",
        "suspended_release",
        "finish",
        "drain",
        "fault",
        "closeout",
    ]
    for kind in ("reference", "action"):
        valid = _build_history(
            tmp_path,
            [
                {
                    "kind": kind,
                    "positions": 0,
                    "samples": len(special_reasons),
                    "reasons": special_reasons,
                }
            ],
            label=f"special-{kind}-valid",
        )
        valid_dir = tmp_path / f"special-{kind}-valid"
        before = _snapshot(valid_dir)
        result = _reconcile(valid)
        assert result.total_sample_count == len(special_reasons)
        assert _snapshot(valid_dir) == before

        duplicate = _build_history(
            tmp_path,
            [
                {
                    "kind": kind,
                    "positions": 0,
                    "samples": 2,
                    "reasons": ["prelaunch", "prelaunch"],
                }
            ],
            label=f"special-{kind}-duplicate",
        )
        duplicate_dir = tmp_path / f"special-{kind}-duplicate"
        before_duplicate = _snapshot(duplicate_dir)
        with pytest.raises(quota.QuotaError) as exc:
            _reconcile(duplicate)
        assert exc.value.classification == "special_budget"
        assert _snapshot(duplicate_dir) == before_duplicate


def _prelaunch_absence(
    sequence: int, previous: str | None, **kwargs: Any
) -> codec.ResourceSample:
    sample = _sample(sequence, previous, **kwargs)
    return dataclasses.replace(
        sample, reason="prelaunch", invocation=None
    )


def _host_timeout_partial(
    sequence: int, previous: str | None, **kwargs: Any
) -> codec.ResourceSample:
    sample = _sample(sequence, previous, **kwargs)
    return dataclasses.replace(
        sample,
        host=None,
        host_failure="timeout",
        classification="partial",
    )


def _failed_reading(
    sequence: int, previous: str | None, **kwargs: Any
) -> codec.ResourceSample:
    sample = _sample(sequence, previous, **kwargs)
    return dataclasses.replace(
        sample,
        host=None,
        host_failure="timeout",
        invocation=None,
        observer=None,
        observer_failure="invalid",
        owner=None,
        owner_failure="overflow",
        classification="failed",
    )


def test_complete_readings_reject_failures_but_allow_prelaunch_absence(
    tmp_path: Path,
) -> None:
    for kind in ("reference", "action"):
        valid = _build_history(
            tmp_path,
            [
                {
                    "kind": kind,
                    "positions": 0,
                    "samples": 1,
                    "sample_factory": _prelaunch_absence,
                }
            ],
            label=f"prelaunch-{kind}",
        )
        valid_dir = tmp_path / f"prelaunch-{kind}"
        before = _snapshot(valid_dir)
        result = _reconcile(valid)
        assert result.total_sample_count == 1
        assert _snapshot(valid_dir) == before

        partial = _build_history(
            tmp_path,
            [
                {
                    "kind": kind,
                    "positions": 0,
                    "samples": 1,
                    "sample_factory": _host_timeout_partial,
                }
            ],
            label=f"partial-{kind}",
        )
        partial_dir = tmp_path / f"partial-{kind}"
        before_partial = _snapshot(partial_dir)
        with pytest.raises(quota.QuotaError) as exc:
            _reconcile(partial)
        assert exc.value.classification == "incomplete_sample"
        assert _snapshot(partial_dir) == before_partial

    failed = _build_history(
        tmp_path,
        [
            {
                "kind": "action",
                "positions": 0,
                "samples": 1,
                "sample_factory": _failed_reading,
            }
        ],
        label="failed-reading",
    )
    failed_dir = tmp_path / "failed-reading"
    before_failed = _snapshot(failed_dir)
    with pytest.raises(quota.QuotaError) as exc:
        _reconcile(failed)
    assert exc.value.classification == "incomplete_sample"
    assert _snapshot(failed_dir) == before_failed


def test_strict_expectation_fields_and_api_types(tmp_path: Path) -> None:
    built = _build_history(
        tmp_path,
        [{"kind": "reference", "positions": 0, "samples": 1}],
        label="strict",
    )
    expectation = built.expectations[0]
    good = {
        "handoff_digest": expectation.handoff_digest,
        "kind": expectation.kind,
        "ordinal": expectation.ordinal,
        "manifest_sha256": expectation.manifest_sha256,
        "planned_positions": expectation.planned_positions,
        "sample_directory": expectation.sample_directory,
        "event_directory": expectation.event_directory,
        "sample_count": expectation.sample_count,
        "sample_head": expectation.sample_head,
        "event_count": expectation.event_count,
        "event_head": expectation.event_head,
    }
    bad_values = {
        "handoff_digest": ["A" * 64, "a" * 63, 1],
        "kind": ["blind", 1],
        "ordinal": [True, -1, 64, 1.0],
        "manifest_sha256": ["g" * 64, None],
        "planned_positions": [True, 40, -1],
        "sample_directory": ["x", Path("relative"), 1],
        "event_directory": [None, Path("C:/a/../b")],
        "sample_count": [True, -1, 88],
        "sample_head": [None, "A" * 64, "a" * 63],
        "event_count": [True, -1, 9],
        "event_head": [None, "not-hex"],
    }
    for field_name, values in bad_values.items():
        for value in values:
            values_map = dict(good)
            values_map[field_name] = value
            with pytest.raises((TypeError, ValueError)):
                recon.TransferExpectation(**values_map)

    with pytest.raises(TypeError):
        recon.reconcile_transfer_history(
            built.slots,
            built.claims,
            expected_final_inventory_digest=built.final_digest,
            expectations=list(built.expectations),
        )
    with pytest.raises(TypeError):
        recon.reconcile_transfer_history(
            built.slots,
            built.claims,
            expected_final_inventory_digest=built.final_digest,
            expectations=(object(),),
        )
    with pytest.raises(ValueError):
        recon.reconcile_transfer_history(
            built.slots,
            built.claims,
            expected_final_inventory_digest=built.final_digest.upper(),
            expectations=built.expectations,
        )
    with pytest.raises(ValueError):
        recon.reconcile_transfer_history(
            str(built.slots),
            built.claims,
            expected_final_inventory_digest=built.final_digest,
            expectations=built.expectations,
        )
