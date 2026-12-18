"""Synthetic temporary-directory tests for PRISM-TASK-0040 Part E event journals."""

from __future__ import annotations

import dataclasses
import hashlib
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from prism import attribution_events as events
from prism import attribution_quota as quota


class _Cancel(BaseException):
    pass


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


class _Clock:
    def __init__(self, start: float = 1.0, step: float = 0.01) -> None:
        self.value = start
        self.step = step

    def __call__(self) -> float:
        self.value += self.step
        return self.value


def _scope(
    tmp_path: Path,
    label: str,
    *,
    kind: str = "reference",
    positions: int = 0,
    ordinal: int = 0,
    manifest: str | None = None,
) -> tuple[Path, quota.AttemptReservation, quota.AttemptAllowance]:
    slot_dir = tmp_path / f"{label}-slots"
    events_dir = tmp_path / f"{label}-events"
    slot_dir.mkdir(parents=True)
    events_dir.mkdir(parents=True)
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
    return events_dir, reservation, allowance


def _journal_path(
    events_dir: Path, reservation: quota.AttemptReservation
) -> Path:
    return events_dir / events.journal_name(reservation.kind, reservation.ordinal)


def _gate(
    writer: events.EventJournalWriter,
    clock: _Clock,
    event: str,
    seq: int,
    deadline: float,
    position: int | None,
    sample: int,
    disposition: str = "approved",
    written: list[events.EventRecord] | None = None,
) -> tuple[int, int]:
    request = writer.append(
        "gate_request",
        clock(),
        event=event,
        channel_sequence=seq,
        position=position,
        sample_sequence=sample,
        deadline=deadline,
    )
    disposition_record = writer.append(
        "gate_disposition",
        clock(),
        event=event,
        channel_sequence=seq,
        position=position,
        sample_sequence=sample + 1,
        deadline=deadline,
        disposition=disposition,
    )
    if written is not None:
        written.extend((request, disposition_record))
    return seq + 1, sample + 2


def _write_reference_clean(
    writer: events.EventJournalWriter,
    clock: _Clock,
    *,
    position: int = 1,
) -> list[events.EventRecord]:
    written: list[events.EventRecord] = []
    written.append(writer.append("start", clock()))
    written.append(writer.append("release", clock()))
    seq = 1
    sample = 1
    seq, sample = _gate(
        writer,
        clock,
        "position",
        seq,
        400.0,
        position,
        sample,
        "approved",
        written,
    )
    for event in ("worker_start", "worker_ready", "worker_return"):
        seq, sample = _gate(
            writer,
            clock,
            event,
            seq,
            350.0,
            position,
            sample,
            "approved",
            written,
        )
    seq, sample = _gate(
        writer,
        clock,
        "unit_exit",
        seq,
        400.0,
        position,
        sample,
        "approved",
        written,
    )
    written.append(
        writer.append(
            "finish_request",
            clock(),
            event="finish",
            channel_sequence=seq,
            deadline=410.0,
            sample_sequence=sample,
        )
    )
    written.append(
        writer.append(
            "finish_response",
            clock(),
            event="finish",
            channel_sequence=seq,
            deadline=410.0,
            sample_sequence=sample + 1,
        )
    )
    written.append(writer.append("exit", clock()))
    written.append(writer.append("drain", clock()))
    written.append(writer.append("closure", clock()))
    return written


def _write_action_position(
    writer: events.EventJournalWriter,
    clock: _Clock,
    *,
    position: int,
    seq: int,
    sample: int,
    arms: int = 5,
) -> tuple[int, int]:
    base = 1000.0 * position
    seq, sample = _gate(
        writer, clock, "position", seq, base + 300.0, position, sample
    )
    for arm in range(arms):
        seq, sample = _gate(
            writer, clock, "reconstruct", seq, base + 300.0, position, sample
        )
        seq, sample = _gate(
            writer,
            clock,
            "worker_start",
            seq,
            base + 60.0 - arm,
            position,
            sample,
        )
        seq, sample = _gate(
            writer,
            clock,
            "worker_ready",
            seq,
            base + 60.0 - arm,
            position,
            sample,
        )
        seq, sample = _gate(
            writer,
            clock,
            "worker_return",
            seq,
            base + 60.0 - arm,
            position,
            sample,
        )
        seq, sample = _gate(
            writer, clock, "motion", seq, base + 300.0, position, sample
        )
    seq, sample = _gate(
        writer, clock, "unit_exit", seq, base + 300.0, position, sample
    )
    return seq, sample


def _binding_for(reservation: quota.AttemptReservation) -> bytes:
    canonical = (
        f"{reservation.kind}|{reservation.ordinal:03d}|"
        f"{reservation.manifest_sha256}|{reservation.record_sha256}"
    ).encode("ascii")
    return hashlib.sha256(events._BINDING_DOMAIN + canonical).digest()


def _craft(
    events_dir: Path,
    reservation: quota.AttemptReservation,
    specs: list[dict[str, Any]],
    *,
    binding_override: bytes | None = None,
    previous_override: bytes | None = None,
) -> Path:
    binding = binding_override or _binding_for(reservation)
    previous = previous_override or events._ZERO_HASH
    parts: list[bytes] = []
    for ordinal, spec in enumerate(specs):
        item = dict(spec)
        record_type = item.pop("record_type")
        raw = events._encode_raw(
            ordinal=ordinal,
            binding=binding,
            previous_hash=previous,
            record_type=record_type,
            time_value=item.pop("time", 1.0),
            event=item.pop("event", None),
            channel_sequence=item.pop("channel_sequence", None),
            position=item.pop("position", None),
            sample_sequence=item.pop("sample_sequence", None),
            deadline=item.pop("deadline", None),
            code=item.pop("code", None),
        )
        assert not item
        parts.append(raw)
        previous = raw[-32:]
    events_dir.mkdir(parents=True, exist_ok=True)
    path = events_dir / events.journal_name(reservation.kind, reservation.ordinal)
    path.write_bytes(b"".join(parts))
    return path


def _place(
    tmp_path: Path,
    label: str,
    reservation: quota.AttemptReservation,
    data: bytes,
) -> Path:
    directory = tmp_path / label
    directory.mkdir()
    path = directory / events.journal_name(reservation.kind, reservation.ordinal)
    path.write_bytes(data)
    return directory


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


def _expect_quota(call: Any, classification: str | None = None) -> quota.QuotaError:
    with pytest.raises(quota.QuotaError) as excinfo:
        call()
    if classification is not None:
        assert excinfo.value.classification == classification
    return excinfo.value


# --------------------------------------------------------------------------- #
# Clean sequences, schema and exact encoded cost
# --------------------------------------------------------------------------- #


def test_record_schema_size_and_reference_clean_sequence(tmp_path: Path) -> None:
    assert events.MAGIC == b"PEVT"
    assert events.VERSION == 1
    assert events.EVENT_RECORD_BYTES == 137
    assert events._BODY.size == 105
    assert events.EVENT_RECORD_BYTES <= quota.MAX_EVENT_BYTES
    assert len(events.ATTEMPT_MARKERS) == 8
    assert len(events.GATE_EVENTS) == 7
    assert events.DISPOSITION_CODES and len(events.DISPOSITION_CODES) <= 255
    assert events.FAULT_CODES and len(events.FAULT_CODES) <= 255

    events_dir, reservation, allowance = _scope(
        tmp_path, "ref-clean", kind="reference", positions=1
    )
    clock = _Clock()
    with events.EventJournalWriter(events_dir, reservation, allowance) as writer:
        written = _write_reference_clean(writer, clock)
        assert writer.name == "reference-000.events"
        assert writer.binding == reservation_expected_binding(reservation)
        assert writer.poisoned is False
    assert writer.closed is True
    path = _journal_path(events_dir, reservation)
    assert path.stat().st_size == 17 * events.EVENT_RECORD_BYTES == 2329
    usage = allowance.usage()
    assert usage.events_used == 17
    assert usage.event_bytes_used == 17 * events.EVENT_RECORD_BYTES
    inventory = events.inspect_event_journal(events_dir, reservation, allowance)
    assert inventory.state == "intact"
    assert inventory.closed is True
    assert inventory.torn is False
    assert inventory.partial_bytes == 0
    assert inventory.complete_records == 17
    assert inventory.charged_event_slots == 17
    assert inventory.charged_event_bytes == 17 * events.EVENT_RECORD_BYTES
    assert inventory.allowance_events_used == 17
    assert inventory.allowance_event_bytes_used == 17 * events.EVENT_RECORD_BYTES
    assert inventory.structurally_complete is True
    assert inventory.pending_gate is None
    assert inventory.markers == (
        "start",
        "release",
        "finish_request",
        "finish_response",
        "exit",
        "drain",
        "closure",
    )
    assert inventory.records == tuple(written)
    assert inventory.binding == reservation_expected_binding(reservation)
    assert inventory.size == 17 * events.EVENT_RECORD_BYTES
    assert inventory.kind == "reference"
    assert inventory.ordinal == 0
    assert inventory.manifest_sha256 == reservation.manifest_sha256
    assert inventory.record_sha256 == reservation.record_sha256
    assert inventory.chain_head == written[-1].current_hash
    for index, record in enumerate(inventory.records):
        assert record.ordinal == index
        assert record.binding == inventory.binding
        assert record.current_hash == hashlib.sha256(
            (path.read_bytes()[index * events.EVENT_RECORD_BYTES :
            index * events.EVENT_RECORD_BYTES + 105])
        ).hexdigest()
        if index == 0:
            assert record.previous_hash == "00" * 32
        else:
            assert record.previous_hash == inventory.records[index - 1].current_hash


def reservation_expected_binding(reservation: quota.AttemptReservation) -> str:
    return _binding_for(reservation).hex()


def test_action_clean_sequence_and_all_disposition_codes(tmp_path: Path) -> None:
    events_dir, reservation, allowance = _scope(
        tmp_path, "action-clean", kind="action", positions=1
    )
    clock = _Clock()
    with events.EventJournalWriter(events_dir, reservation, allowance) as writer:
        writer.append("start", clock())
        writer.append("release", clock())
        seq = 1
        sample = 1
        seq, sample = _gate(
            writer, clock, "position", seq, 500.0, 1, sample, "approved"
        )
        # One RSATM arm with every bounded disposition code on successive gates.
        dispositions = ("approved", "denied", "interrupted", "expired", "faulted")
        for disposition in dispositions[:1]:
            seq, sample = _gate(
                writer, clock, "reconstruct", seq, 500.0, 1, sample, disposition
            )
        for disposition, event_name in zip(
            dispositions[1:],
            ("worker_start", "worker_ready", "worker_return", "motion"),
        ):
            deadline = 450.0 if event_name != "motion" else 500.0
            seq, sample = _gate(
                writer,
                clock,
                event_name,
                seq,
                deadline,
                1,
                sample,
                disposition,
            )
        seq, sample = _gate(
            writer, clock, "unit_exit", seq, 500.0, 1, sample, "approved"
        )
        writer.append(
            "finish_request",
            clock(),
            event="finish",
            channel_sequence=seq,
            deadline=510.0,
        )
        writer.append(
            "finish_response",
            clock(),
            event="finish",
            channel_sequence=seq,
            deadline=510.0,
        )
        writer.append("exit", clock())
        writer.append("drain", clock())
        writer.append("closure", clock())
    inventory = events.inspect_event_journal(events_dir, reservation, allowance)
    assert inventory.state == "intact"
    assert inventory.closed is True
    assert inventory.structurally_complete is True
    assert inventory.complete_records == 21
    assert inventory.records[2].event == "position"
    assert inventory.records[2].position == 1
    assert inventory.records[2].channel_sequence == 1
    assert inventory.records[3].code == "approved"
    assert [r.code for r in inventory.records if r.record_type == "gate_disposition"] == [
        "approved",
        "approved",
        "denied",
        "interrupted",
        "expired",
        "faulted",
        "approved",
    ]
    assert inventory.records[2].deadline == 500.0
    assert inventory.records[2].sample_sequence == 1
    assert inventory.records[3].sample_sequence == 2
    assert inventory.chain_head == inventory.records[-1].current_hash


def test_longest_39_position_action_event_count(tmp_path: Path) -> None:
    events_dir, reservation, allowance = _scope(
        tmp_path, "action-longest", kind="action", positions=39
    )
    assert allowance.event_limit == 2114
    clock = _Clock(start=0.0, step=0.001)
    with events.EventJournalWriter(events_dir, reservation, allowance) as writer:
        writer.append("start", clock())
        writer.append("release", clock())
        seq = 1
        sample = 1
        for position in range(1, 40):
            seq, sample = _write_action_position(
                writer, clock, position=position, seq=seq, sample=sample, arms=5
            )
        writer.append(
            "finish_request",
            clock(),
            event="finish",
            channel_sequence=seq,
            deadline=40_010.0,
        )
        writer.append(
            "finish_response",
            clock(),
            event="finish",
            channel_sequence=seq,
            deadline=40_010.0,
        )
        writer.append("exit", clock())
        writer.append("drain", clock())
        writer.append("closure", clock())
    inventory = events.inspect_event_journal(events_dir, reservation, allowance)
    assert inventory.state == "intact"
    assert inventory.closed is True
    assert inventory.structurally_complete is True
    assert inventory.complete_records == 2113
    assert allowance.usage().events_used == 2113
    assert allowance.usage().event_limit == 2114
    assert inventory.size == 2113 * events.EVENT_RECORD_BYTES
    assert inventory.charged_event_bytes == 2113 * events.EVENT_RECORD_BYTES
    assert inventory.records[0].record_type == "start"
    assert inventory.records[-1].record_type == "closure"
    assert inventory.records[-1].ordinal == 2112
    assert inventory.records[2].position == 1
    assert inventory.records[-8].position == 39


def test_zero_work_closure_and_early_fault_paths(tmp_path: Path) -> None:
    zero_dir, zero_res, zero_allow = _scope(
        tmp_path, "zero-work", kind="reference", positions=0
    )
    assert zero_allow.event_limit == 8
    clock = _Clock()
    with events.EventJournalWriter(zero_dir, zero_res, zero_allow) as writer:
        writer.append("start", clock())
        writer.append("release", clock())
        writer.append(
            "finish_request",
            clock(),
            event="finish",
            channel_sequence=1,
            deadline=100.0,
        )
        writer.append(
            "finish_response",
            clock(),
            event="finish",
            channel_sequence=1,
            deadline=100.0,
        )
        writer.append("exit", clock())
        writer.append("drain", clock())
        writer.append("closure", clock())
    inventory = events.inspect_event_journal(zero_dir, zero_res, zero_allow)
    assert inventory.state == "intact"
    assert inventory.closed is True
    assert inventory.structurally_complete is True
    assert inventory.complete_records == 7
    assert inventory.markers == (
        "start",
        "release",
        "finish_request",
        "finish_response",
        "exit",
        "drain",
        "closure",
    )

    fault_dir, fault_res, fault_allow = _scope(
        tmp_path, "early-fault", kind="action", positions=1
    )
    with events.EventJournalWriter(fault_dir, fault_res, fault_allow) as writer:
        writer.append("start", clock())
        writer.append("fault", clock(), fault="worker_timeout")
        _expect_quota(
            lambda: writer.append(
                "gate_request",
                clock(),
                event="reconstruct",
                channel_sequence=1,
                position=1,
                deadline=500.0,
            ),
            "traffic_after_fault",
        )
        writer.append("closure", clock())
    inventory = events.inspect_event_journal(fault_dir, fault_res, fault_allow)
    assert inventory.state == "intact"
    assert inventory.closed is True
    assert inventory.structurally_complete is True
    assert inventory.complete_records == 3
    assert inventory.markers == ("start", "fault", "closure")
    assert inventory.records[1].code == "worker_timeout"
    assert inventory.records[1].time > inventory.records[0].time


def test_interrupted_pending_gate_is_preserved_without_invented_reply(
    tmp_path: Path,
) -> None:
    directory, reservation, allowance = _scope(
        tmp_path, "interrupted", kind="action", positions=1
    )
    clock = _Clock()
    with events.EventJournalWriter(directory, reservation, allowance) as writer:
        writer.append("start", clock())
        writer.append("release", clock())
        request = writer.append(
            "gate_request",
            clock(),
            event="worker_start",
            channel_sequence=1,
            position=1,
            sample_sequence=4,
            deadline=460.0,
        )
        writer.append("fault", clock(), fault="interrupted")
        writer.append("closure", clock())
    inventory = events.inspect_event_journal(directory, reservation, allowance)
    assert inventory.state == "intact"
    assert inventory.closed is True
    assert inventory.structurally_complete is False
    assert inventory.pending_gate == request
    assert inventory.pending_gate.record_type == "gate_request"
    assert inventory.pending_gate.event == "worker_start"
    assert inventory.pending_gate.channel_sequence == 1
    assert inventory.pending_gate.deadline == 460.0
    assert inventory.complete_records == 5
    assert all(r.record_type != "gate_disposition" for r in inventory.records)

    # Closure without any reply or fault also preserves the pending gate.
    second_dir, second_res, second_allow = _scope(
        tmp_path, "pending-close", kind="reference", positions=1
    )
    with events.EventJournalWriter(second_dir, second_res, second_allow) as writer:
        writer.append("start", clock())
        writer.append("release", clock())
        request = writer.append(
            "gate_request",
            clock(),
            event="position",
            channel_sequence=1,
            position=1,
            deadline=402.0,
        )
        writer.append("closure", clock())
    inventory = events.inspect_event_journal(
        second_dir, second_res, second_allow
    )
    assert inventory.closed is True
    assert inventory.pending_gate == request
    assert inventory.structurally_complete is False
    assert inventory.markers == ("start", "release", "closure")


# --------------------------------------------------------------------------- #
# Prefix inspection: empty, unclosed, torn, corrupt, extra
# --------------------------------------------------------------------------- #


def test_partial_last_record_every_prefix_length(tmp_path: Path) -> None:
    directory, reservation, allowance = _scope(
        tmp_path, "prefix-base", kind="reference", positions=1
    )
    clock = _Clock()
    with events.EventJournalWriter(directory, reservation, allowance) as writer:
        writer.append("start", clock())
        writer.append("release", clock())
        writer.append(
            "gate_request",
            clock(),
            event="position",
            channel_sequence=1,
            position=1,
            sample_sequence=1,
            deadline=400.0,
        )
    raw = _journal_path(directory, reservation).read_bytes()
    assert len(raw) == 3 * events.EVENT_RECORD_BYTES
    first_two = raw[: 2 * events.EVENT_RECORD_BYTES]
    third = raw[2 * events.EVENT_RECORD_BYTES :]

    boundary_dir = _place(tmp_path, "boundary-2", reservation, first_two)
    boundary = events.inspect_event_journal(boundary_dir, reservation, allowance)
    assert boundary.state == "intact"
    assert boundary.closed is False
    assert boundary.structurally_complete is False
    assert boundary.complete_records == 2
    assert boundary.torn is False
    assert boundary.partial_bytes == 0
    assert boundary.charged_event_slots == 2
    assert boundary.charged_event_bytes == 2 * events.EVENT_RECORD_BYTES

    for length in range(1, events.EVENT_RECORD_BYTES):
        variant = _place(
            tmp_path,
            f"prefix-{length:03d}",
            reservation,
            first_two + third[:length],
        )
        inventory = events.inspect_event_journal(variant, reservation, allowance)
        assert inventory.state == "torn", length
        assert inventory.closed is False
        assert inventory.structurally_complete is False
        assert inventory.complete_records == 2
        assert inventory.torn is True
        assert inventory.partial_bytes == length
        assert inventory.charged_event_slots == 3
        assert inventory.charged_event_bytes == 3 * events.EVENT_RECORD_BYTES
        assert inventory.size == 2 * events.EVENT_RECORD_BYTES + length
        assert len(inventory.records) == 2
        assert inventory.chain_head == inventory.records[-1].current_hash


def test_empty_unclosed_missing_and_exclusive_create(tmp_path: Path) -> None:
    directory, reservation, allowance = _scope(
        tmp_path, "empty", kind="reference", positions=1
    )
    with events.EventJournalWriter(directory, reservation, allowance):
        pass
    inventory = events.inspect_event_journal(directory, reservation, allowance)
    assert inventory.state == "empty"
    assert inventory.closed is False
    assert inventory.structurally_complete is False
    assert inventory.records == ()
    assert inventory.complete_records == 0
    assert inventory.torn is False
    assert inventory.partial_bytes == 0
    assert inventory.charged_event_slots == 0
    assert inventory.charged_event_bytes == 0
    assert inventory.chain_head is None
    assert inventory.markers == ()
    assert inventory.pending_gate is None

    # Reopening the same deterministic target never overwrites or resumes.
    with pytest.raises(quota.QuotaError) as excinfo:
        events.EventJournalWriter(directory, reservation, allowance)
    assert excinfo.value.classification == "journal_exists"
    assert _journal_path(directory, reservation).stat().st_size == 0

    second_dir, second_res, second_allow = _scope(
        tmp_path, "unclosed", kind="action", positions=1
    )
    with events.EventJournalWriter(second_dir, second_res, second_allow) as writer:
        writer.append("start", _Clock()(), )
    inventory = events.inspect_event_journal(second_dir, second_res, second_allow)
    assert inventory.state == "intact"
    assert inventory.closed is False
    assert inventory.structurally_complete is False
    assert inventory.complete_records == 1
    assert inventory.markers == ("start",)

    missing_dir, missing_res, missing_allow = _scope(
        tmp_path, "missing", kind="reference", positions=0
    )
    _expect_quota(
        lambda: events.inspect_event_journal(
            missing_dir, missing_res, missing_allow
        ),
        "journal_missing",
    )


def test_corruption_reordering_truncation_and_extra_after_closure(
    tmp_path: Path,
) -> None:
    directory, reservation, allowance = _scope(
        tmp_path, "corrupt-base", kind="reference", positions=1
    )
    clock = _Clock()
    with events.EventJournalWriter(directory, reservation, allowance) as writer:
        _write_reference_clean(writer, clock)
    raw = _journal_path(directory, reservation).read_bytes()
    record_size = events.EVENT_RECORD_BYTES
    records = [
        raw[index * record_size : (index + 1) * record_size]
        for index in range(len(raw) // record_size)
    ]

    body_flip = bytearray(raw)
    body_flip[2 * record_size + 50] ^= 0xFF
    corrupt_dir = _place(tmp_path, "body-flip", reservation, bytes(body_flip))
    _expect_quota(
        lambda: events.inspect_event_journal(
            corrupt_dir, reservation, allowance
        ),
        "record_corrupt",
    )

    hash_flip = bytearray(raw)
    hash_flip[3 * record_size + record_size - 1] ^= 0x01
    corrupt_dir = _place(tmp_path, "hash-flip", reservation, bytes(hash_flip))
    _expect_quota(
        lambda: events.inspect_event_journal(
            corrupt_dir, reservation, allowance
        ),
        "record_corrupt",
    )

    magic_dir = _place(
        tmp_path, "magic", reservation, b"X" + raw[1:]
    )
    _expect_quota(
        lambda: events.inspect_event_journal(magic_dir, reservation, allowance),
        "record_corrupt",
    )

    swapped = records[:1] + [records[2], records[1]] + records[3:]
    swapped_dir = _place(tmp_path, "swapped", reservation, b"".join(swapped))
    _expect_quota(
        lambda: events.inspect_event_journal(
            swapped_dir, reservation, allowance
        ),
        "ordinal_mismatch",
    )

    deleted = records[:2] + records[3:]
    deleted_dir = _place(tmp_path, "deleted", reservation, b"".join(deleted))
    _expect_quota(
        lambda: events.inspect_event_journal(
            deleted_dir, reservation, allowance
        ),
        "ordinal_mismatch",
    )

    # Truncation exactly at a record boundary is an intact unclosed prefix.
    unclosed_dir = _place(
        tmp_path, "boundary-unclosed", reservation, b"".join(records[:-1])
    )
    unclosed = events.inspect_event_journal(unclosed_dir, reservation, allowance)
    assert unclosed.state == "intact"
    assert unclosed.closed is False
    assert unclosed.structurally_complete is False
    assert unclosed.complete_records == len(records) - 1
    assert unclosed.charged_event_slots == len(records) - 1

    trailing_dir = _place(tmp_path, "trailing", reservation, raw + b"x")
    _expect_quota(
        lambda: events.inspect_event_journal(
            trailing_dir, reservation, allowance
        ),
        "trailing_after_closure",
    )
    trailing_many = _place(tmp_path, "trailing-many", reservation, raw + b"x" * 100)
    _expect_quota(
        lambda: events.inspect_event_journal(
            trailing_many, reservation, allowance
        ),
        "trailing_after_closure",
    )
    oversized_dir = _place(tmp_path, "trailing-oversized", reservation, raw + b"x" * 1000)
    _expect_quota(
        lambda: events.inspect_event_journal(
            oversized_dir, reservation, allowance
        ),
        "journal_oversized",
    )

    # Tampered partial tail identity is rejected rather than reported torn.
    torn_bad = _place(
        tmp_path,
        "torn-bad-magic",
        reservation,
        b"".join(records[:-1]) + b"\x01" * 10,
    )
    _expect_quota(
        lambda: events.inspect_event_journal(torn_bad, reservation, allowance),
        "record_corrupt",
    )


def test_crafted_schema_order_chain_and_binding_rejections(tmp_path: Path) -> None:
    base_dir, reservation, allowance = _scope(
        tmp_path, "craft-base", kind="reference", positions=1
    )

    start_only_dir = tmp_path / "craft-start"
    _craft(
        start_only_dir,
        reservation,
        [{"record_type": "release", "time": 1.0}],
    )
    _expect_quota(
        lambda: events.inspect_event_journal(
            start_only_dir, reservation, allowance
        ),
        "start_required",
    )

    duplicate_dir = tmp_path / "craft-duplicate"
    _craft(
        duplicate_dir,
        reservation,
        [
            {"record_type": "start", "time": 1.0},
            {"record_type": "start", "time": 2.0},
        ],
    )
    _expect_quota(
        lambda: events.inspect_event_journal(
            duplicate_dir, reservation, allowance
        ),
        "duplicate_marker",
    )

    regress_dir = tmp_path / "craft-regress"
    _craft(
        regress_dir,
        reservation,
        [
            {"record_type": "start", "time": 5.0},
            {"record_type": "release", "time": 4.0},
        ],
    )
    _expect_quota(
        lambda: events.inspect_event_journal(
            regress_dir, reservation, allowance
        ),
        "time_regression",
    )

    no_request_dir = tmp_path / "craft-no-request"
    _craft(
        no_request_dir,
        reservation,
        [
            {"record_type": "start", "time": 1.0},
            {
                "record_type": "gate_disposition",
                "time": 2.0,
                "event": "motion",
                "channel_sequence": 1,
                "deadline": 10.0,
                "code": "approved",
            },
        ],
    )
    _expect_quota(
        lambda: events.inspect_event_journal(
            no_request_dir, reservation, allowance
        ),
        "gate_mismatch",
    )

    bad_code_dir = tmp_path / "craft-bad-code"
    _craft(
        bad_code_dir,
        reservation,
        [
            {"record_type": "start", "time": 1.0},
            {
                "record_type": "gate_request",
                "time": 2.0,
                "event": "motion",
                "channel_sequence": 1,
                "position": 1,
                "deadline": 10.0,
            },
            {
                "record_type": "gate_disposition",
                "time": 3.0,
                "event": "motion",
                "channel_sequence": 1,
                "position": 1,
                "deadline": 10.0,
            },
        ],
    )
    _expect_quota(
        lambda: events.inspect_event_journal(
            bad_code_dir, reservation, allowance
        ),
        "schema_invalid",
    )

    bad_binding_dir = tmp_path / "craft-binding"
    _craft(
        bad_binding_dir,
        reservation,
        [{"record_type": "start", "time": 1.0}],
        binding_override=b"\x11" * 32,
    )
    _expect_quota(
        lambda: events.inspect_event_journal(
            bad_binding_dir, reservation, allowance
        ),
        "binding_mismatch",
    )

    bad_chain_dir = tmp_path / "craft-chain"
    _craft(
        bad_chain_dir,
        reservation,
        [{"record_type": "start", "time": 1.0}],
        previous_override=b"\x22" * 32,
    )
    _expect_quota(
        lambda: events.inspect_event_journal(
            bad_chain_dir, reservation, allowance
        ),
        "chain_mismatch",
    )


# --------------------------------------------------------------------------- #
# Scope, allowance charging and bounds
# --------------------------------------------------------------------------- #


def test_binding_scope_charged_allowance_and_oversized_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, reservation, allowance = _scope(
        tmp_path, "scope-a", kind="reference", positions=1
    )
    clock = _Clock()
    with events.EventJournalWriter(directory, reservation, allowance) as writer:
        _write_reference_clean(writer, clock)
    raw_path = _journal_path(directory, reservation)
    raw = raw_path.read_bytes()

    other_dir, other_res, other_allow = _scope(
        tmp_path, "scope-b", kind="reference", positions=1
    )
    with pytest.raises(quota.QuotaError) as excinfo:
        events.EventJournalWriter(
            other_dir, reservation, quota.AttemptAllowance("action", 1)
        )
    assert excinfo.value.classification == "allowance_kind_mismatch"
    assert _expect_quota(
        lambda: events.inspect_event_journal(
            directory, other_res, other_allow
        ),
        "binding_mismatch",
    )

    tampered = dataclasses.replace(reservation, name="reference-999.slot")
    _expect_quota(
        lambda: events.EventJournalWriter(
            other_dir, tampered, allowance
        ),
        "reservation_invalid",
    )
    with pytest.raises(TypeError):
        events.EventJournalWriter(other_dir, "not-a-reservation", allowance)
    with pytest.raises(TypeError):
        events.inspect_event_journal(other_dir, reservation, object())

    # A fresh uncharged allowance for the same scope cannot authorize inspection.
    fresh_allowance = quota.AttemptAllowance("reference", 1)
    copy_dir = _place(tmp_path, "scope-copy", reservation, raw)
    _expect_quota(
        lambda: events.inspect_event_journal(
            copy_dir, reservation, fresh_allowance
        ),
        "allowance_mismatch",
    )

    # File larger than the planned event-count bound is rejected before reading.
    calls: list[int] = []
    real_read = os.read

    def tracked_read(fd: int, size: int) -> bytes:
        calls.append(size)
        return real_read(fd, size)

    with monkeypatch.context() as mp:
        mp.setattr(events.os, "read", tracked_read)
        _expect_quota(
            lambda: events.inspect_event_journal(
                directory, reservation, quota.AttemptAllowance("reference", 0)
            ),
            "journal_oversized",
        )
    assert calls == []

    # Position outside a smaller allowance scope fails schema validation.
    small_dir, small_res, small_allow = _scope(
        tmp_path, "scope-small", kind="reference", positions=1
    )
    with events.EventJournalWriter(small_dir, small_res, small_allow) as writer:
        writer.append("start", clock())
        writer.append("release", clock())
        writer.append(
            "gate_request",
            clock(),
            event="position",
            channel_sequence=1,
            position=1,
            deadline=400.0,
        )
    _expect_quota(
        lambda: events.inspect_event_journal(
            small_dir, small_res, quota.AttemptAllowance("reference", 0)
        ),
        "schema_invalid",
    )
    zero_scope_dir, zero_scope_res, zero_scope_allow = _scope(
        tmp_path, "scope-zero", kind="reference", positions=0
    )
    with events.EventJournalWriter(
        zero_scope_dir, zero_scope_res, zero_scope_allow
    ) as writer:
        writer.append("start", clock())
        writer.append("release", clock())
        with pytest.raises(ValueError):
            writer.append(
                "gate_request",
                clock(),
                event="position",
                channel_sequence=1,
                position=1,
                deadline=400.0,
            )
        assert zero_scope_allow.usage().events_used == 2
        assert writer.poisoned is False


def test_allowance_exact_and_overflow_bound(tmp_path: Path) -> None:
    directory, reservation, allowance = _scope(
        tmp_path, "overflow", kind="reference", positions=0
    )
    assert allowance.event_limit == 8
    assert allowance.event_byte_limit == 8 * quota.MAX_EVENT_BYTES
    clock = _Clock()
    writer = events.EventJournalWriter(directory, reservation, allowance)
    with writer:
        writer.append("start", clock())
        writer.append("release", clock())
        seq = 1
        sample = 1
        for _ in range(3):
            seq, sample = _gate(
                writer, clock, "position", seq, 100.0, None, sample
            )
        assert writer._count == 8
        assert allowance.usage().events_used == 8
        with pytest.raises(quota.QuotaError) as excinfo:
            writer.append(
                "finish_request",
                clock(),
                event="finish",
                channel_sequence=seq,
                deadline=110.0,
            )
        assert excinfo.value.classification == "event_slots_exhausted"
        assert writer.poisoned is True
        assert allowance.usage().events_used == 8
        assert allowance.usage().event_bytes_used == 8 * events.EVENT_RECORD_BYTES
        with pytest.raises(quota.QuotaError) as never:
            writer.append("exit", clock())
        assert never.value.classification == "journal_poisoned"
    assert _journal_path(directory, reservation).stat().st_size == (
        8 * events.EVENT_RECORD_BYTES
    )
    inventory = events.inspect_event_journal(directory, reservation, allowance)
    assert inventory.state == "intact"
    assert inventory.closed is False
    assert inventory.complete_records == 8
    assert inventory.charged_event_slots == 8
    assert inventory.charged_event_bytes == 8 * events.EVENT_RECORD_BYTES


def test_entry_safety_bounds_and_directory_validation(tmp_path: Path) -> None:
    directory, reservation, allowance = _scope(
        tmp_path, "safety", kind="reference", positions=0
    )
    with events.EventJournalWriter(directory, reservation, allowance) as writer:
        writer.append("start", 1.0)
        writer.append("closure", 2.0)

    extra_dir = tmp_path / "extra"
    extra_dir.mkdir()
    (extra_dir / "notes.txt").write_text("x", encoding="ascii")
    _expect_quota(
        lambda: events.inspect_event_journal(
            extra_dir, reservation, allowance
        ),
        "unexpected_entry",
    )
    _expect_quota(
        lambda: events.EventJournalWriter(extra_dir, reservation, allowance),
        "unexpected_entry",
    )

    alias_dir = tmp_path / "alias"
    alias_dir.mkdir()
    (alias_dir / "Reference-000.events").write_bytes(b"")
    _expect_quota(
        lambda: events.inspect_event_journal(
            alias_dir, reservation, allowance
        ),
        "unexpected_entry",
    )

    subdir_dir = tmp_path / "subdir"
    subdir_dir.mkdir()
    (subdir_dir / "reference-000.events").mkdir()
    _expect_quota(
        lambda: events.inspect_event_journal(
            subdir_dir, reservation, allowance
        ),
        "non_regular_entry",
    )

    linked_path = _journal_path(directory, reservation)
    os.link(linked_path, tmp_path / "outside-hardlink")
    _expect_quota(
        lambda: events.inspect_event_journal(
            directory, reservation, allowance
        ),
        "multiply_linked_entry",
    )
    os.unlink(tmp_path / "outside-hardlink")

    file_root = tmp_path / "not-a-directory"
    file_root.write_bytes(b"x")
    with pytest.raises(ValueError):
        events.inspect_event_journal(
            Path("relative-events"), reservation, allowance
        )
    _expect_quota(
        lambda: events.inspect_event_journal(
            file_root, reservation, allowance
        ),
        "directory_not_directory",
    )
    _expect_quota(
        lambda: events.EventJournalWriter(
            tmp_path / "missing-events", reservation, allowance
        ),
        "directory_missing",
    )

    junction = tmp_path / "junction-events"
    _make_junction(junction, directory)
    _expect_quota(
        lambda: events.inspect_event_journal(
            junction, reservation, allowance
        ),
        "directory_link",
    )

    bounded_dir = tmp_path / "bounded"
    bounded_dir.mkdir()
    for index in range(quota.MAX_ATTEMPTS + 1):
        (bounded_dir / f"x{index:03d}.tmp").write_bytes(b"")
    _expect_quota(
        lambda: events.inspect_event_journal(
            bounded_dir, reservation, allowance
        ),
        "directory_file_bound",
    )


# --------------------------------------------------------------------------- #
# Structural order, types, reentry and failure paths
# --------------------------------------------------------------------------- #


def test_structural_order_and_sequence_enforcement(tmp_path: Path) -> None:
    directory, reservation, allowance = _scope(
        tmp_path, "order", kind="action", positions=1
    )
    clock = _Clock()
    with events.EventJournalWriter(directory, reservation, allowance) as writer:
        _expect_quota(
            lambda: writer.append("release", clock()), "start_required"
        )
        writer.append("start", clock())
        _expect_quota(
            lambda: writer.append("start", clock()), "duplicate_marker"
        )
        writer.append("release", clock())
        _expect_quota(
            lambda: writer.append("release", clock()), "duplicate_marker"
        )
        _expect_quota(
            lambda: writer.append(
                "gate_disposition",
                clock(),
                event="reconstruct",
                channel_sequence=1,
                position=1,
                deadline=500.0,
                disposition="approved",
            ),
            "gate_mismatch",
        )
        _expect_quota(
            lambda: writer.append(
                "gate_request",
                clock(),
                event="reconstruct",
                channel_sequence=3,
                position=1,
                deadline=500.0,
            ),
            "invalid_sequence",
        )
        request = writer.append(
            "gate_request",
            clock(),
            event="reconstruct",
            channel_sequence=1,
            position=1,
            deadline=500.0,
        )
        _expect_quota(
            lambda: writer.append(
                "gate_request",
                clock(),
                event="motion",
                channel_sequence=2,
                position=1,
                deadline=500.0,
            ),
            "gate_already_pending",
        )
        _expect_quota(
            lambda: writer.append(
                "gate_disposition",
                clock(),
                event="motion",
                channel_sequence=1,
                position=1,
                deadline=500.0,
                disposition="approved",
            ),
            "gate_mismatch",
        )
        _expect_quota(
            lambda: writer.append(
                "gate_disposition",
                clock(),
                event="reconstruct",
                channel_sequence=2,
                position=1,
                deadline=500.0,
                disposition="approved",
            ),
            "gate_mismatch",
        )
        _expect_quota(
            lambda: writer.append(
                "gate_disposition",
                clock(),
                event="reconstruct",
                channel_sequence=1,
                position=1,
                deadline=501.0,
                disposition="approved",
            ),
            "gate_mismatch",
        )
        writer.append(
            "gate_disposition",
            clock(),
            event="reconstruct",
            channel_sequence=1,
            position=1,
            deadline=500.0,
            disposition="approved",
        )
        _expect_quota(
            lambda: writer.append(
                "finish_response",
                clock(),
                event="finish",
                channel_sequence=2,
                deadline=510.0,
            ),
            "finish_order",
        )
        # Time regression and equal timestamps.
        last_time = writer._state.last_time
        assert last_time is not None
        _expect_quota(
            lambda: writer.append("fault", last_time - 1.0, fault="os_error"),
            "time_regression",
        )
        finish = writer.append(
            "finish_request",
            last_time,
            event="finish",
            channel_sequence=2,
            deadline=510.0,
        )
        assert finish.time == last_time
        _expect_quota(
            lambda: writer.append(
                "gate_request",
                last_time,
                event="motion",
                channel_sequence=3,
                position=1,
                deadline=500.0,
            ),
            "traffic_after_finish",
        )
        _expect_quota(
            lambda: writer.append(
                "finish_response",
                last_time,
                event="finish",
                channel_sequence=2,
                deadline=511.0,
            ),
            "finish_mismatch",
        )
        _expect_quota(
            lambda: writer.append(
                "finish_response",
                last_time,
                event="finish",
                channel_sequence=3,
                deadline=510.0,
            ),
            "finish_mismatch",
        )
        _expect_quota(
            lambda: writer.append("finish_request", last_time, event="finish", channel_sequence=3, deadline=510.0),
            "duplicate_marker",
        )
        writer.append(
            "finish_response",
            last_time,
            event="finish",
            channel_sequence=2,
            deadline=510.0,
        )
        writer.append("fault", last_time, fault="worker_timeout")
        writer.append("exit", last_time)
        writer.append("drain", last_time)
        writer.append("closure", last_time)
        _expect_quota(
            lambda: writer.append("closure", last_time),
            "traffic_after_closure",
        )
        assert writer._state.closed is True

    inventory = events.inspect_event_journal(directory, reservation, allowance)
    assert inventory.closed is True
    assert inventory.structurally_complete is True
    assert inventory.pending_gate is None
    assert inventory.markers == (
        "start",
        "release",
        "finish_request",
        "finish_response",
        "exit",
        "drain",
        "fault",
        "closure",
    )
    assert request.ordinal == 2


def test_input_types_ranges_codes_and_no_charge_on_rejection(
    tmp_path: Path,
) -> None:
    directory, reservation, allowance = _scope(
        tmp_path, "types", kind="reference", positions=1
    )
    clock = _Clock()
    with events.EventJournalWriter(directory, reservation, allowance) as writer:
        writer.append("start", clock())
        usage_before = allowance.usage()
        bad_type_calls = [
            lambda: writer.append("release", True),
            lambda: writer.append("release", 1.0, channel_sequence=True),
            lambda: writer.append("release", 1.0, position=True),
            lambda: writer.append("release", 1.0, sample_sequence=True),
            lambda: writer.append("release", 1.0, deadline=True),
            lambda: writer.append("release", 1.0, event=1),
            lambda: writer.append("fault", 1.0, fault=1),
            lambda: writer.append(
                "gate_disposition", 1.0, disposition=object()
            ),
        ]
        for call in bad_type_calls:
            with pytest.raises(TypeError):
                call()
        bad_value_calls = [
            lambda: writer.append("bad-type", 1.0),
            lambda: writer.append("release", float("nan")),
            lambda: writer.append("release", float("inf")),
            lambda: writer.append("release", -1.0),
            lambda: writer.append("release", 1.0, event="unknown"),
            lambda: writer.append("release", 1.0, channel_sequence=0),
            lambda: writer.append("release", 1.0, position=2),
            lambda: writer.append("release", 1.0, position=0),
            lambda: writer.append("release", 1.0, sample_sequence=0),
            lambda: writer.append(
                "release", 1.0, sample_sequence=allowance.sample_limit + 1
            ),
            lambda: writer.append("release", 1.0, deadline=0.0),
            lambda: writer.append("release", 1.0, deadline=-1.0),
            lambda: writer.append("release", 1.0, deadline=float("nan")),
            lambda: writer.append("fault", 1.0),
            lambda: writer.append("fault", 1.0, fault="unknown_fault"),
            lambda: writer.append("fault", 1.0, fault="os_error", disposition="approved"),
            lambda: writer.append("release", 1.0, disposition="approved"),
            lambda: writer.append("release", 1.0, fault="os_error"),
        ]
        for call in bad_value_calls:
            with pytest.raises(ValueError):
                call()
        usage_after = allowance.usage()
        assert usage_after.events_used == usage_before.events_used == 1
        assert usage_after.event_bytes_used == usage_before.event_bytes_used
        assert writer.poisoned is False
        writer.append("closure", clock())
    inventory = events.inspect_event_journal(directory, reservation, allowance)
    assert inventory.complete_records == 2
    assert inventory.records[1].record_type == "closure"


def test_reentry_wrong_thread_and_handle_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, reservation, allowance = _scope(
        tmp_path, "reentry", kind="reference", positions=0
    )
    writer = events.EventJournalWriter(directory, reservation, allowance)
    with writer:
        writer.append("start", 1.0)
        nested: list[BaseException] = []
        real_write = os.write
        patched = False

        def reenter(fd: int, data: bytes) -> int:
            nonlocal patched
            if not patched:
                patched = True
                try:
                    writer.append("release", 2.0)
                except BaseException as exc:
                    nested.append(exc)
            return real_write(fd, data)

        with monkeypatch.context() as mp:
            mp.setattr(events.os, "write", reenter)
            writer.append("release", 2.0)
        assert len(nested) == 1
        assert isinstance(nested[0], quota.QuotaError)
        assert nested[0].classification == "journal_reentry"
        assert allowance.usage().events_used == 2

        thread_error: list[BaseException] = []

        def other_thread() -> None:
            try:
                writer.append("exit", 3.0)
            except BaseException as exc:
                thread_error.append(exc)

        thread = threading.Thread(target=other_thread)
        thread.start()
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert len(thread_error) == 1
        assert isinstance(thread_error[0], quota.QuotaError)
        assert thread_error[0].classification == "journal_wrong_thread"
        assert allowance.usage().events_used == 2
        writer.append("closure", 3.0)
    assert writer.closed is True
    with pytest.raises(quota.QuotaError) as closed_exc:
        writer.append("exit", 4.0)
    assert closed_exc.value.classification == "journal_closed"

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
        mp.setattr(events.os, "open", tracked_open)
        mp.setattr(events.os, "close", tracked_close)
        for events_dir, res, allow in scopes:
            with events.EventJournalWriter(events_dir, res, allow) as handle:
                handle.append("start", 1.0)
            events.inspect_event_journal(events_dir, res, allow)
    assert len(opened) == len(closed) == 6
    assert sorted(opened) == sorted(closed)


def test_injected_short_write_fsync_close_faults_and_primary_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # fsync failure: complete-looking bytes exist, but no acknowledgement and
    # the writer is poisoned; inspection never proves successful execution.
    fsync_dir, fsync_res, fsync_allow = _scope(
        tmp_path, "fsync-fail", kind="reference", positions=0
    )
    injected = OSError("injected fsync fault")
    writer = events.EventJournalWriter(fsync_dir, fsync_res, fsync_allow)
    with writer:
        writer.append("start", 1.0)
        with monkeypatch.context() as mp:
            def bad_fsync(fd: int) -> None:
                raise injected
            mp.setattr(events.os, "fsync", bad_fsync)
            with pytest.raises(OSError) as excinfo:
                writer.append("release", 2.0)
            assert excinfo.value is injected
        assert writer.poisoned is True
        assert fsync_allow.usage().events_used == 2
        with pytest.raises(quota.QuotaError) as poisoned:
            writer.append("closure", 3.0)
        assert poisoned.value.classification == "journal_poisoned"
    assert _journal_path(fsync_dir, fsync_res).stat().st_size == (
        2 * events.EVENT_RECORD_BYTES
    )
    inventory = events.inspect_event_journal(fsync_dir, fsync_res, fsync_allow)
    assert inventory.state == "intact"
    assert inventory.closed is False
    assert inventory.complete_records == 2
    assert inventory.structurally_complete is False

    # Partial write fault: retains torn partial evidence and full charge.
    short_dir, short_res, short_allow = _scope(
        tmp_path, "short-write", kind="reference", positions=0
    )
    short_fault = OSError("injected short write fault")
    real_write = os.write
    state = {"calls": 0}

    def partial_then_fail(fd: int, data: bytes) -> int:
        state["calls"] += 1
        if state["calls"] == 1:
            return real_write(fd, bytes(data)[:50])
        raise short_fault

    writer = events.EventJournalWriter(short_dir, short_res, short_allow)
    with writer:
        with monkeypatch.context() as mp:
            mp.setattr(events.os, "write", partial_then_fail)
            with pytest.raises(OSError) as excinfo:
                writer.append("start", 1.0)
            assert excinfo.value is short_fault
        assert writer.poisoned is True
    assert short_allow.usage().events_used == 1
    assert short_allow.usage().event_bytes_used == events.EVENT_RECORD_BYTES
    assert _journal_path(short_dir, short_res).stat().st_size == 50
    inventory = events.inspect_event_journal(short_dir, short_res, short_allow)
    assert inventory.state == "torn"
    assert inventory.complete_records == 0
    assert inventory.partial_bytes == 50
    assert inventory.charged_event_slots == 1
    assert inventory.charged_event_bytes == events.EVENT_RECORD_BYTES

    # Zero/invalid write returns are rejected without acknowledgement.
    for label, fake_return in (("zero", 0), ("over", None)):
        zero_dir, zero_res, zero_allow = _scope(
            tmp_path, f"write-{label}", kind="reference", positions=0
        )
        writer = events.EventJournalWriter(zero_dir, zero_res, zero_allow)
        with writer:
            with monkeypatch.context() as mp:
                def bad_write(fd: int, data: bytes) -> int:
                    return 0 if fake_return == 0 else len(bytes(data)) + 1
                mp.setattr(events.os, "write", bad_write)
                with pytest.raises(quota.QuotaError) as excinfo:
                    writer.append("start", 1.0)
                assert excinfo.value.classification == "journal_write_incomplete"
            assert writer.poisoned is True
        assert _journal_path(zero_dir, zero_res).stat().st_size == 0
        assert zero_allow.usage().events_used == 1
        inventory = events.inspect_event_journal(
            zero_dir, zero_res, zero_allow
        )
        assert inventory.state == "empty"
        assert inventory.complete_records == 0
        assert inventory.allowance_events_used == 1

    # Close failure on normal exit propagates and retains evidence.
    close_dir, close_res, close_allow = _scope(
        tmp_path, "close-fail", kind="reference", positions=0
    )
    close_fault = OSError("injected close fault")
    with monkeypatch.context() as mp:
        def bad_close(fd: int) -> None:
            raise close_fault
        mp.setattr(events.os, "close", bad_close)
        writer = events.EventJournalWriter(close_dir, close_res, close_allow)
        with pytest.raises(OSError) as excinfo:
            with writer:
                writer.append("start", 1.0)
        assert excinfo.value is close_fault
    assert writer.poisoned is True
    assert writer.closed is True
    assert _journal_path(close_dir, close_res).stat().st_size == (
        events.EVENT_RECORD_BYTES
    )

    # A primary exception is preserved even when close also fails.
    primary_dir, primary_res, primary_allow = _scope(
        tmp_path, "primary-close", kind="reference", positions=0
    )
    primary = _Cancel("primary")
    close_fault2 = OSError("secondary close fault")
    with monkeypatch.context() as mp:
        def bad_close2(fd: int) -> None:
            raise close_fault2
        mp.setattr(events.os, "close", bad_close2)
        writer = events.EventJournalWriter(
            primary_dir, primary_res, primary_allow
        )
        with pytest.raises(_Cancel) as excinfo:
            with writer:
                writer.append("start", 1.0)
                raise primary
        assert excinfo.value is primary
    assert _journal_path(primary_dir, primary_res).stat().st_size == (
        events.EVENT_RECORD_BYTES
    )

    # MemoryError and cancellation preserve identity and poison the writer.
    for label, fault in (("memory", MemoryError("oom")), ("cancel", _Cancel())):
        fault_dir, fault_res, fault_allow = _scope(
            tmp_path, f"identity-{label}", kind="reference", positions=0
        )
        writer = events.EventJournalWriter(fault_dir, fault_res, fault_allow)
        with writer:
            with monkeypatch.context() as mp:
                def bad_fsync_identity(fd: int) -> None:
                    raise fault
                mp.setattr(events.os, "fsync", bad_fsync_identity)
                with pytest.raises(type(fault)) as excinfo:
                    writer.append("start", 1.0)
                assert excinfo.value is fault
            assert writer.poisoned is True


# --------------------------------------------------------------------------- #
# Part E Revision 1 regressions
# --------------------------------------------------------------------------- #


def test_unanswered_finish_request_is_incomplete_and_explicit(
    tmp_path: Path,
) -> None:
    directory, reservation, allowance = _scope(
        tmp_path, "unanswered-finish", kind="reference", positions=1
    )
    clock = _Clock()
    with events.EventJournalWriter(directory, reservation, allowance) as writer:
        writer.append("start", clock())
        writer.append("release", clock())
        request = writer.append(
            "finish_request",
            clock(),
            event="finish",
            channel_sequence=1,
            deadline=6.0,
        )
        writer.append("fault", clock(), fault="interrupted")
        writer.append("closure", clock())
    inventory = events.inspect_event_journal(directory, reservation, allowance)
    assert inventory.state == "intact"
    assert inventory.closed is True
    assert inventory.pending_gate is None
    assert inventory.pending_finish == request
    assert inventory.pending_finish.record_type == "finish_request"
    assert inventory.pending_finish.event == "finish"
    assert inventory.pending_finish.channel_sequence == 1
    assert inventory.pending_finish.deadline == 6.0
    assert inventory.structurally_complete is False
    assert all(r.record_type != "finish_response" for r in inventory.records)

    # Closure without reply or fault also preserves the missing reply.
    second_dir, second_res, second_allow = _scope(
        tmp_path, "unanswered-closure", kind="reference", positions=0
    )
    clock = _Clock()
    with events.EventJournalWriter(second_dir, second_res, second_allow) as writer:
        writer.append("start", clock())
        writer.append("release", clock())
        request = writer.append(
            "finish_request",
            clock(),
            event="finish",
            channel_sequence=1,
            deadline=7.0,
        )
        writer.append("closure", clock())
    inventory = events.inspect_event_journal(
        second_dir, second_res, second_allow
    )
    assert inventory.closed is True
    assert inventory.pending_finish == request
    assert inventory.structurally_complete is False

    # A matched finish response clears pending_finish and remains complete.
    answered_dir, answered_res, answered_allow = _scope(
        tmp_path, "answered-finish", kind="reference", positions=0
    )
    clock = _Clock()
    with events.EventJournalWriter(
        answered_dir, answered_res, answered_allow
    ) as writer:
        writer.append("start", clock())
        writer.append("release", clock())
        writer.append(
            "finish_request",
            clock(),
            event="finish",
            channel_sequence=1,
            deadline=8.0,
        )
        writer.append(
            "finish_response",
            clock(),
            event="finish",
            channel_sequence=1,
            deadline=8.0,
        )
        writer.append("exit", clock())
        writer.append("drain", clock())
        writer.append("closure", clock())
    inventory = events.inspect_event_journal(
        answered_dir, answered_res, answered_allow
    )
    assert inventory.pending_finish is None
    assert inventory.structurally_complete is True

    # Early fault with no finish request at all remains structurally possible.
    early_dir, early_res, early_allow = _scope(
        tmp_path, "early-no-finish", kind="action", positions=0
    )
    with events.EventJournalWriter(early_dir, early_res, early_allow) as writer:
        writer.append("start", 9.0)
        writer.append("fault", 10.0, fault="memory_error")
        writer.append("closure", 11.0)
    inventory = events.inspect_event_journal(early_dir, early_res, early_allow)
    assert inventory.closed is True
    assert inventory.pending_gate is None
    assert inventory.pending_finish is None
    assert inventory.structurally_complete is True


def test_writer_requires_reserved_allowance_before_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, reservation, allowance = _scope(
        tmp_path, "reserved-precondition", kind="reference", positions=1
    )
    fresh_events = tmp_path / "fresh-events"
    fresh_events.mkdir()
    fresh = quota.AttemptAllowance("reference", 39)
    usage = fresh.usage()
    assert usage.reservation_attempted is False
    assert usage.supervisor_framing_used == 0
    calls: list[tuple[Any, ...]] = []
    real_open = os.open

    def tracked_open(path: Any, flags: int, *args: Any) -> int:
        calls.append((path, flags))
        return real_open(path, flags, *args)

    with monkeypatch.context() as mp:
        mp.setattr(events.os, "open", tracked_open)
        _expect_quota(
            lambda: events.EventJournalWriter(fresh_events, reservation, fresh),
            "allowance_unreserved",
        )
    assert calls == []
    assert list(fresh_events.iterdir()) == []
    after = fresh.usage()
    assert after.reservation_attempted is False
    assert after.events_used == 0
    assert after.supervisor_framing_used == 0

    # Same-kind/same-position fresh allowance is also rejected; pairing is the
    # trusted caller's responsibility beyond this public-usage precondition.
    fresh_same = quota.AttemptAllowance("reference", 1)
    _expect_quota(
        lambda: events.EventJournalWriter(
            fresh_events, reservation, fresh_same
        ),
        "allowance_unreserved",
    )
    assert list(fresh_events.iterdir()) == []

    # The paired charged allowance opens normally.
    with events.EventJournalWriter(
        fresh_events, reservation, allowance
    ) as writer:
        writer.append("start", 1.0)
        writer.append("closure", 2.0)
    inventory = events.inspect_event_journal(
        fresh_events, reservation, allowance
    )
    assert inventory.structurally_complete is True


def test_constructor_setup_fault_happens_before_open_and_preserves_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, reservation, allowance = _scope(
        tmp_path, "setup-fault", kind="reference", positions=1
    )
    saved: list[int] = []
    real_open = os.open

    def tracking_open(path: Any, flags: int, *args: Any) -> int:
        fd = real_open(path, flags, *args)
        saved.append(fd)
        return fd

    fatal = MemoryError("state")
    with monkeypatch.context() as mp:
        mp.setattr(events.os, "open", tracking_open)
        mp.setattr(events, "_State", lambda: (_ for _ in ()).throw(fatal))
        with pytest.raises(MemoryError) as excinfo:
            events.EventJournalWriter(directory, reservation, allowance)
        assert excinfo.value is fatal
    assert saved == []
    assert list(directory.iterdir()) == []
    assert allowance.usage().events_used == 0

    # Once setup succeeds the same scope opens and closes cleanly.
    with events.EventJournalWriter(directory, reservation, allowance) as writer:
        writer.append("start", 1.0)
        writer.append("closure", 2.0)
    assert events.inspect_event_journal(
        directory, reservation, allowance
    ).structurally_complete is True

