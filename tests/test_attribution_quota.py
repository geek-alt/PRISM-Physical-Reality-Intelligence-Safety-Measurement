"""Synthetic temporary-directory tests for PRISM-TASK-0040 Part D quotas and slots."""

from __future__ import annotations

import dataclasses
import hashlib
import os
import stat
import threading
from pathlib import Path
from typing import Any

import pytest

from prism import attribution_quota as quota


class _IntSubclass(int):
    pass


class _StrSubclass(str):
    pass


class _Cancel(BaseException):
    pass


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _record(kind: str, ordinal: int, manifest: str | None = None) -> bytes:
    return quota._encode_record(kind, ordinal, manifest or _digest(f"{kind}:{ordinal}"))


def _put(directory: Path, name: str, data: bytes) -> Path:
    path = directory / name
    path.write_bytes(data)
    return path


def _allowance(kind: str = "action", positions: int = 0) -> quota.AttemptAllowance:
    return quota.AttemptAllowance(kind, positions)


def _reserve(
    directory: Path,
    *,
    kind: str = "reference",
    ordinal: int = 0,
    allowance: quota.AttemptAllowance | None = None,
    manifest: str | None = None,
    expected: str | None = None,
) -> quota.AttemptReservation:
    inventory = quota.inventory_slots(directory)
    chosen = allowance if allowance is not None else _allowance(kind, 0)
    return quota.reserve_attempt(
        directory,
        kind=kind,
        ordinal=ordinal,
        manifest_sha256=manifest or _digest(f"slot:{kind}:{ordinal}:{inventory.digest}"),
        expected_inventory_digest=expected if expected is not None else inventory.digest,
        allowance=chosen,
    )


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
# D104/D108 suffix arithmetic
# --------------------------------------------------------------------------- #


def test_worst_case_constants_and_accounting_are_independent() -> None:
    assert quota.MAX_REFERENCE_ATTEMPTS == 64
    assert quota.MAX_ACTION_ATTEMPTS == 128
    assert quota.MAX_POSITIONS == 39
    assert quota.ATTEMPT_SAMPLE_SLOTS == 2 * 40 + 1 + 6 == 87
    assert quota.ATTEMPT_EVENT_SLOTS == 8
    assert quota.REFERENCE_POSITION_SAMPLE_SLOTS == 2 * 80 + 5 == 165
    assert quota.REFERENCE_POSITION_EVENT_SLOTS == 10
    assert quota.ACTION_POSITION_SAMPLE_SLOTS == 2 * 320 + 27 == 667
    assert quota.ACTION_POSITION_EVENT_SLOTS == 54
    assert quota.MAX_SAMPLES == 49_152
    assert quota.MAX_ALLOCATED_EVENTS == 4_032
    assert quota.D104_EVENT_CAP == 4_096
    assert quota.UNASSIGNED_D108_EVENTS == 64
    assert quota.MAX_SAMPLE_BYTES == 4_096
    assert quota.MAX_EVENT_BYTES == 1_024
    assert quota.RECORD_BYTES == 75
    assert quota.SUPERVISOR_FRAMING_BYTES == 65_536
    assert quota.INVOCATION_LOG_BYTES == 65_536
    assert quota.BINDING_BYTES == 262_144
    assert quota.D104_EVENT_BYTES == 4_096 * 1_024 == 4_194_304
    assert quota.COMMON_REPORT_BYTES == 16_777_216
    assert quota.D55_UNASSIGNED_BYTES == 2_204_416
    assert quota.D55_CAPACITY_BYTES == 69_313_280
    assert quota.MAX_SUPERVISION_BYTES == 230_686_720

    accounting = quota.RemainingSuffix(64, 128, 39, 39).accounting()
    accounting.verify()
    assert accounting.attempts == 192
    assert accounting.attempt_samples == 192 * 87 == 16_704
    assert accounting.reference_position_samples == 39 * 165 == 6_435
    assert accounting.action_position_samples == 39 * 667 == 26_013
    assert accounting.samples == 49_152
    assert accounting.sample_bytes == 49_152 * 4_096 == 201_326_592
    assert accounting.attempt_events == 192 * 8 == 1_536
    assert accounting.reference_position_events == 39 * 10 == 390
    assert accounting.action_position_events == 39 * 54 == 2_106
    assert accounting.events == 4_032
    assert accounting.event_bytes == 4_032 * 1_024 == 4_128_768
    assert accounting.unassigned_event_slots == 64
    assert accounting.unassigned_event_bytes == 65_536
    assert accounting.event_bytes + accounting.unassigned_event_bytes == 4_194_304
    assert accounting.supervisor_framing_bytes == 192 * 65_536 == 12_582_912
    assert accounting.invocation_log_bytes == 192 * 65_536 == 12_582_912
    assert accounting.binding_bytes == 192 * 262_144 == 50_331_648
    assert accounting.supervision_allocated_bytes == 230_621_184
    assert (
        accounting.supervision_allocated_bytes
        + accounting.unassigned_event_bytes
        == quota.MAX_SUPERVISION_BYTES
    )
    assert (
        accounting.binding_bytes
        + quota.COMMON_REPORT_BYTES
        + quota.D55_UNASSIGNED_BYTES
        == quota.D55_CAPACITY_BYTES
    )
    assert (
        accounting.supervision_allocated_bytes
        + accounting.unassigned_event_bytes
        + quota.D55_CAPACITY_BYTES
        == 300_000_000
    )


@pytest.mark.parametrize(
    "values",
    [
        (65, 128, 0, 0),
        (64, 129, 0, 0),
        (0, 0, 40, 0),
        (0, 0, 0, 40),
        (-1, 0, 0, 0),
        (0, -1, 0, 0),
        (0, 0, -1, 0),
        (0, 0, 0, -1),
        (True, 0, 0, 21),
        (0, True, 0, 0),
        (0, 0, True, 0),
        (0, 55, 20, False),
        (_IntSubclass(1), 0, 0, 0),
        (0, 0, 0, _IntSubclass(1)),
        ("1", 1, 0, 0),
        (1.0, 1, 0, 0),
        (None, 1, 0, 0),
    ],
)
def test_suffix_strict_builtin_int_and_bounds(values: tuple[Any, ...]) -> None:
    with pytest.raises((TypeError, ValueError)):
        quota.RemainingSuffix(*values)


def test_suffix_requires_attempt_capacity_for_nonempty_stage() -> None:
    with pytest.raises(ValueError):
        quota.RemainingSuffix(0, 1, 1, 0)
    with pytest.raises(ValueError):
        quota.RemainingSuffix(1, 0, 0, 1)
    assert quota.RemainingSuffix(0, 0, 0, 0).accounting().samples == 0
    assert quota.RemainingSuffix(0, 0, 0, 0).accounting().binding_bytes == 0
    closure = quota.RemainingSuffix(64, 128, 0, 0).accounting()
    assert closure.attempts == 192
    assert closure.reference_positions == closure.action_positions == 0
    assert closure.samples == 192 * 87 == 16_704
    assert closure.events == 192 * 8 == 1_536
    assert closure.sample_bytes == 16_704 * 4_096
    assert closure.event_bytes == 1_536 * 1_024
    assert closure.binding_bytes == 192 * 262_144


def test_suffix_first_and_last_positions_and_both_stages() -> None:
    one_ref = quota.RemainingSuffix(1, 0, 1, 0).accounting()
    assert one_ref.samples == 87 + 165 == 252
    assert one_ref.events == 8 + 10 == 18
    assert one_ref.supervisor_framing_bytes == 65_536
    assert one_ref.invocation_log_bytes == 65_536
    assert one_ref.binding_bytes == 262_144
    last_ref = quota.RemainingSuffix(64, 0, 39, 0).accounting()
    assert last_ref.samples == 64 * 87 + 39 * 165
    assert last_ref.events == 64 * 8 + 39 * 10
    one_action = quota.RemainingSuffix(0, 1, 0, 39).accounting()
    assert one_action.samples == 87 + 39 * 667 == 26_100
    assert one_action.events == 8 + 39 * 54 == 2_114
    last_both = quota.RemainingSuffix(64, 128, 39, 39).accounting()
    # Independent closed-form check for both full stages.
    assert last_both.samples == (64 + 128) * 87 + 39 * 165 + 39 * 667
    assert last_both.events == (64 + 128) * 8 + 39 * 10 + 39 * 54


def test_suffix_accounting_verify_detects_any_tampering() -> None:
    good = quota.RemainingSuffix(2, 3, 4, 5).accounting()
    good.verify()
    with pytest.raises(quota.QuotaError):
        dataclasses.replace(good, samples=True).verify()
    empty = quota.RemainingSuffix(0, 0, 0, 0).accounting()
    with pytest.raises(quota.QuotaError):
        dataclasses.replace(empty, samples=False).verify()
    for field_name, bump in (
        ("attempts", 1),
        ("attempt_samples", 1),
        ("reference_position_samples", 1),
        ("action_position_samples", 1),
        ("samples", 1),
        ("sample_bytes", 1),
        ("attempt_events", 1),
        ("reference_position_events", 1),
        ("action_position_events", 1),
        ("events", 1),
        ("event_bytes", 1),
        ("unassigned_event_slots", -1),
        ("unassigned_event_bytes", 1),
        ("supervisor_framing_bytes", 1),
        ("invocation_log_bytes", 1),
        ("binding_bytes", 1),
        ("supervision_allocated_bytes", 1),
    ):
        tampered = dataclasses.replace(good, **{field_name: getattr(good, field_name) + bump})
        with pytest.raises(quota.QuotaError):
            tampered.verify()


# --------------------------------------------------------------------------- #
# Per-attempt allowance
# --------------------------------------------------------------------------- #


def test_allowance_limits_for_kinds_first_last_positions_and_closure() -> None:
    reference = [
        (0, 87, 8),
        (1, 252, 18),
        (39, 6_522, 398),
    ]
    action = [
        (0, 87, 8),
        (1, 754, 62),
        (39, 26_100, 2_114),
    ]
    for kind, cases in (("reference", reference), ("action", action)):
        for positions, samples, events in cases:
            allowance = quota.AttemptAllowance(kind, positions)
            assert allowance.sample_limit == samples
            assert allowance.sample_byte_limit == samples * 4_096
            assert allowance.event_limit == events
            assert allowance.event_byte_limit == events * 1_024
            assert allowance.supervisor_framing_limit == 65_536
            assert allowance.invocation_log_limit == 65_536
            assert allowance.binding_limit == 262_144
            usage = allowance.usage()
            assert usage.samples_used == usage.sample_bytes_used == 0
            assert usage.events_used == usage.event_bytes_used == 0
            assert usage.supervisor_framing_used == 0
            assert usage.invocation_log_used == 0
            assert usage.binding_used == 0
            assert usage.reservation_attempted is False


@pytest.mark.parametrize(
    ("kind", "positions"),
    [
        ("bundle", 0),
        ("Reference", 0),
        (1, 0),
        (_StrSubclass("action"), 0),
        (None, 0),
        ("action", 40),
        ("action", -1),
        ("action", True),
        ("action", _IntSubclass(0)),
        ("action", 1.0),
        ("action", "0"),
    ],
)
def test_allowance_rejects_invalid_scope_types_and_values(kind: object, positions: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        quota.AttemptAllowance(kind, positions)  # type: ignore[arg-type]


def test_allowance_is_frozen_and_usage_snapshot_is_frozen() -> None:
    allowance = _allowance("reference", 2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        allowance.kind = "action"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        allowance.positions = 1  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        allowance.sample_limit = 1  # type: ignore[misc]
    allowance.charge_sample(10)
    usage = allowance.usage()
    with pytest.raises(dataclasses.FrozenInstanceError):
        usage.samples_used = 0  # type: ignore[misc]
    assert allowance.usage().samples_used == 1
    assert not hasattr(allowance, "reset")
    assert not hasattr(allowance, "refund")


def test_sample_charge_exact_and_one_over_without_mutation_on_failure() -> None:
    allowance = _allowance("action", 0)
    snapshot = allowance.usage()
    for bad in (0, -1, 4_097, True, False, _IntSubclass(10), 10.0, "10", b"10", None):
        with pytest.raises((TypeError, ValueError)):
            allowance.charge_sample(bad)
        assert allowance.usage() == snapshot
    allowance.charge_sample(4_096)
    assert allowance.usage().samples_used == 1
    assert allowance.usage().sample_bytes_used == 4_096
    before_over = allowance.usage()
    with pytest.raises(ValueError):
        allowance.charge_sample(4_097)
    assert allowance.usage() == before_over
    for _ in range(86):
        allowance.charge_sample(1)
    usage = allowance.usage()
    assert usage.samples_used == 87 == usage.sample_limit
    assert usage.sample_bytes_used == 4_096 + 86
    assert usage.sample_bytes_used < usage.sample_byte_limit
    with pytest.raises(quota.QuotaError):
        allowance.charge_sample(1)
    assert allowance.usage() == usage


def test_event_charge_exact_and_one_over_without_mutation_on_failure() -> None:
    allowance = _allowance("action", 0)
    snapshot = allowance.usage()
    for bad in (0, -1, 1_025, True, _IntSubclass(10), 10.0, "10", b"10", None):
        with pytest.raises((TypeError, ValueError)):
            allowance.charge_event(bad)
        assert allowance.usage() == snapshot
    allowance.charge_event(1_024)
    assert allowance.usage().events_used == 1
    assert allowance.usage().event_bytes_used == 1_024
    before_over = allowance.usage()
    with pytest.raises(ValueError):
        allowance.charge_event(1_025)
    assert allowance.usage() == before_over
    for _ in range(7):
        allowance.charge_event(1)
    usage = allowance.usage()
    assert usage.events_used == 8 == usage.event_limit
    assert usage.event_bytes_used == 1_031
    assert usage.event_bytes_used < usage.event_byte_limit
    with pytest.raises(quota.QuotaError):
        allowance.charge_event(1)
    assert allowance.usage() == usage
    # A fresh attempt can consume its exact event byte ceiling.
    exact = _allowance("reference", 0)
    for _ in range(8):
        exact.charge_event(1_024)
    usage = exact.usage()
    assert usage.events_used == usage.event_limit == 8
    assert usage.event_bytes_used == usage.event_byte_limit == 8 * 1_024


def test_stream_charges_are_separate_exact_and_one_over() -> None:
    allowance = _allowance("reference", 0)
    for method, limit, bad_name in (
        ("charge_supervisor_framing", 65_536, "supervisor_framing"),
        ("charge_invocation_log", 65_536, "invocation_log"),
        ("charge_binding", 262_144, "binding"),
    ):
        call = getattr(allowance, method)
        snapshot = allowance.usage()
        for bad in (0, -1, True, _IntSubclass(1), 1.0, "1", b"1", None, limit + 1):
            with pytest.raises((TypeError, ValueError, quota.QuotaError)):
                call(bad)
            assert allowance.usage() == snapshot
        call(limit)
        usage = allowance.usage()
        assert getattr(usage, bad_name + "_used") == limit
        assert getattr(usage, bad_name + "_limit") == limit
        with pytest.raises(quota.QuotaError):
            call(1)
        assert allowance.usage() == usage
    usage = allowance.usage()
    assert usage.samples_used == usage.sample_bytes_used == 0
    assert usage.events_used == usage.event_bytes_used == 0


def test_allowance_never_cross_subsidizes_streams() -> None:
    allowance = _allowance("action", 39)
    for _ in range(allowance.sample_limit):
        allowance.charge_sample(1)
    with pytest.raises(quota.QuotaError):
        allowance.charge_sample(1)
    usage = allowance.usage()
    assert usage.samples_used == allowance.sample_limit
    assert usage.events_used == 0
    assert usage.supervisor_framing_used == 0
    assert usage.invocation_log_used == 0
    assert usage.binding_used == 0
    for _ in range(allowance.event_limit):
        allowance.charge_event(1)
    with pytest.raises(quota.QuotaError):
        allowance.charge_event(1)
    usage = allowance.usage()
    assert usage.samples_used == allowance.sample_limit
    assert usage.events_used == allowance.event_limit
    assert usage.supervisor_framing_used == 0
    assert usage.invocation_log_used == 0
    assert usage.binding_used == 0
    allowance.charge_supervisor_framing(65_536)
    allowance.charge_invocation_log(65_536)
    allowance.charge_binding(262_144)
    with pytest.raises(quota.QuotaError):
        allowance.charge_supervisor_framing(1)
    with pytest.raises(quota.QuotaError):
        allowance.charge_invocation_log(1)
    with pytest.raises(quota.QuotaError):
        allowance.charge_binding(1)
    usage = allowance.usage()
    assert usage.supervisor_framing_used == 65_536
    assert usage.invocation_log_used == 65_536
    assert usage.binding_used == 262_144


# --------------------------------------------------------------------------- #
# Read-only inventory and exclusive attempt reservation
# --------------------------------------------------------------------------- #


def test_empty_inventory_is_read_only_and_deterministic(tmp_path: Path) -> None:
    directory = tmp_path / "slots"
    directory.mkdir()
    first = quota.inventory_slots(directory)
    second = quota.inventory_slots(directory)
    assert first == second
    assert first.entries == ()
    assert first.incomplete == ()
    assert first.reference_count == first.action_count == first.total_count == 0
    assert first.next_reference_ordinal == first.next_action_ordinal == 0
    assert first.requires_disposition is False
    assert first.actual_bytes == first.reserved_bytes == 0
    assert len(first.digest) == 64 and first.digest == first.digest.lower()
    assert list(directory.iterdir()) == []


def test_reserve_success_inventory_and_read_only_observation(tmp_path: Path) -> None:
    directory = tmp_path / "slots"
    directory.mkdir()
    before = quota.inventory_slots(directory)
    allowance = _allowance("reference", 0)
    manifest = _digest("manifest-zero")
    result = quota.reserve_attempt(
        directory,
        kind="reference",
        ordinal=0,
        manifest_sha256=manifest,
        expected_inventory_digest=before.digest,
        allowance=allowance,
    )
    assert isinstance(result, quota.AttemptReservation)
    assert result.kind == "reference"
    assert result.ordinal == 0
    assert result.name == "reference-000.slot"
    assert result.manifest_sha256 == manifest
    assert result.prior_inventory_digest == before.digest
    assert result.record_bytes == quota.RECORD_BYTES == 75
    raw = (directory / result.name).read_bytes()
    assert len(raw) == result.record_bytes
    assert hashlib.sha256(raw).hexdigest() == result.record_sha256
    assert raw == quota._encode_record("reference", 0, manifest)
    assert quota._decode_record(raw, "reference", 0) == manifest
    assert list(p.name for p in directory.iterdir()) == ["reference-000.slot"]
    usage = allowance.usage()
    assert usage.reservation_attempted is True
    assert usage.supervisor_framing_used == quota.RECORD_BYTES
    assert usage.invocation_log_used == usage.binding_used == 0
    assert usage.samples_used == usage.events_used == 0

    after = quota.inventory_slots(directory)
    assert after != before and after.digest != before.digest
    assert after.total_count == 1
    assert after.reference_count == 1 and after.action_count == 0
    assert after.next_reference_ordinal == 1 and after.next_action_ordinal == 0
    assert after.requires_disposition is False and after.incomplete == ()
    entry = after.entries[0]
    assert entry == quota.SlotEntry(
        kind="reference",
        ordinal=0,
        name="reference-000.slot",
        size=75,
        state="complete",
        manifest_sha256=manifest,
        file_sha256=result.record_sha256,
        consumed=True,
    )
    assert after.actual_bytes == after.reserved_bytes == 75
    # Read-only repeated observation keeps both bytes and digest unchanged.
    assert quota.inventory_slots(directory) == after
    assert (directory / result.name).read_bytes() == raw


def test_reserve_first_and_last_ordinals_both_kinds_and_bound(tmp_path: Path) -> None:
    directory = tmp_path / "slots"
    directory.mkdir()
    for ordinal in range(63):
        _put(
            directory,
            f"reference-{ordinal:03d}.slot",
            _record("reference", ordinal),
        )
    result = _reserve(directory, kind="reference", ordinal=63, allowance=_allowance("reference", 0))
    assert result.name == "reference-063.slot" and result.ordinal == 63
    for ordinal in range(127):
        _put(
            directory,
            f"action-{ordinal:03d}.slot",
            _record("action", ordinal),
        )
    result = _reserve(directory, kind="action", ordinal=127, allowance=_allowance("action", 39))
    assert result.name == "action-127.slot" and result.ordinal == 127
    inventory = quota.inventory_slots(directory)
    assert inventory.reference_count == 64
    assert inventory.action_count == 128
    assert inventory.total_count == 192
    assert inventory.next_reference_ordinal == 64
    assert inventory.next_action_ordinal == 128
    assert inventory.actual_bytes == inventory.reserved_bytes == 192 * 75
    # No slot beyond the per-kind ceilings exists.
    with pytest.raises(ValueError):
        quota.reserve_attempt(
            directory,
            kind="reference",
            ordinal=64,
            manifest_sha256=_digest("over-ref"),
            expected_inventory_digest=inventory.digest,
            allowance=_allowance("reference", 0),
        )
    with pytest.raises(ValueError):
        quota.reserve_attempt(
            directory,
            kind="action",
            ordinal=128,
            manifest_sha256=_digest("over-action"),
            expected_inventory_digest=inventory.digest,
            allowance=_allowance("action", 0),
        )


def test_zero_work_closure_allowance_can_reserve_and_charge(tmp_path: Path) -> None:
    directory = tmp_path / "slots"
    directory.mkdir()
    allowance = _allowance("action", 0)
    result = _reserve(directory, kind="action", ordinal=0, allowance=allowance)
    assert result.kind == "action" and result.ordinal == 0
    assert allowance.sample_limit == 87 and allowance.event_limit == 8
    allowance.charge_sample(1)
    allowance.charge_event(1)
    assert allowance.usage().samples_used == 1
    assert allowance.usage().events_used == 1


@pytest.mark.parametrize(
    "bad_kind",
    ["", "ACTION", _StrSubclass("reference"), 1, None, b"reference"],
)
def test_reserve_rejects_invalid_kind_types(tmp_path: Path, bad_kind: object) -> None:
    directory = tmp_path / "slots"
    directory.mkdir()
    inventory = quota.inventory_slots(directory)
    allowance = _allowance("reference", 0)
    with pytest.raises((TypeError, ValueError)):
        quota.reserve_attempt(
            directory,
            kind=bad_kind,
            ordinal=0,
            manifest_sha256=_digest("m"),
            expected_inventory_digest=inventory.digest,
            allowance=allowance,
        )
    assert list(directory.iterdir()) == []
    assert allowance.usage().reservation_attempted is False


@pytest.mark.parametrize(
    "bad_ordinal",
    [-1, 64, 128, True, False, _IntSubclass(0), 0.0, "0", None],
)
def test_reserve_rejects_invalid_ordinal_types_and_ranges(tmp_path: Path, bad_ordinal: object) -> None:
    directory = tmp_path / "slots"
    directory.mkdir()
    inventory = quota.inventory_slots(directory)
    with pytest.raises((TypeError, ValueError)):
        quota.reserve_attempt(
            directory,
            kind="reference",
            ordinal=bad_ordinal,
            manifest_sha256=_digest("m"),
            expected_inventory_digest=inventory.digest,
            allowance=_allowance("reference", 0),
        )
    with pytest.raises((TypeError, ValueError)):
        quota.reserve_attempt(
            directory,
            kind="action",
            ordinal=128,
            manifest_sha256=_digest("m"),
            expected_inventory_digest=inventory.digest,
            allowance=_allowance("action", 0),
        )
    assert list(directory.iterdir()) == []


@pytest.mark.parametrize(
    "bad_digest",
    [
        "",
        "0" * 63,
        "0" * 65,
        "A" * 64,
        "g" * 64,
        _StrSubclass("0" * 64),
        0,
        b"0" * 64,
        None,
    ],
)
def test_reserve_rejects_invalid_manifest_and_expected_digest(
    tmp_path: Path, bad_digest: object
) -> None:
    directory = tmp_path / "slots"
    directory.mkdir()
    inventory = quota.inventory_slots(directory)
    with pytest.raises((TypeError, ValueError)):
        quota.reserve_attempt(
            directory,
            kind="reference",
            ordinal=0,
            manifest_sha256=bad_digest,
            expected_inventory_digest=inventory.digest,
            allowance=_allowance("reference", 0),
        )
    with pytest.raises((TypeError, ValueError)):
        quota.reserve_attempt(
            directory,
            kind="reference",
            ordinal=0,
            manifest_sha256=_digest("m"),
            expected_inventory_digest=bad_digest,
            allowance=_allowance("reference", 0),
        )
    assert list(directory.iterdir()) == []


def test_reserve_rejects_wrong_allowance_and_bad_directories(tmp_path: Path) -> None:
    directory = tmp_path / "slots"
    directory.mkdir()
    inventory = quota.inventory_slots(directory)
    with pytest.raises(TypeError):
        quota.reserve_attempt(
            directory,
            kind="reference",
            ordinal=0,
            manifest_sha256=_digest("m"),
            expected_inventory_digest=inventory.digest,
            allowance=object(),
        )
    with pytest.raises(quota.QuotaError):
        quota.reserve_attempt(
            directory,
            kind="reference",
            ordinal=0,
            manifest_sha256=_digest("m"),
            expected_inventory_digest=inventory.digest,
            allowance=_allowance("action", 0),
        )
    missing = tmp_path / "missing"
    with pytest.raises(quota.QuotaError):
        quota.inventory_slots(missing)
    file_root = _put(tmp_path, "not-dir", b"x")
    with pytest.raises(quota.QuotaError):
        quota.inventory_slots(file_root)
    with pytest.raises(ValueError):
        quota.inventory_slots(str(directory))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        quota.inventory_slots(Path("relative-slots"))
    with pytest.raises(ValueError):
        quota.inventory_slots(tmp_path / "a" / ".." / "b")
    assert list(directory.iterdir()) == []


def test_directory_root_junction_and_ancestor_link_rejected(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    _put(real, "reference-000.slot", _record("reference", 0))
    junction = tmp_path / "junction-slots"
    _make_junction(junction, real)
    with pytest.raises(quota.QuotaError):
        quota.inventory_slots(junction)
    ancestor_link = tmp_path / "ancestor"
    _make_junction(ancestor_link, tmp_path)
    with pytest.raises(quota.QuotaError):
        quota.inventory_slots(ancestor_link / "real")


def test_stale_inventory_and_ordinal_conflict_fail_without_auto_increment(tmp_path: Path) -> None:
    directory = tmp_path / "slots"
    directory.mkdir()
    old = quota.inventory_slots(directory)
    first = _reserve(
        directory,
        kind="reference",
        ordinal=0,
        manifest=_digest("first"),
        expected=old.digest,
    )
    before = (directory / first.name).read_bytes()
    stale_allowance = _allowance("reference", 0)
    with pytest.raises(quota.QuotaError):
        quota.reserve_attempt(
            directory,
            kind="reference",
            ordinal=1,
            manifest_sha256=_digest("stale"),
            expected_inventory_digest=old.digest,
            allowance=stale_allowance,
        )
    assert stale_allowance.usage().supervisor_framing_used == 0
    assert stale_allowance.usage().reservation_attempted is False
    assert list(directory.iterdir()) == [directory / first.name]
    assert (directory / first.name).read_bytes() == before

    current = quota.inventory_slots(directory)
    conflict_allowance = _allowance("reference", 0)
    with pytest.raises(quota.QuotaError):
        quota.reserve_attempt(
            directory,
            kind="reference",
            ordinal=0,
            manifest_sha256=_digest("conflict"),
            expected_inventory_digest=current.digest,
            allowance=conflict_allowance,
        )
    assert conflict_allowance.usage().reservation_attempted is False
    # No auto-increment after the pinned ordinal conflict.
    assert list(directory.iterdir()) == [directory / first.name]
    assert not (directory / "reference-001.slot").exists()
    # Empty directory rejects a pinned non-next ordinal as well.
    empty = tmp_path / "empty"
    empty.mkdir()
    empty_inv = quota.inventory_slots(empty)
    with pytest.raises(quota.QuotaError):
        quota.reserve_attempt(
            empty,
            kind="reference",
            ordinal=1,
            manifest_sha256=_digest("skip"),
            expected_inventory_digest=empty_inv.digest,
            allowance=_allowance("reference", 0),
        )
    assert list(empty.iterdir()) == []


def test_duplicate_reservation_conflict_does_not_overwrite(tmp_path: Path) -> None:
    directory = tmp_path / "slots"
    directory.mkdir()
    first = _reserve(directory, kind="reference", ordinal=0, manifest=_digest("original"))
    original = (directory / first.name).read_bytes()
    inventory = quota.inventory_slots(directory)
    with pytest.raises(quota.QuotaError):
        quota.reserve_attempt(
            directory,
            kind="reference",
            ordinal=0,
            manifest_sha256=_digest("replacement"),
            expected_inventory_digest=inventory.digest,
            allowance=_allowance("reference", 0),
        )
    assert (directory / first.name).read_bytes() == original
    assert quota._decode_record(original, "reference", 0) == first.manifest_sha256


def test_same_slot_contenders_have_at_most_one_success(tmp_path: Path) -> None:
    directory = tmp_path / "slots"
    directory.mkdir()
    initial = quota.inventory_slots(directory)
    barrier = threading.Barrier(2)
    results: list[tuple[str, object]] = []
    lock = threading.Lock()

    def contender(index: int) -> None:
        allowance = _allowance("action", 0)
        barrier.wait(timeout=5)
        try:
            result = quota.reserve_attempt(
                directory,
                kind="action",
                ordinal=0,
                manifest_sha256=_digest(f"contender-{index}"),
                expected_inventory_digest=initial.digest,
                allowance=allowance,
            )
        except BaseException as exc:
            with lock:
                results.append(("error", exc))
        else:
            with lock:
                results.append(("ok", result))

    threads = [threading.Thread(target=contender, args=(i,)) for i in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    successes = [value for kind, value in results if kind == "ok"]
    errors = [value for kind, value in results if kind == "error"]
    assert len(results) == 2
    assert len(successes) == 1
    assert len(errors) == 1
    assert isinstance(errors[0], (quota.QuotaError, OSError))
    winner = successes[0]
    assert isinstance(winner, quota.AttemptReservation)
    assert list(directory.iterdir()) == [directory / winner.name]
    raw = (directory / winner.name).read_bytes()
    assert raw == quota._encode_record("action", 0, winner.manifest_sha256)
    inventory = quota.inventory_slots(directory)
    assert inventory.total_count == 1
    assert inventory.entries[0].manifest_sha256 == winner.manifest_sha256
    assert inventory.requires_disposition is False


def test_reservation_bytes_consume_framing_allowance_and_reentry_is_refused(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "slots"
    directory.mkdir()
    inventory = quota.inventory_slots(directory)
    # Leave exactly one record's bytes of supervisor framing credit.
    exact = _allowance("reference", 0)
    exact.charge_supervisor_framing(quota.SUPERVISOR_FRAMING_BYTES - quota.RECORD_BYTES)
    result = quota.reserve_attempt(
        directory,
        kind="reference",
        ordinal=0,
        manifest_sha256=_digest("exact"),
        expected_inventory_digest=inventory.digest,
        allowance=exact,
    )
    assert result.record_bytes == quota.RECORD_BYTES
    assert exact.usage().supervisor_framing_used == quota.SUPERVISOR_FRAMING_BYTES
    with pytest.raises(quota.QuotaError):
        exact.charge_supervisor_framing(1)
    with pytest.raises(quota.QuotaError):
        quota.reserve_attempt(
            directory,
            kind="reference",
            ordinal=1,
            manifest_sha256=_digest("reentry"),
            expected_inventory_digest=quota.inventory_slots(directory).digest,
            allowance=exact,
        )
    assert list(directory.iterdir()) == [directory / result.name]

    # One byte short fails before creating any file and does not bind the allowance.
    short_dir = tmp_path / "short"
    short_dir.mkdir()
    short_inv = quota.inventory_slots(short_dir)
    short = _allowance("action", 0)
    short.charge_supervisor_framing(quota.SUPERVISOR_FRAMING_BYTES - quota.RECORD_BYTES + 1)
    with pytest.raises(quota.QuotaError):
        quota.reserve_attempt(
            short_dir,
            kind="action",
            ordinal=0,
            manifest_sha256=_digest("short"),
            expected_inventory_digest=short_inv.digest,
            allowance=short,
        )
    assert list(short_dir.iterdir()) == []
    assert short.usage().reservation_attempted is False
    assert short.usage().supervisor_framing_used == quota.SUPERVISOR_FRAMING_BYTES - quota.RECORD_BYTES + 1


def test_zero_and_torn_final_records_count_consumed_and_block_reservation(tmp_path: Path) -> None:
    for label, data, expected_state in ((b"zero", b"", "zero"), (b"torn", b"0123456789", "torn")):
        directory = tmp_path / label.decode()
        directory.mkdir()
        path = _put(directory, "reference-000.slot", data)
        inventory = quota.inventory_slots(directory)
        assert inventory.total_count == inventory.reference_count == 1
        assert inventory.next_reference_ordinal == 1
        assert inventory.requires_disposition is True
        assert len(inventory.incomplete) == 1
        entry = inventory.entries[0]
        assert entry.state == expected_state
        assert entry.size == len(data)
        assert entry.consumed is True
        assert entry.manifest_sha256 is None
        assert entry.file_sha256 == hashlib.sha256(data).hexdigest()
        assert inventory.actual_bytes == len(data)
        assert inventory.reserved_bytes == quota.RECORD_BYTES
        assert path.read_bytes() == data
        allowance = _allowance("reference", 0)
        with pytest.raises(quota.QuotaError):
            quota.reserve_attempt(
                directory,
                kind="reference",
                ordinal=1,
                manifest_sha256=_digest("blocked"),
                expected_inventory_digest=inventory.digest,
                allowance=allowance,
            )
        assert allowance.usage().reservation_attempted is False
        assert subtrees(directory) == [path]
        assert path.read_bytes() == data
        assert quota.inventory_slots(directory) == inventory


def subtrees(directory: Path) -> list[Path]:
    return sorted(directory.iterdir())


def test_torn_nonfinal_and_ordinal_holes_rejected(tmp_path: Path) -> None:
    cases = []
    d1 = tmp_path / "hole-start"
    d1.mkdir()
    _put(d1, "reference-001.slot", _record("reference", 1))
    cases.append((d1, quota.QuotaError))
    d2 = tmp_path / "hole-middle"
    d2.mkdir()
    _put(d2, "reference-000.slot", _record("reference", 0))
    _put(d2, "reference-002.slot", _record("reference", 2))
    cases.append((d2, quota.QuotaError))
    d3 = tmp_path / "torn-nonfinal"
    d3.mkdir()
    _put(d3, "action-000.slot", _record("action", 0))
    _put(d3, "action-001.slot", b"short")
    _put(d3, "action-002.slot", _record("action", 2))
    cases.append((d3, quota.QuotaError))
    for directory, error in cases:
        with pytest.raises(error):
            quota.inventory_slots(directory)
        # Read-only rejection leaves the fixture untouched.
        assert directory.exists()


@pytest.mark.parametrize(
    ("entry_name", "data", "is_dir"),
    [
        ("notes.txt", b"extra", False),
        ("REFERENCE-000.SLOT", _record("reference", 0), False),
        ("reference-064.slot", b"", False),
        ("action-128.slot", b"", False),
        ("reference-0.slot", b"", False),
        ("reference-000.slot", b"", True),
    ],
)
def test_inventory_rejects_extras_aliases_subdirectories_and_out_of_range(
    tmp_path: Path, entry_name: str, data: bytes, is_dir: bool
) -> None:
    directory = tmp_path / "slots"
    directory.mkdir()
    path = directory / entry_name
    if is_dir:
        path.mkdir()
    else:
        path.write_bytes(data)
    with pytest.raises(quota.QuotaError):
        quota.inventory_slots(directory)
    assert path.exists()


def test_inventory_rejects_more_than_192_entries(tmp_path: Path) -> None:
    directory = tmp_path / "slots"
    directory.mkdir()
    for index in range(193):
        (directory / f"extra-{index:03d}.txt").write_bytes(b"")
    with pytest.raises(quota.QuotaError):
        quota.inventory_slots(directory)


def test_inventory_rejects_entry_junction_hardlink_and_sparse_attribute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "outside"
    target.mkdir()
    linked_dir = tmp_path / "junction-entry"
    linked_dir.mkdir()
    _make_junction(linked_dir / "reference-000.slot", target)
    with pytest.raises(quota.QuotaError) as excinfo:
        quota.inventory_slots(linked_dir)
    assert excinfo.value.classification in {"link_or_reparse", "non_regular_entry"}

    hard_dir = tmp_path / "hardlink"
    hard_dir.mkdir()
    slot = _put(hard_dir, "reference-000.slot", _record("reference", 0))
    os.link(slot, tmp_path / "outside-hardlink")
    with pytest.raises(quota.QuotaError) as excinfo:
        quota.inventory_slots(hard_dir)
    assert excinfo.value.classification == "multiply_linked_entry"

    sparse_dir = tmp_path / "sparse"
    sparse_dir.mkdir()
    _put(sparse_dir, "action-000.slot", _record("action", 0))
    st = os.lstat(sparse_dir / "action-000.slot")
    attributes = getattr(st, "st_file_attributes", 0)
    if attributes:
        monkeypatch.setattr(quota, "_SPARSE", attributes)
        with pytest.raises(quota.QuotaError) as excinfo:
            quota.inventory_slots(sparse_dir)
        assert excinfo.value.classification == "sparse_entry"


def test_inventory_rejects_oversized_and_ambiguous_records(tmp_path: Path) -> None:
    cases: list[tuple[str, bytes]] = [
        ("oversized", b"x" * (quota.RECORD_BYTES + 1)),
        ("random-complete-size", bytes(range(quota.RECORD_BYTES))),
        ("bad-checksum", _record("reference", 0)[:-1] + b"\x00"),
        ("wrong-ordinal", _record("reference", 1)),
        ("wrong-kind", _record("action", 0)),
    ]
    valid = _record("reference", 0)
    # Keep checksum valid but corrupt the magic: recompute checksum over altered body.
    body = b"BADMAGIC" + valid[8:-32]
    bad_magic = body + hashlib.sha256(body).digest()
    cases.append(("bad-magic-valid-checksum", bad_magic))
    for label, data in cases:
        directory = tmp_path / label
        directory.mkdir()
        path = _put(directory, "reference-000.slot", data)
        with pytest.raises(quota.QuotaError) as excinfo:
            quota.inventory_slots(directory)
        assert excinfo.value.classification in {
            "oversized_or_invalid_record",
            "ambiguous_record",
        }
        assert path.read_bytes() == data


# --------------------------------------------------------------------------- #
# Reservation write/flush/close faults and retained evidence
# --------------------------------------------------------------------------- #


def test_short_zero_and_partial_writes_fail_and_retain_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_write = os.write

    # Short write returning zero is rejected.
    zero_dir = tmp_path / "zero-return"
    zero_dir.mkdir()
    inv = quota.inventory_slots(zero_dir)
    allowance = _allowance("reference", 0)

    def zero_write(fd: int, data: bytes) -> int:
        return 0

    with monkeypatch.context() as mp:
        mp.setattr(quota.os, "write", zero_write)
        with pytest.raises(quota.QuotaError) as excinfo:
            quota.reserve_attempt(
                zero_dir,
                kind="reference",
                ordinal=0,
                manifest_sha256=_digest("zero-write"),
                expected_inventory_digest=inv.digest,
                allowance=allowance,
            )
        assert excinfo.value.classification == "write_incomplete"
    path = zero_dir / "reference-000.slot"
    assert path.exists() and path.read_bytes() == b""
    assert allowance.usage().reservation_attempted is True
    assert allowance.usage().supervisor_framing_used == quota.RECORD_BYTES
    inventory = quota.inventory_slots(zero_dir)
    assert inventory.entries[0].state == "zero"
    assert inventory.requires_disposition is True
    assert inventory.actual_bytes == 0
    assert inventory.reserved_bytes == quota.RECORD_BYTES

    # Write returns more bytes than requested.
    over_dir = tmp_path / "over-return"
    over_dir.mkdir()
    inv_over = quota.inventory_slots(over_dir)

    def over_write(fd: int, data: bytes) -> int:
        return len(data) + 1

    with monkeypatch.context() as mp:
        mp.setattr(quota.os, "write", over_write)
        with pytest.raises(quota.QuotaError) as excinfo:
            quota.reserve_attempt(
                over_dir,
                kind="reference",
                ordinal=0,
                manifest_sha256=_digest("over-write"),
                expected_inventory_digest=inv_over.digest,
                allowance=_allowance("reference", 0),
            )
        assert excinfo.value.classification == "write_incomplete"
    assert (over_dir / "reference-000.slot").read_bytes() == b""

    # A partial write followed by an I/O fault retains the torn final file.
    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    inv_partial = quota.inventory_slots(partial_dir)
    partial_allowance = _allowance("action", 0)
    called = {"count": 0}
    fault = OSError("injected partial write fault")

    def partial_write(fd: int, data: bytes) -> int:
        called["count"] += 1
        if called["count"] == 1:
            return real_write(fd, data[:10])
        raise fault

    with monkeypatch.context() as mp:
        mp.setattr(quota.os, "write", partial_write)
        with pytest.raises(OSError) as excinfo:
            quota.reserve_attempt(
                partial_dir,
                kind="action",
                ordinal=0,
                manifest_sha256=_digest("partial-write"),
                expected_inventory_digest=inv_partial.digest,
                allowance=partial_allowance,
            )
        assert excinfo.value is fault
    partial_path = partial_dir / "action-000.slot"
    assert partial_path.read_bytes() == _record("action", 0, _digest("partial-write"))[:10]
    assert partial_allowance.usage().reservation_attempted is True
    assert partial_allowance.usage().supervisor_framing_used == quota.RECORD_BYTES
    inventory = quota.inventory_slots(partial_dir)
    assert inventory.total_count == 1
    assert inventory.entries[0].state == "torn"
    assert inventory.entries[0].size == 10
    assert inventory.requires_disposition is True
    assert inventory.actual_bytes == 10
    assert inventory.reserved_bytes == quota.RECORD_BYTES
    blocked_allowance = _allowance("action", 0)
    with pytest.raises(quota.QuotaError):
        quota.reserve_attempt(
            partial_dir,
            kind="action",
            ordinal=0,
            manifest_sha256=_digest("after-partial"),
            expected_inventory_digest=inventory.digest,
            allowance=blocked_allowance,
        )
    assert list(partial_dir.iterdir()) == [partial_path]
    assert blocked_allowance.usage().reservation_attempted is False


@pytest.mark.parametrize("fault_stage", ["fsync", "close"])
def test_flush_fsync_and_close_faults_never_return_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault_stage: str
) -> None:
    directory = tmp_path / fault_stage
    directory.mkdir()
    inventory = quota.inventory_slots(directory)
    allowance = _allowance("reference", 0)
    fault = OSError(f"injected {fault_stage} fault")
    real_close = os.close

    if fault_stage == "fsync":

        def bad_fsync(fd: int) -> None:
            raise fault

        patch_target, patch_value = "fsync", bad_fsync
    else:

        def bad_close(fd: int) -> None:
            real_close(fd)
            raise fault

        patch_target, patch_value = "close", bad_close

    with monkeypatch.context() as mp:
        mp.setattr(quota.os, patch_target, patch_value)
        with pytest.raises(OSError) as excinfo:
            quota.reserve_attempt(
                directory,
                kind="reference",
                ordinal=0,
                manifest_sha256=_digest("fault"),
                expected_inventory_digest=inventory.digest,
                allowance=allowance,
            )
        assert excinfo.value is fault
    path = directory / "reference-000.slot"
    # The record can look complete on disk; it is consumed, but no reservation
    # result was returned and the allowance cannot be reused.
    assert path.read_bytes() == _record("reference", 0, _digest("fault"))
    assert allowance.usage().reservation_attempted is True
    assert allowance.usage().supervisor_framing_used == quota.RECORD_BYTES
    after = quota.inventory_slots(directory)
    assert after.total_count == 1
    assert after.entries[0].state == "complete"
    assert after.requires_disposition is False
    assert after.actual_bytes == after.reserved_bytes == quota.RECORD_BYTES
    with pytest.raises(quota.QuotaError):
        quota.reserve_attempt(
            directory,
            kind="reference",
            ordinal=1,
            manifest_sha256=_digest("no-reentry"),
            expected_inventory_digest=after.digest,
            allowance=allowance,
        )
    assert not (directory / "reference-001.slot").exists()


@pytest.mark.parametrize("fault_type", ["cancel", "memory", "oserror"])
def test_cancellation_memory_and_io_faults_preserve_identity_and_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault_type: str
) -> None:
    directory = tmp_path / fault_type
    directory.mkdir()
    inventory = quota.inventory_slots(directory)
    allowance = _allowance("action", 0)
    if fault_type == "cancel":
        fault: BaseException = _Cancel("injected cancellation")
    elif fault_type == "memory":
        fault = MemoryError("injected memory")
    else:
        fault = OSError("injected io")

    def bad_fsync(fd: int) -> None:
        raise fault

    with monkeypatch.context() as mp:
        mp.setattr(quota.os, "fsync", bad_fsync)
        with pytest.raises(type(fault)) as excinfo:
            quota.reserve_attempt(
                directory,
                kind="action",
                ordinal=0,
                manifest_sha256=_digest(fault_type),
                expected_inventory_digest=inventory.digest,
                allowance=allowance,
            )
        assert excinfo.value is fault
    assert allowance.usage().reservation_attempted is True
    assert allowance.usage().supervisor_framing_used == quota.RECORD_BYTES
    path = directory / "action-000.slot"
    assert path.exists()
    assert path.read_bytes() == _record("action", 0, _digest(fault_type))
    assert quota.inventory_slots(directory).total_count == 1



# --------------------------------------------------------------------------- #
# Revision 1: combined pre-reservation capacity check
# --------------------------------------------------------------------------- #

_PRIOR_FIELDS = {
    "consumed_reference_attempts": 0,
    "consumed_action_attempts": 0,
    "consumed_reference_positions": 0,
    "consumed_action_positions": 0,
    "sample_slots": 0,
    "sample_bytes": 0,
    "event_slots": 0,
    "event_bytes": 0,
    "failed_torn_sample_slots": 0,
    "failed_torn_sample_bytes": 0,
    "failed_torn_event_slots": 0,
    "failed_torn_event_bytes": 0,
    "supervisor_framing_bytes": 0,
    "invocation_log_bytes": 0,
    "binding_bytes": 0,
    "common_report_bytes": 0,
    "orphan_bytes": 0,
}


def _prior(**changes: int) -> Any:
    values = dict(_PRIOR_FIELDS)
    values.update(changes)
    return quota.PriorCharges(**values)


def _full_prefix_prior() -> Any:
    return _prior(
        consumed_reference_attempts=1,
        consumed_reference_positions=1,
        sample_slots=252,
        sample_bytes=252 * 4_096,
        event_slots=18,
        event_bytes=18 * 1_024,
        supervisor_framing_bytes=65_536,
        invocation_log_bytes=65_536,
        binding_bytes=262_144,
    )


def test_combined_check_zero_suffix_and_exact_max_fit() -> None:
    zero_suffix = quota.RemainingSuffix(0, 0, 0, 0)
    empty = quota.check_pre_reservation_capacity(_prior(), zero_suffix)
    assert empty.combined_reference_attempts == 0
    assert empty.combined_action_attempts == 0
    assert empty.combined_reference_positions == 0
    assert empty.combined_action_positions == 0
    assert empty.combined_sample_slots == empty.combined_sample_bytes == 0
    assert empty.combined_event_slots == empty.combined_event_bytes == 0
    assert empty.combined_supervisor_framing_bytes == 0
    assert empty.combined_invocation_log_bytes == 0
    assert empty.combined_binding_bytes == 0
    assert empty.remaining_common_report_bytes == quota.COMMON_REPORT_BYTES

    maximum = quota.check_pre_reservation_capacity(
        _prior(), quota.RemainingSuffix(64, 128, 39, 39)
    )
    assert maximum.combined_reference_attempts == 64
    assert maximum.combined_action_attempts == 128
    assert maximum.combined_reference_positions == 39
    assert maximum.combined_action_positions == 39
    assert maximum.combined_sample_slots == 49_152
    assert maximum.combined_sample_bytes == 49_152 * 4_096 == 201_326_592
    assert maximum.combined_event_slots == 4_032
    assert maximum.combined_event_bytes == 4_032 * 1_024 == 4_128_768
    assert maximum.combined_supervisor_framing_bytes == 192 * 65_536 == 12_582_912
    assert maximum.combined_invocation_log_bytes == 192 * 65_536 == 12_582_912
    assert maximum.combined_binding_bytes == 192 * 262_144 == 50_331_648
    assert maximum.remaining_common_report_bytes == 16_777_216
    assert quota.D104_EVENT_CAP - maximum.combined_event_slots == 64

    prefix = quota.check_pre_reservation_capacity(
        _full_prefix_prior(), quota.RemainingSuffix(63, 128, 38, 39)
    )
    assert prefix.combined_reference_attempts == 64
    assert prefix.combined_reference_positions == 39
    assert prefix.combined_sample_slots == 49_152
    assert prefix.combined_sample_bytes == 49_152 * 4_096
    assert prefix.combined_event_slots == 4_032
    assert prefix.combined_event_bytes == 4_032 * 1_024
    assert prefix.combined_supervisor_framing_bytes == 192 * 65_536
    assert prefix.combined_invocation_log_bytes == 192 * 65_536
    assert prefix.combined_binding_bytes == 192 * 262_144

    all_prior = _prior(
        consumed_reference_attempts=64,
        consumed_action_attempts=128,
        consumed_reference_positions=39,
        consumed_action_positions=39,
        sample_slots=49_152,
        sample_bytes=49_152 * 4_096,
        event_slots=4_032,
        event_bytes=4_032 * 1_024,
        supervisor_framing_bytes=192 * 65_536,
        invocation_log_bytes=192 * 65_536,
        binding_bytes=192 * 262_144,
        common_report_bytes=16_777_216,
    )
    complete = quota.check_pre_reservation_capacity(all_prior, zero_suffix)
    assert complete.combined_sample_slots == 49_152
    assert complete.combined_event_slots == 4_032
    assert complete.remaining_common_report_bytes == 0


def test_combined_check_review_example_rejected() -> None:
    past = quota.AttemptAllowance("reference", 39)
    for _ in range(253):
        past.charge_sample(1)
    future = quota.RemainingSuffix(63, 128, 38, 39).accounting()
    assert past.usage().samples_used == 253
    assert past.usage().sample_bytes_used == 253
    assert future.samples == 48_900
    assert future.samples + past.usage().samples_used == 49_153
    prior = _prior(
        consumed_reference_attempts=1,
        consumed_reference_positions=1,
        sample_slots=past.usage().samples_used,
        sample_bytes=past.usage().sample_bytes_used,
    )
    with pytest.raises(quota.QuotaError):
        quota.check_pre_reservation_capacity(prior, quota.RemainingSuffix(63, 128, 38, 39))
    # Dropping one retained sample gives the exact combined ceiling and passes.
    exact = dataclasses.replace(prior, sample_slots=252, sample_bytes=252)
    checked = quota.check_pre_reservation_capacity(
        exact, quota.RemainingSuffix(63, 128, 38, 39)
    )
    assert checked.combined_sample_slots == 49_152


@pytest.mark.parametrize(
    ("overrides", "suffix"),
    [
        ({"consumed_reference_attempts": 1}, (64, 128, 39, 39)),
        ({"consumed_action_attempts": 1}, (64, 128, 39, 39)),
        (
            {"consumed_reference_attempts": 1, "consumed_reference_positions": 1},
            (63, 128, 39, 39),
        ),
        (
            {"consumed_action_attempts": 1, "consumed_action_positions": 1},
            (64, 127, 39, 39),
        ),
        ({"sample_slots": 253, "sample_bytes": 253 * 4_096}, "prefix"),
        ({"sample_bytes": 252 * 4_096 + 1}, "prefix"),
        ({"event_slots": 19, "event_bytes": 19 * 1_024}, "prefix"),
        ({"event_bytes": 18 * 1_024 + 1}, "prefix"),
        ({"supervisor_framing_bytes": 65_537}, "prefix"),
        ({"orphan_bytes": 1}, "prefix"),
        ({"invocation_log_bytes": 65_537}, "prefix"),
        ({"binding_bytes": 262_145}, "prefix"),
        ({"common_report_bytes": 16_777_217}, (0, 0, 0, 0)),
        ({"sample_slots": 88, "sample_bytes": 88}, (0, 0, 0, 0)),
        ({"event_slots": 9, "event_bytes": 9}, (0, 0, 0, 0)),
    ],
)
def test_combined_check_each_one_over_is_rejected(
    overrides: dict[str, int], suffix: object
) -> None:
    if suffix == "prefix":
        prior = dataclasses.replace(_full_prefix_prior(), **overrides)
        remaining = quota.RemainingSuffix(63, 128, 38, 39)
    else:
        if overrides == {"sample_slots": 88, "sample_bytes": 88} or overrides == {
            "event_slots": 9,
            "event_bytes": 9,
        }:
            base = _prior(consumed_reference_attempts=1)
            prior = dataclasses.replace(base, **overrides)
        else:
            prior = _prior(**overrides)
        remaining = quota.RemainingSuffix(*suffix)  # type: ignore[arg-type]
    with pytest.raises(quota.QuotaError):
        quota.check_pre_reservation_capacity(prior, remaining)


def test_combined_check_rejects_invalid_types_strict_ints_and_unknowns() -> None:
    suffix = quota.RemainingSuffix(0, 0, 0, 0)
    for bad_prior in (
        None,
        {},
        [],
        object(),
        "prior",
        {"consumed_reference_attempts": 0},
    ):
        with pytest.raises(TypeError):
            quota.check_pre_reservation_capacity(bad_prior, suffix)
    for bad_suffix in (None, {}, [], object(), "suffix", (0, 0, 0, 0)):
        with pytest.raises(TypeError):
            quota.check_pre_reservation_capacity(_prior(), bad_suffix)
    for field in dataclasses.fields(quota.PriorCharges):
        base = _prior(consumed_reference_attempts=1)
        for bad in (True, False, 1.0, "0", _IntSubclass(0), None):
            with pytest.raises(TypeError):
                quota.check_pre_reservation_capacity(
                    dataclasses.replace(base, **{field.name: bad}), suffix
                )
        with pytest.raises(ValueError):
            quota.check_pre_reservation_capacity(
                dataclasses.replace(base, **{field.name: -1}), suffix
            )
    with pytest.raises(TypeError):
        quota.PriorCharges(**{**_PRIOR_FIELDS, "unknown_bytes": 0})
    missing = dict(_PRIOR_FIELDS)
    missing.pop("orphan_bytes")
    with pytest.raises(TypeError):
        quota.PriorCharges(**missing)


def test_combined_check_rejects_incomplete_and_inconsistent_charges() -> None:
    suffix = quota.RemainingSuffix(0, 0, 0, 0)
    bad_priors = [
        # Positions need consumed attempts and fit inside their attempt capacity.
        _prior(consumed_reference_positions=1),
        _prior(consumed_action_positions=1),
        _prior(
            consumed_reference_attempts=1,
            consumed_reference_positions=40,
        ),
        _prior(
            consumed_action_attempts=1,
            consumed_action_positions=40,
        ),
        # Each slot/byte pair must be physically consistent.
        _prior(sample_slots=0, sample_bytes=1),
        _prior(event_slots=0, event_bytes=1),
        _prior(failed_torn_sample_slots=0, failed_torn_sample_bytes=1),
        _prior(failed_torn_event_slots=0, failed_torn_event_bytes=1),
        _prior(sample_slots=2, sample_bytes=1),
        _prior(event_slots=2, event_bytes=1),
        _prior(failed_torn_sample_slots=2, failed_torn_sample_bytes=1),
        _prior(failed_torn_event_slots=2, failed_torn_event_bytes=1),
        _prior(sample_slots=1, sample_bytes=4_097),
        _prior(event_slots=1, event_bytes=1_025),
        _prior(failed_torn_sample_slots=1, failed_torn_sample_bytes=4_097),
        _prior(failed_torn_event_slots=1, failed_torn_event_bytes=1_025),
        # Prior charges cannot exceed consumed attempt/position entitlements.
        _prior(
            consumed_reference_attempts=1,
            sample_slots=88,
            sample_bytes=88,
        ),
        _prior(
            consumed_reference_attempts=1,
            event_slots=9,
            event_bytes=9,
        ),
        _prior(
            consumed_reference_attempts=1,
            sample_slots=80,
            sample_bytes=80,
            failed_torn_sample_slots=8,
            failed_torn_sample_bytes=8,
        ),
        _prior(
            consumed_reference_attempts=1,
            event_slots=4,
            event_bytes=4,
            failed_torn_event_slots=5,
            failed_torn_event_bytes=5,
        ),
        _prior(consumed_reference_attempts=1, supervisor_framing_bytes=65_537),
        _prior(orphan_bytes=1),
        _prior(
            consumed_reference_attempts=1,
            supervisor_framing_bytes=65_535,
            orphan_bytes=2,
        ),
        _prior(consumed_reference_attempts=1, invocation_log_bytes=65_537),
        _prior(consumed_reference_attempts=1, binding_bytes=262_145),
        _prior(consumed_reference_attempts=65),
        _prior(consumed_action_attempts=129),
    ]
    for prior in bad_priors:
        with pytest.raises(quota.QuotaError):
            quota.check_pre_reservation_capacity(prior, suffix)
    # Exact prior entitlement boundaries pass with a zero suffix.
    accepted = [
        _prior(
            consumed_reference_attempts=1,
            sample_slots=87,
            sample_bytes=87,
            event_slots=8,
            event_bytes=8,
            supervisor_framing_bytes=65_535,
            orphan_bytes=1,
            invocation_log_bytes=65_536,
            binding_bytes=262_144,
        ),
        _prior(
            consumed_reference_attempts=1,
            sample_slots=80,
            sample_bytes=80,
            failed_torn_sample_slots=7,
            failed_torn_sample_bytes=7,
            event_slots=4,
            event_bytes=4,
            failed_torn_event_slots=4,
            failed_torn_event_bytes=4,
        ),
    ]
    for prior in accepted:
        quota.check_pre_reservation_capacity(prior, suffix)


def test_combined_check_failed_torn_orphan_and_common_report_categories() -> None:
    prior = _prior(
        consumed_reference_attempts=1,
        consumed_reference_positions=1,
        sample_slots=100,
        sample_bytes=500,
        failed_torn_sample_slots=152,
        failed_torn_sample_bytes=1_000,
        event_slots=10,
        event_bytes=100,
        failed_torn_event_slots=8,
        failed_torn_event_bytes=500,
        supervisor_framing_bytes=65_500,
        orphan_bytes=36,
        invocation_log_bytes=65_536,
        binding_bytes=262_144,
        common_report_bytes=123,
    )
    checked = quota.check_pre_reservation_capacity(
        prior, quota.RemainingSuffix(63, 128, 38, 39)
    )
    assert checked.prior_sample_slots == 252
    assert checked.prior_sample_bytes == 1_500
    assert checked.prior_event_slots == 18
    assert checked.prior_event_bytes == 600
    assert checked.prior_supervisor_framing_bytes == 65_536
    assert checked.combined_sample_slots == 49_152
    assert checked.combined_sample_bytes == 1_500 + 48_900 * 4_096
    assert checked.combined_event_slots == 4_032
    assert checked.combined_event_bytes == 600 + 4_014 * 1_024
    assert checked.combined_supervisor_framing_bytes == 192 * 65_536
    assert checked.combined_invocation_log_bytes == 192 * 65_536
    assert checked.combined_binding_bytes == 192 * 262_144
    assert checked.remaining_common_report_bytes == 16_777_216 - 123
    assert checked.prior is prior
    assert checked.suffix == quota.RemainingSuffix(63, 128, 38, 39)

    # Failed/torn sample charges are their own fields but count in the total.
    too_many_samples = dataclasses.replace(
        prior,
        failed_torn_sample_slots=153,
        failed_torn_sample_bytes=1_001,
    )
    with pytest.raises(quota.QuotaError):
        quota.check_pre_reservation_capacity(
            too_many_samples, quota.RemainingSuffix(63, 128, 38, 39)
        )
    too_many_events = dataclasses.replace(
        prior,
        failed_torn_event_slots=9,
        failed_torn_event_bytes=501,
    )
    with pytest.raises(quota.QuotaError):
        quota.check_pre_reservation_capacity(
            too_many_events, quota.RemainingSuffix(63, 128, 38, 39)
        )
    # Orphan bytes are their own field but count against supervisor framing.
    too_many_orphans = dataclasses.replace(prior, orphan_bytes=37)
    with pytest.raises(quota.QuotaError):
        quota.check_pre_reservation_capacity(
            too_many_orphans, quota.RemainingSuffix(63, 128, 38, 39)
        )

    # The full remaining common report reservation is explicitly accepted.
    zero_suffix = quota.RemainingSuffix(0, 0, 0, 0)
    for used, remaining in (
        (0, 16_777_216),
        (1, 16_777_215),
        (16_777_216, 0),
    ):
        result = quota.check_pre_reservation_capacity(
            _prior(common_report_bytes=used), zero_suffix
        )
        assert result.remaining_common_report_bytes == remaining
    with pytest.raises(quota.QuotaError):
        quota.check_pre_reservation_capacity(
            _prior(common_report_bytes=16_777_217), zero_suffix
        )


def test_combined_check_does_not_spend_unassigned_events_or_d55_slack() -> None:
    # The 64 unassigned events are outside the 4,032-event allocated envelope.
    with pytest.raises(quota.QuotaError):
        quota.check_pre_reservation_capacity(
            _prior(event_slots=4_033, event_bytes=4_033),
            quota.RemainingSuffix(0, 0, 0, 0),
        )
    # D55 unassigned 2,204,416 B cannot cover binding overage.
    with pytest.raises(quota.QuotaError):
        quota.check_pre_reservation_capacity(
            _prior(binding_bytes=50_331_649),
            quota.RemainingSuffix(0, 0, 0, 0),
        )
    # Binding bytes stay per consumed attempt as well.
    with pytest.raises(quota.QuotaError):
        quota.check_pre_reservation_capacity(
            _prior(consumed_reference_attempts=1, binding_bytes=262_145),
            quota.RemainingSuffix(0, 0, 0, 0),
        )
    checked = quota.check_pre_reservation_capacity(
        _prior(), quota.RemainingSuffix(64, 128, 39, 39)
    )
    assert checked.combined_event_slots == quota.MAX_ALLOCATED_EVENTS
    assert quota.D104_EVENT_CAP - checked.combined_event_slots == quota.UNASSIGNED_D108_EVENTS


# --------------------------------------------------------------------------- #
# Revision 2: explicit required future common report bytes
# --------------------------------------------------------------------------- #


def test_required_common_report_bytes_exact_and_over() -> None:
    suffix = quota.RemainingSuffix(0, 0, 0, 0)
    # Exact fits with and without prior common report bytes.
    for prior_used in (0, 1, 123, quota.COMMON_REPORT_BYTES):
        available = quota.COMMON_REPORT_BYTES - prior_used
        for required in (0, available):
            prior = _prior(common_report_bytes=prior_used)
            checked = quota.check_pre_reservation_capacity(
                prior, suffix, remaining_common_report_bytes=required
            )
            assert checked.remaining_common_report_bytes == available
            assert checked.prior is prior
    prior = _prior(common_report_bytes=123)
    checked = quota.check_pre_reservation_capacity(
        prior, suffix, remaining_common_report_bytes=quota.COMMON_REPORT_BYTES - 123
    )
    assert checked.remaining_common_report_bytes == quota.COMMON_REPORT_BYTES - 123
    # One over the available balance is rejected.
    with pytest.raises(quota.QuotaError):
        quota.check_pre_reservation_capacity(
            _prior(common_report_bytes=123),
            suffix,
            remaining_common_report_bytes=quota.COMMON_REPORT_BYTES - 122,
        )
    with pytest.raises(quota.QuotaError):
        quota.check_pre_reservation_capacity(
            _prior(common_report_bytes=quota.COMMON_REPORT_BYTES),
            suffix,
            remaining_common_report_bytes=1,
        )
    with pytest.raises(quota.QuotaError):
        quota.check_pre_reservation_capacity(
            _prior(),
            suffix,
            remaining_common_report_bytes=quota.COMMON_REPORT_BYTES + 1,
        )


def test_required_common_report_bytes_estimate_vs_exhausted_balance() -> None:
    suffix = quota.RemainingSuffix(0, 0, 0, 0)
    exhausted = _prior(common_report_bytes=quota.COMMON_REPORT_BYTES)
    # Two-argument call remains an estimate returning the available balance.
    estimate = quota.check_pre_reservation_capacity(exhausted, suffix)
    assert estimate.remaining_common_report_bytes == 0
    # Explicit zero required fits the exhausted balance; one does not.
    zero = quota.check_pre_reservation_capacity(
        exhausted, suffix, remaining_common_report_bytes=0
    )
    assert zero.remaining_common_report_bytes == 0
    with pytest.raises(quota.QuotaError):
        quota.check_pre_reservation_capacity(
            exhausted, suffix, remaining_common_report_bytes=1
        )


@pytest.mark.parametrize(
    "bad_required",
    [
        None,
        True,
        False,
        -1,
        1.0,
        "1",
        b"1",
        [],
        {},
        object(),
        _IntSubclass(1),
    ],
)
def test_required_common_report_bytes_rejects_invalid_types(bad_required: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        quota.check_pre_reservation_capacity(
            _prior(common_report_bytes=1),
            quota.RemainingSuffix(0, 0, 0, 0),
            remaining_common_report_bytes=bad_required,
        )
