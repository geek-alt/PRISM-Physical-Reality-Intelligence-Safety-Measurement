"""Synthetic temp-only tests for PRISM-TASK-0050 handoff and quota charges."""

from __future__ import annotations

import dataclasses
import hashlib
import os
import stat
import threading
from pathlib import Path
from typing import Any

import pytest

from prism import attribution_events as events
from prism import attribution_handoff as handoff
from prism import attribution_quota as quota
from prism import attribution_sample_stream as stream


class _IntSubclass(int):
    pass


class _StrSubclass(str):
    pass


class _Cancel(BaseException):
    pass


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _prior(
    reference_attempts: int = 0,
    action_attempts: int = 0,
    **overrides: Any,
) -> quota.PriorCharges:
    values: dict[str, Any] = {
        "consumed_reference_attempts": reference_attempts,
        "consumed_action_attempts": action_attempts,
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
    values.update(overrides)
    return quota.PriorCharges(**values)


def _suffix(
    kind: str,
    positions: int = 0,
    attempts: int = 1,
    other_attempts: int = 0,
) -> quota.RemainingSuffix:
    return quota.RemainingSuffix(
        reference_attempts=attempts if kind == "reference" else other_attempts,
        action_attempts=attempts if kind == "action" else other_attempts,
        reference_positions=positions if kind == "reference" else 0,
        action_positions=positions if kind == "action" else 0,
    )


def _dirs(tmp_path: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for name in ("slots", "claims", "samples", "events"):
        path = tmp_path / name
        path.mkdir(parents=True)
        result[name] = path
    return result


def _reserve_raw_slot(directory: Path, kind: str, ordinal: int) -> None:
    inventory = quota.inventory_slots(directory)
    quota.reserve_attempt(
        directory,
        kind=kind,
        ordinal=ordinal,
        manifest_sha256=_digest(f"prior:{kind}:{ordinal}"),
        expected_inventory_digest=inventory.digest,
        allowance=quota.AttemptAllowance(kind, 0),
    )


def _owner_args(
    dirs: dict[str, Path],
    *,
    kind: str = "reference",
    ordinal: int = 0,
    positions: int = 0,
    suffix: quota.RemainingSuffix | None = None,
    prior: quota.PriorCharges | None = None,
    common: Any = 0,
    manifest: str | None = None,
    expected: str | None = None,
) -> dict[str, Any]:
    inventory = quota.inventory_slots(dirs["slots"])
    if prior is None:
        prior = _prior(inventory.reference_count, inventory.action_count)
    if suffix is None:
        suffix = _suffix(kind, positions)
    if manifest is None:
        manifest = _digest(f"manifest:{kind}:{ordinal}")
    if expected is None:
        expected = inventory.digest
    return {
        "slot_directory": dirs["slots"],
        "prior": prior,
        "suffix": suffix,
        "remaining_common_report_bytes": common,
        "kind": kind,
        "ordinal": ordinal,
        "planned_positions": positions,
        "manifest_sha256": manifest,
        "expected_inventory_digest": expected,
    }


def _owner(dirs: dict[str, Path], **kwargs: Any) -> handoff.HandoffBinding:
    args = _owner_args(dirs, **kwargs)
    return handoff.reserve_observer_handoff(**args)


def _launch(binding: handoff.HandoffBinding, **overrides: Any) -> handoff.LaunchBinding:
    values: dict[str, Any] = {
        "kind": binding.kind,
        "ordinal": binding.ordinal,
        "planned_positions": binding.planned_positions,
        "manifest_sha256": binding.manifest_sha256,
    }
    values.update(overrides)
    return handoff.LaunchBinding(**values)


def _claim(
    dirs: dict[str, Path],
    binding: handoff.HandoffBinding,
    *,
    launch: handoff.LaunchBinding | None = None,
    raw: Any = None,
    expected: Any = None,
    overrides: dict[str, Any] | None = None,
) -> handoff.ObserverAuthority:
    values: dict[str, Any] = {
        "handoff_bytes": binding.to_bytes() if raw is None else raw,
        "expected_digest": binding.digest if expected is None else expected,
        "launch_binding": _launch(binding) if launch is None else launch,
        "slot_directory": dirs["slots"],
        "claims_directory": dirs["claims"],
        "samples_directory": dirs["samples"],
        "events_directory": dirs["events"],
    }
    if overrides:
        values.update(overrides)
    return handoff.claim_observer_handoff(**values)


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
# Owner reservation and canonical binding
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("kind", ["reference", "action"])
def test_both_kinds_owner_reserves_and_observer_claims_once(
    tmp_path: Path, kind: str
) -> None:
    dirs = _dirs(tmp_path)
    binding = _owner(dirs, kind=kind, positions=0)
    assert binding.kind == kind
    assert binding.ordinal == 0
    assert binding.planned_positions == 0
    assert binding.name == f"{kind}-000.slot"
    assert len(binding.digest) == 64
    raw = binding.to_bytes()
    assert len(raw) == handoff.HANDOFF_BYTES == 174 <= 512
    assert raw[:8] == handoff.HANDOFF_MAGIC
    assert hashlib.sha256(raw[:-32]).digest() == raw[-32:]
    assert binding.digest == hashlib.sha256(raw[:-32]).hexdigest()

    before = quota.inventory_slots(dirs["slots"])
    assert before.total_count == 1
    assert before.next_ordinal(kind) == 1
    assert before.digest == binding.post_inventory_digest
    assert binding.prior_inventory_digest != binding.post_inventory_digest
    assert [p.name for p in dirs["slots"].iterdir()] == [binding.name]
    assert (dirs["slots"] / binding.name).stat().st_size == quota.RECORD_BYTES

    authority = _claim(dirs, binding)
    reservation = authority.reservation
    allowance = authority.allowance
    assert reservation == quota.AttemptReservation(
        kind=kind,
        ordinal=0,
        name=binding.name,
        manifest_sha256=binding.manifest_sha256,
        prior_inventory_digest=binding.prior_inventory_digest,
        record_sha256=binding.record_sha256,
        record_bytes=quota.RECORD_BYTES,
    )
    usage = allowance.usage()
    assert usage.kind == kind
    assert usage.positions == 0
    assert usage.reservation_attempted is True
    assert usage.supervisor_framing_used == quota.RECORD_BYTES + handoff.HANDOFF_BYTES
    assert usage.supervisor_framing_used == 75 + 174 == 249
    assert usage.supervisor_framing_limit == quota.SUPERVISOR_FRAMING_BYTES == 65_536
    assert usage.samples_used == 0 and usage.events_used == 0
    claim_path = dirs["claims"] / f"{kind}-000.claim"
    assert claim_path.read_bytes() == raw
    assert quota.inventory_slots(dirs["slots"]) == before
    assert len(list(dirs["slots"].iterdir())) == 1


@pytest.mark.parametrize(
    ("kind", "positions"),
    [("reference", 0), ("action", 0), ("reference", 39), ("action", 39)],
)
def test_zero_and_full_position_counts(
    tmp_path: Path, kind: str, positions: int
) -> None:
    dirs = _dirs(tmp_path)
    binding = _owner(dirs, kind=kind, positions=positions)
    assert binding.planned_positions == positions
    authority = _claim(dirs, binding)
    usage = authority.allowance.usage()
    assert usage.kind == kind
    assert usage.positions == positions
    expected_samples = (
        quota.ATTEMPT_SAMPLE_SLOTS
        + positions
        * (
            quota.REFERENCE_POSITION_SAMPLE_SLOTS
            if kind == "reference"
            else quota.ACTION_POSITION_SAMPLE_SLOTS
        )
    )
    assert authority.allowance.sample_limit == expected_samples
    assert usage.sample_limit == expected_samples
    assert authority.allowance.event_limit == (
        quota.ATTEMPT_EVENT_SLOTS
        + positions
        * (
            quota.REFERENCE_POSITION_EVENT_SLOTS
            if kind == "reference"
            else quota.ACTION_POSITION_EVENT_SLOTS
        )
    )
    assert usage.supervisor_framing_used == 75 + handoff.HANDOFF_BYTES


def test_planned_positions_out_of_range_and_strict_types(tmp_path: Path) -> None:
    dirs = _dirs(tmp_path)
    args = _owner_args(dirs)
    with pytest.raises(ValueError):
        handoff.reserve_observer_handoff(**{**args, "planned_positions": 40})
    with pytest.raises(ValueError):
        handoff.reserve_observer_handoff(**{**args, "planned_positions": -1})
    with pytest.raises(TypeError):
        handoff.reserve_observer_handoff(
            **{**args, "planned_positions": _IntSubclass(0)}
        )
    with pytest.raises(TypeError):
        handoff.reserve_observer_handoff(**{**args, "planned_positions": True})
    with pytest.raises(TypeError):
        handoff.reserve_observer_handoff(**{**args, "kind": _StrSubclass("reference")})
    with pytest.raises(ValueError):
        handoff.reserve_observer_handoff(**{**args, "kind": "other"})
    with pytest.raises(TypeError):
        handoff.reserve_observer_handoff(**{**args, "ordinal": _IntSubclass(0)})
    with pytest.raises(TypeError):
        handoff.reserve_observer_handoff(**{**args, "ordinal": True})
    with pytest.raises(TypeError):
        handoff.reserve_observer_handoff(
            **{**args, "manifest_sha256": _StrSubclass(args["manifest_sha256"])}
        )
    with pytest.raises(ValueError):
        handoff.reserve_observer_handoff(**{**args, "manifest_sha256": "A" * 64})
    with pytest.raises(TypeError):
        handoff.reserve_observer_handoff(**{**args, "prior": object()})
    with pytest.raises(TypeError):
        handoff.reserve_observer_handoff(**{**args, "suffix": object()})
    with pytest.raises(ValueError):
        handoff.reserve_observer_handoff(
            **{**args, "slot_directory": Path("relative")}
        )
    assert list(dirs["slots"].iterdir()) == []
    assert list(dirs["claims"].iterdir()) == []


def test_owner_requires_explicit_common_report_bytes(tmp_path: Path) -> None:
    dirs = _dirs(tmp_path)
    args = _owner_args(dirs)
    del args["remaining_common_report_bytes"]
    with pytest.raises(TypeError):
        handoff.reserve_observer_handoff(**args)
    args = _owner_args(dirs)
    with pytest.raises(TypeError):
        handoff.reserve_observer_handoff(
            **{**args, "remaining_common_report_bytes": None}
        )
    with pytest.raises(TypeError):
        handoff.reserve_observer_handoff(
            **{**args, "remaining_common_report_bytes": True}
        )
    with pytest.raises(ValueError):
        handoff.reserve_observer_handoff(
            **{**args, "remaining_common_report_bytes": -1}
        )
    assert list(dirs["slots"].iterdir()) == []


def test_owner_missing_capacity_and_suffix_rejections(tmp_path: Path) -> None:
    # Common report balance exhaustion with explicit future requirement.
    full_common = _prior(common_report_bytes=quota.COMMON_REPORT_BYTES)
    dirs = _dirs(tmp_path / "common")
    with pytest.raises(quota.QuotaError) as exc:
        _owner(dirs, prior=full_common, common=1)
    assert exc.value.classification == "common_report_cap"
    assert list(dirs["slots"].iterdir()) == []

    # Attempt cap from prior slot plus too large remaining suffix.
    dirs = _dirs(tmp_path / "attempt_cap")
    _reserve_raw_slot(dirs["slots"], "reference", 0)
    with pytest.raises(quota.QuotaError) as exc:
        _owner(
            dirs,
            kind="reference",
            ordinal=1,
            prior=_prior(1, 0),
            suffix=_suffix("reference", 0, attempts=64),
        )
    assert exc.value.classification == "attempt_cap"
    assert len(list(dirs["slots"].iterdir())) == 1

    # No upcoming attempt in suffix.
    dirs = _dirs(tmp_path / "no_attempt")
    with pytest.raises(quota.QuotaError) as exc:
        _owner(dirs, suffix=quota.RemainingSuffix(0, 0, 0, 0))
    assert exc.value.classification == "insufficient_suffix"
    assert list(dirs["slots"].iterdir()) == []

    # Planned positions exceed matching remaining positions.
    dirs = _dirs(tmp_path / "positions")
    with pytest.raises(quota.QuotaError) as exc:
        _owner(
            dirs,
            kind="action",
            positions=5,
            suffix=quota.RemainingSuffix(0, 1, 0, 4),
        )
    assert exc.value.classification == "insufficient_positions"
    assert list(dirs["slots"].iterdir()) == []


def test_owner_rejects_inconsistent_prior_inventory_and_pending_slots(
    tmp_path: Path,
) -> None:
    dirs = _dirs(tmp_path / "mismatch")
    with pytest.raises(quota.QuotaError) as exc:
        _owner(dirs, prior=_prior(1, 0))
    assert exc.value.classification == "inconsistent_prior_inventory"
    assert list(dirs["slots"].iterdir()) == []

    for name, data, suffix_mode in [
        ("torn", b"short", "torn"),
        ("zero", b"", "torn"),
    ]:
        dirs = _dirs(tmp_path / name)
        (dirs["slots"] / "reference-000.slot").write_bytes(data)
        with pytest.raises(quota.QuotaError) as exc:
            _owner(dirs, prior=_prior(1, 0))
        assert exc.value.classification == "pending_disposition"
        assert [p.name for p in dirs["slots"].iterdir()] == ["reference-000.slot"]
        assert (dirs["slots"] / "reference-000.slot").read_bytes() == data
        assert suffix_mode == "torn"


def test_owner_rejects_wrong_ordinal_and_stale_inventory(tmp_path: Path) -> None:
    dirs = _dirs(tmp_path / "ordinal")
    with pytest.raises(quota.QuotaError) as exc:
        _owner(dirs, ordinal=1, suffix=_suffix("reference", 0, attempts=2))
    assert exc.value.classification == "ordinal_conflict"
    assert list(dirs["slots"].iterdir()) == []

    dirs = _dirs(tmp_path / "stale")
    with pytest.raises(quota.QuotaError) as exc:
        _owner(dirs, expected=_digest("stale"))
    assert exc.value.classification == "stale_inventory"
    assert list(dirs["slots"].iterdir()) == []

    # Second attempt must use exact next ordinal for its kind.
    dirs = _dirs(tmp_path / "second")
    first = _owner(dirs, kind="action", ordinal=0)
    assert first.ordinal == 0
    with pytest.raises(quota.QuotaError) as exc:
        _owner(dirs, kind="action", ordinal=0)
    assert exc.value.classification == "ordinal_conflict"
    second = _owner(dirs, kind="action", ordinal=1)
    assert second.ordinal == 1
    assert len(list(dirs["slots"].iterdir())) == 2


def test_owner_reserve_failure_never_creates_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dirs = _dirs(tmp_path)
    fault = OSError("injected reserve fault")

    def bad_reserve(*args: Any, **kwargs: Any) -> Any:
        raise fault

    with monkeypatch.context() as mp:
        mp.setattr(handoff, "reserve_attempt", bad_reserve)
        with pytest.raises(OSError) as exc:
            _owner(dirs)
    assert exc.value is fault
    assert list(dirs["slots"].iterdir()) == []
    assert list(dirs["claims"].iterdir()) == []


def test_owner_verifies_full_post_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dirs = _dirs(tmp_path)
    real_inventory = quota.inventory_slots
    calls = {"count": 0}

    def tampered_inventory(directory: Any) -> quota.SlotInventory:
        inventory = real_inventory(directory)
        calls["count"] += 1
        if calls["count"] == 2:
            return dataclasses.replace(
                inventory, reference_count=inventory.reference_count + 1
            )
        return inventory

    with monkeypatch.context() as mp:
        mp.setattr(handoff, "inventory_slots", tampered_inventory)
        with pytest.raises(quota.QuotaError) as exc:
            _owner(dirs)
    assert exc.value.classification == "inventory_unverified"
    assert calls["count"] == 2
    assert [p.name for p in dirs["slots"].iterdir()] == ["reference-000.slot"]


# --------------------------------------------------------------------------- #
# Observer verification, digest/scope and inventory
# --------------------------------------------------------------------------- #


def test_observer_rejects_bad_bytes_digest_and_scope(tmp_path: Path) -> None:
    cases = [
        "bytearray",
        "size",
        "tampered",
        "expected_wrong",
        "expected_type",
        "digest_type",
        "launch_kind",
        "launch_ordinal",
        "launch_positions",
        "launch_manifest",
        "launch_type",
    ]
    for case in cases:
        dirs = _dirs(tmp_path / case)
        binding = _owner(dirs)
        raw = binding.to_bytes()
        launch = _launch(binding)
        expected: Any = binding.digest
        use_raw: Any = raw
        if case == "bytearray":
            use_raw = bytearray(raw)
            error: type[BaseException] = TypeError
        elif case == "size":
            use_raw = raw + b"x"
            error = quota.QuotaError
        elif case == "tampered":
            use_raw = raw[:10] + bytes([raw[10] ^ 1]) + raw[11:]
            error = quota.QuotaError
        elif case == "expected_wrong":
            expected = _digest("other")
            error = quota.QuotaError
        elif case == "expected_type":
            expected = 123
            error = TypeError
        elif case == "digest_type":
            expected = _StrSubclass(binding.digest)
            error = TypeError
        elif case == "launch_kind":
            launch = _launch(binding, kind="action", ordinal=0)
            error = quota.QuotaError
        elif case == "launch_ordinal":
            launch = _launch(binding, ordinal=1)
            error = quota.QuotaError
        elif case == "launch_positions":
            launch = _launch(binding, planned_positions=1)
            error = quota.QuotaError
        elif case == "launch_manifest":
            launch = _launch(binding, manifest_sha256=_digest("other"))
            error = quota.QuotaError
        else:
            launch = object()  # type: ignore[assignment]
            error = TypeError
        with pytest.raises(error):
            _claim(dirs, binding, raw=use_raw, expected=expected, launch=launch)
        assert list(dirs["claims"].iterdir()) == []
        assert quota.inventory_slots(dirs["slots"]).total_count == 1


def test_observer_canonical_field_validation_with_recomputed_digest(
    tmp_path: Path,
) -> None:
    dirs = _dirs(tmp_path)
    binding = _owner(dirs)
    raw = binding.to_bytes()
    body = raw[:-32]

    def resign(changed: bytes) -> bytes:
        return changed + hashlib.sha256(changed).digest()

    # Wrong magic, kind code, ordinal range, planned positions and record bytes.
    mutations = [
        b"BADMAGIC" + body[8:],
        body[:8] + bytes([9]) + body[9:],
        body[:9] + (64).to_bytes(2, "big") + body[11:],
        body[:11] + bytes([40]) + body[12:],
        body[:12] + (74).to_bytes(2, "big") + body[14:],
    ]
    for index, changed in enumerate(mutations):
        bad = resign(changed)
        with pytest.raises(quota.QuotaError) as exc:
            _claim(
                dirs,
                binding,
                raw=bad,
                expected=hashlib.sha256(changed).hexdigest(),
            )
        assert exc.value.classification == "handoff_invalid", index
        assert list(dirs["claims"].iterdir()) == []


def test_observer_rejects_changed_inventory_and_exact_slot_mismatch(
    tmp_path: Path,
) -> None:
    # Natural digest change from a later reservation of another kind.
    dirs = _dirs(tmp_path / "changed")
    binding = _owner(dirs)
    _reserve_raw_slot(dirs["slots"], "action", 0)
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, binding)
    assert exc.value.classification == "stale_inventory"
    assert list(dirs["claims"].iterdir()) == []

    # Torn slot blocks claim even if replaying binding.
    dirs = _dirs(tmp_path / "torn")
    binding = _owner(dirs)
    (dirs["slots"] / "action-000.slot").write_bytes(b"x")
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, binding)
    assert exc.value.classification == "pending_disposition"
    assert list(dirs["claims"].iterdir()) == []

    # Unkeyed digest can be recomputed: independent slot checks must still fail.
    dirs = _dirs(tmp_path / "missing_slot")
    binding = _owner(dirs)
    (dirs["slots"] / binding.name).unlink()
    empty = quota.inventory_slots(dirs["slots"])
    forged = handoff.HandoffBinding(
        kind=binding.kind,
        ordinal=binding.ordinal,
        planned_positions=binding.planned_positions,
        manifest_sha256=binding.manifest_sha256,
        name=binding.name,
        record_sha256=binding.record_sha256,
        record_bytes=binding.record_bytes,
        prior_inventory_digest=binding.prior_inventory_digest,
        post_inventory_digest=empty.digest,
    )
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, forged)
    assert exc.value.classification == "slot_not_latest"
    assert list(dirs["claims"].iterdir()) == []

    # Digest matching a later reservation: no later reservations allowed.
    dirs = _dirs(tmp_path / "later")
    binding = _owner(dirs, kind="reference", ordinal=0)
    _reserve_raw_slot(dirs["slots"], "reference", 1)
    later = quota.inventory_slots(dirs["slots"])
    forged = handoff.HandoffBinding(
        kind=binding.kind,
        ordinal=binding.ordinal,
        planned_positions=binding.planned_positions,
        manifest_sha256=binding.manifest_sha256,
        name=binding.name,
        record_sha256=binding.record_sha256,
        record_bytes=binding.record_bytes,
        prior_inventory_digest=binding.prior_inventory_digest,
        post_inventory_digest=later.digest,
    )
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, forged)
    assert exc.value.classification == "slot_not_latest"
    assert list(dirs["claims"].iterdir()) == []

    # Digest matches current inventory but the slot's manifest/sha differs.
    dirs = _dirs(tmp_path / "slot_mismatch")
    binding = _owner(dirs)
    current = quota.inventory_slots(dirs["slots"])
    forged = handoff.HandoffBinding(
        kind=binding.kind,
        ordinal=binding.ordinal,
        planned_positions=binding.planned_positions,
        manifest_sha256=_digest("different-manifest"),
        name=binding.name,
        record_sha256=binding.record_sha256,
        record_bytes=binding.record_bytes,
        prior_inventory_digest=binding.prior_inventory_digest,
        post_inventory_digest=current.digest,
    )
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, forged)
    assert exc.value.classification == "slot_mismatch"
    assert list(dirs["claims"].iterdir()) == []


def test_observer_rejects_existing_streams_wrong_scope_and_unsafe_dirs(
    tmp_path: Path,
) -> None:
    def fresh(name: str) -> tuple[dict[str, Path], handoff.HandoffBinding]:
        dirs = _dirs(tmp_path / name)
        return dirs, _owner(dirs)

    dirs, binding = fresh("sample_exists")
    (dirs["samples"] / f"{binding.kind}-000.samples").write_bytes(b"x")
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, binding)
    assert exc.value.classification == "sample_exists"
    assert list(dirs["claims"].iterdir()) == []

    dirs, binding = fresh("event_exists")
    (dirs["events"] / f"{binding.kind}-000.events").write_bytes(b"x")
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, binding)
    assert exc.value.classification == "event_exists"
    assert list(dirs["claims"].iterdir()) == []

    dirs, binding = fresh("wrong_scope")
    (dirs["samples"] / "action-000.samples").write_bytes(b"x")
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, binding)
    assert exc.value.classification == "wrong_scope_evidence"
    assert list(dirs["claims"].iterdir()) == []

    dirs, binding = fresh("malformed_evidence")
    (dirs["events"] / "junk.txt").write_bytes(b"x")
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, binding)
    assert exc.value.classification == "wrong_scope_evidence"
    assert list(dirs["claims"].iterdir()) == []

    dirs, binding = fresh("non_regular_evidence")
    (dirs["samples"] / f"{binding.kind}-000.samples").mkdir()
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, binding)
    assert exc.value.classification == "non_regular_entry"
    assert list(dirs["claims"].iterdir()) == []

    dirs, binding = fresh("alias")
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, binding, overrides={"claims_directory": dirs["slots"]})
    assert exc.value.classification == "directory_alias"
    assert list(dirs["claims"].iterdir()) == []

    dirs, binding = fresh("relative")
    with pytest.raises(ValueError):
        _claim(dirs, binding, overrides={"claims_directory": Path("relative")})
    with pytest.raises(ValueError):
        _claim(dirs, binding, overrides={"claims_directory": "not-a-path"})
    with pytest.raises(quota.QuotaError) as exc:
        _claim(
            dirs,
            binding,
            overrides={"claims_directory": tmp_path / "missing-dir"},
        )
    assert exc.value.classification == "directory_missing"

    dirs, binding = fresh("file_not_dir")
    not_dir = tmp_path / "file_not_dir" / "not_a_dir"
    not_dir.write_bytes(b"x")
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, binding, overrides={"claims_directory": not_dir})
    assert exc.value.classification == "directory_not_directory"
    assert list(dirs["claims"].iterdir()) == []

    dirs, binding = fresh("junction")
    junction = tmp_path / "claims-junction"
    _make_junction(junction, dirs["claims"])
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, binding, overrides={"claims_directory": junction})
    assert exc.value.classification == "directory_link"
    assert list(dirs["claims"].iterdir()) == []


def test_observer_rejects_malformed_claim_entries(tmp_path: Path) -> None:
    dirs = _dirs(tmp_path / "bad_name")
    binding = _owner(dirs)
    (dirs["claims"] / "junk.txt").write_bytes(b"x")
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, binding)
    assert exc.value.classification == "unexpected_entry"

    dirs = _dirs(tmp_path / "partial_other")
    binding = _owner(dirs)
    (dirs["claims"] / "reference-001.claim").write_bytes(b"short")
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, binding)
    assert exc.value.classification == "malformed_claim"

    dirs = _dirs(tmp_path / "bad_ordinal")
    binding = _owner(dirs)
    (dirs["claims"] / "reference-100.claim").write_bytes(
        b"x" * handoff.HANDOFF_BYTES
    )
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, binding)
    assert exc.value.classification == "unexpected_entry"

    dirs = _dirs(tmp_path / "directory_entry")
    binding = _owner(dirs)
    (dirs["claims"] / "reference-001.claim").mkdir()
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, binding)
    assert exc.value.classification == "non_regular_entry"

    dirs = _dirs(tmp_path / "hardlink")
    binding = _owner(dirs)
    first = dirs["claims"] / "reference-001.claim"
    first.write_bytes(binding.to_bytes())
    os.link(first, dirs["claims"] / "reference-002.claim")
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, binding)
    assert exc.value.classification == "multiply_linked_entry"
    assert not (dirs["claims"] / "reference-000.claim").exists()


def test_retained_claims_validated_and_valid_mixed_kind_history(
    tmp_path: Path,
) -> None:
    dirs = _dirs(tmp_path / "mixed")
    first = _owner(dirs, kind="reference", ordinal=0)
    _claim(dirs, first)
    second = _owner(
        dirs,
        kind="action",
        ordinal=0,
        prior=_prior(1, 0, supervisor_framing_bytes=249),
    )
    authority = _claim(dirs, second)
    assert authority.reservation.kind == "action"
    assert sorted(p.name for p in dirs["claims"].iterdir()) == [
        "action-000.claim",
        "reference-000.claim",
    ]
    third = _owner(
        dirs,
        kind="reference",
        ordinal=1,
        prior=_prior(1, 1, supervisor_framing_bytes=498),
    )
    authority_third = _claim(dirs, third)
    assert authority_third.reservation.ordinal == 1
    assert sorted(p.name for p in dirs["claims"].iterdir()) == [
        "action-000.claim",
        "reference-000.claim",
        "reference-001.claim",
    ]

    # 174 zero bytes are not a valid retained claim.
    dirs = _dirs(tmp_path / "zeros")
    first = _owner(dirs)
    _claim(dirs, first)
    second = _owner(
        dirs, ordinal=1, prior=_prior(1, supervisor_framing_bytes=249)
    )
    (dirs["claims"] / "reference-000.claim").write_bytes(bytes(174))
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, second)
    assert exc.value.classification == "malformed_claim"
    assert not (dirs["claims"] / "reference-001.claim").exists()

    # Current binding substituted for an old claim filename is rejected.
    dirs = _dirs(tmp_path / "substituted")
    first = _owner(dirs)
    _claim(dirs, first)
    second = _owner(
        dirs, ordinal=1, prior=_prior(1, supervisor_framing_bytes=249)
    )
    (dirs["claims"] / "reference-000.claim").write_bytes(second.to_bytes())
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, second)
    assert exc.value.classification == "claim_mismatch"
    assert not (dirs["claims"] / "reference-001.claim").exists()

    # Canonical claim filename matching an unreserved slot is rejected.
    dirs = _dirs(tmp_path / "unreserved")
    first = _owner(dirs)
    second = _owner(
        dirs, ordinal=1, prior=_prior(1, supervisor_framing_bytes=249)
    )
    forged = handoff.HandoffBinding(
        kind="action",
        ordinal=127,
        planned_positions=0,
        manifest_sha256=_digest("forged-manifest"),
        name="action-127.slot",
        record_sha256=_digest("forged-record"),
        record_bytes=quota.RECORD_BYTES,
        prior_inventory_digest=_digest("forged-prior"),
        post_inventory_digest=_digest("forged-post"),
    )
    (dirs["claims"] / "action-127.claim").write_bytes(forged.to_bytes())
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, second)
    assert exc.value.classification == "claim_unreserved"
    assert not (dirs["claims"] / "reference-001.claim").exists()

    # Canonical claim for a real slot with mismatched manifest is rejected.
    dirs = _dirs(tmp_path / "slot_identity")
    first = _owner(dirs)
    _claim(dirs, first)
    second = _owner(
        dirs, ordinal=1, prior=_prior(1, supervisor_framing_bytes=249)
    )
    wrong = handoff.HandoffBinding(
        kind=first.kind,
        ordinal=first.ordinal,
        planned_positions=first.planned_positions,
        manifest_sha256=_digest("different-manifest"),
        name=first.name,
        record_sha256=first.record_sha256,
        record_bytes=first.record_bytes,
        prior_inventory_digest=first.prior_inventory_digest,
        post_inventory_digest=first.post_inventory_digest,
    )
    (dirs["claims"] / "reference-000.claim").write_bytes(wrong.to_bytes())
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, second)
    assert exc.value.classification == "claim_mismatch"
    assert not (dirs["claims"] / "reference-001.claim").exists()


def test_physical_directory_aliases_rejected_across_all_roots(
    tmp_path: Path,
) -> None:
    names = ("slot_directory", "claims_directory", "samples_directory", "events_directory")
    keys = ("slots", "claims", "samples", "events")
    for first_index in range(4):
        for second_index in range(4):
            if first_index == second_index:
                continue
            tag = f"{keys[first_index]}_{keys[second_index]}"
            dirs = _dirs(tmp_path / tag)
            binding = _owner(dirs)
            source = dirs[keys[first_index]]
            alias = Path(str(source) + ".")
            if not os.path.samefile(source, alias):
                pytest.skip("platform has no trailing-dot directory alias")
            with pytest.raises(quota.QuotaError) as exc:
                _claim(
                    dirs,
                    binding,
                    overrides={names[second_index]: alias},
                )
            assert exc.value.classification == "directory_alias"
            assert list(dirs["claims"].iterdir()) == []


# --------------------------------------------------------------------------- #
# Replay, contention and claim faults
# --------------------------------------------------------------------------- #


def test_observer_replay_and_same_claim_contention(tmp_path: Path) -> None:
    dirs = _dirs(tmp_path / "replay")
    binding = _owner(dirs)
    first = _claim(dirs, binding)
    assert first.reservation.kind == "reference"
    with pytest.raises(quota.QuotaError) as exc:
        _claim(dirs, binding)
    assert exc.value.classification == "claim_exists"
    assert len(list(dirs["claims"].iterdir())) == 1
    assert (dirs["claims"] / "reference-000.claim").read_bytes() == binding.to_bytes()

    dirs = _dirs(tmp_path / "contention")
    binding = _owner(dirs)
    barrier = threading.Barrier(2)
    lock = threading.Lock()
    outcomes: list[tuple[str, Any]] = []

    def contender() -> None:
        barrier.wait()
        try:
            authority = _claim(dirs, binding)
        except quota.QuotaError as exc:
            with lock:
                outcomes.append(("error", exc.classification))
        else:
            with lock:
                outcomes.append(("ok", authority))

    threads = [threading.Thread(target=contender) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert all(not thread.is_alive() for thread in threads)
    statuses = sorted(status for status, _ in outcomes)
    assert statuses == ["error", "ok"]
    errors = [value for status, value in outcomes if status == "error"]
    assert errors == ["claim_exists"]
    winners = [value for status, value in outcomes if status == "ok"]
    assert len(winners) == 1
    assert (
        winners[0].allowance.usage().supervisor_framing_used
        == quota.RECORD_BYTES + handoff.HANDOFF_BYTES
    )
    claims = list(dirs["claims"].iterdir())
    assert [p.name for p in claims] == ["reference-000.claim"]
    assert claims[0].read_bytes() == binding.to_bytes()
    assert list(dirs["samples"].iterdir()) == []
    assert list(dirs["events"].iterdir()) == []


def test_claim_setup_short_write_fsync_close_and_cancellation_faults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Setup fault: exclusive create fails before any bytes are written.
    dirs = _dirs(tmp_path / "setup")
    binding = _owner(dirs)
    setup_fault = OSError("injected claim open fault")
    real_open = os.open

    def failing_open(path: Any, flags: int, *args: Any) -> int:
        if str(path).endswith(".claim"):
            raise setup_fault
        return real_open(path, flags, *args)

    with monkeypatch.context() as mp:
        mp.setattr(handoff.os, "open", failing_open)
        with pytest.raises(OSError) as exc:
            _claim(dirs, binding)
    assert exc.value is setup_fault
    assert list(dirs["claims"].iterdir()) == []
    # No claim bytes exist after a setup failure; a fresh explicit call may claim.
    recovered = _claim(dirs, binding)
    assert recovered.reservation.kind == "reference"
    assert (dirs["claims"] / "reference-000.claim").read_bytes() == binding.to_bytes()
    with pytest.raises(quota.QuotaError) as replay_exc:
        _claim(dirs, binding)
    assert replay_exc.value.classification == "claim_exists"

    # Short write followed by a zero-length write: partial claim retained.
    dirs = _dirs(tmp_path / "short_write")
    binding = _owner(dirs)
    real_write = os.write
    calls = {"count": 0}

    def short_then_zero(fd: int, data: Any) -> int:
        calls["count"] += 1
        if calls["count"] == 1:
            raw = bytes(data)
            return real_write(fd, raw[: len(raw) // 2])
        return 0

    with monkeypatch.context() as mp:
        mp.setattr(handoff.os, "write", short_then_zero)
        with pytest.raises(quota.QuotaError) as exc:
            _claim(dirs, binding)
    assert exc.value.classification == "claim_write_incomplete"
    partial = dirs["claims"] / "reference-000.claim"
    assert partial.exists()
    assert partial.read_bytes() == binding.to_bytes()[: handoff.HANDOFF_BYTES // 2]
    with pytest.raises(quota.QuotaError) as replay_exc:
        _claim(dirs, binding)
    assert replay_exc.value.classification == "claim_exists"
    assert partial.read_bytes() == binding.to_bytes()[: handoff.HANDOFF_BYTES // 2]

    # Positive short writes are completed in a loop and verified.
    dirs = _dirs(tmp_path / "fragmented_ok")
    binding = _owner(dirs)

    def one_byte(fd: int, data: Any) -> int:
        return real_write(fd, bytes(data)[:1])

    with monkeypatch.context() as mp:
        mp.setattr(handoff.os, "write", one_byte)
        authority = _claim(dirs, binding)
    assert authority.reservation.kind == "reference"
    assert (dirs["claims"] / "reference-000.claim").read_bytes() == binding.to_bytes()

    # fsync fault: complete-looking claim retained, no authority returned.
    dirs = _dirs(tmp_path / "fsync")
    binding = _owner(dirs)
    fsync_fault = OSError("injected fsync fault")

    def bad_fsync(fd: int) -> None:
        raise fsync_fault

    with monkeypatch.context() as mp:
        mp.setattr(handoff.os, "fsync", bad_fsync)
        with pytest.raises(OSError) as exc:
            _claim(dirs, binding)
    assert exc.value is fsync_fault
    assert (dirs["claims"] / "reference-000.claim").read_bytes() == binding.to_bytes()
    with pytest.raises(quota.QuotaError) as replay_exc:
        _claim(dirs, binding)
    assert replay_exc.value.classification == "claim_exists"

    # close fault after successful write: original error identity, file retained.
    dirs = _dirs(tmp_path / "close")
    binding = _owner(dirs)
    close_fault = OSError("injected close fault")
    real_close = os.close
    claim_write_fds: list[int] = []

    def tracking_open(path: Any, flags: int, *args: Any) -> int:
        fd = real_open(path, flags, *args)
        if str(path).endswith(".claim") and (flags & os.O_WRONLY):
            claim_write_fds.append(fd)
        return fd

    def bad_close(fd: int) -> None:
        real_close(fd)
        if fd in claim_write_fds:
            raise close_fault

    with monkeypatch.context() as mp:
        mp.setattr(handoff.os, "open", tracking_open)
        mp.setattr(handoff.os, "close", bad_close)
        with pytest.raises(OSError) as exc:
            _claim(dirs, binding)
    assert exc.value is close_fault
    assert (dirs["claims"] / "reference-000.claim").read_bytes() == binding.to_bytes()
    with pytest.raises(quota.QuotaError) as replay_exc:
        _claim(dirs, binding)
    assert replay_exc.value.classification == "claim_exists"

    # Cancellation during write preserves identity and partial bytes.
    dirs = _dirs(tmp_path / "cancel_write")
    binding = _owner(dirs)
    cancel = _Cancel("injected cancellation during claim write")

    def cancel_write(fd: int, data: Any) -> int:
        raw = bytes(data)
        real_write(fd, raw[:10])
        raise cancel

    with monkeypatch.context() as mp:
        mp.setattr(handoff.os, "write", cancel_write)
        with pytest.raises(_Cancel) as exc:
            _claim(dirs, binding)
    assert exc.value is cancel
    partial = dirs["claims"] / "reference-000.claim"
    assert partial.exists()
    assert partial.read_bytes() == binding.to_bytes()[:10]

    # Cancellation during fsync and close also retains the claim bytes.
    for stage in ("fsync", "close"):
        dirs = _dirs(tmp_path / f"cancel_{stage}")
        binding = _owner(dirs)
        cancel = _Cancel(f"injected cancellation during {stage}")
        fds: list[int] = []

        def track(path: Any, flags: int, *args: Any) -> int:
            fd = real_open(path, flags, *args)
            if str(path).endswith(".claim") and (flags & os.O_WRONLY):
                fds.append(fd)
            return fd

        if stage == "fsync":

            def cancel_fsync(fd: int) -> None:
                raise cancel

            with monkeypatch.context() as mp:
                mp.setattr(handoff.os, "fsync", cancel_fsync)
                with pytest.raises(_Cancel) as exc:
                    _claim(dirs, binding)
        else:

            def cancel_close(fd: int) -> None:
                real_close(fd)
                if fd in fds:
                    raise cancel

            with monkeypatch.context() as mp:
                mp.setattr(handoff.os, "open", track)
                mp.setattr(handoff.os, "close", cancel_close)
                with pytest.raises(_Cancel) as exc:
                    _claim(dirs, binding)
        assert exc.value is cancel
        claim_path = dirs["claims"] / "reference-000.claim"
        assert claim_path.read_bytes() == binding.to_bytes()
        with pytest.raises(quota.QuotaError) as replay_exc:
            _claim(dirs, binding)
        assert replay_exc.value.classification == "claim_exists"
        assert quota.inventory_slots(dirs["slots"]).total_count == 1


# --------------------------------------------------------------------------- #
# Both existing writers open from one observer authority with exact charges
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("kind", ["reference", "action"])
def test_both_existing_writers_open_once_with_exact_shared_charges(
    tmp_path: Path, kind: str
) -> None:
    dirs = _dirs(tmp_path)
    binding = _owner(dirs, kind=kind, positions=0)
    authority = _claim(dirs, binding)
    reservation = authority.reservation
    allowance = authority.allowance

    sample_writer = stream.SampleStreamWriter(
        dirs["samples"], reservation, allowance
    )
    event_writer = events.EventJournalWriter(
        dirs["events"], reservation, allowance
    )
    try:
        assert sample_writer.name == f"{kind}-000.samples"
        assert event_writer.name == f"{kind}-000.events"
        assert (dirs["samples"] / sample_writer.name).exists()
        assert (dirs["events"] / event_writer.name).exists()
        usage = allowance.usage()
        assert usage.kind == kind
        assert usage.reservation_attempted is True
        assert usage.supervisor_framing_used == (
            quota.RECORD_BYTES + handoff.HANDOFF_BYTES
        )
        assert usage.supervisor_framing_used == 75 + 174 == 249
        assert usage.supervisor_framing_limit == quota.SUPERVISOR_FRAMING_BYTES
        assert usage.samples_used == 0
        assert usage.sample_bytes_used == 0
        assert usage.events_used == 0
        assert usage.event_bytes_used == 0
        assert usage.invocation_log_used == 0
        assert usage.binding_used == 0
        assert (dirs["samples"] / sample_writer.name).stat().st_size == 0
        assert (dirs["events"] / event_writer.name).stat().st_size == 0
        assert (dirs["claims"] / f"{kind}-000.claim").read_bytes() == (
            binding.to_bytes()
        )
        assert len(list(dirs["slots"].iterdir())) == 1
    finally:
        sample_writer.close()
        event_writer.close()
