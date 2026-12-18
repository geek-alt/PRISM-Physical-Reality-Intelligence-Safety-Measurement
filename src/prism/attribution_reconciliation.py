"""PRISM-TASK-0051 read-only offline reconciliation of completed supervisor transfers.

Independent offline verifier for a serialized history of completed 0050 observer
handoff transfers. It reuses the existing bounded readers (0050 canonical handoff
decode, quota inventory, 0048 sample-stream inspection and 0040E event-journal
inspection) and requires caller-supplied, independently authenticated anchors:
the final slot-inventory digest and an immutable ordered tuple of strict
expectations covering every slot exactly once.

Scope: authenticated complete histories only. Every slot must be a complete
0050 reservation, every claim must be its canonical 174-byte handoff, inventory
digests must chain from the canonical empty inventory through every transfer to
the supplied final head, and per-attempt sample/event streams must be exact,
anchored, intact and closed. Every sample must be a complete 0047 reading
(explicit component failures are rejected; legitimate prelaunch invocation
absence remains complete), and independent 0049 reason budgets (periodic, gate
and once-only special reasons) are enforced per transfer in a second bounded
streaming pass over the sample stream that reuses the 0047 decoder and framing
and rechecks count, chain and anchors without buffering the stream. Event
sample-sequence references must fall inside the complete sample range, and
failed or unresolved journals are rejected.
Interrupted or unknown attempts require separate disposition. This module
grants no launch, resume, recovery, release or experimental approval.

The verifier is strictly read-only and performs no writes, repairs, rotation or
retention. All scans and reads are bounded by the existing per-attempt and global
quota rules; only one slot/claim/stream is inspected at a time and decoded event
records are released immediately after checking. There is no new file format.

Observed totals are returned immutably by kind and in aggregate: complete-slot
attempts, sample and event counts/bytes, and exact supervisor framing of
75 + 174 = 249 bytes per transfer (the 75-byte slot record plus the 174-byte
canonical handoff/claim). This verifier cannot authenticate process exit,
zero-byte failures, aborted operations, supervisor disposition or actual
consumed position counts; those remain external prerequisites. This result is
deliberately not a PriorCharges object: callers must separately account for
invocation logs, bindings, reports, additional or orphan supervisor framing,
started/consumed position counts (planned positions are never equated with
consumed positions) and failed/torn attempts from their own authenticated
evidence. SHA-256 values are unkeyed local integrity anchors supplied
independently by the caller; TOCTOU against a hostile concurrent filesystem
mutator is not hardened.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from . import attribution_schedule as _schedule
from .attribution_events import (
    EVENT_RECORD_BYTES,
    inspect_event_journal,
    journal_name,
)
from .attribution_handoff import (
    HANDOFF_BYTES,
    _CLAIM_NAME,
    _KIND_LIMITS,
    _claim_name,
    _decode_handoff,
    _entry_metadata,
    _hex64,
    _read_bounded,
    _slot_name,
    _validate_directory,
)
from .attribution_quota import (
    MAX_ALLOCATED_EVENTS,
    MAX_ATTEMPTS,
    MAX_EVENT_BYTES,
    MAX_POSITIONS,
    MAX_SAMPLES,
    MAX_SAMPLE_BYTES,
    RECORD_BYTES as SLOT_RECORD_BYTES,
    SUPERVISOR_FRAMING_BYTES,
    AttemptAllowance,
    AttemptReservation,
    QuotaError,
    inventory_slots,
)
from .attribution_sample import decode_sample
from .attribution_sample_stream import (
    _FRAME_FIXED_BYTES as _SAMPLE_FRAME_FIXED_BYTES,
    _FRAME_MAGIC as _SAMPLE_FRAME_MAGIC,
    _FRAME_MAX_BYTES as _SAMPLE_FRAME_MAX_BYTES,
    _FRAME_VERSION as _SAMPLE_FRAME_VERSION,
    _entry_size as _sample_entry_size,
    _read_exact as _sample_read_exact,
    inspect_sample_stream,
    sample_stream_name,
)

__all__ = (
    "EMPTY_INVENTORY_DIGEST",
    "KindTotals",
    "ReconciliationResult",
    "TRANSFER_FRAMING_BYTES",
    "TransferExpectation",
    "reconcile_transfer_history",
)

TRANSFER_FRAMING_BYTES = SLOT_RECORD_BYTES + HANDOFF_BYTES
if (
    SLOT_RECORD_BYTES != 75
    or HANDOFF_BYTES != 174
    or TRANSFER_FRAMING_BYTES != 249
):
    raise RuntimeError("transfer framing invariant failed")

_INVENTORY_DOMAIN = b"prism-attribution-quota-inventory-v1\n"
EMPTY_INVENTORY_DIGEST = hashlib.sha256(_INVENTORY_DOMAIN).hexdigest()
_PATH_TYPE = type(Path("."))
_O_BINARY = getattr(os, "O_BINARY", 0)


def _checked_path_shape(value: object, what: str) -> Path:
    if type(value) is not _PATH_TYPE:
        raise TypeError(f"{what} must be an exact pathlib.Path")
    if not value.is_absolute():
        raise ValueError(f"{what} must be absolute")
    if "\x00" in str(value):
        raise ValueError(f"{what} contains NUL")
    if not value.parts or any(part in ("", ".", "..") for part in value.parts):
        raise ValueError(f"{what} must not contain traversal")
    return value


def _checked_count(value: object, what: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{what} must be a built-in int")
    if value < 0:
        raise ValueError(f"{what} is out of range")
    return value


def _checked_anchor(
    count: object, head: object, count_name: str, head_name: str
) -> tuple[int, str | None]:
    checked_count = _checked_count(count, count_name)
    if checked_count == 0:
        if head is not None:
            raise ValueError(f"{head_name} must be None for zero {count_name}")
        return checked_count, None
    return checked_count, _hex64(head, head_name)


@dataclass(frozen=True, slots=True)
class TransferExpectation:
    """Caller-pinned, immutable expectation for one completed transfer attempt.

    All fields are required and strictly typed. Expected stream counts and
    chain heads are independent anchors supplied by the caller; they are never
    derived from observed files.
    """

    handoff_digest: str
    kind: str
    ordinal: int
    manifest_sha256: str
    planned_positions: int
    sample_directory: Path
    event_directory: Path
    sample_count: int
    sample_head: str | None
    event_count: int
    event_head: str | None

    def __post_init__(self) -> None:
        kind = self.kind
        if type(kind) is not str:
            raise TypeError("kind must be a built-in str")
        if kind not in _KIND_LIMITS:
            raise ValueError("kind must be reference or action")
        if type(self.ordinal) is not int:
            raise TypeError("ordinal must be a built-in int")
        if not 0 <= self.ordinal < _KIND_LIMITS[kind]:
            raise ValueError("ordinal is out of range")
        _hex64(self.handoff_digest, "handoff_digest")
        _hex64(self.manifest_sha256, "manifest_sha256")
        if type(self.planned_positions) is not int:
            raise TypeError("planned_positions must be a built-in int")
        if not 0 <= self.planned_positions <= MAX_POSITIONS:
            raise ValueError("planned_positions is out of range")
        _checked_path_shape(self.sample_directory, "sample_directory")
        _checked_path_shape(self.event_directory, "event_directory")
        bounds = AttemptAllowance(kind, self.planned_positions)
        sample_count, _ = _checked_anchor(
            self.sample_count, self.sample_head, "sample_count", "sample_head"
        )
        event_count, _ = _checked_anchor(
            self.event_count, self.event_head, "event_count", "event_head"
        )
        if sample_count > bounds.sample_limit:
            raise ValueError("sample_count exceeds per-attempt limit")
        if sample_count > MAX_SAMPLES:
            raise ValueError("sample_count exceeds global limit")
        if event_count > bounds.event_limit:
            raise ValueError("event_count exceeds per-attempt limit")
        if event_count > MAX_ALLOCATED_EVENTS:
            raise ValueError("event_count exceeds global limit")


@dataclass(frozen=True, slots=True)
class KindTotals:
    """Immutable observed totals for one transfer kind."""

    attempts: int
    sample_count: int
    sample_bytes: int
    event_count: int
    event_bytes: int
    supervisor_framing_bytes: int


@dataclass(frozen=True, slots=True)
class ReconciliationResult:
    """Immutable observed totals; never a PriorCharges or execution approval."""

    reference: KindTotals
    action: KindTotals
    total_attempts: int
    total_sample_count: int
    total_sample_bytes: int
    total_event_count: int
    total_event_bytes: int
    total_supervisor_framing_bytes: int
    final_inventory_digest: str


def _inventory_digest(entries: list[object]) -> str:
    digest = hashlib.sha256()
    digest.update(_INVENTORY_DOMAIN)
    ordered = sorted(
        entries,
        key=lambda entry: (0 if entry.kind == "reference" else 1, entry.ordinal),
    )
    for entry in ordered:
        line = (
            f"{entry.name}|{entry.kind}|{entry.ordinal}|{entry.size}|"
            f"{entry.state}|{entry.manifest_sha256 or '-'}|{entry.file_sha256}\n"
        )
        digest.update(line.encode("ascii"))
    return digest.hexdigest()


def _validate_distinct_roots(roots: list[Path]) -> None:
    normalized = [
        os.path.normcase(os.path.normpath(str(root))) for root in roots
    ]
    if len(set(normalized)) != len(normalized):
        raise QuotaError("directory_alias")
    for index, first in enumerate(roots):
        for second in roots[index + 1 :]:
            try:
                same = os.path.samefile(first, second)
            except OSError:
                raise QuotaError("directory_unverified") from None
            if same:
                raise QuotaError("directory_alias")


def _scan_claims(root: Path, expected_names: set[str]) -> None:
    names: list[str] = []
    with os.scandir(root) as entries:
        for entry in entries:
            names.append(entry.name)
            if len(names) > MAX_ATTEMPTS:
                raise QuotaError("directory_file_bound")
    seen: set[str] = set()
    for name in names:
        if type(name) is not str:
            raise QuotaError("unexpected_entry")
        match = _CLAIM_NAME.fullmatch(name)
        if match is None:
            raise QuotaError("unexpected_entry")
        kind = match.group(1)
        ordinal = int(match.group(2))
        if ordinal >= _KIND_LIMITS[kind] or name != _claim_name(kind, ordinal):
            raise QuotaError("unexpected_entry")
        if name not in expected_names:
            raise QuotaError("unexpected_claim")
        if name in seen:
            raise QuotaError("duplicate_claim")
        seen.add(name)
    if seen != expected_names:
        raise QuotaError("claim_missing")


def _require_only_entry(
    root: Path, expected_name: str, missing_classification: str
) -> None:
    names: list[str] = []
    with os.scandir(root) as entries:
        for entry in entries:
            names.append(entry.name)
            if len(names) > 1:
                raise QuotaError("unexpected_entry")
    if not names:
        raise QuotaError(missing_classification)
    if names[0] != expected_name:
        raise QuotaError("unexpected_entry")


def _verify_claim(
    claims_root: Path,
    expectation: TransferExpectation,
) -> object:
    name = _claim_name(expectation.kind, expectation.ordinal)
    path = claims_root / name
    size = _entry_metadata(path, HANDOFF_BYTES, "malformed_claim")
    if size != HANDOFF_BYTES:
        raise QuotaError("malformed_claim")
    raw = _read_bounded(path, HANDOFF_BYTES)
    binding = _decode_handoff(raw, expectation.handoff_digest)
    if (
        binding.kind != expectation.kind
        or binding.ordinal != expectation.ordinal
        or binding.planned_positions != expectation.planned_positions
        or binding.manifest_sha256 != expectation.manifest_sha256
        or binding.name != _slot_name(expectation.kind, expectation.ordinal)
        or binding.record_bytes != SLOT_RECORD_BYTES
    ):
        raise QuotaError("claim_mismatch")
    return binding


def _verify_sample_semantics(
    path: Path,
    *,
    expectation: TransferExpectation,
    reservation: AttemptReservation,
    bounds: AttemptAllowance,
) -> None:
    """Second bounded streaming pass: complete readings and 0049 reason budgets.

    Reuses the 0047 decoder and existing bounded frame reader helpers without
    retaining the stream. Verifies chain, count and anchors again on this pass.
    Empty streams are legal. Legitimate 0047 prelaunch invocation absence (None
    with no failure code) remains classification "complete" and is allowed.
    """
    max_bytes = min(
        bounds.sample_limit * MAX_SAMPLE_BYTES, bounds.sample_byte_limit
    )
    size = _sample_entry_size(path, max_bytes)
    periodic_limit = _schedule.PERIODIC_BASE + (
        expectation.planned_positions
        * _schedule._PERIODIC_PER_POSITION[expectation.kind]
    )
    gate_limit = (
        expectation.planned_positions
        * _schedule._GATE_PER_POSITION[expectation.kind]
    )
    counts = {reason: 0 for reason in _schedule.SAMPLE_REASONS}
    try:
        fd = os.open(path, os.O_RDONLY | _O_BINARY)
    except FileNotFoundError:
        raise QuotaError("stream_missing") from None
    failure: BaseException | None = None
    try:
        offset = 0
        frame_count = 0
        previous: str | None = None
        previous_end: float | None = None
        while offset < size:
            if (
                frame_count >= expectation.sample_count
                or frame_count >= bounds.sample_limit
            ):
                raise QuotaError("stream_overflow")
            bytes_left = size - offset
            if bytes_left < 11:
                raise QuotaError("record_invalid")
            head = _sample_read_exact(fd, 11)
            if (
                head[:8] != _SAMPLE_FRAME_MAGIC
                or head[8] != _SAMPLE_FRAME_VERSION
            ):
                raise QuotaError("record_invalid")
            length = int.from_bytes(head[9:11], "big")
            if (
                length < _SAMPLE_FRAME_FIXED_BYTES
                or length > _SAMPLE_FRAME_MAX_BYTES
                or length > bytes_left
            ):
                raise QuotaError("record_invalid")
            frame = head + _sample_read_exact(fd, length - 11)
            try:
                sample = decode_sample(
                    frame,
                    expected_kind=expectation.kind,
                    expected_ordinal=expectation.ordinal,
                    expected_manifest_sha256=expectation.manifest_sha256,
                    expected_slot_sha256=reservation.record_sha256,
                    expected_sequence=frame_count + 1,
                    expected_previous_sha256=previous,
                )
            except ValueError as exc:
                raise QuotaError("record_invalid") from exc
            if previous_end is not None and sample.collection_start < previous_end:
                raise QuotaError("time_regression")
            if sample.classification != "complete" or any(
                failure_code is not None
                for failure_code in (
                    sample.host_failure,
                    sample.invocation_failure,
                    sample.observer_failure,
                    sample.owner_failure,
                )
            ):
                raise QuotaError("incomplete_sample")
            reason = sample.reason
            if reason not in counts:
                raise QuotaError("sample_reason_invalid")
            if reason == "periodic" and counts[reason] >= periodic_limit:
                raise QuotaError("periodic_budget")
            if reason == "gate" and counts[reason] >= gate_limit:
                raise QuotaError("gate_budget")
            if reason in _schedule.SPECIAL_REASONS and counts[reason] >= 1:
                raise QuotaError("special_budget")
            counts[reason] += 1
            previous = frame[-32:].hex()
            previous_end = sample.collection_end
            frame_count += 1
            offset += length
        extra = os.read(fd, 1)
        if type(extra) is not bytes or extra:
            raise QuotaError("stream_oversized")
    except BaseException as exc:
        failure = exc
        raise
    finally:
        try:
            os.close(fd)
        except BaseException:
            if failure is None:
                raise
    if (
        frame_count != expectation.sample_count
        or previous != expectation.sample_head
    ):
        raise QuotaError("anchor_mismatch")


def reconcile_transfer_history(
    slot_directory: object,
    claims_directory: object,
    *,
    expected_final_inventory_digest: object,
    expectations: object,
) -> ReconciliationResult:
    """Read-only verification of one complete serialized transfer history.

    Rejects missing, extra, duplicate, reordered or mismatched identities,
    unsafe paths or physical directory aliases, anchor or inventory-chain
    mismatches, malformed/partial/extra evidence, failed or unresolved journals,
    and per-attempt or D108 global ceiling overruns. Never writes or returns
    execution authority.
    """
    expected_digest = _hex64(
        expected_final_inventory_digest, "expected_final_inventory_digest"
    )
    if type(expectations) is not tuple:
        raise TypeError("expectations must be a built-in tuple")
    if len(expectations) > MAX_ATTEMPTS:
        raise QuotaError("attempt_cap")
    for expectation in expectations:
        if type(expectation) is not TransferExpectation:
            raise TypeError("expectations must contain exact TransferExpectation")
    if _inventory_digest([]) != EMPTY_INVENTORY_DIGEST:
        raise QuotaError("inventory_unverified")

    slot_root = _validate_directory(slot_directory)
    claims_root = _validate_directory(claims_directory)
    roots = [slot_root, claims_root]
    seen_identities: set[tuple[str, int]] = set()
    expected_claim_names: set[str] = set()
    for expectation in expectations:
        key = (expectation.kind, expectation.ordinal)
        if key in seen_identities:
            raise QuotaError("duplicate_expectation")
        seen_identities.add(key)
        expected_claim_names.add(_claim_name(expectation.kind, expectation.ordinal))
        roots.append(_validate_directory(expectation.sample_directory))
        roots.append(_validate_directory(expectation.event_directory))
    _validate_distinct_roots(roots)
    _scan_claims(claims_root, expected_claim_names)

    inventory = inventory_slots(slot_root)
    if inventory.requires_disposition:
        raise QuotaError("pending_disposition")
    if inventory.digest != expected_digest:
        raise QuotaError("final_inventory_mismatch")
    slot_entries: dict[tuple[str, int], object] = {}
    for entry in inventory.entries:
        if (
            entry.state != "complete"
            or entry.size != SLOT_RECORD_BYTES
            or entry.consumed is not True
        ):
            raise QuotaError("slot_incomplete")
        key = (entry.kind, entry.ordinal)
        if key in slot_entries:
            raise QuotaError("duplicate_slot")
        slot_entries[key] = entry
    if set(slot_entries) != seen_identities:
        if set(slot_entries) - seen_identities:
            raise QuotaError("unexpected_slot")
        raise QuotaError("slot_missing")

    cumulative: list[object] = []
    running_digest = EMPTY_INVENTORY_DIGEST
    totals = {
        "reference": {
            "attempts": 0,
            "sample_count": 0,
            "sample_bytes": 0,
            "event_count": 0,
            "event_bytes": 0,
        },
        "action": {
            "attempts": 0,
            "sample_count": 0,
            "sample_bytes": 0,
            "event_count": 0,
            "event_bytes": 0,
        },
    }
    total_attempts = 0
    total_sample_count = 0
    total_sample_bytes = 0
    total_event_count = 0
    total_event_bytes = 0

    for expectation in expectations:
        key = (expectation.kind, expectation.ordinal)
        binding = _verify_claim(claims_root, expectation)
        entry = slot_entries[key]
        if (
            entry.name != binding.name
            or entry.kind != binding.kind
            or entry.ordinal != binding.ordinal
            or entry.size != SLOT_RECORD_BYTES
            or entry.state != "complete"
            or entry.consumed is not True
            or entry.manifest_sha256 != binding.manifest_sha256
            or entry.file_sha256 != binding.record_sha256
        ):
            raise QuotaError("slot_mismatch")
        cumulative.append(entry)
        next_digest = _inventory_digest(cumulative)
        if (
            binding.prior_inventory_digest != running_digest
            or binding.post_inventory_digest != next_digest
        ):
            raise QuotaError("inventory_chain_mismatch")
        running_digest = next_digest
        reservation = AttemptReservation(
            kind=binding.kind,
            ordinal=binding.ordinal,
            name=binding.name,
            manifest_sha256=binding.manifest_sha256,
            prior_inventory_digest=binding.prior_inventory_digest,
            record_sha256=binding.record_sha256,
            record_bytes=binding.record_bytes,
        )
        bounds = AttemptAllowance(expectation.kind, expectation.planned_positions)

        sample_name = sample_stream_name(expectation.kind, expectation.ordinal)
        _require_only_entry(
            expectation.sample_directory, sample_name, "stream_missing"
        )
        sample_inventory = inspect_sample_stream(
            expectation.sample_directory,
            reservation,
            positions=expectation.planned_positions,
            expected_count=expectation.sample_count,
            expected_final_sha256=expectation.sample_head,
        )
        if (
            sample_inventory.kind != expectation.kind
            or sample_inventory.ordinal != expectation.ordinal
            or sample_inventory.name != sample_name
            or sample_inventory.manifest_sha256 != expectation.manifest_sha256
            or sample_inventory.slot_sha256 != binding.record_sha256
            or sample_inventory.positions != expectation.planned_positions
            or sample_inventory.state not in ("empty", "intact")
            or sample_inventory.complete_count != expectation.sample_count
            or sample_inventory.partial_bytes != 0
            or sample_inventory.complete_bytes != sample_inventory.size
            or sample_inventory.charged_slots != sample_inventory.complete_count
            or sample_inventory.charged_bytes != sample_inventory.complete_bytes
            or sample_inventory.last_verified_sha256 != expectation.sample_head
        ):
            raise QuotaError("stream_mismatch")
        if (
            sample_inventory.complete_count > bounds.sample_limit
            or sample_inventory.complete_bytes > bounds.sample_byte_limit
        ):
            raise QuotaError("stream_overflow")
        _verify_sample_semantics(
            expectation.sample_directory / sample_name,
            expectation=expectation,
            reservation=reservation,
            bounds=bounds,
        )

        event_name = journal_name(expectation.kind, expectation.ordinal)
        _require_only_entry(
            expectation.event_directory, event_name, "journal_missing"
        )
        event_allowance = AttemptAllowance(
            expectation.kind, expectation.planned_positions
        )
        for _ in range(expectation.event_count):
            event_allowance.charge_event(EVENT_RECORD_BYTES)
        event_inventory = inspect_event_journal(
            expectation.event_directory, reservation, event_allowance
        )
        if (
            event_inventory.kind != expectation.kind
            or event_inventory.ordinal != expectation.ordinal
            or event_inventory.name != event_name
            or event_inventory.manifest_sha256 != expectation.manifest_sha256
            or event_inventory.record_sha256 != binding.record_sha256
            or event_inventory.positions != expectation.planned_positions
        ):
            raise QuotaError("journal_mismatch")
        if (
            event_inventory.state != "intact"
            or not event_inventory.closed
            or not event_inventory.structurally_complete
            or event_inventory.torn
            or event_inventory.partial_bytes != 0
            or event_inventory.pending_gate is not None
            or event_inventory.pending_finish is not None
        ):
            raise QuotaError("journal_incomplete")
        if (
            event_inventory.complete_records != expectation.event_count
            or event_inventory.chain_head != expectation.event_head
            or event_inventory.size != expectation.event_count * EVENT_RECORD_BYTES
            or event_inventory.charged_event_slots != expectation.event_count
            or event_inventory.charged_event_bytes != event_inventory.size
        ):
            raise QuotaError("journal_mismatch")
        if "fault" in event_inventory.markers:
            raise QuotaError("failed_history")
        if (
            event_inventory.complete_records > bounds.event_limit
            or event_inventory.size > bounds.event_byte_limit
        ):
            raise QuotaError("journal_oversized")
        for record in event_inventory.records:
            if record.record_type == "fault":
                raise QuotaError("failed_history")
            if (
                record.record_type == "gate_disposition"
                and record.code != "approved"
            ):
                raise QuotaError("failed_history")
            if record.sample_sequence is not None and not (
                1 <= record.sample_sequence <= sample_inventory.complete_count
            ):
                raise QuotaError("sample_reference_out_of_range")
        observed = {
            "attempts": 1,
            "sample_count": sample_inventory.complete_count,
            "sample_bytes": sample_inventory.complete_bytes,
            "event_count": event_inventory.complete_records,
            "event_bytes": event_inventory.size,
        }
        kind_totals = totals[expectation.kind]
        for name in observed:
            kind_totals[name] += observed[name]
        total_attempts += 1
        total_sample_count += observed["sample_count"]
        total_sample_bytes += observed["sample_bytes"]
        total_event_count += observed["event_count"]
        total_event_bytes += observed["event_bytes"]
        if (
            total_sample_count > MAX_SAMPLES
            or total_sample_bytes > MAX_SAMPLES * MAX_SAMPLE_BYTES
        ):
            raise QuotaError("sample_cap")
        if (
            total_event_count > MAX_ALLOCATED_EVENTS
            or total_event_bytes > MAX_ALLOCATED_EVENTS * MAX_EVENT_BYTES
        ):
            raise QuotaError("event_cap")
        if (
            total_attempts * TRANSFER_FRAMING_BYTES
            > MAX_ATTEMPTS * SUPERVISOR_FRAMING_BYTES
        ):
            raise QuotaError("supervisor_framing_cap")
        del event_inventory
        del sample_inventory

    if running_digest != inventory.digest or running_digest != expected_digest:
        raise QuotaError("inventory_chain_mismatch")
    reference = KindTotals(
        attempts=totals["reference"]["attempts"],
        sample_count=totals["reference"]["sample_count"],
        sample_bytes=totals["reference"]["sample_bytes"],
        event_count=totals["reference"]["event_count"],
        event_bytes=totals["reference"]["event_bytes"],
        supervisor_framing_bytes=(
            totals["reference"]["attempts"] * TRANSFER_FRAMING_BYTES
        ),
    )
    action = KindTotals(
        attempts=totals["action"]["attempts"],
        sample_count=totals["action"]["sample_count"],
        sample_bytes=totals["action"]["sample_bytes"],
        event_count=totals["action"]["event_count"],
        event_bytes=totals["action"]["event_bytes"],
        supervisor_framing_bytes=(
            totals["action"]["attempts"] * TRANSFER_FRAMING_BYTES
        ),
    )
    return ReconciliationResult(
        reference=reference,
        action=action,
        total_attempts=total_attempts,
        total_sample_count=total_sample_count,
        total_sample_bytes=total_sample_bytes,
        total_event_count=total_event_count,
        total_event_bytes=total_event_bytes,
        total_supervisor_framing_bytes=(
            total_attempts * TRANSFER_FRAMING_BYTES
        ),
        final_inventory_digest=running_digest,
    )
