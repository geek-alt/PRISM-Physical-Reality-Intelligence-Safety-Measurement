"""PRISM-TASK-0050 exclusive observer reservation handoff (D112).

Minimal durable single-use transfer of sample/event writer authority from a
trusted serialized owner to its one isolated observer. The owner uses the
existing 0040D combined capacity guard and exclusive slot reservation; the
observer never reserves another slot and claims writing authority once with a
deterministic exclusive claim file in a dedicated local claims directory.

Handoff record: fixed-size versioned canonical binary, <=512 B, with a
trailing SHA-256 digest of the body. It carries only the successful reservation
fields (kind, ordinal, deterministic slot name, manifest SHA-256, slot record
SHA-256, record size), planned position count and prior/post slot-inventory
digests. No paths, executable data, arbitrary messages or policy inputs. SHA-256
is unkeyed local integrity, not authentication: the trusted launch must pin the
binding independently through a separately authenticated LaunchBinding and
expected digest.

Trust boundary: a trusted serialized local coordinator supplies dedicated real
local directories (slots, claims, samples, events) and a live authenticated
launch. Validation rejects links/reparse points, hard-linked/sparse/non-regular
entries, extras, malformed names, unsafe directories and existing target or
wrong-scope stream evidence. It does not promise safety against hostile
directory deletion or replacement after validation (TOCTOU), cross-host locking
or concurrent different-slot reservations from stale inventory.

Charges and failure retention: the owner's local allowance charges the 75 B slot
record through the existing package-private reservation path and is discarded,
never returned; the observer creates one fresh AttemptAllowance, mirrors that
single 75 B slot charge once through _begin_reservation (no second physical
slot), and charges the claim bytes as supervisor framing before its exclusive
write. Slot and claim each count once against the same 65,536 B supervisor
framing allowance. Failed transfers refund nothing: a torn or complete slot,
claim, stream or stream prefix stays on disk and blocks retry/replay until
external reconciliation and independent disposition. Bytes that look complete
after a failed write/fsync/close are not authority; only a returned
ObserverAuthority is success. Slot inventory is evidence only and confers no
authority; reconciliation/release of prior complete-looking slots, recovery
review, writer integration and common-report accounting remain external duties.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import struct
from dataclasses import dataclass, field
from pathlib import Path

from .attribution_events import journal_name
from .attribution_quota import (
    ACTION_POSITION_EVENT_SLOTS,
    ACTION_POSITION_SAMPLE_SLOTS,
    ATTEMPT_EVENT_SLOTS,
    ATTEMPT_SAMPLE_SLOTS,
    MAX_ACTION_ATTEMPTS,
    MAX_ATTEMPTS,
    MAX_EVENT_BYTES,
    MAX_POSITIONS,
    MAX_REFERENCE_ATTEMPTS,
    MAX_SAMPLE_BYTES,
    RECORD_BYTES as SLOT_RECORD_BYTES,
    AttemptAllowance,
    AttemptReservation,
    PriorCharges,
    QuotaError,
    RemainingSuffix,
    check_pre_reservation_capacity,
    inventory_slots,
    reserve_attempt,
)
from .attribution_sample_stream import sample_stream_name

__all__ = (
    "HANDOFF_BYTES",
    "HANDOFF_MAGIC",
    "HandoffBinding",
    "LaunchBinding",
    "ObserverAuthority",
    "claim_observer_handoff",
    "reserve_observer_handoff",
)

HANDOFF_MAGIC = b"PRISMHF1"
_HANDOFF_STRUCT = struct.Struct("!8sBHBH32s32s32s32s")
_HANDOFF_BODY_BYTES = _HANDOFF_STRUCT.size
HANDOFF_BYTES = _HANDOFF_BODY_BYTES + 32
if HANDOFF_BYTES > 512 or _HANDOFF_BODY_BYTES != 142:
    raise RuntimeError("handoff record size invariant failed")

_KIND_CODE = {"reference": 1, "action": 2}
_CODE_KIND = {1: "reference", 2: "action"}
_KIND_LIMITS = {"reference": MAX_REFERENCE_ATTEMPTS, "action": MAX_ACTION_ATTEMPTS}
_CLAIM_NAME = re.compile(r"^(reference|action)-([0-9]{3})\.claim$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_PATH_TYPE = type(Path("."))
_O_BINARY = getattr(os, "O_BINARY", 0)
_REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_SPARSE = getattr(stat, "FILE_ATTRIBUTE_SPARSE_FILE", 0x200)
_MAX_SAMPLE_STREAM_BYTES = (
    ATTEMPT_SAMPLE_SLOTS + MAX_POSITIONS * ACTION_POSITION_SAMPLE_SLOTS
) * MAX_SAMPLE_BYTES
_MAX_EVENT_STREAM_BYTES = (
    ATTEMPT_EVENT_SLOTS + MAX_POSITIONS * ACTION_POSITION_EVENT_SLOTS
) * MAX_EVENT_BYTES


def _builtin_int(value: object, what: str, minimum: int, maximum: int | None) -> int:
    if type(value) is not int:
        raise TypeError(f"{what} must be a built-in int")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{what} is out of range")
    return value


def _kind(value: object) -> str:
    if type(value) is not str:
        raise TypeError("kind must be a built-in str")
    if value not in _KIND_CODE:
        raise ValueError("kind must be reference or action")
    return value


def _hex64(value: object, what: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{what} must be a built-in str")
    if not _HEX64.fullmatch(value):
        raise ValueError(f"{what} must be lowercase 64-hex")
    return value


def _is_linklike(st: os.stat_result | object) -> bool:
    return stat.S_ISLNK(st.st_mode) or bool(
        getattr(st, "st_file_attributes", 0) & _REPARSE
    )


def _validate_directory(directory: object) -> Path:
    if type(directory) is not _PATH_TYPE:
        raise ValueError("directory must be an exact pathlib.Path")
    if not directory.is_absolute():
        raise ValueError("directory must be absolute")
    if "\x00" in str(directory):
        raise ValueError("directory contains NUL")
    parts = directory.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError("directory must not contain traversal")
    current = Path(parts[0])
    chain = [current]
    for part in parts[1:]:
        current = current / part
        chain.append(current)
    for item in chain:
        try:
            st = os.lstat(item)
        except FileNotFoundError:
            raise QuotaError("directory_missing") from None
        if _is_linklike(st):
            raise QuotaError("directory_link")
        if not stat.S_ISDIR(st.st_mode):
            raise QuotaError("directory_not_directory")
    return directory


def _slot_name(kind: str, ordinal: int) -> str:
    return f"{kind}-{ordinal:03d}.slot"


def _claim_name(kind: str, ordinal: int) -> str:
    return f"{kind}-{ordinal:03d}.claim"


def _encode_body(
    kind: str,
    ordinal: int,
    planned_positions: int,
    record_bytes: int,
    manifest_sha256: str,
    record_sha256: str,
    prior_inventory_digest: str,
    post_inventory_digest: str,
) -> bytes:
    return _HANDOFF_STRUCT.pack(
        HANDOFF_MAGIC,
        _KIND_CODE[kind],
        ordinal,
        planned_positions,
        record_bytes,
        bytes.fromhex(manifest_sha256),
        bytes.fromhex(record_sha256),
        bytes.fromhex(prior_inventory_digest),
        bytes.fromhex(post_inventory_digest),
    )


@dataclass(frozen=True, slots=True)
class HandoffBinding:
    """Immutable canonical launch handoff binding and its SHA-256 digest."""

    kind: str
    ordinal: int
    planned_positions: int
    manifest_sha256: str
    name: str
    record_sha256: str
    record_bytes: int
    prior_inventory_digest: str
    post_inventory_digest: str
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        kind = _kind(self.kind)
        ordinal = _builtin_int(
            self.ordinal, "ordinal", 0, _KIND_LIMITS[kind] - 1
        )
        planned = _builtin_int(
            self.planned_positions, "planned_positions", 0, MAX_POSITIONS
        )
        record_bytes = _builtin_int(
            self.record_bytes, "record_bytes", 0, SLOT_RECORD_BYTES
        )
        if record_bytes != SLOT_RECORD_BYTES:
            raise ValueError("record_bytes must equal the slot record size")
        if type(self.name) is not str:
            raise TypeError("name must be a built-in str")
        if self.name != _slot_name(kind, ordinal):
            raise ValueError("name must match kind and ordinal")
        manifest = _hex64(self.manifest_sha256, "manifest_sha256")
        record_sha = _hex64(self.record_sha256, "record_sha256")
        prior = _hex64(self.prior_inventory_digest, "prior_inventory_digest")
        post = _hex64(self.post_inventory_digest, "post_inventory_digest")
        body = _encode_body(
            kind, ordinal, planned, record_bytes, manifest, record_sha, prior, post
        )
        object.__setattr__(self, "digest", hashlib.sha256(body).hexdigest())

    def to_bytes(self) -> bytes:
        body = _encode_body(
            self.kind,
            self.ordinal,
            self.planned_positions,
            self.record_bytes,
            self.manifest_sha256,
            self.record_sha256,
            self.prior_inventory_digest,
            self.post_inventory_digest,
        )
        return body + bytes.fromhex(self.digest)


@dataclass(frozen=True, slots=True)
class LaunchBinding:
    """Separately authenticated launch scope; no paths, data or policy inputs."""

    kind: str
    ordinal: int
    planned_positions: int
    manifest_sha256: str

    def __post_init__(self) -> None:
        kind = _kind(self.kind)
        _builtin_int(self.ordinal, "ordinal", 0, _KIND_LIMITS[kind] - 1)
        _builtin_int(
            self.planned_positions, "planned_positions", 0, MAX_POSITIONS
        )
        _hex64(self.manifest_sha256, "manifest_sha256")


@dataclass(frozen=True, slots=True)
class ObserverAuthority:
    """Matching reservation and one fresh charged allowance for the observer."""

    reservation: AttemptReservation
    allowance: AttemptAllowance

    def __post_init__(self) -> None:
        if type(self.reservation) is not AttemptReservation:
            raise TypeError("reservation must be an exact AttemptReservation")
        if type(self.allowance) is not AttemptAllowance:
            raise TypeError("allowance must be an exact AttemptAllowance")
        if self.allowance.kind != self.reservation.kind:
            raise QuotaError("allowance_kind_mismatch")


def _parse_handoff(raw: bytes) -> HandoffBinding:
    if type(raw) is not bytes:
        raise TypeError("handoff_bytes must be built-in bytes")
    if len(raw) != HANDOFF_BYTES:
        raise QuotaError("handoff_size")
    body = raw[:_HANDOFF_BODY_BYTES]
    trailer = raw[_HANDOFF_BODY_BYTES:]
    if hashlib.sha256(body).digest() != trailer:
        raise QuotaError("handoff_digest")
    (
        magic,
        kind_code,
        ordinal,
        planned,
        record_bytes,
        manifest,
        record_sha,
        prior,
        post,
    ) = _HANDOFF_STRUCT.unpack(body)
    if magic != HANDOFF_MAGIC:
        raise QuotaError("handoff_invalid")
    kind = _CODE_KIND.get(kind_code)
    if kind is None:
        raise QuotaError("handoff_invalid")
    if (
        ordinal >= _KIND_LIMITS[kind]
        or planned > MAX_POSITIONS
        or record_bytes != SLOT_RECORD_BYTES
    ):
        raise QuotaError("handoff_invalid")
    binding = HandoffBinding(
        kind=kind,
        ordinal=ordinal,
        planned_positions=planned,
        manifest_sha256=manifest.hex(),
        name=_slot_name(kind, ordinal),
        record_sha256=record_sha.hex(),
        record_bytes=record_bytes,
        prior_inventory_digest=prior.hex(),
        post_inventory_digest=post.hex(),
    )
    if binding.to_bytes() != raw or binding.digest != trailer.hex():
        raise QuotaError("handoff_invalid")
    return binding


def _decode_handoff(raw: bytes, expected_digest: str) -> HandoffBinding:
    binding = _parse_handoff(raw)
    if binding.digest != expected_digest:
        raise QuotaError("handoff_digest_mismatch")
    return binding


def _entry_metadata(path: Path, max_bytes: int, classification: str) -> int:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise QuotaError(classification) from None
    if _is_linklike(st):
        raise QuotaError("link_or_reparse")
    if not stat.S_ISREG(st.st_mode):
        raise QuotaError("non_regular_entry")
    if st.st_nlink != 1:
        raise QuotaError("multiply_linked_entry")
    if getattr(st, "st_file_attributes", 0) & _SPARSE:
        raise QuotaError("sparse_entry")
    if type(st.st_size) is not int or st.st_size < 0 or st.st_size > max_bytes:
        raise QuotaError(classification)
    return st.st_size


def _scan_claims(root: Path, target_name: str, inventory: object) -> None:
    names: list[str] = []
    with os.scandir(root) as entries:
        for entry in entries:
            names.append(entry.name)
            if len(names) > MAX_ATTEMPTS:
                raise QuotaError("directory_file_bound")
    for name in names:
        match = _CLAIM_NAME.fullmatch(name)
        if match is None:
            raise QuotaError("unexpected_entry")
        kind = match.group(1)
        ordinal = int(match.group(2))
        if ordinal >= _KIND_LIMITS[kind] or name != _claim_name(kind, ordinal):
            raise QuotaError("unexpected_entry")
        if name == target_name:
            raise QuotaError("claim_exists")
        path = root / name
        size = _entry_metadata(path, HANDOFF_BYTES, "malformed_claim")
        if size != HANDOFF_BYTES:
            raise QuotaError("malformed_claim")
        try:
            raw = _read_bounded(path, HANDOFF_BYTES)
            retained = _parse_handoff(raw)
        except QuotaError:
            raise QuotaError("malformed_claim") from None
        if retained.kind != kind or retained.ordinal != ordinal:
            raise QuotaError("claim_mismatch")
        matches = [
            entry
            for entry in inventory.entries
            if entry.kind == kind and entry.ordinal == ordinal
        ]
        if len(matches) != 1:
            raise QuotaError("claim_unreserved")
        slot = matches[0]
        if (
            slot.name != _slot_name(kind, ordinal)
            or slot.state != "complete"
            or slot.size != SLOT_RECORD_BYTES
            or slot.manifest_sha256 != retained.manifest_sha256
            or slot.file_sha256 != retained.record_sha256
            or slot.consumed is not True
        ):
            raise QuotaError("claim_mismatch")


def _scan_absent(
    root: Path,
    target_name: str,
    max_bytes: int,
    target_classification: str,
) -> None:
    names: list[str] = []
    with os.scandir(root) as entries:
        for entry in entries:
            names.append(entry.name)
            if len(names) > MAX_ATTEMPTS:
                raise QuotaError("directory_file_bound")
    for name in names:
        _entry_metadata(root / name, max_bytes, "oversized_or_invalid_entry")
        if name == target_name:
            raise QuotaError(target_classification)
        raise QuotaError("wrong_scope_evidence")


def _read_bounded(path: Path, size: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | _O_BINARY)
    failure: BaseException | None = None
    try:
        chunks: list[bytes] = []
        remaining = size
        while remaining:
            chunk = os.read(fd, remaining)
            if type(chunk) is not bytes or not chunk or len(chunk) > remaining:
                raise QuotaError("claim_unverified")
            chunks.append(chunk)
            remaining -= len(chunk)
        extra = os.read(fd, 1)
        if type(extra) is not bytes or extra:
            raise QuotaError("claim_unverified")
        return b"".join(chunks)
    except BaseException as exc:
        failure = exc
        raise
    finally:
        try:
            os.close(fd)
        except BaseException:
            if failure is None:
                raise


def _claim_readback(path: Path, data: bytes) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise QuotaError("claim_unverified") from None
    if (
        _is_linklike(st)
        or not stat.S_ISREG(st.st_mode)
        or st.st_nlink != 1
        or bool(getattr(st, "st_file_attributes", 0) & _SPARSE)
        or type(st.st_size) is not int
        or st.st_size != len(data)
    ):
        raise QuotaError("claim_unverified")
    if _read_bounded(path, len(data)) != data:
        raise QuotaError("claim_unverified")


def _write_new_claim(path: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError as exc:
        raise QuotaError("claim_exists") from exc
    failure: BaseException | None = None
    try:
        view = memoryview(data)
        offset = 0
        while offset < len(data):
            written = os.write(fd, view[offset:])
            if (
                type(written) is not int
                or written <= 0
                or written > len(data) - offset
            ):
                raise QuotaError("claim_write_incomplete")
            offset += written
        st = os.fstat(fd)
        if type(st.st_size) is not int or st.st_size != len(data):
            raise QuotaError("claim_write_incomplete")
        os.fsync(fd)
    except BaseException as exc:
        failure = exc
        raise
    finally:
        try:
            os.close(fd)
        except BaseException:
            if failure is None:
                raise
    _claim_readback(path, data)


def _verify_post_inventory(
    prior: object,
    post: object,
    kind: str,
    ordinal: int,
    manifest_sha256: str,
    record_sha256: str,
) -> None:
    if post.requires_disposition or post.digest == prior.digest:
        raise QuotaError("inventory_unverified")
    expected_reference = prior.reference_count + (1 if kind == "reference" else 0)
    expected_action = prior.action_count + (1 if kind == "action" else 0)
    if (
        post.reference_count != expected_reference
        or post.action_count != expected_action
        or post.total_count != prior.total_count + 1
        or post.next_ordinal(kind) != ordinal + 1
        or post.actual_bytes != prior.actual_bytes + SLOT_RECORD_BYTES
        or post.reserved_bytes != prior.reserved_bytes + SLOT_RECORD_BYTES
    ):
        raise QuotaError("inventory_unverified")
    prior_map = {(entry.kind, entry.ordinal): entry for entry in prior.entries}
    post_map = {(entry.kind, entry.ordinal): entry for entry in post.entries}
    if len(post_map) != len(prior_map) + 1:
        raise QuotaError("inventory_unverified")
    for key, entry in prior_map.items():
        if post_map.get(key) != entry:
            raise QuotaError("inventory_unverified")
    new_entry = post_map.get((kind, ordinal))
    if (
        new_entry is None
        or new_entry.name != _slot_name(kind, ordinal)
        or new_entry.kind != kind
        or new_entry.ordinal != ordinal
        or new_entry.size != SLOT_RECORD_BYTES
        or new_entry.state != "complete"
        or new_entry.manifest_sha256 != manifest_sha256
        or new_entry.file_sha256 != record_sha256
        or new_entry.consumed is not True
        or set(post_map) - set(prior_map) != {(kind, ordinal)}
    ):
        raise QuotaError("inventory_unverified")


def reserve_observer_handoff(
    slot_directory: object,
    *,
    prior: object,
    suffix: object,
    remaining_common_report_bytes: object,
    kind: object,
    ordinal: object,
    planned_positions: object,
    manifest_sha256: object,
    expected_inventory_digest: object,
) -> HandoffBinding:
    """Verify capacity, reserve one slot, verify inventory and return binding.

    reserve_observer_handoff must be called by the trusted serialized owner
    before launching the observer. No live allowance or writer is returned; any
    reservation failure propagates and never yields a binding.
    """
    checked_kind = _kind(kind)
    checked_ordinal = _builtin_int(
        ordinal, "ordinal", 0, _KIND_LIMITS[checked_kind] - 1
    )
    checked_positions = _builtin_int(
        planned_positions, "planned_positions", 0, MAX_POSITIONS
    )
    checked_manifest = _hex64(manifest_sha256, "manifest_sha256")
    checked_expected = _hex64(expected_inventory_digest, "expected_inventory_digest")
    if type(prior) is not PriorCharges:
        raise TypeError("prior must be an exact PriorCharges")
    if type(suffix) is not RemainingSuffix:
        raise TypeError("suffix must be an exact RemainingSuffix")
    check_pre_reservation_capacity(
        prior, suffix, remaining_common_report_bytes=remaining_common_report_bytes
    )
    inventory = inventory_slots(slot_directory)
    if inventory.requires_disposition:
        raise QuotaError("pending_disposition")
    if inventory.digest != checked_expected:
        raise QuotaError("stale_inventory")
    if (
        prior.consumed_reference_attempts != inventory.reference_count
        or prior.consumed_action_attempts != inventory.action_count
    ):
        raise QuotaError("inconsistent_prior_inventory")
    if inventory.next_ordinal(checked_kind) != checked_ordinal:
        raise QuotaError("ordinal_conflict")
    remaining_attempts = (
        suffix.reference_attempts
        if checked_kind == "reference"
        else suffix.action_attempts
    )
    remaining_positions = (
        suffix.reference_positions
        if checked_kind == "reference"
        else suffix.action_positions
    )
    if remaining_attempts < 1:
        raise QuotaError("insufficient_suffix")
    if remaining_positions < checked_positions:
        raise QuotaError("insufficient_positions")
    local_allowance = AttemptAllowance(checked_kind, checked_positions)
    reservation = reserve_attempt(
        slot_directory,
        kind=checked_kind,
        ordinal=checked_ordinal,
        manifest_sha256=checked_manifest,
        expected_inventory_digest=checked_expected,
        allowance=local_allowance,
    )
    if (
        type(reservation) is not AttemptReservation
        or reservation.kind != checked_kind
        or reservation.ordinal != checked_ordinal
        or reservation.name != _slot_name(checked_kind, checked_ordinal)
        or reservation.manifest_sha256 != checked_manifest
        or reservation.prior_inventory_digest != checked_expected
        or reservation.record_bytes != SLOT_RECORD_BYTES
    ):
        raise QuotaError("reservation_unverified")
    post = inventory_slots(slot_directory)
    _verify_post_inventory(
        inventory,
        post,
        checked_kind,
        checked_ordinal,
        checked_manifest,
        reservation.record_sha256,
    )
    return HandoffBinding(
        kind=checked_kind,
        ordinal=checked_ordinal,
        planned_positions=checked_positions,
        manifest_sha256=checked_manifest,
        name=reservation.name,
        record_sha256=reservation.record_sha256,
        record_bytes=reservation.record_bytes,
        prior_inventory_digest=reservation.prior_inventory_digest,
        post_inventory_digest=post.digest,
    )


def claim_observer_handoff(
    handoff_bytes: object,
    *,
    expected_digest: object,
    launch_binding: object,
    slot_directory: object,
    claims_directory: object,
    samples_directory: object,
    events_directory: object,
) -> ObserverAuthority:
    """Verify the handoff and claim single-use observer authority exactly once.

    Charges the 75 B slot record once and the claim framing before the exclusive
    claim write. Any failure retains created bytes and returns no authority.
    """
    if type(handoff_bytes) is not bytes:
        raise TypeError("handoff_bytes must be built-in bytes")
    expected = _hex64(expected_digest, "expected_digest")
    if type(launch_binding) is not LaunchBinding:
        raise TypeError("launch_binding must be an exact LaunchBinding")
    binding = _decode_handoff(handoff_bytes, expected)
    if (
        launch_binding.kind != binding.kind
        or launch_binding.ordinal != binding.ordinal
        or launch_binding.planned_positions != binding.planned_positions
        or launch_binding.manifest_sha256 != binding.manifest_sha256
    ):
        raise QuotaError("launch_scope_mismatch")
    slot_root = _validate_directory(slot_directory)
    claims_root = _validate_directory(claims_directory)
    samples_root = _validate_directory(samples_directory)
    events_root = _validate_directory(events_directory)
    normalized = [
        os.path.normcase(os.path.normpath(str(root)))
        for root in (slot_root, claims_root, samples_root, events_root)
    ]
    if len(set(normalized)) != 4:
        raise QuotaError("directory_alias")
    roots = (slot_root, claims_root, samples_root, events_root)
    for index, first in enumerate(roots):
        for second in roots[index + 1 :]:
            try:
                same = os.path.samefile(first, second)
            except OSError:
                raise QuotaError("directory_unverified") from None
            if same:
                raise QuotaError("directory_alias")
    inventory = inventory_slots(slot_root)
    if inventory.requires_disposition:
        raise QuotaError("pending_disposition")
    if inventory.digest != binding.post_inventory_digest:
        raise QuotaError("stale_inventory")
    if inventory.next_ordinal(binding.kind) != binding.ordinal + 1:
        raise QuotaError("slot_not_latest")
    if any(
        entry.kind == binding.kind and entry.ordinal > binding.ordinal
        for entry in inventory.entries
    ):
        raise QuotaError("slot_not_latest")
    matches = [
        entry
        for entry in inventory.entries
        if entry.kind == binding.kind and entry.ordinal == binding.ordinal
    ]
    if len(matches) != 1:
        raise QuotaError("slot_missing")
    entry = matches[0]
    if (
        entry.name != binding.name
        or entry.state != "complete"
        or entry.size != SLOT_RECORD_BYTES
        or entry.manifest_sha256 != binding.manifest_sha256
        or entry.file_sha256 != binding.record_sha256
        or entry.consumed is not True
    ):
        raise QuotaError("slot_mismatch")
    sample_name = sample_stream_name(binding.kind, binding.ordinal)
    event_name = journal_name(binding.kind, binding.ordinal)
    _scan_absent(samples_root, sample_name, _MAX_SAMPLE_STREAM_BYTES, "sample_exists")
    _scan_absent(events_root, event_name, _MAX_EVENT_STREAM_BYTES, "event_exists")
    claim_name = _claim_name(binding.kind, binding.ordinal)
    _scan_claims(claims_root, claim_name, inventory)
    allowance = AttemptAllowance(binding.kind, binding.planned_positions)
    allowance._begin_reservation()
    allowance.charge_supervisor_framing(len(handoff_bytes))
    _write_new_claim(claims_root / claim_name, handoff_bytes)
    reservation = AttemptReservation(
        kind=binding.kind,
        ordinal=binding.ordinal,
        name=binding.name,
        manifest_sha256=binding.manifest_sha256,
        prior_inventory_digest=binding.prior_inventory_digest,
        record_sha256=binding.record_sha256,
        record_bytes=binding.record_bytes,
    )
    return ObserverAuthority(reservation=reservation, allowance=allowance)
