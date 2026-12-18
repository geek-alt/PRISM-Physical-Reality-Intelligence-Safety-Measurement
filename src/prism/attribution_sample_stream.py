"""PRISM-TASK-0048 bounded resource sample stream.

Standard-library-only append-only stream of canonical 0047 resource sample frames
and read-only cold inspection. One deterministic exclusive file per attempt in a
trusted local dedicated real directory: ``<kind>-<ordinal:03d>.samples``.

Format: the concatenation of unmodified 0047 frames in sequence order 1..N, with
no stream header, trailer, staging, copies, resume or overwrite. Each frame is
self-framed (magic, version, explicit length, identity, previous frame trailer
SHA-256, trailer SHA-256) and validated by the 0047 codec; this module adds only
cross-frame binding, sequence/chain and shared-interval ordering checks
(each new collection interval must start at or after the previous interval ends).

Trust and ownership: the caller must be a single serialized trusted owner using
a local NTFS dedicated directory. Writer construction requires an exact verified
0040D ``AttemptReservation`` and the same charged ``AttemptAllowance``
(reservation charge present) whose kind matches the reservation; validation
cannot re-read the separate slot directory, so obtaining that reservation via
``reserve_attempt`` and the combined capacity check remains the caller's duty;
quota exposes no reservation identity, so exact reservation/allowance pairing
beyond those public usage fields is likewise the trusted caller's duty.
All operations here are blocking filesystem calls (including fsync) and belong on
the observer/writer path, never on the future watchdog deadline thread.

Cold inspection: ``inspect_sample_stream`` needs only the trusted attempt binding
reservation and planned position count; it derives sample-slot and byte bounds
from the public quota rules via a fresh uncharged ``AttemptAllowance``, so it
still works after live allowance loss. It streams one frame at a time in bounded
memory (no whole-file load or decoded-record list), revalidating each record,
continuity, scope and ordering. It reports empty, intact prefix or torn final
frame, complete/partial counts and bytes, charged slots/bytes and the last
verified digest. The 0047 v1 schema maximum frame is 1,703 bytes (the 4,096 B
sample allowance is a separate envelope), and a torn final frame is charged its
valid length header when visible v1 framing, binding, null/classification
relationships, payload length feasibility and any visible digest prefix are
consistent; otherwise it is conservatively charged the full 4,096 B. Complete
bodies with only a partial digest are validated through the 0047 decoder using a
computed expected digest for validation only (never reported complete). Optional
``expected_count`` and ``expected_final_sha256`` must be supplied together; they
anchor a complete stream and reject clean-boundary truncation. Unanchored EOF
never proves success.

Limitations: inspection charges are computed from visible bytes and are not
reconciled with retained allowance usage; retained-charge reconciliation is a
separate duty. SHA-256 is unkeyed local integrity, not authentication. A
complete-looking frame after a failed fsync is not durable acknowledgement: only
the writer's returned frame is an acknowledgement and failed writers stay
poisoned. An empty file does not prove whether a zero-byte write was attempted,
and inspection confers no durability, release, recovery or retry authority.
TOCTOU between lstat and open is not hardened against a hostile concurrent
filesystem mutator.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import stat
import struct
import threading
from dataclasses import dataclass
from pathlib import Path

from .attribution_quota import (
    ACTION_POSITION_SAMPLE_SLOTS,
    ATTEMPT_SAMPLE_SLOTS,
    MAX_ACTION_ATTEMPTS,
    MAX_ATTEMPTS,
    MAX_POSITIONS,
    MAX_REFERENCE_ATTEMPTS,
    MAX_SAMPLE_BYTES,
    RECORD_BYTES as SLOT_RECORD_BYTES,
    AttemptAllowance,
    AttemptReservation,
    QuotaError,
)
from .attribution_sample import (
    FORMAT_VERSION,
    ResourceSample,
    decode_sample,
    encode_sample,
)

__all__ = (
    "SampleFrame",
    "SampleStreamInventory",
    "SampleStreamWriter",
    "inspect_sample_stream",
    "sample_stream_name",
)

_FRAME_MAGIC = b"PRISMREC"
_FRAME_VERSION = FORMAT_VERSION
_FRAME_FIXED_BYTES = 175
# Documented 0047 v1 maximum encoded record (see attribution_sample); the 4,096
# byte quota envelope is larger than the schema ceiling.
_FRAME_MAX_BYTES = 1_703
_KIND_CODE = {"reference": 1, "action": 2}
_KIND_LIMITS = {"reference": MAX_REFERENCE_ATTEMPTS, "action": MAX_ACTION_ATTEMPTS}
_ZERO_DIGEST = b"\x00" * 32
_MAX_STREAM_FRAMES = ATTEMPT_SAMPLE_SLOTS + MAX_POSITIONS * ACTION_POSITION_SAMPLE_SLOTS
_MAX_STREAM_BYTES = _MAX_STREAM_FRAMES * MAX_SAMPLE_BYTES
_SAMPLE_NAME = re.compile(r"^(reference|action)-([0-9]{3})\.samples$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_PATH_TYPE = type(Path("."))
_O_BINARY = getattr(os, "O_BINARY", 0)
_REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_SPARSE = getattr(stat, "FILE_ATTRIBUTE_SPARSE_FILE", 0x200)
_UNSET = object()


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #


def _builtin_int(value: object, what: str, minimum: int, maximum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{what} must be a built-in int")
    if value < minimum or value > maximum:
        raise ValueError(f"{what} is out of range")
    return value


def _kind(value: object) -> str:
    if type(value) is not str:
        raise TypeError("kind must be a built-in str")
    if value not in ("reference", "action"):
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


def _sample_name(kind: str, ordinal: int) -> str:
    return f"{kind}-{ordinal:03d}.samples"


def sample_stream_name(kind: object, ordinal: object) -> str:
    """Deterministic sample stream filename for one attempt scope."""
    checked_kind = _kind(kind)
    checked_ordinal = _builtin_int(
        ordinal, "ordinal", 0, _KIND_LIMITS[checked_kind] - 1
    )
    return _sample_name(checked_kind, checked_ordinal)


def _validate_reservation(reservation: object) -> tuple[str, int, str, str]:
    if type(reservation) is not AttemptReservation:
        raise TypeError("reservation must be an exact AttemptReservation")
    kind = _kind(reservation.kind)
    ordinal = _builtin_int(
        reservation.ordinal, "reservation.ordinal", 0, _KIND_LIMITS[kind] - 1
    )
    manifest = _hex64(reservation.manifest_sha256, "reservation.manifest_sha256")
    record_sha = _hex64(reservation.record_sha256, "reservation.record_sha256")
    _hex64(reservation.prior_inventory_digest, "reservation.prior_inventory_digest")
    if (
        type(reservation.name) is not str
        or reservation.name != f"{kind}-{ordinal:03d}.slot"
    ):
        raise QuotaError("reservation_invalid")
    if (
        type(reservation.record_bytes) is not int
        or reservation.record_bytes != SLOT_RECORD_BYTES
    ):
        raise QuotaError("reservation_invalid")
    return kind, ordinal, manifest, record_sha


def _require_reserved_allowance(allowance: AttemptAllowance) -> None:
    usage = allowance.usage()
    if (
        usage.kind != allowance.kind
        or usage.reservation_attempted is not True
        or usage.supervisor_framing_used < SLOT_RECORD_BYTES
    ):
        raise QuotaError("allowance_unreserved")


def _entry_size(path: Path, max_bytes: int) -> int:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise QuotaError("stream_missing") from None
    if _is_linklike(st):
        raise QuotaError("link_or_reparse")
    if not stat.S_ISREG(st.st_mode):
        raise QuotaError("non_regular_entry")
    if st.st_nlink != 1:
        raise QuotaError("multiply_linked_entry")
    if getattr(st, "st_file_attributes", 0) & _SPARSE:
        raise QuotaError("sparse_entry")
    if type(st.st_size) is not int or st.st_size < 0 or st.st_size > max_bytes:
        raise QuotaError("stream_oversized")
    return st.st_size


def _scan_directory(root: Path, target_name: str, target_max_bytes: int) -> None:
    names: list[str] = []
    with os.scandir(root) as entries:
        for entry in entries:
            names.append(entry.name)
            if len(names) > MAX_ATTEMPTS:
                raise QuotaError("directory_file_bound")
    for name in names:
        match = _SAMPLE_NAME.fullmatch(name)
        if match is None:
            raise QuotaError("unexpected_entry")
        kind = match.group(1)
        ordinal = int(match.group(2))
        if ordinal >= _KIND_LIMITS[kind]:
            raise QuotaError("unexpected_entry")
        limit = target_max_bytes if name == target_name else _MAX_STREAM_BYTES
        _entry_size(root / name, limit)


# --------------------------------------------------------------------------- #
# Writer
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class SampleFrame:
    """Acknowledgement returned only after exact write, size check and fsync."""

    sequence: int
    encoded_bytes: int
    sha256: str
    previous_sha256: str | None


class SampleStreamWriter:
    """Single-use serialized owner of one exclusively created sample stream."""

    __slots__ = (
        "_root",
        "_name",
        "_path",
        "_kind",
        "_ordinal",
        "_manifest",
        "_slot_sha",
        "_allowance",
        "_fd",
        "_owner_thread",
        "_busy",
        "_poisoned",
        "_closed",
        "_count",
        "_size",
        "_head",
        "_last_end",
    )

    def __init__(
        self,
        directory: object,
        reservation: object,
        allowance: object,
    ) -> None:
        root = _validate_directory(directory)
        kind, ordinal, manifest, slot_sha = _validate_reservation(reservation)
        if type(allowance) is not AttemptAllowance:
            raise TypeError("allowance must be an exact AttemptAllowance")
        if allowance.kind != kind:
            raise QuotaError("allowance_kind_mismatch")
        _require_reserved_allowance(allowance)
        name = _sample_name(kind, ordinal)
        target_max = min(
            allowance.sample_limit * MAX_SAMPLE_BYTES,
            allowance.sample_byte_limit,
        )
        _scan_directory(root, name, target_max)
        path = root / name
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY
        self._root = root
        self._name = name
        self._path = path
        self._kind = kind
        self._ordinal = ordinal
        self._manifest = manifest
        self._slot_sha = slot_sha
        self._allowance = allowance
        self._fd: int | None = None
        self._owner_thread = threading.get_ident()
        self._busy = False
        self._poisoned = False
        self._closed = False
        self._count = 0
        self._size = 0
        self._head: str | None = None
        self._last_end: float | None = None
        try:
            fd = os.open(path, flags, 0o600)
        except FileExistsError as exc:
            raise QuotaError("stream_exists") from exc
        try:
            self._fd = fd
        except BaseException:
            try:
                os.close(fd)
            except BaseException:
                pass
            raise

    @property
    def name(self) -> str:
        return self._name

    @property
    def kind(self) -> str:
        return self._kind

    @property
    def ordinal(self) -> int:
        return self._ordinal

    @property
    def manifest_sha256(self) -> str:
        return self._manifest

    @property
    def slot_sha256(self) -> str:
        return self._slot_sha

    @property
    def poisoned(self) -> bool:
        return self._poisoned

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def next_sequence(self) -> int:
        return self._count + 1

    @property
    def head(self) -> str | None:
        return self._head

    def __enter__(self) -> "SampleStreamWriter":
        if self._closed or self._poisoned:
            raise QuotaError("stream_closed")
        if threading.get_ident() != self._owner_thread:
            raise QuotaError("stream_wrong_thread")
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        if exc_type is None:
            self.close()
        else:
            try:
                self.close()
            except BaseException as close_exc:
                if isinstance(exc, BaseException):
                    try:
                        exc.add_note(
                            f"sample stream close failed: {type(close_exc).__name__}"
                        )
                    except BaseException:
                        pass
        return False

    def append(self, sample: object) -> SampleFrame:
        """Charge, write exactly, fsync and only then acknowledge one frame."""
        if self._poisoned:
            raise QuotaError("stream_poisoned")
        if self._closed:
            raise QuotaError("stream_closed")
        if threading.get_ident() != self._owner_thread:
            raise QuotaError("stream_wrong_thread")
        if self._busy:
            raise QuotaError("stream_reentry")
        self._busy = True
        try:
            if type(sample) is not ResourceSample:
                raise TypeError("sample must be an exact ResourceSample")
            raw = encode_sample(sample)
            if sample.kind != self._kind:
                raise QuotaError("kind_mismatch")
            if sample.ordinal != self._ordinal:
                raise QuotaError("ordinal_mismatch")
            if sample.manifest_sha256 != self._manifest:
                raise QuotaError("manifest_mismatch")
            if sample.slot_sha256 != self._slot_sha:
                raise QuotaError("slot_mismatch")
            expected_sequence = self._count + 1
            if sample.sequence != expected_sequence:
                raise QuotaError("sequence_mismatch")
            if sample.previous_sha256 != self._head:
                raise QuotaError("chain_mismatch")
            if self._last_end is not None and sample.collection_start < self._last_end:
                raise QuotaError("time_regression")
            previous = self._head
            digest = raw[-32:].hex()
            try:
                self._allowance.charge_sample(len(raw))
                self._write_all(raw, expected_total=self._size + len(raw))
            except BaseException:
                self._poisoned = True
                raise
            self._count = expected_sequence
            self._size += len(raw)
            self._head = digest
            self._last_end = sample.collection_end
            return SampleFrame(
                sequence=expected_sequence,
                encoded_bytes=len(raw),
                sha256=digest,
                previous_sha256=previous,
            )
        finally:
            self._busy = False

    def _write_all(self, raw: bytes, *, expected_total: int) -> None:
        fd = self._fd
        if fd is None:
            raise QuotaError("stream_closed")
        view = memoryview(raw)
        offset = 0
        while offset < len(raw):
            written = os.write(fd, view[offset:])
            if (
                type(written) is not int
                or written <= 0
                or written > len(raw) - offset
            ):
                raise QuotaError("stream_write_incomplete")
            offset += written
        st = os.fstat(fd)
        if type(st.st_size) is not int or st.st_size != expected_total:
            raise QuotaError("stream_write_incomplete")
        os.fsync(fd)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        fd = self._fd
        self._fd = None
        if fd is None:
            return
        try:
            os.close(fd)
        except BaseException:
            self._poisoned = True
            raise


# --------------------------------------------------------------------------- #
# Read-only cold inspection
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class SampleStreamInventory:
    """Immutable read-only summary of one sample stream; no decoded record list."""

    kind: str
    ordinal: int
    name: str
    manifest_sha256: str
    slot_sha256: str
    positions: int
    size: int
    state: str
    complete_count: int
    complete_bytes: int
    partial_bytes: int
    torn_intended_bytes: int | None
    charged_slots: int
    charged_bytes: int
    last_verified_sha256: str | None


def _slice_matches(partial: bytes, offset: int, data: bytes) -> bool:
    end = min(len(partial), offset + len(data))
    if end <= offset:
        return True
    return partial[offset:end] == data[: end - offset]


def _valid_time_bytes(raw: bytes) -> float | None:
    if len(raw) != 8:
        return None
    value = struct.unpack(">d", raw)[0]
    if not math.isfinite(value) or value < 0.0:
        return None
    if value == 0.0 and math.copysign(1.0, value) < 0.0:
        return None
    return value


def _check_visible_uint(
    partial: bytes,
    offset: int,
    width: int,
    minimum: int,
    maximum: int,
) -> int | None:
    if len(partial) <= offset:
        return None
    visible = partial[offset : min(offset + width, len(partial))]
    prefix = int.from_bytes(visible, "big")
    lower = prefix << (8 * (width - len(visible)))
    if lower > maximum:
        raise QuotaError("partial_invalid")
    if len(visible) == width:
        if prefix < minimum or prefix > maximum:
            raise QuotaError("partial_invalid")
        return prefix
    return None


def _host_payload_bounds(
    partial: bytes, pos: int, sequence: int
) -> tuple[int, int, bool]:
    sequence_bytes = sequence.to_bytes(2, "big")
    if not _slice_matches(partial, pos, sequence_bytes):
        raise QuotaError("partial_invalid")
    if pos + 91 > len(partial):
        return 232, 460, False
    adapter_count = partial[pos + 90]
    if not 1 <= adapter_count <= 4:
        raise QuotaError("partial_invalid")
    length = 156 + 76 * adapter_count
    nvidia_count_offset = pos + 91 + 76 * adapter_count
    if nvidia_count_offset < len(partial) and partial[nvidia_count_offset] != 1:
        raise QuotaError("partial_invalid")
    return length, length, True


def _job_visible_header(
    partial: bytes, pos: int
) -> tuple[int | None, int | None, int | None]:
    status_code: int | None = None
    dropped: int | None = None
    count: int | None = None
    if len(partial) > pos:
        status_code = partial[pos]
        if status_code not in (1, 2, 3):
            raise QuotaError("partial_invalid")
    if len(partial) > pos + 1:
        dropped = partial[pos + 1]
        if dropped > 16:
            raise QuotaError("partial_invalid")
    if len(partial) > pos + 2:
        count = partial[pos + 2]
        if count > 16:
            raise QuotaError("partial_invalid")
        if dropped is not None and dropped > count:
            raise QuotaError("partial_invalid")
    active = _check_visible_uint(partial, pos + 3, 4, 0, 16)
    total = _check_visible_uint(partial, pos + 7, 4, 0, 0xFFFFFFFF)
    terminated = _check_visible_uint(partial, pos + 11, 4, 0, 0xFFFFFFFF)
    listed = _check_visible_uint(partial, pos + 15, 4, 0, 0xFFFFFFFF)
    _check_visible_uint(partial, pos + 19, 8, 0, 0xFFFFFFFFFFFFFFFF)
    _check_visible_uint(partial, pos + 27, 8, 1, 0x7FFFFFFFFFFFFFFF)
    if len(partial) > pos + 35 and not _slice_matches(
        partial, pos + 35, (0x2200).to_bytes(4, "big")
    ):
        raise QuotaError("partial_invalid")
    if active is not None and total is not None and total < active:
        raise QuotaError("partial_invalid")
    if total is not None and terminated is not None and terminated > total:
        raise QuotaError("partial_invalid")
    if count is not None and listed is not None and listed != count:
        raise QuotaError("partial_invalid")
    if (
        status_code is not None
        and dropped is not None
        and active is not None
        and listed is not None
    ):
        expected_status = 2 if dropped > 0 else 3 if active != listed else 1
        if status_code != expected_status:
            raise QuotaError("partial_invalid")
    return status_code, dropped, count


def _job_payload_bounds(
    partial: bytes, pos: int
) -> tuple[int, int, bool]:
    if pos >= len(partial):
        return 39, 519, False
    status_code, dropped, count = _job_visible_header(partial, pos)
    if count is None:
        return 39, 519, False
    if len(partial) < pos + 39:
        if count == 0:
            return 39, 39, True
        return 39 + count * 6, 39 + count * 30, False
    assert status_code is not None and dropped is not None
    member_total = 0
    disappeared = 0
    for index in range(count):
        current = pos + 39 + member_total
        if current >= len(partial):
            remaining = count - index
            return (
                39 + member_total + remaining * 6,
                39 + member_total + remaining * 30,
                False,
            )
        if current + 4 <= len(partial):
            if int.from_bytes(partial[current : current + 4], "big") == 0:
                raise QuotaError("partial_invalid")
        code: int | None = None
        flag: int | None = None
        if current + 4 < len(partial):
            code = partial[current + 4]
            if not 1 <= code <= 7:
                raise QuotaError("partial_invalid")
        if current + 5 < len(partial):
            flag = partial[current + 5]
            if flag not in (0, 1):
                raise QuotaError("partial_invalid")
        if code == 1 and flag is not None and flag != 1:
            raise QuotaError("partial_invalid")
        if code is None or flag is None:
            if code is None:
                if flag == 1:
                    current_low, current_high = 14, 30
                else:
                    current_low, current_high = 6, 30
            elif code == 1:
                current_low = current_high = 30
            else:
                if flag is None:
                    current_low, current_high = 6, 14
                else:
                    current_low = current_high = 6 if flag == 0 else 14
            later = count - index - 1
            return (
                39 + member_total + current_low + later * 6,
                39 + member_total + current_high + later * 30,
                False,
            )
        if code == 1:
            if (
                current + 14 <= len(partial)
                and int.from_bytes(partial[current + 6 : current + 14], "big") == 0
            ):
                raise QuotaError("partial_invalid")
            length = 30
        else:
            disappeared += 1
            if flag == 1:
                if (
                    current + 14 <= len(partial)
                    and int.from_bytes(
                        partial[current + 6 : current + 14], "big"
                    )
                    == 0
                ):
                    raise QuotaError("partial_invalid")
                length = 14
            else:
                length = 6
        member_total += length
    if dropped != disappeared:
        raise QuotaError("partial_invalid")
    length = 39 + member_total
    return length, length, True


def _owner_payload_bounds(
    partial: bytes, pos: int
) -> tuple[int, int, bool]:
    if pos >= len(partial):
        return 6, 30, False
    if pos + 4 <= len(partial):
        if int.from_bytes(partial[pos : pos + 4], "big") == 0:
            raise QuotaError("partial_invalid")
    code: int | None = None
    flag: int | None = None
    if pos + 4 < len(partial):
        code = partial[pos + 4]
        if not 1 <= code <= 7:
            raise QuotaError("partial_invalid")
    if pos + 5 < len(partial):
        flag = partial[pos + 5]
        if flag not in (0, 1):
            raise QuotaError("partial_invalid")
    if code == 1 and flag is not None and flag != 1:
        raise QuotaError("partial_invalid")
    if code is None or flag is None:
        if code is None:
            if flag == 1:
                return 14, 30, False
            return 6, 30, False
        if code == 1:
            return 30, 30, True
        if flag is None:
            return 6, 14, False
        return (6, 6, True) if flag == 0 else (14, 14, True)
    if code == 1:
        if (
            pos + 14 <= len(partial)
            and int.from_bytes(partial[pos + 6 : pos + 14], "big") == 0
        ):
            raise QuotaError("partial_invalid")
        return 30, 30, True
    if flag == 0:
        return 6, 6, True
    if (
        pos + 14 <= len(partial)
        and int.from_bytes(partial[pos + 6 : pos + 14], "big") == 0
    ):
        raise QuotaError("partial_invalid")
    return 14, 14, True


def _payload_bounds(partial: bytes, sequence: int) -> tuple[int, int]:
    """Visible payload length bounds from component tags and visible counts."""
    tags = partial[139:143]
    ranges = (
        (232, 460),
        (39, 519),
        (39, 519),
        (6, 30),
    )
    pos = 143
    total_min = 0
    total_max = 0
    for index in range(4):
        if tags[index] != 0:
            continue
        if index == 0:
            low, high, exact = _host_payload_bounds(partial, pos, sequence)
        elif index in (1, 2):
            low, high, exact = _job_payload_bounds(partial, pos)
        else:
            low, high, exact = _owner_payload_bounds(partial, pos)
        total_min += low
        total_max += high
        if exact:
            pos += low
            continue
        for later in range(index + 1, 4):
            if tags[later] == 0:
                total_min += ranges[later][0]
                total_max += ranges[later][1]
        break
    return total_min, total_max


_TAG_SETS = (
    (0, 2, 3, 4, 5),      # host: present or failure code
    (0, 1, 2, 3, 4, 5),   # invocation: present, explicit absence or failure
    (0, 2, 3, 4, 5),      # observer
    (0, 2, 3, 4, 5),      # owner
)


def _validate_partial_prefix(
    partial: bytes,
    *,
    kind: str,
    ordinal: int,
    manifest_bytes: bytes,
    slot_bytes: bytes,
    sequence: int,
    previous: str | None,
    previous_end: float | None,
    declared_length: int | None,
) -> None:
    if not _slice_matches(partial, 0, _FRAME_MAGIC):
        raise QuotaError("partial_invalid")
    if len(partial) > 8 and partial[8] != _FRAME_VERSION:
        raise QuotaError("partial_invalid")
    if len(partial) > 9 and partial[9] > (_FRAME_MAX_BYTES >> 8):
        raise QuotaError("partial_invalid")
    if len(partial) >= 11:
        length = int.from_bytes(partial[9:11], "big")
        if (
            length < _FRAME_FIXED_BYTES
            or length > _FRAME_MAX_BYTES
            or length != declared_length
            or length <= len(partial)
        ):
            raise QuotaError("partial_invalid")
    elif declared_length is not None:
        raise QuotaError("partial_invalid")
    if not _slice_matches(partial, 11, bytes((_KIND_CODE[kind],))):
        raise QuotaError("partial_invalid")
    if not _slice_matches(partial, 12, ordinal.to_bytes(2, "big")):
        raise QuotaError("partial_invalid")
    if not _slice_matches(partial, 14, manifest_bytes):
        raise QuotaError("partial_invalid")
    if not _slice_matches(partial, 46, slot_bytes):
        raise QuotaError("partial_invalid")
    if not _slice_matches(partial, 78, sequence.to_bytes(2, "big")):
        raise QuotaError("partial_invalid")
    if len(partial) > 80 and not 1 <= partial[80] <= 8:
        raise QuotaError("partial_invalid")
    if len(partial) > 81 and not 1 <= partial[81] <= 3:
        raise QuotaError("partial_invalid")
    if len(partial) > 82:
        event_code = partial[82]
        if event_code > 8:
            raise QuotaError("partial_invalid")
        visible_request = partial[83 : min(91, len(partial))]
        if event_code == 0:
            if any(byte != 0 for byte in visible_request):
                raise QuotaError("partial_invalid")
        elif len(partial) >= 91 and int.from_bytes(partial[83:91], "big") == 0:
            raise QuotaError("partial_invalid")
    if len(partial) >= 99:
        start = _valid_time_bytes(partial[91:99])
        if start is None:
            raise QuotaError("partial_invalid")
        if previous_end is not None and start < previous_end:
            raise QuotaError("partial_invalid")
        if len(partial) >= 107:
            end = _valid_time_bytes(partial[99:107])
            if end is None or end < start:
                raise QuotaError("partial_invalid")
    previous_bytes = _ZERO_DIGEST if previous is None else bytes.fromhex(previous)
    if not _slice_matches(partial, 107, previous_bytes):
        raise QuotaError("partial_invalid")
    for index, offset in enumerate((139, 140, 141, 142)):
        if len(partial) > offset and partial[offset] not in _TAG_SETS[index]:
            raise QuotaError("partial_invalid")
    if len(partial) < 143:
        return
    assert declared_length is not None
    tags = partial[139:143]
    present = sum(1 for tag in tags if tag == 0)
    failures = sum(1 for tag in tags if tag in (2, 3, 4, 5))
    expected_classification = 1 if failures == 0 else 3 if present == 0 else 2
    if partial[81] != expected_classification:
        raise QuotaError("partial_invalid")
    body_bytes = declared_length - 32
    if len(partial) >= body_bytes:
        body = partial[:body_bytes]
        expected_digest = hashlib.sha256(body).digest()
        visible_digest = partial[body_bytes:]
        if visible_digest != expected_digest[: len(visible_digest)]:
            raise QuotaError("partial_invalid")
        candidate = body + expected_digest
        try:
            sample = decode_sample(
                candidate,
                expected_kind=kind,
                expected_ordinal=ordinal,
                expected_manifest_sha256=manifest_bytes.hex(),
                expected_slot_sha256=slot_bytes.hex(),
                expected_sequence=sequence,
                expected_previous_sha256=previous,
            )
        except ValueError as exc:
            raise QuotaError("partial_invalid") from exc
        if previous_end is not None and sample.collection_start < previous_end:
            raise QuotaError("partial_invalid")
        return
    payload_bytes = declared_length - _FRAME_FIXED_BYTES
    low, high = _payload_bounds(partial, sequence)
    if not low <= payload_bytes <= high:
        raise QuotaError("partial_invalid")


def _read_exact(fd: int, size: int) -> bytes:
    if size < 0 or size > MAX_SAMPLE_BYTES:
        raise QuotaError("stream_read_invalid")
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = os.read(fd, remaining)
        if type(chunk) is not bytes or not chunk or len(chunk) > remaining:
            raise QuotaError("stream_read_invalid")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _decode_frame(
    frame: bytes,
    *,
    kind: str,
    ordinal: int,
    manifest: str,
    slot_sha: str,
    sequence: int,
    previous: str | None,
) -> ResourceSample:
    try:
        return decode_sample(
            frame,
            expected_kind=kind,
            expected_ordinal=ordinal,
            expected_manifest_sha256=manifest,
            expected_slot_sha256=slot_sha,
            expected_sequence=sequence,
            expected_previous_sha256=previous,
        )
    except ValueError as exc:
        raise QuotaError("record_invalid") from exc


def inspect_sample_stream(
    directory: object,
    reservation: object,
    *,
    positions: object,
    expected_count: object = _UNSET,
    expected_final_sha256: object = _UNSET,
) -> SampleStreamInventory:
    """Read-only bounded streaming inspection; never creates, repairs or deletes.

    Bounds come from public quota rules for the trusted binding and planned
    position count, so no live charged allowance is required. Supplying
    expected_count and expected_final_sha256 together anchors the complete
    stream; a torn stream, wrong count or wrong final digest raises
    QuotaError("anchor_mismatch").
    """
    root = _validate_directory(directory)
    kind, ordinal, manifest, slot_sha = _validate_reservation(reservation)
    checked_positions = _builtin_int(positions, "positions", 0, MAX_POSITIONS)
    bounds = AttemptAllowance(kind, checked_positions)
    max_slots = bounds.sample_limit
    max_bytes = bounds.sample_byte_limit
    anchored = False
    exp_count = 0
    exp_digest: str | None = None
    if expected_count is _UNSET and expected_final_sha256 is _UNSET:
        anchored = False
    elif expected_count is _UNSET or expected_final_sha256 is _UNSET:
        raise ValueError(
            "expected_count and expected_final_sha256 must be supplied together"
        )
    else:
        anchored = True
        exp_count = _builtin_int(expected_count, "expected_count", 0, max_slots)
        if exp_count == 0:
            if expected_final_sha256 is not None:
                raise ValueError(
                    "expected_final_sha256 must be None for expected_count 0"
                )
            exp_digest = None
        else:
            if expected_final_sha256 is None:
                raise ValueError(
                    "expected_final_sha256 is required for a nonempty expected_count"
                )
            exp_digest = _hex64(expected_final_sha256, "expected_final_sha256")

    name = _sample_name(kind, ordinal)
    _scan_directory(root, name, max_bytes)
    path = root / name
    size = _entry_size(path, max_bytes)
    try:
        fd = os.open(path, os.O_RDONLY | _O_BINARY)
    except FileNotFoundError:
        raise QuotaError("stream_missing") from None
    failure: BaseException | None = None
    try:
        manifest_bytes = bytes.fromhex(manifest)
        slot_bytes = bytes.fromhex(slot_sha)
        offset = 0
        count = 0
        previous: str | None = None
        previous_end: float | None = None
        torn_intended: int | None = None
        while offset < size:
            if count >= max_slots:
                raise QuotaError("stream_overflow")
            bytes_left = size - offset
            head_len = min(11, bytes_left)
            head = _read_exact(fd, head_len)
            if head_len < 11:
                _validate_partial_prefix(
                    head,
                    kind=kind,
                    ordinal=ordinal,
                    manifest_bytes=manifest_bytes,
                    slot_bytes=slot_bytes,
                    sequence=count + 1,
                    previous=previous,
                    previous_end=previous_end,
                    declared_length=None,
                )
                torn_intended = None
                break
            if head[:8] != _FRAME_MAGIC or head[8] != _FRAME_VERSION:
                raise QuotaError("record_invalid")
            length = int.from_bytes(head[9:11], "big")
            if length < _FRAME_FIXED_BYTES or length > _FRAME_MAX_BYTES:
                raise QuotaError("record_invalid")
            if length > bytes_left:
                partial = head + _read_exact(fd, bytes_left - 11)
                _validate_partial_prefix(
                    partial,
                    kind=kind,
                    ordinal=ordinal,
                    manifest_bytes=manifest_bytes,
                    slot_bytes=slot_bytes,
                    sequence=count + 1,
                    previous=previous,
                    previous_end=previous_end,
                    declared_length=length,
                )
                torn_intended = length
                break
            frame = head + _read_exact(fd, length - 11)
            sample = _decode_frame(
                frame,
                kind=kind,
                ordinal=ordinal,
                manifest=manifest,
                slot_sha=slot_sha,
                sequence=count + 1,
                previous=previous,
            )
            if previous_end is not None and sample.collection_start < previous_end:
                raise QuotaError("time_regression")
            previous = frame[-32:].hex()
            previous_end = sample.collection_end
            count += 1
            offset += length
        complete_bytes = offset
        complete_count = count
        partial_bytes = size - offset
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

    torn = partial_bytes > 0
    if size == 0:
        state = "empty"
    elif torn:
        state = "torn"
    else:
        state = "intact"
    if torn:
        charged_slots = complete_count + 1
        partial_charge = (
            torn_intended if torn_intended is not None else MAX_SAMPLE_BYTES
        )
        charged_bytes = complete_bytes + partial_charge
    else:
        charged_slots = complete_count
        charged_bytes = complete_bytes
    if charged_slots > max_slots or charged_bytes > max_bytes:
        raise QuotaError("stream_overflow")
    if anchored:
        if (
            state == "torn"
            or complete_count != exp_count
            or previous != exp_digest
        ):
            raise QuotaError("anchor_mismatch")
    return SampleStreamInventory(
        kind=kind,
        ordinal=ordinal,
        name=name,
        manifest_sha256=manifest,
        slot_sha256=slot_sha,
        positions=checked_positions,
        size=size,
        state=state,
        complete_count=complete_count,
        complete_bytes=complete_bytes,
        partial_bytes=partial_bytes,
        torn_intended_bytes=torn_intended,
        charged_slots=charged_slots,
        charged_bytes=charged_bytes,
        last_verified_sha256=previous,
    )
