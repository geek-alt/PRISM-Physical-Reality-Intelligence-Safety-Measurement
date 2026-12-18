"""PRISM-TASK-0029: authenticated frame-only index and isolated packet reader.

Trusted preflight projects the pinned 0021 compact snapshot manifest to a 39-entry
compact canonical frame index. The blind side validates that index against an
externally supplied digest and reads only the fixed per-position observation packet
path. No snapshot loader, worker, controller, detector or simulator import occurs here.
The evidence tree is assumed exclusive and immutable during use.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

from prism import ledger as _ledger
from prism.observation import Observation

__all__ = ("FrameEntry", "build_frame_index", "parse_frame_index", "read_packet")

SOURCE_SCHEMA = "prism-attribution-snapshot-manifest-v1"
SOURCE_VERSION = 1
SOURCE_TASK = "PRISM-TASK-0021"
SCHEMA = "prism-attribution-blind-frame-index-v1"
MANIFEST_BYTES = 48_302
MANIFEST_SHA256 = "9397013b1d323b630fdf69198bea42775dd74e98882e31f3cc63545d4bd55734"
PROTOCOL_SHA256 = "f4f3531a8d89259eaf02d3bcd9d976b156753ae530a85e8834fe710e2c0a1583"
INDEX_BYTES = 5_370
PACKET_SIZE = 307_211
ENTRY_COUNT = 39
ROOT = Path(__file__).resolve().parents[2]

_INDEX_CONTEXT = "attribution frame index"
_PACKET_CONTEXT = "attribution frame packet"
_INDEX_KEYS = frozenset({"schema", "snapshot_manifest_sha256", "protocol_sha256", "entries"})
_ENTRY_KEYS = frozenset({"ledger_index", "primary_position", "size", "sha256"})
_SOURCE_KEYS = frozenset(
    {
        "schema",
        "version",
        "task",
        "scope",
        "source_anchors",
        "eligibility_rule",
        "snapshot_id_convention",
        "counts",
        "dispositions",
    }
)
_DISPOSITION_KEYS = frozenset(
    {
        "position",
        "case_digest",
        "primary_status",
        "replay_state",
        "eligible",
        "reason",
        "diagnostic_type",
        "diagnostic_reason",
        "primary_evidence_manifest_sha256",
        "snapshot_id",
        "pre_action_files",
        "expected_files",
    }
)
_PRE_ACTION_NAMES = frozenset(
    {"case.json", "world.xml", "geometry.json", "observation.bin", "action_stdin.json"}
)
_REFERENCE_KEYS = frozenset({"sha256", "size"})
_EXCLUDED_POSITION = 32
_PACKET_DIRS = ("artifacts", "discovery-v1", "primary", "evidence")
_PACKET_NAME = "observation.bin"


@dataclass(frozen=True, slots=True)
class FrameEntry:
    ledger_index: int
    primary_position: int
    size: int
    sha256: str

    @property
    def unit_sha256(self) -> str:
        return _ledger._sha(
            _ledger._canonical(
                {
                    "ledger_index": self.ledger_index,
                    "primary_position": self.primary_position,
                    "size": self.size,
                    "sha256": self.sha256,
                }
            )
        )


def _fail(context: str, message: str) -> None:
    raise ValueError(f"{context}: {message}")


def _is_hex64(value: object) -> bool:
    return _ledger._is_hex64(value)


def _parse_canonical_object(data: bytes, context: str, what: str) -> dict:
    if type(data) is not bytes:
        _fail(context, f"{what} must be built-in bytes")
    try:
        parsed = _ledger._loads_strict(data, what)
    except (TypeError, ValueError, OverflowError, RecursionError):
        _fail(context, f"{what} is not strict JSON")
    if type(parsed) is not dict:
        _fail(context, f"{what} must be a JSON object")
    try:
        canonical = _ledger._canonical(parsed)
    except (TypeError, ValueError, OverflowError, RecursionError):
        _fail(context, f"{what} is not canonical strict JSON")
    if canonical != data:
        _fail(context, f"{what} is not canonical compact sorted ASCII JSON")
    return parsed


def _expected_primary_position(ledger_index: int) -> int:
    return ledger_index if ledger_index < _EXCLUDED_POSITION else ledger_index + 1


def _canonical_index(index: dict) -> bytes:
    try:
        raw = _ledger._canonical(index)
    except (TypeError, ValueError, OverflowError, RecursionError):
        _fail(_INDEX_CONTEXT, "canonical encoding failed")
    if len(raw) != INDEX_BYTES:
        _fail(_INDEX_CONTEXT, "unexpected index byte length")
    return raw


def _source_entries(manifest: dict) -> list[dict]:
    context = _INDEX_CONTEXT
    if set(manifest) != _SOURCE_KEYS:
        _fail(context, "source manifest keys mismatch")
    if type(manifest["schema"]) is not str or manifest["schema"] != SOURCE_SCHEMA:
        _fail(context, "source manifest schema mismatch")
    if type(manifest["version"]) is not int or manifest["version"] != SOURCE_VERSION:
        _fail(context, "source manifest version mismatch")
    if type(manifest["task"]) is not str or manifest["task"] != SOURCE_TASK:
        _fail(context, "source manifest task mismatch")
    dispositions = manifest["dispositions"]
    if type(dispositions) is not list or len(dispositions) != 40:
        _fail(context, "source manifest must contain 40 ordered positions")
    entries: list[dict] = []
    for position, disposition in enumerate(dispositions):
        if type(disposition) is not dict or set(disposition) != _DISPOSITION_KEYS:
            _fail(context, f"source disposition {position} keys mismatch")
        if (
            type(disposition["position"]) is not int
            or disposition["position"] != position
        ):
            _fail(context, f"source disposition {position} position mismatch")
        eligible = disposition["eligible"]
        primary_status = disposition["primary_status"]
        replay_state = disposition["replay_state"]
        if type(eligible) is not bool:
            _fail(context, f"source disposition {position} eligible must be bool")
        if type(primary_status) is not str or type(replay_state) is not str:
            _fail(context, f"source disposition {position} status must be strings")
        if position == _EXCLUDED_POSITION:
            if (
                eligible is not False
                or primary_status != "interrupted"
                or disposition["pre_action_files"] is not None
                or disposition["expected_files"] is not None
                or disposition["snapshot_id"] is not None
            ):
                _fail(context, "source position 32 must be interrupted and ineligible")
            continue
        if (
            eligible is not True
            or primary_status != "completed"
            or replay_state != "matched"
        ):
            _fail(context, f"source position {position} must be eligible completed/matched")
        files = disposition["pre_action_files"]
        if type(files) is not dict or set(files) != _PRE_ACTION_NAMES:
            _fail(context, f"source position {position} pre_action_files keys mismatch")
        reference = files["observation.bin"]
        if type(reference) is not dict or set(reference) != _REFERENCE_KEYS:
            _fail(context, f"source position {position} observation reference keys mismatch")
        size = reference["size"]
        digest = reference["sha256"]
        if type(size) is not int or size != PACKET_SIZE:
            _fail(context, f"source position {position} observation size mismatch")
        if not _is_hex64(digest):
            _fail(context, f"source position {position} observation digest invalid")
        entries.append(
            {
                "ledger_index": len(entries),
                "primary_position": position,
                "size": PACKET_SIZE,
                "sha256": digest,
            }
        )
    if len(entries) != ENTRY_COUNT:
        _fail(context, "source manifest eligible count mismatch")
    return entries


def build_frame_index(manifest: bytes) -> bytes:
    """Project the pinned compact 0021 manifest to canonical frame-only index bytes."""
    context = _INDEX_CONTEXT
    if type(manifest) is not bytes:
        _fail(context, "source manifest must be built-in bytes")
    if len(manifest) != MANIFEST_BYTES:
        _fail(context, "source manifest length mismatch")
    if _ledger._sha(manifest) != MANIFEST_SHA256:
        _fail(context, "source manifest SHA-256 mismatch")
    parsed = _parse_canonical_object(manifest, context, "source manifest")
    entries = _source_entries(parsed)
    index = {
        "schema": SCHEMA,
        "snapshot_manifest_sha256": MANIFEST_SHA256,
        "protocol_sha256": PROTOCOL_SHA256,
        "entries": entries,
    }
    return _canonical_index(index)


def parse_frame_index(raw: bytes, *, expected_sha256: str) -> tuple[FrameEntry, ...]:
    """Authenticate and parse frame-only index bytes into immutable entries."""
    context = _INDEX_CONTEXT
    if type(raw) is not bytes:
        _fail(context, "index must be built-in bytes")
    if len(raw) != INDEX_BYTES:
        _fail(context, "index length mismatch")
    if not _is_hex64(expected_sha256):
        _fail(context, "expected SHA-256 must be lowercase 64-hex")
    if _ledger._sha(raw) != expected_sha256:
        _fail(context, "index SHA-256 mismatch")
    parsed = _parse_canonical_object(raw, context, "index")
    if set(parsed) != _INDEX_KEYS:
        _fail(context, "index top-level keys mismatch")
    if type(parsed["schema"]) is not str or parsed["schema"] != SCHEMA:
        _fail(context, "index schema mismatch")
    if (
        type(parsed["snapshot_manifest_sha256"]) is not str
        or parsed["snapshot_manifest_sha256"] != MANIFEST_SHA256
    ):
        _fail(context, "index source manifest anchor mismatch")
    if (
        type(parsed["protocol_sha256"]) is not str
        or parsed["protocol_sha256"] != PROTOCOL_SHA256
    ):
        _fail(context, "index protocol anchor mismatch")
    raw_entries = parsed["entries"]
    if type(raw_entries) is not list or len(raw_entries) != ENTRY_COUNT:
        _fail(context, "index must contain 39 ordered entries")
    entries: list[FrameEntry] = []
    for ledger_index, item in enumerate(raw_entries):
        where = f"entries[{ledger_index}]"
        if type(item) is not dict or set(item) != _ENTRY_KEYS:
            _fail(context, f"{where} keys mismatch")
        index_value = item["ledger_index"]
        primary_value = item["primary_position"]
        size_value = item["size"]
        digest = item["sha256"]
        if type(index_value) is not int or index_value != ledger_index:
            _fail(context, f"{where} ledger_index mismatch")
        expected_primary = _expected_primary_position(ledger_index)
        if type(primary_value) is not int or primary_value != expected_primary:
            _fail(context, f"{where} primary_position mismatch")
        if type(size_value) is not int or size_value != PACKET_SIZE:
            _fail(context, f"{where} size mismatch")
        if not _is_hex64(digest):
            _fail(context, f"{where} digest must be lowercase 64-hex")
        entries.append(
            FrameEntry(
                ledger_index=ledger_index,
                primary_position=expected_primary,
                size=PACKET_SIZE,
                sha256=digest,
            )
        )
    return tuple(entries)


def _require_directory(st: os.stat_result, what: str) -> None:
    if _ledger._is_linklike(st) or not stat.S_ISDIR(st.st_mode):
        _fail(_PACKET_CONTEXT, f"{what} must be a non-link directory")


def _require_regular_file(st: os.stat_result, what: str) -> None:
    if (
        _ledger._is_linklike(st)
        or not stat.S_ISREG(st.st_mode)
        or getattr(st, "st_nlink", 1) != 1
    ):
        _fail(_PACKET_CONTEXT, f"{what} must be a regular non-link file")


def _validate_entry(entry: object) -> FrameEntry:
    context = _PACKET_CONTEXT
    if type(entry) is not FrameEntry:
        _fail(context, "entry must be an exact FrameEntry")
    ledger_index = entry.ledger_index
    primary_position = entry.primary_position
    if type(ledger_index) is not int or not (0 <= ledger_index < ENTRY_COUNT):
        _fail(context, "entry ledger_index out of range")
    if type(primary_position) is not int:
        _fail(context, "entry primary_position must be built-in int")
    expected_primary = _expected_primary_position(ledger_index)
    if primary_position != expected_primary:
        _fail(context, "entry primary_position mapping mismatch")
    if type(entry.size) is not int or entry.size != PACKET_SIZE:
        _fail(context, "entry size mismatch")
    if not _is_hex64(entry.sha256):
        _fail(context, "entry digest must be lowercase 64-hex")
    return entry


def read_packet(entry: FrameEntry) -> bytes:
    """Read and verify only the fixed observation packet for one authenticated entry."""
    context = _PACKET_CONTEXT
    entry = _validate_entry(entry)
    root = ROOT
    _require_directory(os.lstat(root), "trusted root")
    current = root
    for part in _PACKET_DIRS:
        current = current / part
        _require_directory(os.lstat(current), "packet directory component")
    directory = current / f"{entry.primary_position:06d}"
    _require_directory(os.lstat(directory), "packet position directory")
    path = directory / _PACKET_NAME
    file_st = os.lstat(path)
    _require_regular_file(file_st, "observation packet")
    if file_st.st_size != PACKET_SIZE:
        _fail(context, "observation packet metadata size mismatch")
    with open(path, "rb") as handle:
        data = handle.read(PACKET_SIZE + 1)
    if len(data) != PACKET_SIZE:
        _fail(context, "observation packet read size mismatch")
    if _ledger._sha(data) != entry.sha256:
        _fail(context, "observation packet SHA-256 mismatch")
    try:
        observation = Observation.from_bytes(data)
        encoded = observation.to_bytes()
    except (TypeError, ValueError):
        _fail(context, "observation codec rejected packet")
    if encoded != data:
        _fail(context, "observation codec round trip mismatch")
    return data
