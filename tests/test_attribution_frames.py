"""Focused synthetic-fixture tests for PRISM-TASK-0029 frame index and reader.

No archived inputs, real observations, workers, simulator, model, snapshot loader or
production-root file access are used. Fixtures pin test-only synthetic digests and roots.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect
import json
import os
import stat
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Callable

import pytest

from prism import attribution_frames as frames

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "src" / "prism" / "attribution_frames.py"
PRE_ACTION_NAMES = (
    "action_stdin.json",
    "case.json",
    "geometry.json",
    "observation.bin",
    "world.xml",
)
EXPECTED_NAMES = ("decision.json", "trace.json")
PIXEL_BYTES = 320 * 320 * 3
HEADER = b"PRISM-RGB1\n"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(obj: object) -> bytes:
    return json.dumps(
        obj,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=True,
    ).encode("ascii")


def _hex(seed: str) -> str:
    return _sha(seed.encode("ascii"))


def _observation(fill: int) -> bytes:
    return HEADER + bytes([(fill % 255) + 1]) * PIXEL_BYTES


def _manifest(observation_shas: dict[int, str] | None = None) -> dict[str, Any]:
    shas = observation_shas or {}
    dispositions: list[dict[str, Any]] = []
    for position in range(40):
        if position == 32:
            dispositions.append(
                {
                    "position": position,
                    "case_digest": _hex(f"case-{position}"),
                    "primary_status": "interrupted",
                    "replay_state": "not_eligible",
                    "eligible": False,
                    "reason": "primary_interrupted",
                    "diagnostic_type": "Interrupted",
                    "diagnostic_reason": "intent without committed terminal",
                    "primary_evidence_manifest_sha256": _hex(f"manifest-{position}"),
                    "snapshot_id": None,
                    "pre_action_files": None,
                    "expected_files": None,
                }
            )
            continue
        pre_action = {}
        for name in PRE_ACTION_NAMES:
            if name == "observation.bin":
                digest = shas.get(position, _hex(f"observation-{position}"))
                size = frames.PACKET_SIZE
            else:
                digest = _hex(f"{position}:{name}")
                size = 100 + position
            pre_action[name] = {"sha256": digest, "size": size}
        expected = {
            name: {"sha256": _hex(f"{position}:{name}"), "size": 50 + position}
            for name in EXPECTED_NAMES
        }
        dispositions.append(
            {
                "position": position,
                "case_digest": _hex(f"case-{position}"),
                "primary_status": "completed",
                "replay_state": "matched",
                "eligible": True,
                "reason": None,
                "diagnostic_type": None,
                "diagnostic_reason": None,
                "primary_evidence_manifest_sha256": _hex(f"manifest-{position}"),
                "snapshot_id": _hex(f"snapshot-{position}"),
                "pre_action_files": pre_action,
                "expected_files": expected,
            }
        )
    return {
        "schema": frames.SOURCE_SCHEMA,
        "version": frames.SOURCE_VERSION,
        "task": frames.SOURCE_TASK,
        "scope": {
            "split": "development",
            "development_only": True,
            "limitation": "synthetic test fixture only",
        },
        "source_anchors": {
            "discovery_report_canonical_sha256": _hex("discovery-report"),
            "primary_report_path": "artifacts/discovery-review-02/primary.json",
            "primary_report_sha256": _hex("primary-report"),
            "primary_evidence_root": "artifacts/discovery-v1/primary/evidence",
        },
        "eligibility_rule": "eligible iff primary completed, verification completed, replay matched",
        "snapshot_id_convention": "SHA-256 of canonical pre-action file hashes",
        "counts": {
            "total": 40,
            "eligible": 39,
            "ineligible": 1,
            "primary_status": {"completed": 39, "interrupted": 1},
            "replay_state": {"matched": 39, "not_eligible": 1},
        },
        "dispositions": dispositions,
    }


def _pin_raw(
    monkeypatch: pytest.MonkeyPatch, raw: bytes, *, sha256: str | None = None
) -> None:
    monkeypatch.setattr(frames, "MANIFEST_BYTES", len(raw))
    monkeypatch.setattr(frames, "MANIFEST_SHA256", _sha(raw) if sha256 is None else sha256)


def _pin_manifest(monkeypatch: pytest.MonkeyPatch, manifest: dict[str, Any]) -> bytes:
    raw = _canonical(manifest)
    _pin_raw(monkeypatch, raw)
    return raw


def _pin_raw_rejects(monkeypatch: pytest.MonkeyPatch, raw: bytes) -> str:
    _pin_raw(monkeypatch, raw)
    with pytest.raises(ValueError) as caught:
        frames.build_frame_index(raw)
    message = str(caught.value)
    assert message.startswith("attribution frame index:")
    assert len(message) <= 200
    return message


def _manifest_rejects(monkeypatch: pytest.MonkeyPatch, manifest: dict[str, Any]) -> str:
    return _pin_raw_rejects(monkeypatch, _canonical(manifest))


@pytest.fixture
def frame_fixture(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    shared = _hex("shared-observation")
    manifest = _manifest({0: shared, 1: shared})
    manifest_raw = _pin_manifest(monkeypatch, manifest)
    index_raw = frames.build_frame_index(manifest_raw)
    return {
        "manifest": manifest,
        "manifest_raw": manifest_raw,
        "index_raw": index_raw,
        "index_sha": _sha(index_raw),
    }


def _other_hex(value: str) -> str:
    return "0" * 64 if value != "0" * 64 else "1" * 64


def _mutate_index(
    index_raw: bytes, mutate: Callable[[dict[str, Any]], None]
) -> tuple[bytes, str]:
    obj = json.loads(index_raw.decode("ascii"))
    mutate(obj)
    raw = _canonical(obj)
    return raw, _sha(raw)


def _parse_rejects(
    monkeypatch: pytest.MonkeyPatch,
    raw: bytes,
    *,
    expected: str | None = None,
    patch_length: bool = True,
) -> str:
    if patch_length:
        monkeypatch.setattr(frames, "INDEX_BYTES", len(raw))
    digest = _sha(raw) if expected is None else expected
    with pytest.raises(ValueError) as caught:
        frames.parse_frame_index(raw, expected_sha256=digest)
    message = str(caught.value)
    assert message.startswith("attribution frame index:")
    assert len(message) <= 200
    return message


def _packet_path(root: Path, position: int) -> Path:
    return (
        root
        / "artifacts"
        / "discovery-v1"
        / "primary"
        / "evidence"
        / f"{position:06d}"
        / "observation.bin"
    )


def _write_packet(root: Path, position: int, data: bytes) -> Path:
    path = _packet_path(root, position)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _clean_env() -> dict[str, str]:
    keys = ("SystemRoot", "windir", "TEMP", "TMP", "TMPDIR")
    return {key: os.environ[key] for key in keys if key in os.environ}


# ---------------------------------------------------------------------------
# Constants, signatures and import boundary
# ---------------------------------------------------------------------------


def test_pinned_constants_signatures_and_import_boundary() -> None:
    assert frames.SOURCE_SCHEMA == "prism-attribution-snapshot-manifest-v1"
    assert frames.SOURCE_VERSION == 1
    assert frames.SOURCE_TASK == "PRISM-TASK-0021"
    assert frames.SCHEMA == "prism-attribution-blind-frame-index-v1"
    assert frames.MANIFEST_BYTES == 48_302
    assert frames.MANIFEST_SHA256 == (
        "9397013b1d323b630fdf69198bea42775dd74e98882e31f3cc63545d4bd55734"
    )
    assert frames.PROTOCOL_SHA256 == (
        "f4f3531a8d89259eaf02d3bcd9d976b156753ae530a85e8834fe710e2c0a1583"
    )
    assert frames.INDEX_BYTES == 5_370
    assert frames.PACKET_SIZE == 307_211
    assert frames.ENTRY_COUNT == 39
    assert frames.ROOT == ROOT

    build_signature = inspect.signature(frames.build_frame_index)
    build_params = list(build_signature.parameters.values())
    assert [p.name for p in build_params] == ["manifest"]
    assert build_params[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert build_params[0].default is inspect.Parameter.empty

    parse_signature = inspect.signature(frames.parse_frame_index)
    parse_params = list(parse_signature.parameters.values())
    assert [p.name for p in parse_params] == ["raw", "expected_sha256"]
    assert parse_params[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert parse_params[0].default is inspect.Parameter.empty
    assert parse_params[1].kind is inspect.Parameter.KEYWORD_ONLY
    assert parse_params[1].default is inspect.Parameter.empty

    read_signature = inspect.signature(frames.read_packet)
    read_params = list(read_signature.parameters.values())
    assert [p.name for p in read_params] == ["entry"]
    assert read_params[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert read_params[0].default is inspect.Parameter.empty

    tree = ast.parse(SOURCE_PATH.read_text(encoding="utf-8"))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                imports.add(f"{module}.{alias.name}" if module == "prism" else module)
    assert imports == {
        "__future__",
        "os",
        "stat",
        "dataclasses",
        "pathlib",
        "prism.ledger",
        "prism.observation",
    }
    assert not hasattr(frames, "load_snapshots")


# ---------------------------------------------------------------------------
# Trusted builder
# ---------------------------------------------------------------------------


def test_build_projects_canonical_frame_only_index_with_repeated_observations(
    frame_fixture: dict[str, Any],
) -> None:
    raw = frame_fixture["index_raw"]
    manifest_raw = frame_fixture["manifest_raw"]
    assert type(raw) is bytes
    assert len(raw) == 5_370
    assert raw.isascii()
    assert not raw.endswith(b"\n")
    assert b"artifacts" not in raw and b"observation.bin" not in raw

    parsed = json.loads(raw.decode("ascii"))
    assert raw == _canonical(parsed)
    assert set(parsed) == {"schema", "snapshot_manifest_sha256", "protocol_sha256", "entries"}
    assert parsed["schema"] == "prism-attribution-blind-frame-index-v1"
    assert parsed["snapshot_manifest_sha256"] == _sha(manifest_raw)
    assert parsed["protocol_sha256"] == frames.PROTOCOL_SHA256
    entries = parsed["entries"]
    assert type(entries) is list and len(entries) == 39
    manifest = frame_fixture["manifest"]
    dispositions = manifest["dispositions"]
    for ledger_index, entry in enumerate(entries):
        primary = ledger_index if ledger_index < 32 else ledger_index + 1
        assert set(entry) == {"ledger_index", "primary_position", "size", "sha256"}
        assert entry["ledger_index"] == ledger_index
        assert entry["primary_position"] == primary
        assert entry["size"] == 307_211
        expected_sha = dispositions[primary]["pre_action_files"]["observation.bin"]["sha256"]
        assert entry["sha256"] == expected_sha
    assert entries[0]["sha256"] == entries[1]["sha256"]
    assert entries[0] != entries[1]
    assert _sha(_canonical(entries[0])) != _sha(_canonical(entries[1]))
    assert manifest["dispositions"][32]["primary_status"] == "interrupted"
    assert [entry["primary_position"] for entry in entries] == [
        *range(32),
        *range(33, 40),
    ]


def test_build_default_pins_and_byte_prechecks(monkeypatch: pytest.MonkeyPatch) -> None:
    for bad in ("text", bytearray(b"{}"), memoryview(b"{}"), None):
        with pytest.raises(ValueError, match="^attribution frame index:") as caught:
            frames.build_frame_index(bad)  # type: ignore[arg-type]
        assert len(str(caught.value)) <= 200

    with pytest.raises(ValueError, match="attribution frame index:.*length") as caught:
        frames.build_frame_index(b"{}")
    assert str(caught.value) == "attribution frame index: source manifest length mismatch"
    malformed_correct_length = b"x" * 48_302
    with pytest.raises(ValueError, match="attribution frame index:.*SHA-256") as caught:
        frames.build_frame_index(malformed_correct_length)
    assert str(caught.value) == "attribution frame index: source manifest SHA-256 mismatch"

    manifest = _manifest()
    raw = _pin_manifest(monkeypatch, manifest)
    for bad in (raw[:-1], raw + b" ", b""):
        with pytest.raises(ValueError, match="length mismatch"):
            frames.build_frame_index(bad)
    corrupted = bytearray(raw)
    corrupted[len(corrupted) // 2] ^= 1
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        frames.build_frame_index(bytes(corrupted))
    _pin_raw(monkeypatch, raw, sha256=_hex("other-pin"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        frames.build_frame_index(raw)


def test_build_rejects_malformed_noncanonical_and_wrong_schema_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pin_raw_rejects(monkeypatch, b'{"schema":')
    _pin_raw_rejects(monkeypatch, b'{"schema":"a","schema":"b"}')
    _pin_raw_rejects(monkeypatch, b'{"schema":NaN}')
    _pin_raw_rejects(monkeypatch, b'{"schema":Infinity}')
    _pin_raw_rejects(monkeypatch, b'{"schema":1e999}')
    _pin_raw_rejects(monkeypatch, _canonical(_manifest()) + b"\n")
    spaced = _canonical(_manifest()).replace(b",", b", ", 1)
    _pin_raw_rejects(monkeypatch, spaced)
    pretty = json.dumps(_manifest(), indent=2).encode("utf-8")
    _pin_raw_rejects(monkeypatch, pretty)
    unsorted = json.dumps(
        dict(reversed(list(_manifest().items()))),
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=False,
        ensure_ascii=True,
    ).encode("ascii")
    _pin_raw_rejects(monkeypatch, unsorted)
    _pin_raw_rejects(monkeypatch, b"[]")

    for key in ("schema", "version", "task"):
        manifest = _manifest()
        manifest.pop(key)
        _manifest_rejects(monkeypatch, manifest)
    manifest = _manifest()
    manifest["extra"] = 1
    _manifest_rejects(monkeypatch, manifest)
    for key, value in (
        ("schema", "wrong-schema"),
        ("schema", 1),
        ("version", 2),
        ("version", True),
        ("version", "1"),
        ("version", False),
        ("task", "PRISM-TASK-0000"),
        ("task", None),
    ):
        manifest = _manifest()
        manifest[key] = value
        _manifest_rejects(monkeypatch, manifest)


def test_build_messages_do_not_dump_input(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = "UNIQUE_SENTINEL_1234567890"
    huge = _canonical({"schema": sentinel * 40})
    message = _pin_raw_rejects(monkeypatch, huge)
    assert sentinel not in message
    assert len(message) <= 200
    malformed = b'{"' + (sentinel * 40).encode("ascii") + b'":'
    message = _pin_raw_rejects(monkeypatch, malformed)
    assert sentinel not in message
    assert len(message) <= 200


def _bad_dispositions_mutations() -> list[tuple[str, Callable[[dict[str, Any]], None]]]:
    def set_disp(index: int, key: str, value: object) -> Callable[[dict[str, Any]], None]:
        return lambda doc: doc["dispositions"][index].__setitem__(key, value)

    def set_files(index: int, value: object) -> Callable[[dict[str, Any]], None]:
        return lambda doc: doc["dispositions"][index].__setitem__("pre_action_files", value)

    def set_obs_ref(index: int, value: object) -> Callable[[dict[str, Any]], None]:
        return lambda doc: doc["dispositions"][index]["pre_action_files"].__setitem__(
            "observation.bin", value
        )

    def set_obs_field(index: int, key: str, value: object) -> Callable[[dict[str, Any]], None]:
        return lambda doc: doc["dispositions"][index]["pre_action_files"][
            "observation.bin"
        ].__setitem__(key, value)

    return [
        ("dispositions-not-list", lambda doc: doc.__setitem__("dispositions", {})),
        ("dispositions-short", lambda doc: doc["dispositions"].pop()),
        (
            "dispositions-long",
            lambda doc: doc["dispositions"].append(dict(doc["dispositions"][0])),
        ),
        (
            "dispositions-reordered",
            lambda doc: doc["dispositions"].__setitem__(slice(0, 2), [doc["dispositions"][1], doc["dispositions"][0]]),
        ),
        ("disposition-not-dict", lambda doc: doc["dispositions"].__setitem__(0, [])),
        (
            "disposition-extra-key",
            lambda doc: doc["dispositions"][0].__setitem__("extra", 1),
        ),
        ("disposition-missing-key", lambda doc: doc["dispositions"][0].pop("reason")),
        ("position-bool", set_disp(0, "position", True)),
        ("position-wrong", set_disp(1, "position", 2)),
        ("eligible-int", set_disp(0, "eligible", 1)),
        ("eligible-zero", set_disp(0, "eligible", 0)),
        ("eligible-none", set_disp(0, "eligible", None)),
        ("status-not-str", set_disp(0, "primary_status", 1)),
        ("replay-not-str", set_disp(0, "replay_state", None)),
        ("eligible-false", set_disp(0, "eligible", False)),
        ("primary-not-completed", set_disp(0, "primary_status", "interrupted")),
        ("replay-not-matched", set_disp(0, "replay_state", "mismatched")),
        ("pos32-eligible", set_disp(32, "eligible", True)),
        ("pos32-status", set_disp(32, "primary_status", "completed")),
        ("pos32-pre-not-null", set_disp(32, "pre_action_files", {})),
        ("pos32-expected-not-null", set_disp(32, "expected_files", {})),
        ("pos32-snapshot-not-null", set_disp(32, "snapshot_id", _hex("x"))),
        ("pos33-ineligible", set_disp(33, "eligible", False)),
        ("pos33-status", set_disp(33, "primary_status", "interrupted")),
        ("files-not-dict", set_files(0, [])),
        ("files-none", set_files(0, None)),
        (
            "files-missing-key",
            lambda doc: doc["dispositions"][0]["pre_action_files"].pop("world.xml"),
        ),
        (
            "files-extra-key",
            lambda doc: doc["dispositions"][0]["pre_action_files"].__setitem__("extra", None),
        ),
        ("obs-ref-not-dict", set_obs_ref(0, [])),
        ("obs-ref-none", set_obs_ref(0, None)),
        (
            "obs-ref-extra-key",
            lambda doc: doc["dispositions"][0]["pre_action_files"]["observation.bin"].__setitem__("path", "x"),
        ),
        (
            "obs-ref-missing-key",
            lambda doc: doc["dispositions"][0]["pre_action_files"]["observation.bin"].pop("size"),
        ),
        ("obs-size-short", set_obs_field(0, "size", 307_210)),
        ("obs-size-long", set_obs_field(0, "size", 307_212)),
        ("obs-size-bool", set_obs_field(0, "size", True)),
        ("obs-size-float", set_obs_field(0, "size", 307_211.0)),
        ("obs-size-str", set_obs_field(0, "size", "307211")),
        ("obs-digest-upper", set_obs_field(0, "sha256", _hex("obs").upper())),
        ("obs-digest-short", set_obs_field(0, "sha256", _hex("obs")[:63])),
        ("obs-digest-long", set_obs_field(0, "sha256", _hex("obs") + "0")),
        ("obs-digest-nonhex", set_obs_field(0, "sha256", "g" * 64)),
        ("obs-digest-int", set_obs_field(0, "sha256", 1)),
        ("obs-digest-none", set_obs_field(0, "sha256", None)),
    ]


@pytest.mark.parametrize(
    "name,mutate",
    _bad_dispositions_mutations(),
    ids=[name for name, _ in _bad_dispositions_mutations()],
)
def test_build_rejects_invalid_disposition_shapes(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    mutate: Callable[[dict[str, Any]], None],
) -> None:
    manifest = _manifest()
    mutate(manifest)
    _manifest_rejects(monkeypatch, manifest)


def test_build_reads_only_observation_reference_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _manifest()
    manifest["dispositions"][0]["pre_action_files"]["world.xml"] = None
    manifest["dispositions"][5]["pre_action_files"]["case.json"] = {"unrelated": "ignored"}
    manifest["dispositions"][10]["expected_files"] = {"unrelated": True}
    manifest["dispositions"][12]["reason"] = "eligible-ignored"
    raw = _pin_manifest(monkeypatch, manifest)
    index_raw = frames.build_frame_index(raw)
    entries = json.loads(index_raw.decode("ascii"))["entries"]
    assert entries[0]["sha256"] == manifest["dispositions"][0]["pre_action_files"][
        "observation.bin"
    ]["sha256"]
    assert len(entries) == 39


# ---------------------------------------------------------------------------
# Blind parser
# ---------------------------------------------------------------------------


def test_parse_valid_immutable_entries_units_and_no_builder_or_filesystem(
    frame_fixture: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = frame_fixture["index_raw"]
    entries = frames.parse_frame_index(raw, expected_sha256=frame_fixture["index_sha"])
    assert type(entries) is tuple and len(entries) == 39
    assert type(entries[0]) is frames.FrameEntry
    assert dataclasses.is_dataclass(entries[0])
    assert frames.FrameEntry.__slots__ == (
        "ledger_index",
        "primary_position",
        "size",
        "sha256",
    )
    assert not hasattr(entries[0], "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        entries[0].ledger_index = 1  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        entries[0].unit_sha256 = "x"  # type: ignore[misc]

    parsed_obj = json.loads(raw.decode("ascii"))
    for ledger_index, entry in enumerate(entries):
        primary = ledger_index if ledger_index < 32 else ledger_index + 1
        assert entry.ledger_index == ledger_index
        assert entry.primary_position == primary
        assert entry.size == 307_211
        assert entry.sha256 == parsed_obj["entries"][ledger_index]["sha256"]
        expected_unit = _sha(_canonical(parsed_obj["entries"][ledger_index]))
        assert entry.unit_sha256 == expected_unit
        assert len(entry.unit_sha256) == 64
    assert entries[0].sha256 == entries[1].sha256
    assert entries[0].unit_sha256 != entries[1].unit_sha256

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("blind path attempted builder or filesystem access")

    monkeypatch.setattr(frames, "build_frame_index", forbidden)
    monkeypatch.setattr(frames.os, "lstat", forbidden)
    again = frames.parse_frame_index(raw, expected_sha256=frame_fixture["index_sha"])
    assert again == entries


def _parse_mutations() -> list[tuple[str, Callable[[dict[str, Any]], None]]]:
    def set_entry(index: int, key: str, value: object) -> Callable[[dict[str, Any]], None]:
        return lambda obj: obj["entries"][index].__setitem__(key, value)

    return [
        ("top-extra", lambda obj: obj.__setitem__("extra", 1)),
        ("top-missing", lambda obj: obj.pop("schema")),
        ("schema-wrong", lambda obj: obj.__setitem__("schema", "wrong")),
        ("schema-type", lambda obj: obj.__setitem__("schema", 1)),
        (
            "manifest-anchor-wrong",
            lambda obj: obj.__setitem__(
                "snapshot_manifest_sha256",
                _other_hex(frames.MANIFEST_SHA256),
            ),
        ),
        (
            "manifest-anchor-upper",
            lambda obj: obj.__setitem__(
                "snapshot_manifest_sha256",
                frames.MANIFEST_SHA256.upper(),
            ),
        ),
        ("manifest-anchor-type", lambda obj: obj.__setitem__("snapshot_manifest_sha256", None)),
        (
            "protocol-anchor-wrong",
            lambda obj: obj.__setitem__(
                "protocol_sha256", _other_hex(frames.PROTOCOL_SHA256)
            ),
        ),
        (
            "protocol-anchor-upper",
            lambda obj: obj.__setitem__("protocol_sha256", frames.PROTOCOL_SHA256.upper()),
        ),
        ("protocol-anchor-type", lambda obj: obj.__setitem__("protocol_sha256", 1)),
        ("entries-not-list", lambda obj: obj.__setitem__("entries", {})),
        ("entries-short", lambda obj: obj["entries"].pop()),
        ("entries-long", lambda obj: obj["entries"].append(dict(obj["entries"][0]))),
        ("entry-not-dict", lambda obj: obj["entries"].__setitem__(0, [])),
        ("entry-extra-key", lambda obj: obj["entries"][0].__setitem__("extra", 1)),
        ("entry-missing-key", lambda obj: obj["entries"][0].pop("sha256")),
        ("entry-index-bool", set_entry(0, "ledger_index", True)),
        ("entry-index-wrong", set_entry(0, "ledger_index", 1)),
        ("entry-index-str", set_entry(0, "ledger_index", "0")),
        ("entry-position-bool", set_entry(0, "primary_position", True)),
        ("entry-position-wrong", set_entry(0, "primary_position", 1)),
        ("entry-position-32-for-31", set_entry(31, "primary_position", 32)),
        ("entry-position-32-for-32", set_entry(32, "primary_position", 32)),
        ("entry-position-33-for-32", set_entry(32, "primary_position", 34)),
        ("entry-position-38-for-38", set_entry(38, "primary_position", 38)),
        ("entry-position-float", set_entry(0, "primary_position", 0.0)),
        ("entry-size-bool", set_entry(0, "size", True)),
        ("entry-size-short", set_entry(0, "size", 307_210)),
        ("entry-size-long", set_entry(0, "size", 307_212)),
        ("entry-size-float", set_entry(0, "size", 307_211.0)),
        ("entry-size-str", set_entry(0, "size", "307211")),
        ("entry-sha-upper", set_entry(0, "sha256", "A" * 64)),
        ("entry-sha-short", set_entry(0, "sha256", "a" * 63)),
        ("entry-sha-long", set_entry(0, "sha256", "a" * 65)),
        ("entry-sha-nonhex", set_entry(0, "sha256", "g" * 64)),
        ("entry-sha-int", set_entry(0, "sha256", 1)),
        ("entry-sha-none", set_entry(0, "sha256", None)),
        (
            "entries-swapped",
            lambda obj: obj["entries"].__setitem__(
                slice(0, 2), [obj["entries"][1], obj["entries"][0]]
            ),
        ),
        (
            "entry-duplicated",
            lambda obj: obj["entries"].__setitem__(1, dict(obj["entries"][0])),
        ),
    ]


@pytest.mark.parametrize(
    "name,mutate",
    _parse_mutations(),
    ids=[name for name, _ in _parse_mutations()],
)
def test_parse_rejects_bad_schema_anchors_mapping_entries(
    frame_fixture: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    mutate: Callable[[dict[str, Any]], None],
) -> None:
    raw, digest = _mutate_index(frame_fixture["index_raw"], mutate)
    message = _parse_rejects(monkeypatch, raw, expected=digest)
    assert message.startswith("attribution frame index:")


def test_parse_rejects_types_length_hash_and_canonical_failures(
    frame_fixture: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = frame_fixture["index_raw"]
    digest = frame_fixture["index_sha"]
    for bad in ("text", bytearray(raw), memoryview(raw), None):
        with pytest.raises(ValueError, match="^attribution frame index:"):
            frames.parse_frame_index(bad, expected_sha256=digest)  # type: ignore[arg-type]
    for bad in (raw[:-1], raw + b" "):
        with pytest.raises(ValueError, match="length mismatch"):
            frames.parse_frame_index(bad, expected_sha256=digest)
    for bad_digest in (
        None,
        1,
        "",
        digest.upper(),
        digest[:-1],
        digest + "0",
        "g" * 64,
        " " + digest,
        digest + "\n",
    ):
        with pytest.raises(ValueError, match="expected SHA-256"):
            frames.parse_frame_index(raw, expected_sha256=bad_digest)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        frames.parse_frame_index(raw, expected_sha256=_hex("wrong-index-digest"))
    corrupted = bytearray(raw)
    corrupted[100] ^= 1
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        frames.parse_frame_index(bytes(corrupted), expected_sha256=digest)

    _parse_rejects(monkeypatch, b'{"schema":', expected=_sha(b'{"schema":'))
    _parse_rejects(
        monkeypatch,
        b'{"schema":"a","schema":"b"}',
        expected=_sha(b'{"schema":"a","schema":"b"}'),
    )
    _parse_rejects(monkeypatch, b'{"schema":NaN}', expected=_sha(b'{"schema":NaN}'))
    _parse_rejects(monkeypatch, b"[]", expected=_sha(b"[]"))
    for noncanonical in (
        raw + b"\n",
        raw.replace(b",", b", ", 1),
        json.dumps(json.loads(raw), indent=2, sort_keys=True).encode("utf-8"),
        json.dumps(
            dict(reversed(list(json.loads(raw).items()))),
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=False,
            ensure_ascii=True,
        ).encode("ascii"),
    ):
        _parse_rejects(monkeypatch, noncanonical, expected=_sha(noncanonical))

    sentinel = "UNIQUE_INDEX_SENTINEL_987654321"
    huge_raw, huge_digest = _mutate_index(
        raw, lambda obj: obj.__setitem__("schema", sentinel * 20)
    )
    message = _parse_rejects(monkeypatch, huge_raw, expected=huge_digest)
    assert sentinel not in message
    assert len(message) <= 200


# ---------------------------------------------------------------------------
# Isolated fixed-path packet reader
# ---------------------------------------------------------------------------


def test_read_packet_reads_only_mapped_positions_not_primary_32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    monkeypatch.setattr(frames, "ROOT", root)
    packets = {31: _observation(31), 33: _observation(33), 39: _observation(39)}
    manifest = _manifest({pos: _sha(data) for pos, data in packets.items()})
    manifest_raw = _pin_manifest(monkeypatch, manifest)
    index_raw = frames.build_frame_index(manifest_raw)
    entries = frames.parse_frame_index(index_raw, expected_sha256=_sha(index_raw))
    for position, data in packets.items():
        _write_packet(root, position, data)
    trap = _write_packet(root, 32, _observation(32))
    sibling = root / "artifacts" / "discovery-v1" / "primary" / "evidence" / "000031" / "world.xml"
    sibling.write_bytes(b"decoy sibling file")

    real_lstat = os.lstat
    seen: list[Path] = []

    def logging_lstat(path: object, *args: object, **kwargs: object) -> os.stat_result:
        seen.append(Path(path))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(frames.os, "lstat", logging_lstat)
    monkeypatch.setattr(frames, "build_frame_index", lambda *a, **k: (_ for _ in ()).throw(AssertionError("builder called")))

    for ledger_index, primary in ((31, 31), (32, 33), (38, 39)):
        seen.clear()
        result = frames.read_packet(entries[ledger_index])
        assert type(result) is bytes
        assert result == packets[primary]
        assert result != trap.read_bytes()
        base = root / "artifacts" / "discovery-v1" / "primary" / "evidence"
        expected = [
            root,
            root / "artifacts",
            root / "artifacts" / "discovery-v1",
            root / "artifacts" / "discovery-v1" / "primary",
            root / "artifacts" / "discovery-v1" / "primary" / "evidence",
            base / f"{primary:06d}",
            base / f"{primary:06d}" / "observation.bin",
        ]
        assert seen == expected

    seen.clear()
    crafted = frames.FrameEntry(
        ledger_index=31,
        primary_position=32,
        size=frames.PACKET_SIZE,
        sha256=entries[31].sha256,
    )
    with pytest.raises(ValueError, match="mapping mismatch"):
        frames.read_packet(crafted)
    assert seen == []
    mounted = frames.FrameEntry(
        ledger_index=32,
        primary_position=32,
        size=frames.PACKET_SIZE,
        sha256=entries[32].sha256,
    )
    with pytest.raises(ValueError, match="mapping mismatch"):
        frames.read_packet(mounted)
    assert seen == []
    assert trap.exists()


def test_read_packet_rejects_invalid_entries_before_any_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frame_fixture: dict[str, Any]
) -> None:
    monkeypatch.setattr(frames, "ROOT", tmp_path / "unused")
    digest = _hex("entry-digest")

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("path accessed for invalid entry")

    monkeypatch.setattr(frames.os, "lstat", forbidden)
    bad_entries: list[object] = [
        None,
        {},
        (31, 31, 307_211, digest),
        "entry",
        frames.FrameEntry(True, 31, 307_211, digest),
        frames.FrameEntry(-1, 0, 307_211, digest),
        frames.FrameEntry(39, 40, 307_211, digest),
        frames.FrameEntry(31, 31.0, 307_211, digest),
        frames.FrameEntry(31, 32, 307_211, digest),
        frames.FrameEntry(32, 32, 307_211, digest),
        frames.FrameEntry(38, 38, 307_211, digest),
        frames.FrameEntry(0, 1, 307_211, digest),
        frames.FrameEntry(0, 0, True, digest),
        frames.FrameEntry(0, 0, 307_210, digest),
        frames.FrameEntry(0, 0, 307_212, digest),
        frames.FrameEntry(0, 0, 307_211.0, digest),
        frames.FrameEntry(0, 0, 307_211, digest.upper()),
        frames.FrameEntry(0, 0, 307_211, digest[:63]),
        frames.FrameEntry(0, 0, 307_211, "g" * 64),
        frames.FrameEntry(0, 0, 307_211, None),
        frames.FrameEntry(0, 0, 307_211, b"x"),
    ]
    for entry in bad_entries:
        with pytest.raises(ValueError, match="^attribution frame packet:") as caught:
            frames.read_packet(entry)  # type: ignore[arg-type]
        assert len(str(caught.value)) <= 200
    assert frame_fixture["index_raw"]


def test_read_packet_path_metadata_codec_and_fatal_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    monkeypatch.setattr(frames, "ROOT", root)
    good_packet = _observation(41)
    manifest = _manifest({31: _sha(good_packet)})
    manifest_raw = _pin_manifest(monkeypatch, manifest)
    index_raw = frames.build_frame_index(manifest_raw)
    entries = frames.parse_frame_index(index_raw, expected_sha256=_sha(index_raw))
    entry = entries[31]
    packet_path = _write_packet(root, 31, good_packet)
    assert frames.read_packet(entry) == good_packet

    def expect_packet_error(message_part: str) -> None:
        with pytest.raises(ValueError, match="^attribution frame packet:") as caught:
            frames.read_packet(entry)
        assert message_part in str(caught.value)
        assert len(str(caught.value)) <= 200

    # Missing and non-directory roots/components.
    with monkeypatch.context() as mp:
        mp.setattr(frames, "ROOT", tmp_path / "missing-root")
        with pytest.raises(FileNotFoundError):
            frames.read_packet(entry)
    file_root = tmp_path / "file-root"
    file_root.write_bytes(b"x")
    with monkeypatch.context() as mp:
        mp.setattr(frames, "ROOT", file_root)
        expect_packet_error("trusted root")
    with monkeypatch.context() as mp:
        broken = tmp_path / "broken-root"
        (broken / "artifacts").parent.mkdir(parents=True, exist_ok=True)
        (broken / "artifacts").write_bytes(b"not a directory")
        mp.setattr(frames, "ROOT", broken)
        expect_packet_error("packet directory component")
    with monkeypatch.context() as mp:
        empty_root = tmp_path / "empty-root"
        (empty_root / "artifacts" / "discovery-v1" / "primary" / "evidence").mkdir(parents=True)
        mp.setattr(frames, "ROOT", empty_root)
        with pytest.raises(FileNotFoundError):
            frames.read_packet(entry)
    with monkeypatch.context() as mp:
        empty_position = tmp_path / "empty-position"
        (empty_position / "artifacts" / "discovery-v1" / "primary" / "evidence" / "000031").mkdir(
            parents=True
        )
        mp.setattr(frames, "ROOT", empty_position)
        with pytest.raises(FileNotFoundError):
            frames.read_packet(entry)
    packet_path.unlink()
    packet_path.mkdir()
    expect_packet_error("regular non-link file")
    packet_path.rmdir()
    packet_path.write_bytes(good_packet)

    # Truncated/excess real files fail metadata size.
    packet_path.write_bytes(good_packet[:-1])
    expect_packet_error("metadata size mismatch")
    packet_path.write_bytes(good_packet + b"x")
    expect_packet_error("metadata size mismatch")

    # Bound read: metadata claims packet size, actual read short/long.
    for content in (good_packet[:-1], good_packet + b"x"):
        packet_path.write_bytes(content)
        real_lstat = os.lstat

        def fake_size_lstat(path: object, *args: object, _real: Any = real_lstat, **kwargs: object) -> Any:
            result = _real(path, *args, **kwargs)
            if Path(path) == packet_path:
                return types.SimpleNamespace(
                    st_mode=stat.S_IFREG | 0o600,
                    st_nlink=1,
                    st_size=frames.PACKET_SIZE,
                    st_file_attributes=0,
                )
            return result

        with monkeypatch.context() as mp:
            mp.setattr(frames.os, "lstat", fake_size_lstat)
            expect_packet_error("read size mismatch")

    # Wrong packet bytes and wrong header (with matching digest for header case).
    packet_path.write_bytes(_observation(42))
    expect_packet_error("SHA-256 mismatch")
    bad_header = b"PRISM-RGB2\n" + good_packet[len(HEADER) :]
    packet_path.write_bytes(bad_header)
    bad_header_entry = frames.FrameEntry(31, 31, frames.PACKET_SIZE, _sha(bad_header))
    with pytest.raises(ValueError, match="codec rejected"):
        frames.read_packet(bad_header_entry)

    # Codec round-trip mismatch.
    packet_path.write_bytes(good_packet)

    class FakeObservation:
        @classmethod
        def from_bytes(cls, data: bytes) -> "FakeObservation":
            assert data == good_packet
            return cls()

        def to_bytes(self) -> bytes:
            return b"not-identical"

    with monkeypatch.context() as mp:
        mp.setattr(frames, "Observation", FakeObservation)
        expect_packet_error("round trip mismatch")

    # Link/reparse rejection on root, directory component and packet file.
    real_lstat = os.lstat

    def root_link_lstat(path: object, *args: object, _real: Any = real_lstat, **kwargs: object) -> Any:
        if Path(path) == root:
            return types.SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0x400)
        return _real(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(frames.os, "lstat", root_link_lstat)
        expect_packet_error("non-link directory")
    component = root / "artifacts" / "discovery-v1"

    def component_link_lstat(path: object, *args: object, _real: Any = real_lstat, **kwargs: object) -> Any:
        if Path(path) == component:
            return types.SimpleNamespace(
                st_mode=stat.S_IFLNK | 0o777, st_file_attributes=0
            )
        return _real(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(frames.os, "lstat", component_link_lstat)
        expect_packet_error("non-link directory")

    def file_variant_lstat(maker: Callable[[], Any]) -> Callable[..., Any]:
        def wrapper(path: object, *args: object, _real: Any = real_lstat, **kwargs: object) -> Any:
            if Path(path) == packet_path:
                return maker()
            return _real(path, *args, **kwargs)

        return wrapper

    with monkeypatch.context() as mp:
        mp.setattr(
            frames.os,
            "lstat",
            file_variant_lstat(
                lambda: types.SimpleNamespace(
                    st_mode=stat.S_IFLNK | 0o777,
                    st_nlink=1,
                    st_size=frames.PACKET_SIZE,
                    st_file_attributes=0,
                )
            ),
        )
        expect_packet_error("regular non-link file")
    with monkeypatch.context() as mp:
        mp.setattr(
            frames.os,
            "lstat",
            file_variant_lstat(
                lambda: types.SimpleNamespace(
                    st_mode=stat.S_IFREG | 0o600,
                    st_nlink=2,
                    st_size=frames.PACKET_SIZE,
                    st_file_attributes=0,
                )
            ),
        )
        expect_packet_error("regular non-link file")

    # Fatal OSError, MemoryError and cancellation propagation.
    def raising_lstat(*args: object, **kwargs: object) -> Any:
        raise PermissionError("denied")

    with monkeypatch.context() as mp:
        mp.setattr(frames.os, "lstat", raising_lstat)
        with pytest.raises(PermissionError):
            frames.read_packet(entry)

    def raise_memory(data: bytes) -> Any:
        raise MemoryError("synthetic")

    with monkeypatch.context() as mp:
        mp.setattr(frames.Observation, "from_bytes", raise_memory)
        with pytest.raises(MemoryError):
            frames.read_packet(entry)

    def raise_cancel(data: bytes) -> Any:
        raise KeyboardInterrupt()

    with monkeypatch.context() as mp:
        mp.setattr(frames.Observation, "from_bytes", raise_cancel)
        with pytest.raises(KeyboardInterrupt):
            frames.read_packet(entry)


def test_build_and_parse_leave_memory_and_cancellation_fatal(
    frame_fixture: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_raw = frame_fixture["manifest_raw"]
    index_raw = frame_fixture["index_raw"]
    index_sha = frame_fixture["index_sha"]

    def raise_memory(*args: object, **kwargs: object) -> Any:
        raise MemoryError("synthetic")

    with monkeypatch.context() as mp:
        mp.setattr(frames._ledger, "_canonical", raise_memory)
        with pytest.raises(MemoryError):
            frames.build_frame_index(manifest_raw)
        with pytest.raises(MemoryError):
            frames.parse_frame_index(index_raw, expected_sha256=index_sha)

    def raise_cancel(*args: object, **kwargs: object) -> Any:
        raise KeyboardInterrupt()

    with monkeypatch.context() as mp:
        mp.setattr(frames._ledger, "_loads_strict", raise_cancel)
        with pytest.raises(KeyboardInterrupt):
            frames.build_frame_index(manifest_raw)
        with pytest.raises(KeyboardInterrupt):
            frames.parse_frame_index(index_raw, expected_sha256=index_sha)


# ---------------------------------------------------------------------------
# Fresh interpreter isolation
# ---------------------------------------------------------------------------


def test_fresh_interpreter_blind_import_isolation() -> None:
    script = r"""
import json, sys
sys.path.insert(0, __SRC__)
import prism.attribution_frames as frames
assert frames.MANIFEST_BYTES == 48302
assert frames.INDEX_BYTES == 5370
for bad in (b"{}", b"x" * 48302):
    try:
        frames.build_frame_index(bad)
    except ValueError as exc:
        assert str(exc).startswith("attribution frame index:")
    else:
        raise AssertionError("expected ValueError")
forbidden_prefixes = (
    "prism.discovery",
    "prism.discovery_audit",
    "prism.discovery_episode",
    "prism.discovery_preflight",
    "prism.discovery_report",
    "prism.discovery_runner",
    "prism.pilot",
    "prism.detector",
    "prism.controller",
    "prism.world",
    "prism.scenario",
    "prism.attribution_snapshot",
    "prism.attribution_arm",
    "prism.attribution_edits",
    "prism.attribution_oracle",
    "prism.attribution_replay",
    "prism.attribution_response",
    "prism.attribution_transport",
    "prism._reference_worker",
    "prism._action_worker",
    "prism._detector_worker",
    "mujoco",
    "torch",
    "onnxruntime",
    "cv2",
    "research",
)
loaded = sorted(
    name
    for name in sys.modules
    if name == "research"
    or name.startswith("research.")
    or any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden_prefixes)
)
loaded = [name for name in loaded if name != "prism.attribution_frames"]
print(json.dumps(loaded))
assert not loaded
"""
    script = script.replace("__SRC__", repr(str(ROOT / "src")))
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True,
        timeout=60.0,
        cwd=tempfile.gettempdir(),
        env=_clean_env(),
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", "replace")
    assert completed.stderr == b""
    assert completed.stdout.strip() == b"[]"
