"""Synthetic-fixture tests for PRISM-TASK-0030 one durable blind-reference callback.

Only disposable synthetic frame trees, synthetic observation packets, fake transports,
temporary ledger evidence directories and one small disposable real ledger.run control are
used. No real/archived inputs, snapshots, predictions, masks, outcomes, experiments or
production data are read or written. Real bounded reference child calls use artificial RGB
packets only.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from prism import attribution_blind as blind
from prism import attribution_frames as frames
from prism import attribution_response as response
from prism import attribution_transport as transport
from prism import ledger
from prism.observation import Observation

ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = ROOT / "src" / "prism" / "attribution_blind.py"
INDEX_SHA = "b" * 64
OTHER_SHA = "a" * 64
UTC_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z$")

START_KEYS = {
    "schema",
    "kind",
    "ledger_index",
    "primary_position",
    "index_sha256",
    "unit_sha256",
    "packet_size",
    "packet_sha256",
    "started_utc",
    "monotonic_start",
    "effective_deadline",
}
EXCHANGE_KEYS = {
    "schema",
    "status",
    "stdout_overflow",
    "stderr_overflow",
    "input_bytes_sent",
    "exit_code",
    "elapsed",
    "diagnostic",
    "stdout_size",
    "stdout_sha256",
    "stderr_size",
    "stderr_sha256",
    "start_sha256",
    "returned_monotonic",
    "returned_before_cutoff",
}
RESULT_KEYS = {
    "schema",
    "exchange_sha256",
    "disposition",
    "validation_category",
    "diagnostic",
    "box",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _observation(rgb: np.ndarray) -> Observation:
    return Observation.from_rgb(np.ascontiguousarray(rgb, dtype=np.uint8))


def _frame() -> np.ndarray:
    return np.zeros((320, 320, 3), dtype=np.uint8)


def _paint_disk(
    rgb: np.ndarray,
    center_col: int,
    center_row: int,
    radius: int,
    color: tuple[int, int, int],
) -> None:
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= radius * radius:
                col, row = center_col + dx, center_row + dy
                if 0 <= col < 320 and 0 <= row < 320:
                    rgb[row, col] = color


EMPTY_PACKET = _observation(_frame()).to_bytes()
EMPTY_SHA = _sha(EMPTY_PACKET)


def _entry(ledger_index: int, packet: bytes = EMPTY_PACKET) -> frames.FrameEntry:
    primary = ledger_index if ledger_index < 32 else ledger_index + 1
    return frames.FrameEntry(
        ledger_index=ledger_index,
        primary_position=primary,
        size=frames.PACKET_SIZE,
        sha256=_sha(packet),
    )


def _unit_dir(base: Path, ledger_index: int) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    evidence = base / "evidence"
    evidence.mkdir(exist_ok=True)
    directory = evidence / f"{ledger_index:06d}"
    directory.mkdir()
    return directory


def _read_file(directory: Path, name: str) -> bytes:
    return (directory / name).read_bytes()


def _load_canonical(directory: Path, name: str) -> dict:
    raw = _read_file(directory, name)
    assert b"\n" not in raw
    parsed = ledger._loads_strict(raw, name)
    assert type(parsed) is dict
    assert ledger._canonical(parsed) == raw
    return parsed


def _names(directory: Path) -> list[str]:
    return sorted(entry.name for entry in directory.iterdir())


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now
        self.reads = 0

    def __call__(self) -> float:
        self.reads += 1
        return self.now


class SeqClock:
    def __init__(self, *values: float) -> None:
        self.values = list(values)
        self.index = 0
        self.reads = 0

    def __call__(self) -> float:
        self.reads += 1
        if not self.values:
            return 1000.0
        value = self.values[min(self.index, len(self.values) - 1)]
        self.index += 1
        return value


def _patch_packet(
    monkeypatch: pytest.MonkeyPatch, packet: bytes = EMPTY_PACKET
) -> list[frames.FrameEntry]:
    reads: list[frames.FrameEntry] = []

    def fake_read(entry: frames.FrameEntry) -> bytes:
        reads.append(entry)
        return packet

    monkeypatch.setattr(frames, "read_packet", fake_read)
    return reads


def _patch_exchange(
    monkeypatch: pytest.MonkeyPatch,
    responder: Callable[[str, bytes, float], transport.Exchange],
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_exchange(kind: str, payload: bytes, *, deadline: float) -> transport.Exchange:
        calls.append({"kind": kind, "payload": payload, "deadline": deadline})
        return responder(kind, payload, deadline)

    monkeypatch.setattr(transport, "exchange", fake_exchange)
    return calls


def _exchange(raw: bytes, *, packet_len: int = len(EMPTY_PACKET), **overrides: object) -> transport.Exchange:
    fields: dict[str, object] = {
        "status": "ok",
        "stdout": raw,
        "stderr": b"",
        "stdout_overflow": False,
        "stderr_overflow": False,
        "input_bytes_sent": packet_len,
        "exit_code": 0,
        "elapsed": 0.25,
        "diagnostic": None,
    }
    fields.update(overrides)
    return transport.Exchange(**fields)


def _raw_reply(obj: dict, *, sort_keys: bool = True) -> bytes:
    return (
        json.dumps(
            obj,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=sort_keys,
            ensure_ascii=True,
        ).encode("utf-8")
        + b"\n"
    )


def _fit_component(
    *,
    center: tuple[float, float] = (160.0, 160.0),
    radius: float = 10.0,
    pixel_count: int = 64,
    channel: int = 0,
) -> dict:
    cx, cy = center
    return {
        "pixel_count": pixel_count,
        "channel": channel,
        "status": "accepted",
        "hull_vertices": 12,
        "center": [cx, cy],
        "radius": radius,
        "rms": 0.5,
        "max_residual": 1.0,
        "coverage_deg": 270.0,
        "area_fraction": float(pixel_count) / (math.pi * radius * radius),
        "box_xyxy": [cx - radius, cy - radius, cx + radius, cy + radius],
    }


def _reply_object(packet: bytes, state: str) -> dict:
    digest = _sha(packet)
    if state == "unique":
        components = [_fit_component()]
        box: list[float] | None = list(components[0]["box_xyxy"])
    elif state == "ambiguous":
        components = [
            _fit_component(center=(80.0, 80.0)),
            _fit_component(center=(240.0, 240.0), channel=1),
        ]
        box = None
    else:
        components = []
        box = None
    return {
        "schema": response.SCHEMA,
        "observation_sha256": digest,
        "state": state,
        "box": box,
        "components": components,
    }


def _valid_reply(packet: bytes, state: str) -> bytes:
    return _raw_reply(_reply_object(packet, state))


def _valid_exchange(packet: bytes = EMPTY_PACKET) -> transport.Exchange:
    return _exchange(_valid_reply(packet, "unsupported"), packet_len=len(packet))


def _validation_category(message: str) -> str:
    prefix = "reference response "
    assert message.startswith(prefix)
    rest = message[len(prefix) :]
    separator = rest.find(": ")
    assert separator > 0
    return rest[:separator]


def _assert_evidence(directory: Path, entry: frames.FrameEntry, expected_disposition: str) -> dict:
    names = _names(directory)
    assert set(names) == {
        "start.json",
        "stdout.bin",
        "stderr.bin",
        "exchange.json",
        "result.json",
    }
    start = _load_canonical(directory, "start.json")
    exchange = _load_canonical(directory, "exchange.json")
    result = _load_canonical(directory, "result.json")
    assert set(start) == START_KEYS
    assert set(exchange) == EXCHANGE_KEYS
    assert set(result) == RESULT_KEYS
    assert start["schema"] == blind.START_SCHEMA
    assert start["kind"] == "reference"
    assert start["ledger_index"] == entry.ledger_index
    assert start["primary_position"] == entry.primary_position
    assert start["index_sha256"] == INDEX_SHA
    assert start["unit_sha256"] == entry.unit_sha256
    assert start["packet_size"] == entry.size
    assert start["packet_sha256"] == entry.sha256
    assert UTC_RE.fullmatch(start["started_utc"])
    assert exchange["schema"] == blind.EXCHANGE_SCHEMA
    assert result["schema"] == blind.RESULT_SCHEMA
    assert result["disposition"] == expected_disposition
    assert exchange["start_sha256"] == _sha(_read_file(directory, "start.json"))
    assert result["exchange_sha256"] == _sha(_read_file(directory, "exchange.json"))
    stdout_bytes = _read_file(directory, "stdout.bin")
    stderr_bytes = _read_file(directory, "stderr.bin")
    assert exchange["stdout_size"] == len(stdout_bytes)
    assert exchange["stdout_sha256"] == _sha(stdout_bytes)
    assert exchange["stderr_size"] == len(stderr_bytes)
    assert exchange["stderr_sha256"] == _sha(stderr_bytes)
    assert len(_read_file(directory, "start.json")) + len(_read_file(directory, "exchange.json")) + len(
        _read_file(directory, "result.json")
    ) <= blind.MAX_METADATA_BYTES
    assert sum(len(_read_file(directory, name)) for name in names) <= blind.MAX_UNIT_BYTES
    return {"start": start, "exchange": exchange, "result": result, "stdout": stdout_bytes, "stderr": stderr_bytes}


# ---------------------------------------------------------------------------
# Contract, imports and fresh interpreter isolation
# ---------------------------------------------------------------------------


def test_signature_public_api_and_import_boundary() -> None:
    signature = inspect.signature(blind.record_blind)
    assert list(signature.parameters) == ["entry", "index_sha256", "directory", "deadline"]
    for parameter in signature.parameters.values():
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is inspect.Parameter.empty
    assert signature.return_annotation in (None, "None")
    assert blind.__all__ == ("record_blind",)
    source = SRC_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "prism":
                imports.update(f"prism.{alias.name}" for alias in node.names)
            else:
                imports.update(alias.name if module == "" else f"{module}.{alias.name}" for alias in node.names)
                if module:
                    imports.add(module)
    assert imports <= {
        "__future__",
        "__future__.annotations",
        "math",
        "os",
        "stat",
        "time",
        "pathlib",
        "pathlib.Path",
        "prism.attribution_frames",
        "prism.attribution_response",
        "prism.attribution_transport",
        "prism.ledger",
    }
    for forbidden in (
        "assess",
        "subprocess",
        "inspect_run",
        "eval",
        "exec",
        "compile",
        "__import__",
    ):
        assert forbidden not in source


def test_fresh_interpreter_import_isolation() -> None:
    script = r"""
import json, sys
sys.path.insert(0, __SRC__)
import prism.attribution_blind as blind
assert callable(blind.record_blind)
allowed = {
    "prism",
    "prism.attribution_blind",
    "prism.attribution_frames",
    "prism.attribution_response",
    "prism.attribution_transport",
    "prism.ledger",
    "prism.observation",
}
loaded_prism = sorted(name for name in sys.modules if name == "prism" or name.startswith("prism."))
assert set(loaded_prism) <= allowed, loaded_prism
forbidden_prefixes = (
    "prism.discovery",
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
    or any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden_prefixes)
)
print(json.dumps(loaded))
assert not loaded, loaded
"""
    script = script.replace("__SRC__", repr(str(ROOT / "src")))
    env = {key: os.environ[key] for key in ("SystemRoot", "windir", "TEMP", "TMP", "TMPDIR") if key in os.environ}
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True,
        timeout=60.0,
        cwd=tempfile.gettempdir(),
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", "replace")
    assert completed.stderr == b""
    assert completed.stdout.strip() == b"[]"


# ---------------------------------------------------------------------------
# Argument, directory and path validation
# ---------------------------------------------------------------------------


def test_invalid_deadlines_rejected_without_touching_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    clock = Clock()
    monkeypatch.setattr(blind, "_monotonic", clock)
    reads = _patch_packet(monkeypatch)
    calls = _patch_exchange(monkeypatch, lambda *a: _valid_exchange(EMPTY_PACKET))
    bad_values: list[object] = [
        True,
        False,
        "1000",
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
        [1000.0],
    ]
    for value in bad_values:
        with pytest.raises(OSError) as caught:
            blind.record_blind(
                entry=entry,
                index_sha256=INDEX_SHA,
                directory=directory,
                deadline=value,
            )
        assert isinstance(caught.value.__cause__, ValueError)
        assert _names(directory) == []
    assert reads == [] and calls == []


def test_invalid_entry_index_and_directory_do_not_write_or_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    monkeypatch.setattr(blind, "_monotonic", clock)
    reads = _patch_packet(monkeypatch)
    calls = _patch_exchange(monkeypatch, lambda *a: _valid_exchange(EMPTY_PACKET))
    valid_entry = _entry(0)
    bad_entries: list[object] = [
        None,
        "entry",
        object(),
        frames.FrameEntry(True, 1, frames.PACKET_SIZE, EMPTY_SHA),
        frames.FrameEntry(0, 1, frames.PACKET_SIZE, EMPTY_SHA),
        frames.FrameEntry(-1, 0, frames.PACKET_SIZE, EMPTY_SHA),
        frames.FrameEntry(39, 40, frames.PACKET_SIZE, EMPTY_SHA),
        frames.FrameEntry(32, 33, frames.PACKET_SIZE, "A" * 64),
        frames.FrameEntry(0, 0, frames.PACKET_SIZE - 1, EMPTY_SHA),
    ]
    for position, value in enumerate(bad_entries):
        directory = _unit_dir(tmp_path / "entries" / str(position), 0)
        with pytest.raises(OSError):
            blind.record_blind(entry=value, index_sha256=INDEX_SHA, directory=directory, deadline=1100.0)
        assert _names(directory) == []
    for position, index_value in enumerate((None, True, b"x" * 64, "a" * 63, "A" * 64, "g" * 64, 123)):
        directory = _unit_dir(tmp_path / "indexes" / str(position), 0)
        with pytest.raises(OSError):
            blind.record_blind(
                entry=valid_entry,
                index_sha256=index_value,
                directory=directory,
                deadline=1100.0,
            )
        assert _names(directory) == []
    assert reads == [] and calls == []


def test_directory_must_be_exact_absolute_under_evidence_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(blind, "_monotonic", Clock())
    reads = _patch_packet(monkeypatch)
    calls = _patch_exchange(monkeypatch, lambda *a: _valid_exchange(EMPTY_PACKET))
    valid_dir = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    bad_directories: list[object] = [
        str(valid_dir),
        types.SimpleNamespace(),
        Path("evidence/000000"),
        tmp_path / "root" / "evidence" / "000001",
        tmp_path / "root" / "evidence" / "notanindex",
        tmp_path / "root" / "other" / "000000",
        tmp_path / "root" / "evidence" / "000000" / "nested",
        tmp_path / "root" / "evidence" / ".." / "evidence" / "000000",
        tmp_path / "root" / "evidence" / "000000" / "..",
    ]
    for directory in bad_directories:
        with pytest.raises(OSError):
            blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=1100.0)
    assert reads == [] and calls == []
    assert _names(valid_dir) == []


def test_directory_32_uses_ledger_directory_not_primary_position_and_missing_is_not_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(blind, "_monotonic", Clock())
    reads = _patch_packet(monkeypatch)
    calls = _patch_exchange(monkeypatch, lambda *a: _valid_exchange(EMPTY_PACKET))
    entry32 = _entry(32)
    wrong_primary = _unit_dir(tmp_path / "wrong", 33)
    with pytest.raises(OSError):
        blind.record_blind(entry=entry32, index_sha256=INDEX_SHA, directory=wrong_primary, deadline=1100.0)
    assert _names(wrong_primary) == []
    missing = tmp_path / "missing" / "evidence" / "000032"
    with pytest.raises(OSError):
        blind.record_blind(entry=entry32, index_sha256=INDEX_SHA, directory=missing, deadline=1100.0)
    assert not missing.exists()
    file_path = tmp_path / "file" / "evidence" / "000032"
    file_path.parent.mkdir(parents=True)
    file_path.write_bytes(b"file-content")
    with pytest.raises(OSError):
        blind.record_blind(entry=entry32, index_sha256=INDEX_SHA, directory=file_path, deadline=1100.0)
    assert file_path.read_bytes() == b"file-content"
    assert reads == [] and calls == []
    right = _unit_dir(tmp_path / "right", 32)
    result = _patch_exchange(monkeypatch, lambda *a: _valid_exchange(EMPTY_PACKET))
    blind.record_blind(entry=entry32, index_sha256=INDEX_SHA, directory=right, deadline=1100.0)
    assert len(result) == 1
    data = _assert_evidence(right, entry32, "unsupported")
    assert data["start"]["ledger_index"] == 32 and data["start"]["primary_position"] == 33


def test_directory_nonempty_missing_and_linklike_components_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(blind, "_monotonic", Clock())
    reads = _patch_packet(monkeypatch)
    calls = _patch_exchange(monkeypatch, lambda *a: _valid_exchange(EMPTY_PACKET))
    entry = _entry(0)
    nonempty = _unit_dir(tmp_path / "nonempty", 0)
    (nonempty / "existing.txt").write_bytes(b"keep")
    with pytest.raises(OSError):
        blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=nonempty, deadline=1100.0)
    assert (nonempty / "existing.txt").read_bytes() == b"keep"
    assert _names(nonempty) == ["existing.txt"]
    parent = _unit_dir(tmp_path / "links", 0)
    real_lstat = os.lstat

    def link_lstat(path: object, *args: object, _real: Any = real_lstat, **kwargs: object) -> Any:
        if Path(path) == parent:
            return types.SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_file_attributes=0)
        return _real(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(blind.os, "lstat", link_lstat)
        with pytest.raises(OSError):
            blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=parent, deadline=1100.0)
    assert _names(parent) == []
    ancestor = tmp_path / "reparse" / "evidence" / "000000"
    ancestor.mkdir(parents=True)
    ancestor_root = tmp_path / "reparse" / "evidence"
    def reparse_lstat(path: object, *args: object, _real: Any = real_lstat, **kwargs: object) -> Any:
        if Path(path) == ancestor_root:
            return types.SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0x400)
        return _real(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(blind.os, "lstat", reparse_lstat)
        with pytest.raises(OSError):
            blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=ancestor, deadline=1100.0)
    assert _names(ancestor) == []
    assert reads == [] and calls == []


# ---------------------------------------------------------------------------
# Normal callback states, evidence files and digest chain
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state", ["unique", "ambiguous", "unsupported"])
def test_fake_exchange_records_fixed_evidence_and_digest_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    clock = Clock(1000.0)
    monkeypatch.setattr(blind, "_monotonic", clock)
    reads = _patch_packet(monkeypatch)
    raw = _valid_reply(EMPTY_PACKET, state)
    result_exchange = _exchange(raw)
    calls = _patch_exchange(monkeypatch, lambda *a: result_exchange)
    assert blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0) is None
    assert reads == [entry]
    assert len(calls) == 1
    assert calls[0]["kind"] == "reference"
    assert calls[0]["payload"] == EMPTY_PACKET
    assert calls[0]["deadline"] == 1060.0
    data = _assert_evidence(directory, entry, state)
    start = data["start"]
    exchange = data["exchange"]
    result = data["result"]
    assert start["monotonic_start"] == 1000.0
    assert start["effective_deadline"] == 1060.0
    assert exchange["status"] == "ok"
    assert exchange["stdout_overflow"] is False and exchange["stderr_overflow"] is False
    assert exchange["input_bytes_sent"] == len(EMPTY_PACKET)
    assert exchange["exit_code"] == 0
    assert exchange["elapsed"] == 0.25
    assert exchange["diagnostic"] is None
    assert exchange["returned_monotonic"] == 1000.0
    assert exchange["returned_before_cutoff"] is True
    assert data["stdout"] == raw
    assert data["stderr"] == b""
    assert result["validation_category"] is None
    assert result["diagnostic"] is None
    if state == "unique":
        assert result["box"] == _reply_object(EMPTY_PACKET, "unique")["box"]
    else:
        assert result["box"] is None


def test_fixed_write_order_exclusive_flags_fsync_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)
    _patch_exchange(monkeypatch, lambda *a: _exchange(_valid_reply(EMPTY_PACKET, "unique")))
    events: list[tuple[str, str]] = []
    flags_seen: dict[str, tuple[int, int]] = {}
    fd_names: dict[int, str] = {}
    real_open = os.open
    real_write = os.write
    real_fsync = os.fsync
    real_close = os.close

    def tracked_open(path: object, flags: int, mode: int = 0o777, *args: object, **kwargs: object) -> int:
        name = Path(path).name
        fd = real_open(path, flags, mode, *args, **kwargs)
        flags_seen[name] = (flags, mode)
        fd_names[fd] = name
        events.append(("open", name))
        return fd

    def tracked_write(fd: int, data: object) -> int:
        name = fd_names[fd]
        written = real_write(fd, data)
        events.append(("write", name))
        return written

    def tracked_fsync(fd: int) -> None:
        name = fd_names[fd]
        real_fsync(fd)
        events.append(("fsync", name))

    def tracked_close(fd: int) -> None:
        name = fd_names.pop(fd)
        real_close(fd)
        events.append(("close", name))

    with monkeypatch.context() as mp:
        mp.setattr(blind.os, "open", tracked_open)
        mp.setattr(blind.os, "write", tracked_write)
        mp.setattr(blind.os, "fsync", tracked_fsync)
        mp.setattr(blind.os, "close", tracked_close)
        blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    order = ["start.json", "stdout.bin", "stderr.bin", "exchange.json", "result.json"]
    grouped: list[str] = []
    for event, name in events:
        if event == "open":
            grouped.append(name)
    assert grouped == order
    for name in order:
        positions = [index for index, item in enumerate(events) if item[1] == name]
        names_in_order = [events[index][0] for index in positions]
        assert names_in_order[0] == "open"
        assert names_in_order[-2:] == ["fsync", "close"]
        expected_size = len(_read_file(directory, name))
        assert names_in_order.count("write") == (1 if expected_size > 0 else 0)
        flags, mode = flags_seen[name]
        assert flags & (os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)) == (
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        )
        assert mode == 0o600


def test_ledger_index_32_maps_to_primary_33_in_start_and_unit_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 32)
    entry = _entry(32)
    monkeypatch.setattr(blind, "_monotonic", Clock(500.0))
    _patch_packet(monkeypatch)
    _patch_exchange(monkeypatch, lambda *a: _exchange(_valid_reply(EMPTY_PACKET, "unsupported")))
    blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=1000.0)
    data = _assert_evidence(directory, entry, "unsupported")
    expected_unit = _sha(
        ledger._canonical(
            {
                "ledger_index": 32,
                "primary_position": 33,
                "size": frames.PACKET_SIZE,
                "sha256": EMPTY_SHA,
            }
        )
    )
    assert data["start"]["unit_sha256"] == expected_unit
    assert data["start"]["primary_position"] == 33
    assert data["start"]["effective_deadline"] == 560.0
    assert data["exchange"]["returned_before_cutoff"] is True


def test_real_reference_child_artificial_packets_valid_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unique = _frame()
    _paint_disk(unique, 160, 160, 25, (200, 0, 0))
    ambiguous = _frame()
    _paint_disk(ambiguous, 220, 80, 25, (200, 0, 0))
    _paint_disk(ambiguous, 80, 220, 25, (0, 150, 150))
    unsupported = _frame()
    cases = [
        ("unique", unique),
        ("ambiguous", ambiguous),
        ("unsupported", unsupported),
    ]
    for state, rgb in cases:
        packet = _observation(rgb).to_bytes()
        assert len(packet) == frames.PACKET_SIZE
        entry = _entry(0, packet)
        case_root = tmp_path / f"real-{state}"
        packet_dir = (
            case_root
            / "artifacts"
            / "discovery-v1"
            / "primary"
            / "evidence"
            / f"{entry.primary_position:06d}"
        )
        packet_dir.mkdir(parents=True)
        (packet_dir / "observation.bin").write_bytes(packet)
        directory = _unit_dir(case_root, entry.ledger_index)
        with monkeypatch.context() as mp:
            mp.setattr(frames, "ROOT", case_root)
            deadline = time.monotonic() + 30.0
            assert blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=deadline) is None
        data = _assert_evidence(directory, entry, state)
        assert data["exchange"]["status"] == "ok"
        assert data["exchange"]["returned_before_cutoff"] is True
        assert data["stdout"].endswith(b"\n") and data["stdout"].count(b"\n") == 1
        parsed_reply = json.loads(data["stdout"].decode("utf-8"))
        assert parsed_reply["observation_sha256"] == _sha(packet)
        assert parsed_reply["state"] == state
        assert data["result"]["validation_category"] is None
        assert data["result"]["diagnostic"] is None
        if state == "unique":
            assert data["result"]["box"] == parsed_reply["box"]
            assert isinstance(data["result"]["box"], list) and len(data["result"]["box"]) == 4
        else:
            assert data["result"]["box"] is None


# ---------------------------------------------------------------------------
# Persistence before validation and invalid reply categories
# ---------------------------------------------------------------------------


def test_raw_bytes_and_exchange_persisted_before_0027_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)
    raw = _valid_reply(EMPTY_PACKET, "unique")
    result_exchange = _exchange(raw)
    calls = _patch_exchange(monkeypatch, lambda *a: result_exchange)
    seen: dict[str, Any] = {}
    real_validate = response.validate_reference

    def spy(packet: bytes, result: transport.Exchange) -> dict:
        assert packet == EMPTY_PACKET and result is result_exchange
        seen["names"] = _names(directory)
        seen["start"] = _read_file(directory, "start.json")
        seen["stdout"] = _read_file(directory, "stdout.bin")
        seen["stderr"] = _read_file(directory, "stderr.bin")
        seen["exchange"] = _read_file(directory, "exchange.json")
        assert not (directory / "result.json").exists()
        return real_validate(packet, result)

    with monkeypatch.context() as mp:
        mp.setattr(response, "validate_reference", spy)
        blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    assert seen["names"] == ["exchange.json", "start.json", "stderr.bin", "stdout.bin"]
    assert seen["stdout"] == raw
    assert seen["stderr"] == b""
    assert ledger._sha(seen["start"]) == _load_canonical(directory, "exchange.json")["start_sha256"]
    assert ledger._sha(seen["exchange"]) == _load_canonical(directory, "result.json")["exchange_sha256"]
    assert len(calls) == 1


def _invalid_reply_cases() -> list[tuple[str, bytes, str]]:
    valid = _reply_object(EMPTY_PACKET, "unique")
    wrong_schema = {"schema": response.SCHEMA}
    wrong_digest = dict(valid, observation_sha256="0" * 64)
    wrong_state = dict(valid, state="ambiguous", box=None)
    bad_component = dict(valid)
    bad_component["components"] = [dict(valid["components"][0], box_xyxy=[1.0, 1.0, 2.0, 2.0])]
    return [
        ("empty", b"", "framing"),
        ("not-json", b"not json\n", "framing"),
        ("two-lines", _valid_reply(EMPTY_PACKET, "unique") + b"{}", "framing"),
        ("schema", _raw_reply(wrong_schema), "schema"),
        ("digest", _raw_reply(wrong_digest), "digest"),
        ("state", _raw_reply(wrong_state), "state"),
        ("component", _raw_reply(bad_component), "component/metric"),
    ]


@pytest.mark.parametrize("label,raw,expected_category", _invalid_reply_cases())
def test_malformed_reply_categories_and_exact_original_diagnostic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    raw: bytes,
    expected_category: str,
) -> None:
    directory = _unit_dir(tmp_path / label, 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)
    result_exchange = _exchange(raw)
    calls = _patch_exchange(monkeypatch, lambda *a: result_exchange)
    try:
        response.validate_reference(EMPTY_PACKET, result_exchange)
    except ValueError as exc:
        expected_text = str(exc)
        assert type(exc) is ValueError
        assert _validation_category(expected_text) == expected_category
    else:
        raise AssertionError("expected 0027 rejection")
    assert blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0) is None
    assert len(calls) == 1
    data = _assert_evidence(directory, entry, "unavailable_reply_invalid")
    assert data["stdout"] == raw
    assert data["result"]["validation_category"] == expected_category
    assert data["result"]["diagnostic"] == expected_text
    assert data["result"]["box"] is None


def test_validation_error_text_and_category_preserved_for_hash_set_variation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)
    _patch_exchange(monkeypatch, lambda *a: _exchange(_valid_reply(EMPTY_PACKET, "unique")))
    first_text = "reference response component/metric: components[0].radius must be null for this status"
    second_text = "reference response component/metric: components[0].center must be null for this status"

    def first(packet: bytes, result: transport.Exchange) -> dict:
        raise ValueError(first_text)

    with monkeypatch.context() as mp:
        mp.setattr(response, "validate_reference", first)
        blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    data = _assert_evidence(directory, entry, "unavailable_reply_invalid")
    assert data["result"]["validation_category"] == "component/metric"
    assert data["result"]["diagnostic"] == first_text
    second_dir = _unit_dir(tmp_path / "root2", 0)
    def second(packet: bytes, result: transport.Exchange) -> dict:
        raise ValueError(second_text)

    with monkeypatch.context() as mp:
        mp.setattr(response, "validate_reference", second)
        blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=second_dir, deadline=2000.0)
    data2 = _assert_evidence(second_dir, entry, "unavailable_reply_invalid")
    assert data2["result"]["validation_category"] == "component/metric"
    assert data2["result"]["diagnostic"] == second_text
    assert data2["result"]["diagnostic"] != data["result"]["diagnostic"]


# ---------------------------------------------------------------------------
# Transport failure classification, late return and diagnostics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_id,overrides,expected_category,substrings",
    [
        (
            "timeout",
            {"status": "timeout", "stdout": b"", "exit_code": None, "input_bytes_sent": 0, "diagnostic": "effective deadline reached"},
            "status",
            ["status: timeout", "diagnostic: effective deadline reached"],
        ),
        (
            "output_overflow",
            {"status": "output_overflow", "stdout_overflow": True, "diagnostic": "output cap exceeded"},
            "status",
            ["status: output_overflow", "overflow: stdout_overflow=true", "diagnostic: output cap exceeded"],
        ),
        (
            "io_error",
            {"status": "io_error", "stdout": b"part", "diagnostic": "ReadFile failed"},
            "status",
            ["status: io_error", "diagnostic: ReadFile failed"],
        ),
        (
            "input_pipe_closed",
            {"status": "input_pipe_closed", "input_bytes_sent": 3, "diagnostic": "stdin closed"},
            "status",
            ["status: input_pipe_closed", "input: input_bytes_sent=3", "diagnostic: stdin closed"],
        ),
        (
            "nonzero_exit",
            {"status": "nonzero_exit", "stdout": b"", "stderr": b"trace", "exit_code": 7, "diagnostic": "child exited with code 7"},
            "status",
            ["status: nonzero_exit", "stderr: stderr_bytes=5", "exit_code: exit_code=7"],
        ),
        (
            "ok_stderr",
            {"status": "ok", "stderr": b"warn"},
            "stderr",
            ["stderr: stderr_bytes=4"],
        ),
        (
            "ok_exit",
            {"status": "ok", "exit_code": 3},
            "exit_code",
            ["exit_code: exit_code=3"],
        ),
        (
            "ok_input",
            {"status": "ok", "input_bytes_sent": 5},
            "input",
            ["input: input_bytes_sent=5"],
        ),
        (
            "ok_diagnostic",
            {"status": "ok", "diagnostic": "late warning"},
            "diagnostic",
            ["diagnostic: late warning"],
        ),
        (
            "ok_elapsed_over",
            {"status": "ok", "elapsed": 60.5},
            "elapsed",
            ["elapsed: elapsed=60.5"],
        ),
        (
            "ok_stderr_overflow",
            {"status": "ok", "stderr_overflow": True},
            "overflow",
            ["overflow: stderr_overflow=true"],
        ),
    ],
)
def test_timely_transport_failures_are_unavailable_with_distinct_diagnostics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    overrides: dict[str, object],
    expected_category: str,
    substrings: list[str],
) -> None:
    directory = _unit_dir(tmp_path / case_id, 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)
    raw = b"raw-out"
    result_exchange = _exchange(raw, **overrides)
    calls = _patch_exchange(monkeypatch, lambda *a: result_exchange)
    assert blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0) is None
    assert len(calls) == 1
    data = _assert_evidence(directory, entry, "unavailable_transport")
    assert data["stdout"] == result_exchange.stdout
    assert data["stderr"] == result_exchange.stderr
    assert data["exchange"]["status"] == result_exchange.status
    assert data["exchange"]["stdout_overflow"] is result_exchange.stdout_overflow
    assert data["exchange"]["stderr_overflow"] is result_exchange.stderr_overflow
    assert data["exchange"]["input_bytes_sent"] == result_exchange.input_bytes_sent
    assert data["exchange"]["exit_code"] == result_exchange.exit_code
    assert data["exchange"]["elapsed"] == result_exchange.elapsed
    assert data["exchange"]["diagnostic"] == result_exchange.diagnostic
    assert data["exchange"]["returned_before_cutoff"] is True
    assert data["result"]["validation_category"] == expected_category
    assert data["result"]["box"] is None
    for substring in substrings:
        assert substring in data["result"]["diagnostic"]


@pytest.mark.parametrize("returned_at", [1060.0, 1061.5])
def test_late_return_is_unavailable_transport_and_never_validated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returned_at: float
) -> None:
    directory = _unit_dir(tmp_path / str(returned_at), 0)
    entry = _entry(0)
    clock = Clock(1000.0)
    monkeypatch.setattr(blind, "_monotonic", clock)
    _patch_packet(monkeypatch)

    def responder(kind: str, payload: bytes, deadline: float) -> transport.Exchange:
        assert kind == "reference" and deadline == 1060.0
        clock.now = returned_at
        return _exchange(_valid_reply(EMPTY_PACKET, "unique"))

    calls = _patch_exchange(monkeypatch, responder)

    def must_not_validate(packet: bytes, result: transport.Exchange) -> dict:
        raise AssertionError("late reply must not be validated")

    with monkeypatch.context() as mp:
        mp.setattr(response, "validate_reference", must_not_validate)
        assert blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=1200.0) is None
    assert len(calls) == 1
    data = _assert_evidence(directory, entry, "unavailable_transport")
    assert data["start"]["effective_deadline"] == 1060.0
    assert data["exchange"]["returned_monotonic"] == returned_at
    assert data["exchange"]["returned_before_cutoff"] is False
    assert data["result"]["validation_category"] == "deadline"
    assert "deadline: returned at or after effective cutoff" in data["result"]["diagnostic"]
    assert "status: ok" in data["result"]["diagnostic"]
    assert data["result"]["box"] is None
    assert data["stdout"] == _valid_reply(EMPTY_PACKET, "unique")


def test_late_valid_reply_has_no_usable_box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    clock = Clock(1000.0)
    monkeypatch.setattr(blind, "_monotonic", clock)
    _patch_packet(monkeypatch)

    def responder(kind: str, payload: bytes, deadline: float) -> transport.Exchange:
        clock.now = 1060.0
        return _exchange(_valid_reply(EMPTY_PACKET, "unique"))

    _patch_exchange(monkeypatch, responder)
    blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=1200.0)
    result = _load_canonical(directory, "result.json")
    assert result["disposition"] == "unavailable_transport"
    assert result["box"] is None




def test_real_0027_required_null_fit_variation_keeps_stable_category(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)
    base = _reply_object(EMPTY_PACKET, "unique")
    component = dict(base["components"][0])
    component.update(
        {
            "status": "edge",
            "hull_vertices": None,
            "center": [160.0, 160.0],
            "radius": 10.0,
            "rms": 0.5,
            "max_residual": 1.0,
            "coverage_deg": 270.0,
            "area_fraction": 0.2,
            "box_xyxy": [150.0, 150.0, 170.0, 170.0],
        }
    )
    obj = dict(base, state="unsupported", box=None, components=[component])
    raw = _raw_reply(obj)
    result_exchange = _exchange(raw)
    try:
        response.validate_reference(EMPTY_PACKET, result_exchange)
    except ValueError as exc:
        assert type(exc) is ValueError
        expected_text = str(exc)
        assert _validation_category(expected_text) == "component/metric"
    else:
        raise AssertionError("expected 0027 required-null rejection")
    _patch_exchange(monkeypatch, lambda *a: result_exchange)
    assert blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0) is None
    data = _assert_evidence(directory, entry, "unavailable_reply_invalid")
    assert data["result"]["validation_category"] == "component/metric"
    assert data["result"]["diagnostic"] == expected_text
    assert data["result"]["box"] is None

# ---------------------------------------------------------------------------
# Caps, metadata bounds and contract violations
# ---------------------------------------------------------------------------


def test_full_stdout_and_stderr_caps_accepted_and_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "caps", 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)
    stdout_bytes = b"x" * blind.MAX_STDOUT_BYTES
    stderr_bytes = b"e" * blind.MAX_STDERR_BYTES
    result_exchange = _exchange(stdout_bytes, stderr=stderr_bytes)
    calls = _patch_exchange(monkeypatch, lambda *a: result_exchange)
    assert blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0) is None
    assert len(calls) == 1
    data = _assert_evidence(directory, entry, "unavailable_transport")
    assert len(data["stdout"]) == blind.MAX_STDOUT_BYTES
    assert len(data["stderr"]) == blind.MAX_STDERR_BYTES
    assert data["result"]["validation_category"] == "stderr"
    assert _read_file(directory, "stdout.bin") == stdout_bytes
    assert _read_file(directory, "stderr.bin") == stderr_bytes


@pytest.mark.parametrize(
    "overrides",
    [
        {"stdout": b"x" * (blind.MAX_STDOUT_BYTES + 1)},
        {"stderr": b"e" * (blind.MAX_STDERR_BYTES + 1)},
    ],
)
def test_broken_exchange_caps_are_global_faults_before_raw_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: dict[str, object]
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)
    calls = _patch_exchange(monkeypatch, lambda *a: _exchange(_valid_reply(EMPTY_PACKET, "unsupported"), **overrides))
    with pytest.raises(OSError) as caught:
        blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    assert isinstance(caught.value.__cause__, ValueError)
    assert len(calls) == 1
    assert _names(directory) == ["start.json"]


def test_metadata_bound_before_exchange_write_preserves_prior_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)
    huge_diagnostic = "d" * (blind.MAX_METADATA_BYTES + 1)
    _patch_exchange(monkeypatch, lambda *a: _exchange(b"out", diagnostic=huge_diagnostic))
    with pytest.raises(OSError, match="metadata bound exceeded"):
        blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    assert _names(directory) == ["start.json", "stderr.bin", "stdout.bin"]
    assert _read_file(directory, "stdout.bin") == b"out"
    assert _read_file(directory, "stderr.bin") == b""


def test_metadata_bound_at_result_preserves_raw_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)
    _patch_exchange(monkeypatch, lambda *a: _exchange(_valid_reply(EMPTY_PACKET, "unique")))
    huge_text = "reference response framing: " + "z" * (blind.MAX_METADATA_BYTES + 1)

    def giant(packet: bytes, result: transport.Exchange) -> dict:
        raise ValueError(huge_text)

    with monkeypatch.context() as mp:
        mp.setattr(response, "validate_reference", giant)
        with pytest.raises(OSError, match="metadata bound exceeded"):
            blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    assert _names(directory) == ["exchange.json", "start.json", "stderr.bin", "stdout.bin"]


@pytest.mark.parametrize(
    "bad_record",
    [
        None,
        object(),
        {"status": "ok"},
        _exchange(b"", status=1),
        _exchange(b"", status="unknown"),
        _exchange(b"", stdout="str"),
        _exchange(b"", stderr="str"),
        _exchange(b"", stdout_overflow=1),
        _exchange(b"", stderr_overflow=0),
        _exchange(b"", input_bytes_sent=True),
        _exchange(b"", input_bytes_sent=-1),
        _exchange(b"", input_bytes_sent=len(EMPTY_PACKET) + 1),
        _exchange(b"", exit_code=True),
        _exchange(b"", exit_code="0"),
        _exchange(b"", elapsed=1),
        _exchange(b"", elapsed=float("nan")),
        _exchange(b"", elapsed=float("inf")),
        _exchange(b"", elapsed=-0.1),
        _exchange(b"", diagnostic=123),
    ],
)
def test_broken_transport_records_are_global_faults_without_fictitious_exchange(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_record: object
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)
    calls = _patch_exchange(monkeypatch, lambda *a: bad_record)  # type: ignore[arg-type]
    with pytest.raises(OSError) as caught:
        blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    assert isinstance(caught.value.__cause__, ValueError)
    assert len(calls) == 1
    assert _names(directory) == ["start.json"]


# ---------------------------------------------------------------------------
# Exclusive writes, injected failures and overwrite/partial preservation
# ---------------------------------------------------------------------------


def test_short_writes_are_looped_until_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)
    raw = _valid_reply(EMPTY_PACKET, "unique")
    _patch_exchange(monkeypatch, lambda *a: _exchange(raw))
    real_write = os.write
    write_calls = 0

    def tiny_write(fd: int, data: Any) -> int:
        nonlocal write_calls
        write_calls += 1
        chunk = bytes(data)[:7]
        return real_write(fd, chunk)

    with monkeypatch.context() as mp:
        mp.setattr(blind.os, "write", tiny_write)
        blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    assert write_calls > 5
    data = _assert_evidence(directory, entry, "unique")
    assert data["stdout"] == raw


def test_zero_short_write_raises_and_preserves_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    reads = _patch_packet(monkeypatch)
    calls = _patch_exchange(monkeypatch, lambda *a: _exchange(_valid_reply(EMPTY_PACKET, "unique")))
    real_write = os.write
    state = {"calls": 0}

    def zero_write(fd: int, data: Any) -> int:
        state["calls"] += 1
        if state["calls"] == 1:
            return 0
        return real_write(fd, data)

    with monkeypatch.context() as mp:
        mp.setattr(blind.os, "write", zero_write)
        with pytest.raises(OSError, match="short or invalid write"):
            blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    assert _names(directory) == ["start.json"]
    assert _read_file(directory, "start.json") == b""
    assert reads == [] and calls == []


def test_lying_full_write_is_caught_by_complete_write_size_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    reads = _patch_packet(monkeypatch)
    calls = _patch_exchange(monkeypatch, lambda *a: _exchange(_valid_reply(EMPTY_PACKET, "unique")))
    real_write = os.write

    def lying_write(fd: int, data: Any) -> int:
        payload = bytes(data)
        real_write(fd, payload[: len(payload) // 2])
        return len(payload)

    with monkeypatch.context() as mp:
        mp.setattr(blind.os, "write", lying_write)
        with pytest.raises(OSError, match="incomplete write"):
            blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    assert _names(directory) == ["start.json"]
    partial = _read_file(directory, "start.json")
    assert len(partial) > 0
    assert reads == [] and calls == []


@pytest.mark.parametrize("target", ["start.json", "stdout.bin", "stderr.bin", "exchange.json", "result.json"])
def test_fsync_failure_at_each_stage_preserves_written_files_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    reads = _patch_packet(monkeypatch)
    calls = _patch_exchange(monkeypatch, lambda *a: _exchange(_valid_reply(EMPTY_PACKET, "unique")))
    real_open = os.open
    real_fsync = os.fsync
    fd_names: dict[int, str] = {}
    order = ["start.json", "stdout.bin", "stderr.bin", "exchange.json", "result.json"]

    def tracked_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
        fd = real_open(path, flags, *args, **kwargs)
        fd_names[fd] = Path(path).name
        return fd

    def failing_fsync(fd: int) -> None:
        if fd_names[fd] == target:
            raise OSError(f"injected fsync failure for {target}")
        real_fsync(fd)

    with monkeypatch.context() as mp:
        mp.setattr(blind.os, "open", tracked_open)
        mp.setattr(blind.os, "fsync", failing_fsync)
        with pytest.raises(OSError, match=f"injected fsync failure for {target}"):
            blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    written_index = order.index(target)
    expected_names = sorted(order[: written_index + 1])
    assert _names(directory) == expected_names
    if target == "start.json":
        assert reads == [] and calls == []
    else:
        assert reads == [entry] and len(calls) == 1
    for name in order[: written_index + 1]:
        content = _read_file(directory, name)
        if name == "stderr.bin":
            assert content == b""
        else:
            assert len(content) > 0


@pytest.mark.parametrize("target", ["start.json", "stdout.bin", "stderr.bin", "exchange.json", "result.json"])
def test_storage_open_failure_at_each_stage_preserves_prior_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    reads = _patch_packet(monkeypatch)
    calls = _patch_exchange(monkeypatch, lambda *a: _exchange(_valid_reply(EMPTY_PACKET, "unique")))
    real_open = os.open

    def failing_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
        if Path(path).name == target:
            raise PermissionError(f"injected storage failure for {target}")
        return real_open(path, flags, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(blind.os, "open", failing_open)
        with pytest.raises(PermissionError, match=f"injected storage failure for {target}"):
            blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    order = ["start.json", "stdout.bin", "stderr.bin", "exchange.json", "result.json"]
    written_index = order.index(target)
    assert _names(directory) == sorted(order[:written_index])
    if target == "start.json":
        assert reads == [] and calls == []
    else:
        assert reads == [entry] and len(calls) == 1


def test_write_and_close_failures_at_later_stages_preserve_prior_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)
    calls = _patch_exchange(
        monkeypatch,
        lambda *a: _exchange(_valid_reply(EMPTY_PACKET, "unique"), stderr=b"warn"),
    )
    real_open = os.open
    real_write = os.write
    real_close = os.close
    fd_names: dict[int, str] = {}

    def tracking_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
        fd = real_open(path, flags, *args, **kwargs)
        fd_names[fd] = Path(path).name
        return fd

    def failing_write(fd: int, data: Any) -> int:
        if fd_names[fd] == "stderr.bin":
            raise OSError("injected storage full on stderr")
        return real_write(fd, data)

    with monkeypatch.context() as mp:
        mp.setattr(blind.os, "open", tracking_open)
        mp.setattr(blind.os, "write", failing_write)
        with pytest.raises(OSError, match="injected storage full on stderr"):
            blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    assert _names(directory) == ["start.json", "stderr.bin", "stdout.bin"]
    assert _read_file(directory, "stderr.bin") == b""
    assert len(calls) == 1

    directory2 = _unit_dir(tmp_path / "root2", 0)
    calls2 = _patch_exchange(monkeypatch, lambda *a: _exchange(_valid_reply(EMPTY_PACKET, "unique")))
    fd_names.clear()

    def failing_close(fd: int) -> None:
        name = fd_names.get(fd)
        real_close(fd)
        if name == "exchange.json":
            raise OSError("injected close failure on exchange")

    with monkeypatch.context() as mp:
        mp.setattr(blind.os, "open", tracking_open)
        mp.setattr(blind.os, "close", failing_close)
        with pytest.raises(OSError, match="injected close failure on exchange"):
            blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory2, deadline=2000.0)
    assert _names(directory2) == ["exchange.json", "start.json", "stderr.bin", "stdout.bin"]
    assert _load_canonical(directory2, "exchange.json")["start_sha256"] == _sha(
        _read_file(directory2, "start.json")
    )
    assert len(calls2) == 1


def test_overwrite_is_refused_and_existing_bytes_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)

    def creating_exchange(kind: str, payload: bytes, deadline: float) -> transport.Exchange:
        (directory / "stdout.bin").write_bytes(b"existing-stdout")
        return _exchange(_valid_reply(EMPTY_PACKET, "unique"))

    calls = _patch_exchange(monkeypatch, creating_exchange)
    with pytest.raises(OSError, match="refusing to overwrite stdout.bin"):
        blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    assert len(calls) == 1
    assert _read_file(directory, "stdout.bin") == b"existing-stdout"
    assert _names(directory) == ["start.json", "stdout.bin"]
    nonempty = _unit_dir(tmp_path / "nonempty", 0)
    (nonempty / "stdout.bin").write_bytes(b"pre-existing")
    with pytest.raises(OSError):
        blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=nonempty, deadline=2000.0)
    assert _names(nonempty) == ["stdout.bin"]
    assert _read_file(nonempty, "stdout.bin") == b"pre-existing"


# ---------------------------------------------------------------------------
# Cutoff, late-return and persistence-timeout boundaries
# ---------------------------------------------------------------------------


def test_expired_deadline_before_launch_preserves_start_and_skips_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    clock = Clock(1000.0)
    monkeypatch.setattr(blind, "_monotonic", clock)
    reads = _patch_packet(monkeypatch)
    calls = _patch_exchange(monkeypatch, lambda *a: _exchange(_valid_reply(EMPTY_PACKET, "unique")))
    with pytest.raises(OSError, match="deadline expired before launch"):
        blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=999.0)
    assert reads == [] and calls == []
    assert _names(directory) == ["start.json"]
    start = _load_canonical(directory, "start.json")
    assert start["monotonic_start"] == 1000.0
    assert start["effective_deadline"] == 999.0


def test_effective_cutoff_expires_during_preparation_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    clock = SeqClock(1000.0, 1061.0)
    monkeypatch.setattr(blind, "_monotonic", clock)
    reads = _patch_packet(monkeypatch)
    calls = _patch_exchange(monkeypatch, lambda *a: _exchange(_valid_reply(EMPTY_PACKET, "unique")))
    with pytest.raises(OSError, match="deadline expired before launch"):
        blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    assert reads == [] and calls == []
    assert _names(directory) == ["start.json"]
    start = _load_canonical(directory, "start.json")
    assert start["effective_deadline"] == 1060.0


def test_caller_deadline_shorter_than_worker_limit_and_integer_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    clock = Clock(1000)
    monkeypatch.setattr(blind, "_monotonic", clock)
    _patch_packet(monkeypatch)
    calls = _patch_exchange(monkeypatch, lambda *a: _exchange(_valid_reply(EMPTY_PACKET, "unsupported")))
    deadline_value = 1010  # built-in int accepted and float-converted
    blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=deadline_value)
    data = _assert_evidence(directory, entry, "unsupported")
    assert len(calls) == 1
    assert calls[0]["deadline"] == 1010.0
    assert data["start"]["effective_deadline"] == 1010.0
    assert data["start"]["monotonic_start"] == 1000.0


def test_caller_timeout_after_return_preserves_raw_evidence_without_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    clock = Clock(1000.0)
    monkeypatch.setattr(blind, "_monotonic", clock)
    _patch_packet(monkeypatch)

    def responder(kind: str, payload: bytes, deadline: float) -> transport.Exchange:
        clock.now = 1006.0
        return _exchange(_valid_reply(EMPTY_PACKET, "unique"))

    calls = _patch_exchange(monkeypatch, responder)
    with pytest.raises(OSError, match="caller deadline expired before completion"):
        blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=1005.0)
    assert len(calls) == 1
    assert _names(directory) == ["exchange.json", "start.json", "stderr.bin", "stdout.bin"]
    exchange = _load_canonical(directory, "exchange.json")
    assert exchange["returned_monotonic"] == 1006.0
    assert exchange["returned_before_cutoff"] is False
    assert _read_file(directory, "stdout.bin") == _valid_reply(EMPTY_PACKET, "unique")


def test_caller_timeout_during_validation_preserves_raw_before_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    clock = Clock(1000.0)
    monkeypatch.setattr(blind, "_monotonic", clock)
    _patch_packet(monkeypatch)
    raw = _valid_reply(EMPTY_PACKET, "unique")
    _patch_exchange(monkeypatch, lambda *a: _exchange(raw))
    real_validate = response.validate_reference

    def slow_validate(packet: bytes, result: transport.Exchange) -> dict:
        clock.now = 1005.0
        return real_validate(packet, result)

    with monkeypatch.context() as mp:
        mp.setattr(response, "validate_reference", slow_validate)
        with pytest.raises(OSError, match="caller deadline expired before completion"):
            blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=1005.0)
    assert _names(directory) == ["exchange.json", "start.json", "stderr.bin", "stdout.bin"]
    assert _read_file(directory, "stdout.bin") == raw


def test_caller_timeout_after_result_write_is_fatal_not_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _unit_dir(tmp_path / "root", 0)
    entry = _entry(0)
    clock = Clock(1000.0)
    monkeypatch.setattr(blind, "_monotonic", clock)
    _patch_packet(monkeypatch)
    _patch_exchange(monkeypatch, lambda *a: _exchange(_valid_reply(EMPTY_PACKET, "unsupported")))
    real_write = blind._write_exclusive

    def writing(path: Path, data: bytes) -> None:
        real_write(path, data)
        if path.name == "result.json":
            clock.now = 1005.0

    with monkeypatch.context() as mp:
        mp.setattr(blind, "_write_exclusive", writing)
        with pytest.raises(OSError, match="caller deadline expired before completion"):
            blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=1005.0)
    assert _names(directory) == ["exchange.json", "result.json", "start.json", "stderr.bin", "stdout.bin"]
    assert _load_canonical(directory, "result.json")["disposition"] == "unsupported"


# ---------------------------------------------------------------------------
# Read/transport/validation fatal propagation and no retries
# ---------------------------------------------------------------------------


def test_read_packet_called_once_and_bad_packet_bytes_are_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    calls = _patch_exchange(monkeypatch, lambda *a: _exchange(_valid_reply(EMPTY_PACKET, "unique")))
    for bad in (b"short", EMPTY_PACKET[:-1] + b"X"):
        directory = _unit_dir(tmp_path / str(len(bad)), 0)
        reads: list[frames.FrameEntry] = []

        def bad_read(item: frames.FrameEntry, _bad: bytes = bad) -> bytes:
            reads.append(item)
            return _bad

        with monkeypatch.context() as mp:
            mp.setattr(frames, "read_packet", bad_read)
            with pytest.raises(OSError):
                blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
        assert reads == [entry]
        assert calls == []
        assert _names(directory) == ["start.json"]


@pytest.mark.parametrize(
    "exception_type,expected",
    [
        (PermissionError, PermissionError),
        (MemoryError, MemoryError),
        (KeyboardInterrupt, KeyboardInterrupt),
        (ledger.LedgerCapacityError, ledger.LedgerCapacityError),
    ],
)
def test_read_packet_and_transport_fatal_exceptions_preserve_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exception_type: type[BaseException], expected: type[BaseException]
) -> None:
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    directory = _unit_dir(tmp_path / "read", 0)
    injected = exception_type("synthetic fatal")

    def failing_read(item: frames.FrameEntry) -> bytes:
        raise injected

    with monkeypatch.context() as mp:
        mp.setattr(frames, "read_packet", failing_read)
        with pytest.raises(expected) as caught:
            blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    assert caught.value is injected
    assert _names(directory) == ["start.json"]

    directory2 = _unit_dir(tmp_path / "transport", 0)
    _patch_packet(monkeypatch)

    def failing_exchange(kind: str, payload: bytes, deadline: float) -> transport.Exchange:
        raise injected

    monkeypatch.setattr(transport, "exchange", failing_exchange)
    with pytest.raises(expected) as caught2:
        blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory2, deadline=2000.0)
    assert caught2.value is injected
    assert _names(directory2) == ["start.json"]


@pytest.mark.parametrize("exception_type", [ValueError, RuntimeError, TypeError])
def test_unexpected_read_transport_errors_become_fatal_oserror_with_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exception_type: type[Exception]
) -> None:
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)
    directory = _unit_dir(tmp_path / "transport", 0)
    injected = exception_type("unexpected")

    def failing_exchange(kind: str, payload: bytes, deadline: float) -> transport.Exchange:
        raise injected

    monkeypatch.setattr(transport, "exchange", failing_exchange)
    with pytest.raises(OSError) as caught:
        blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    assert caught.value.__cause__ is injected
    assert _names(directory) == ["start.json"]


def test_validation_fatal_subclasses_and_unexpected_errors_do_not_become_invalid_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = _entry(0)
    raw = _valid_reply(EMPTY_PACKET, "unique")

    class WeirdValueError(ValueError):
        pass

    cases: list[tuple[type[BaseException], type[BaseException], str | None]] = [
        (WeirdValueError, OSError, "cause"),
        (PermissionError, PermissionError, None),
        (MemoryError, MemoryError, None),
        (KeyboardInterrupt, KeyboardInterrupt, None),
        (ledger.LedgerCapacityError, ledger.LedgerCapacityError, None),
    ]
    for index, (exception_type, expected, mode) in enumerate(cases):
        directory = _unit_dir(tmp_path / f"root-{index}", 0)
        monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
        _patch_packet(monkeypatch)
        _patch_exchange(monkeypatch, lambda *a: _exchange(raw))
        injected = exception_type("synthetic validation fatal")

        def failing_validate(packet: bytes, result: transport.Exchange, _exc: BaseException = injected) -> dict:
            raise _exc

        with monkeypatch.context() as mp:
            mp.setattr(response, "validate_reference", failing_validate)
            if mode == "cause":
                with pytest.raises(expected) as caught:
                    blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
                assert caught.value.__cause__ is injected
            else:
                with pytest.raises(expected) as caught:
                    blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
                assert caught.value is injected
        assert _names(directory) == ["exchange.json", "start.json", "stderr.bin", "stdout.bin"]
    directory = _unit_dir(tmp_path / "unexpected-text", 0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)
    _patch_exchange(monkeypatch, lambda *a: _exchange(raw))

    def wrong_format(packet: bytes, result: transport.Exchange) -> dict:
        raise ValueError("not a 0027 reference response error")

    with monkeypatch.context() as mp:
        mp.setattr(response, "validate_reference", wrong_format)
        with pytest.raises(OSError):
            blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    assert _names(directory) == ["exchange.json", "start.json", "stderr.bin", "stdout.bin"]


def test_no_retry_on_malformed_or_failed_transport_and_exact_exchange_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = _entry(0)
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    reads = _patch_packet(monkeypatch)
    directory = _unit_dir(tmp_path / "root", 0)
    calls = _patch_exchange(monkeypatch, lambda *a: _exchange(b"872\n", stderr=b"e", exit_code=1, status="nonzero_exit", diagnostic="child exited with code 1"))
    blind.record_blind(entry=entry, index_sha256=INDEX_SHA, directory=directory, deadline=2000.0)
    assert len(reads) == 1 and len(calls) == 1
    call = calls[0]
    assert call["kind"] == "reference"
    assert type(call["payload"]) is bytes and call["payload"] == EMPTY_PACKET
    assert call["deadline"] == 1060.0
    assert set(call) == {"kind", "payload", "deadline"}
    assert _names(directory) == ["exchange.json", "result.json", "start.json", "stderr.bin", "stdout.bin"]


# ---------------------------------------------------------------------------
# Real disposable ledger boundary controls
# ---------------------------------------------------------------------------


def _plan_for(entries: list[frames.FrameEntry]) -> dict:
    return {
        "run_id": "synthetic-blind-ledger-control",
        "split": "development",
        "config_sha256": "1" * 64,
        "code_sha256": "2" * 64,
        "environment_sha256": "3" * 64,
        "model_sha256": "4" * 64,
        "units": [entry.unit_sha256 for entry in entries],
        "budget_bytes": 5_000_000,
    }


def test_real_ledger_run_local_unavailable_closes_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = _entry(0)
    root = tmp_path / "ledger-local"
    plan = _plan_for([entry])
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    _patch_packet(monkeypatch)
    _patch_exchange(
        monkeypatch,
        lambda *a: _exchange(
            b"",
            stdout=b"",
            stderr=b"",
            status="timeout",
            exit_code=None,
            input_bytes_sent=0,
            elapsed=0.1,
            diagnostic="effective deadline reached",
        ),
    )
    invoked: list[int] = []

    def work(pos: int, ev_dir: Path) -> None:
        invoked.append(pos)
        assert ev_dir == root / "evidence" / f"{pos:06d}"
        blind.record_blind(
            entry=entry,
            index_sha256=INDEX_SHA,
            directory=ev_dir,
            deadline=1030.0,
        )

    report = ledger.run(root, plan, work)
    assert invoked == [0]
    assert report["counts"]["planned"] == 1
    assert report["counts"]["completed"] == 1
    assert report["counts"]["failed"] == 0
    unit = report["units"][0]
    assert unit["status"] == "completed" and unit["diagnostic"] is None
    evidence_names = sorted(Path(item["path"]).name for item in unit["evidence"])
    assert evidence_names == ["exchange.json", "result.json", "start.json", "stderr.bin", "stdout.bin"]
    for item in unit["evidence"]:
        file_path = root / item["path"]
        assert file_path.stat().st_size == item["bytes"]
        assert _sha(file_path.read_bytes()) == item["sha256"]
    data = _assert_evidence(root / "evidence" / "000000", entry, "unavailable_transport")
    assert data["result"]["validation_category"] == "status"
    inspected = ledger.inspect_run(root, plan)
    assert inspected["counts"] == report["counts"]
    assert inspected["units"][0]["status"] == "completed"


def test_real_ledger_run_global_fault_stops_before_next_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _entry(0)
    second = _entry(1)
    root = tmp_path / "ledger-fatal"
    plan = _plan_for([first, second])
    monkeypatch.setattr(blind, "_monotonic", Clock(1000.0))
    reads = _patch_packet(monkeypatch)
    calls = _patch_exchange(monkeypatch, lambda *a: object())  # type: ignore[arg-type]
    invoked: list[int] = []

    def work(pos: int, ev_dir: Path) -> None:
        invoked.append(pos)
        blind.record_blind(
            entry=[first, second][pos],
            index_sha256=INDEX_SHA,
            directory=ev_dir,
            deadline=2000.0,
        )

    with pytest.raises(OSError) as caught:
        ledger.run(root, plan, work)
    assert isinstance(caught.value.__cause__, ValueError)
    assert invoked == [0]
    assert len(reads) == 1 and len(calls) == 1
    assert not (root / "evidence" / "000001").exists()
    assert not (root / "intents" / "000001.json").exists()
    inspected = ledger.inspect_run(root, plan)
    assert inspected["counts"]["started"] == 1
    assert inspected["counts"]["completed"] == 0
    assert inspected["counts"]["failed"] == 1
    assert inspected["counts"]["unstarted"] == 1
    assert inspected["units"][0]["status"] == "failed"
    assert inspected["units"][0]["diagnostic"]["type"] == "OSError"
    assert [Path(item["path"]).name for item in inspected["units"][0]["evidence"]] == ["start.json"]
    assert inspected["units"][1]["status"] == "unstarted"
