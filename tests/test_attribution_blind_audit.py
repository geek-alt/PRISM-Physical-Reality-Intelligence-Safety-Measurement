"""Synthetic-fixture tests for PRISM-TASK-0031 offline blind ledger audit.

Only disposable synthetic index bytes, temporary synthetic observation packet trees,
header-only packet files and disposable ledger.run ledgers with mocked transport are used.
No real/archived inputs, snapshots, images, traces, masks, outcomes, predictions or
experiment artifacts are read or written. No production data or archive dependency.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Callable

import pytest

from prism import attribution_blind as blind
from prism import attribution_blind_audit as audit
from prism import attribution_frames as frames
from prism import attribution_response as response
from prism import attribution_transport as transport
from prism import ledger

ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = ROOT / "src" / "prism" / "attribution_blind_audit.py"
UTC_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z$")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(obj: object) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _packet(fill: int) -> bytes:
    return b"PRISM-RGB1\n" + bytes([fill]) * 307200


def _entry(pos: int, packet: bytes) -> frames.FrameEntry:
    primary = pos if pos < 32 else pos + 1
    return frames.FrameEntry(
        ledger_index=pos,
        primary_position=primary,
        size=frames.PACKET_SIZE,
        sha256=_sha(packet),
    )


def _index_raw(entries: list[frames.FrameEntry]) -> bytes:
    obj = {
        "schema": frames.SCHEMA,
        "snapshot_manifest_sha256": frames.MANIFEST_SHA256,
        "protocol_sha256": frames.PROTOCOL_SHA256,
        "entries": [
            {
                "ledger_index": entry.ledger_index,
                "primary_position": entry.primary_position,
                "size": entry.size,
                "sha256": entry.sha256,
            }
            for entry in entries
        ],
    }
    raw = _canonical(obj)
    assert len(raw) == frames.INDEX_BYTES
    return raw


def _plan(entries: list[frames.FrameEntry], index_sha: str) -> dict:
    return {
        "run_id": "synthetic-blind-audit",
        "split": "development",
        "config_sha256": index_sha,
        "code_sha256": "2" * 64,
        "environment_sha256": "3" * 64,
        "model_sha256": "4" * 64,
        "units": [entry.unit_sha256 for entry in entries],
        "budget_bytes": 100_000_000,
    }


def _write_packet_file(frame_root: Path, entry: frames.FrameEntry, packet: bytes) -> Path:
    directory = (
        frame_root
        / "artifacts"
        / "discovery-v1"
        / "primary"
        / "evidence"
        / f"{entry.primary_position:06d}"
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "observation.bin"
    path.write_bytes(packet)
    return path


def _setup_frame_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entries: list[frames.FrameEntry], packets: list[bytes]
) -> Path:
    frame_root = tmp_path / "frames"
    for entry, packet in zip(entries, packets):
        if entry.primary_position == 32:
            raise AssertionError("primary position 32 must never be materialized")
        _write_packet_file(frame_root, entry, packet)
    monkeypatch.setattr(frames, "ROOT", frame_root)
    return frame_root


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _exchange(raw: bytes, *, packet_len: int, **overrides: object) -> transport.Exchange:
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


def _raw_reply(obj: dict) -> bytes:
    return (
        json.dumps(
            obj,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
            ensure_ascii=True,
        ).encode("utf-8")
        + b"\n"
    )


def _fit_component(
    *, center: tuple[float, float] = (160.0, 160.0), radius: float = 10.0,
    pixel_count: int = 64, channel: int = 0,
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


def _multi_field_component_reply(packet: bytes) -> dict:
    base = _reply_object(packet, "unique")
    component = dict(base["components"][0])
    component.update({"status": "edge", "hull_vertices": None})
    return {
        "schema": response.SCHEMA,
        "observation_sha256": _sha(packet),
        "state": "unsupported",
        "box": None,
        "components": [component],
    }


def _snapshot_tree(root: Path) -> dict[str, tuple]:
    snapshot: dict[str, tuple] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_dir():
            snapshot[rel] = ("dir",)
        else:
            data = path.read_bytes()
            snapshot[rel] = ("file", len(data), _sha(data))
    return snapshot


def _tree_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _patch_no_content_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    called: list[str] = []

    def failing(*args: object, **kwargs: object) -> Any:
        called.append("called")
        raise AssertionError("content read or inspect_run must not be reached")

    monkeypatch.setattr(ledger, "inspect_run", failing, raising=True)
    monkeypatch.setattr("builtins.open", failing, raising=True)
    return called


# ---------------------------------------------------------------------------
# Contract, imports, isolation
# ---------------------------------------------------------------------------


def test_signature_public_api_imports_and_no_private_calls() -> None:
    signature = inspect.signature(audit.audit_blind)
    assert list(signature.parameters) == ["root", "plan", "index_bytes", "index_sha256"]
    for parameter in signature.parameters.values():
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is inspect.Parameter.empty
    assert signature.return_annotation in (dict, "dict")
    assert audit.__all__ == ("audit_blind",)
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
    allowed = {
        "__future__",
        "__future__.annotations",
        "hashlib",
        "json",
        "math",
        "os",
        "re",
        "stat",
        "datetime",
        "datetime.datetime",
        "pathlib",
        "pathlib.Path",
        "prism.attribution_frames",
        "prism.attribution_response",
        "prism.attribution_transport",
        "prism.ledger",
    }
    assert imports <= allowed, imports - allowed
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id in {"_frames", "_response", "_transport", "_ledger"}
                and node.attr.startswith("_")
            ):
                raise AssertionError(f"private cross-module access: {node.value.id}.{node.attr}")
    for forbidden in (
        "record_blind",
        "attribution_blind import",
        "attribution_snapshot",
        "attribution_arm",
        "attribution_edits",
        "attribution_oracle",
        "attribution_replay",
        "subprocess",
        "socket",
        "assess(",
        "_reference_worker",
        "_action_worker",
        "mujoco",
        "torch",
        "onnxruntime",
    ):
        assert forbidden not in source, forbidden


def test_fresh_interpreter_import_isolation() -> None:
    script = r"""
import json, sys
sys.path.insert(0, __SRC__)
import prism.attribution_blind_audit as module
assert callable(module.audit_blind)
allowed = {
    "prism",
    "prism.attribution_blind_audit",
    "prism.attribution_frames",
    "prism.attribution_response",
    "prism.attribution_transport",
    "prism.ledger",
    "prism.observation",
}
loaded_prism = sorted(name for name in sys.modules if name == "prism" or name.startswith("prism."))
assert set(loaded_prism) <= allowed, loaded_prism
forbidden_names = (
    "prism.attribution_blind",
    "prism.attribution_snapshot",
    "prism.attribution_arm",
    "prism.attribution_edits",
    "prism.attribution_oracle",
    "prism.attribution_replay",
    "prism.pilot",
    "prism.detector",
    "prism.controller",
    "prism.world",
    "prism.scenario",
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
    if name in forbidden_names
    or any(name.startswith(prefix + ".") for prefix in forbidden_names)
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
# Full 39-position synthetic ledger coverage
# ---------------------------------------------------------------------------


def _build_full_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    packets_for_pos = [_packet(pos % 3) for pos in range(39)]
    entries = [_entry(pos, packets_for_pos[pos]) for pos in range(39)]
    raw_index = _index_raw(entries)
    index_sha = _sha(raw_index)
    plan = _plan(entries, index_sha)
    _setup_frame_tree(tmp_path, monkeypatch, entries, packets_for_pos)
    clock = Clock(1000.0)
    monkeypatch.setattr(blind, "_monotonic", clock)

    def scenario(pos: int) -> tuple[str, ...]:
        if pos < 12:
            return ("valid", "unique")
        if pos < 18:
            return ("valid", "ambiguous")
        if pos < 24:
            return ("valid", "unsupported")
        if pos < 28:
            return ("late", "unique")
        if pos < 31:
            return ("timeout",)
        if pos < 35:
            return ("framing",)
        return ("component",)

    exchange_calls: list[dict[str, Any]] = []

    def responder(kind: str, payload: bytes, *, deadline: float) -> transport.Exchange:
        pos = len(exchange_calls)
        exchange_calls.append({"kind": kind, "payload": payload, "deadline": deadline})
        assert entries[pos].sha256 == _sha(payload)
        sc = scenario(pos)
        if sc[0] == "valid":
            clock.now += 0.5
            return _exchange(_valid_reply(payload, sc[1]), packet_len=len(payload))
        if sc[0] == "late":
            clock.now = deadline
            return _exchange(_valid_reply(payload, "unique"), packet_len=len(payload))
        if sc[0] == "timeout":
            clock.now += 0.5
            return _exchange(
                b"",
                packet_len=len(payload),
                status="timeout",
                exit_code=None,
                input_bytes_sent=0,
                elapsed=0.1,
                diagnostic="effective deadline reached",
            )
        if sc[0] == "framing":
            clock.now += 0.5
            return _exchange(b"not json\n", packet_len=len(payload))
        clock.now += 0.5
        return _exchange(
            _raw_reply(_multi_field_component_reply(payload)), packet_len=len(payload)
        )

    monkeypatch.setattr(transport, "exchange", responder)
    root = tmp_path / "ledger"

    def work(pos: int, ev_dir: Path) -> None:
        now = clock.now
        deadline = now + 200.0 if scenario(pos)[0] == "late" else now + 30.0
        blind.record_blind(
            entry=entries[pos],
            index_sha256=index_sha,
            directory=ev_dir,
            deadline=deadline,
        )

    report = ledger.run(root, plan, work)
    assert report["counts"]["completed"] == 39
    assert len(exchange_calls) == 39
    return {
        "root": root,
        "plan": plan,
        "entries": entries,
        "raw_index": raw_index,
        "index_sha": index_sha,
        "packets_for_pos": packets_for_pos,
        "exchange_calls": exchange_calls,
    }


def test_full_39_position_audit_states_counts_digest_chain_and_no_side_effects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _build_full_ledger(tmp_path, monkeypatch)
    root = built["root"]
    before = _snapshot_tree(root)
    real_read_packet = frames.read_packet
    packet_calls: list[frames.FrameEntry] = []

    def spy_read_packet(entry: frames.FrameEntry) -> bytes:
        packet_calls.append(entry)
        return real_read_packet(entry)

    monkeypatch.setattr(frames, "read_packet", spy_read_packet)

    side_effects: list[str] = []

    def fail_side_effect(*args: object, **kwargs: object) -> Any:
        side_effects.append("called")
        raise AssertionError("auditor must not write, launch or recover")

    monkeypatch.setattr(blind, "record_blind", fail_side_effect)
    monkeypatch.setattr(transport, "exchange", fail_side_effect)
    monkeypatch.setattr(ledger, "run", fail_side_effect)
    monkeypatch.setattr(os, "write", fail_side_effect)

    report = audit.audit_blind(
        root=root,
        plan=built["plan"],
        index_bytes=built["raw_index"],
        index_sha256=built["index_sha"],
    )
    assert side_effects == []
    assert _snapshot_tree(root) == before
    assert [(entry.ledger_index, entry.primary_position) for entry in packet_calls] == [
        (pos, pos if pos < 32 else pos + 1) for pos in range(39)
    ]

    assert report["schema"] == audit.REPORT_SCHEMA
    assert report["index_sha256"] == built["index_sha"]
    assert report["plan_sha256"] == _sha(_canonical(built["plan"]))
    assert report["invocation_count"] == 1
    assert report["accounted_bytes"] == _tree_bytes(root)
    assert report["ledger_counts"] == {
        "planned": 39,
        "started": 39,
        "completed": 39,
        "failed": 0,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 0,
    }
    assert report["valid_image_states"] == {"unique": 12, "ambiguous": 6, "unsupported": 6}
    assert report["unavailable_counts"] == {
        "unavailable_transport": 7,
        "unavailable_reply_invalid": 8,
    }
    assert report["all_positions_terminal"] is True
    rows = report["rows"]
    assert len(rows) == 39
    for pos, row in enumerate(rows):
        entry = built["entries"][pos]
        assert row["ledger_index"] == pos
        assert row["primary_position"] == (pos if pos < 32 else pos + 1)
        assert row["unit_sha256"] == entry.unit_sha256
        assert row["packet_sha256"] == entry.sha256
        assert row["ledger_status"] == "completed"
        assert row["ledger_diagnostic"] is None
        assert len(row["evidence"]) == 5
        assert {Path(item["path"]).name for item in row["evidence"]} == {
            "start.json", "stdout.bin", "stderr.bin", "exchange.json", "result.json"
        }
        for item in row["evidence"]:
            data = (root / item["path"]).read_bytes()
            assert item["bytes"] == len(data)
            assert item["sha256"] == _sha(data)
    assert rows[32]["primary_position"] == 33
    assert rows[0]["packet_sha256"] == rows[3]["packet_sha256"] == rows[6]["packet_sha256"]
    assert rows[1]["packet_sha256"] == rows[4]["packet_sha256"]
    assert len({row["packet_sha256"] for row in rows}) == 3
    assert len({row["unit_sha256"] for row in rows}) == 39
    for pos in range(12):
        assert rows[pos]["disposition"] == "unique"
        assert rows[pos]["validation_category"] is None
        assert rows[pos]["diagnostic"] is None
        assert rows[pos]["box"] == [150.0, 150.0, 170.0, 170.0]
    for pos in range(12, 18):
        assert rows[pos]["disposition"] == "ambiguous"
        assert rows[pos]["box"] is None and rows[pos]["diagnostic"] is None
    for pos in range(18, 24):
        assert rows[pos]["disposition"] == "unsupported"
        assert rows[pos]["box"] is None and rows[pos]["diagnostic"] is None
    for pos in range(24, 28):
        assert rows[pos]["disposition"] == "unavailable_transport"
        assert rows[pos]["validation_category"] == "deadline"
        assert rows[pos]["diagnostic"].startswith(
            "deadline: returned at or after effective cutoff; status: ok"
        )
        assert rows[pos]["box"] is None
    for pos in range(28, 31):
        assert rows[pos]["disposition"] == "unavailable_transport"
        assert rows[pos]["validation_category"] == "status"
        assert rows[pos]["diagnostic"].startswith("status: timeout")
        assert rows[pos]["box"] is None
    for pos in range(31, 35):
        assert rows[pos]["disposition"] == "unavailable_reply_invalid"
        assert rows[pos]["validation_category"] == "framing"
        assert rows[pos]["diagnostic"].startswith("reference response framing: ")
        assert rows[pos]["box"] is None
    for pos in range(35, 39):
        assert rows[pos]["disposition"] == "unavailable_reply_invalid"
        assert rows[pos]["validation_category"] == "component/metric"
        assert rows[pos]["diagnostic"].startswith("reference response component/metric: ")
        assert len(rows[pos]["diagnostic"]) > len("reference response component/metric: ")
        assert rows[pos]["box"] is None

    encoded = _canonical(report)
    assert json.loads(encoded.decode("ascii")) == report
    again = audit.audit_blind(
        root=root,
        plan=built["plan"],
        index_bytes=built["raw_index"],
        index_sha256=built["index_sha"],
    )
    assert again == report
    assert _canonical(again) == encoded
    assert _snapshot_tree(root) == before
    assert len(side_effects) == 0


# ---------------------------------------------------------------------------
# Non-completed positions, complete-looking partial files, valid one-unit
# ---------------------------------------------------------------------------


def test_noncompleted_failed_interrupted_pending_unstarted_with_complete_looking_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packets_for_pos = [_packet(pos % 3) for pos in range(39)]
    entries = [_entry(pos, packets_for_pos[pos]) for pos in range(39)]
    raw_index = _index_raw(entries)
    index_sha = _sha(raw_index)
    plan = _plan(entries, index_sha)
    frame_root = tmp_path / "frames"
    for pos in range(3):
        _write_packet_file(frame_root, entries[pos], packets_for_pos[pos])
    monkeypatch.setattr(frames, "ROOT", frame_root)
    clock = Clock(1000.0)
    monkeypatch.setattr(blind, "_monotonic", clock)
    monkeypatch.setattr(
        transport,
        "exchange",
        lambda kind, payload, *, deadline: (
            setattr(clock, "now", clock.now + 0.5)
            or _exchange(_valid_reply(payload, "unsupported"), packet_len=len(payload))
        ),
    )
    root = tmp_path / "ledger"

    def work_first(pos: int, ev_dir: Path) -> None:
        if pos == 0:
            blind.record_blind(
                entry=entries[0], index_sha256=index_sha, directory=ev_dir, deadline=1030.0
            )
            raise ValueError("synthetic local failure")
        assert pos == 1
        blind.record_blind(
            entry=entries[1], index_sha256=index_sha, directory=ev_dir, deadline=1030.0
        )
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        ledger.run(root, plan, work_first)

    def work_second(pos: int, ev_dir: Path) -> None:
        assert pos == 2
        blind.record_blind(
            entry=entries[2], index_sha256=index_sha, directory=ev_dir, deadline=1060.0
        )
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        ledger.run(root, plan, work_second)

    for pos in range(3):
        names = {path.name for path in (root / "evidence" / f"{pos:06d}").iterdir()}
        assert names == {"start.json", "stdout.bin", "stderr.bin", "exchange.json", "result.json"}

    before = _snapshot_tree(root)
    real_read_packet = frames.read_packet
    packet_calls: list[frames.FrameEntry] = []
    monkeypatch.setattr(
        frames,
        "read_packet",
        lambda entry: (packet_calls.append(entry), real_read_packet(entry))[1],
    )

    report = audit.audit_blind(
        root=root, plan=plan, index_bytes=raw_index, index_sha256=index_sha
    )
    assert packet_calls == []
    assert _snapshot_tree(root) == before
    assert report["ledger_counts"] == {
        "planned": 39,
        "started": 3,
        "completed": 0,
        "failed": 1,
        "interrupted": 1,
        "pending": 1,
        "unstarted": 36,
    }
    assert report["valid_image_states"] == {"unique": 0, "ambiguous": 0, "unsupported": 0}
    assert report["unavailable_counts"] == {
        "unavailable_transport": 0,
        "unavailable_reply_invalid": 0,
    }
    assert report["all_positions_terminal"] is False
    rows = report["rows"]
    assert rows[0]["ledger_status"] == "failed"
    assert rows[0]["ledger_diagnostic"]["type"] == "ValueError"
    assert rows[0]["ledger_diagnostic"]["reason"] == "synthetic local failure"
    assert len(rows[0]["evidence"]) == 5
    assert rows[1]["ledger_status"] == "interrupted"
    assert rows[1]["ledger_diagnostic"] == {
        "type": "Interrupted",
        "reason": "intent without committed terminal",
    }
    assert len(rows[1]["evidence"]) == 5
    assert rows[2]["ledger_status"] == "pending"
    assert rows[2]["ledger_diagnostic"] is None
    assert rows[2]["evidence"] == []
    for pos in range(3, 39):
        assert rows[pos]["ledger_status"] == "unstarted"
        assert rows[pos]["ledger_diagnostic"] is None
        assert rows[pos]["evidence"] == []
    for row in rows:
        assert row["disposition"] is None
        assert row["validation_category"] is None
        assert row["diagnostic"] is None
        assert row["box"] is None


def test_closed_failed_and_interrupted_rows_are_terminal_without_semantic_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packets_for_pos = [_packet(pos % 3) for pos in range(39)]
    entries = [_entry(pos, packets_for_pos[pos]) for pos in range(39)]
    raw_index = _index_raw(entries)
    index_sha = _sha(raw_index)
    plan = _plan(entries, index_sha)
    _setup_frame_tree(tmp_path, monkeypatch, entries, packets_for_pos)
    clock = Clock(1000.0)
    monkeypatch.setattr(blind, "_monotonic", clock)

    def responder(kind: str, payload: bytes, *, deadline: float) -> transport.Exchange:
        assert kind == "reference"
        clock.now += 0.5
        return _exchange(_valid_reply(payload, "unsupported"), packet_len=len(payload))

    monkeypatch.setattr(transport, "exchange", responder)
    root = tmp_path / "ledger"

    def work_first(pos: int, ev_dir: Path) -> None:
        blind.record_blind(
            entry=entries[pos],
            index_sha256=index_sha,
            directory=ev_dir,
            deadline=clock.now + 30.0,
        )
        if pos == 37:
            raise ValueError("synthetic closed failure")
        if pos == 38:
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        ledger.run(root, plan, work_first)

    def work_second(pos: int, ev_dir: Path) -> None:
        raise AssertionError("no new position may start after sealing interrupted")

    sealed = ledger.run(root, plan, work_second)
    assert sealed["counts"] == {
        "planned": 39,
        "started": 39,
        "completed": 37,
        "failed": 1,
        "interrupted": 1,
        "pending": 0,
        "unstarted": 0,
    }
    before = _snapshot_tree(root)
    real_read_packet = frames.read_packet
    packet_calls: list[frames.FrameEntry] = []
    monkeypatch.setattr(
        frames,
        "read_packet",
        lambda entry: (packet_calls.append(entry), real_read_packet(entry))[1],
    )

    report = audit.audit_blind(
        root=root, plan=plan, index_bytes=raw_index, index_sha256=index_sha
    )
    assert report["ledger_counts"] == sealed["counts"]
    assert report["all_positions_terminal"] is True
    assert report["valid_image_states"] == {"unique": 0, "ambiguous": 0, "unsupported": 37}
    assert report["unavailable_counts"] == {
        "unavailable_transport": 0,
        "unavailable_reply_invalid": 0,
    }
    rows = report["rows"]
    for pos in range(37):
        assert rows[pos]["ledger_status"] == "completed"
        assert rows[pos]["disposition"] == "unsupported"
        assert rows[pos]["box"] is None
    failed_row = rows[37]
    assert failed_row["ledger_status"] == "failed"
    assert failed_row["ledger_diagnostic"] == {
        "type": "ValueError",
        "reason": "synthetic closed failure",
    }
    assert len(failed_row["evidence"]) == 5
    interrupted_row = rows[38]
    assert interrupted_row["ledger_status"] == "interrupted"
    assert interrupted_row["ledger_diagnostic"] == {
        "type": "Interrupted",
        "reason": "intent without committed terminal",
    }
    assert len(interrupted_row["evidence"]) == 5
    for row in (failed_row, interrupted_row):
        assert row["disposition"] is None
        assert row["validation_category"] is None
        assert row["diagnostic"] is None
        assert row["box"] is None
    assert [entry.ledger_index for entry in packet_calls] == list(range(37))
    assert _snapshot_tree(root) == before


def _build_one_unit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    scenario: str = "unique",
    mutate: Callable[[Path], None] | None = None,
) -> dict[str, Any]:
    packets_for_pos = [_packet(pos % 3) for pos in range(39)]
    entries = [_entry(pos, packets_for_pos[pos]) for pos in range(39)]
    raw_index = _index_raw(entries)
    index_sha = _sha(raw_index)
    plan = _plan(entries, index_sha)
    frame_root = tmp_path / "frames"
    _write_packet_file(frame_root, entries[0], packets_for_pos[0])
    monkeypatch.setattr(frames, "ROOT", frame_root)
    clock = Clock(1000.0)
    monkeypatch.setattr(blind, "_monotonic", clock)

    def responder(kind: str, payload: bytes, *, deadline: float) -> transport.Exchange:
        assert kind == "reference" and payload == packets_for_pos[0]
        clock.now += 0.5
        if scenario == "timeout":
            return _exchange(
                b"",
                packet_len=len(payload),
                status="timeout",
                exit_code=None,
                input_bytes_sent=0,
                elapsed=0.1,
                diagnostic="effective deadline reached",
            )
        if scenario == "framing":
            return _exchange(b"bad\n", packet_len=len(payload))
        return _exchange(_valid_reply(payload, scenario), packet_len=len(payload))

    monkeypatch.setattr(transport, "exchange", responder)
    root = tmp_path / "ledger"

    def work(pos: int, ev_dir: Path) -> None:
        if pos == 0:
            blind.record_blind(
                entry=entries[0],
                index_sha256=index_sha,
                directory=ev_dir,
                deadline=clock.now + 30.0,
            )
            if mutate is not None:
                mutate(ev_dir)
            return
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        ledger.run(root, plan, work)
    return {
        "root": root,
        "plan": plan,
        "entries": entries,
        "raw_index": raw_index,
        "index_sha": index_sha,
        "packet": packets_for_pos[0],
        "clock": clock,
    }


def test_valid_one_unit_report_mtime_independent_deterministic_and_detached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _build_one_unit(tmp_path, monkeypatch)
    root = built["root"]
    before = _snapshot_tree(root)
    report = audit.audit_blind(
        root=root, plan=built["plan"], index_bytes=built["raw_index"], index_sha256=built["index_sha"]
    )
    assert report["ledger_counts"] == {
        "planned": 39,
        "started": 2,
        "completed": 1,
        "failed": 0,
        "interrupted": 0,
        "pending": 1,
        "unstarted": 37,
    }
    assert report["all_positions_terminal"] is False
    assert report["invocation_count"] == 1
    assert report["accounted_bytes"] == _tree_bytes(root)
    assert report["valid_image_states"] == {"unique": 1, "ambiguous": 0, "unsupported": 0}
    rows = report["rows"]
    assert rows[0]["ledger_status"] == "completed"
    assert rows[0]["disposition"] == "unique"
    assert rows[0]["box"] == [150.0, 150.0, 170.0, 170.0]
    assert rows[1]["ledger_status"] == "pending"
    assert rows[1]["disposition"] is None
    assert rows[1]["evidence"] == []
    assert all(row["ledger_status"] == "unstarted" for row in rows[2:])
    assert json.loads(_canonical(report).decode("ascii")) == report

    # Filesystem mtimes are not evidence: shifting them changes nothing.
    for path in root.rglob("*"):
        if path.is_file():
            os.utime(path, (946684800.0, 946684800.0))
    again = audit.audit_blind(
        root=root, plan=built["plan"], index_bytes=built["raw_index"], index_sha256=built["index_sha"]
    )
    assert again == report
    assert _snapshot_tree(root) == before

    # Returned report is detached: mutating it cannot affect a later audit.
    report["rows"][0]["box"].append(1.0)
    report["rows"].clear()
    third = audit.audit_blind(
        root=root, plan=built["plan"], index_bytes=built["raw_index"], index_sha256=built["index_sha"]
    )
    assert third == again


# ---------------------------------------------------------------------------
# Argument, plan, index and ledger existence validation
# ---------------------------------------------------------------------------


def test_bad_plan_index_mapping_and_root_rejected_before_ledger_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packets = [_packet(pos % 3) for pos in range(39)]
    entries = [_entry(pos, packets[pos]) for pos in range(39)]
    raw_index = _index_raw(entries)
    index_sha = _sha(raw_index)
    plan = _plan(entries, index_sha)
    root = tmp_path / "root"
    root.mkdir()
    _patch_no_content_reads(monkeypatch)

    bad_plans: list[dict] = []
    for key, value in (
        ("config_sha256", "a" * 64),
        ("units", list(reversed(plan["units"]))),
        ("units", plan["units"][:-1]),
        ("budget_bytes", 99_999_999),
        ("budget_bytes", True),
        ("split", "confirmation"),
        ("run_id", ""),
        ("code_sha256", "G" * 64),
    ):
        changed = dict(plan)
        changed[key] = value
        bad_plans.append(changed)
    extra_key = dict(plan)
    extra_key["extra"] = 1
    bad_plans.append(extra_key)
    duplicate_units = dict(plan)
    duplicate_units["units"] = list(plan["units"])
    duplicate_units["units"][1] = duplicate_units["units"][0]
    bad_plans.append(duplicate_units)
    for bad_plan in bad_plans:
        with pytest.raises(ValueError):
            audit.audit_blind(
                root=root, plan=bad_plan, index_bytes=raw_index, index_sha256=index_sha
            )

    # Index digest type and outer authentication failures.
    for bad_sha in ("b" * 64, "A" * 64, "a" * 63, None, True):
        with pytest.raises(ValueError):
            audit.audit_blind(
                root=root, plan=plan, index_bytes=raw_index, index_sha256=bad_sha
            )
    with pytest.raises(ValueError):
        audit.audit_blind(
            root=root, plan=plan, index_bytes=raw_index, index_sha256="a" * 64
        )
    with pytest.raises(ValueError):
        audit.audit_blind(
            root=root, plan=plan, index_bytes=raw_index + b"\n", index_sha256=_sha(raw_index + b"\n")
        )

    # Internally rehashed index with a wrong 32 -> 33 mapping or wrong entry order.
    index_obj = json.loads(raw_index.decode("ascii"))
    mapped = json.loads(raw_index.decode("ascii"))
    mapped["entries"][32]["primary_position"] = 32
    mapped_raw = _canonical(mapped)
    with pytest.raises(ValueError):
        audit.audit_blind(
            root=root, plan=plan, index_bytes=mapped_raw, index_sha256=_sha(mapped_raw)
        )
    reordered = json.loads(raw_index.decode("ascii"))
    reordered["entries"][0], reordered["entries"][1] = reordered["entries"][1], reordered["entries"][0]
    reordered_raw = _canonical(reordered)
    with pytest.raises(ValueError):
        audit.audit_blind(
            root=root, plan=plan, index_bytes=reordered_raw, index_sha256=_sha(reordered_raw)
        )
    assert index_obj["entries"][32]["primary_position"] == 33

    # Root syntax checks happen before filesystem content access.
    for bad_root in ("relative/path", 123, tmp_path / "a" / ".." / "b"):
        with pytest.raises(ValueError):
            audit.audit_blind(
                root=bad_root, plan=plan, index_bytes=raw_index, index_sha256=index_sha
            )


def test_missing_or_planless_ledger_is_rejected_not_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packets = [_packet(pos % 3) for pos in range(39)]
    entries = [_entry(pos, packets[pos]) for pos in range(39)]
    raw_index = _index_raw(entries)
    index_sha = _sha(raw_index)
    plan = _plan(entries, index_sha)

    missing = tmp_path / "missing"
    empty = tmp_path / "empty"
    empty.mkdir()
    lock_only = tmp_path / "lock-only"
    lock_only.mkdir()
    (lock_only / ".lock").write_bytes(b"\x00")
    file_root = tmp_path / "file-root"
    file_root.write_bytes(b"not a directory")

    for root in (missing, empty, lock_only, file_root):
        called: list[str] = []

        def failing(*args: object, **kwargs: object) -> Any:
            called.append("called")
            raise AssertionError("missing/planless ledger must not reach inspect_run")

        with monkeypatch.context() as mp:
            mp.setattr(ledger, "inspect_run", failing)
            with pytest.raises(ValueError):
                audit.audit_blind(
                    root=root, plan=plan, index_bytes=raw_index, index_sha256=index_sha
                )
        assert called == []


# ---------------------------------------------------------------------------
# Bounded metadata walk before ledger inspection/content reads
# ---------------------------------------------------------------------------


def _pending_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    packets = [_packet(pos % 3) for pos in range(39)]
    entries = [_entry(pos, packets[pos]) for pos in range(39)]
    raw_index = _index_raw(entries)
    index_sha = _sha(raw_index)
    plan = _plan(entries, index_sha)
    root = tmp_path / "base-ledger"

    def work(pos: int, ev_dir: Path) -> None:
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        ledger.run(root, plan, work)
    return {
        "root": root,
        "plan": plan,
        "raw_index": raw_index,
        "index_sha": index_sha,
        "entries": entries,
    }


def _metadata_case_root(tmp_path: Path, base: dict[str, Any], name: str) -> Path:
    root = tmp_path / name
    shutil.copytree(base["root"], root)
    return root


def test_metadata_caps_layout_and_count_faults_rejected_before_content_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _pending_root(tmp_path, monkeypatch)
    cases: list[tuple[str, Callable[[Path], None]]] = []

    cases.append(("unknown-root", lambda r: (r / "extra.txt").write_bytes(b"x")))
    cases.append(
        ("staging-oversize",
         lambda r: ((r / ".staging").mkdir(exist_ok=True), (r / ".staging" / "blob.tmp").write_bytes(b"s" * 65_537))),
    )
    cases.append(("lock-oversize", lambda r: (r / ".lock").write_bytes(b"xx")))
    cases.append(
        ("metadata-combined",
         lambda r: (
             (r / "evidence" / "000000" / "start.json").write_bytes(b"a" * 40_000),
             (r / "evidence" / "000000" / "exchange.json").write_bytes(b"b" * 30_000),
         )),
    )
    cases.append(
        ("metadata-single-oversize",
         lambda r: (r / "evidence" / "000000" / "start.json").write_bytes(b"a" * 65_537)),
    )
    cases.append(
        ("stdout-oversize",
         lambda r: (r / "evidence" / "000000" / "stdout.bin").write_bytes(b"o" * 2_000_001)),
    )
    cases.append(
        ("stderr-oversize",
         lambda r: (r / "evidence" / "000000" / "stderr.bin").write_bytes(b"e" * 65_537)),
    )
    cases.append(
        ("unit-unknown-name",
         lambda r: (r / "evidence" / "000000" / "note.txt").write_bytes(b"x")),
    )
    cases.append(
        ("unit-nested-dir",
         lambda r: (r / "evidence" / "000000" / "nested").mkdir()),
    )
    cases.append(
        ("struct-nested-dir",
         lambda r: (r / "invocations" / "nested").mkdir()),
    )
    cases.append(
        ("noncanonical-unit-name",
         lambda r: (r / "evidence" / "0000").mkdir()),
    )
    cases.append(
        ("out-of-range-unit-name",
         lambda r: (r / "evidence" / "000039").mkdir()),
    )
    cases.append(
        ("staging-nested-dir",
         lambda r: (r / ".staging" / "nested").mkdir(parents=True, exist_ok=True)),
    )
    cases.append(
        ("struct-noncanonical",
         lambda r: (r / "intents" / "00001.json").write_bytes(b"{}")),
    )

    def add_many_staging(r: Path) -> None:
        staging = r / ".staging"
        staging.mkdir(exist_ok=True)
        for index in range(1_030):
            (staging / f"f{index:04d}.tmp").write_bytes(b"")

    cases.append(("count-cap", add_many_staging))

    for name, mutate_tree in cases:
        root = _metadata_case_root(tmp_path, base, name)
        mutate_tree(root)
        with monkeypatch.context() as mp:
            called: list[str] = []

            def failing(*args: object, **kwargs: object) -> Any:
                called.append("called")
                raise AssertionError("content read or inspect_run must not be reached")

            mp.setattr(ledger, "inspect_run", failing)
            mp.setattr("builtins.open", failing)
            with pytest.raises(ValueError) as caught:
                audit.audit_blind(
                    root=root,
                    plan=base["plan"],
                    index_bytes=base["raw_index"],
                    index_sha256=base["index_sha"],
                )
            assert called == [], name
            assert "blind audit:" in str(caught.value), (name, str(caught.value))


def test_metadata_walk_rejects_link_reparse_nonregular_and_multiply_linked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _pending_root(tmp_path, monkeypatch)
    target = base["root"] / "plan.json"
    real_lstat = os.lstat
    variants = [
        ("reparse", types.SimpleNamespace(
            st_mode=stat.S_IFREG | 0o600, st_nlink=1, st_size=target.stat().st_size,
            st_file_attributes=0x400,
        )),
        ("symlink", types.SimpleNamespace(
            st_mode=stat.S_IFLNK | 0o777, st_nlink=1, st_size=target.stat().st_size,
            st_file_attributes=0,
        )),
        ("hardlink", types.SimpleNamespace(
            st_mode=stat.S_IFREG | 0o600, st_nlink=2, st_size=target.stat().st_size,
            st_file_attributes=0,
        )),
        ("nonregular", types.SimpleNamespace(
            st_mode=stat.S_IFIFO | 0o600, st_nlink=1, st_size=0, st_file_attributes=0,
        )),
    ]
    for name, fake in variants:
        def fake_lstat(path: object, *args: object, _fake: Any = fake, **kwargs: object) -> Any:
            if Path(path) == target:
                return _fake
            return real_lstat(path, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(audit.os, "lstat", fake_lstat)
            called: list[str] = []

            def failing(*args: object, **kwargs: object) -> Any:
                called.append("called")
                raise AssertionError("must not reach inspect_run or open")

            mp.setattr(ledger, "inspect_run", failing)
            mp.setattr("builtins.open", failing)
            with pytest.raises(ValueError, match="blind audit:"):
                audit.audit_blind(
                    root=base["root"],
                    plan=base["plan"],
                    index_bytes=base["raw_index"],
                    index_sha256=base["index_sha"],
                )
            assert called == [], name


# ---------------------------------------------------------------------------
# Completed-unit tamper and semantic mismatch controls (internally rehashed)
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict:
    parsed = json.loads(path.read_bytes().decode("utf-8"))
    assert type(parsed) is dict
    return parsed


def _write_json(path: Path, obj: dict) -> None:
    path.write_bytes(_canonical(obj))


def _touch_start_chain(ev_dir: Path, start_obj: dict) -> None:
    _write_json(ev_dir / "start.json", start_obj)
    exchange = _load_json(ev_dir / "exchange.json")
    exchange["start_sha256"] = _sha((ev_dir / "start.json").read_bytes())
    _write_json(ev_dir / "exchange.json", exchange)
    result = _load_json(ev_dir / "result.json")
    result["exchange_sha256"] = _sha((ev_dir / "exchange.json").read_bytes())
    _write_json(ev_dir / "result.json", result)


def _mutate_exchange(ev_dir: Path, mutate_fn: Callable[[dict], None]) -> None:
    exchange = _load_json(ev_dir / "exchange.json")
    mutate_fn(exchange)
    _write_json(ev_dir / "exchange.json", exchange)
    result = _load_json(ev_dir / "result.json")
    result["exchange_sha256"] = _sha((ev_dir / "exchange.json").read_bytes())
    _write_json(ev_dir / "result.json", result)


def _mut_false_state(ev_dir: Path) -> None:
    result = _load_json(ev_dir / "result.json")
    result["disposition"] = "unique"
    result["validation_category"] = None
    result["diagnostic"] = None
    result["box"] = [150.0, 150.0, 170.0, 170.0]
    _write_json(ev_dir / "result.json", result)


def _mut_false_category(ev_dir: Path) -> None:
    result = _load_json(ev_dir / "result.json")
    result["validation_category"] = "schema"
    _write_json(ev_dir / "result.json", result)


def _mut_false_box(ev_dir: Path) -> None:
    result = _load_json(ev_dir / "result.json")
    result["box"] = [151.0, 150.0, 170.0, 170.0]
    _write_json(ev_dir / "result.json", result)


def _mut_bounds_input(ev_dir: Path) -> None:
    _mutate_exchange(ev_dir, lambda ex: ex.__setitem__("input_bytes_sent", -1))


def _mut_digest_stdout(ev_dir: Path) -> None:
    path = ev_dir / "stdout.bin"
    path.write_bytes(path.read_bytes() + b"x")


def _mut_timing_return(ev_dir: Path) -> None:
    start = _load_json(ev_dir / "start.json")
    _mutate_exchange(
        ev_dir, lambda ex: ex.__setitem__("returned_monotonic", start["monotonic_start"] - 1.0)
    )


def _mut_timing_bool(ev_dir: Path) -> None:
    _mutate_exchange(ev_dir, lambda ex: ex.__setitem__("returned_before_cutoff", False))


def _mut_timing_elapsed(ev_dir: Path) -> None:
    start = _load_json(ev_dir / "start.json")
    _mutate_exchange(
        ev_dir,
        lambda ex: ex.__setitem__("elapsed", start["monotonic_start"] - 1.0),
    )


def _mut_start_utc(ev_dir: Path) -> None:
    start = _load_json(ev_dir / "start.json")
    start["started_utc"] = "2000-01-01T00:00:00.000000Z"
    _touch_start_chain(ev_dir, start)


def _mut_start_cutoff(ev_dir: Path) -> None:
    start = _load_json(ev_dir / "start.json")
    start["effective_deadline"] = start["monotonic_start"] + 60.5
    _touch_start_chain(ev_dir, start)


def _mut_start_type(ev_dir: Path) -> None:
    start = _load_json(ev_dir / "start.json")
    start["monotonic_start"] = int(start["monotonic_start"])
    _touch_start_chain(ev_dir, start)


def _mut_exchange_type(ev_dir: Path) -> None:
    _mutate_exchange(ev_dir, lambda ex: ex.__setitem__("elapsed", 0))


def _mut_noncanonical_result(ev_dir: Path) -> None:
    path = ev_dir / "result.json"
    path.write_bytes(path.read_bytes() + b"\n")


def _mut_extra_field_result(ev_dir: Path) -> None:
    result = _load_json(ev_dir / "result.json")
    result["extra"] = 1
    _write_json(ev_dir / "result.json", result)


def _mut_missing_field_result(ev_dir: Path) -> None:
    result = _load_json(ev_dir / "result.json")
    del result["diagnostic"]
    _write_json(ev_dir / "result.json", result)


def _mut_bad_diagnostic_blank(ev_dir: Path) -> None:
    result = _load_json(ev_dir / "result.json")
    result["diagnostic"] = "reference response framing:   "
    _write_json(ev_dir / "result.json", result)


def _mut_bad_diagnostic_prefix(ev_dir: Path) -> None:
    result = _load_json(ev_dir / "result.json")
    result["diagnostic"] = "not a 0027 category-prefixed diagnostic"
    _write_json(ev_dir / "result.json", result)


def _mut_box_on_invalid(ev_dir: Path) -> None:
    result = _load_json(ev_dir / "result.json")
    result["box"] = [150.0, 150.0, 170.0, 170.0]
    _write_json(ev_dir / "result.json", result)


def _mut_alternate_valid_diagnostic(ev_dir: Path) -> None:
    result = _load_json(ev_dir / "result.json")
    result["diagnostic"] = "reference response framing: original preserved alternate text"
    _write_json(ev_dir / "result.json", result)


MUTATION_CASES: list[tuple[str, str, Callable[[Path], None]]] = [
    ("false_state", "unsupported", _mut_false_state),
    ("false_category", "framing", _mut_false_category),
    ("false_box", "unique", _mut_false_box),
    ("bounds_input", "unique", _mut_bounds_input),
    ("digest_stdout", "unique", _mut_digest_stdout),
    ("timing_return", "unique", _mut_timing_return),
    ("timing_bool", "unique", _mut_timing_bool),
    ("timing_elapsed", "unique", _mut_timing_elapsed),
    ("start_utc", "unique", _mut_start_utc),
    ("start_cutoff", "unique", _mut_start_cutoff),
    ("start_type", "unique", _mut_start_type),
    ("exchange_type", "unique", _mut_exchange_type),
    ("noncanonical_result", "unique", _mut_noncanonical_result),
    ("extra_field_result", "unique", _mut_extra_field_result),
    ("missing_field_result", "unique", _mut_missing_field_result),
    ("diagnostic_blank", "framing", _mut_bad_diagnostic_blank),
    ("diagnostic_prefix", "framing", _mut_bad_diagnostic_prefix),
    ("box_on_invalid", "framing", _mut_box_on_invalid),
]


@pytest.mark.parametrize(
    "case_name,scenario,mutation",
    MUTATION_CASES,
    ids=[item[0] for item in MUTATION_CASES],
)
def test_internally_rehashed_malformed_completed_units_rejected_while_ledger_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    scenario: str,
    mutation: Callable[[Path], None],
) -> None:
    built = _build_one_unit(tmp_path, monkeypatch, scenario=scenario, mutate=mutation)
    root = built["root"]
    inspected = ledger.inspect_run(root, built["plan"])
    assert inspected["counts"]["completed"] == 1
    assert inspected["counts"]["pending"] == 1
    assert inspected["units"][0]["status"] == "completed"
    before = _snapshot_tree(root)
    with pytest.raises(ValueError, match="blind audit:"):
        audit.audit_blind(
            root=root,
            plan=built["plan"],
            index_bytes=built["raw_index"],
            index_sha256=built["index_sha"],
        )
    assert _snapshot_tree(root) == before


def test_preserved_alternate_category_prefixed_diagnostic_accepted_per_d68(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _build_one_unit(
        tmp_path, monkeypatch, scenario="framing", mutate=_mut_alternate_valid_diagnostic
    )
    report = audit.audit_blind(
        root=built["root"],
        plan=built["plan"],
        index_bytes=built["raw_index"],
        index_sha256=built["index_sha"],
    )
    row = report["rows"][0]
    assert row["ledger_status"] == "completed"
    assert row["disposition"] == "unavailable_reply_invalid"
    assert row["validation_category"] == "framing"
    assert row["diagnostic"] == "reference response framing: original preserved alternate text"
    assert row["box"] is None


def test_completed_unit_missing_or_extra_file_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _build_one_unit(tmp_path, monkeypatch)
    root_missing = tmp_path / "missing" / "ledger"
    shutil.copytree(built["root"], root_missing)
    (root_missing / "evidence" / "000000" / "result.json").unlink()
    with pytest.raises(ValueError):
        audit.audit_blind(
            root=root_missing,
            plan=built["plan"],
            index_bytes=built["raw_index"],
            index_sha256=built["index_sha"],
        )

    root_extra = tmp_path / "extra" / "ledger"
    shutil.copytree(built["root"], root_extra)
    (root_extra / "evidence" / "000000" / "extra.txt").write_bytes(b"x")
    with pytest.raises(ValueError, match="blind audit:"):
        audit.audit_blind(
            root=root_extra,
            plan=built["plan"],
            index_bytes=built["raw_index"],
            index_sha256=built["index_sha"],
        )


# ---------------------------------------------------------------------------
# Fatal propagation and error boundedness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exception_type,expected",
    [
        (PermissionError, PermissionError),
        (MemoryError, MemoryError),
        (KeyboardInterrupt, KeyboardInterrupt),
        (ledger.LedgerCapacityError, ledger.LedgerCapacityError),
    ],
)
def test_fatal_packet_read_errors_propagate_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exception_type: type[BaseException],
    expected: type[BaseException],
) -> None:
    built = _build_one_unit(tmp_path, monkeypatch)
    injected = exception_type("synthetic fatal")

    def failing_read(entry: frames.FrameEntry) -> bytes:
        raise injected

    monkeypatch.setattr(frames, "read_packet", failing_read)
    with pytest.raises(expected) as caught:
        audit.audit_blind(
            root=built["root"],
            plan=built["plan"],
            index_bytes=built["raw_index"],
            index_sha256=built["index_sha"],
        )
    assert caught.value is injected


def test_busy_and_capacity_from_inspect_run_propagate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _build_one_unit(tmp_path, monkeypatch)
    for injected in (ledger.LedgerBusy("synthetic busy"), ledger.LedgerCapacityError("synthetic cap")):
        def failing_inspect(root: Path, plan: dict, _exc: BaseException = injected) -> dict:
            raise _exc

        with monkeypatch.context() as mp:
            mp.setattr(ledger, "inspect_run", failing_inspect)
            with pytest.raises(type(injected)) as caught:
                audit.audit_blind(
                    root=built["root"],
                    plan=built["plan"],
                    index_bytes=built["raw_index"],
                    index_sha256=built["index_sha"],
                )
            assert caught.value is injected


def test_errors_are_contextual_and_bounded_without_dumping_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = "PRIVATE_MARKER_SHOULD_NOT_APPEAR"

    def mutation(ev_dir: Path) -> None:
        path = ev_dir / "result.json"
        raw = path.read_bytes()
        path.write_bytes(raw + ("\n" + marker).encode("ascii"))

    built = _build_one_unit(tmp_path, monkeypatch, mutate=mutation)
    with pytest.raises(ValueError) as caught:
        audit.audit_blind(
            root=built["root"],
            plan=built["plan"],
            index_bytes=built["raw_index"],
            index_sha256=built["index_sha"],
        )
    message = str(caught.value)
    assert len(message) < 500
    assert marker not in message
    assert "blind audit:" in message
