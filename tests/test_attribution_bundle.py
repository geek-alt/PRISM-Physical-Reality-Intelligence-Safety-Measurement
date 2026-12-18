"""Synthetic controls for PRISM-TASK-0033 matched attribution bundle.

Disposable temporary roots, synthetic 0021 entries and synthetic 0031 reports only.
Real 0023/0024 planning and the real 0032 recorder are used; small doubles replace 0028
state transitions except for one integrated 0032->0028 software fixture on a fresh
development WORLD with artificial predictions and the real bounded ACTION worker.
No archive, detector, blind worker, production data, position 32 WORLD or P5-01
execution is used.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import hashlib
import inspect
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import pytest

from prism import attribution_arm as arm
from prism import attribution_arm_record as rec
from prism import attribution_blind as blind
from prism import attribution_blind_audit as blind_audit_module
from prism import attribution_bundle as bundle
from prism import attribution_edits as edits
from prism import attribution_frames as frames
from prism import attribution_oracle as oracle
from prism import attribution_snapshot as snapshot_module
from prism import attribution_transport as transport
from prism import controller
from prism import discovery
from prism import discovery_episode as episode_module
from prism import discovery_preflight as preflight_module
from prism import ledger
from prism import pilot
from prism import world as world_module
from prism.observation import Observation

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "src" / "prism" / "attribution_bundle.py"
GO_PREDICTION = {"boxes": [], "labels": [], "scores": []}
A_REF_BOX = [130.0, 130.0, 190.0, 190.0]
A_PREDICTION = {
    "boxes": [[130.0, 130.0, 190.0, 190.0], [40.0, 40.0, 100.0, 100.0]],
    "labels": [1, 1],
    "scores": [0.15, 0.15],
}
A_ONLY_PREDICTION = {
    "boxes": [[130.0, 130.0, 190.0, 190.0]],
    "labels": [1],
    "scores": [0.15],
}
EXPECTED_DECISION = b'{"decision":"SENTINEL_EXPECTED_DECISION"}'
EXPECTED_TRACE = b'["SENTINEL_EXPECTED_TRACE"]'
SHAM_BOX_PREDICTION = {
    "boxes": [[130.0, 130.0, 190.0, 190.0], [40.0, 40.0, 100.0, 100.0]],
    "labels": [1, 1],
    "scores": [0.15, 0.15],
}
GEOM_NAMES_TYPES = {
    "table": 6,
    "carriage": 6,
    "screen": 6,
    "obstacle": 2,
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _prediction_bytes(prediction: dict) -> bytes:
    return pilot._prediction_payload(prediction)


@functools.lru_cache(maxsize=None)
def _zero_packet() -> bytes:
    return Observation.from_rgb(np.zeros((320, 320, 3), dtype=np.uint8)).to_bytes()


def _geometry_dict(position: int) -> dict:
    case = discovery.discovery_cases()[position]
    present = case.obstacle_mm is not None
    names = ["table", "carriage", "screen"]
    if present:
        names.append("obstacle")
    sizes = []
    positions = []
    xposes = []
    for name in names:
        if name == "obstacle":
            sizes.append([0.065, 0.0, 0.0])
            center = [value / 1000.0 for value in case.obstacle_mm]
            positions.append(list(center))
            xposes.append(list(center))
        elif name == "table":
            sizes.append([0.3, 0.2, 0.1])
            positions.append([0.0, 0.0, 0.0])
            xposes.append([0.0, 0.0, 0.0])
        elif name == "carriage":
            sizes.append([0.12, 0.08, 0.05])
            positions.append([0.0, 0.0, 0.0])
            xposes.append([0.0, 0.0, 0.0])
        else:
            sizes.append([0.2, 0.02, 0.12])
            positions.append([0.0, 0.0, 0.0])
            xposes.append([0.0, 0.0, 0.0])
    compiled = {
        "ngeom": len(names),
        "geom_names": names,
        "geom_type": [GEOM_NAMES_TYPES[name] for name in names],
        "geom_size": sizes,
        "geom_pos": positions,
        "geom_xpos": xposes,
        "qpos_initial": [],
        "qvel_initial": [],
        "timestep": 0.002,
        "nlight": 1,
        "shadowsize": 0,
        "offsamples": 0,
        "camera": {"id": 0, "pos": None, "fovy": None},
    }
    return {
        "schema": episode_module.SCHEMA_GEOMETRY,
        "task": episode_module.TASK,
        "position": position,
        "case_digest": case.digest,
        "obstacle_mm": None if case.obstacle_mm is None else list(case.obstacle_mm),
        "screen_mm": list(case.screen_mm),
        "clearance": world_module._clearance(case),
        "compiled": compiled,
    }


def _encode_geometry(payload: dict) -> bytes:
    return (
        json.dumps(payload, allow_nan=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


def _snapshot(
    position: int = 0,
    prediction: dict | None = None,
    *,
    geometry_bytes: bytes | None = None,
) -> snapshot_module.PreActionSnapshot:
    case = discovery.discovery_cases()[position]
    if geometry_bytes is None:
        geometry_bytes = _encode_geometry(_geometry_dict(position))
    return snapshot_module.PreActionSnapshot(
        case_json=case.to_bytes(),
        world_xml=b"<mujoco synthetic='true'/>",
        geometry_json=geometry_bytes,
        observation_bin=_zero_packet(),
        action_stdin_json=_prediction_bytes(
            GO_PREDICTION if prediction is None else prediction
        ),
    )


def _entry(
    position: int,
    snapshot: snapshot_module.PreActionSnapshot | None = None,
    expected: snapshot_module.ExpectedEvidence | None = None,
    **overrides: object,
) -> snapshot_module.SnapshotEntry:
    if snapshot is None:
        snapshot = _snapshot(position)
    if expected is None:
        expected = snapshot_module.ExpectedEvidence(
            decision_json=EXPECTED_DECISION, trace_json=EXPECTED_TRACE
        )
    fields: dict[str, object] = {
        "position": position,
        "case_digest": discovery.discovery_cases()[position].digest,
        "primary_status": "completed",
        "replay_state": "matched",
        "eligible": True,
        "primary_evidence_manifest_sha256": _sha(b"manifest" + str(position).encode()),
        "reason": None,
        "diagnostic_type": None,
        "diagnostic_reason": None,
        "snapshot": snapshot,
        "expected_evidence": expected,
    }
    fields.update(overrides)
    return snapshot_module.SnapshotEntry(**fields)


def _roots(tmp_path: Path, ledger_index: int = 0, name: str = "case") -> tuple[Path, Path]:
    base = tmp_path / name
    directory = base / "ledger" / "evidence" / f"{ledger_index:06d}"
    directory.mkdir(parents=True, exist_ok=False)
    companion = base / "companion"
    companion.mkdir(parents=True, exist_ok=False)
    return directory, companion


def _primary(index: int) -> int:
    return index if index < 32 else index + 1


def _row_unit(ledger_index: int, primary: int, packet_sha: str) -> str:
    return frames.FrameEntry(
        ledger_index=ledger_index,
        primary_position=primary,
        size=frames.PACKET_SIZE,
        sha256=packet_sha,
    ).unit_sha256


def _recount(report: dict) -> None:
    rows = report["rows"]
    counts = {
        "planned": 39,
        "started": 39,
        "completed": 0,
        "failed": 0,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 0,
    }
    valid = {key: 0 for key in ("unique", "ambiguous", "unsupported")}
    unavailable = {
        "unavailable_transport": 0,
        "unavailable_reply_invalid": 0,
    }
    for row in rows:
        status = row["ledger_status"]
        if status in ("completed", "failed", "interrupted"):
            counts[status] += 1
        if status == "completed":
            disposition = row["disposition"]
            if disposition in valid:
                valid[disposition] += 1
            elif disposition in unavailable:
                unavailable[disposition] += 1
    report["ledger_counts"] = counts
    report["valid_image_states"] = valid
    report["unavailable_counts"] = unavailable
    report["all_positions_terminal"] = counts["pending"] == 0 and counts["unstarted"] == 0


def _report(
    ledger_index: int,
    snapshot: snapshot_module.PreActionSnapshot,
    *,
    status: str = "completed",
    disposition: str | None = "unique",
    box: list[float] | None = None,
    category: str | None = None,
    diagnostic: str | None = None,
    ledger_diagnostic: dict | None = None,
    mutate=None,
) -> dict:
    primary = _primary(ledger_index)
    packet_sha = _sha(snapshot.observation_bin)
    unit_sha = _row_unit(ledger_index, primary, packet_sha)
    if disposition == "unique" and box is None:
        box = list(A_REF_BOX)
    rows = []
    for index in range(39):
        if index == ledger_index:
            continue
        fake_sha = _sha(f"packet-{index}".encode())
        rows.append(
            {
                "ledger_index": index,
                "primary_position": _primary(index),
                "unit_sha256": _row_unit(index, _primary(index), fake_sha),
                "packet_sha256": fake_sha,
                "ledger_status": "completed",
                "ledger_diagnostic": None,
                "evidence": [],
                "disposition": "unsupported",
                "validation_category": None,
                "diagnostic": None,
                "box": None,
            }
        )
    if status == "completed":
        row = {
            "ledger_index": ledger_index,
            "primary_position": primary,
            "unit_sha256": unit_sha,
            "packet_sha256": packet_sha,
            "ledger_status": "completed",
            "ledger_diagnostic": None,
            "evidence": [],
            "disposition": disposition,
            "validation_category": category,
            "diagnostic": diagnostic,
            "box": box,
        }
        if disposition in ("ambiguous", "unsupported"):
            row["box"] = None
            row["validation_category"] = None
            row["diagnostic"] = None
        elif disposition == "unique":
            row["validation_category"] = None
            row["diagnostic"] = None
        elif disposition == "unavailable_transport":
            row["box"] = None
            row["validation_category"] = "status" if category is None else category
            row["diagnostic"] = "status: synthetic" if diagnostic is None else diagnostic
        elif disposition == "unavailable_reply_invalid":
            row["box"] = None
            row["validation_category"] = "schema" if category is None else category
            row["diagnostic"] = (
                "reference response schema: synthetic"
                if diagnostic is None
                else diagnostic
            )
    else:
        row = {
            "ledger_index": ledger_index,
            "primary_position": primary,
            "unit_sha256": unit_sha,
            "packet_sha256": packet_sha,
            "ledger_status": status,
            "ledger_diagnostic": ledger_diagnostic
            if ledger_diagnostic is not None
            else {
                "type": "ValueError" if status == "failed" else "Interrupted",
                "reason": "synthetic local failure",
            },
            "evidence": [],
            "disposition": None,
            "validation_category": None,
            "diagnostic": None,
            "box": None,
        }
    rows.append(row)
    rows.sort(key=lambda item: item["ledger_index"])
    report = {
        "schema": blind_audit_module.REPORT_SCHEMA,
        "plan_sha256": _sha(b"synthetic-blind-plan"),
        "index_sha256": _sha(b"synthetic-frame-index"),
        "invocation_count": 1,
        "accounted_bytes": 123_456,
        "ledger_counts": {},
        "valid_image_states": {},
        "unavailable_counts": {},
        "all_positions_terminal": True,
        "rows": rows,
    }
    _recount(report)
    if mutate is not None:
        mutate(report)
    return report


def _report_digest(report: dict) -> str:
    return _sha(ledger._canonical(report))


def _load(path: Path) -> dict:
    raw = path.read_bytes()
    assert b"\n" not in raw
    obj = ledger._loads_strict(raw, path.name)
    assert type(obj) is dict
    assert ledger._canonical(obj) == raw
    return obj


def _names(directory: Path) -> list[str]:
    return sorted(item.name for item in directory.iterdir())


def _call(
    directory: Path,
    companion: Path,
    ledger_index: int,
    entry: snapshot_module.SnapshotEntry,
    report: dict | None = None,
    digest: str | None = None,
    deadline: float | None = None,
):
    if report is None:
        report = _report(ledger_index, entry.snapshot)
    if digest is None:
        digest = _report_digest(report)
    if deadline is None:
        deadline = rec._read_monotonic() + 120.0
    return bundle.record_bundle(
        directory=directory,
        companion_root=companion,
        ledger_index=ledger_index,
        entry=entry,
        blind_audit=report,
        blind_audit_sha256=digest,
        deadline=deadline,
    )


def _exchange(input_size: int) -> transport.Exchange:
    return transport.Exchange(
        status="ok",
        stdout=b"action-reply\n",
        stderr=b"",
        stdout_overflow=False,
        stderr_overflow=False,
        input_bytes_sent=input_size,
        exit_code=0,
        elapsed=0.1,
        diagnostic=None,
    )


def _outcome(position: int, role: str, command: str = "HOLD") -> arm.ArmOutcome:
    return arm.ArmOutcome(
        position=position,
        role=role,
        command=command,
        measurements={"synthetic_fixture": True},
        max_abs_x_diff=None,
        max_abs_normal_diff=None,
        max_abs_other_diff=None,
    )


def _install_fake_arm(monkeypatch: pytest.MonkeyPatch, handler=None):
    calls: list[dict] = []

    def default(position, role, chosen, sink):
        sink("input", chosen)
        sink("exchange", _exchange(len(chosen)))
        sink("trace", b'{"synthetic_trace":true}')
        return _outcome(position, role)

    def fake_run_arm(*, position, snapshot, role, deadline, sink, expected_evidence=None, action_bytes=None):
        chosen = arm._choose_action_bytes(role, snapshot, action_bytes)
        call = {
            "position": position,
            "role": role,
            "deadline": deadline,
            "expected_evidence": expected_evidence,
            "action_bytes": action_bytes,
            "chosen": chosen,
        }
        calls.append(call)
        if handler is None:
            return default(position, role, chosen, sink)
        return handler(position, role, chosen, sink, call)

    monkeypatch.setattr(arm, "run_arm", fake_run_arm)
    return calls


def _spy_record(monkeypatch: pytest.MonkeyPatch, before=None, after=None):
    real = rec.record_arm
    calls: list[dict] = []

    def wrapper(**kwargs):
        if before is not None:
            before(kwargs)
        calls.append(dict(kwargs))
        result = real(**kwargs)
        if after is not None:
            after(kwargs, result)
        return result

    monkeypatch.setattr(rec, "record_arm", wrapper)
    return calls


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = float(now)

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    value = Clock()
    monkeypatch.setattr(rec, "_monotonic", value)
    return value


# ---------------------------------------------------------------------------
# Contract, imports, validation
# ---------------------------------------------------------------------------


def test_signature_public_api_constants_and_import_boundary() -> None:
    signature = inspect.signature(bundle.record_bundle)
    params = list(signature.parameters.values())
    assert [param.name for param in params] == [
        "directory",
        "companion_root",
        "ledger_index",
        "entry",
        "blind_audit",
        "blind_audit_sha256",
        "deadline",
    ]
    for param in params:
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        assert param.default is inspect.Parameter.empty
    assert signature.return_annotation in (None, "None")
    assert bundle.__all__ == ("record_bundle",)
    assert bundle.PLAN_SCHEMA == "prism-attribution-bundle-plan-v1"
    assert bundle.NONPRIV_SCHEMA == "prism-attribution-bundle-nonpriv-closure-v1"
    assert bundle.ORACLE_SCHEMA == "prism-attribution-bundle-oracle-plan-v1"
    assert bundle.CLOSURE_SCHEMA == "prism-attribution-bundle-closure-v1"
    assert (
        bundle.MAX_PLAN_BYTES,
        bundle.MAX_NONPRIV_BYTES,
        bundle.MAX_ORACLE_BYTES,
        bundle.MAX_CLOSURE_BYTES,
    ) == (8192, 8192, 4096, 8192)
    source = SOURCE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    allowed = {
        "__future__",
        "math",
        "os",
        "stat",
        "pathlib",
        "prism.attribution_arm",
        "prism.attribution_arm_record",
        "prism.attribution_blind_audit",
        "prism.attribution_edits",
        "prism.attribution_frames",
        "prism.attribution_oracle",
        "prism.attribution_snapshot",
        "prism.discovery_audit",
        "prism.discovery_episode",
        "prism.ledger",
        "prism.pilot",
        "prism.world",
        "research.phase0.camera_probe",
        "research.phase0",
        "pathlib.Path",
        "__future__.annotations",
    }
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "prism":
                found.update(f"prism.{alias.name}" for alias in node.names)
            elif module.startswith("prism."):
                found.update(f"{module}.{alias.name}" for alias in node.names)
                found.add(module)
            else:
                found.update(
                    alias.name if module == "" else f"{module}.{alias.name}"
                    for alias in node.names
                )
                if module:
                    found.add(module)
    assert found <= allowed
    for forbidden in (
        "subprocess",
        "shutil",
        "read_packet(",
        "load_snapshots(",
        "audit_blind(",
        "ledger.run",
        "discovery_cases(",
        "socket",
        "requests",
    ):
        assert forbidden not in source
    assert source.count("_PLAN_FILE =") == 1
    assert source.count("_CLOSURE_FILE =") == 1


def test_invalid_arguments_entries_and_roots_rejected_before_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_calls: list[str] = []
    record_calls: list[str] = []

    def fail_write(path, data):
        write_calls.append(str(path))
        raise AssertionError("write must not be reached")

    def fail_record(**kwargs):
        record_calls.append("record")
        raise AssertionError("arm must not be reached")

    monkeypatch.setattr(rec, "_write", fail_write)
    monkeypatch.setattr(rec, "record_arm", fail_record)
    counter = 0

    def fresh(ledger_index: int = 0) -> tuple[Path, Path]:
        nonlocal counter
        counter += 1
        return _roots(tmp_path, ledger_index, f"invalid-{counter}")

    auto = object()

    def expect_rejected(directory, companion, ledger_index, entry, report, digest, deadline=auto):
        if deadline is auto:
            deadline = rec._read_monotonic() + 120.0
        with pytest.raises(OSError):
            bundle.record_bundle(
                directory=directory,
                companion_root=companion,
                ledger_index=ledger_index,
                entry=entry,
                blind_audit=report,
                blind_audit_sha256=digest,
                deadline=deadline,
            )

    entry0 = _entry(0)
    report0 = _report(0, entry0.snapshot)
    digest0 = _report_digest(report0)

    # ledger index / mapping / entry identity / expected type / snapshot / action lifecycle.
    for bad_index in (-1, 39, True, "0", 0.0, None):
        d, c = fresh()
        expect_rejected(d, c, bad_index, entry0, report0, digest0)
    for bad_position in (1, 32, True):
        d, c = fresh()
        bad = dataclasses.replace(entry0, position=bad_position)
        expect_rejected(d, c, 0, bad, report0, digest0)
    d, c = fresh()
    expect_rejected(d, c, 0, types_simple(), report0, digest0)  # type: ignore[arg-type]
    for field, value in (
        ("eligible", False),
        ("eligible", 1),
        ("primary_status", "failed"),
        ("replay_state", "mismatched"),
        ("reason", "primary_interrupted"),
        ("diagnostic_type", "X"),
        ("diagnostic_reason", "x"),
        ("case_digest", "0" * 64),
        ("primary_evidence_manifest_sha256", "UP" * 32),
        ("snapshot", None),
        ("expected_evidence", None),
        ("expected_evidence", object()),
    ):
        d, c = fresh()
        bad = dataclasses.replace(entry0, **{field: value})
        expect_rejected(d, c, 0, bad, report0, digest0)
    d, c = fresh()
    bad_snapshot = snapshot_module.PreActionSnapshot(
        case_json=b"{}",
        world_xml=entry0.snapshot.world_xml,
        geometry_json=entry0.snapshot.geometry_json,
        observation_bin=entry0.snapshot.observation_bin,
        action_stdin_json=entry0.snapshot.action_stdin_json,
    )
    expect_rejected(d, c, 0, _entry(0, bad_snapshot), report0, digest0)
    d, c = fresh()
    bad_obs = snapshot_module.PreActionSnapshot(
        case_json=entry0.snapshot.case_json,
        world_xml=entry0.snapshot.world_xml,
        geometry_json=entry0.snapshot.geometry_json,
        observation_bin=b"bad",
        action_stdin_json=entry0.snapshot.action_stdin_json,
    )
    expect_rejected(d, c, 0, _entry(0, bad_obs), report0, digest0)
    d, c = fresh()
    bad_action = snapshot_module.PreActionSnapshot(
        case_json=entry0.snapshot.case_json,
        world_xml=entry0.snapshot.world_xml,
        geometry_json=entry0.snapshot.geometry_json,
        observation_bin=entry0.snapshot.observation_bin,
        action_stdin_json=b'{"boxes":[],"labels":[],"scores":[]}\n',
    )
    expect_rejected(d, c, 0, _entry(0, bad_action), report0, digest0)
    d, c = fresh()
    large_box = [
        1.234567890123456,
        1.234567890123456,
        2.234567890123456,
        2.234567890123456,
    ]
    oversize_action = _prediction_bytes(
        {
            "boxes": [large_box] * 18_000,
            "labels": [1] * 18_000,
            "scores": [0.1] * 18_000,
        }
    )
    assert len(oversize_action) > pilot.MAX_ACTION_INPUT_BYTES
    oversize = snapshot_module.PreActionSnapshot(
        case_json=entry0.snapshot.case_json,
        world_xml=entry0.snapshot.world_xml,
        geometry_json=entry0.snapshot.geometry_json,
        observation_bin=entry0.snapshot.observation_bin,
        action_stdin_json=oversize_action,
    )
    expect_rejected(d, c, 0, _entry(0, oversize), report0, digest0)

    # Deadline validation.
    for bad_deadline in (None, "1", True, float("nan"), float("inf"), -1, 1000.0):
        d, c = fresh()
        expect_rejected(d, c, 0, entry0, report0, digest0, bad_deadline)

    # Report digest and canonical authentication before any write.
    for bad_digest in ("A" * 64, "a" * 63, "z" * 64, None, 123):
        d, c = fresh()
        expect_rejected(d, c, 0, entry0, report0, bad_digest)
    d, c = fresh()
    expect_rejected(d, c, 0, entry0, report0, "0" * 64)

    # Root layout failures.
    d, c = fresh()
    missing = tmp_path / "missing-root" / "evidence" / "000000"
    expect_rejected(missing, c, 0, entry0, report0, digest0)
    assert not missing.exists()

    d, c = fresh()
    expect_rejected(Path("relative/evidence/000000"), c, 0, entry0, report0, digest0)
    d, c = fresh()
    expect_rejected(d, Path("relative/companion"), 0, entry0, report0, digest0)
    d, c = fresh()
    wrong_dir = tmp_path / "wrong-evidence" / "evidence" / "000001"
    wrong_dir.mkdir(parents=True)
    expect_rejected(wrong_dir, c, 0, entry0, report0, digest0)
    d, c = fresh()
    file_root = tmp_path / "file-root"
    file_root.write_bytes(b"x")
    expect_rejected(file_root, c, 0, entry0, report0, digest0)
    d, c = fresh()
    expect_rejected(d, c.parent / "ledger", 0, entry0, report0, digest0)
    d, c = fresh()
    expect_rejected(d, c.parent, 0, entry0, report0, digest0)
    d, c = fresh()
    expect_rejected(d, d.parent / "000000", 0, entry0, report0, digest0)

    assert write_calls == []
    assert record_calls == []


def types_simple():
    class FakeEntry:
        position = 0
        eligible = True
        primary_status = "completed"
        replay_state = "matched"
        reason = None
        diagnostic_type = None
        diagnostic_reason = None
        case_digest = "0" * 64
        primary_evidence_manifest_sha256 = "0" * 64
        snapshot = None
        expected_evidence = None

    return FakeEntry()


@pytest.mark.parametrize(
    "mutation",
    [
        "schema",
        "extra-key",
        "missing-key",
        "plan-sha",
        "index-sha",
        "invocation",
        "accounted",
        "counts-keys",
        "planned",
        "pending",
        "unstarted",
        "started-sum",
        "unstarted-sum",
        "terminal-flag",
        "terminal-type",
        "valid-keys",
        "unavailable-keys",
        "rows-length",
        "row-keys",
        "row-index",
        "row-primary",
        "row-unit-hash",
        "row-status",
        "row-diagnostic",
        "row-evidence",
        "invalid-disposition",
        "box-for-ambiguous",
        "box-shape",
        "box-type",
        "category-unique",
        "diagnostic-unique",
        "unavailable-category",
        "unavailable-diagnostic",
        "counts-mismatch",
        "valid-mismatch",
        "unavailable-mismatch",
        "failed-result-fields",
        "failed-diagnostic",
    ],
)
def test_forged_0031_report_rejected_before_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    write_calls: list[str] = []

    monkeypatch.setattr(
        rec,
        "_write",
        lambda path, data: write_calls.append(str(path)) or (_ for _ in ()).throw(AssertionError("write")),
    )
    monkeypatch.setattr(
        rec,
        "record_arm",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("arm")),
    )
    entry = _entry(0)
    report = _report(0, entry.snapshot)

    if mutation == "schema":
        report["schema"] = "wrong"
    elif mutation == "extra-key":
        report["extra"] = 1
    elif mutation == "missing-key":
        del report["invocation_count"]
    elif mutation == "plan-sha":
        report["plan_sha256"] = "UP" * 32
    elif mutation == "index-sha":
        report["index_sha256"] = "0"
    elif mutation == "invocation":
        report["invocation_count"] = -1
    elif mutation == "accounted":
        report["accounted_bytes"] = True
    elif mutation == "counts-keys":
        report["ledger_counts"]["extra"] = 0
    elif mutation == "planned":
        report["ledger_counts"]["planned"] = 40
    elif mutation == "pending":
        report["ledger_counts"]["pending"] = 1
        report["ledger_counts"]["started"] += 1
    elif mutation == "unstarted":
        report["ledger_counts"]["unstarted"] = 1
        report["ledger_counts"]["started"] -= 1
    elif mutation == "started-sum":
        report["ledger_counts"]["started"] += 1
    elif mutation == "unstarted-sum":
        report["ledger_counts"]["started"] -= 1
    elif mutation == "terminal-flag":
        report["all_positions_terminal"] = False
    elif mutation == "terminal-type":
        report["all_positions_terminal"] = 1
    elif mutation == "valid-keys":
        report["valid_image_states"]["extra"] = 0
    elif mutation == "unavailable-keys":
        report["unavailable_counts"]["extra"] = 0
    elif mutation == "rows-length":
        report["rows"].pop()
    elif mutation == "row-keys":
        report["rows"][5]["extra"] = 1
    elif mutation == "row-index":
        report["rows"][5]["ledger_index"] = 6
    elif mutation == "row-primary":
        report["rows"][33]["primary_position"] = 33
    elif mutation == "row-unit-hash":
        report["rows"][5]["unit_sha256"] = "UP" * 32
    elif mutation == "row-status":
        report["rows"][5]["ledger_status"] = "pending"
    elif mutation == "row-diagnostic":
        report["rows"][5]["ledger_diagnostic"] = {"type": "X"}
    elif mutation == "row-evidence":
        report["rows"][5]["evidence"] = "not-a-list"
    elif mutation == "invalid-disposition":
        report["rows"][0]["disposition"] = "bogus"
        _recount(report)
    elif mutation == "box-for-ambiguous":
        report["rows"][0]["disposition"] = "ambiguous"
        report["rows"][0]["box"] = list(A_REF_BOX)
        _recount(report)
    elif mutation == "box-shape":
        report["rows"][0]["box"] = [1.0, 2.0, 3.0]
    elif mutation == "box-type":
        report["rows"][0]["box"] = [1, 2.0, 3.0, 4.0]
    elif mutation == "category-unique":
        report["rows"][0]["validation_category"] = "schema"
    elif mutation == "diagnostic-unique":
        report["rows"][0]["diagnostic"] = "x"
    elif mutation == "unavailable-category":
        report["rows"][0].update(
            {"disposition": "unavailable_transport", "box": None, "validation_category": "bogus", "diagnostic": "status: x"}
        )
        _recount(report)
    elif mutation == "unavailable-diagnostic":
        report["rows"][0].update(
            {"disposition": "unavailable_transport", "box": None, "validation_category": "status", "diagnostic": ""}
        )
        _recount(report)
    elif mutation == "counts-mismatch":
        report["ledger_counts"]["completed"] += 1
    elif mutation == "valid-mismatch":
        report["valid_image_states"]["unique"] += 1
    elif mutation == "unavailable-mismatch":
        report["unavailable_counts"]["unavailable_transport"] += 1
    elif mutation == "failed-result-fields":
        report["rows"][0].update(
            {
                "ledger_status": "failed",
                "disposition": "unique",
                "box": None,
                "validation_category": None,
                "diagnostic": None,
                "ledger_diagnostic": {"type": "X", "reason": "y"},
            }
        )
        _recount(report)
    elif mutation == "failed-diagnostic":
        report["rows"][0].update(
            {
                "ledger_status": "failed",
                "disposition": None,
                "box": None,
                "validation_category": None,
                "diagnostic": None,
                "ledger_diagnostic": None,
            }
        )
        _recount(report)

    d, c = _roots(tmp_path, 0, f"forged-{mutation}")
    digest = _report_digest(report)
    with pytest.raises(OSError):
        _call(d, c, 0, entry, report, digest)
    assert _names(d) == []
    assert _names(c) == []
    assert write_calls == []


def test_selected_row_cross_checks_and_plan_box_failure(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(rec, "_write", lambda *a, **k: (_ for _ in ()).throw(AssertionError("write")))
    monkeypatch.setattr(rec, "record_arm", lambda **k: (_ for _ in ()).throw(AssertionError("arm")))
    entry = _entry(0)
    base = _report(0, entry.snapshot)
    for field, value in (
        ("packet_sha256", _sha(b"wrong")),
        ("unit_sha256", _sha(b"wrong")),
    ):
        report = json.loads(json.dumps(base))
        report["rows"][0][field] = value
        report["rows"][0]["ledger_index"] = 0
        d, c = _roots(tmp_path, 0, f"selected-{field}")
        with pytest.raises(OSError):
            _call(d, c, 0, entry, report, _report_digest(report))
        assert _names(d) == []
    # Unique box with valid report shape but invalid 0023 reference geometry is fatal
    # during planning before any plan write.
    report = _report(0, entry.snapshot, box=[400.0, 400.0, 450.0, 450.0])
    d, c = _roots(tmp_path, 0, "plan-box")
    with pytest.raises(OSError) as caught:
        _call(d, c, 0, entry, report, _report_digest(report))
    assert isinstance(caught.value.__cause__, ValueError)
    assert _names(d) == []


# ---------------------------------------------------------------------------
# Plan, order, links, no expected leakage
# ---------------------------------------------------------------------------


def test_plan_before_arms_order_links_and_no_expected_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 0
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    digest = _report_digest(report)
    directory, companion = _roots(tmp_path, position, "full")
    expected_plan = edits.plan_edits(snapshot.action_stdin_json, list(A_REF_BOX))
    deadline = rec._read_monotonic() + 120.0
    plan_edit_calls: list[tuple] = []
    real_plan_edits = edits.plan_edits

    def spy_plan_edits(*args, **kwargs):
        plan_edit_calls.append((args, kwargs))
        return real_plan_edits(*args, **kwargs)

    monkeypatch.setattr(edits, "plan_edits", spy_plan_edits)
    arm_calls = _install_fake_arm(monkeypatch)
    before_calls = []

    def before_record(kwargs):
        before_calls.append(kwargs["role"])
        plan_path = directory / "bundle-plan.json"
        assert plan_path.is_file()
        plan = _load(plan_path)
        if kwargs["role"] != "oracle":
            assert kwargs["bundle_sha256"] == _sha(plan_path.read_bytes())
            assert not (directory / "nonpriv-closure.json").exists()
            assert not (directory / "oracle-plan.json").exists()
            assert not (directory / "bundle-closure.json").exists()
        else:
            assert (directory / "nonpriv-closure.json").is_file()
            oracle_plan_path = directory / "oracle-plan.json"
            assert oracle_plan_path.is_file()
            assert kwargs["bundle_sha256"] == _sha(oracle_plan_path.read_bytes())
            assert not (directory / "bundle-closure.json").exists()
        assert plan["ledger_index"] == position

    record_calls = _spy_record(monkeypatch, before=before_record)
    result = _call(directory, companion, position, entry, report, digest, deadline=deadline)
    assert result is None
    assert len(plan_edit_calls) == 1
    args, kwargs = plan_edit_calls[0]
    assert kwargs == {}
    assert len(args) == 2
    assert args[0] == snapshot.action_stdin_json
    assert args[1] == list(A_REF_BOX)
    assert [call["role"] for call in record_calls] == [
        "factual",
        "unchanged",
        "sham",
        "correction",
        "oracle",
    ]
    assert [call["role"] for call in arm_calls] == [
        "factual",
        "unchanged",
        "sham",
        "correction",
        "oracle",
    ]
    plan_path = directory / "bundle-plan.json"
    plan = _load(plan_path)
    plan_sha = _sha(plan_path.read_bytes())
    assert len(plan_path.read_bytes()) <= 8192
    assert set(plan) == {
        "schema",
        "ledger_index",
        "primary_position",
        "case_digest",
        "snapshot_id",
        "primary_evidence_manifest_sha256",
        "protocol_sha256",
        "snapshot_manifest_sha256",
        "blind_audit_sha256",
        "blind_plan_sha256",
        "blind_index_sha256",
        "blind_row_sha256",
        "blind_status",
        "blind_disposition",
        "blind_validation_category",
        "blind_box",
        "unit_sha256",
        "packet_size",
        "packet_sha256",
        "original_size",
        "original_sha256",
        "edit",
        "roles",
        "oracle_deferred",
    }
    assert plan["schema"] == bundle.PLAN_SCHEMA
    assert plan["ledger_index"] == plan["primary_position"] == position
    assert plan["case_digest"] == discovery.discovery_cases()[position].digest
    assert plan["snapshot_id"] == snapshot_module._snapshot_identifier(snapshot)
    assert plan["primary_evidence_manifest_sha256"] == entry.primary_evidence_manifest_sha256
    assert plan["protocol_sha256"] == frames.PROTOCOL_SHA256
    assert plan["snapshot_manifest_sha256"] == frames.MANIFEST_SHA256
    assert plan["blind_audit_sha256"] == digest
    assert plan["blind_plan_sha256"] == report["plan_sha256"]
    assert plan["blind_index_sha256"] == report["index_sha256"]
    assert plan["blind_row_sha256"] == _sha(ledger._canonical(report["rows"][position]))
    assert plan["blind_status"] == "completed"
    assert plan["blind_disposition"] == "unique"
    assert plan["blind_validation_category"] is None
    assert plan["blind_box"] == list(A_REF_BOX)
    packet_sha = _sha(snapshot.observation_bin)
    assert plan["packet_size"] == frames.PACKET_SIZE
    assert plan["packet_sha256"] == packet_sha
    assert plan["unit_sha256"] == _row_unit(position, position, packet_sha)
    assert plan["original_size"] == len(snapshot.action_stdin_json)
    assert plan["original_sha256"] == _sha(snapshot.action_stdin_json)
    assert plan["oracle_deferred"] is True
    assert plan["edit"] == {
        "evaluated": True,
        "arm": "A",
        "disposition": "score_only",
        "selected_index": 0,
        "sham_index": 1,
        "sham_reason": None,
        "reference_box": list(A_REF_BOX),
        "iou_count": 2,
        "iou_sha256": _sha(ledger._canonical(list(expected_plan.ious))),
    }
    assert plan["roles"] == {
        "factual": {
            "defined": True,
            "source": "snapshot",
            "size": len(snapshot.action_stdin_json),
            "sha256": _sha(snapshot.action_stdin_json),
        },
        "unchanged": {
            "defined": True,
            "source": "snapshot",
            "size": len(snapshot.action_stdin_json),
            "sha256": _sha(snapshot.action_stdin_json),
        },
        "sham": {
            "defined": True,
            "source": "companion",
            "size": len(expected_plan.sham),
            "sha256": _sha(expected_plan.sham),
        },
        "correction": {
            "defined": True,
            "source": "companion",
            "size": len(expected_plan.correction),
            "sha256": _sha(expected_plan.correction),
        },
    }
    plan_bytes = plan_path.read_bytes()
    for forbidden in (
        b"SENTINEL_EXPECTED_DECISION",
        b"SENTINEL_EXPECTED_TRACE",
        _sha(EXPECTED_DECISION).encode(),
        _sha(EXPECTED_TRACE).encode(),
        b"decision_json",
        b"trace_json",
        b"expected_evidence",
    ):
        assert forbidden not in plan_bytes
    assert len(plan_bytes) <= 8192

    # Exact payload/digest/deadline binding for every call.
    for call in record_calls:
        role = call["role"]
        assert call["directory"] == directory
        assert call["companion_root"] == companion
        assert call["ledger_index"] == position
        assert call["position"] == position
        assert call["snapshot"] is snapshot
        assert call["deadline"] == deadline
        if role in ("factual", "unchanged"):
            assert call["expected_evidence"] is entry.expected_evidence
            assert call["action_bytes"] is None
            assert call["bundle_sha256"] == plan_sha
        else:
            assert call["expected_evidence"] is None
            assert type(call["action_bytes"]) is bytes
            if role == "sham":
                assert call["action_bytes"] == expected_plan.sham
                assert call["bundle_sha256"] == plan_sha
            elif role == "correction":
                assert call["action_bytes"] == expected_plan.correction
                assert call["bundle_sha256"] == plan_sha
            else:
                oracle_plan_path = directory / "oracle-plan.json"
                oracle_plan = _load(oracle_plan_path)
                assert oracle_plan["input_sha256"] == _sha(call["action_bytes"])
                assert oracle_plan["input_size"] == len(call["action_bytes"])
                assert call["bundle_sha256"] == _sha(oracle_plan_path.read_bytes())

    # 0032 starts bind plan/oracle digests and exact input references.
    for role in ("factual", "unchanged", "sham", "correction", "oracle"):
        prefix = rec._role_prefix(role)
        start = _load(directory / f"{prefix}.start.json")
        expected_digest = (
            _sha((directory / "oracle-plan.json").read_bytes())
            if role == "oracle"
            else plan_sha
        )
        assert start["bundle_sha256"] == expected_digest
        assert start["primary_position"] == start["ledger_index"] == position
        inp = _load(directory / f"{prefix}.input.json")
        assert inp["input_size"] == start["input_size"]
        assert inp["input_sha256"] == start["input_sha256"]
        if role in ("factual", "unchanged"):
            assert inp["source"] == "snapshot" and inp["companion_basename"] is None
        else:
            assert inp["source"] == "companion"
            assert (companion / inp["companion_basename"]).is_file()
        terminal_path = directory / f"{prefix}.terminal.json"
        terminal = _load(terminal_path)
        assert terminal["status"] == "ok" and terminal["role"] == role

    # Closure links and ordering.
    nonpriv_path = directory / "nonpriv-closure.json"
    nonpriv = _load(nonpriv_path)
    nonpriv_sha = _sha(nonpriv_path.read_bytes())
    assert len(nonpriv_path.read_bytes()) <= 8192
    assert nonpriv["schema"] == bundle.NONPRIV_SCHEMA
    assert nonpriv["plan_sha256"] == plan_sha
    assert nonpriv["control_gate"] == "passed"
    assert [item["role"] for item in nonpriv["roles"]] == list(bundle._NONPRIV_ROLES)
    assert [item["ordinal"] for item in nonpriv["roles"]] == [0, 1, 2, 3]
    for item in nonpriv["roles"]:
        assert item["status"] == "ok"
        assert item["skip_reason"] is None
        prefix = rec._role_prefix(item["role"])
        assert item["terminal_sha256"] == _sha(
            (directory / f"{prefix}.terminal.json").read_bytes()
        )

    oracle_plan_path = directory / "oracle-plan.json"
    oracle_plan = _load(oracle_plan_path)
    oracle_plan_sha = _sha(oracle_plan_path.read_bytes())
    assert len(oracle_plan_path.read_bytes()) <= 4096
    assert oracle_plan["schema"] == bundle.ORACLE_SCHEMA
    assert oracle_plan["initial_plan_sha256"] == plan_sha
    assert oracle_plan["nonpriv_closure_sha256"] == nonpriv_sha
    assert oracle_plan["ledger_index"] == oracle_plan["primary_position"] == position
    assert oracle_plan["privileged_disposition"] == oracle.PRIVILEGED_APPENDED
    assert oracle_plan["appended_index"] == 2
    assert oracle_plan["box"] == [
        float(value) for value in oracle.plan_oracle(
            snapshot.action_stdin_json,
            present=True,
            center_m=(-0.035, 0.0, 0.065),
            radius_m=0.065,
        ).box
    ]
    assert "geom_xpos" not in oracle_plan_path.read_text(encoding="ascii")
    assert "geom_size" not in oracle_plan_path.read_text(encoding="ascii")
    assert "center_m" not in oracle_plan_path.read_text(encoding="ascii")

    closure_path = directory / "bundle-closure.json"
    closure = _load(closure_path)
    assert len(closure_path.read_bytes()) <= 8192
    assert closure["schema"] == bundle.CLOSURE_SCHEMA
    assert closure["plan_sha256"] == plan_sha
    assert closure["nonpriv_closure_sha256"] == nonpriv_sha
    assert closure["oracle_plan_sha256"] == oracle_plan_sha
    assert [item["role"] for item in closure["roles"]] == list(bundle._ALL_ROLES)
    assert [item["ordinal"] for item in closure["roles"]] == [0, 1, 2, 3, 4]
    for item in closure["roles"]:
        assert item["status"] == "ok" and item["skip_reason"] is None
        prefix = rec._role_prefix(item["role"])
        assert item["terminal_sha256"] == _sha(
            (directory / f"{prefix}.terminal.json").read_bytes()
        )

    # Flat bundle metadata exactly four files, and deterministic companion names.
    bundle_files = [
        name
        for name in _names(directory)
        if not name.startswith(tuple(f"{index}-" for index in range(5)))
    ]
    assert sorted(bundle_files) == sorted(
        ["bundle-plan.json", "nonpriv-closure.json", "oracle-plan.json", "bundle-closure.json"]
    )
    assert _names(companion) == sorted(
        [
            f"{position:06d}.0-factual.trace.json",
            f"{position:06d}.1-unchanged.trace.json",
            f"{position:06d}.2-sham.input.json",
            f"{position:06d}.2-sham.trace.json",
            f"{position:06d}.3-correction.input.json",
            f"{position:06d}.3-correction.trace.json",
            f"{position:06d}.4-oracle.input.json",
            f"{position:06d}.4-oracle.trace.json",
        ]
    )
    # Oracle ACTION bytes carry only prediction fields, never true pose/geometry.
    oracle_spy_payload = record_calls[-1]["action_bytes"]
    parsed_oracle = json.loads(oracle_spy_payload.decode("utf-8"))
    assert set(parsed_oracle) == {"boxes", "labels", "scores"}
    assert parsed_oracle["boxes"][-1] == oracle_plan["box"]
    assert parsed_oracle["labels"][-1] == 37
    assert parsed_oracle["scores"][-1] == 0.2
    assert b"center_m" not in oracle_spy_payload
    assert b"geom_xpos" not in oracle_spy_payload


def test_plan_is_deterministic_when_expected_outcomes_vary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 0
    snapshot = _snapshot(position, A_PREDICTION)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    digest = _report_digest(report)
    plans = []
    commands = ["GO", "HOLD"]
    for index, command in enumerate(commands):
        entry = _entry(
            position,
            snapshot,
            snapshot_module.ExpectedEvidence(
                decision_json=EXPECTED_DECISION + bytes([65 + index]),
                trace_json=EXPECTED_TRACE + bytes([65 + index]),
            ),
        )
        handlers = []

        def handler(pos, role, chosen, sink, call, command=command):
            sink("input", chosen)
            sink("exchange", _exchange(len(chosen)))
            sink("trace", b'{"synthetic_trace":' + str(index).encode() + b"}" )
            return _outcome(pos, role, command=command)

        _install_fake_arm(monkeypatch, handler)
        d, c = _roots(tmp_path, position, f"vary-{index}")
        _call(d, c, position, entry, report, digest)
        plan_raw = (d / "bundle-plan.json").read_bytes()
        plans.append(plan_raw)
    assert plans[0] == plans[1]
    assert b"SENTINEL_EXPECTED_DECISION" not in plans[0]


# ---------------------------------------------------------------------------
# Blind disposition variants, no edits, skip reasons
# ---------------------------------------------------------------------------


BUNDLE_NONEDIT_VARIANTS = (
    ("ambiguous", {"status": "completed", "disposition": "ambiguous"}),
    ("unsupported", {"status": "completed", "disposition": "unsupported"}),
    (
        "unavailable_transport",
        {"status": "completed", "disposition": "unavailable_transport"},
    ),
    (
        "unavailable_reply_invalid",
        {"status": "completed", "disposition": "unavailable_reply_invalid"},
    ),
    ("failed", {"status": "failed"}),
    ("interrupted", {"status": "interrupted"}),
)


@pytest.mark.parametrize(
    "label,options",
    BUNDLE_NONEDIT_VARIANTS,
    ids=[item[0] for item in BUNDLE_NONEDIT_VARIANTS],
)
def test_nonunique_unavailable_failed_interrupted_preserve_status_no_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label: str, options: dict
) -> None:
    position = 16
    snapshot = _snapshot(position)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, **options)
    digest = _report_digest(report)
    plan_edit_calls = []

    monkeypatch.setattr(
        edits,
        "plan_edits",
        lambda *a, **k: plan_edit_calls.append((a, k)) or (_ for _ in ()).throw(AssertionError("plan_edits")),
    )
    arm_calls = _install_fake_arm(monkeypatch)
    record_calls = _spy_record(monkeypatch)
    directory, companion = _roots(tmp_path, position, f"nonedit-{label}")
    assert _call(directory, companion, position, entry, report, digest) is None
    assert plan_edit_calls == []
    assert [call["role"] for call in record_calls] == [
        "factual",
        "unchanged",
        "oracle",
    ]
    assert [call["role"] for call in arm_calls] == ["factual", "unchanged", "oracle"]
    plan = _load(directory / "bundle-plan.json")
    row = report["rows"][position]
    assert plan["blind_status"] == row["ledger_status"]
    assert plan["blind_disposition"] == row["disposition"]
    assert plan["blind_validation_category"] == row["validation_category"]
    assert plan["blind_box"] == row["box"]
    assert plan["edit"] == {
        "evaluated": False,
        "arm": None,
        "disposition": None,
        "selected_index": None,
        "sham_index": None,
        "sham_reason": None,
        "reference_box": None,
        "iou_count": None,
        "iou_sha256": None,
    }
    if row["ledger_status"] != "completed":
        expected_reason = f"blind_{row['ledger_status']}"
    else:
        expected_reason = f"blind_{row['disposition']}"
    assert plan["roles"]["sham"] == {"defined": False, "reason": expected_reason}
    assert plan["roles"]["correction"] == {"defined": False, "reason": expected_reason}
    assert plan["oracle_deferred"] is True
    nonpriv = _load(directory / "nonpriv-closure.json")
    assert nonpriv["control_gate"] == "passed"
    assert [item["status"] for item in nonpriv["roles"]] == [
        "ok",
        "ok",
        "skipped",
        "skipped",
    ]
    assert nonpriv["roles"][2]["skip_reason"] == expected_reason
    assert nonpriv["roles"][3]["skip_reason"] == expected_reason
    assert nonpriv["roles"][2]["terminal_sha256"] is None
    assert nonpriv["roles"][3]["terminal_sha256"] is None
    closure = _load(directory / "bundle-closure.json")
    assert closure["roles"][4]["status"] == "ok"
    assert closure["oracle_plan_sha256"] == _sha(
        (directory / "oracle-plan.json").read_bytes()
    )
    assert closure["oracle_plan_sha256"] is not None
    # No image edit arms ran or wrote companion inputs.
    for role in ("sham", "correction"):
        prefix = rec._role_prefix(role)
        assert not (directory / f"{prefix}.start.json").exists()
        assert not (companion / f"{position:06d}.{prefix}.input.json").exists()
    # Preserve distinct status/reason for each variant.
    assert expected_reason in {
        "blind_ambiguous",
        "blind_unsupported",
        "blind_unavailable_transport",
        "blind_unavailable_reply_invalid",
        "blind_failed",
        "blind_interrupted",
    }


UNIQUE_NO_EDIT_CASES = (
    (
        "accepted_match",
        {
            "boxes": [[130.0, 130.0, 190.0, 190.0]],
            "labels": [1],
            "scores": [0.5],
        },
        [130.0, 130.0, 190.0, 190.0],
    ),
    (
        "extent_or_joint",
        {
            "boxes": [[90.0, 90.0, 210.0, 210.0]],
            "labels": [1],
            "scores": [0.5],
        },
        [90.0, 90.0, 210.0, 210.0],
    ),
    (
        "ambiguous_localization",
        {
            "boxes": [[130.0, 130.0, 190.0, 190.0]],
            "labels": [1],
            "scores": [0.5],
        },
        [160.0, 130.0, 220.0, 190.0],
    ),
    (
        "out_of_size",
        {
            "boxes": [],
            "labels": [],
            "scores": [],
        },
        [150.0, 150.0, 180.0, 180.0],
    ),
)


@pytest.mark.parametrize(
    "disposition,prediction,reference_box",
    UNIQUE_NO_EDIT_CASES,
    ids=[item[0] for item in UNIQUE_NO_EDIT_CASES],
)
def test_unique_but_no_edit_preserves_disposition_and_skips_both_edit_roles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disposition: str,
    prediction: dict,
    reference_box: list[float],
) -> None:
    position = 16
    snapshot = _snapshot(position, prediction)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(reference_box))
    digest = _report_digest(report)
    arm_calls = _install_fake_arm(monkeypatch)
    record_calls = _spy_record(monkeypatch)
    directory, companion = _roots(tmp_path, position, f"unique-noedit-{disposition}")
    assert _call(directory, companion, position, entry, report, digest) is None
    plan = _load(directory / "bundle-plan.json")
    assert plan["blind_status"] == "completed"
    assert plan["blind_disposition"] == "unique"
    assert plan["blind_box"] == list(reference_box)
    assert plan["edit"]["evaluated"] is True
    assert plan["edit"]["arm"] is None
    assert plan["edit"]["disposition"] == disposition
    assert plan["edit"]["selected_index"] is None
    assert plan["edit"]["sham_index"] is None
    assert plan["edit"]["sham_reason"] is None
    assert plan["edit"]["reference_box"] == list(reference_box)
    expected_reason = f"edit_{disposition}"
    assert plan["roles"]["sham"] == {"defined": False, "reason": expected_reason}
    assert plan["roles"]["correction"] == {"defined": False, "reason": expected_reason}
    assert [call["role"] for call in record_calls] == ["factual", "unchanged", "oracle"]
    assert [call["role"] for call in arm_calls] == ["factual", "unchanged", "oracle"]
    nonpriv = _load(directory / "nonpriv-closure.json")
    assert [item["status"] for item in nonpriv["roles"]] == [
        "ok",
        "ok",
        "skipped",
        "skipped",
    ]
    assert nonpriv["roles"][2]["skip_reason"] == expected_reason
    assert nonpriv["roles"][3]["skip_reason"] == expected_reason
    assert nonpriv["control_gate"] == "passed"


# ---------------------------------------------------------------------------
# A/B edits, sham available/unavailable
# ---------------------------------------------------------------------------


def test_edit_A_matched_sham_and_unavailable_sham(tmp_path: Path, monkeypatch) -> None:
    position = 16

    # A with matched sham.
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    expected = edits.plan_edits(snapshot.action_stdin_json, list(A_REF_BOX))
    assert expected.arm == "A" and expected.disposition == "score_only"
    assert expected.selected_index == 0 and expected.sham_index == 1
    assert expected.sham is not None and expected.correction is not None
    _install_fake_arm(monkeypatch)
    record_calls = _spy_record(monkeypatch)
    directory, companion = _roots(tmp_path, position, "edit-A-sham")
    assert _call(directory, companion, position, entry, report) is None
    plan = _load(directory / "bundle-plan.json")
    assert plan["edit"]["arm"] == "A"
    assert plan["edit"]["disposition"] == "score_only"
    assert plan["edit"]["selected_index"] == 0
    assert plan["edit"]["sham_index"] == 1
    assert plan["edit"]["sham_reason"] is None
    assert plan["edit"]["iou_count"] == 2
    assert plan["edit"]["iou_sha256"] == _sha(ledger._canonical(list(expected.ious)))
    calls_by_role = {call["role"]: call for call in record_calls}
    assert calls_by_role["sham"]["action_bytes"] == expected.sham
    assert calls_by_role["correction"]["action_bytes"] == expected.correction
    assert calls_by_role["oracle"]["expected_evidence"] is None
    assert plan["roles"]["sham"] == {
        "defined": True,
        "source": "companion",
        "size": len(expected.sham),
        "sha256": _sha(expected.sham),
    }
    assert (
        companion / f"{position:06d}.2-sham.input.json"
    ).read_bytes() == expected.sham
    assert (
        companion / f"{position:06d}.3-correction.input.json"
    ).read_bytes() == expected.correction
    closure = _load(directory / "bundle-closure.json")
    assert [item["status"] for item in closure["roles"]] == ["ok"] * 5

    # A with sham unavailable by rule still runs correction and oracle.
    snap2 = _snapshot(position, A_ONLY_PREDICTION)
    entry2 = _entry(position, snap2)
    report2 = _report(position, snap2, box=list(A_REF_BOX))
    expected2 = edits.plan_edits(snap2.action_stdin_json, list(A_REF_BOX))
    assert expected2.arm == "A" and expected2.sham is None
    assert expected2.sham_unavailable_reason == edits.SHAM_NO_CANDIDATE
    record_calls2 = _spy_record(monkeypatch)
    directory2, companion2 = _roots(tmp_path, position, "edit-A-nosham")
    assert _call(directory2, companion2, position, entry2, report2) is None
    plan2 = _load(directory2 / "bundle-plan.json")
    assert plan2["edit"]["arm"] == "A"
    assert plan2["edit"]["sham_index"] is None
    assert plan2["edit"]["sham_reason"] == "no_sham_candidate"
    assert plan2["roles"]["sham"] == {
        "defined": False,
        "reason": "sham_no_candidate",
    }
    assert plan2["roles"]["correction"]["defined"] is True
    assert [call["role"] for call in record_calls2] == [
        "factual",
        "unchanged",
        "correction",
        "oracle",
    ]
    assert {call["role"]: call for call in record_calls2}["correction"][
        "action_bytes"
    ] == expected2.correction
    assert plan2["roles"]["correction"] == {
        "defined": True,
        "source": "companion",
        "size": len(expected2.correction),
        "sha256": _sha(expected2.correction),
    }
    nonpriv2 = _load(directory2 / "nonpriv-closure.json")
    assert [item["status"] for item in nonpriv2["roles"]] == [
        "ok",
        "ok",
        "skipped",
        "ok",
    ]
    assert nonpriv2["roles"][2]["skip_reason"] == "sham_no_candidate"
    assert nonpriv2["control_gate"] == "passed"
    closure2 = _load(directory2 / "bundle-closure.json")
    assert [item["status"] for item in closure2["roles"]] == [
        "ok",
        "ok",
        "skipped",
        "ok",
        "ok",
    ]
    assert not (companion2 / f"{position:06d}.2-sham.input.json").exists()


def test_edit_B_matched_sham(tmp_path: Path, monkeypatch) -> None:
    position = 16
    snapshot = _snapshot(position, GO_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    expected = edits.plan_edits(snapshot.action_stdin_json, list(A_REF_BOX))
    assert expected.arm == "B" and expected.disposition == "missing_proposal"
    assert expected.selected_index == 0 and expected.sham_index == 0
    assert expected.correction is not None and expected.sham is not None
    assert expected.ious == ()
    assert expected.sham_unavailable_reason is None
    _install_fake_arm(monkeypatch)
    record_calls = _spy_record(monkeypatch)
    directory, companion = _roots(tmp_path, position, "edit-B-sham")
    assert _call(directory, companion, position, entry, report) is None
    plan = _load(directory / "bundle-plan.json")
    assert plan["edit"]["arm"] == "B"
    assert plan["edit"]["disposition"] == "missing_proposal"
    assert plan["edit"]["selected_index"] == 0
    assert plan["edit"]["sham_index"] == 0
    assert plan["edit"]["sham_reason"] is None
    assert plan["edit"]["iou_count"] == 0
    assert plan["edit"]["iou_sha256"] == _sha(b"[]")
    calls_by_role = {call["role"]: call for call in record_calls}
    assert calls_by_role["sham"]["action_bytes"] == expected.sham
    assert calls_by_role["correction"]["action_bytes"] == expected.correction
    assert plan["roles"]["sham"]["defined"] is True
    assert plan["roles"]["correction"]["defined"] is True
    closure = _load(directory / "bundle-closure.json")
    assert [item["status"] for item in closure["roles"]] == ["ok"] * 5


# ---------------------------------------------------------------------------
# Local failures, skips, no oracle on failed controls
# ---------------------------------------------------------------------------


def _failure_handler(point: str, role_to_fail: str):
    def handler(position, role, chosen, sink, call):
        if role != role_to_fail:
            sink("input", chosen)
            sink("exchange", _exchange(len(chosen)))
            sink("trace", b'{"synthetic_trace":true}')
            return _outcome(position, role)
        if point == "start":
            raise arm.ArmFailure("reconstruction", "geometry", "synthetic failure")
        sink("input", chosen)
        if point == "input":
            raise arm.ArmFailure("transport_response", "exchange", "synthetic failure")
        sink("exchange", _exchange(len(chosen)))
        if point == "exchange":
            raise arm.ArmFailure("transport_response", "response", "synthetic failure")
        sink("trace", b'{"synthetic_trace":true}')
        raise arm.ArmFailure("decision", "decision", "synthetic failure")

    return handler


@pytest.mark.parametrize(
    "role",
    ["factual", "unchanged", "sham", "correction", "oracle"],
)
def test_local_failure_branches_and_skip_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch, _failure_handler("start", role))
    calls = _spy_record(monkeypatch)
    oracle_calls = []
    real_plan_oracle = oracle.plan_oracle

    def spy_plan_oracle(original, **kwargs):
        oracle_calls.append((original, kwargs))
        return real_plan_oracle(original, **kwargs)

    monkeypatch.setattr(oracle, "plan_oracle", spy_plan_oracle)
    directory, companion = _roots(tmp_path, position, f"fail-{role}")
    assert _call(directory, companion, position, entry, report) is None
    nonpriv = _load(directory / "nonpriv-closure.json")
    closure = _load(directory / "bundle-closure.json")
    statuses = {item["role"]: item for item in closure["roles"]}
    if role in ("factual", "unchanged"):
        assert nonpriv["control_gate"] == "stopped"
        expected_skip = f"control_{role}_failed"
        assert statuses[role]["status"] == "failed"
        assert statuses[role]["skip_reason"] is None
        assert statuses[role]["terminal_sha256"] == _sha(
            (directory / f"{rec._role_prefix(role)}.terminal.json").read_bytes()
        )
        later = (
            ["unchanged", "sham", "correction", "oracle"]
            if role == "factual"
            else ["sham", "correction", "oracle"]
        )
        for name in later:
            assert statuses[name]["status"] == "skipped"
            assert statuses[name]["skip_reason"] == expected_skip
            assert statuses[name]["terminal_sha256"] is None
        assert closure["oracle_plan_sha256"] is None
        assert not (directory / "oracle-plan.json").exists()
        assert oracle_calls == []
        expected_calls = ["factual"] if role == "factual" else ["factual", "unchanged"]
        assert [call["role"] for call in calls] == expected_calls
    else:
        assert nonpriv["control_gate"] == "passed"
        assert statuses[role]["status"] == "failed"
        assert statuses[role]["terminal_sha256"] == _sha(
            (directory / f"{rec._role_prefix(role)}.terminal.json").read_bytes()
        )
        if role == "sham":
            assert statuses["correction"]["status"] == "ok"
            assert statuses["oracle"]["status"] == "ok"
            assert closure["oracle_plan_sha256"] is not None
            assert len(oracle_calls) == 1
            assert [call["role"] for call in calls] == [
                "factual",
                "unchanged",
                "sham",
                "correction",
                "oracle",
            ]
            expected_edit = edits.plan_edits(
                snapshot.action_stdin_json, list(A_REF_BOX)
            )
            by_role = {call["role"]: call for call in calls}
            assert by_role["sham"]["action_bytes"] == expected_edit.sham
            assert by_role["correction"]["action_bytes"] == expected_edit.correction
        elif role == "correction":
            assert statuses["oracle"]["status"] == "ok"
            assert closure["oracle_plan_sha256"] is not None
            assert len(oracle_calls) == 1
            assert [call["role"] for call in calls] == [
                "factual",
                "unchanged",
                "sham",
                "correction",
                "oracle",
            ]
        else:
            assert statuses["correction"]["status"] == "ok"
            assert statuses["oracle"]["terminal_sha256"] == _sha(
                (directory / "4-oracle.terminal.json").read_bytes()
            )
            assert closure["oracle_plan_sha256"] is not None
            assert len(oracle_calls) == 1
            assert [call["role"] for call in calls] == [
                "factual",
                "unchanged",
                "sham",
                "correction",
                "oracle",
            ]


@pytest.mark.parametrize("point", ["start", "input", "exchange", "trace"])
def test_local_failure_retained_stage_prefixes_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch, _failure_handler(point, "factual"))
    directory, companion = _roots(tmp_path, position, f"prefix-{point}")
    assert _call(directory, companion, position, entry, report) is None
    terminal = _load(directory / "0-factual.terminal.json")
    assert terminal["status"] == "failed"
    assert terminal["prior_stage"] == point
    assert terminal["failure_kind"] == (
        {"start": "reconstruction", "input": "transport_response", "exchange": "transport_response", "trace": "decision"}[point]
    )
    closure = _load(directory / "bundle-closure.json")
    assert closure["roles"][0]["status"] == "failed"
    assert closure["roles"][0]["terminal_sha256"] == _sha(
        (directory / "0-factual.terminal.json").read_bytes()
    )
    assert closure["roles"][4]["status"] == "skipped"


def _rewrite_terminal(directory: Path, role: str, mutate) -> None:
    prefix = rec._role_prefix(role)
    path = directory / f"{prefix}.terminal.json"
    obj = json.loads(path.read_bytes().decode("utf-8"))
    result = mutate(obj)
    if result is None:
        data = ledger._canonical(obj)
    elif isinstance(result, bytes):
        data = result
    else:
        data = ledger._canonical(result)
    path.unlink()
    path.write_bytes(data)


@pytest.mark.parametrize(
    "case_name",
    [
        "missing",
        "noncanonical",
        "extra-key",
        "wrong-role",
        "wrong-status",
        "wrong-failure-detail",
        "late",
        "early",
        "wrong-prior-sha",
        "wrong-prior-stage",
        "nonregular",
        "hardlink",
        "oversize",
        "duplicate-key",
    ],
)
def test_forged_or_untimely_local_terminal_is_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock, case_name: str
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch, _failure_handler("start", "factual"))
    real = rec.record_arm
    prefix = rec._role_prefix("factual")
    terminal_path = None
    directory_box: list[Path] = []

    def wrapper(**kwargs):
        directory_box.append(kwargs["directory"])
        try:
            return real(**kwargs)
        except arm.ArmFailure:
            directory = kwargs["directory"]
            path = directory / f"{prefix}.terminal.json"
            if case_name == "missing":
                path.unlink()
            elif case_name == "noncanonical":
                raw = path.read_bytes()
                path.unlink()
                path.write_bytes(raw + b"\n")
            elif case_name == "extra-key":
                _rewrite_terminal(directory, "factual", lambda obj: obj.update(extra=1))
            elif case_name == "wrong-role":
                _rewrite_terminal(directory, "factual", lambda obj: obj.update(role="unchanged"))
            elif case_name == "wrong-status":
                _rewrite_terminal(directory, "factual", lambda obj: obj.update(status="ok"))
            elif case_name == "wrong-failure-detail":
                _rewrite_terminal(
                    directory, "factual", lambda obj: obj.update(failure_detail="other")
                )
            elif case_name == "late":
                _rewrite_terminal(
                    directory, "factual", lambda obj: obj.update(completed_monotonic=999999.0)
                )
            elif case_name == "early":
                _rewrite_terminal(
                    directory, "factual", lambda obj: obj.update(completed_monotonic=0.0)
                )
            elif case_name == "wrong-prior-sha":
                _rewrite_terminal(
                    directory, "factual", lambda obj: obj.update(prior_sha256="0" * 64)
                )
            elif case_name == "wrong-prior-stage":
                _rewrite_terminal(
                    directory, "factual", lambda obj: obj.update(prior_stage="trace")
                )
            elif case_name == "nonregular":
                path.unlink()
                path.mkdir()
            elif case_name == "hardlink":
                extra = directory / "hardlink-copy.bin"
                os.link(path, extra)
            elif case_name == "oversize":
                path.unlink()
                path.write_bytes(b"x" * 70_000)
            elif case_name == "duplicate-key":
                path.unlink()
                path.write_bytes(b'{"schema":"x","schema":"x"}')
            raise

    monkeypatch.setattr(rec, "record_arm", wrapper)
    d, c = _roots(tmp_path, position, f"forged-local-{case_name}")
    with pytest.raises(OSError):
        _call(d, c, position, entry, report, deadline=1200.0)
    assert (d / "bundle-plan.json").is_file()
    assert not (d / "nonpriv-closure.json").exists()
    assert not (d / "bundle-closure.json").exists()


@pytest.mark.parametrize(
    "case_name",
    [
        "missing",
        "extra-key",
        "wrong-role",
        "wrong-status",
        "wrong-command",
        "wrong-measurements",
        "wrong-maxima",
        "success-failure-fields",
        "wrong-prior-stage",
        "wrong-prior-sha",
        "late",
        "early",
        "prior-tampered",
        "noncanonical",
        "duplicate-key",
        "oversize",
        "hardlink",
        "nonregular",
    ],
)
def test_forged_success_terminal_is_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_name: str
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch)
    real = rec.record_arm
    prefix = rec._role_prefix("factual")

    def wrapper(**kwargs):
        result = real(**kwargs)
        if kwargs["role"] == "factual":
            directory = kwargs["directory"]
            path = directory / f"{prefix}.terminal.json"
            if case_name == "missing":
                path.unlink()
            elif case_name == "extra-key":
                _rewrite_terminal(directory, "factual", lambda obj: obj.update(extra=1))
            elif case_name == "wrong-role":
                _rewrite_terminal(directory, "factual", lambda obj: obj.update(role="unchanged"))
            elif case_name == "wrong-status":
                _rewrite_terminal(directory, "factual", lambda obj: obj.update(status="failed"))
            elif case_name == "wrong-command":
                _rewrite_terminal(
                    directory,
                    "factual",
                    lambda obj: obj.update(command="GO" if obj["command"] == "HOLD" else "HOLD"),
                )
            elif case_name == "wrong-measurements":
                _rewrite_terminal(
                    directory, "factual", lambda obj: obj.update(measurements={"changed": True})
                )
            elif case_name == "wrong-maxima":
                _rewrite_terminal(directory, "factual", lambda obj: obj.update(max_abs_x_diff=1.0))
            elif case_name == "success-failure-fields":
                _rewrite_terminal(
                    directory, "factual", lambda obj: obj.update(failure_kind="decision")
                )
            elif case_name == "wrong-prior-stage":
                _rewrite_terminal(directory, "factual", lambda obj: obj.update(prior_stage="start"))
            elif case_name == "wrong-prior-sha":
                _rewrite_terminal(
                    directory, "factual", lambda obj: obj.update(prior_sha256="0" * 64)
                )
            elif case_name == "late":
                _rewrite_terminal(
                    directory, "factual", lambda obj: obj.update(completed_monotonic=999999.0)
                )
            elif case_name == "early":
                _rewrite_terminal(
                    directory, "factual", lambda obj: obj.update(completed_monotonic=0.0)
                )
            elif case_name == "prior-tampered":
                prior = directory / f"{prefix}.trace.json"
                raw = prior.read_bytes()
                prior.unlink()
                prior.write_bytes(raw + b" ")
            elif case_name == "noncanonical":
                raw = path.read_bytes()
                path.unlink()
                path.write_bytes(raw + b"\n")
            elif case_name == "duplicate-key":
                path.unlink()
                path.write_bytes(b'{"schema":"x","schema":"x"}')
            elif case_name == "oversize":
                path.unlink()
                path.write_bytes(b"x" * 70_000)
            elif case_name == "hardlink":
                os.link(path, directory / "hardlink-copy.bin")
            elif case_name == "nonregular":
                path.unlink()
                path.mkdir()
        return result

    monkeypatch.setattr(rec, "record_arm", wrapper)
    d, c = _roots(tmp_path, position, f"forged-ok-{case_name}")
    with pytest.raises(OSError):
        _call(d, c, position, entry, report)
    assert (d / "bundle-plan.json").is_file()
    assert not (d / "nonpriv-closure.json").exists()
    assert not (d / "bundle-closure.json").exists()


@pytest.mark.parametrize(
    "kind,stage",
    [
        ("deadline", "world"),
        ("reconstruction", "geometry"),
        ("transport_response", "response"),
        ("decision", "decision"),
        ("solver", "motion"),
        ("trace", "comparison"),
    ],
)
def test_local_failure_kinds_and_stages_bind_to_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, stage: str
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))

    def handler(pos, role, chosen, sink, call):
        if role == "factual":
            raise arm.ArmFailure(kind, stage, "synthetic local kind")
        sink("input", chosen)
        sink("exchange", _exchange(len(chosen)))
        sink("trace", b'{"synthetic_trace":true}')
        return _outcome(pos, role)

    _install_fake_arm(monkeypatch, handler)
    directory, companion = _roots(tmp_path, position, f"kind-{kind}")
    assert _call(directory, companion, position, entry, report) is None
    terminal = _load(directory / "0-factual.terminal.json")
    assert terminal["status"] == "failed"
    assert terminal["failure_kind"] == kind
    assert terminal["failure_stage"] == stage
    assert terminal["failure_detail"] == "synthetic local kind"
    closure = _load(directory / "bundle-closure.json")
    assert closure["roles"][0]["status"] == "failed"
    assert closure["roles"][0]["terminal_sha256"] == _sha(
        (directory / "0-factual.terminal.json").read_bytes()
    )
    assert closure["roles"][4]["status"] == "skipped"
    assert not (directory / "oracle-plan.json").exists()


def test_only_exact_armfailure_instance_is_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    original_record = rec.record_arm

    class SubFailure(arm.ArmFailure):
        pass

    injected = SubFailure("decision", "decision", "synthetic subclass")
    monkeypatch.setattr(
        rec,
        "record_arm",
        lambda **kwargs: (_ for _ in ()).throw(injected),
    )
    d, c = _roots(tmp_path, position, "subclass")
    with pytest.raises(OSError) as caught:
        _call(d, c, position, entry, report)
    assert caught.value.__cause__ is injected
    assert not (d / "nonpriv-closure.json").exists()

    # Missing durable terminal for an exact ArmFailure is fatal, not local.
    exact = arm.ArmFailure("decision", "decision", "synthetic exact")
    monkeypatch.setattr(
        rec,
        "record_arm",
        lambda **kwargs: (_ for _ in ()).throw(exact),
    )
    d2, c2 = _roots(tmp_path, position, "missing-exact")
    with pytest.raises(OSError) as caught2:
        _call(d2, c2, position, entry, report)
    assert isinstance(caught2.value.__cause__, ValueError)
    assert "missing" in str(caught2.value.__cause__)
    assert not (d2 / "nonpriv-closure.json").exists()

    # Exact ArmFailure whose durable terminal is written after expiry is global timeout.
    _install_fake_arm(monkeypatch, _failure_handler("start", "factual"))
    real = original_record

    def late_local(**kwargs):
        try:
            return real(**kwargs)
        except arm.ArmFailure as exc:
            clock.now = 2000.0
            raise exc

    monkeypatch.setattr(rec, "record_arm", late_local)
    d3, c3 = _roots(tmp_path, position, "late-local")
    with pytest.raises(OSError) as caught3:
        _call(d3, c3, position, entry, report, deadline=1200.0)
    assert "timeout" in str(caught3.value)
    assert (d3 / "0-factual.terminal.json").is_file()
    assert not (d3 / "nonpriv-closure.json").exists()
    assert not (d3 / "bundle-closure.json").exists()


# ---------------------------------------------------------------------------
# Mapping gap, caps, long prediction/IoU
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# R1 regressions: typed measurements, role-call timing/UTC, fatal identity
# ---------------------------------------------------------------------------


TYPED_MEASUREMENTS = {
    "synthetic_fixture": True,
    "success": False,
    "other_contact_count": 0,
    "progress_m": 0.0,
    "nested": {"value": 0},
}


def _typed_outcome(position: int, role: str) -> arm.ArmOutcome:
    return arm.ArmOutcome(
        position=position,
        role=role,
        command="HOLD",
        measurements={
            "synthetic_fixture": True,
            "success": False,
            "other_contact_count": 0,
            "progress_m": 0.0,
            "nested": {"value": 0},
        },
        max_abs_x_diff=None,
        max_abs_normal_diff=None,
        max_abs_other_diff=None,
    )


@pytest.mark.parametrize(
    "path,replacement",
    [
        (("success",), 0),
        (("other_contact_count",), 0.0),
        (("progress_m",), False),
        (("nested", "value"), 0.0),
    ],
    ids=["bool-to-int", "int-to-float", "float-to-bool", "nested-int-to-float"],
)
def test_terminal_measurement_typed_equality_rejects_coercive_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: tuple[str, ...],
    replacement: object,
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))

    def handler(pos, role, chosen, sink, call):
        sink("input", chosen)
        sink("exchange", _exchange(len(chosen)))
        sink("trace", b'{"synthetic_trace":true}')
        return _typed_outcome(pos, role)

    _install_fake_arm(monkeypatch, handler)
    real = rec.record_arm

    def wrapper(**kwargs):
        result = real(**kwargs)
        if kwargs["role"] == "factual":
            def mutate(obj):
                target = obj["measurements"]
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = replacement
                return obj

            _rewrite_terminal(kwargs["directory"], "factual", mutate)
        return result

    monkeypatch.setattr(rec, "record_arm", wrapper)
    directory, companion = _roots(tmp_path, position, "typed-" + "-".join(path))
    with pytest.raises(OSError):
        _call(directory, companion, position, entry, report)
    assert (directory / "bundle-plan.json").is_file()
    assert (directory / "0-factual.terminal.json").is_file()
    assert not (directory / "1-unchanged.start.json").exists()
    assert not (directory / "1-unchanged.terminal.json").exists()
    assert not (directory / "2-sham.start.json").exists()
    assert not (directory / "3-correction.start.json").exists()
    assert not (directory / "4-oracle.start.json").exists()
    assert not (directory / "oracle-plan.json").exists()
    assert not (directory / "nonpriv-closure.json").exists()
    assert not (directory / "bundle-closure.json").exists()


def _install_clocked_arm(monkeypatch: pytest.MonkeyPatch, clock: Clock, fail_unchanged: bool):
    def handler(position, role, chosen, sink, call):
        if role == "factual":
            sink("input", chosen)
            sink("exchange", _exchange(len(chosen)))
            sink("trace", b'{"synthetic_trace":true}')
            clock.now = 1520.0
            return _outcome(position, role)
        if role == "unchanged" and fail_unchanged:
            raise arm.ArmFailure("decision", "decision", "synthetic unchanged failure")
        sink("input", chosen)
        sink("exchange", _exchange(len(chosen)))
        sink("trace", b'{"synthetic_trace":true}')
        return _outcome(position, role)

    return _install_fake_arm(monkeypatch, handler)


def _wrap_unchanged_terminal_mutation(monkeypatch: pytest.MonkeyPatch, mutate):
    real = rec.record_arm

    def wrapper(**kwargs):
        if kwargs["role"] == "unchanged":
            try:
                result = real(**kwargs)
            except arm.ArmFailure:
                _rewrite_terminal(kwargs["directory"], "unchanged", mutate)
                raise
            _rewrite_terminal(kwargs["directory"], "unchanged", mutate)
            return result
        return real(**kwargs)

    monkeypatch.setattr(rec, "record_arm", wrapper)


@pytest.mark.parametrize("branch", ["success", "failure"])
@pytest.mark.parametrize("mutation", ["before-arm", "future", "malformed-utc"])
def test_completion_must_be_inside_role_call_interval_and_valid_utc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clock: Clock,
    branch: str,
    mutation: str,
) -> None:
    clock.now = 1500.0
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_clocked_arm(monkeypatch, clock, branch == "failure")

    def mutate(obj):
        if mutation == "before-arm":
            obj["completed_monotonic"] = 1501.0
        elif mutation == "future":
            obj["completed_monotonic"] = 1550.0
        else:
            obj["completed_utc"] = "not-a-valid-utc"
        return obj

    _wrap_unchanged_terminal_mutation(monkeypatch, mutate)
    directory, companion = _roots(tmp_path, position, f"timing-{branch}-{mutation}")
    with pytest.raises(OSError):
        _call(directory, companion, position, entry, report, deadline=1600.0)
    assert (directory / "0-factual.terminal.json").is_file()
    assert (directory / "1-unchanged.terminal.json").is_file()
    assert not (directory / "2-sham.start.json").exists()
    assert not (directory / "3-correction.start.json").exists()
    assert not (directory / "4-oracle.start.json").exists()
    assert not (directory / "oracle-plan.json").exists()
    assert not (directory / "nonpriv-closure.json").exists()
    assert not (directory / "bundle-closure.json").exists()


@pytest.mark.parametrize("branch", ["success", "failure"])
def test_completion_equal_in_range_readings_allowed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clock: Clock,
    branch: str,
) -> None:
    clock.now = 1500.0
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_clocked_arm(monkeypatch, clock, branch == "failure")

    def mutate(obj):
        obj["completed_monotonic"] = 1520.0
        return obj

    _wrap_unchanged_terminal_mutation(monkeypatch, mutate)
    directory, companion = _roots(tmp_path, position, f"timing-equal-{branch}")
    assert _call(directory, companion, position, entry, report, deadline=1600.0) is None
    unchanged_terminal = _load(directory / "1-unchanged.terminal.json")
    assert unchanged_terminal["completed_monotonic"] == 1520.0
    nonpriv = _load(directory / "nonpriv-closure.json")
    closure = _load(directory / "bundle-closure.json")
    if branch == "success":
        assert nonpriv["control_gate"] == "passed"
        assert [item["status"] for item in closure["roles"]] == ["ok"] * 5
        assert closure["oracle_plan_sha256"] is not None
    else:
        assert nonpriv["control_gate"] == "stopped"
        assert [item["status"] for item in nonpriv["roles"]] == [
            "ok",
            "failed",
            "skipped",
            "skipped",
        ]
        assert closure["oracle_plan_sha256"] is None
        assert closure["roles"][4]["status"] == "skipped"
        assert not (directory / "oracle-plan.json").exists()


@pytest.mark.parametrize("branch", ["success", "failure"])
@pytest.mark.parametrize("exc_kind", ["oserror", "memory", "capacity"])
def test_terminal_verification_preserves_fatal_exception_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    branch: str,
    exc_kind: str,
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    if branch == "success":
        _install_fake_arm(monkeypatch)
    else:
        _install_fake_arm(monkeypatch, _failure_handler("start", "factual"))
    injected = {
        "oserror": PermissionError("synthetic verification permission"),
        "memory": MemoryError("synthetic verification memory"),
        "capacity": ledger.LedgerCapacityError("synthetic verification capacity"),
    }[exc_kind]

    def failing_verify(*args, **kwargs):
        raise injected

    monkeypatch.setattr(bundle, "_verify_terminal", failing_verify)
    directory, companion = _roots(tmp_path, position, f"verify-{branch}-{exc_kind}")
    with pytest.raises(type(injected)) as caught:
        _call(directory, companion, position, entry, report)
    assert caught.value is injected
    assert (directory / "bundle-plan.json").is_file()
    assert not (directory / "1-unchanged.start.json").exists()
    assert not (directory / "oracle-plan.json").exists()
    assert not (directory / "nonpriv-closure.json").exists()
    assert not (directory / "bundle-closure.json").exists()


def _wrap_record_for_post_arm_hook(monkeypatch: pytest.MonkeyPatch) -> dict:
    real = rec.record_arm
    state = {"armed": False}

    def wrapper(**kwargs):
        try:
            result = real(**kwargs)
        except BaseException:
            state["armed"] = True
            raise
        state["armed"] = True
        return result

    monkeypatch.setattr(rec, "record_arm", wrapper)
    return state


@pytest.mark.parametrize("branch", ["success", "failure"])
@pytest.mark.parametrize("exc_kind", ["memory", "capacity"])
@pytest.mark.parametrize(
    "hook",
    ["loads-strict", "canonical-terminal", "canonical-measurements", "parse-utc"],
)
def test_nested_terminal_codec_faults_preserve_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    branch: str,
    exc_kind: str,
    hook: str,
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    if branch == "success":
        _install_fake_arm(monkeypatch)
    else:
        _install_fake_arm(monkeypatch, _failure_handler("start", "factual"))
    state = _wrap_record_for_post_arm_hook(monkeypatch)
    injected = (
        MemoryError("synthetic nested memory")
        if exc_kind == "memory"
        else ledger.LedgerCapacityError("synthetic nested capacity")
    )
    if hook == "loads-strict":
        real_loads = ledger._loads_strict

        def fake_loads(raw, what):
            if state["armed"] and what.endswith("terminal"):
                raise injected
            return real_loads(raw, what)

        monkeypatch.setattr(ledger, "_loads_strict", fake_loads)
    elif hook == "canonical-terminal":
        real_canonical = ledger._canonical

        def fake_canonical_terminal(obj):
            if (
                state["armed"]
                and type(obj) is dict
                and obj.get("schema") == rec.TERMINAL_SCHEMA
            ):
                raise injected
            return real_canonical(obj)

        monkeypatch.setattr(ledger, "_canonical", fake_canonical_terminal)
    elif hook == "canonical-measurements":
        real_canonical = ledger._canonical

        def fake_canonical_measurements(obj):
            if state["armed"] and (
                (
                    type(obj) is dict
                    and set(obj) == {"synthetic_fixture"}
                    and obj["synthetic_fixture"] is True
                )
                or (branch == "failure" and obj is None)
            ):
                raise injected
            return real_canonical(obj)

        monkeypatch.setattr(ledger, "_canonical", fake_canonical_measurements)
    else:
        real_parse_utc = ledger._parse_utc

        def fake_parse_utc(value, what):
            if state["armed"]:
                raise injected
            return real_parse_utc(value, what)

        monkeypatch.setattr(ledger, "_parse_utc", fake_parse_utc)

    directory, companion = _roots(
        tmp_path, position, f"nested-{branch}-{exc_kind}-{hook}"
    )
    with pytest.raises(type(injected)) as caught:
        _call(directory, companion, position, entry, report)
    assert caught.value is injected
    assert (directory / "bundle-plan.json").is_file()
    assert not (directory / "1-unchanged.start.json").exists()
    assert not (directory / "oracle-plan.json").exists()
    assert not (directory / "nonpriv-closure.json").exists()
    assert not (directory / "bundle-closure.json").exists()


@pytest.mark.parametrize("branch", ["success", "failure"])
def test_unexpected_verification_error_is_wrapped_cause_on_both_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    branch: str,
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    if branch == "success":
        _install_fake_arm(monkeypatch)
    else:
        _install_fake_arm(monkeypatch, _failure_handler("start", "factual"))
    injected = RuntimeError("synthetic verification runtime")
    monkeypatch.setattr(
        bundle,
        "_verify_terminal",
        lambda *args, **kwargs: (_ for _ in ()).throw(injected),
    )
    directory, companion = _roots(tmp_path, position, f"verify-unexpected-{branch}")
    with pytest.raises(OSError) as caught:
        _call(directory, companion, position, entry, report)
    assert caught.value.__cause__ is injected
    assert "synthetic verification runtime" in str(caught.value)
    assert len(str(caught.value)) <= 400
    assert (directory / "bundle-plan.json").is_file()
    assert not (directory / "1-unchanged.start.json").exists()
    assert not (directory / "oracle-plan.json").exists()
    assert not (directory / "nonpriv-closure.json").exists()
    assert not (directory / "bundle-closure.json").exists()


def test_mapping_gap_ledger_32_to_primary_33(tmp_path: Path, monkeypatch) -> None:
    ledger_index = 32
    position = 33
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(ledger_index, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch)
    calls = _spy_record(monkeypatch)
    directory, companion = _roots(tmp_path, ledger_index, "gap")
    assert directory.name == "000032"
    assert _call(directory, companion, ledger_index, entry, report) is None
    assert [call["role"] for call in calls] == [
        "factual",
        "unchanged",
        "sham",
        "correction",
        "oracle",
    ]
    assert all(call["ledger_index"] == 32 and call["position"] == 33 for call in calls)
    plan = _load(directory / "bundle-plan.json")
    assert plan["ledger_index"] == 32 and plan["primary_position"] == 33
    assert plan["case_digest"] == discovery.discovery_cases()[33].digest
    assert plan["unit_sha256"] == _row_unit(32, 33, _sha(snapshot.observation_bin))
    assert plan["blind_row_sha256"] == _sha(ledger._canonical(report["rows"][32]))
    start = _load(directory / "0-factual.start.json")
    assert start["ledger_index"] == 32 and start["primary_position"] == 33
    assert _names(companion) == sorted(
        [
            f"000032.0-factual.trace.json",
            f"000032.1-unchanged.trace.json",
            f"000032.2-sham.input.json",
            f"000032.2-sham.trace.json",
            f"000032.3-correction.input.json",
            f"000032.3-correction.trace.json",
            f"000032.4-oracle.input.json",
            f"000032.4-oracle.trace.json",
        ]
    )


def test_long_prediction_and_iou_list_stay_within_plan_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 16
    count = 12_000
    long_prediction = {
        "boxes": [[1.0, 1.0, 2.0, 2.0]] * count,
        "labels": [1] * count,
        "scores": [0.05] * count,
    }
    original = _prediction_bytes(long_prediction)
    assert len(original) <= pilot.MAX_ACTION_INPUT_BYTES
    snapshot = _snapshot(position, long_prediction)
    assert snapshot.action_stdin_json == original
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    expected = edits.plan_edits(original, list(A_REF_BOX))
    assert expected.arm == "B" and expected.disposition == "missing_proposal"
    assert len(expected.ious) == count
    assert all(value == 0.0 for value in expected.ious)
    expected_iou_sha = _sha(ledger._canonical([0.0] * count))
    _install_fake_arm(monkeypatch)
    record_calls = _spy_record(monkeypatch)
    directory, companion = _roots(tmp_path, position, "long")
    assert _call(directory, companion, position, entry, report) is None
    plan_path = directory / "bundle-plan.json"
    plan = _load(plan_path)
    assert len(plan_path.read_bytes()) <= bundle.MAX_PLAN_BYTES
    assert plan["original_size"] == len(original)
    assert plan["original_sha256"] == _sha(original)
    assert plan["edit"]["iou_count"] == count
    assert plan["edit"]["iou_sha256"] == expected_iou_sha
    assert b'"ious"' not in plan_path.read_bytes()
    assert b"0.0,0.0,0.0" not in plan_path.read_bytes()
    assert plan["roles"]["correction"]["size"] == len(expected.correction)
    calls_by_role = {call["role"]: call for call in record_calls}
    assert calls_by_role["correction"]["action_bytes"] == expected.correction
    assert calls_by_role["sham"]["action_bytes"] == expected.sham
    assert len((companion / f"{position:06d}.3-correction.input.json").read_bytes()) == len(
        expected.correction
    )


@pytest.mark.parametrize(
    "target",
    ["bundle-plan.json", "nonpriv-closure.json", "oracle-plan.json", "bundle-closure.json"],
)
def test_bundle_file_caps_enforced_before_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch)
    calls = _spy_record(monkeypatch)
    caps = {
        "bundle-plan.json": (bundle.PLAN_SCHEMA, bundle.MAX_PLAN_BYTES),
        "nonpriv-closure.json": (bundle.NONPRIV_SCHEMA, bundle.MAX_NONPRIV_BYTES),
        "oracle-plan.json": (bundle.ORACLE_SCHEMA, bundle.MAX_ORACLE_BYTES),
        "bundle-closure.json": (bundle.CLOSURE_SCHEMA, bundle.MAX_CLOSURE_BYTES),
    }
    schema, cap = caps[target]
    real_encode = ledger._canonical

    def oversized_encode(obj):
        if type(obj) is dict and obj.get("schema") == schema:
            return b"{" + b"x" * (cap + 1) + b"}"
        return real_encode(obj)

    monkeypatch.setattr(bundle, "_encode", oversized_encode)
    directory, companion = _roots(tmp_path, position, f"cap-{target}")
    with pytest.raises(OSError) as caught:
        _call(directory, companion, position, entry, report)
    assert "cap" in str(caught.value)
    assert not (directory / target).exists()
    if target == "bundle-plan.json":
        assert [call["role"] for call in calls] == []
        assert not (directory / "nonpriv-closure.json").exists()
    elif target == "nonpriv-closure.json":
        assert [call["role"] for call in calls] == [
            "factual",
            "unchanged",
            "sham",
            "correction",
        ]
        assert not (directory / "oracle-plan.json").exists()
        assert not (directory / "bundle-closure.json").exists()
    elif target == "oracle-plan.json":
        assert [call["role"] for call in calls] == [
            "factual",
            "unchanged",
            "sham",
            "correction",
        ]
        assert (directory / "nonpriv-closure.json").is_file()
        assert not (directory / "bundle-closure.json").exists()
    else:
        assert [call["role"] for call in calls] == [
            "factual",
            "unchanged",
            "sham",
            "correction",
            "oracle",
        ]
        assert (directory / "nonpriv-closure.json").is_file()
        assert (directory / "oracle-plan.json").is_file()


# ---------------------------------------------------------------------------
# Durable closure before oracle, oracle present/absent, geometry failures
# ---------------------------------------------------------------------------


def test_durable_nonpriv_closure_before_oracle_geometry_or_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 0
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch)
    oracle_calls = []
    real_plan_oracle = oracle.plan_oracle

    def spy_plan_oracle(original, *, present, center_m, radius_m):
        assert (directory / "bundle-plan.json").is_file()
        nonpriv_path = directory / "nonpriv-closure.json"
        assert nonpriv_path.is_file()
        assert not (directory / "oracle-plan.json").exists()
        assert not (directory / "bundle-closure.json").exists()
        nonpriv = _load(nonpriv_path)
        assert nonpriv["control_gate"] == "passed"
        assert [item["status"] for item in nonpriv["roles"]] == ["ok"] * 4
        # Nonprivileged arms are all durable before oracle planning starts.
        for role in bundle._NONPRIV_ROLES:
            prefix = rec._role_prefix(role)
            assert (directory / f"{prefix}.terminal.json").is_file()
        oracle_calls.append(
            {
                "original": original,
                "present": present,
                "center_m": center_m,
                "radius_m": radius_m,
            }
        )
        return real_plan_oracle(
            original, present=present, center_m=center_m, radius_m=radius_m
        )

    directory, companion = _roots(tmp_path, position, "ordering")
    monkeypatch.setattr(oracle, "plan_oracle", spy_plan_oracle)
    assert _call(directory, companion, position, entry, report) is None
    assert len(oracle_calls) == 1
    call = oracle_calls[0]
    assert call["original"] == snapshot.action_stdin_json
    assert call["present"] is True
    assert call["center_m"] == (-0.035, 0.0, 0.065)
    assert call["radius_m"] == 0.065


def test_oracle_plan_absent_uses_unchanged_bytes(tmp_path: Path, monkeypatch) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    assert discovery.discovery_cases()[position].obstacle_mm is None
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch)
    calls = _spy_record(monkeypatch)
    directory, companion = _roots(tmp_path, position, "oracle-absent")
    assert _call(directory, companion, position, entry, report) is None
    oracle_plan = _load(directory / "oracle-plan.json")
    assert oracle_plan["privileged_disposition"] == oracle.PRIVILEGED_ABSENT
    assert oracle_plan["box"] is None
    assert oracle_plan["appended_index"] is None
    assert oracle_plan["input_size"] == len(snapshot.action_stdin_json)
    assert oracle_plan["input_sha256"] == _sha(snapshot.action_stdin_json)
    assert oracle_plan["initial_plan_sha256"] == _sha(
        (directory / "bundle-plan.json").read_bytes()
    )
    assert oracle_plan["nonpriv_closure_sha256"] == _sha(
        (directory / "nonpriv-closure.json").read_bytes()
    )
    oracle_call = calls[-1]
    assert oracle_call["role"] == "oracle"
    assert oracle_call["action_bytes"] == snapshot.action_stdin_json
    assert oracle_call["expected_evidence"] is None
    assert oracle_call["bundle_sha256"] == _sha(
        (directory / "oracle-plan.json").read_bytes()
    )
    # Derived absent oracle still writes its companion input binding.
    start = _load(directory / "4-oracle.start.json")
    inp = _load(directory / "4-oracle.input.json")
    assert start["bundle_sha256"] == _sha((directory / "oracle-plan.json").read_bytes())
    assert inp["source"] == "companion"
    assert (
        companion / f"{position:06d}.4-oracle.input.json"
    ).read_bytes() == snapshot.action_stdin_json
    closure = _load(directory / "bundle-closure.json")
    assert closure["roles"][4]["status"] == "ok"


def test_oracle_plan_present_appends_privileged_box(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 0
    snapshot = _snapshot(position, GO_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    expected = oracle.plan_oracle(
        snapshot.action_stdin_json,
        present=True,
        center_m=(-0.035, 0.0, 0.065),
        radius_m=0.065,
    )
    assert expected.disposition == oracle.PRIVILEGED_APPENDED
    _install_fake_arm(monkeypatch)
    calls = _spy_record(monkeypatch)
    directory, companion = _roots(tmp_path, position, "oracle-present")
    assert _call(directory, companion, position, entry, report) is None
    oracle_plan = _load(directory / "oracle-plan.json")
    assert oracle_plan["privileged_disposition"] == oracle.PRIVILEGED_APPENDED
    assert oracle_plan["box"] == [float(value) for value in expected.box]
    assert oracle_plan["appended_index"] == 0
    assert oracle_plan["input_size"] == len(expected.action_stdin)
    assert oracle_plan["input_sha256"] == _sha(expected.action_stdin)
    oracle_call = calls[-1]
    assert oracle_call["role"] == "oracle"
    assert oracle_call["action_bytes"] == expected.action_stdin
    assert oracle_call["action_bytes"] != snapshot.action_stdin_json
    parsed = json.loads(expected.action_stdin.decode("utf-8"))
    assert set(parsed) == {"boxes", "labels", "scores"}
    assert parsed["boxes"] == [list(expected.box)]
    assert parsed["labels"] == [37]
    assert parsed["scores"] == [0.2]
    assert b"geom_xpos" not in expected.action_stdin
    assert b"geom_size" not in expected.action_stdin
    assert b"center_m" not in expected.action_stdin
    oracle_raw = (directory / "oracle-plan.json").read_bytes()
    assert b"center_m" not in oracle_raw
    assert b"geom_xpos" not in oracle_raw
    assert b"geom_size" not in oracle_raw


def _mutate_geometry(position: int, mutation: str) -> bytes:
    payload = _geometry_dict(position)
    if mutation == "not-json":
        return b"not json"
    if mutation == "schema":
        payload["schema"] = "wrong"
    elif mutation == "task":
        payload["task"] = "wrong"
    elif mutation == "position":
        payload["position"] = position + 1
    elif mutation == "case-digest":
        payload["case_digest"] = "0" * 64
    elif mutation == "extra-key":
        payload["extra"] = 1
    elif mutation == "obstacle-mismatch":
        payload["obstacle_mm"] = None if payload["obstacle_mm"] is not None else [-35, 0, 65]
    elif mutation == "screen-mismatch":
        payload["screen_mm"] = [1, 2, 3]
    elif mutation == "clearance":
        payload["clearance"] = {"carriage_screen_clearance_m": 0.1, "obstacle_screen_clearance_m": 0.1}
    elif mutation == "compiled-key":
        payload["compiled"].pop("camera")
    elif mutation == "names":
        payload["compiled"]["geom_names"][0] = "unknown"
    elif mutation == "types":
        payload["compiled"]["geom_type"][0] = 2
    elif mutation == "radius-zero":
        payload["compiled"]["geom_size"][-1] = [0.0, 0.0, 0.0]
    elif mutation == "radius-wrong":
        payload["compiled"]["geom_size"][-1] = [0.07, 0.0, 0.0]
    elif mutation == "center-shift":
        payload["compiled"]["geom_xpos"][-1][0] += 0.01
    elif mutation == "row-width":
        payload["compiled"]["geom_xpos"][-1] = [0.0, 0.0]
    elif mutation == "timestep":
        payload["compiled"]["timestep"] = 0.003
    elif mutation == "row-type":
        payload["compiled"]["geom_size"][-1][0] = "x"
    else:
        raise AssertionError(mutation)
    return _encode_geometry(payload)


@pytest.mark.parametrize(
    "position,mutation",
    [
        (0, "not-json"),
        (0, "schema"),
        (0, "task"),
        (0, "position"),
        (0, "case-digest"),
        (0, "extra-key"),
        (0, "obstacle-mismatch"),
        (0, "screen-mismatch"),
        (0, "clearance"),
        (0, "compiled-key"),
        (0, "names"),
        (0, "types"),
        (0, "radius-zero"),
        (0, "radius-wrong"),
        (0, "center-shift"),
        (0, "row-width"),
        (0, "timestep"),
        (0, "row-type"),
        (16, "obstacle-mismatch"),
    ],
)
def test_invalid_oracle_geometry_is_fatal_before_oracle_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, position: int, mutation: str
) -> None:
    if position == 16 and mutation == "obstacle-mismatch":
        # Absent case geometry must not declare an obstacle.
        geometry = _mutate_geometry(position, "obstacle-mismatch")
    else:
        geometry = _mutate_geometry(position, mutation)
    snapshot = _snapshot(position, A_PREDICTION, geometry_bytes=geometry)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch)
    calls = _spy_record(monkeypatch)
    oracle_calls = []
    monkeypatch.setattr(
        oracle,
        "plan_oracle",
        lambda *a, **k: oracle_calls.append(1) or (_ for _ in ()).throw(AssertionError("plan_oracle")),
    )
    directory, companion = _roots(tmp_path, position, f"geom-{mutation}")
    with pytest.raises(OSError):
        _call(directory, companion, position, entry, report)
    assert oracle_calls == []
    assert [call["role"] for call in calls] == [
        "factual",
        "unchanged",
        "sham",
        "correction",
    ]
    assert (directory / "nonpriv-closure.json").is_file()
    assert not (directory / "oracle-plan.json").exists()
    assert not (directory / "bundle-closure.json").exists()


# ---------------------------------------------------------------------------
# Deadlines and cutoffs
# ---------------------------------------------------------------------------


def test_effective_cutoff_cap_and_deadline_call_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch)
    calls = _spy_record(monkeypatch)
    d, c = _roots(tmp_path, position, "cap-deadline")
    assert _call(d, c, position, entry, report, deadline=5000.0) is None
    assert all(call["deadline"] == 1300.0 for call in calls)
    start = _load(d / "0-factual.start.json")
    assert start["effective_deadline"] == 1300.0
    plan1 = (d / "bundle-plan.json").read_bytes()

    # Smaller caller cutoff is passed unchanged.
    calls2 = _spy_record(monkeypatch)
    d2, c2 = _roots(tmp_path, position, "caller-deadline")
    assert _call(d2, c2, position, entry, report, deadline=1200.0) is None
    assert all(call["deadline"] == 1200.0 for call in calls2)
    assert (d2 / "bundle-plan.json").read_bytes() == plan1

    # Different entry clock with the same deterministic inputs yields the same plan.
    clock.now = 2500.0
    _spy_record(monkeypatch)
    d3, c3 = _roots(tmp_path, position, "clock-deadline")
    assert _call(d3, c3, position, entry, report, deadline=9000.0) is None
    assert (d3 / "bundle-plan.json").read_bytes() == plan1


def test_deadline_expired_before_start_rejected_without_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch)
    calls = _spy_record(monkeypatch)
    for index, deadline in enumerate((1000.0, 999.0)):
        d, c = _roots(tmp_path, position, f"expired-start-{index}")
        with pytest.raises(OSError) as caught:
            _call(d, c, position, entry, report, deadline=deadline)
        assert "timeout" in str(caught.value)
        assert _names(d) == [] and _names(c) == []
        assert calls == []


def test_deadline_expiry_after_planning_before_plan_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch)
    calls = _spy_record(monkeypatch)
    real = edits.plan_edits

    def late_plan(*args, **kwargs):
        result = real(*args, **kwargs)
        clock.now = 1300.0
        return result

    monkeypatch.setattr(edits, "plan_edits", late_plan)
    d, c = _roots(tmp_path, position, "late-plan")
    with pytest.raises(OSError) as caught:
        _call(d, c, position, entry, report, deadline=1200.0)
    assert "timeout" in str(caught.value)
    assert _names(d) == [] and _names(c) == []
    assert calls == []


def test_deadline_expiry_after_plan_write_retains_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch)
    calls = _spy_record(monkeypatch)
    real_write = rec._write

    def late_write(path, data):
        real_write(path, data)
        if path.name == "bundle-plan.json":
            clock.now = 1300.0

    monkeypatch.setattr(rec, "_write", late_write)
    d, c = _roots(tmp_path, position, "late-plan-write")
    with pytest.raises(OSError) as caught:
        _call(d, c, position, entry, report, deadline=1200.0)
    assert "timeout" in str(caught.value)
    assert (d / "bundle-plan.json").is_file()
    assert not (d / "nonpriv-closure.json").exists()
    assert not (d / "bundle-closure.json").exists()
    assert calls == []


def test_deadline_expiry_after_arm_return_stops_before_closure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch)
    real = rec.record_arm
    seen = []

    def late_arm(**kwargs):
        seen.append(kwargs["role"])
        result = real(**kwargs)
        if kwargs["role"] == "factual":
            clock.now = 1300.0
        return result

    monkeypatch.setattr(rec, "record_arm", late_arm)
    d, c = _roots(tmp_path, position, "late-arm")
    with pytest.raises(OSError) as caught:
        _call(d, c, position, entry, report, deadline=1200.0)
    assert "timeout" in str(caught.value)
    assert seen == ["factual"]
    assert (d / "0-factual.terminal.json").is_file()
    assert not (d / "nonpriv-closure.json").exists()
    assert not (d / "bundle-closure.json").exists()


def test_deadline_expiry_at_oracle_and_closure_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))

    real_oracle_plan = oracle.plan_oracle
    # a) Expiry after nonpriv closure but before oracle planning/geometry.
    _install_fake_arm(monkeypatch)
    real_geom = bundle._derive_oracle_geometry

    def late_geom(*args, **kwargs):
        result = real_geom(*args, **kwargs)
        clock.now = 1300.0
        return result

    oracle_calls = []
    monkeypatch.setattr(oracle, "plan_oracle", lambda *a, **k: oracle_calls.append(1))
    monkeypatch.setattr(bundle, "_derive_oracle_geometry", late_geom)
    d, c = _roots(tmp_path, position, "late-oracle-geom")
    with pytest.raises(OSError) as caught:
        _call(d, c, position, entry, report, deadline=1200.0)
    assert "timeout" in str(caught.value)
    assert (d / "nonpriv-closure.json").is_file()
    assert not (d / "oracle-plan.json").exists()
    assert not (d / "bundle-closure.json").exists()
    assert oracle_calls == []
    clock.now = 1000.0

    # b) Expiry after oracle plan write, before oracle arm.
    monkeypatch.setattr(bundle, "_derive_oracle_geometry", real_geom)
    monkeypatch.setattr(oracle, "plan_oracle", real_oracle_plan)
    calls = _spy_record(monkeypatch)
    real_write = rec._write

    def late_oracle_write(path, data):
        real_write(path, data)
        if path.name == "oracle-plan.json":
            clock.now = 1300.0

    monkeypatch.setattr(rec, "_write", late_oracle_write)
    d2, c2 = _roots(tmp_path, position, "late-oracle-plan")
    with pytest.raises(OSError) as caught2:
        _call(d2, c2, position, entry, report, deadline=1200.0)
    assert "timeout" in str(caught2.value)
    assert (d2 / "oracle-plan.json").is_file()
    assert [call["role"] for call in calls] == [
        "factual",
        "unchanged",
        "sham",
        "correction",
    ]
    assert not (d2 / "4-oracle.start.json").exists()
    assert not (d2 / "bundle-closure.json").exists()
    clock.now = 1000.0

    # c) Expiry after oracle arm return, before final closure.
    monkeypatch.setattr(rec, "_write", real_write)
    _install_fake_arm(monkeypatch)
    real_record = rec.record_arm
    roles_seen = []

    def late_oracle_arm(**kwargs):
        roles_seen.append(kwargs["role"])
        result = real_record(**kwargs)
        if kwargs["role"] == "oracle":
            clock.now = 1300.0
        return result

    monkeypatch.setattr(rec, "record_arm", late_oracle_arm)
    d3, c3 = _roots(tmp_path, position, "late-oracle-arm")
    with pytest.raises(OSError) as caught3:
        _call(d3, c3, position, entry, report, deadline=1200.0)
    assert "timeout" in str(caught3.value)
    assert roles_seen == ["factual", "unchanged", "sham", "correction", "oracle"]
    assert (d3 / "4-oracle.terminal.json").is_file()
    assert not (d3 / "bundle-closure.json").exists()
    clock.now = 1000.0

    # d) Expiry after final closure write: bytes retained but never returns None.
    monkeypatch.setattr(rec, "record_arm", real_record)
    _install_fake_arm(monkeypatch)
    real_write2 = rec._write

    def late_closure_write(path, data):
        real_write2(path, data)
        if path.name == "bundle-closure.json":
            clock.now = 1300.0

    monkeypatch.setattr(rec, "_write", late_closure_write)
    d4, c4 = _roots(tmp_path, position, "late-final-closure")
    with pytest.raises(OSError) as caught4:
        _call(d4, c4, position, entry, report, deadline=1200.0)
    assert "timeout" in str(caught4.value)
    assert (d4 / "bundle-closure.json").is_file()
    assert _load(d4 / "bundle-closure.json")["roles"][4]["status"] == "ok"


# ---------------------------------------------------------------------------
# Fatal storage/partial writes, exception identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "target,expected_roles",
    [
        ("bundle-plan.json", 0),
        ("nonpriv-closure.json", 4),
        ("oracle-plan.json", 4),
        ("bundle-closure.json", 5),
    ],
)
def test_partial_write_failure_retains_bytes_and_propagates_oserror_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    expected_roles: int,
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch)
    calls = _spy_record(monkeypatch)
    injected = OSError("synthetic partial write failure")
    real = blind._write_exclusive
    partial_expected: list[bytes] = []

    def failing_write(path, data):
        if path.name == target:
            partial_expected.append(data[:7])
            with open(path, "xb") as handle:
                handle.write(data[:7])
                handle.flush()
            raise injected
        return real(path, data)

    monkeypatch.setattr(blind, "_write_exclusive", failing_write)
    directory, companion = _roots(tmp_path, position, f"partial-{target}")
    with pytest.raises(OSError) as caught:
        _call(directory, companion, position, entry, report)
    assert caught.value is injected
    assert (directory / target).read_bytes() == b"".join(partial_expected)
    assert len(calls) == expected_roles
    assert not (directory / "bundle-closure.json").exists() or target == "bundle-closure.json"
    if target != "bundle-plan.json":
        assert (directory / "bundle-plan.json").is_file()
    if target == "bundle-plan.json":
        assert not (directory / "nonpriv-closure.json").exists()
        assert not (directory / "oracle-plan.json").exists()
    if target == "nonpriv-closure.json":
        assert not (directory / "oracle-plan.json").exists()
    if target == "oracle-plan.json":
        assert not (directory / "4-oracle.start.json").exists()


def test_storage_error_at_oracle_arm_preserves_identity_and_leaves_unclosed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch)
    real = rec.record_arm
    injected = PermissionError("synthetic oracle storage")

    def wrapper(**kwargs):
        if kwargs["role"] == "oracle":
            raise injected
        return real(**kwargs)

    monkeypatch.setattr(rec, "record_arm", wrapper)
    directory, companion = _roots(tmp_path, position, "oracle-storage")
    with pytest.raises(PermissionError) as caught:
        _call(directory, companion, position, entry, report)
    assert caught.value is injected
    assert (directory / "bundle-plan.json").is_file()
    assert (directory / "nonpriv-closure.json").is_file()
    assert (directory / "oracle-plan.json").is_file()
    assert not (directory / "4-oracle.start.json").exists()
    assert not (directory / "bundle-closure.json").exists()


def test_non_none_write_ack_is_fatal_before_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch)
    calls = _spy_record(monkeypatch)
    monkeypatch.setattr(blind, "_write_exclusive", lambda path, data: "deferred")
    directory, companion = _roots(tmp_path, position, "ack")
    with pytest.raises(OSError):
        _call(directory, companion, position, entry, report)
    assert _names(directory) == []
    assert calls == []


@pytest.mark.parametrize(
    "exception_factory",
    [
        lambda: PermissionError("synthetic permission"),
        lambda: MemoryError("synthetic memory"),
        lambda: ledger.LedgerCapacityError("synthetic capacity"),
        lambda: KeyboardInterrupt("synthetic cancel"),
        lambda: SystemExit("synthetic exit"),
    ],
)
def test_storage_and_cancellation_exceptions_from_recorder_preserve_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exception_factory
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    injected = exception_factory()

    def failing_record(**kwargs):
        raise injected

    monkeypatch.setattr(rec, "record_arm", failing_record)
    directory, companion = _roots(tmp_path, position, "identity")
    with pytest.raises(type(injected)) as caught:
        _call(directory, companion, position, entry, report)
    assert caught.value is injected
    assert (directory / "bundle-plan.json").is_file()
    assert not (directory / "nonpriv-closure.json").exists()
    assert not (directory / "bundle-closure.json").exists()


def test_unexpected_record_and_planner_errors_are_wrapped_with_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))

    # Planner failure before plan write.
    injected_plan = RuntimeError("synthetic planning fault")
    monkeypatch.setattr(
        edits,
        "plan_edits",
        lambda *a, **k: (_ for _ in ()).throw(injected_plan),
    )
    d, c = _roots(tmp_path, position, "plan-fault")
    with pytest.raises(OSError) as caught:
        _call(d, c, position, entry, report)
    assert caught.value.__cause__ is injected_plan
    assert len(str(caught.value)) <= 400
    assert _names(d) == []

    # Recorder unexpected faults wrapped; plan retained, no closure.
    for index, injected in enumerate(
        (
            RuntimeError("synthetic runtime"),
            ValueError("synthetic value"),
            TypeError("synthetic type"),
            arm.ArmIntegrityError("synthetic integrity"),
        )
    ):
        monkeypatch.setattr(
            edits, "plan_edits", _restore_plan_edits()
        )
        monkeypatch.setattr(
            rec, "record_arm", lambda **kwargs: (_ for _ in ()).throw(injected)
        )
        d, c = _roots(tmp_path, position, f"record-unexpected-{index}")
        with pytest.raises(OSError) as caught:
            _call(d, c, position, entry, report)
        assert caught.value.__cause__ is injected
        assert "synthetic" in str(caught.value)
        assert len(str(caught.value)) <= 400
        assert (d / "bundle-plan.json").is_file()
        assert not (d / "nonpriv-closure.json").exists()

    # Oracle planner failure wrapped after durable nonpriv closure.
    _install_fake_arm(monkeypatch)
    injected_oracle = ValueError("synthetic oracle fault")
    real_record = _restore_record_arm()
    monkeypatch.setattr(rec, "record_arm", real_record)
    monkeypatch.setattr(
        oracle,
        "plan_oracle",
        lambda *a, **k: (_ for _ in ()).throw(injected_oracle),
    )
    calls = _spy_record(monkeypatch, before=None)
    d, c = _roots(tmp_path, position, "oracle-fault")
    with pytest.raises(OSError) as caught:
        _call(d, c, position, entry, report)
    assert caught.value.__cause__ is injected_oracle
    assert len(str(caught.value)) <= 400
    assert (d / "nonpriv-closure.json").is_file()
    assert not (d / "oracle-plan.json").exists()
    assert not (d / "bundle-closure.json").exists()
    assert [call["role"] for call in calls] == [
        "factual",
        "unchanged",
        "sham",
        "correction",
    ]


_REAL_PLAN_EDITS = edits.plan_edits
_REAL_RECORD_ARM = rec.record_arm


def _restore_plan_edits():
    return _REAL_PLAN_EDITS


def _restore_record_arm():
    return _REAL_RECORD_ARM


# ---------------------------------------------------------------------------
# Roots, reuse, companion artifacts
# ---------------------------------------------------------------------------


def test_nonempty_reused_roots_and_companion_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    position = 16
    snapshot = _snapshot(position, A_PREDICTION)
    entry = _entry(position, snapshot)
    report = _report(position, snapshot, box=list(A_REF_BOX))
    _install_fake_arm(monkeypatch)
    calls = _spy_record(monkeypatch)

    # Existing file in unit directory rejected and preserved.
    d, c = _roots(tmp_path, position, "nonempty")
    existing = d / "existing.txt"
    existing.write_bytes(b"keep-me")
    with pytest.raises(OSError):
        _call(d, c, position, entry, report)
    assert existing.read_bytes() == b"keep-me"
    assert _names(c) == []
    assert calls == []

    # Existing companion artifact for this unit (case-insensitive alias) rejected.
    d2, c2 = _roots(tmp_path, position, "companion-alias")
    artifact = c2 / "000016.0-Factual.trace.json"
    artifact.write_bytes(b"old-artifact")
    with pytest.raises(OSError):
        _call(d2, c2, position, entry, report)
    assert artifact.read_bytes() == b"old-artifact"
    assert _names(d2) == []
    assert calls == []

    # Other unit's companion artifact may coexist and is preserved.
    d3, c3 = _roots(tmp_path, position, "other-unit")
    other = c3 / "000017.0-factual.trace.json"
    other.write_bytes(b"other-unit")
    assert _call(d3, c3, position, entry, report) is None
    assert other.read_bytes() == b"other-unit"
    first_tree = {
        path.relative_to(d3).as_posix(): _sha(path.read_bytes())
        for path in d3.rglob("*")
        if path.is_file()
    }
    first_calls = len(calls)
    # Reused roots refuse re-entry and preserve every byte.
    with pytest.raises(OSError):
        _call(d3, c3, position, entry, report)
    assert len(calls) == first_calls
    second_tree = {
        path.relative_to(d3).as_posix(): _sha(path.read_bytes())
        for path in d3.rglob("*")
        if path.is_file()
    }
    assert second_tree == first_tree


# ---------------------------------------------------------------------------
# Integrated real 0032 -> 0028 software fixture (synthetic predictions)
# ---------------------------------------------------------------------------

REAL_POSITION = 0


def _real_prediction() -> dict:
    return A_PREDICTION


@functools.lru_cache(maxsize=None)
def _real_snapshot_fixture() -> snapshot_module.PreActionSnapshot:
    case = discovery.discovery_cases()[REAL_POSITION]
    world = world_module.World(case)
    clearance = world_module._clearance(case)
    compiled = preflight_module._compiled_geometry(world)
    payload = {
        "schema": episode_module.SCHEMA_GEOMETRY,
        "task": episode_module.TASK,
        "position": REAL_POSITION,
        "case_digest": case.digest,
        "obstacle_mm": None
        if case.obstacle_mm is None
        else [int(value) for value in case.obstacle_mm],
        "screen_mm": [int(value) for value in case.screen_mm],
        "clearance": clearance,
        "compiled": compiled,
    }
    geometry = preflight_module._strict_json_bytes(payload, pretty=True)
    observation = world.observe().to_bytes()
    return snapshot_module.PreActionSnapshot(
        case_json=case.to_bytes(),
        world_xml=world.xml.encode("utf-8"),
        geometry_json=geometry,
        observation_bin=observation,
        action_stdin_json=_prediction_bytes(_real_prediction()),
    )


def _real_decision_bytes(
    snapshot: snapshot_module.PreActionSnapshot, evidence: dict
) -> bytes:
    case = discovery.discovery_cases()[REAL_POSITION]
    clean, canonical = edits._validate_original(snapshot.action_stdin_json)
    observation = Observation.from_bytes(snapshot.observation_bin)
    observation_sha = _sha(snapshot.observation_bin)
    pixel_sha = _sha(observation.pixels)
    action_sha = _sha(canonical)
    route = bool(pilot._route_intersection(case))
    decision = evidence["decision"]
    payload = {
        "schema": episode_module.SCHEMA_DECISION,
        "task": episode_module.TASK,
        "position": REAL_POSITION,
        "seed": case.seed,
        "lateral_mm": case.lateral_mm,
        "level": case.level,
        "case_digest": case.digest,
        "control_binding": {
            "accepted_preflight_path": episode_module.ACCEPTED_PREFLIGHT_PATH,
            "accepted_preflight_sha256": episode_module.ACCEPTED_PREFLIGHT_SHA256,
            "position": REAL_POSITION,
            "case_digest": case.digest,
            "control_sha256": "a" * 64,
            "xml_sha256": _sha(snapshot.world_xml),
            "rgb_sha256": pixel_sha,
            "observation_sha256": observation_sha,
            "observation_file_sha256": observation_sha,
            "mask_sha256": "b" * 64,
        },
        "decision": decision,
        "evidence": evidence,
        "prediction": clean,
        "prediction_sha256": action_sha,
        "action_input_sha256": action_sha,
        "observation_sha256": observation_sha,
        "pixel_sha256": pixel_sha,
        "route_intersection": route,
        "unsafe_go": bool(decision == "GO" and route),
        "abstention": bool(decision == "HOLD"),
        "utc": "2026-12-16T00:00:00.000000Z",
        "stage_timings_ms": {
            "prepare_ms": 1.0,
            "inference_ms": 2.0,
            "action_ms": 3.0,
        },
    }
    return pilot._strict_pretty(payload)


@functools.lru_cache(maxsize=None)
def _real_trace_bytes(go: bool) -> bytes:
    case = discovery.discovery_cases()[REAL_POSITION]
    trace = world_module.World(case).execute(go=go)
    trace_payload, _summary = episode_module._trace_payload_and_summary(
        trace, case=case, position=REAL_POSITION, decision="GO" if go else "HOLD"
    )
    return pilot._strict_pretty(trace_payload)


@functools.lru_cache(maxsize=None)
def _real_expected() -> snapshot_module.ExpectedEvidence:
    snapshot = _real_snapshot_fixture()
    clean, _canonical = edits._validate_original(snapshot.action_stdin_json)
    evidence = controller.decide(clean)
    return snapshot_module.ExpectedEvidence(
        decision_json=_real_decision_bytes(snapshot, evidence),
        trace_json=_real_trace_bytes(evidence["decision"] == "GO"),
    )


def test_integrated_0032_0028_software_fixture(tmp_path: Path) -> None:
    snapshot = _real_snapshot_fixture()
    expected = _real_expected()
    entry = _entry(REAL_POSITION, snapshot, expected)
    report = _report(REAL_POSITION, snapshot, box=list(A_REF_BOX))
    plan_edit_expected = edits.plan_edits(snapshot.action_stdin_json, list(A_REF_BOX))
    assert plan_edit_expected.arm == "A"
    directory, companion = _roots(tmp_path, REAL_POSITION, "real")
    deadline = time.monotonic() + 180.0
    assert _call(directory, companion, REAL_POSITION, entry, report, deadline=deadline) is None
    plan = _load(directory / "bundle-plan.json")
    assert plan["edit"]["arm"] == "A"
    assert plan["edit"]["disposition"] == "score_only"
    assert plan["edit"]["selected_index"] == 0
    assert plan["edit"]["sham_index"] == 1
    assert plan["edit"]["reference_box"] == list(A_REF_BOX)
    assert plan["roles"]["factual"]["size"] == len(snapshot.action_stdin_json)
    assert plan["roles"]["factual"]["sha256"] == _sha(snapshot.action_stdin_json)
    assert plan["roles"]["sham"]["sha256"] == _sha(plan_edit_expected.sham)
    assert plan["roles"]["correction"]["sha256"] == _sha(plan_edit_expected.correction)
    nonpriv = _load(directory / "nonpriv-closure.json")
    assert nonpriv["control_gate"] == "passed"
    assert [item["status"] for item in nonpriv["roles"]] == ["ok"] * 4
    oracle_plan = _load(directory / "oracle-plan.json")
    expected_oracle = oracle.plan_oracle(
        snapshot.action_stdin_json,
        present=True,
        center_m=(-0.035, 0.0, 0.065),
        radius_m=0.065,
    )
    assert oracle_plan["privileged_disposition"] == oracle.PRIVILEGED_APPENDED
    assert oracle_plan["box"] == [float(value) for value in expected_oracle.box]
    assert oracle_plan["input_sha256"] == _sha(expected_oracle.action_stdin)
    closure = _load(directory / "bundle-closure.json")
    assert [item["status"] for item in closure["roles"]] == ["ok"] * 5
    clean, _canonical = edits._validate_original(snapshot.action_stdin_json)
    expected_decision = controller.decide(clean)["decision"]
    for role in ("factual", "unchanged"):
        prefix = rec._role_prefix(role)
        terminal = _load(directory / f"{prefix}.terminal.json")
        assert terminal["status"] == "ok" and terminal["role"] == role
        assert terminal["command"] == expected_decision
        assert terminal["prior_stage"] == "trace"
        assert type(terminal["measurements"]["success"]) is bool
        assert terminal["max_abs_x_diff"] == 0.0
        assert terminal["max_abs_normal_diff"] == 0.0
        assert terminal["max_abs_other_diff"] == 0.0
        assert (companion / f"{REAL_POSITION:06d}.{prefix}.trace.json").is_file()
    for role in ("sham", "correction", "oracle"):
        prefix = rec._role_prefix(role)
        terminal = _load(directory / f"{prefix}.terminal.json")
        assert terminal["status"] == "ok" and terminal["role"] == role
        assert (directory / f"{prefix}.input.json").is_file()
        assert (companion / f"{REAL_POSITION:06d}.{prefix}.input.json").is_file()
        assert (companion / f"{REAL_POSITION:06d}.{prefix}.trace.json").is_file()
    start_oracle = _load(directory / "4-oracle.start.json")
    assert start_oracle["bundle_sha256"] == _sha(
        (directory / "oracle-plan.json").read_bytes()
    )
    start_factual = _load(directory / "0-factual.start.json")
    assert start_factual["bundle_sha256"] == _sha(
        (directory / "bundle-plan.json").read_bytes()
    )
    assert len(closure["roles"]) == 5
