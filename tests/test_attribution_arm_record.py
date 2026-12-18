"""Synthetic controls for PRISM-TASK-0032 durable single-arm evidence recorder.

Disposable temporary ledger and companion roots, artificial predictions and one real
0028 integration on a fresh development WORLD fixture only. No archive, production data,
position 32 WORLD, acquisition, detector, monitor or P5-01 execution is used.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import hashlib
import inspect
import json
import os
import re
import stat
import time
import types
from pathlib import Path

import numpy as np
import pytest

from prism import attribution_arm as arm
from prism import attribution_arm_record as rec
from prism import attribution_edits as edits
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
UTC_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z$")
BUNDLE_SHA = "c" * 64
GO_PREDICTION = {"boxes": [], "labels": [], "scores": []}
HOLD_PREDICTION = {
    "boxes": [[130.0, 130.0, 190.0, 190.0]],
    "labels": [1],
    "scores": [0.5],
}
REAL_POSITION = 16
UTC = "2026-12-16T00:00:00.000000Z"
TIMINGS = {"prepare_ms": 1.0, "inference_ms": 2.0, "action_ms": 3.0}

STAGE_FILES = (
    "start.json",
    "input.json",
    "stdout.bin",
    "stderr.bin",
    "exchange.json",
    "trace.json",
    "terminal.json",
)
START_KEYS = {
    "schema",
    "ledger_index",
    "primary_position",
    "role_ordinal",
    "role",
    "bundle_sha256",
    "case_digest",
    "snapshot_id",
    "input_size",
    "input_sha256",
    "started_utc",
    "monotonic_start",
    "effective_deadline",
}
INPUT_KEYS = {
    "schema",
    "start_sha256",
    "source",
    "companion_basename",
    "input_size",
    "input_sha256",
}
EXCHANGE_KEYS = {
    "schema",
    "input_sha256",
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
    "received_monotonic",
}
TRACE_KEYS = {
    "schema",
    "exchange_sha256",
    "companion_basename",
    "trace_size",
    "trace_sha256",
}
TERMINAL_KEYS = {
    "schema",
    "role",
    "status",
    "prior_stage",
    "prior_sha256",
    "completed_utc",
    "completed_monotonic",
    "command",
    "measurements",
    "max_abs_x_diff",
    "max_abs_normal_diff",
    "max_abs_other_diff",
    "failure_kind",
    "failure_stage",
    "failure_detail",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _prediction_bytes(prediction: dict) -> bytes:
    return pilot._prediction_payload(prediction)


@functools.lru_cache(maxsize=None)
def _zero_packet() -> bytes:
    return Observation.from_rgb(np.zeros((320, 320, 3), dtype=np.uint8)).to_bytes()


def _synthetic_snapshot(position: int = 0, prediction: dict | None = None) -> snapshot_module.PreActionSnapshot:
    case = discovery.discovery_cases()[position]
    action = _prediction_bytes(GO_PREDICTION if prediction is None else prediction)
    return snapshot_module.PreActionSnapshot(
        case_json=case.to_bytes(),
        world_xml=b"<mujoco synthetic='true'/>",
        geometry_json=b'{"synthetic":true}\n',
        observation_bin=_zero_packet(),
        action_stdin_json=action,
    )


def _synthetic_expected() -> snapshot_module.ExpectedEvidence:
    return snapshot_module.ExpectedEvidence(decision_json=b"{}", trace_json=b"[]")


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = float(now)
        self.reads = 0

    def __call__(self) -> float:
        self.reads += 1
        return self.now


def _roots(base: Path, ledger_index: int = 0) -> tuple[Path, Path]:
    base.mkdir(parents=True, exist_ok=True)
    directory = base / "ledger" / "evidence" / f"{ledger_index:06d}"
    directory.mkdir(parents=True)
    companion = base / "companion"
    companion.mkdir(parents=True)
    return directory, companion


def _names(directory: Path) -> list[str]:
    return sorted(item.name for item in directory.iterdir())


def _prefix(role: str) -> str:
    return f"{rec.ROLE_ORDINALS[role]}-{role}"


def _role_files(role: str) -> list[str]:
    return [f"{_prefix(role)}.{name}" for name in STAGE_FILES]


def _load(path: Path) -> dict:
    raw = path.read_bytes()
    assert b"\n" not in raw
    obj = ledger._loads_strict(raw, path.name)
    assert type(obj) is dict
    assert ledger._canonical(obj) == raw
    return obj


def _exchange(input_size: int, **overrides: object) -> transport.Exchange:
    fields: dict[str, object] = {
        "status": "ok",
        "stdout": b"action-reply\n",
        "stderr": b"",
        "stdout_overflow": False,
        "stderr_overflow": False,
        "input_bytes_sent": input_size,
        "exit_code": 0,
        "elapsed": 0.25,
        "diagnostic": None,
    }
    fields.update(overrides)
    return transport.Exchange(**fields)


def _outcome(
    position: int,
    role: str,
    *,
    command: str = "HOLD",
    measurements: dict | None = None,
    maxima: tuple[float | None, float | None, float | None] = (None, None, None),
) -> arm.ArmOutcome:
    return arm.ArmOutcome(
        position=position,
        role=role,
        command=command,
        measurements={"synthetic_fixture": True} if measurements is None else measurements,
        max_abs_x_diff=maxima[0],
        max_abs_normal_diff=maxima[1],
        max_abs_other_diff=maxima[2],
    )


def _fake_executor(monkeypatch: pytest.MonkeyPatch, behavior):
    calls: list[dict] = []

    def fake_run_arm(*args: object, **kwargs: object) -> object:
        assert args == ()
        assert set(kwargs) == {
            "position",
            "snapshot",
            "role",
            "deadline",
            "sink",
            "expected_evidence",
            "action_bytes",
        }
        chosen = arm._choose_action_bytes(
            kwargs["role"], kwargs["snapshot"], kwargs["action_bytes"]
        )
        call = {"kwargs": kwargs, "chosen": chosen}
        calls.append(call)
        return behavior(kwargs, chosen)

    monkeypatch.setattr(rec._arm, "run_arm", fake_run_arm)
    return calls


def _normal_behavior(
    *,
    exchange_factory=None,
    trace: bytes = b'{"synthetic_trace":true}',
    outcome_factory=None,
    before=None,
):
    def behavior(kwargs: dict, chosen: bytes) -> arm.ArmOutcome:
        sink = kwargs["sink"]
        if before is not None:
            before(kwargs, chosen)
        assert sink("input", chosen) is None
        exchange = (
            _exchange(len(chosen)) if exchange_factory is None else exchange_factory(chosen)
        )
        assert sink("exchange", exchange) is None
        assert sink("trace", trace) is None
        if outcome_factory is None:
            return _outcome(kwargs["position"], kwargs["role"])
        return outcome_factory(kwargs, chosen)

    return behavior


def _record(
    directory: Path,
    companion: Path,
    *,
    ledger_index: int = 0,
    position: int | None = None,
    role: str = "factual",
    snapshot: snapshot_module.PreActionSnapshot | None = None,
    expected: object = "auto",
    action: object = "auto",
    deadline: float = 1200.0,
    bundle: str = BUNDLE_SHA,
):
    if position is None:
        position = ledger_index if ledger_index <= 31 else ledger_index + 1
    if snapshot is None:
        snapshot = _synthetic_snapshot(position)
    if type(expected) is str and expected == "auto":
        expected = _synthetic_expected() if role in ("factual", "unchanged") else None
    if type(action) is str and action == "auto":
        action = None if role in ("factual", "unchanged") else _prediction_bytes(HOLD_PREDICTION)
    return rec.record_arm(
        directory=directory,
        companion_root=companion,
        ledger_index=ledger_index,
        position=position,
        bundle_sha256=bundle,
        snapshot=snapshot,
        role=role,
        deadline=deadline,
        expected_evidence=expected,
        action_bytes=action,
    )


# ---------------------------------------------------------------------------
# Contract and argument/path validation
# ---------------------------------------------------------------------------


def test_signature_public_api_and_import_boundary() -> None:
    signature = inspect.signature(rec.record_arm)
    params = list(signature.parameters.values())
    assert [param.name for param in params] == [
        "directory",
        "companion_root",
        "ledger_index",
        "position",
        "bundle_sha256",
        "snapshot",
        "role",
        "deadline",
        "expected_evidence",
        "action_bytes",
    ]
    assert all(param.kind is inspect.Parameter.KEYWORD_ONLY for param in params)
    assert all(param.default is inspect.Parameter.empty for param in params[:-2])
    assert params[-2].default is None and params[-1].default is None
    assert rec.__all__ == ("record_arm",)
    assert rec.ROLE_ORDINALS == {
        "factual": 0,
        "unchanged": 1,
        "sham": 2,
        "correction": 3,
        "oracle": 4,
    }
    assert rec.MAX_METADATA_BYTES == 65_536
    assert rec.MAX_LEDGER_BYTES == 4_131_072
    assert rec.MAX_STDOUT_BYTES == 4_000_000
    assert rec.MAX_STDERR_BYTES == 65_536
    assert rec.MAX_TRACE_BYTES == 2_000_000
    assert rec.MAX_COMPANION_INPUT_BYTES == 1_048_576

    source = (ROOT / "src" / "prism" / "attribution_arm_record.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    top_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module == "prism":
                assert {alias.name for alias in node.names} <= {
                    "attribution_arm",
                    "attribution_blind",
                    "attribution_response",
                    "attribution_snapshot",
                    "attribution_transport",
                    "ledger",
                    "pilot",
                }
            else:
                top_modules.add((node.module or "").split(".")[0])
    assert top_modules <= {"__future__", "math", "os", "stat", "time", "pathlib", "prism"}
    for forbidden in (
        "mkdir",
        "unlink",
        "remove(",
        "rename",
        "rmdir",
        "load_snapshots",
        "record_episode",
        "_private_mask_evidence",
        "detect(",
        "artifacts/",
    ):
        assert forbidden not in source


def test_invalid_arguments_rejected_before_writing_or_executor(tmp_path: Path, monkeypatch) -> None:
    snapshot = _synthetic_snapshot(0)
    expected = _synthetic_expected()
    hold = _prediction_bytes(HOLD_PREDICTION)
    base = {
        "ledger_index": 0,
        "position": 0,
        "bundle_sha256": BUNDLE_SHA,
        "snapshot": snapshot,
        "role": "factual",
        "deadline": 1100.0,
        "expected_evidence": expected,
        "action_bytes": None,
    }
    cases: list[tuple[str, dict]] = [
        ("neg_index", {"ledger_index": -1}),
        ("high_index", {"ledger_index": 39}),
        ("bool_index", {"ledger_index": True}),
        ("float_index", {"ledger_index": 1.0}),
        ("str_index", {"ledger_index": "0"}),
        ("pos32_with_32", {"ledger_index": 32, "position": 32}),
        ("pos32_with_31", {"position": 32}),
        ("pos_mismatch", {"position": 1}),
        ("pos_38_wrong", {"ledger_index": 38, "position": 38}),
        ("pos_bool", {"position": False}),
        ("bundle_upper", {"bundle_sha256": "C" * 64}),
        ("bundle_short", {"bundle_sha256": "c" * 63}),
        ("bundle_none", {"bundle_sha256": None}),
        ("deadline_bool", {"deadline": True}),
        ("deadline_str", {"deadline": "1000"}),
        ("deadline_none", {"deadline": None}),
        ("deadline_nan", {"deadline": float("nan")}),
        ("deadline_inf", {"deadline": float("inf")}),
        ("deadline_huge", {"deadline": 10**400}),
        ("deadline_past", {"deadline": 999.0}),
        ("deadline_exact_entry", {"deadline": 1000.0}),
        ("snapshot_none", {"snapshot": None}),
        ("snapshot_case", {"snapshot": dataclasses.replace(snapshot, case_json=discovery.discovery_cases()[1].to_bytes())}),
        ("snapshot_obs", {"snapshot": dataclasses.replace(snapshot, observation_bin=b"bad")}),
        ("snapshot_action_space", {"snapshot": dataclasses.replace(snapshot, action_stdin_json=b' {"boxes":[],"labels":[],"scores":[]}')}),
        ("role_case", {"role": "Factual"}),
        ("role_none", {"role": None}),
        ("control_expected_none", {"expected_evidence": None}),
        ("control_expected_bad", {"expected_evidence": object()}),
        ("control_action", {"action_bytes": b"{}"}),
        ("derived_with_expected", {"role": "sham", "expected_evidence": expected, "action_bytes": hold}),
        ("derived_no_action", {"role": "sham", "expected_evidence": None, "action_bytes": None}),
        ("derived_bytearray", {"role": "sham", "expected_evidence": None, "action_bytes": bytearray(hold)}),
        ("derived_noncanonical", {"role": "sham", "expected_evidence": None, "action_bytes": b'{"boxes":[],"labels":[],"scores":[]} '}),
    ]
    for index, (name, overrides) in enumerate(cases):
        directory, companion = _roots(tmp_path / str(index))
        clock = Clock(1000.0)
        monkeypatch.setattr(rec, "_monotonic", clock)
        called: list[object] = []
        monkeypatch.setattr(
            rec._arm,
            "run_arm",
            lambda *args, **kwargs: called.append((args, kwargs)),
        )
        kwargs = {"directory": directory, "companion_root": companion, **base, **overrides}
        with pytest.raises(OSError):
            rec.record_arm(**kwargs)
        assert called == [], name
        assert _names(directory) == [] and _names(companion) == [], name


def test_paths_and_companion_root_layout_validation(tmp_path: Path, monkeypatch) -> None:
    clock = Clock(1000.0)
    monkeypatch.setattr(rec, "_monotonic", clock)
    called: list[object] = []
    monkeypatch.setattr(rec._arm, "run_arm", lambda *args, **kwargs: called.append(1))
    valid_dir, valid_comp = _roots(tmp_path / "valid")
    snapshot = _synthetic_snapshot(0)
    expected = _synthetic_expected()
    base = dict(
        directory=valid_dir,
        companion_root=valid_comp,
        ledger_index=0,
        position=0,
        bundle_sha256=BUNDLE_SHA,
        snapshot=snapshot,
        role="factual",
        deadline=1100.0,
        expected_evidence=expected,
        action_bytes=None,
    )
    bad_directories: list[object] = [
        str(valid_dir),
        types.SimpleNamespace(),
        Path("evidence/000000"),
        valid_dir.parent / "000001",
        valid_dir.parent / "notanindex",
        valid_dir.parent.parent / "other" / "000000",
        valid_dir / "nested",
        valid_dir.parent / ".." / "evidence" / "000000",
        valid_dir.parent / "000000" / "..",
    ]
    for directory in bad_directories:
        with pytest.raises(OSError):
            rec.record_arm(**{**base, "directory": directory})
    missing = tmp_path / "missing" / "ledger" / "evidence" / "000000"
    with pytest.raises(OSError):
        rec.record_arm(**{**base, "directory": missing})
    assert not missing.exists()
    file_path = tmp_path / "file" / "ledger" / "evidence" / "000000"
    file_path.parent.mkdir(parents=True)
    file_path.write_bytes(b"file-content")
    with pytest.raises(OSError):
        rec.record_arm(**{**base, "directory": file_path})
    assert file_path.read_bytes() == b"file-content"
    wrong_primary = _roots(tmp_path / "primary33", 33)[0]
    with pytest.raises(OSError):
        rec.record_arm(**{**base, "ledger_index": 32, "position": 33, "directory": wrong_primary})

    bad_companions: list[object] = [
        str(valid_comp),
        types.SimpleNamespace(),
        Path("companion"),
        tmp_path / "missing-companion",
        tmp_path / "valid" / "ledger",
        tmp_path / "valid" / "ledger" / "nested",
        tmp_path / "valid",
        tmp_path / "valid" / "companion" / "..",
    ]
    (tmp_path / "valid" / "ledger" / "nested").mkdir()
    tmp_path.joinpath("comp-file").write_bytes(b"x")
    bad_companions.append(tmp_path / "comp-file")
    for companion in bad_companions:
        with pytest.raises(OSError):
            rec.record_arm(**{**base, "companion_root": companion})
    assert not (tmp_path / "missing-companion").exists()

    real_lstat = os.lstat
    for target, fake in (
        (valid_dir, types.SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_file_attributes=0)),
        (valid_dir.parent, types.SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0x400)),
        (valid_comp, types.SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_file_attributes=0)),
    ):
        def fake_lstat(path: object, *args: object, _real=real_lstat, _target=target, _mode=fake, **kwargs: object):
            if Path(path) == _target:
                return _mode
            return _real(path, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(rec.os, "lstat", fake_lstat)
            with pytest.raises(OSError):
                rec.record_arm(**{**base, "directory": valid_dir, "companion_root": valid_comp})
    assert called == []
    assert _names(valid_dir) == [] and _names(valid_comp) == []


def test_oversize_canonical_action_rejected_before_start(tmp_path: Path, monkeypatch) -> None:
    directory, companion = _roots(tmp_path)
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    called: list[object] = []
    monkeypatch.setattr(rec._arm, "run_arm", lambda *args, **kwargs: called.append(1))
    huge = {
        "boxes": [[0.0, 0.0, 1.0, 1.0]] * 50_000,
        "labels": [1] * 50_000,
        "scores": [0.5] * 50_000,
    }
    payload = _prediction_bytes(huge)
    assert len(payload) > rec.MAX_COMPANION_INPUT_BYTES
    with pytest.raises(OSError):
        _record(
            directory,
            companion,
            role="sham",
            snapshot=_synthetic_snapshot(0),
            expected=None,
            action=payload,
        )
    assert called == []
    assert _names(directory) == [] and _names(companion) == []


# ---------------------------------------------------------------------------
# All roles, exact records, references, chain and ordering
# ---------------------------------------------------------------------------


def _independent_snapshot_id(snapshot: snapshot_module.PreActionSnapshot) -> str:
    named = {
        "case.json": _sha(snapshot.case_json),
        "world.xml": _sha(snapshot.world_xml),
        "geometry.json": _sha(snapshot.geometry_json),
        "observation.bin": _sha(snapshot.observation_bin),
        "action_stdin.json": _sha(snapshot.action_stdin_json),
    }
    return _sha(pilot._strict_bytes(named))


@pytest.mark.parametrize(
    ("role", "ledger_index", "position", "action_key"),
    [
        ("factual", 0, 0, None),
        ("unchanged", 1, 1, None),
        ("sham", 2, 2, "hold"),
        ("correction", 3, 3, "hold"),
        ("oracle", 32, 33, "absent"),
    ],
)
def test_all_roles_record_exact_files_chain_and_companion_references(
    tmp_path: Path,
    monkeypatch,
    role: str,
    ledger_index: int,
    position: int,
    action_key: str | None,
) -> None:
    directory, companion = _roots(tmp_path, ledger_index)
    clock = Clock(1000.0)
    monkeypatch.setattr(rec, "_monotonic", clock)
    snapshot = _synthetic_snapshot(position)
    if action_key is None:
        expected = _synthetic_expected()
        action = None
    else:
        expected = None
        action = (
            snapshot.action_stdin_json  # absent-target oracle still derived input
            if action_key == "absent"
            else _prediction_bytes(HOLD_PREDICTION)
        )
    exchange_stdout = b"raw-action-reply\n"
    exchange_stderr = b"warn\n"
    trace_bytes = b'{"synthetic_trace":true}'
    outcome = _outcome(
        position,
        role,
        command="GO" if role != "unchanged" else "HOLD",
        maxima=(0.0, 0.0, 0.0) if role in ("factual", "unchanged") else (None, None, None),
    )
    prefix = _prefix(role)
    observed_start = {"present": False}

    def before(kwargs: dict, chosen: bytes) -> None:
        observed_start["present"] = (directory / f"{prefix}.start.json").is_file()
        assert _names(directory) == [f"{prefix}.start.json"]
        assert _names(companion) == []

    calls = _fake_executor(
        monkeypatch,
        _normal_behavior(
            exchange_factory=lambda chosen: _exchange(
                len(chosen),
                stdout=exchange_stdout,
                stderr=exchange_stderr,
                elapsed=0.5,
            ),
            trace=trace_bytes,
            outcome_factory=lambda kwargs, chosen: outcome,
            before=before,
        ),
    )
    returned = _record(
        directory,
        companion,
        ledger_index=ledger_index,
        position=position,
        role=role,
        snapshot=snapshot,
        expected=expected,
        action=action,
        deadline=1200.0,
    )
    assert returned is outcome
    assert observed_start["present"] is True
    assert len(calls) == 1
    call = calls[0]
    kwargs = call["kwargs"]
    assert kwargs["position"] == position
    assert kwargs["snapshot"] is snapshot
    assert kwargs["role"] == role
    assert kwargs["deadline"] == 1200.0
    assert kwargs["expected_evidence"] is expected
    assert kwargs["action_bytes"] is action
    chosen = call["chosen"]
    if action is None:
        assert chosen == snapshot.action_stdin_json
    else:
        assert chosen == action

    assert _names(directory) == sorted(_role_files(role))
    control = role in ("factual", "unchanged")
    comp_input_name = f"{ledger_index:06d}.{prefix}.input.json"
    comp_trace_name = f"{ledger_index:06d}.{prefix}.trace.json"
    expected_companion = [comp_trace_name] if control else sorted([comp_input_name, comp_trace_name])
    assert _names(companion) == expected_companion
    start = _load(directory / f"{prefix}.start.json")
    inp = _load(directory / f"{prefix}.input.json")
    exchange = _load(directory / f"{prefix}.exchange.json")
    trace = _load(directory / f"{prefix}.trace.json")
    terminal = _load(directory / f"{prefix}.terminal.json")
    assert set(start) == START_KEYS and start["schema"] == rec.START_SCHEMA
    assert set(inp) == INPUT_KEYS and inp["schema"] == rec.INPUT_SCHEMA
    assert set(exchange) == EXCHANGE_KEYS and exchange["schema"] == rec.EXCHANGE_SCHEMA
    assert set(trace) == TRACE_KEYS and trace["schema"] == rec.TRACE_SCHEMA
    assert set(terminal) == TERMINAL_KEYS and terminal["schema"] == rec.TERMINAL_SCHEMA

    assert start["ledger_index"] == ledger_index
    assert start["primary_position"] == position
    assert start["role_ordinal"] == rec.ROLE_ORDINALS[role]
    assert start["role"] == role
    assert start["bundle_sha256"] == BUNDLE_SHA
    assert start["case_digest"] == discovery.discovery_cases()[position].digest
    assert start["snapshot_id"] == _independent_snapshot_id(snapshot)
    assert start["input_size"] == len(chosen)
    assert start["input_sha256"] == _sha(chosen)
    assert UTC_RE.fullmatch(start["started_utc"])
    assert start["monotonic_start"] == 1000.0
    assert start["effective_deadline"] == 1200.0

    assert inp["start_sha256"] == _sha((directory / f"{prefix}.start.json").read_bytes())
    assert inp["source"] == ("snapshot" if control else "companion")
    assert inp["companion_basename"] == (None if control else comp_input_name)
    assert inp["input_size"] == len(chosen) and inp["input_sha256"] == _sha(chosen)
    if control:
        assert not (companion / comp_input_name).exists()
    else:
        assert (companion / comp_input_name).read_bytes() == chosen

    assert (directory / f"{prefix}.stdout.bin").read_bytes() == exchange_stdout
    assert (directory / f"{prefix}.stderr.bin").read_bytes() == exchange_stderr
    assert exchange["input_sha256"] == _sha((directory / f"{prefix}.input.json").read_bytes())
    assert exchange["status"] == "ok"
    assert exchange["stdout_overflow"] is False and exchange["stderr_overflow"] is False
    assert exchange["input_bytes_sent"] == len(chosen)
    assert exchange["exit_code"] == 0
    assert exchange["elapsed"] == 0.5
    assert exchange["diagnostic"] is None
    assert exchange["stdout_size"] == len(exchange_stdout)
    assert exchange["stdout_sha256"] == _sha(exchange_stdout)
    assert exchange["stderr_size"] == len(exchange_stderr)
    assert exchange["stderr_sha256"] == _sha(exchange_stderr)
    assert exchange["received_monotonic"] == 1000.0

    assert (companion / comp_trace_name).read_bytes() == trace_bytes
    assert trace["exchange_sha256"] == _sha((directory / f"{prefix}.exchange.json").read_bytes())
    assert trace["companion_basename"] == comp_trace_name
    assert trace["trace_size"] == len(trace_bytes)
    assert trace["trace_sha256"] == _sha(trace_bytes)

    assert terminal["role"] == role
    assert terminal["status"] == "ok"
    assert terminal["prior_stage"] == "trace"
    assert terminal["prior_sha256"] == _sha((directory / f"{prefix}.trace.json").read_bytes())
    assert UTC_RE.fullmatch(terminal["completed_utc"])
    assert terminal["completed_monotonic"] == 1000.0
    assert terminal["command"] == outcome.command
    assert terminal["measurements"] == outcome.measurements
    assert terminal["max_abs_x_diff"] == outcome.max_abs_x_diff
    assert terminal["max_abs_normal_diff"] == outcome.max_abs_normal_diff
    assert terminal["max_abs_other_diff"] == outcome.max_abs_other_diff
    assert terminal["failure_kind"] is None
    assert terminal["failure_stage"] is None
    assert terminal["failure_detail"] is None


def test_write_order_fsync_close_exclusive_and_companion_before_reference(
    tmp_path: Path, monkeypatch
) -> None:
    directory, companion = _roots(tmp_path)
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    role = "correction"
    prefix = _prefix(role)
    comp_input = f"000000.{prefix}.input.json"
    comp_trace = f"000000.{prefix}.trace.json"
    _fake_executor(
        monkeypatch,
        _normal_behavior(
            exchange_factory=lambda chosen: _exchange(
                len(chosen), stdout=b"stdout-data", stderr=b"stderr-data"
            ),
            trace=b"trace-data",
        ),
    )
    events: list[tuple[str, str]] = []
    flags_seen: dict[str, tuple[int, int]] = {}
    fd_paths: dict[int, Path] = {}
    real_open = os.open
    real_write = os.write
    real_fsync = os.fsync
    real_close = os.close

    def tracked_open(path: object, flags: int, mode: int = 0o777, *args: object, **kwargs: object) -> int:
        path_obj = Path(path)
        if path_obj.parent in (directory, companion):
            fd = real_open(path, flags, mode, *args, **kwargs)
            flags_seen[path_obj.name] = (flags, mode)
            fd_paths[fd] = path_obj
            events.append(("open", path_obj.name))
            return fd
        return real_open(path, flags, mode, *args, **kwargs)

    def tracked_write(fd: int, data: object) -> int:
        written = real_write(fd, data)
        if fd in fd_paths:
            events.append(("write", fd_paths[fd].name))
        return written

    def tracked_fsync(fd: int) -> None:
        real_fsync(fd)
        if fd in fd_paths:
            events.append(("fsync", fd_paths[fd].name))

    def tracked_close(fd: int) -> None:
        name = fd_paths.pop(fd).name if fd in fd_paths else None
        real_close(fd)
        if name is not None:
            events.append(("close", name))

    with monkeypatch.context() as mp:
        mp.setattr(rec._blind.os, "open", tracked_open)
        mp.setattr(rec._blind.os, "write", tracked_write)
        mp.setattr(rec._blind.os, "fsync", tracked_fsync)
        mp.setattr(rec._blind.os, "close", tracked_close)
        outcome = _record(directory, companion, role=role, action=_prediction_bytes(HOLD_PREDICTION))
    assert outcome.role == role
    expected_order = [
        f"{prefix}.start.json",
        comp_input,
        f"{prefix}.input.json",
        f"{prefix}.stdout.bin",
        f"{prefix}.stderr.bin",
        f"{prefix}.exchange.json",
        comp_trace,
        f"{prefix}.trace.json",
        f"{prefix}.terminal.json",
    ]
    opens = [name for event, name in events if event == "open"]
    assert opens == expected_order
    assert events.index(("close", comp_input)) < events.index(("open", f"{prefix}.input.json"))
    assert events.index(("close", comp_trace)) < events.index(("open", f"{prefix}.trace.json"))
    for name in expected_order:
        positions = [index for index, item in enumerate(events) if item[1] == name]
        seq = [events[index][0] for index in positions]
        assert seq[0] == "open"
        assert seq[-2:] == ["fsync", "close"], name
        size = (directory / name).stat().st_size if (directory / name).exists() else (companion / name).stat().st_size
        assert seq.count("write") == (1 if size > 0 else 0)
        flags, mode = flags_seen[name]
        expected_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        assert flags & expected_flags == expected_flags
        assert mode == 0o600
    assert len(set(opens)) == len(opens) == 9


def test_non_none_write_acknowledgement_is_fatal(tmp_path: Path, monkeypatch) -> None:
    directory, companion = _roots(tmp_path)
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    called: list[object] = []
    monkeypatch.setattr(rec._arm, "run_arm", lambda *a, **k: called.append(1))
    real_write = rec._blind._write_exclusive

    def bad_write(path: Path, data: bytes):
        real_write(path, data)
        return "not-none"

    with monkeypatch.context() as mp:
        mp.setattr(rec._blind, "_write_exclusive", bad_write)
        with pytest.raises(OSError, match="None"):
            _record(directory, companion)
    assert called == []
    assert _names(directory) == ["0-factual.start.json"]


def test_repeated_invocation_existing_partials_refused_and_other_roles_coexist(
    tmp_path: Path, monkeypatch
) -> None:
    directory, companion = _roots(tmp_path)
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    calls = _fake_executor(monkeypatch, _normal_behavior())
    outcome = _record(directory, companion)
    assert outcome.role == "factual"
    before_dir = {path.name: path.read_bytes() for path in directory.iterdir()}
    before_comp = {path.name: path.read_bytes() for path in companion.iterdir()}
    with pytest.raises(OSError):
        _record(directory, companion)
    assert len(calls) == 1
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == before_dir
    assert {path.name: path.read_bytes() for path in companion.iterdir()} == before_comp

    # Coexisting other roles/units are allowed.
    call_root = tmp_path / "coexist"
    other_dir, other_comp = _roots(call_root, 1)
    (other_dir / "0-factual.start.json").write_bytes(b"other-role")
    (other_comp / "000000.0-factual.trace.json").write_bytes(b"other-unit-role")
    outcome2 = _record(other_dir, other_comp, ledger_index=1, position=1, role="unchanged")
    assert outcome2.role == "unchanged"
    assert (other_dir / "0-factual.start.json").read_bytes() == b"other-role"
    assert (other_comp / "000000.0-factual.trace.json").read_bytes() == b"other-unit-role"

    # Unreferenced companion input/trace or ledger partials block before any write.
    for index, (where, filename) in enumerate(
        [
            ("ledger", "2-sham.start.json"),
            ("ledger", "2-sham.input.json"),
            ("companion", "000000.2-sham.input.json"),
            ("companion", "000000.2-sham.trace.json"),
            ("companion", "000000.0-factual.input.json"),
            ("companion", "000000.0-factual.trace.json"),
        ]
    ):
        directory, companion = _roots(tmp_path / f"existing-{index}")
        monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
        monkeypatch.setattr(rec._arm, "run_arm", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no launch")))
        target = (directory if where == "ledger" else companion) / filename
        target.write_bytes(b"preexisting")
        with pytest.raises(OSError):
            if index >= 4:
                _record(directory, companion)
            else:
                _record(directory, companion, role="sham", action=_prediction_bytes(HOLD_PREDICTION))
        assert target.read_bytes() == b"preexisting"
        if where == "companion":
            assert _names(directory) == [] and _names(companion) == [filename]
        else:
            assert _names(directory) == [filename] and _names(companion) == []

    # Existing linklike path for this role is rejected before writing.
    directory, companion = _roots(tmp_path / "link-existing")
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    fake_path = directory / "0-factual.input.json"
    real_lstat = os.lstat

    def link_lstat(path: object, *args: object, **kwargs: object):
        if Path(path) == fake_path:
            return types.SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_file_attributes=0)
        return real_lstat(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(rec.os, "lstat", link_lstat)
        with pytest.raises(OSError):
            _record(directory, companion)
    assert _names(directory) == []


def test_mapping_gap_32_to_33_uses_ledger_index_names(tmp_path: Path, monkeypatch) -> None:
    directory, companion = _roots(tmp_path, 32)
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    _fake_executor(monkeypatch, _normal_behavior())
    outcome = _record(directory, companion, ledger_index=32, position=33, role="factual")
    assert outcome.position == 33
    start = _load(directory / "0-factual.start.json")
    assert start["ledger_index"] == 32 and start["primary_position"] == 33
    assert (companion / "000032.0-factual.trace.json").is_file()
    assert _names(directory) == sorted(_role_files("factual"))
    wrong = tmp_path / "wrong" / "ledger" / "evidence" / "000033"
    wrong.mkdir(parents=True)
    (tmp_path / "wrong" / "companion").mkdir()
    with pytest.raises(OSError):
        _record(wrong, tmp_path / "wrong" / "companion", ledger_index=32, position=33)


# ---------------------------------------------------------------------------
# Bounds, raw prefixes and metadata accounting
# ---------------------------------------------------------------------------


def test_exact_raw_caps_and_empty_streams_accepted(tmp_path: Path, monkeypatch) -> None:
    directory, companion = _roots(tmp_path / "max")
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    _fake_executor(
        monkeypatch,
        _normal_behavior(
            exchange_factory=lambda chosen: _exchange(
                len(chosen), stdout=b"s" * 4_000_000, stderr=b"e" * 65_536
            ),
            trace=b"t" * 2_000_000,
        ),
    )
    outcome = _record(directory, companion)
    assert outcome.role == "factual"
    assert (directory / "0-factual.stdout.bin").stat().st_size == 4_000_000
    assert (directory / "0-factual.stderr.bin").stat().st_size == 65_536
    assert (companion / "000000.0-factual.trace.json").stat().st_size == 2_000_000
    total = sum(path.stat().st_size for path in directory.iterdir())
    assert total <= rec.MAX_LEDGER_BYTES
    exchange = _load(directory / "0-factual.exchange.json")
    assert exchange["stdout_size"] == 4_000_000 and exchange["stderr_size"] == 65_536
    assert _load(directory / "0-factual.terminal.json")["status"] == "ok"

    directory2, companion2 = _roots(tmp_path / "empty")
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    _fake_executor(
        monkeypatch,
        _normal_behavior(
            exchange_factory=lambda chosen: _exchange(
                len(chosen), stdout=b"", stderr=b"", status="timeout",
                exit_code=None, input_bytes_sent=0, diagnostic="effective deadline reached"
            )
        ),
    )
    _record(directory2, companion2)
    assert (directory2 / "0-factual.stdout.bin").read_bytes() == b""
    assert (directory2 / "0-factual.stderr.bin").read_bytes() == b""
    exchange2 = _load(directory2 / "0-factual.exchange.json")
    assert exchange2["status"] == "timeout"
    assert exchange2["stdout_size"] == 0 and exchange2["stdout_sha256"] == _sha(b"")
    assert exchange2["stderr_size"] == 0 and exchange2["stderr_sha256"] == _sha(b"")


@pytest.mark.parametrize(
    ("case_name", "exchange_factory", "trace", "expected_ledger_names", "expected_companion_names"),
    [
        (
            "stdout_over",
            lambda chosen: _exchange(len(chosen), stdout=b"s" * 4_000_001),
            b"trace",
            ["0-factual.start.json", "0-factual.input.json"],
            [],
        ),
        (
            "stderr_over",
            lambda chosen: _exchange(len(chosen), stdout=b"x", stderr=b"e" * 65_537),
            b"trace",
            ["0-factual.start.json", "0-factual.input.json"],
            [],
        ),
        (
            "metadata_exchange_over",
            lambda chosen: _exchange(len(chosen), diagnostic="x" * 70_000),
            b"trace",
            ["0-factual.start.json", "0-factual.input.json"],
            [],
        ),
        (
            "trace_over",
            None,
            b"t" * 2_000_001,
            ["0-factual.start.json", "0-factual.input.json", "0-factual.stdout.bin", "0-factual.stderr.bin", "0-factual.exchange.json"],
            [],
        ),
    ],
    ids=["stdout_over", "stderr_over", "metadata_exchange_over", "trace_over"],
)
def test_over_bound_fails_before_stage_writes(
    tmp_path: Path,
    monkeypatch,
    case_name: str,
    exchange_factory,
    trace: bytes,
    expected_ledger_names: list[str],
    expected_companion_names: list[str],
) -> None:
    directory, companion = _roots(tmp_path / case_name)
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    _fake_executor(
        monkeypatch,
        _normal_behavior(
            exchange_factory=exchange_factory if exchange_factory is not None else (lambda chosen: _exchange(len(chosen))),
            trace=trace,
        ),
    )
    with pytest.raises(OSError):
        _record(directory, companion)
    assert _names(directory) == sorted(expected_ledger_names)
    assert _names(companion) == sorted(expected_companion_names)


def test_terminal_metadata_bound_rejected_before_write(tmp_path: Path, monkeypatch) -> None:
    directory, companion = _roots(tmp_path)
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    _fake_executor(
        monkeypatch,
        _normal_behavior(
            outcome_factory=lambda kwargs, chosen: _outcome(
                kwargs["position"], kwargs["role"], measurements={"blob": "x" * 70_000}
            )
        ),
    )
    with pytest.raises(OSError, match="metadata bound"):
        _record(directory, companion)
    assert _names(directory) == sorted(_role_files("factual")[:-1])
    assert _names(companion) == ["000000.0-factual.trace.json"]
    assert _load(directory / "0-factual.trace.json")["schema"] == rec.TRACE_SCHEMA


# ---------------------------------------------------------------------------
# Sink contract: wrong values, order, repetition and broken Exchange records
# ---------------------------------------------------------------------------


def test_sink_stage_order_value_and_type_faults_are_fatal(tmp_path: Path, monkeypatch) -> None:
    cases = [
        ("input_wrong_bytes", lambda kwargs, chosen: kwargs["sink"]("input", b"wrong")),
        ("input_bytearray", lambda kwargs, chosen: kwargs["sink"]("input", bytearray(chosen))),
        ("exchange_before_input", lambda kwargs, chosen: kwargs["sink"]("exchange", _exchange(len(chosen)))),
        ("trace_before_exchange", lambda kwargs, chosen: kwargs["sink"]("trace", b"x")),
        ("unknown_stage", lambda kwargs, chosen: kwargs["sink"]("other", b"x")),
        ("stage_type", lambda kwargs, chosen: kwargs["sink"](None, b"x")),
        ("exchange_type", lambda kwargs, chosen: [
            kwargs["sink"]("input", chosen),
            kwargs["sink"]("exchange", {"not": "exchange"}),
        ]),
        ("trace_type", lambda kwargs, chosen: [
            kwargs["sink"]("input", chosen),
            kwargs["sink"]("exchange", _exchange(len(chosen))),
            kwargs["sink"]("trace", bytearray(b"x")),
        ]),
        ("repeated_input", lambda kwargs, chosen: [
            kwargs["sink"]("input", chosen),
            kwargs["sink"]("input", chosen),
        ]),
    ]
    for index, (name, body) in enumerate(cases):
        directory, companion = _roots(tmp_path / name)
        monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
        called = _fake_executor(monkeypatch, lambda kwargs, chosen, _body=body: _body(kwargs, chosen))
        with pytest.raises(OSError):
            _record(directory, companion)
        assert len(called) == 1, name
        assert not (directory / "0-factual.terminal.json").exists(), name
        if name in ("input_wrong_bytes", "input_bytearray", "exchange_before_input", "trace_before_exchange", "unknown_stage", "stage_type"):
            assert _names(directory) == ["0-factual.start.json"], name
        elif name == "exchange_type":
            assert _names(directory) == ["0-factual.input.json", "0-factual.start.json"], name
        else:
            assert "0-factual.terminal.json" not in _names(directory), name


@pytest.mark.parametrize(
    "overrides",
    [
        {"status": "weird"},
        {"stdout": bytearray(b"x")},
        {"stderr": "text"},
        {"stdout_overflow": 1},
        {"stderr_overflow": None},
        {"input_bytes_sent": True},
        {"input_bytes_sent": -1},
        {"input_bytes_sent": 999_999},
        {"exit_code": True},
        {"exit_code": "0"},
        {"elapsed": 1},
        {"elapsed": float("nan")},
        {"elapsed": -0.1},
        {"diagnostic": 5},
    ],
)
def test_broken_exchange_record_is_fatal_before_raw_or_exchange_writes(
    tmp_path: Path, monkeypatch, overrides: dict
) -> None:
    directory, companion = _roots(tmp_path)
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    _fake_executor(
        monkeypatch,
        _normal_behavior(
            exchange_factory=lambda chosen: _exchange(len(chosen), **overrides)
        ),
    )
    with pytest.raises(OSError):
        _record(directory, companion)
    assert _names(directory) == ["0-factual.input.json", "0-factual.start.json"]
    assert _names(companion) == []


def test_missing_sink_stages_on_successful_return_are_fatal(tmp_path: Path, monkeypatch) -> None:
    directory, companion = _roots(tmp_path)
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))

    def only_input(kwargs: dict, chosen: bytes) -> arm.ArmOutcome:
        assert kwargs["sink"]("input", chosen) is None
        return _outcome(kwargs["position"], kwargs["role"])

    _fake_executor(monkeypatch, only_input)
    with pytest.raises(OSError, match="sink stage"):
        _record(directory, companion)
    assert _names(directory) == ["0-factual.input.json", "0-factual.start.json"]
    assert _names(companion) == []


# ---------------------------------------------------------------------------
# Local ArmFailure records and fatal propagation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "stage", "detail", "emit", "prior_stage"),
    [
        ("reconstruction", "xml", "fresh WORLD XML differs from snapshot", 0, "start"),
        ("transport_response", "response", "invalid reply framing", 2, "exchange"),
        ("decision", "decision", "decision disagrees with fresh facts", 2, "exchange"),
        ("solver", "motion", "synthetic solver failure", 2, "exchange"),
        ("trace", "comparison", "trace metadata mismatch", 3, "trace"),
        ("solver", "trace", "synthetic missing arrays", 2, "exchange"),
    ],
)
def test_local_failure_records_terminal_and_reraises_same_exception(
    tmp_path: Path,
    monkeypatch,
    kind: str,
    stage: str,
    detail: str,
    emit: int,
    prior_stage: str,
) -> None:
    directory, companion = _roots(tmp_path)
    clock = Clock(1000.0)
    monkeypatch.setattr(rec, "_monotonic", clock)
    failure = arm.ArmFailure(kind, stage, detail)

    def behavior(kwargs: dict, chosen: bytes) -> arm.ArmOutcome:
        sink = kwargs["sink"]
        if emit >= 1:
            assert sink("input", chosen) is None
        if emit >= 2:
            assert sink("exchange", _exchange(len(chosen))) is None
        if emit >= 3:
            assert sink("trace", b"trace") is None
        raise failure

    _fake_executor(monkeypatch, behavior)
    role = "correction"
    with pytest.raises(arm.ArmFailure) as caught:
        _record(directory, companion, role=role, action=_prediction_bytes(HOLD_PREDICTION))
    assert caught.value is failure
    terminal = _load(directory / "3-correction.terminal.json")
    assert terminal["status"] == "failed"
    assert terminal["role"] == role
    assert terminal["prior_stage"] == prior_stage
    prefix = _prefix(role)
    prior_name = {
        "start": "start.json",
        "input": "input.json",
        "exchange": "exchange.json",
        "trace": "trace.json",
    }[prior_stage]
    assert terminal["prior_sha256"] == _sha((directory / f"{prefix}.{prior_name}").read_bytes())
    assert terminal["command"] is None
    assert terminal["measurements"] is None
    assert terminal["max_abs_x_diff"] is None
    assert terminal["max_abs_normal_diff"] is None
    assert terminal["max_abs_other_diff"] is None
    assert terminal["failure_kind"] == kind
    assert terminal["failure_stage"] == stage
    assert terminal["failure_detail"] == failure.detail
    assert UTC_RE.fullmatch(terminal["completed_utc"])
    assert terminal["completed_monotonic"] == 1000.0
    expected_count = {0: 1, 1: 2, 2: 5, 3: 6}[emit]
    expected_files = _role_files(role)[:expected_count]
    assert _names(directory) == sorted([*expected_files, f"{prefix}.terminal.json"])


@pytest.mark.parametrize(
    ("target", "ledger_expected", "companion_expected", "executor_called"),
    [
        ("3-correction.start.json", ["start"], [], False),
        ("000000.3-correction.input.json", ["start"], ["input"], True),
        ("3-correction.input.json", ["start", "input"], ["input"], True),
        ("3-correction.stdout.bin", ["start", "input", "stdout"], ["input"], True),
        ("3-correction.stderr.bin", ["start", "input", "stdout", "stderr"], ["input"], True),
        ("3-correction.exchange.json", ["start", "input", "stdout", "stderr", "exchange"], ["input"], True),
        ("000000.3-correction.trace.json", ["start", "input", "stdout", "stderr", "exchange"], ["input", "trace"], True),
        ("3-correction.trace.json", ["start", "input", "stdout", "stderr", "exchange", "trace"], ["input", "trace"], True),
        ("3-correction.terminal.json", ["start", "input", "stdout", "stderr", "exchange", "trace", "terminal"], ["input", "trace"], True),
    ],
)
def test_fsync_failure_at_every_file_is_fatal_and_preserves_prefix(
    tmp_path: Path,
    monkeypatch,
    target: str,
    ledger_expected: list[str],
    companion_expected: list[str],
    executor_called: bool,
) -> None:
    directory, companion = _roots(tmp_path)
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    role = "correction"
    prefix = _prefix(role)
    fd_names: dict[int, str] = {}
    real_open = os.open
    real_fsync = os.fsync
    injected = OSError(f"injected fsync failure for {target}")

    def tracked_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
        fd = real_open(path, flags, *args, **kwargs)
        fd_names[fd] = Path(path).name
        return fd

    def failing_fsync(fd: int) -> None:
        if fd_names.get(fd) == target:
            raise injected
        real_fsync(fd)

    calls = _fake_executor(
        monkeypatch,
        _normal_behavior(
            exchange_factory=lambda chosen: _exchange(len(chosen), stdout=b"s", stderr=b"e"),
            trace=b"trace",
        ),
    )
    ledger_names = {
        "start": f"{prefix}.start.json",
        "input": f"{prefix}.input.json",
        "stdout": f"{prefix}.stdout.bin",
        "stderr": f"{prefix}.stderr.bin",
        "exchange": f"{prefix}.exchange.json",
        "trace": f"{prefix}.trace.json",
        "terminal": f"{prefix}.terminal.json",
    }
    companion_names = {
        "input": f"000000.{prefix}.input.json",
        "trace": f"000000.{prefix}.trace.json",
    }
    with monkeypatch.context() as mp:
        mp.setattr(rec._blind.os, "open", tracked_open)
        mp.setattr(rec._blind.os, "fsync", failing_fsync)
        with pytest.raises(OSError) as caught:
            _record(directory, companion, role=role, action=_prediction_bytes(HOLD_PREDICTION))
    assert caught.value is injected
    assert _names(directory) == sorted(ledger_names[item] for item in ledger_expected)
    assert _names(companion) == sorted(companion_names[item] for item in companion_expected)
    assert (len(calls) == 1) is executor_called
    if target == f"{prefix}.start.json":
        assert _names(companion) == []


def test_interrupted_companion_write_and_between_companion_reference_failures(
    tmp_path: Path, monkeypatch
) -> None:
    role = "correction"
    prefix = _prefix(role)
    comp_input = f"000000.{prefix}.input.json"
    comp_trace = f"000000.{prefix}.trace.json"
    chosen = _prediction_bytes(HOLD_PREDICTION)

    # Partial companion input write: retains partial bytes, no ledger input or later files.
    directory, companion = _roots(tmp_path / "partial-input")
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    calls = _fake_executor(monkeypatch, _normal_behavior())
    real_open = os.open
    real_write = os.write
    fd_names: dict[int, str] = {}
    injected = OSError("injected interrupted companion input")

    def tracking_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
        fd = real_open(path, flags, *args, **kwargs)
        fd_names[fd] = Path(path).name
        return fd

    stage = {"done": False}

    def partial_write(fd: int, data: object) -> int:
        if fd_names.get(fd) == comp_input and not stage["done"]:
            stage["done"] = True
            view = bytes(data)[:5]
            real_write(fd, view)
            raise injected
        return real_write(fd, data)

    with monkeypatch.context() as mp:
        mp.setattr(rec._blind.os, "open", tracking_open)
        mp.setattr(rec._blind.os, "write", partial_write)
        with pytest.raises(OSError) as caught:
            _record(directory, companion, role=role, action=chosen)
    assert caught.value is injected
    assert _names(directory) == [f"{prefix}.start.json"]
    assert _names(companion) == [comp_input]
    assert (companion / comp_input).read_bytes() == chosen[:5]

    # Failure opening ledger input after complete companion input.
    directory, companion = _roots(tmp_path / "between-input")
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    _fake_executor(monkeypatch, _normal_behavior())
    injected2 = PermissionError("injected ledger input open failure")
    ledger_input = f"{prefix}.input.json"

    def failing_ledger_input_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
        if Path(path).name == ledger_input:
            raise injected2
        return real_open(path, flags, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(rec._blind.os, "open", failing_ledger_input_open)
        with pytest.raises(PermissionError) as caught2:
            _record(directory, companion, role=role, action=chosen)
    assert caught2.value is injected2
    assert _names(directory) == [f"{prefix}.start.json"]
    assert (companion / comp_input).read_bytes() == chosen

    # Failure opening ledger trace after complete companion trace.
    directory, companion = _roots(tmp_path / "between-trace")
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    _fake_executor(monkeypatch, _normal_behavior(trace=b"trace-bytes"))
    injected3 = PermissionError("injected ledger trace open failure")
    ledger_trace = f"{prefix}.trace.json"

    def failing_ledger_trace_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
        if Path(path).name == ledger_trace:
            raise injected3
        return real_open(path, flags, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(rec._blind.os, "open", failing_ledger_trace_open)
        with pytest.raises(PermissionError) as caught3:
            _record(directory, companion, role=role, action=chosen)
    assert caught3.value is injected3
    assert _names(directory) == sorted(
        [f"{prefix}.start.json", f"{prefix}.input.json", f"{prefix}.stdout.bin", f"{prefix}.stderr.bin", f"{prefix}.exchange.json"]
    )
    assert (companion / comp_input).read_bytes() == chosen
    assert (companion / comp_trace).read_bytes() == b"trace-bytes"

    # Retry is refused and preserves the unreferenced companion file.
    before = (companion / comp_trace).read_bytes()
    with pytest.raises(OSError):
        _record(directory, companion, role=role, action=chosen)
    assert (companion / comp_trace).read_bytes() == before


@pytest.mark.parametrize(
    "exception_type",
    [PermissionError, MemoryError, KeyboardInterrupt, ledger.LedgerCapacityError],
)
def test_fatal_exceptions_preserved_identity_and_no_local_terminal(
    tmp_path: Path, monkeypatch, exception_type: type[BaseException]
) -> None:
    directory, companion = _roots(tmp_path)
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    injected = exception_type("synthetic fatal")

    def behavior(kwargs: dict, chosen: bytes) -> arm.ArmOutcome:
        assert kwargs["sink"]("input", chosen) is None
        raise injected

    _fake_executor(monkeypatch, behavior)
    with pytest.raises(exception_type) as caught:
        _record(directory, companion)
    assert caught.value is injected
    assert _names(directory) == ["0-factual.input.json", "0-factual.start.json"]
    assert _names(companion) == []
    assert _names(directory) != sorted(_role_files("factual"))


@pytest.mark.parametrize(
    "exception_factory",
    [
        lambda: RuntimeError("unexpected runtime"),
        lambda: ValueError("unexpected value"),
        lambda: arm.ArmIntegrityError("synthetic integrity fault"),
        lambda: TypeError("synthetic bad api"),
    ],
)
def test_unexpected_errors_chain_into_bounded_fatal_oserror(
    tmp_path: Path, monkeypatch, exception_factory
) -> None:
    directory, companion = _roots(tmp_path)
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    injected = exception_factory()
    injected.args = ("marker " + "z" * 5000,)

    def behavior(kwargs: dict, chosen: bytes) -> arm.ArmOutcome:
        assert kwargs["sink"]("input", chosen) is None
        raise injected

    _fake_executor(monkeypatch, behavior)
    with pytest.raises(OSError) as caught:
        _record(directory, companion)
    assert caught.value.__cause__ is injected
    assert len(str(caught.value)) <= 300
    assert _names(directory) == ["0-factual.input.json", "0-factual.start.json"]
    assert not (directory / "0-factual.terminal.json").exists()


def test_capacity_and_memory_faults_at_storage_boundary_are_fatal(
    tmp_path: Path, monkeypatch
) -> None:
    cases = [
        ("capacity-start", ledger.LedgerCapacityError("injected capacity full")),
        ("memory-start", MemoryError("injected memory")),
        ("permission-start", PermissionError("injected permission")),
    ]
    for name, injected in cases:
        directory, companion = _roots(tmp_path / name)
        monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
        called: list[object] = []
        monkeypatch.setattr(rec._arm, "run_arm", lambda *a, **k: called.append(1))

        def failing_write(path: Path, data: bytes, _exc=injected):
            raise _exc

        with monkeypatch.context() as mp:
            mp.setattr(rec._blind, "_write_exclusive", failing_write)
            with pytest.raises(type(injected)) as caught:
                _record(directory, companion)
        assert caught.value is injected
        assert called == []
        assert _names(directory) == [] and _names(companion) == []


# ---------------------------------------------------------------------------
# Deadline expiry, terminal persistence races and non-reuse
# ---------------------------------------------------------------------------


def test_deadline_expiry_before_start_and_effective_cutoff_cap(
    tmp_path: Path, monkeypatch
) -> None:
    directory, companion = _roots(tmp_path / "expired")
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    called: list[object] = []
    monkeypatch.setattr(rec._arm, "run_arm", lambda *a, **k: called.append(1))
    with pytest.raises(OSError, match="before start"):
        _record(directory, companion, deadline=999.0)
    with pytest.raises(OSError, match="before start"):
        _record(directory, companion, deadline=1000.0)
    assert called == [] and _names(directory) == [] and _names(companion) == []

    for index, (deadline_value, expected) in enumerate(
        [(5000.0, 1300.0), (1200, 1200.0)]
    ):
        directory, companion = _roots(tmp_path / f"cap-{index}")
        monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
        calls = _fake_executor(monkeypatch, _normal_behavior())
        _record(directory, companion, deadline=deadline_value)
        assert calls[0]["kwargs"]["deadline"] == expected
        start = _load(directory / "0-factual.start.json")
        assert start["effective_deadline"] == expected
        assert start["monotonic_start"] == 1000.0


def test_deadline_expires_after_start_before_executor(tmp_path: Path, monkeypatch) -> None:
    directory, companion = _roots(tmp_path)
    clock = Clock(1000.0)
    monkeypatch.setattr(rec, "_monotonic", clock)
    called: list[object] = []
    monkeypatch.setattr(rec._arm, "run_arm", lambda *a, **k: called.append(1))
    real_write = rec._blind._write_exclusive

    def advancing_write(path: Path, data: bytes):
        real_write(path, data)
        if path.name == "0-factual.start.json":
            clock.now = 1001.0

    with monkeypatch.context() as mp:
        mp.setattr(rec._blind, "_write_exclusive", advancing_write)
        with pytest.raises(OSError, match="after start"):
            _record(directory, companion, deadline=1000.5)
    assert called == []
    assert _names(directory) == ["0-factual.start.json"]


@pytest.mark.parametrize("mode", ["return", "failure", "deadline_failure"])
def test_deadline_expiry_on_executor_return_or_failure_is_global_timeout(
    tmp_path: Path, monkeypatch, mode: str
) -> None:
    directory, companion = _roots(tmp_path)
    clock = Clock(1000.0)
    monkeypatch.setattr(rec, "_monotonic", clock)
    failure = arm.ArmFailure("solver", "motion", "synthetic failure")

    def behavior(kwargs: dict, chosen: bytes) -> arm.ArmOutcome:
        sink = kwargs["sink"]
        assert sink("input", chosen) is None
        assert sink("exchange", _exchange(len(chosen))) is None
        if mode == "failure":
            clock.now = 1100.0
            raise failure
        if mode == "deadline_failure":
            assert sink("trace", b"trace") is None
            clock.now = 1100.0
            raise arm.ArmFailure("deadline", "completion", "caller arm deadline reached")
        clock.now = 1100.0
        return _outcome(kwargs["position"], kwargs["role"])

    _fake_executor(monkeypatch, behavior)
    with pytest.raises(OSError, match="timeout"):
        _record(directory, companion, deadline=1050.0)
    assert not (directory / "0-factual.terminal.json").exists()
    names = _names(directory)
    assert "0-factual.start.json" in names and "0-factual.exchange.json" in names
    if mode == "deadline_failure":
        assert "0-factual.trace.json" in names
        assert _names(companion) == ["000000.0-factual.trace.json"]


def test_deadline_races_before_and_during_terminal_persistence(
    tmp_path: Path, monkeypatch
) -> None:
    # Success: clock advances before terminal persistence -> no terminal, fatal timeout.
    directory, companion = _roots(tmp_path / "success-before")
    clock = Clock(1000.0)
    monkeypatch.setattr(rec, "_monotonic", clock)
    _fake_executor(monkeypatch, _normal_behavior())
    real_now = rec._ledger._now

    def advancing_terminal_utc() -> str:
        calls["n"] += 1
        if calls["n"] >= 2:
            clock.now = 1100.0
        return real_now()

    calls = {"n": 0}
    with monkeypatch.context() as mp:
        mp.setattr(rec._ledger, "_now", advancing_terminal_utc)
        with pytest.raises(OSError, match="timeout"):
            _record(directory, companion, deadline=1050.0)
    assert "0-factual.terminal.json" not in _names(directory)
    assert _names(directory) == sorted(_role_files("factual")[:-1])

    # Success: clock advances during terminal write -> terminal exists but fatal timeout.
    directory, companion = _roots(tmp_path / "success-during")
    clock = Clock(1000.0)
    monkeypatch.setattr(rec, "_monotonic", clock)
    _fake_executor(monkeypatch, _normal_behavior())
    real_write = rec._blind._write_exclusive

    def advancing_terminal_write(path: Path, data: bytes):
        real_write(path, data)
        if path.name == "0-factual.terminal.json":
            clock.now = 1100.0

    with monkeypatch.context() as mp:
        mp.setattr(rec._blind, "_write_exclusive", advancing_terminal_write)
        with pytest.raises(OSError, match="during terminal persistence"):
            _record(directory, companion, deadline=1050.0)
    assert _names(directory) == sorted(_role_files("factual"))
    assert _load(directory / "0-factual.terminal.json")["status"] == "ok"

    # Failure: clock advances before terminal persistence -> no terminal, timeout not ArmFailure.
    directory, companion = _roots(tmp_path / "failure-before")
    clock = Clock(1000.0)
    monkeypatch.setattr(rec, "_monotonic", clock)
    failure = arm.ArmFailure("trace", "comparison", "mismatch")

    def behavior(kwargs: dict, chosen: bytes) -> arm.ArmOutcome:
        sink = kwargs["sink"]
        assert sink("input", chosen) is None
        assert sink("exchange", _exchange(len(chosen))) is None
        assert sink("trace", b"trace") is None
        return (_ for _ in ()).throw(failure)

    _fake_executor(monkeypatch, behavior)
    calls = {"n": 0}
    with monkeypatch.context() as mp:
        mp.setattr(rec._ledger, "_now", advancing_terminal_utc)
        with pytest.raises(OSError, match="timeout"):
            _record(directory, companion, deadline=1050.0)
    assert "0-factual.terminal.json" not in _names(directory)
    assert _names(directory) == sorted(_role_files("factual")[:-1])

    # Failure: clock advances during terminal write -> failed terminal exists, timeout raised.
    directory, companion = _roots(tmp_path / "failure-during")
    clock = Clock(1000.0)
    monkeypatch.setattr(rec, "_monotonic", clock)
    _fake_executor(monkeypatch, behavior)
    with monkeypatch.context() as mp:
        mp.setattr(rec._blind, "_write_exclusive", advancing_terminal_write)
        with pytest.raises(OSError, match="during terminal persistence") as caught:
            _record(directory, companion, deadline=1050.0)
    assert caught.value is not failure
    assert _load(directory / "0-factual.terminal.json")["status"] == "failed"


def test_non_reuse_after_timeout_or_fault_preserves_bytes(tmp_path: Path, monkeypatch) -> None:
    directory, companion = _roots(tmp_path)
    clock = Clock(1000.0)
    monkeypatch.setattr(rec, "_monotonic", clock)

    def late(kwargs: dict, chosen: bytes) -> arm.ArmOutcome:
        sink = kwargs["sink"]
        assert sink("input", chosen) is None
        assert sink("exchange", _exchange(len(chosen))) is None
        clock.now = 1100.0
        return _outcome(kwargs["position"], kwargs["role"])

    calls = _fake_executor(monkeypatch, late)
    with pytest.raises(OSError, match="timeout"):
        _record(directory, companion, deadline=1050.0)
    before_dir = {path.name: path.read_bytes() for path in directory.iterdir()}
    before_comp = {path.name: path.read_bytes() for path in companion.iterdir()}
    with pytest.raises(OSError):
        _record(directory, companion, deadline=1050.0)
    assert len(calls) == 1
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == before_dir
    assert {path.name: path.read_bytes() for path in companion.iterdir()} == before_comp


# ---------------------------------------------------------------------------
# Real 0028 integration and controlled doubles for local/global faults
# ---------------------------------------------------------------------------


def _real_prediction(name: str) -> dict:
    return GO_PREDICTION if name == "go" else HOLD_PREDICTION


@functools.lru_cache(maxsize=None)
def _real_snapshot(name: str = "go") -> snapshot_module.PreActionSnapshot:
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
        action_stdin_json=_prediction_bytes(_real_prediction(name)),
    )


def _decision_bytes(snapshot: snapshot_module.PreActionSnapshot, evidence: dict) -> bytes:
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
        "utc": UTC,
        "stage_timings_ms": dict(TIMINGS),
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
def _real_expected(name: str = "go") -> snapshot_module.ExpectedEvidence:
    snapshot = _real_snapshot(name)
    clean, _canonical = edits._validate_original(snapshot.action_stdin_json)
    evidence = controller.decide(clean)
    return snapshot_module.ExpectedEvidence(
        decision_json=_decision_bytes(snapshot, evidence),
        trace_json=_real_trace_bytes(evidence["decision"] == "GO"),
    )


def _controller_reply(action_bytes: bytes) -> bytes:
    clean, _canonical = edits._validate_original(action_bytes)
    evidence = controller.decide(clean)
    return (
        json.dumps(
            evidence,
            allow_nan=False,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        + b"\n"
    )


def _recording_world(monkeypatch, *, execute_failure: BaseException | None = None):
    base = world_module.World
    instances: list = []

    class RecordingWorld(base):
        def __init__(self, case):
            super().__init__(case)
            self.observe_calls = 0
            self.execute_calls: list[bool] = []
            instances.append(self)

        def observe(self):
            self.observe_calls += 1
            return super().observe()

        def execute(self, *, go):
            self.execute_calls.append(go)
            if execute_failure is not None:
                raise execute_failure
            return super().execute(go=go)

    monkeypatch.setattr(rec._arm, "World", RecordingWorld)
    return instances


def test_real_0028_integration_factual_go(tmp_path: Path, monkeypatch) -> None:
    directory, companion = _roots(tmp_path, REAL_POSITION)
    snapshot = _real_snapshot("go")
    expected = _real_expected("go")
    deadline = time.monotonic() + 120.0
    constructed: list[object] = []
    base_world = world_module.World

    class CheckedWorld(base_world):
        def __init__(self, case):
            assert (directory / "0-factual.start.json").is_file()
            super().__init__(case)
            constructed.append(self)

    monkeypatch.setattr(rec._arm, "World", CheckedWorld)
    exchange_calls: list[tuple[object, object, object]] = []
    real_exchange = transport.exchange

    def spy_exchange(kind, payload, *, deadline):
        exchange_calls.append((kind, payload, deadline))
        return real_exchange(kind, payload, deadline=deadline)

    monkeypatch.setattr(transport, "exchange", spy_exchange)
    outcome = rec.record_arm(
        directory=directory,
        companion_root=companion,
        ledger_index=REAL_POSITION,
        position=REAL_POSITION,
        bundle_sha256=BUNDLE_SHA,
        snapshot=snapshot,
        role="factual",
        deadline=deadline,
        expected_evidence=expected,
    )
    assert type(outcome) is arm.ArmOutcome
    assert outcome.position == REAL_POSITION
    assert outcome.role == "factual"
    assert outcome.command == "GO"
    prefix = "0-factual"
    assert _names(directory) == sorted(_role_files("factual"))
    assert _names(companion) == [f"{REAL_POSITION:06d}.{prefix}.trace.json"]
    start = _load(directory / f"{prefix}.start.json")
    inp = _load(directory / f"{prefix}.input.json")
    exchange = _load(directory / f"{prefix}.exchange.json")
    trace = _load(directory / f"{prefix}.trace.json")
    terminal = _load(directory / f"{prefix}.terminal.json")
    assert start["ledger_index"] == REAL_POSITION and start["primary_position"] == REAL_POSITION
    assert start["snapshot_id"] == _independent_snapshot_id(snapshot)
    assert start["input_sha256"] == _sha(snapshot.action_stdin_json)
    assert inp["source"] == "snapshot" and inp["companion_basename"] is None
    assert inp["start_sha256"] == _sha((directory / f"{prefix}.start.json").read_bytes())
    raw_stdout = (directory / f"{prefix}.stdout.bin").read_bytes()
    raw_stderr = (directory / f"{prefix}.stderr.bin").read_bytes()
    assert raw_stderr == b""
    assert exchange["status"] == "ok" and exchange["exit_code"] == 0
    assert exchange["stdout_size"] == len(raw_stdout)
    assert exchange["stdout_sha256"] == _sha(raw_stdout)
    assert exchange["input_sha256"] == _sha((directory / f"{prefix}.input.json").read_bytes())
    reply = json.loads(raw_stdout.decode("utf-8"))
    assert reply["decision"] == "GO"
    comp_trace_name = f"{REAL_POSITION:06d}.{prefix}.trace.json"
    trace_bytes = (companion / comp_trace_name).read_bytes()
    assert trace["companion_basename"] == comp_trace_name
    assert trace["trace_size"] == len(trace_bytes)
    assert trace["trace_sha256"] == _sha(trace_bytes)
    assert trace["exchange_sha256"] == _sha((directory / f"{prefix}.exchange.json").read_bytes())
    assert terminal["status"] == "ok" and terminal["prior_stage"] == "trace"
    assert terminal["prior_sha256"] == _sha((directory / f"{prefix}.trace.json").read_bytes())
    assert terminal["command"] == outcome.command
    assert terminal["measurements"] == outcome.measurements
    assert terminal["max_abs_x_diff"] == outcome.max_abs_x_diff == 0.0
    assert terminal["max_abs_normal_diff"] == outcome.max_abs_normal_diff == 0.0
    assert terminal["max_abs_other_diff"] == outcome.max_abs_other_diff == 0.0
    assert outcome.measurements["success"] is True
    assert len(trace_bytes) <= rec.MAX_TRACE_BYTES
    assert len(constructed) == 1
    assert len(exchange_calls) == 1
    assert exchange_calls[0][0] == "action"
    assert exchange_calls[0][1] == snapshot.action_stdin_json
    assert exchange_calls[0][2] == deadline


def test_real_0028_local_reconstruction_response_solver_trace_timeout_failures(
    tmp_path: Path, monkeypatch
) -> None:
    snapshot = _real_snapshot("go")
    expected = _real_expected("go")
    deadline = time.monotonic() + 120.0

    # Reconstruction mismatch: start + failed terminal, no exchange launch.
    directory, companion = _roots(tmp_path / "recon", REAL_POSITION)
    instances = _recording_world(monkeypatch)
    exchange_calls: list[object] = []
    monkeypatch.setattr(
        transport, "exchange", lambda *a, **k: exchange_calls.append((a, k))
    )
    bad_snapshot = dataclasses.replace(snapshot, world_xml=b"<mujoco>wrong</mujoco>")
    with pytest.raises(arm.ArmFailure) as caught:
        rec.record_arm(
            directory=directory,
            companion_root=companion,
            ledger_index=REAL_POSITION,
            position=REAL_POSITION,
            bundle_sha256=BUNDLE_SHA,
            snapshot=bad_snapshot,
            role="factual",
            deadline=deadline,
            expected_evidence=expected,
        )
    assert caught.value.kind == "reconstruction" and caught.value.stage == "xml"
    assert exchange_calls == []
    assert _names(directory) == ["0-factual.start.json", "0-factual.terminal.json"]
    assert _names(companion) == []
    terminal = _load(directory / "0-factual.terminal.json")
    assert terminal["status"] == "failed" and terminal["prior_stage"] == "start"
    assert terminal["failure_kind"] == "reconstruction"
    assert len(instances) == 1 and instances[0].execute_calls == []

    # Invalid response: input + raw exchange preserved, no motion.
    directory, companion = _roots(tmp_path / "response", REAL_POSITION)
    instances = _recording_world(monkeypatch)
    derived = _prediction_bytes(HOLD_PREDICTION)
    exchange_calls.clear()

    def bad_reply(kind, payload, *, deadline):
        exchange_calls.append((kind, payload, deadline))
        return _exchange(len(payload), stdout=b"not json\n")

    monkeypatch.setattr(transport, "exchange", bad_reply)
    with pytest.raises(arm.ArmFailure) as caught:
        _record(
            directory,
            companion,
            ledger_index=REAL_POSITION,
            position=REAL_POSITION,
            role="correction",
            snapshot=snapshot,
            expected=None,
            action=derived,
            deadline=deadline,
        )
    assert caught.value.kind == "transport_response" and caught.value.stage == "response"
    assert len(exchange_calls) == 1 and exchange_calls[0][0] == "action"
    assert exchange_calls[0][1] == derived
    assert len(instances) == 1 and instances[0].execute_calls == []
    assert _names(directory) == sorted(
        ["3-correction.start.json", "3-correction.input.json", "3-correction.stdout.bin", "3-correction.stderr.bin", "3-correction.exchange.json", "3-correction.terminal.json"]
    )
    assert _names(companion) == ["000016.3-correction.input.json"]
    terminal = _load(directory / "3-correction.terminal.json")
    assert terminal["status"] == "failed" and terminal["prior_stage"] == "exchange"
    assert terminal["failure_kind"] == "transport_response"

    # Solver failure: input + exchange preserved, no trace, execute called once.
    directory, companion = _roots(tmp_path / "solver", REAL_POSITION)
    instances = _recording_world(monkeypatch, execute_failure=RuntimeError("synthetic solver failure"))
    monkeypatch.setattr(
        transport,
        "exchange",
        lambda kind, payload, *, deadline: _exchange(
            len(payload), stdout=_controller_reply(payload)
        ),
    )
    with pytest.raises(arm.ArmFailure) as caught:
        _record(
            directory,
            companion,
            ledger_index=REAL_POSITION,
            position=REAL_POSITION,
            role="correction",
            snapshot=snapshot,
            expected=None,
            action=derived,
            deadline=deadline,
        )
    assert caught.value.kind == "solver" and caught.value.stage == "motion"
    assert len(instances) == 1 and instances[0].execute_calls == [False]
    assert _names(directory) == sorted(
        ["3-correction.start.json", "3-correction.input.json", "3-correction.stdout.bin", "3-correction.stderr.bin", "3-correction.exchange.json", "3-correction.terminal.json"]
    )
    assert "000016.3-correction.trace.json" not in _names(companion)
    terminal = _load(directory / "3-correction.terminal.json")
    assert terminal["status"] == "failed" and terminal["prior_stage"] == "exchange"
    assert terminal["failure_kind"] == "solver" and terminal["failure_stage"] == "motion"

    # Trace mismatch: motion occurred, raw exchange and complete trace retained.
    directory, companion = _roots(tmp_path / "trace", REAL_POSITION)
    instances = _recording_world(monkeypatch)
    monkeypatch.setattr(
        transport,
        "exchange",
        lambda kind, payload, *, deadline: _exchange(
            len(payload), stdout=_controller_reply(payload)
        ),
    )
    wrong_trace = snapshot_module.ExpectedEvidence(
        decision_json=expected.decision_json, trace_json=_real_trace_bytes(False)
    )
    with pytest.raises(arm.ArmFailure) as caught:
        rec.record_arm(
            directory=directory,
            companion_root=companion,
            ledger_index=REAL_POSITION,
            position=REAL_POSITION,
            bundle_sha256=BUNDLE_SHA,
            snapshot=snapshot,
            role="factual",
            deadline=deadline,
            expected_evidence=wrong_trace,
        )
    assert caught.value.kind == "trace" and caught.value.stage == "comparison"
    assert len(instances) == 1 and instances[0].execute_calls == [True]
    assert _names(directory) == sorted(_role_files("factual"))
    assert _names(companion) == ["000016.0-factual.trace.json"]
    terminal = _load(directory / "0-factual.terminal.json")
    assert terminal["status"] == "failed" and terminal["prior_stage"] == "trace"
    assert terminal["failure_kind"] == "trace" and terminal["failure_stage"] == "comparison"
    trace_ref = _load(directory / "0-factual.trace.json")
    trace_bytes = (companion / "000016.0-factual.trace.json").read_bytes()
    assert trace_ref["trace_size"] == len(trace_bytes)
    assert trace_ref["trace_sha256"] == _sha(trace_bytes)

    # Worker timeout exchange: empty raw prefix files retained, no motion.
    directory, companion = _roots(tmp_path / "timeout", REAL_POSITION)
    instances = _recording_world(monkeypatch)
    monkeypatch.setattr(
        transport,
        "exchange",
        lambda kind, payload, *, deadline: _exchange(
            len(payload),
            stdout=b"",
            stderr=b"",
            status="timeout",
            exit_code=None,
            input_bytes_sent=0,
            elapsed=0.1,
            diagnostic="effective deadline reached",
        ),
    )
    with pytest.raises(arm.ArmFailure) as caught:
        _record(
            directory,
            companion,
            ledger_index=REAL_POSITION,
            position=REAL_POSITION,
            role="correction",
            snapshot=snapshot,
            expected=None,
            action=derived,
            deadline=deadline,
        )
    assert caught.value.kind == "transport_response" and caught.value.stage == "response"
    assert len(instances) == 1 and instances[0].execute_calls == []
    assert (directory / "3-correction.stdout.bin").read_bytes() == b""
    assert (directory / "3-correction.stderr.bin").read_bytes() == b""
    exchange = _load(directory / "3-correction.exchange.json")
    assert exchange["status"] == "timeout" and exchange["stdout_size"] == 0
    assert exchange["stderr_size"] == 0 and exchange["diagnostic"] == "effective deadline reached"
    terminal = _load(directory / "3-correction.terminal.json")
    assert terminal["status"] == "failed" and terminal["prior_stage"] == "exchange"
    assert terminal["failure_kind"] == "transport_response"


def test_real_0028_deadline_armfailure_becomes_global_timeout(tmp_path: Path, monkeypatch) -> None:
    directory, companion = _roots(tmp_path, REAL_POSITION)
    clock = Clock(1000.0)
    monkeypatch.setattr(rec, "_monotonic", clock)
    monkeypatch.setattr(arm, "_monotonic", clock)
    snapshot = _real_snapshot("go")
    expected = _real_expected("go")

    def late_exchange(kind, payload, *, deadline):
        assert kind == "action" and payload == snapshot.action_stdin_json
        assert deadline == 1005.0
        clock.now = 1010.0
        return _exchange(len(payload), stdout=_controller_reply(payload))

    monkeypatch.setattr(transport, "exchange", late_exchange)
    with pytest.raises(OSError, match="timeout") as caught:
        rec.record_arm(
            directory=directory,
            companion_root=companion,
            ledger_index=REAL_POSITION,
            position=REAL_POSITION,
            bundle_sha256=BUNDLE_SHA,
            snapshot=snapshot,
            role="factual",
            deadline=1005.0,
            expected_evidence=expected,
        )
    assert not (directory / "0-factual.terminal.json").exists()
    assert _names(directory) == sorted(
        ["0-factual.start.json", "0-factual.input.json", "0-factual.stdout.bin", "0-factual.stderr.bin", "0-factual.exchange.json"]
    )
    assert _names(companion) == []
    exchange = _load(directory / "0-factual.exchange.json")
    assert exchange["received_monotonic"] == 1010.0


def test_disposable_ledger_run_seals_complete_arm(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "ledger-run"
    companion = tmp_path / "companion-run"
    companion.mkdir()
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    _fake_executor(
        monkeypatch,
        _normal_behavior(
            exchange_factory=lambda chosen: _exchange(len(chosen), stdout=b"reply", stderr=b"")
        ),
    )
    plan = {
        "run_id": "synthetic-arm-ledger-control",
        "split": "development",
        "config_sha256": "1" * 64,
        "code_sha256": "2" * 64,
        "environment_sha256": "3" * 64,
        "model_sha256": "4" * 64,
        "units": ["a" * 64],
        "budget_bytes": 5_000_000,
    }
    snapshot = _synthetic_snapshot(0)
    expected = _synthetic_expected()
    invoked: list[int] = []

    def work(position: int, ev_dir: Path) -> None:
        invoked.append(position)
        assert ev_dir == root / "evidence" / f"{position:06d}"
        rec.record_arm(
            directory=ev_dir,
            companion_root=companion,
            ledger_index=position,
            position=position,
            bundle_sha256=BUNDLE_SHA,
            snapshot=snapshot,
            role="factual",
            deadline=1100.0,
            expected_evidence=expected,
        )

    report = ledger.run(root, plan, work)
    assert invoked == [0]
    assert report["counts"]["completed"] == 1
    assert report["counts"]["failed"] == 0
    unit = report["units"][0]
    assert unit["status"] == "completed"
    evidence_names = sorted(Path(item["path"]).name for item in unit["evidence"])
    assert evidence_names == sorted(_role_files("factual"))
    for item in unit["evidence"]:
        path = root / item["path"]
        assert path.stat().st_size == item["bytes"]
        assert _sha(path.read_bytes()) == item["sha256"]
    inspected = ledger.inspect_run(root, plan)
    assert inspected["counts"] == report["counts"]
    assert _names(companion) == ["000000.0-factual.trace.json"]

# ---------------------------------------------------------------------------
# R1 regressions: physical directory identity and storage ArmFailure origin
# ---------------------------------------------------------------------------


def test_identity_aliases_equal_descendant_ancestor_rejected_and_sibling_retained(
    tmp_path: Path, monkeypatch
) -> None:
    base = tmp_path / "identity"
    ledger_root = base / "ledger"
    directory = ledger_root / "evidence" / "000000"
    directory.mkdir(parents=True)
    sibling = base / "companion"
    sibling.mkdir()
    snapshot = _synthetic_snapshot(0)
    expected = _synthetic_expected()
    aliases = [
        ("extended_unit", Path("\\\\?\\" + str(directory)), directory),
        ("extended_ledger", Path("\\\\?\\" + str(ledger_root)), ledger_root),
        ("extended_ancestor", Path("\\\\?\\" + str(base)), base),
        ("trailing_dot_ledger", Path(str(ledger_root) + "."), ledger_root),
    ]
    for name, companion_alias, physical in aliases:
        assert companion_alias.is_absolute(), name
        assert os.path.samefile(companion_alias, physical), name
        before = sorted(item.relative_to(base) for item in base.rglob("*") if item.is_file())
        called: list[object] = []
        monkeypatch.setattr(
            rec._arm,
            "run_arm",
            lambda *args, _called=called, **kwargs: _called.append(1),
        )
        monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
        with pytest.raises(OSError):
            rec.record_arm(
                directory=directory,
                companion_root=companion_alias,
                ledger_index=0,
                position=0,
                bundle_sha256=BUNDLE_SHA,
                snapshot=snapshot,
                role="factual",
                deadline=1200.0,
                expected_evidence=expected,
            )
        assert called == [], name
        after = sorted(item.relative_to(base) for item in base.rglob("*") if item.is_file())
        assert after == before, name
    calls = _fake_executor(monkeypatch, _normal_behavior())
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    outcome = _record(directory, sibling)
    assert outcome.role == "factual"
    assert len(calls) == 1
    assert (directory / "0-factual.terminal.json").is_file()
    assert _names(sibling) == ["000000.0-factual.trace.json"]


@pytest.mark.parametrize("inspection_exception", [PermissionError, RuntimeError])
def test_directory_identity_inspection_error_fails_closed(
    tmp_path: Path, monkeypatch, inspection_exception: type[Exception]
) -> None:
    directory, companion = _roots(tmp_path)
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    called: list[object] = []
    monkeypatch.setattr(rec._arm, "run_arm", lambda *args, **kwargs: called.append(1))
    injected = inspection_exception("synthetic directory identity inspection failure")

    def failing_samefile(left: object, right: object) -> bool:
        raise injected

    with monkeypatch.context() as mp:
        mp.setattr(rec.os.path, "samefile", failing_samefile)
        with pytest.raises(OSError) as caught:
            _record(directory, companion)
    if isinstance(injected, OSError):
        assert caught.value is injected
    else:
        assert caught.value.__cause__ is injected
    assert called == []
    assert _names(directory) == [] and _names(companion) == []


def test_storage_armfailure_at_start_is_fatal_with_cause_and_retained_bytes(
    tmp_path: Path, monkeypatch
) -> None:
    directory, companion = _roots(tmp_path)
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    called: list[object] = []
    monkeypatch.setattr(rec._arm, "run_arm", lambda *args, **kwargs: called.append(1))
    injected = arm.ArmFailure("solver", "start", "injected storage ArmFailure at start")
    real_write = rec._blind._write_exclusive
    written_start: dict[str, bytes] = {}

    def failing_start_write(path: Path, data: bytes) -> None:
        if path.name == "0-factual.start.json":
            real_write(path, data)
            written_start["bytes"] = data
            raise injected
        real_write(path, data)

    with monkeypatch.context() as mp:
        mp.setattr(rec._blind, "_write_exclusive", failing_start_write)
        with pytest.raises(OSError) as caught:
            _record(directory, companion)
    assert not isinstance(caught.value, arm.ArmFailure)
    assert caught.value.__cause__ is injected
    assert called == []
    assert (directory / "0-factual.start.json").read_bytes() == written_start["bytes"]
    assert _names(directory) == ["0-factual.start.json"]
    assert _names(companion) == []
    with pytest.raises(OSError) as caught_retry:
        _record(directory, companion)
    assert not isinstance(caught_retry.value, arm.ArmFailure)
    assert (directory / "0-factual.start.json").read_bytes() == written_start["bytes"]


def test_storage_armfailure_at_failed_terminal_is_fatal_not_original_local_failure(
    tmp_path: Path, monkeypatch
) -> None:
    directory, companion = _roots(tmp_path)
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    local_failure = arm.ArmFailure(
        "reconstruction", "xml", "fresh WORLD XML differs from snapshot"
    )

    def behavior(kwargs: dict, chosen: bytes) -> arm.ArmOutcome:
        raise local_failure

    calls = _fake_executor(monkeypatch, behavior)
    injected = arm.ArmFailure("solver", "terminal", "injected storage ArmFailure at terminal")
    real_write = rec._blind._write_exclusive

    def failing_terminal_write(path: Path, data: bytes) -> None:
        if path.name == "0-factual.terminal.json":
            raise injected
        real_write(path, data)

    with monkeypatch.context() as mp:
        mp.setattr(rec._blind, "_write_exclusive", failing_terminal_write)
        with pytest.raises(OSError) as caught:
            _record(directory, companion)
    assert len(calls) == 1
    assert caught.value is not local_failure
    assert not isinstance(caught.value, arm.ArmFailure)
    assert caught.value.__cause__ is injected
    assert not (directory / "0-factual.terminal.json").exists()
    assert _names(directory) == ["0-factual.start.json"]
    assert _names(companion) == []
    with pytest.raises(OSError) as caught_retry:
        _record(directory, companion)
    assert not isinstance(caught_retry.value, arm.ArmFailure)
    assert len(calls) == 1
    assert not (directory / "0-factual.terminal.json").exists()


def test_storage_armfailure_at_success_terminal_is_fatal_with_cause(
    tmp_path: Path, monkeypatch
) -> None:
    directory, companion = _roots(tmp_path)
    monkeypatch.setattr(rec, "_monotonic", Clock(1000.0))
    _fake_executor(monkeypatch, _normal_behavior())
    injected = arm.ArmFailure("solver", "terminal", "injected storage ArmFailure at success terminal")
    real_write = rec._blind._write_exclusive

    def failing_terminal_write(path: Path, data: bytes) -> None:
        if path.name == "0-factual.terminal.json":
            raise injected
        real_write(path, data)

    with monkeypatch.context() as mp:
        mp.setattr(rec._blind, "_write_exclusive", failing_terminal_write)
        with pytest.raises(OSError) as caught:
            _record(directory, companion)
    assert not isinstance(caught.value, arm.ArmFailure)
    assert caught.value.__cause__ is injected
    assert not (directory / "0-factual.terminal.json").exists()
    assert _names(directory) == sorted(_role_files("factual")[:-1])
    assert _names(companion) == ["000000.0-factual.trace.json"]
