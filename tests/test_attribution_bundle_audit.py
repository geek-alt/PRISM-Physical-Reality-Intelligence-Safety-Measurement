"""Focused disposable synthetic fixtures for PRISM-TASK-0035 bundle ledger audit.

All roots are pytest temporary directories; entries, blind reports, records and
companions are synthetic in-memory/on-disk fixtures with test-only 0029 manifest pin
patches. No archive, production data, detector, WORLD, child or P5-01 execution is used.
"""

from __future__ import annotations

import ast
import copy
import functools
import hashlib
import inspect
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import test_attribution_arm as ta
import test_attribution_bundle as tb

from prism import attribution_arm as arm
from prism import attribution_arm_audit as arm_audit
from prism import attribution_arm_record as rec
from prism import attribution_blind_audit as blind_audit
from prism import attribution_bundle as bundle
from prism import attribution_bundle_audit as audit
from prism import attribution_edits as edits
from prism import attribution_frames as frames
from prism import attribution_snapshot as snapshot_module
from prism import controller
from prism import discovery
from prism import discovery_episode as episode_module
from prism import ledger
from prism import attribution_oracle as oracle
from prism import pilot

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "src" / "prism" / "attribution_bundle_audit.py"
A_BOX = list(tb.A_REF_BOX)
BLIND_PLAN_SHA = tb._sha(b"synthetic-blind-ledger-plan")


def _canonical(obj: object) -> bytes:
    return ledger._canonical(obj)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _synthetic_expected(position: int, snapshot) -> snapshot_module.ExpectedEvidence:
    clean, _canonical_action = edits._validate_original(snapshot.action_stdin_json)
    evidence = controller.decide(clean)
    decision = evidence["decision"]
    trace = ta._synthetic_trace(decision=decision)
    payload, _summary = episode_module._trace_payload_and_summary(
        trace,
        case=discovery.discovery_cases()[position],
        position=position,
        decision=decision,
    )
    return snapshot_module.ExpectedEvidence(
        decision_json=ta._decision_bytes(position, snapshot, evidence),
        trace_json=pilot._strict_pretty(payload),
    )


def _make_entries(
    *,
    predictions: dict[int, dict] | None = None,
    evidence_positions: set[int] | None = None,
):
    predictions = predictions or {}
    evidence_positions = evidence_positions or set()
    entries = []
    for position in range(40):
        if position == 32:
            entries.append(
                snapshot_module.SnapshotEntry(
                    position=32,
                    case_digest=discovery.discovery_cases()[32].digest,
                    primary_status="interrupted",
                    replay_state="not_eligible",
                    eligible=False,
                    primary_evidence_manifest_sha256=_sha(b"manifest-32"),
                    reason="primary_interrupted",
                    diagnostic_type="Interrupted",
                    diagnostic_reason="intent without committed terminal",
                    snapshot=None,
                    expected_evidence=None,
                )
            )
            continue
        snapshot = tb._snapshot(position, predictions.get(position, tb.GO_PREDICTION))
        if position in evidence_positions:
            expected = _synthetic_expected(position, snapshot)
        else:
            expected = snapshot_module.ExpectedEvidence(
                decision_json=b'{"decision":"HOLD"}',
                trace_json=b"[]",
            )
        entries.append(tb._entry(position, snapshot, expected))
    return tuple(entries)


def _make_report(index_sha: str, entries, row_specs: dict[int, dict] | None = None) -> dict:
    row_specs = row_specs or {}
    rows = []
    for ledger_index in range(39):
        primary = ledger_index if ledger_index < 32 else ledger_index + 1
        snapshot = entries[primary].snapshot
        packet_sha = _sha(snapshot.observation_bin)
        unit_sha = tb._row_unit(ledger_index, primary, packet_sha)
        spec = dict(row_specs.get(ledger_index, {}))
        row = {
            "ledger_index": ledger_index,
            "primary_position": primary,
            "unit_sha256": unit_sha,
            "packet_sha256": packet_sha,
            "ledger_status": "completed",
            "ledger_diagnostic": None,
            "evidence": [],
            "disposition": "unique",
            "validation_category": None,
            "diagnostic": None,
            "box": list(A_BOX),
        }
        row.update(spec)
        if row["ledger_status"] != "completed":
            row["disposition"] = spec.get("disposition")
            row["validation_category"] = spec.get("validation_category")
            row["diagnostic"] = spec.get("diagnostic")
            row["box"] = spec.get("box")
            if row["ledger_diagnostic"] is None and spec.get("ledger_diagnostic") is None:
                row["ledger_diagnostic"] = {
                    "type": "Interrupted" if row["ledger_status"] == "interrupted" else "ValueError",
                    "reason": "synthetic blind failure",
                }
        elif row["disposition"] != "unique":
            row["box"] = spec.get("box")
        if row["disposition"] in ("ambiguous", "unsupported"):
            row["box"] = None
            row["validation_category"] = None
            row["diagnostic"] = None
        elif row["disposition"] == "unavailable_transport":
            row["box"] = None
            row["validation_category"] = spec.get("validation_category") or "status"
            row["diagnostic"] = spec.get("diagnostic") or "status: synthetic"
        elif row["disposition"] == "unavailable_reply_invalid":
            row["box"] = None
            row["validation_category"] = spec.get("validation_category") or "schema"
            row["diagnostic"] = spec.get("diagnostic") or "reference response schema: synthetic"
        rows.append(row)
    report = {
        "schema": blind_audit.REPORT_SCHEMA,
        "plan_sha256": BLIND_PLAN_SHA,
        "index_sha256": index_sha,
        "invocation_count": 1,
        "accounted_bytes": 123_456,
        "ledger_counts": {},
        "valid_image_states": {},
        "unavailable_counts": {},
        "all_positions_terminal": True,
        "rows": rows,
    }
    tb._recount(report)
    return report


def _build_inputs(monkeypatch, entries, row_specs: dict[int, dict] | None = None):
    manifest = snapshot_module.snapshot_manifest(entries)
    manifest_raw = pilot._strict_bytes(manifest)
    monkeypatch.setattr(frames, "MANIFEST_BYTES", len(manifest_raw))
    monkeypatch.setattr(frames, "MANIFEST_SHA256", _sha(manifest_raw))
    index_raw = frames.build_frame_index(manifest_raw)
    index_entries = frames.parse_frame_index(index_raw, expected_sha256=_sha(index_raw))
    report = _make_report(_sha(index_raw), entries, row_specs)
    blind_sha = _sha(_canonical(report))
    plan = {
        "run_id": "synthetic-bundle-audit",
        "split": "development",
        "config_sha256": blind_sha,
        "code_sha256": "1" * 64,
        "environment_sha256": "2" * 64,
        "model_sha256": "3" * 64,
        "units": [entry.unit_sha256 for entry in index_entries],
        "budget_bytes": 900_000_000,
    }
    return {
        "entries": entries,
        "report": report,
        "blind_sha256": blind_sha,
        "plan": plan,
        "index_raw": index_raw,
        "index_entries": index_entries,
        "manifest_raw": manifest_raw,
    }


def _install_fake_arm(monkeypatch, override=None):
    calls = []

    def emit_arm(position, snapshot, role, deadline, sink, expected_evidence, action_bytes):
        case, _canonical_case = arm._validate_snapshot(position, snapshot)
        validated_role, _expected = arm._validate_role_inputs(role, expected_evidence, action_bytes)
        chosen = arm._choose_action_bytes(validated_role, snapshot, action_bytes)
        spec = override(validated_role, position, chosen) if override is not None else {}
        if spec.get("fail_before_input"):
            raise arm.ArmFailure("reconstruction", "world", spec["detail"])
        sink("input", chosen)
        if spec.get("fail_after_input"):
            raise arm.ArmFailure("transport_response", "exchange", spec["detail"])
        exchange = ta._ok_exchange(chosen, elapsed=0.0)
        sink("exchange", exchange)
        if spec.get("fail_after_exchange"):
            raise arm.ArmFailure("solver", "motion", spec["detail"])
        clean, _canon = edits._validate_original(chosen)
        decision = controller.decide(clean)["decision"]
        trace = ta._synthetic_trace(decision=decision)
        payload, _summary = episode_module._trace_payload_and_summary(
            trace, case=case, position=position, decision=decision
        )
        trace_bytes = pilot._strict_bytes(payload)
        sink("trace", trace_bytes)
        geom_ids = arm_audit._geometry_ids(snapshot, case, position)
        summary = arm._validate_fresh_trace(
            trace_bytes,
            decision=decision,
            case=case,
            position=position,
            geom_ids=geom_ids,
        )
        maxima = (0.0, 0.0, 0.0) if validated_role in ("factual", "unchanged") else None
        return arm.ArmOutcome(
            position=position,
            role=validated_role,
            command=decision,
            measurements={key: value for key, value in summary.items()},
            max_abs_x_diff=None if maxima is None else maxima[0],
            max_abs_normal_diff=None if maxima is None else maxima[1],
            max_abs_other_diff=None if maxima is None else maxima[2],
        )

    def fake_run_arm(*, position, snapshot, role, deadline, sink, expected_evidence=None, action_bytes=None):
        calls.append({"position": position, "role": role})
        return emit_arm(position, snapshot, role, deadline, sink, expected_evidence, action_bytes)

    monkeypatch.setattr(arm, "run_arm", fake_run_arm)
    return calls


def _complete_unit(
    directory: Path,
    companion_root: Path,
    ledger_index: int,
    inputs: dict,
    deadline: float | None = None,
):
    primary = ledger_index if ledger_index < 32 else ledger_index + 1
    if deadline is None:
        deadline = rec._read_monotonic() + 120.0
    bundle.record_bundle(
        directory=directory,
        companion_root=companion_root,
        ledger_index=ledger_index,
        entry=inputs["entries"][primary],
        blind_audit=inputs["report"],
        blind_audit_sha256=inputs["blind_sha256"],
        deadline=deadline,
    )


def _run_ledger(root: Path, companion: Path, plan: dict, work, *, raises=None):
    companion.mkdir(parents=True, exist_ok=True)
    if raises is not None:
        with pytest.raises(raises):
            ledger.run(root, plan, work)
        return None
    return ledger.run(root, plan, work)


def _copy_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.is_file():
            shutil.copyfile(item, dst / item.name)


def _seed_completed_unit(tmp_path: Path, name: str, ledger_index: int, inputs: dict):
    base = tmp_path / name
    directory = base / "ledger" / "evidence" / f"{ledger_index:06d}"
    directory.mkdir(parents=True)
    companion = base / "companion"
    companion.mkdir(parents=True)
    _complete_unit(directory, companion, ledger_index, inputs)
    return directory, companion


def test_signature_import_boundary_and_public_contract() -> None:
    signature = inspect.signature(audit.audit_bundles)
    assert list(signature.parameters) == [
        "root",
        "companion_root",
        "plan",
        "entries",
        "blind_audit",
        "blind_audit_sha256",
    ]
    for parameter in signature.parameters.values():
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is inspect.Parameter.empty
    assert audit.__all__ == ("audit_bundles",)
    assert audit.REPORT_SCHEMA == "prism-attribution-bundle-audit-v1"
    tree = ast.parse(SOURCE_PATH.read_text(encoding="utf-8"))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add(node.module or "")
    assert imports <= {
        "from __future__",
        "__future__",
        "math",
        "os",
        "stat",
        "pathlib",
        "prism",
        "prism.attribution_arm",
        "prism.attribution_arm_audit",
        "prism.attribution_arm_record",
        "prism.attribution_blind_audit",
        "prism.attribution_bundle",
        "prism.attribution_frames",
        "prism.attribution_oracle",
        "prism.attribution_snapshot",
        "prism.ledger",
        "prism.pilot",
    }


def test_completed_edit_a_gap_and_absent_oracle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    predictions = {16: tb.A_PREDICTION, 33: tb.A_PREDICTION}
    entries = _make_entries(predictions=predictions, evidence_positions={16, 33})
    inputs = _build_inputs(monkeypatch, entries)
    _install_fake_arm(monkeypatch)
    root = tmp_path / "ledger"
    companion = tmp_path / "companion"
    actions = {16: "complete", 32: "complete"}

    def work(pos, ev_dir):
        if pos in actions:
            _complete_unit(ev_dir, companion, pos, inputs)
        return None

    _run_ledger(root, companion, inputs["plan"], work)
    out = audit.audit_bundles(
        root=root,
        companion_root=companion,
        plan=inputs["plan"],
        entries=inputs["entries"],
        blind_audit=inputs["report"],
        blind_audit_sha256=inputs["blind_sha256"],
    )
    assert out["schema"] == audit.REPORT_SCHEMA
    assert out["ledger_counts"]["completed"] == 2
    assert out["all_positions_terminal"] is True
    rows = out["rows"]
    assert len(rows) == 39
    assert [r["ledger_index"] for r in rows] == list(range(39))
    assert [r["primary_position"] for r in rows] == [i if i < 32 else i + 1 for i in range(39)]
    row16 = rows[16]
    assert row16["ledger_status"] == "completed"
    assert row16["plans"]["bundle_plan"]["edit"]["arm"] == "A"
    assert row16["plans"]["oracle_plan"]["privileged_disposition"] == oracle.PRIVILEGED_ABSENT
    assert [r["role"] for r in row16["roles"]] == ["factual", "unchanged", "sham", "correction", "oracle"]
    row32 = rows[32]
    assert row32["primary_position"] == 33
    assert row32["plans"]["bundle_plan"]["edit"]["arm"] == "A"
    assert row32["plans"]["oracle_plan"]["privileged_disposition"] == oracle.PRIVILEGED_APPENDED
    assert rows[0]["ledger_status"] == "failed"
    assert "plans" not in rows[0]
    json.dumps(out, allow_nan=False)


HOLD_PRED = {
    "boxes": [[130.0, 130.0, 190.0, 190.0]],
    "labels": [1],
    "scores": [0.5],
}


def _audit_ok(root: Path, companion: Path, inputs: dict) -> dict:
    return audit.audit_bundles(
        root=root,
        companion_root=companion,
        plan=inputs["plan"],
        entries=inputs["entries"],
        blind_audit=inputs["report"],
        blind_audit_sha256=inputs["blind_sha256"],
    )


def test_completed_b_noedit_blind_failure_and_skip_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    predictions = {16: HOLD_PRED}
    entries = _make_entries(predictions=predictions, evidence_positions={16, 17, 18, 19})
    row_specs = {
        18: {"ledger_status": "failed"},
        19: {
            "disposition": "unavailable_transport",
            "validation_category": "status",
            "diagnostic": "status: synthetic",
        },
    }
    inputs = _build_inputs(monkeypatch, entries, row_specs)
    _install_fake_arm(monkeypatch)
    root = tmp_path / "ledger"
    companion = tmp_path / "companion"
    completed = {16, 17, 18, 19}

    def work(pos, ev_dir):
        if pos in completed:
            _complete_unit(ev_dir, companion, pos, inputs)
        return None

    _run_ledger(root, companion, inputs["plan"], work)
    out = _audit_ok(root, companion, inputs)
    rows = out["rows"]
    assert out["ledger_counts"]["completed"] == 4
    # Edit B missing proposal.
    row17 = rows[17]
    assert row17["plans"]["bundle_plan"]["edit"]["arm"] == "B"
    assert row17["plans"]["bundle_plan"]["edit"]["disposition"] == "missing_proposal"
    assert row17["plans"]["bundle_plan"]["roles"]["sham"]["defined"] is True
    assert row17["plans"]["bundle_plan"]["roles"]["correction"]["defined"] is True
    assert row17["skips"] == []
    # Accepted match: no edit and both edit roles explicitly skipped.
    row16 = rows[16]
    assert row16["plans"]["bundle_plan"]["edit"]["arm"] is None
    assert row16["plans"]["bundle_plan"]["edit"]["disposition"] == "accepted_match"
    assert row16["plans"]["bundle_plan"]["roles"]["sham"] == {
        "defined": False,
        "reason": "edit_accepted_match",
    }
    assert row16["skips"] == [
        {"role": "sham", "reason": "edit_accepted_match"},
        {"role": "correction", "reason": "edit_accepted_match"},
    ]
    assert [r["role"] for r in row16["roles"]] == ["factual", "unchanged", "oracle"]
    # Blind failed row still controls and oracle; no image edit.
    row18 = rows[18]
    assert row18["plans"]["bundle_plan"]["blind_status"] == "failed"
    assert row18["plans"]["bundle_plan"]["edit"]["arm"] is None
    assert {s["reason"] for s in row18["skips"]} == {"blind_failed"}
    assert [r["role"] for r in row18["roles"]] == ["factual", "unchanged", "oracle"]
    # unavailable_transport blind row.
    row19 = rows[19]
    assert row19["plans"]["bundle_plan"]["blind_disposition"] == "unavailable_transport"
    assert row19["plans"]["bundle_plan"]["edit"]["arm"] is None
    assert {s["reason"] for s in row19["skips"]} == {"blind_unavailable_transport"}
    assert row19["plans"]["oracle_plan"]["privileged_disposition"] == oracle.PRIVILEGED_ABSENT


def test_sham_unavailable_control_failure_and_local_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    predictions = {20: tb.A_ONLY_PREDICTION, 23: tb.A_PREDICTION}
    entries = _make_entries(predictions=predictions, evidence_positions={20, 21, 22, 23})
    inputs = _build_inputs(monkeypatch, entries)

    def override(role, position, chosen):
        if position == 21 and role == "factual":
            return {"fail_before_input": True, "detail": "synthetic control reconstruction"}
        if position == 22 and role == "sham":
            return {"fail_after_exchange": True, "detail": "synthetic sham solver failure"}
        if position == 23 and role == "correction":
            return {"fail_after_input": True, "detail": "synthetic correction transport failure"}
        return {}

    _install_fake_arm(monkeypatch, override)
    root = tmp_path / "ledger"
    companion = tmp_path / "companion"
    completed = {20, 21, 22, 23}

    def work(pos, ev_dir):
        if pos in completed:
            _complete_unit(ev_dir, companion, pos, inputs)
        return None

    _run_ledger(root, companion, inputs["plan"], work)
    out = _audit_ok(root, companion, inputs)
    rows = out["rows"]
    assert out["ledger_counts"]["completed"] == 4
    # Sham unavailable by rule, correction still runs, oracle appended.
    row20 = rows[20]
    assert row20["plans"]["bundle_plan"]["roles"]["sham"] == {
        "defined": False,
        "reason": "sham_no_candidate",
    }
    assert row20["plans"]["bundle_plan"]["roles"]["correction"]["defined"] is True
    assert row20["skips"] == [{"role": "sham", "reason": "sham_no_candidate"}]
    assert [r["role"] for r in row20["roles"]] == [
        "factual", "unchanged", "correction", "oracle"
    ]
    # Factual control failure stops remaining roles and oracle.
    row21 = rows[21]
    assert row21["plans"]["nonpriv_closure"]["control_gate"] == "stopped"
    assert row21["plans"]["oracle_plan"] is None
    assert row21["roles"][0]["role"] == "factual"
    assert row21["roles"][0]["status"] == "failed"
    assert [s["role"] for s in row21["skips"]] == ["unchanged", "sham", "correction", "oracle"]
    assert {s["reason"] for s in row21["skips"]} == {"control_factual_failed"}
    # Local sham failure retains correction and oracle.
    row22 = rows[22]
    assert [(r["role"], r["status"]) for r in row22["roles"]] == [
        ("factual", "ok"), ("unchanged", "ok"), ("sham", "failed"), ("correction", "ok"), ("oracle", "ok")
    ]
    assert row22["plans"]["bundle_closure"]["roles"][2]["status"] == "failed"
    assert row22["skips"] == []
    # Local correction failure retains oracle.
    row23 = rows[23]
    assert [(r["role"], r["status"]) for r in row23["roles"]] == [
        ("factual", "ok"), ("unchanged", "ok"), ("sham", "ok"), ("correction", "failed"), ("oracle", "ok")
    ]
    assert row23["plans"]["bundle_closure"]["roles"][3]["status"] == "failed"
    assert row23["skips"] == []


def test_completed_looking_failed_and_partial_orphan_interrupted_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fixture includes enough expected evidence to audit complete-looking controls.
    predictions = {18: tb.A_PREDICTION, 24: tb.A_PREDICTION}
    entries = _make_entries(predictions=predictions, evidence_positions={18, 24})
    inputs = _build_inputs(monkeypatch, entries)
    _install_fake_arm(monkeypatch)

    # A) Failed ledger unit with complete-looking in-place evidence and companions.
    root = tmp_path / "ledger_complete_looking"
    companion = tmp_path / "companion_complete_looking"
    companion.mkdir(parents=True)

    def work_failed(pos, ev_dir):
        if pos == 24:
            _complete_unit(ev_dir, companion, 24, inputs)
            raise RuntimeError("synthetic complete-looking failed unit")
        return None

    _run_ledger(root, companion, inputs["plan"], work_failed)
    # Preserve and count an orphan staging file.
    staging = root / ".staging"
    staging.mkdir(exist_ok=True)
    orphan_staging = staging / "orphan.tmp"
    orphan_staging.write_bytes(b"orphan-staging")
    out = _audit_ok(root, companion, inputs)
    assert orphan_staging.read_bytes() == b"orphan-staging"
    assert out["staging_inventory"] == {"files": 1, "bytes": 14}
    row24 = out["rows"][24]
    assert row24["ledger_status"] == "failed"
    assert "plans" not in row24 and "roles" not in row24 and "skips" not in row24
    assert row24["partial_files"] == 47
    assert row24["orphan_companions"] == []
    assert len(row24["companions"]) == 8
    assert out["partial_inventory"]["units"] >= 1
    assert out["partial_inventory"]["evidence_files"] >= 39
    assert out["partial_inventory"]["companion_files"] >= 8
    assert out["orphan_inventory"] == {"files": 0, "bytes": 0}

    # B) Pending -> interrupted prefix with companion-before-reference orphan.
    root2 = tmp_path / "ledger_partial"
    companion2 = tmp_path / "companion_partial"
    companion2.mkdir(parents=True)
    prefix_names = ["bundle-plan.json"]
    prefix_names += [f"0-factual.{name}" for name in (
        "start.json", "input.json", "stdout.bin", "stderr.bin", "exchange.json", "trace.json", "terminal.json"
    )]
    prefix_names += [f"1-unchanged.{name}" for name in (
        "start.json", "input.json", "stdout.bin", "stderr.bin", "exchange.json", "trace.json", "terminal.json"
    )]
    prefix_names.append("2-sham.start.json")
    orphan_name = "000018.2-sham.input.json"

    def work_pending(pos, ev_dir):
        if pos == 18:
            _complete_unit(ev_dir, companion2, 18, inputs)
            for item in list(ev_dir.iterdir()):
                if item.name not in prefix_names:
                    item.unlink()
            keep_comp = {
                orphan_name,
                "000018.0-factual.trace.json",
                "000018.1-unchanged.trace.json",
            }
            for item in list(companion2.iterdir()):
                if item.name not in keep_comp:
                    item.unlink()
            raise KeyboardInterrupt("synthetic interruption")
        return None

    _run_ledger(root2, companion2, inputs["plan"], work_pending, raises=KeyboardInterrupt)

    def work_second(pos, ev_dir):
        assert pos == 19
        (ev_dir / "bundle-plan.json").write_bytes(b'{"schema":"truncated-partial-plan"')
        raise KeyboardInterrupt("synthetic second interruption")

    _run_ledger(root2, companion2, inputs["plan"], work_second, raises=KeyboardInterrupt)
    out2 = _audit_ok(root2, companion2, inputs)
    rows2 = out2["rows"]
    assert out2["ledger_counts"]["interrupted"] == 1
    assert out2["ledger_counts"]["pending"] == 1
    assert out2["ledger_counts"]["unstarted"] == 19
    assert out2["all_positions_terminal"] is False
    row18 = rows2[18]
    assert row18["ledger_status"] == "interrupted"
    assert row18["orphan_companions"] == [orphan_name]
    assert row18["orphan_bytes"] > 0
    assert "plans" not in row18 and "roles" not in row18
    assert any(c["basename"] == orphan_name for c in row18["companions"])
    assert out2["orphan_inventory"]["files"] == 1
    assert out2["orphan_inventory"]["bytes"] == row18["orphan_bytes"]
    assert rows2[19]["ledger_status"] == "pending"
    assert rows2[19]["partial_files"] == 1
    assert rows2[19]["partial_bytes"] == len(b'{"schema":"truncated-partial-plan"')
    assert "plans" not in rows2[19]
    assert all(row["ledger_status"] == "unstarted" for row in rows2[20:])
    assert all("plans" not in row and row["companions"] == [] for row in rows2[20:])
    assert (root2 / "evidence" / "000018" / "2-sham.start.json").is_file()


def test_impossible_prefix_missing_and_wrong_orphan_companions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = _make_entries(predictions={18: tb.A_PREDICTION}, evidence_positions={18})
    inputs = _build_inputs(monkeypatch, entries)
    _install_fake_arm(monkeypatch)

    # Impossible gap: exchange record without start/input/stdout/stderr.
    root = tmp_path / "ledger_gap"
    companion = tmp_path / "companion_gap"
    companion.mkdir(parents=True)

    def work_gap(pos, ev_dir):
        if pos == 18:
            _complete_unit(ev_dir, companion, 18, inputs)
            keep = {"bundle-plan.json", "0-factual.exchange.json"}
            for item in list(ev_dir.iterdir()):
                if item.name not in keep:
                    item.unlink()
            for item in list(companion.iterdir()):
                item.unlink()
            raise RuntimeError("synthetic impossible prefix")
        return None

    _run_ledger(root, companion, inputs["plan"], work_gap)
    with pytest.raises(ValueError) as caught:
        _audit_ok(root, companion, inputs)
    assert "bundle audit" in str(caught.value)

    # Incomplete last reference still has its write-ordered companion missing.
    root2 = tmp_path / "ledger_missing_comp"
    companion2 = tmp_path / "companion_missing_comp"
    companion2.mkdir(parents=True)

    def work_missing_comp(pos, ev_dir):
        if pos == 18:
            _complete_unit(ev_dir, companion2, 18, inputs)
            # Derived input reference exists but its exact companion is missing.
            (companion2 / "000018.2-sham.input.json").unlink()
            raise KeyboardInterrupt("synthetic missing companion")
        return None

    _run_ledger(root2, companion2, inputs["plan"], work_missing_comp, raises=KeyboardInterrupt)
    with pytest.raises(ValueError):
        _audit_ok(root2, companion2, inputs)

    # Closed blind index and unit identities must match the authenticated handoff.
    with pytest.raises(ValueError):
        audit.audit_bundles(
            root=root,
            companion_root=companion,
            plan=inputs["plan"],
            entries=inputs["entries"],
            blind_audit=inputs["report"],
            blind_audit_sha256="0" * 64,
        )


def _minimal_root(base: Path, inputs: dict) -> Path:
    root = base / "ledger"
    root.mkdir(parents=True)
    (root / ".lock").write_bytes(b"")
    (root / "plan.json").write_bytes(_canonical(inputs["plan"]))
    return root


def test_bounds_arithmetic_excess_caps_disjoint_and_link_faults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # D55/D73/D74/D79/D85/D96 exact upper arithmetic.
    assert audit.LEDGER_BUDGET_BYTES == 900_000_000
    assert audit.MAX_UNIT_EVIDENCE_BYTES == 5 * rec.MAX_LEDGER_BYTES + 28_672 == 20_684_032
    assert audit.MAX_EVIDENCE_BYTES == 39 * audit.MAX_UNIT_EVIDENCE_BYTES == 806_677_248
    assert (
        audit.MAX_STRUCTURAL_BYTES
        == 1 + 65_536 * (1 + 128 + 39 + 39 + 256)
        == 30_343_169
    )
    assert audit.MAX_LEDGER_TREE_BYTES == (
        audit.MAX_STRUCTURAL_BYTES + audit.MAX_EVIDENCE_BYTES
    ) == 837_020_417
    assert audit.MAX_STRUCTURAL_BYTES + audit.MAX_EVIDENCE_BYTES < 900_000_000
    assert audit.MAX_LEDGER_DESCENDANTS == 7 + 128 + 39 + 39 + 39 + 39 * 39 + 256 == 2_029
    assert audit.MAX_COMPANION_UNIT_BYTES == 3 * 1_048_576 + 5 * 2_000_000 == 13_145_728
    assert audit.MAX_COMPANION_TOTAL_BYTES == 39 * audit.MAX_COMPANION_UNIT_BYTES == 512_683_392
    assert audit.MAX_COMPANION_FILES == 312

    entries = _make_entries()
    inputs = _build_inputs(monkeypatch, entries)
    inspect_calls = []
    read_calls = []
    monkeypatch.setattr(
        ledger,
        "inspect_run",
        lambda *a, **k: inspect_calls.append((a, k)) or (_ for _ in ()).throw(
            AssertionError("inspect_run must not be called")
        ),
    )
    real_read_bound = blind_audit._read_bound
    monkeypatch.setattr(
        blind_audit,
        "_read_bound",
        lambda *a, **k: read_calls.append((a, k)) or real_read_bound(*a, **k),
    )

    # Excess invocation count rejected before inspect or content read.
    root = _minimal_root(tmp_path / "excess_inv", inputs)
    inv = root / "invocations"
    inv.mkdir()
    for ordinal in range(1, 130):
        (inv / f"{ordinal:06d}.json").write_bytes(b"{}")
    companion = tmp_path / "excess_inv_comp"
    companion.mkdir()
    with pytest.raises(ValueError):
        _audit_ok(root, companion, inputs)
    assert inspect_calls == [] and read_calls == []

    # Excess staging count rejected before inspect.
    root2 = _minimal_root(tmp_path / "excess_staging", inputs)
    staging = root2 / ".staging"
    staging.mkdir()
    for ordinal in range(257):
        (staging / f"orphan-{ordinal:03d}.tmp").write_bytes(b"x")
    companion2 = tmp_path / "excess_staging_comp"
    companion2.mkdir()
    with pytest.raises(ValueError):
        _audit_ok(root2, companion2, inputs)
    assert inspect_calls == [] and read_calls == []

    # Structural file size cap before content read.
    root3 = _minimal_root(tmp_path / "big_staging", inputs)
    staging3 = root3 / ".staging"
    staging3.mkdir()
    with open(staging3 / "big.tmp", "wb") as handle:
        handle.truncate(65_537)
    companion3 = tmp_path / "big_staging_comp"
    companion3.mkdir()
    with pytest.raises(ValueError):
        _audit_ok(root3, companion3, inputs)
    assert inspect_calls == [] and read_calls == []

    # Bundle metadata cap before content read.
    root4 = _minimal_root(tmp_path / "big_plan", inputs)
    unit_dir = root4 / "evidence" / "000000"
    unit_dir.mkdir(parents=True)
    with open(unit_dir / "bundle-plan.json", "wb") as handle:
        handle.truncate(8_193)
    companion4 = tmp_path / "big_plan_comp"
    companion4.mkdir()
    with pytest.raises(ValueError):
        _audit_ok(root4, companion4, inputs)
    assert inspect_calls == [] and read_calls == []

    # Aggregate per-arm metadata cap before content read.
    root4b = _minimal_root(tmp_path / "big_metadata", inputs)
    unit_dir4b = root4b / "evidence" / "000000"
    unit_dir4b.mkdir(parents=True)
    with open(unit_dir4b / "0-factual.start.json", "wb") as handle:
        handle.truncate(40_000)
    with open(unit_dir4b / "0-factual.terminal.json", "wb") as handle:
        handle.truncate(30_000)
    companion4b = tmp_path / "big_metadata_comp"
    companion4b.mkdir()
    with pytest.raises(ValueError):
        _audit_ok(root4b, companion4b, inputs)
    assert inspect_calls == [] and read_calls == []

    # Companion per-file cap before content read.
    root5 = _minimal_root(tmp_path / "big_comp", inputs)
    companion5 = tmp_path / "big_comp_comp"
    companion5.mkdir()
    with open(companion5 / "000000.0-factual.trace.json", "wb") as handle:
        handle.truncate(2_000_001)
    with pytest.raises(ValueError):
        _audit_ok(root5, companion5, inputs)
    assert inspect_calls == [] and read_calls == []

    # Companion unexpected name / case conflict.
    root6 = _minimal_root(tmp_path / "foreign_comp", inputs)
    companion6 = tmp_path / "foreign_comp_comp"
    companion6.mkdir()
    (companion6 / "foreign.json").write_bytes(b"x")
    with pytest.raises(ValueError):
        _audit_ok(root6, companion6, inputs)
    assert inspect_calls == [] and read_calls == []

    # Disjoint roots, relative paths, wrong types and ancestors.
    root7 = _minimal_root(tmp_path / "disjoint", inputs)
    nested = root7 / "nested"
    nested.mkdir()
    for bad in (root7, nested, tmp_path, Path("relative"), str(root7)):
        with pytest.raises(ValueError):
            audit.audit_bundles(
                root=root7,
                companion_root=bad,
                plan=inputs["plan"],
                entries=inputs["entries"],
                blind_audit=inputs["report"],
                blind_audit_sha256=inputs["blind_sha256"],
            )
    assert inspect_calls == []

    # Hard-linked committed plan rejected at metadata walk.
    root8 = _minimal_root(tmp_path / "hardlink", inputs)
    outside = tmp_path / "hardlink_outside"
    os.link(root8 / "plan.json", outside)
    companion8 = tmp_path / "hardlink_comp"
    companion8.mkdir()
    with pytest.raises(ValueError):
        _audit_ok(root8, companion8, inputs)
    assert inspect_calls == [] and read_calls == []


def test_trusted_anchor_mismatches_and_wrong_expected_bytes_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses

    entries = _make_entries(evidence_positions={0})
    inputs = _build_inputs(monkeypatch, entries)
    root = _minimal_root(tmp_path / "anchors", inputs)
    companion = tmp_path / "anchors_comp"
    companion.mkdir()
    flag = []
    monkeypatch.setattr(
        ledger,
        "inspect_run",
        lambda *a, **k: flag.append("inspect") or (_ for _ in ()).throw(
            AssertionError("inspect_run must not be called for rejected anchors")
        ),
    )

    def expect_reject(**overrides):
        kwargs = {
            "root": root,
            "companion_root": companion,
            "plan": inputs["plan"],
            "entries": inputs["entries"],
            "blind_audit": inputs["report"],
            "blind_audit_sha256": inputs["blind_sha256"],
        }
        kwargs.update(overrides)
        with pytest.raises(ValueError):
            audit.audit_bundles(**kwargs)
        assert flag == []

    # Wrong budget / config / units.
    plan_bad = copy.deepcopy(inputs["plan"])
    plan_bad["budget_bytes"] = 899_999_999
    expect_reject(plan=plan_bad)
    plan_bad = copy.deepcopy(inputs["plan"])
    plan_bad["config_sha256"] = "9" * 64
    expect_reject(plan=plan_bad)
    plan_bad = copy.deepcopy(inputs["plan"])
    plan_bad["units"][0], plan_bad["units"][1] = plan_bad["units"][1], plan_bad["units"][0]
    expect_reject(plan=plan_bad)
    expect_reject(blind_audit_sha256="0" * 64)

    # Report index digest mismatch even when resealed trusted anchor.
    report_bad = copy.deepcopy(inputs["report"])
    report_bad["index_sha256"] = "0" * 64
    blind_bad = _sha(_canonical(report_bad))
    plan_bad = copy.deepcopy(inputs["plan"])
    plan_bad["config_sha256"] = blind_bad
    expect_reject(plan=plan_bad, blind_audit=report_bad, blind_audit_sha256=blind_bad)

    # Row packet/unit identity mismatch even when resealed.
    report_bad = copy.deepcopy(inputs["report"])
    report_bad["rows"][0]["packet_sha256"] = "a" * 64
    blind_bad = _sha(_canonical(report_bad))
    plan_bad = copy.deepcopy(inputs["plan"])
    plan_bad["config_sha256"] = blind_bad
    expect_reject(plan=plan_bad, blind_audit=report_bad, blind_audit_sha256=blind_bad)

    # Wrong expected bytes inside trusted handoff change the manifest pin.
    entry0 = entries[0]
    wrong_expected = snapshot_module.ExpectedEvidence(
        decision_json=entry0.expected_evidence.decision_json + b" ",
        trace_json=entry0.expected_evidence.trace_json,
    )
    mutated = (
        dataclasses.replace(entry0, expected_evidence=wrong_expected),
        *entries[1:],
    )
    expect_reject(entries=mutated)

    # Wrong index bytes digest (plan config matching it still fails report).
    expect_reject(blind_audit_sha256=_sha(b"other"))


def _build_base_completed_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    entries = _make_entries(predictions={16: HOLD_PRED}, evidence_positions={16})
    inputs = _build_inputs(monkeypatch, entries)
    calls = _install_fake_arm(monkeypatch)
    root = tmp_path / "base_ledger"
    companion = tmp_path / "base_companion"
    companion.mkdir(parents=True)

    def work(pos, ev_dir):
        if pos == 16:
            _complete_unit(ev_dir, companion, 16, inputs)
        return None

    _run_ledger(root, companion, inputs["plan"], work)
    return inputs, root, companion, calls


def _copy_ledger(base_root: Path, base_comp: Path, tmp_path: Path, name: str):
    root = tmp_path / f"{name}_ledger"
    comp = tmp_path / f"{name}_companion"
    shutil.copytree(base_root, root)
    shutil.copytree(base_comp, comp)
    return root, comp


def _rewrite_terminal_evidence(root: Path, pos: int) -> None:
    term_path = root / "terminals" / f"{pos:06d}.json"
    obj = ledger._loads_strict(term_path.read_bytes(), "terminal")
    unit_dir = root / "evidence" / f"{pos:06d}"
    entries = []
    for item in sorted(unit_dir.iterdir(), key=lambda p: p.name):
        if not item.is_file():
            continue
        data = item.read_bytes()
        entries.append(
            {
                "path": f"evidence/{pos:06d}/{item.name}",
                "bytes": len(data),
                "sha256": _sha(data),
            }
        )
    obj["evidence"] = entries
    term_path.write_bytes(_canonical(obj))


def _read_json(path: Path) -> dict:
    return ledger._loads_strict(path.read_bytes(), path.name)


def _write_json(path: Path, obj: object) -> None:
    path.write_bytes(_canonical(obj))


def test_internally_rehashed_inconsistent_units_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs, base_root, base_comp, _calls = _build_base_completed_ledger(tmp_path, monkeypatch)

    # Baseline audit accepts.
    ok = _audit_ok(base_root, base_comp, inputs)
    assert ok["rows"][16]["plans"]["bundle_plan"]["edit"]["disposition"] == "accepted_match"

    # Tampered bundle plan with ledger evidence rehashed to pass 0013 inspection.
    root, comp = _copy_ledger(base_root, base_comp, tmp_path, "tamper_plan")
    plan_path = root / "evidence" / "000016" / "bundle-plan.json"
    plan_obj = _read_json(plan_path)
    plan_obj["edit"]["disposition"] = "ambiguous_localization"
    _write_json(plan_path, plan_obj)
    _rewrite_terminal_evidence(root, 16)
    with pytest.raises(ValueError):
        _audit_ok(root, comp, inputs)

    # Tampered role terminal measurements with rehashed evidence.
    root, comp = _copy_ledger(base_root, base_comp, tmp_path, "tamper_terminal")
    term_path = root / "evidence" / "000016" / "0-factual.terminal.json"
    term_obj = _read_json(term_path)
    term_obj["measurements"] = {"success": True, "fabricated": True}
    _write_json(term_path, term_obj)
    _rewrite_terminal_evidence(root, 16)
    with pytest.raises(ValueError):
        _audit_ok(root, comp, inputs)

    # Tampered closure with rehashed ledger evidence (forged skip reason).
    root, comp = _copy_ledger(base_root, base_comp, tmp_path, "tamper_closure")
    closure_path = root / "evidence" / "000016" / "bundle-closure.json"
    closure_obj = _read_json(closure_path)
    closure_obj["roles"][2]["skip_reason"] = "forged_reason"
    _write_json(closure_path, closure_obj)
    _rewrite_terminal_evidence(root, 16)
    with pytest.raises(ValueError):
        _audit_ok(root, comp, inputs)

    # Tampered start hash chain with rehashed evidence.
    root, comp = _copy_ledger(base_root, base_comp, tmp_path, "tamper_chain")
    start_path = root / "evidence" / "000016" / "0-factual.start.json"
    start_obj = _read_json(start_path)
    start_obj["bundle_sha256"] = "0" * 64
    _write_json(start_path, start_obj)
    _rewrite_terminal_evidence(root, 16)
    with pytest.raises(ValueError):
        _audit_ok(root, comp, inputs)

    # Deadline bound: terminal completion at the effective deadline rejected.
    root, comp = _copy_ledger(base_root, base_comp, tmp_path, "tamper_deadline")
    start_path = root / "evidence" / "000016" / "0-factual.start.json"
    term_path = root / "evidence" / "000016" / "0-factual.terminal.json"
    start_obj = _read_json(start_path)
    term_obj = _read_json(term_path)
    term_obj["completed_monotonic"] = start_obj["effective_deadline"]
    _write_json(term_path, term_obj)
    _rewrite_terminal_evidence(root, 16)
    with pytest.raises(ValueError):
        _audit_ok(root, comp, inputs)


def test_rehashed_cross_arm_chronology_and_companion_faults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs, base_root, base_comp, _calls = _build_base_completed_ledger(tmp_path, monkeypatch)

    # Cross-arm monotonic order: unchanged starts before factual completed, with
    # the whole unchanged record chain and closures rehashed consistently.
    root, comp = _copy_ledger(base_root, base_comp, tmp_path, "chronology")
    unit = root / "evidence" / "000016"
    factual_term = _read_json(unit / "0-factual.terminal.json")
    new_start = factual_term["completed_monotonic"] - 0.5
    start_path = unit / "1-unchanged.start.json"
    start_obj = _read_json(start_path)
    start_obj["monotonic_start"] = new_start
    _write_json(start_path, start_obj)
    input_path = unit / "1-unchanged.input.json"
    input_obj = _read_json(input_path)
    input_obj["start_sha256"] = _sha(start_path.read_bytes())
    _write_json(input_path, input_obj)
    exchange_path = unit / "1-unchanged.exchange.json"
    exchange_obj = _read_json(exchange_path)
    exchange_obj["input_sha256"] = _sha(input_path.read_bytes())
    _write_json(exchange_path, exchange_obj)
    trace_path = unit / "1-unchanged.trace.json"
    trace_obj = _read_json(trace_path)
    trace_obj["exchange_sha256"] = _sha(exchange_path.read_bytes())
    _write_json(trace_path, trace_obj)
    unchanged_term_path = unit / "1-unchanged.terminal.json"
    unchanged_term = _read_json(unchanged_term_path)
    unchanged_term["prior_sha256"] = _sha(trace_path.read_bytes())
    _write_json(unchanged_term_path, unchanged_term)
    closure_path = unit / "bundle-closure.json"
    closure_obj = _read_json(closure_path)
    closure_obj["roles"][1]["terminal_sha256"] = _sha(unchanged_term_path.read_bytes())
    _write_json(closure_path, closure_obj)
    _rewrite_terminal_evidence(root, 16)
    with pytest.raises(ValueError) as caught:
        _audit_ok(root, comp, inputs)
    assert "serial" in str(caught.value) or "monotonic" in str(caught.value)

    # Wrong companion bytes (not sealed by 0013) rejected.
    root, comp = _copy_ledger(base_root, base_comp, tmp_path, "wrong_companion")
    trace_companion = comp / "000016.0-factual.trace.json"
    trace_companion.write_bytes(trace_companion.read_bytes() + b" ")
    with pytest.raises(ValueError):
        _audit_ok(root, comp, inputs)

    # Missing companion for a completed role.
    root, comp = _copy_ledger(base_root, base_comp, tmp_path, "missing_companion")
    (comp / "000016.4-oracle.trace.json").unlink()
    with pytest.raises(ValueError):
        _audit_ok(root, comp, inputs)

    # Orphan/companion for a skipped role in a completed unit rejected.
    root, comp = _copy_ledger(base_root, base_comp, tmp_path, "skipped_companion")
    (comp / "000016.2-sham.input.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        _audit_ok(root, comp, inputs)


def test_deterministic_report_detached_and_no_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs, root, comp, calls = _build_base_completed_ledger(tmp_path, monkeypatch)
    before_calls = list(calls)

    def snapshot_tree(base: Path):
        return {
            path.relative_to(base).as_posix(): _sha(path.read_bytes())
            for path in sorted(base.rglob("*"))
            if path.is_file()
        }

    root_before = snapshot_tree(root)
    comp_before = snapshot_tree(comp)
    out1 = _audit_ok(root, comp, inputs)
    out2 = _audit_ok(root, comp, inputs)
    assert out1 == out2
    assert _canonical(out1) == _canonical(out2)
    assert snapshot_tree(root) == root_before
    assert snapshot_tree(comp) == comp_before
    assert calls == before_calls
    json.dumps(out1, allow_nan=False)
    # Mutating the returned report does not affect later detached audits.
    out1["rows"][16]["plans"]["bundle_plan"]["edit"]["disposition"] = "mutated"
    out3 = _audit_ok(root, comp, inputs)
    assert out3["rows"][16]["plans"]["bundle_plan"]["edit"]["disposition"] == "accepted_match"
    assert out1 != out3


# ---------------------------------------------------------------------------
# Revision 1 regressions: torn start prefix, failed control trace comparison,
# and start-only chronology bounds in noncompleted units.
# ---------------------------------------------------------------------------


def _build_pending_prefix_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str):
    entries = _make_entries(predictions={16: HOLD_PRED}, evidence_positions={16})
    inputs = _build_inputs(monkeypatch, entries)
    _install_fake_arm(monkeypatch)
    root = tmp_path / f"{name}_ledger"
    companion = tmp_path / f"{name}_companion"
    companion.mkdir(parents=True)
    keep_evidence = {
        "bundle-plan.json",
        "0-factual.start.json",
        "0-factual.input.json",
        "0-factual.stdout.bin",
        "0-factual.stderr.bin",
        "0-factual.exchange.json",
        "0-factual.trace.json",
        "0-factual.terminal.json",
        "1-unchanged.start.json",
    }

    def work(pos, ev_dir):
        if pos == 16:
            _complete_unit(ev_dir, companion, 16, inputs)
            for item in list(ev_dir.iterdir()):
                if item.name not in keep_evidence:
                    item.unlink()
            for item in list(companion.iterdir()):
                if item.name != "000016.0-factual.trace.json":
                    item.unlink()
            raise KeyboardInterrupt("synthetic pending prefix")
        return None

    _run_ledger(root, companion, inputs["plan"], work, raises=KeyboardInterrupt)
    return inputs, root, companion


def test_revision1_torn_empty_start_retained_without_successor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs, root, companion = _build_pending_prefix_ledger(tmp_path, monkeypatch, "torn_start")
    ev_dir = root / "evidence" / "000016"
    plan_bytes = (ev_dir / "bundle-plan.json").read_bytes()
    for item in list(ev_dir.iterdir()):
        item.unlink()
    for item in list(companion.iterdir()):
        item.unlink()
    (ev_dir / "bundle-plan.json").write_bytes(plan_bytes)
    (ev_dir / "0-factual.start.json").write_bytes(b"")
    out = _audit_ok(root, companion, inputs)
    row = out["rows"][16]
    assert row["ledger_status"] == "pending"
    assert row["partial_files"] == 2
    assert "plans" not in row and "roles" not in row and "skips" not in row
    # Torn nonempty start is likewise retained as the incomplete final file.
    (ev_dir / "0-factual.start.json").write_bytes(b'{"schema":"torn')
    out2 = _audit_ok(root, companion, inputs)
    assert out2["rows"][16]["partial_files"] == 2
    # An absent start with a successor record remains a fault.
    (ev_dir / "0-factual.start.json").unlink()
    (ev_dir / "0-factual.input.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        _audit_ok(root, companion, inputs)


def test_revision1_control_trace_comparison_failure_partial_retained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs, root, companion = _build_pending_prefix_ledger(tmp_path, monkeypatch, "trace_fail")
    ev_dir = root / "evidence" / "000016"
    (ev_dir / "1-unchanged.start.json").unlink()
    (ev_dir / "0-factual.terminal.json").unlink()
    trace_companion = companion / "000016.0-factual.trace.json"
    original_trace = trace_companion.read_bytes()
    payload = ledger._loads_strict(original_trace, "trace")
    decision = payload["command"]
    trace = ta._synthetic_trace(decision=decision)
    x_values = list(trace.x_m)
    x_values[525] = x_values[525] + 1e-5
    perturbed = type(trace)(
        x_m=tuple(x_values),
        normal_n=trace.normal_n,
        other_normal_n=trace.other_normal_n,
        other_contacts=trace.other_contacts,
    )
    case = discovery.discovery_cases()[16]
    new_payload, _summary = episode_module._trace_payload_and_summary(
        perturbed, case=case, position=16, decision=decision
    )
    new_trace = pilot._strict_bytes(new_payload)
    expected = inputs["entries"][16].expected_evidence
    maxima, reproduced = arm_audit._trace_or_rejection(
        position=16, decision=decision, trace_bytes=new_trace, expected=expected
    )
    assert maxima is None and reproduced is not None
    trace_record_path = ev_dir / "0-factual.trace.json"
    trace_record = _read_json(trace_record_path)
    trace_record["trace_size"] = len(new_trace)
    trace_record["trace_sha256"] = _sha(new_trace)
    _write_json(trace_record_path, trace_record)
    trace_companion.write_bytes(new_trace)
    # Valid recorded trace written before comparison rejection; no terminal.
    out = _audit_ok(root, companion, inputs)
    row = out["rows"][16]
    assert row["ledger_status"] == "pending"
    assert row["partial_files"] >= 8 and row["orphan_companions"] == []
    assert "plans" not in row and "roles" not in row and "skips" not in row
    # A torn 15-byte failed terminal likewise retains the validated trace.
    (ev_dir / "0-factual.terminal.json").write_bytes(b"0123456789abcde")
    out2 = _audit_ok(root, companion, inputs)
    row2 = out2["rows"][16]
    assert row2["ledger_status"] == "pending"
    assert row2["partial_files"] >= 9
    assert "plans" not in row2 and "roles" not in row2


def test_revision1_start_only_chronology(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs, root, companion = _build_pending_prefix_ledger(tmp_path, monkeypatch, "chronology")
    ev_dir = root / "evidence" / "000016"
    unchanged_path = ev_dir / "1-unchanged.start.json"
    original_unchanged_raw = unchanged_path.read_bytes()
    original_unchanged = _read_json(unchanged_path)
    factual_terminal = _read_json(ev_dir / "0-factual.terminal.json")
    baseline = _audit_ok(root, companion, inputs)
    assert baseline["rows"][16]["ledger_status"] == "pending"

    # Complete unchanged start at pending cutoff: different effective deadline.
    obj = copy.deepcopy(original_unchanged)
    obj["effective_deadline"] = obj["effective_deadline"] + 1.0
    _write_json(unchanged_path, obj)
    with pytest.raises(ValueError):
        _audit_ok(root, companion, inputs)
    # 2001 UTC start before ledger intent.
    obj = copy.deepcopy(original_unchanged)
    obj["started_utc"] = "2001-01-01T00:00:00.000000Z"
    _write_json(unchanged_path, obj)
    with pytest.raises(ValueError):
        _audit_ok(root, companion, inputs)
    # Monotonic overlap with the completed factual arm.
    obj = copy.deepcopy(original_unchanged)
    obj["monotonic_start"] = factual_terminal["completed_monotonic"] - 0.5
    _write_json(unchanged_path, obj)
    with pytest.raises(ValueError):
        _audit_ok(root, companion, inputs)
    unchanged_path.write_bytes(original_unchanged_raw)


def test_revision1_first_partial_arm_start_bounds_and_late_exchange(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs, root, companion = _build_pending_prefix_ledger(tmp_path, monkeypatch, "first_arm")
    ev_dir = root / "evidence" / "000016"
    factual_names = (
        "0-factual.start.json",
        "0-factual.input.json",
        "0-factual.stdout.bin",
        "0-factual.stderr.bin",
        "0-factual.exchange.json",
        "0-factual.trace.json",
    )
    saved_factual = {name: (ev_dir / name).read_bytes() for name in factual_names}
    plan_bytes = (ev_dir / "bundle-plan.json").read_bytes()
    for item in list(ev_dir.iterdir()):
        if item.name not in {"bundle-plan.json", "0-factual.start.json"}:
            item.unlink()
    for item in list(companion.iterdir()):
        item.unlink()
    assert (ev_dir / "bundle-plan.json").read_bytes() == plan_bytes
    first_start = ev_dir / "0-factual.start.json"
    first_start_raw = saved_factual["0-factual.start.json"]
    first_start.write_bytes(first_start_raw)
    # Valid start alone is an incomplete prefix (no completion inferred).
    first_out = _audit_ok(root, companion, inputs)
    assert first_out["rows"][16]["ledger_status"] == "pending"
    assert "plans" not in first_out["rows"][16]
    start_obj = _read_json(first_start)
    # Equal cutoff (start not strictly before deadline) rejected.
    bad = copy.deepcopy(start_obj)
    bad["effective_deadline"] = bad["monotonic_start"]
    _write_json(first_start, bad)
    with pytest.raises(ValueError):
        _audit_ok(root, companion, inputs)
    # Deadline beyond start + 300 s rejected.
    bad = copy.deepcopy(start_obj)
    bad["effective_deadline"] = bad["monotonic_start"] + arm.MAX_ARM_S + 0.5
    _write_json(first_start, bad)
    with pytest.raises(ValueError):
        _audit_ok(root, companion, inputs)
    first_start.write_bytes(first_start_raw)

    # Valid late partial exchange bytes remain an accepted incomplete prefix.
    for name in (
        "0-factual.start.json",
        "0-factual.input.json",
        "0-factual.stdout.bin",
        "0-factual.stderr.bin",
    ):
        (ev_dir / name).write_bytes(saved_factual[name])
    (ev_dir / "0-factual.exchange.json").write_bytes(
        saved_factual["0-factual.exchange.json"][:15]
    )
    late = _audit_ok(root, companion, inputs)
    row = late["rows"][16]
    assert row["ledger_status"] == "pending"
    assert row["partial_files"] == 6
    assert "plans" not in row and "roles" not in row
