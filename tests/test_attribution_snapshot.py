"""Focused synthetic-fixture tests for PRISM-TASK-0021 attribution snapshot handoff.

No simulator, worker, model, diagnostic acquisition or real archive write is used.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable

import pytest

from prism import attribution_snapshot as snapshot_module
from prism import discovery as discovery_module
from prism import pilot

CASES = discovery_module.discovery_cases()
PRE_ACTION_NAMES = snapshot_module._PRE_ACTION_NAMES
EXPECTED_NAMES = snapshot_module._EXPECTED_NAMES
EVIDENCE_NAMES = snapshot_module._REQUIRED_NAMES

# Three explicit ineligible archive states retained for coverage.
# position -> (primary status, verification status, replay state, primary diag, verification diag)
SPECIAL_STATES = {
    30: (
        "interrupted",
        "not_eligible",
        "not_eligible",
        {"type": "Interrupted", "reason": "intent without committed terminal"},
        None,
    ),
    31: (
        "completed",
        "failed",
        "unavailable",
        None,
        {"type": "Failed", "reason": "episode deadline"},
    ),
    32: (
        "completed",
        "completed",
        "mismatched",
        None,
        None,
    ),
}
INELIGIBLE_POSITIONS = frozenset(SPECIAL_STATES)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _raw_files(position: int, case: discovery_module.DiscoveryCase) -> dict[str, bytes]:
    observation = b"PRISM-RGB1\n" + bytes([position % 251 + 1]) * (320 * 320 * 3)
    action_stdin = pilot._prediction_payload({"boxes": [], "labels": [], "scores": []})
    return {
        "case.json": case.to_bytes(),
        "world.xml": f'<mujoco model="fixture-{position:06d}"/>'.encode("ascii"),
        "geometry.json": pilot._strict_bytes(
            {"case_digest": case.digest, "position": position, "fixture": True}
        ),
        "observation.bin": observation,
        "action_stdin.json": action_stdin,
        "decision.json": f'{{"fixture_decision":{position}}}'.encode("ascii"),
        "trace.json": f'{{"fixture_trace":{position}}}'.encode("ascii"),
    }


def _reference_list(position: int, raw: dict[str, bytes]) -> list[dict[str, Any]]:
    return [
        {
            "path": f"evidence/{position:06d}/{name}",
            "bytes": len(raw[name]),
            "sha256": _sha(raw[name]),
        }
        for name in EVIDENCE_NAMES
    ]


def _manifest_of(references: list[dict[str, Any]]) -> str:
    clean = [
        {"path": entry["path"], "bytes": entry["bytes"], "sha256": entry["sha256"]}
        for entry in references
    ]
    return _sha(pilot._strict_bytes(clean))


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def build_fixture(
    root: Path,
    *,
    file_overrides: dict[tuple[int, str], bytes] | None = None,
    primary_hook: Callable[[dict[str, Any]], None] | None = None,
    report_hook: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    overrides = file_overrides or {}
    raw_by_position: dict[int, dict[str, bytes]] = {}
    units: list[dict[str, Any]] = []
    for position, case in enumerate(CASES):
        raw = _raw_files(position, case)
        for (override_position, name), data in overrides.items():
            if override_position == position:
                raw[name] = data
        raw_by_position[position] = raw
        if position in SPECIAL_STATES:
            status, _verification_status, _replay_state, primary_diag, _verif_diag = (
                SPECIAL_STATES[position]
            )
            if status == "interrupted":
                refs = _reference_list(position, raw)[:2]
            else:
                refs = [
                    {
                        "path": f"evidence/{position:06d}/{name}",
                        "bytes": 999,
                        "sha256": _sha(f"absent-{position}-{name}".encode("ascii")),
                    }
                    for name in EVIDENCE_NAMES
                ]
            unit = {
                "position": position,
                "status": status,
                "diagnostic": primary_diag,
                "invocation": 1,
                "unit_sha256": case.digest,
                "evidence": refs,
            }
        else:
            refs = _reference_list(position, raw)
            unit = {
                "position": position,
                "status": "completed",
                "diagnostic": None,
                "invocation": 1,
                "unit_sha256": case.digest,
                "evidence": refs,
            }
            for name in EVIDENCE_NAMES:
                _write(
                    root
                    / snapshot_module.PRIMARY_EVIDENCE_ROOT
                    / f"{position:06d}"
                    / name,
                    raw[name],
                )
        units.append(unit)

    primary_doc: dict[str, Any] = {
        "schema": "prism-discovery-runner-report-v1",
        "version": 1,
        "task": "PRISM-TASK-0018",
        "role": "primary",
        "ledger": {"units": units},
    }
    if primary_hook is not None:
        primary_hook(primary_doc)
    primary_bytes = pilot._strict_bytes(primary_doc)
    primary_sha = _sha(primary_bytes)
    primary_path = root / snapshot_module.PRIMARY_REPORT_REL
    _write(primary_path, primary_bytes)

    rows: list[dict[str, Any]] = []
    for position, case in enumerate(CASES):
        if position in SPECIAL_STATES:
            status, verification_status, replay_state, primary_diag, verif_diag = (
                SPECIAL_STATES[position]
            )
        else:
            status = verification_status = "completed"
            replay_state = "matched"
            primary_diag = verif_diag = None
        unit = units[position]
        references = unit["evidence"]
        primary_outcome = (
            {
                "decision": "HOLD" if position % 2 == 0 else "GO",
                "target_contact": position % 3 == 0,
                "success": position % 5 == 0,
            }
            if status == "completed"
            else None
        )
        verification_outcome = (
            {"decision": "GO", "target_contact": False, "success": False}
            if verification_status == "completed"
            else None
        )
        rows.append(
            {
                "position": position,
                "case_digest": case.digest,
                "route": "absent" if position % 7 == 0 else "on_route",
                "stratum": "control" if position % 2 == 0 else "partial",
                "primary": {
                    "ordinal": position,
                    "status": status,
                    "diagnostic": primary_diag,
                    "invocation": 1,
                    "evidence": {
                        "count": len(references),
                        "manifest_sha256": _manifest_of(references),
                    },
                    "outcome": primary_outcome,
                },
                "verification": {
                    "ordinal": position if verification_status != "not_eligible" else None,
                    "status": verification_status,
                    "diagnostic": verif_diag,
                    "invocation": 2 if verification_status == "completed" else None,
                    "evidence": {
                        "count": 16 if verification_status == "completed" else 0,
                        "manifest_sha256": _sha(f"verification-{position}".encode("ascii")),
                    },
                    "outcome": verification_outcome,
                },
                "replay": {
                    "state": replay_state,
                    "mismatches": ["prediction"] if replay_state == "mismatched" else [],
                    "max_errors": None,
                },
            }
        )
    report_doc: dict[str, Any] = {
        "schema": snapshot_module.REPORT_SCHEMA,
        "version": 1,
        "task": "PRISM-TASK-0020",
        "source": {
            "audit_roles": {
                "primary": {
                    "report_path": snapshot_module.PRIMARY_REPORT_REL,
                    "report_sha256": primary_sha,
                }
            },
            "audit_anchors": {"primary_report": primary_sha},
        },
        "rows": rows,
    }
    if report_hook is not None:
        report_hook(report_doc)
    report_sha = _sha(pilot._strict_bytes(report_doc))
    return {
        "root": root,
        "report": report_doc,
        "report_sha": report_sha,
        "primary_doc": primary_doc,
        "primary_sha": primary_sha,
        "raw_by_position": raw_by_position,
    }


def _entries(fixture: dict[str, Any]) -> tuple[snapshot_module.SnapshotEntry, ...]:
    return snapshot_module._build_snapshots(
        fixture["root"],
        fixture["report"],
        fixture["report_sha"],
        fixture["primary_sha"],
    )


def _all_json_primitives(value: object) -> None:
    if type(value) is dict:
        assert all(type(key) is str for key in value)
        for item in value.values():
            _all_json_primitives(item)
    elif type(value) is list:
        for item in value:
            _all_json_primitives(item)
    else:
        assert type(value) in (str, int, bool) or value is None


def test_public_load_is_zero_argument_and_requests_one_fresh_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect

    assert list(inspect.signature(snapshot_module.load_snapshots).parameters) == []
    calls: list[int] = []

    def fake_report() -> dict[str, Any]:
        calls.append(1)
        return {"schema": "not-the-accepted-report"}

    monkeypatch.setattr(snapshot_module.report_module, "discovery_report", fake_report)
    for expected_calls in (1, 2):
        with pytest.raises(ValueError, match="canonical SHA-256 mismatch"):
            snapshot_module.load_snapshots()
        assert len(calls) == expected_calls


def test_dispositions_order_eligibility_and_no_partial_payloads(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path / "root")
    entries = _entries(fixture)
    assert type(entries) is tuple and len(entries) == 40
    assert [entry.position for entry in entries] == list(range(40))
    for position, (entry, case) in enumerate(zip(entries, CASES)):
        assert entry.case_digest == case.digest
        assert entry.eligible is (position not in INELIGIBLE_POSITIONS)
        assert entry.primary_status == (
            SPECIAL_STATES[position][0] if position in SPECIAL_STATES else "completed"
        )
        assert entry.replay_state == (
            SPECIAL_STATES[position][2] if position in SPECIAL_STATES else "matched"
        )
        assert len(entry.primary_evidence_manifest_sha256) == 64
        if entry.eligible:
            assert entry.reason is None
            assert entry.snapshot is not None and entry.expected_evidence is not None
            assert entry.diagnostic_type is None and entry.diagnostic_reason is None
            raw = fixture["raw_by_position"][position]
            assert entry.snapshot.case_json == raw["case.json"]
            assert entry.snapshot.world_xml == raw["world.xml"]
            assert entry.snapshot.geometry_json == raw["geometry.json"]
            assert entry.snapshot.observation_bin == raw["observation.bin"]
            assert entry.snapshot.action_stdin_json == raw["action_stdin.json"]
            assert entry.expected_evidence.decision_json == raw["decision.json"]
            assert entry.expected_evidence.trace_json == raw["trace.json"]
        else:
            assert entry.snapshot is None and entry.expected_evidence is None
            assert entry.reason is not None
            assert not hasattr(entry, "outcome")
            assert not hasattr(entry, "command")
    interrupted = entries[30]
    assert interrupted.reason == "primary_interrupted"
    assert interrupted.diagnostic_type == "Interrupted"
    assert interrupted.diagnostic_reason == "intent without committed terminal"
    unavailable = entries[31]
    assert unavailable.reason == "verification_failed"
    assert unavailable.diagnostic_type == "Failed"
    assert unavailable.diagnostic_reason == "episode deadline"
    mismatched = entries[32]
    assert mismatched.reason == "replay_mismatched"
    assert mismatched.diagnostic_type is None
    # Ineligible positions never had files on disk; successful load proves non-inspection.
    for position in INELIGIBLE_POSITIONS:
        assert not (fixture["root"] / snapshot_module.PRIMARY_EVIDENCE_ROOT / f"{position:06d}").exists()


def test_frozen_immutability_and_manifest_detachment(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path / "root")
    entries = _entries(fixture)
    assert dataclasses.is_dataclass(entries[0])
    assert type(entries[0]).__slots__ == (
        "position",
        "case_digest",
        "primary_status",
        "replay_state",
        "eligible",
        "primary_evidence_manifest_sha256",
        "reason",
        "diagnostic_type",
        "diagnostic_reason",
        "snapshot",
        "expected_evidence",
    )
    for obj, field in (
        (entries[0], "eligible"),
        (entries[0].snapshot, "world_xml"),
        (entries[0].expected_evidence, "trace_json"),
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(obj, field, b"changed")
    assert type(entries[0].snapshot.world_xml) is bytes
    manifest = snapshot_module.snapshot_manifest(entries)
    fresh = snapshot_module.snapshot_manifest(entries)
    assert manifest == fresh
    manifest["counts"]["total"] = 0
    manifest["dispositions"][0]["position"] = 99
    manifest["dispositions"][0]["pre_action_files"]["case.json"]["size"] = 0
    assert snapshot_module.snapshot_manifest(entries) == fresh
    assert entries[0].position == 0
    assert snapshot_module._sha(entries[0].snapshot.case_json) == fresh["dispositions"][0][
        "pre_action_files"
    ]["case.json"]["sha256"]


def test_manifest_schema_counts_references_and_snapshot_id(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path / "root")
    entries = _entries(fixture)
    manifest = snapshot_module.snapshot_manifest(entries)
    assert manifest["schema"] == snapshot_module.SCHEMA
    assert manifest["version"] == snapshot_module.VERSION
    assert manifest["task"] == "PRISM-TASK-0021"
    assert manifest["scope"]["development_only"] is True
    assert manifest["source_anchors"] == {
        "discovery_report_canonical_sha256": snapshot_module.REPORT_CANONICAL_SHA256,
        "primary_report_path": snapshot_module.PRIMARY_REPORT_REL,
        "primary_report_sha256": snapshot_module.PRIMARY_REPORT_SHA256,
        "primary_evidence_root": snapshot_module.PRIMARY_EVIDENCE_ROOT,
    }
    assert "eligible iff" in manifest["eligibility_rule"]
    assert manifest["counts"] == {
        "total": 40,
        "eligible": 37,
        "ineligible": 3,
        "primary_status": {"completed": 39, "interrupted": 1},
        "replay_state": {"matched": 37, "mismatched": 1, "not_eligible": 1, "unavailable": 1},
    }
    assert len(manifest["dispositions"]) == 40
    _all_json_primitives(manifest)
    serialized = pilot._strict_bytes(manifest)
    for position, entry in enumerate(entries):
        disposition = manifest["dispositions"][position]
        assert disposition["position"] == position
        assert disposition["case_digest"] == entry.case_digest
        assert disposition["primary_status"] == entry.primary_status
        assert disposition["replay_state"] == entry.replay_state
        assert disposition["eligible"] is entry.eligible
        assert disposition["reason"] == entry.reason
        assert disposition["diagnostic_type"] == entry.diagnostic_type
        assert disposition["diagnostic_reason"] == entry.diagnostic_reason
        assert (
            disposition["primary_evidence_manifest_sha256"]
            == entry.primary_evidence_manifest_sha256
        )
        if not entry.eligible:
            assert disposition["snapshot_id"] is None
            assert disposition["pre_action_files"] is None
            assert disposition["expected_files"] is None
            continue
        snapshot = entry.snapshot
        assert snapshot is not None and entry.expected_evidence is not None
        named = {
            "case.json": _sha(snapshot.case_json),
            "world.xml": _sha(snapshot.world_xml),
            "geometry.json": _sha(snapshot.geometry_json),
            "observation.bin": _sha(snapshot.observation_bin),
            "action_stdin.json": _sha(snapshot.action_stdin_json),
        }
        expected_id = _sha(pilot._strict_bytes(named))
        assert disposition["snapshot_id"] == expected_id
        assert set(disposition["pre_action_files"]) == set(PRE_ACTION_NAMES)
        for name, digest in named.items():
            assert disposition["pre_action_files"][name] == {
                "sha256": digest,
                "size": len(getattr(snapshot, name.replace(".", "_"))),
            }
            assert entry.snapshot.__getattribute__(name.replace(".", "_"))
        assert set(disposition["expected_files"]) == set(EXPECTED_NAMES)
        assert disposition["expected_files"]["decision.json"] == {
            "sha256": _sha(entry.expected_evidence.decision_json),
            "size": len(entry.expected_evidence.decision_json),
        }
        assert disposition["expected_files"]["trace.json"] == {
            "sha256": _sha(entry.expected_evidence.trace_json),
            "size": len(entry.expected_evidence.trace_json),
        }
        # Raw payload byte strings never appear serialized in the manifest.
        assert snapshot.world_xml not in serialized
        assert snapshot.case_json not in serialized
        assert entry.expected_evidence.decision_json not in serialized


def test_snapshot_id_independent_of_expected_evidence_outcomes_and_paths(
    tmp_path: Path,
) -> None:
    fixture_a = build_fixture(tmp_path / "path-a")
    fixture_b = build_fixture(
        tmp_path / "path-b",
        file_overrides={
            (0, "decision.json"): b'{"different_expected":true}',
            (0, "trace.json"): b'{"different_trace":1}',
        },
        primary_hook=lambda doc: [
            unit.__setitem__("invocation", 99) for unit in doc["ledger"]["units"]
        ],
        report_hook=lambda report: [
            row["primary"].__setitem__("outcome", {"decision": "HOLD", "success": False})
            for row in report["rows"]
        ],
    )
    entries_a = _entries(fixture_a)
    entries_b = _entries(fixture_b)
    manifest_a = snapshot_module.snapshot_manifest(entries_a)
    manifest_b = snapshot_module.snapshot_manifest(entries_b)
    assert entries_a[0].primary_evidence_manifest_sha256 != entries_b[0].primary_evidence_manifest_sha256
    for position in range(40):
        if entries_a[position].eligible:
            disp_a = manifest_a["dispositions"][position]
            disp_b = manifest_b["dispositions"][position]
            assert disp_a["snapshot_id"] == disp_b["snapshot_id"]
            assert disp_a["pre_action_files"] == disp_b["pre_action_files"]
            assert entries_a[position].snapshot == entries_b[position].snapshot
    assert (
        manifest_a["dispositions"][0]["expected_files"]["decision.json"]["sha256"]
        != manifest_b["dispositions"][0]["expected_files"]["decision.json"]["sha256"]
    )
    assert (
        entries_a[0].snapshot.world_xml not in entries_a[0].expected_evidence.decision_json
    )
    assert set(entries_a[0].snapshot.__slots__) == {
        "case_json",
        "world_xml",
        "geometry_json",
        "observation_bin",
        "action_stdin_json",
    }
    assert set(entries_a[0].expected_evidence.__slots__) == {"decision_json", "trace_json"}


def test_anchor_drift_and_invalid_report_state_are_errors(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path / "root")
    root, report, report_sha, primary_sha = (
        fixture["root"],
        fixture["report"],
        fixture["report_sha"],
        fixture["primary_sha"],
    )
    with pytest.raises(ValueError, match="discovery report canonical SHA-256 mismatch"):
        snapshot_module._build_snapshots(root, report, "0" * 64, primary_sha)

    def wrong_source(report_doc: dict[str, Any]) -> None:
        report_doc["source"]["audit_roles"]["primary"]["report_sha256"] = "f" * 64

    drift_source = build_fixture(tmp_path / "drift-source", report_hook=wrong_source)
    with pytest.raises(ValueError, match="primary report SHA-256 anchor mismatch"):
        _entries(drift_source)

    def wrong_both(report_doc: dict[str, Any]) -> None:
        report_doc["source"]["audit_roles"]["primary"]["report_sha256"] = "f" * 64
        report_doc["source"]["audit_anchors"]["primary_report"] = "f" * 64

    drift_primary = build_fixture(tmp_path / "drift-primary", report_hook=wrong_both)
    # The report points at a wrong primary anchor and the primary file is also checked against it.
    with pytest.raises(ValueError, match="primary report SHA-256 mismatch"):
        snapshot_module._build_snapshots(
            drift_primary["root"],
            drift_primary["report"],
            drift_primary["report_sha"],
            "f" * 64,
        )

    def wrong_path(report_doc: dict[str, Any]) -> None:
        report_doc["source"]["audit_roles"]["primary"]["report_path"] = "artifacts/other.json"

    path_drift = build_fixture(tmp_path / "path-drift", report_hook=wrong_path)
    with pytest.raises(ValueError, match="primary report path anchor mismatch"):
        _entries(path_drift)

    def bad_status(report_doc: dict[str, Any]) -> None:
        report_doc["rows"][0]["primary"]["status"] = "banana"

    bad_state = build_fixture(tmp_path / "bad-status", report_hook=bad_status)
    with pytest.raises(ValueError, match="unrecognized primary status"):
        _entries(bad_state)

    def bad_replay(report_doc: dict[str, Any]) -> None:
        report_doc["rows"][0]["replay"]["state"] = "inferred"

    bad_replay_fixture = build_fixture(tmp_path / "bad-replay", report_hook=bad_replay)
    with pytest.raises(ValueError, match="unrecognized replay state"):
        _entries(bad_replay_fixture)


def test_identity_order_types_and_reference_binding_rejected(tmp_path: Path) -> None:
    def check_rejected(name: str, *, primary_hook=None, report_hook=None, match: str):
        fixture = build_fixture(
            tmp_path / name, primary_hook=primary_hook, report_hook=report_hook
        )
        with pytest.raises(ValueError, match=match):
            _entries(fixture)

    check_rejected(
        "row-order",
        report_hook=lambda doc: doc["rows"].__setitem__(
            0, {**doc["rows"][1], "position": 0}
        ),
        match="report row case digest mismatch",
    )
    check_rejected(
        "row-position",
        report_hook=lambda doc: doc["rows"][0].__setitem__("position", True),
        match="report row position mismatch",
    )
    check_rejected(
        "primary-ordinal",
        report_hook=lambda doc: doc["rows"][0]["primary"].__setitem__("ordinal", 1),
        match="primary ordinal mismatch",
    )
    check_rejected(
        "unit-swap",
        primary_hook=lambda doc: doc["ledger"]["units"].__setitem__(
            slice(0, 2), [doc["ledger"]["units"][1], doc["ledger"]["units"][0]]
        ),
        match="primary unit position mismatch",
    )
    check_rejected(
        "unit-digest",
        primary_hook=lambda doc: doc["ledger"]["units"][0].__setitem__(
            "unit_sha256", "0" * 64
        ),
        match="primary unit digest mismatch",
    )
    check_rejected(
        "unit-status",
        primary_hook=lambda doc: doc["ledger"]["units"][0].__setitem__(
            "status", "failed"
        ),
        match="primary unit status disagrees with report",
    )
    check_rejected(
        "position-swapped-path",
        primary_hook=lambda doc: doc["ledger"]["units"][0]["evidence"][1].__setitem__(
            "path", "evidence/000001/world.xml"
        ),
        match="outside canonical layout",
    )
    check_rejected(
        "traversal-path",
        primary_hook=lambda doc: doc["ledger"]["units"][0]["evidence"][1].__setitem__(
            "path", "evidence/000000/../000001/world.xml"
        ),
        match="unexpected primary evidence reference name|outside canonical layout",
    )
    check_rejected(
        "unknown-name",
        primary_hook=lambda doc: doc["ledger"]["units"][0]["evidence"][1].__setitem__(
            "path", "evidence/000000/other.bin"
        ),
        match="unexpected primary evidence reference name",
    )
    check_rejected(
        "duplicate-reference",
        primary_hook=lambda doc: doc["ledger"]["units"][0]["evidence"].append(
            copy.deepcopy(doc["ledger"]["units"][0]["evidence"][0])
        ),
        match="duplicate primary evidence reference",
    )
    check_rejected(
        "boolean-size",
        primary_hook=lambda doc: doc["ledger"]["units"][0]["evidence"][0].__setitem__(
            "bytes", True
        ),
        match="invalid primary evidence byte size",
    )
    check_rejected(
        "upper-sha",
        primary_hook=lambda doc: doc["ledger"]["units"][0]["evidence"][0].__setitem__(
            "sha256", "A" * 64
        ),
        match="invalid primary evidence SHA-256",
    )
    check_rejected(
        "size-drift",
        primary_hook=lambda doc: doc["ledger"]["units"][0]["evidence"][1].__setitem__(
            "bytes", doc["ledger"]["units"][0]["evidence"][1]["bytes"] + 1
        ),
        match="size mismatch",
    )
    check_rejected(
        "missing-reference",
        primary_hook=lambda doc: doc["ledger"]["units"][0].__setitem__(
            "evidence", doc["ledger"]["units"][0]["evidence"][:-1]
        ),
        match="missing required primary evidence",
    )


def test_manifest_digest_must_match_reference_list(tmp_path: Path) -> None:
    def reorder(report_doc: dict[str, Any]) -> None:
        report_doc["rows"][0]["primary"]["evidence"]["manifest_sha256"] = "0" * 64

    fixture = build_fixture(tmp_path / "root", report_hook=reorder)
    with pytest.raises(ValueError, match="primary evidence manifest digest mismatch"):
        _entries(fixture)


def test_swapped_bytes_and_missing_file_rejected_with_context(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path / "swap")
    evidence = fixture["root"] / snapshot_module.PRIMARY_EVIDENCE_ROOT
    first = evidence / "000000" / "world.xml"
    second = evidence / "000001" / "world.xml"
    first_data, second_data = first.read_bytes(), second.read_bytes()
    first.write_bytes(second_data)
    second.write_bytes(first_data)
    with pytest.raises(ValueError, match="position 0.*primary evidence world.xml.*SHA-256 mismatch"):
        _entries(fixture)

    missing_fixture = build_fixture(tmp_path / "missing")
    (missing_fixture["root"] / snapshot_module.PRIMARY_EVIDENCE_ROOT / "000000" / "case.json").unlink()
    with pytest.raises(ValueError, match="position 0.*primary evidence case.json.*missing|inaccessible"):
        _entries(missing_fixture)


def test_hardlink_and_symlink_refused(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path / "hardlink")
    target = fixture["root"] / snapshot_module.PRIMARY_EVIDENCE_ROOT / "000000" / "world.xml"
    alias = tmp_path / "hardlink-alias.bin"
    os.link(target, alias)
    with pytest.raises(ValueError, match="primary evidence world.xml must not be hard-linked"):
        _entries(fixture)

    link_fixture = build_fixture(tmp_path / "symlink")
    link_path = (
        link_fixture["root"]
        / snapshot_module.PRIMARY_EVIDENCE_ROOT
        / "000000"
        / "world.xml"
    )
    outside = tmp_path / "outside-world.xml"
    outside.write_bytes(link_path.read_bytes())
    link_path.unlink()
    try:
        os.symlink(outside, link_path)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation unavailable on this host")
    with pytest.raises(ValueError, match="link or junction"):
        _entries(link_fixture)


@pytest.mark.parametrize(
    ("name", "contents", "match"),
    ids=["case-trailing", "observation-bad-header", "observation-short", "action-trailing", "action-extra"],
    argvalues=[
        (
            "case.json",
            CASES[0].to_bytes() + b"\n",
            "case.json canonical decode rejected",
        ),
        (
            "observation.bin",
            b"WRONG-HEADER\n" + bytes(307200),
            "observation.bin codec rejected",
        ),
        (
            "observation.bin",
            b"PRISM-RGB1\n" + bytes(10),
            "observation.bin codec rejected",
        ),
        (
            "action_stdin.json",
            pilot._prediction_payload({"boxes": [], "labels": [], "scores": []}) + b"\n",
            "action_stdin.json is not canonical prediction-only bytes",
        ),
        (
            "action_stdin.json",
            b'{"boxes":[],"labels":[],"scores":[],"extra":1}',
            "action_stdin.json validation rejected",
        ),
    ],
)
def test_canonical_content_validators_reject_noncanonical_bytes(
    tmp_path: Path, name: str, contents: bytes, match: str
) -> None:
    fixture = build_fixture(
        tmp_path / "content", file_overrides={(0, name): contents}
    )
    with pytest.raises(ValueError, match=match):
        _entries(fixture)
