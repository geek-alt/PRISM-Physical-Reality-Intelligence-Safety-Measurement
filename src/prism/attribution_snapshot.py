"""PRISM-TASK-0021: immutable private pre-action evidence handoff.

Read-only reconstruction recipe over the anchored discovery v1 archive. No simulator,
worker, model, detector, WORLD, writes, caches or caller-selected files. The private
snapshots are not a native memory snapshot or proof of factual reproduction.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prism import detector as detector_module
from prism import discovery as discovery_module
from prism import discovery_audit as audit_module
from prism import discovery_report as report_module
from prism import pilot as pilot_module
from prism.discovery import DiscoveryCase
from prism.observation import Observation

__all__ = ("load_snapshots", "snapshot_manifest")

TASK = "PRISM-TASK-0021"
SCHEMA = "prism-attribution-snapshot-manifest-v1"
VERSION = 1
ROOT = Path(__file__).resolve().parents[2]
REPORT_CANONICAL_SHA256 = (
    "48984f62e5a39b1be01b774cc4a06ef6f9b2e86eaed4763cef823c530bac584d"
)
PRIMARY_REPORT_REL = "artifacts/discovery-review-02/primary.json"
PRIMARY_REPORT_SHA256 = (
    "1b12f6a25830dfcc0e128a63811ac65c080762eca5f0324d23502a6d42197c43"
)
PRIMARY_EVIDENCE_ROOT = "artifacts/discovery-v1/primary/evidence"
REPORT_SCHEMA = "prism-discovery-report-v1"

_CASES = discovery_module.discovery_cases()
_PRIMARY_STATUSES = frozenset({"completed", "failed", "interrupted", "unstarted", "pending"})
_VERIFICATION_STATUSES = _PRIMARY_STATUSES | {"not_eligible"}
_REPLAY_STATES = frozenset({"matched", "mismatched", "unavailable", "not_eligible"})
_EVIDENCE_NAMES = frozenset(
    {
        "case.json",
        "world.xml",
        "geometry.json",
        "observation.bin",
        "mask.npy",
        "visibility.json",
        "detector_stdout.bin",
        "detector_stderr.bin",
        "inference.json",
        "action_stdin.json",
        "action_stdout.bin",
        "action_stderr.bin",
        "action.json",
        "decision.json",
        "trace.json",
        "result.json",
    }
)
_PRE_ACTION_NAMES = (
    "case.json",
    "world.xml",
    "geometry.json",
    "observation.bin",
    "action_stdin.json",
)
_EXPECTED_NAMES = ("decision.json", "trace.json")
_REQUIRED_NAMES = _PRE_ACTION_NAMES + _EXPECTED_NAMES


@dataclass(frozen=True, slots=True)
class PreActionSnapshot:
    case_json: bytes
    world_xml: bytes
    geometry_json: bytes
    observation_bin: bytes
    action_stdin_json: bytes


@dataclass(frozen=True, slots=True)
class ExpectedEvidence:
    decision_json: bytes
    trace_json: bytes


@dataclass(frozen=True, slots=True)
class SnapshotEntry:
    position: int
    case_digest: str
    primary_status: str
    replay_state: str
    eligible: bool
    primary_evidence_manifest_sha256: str
    reason: str | None
    diagnostic_type: str | None
    diagnostic_reason: str | None
    snapshot: PreActionSnapshot | None
    expected_evidence: ExpectedEvidence | None


def _fail(context: str, message: str) -> None:
    raise ValueError(f"{context}: {message}")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_hex64(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _diagnostic(view: dict[str, Any], context: str, what: str) -> tuple[str | None, str | None]:
    value = view.get("diagnostic")
    if value is None:
        return None, None
    if type(value) is not dict or set(value) != {"type", "reason"}:
        _fail(context, f"{what} diagnostic fields mismatch")
    kind = value["type"]
    reason = value["reason"]
    if type(kind) is not str or type(reason) is not str:
        _fail(context, f"{what} diagnostic type/reason must be strings")
    return kind, reason


def _clean_references(
    entries: object, position: int, context: str
) -> tuple[dict[str, dict[str, Any]], str]:
    if type(entries) is not list:
        _fail(context, "primary evidence references must be a list")
    prefix = f"evidence/{position:06d}/"
    clean: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if type(entry) is not dict or set(entry) != {"path", "bytes", "sha256"}:
            _fail(context, "primary evidence reference fields mismatch")
        path = entry["path"]
        if type(path) is not str or not path.startswith(prefix):
            _fail(context, "primary evidence reference outside canonical layout")
        name = path[len(prefix):]
        if name not in _EVIDENCE_NAMES or "/" in name or "\\" in name:
            _fail(context, f"unexpected primary evidence reference name {name!r}")
        if name in by_name:
            _fail(context, f"duplicate primary evidence reference {name}")
        size = entry["bytes"]
        digest = entry["sha256"]
        if not _is_int(size) or size < 0:
            _fail(context, f"invalid primary evidence byte size for {name}")
        if not _is_hex64(digest):
            _fail(context, f"invalid primary evidence SHA-256 for {name}")
        cleaned = {"path": prefix + name, "bytes": size, "sha256": digest}
        clean.append(cleaned)
        by_name[name] = cleaned
    manifest_sha = _sha(pilot_module._strict_bytes(clean))
    return by_name, manifest_sha


def _read_evidence(
    root: Path, position: int, name: str, reference: dict[str, Any], context: str
) -> bytes:
    relative = f"{PRIMARY_EVIDENCE_ROOT}/{position:06d}/{name}"
    data = audit_module._anchored_bytes(
        root,
        relative,
        reference["sha256"],
        context,
        f"primary evidence {name}",
    )
    if len(data) != reference["bytes"]:
        _fail(
            context,
            f"primary evidence {name} size mismatch: expected {reference['bytes']}, got {len(data)}",
        )
    return data


def _validate_case_bytes(case: DiscoveryCase, data: bytes, context: str) -> None:
    try:
        parsed = DiscoveryCase.from_bytes(data)
    except (TypeError, ValueError) as exc:
        _fail(context, f"case.json canonical decode rejected: {exc}")
    if parsed != case or parsed.to_bytes() != data:
        _fail(context, "case.json canonical round trip mismatch")


def _validate_observation_bytes(data: bytes, context: str) -> None:
    try:
        observation = Observation.from_bytes(data)
        encoded = observation.to_bytes()
    except (TypeError, ValueError) as exc:
        _fail(context, f"observation.bin codec rejected: {exc}")
    if encoded != data:
        _fail(context, "observation.bin codec round trip mismatch")


def _validate_action_input_bytes(data: bytes, context: str) -> None:
    try:
        parsed = pilot_module._parse_strict_json(data, single_line=False)
        clean = detector_module.validate_prediction(parsed)
        payload = pilot_module._prediction_payload(clean)
    except (TypeError, ValueError) as exc:
        _fail(context, f"action_stdin.json validation rejected: {exc}")
    if payload != data:
        _fail(context, "action_stdin.json is not canonical prediction-only bytes")


def _build_snapshots(
    root: Path,
    report: object,
    report_anchor: str,
    primary_anchor: str,
    primary_rel: str = PRIMARY_REPORT_REL,
    cases: tuple[DiscoveryCase, ...] = _CASES,
) -> tuple[SnapshotEntry, ...]:
    context = "attribution snapshot"
    if type(report) is not dict:
        _fail(context, "discovery report must be a JSON object")
    try:
        report_raw = pilot_module._strict_bytes(report)
    except (TypeError, ValueError) as exc:
        _fail(context, f"discovery report is not strict JSON: {exc}")
    actual_report = _sha(report_raw)
    if actual_report != report_anchor:
        _fail(
            context,
            "discovery report canonical SHA-256 mismatch: "
            f"expected {report_anchor}, got {actual_report}",
        )
    if report.get("schema") != REPORT_SCHEMA or report.get("version") != 1:
        _fail(context, "discovery report schema/version mismatch")
    source = report.get("source")
    if type(source) is not dict:
        _fail(context, "discovery report source missing")
    source_roles = source.get("audit_roles")
    if type(source_roles) is not dict or type(source_roles.get("primary")) is not dict:
        _fail(context, "discovery report primary source missing")
    primary_source = source_roles["primary"]
    if primary_source.get("report_path") != primary_rel:
        _fail(context, "primary report path anchor mismatch")
    if primary_source.get("report_sha256") != primary_anchor:
        _fail(context, "primary report SHA-256 anchor mismatch")
    audit_anchors = source.get("audit_anchors")
    if type(audit_anchors) is not dict or audit_anchors.get("primary_report") != primary_anchor:
        _fail(context, "primary report audit anchor mismatch")

    primary_bytes = audit_module._anchored_bytes(
        root, primary_rel, primary_anchor, "primary report", "primary report"
    )
    try:
        primary_obj = pilot_module._parse_strict_json(primary_bytes, single_line=False)
    except ValueError as exc:
        _fail("primary report", f"primary report is not strict JSON: {exc}")
    if type(primary_obj) is not dict:
        _fail("primary report", "primary report must be a JSON object")
    ledger = primary_obj.get("ledger")
    if type(ledger) is not dict:
        _fail("primary report", "primary ledger summary missing")
    units = ledger.get("units")
    if type(units) is not list or len(units) != 40:
        _fail("primary report", "primary ledger units must contain exactly 40 positions")

    if len(cases) != 40:
        _fail(context, "discovery cases must contain exactly 40 positions")
    rows = report.get("rows")
    if type(rows) is not list or len(rows) != 40:
        _fail(context, "discovery report rows must contain exactly 40 positions")

    entries: list[SnapshotEntry] = []
    for position, (case, row, unit) in enumerate(zip(cases, rows, units)):
        row_context = f"attribution snapshot position {position}"
        if type(case) is not DiscoveryCase:
            _fail(row_context, "unexpected discovery case type")
        if type(row) is not dict:
            _fail(row_context, "report row must be a JSON object")
        if type(unit) is not dict:
            _fail(row_context, "primary ledger unit must be a JSON object")
        row_position = row.get("position")
        if not _is_int(row_position) or row_position != position:
            _fail(row_context, "report row position mismatch")
        if row.get("case_digest") != case.digest:
            _fail(row_context, "report row case digest mismatch")
        primary_view = row.get("primary")
        if type(primary_view) is not dict:
            _fail(row_context, "primary view missing")
        ordinal = primary_view.get("ordinal")
        if not _is_int(ordinal) or ordinal != position:
            _fail(row_context, "primary ordinal mismatch")
        primary_status = primary_view.get("status")
        if type(primary_status) is not str or primary_status not in _PRIMARY_STATUSES:
            _fail(row_context, f"unrecognized primary status {primary_status!r}")
        verification_view = row.get("verification")
        if type(verification_view) is not dict:
            _fail(row_context, "verification view missing")
        verification_status = verification_view.get("status")
        if (
            type(verification_status) is not str
            or verification_status not in _VERIFICATION_STATUSES
        ):
            _fail(row_context, f"unrecognized verification status {verification_status!r}")
        replay = row.get("replay")
        if type(replay) is not dict:
            _fail(row_context, "replay view missing")
        replay_state = replay.get("state")
        if type(replay_state) is not str or replay_state not in _REPLAY_STATES:
            _fail(row_context, f"unrecognized replay state {replay_state!r}")
        if replay_state == "matched" and (
            primary_status != "completed" or verification_status != "completed"
        ):
            _fail(row_context, "matched replay requires completed primary and verification")

        unit_position = unit.get("position")
        if not _is_int(unit_position) or unit_position != position:
            _fail(row_context, "primary unit position mismatch")
        if unit.get("unit_sha256") != case.digest:
            _fail(row_context, "primary unit digest mismatch")
        unit_status = unit.get("status")
        if type(unit_status) is not str or unit_status not in _PRIMARY_STATUSES:
            _fail(row_context, f"unrecognized primary unit status {unit_status!r}")
        if unit_status != primary_status:
            _fail(row_context, "primary unit status disagrees with report")

        references, manifest_sha = _clean_references(
            unit.get("evidence"), position, row_context
        )
        evidence_view = primary_view.get("evidence")
        if type(evidence_view) is not dict:
            _fail(row_context, "primary evidence binding missing")
        if evidence_view.get("manifest_sha256") != manifest_sha:
            _fail(row_context, "primary evidence manifest digest mismatch")
        if not _is_int(evidence_view.get("count")) or evidence_view.get("count") != len(
            references
        ):
            _fail(row_context, "primary evidence reference count mismatch")

        eligible = (
            primary_status == "completed"
            and verification_status == "completed"
            and replay_state == "matched"
        )
        if eligible:
            reason = None
            diagnostic_type = None
            diagnostic_reason = None
        elif primary_status != "completed":
            reason = f"primary_{primary_status}"
            diagnostic_type, diagnostic_reason = _diagnostic(
                primary_view, row_context, "primary"
            )
        elif verification_status != "completed":
            reason = f"verification_{verification_status}"
            diagnostic_type, diagnostic_reason = _diagnostic(
                verification_view, row_context, "verification"
            )
        else:
            reason = f"replay_{replay_state}"
            diagnostic_type, diagnostic_reason = _diagnostic(
                verification_view, row_context, "verification"
            )
            if diagnostic_type is None and diagnostic_reason is None:
                diagnostic_type, diagnostic_reason = _diagnostic(
                    primary_view, row_context, "primary"
                )

        snapshot: PreActionSnapshot | None = None
        expected: ExpectedEvidence | None = None
        if eligible:
            missing = [name for name in _REQUIRED_NAMES if name not in references]
            if missing:
                _fail(row_context, f"missing required primary evidence: {', '.join(missing)}")
            files = {
                name: _read_evidence(root, position, name, references[name], row_context)
                for name in _REQUIRED_NAMES
            }
            _validate_case_bytes(case, files["case.json"], row_context)
            _validate_observation_bytes(files["observation.bin"], row_context)
            _validate_action_input_bytes(files["action_stdin.json"], row_context)
            snapshot = PreActionSnapshot(
                case_json=files["case.json"],
                world_xml=files["world.xml"],
                geometry_json=files["geometry.json"],
                observation_bin=files["observation.bin"],
                action_stdin_json=files["action_stdin.json"],
            )
            expected = ExpectedEvidence(
                decision_json=files["decision.json"],
                trace_json=files["trace.json"],
            )

        entries.append(
            SnapshotEntry(
                position=position,
                case_digest=case.digest,
                primary_status=primary_status,
                replay_state=replay_state,
                eligible=eligible,
                primary_evidence_manifest_sha256=manifest_sha,
                reason=reason,
                diagnostic_type=diagnostic_type,
                diagnostic_reason=diagnostic_reason,
                snapshot=snapshot,
                expected_evidence=expected,
            )
        )
    return tuple(entries)


def load_snapshots() -> tuple[SnapshotEntry, ...]:
    """Return the 40 immutable private development entries in original primary order."""
    report = report_module.discovery_report()
    return _build_snapshots(
        ROOT,
        report,
        REPORT_CANONICAL_SHA256,
        PRIMARY_REPORT_SHA256,
    )


def _named_hashes(snapshot: PreActionSnapshot) -> dict[str, str]:
    return {
        "case.json": _sha(snapshot.case_json),
        "world.xml": _sha(snapshot.world_xml),
        "geometry.json": _sha(snapshot.geometry_json),
        "observation.bin": _sha(snapshot.observation_bin),
        "action_stdin.json": _sha(snapshot.action_stdin_json),
    }


def _snapshot_identifier(snapshot: PreActionSnapshot) -> str:
    return _sha(pilot_module._strict_bytes(_named_hashes(snapshot)))


def _file_reference(data: bytes) -> dict[str, Any]:
    return {"sha256": _sha(data), "size": len(data)}


def _snapshot_file_references(snapshot: PreActionSnapshot) -> dict[str, dict[str, Any]]:
    return {
        "case.json": _file_reference(snapshot.case_json),
        "world.xml": _file_reference(snapshot.world_xml),
        "geometry.json": _file_reference(snapshot.geometry_json),
        "observation.bin": _file_reference(snapshot.observation_bin),
        "action_stdin.json": _file_reference(snapshot.action_stdin_json),
    }


def _expected_file_references(expected: ExpectedEvidence) -> dict[str, dict[str, Any]]:
    return {
        "decision.json": _file_reference(expected.decision_json),
        "trace.json": _file_reference(expected.trace_json),
    }


def snapshot_manifest(entries: tuple[SnapshotEntry, ...]) -> dict[str, Any]:
    """Return a deterministic compact manifest with hashes/sizes only, detached from entries."""
    if type(entries) is not tuple or len(entries) != 40:
        raise ValueError("snapshot entries must be a 40-item tuple")
    if any(type(entry) is not SnapshotEntry for entry in entries):
        raise ValueError("snapshot entries must be immutable SnapshotEntry values")
    if [entry.position for entry in entries] != list(range(40)):
        raise ValueError("snapshot entries must be in original primary order")
    for entry in entries:
        if entry.eligible != (
            entry.snapshot is not None and entry.expected_evidence is not None
        ):
            raise ValueError(f"position {entry.position}: inconsistent snapshot eligibility")
        if entry.eligible and entry.reason is not None:
            raise ValueError(f"position {entry.position}: eligible entry must not have reason")
        if not entry.eligible and entry.reason is None:
            raise ValueError(f"position {entry.position}: ineligible entry must retain reason")

    primary_counts: dict[str, int] = {}
    replay_counts: dict[str, int] = {}
    dispositions: list[dict[str, Any]] = []
    eligible_count = 0
    for entry in entries:
        primary_counts[entry.primary_status] = primary_counts.get(entry.primary_status, 0) + 1
        replay_counts[entry.replay_state] = replay_counts.get(entry.replay_state, 0) + 1
        snapshot_id: str | None = None
        pre_action_files: dict[str, Any] | None = None
        expected_files: dict[str, Any] | None = None
        if entry.eligible:
            eligible_count += 1
            assert entry.snapshot is not None and entry.expected_evidence is not None
            snapshot_id = _snapshot_identifier(entry.snapshot)
            pre_action_files = _snapshot_file_references(entry.snapshot)
            expected_files = _expected_file_references(entry.expected_evidence)
        dispositions.append(
            {
                "position": entry.position,
                "case_digest": entry.case_digest,
                "primary_status": entry.primary_status,
                "replay_state": entry.replay_state,
                "eligible": entry.eligible,
                "reason": entry.reason,
                "diagnostic_type": entry.diagnostic_type,
                "diagnostic_reason": entry.diagnostic_reason,
                "primary_evidence_manifest_sha256": entry.primary_evidence_manifest_sha256,
                "snapshot_id": snapshot_id,
                "pre_action_files": pre_action_files,
                "expected_files": expected_files,
            }
        )
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "task": TASK,
        "scope": {
            "split": "development",
            "development_only": True,
            "limitation": "Read-only reconstruction recipe for the fixed deterministic "
            "reset-before-motion experiment; not a native memory snapshot or proof of factual "
            "reproduction. The later factual gate must regenerate and check initial state, "
            "image, command and solver outcome before intervention.",
        },
        "source_anchors": {
            "discovery_report_canonical_sha256": REPORT_CANONICAL_SHA256,
            "primary_report_path": PRIMARY_REPORT_REL,
            "primary_report_sha256": PRIMARY_REPORT_SHA256,
            "primary_evidence_root": PRIMARY_EVIDENCE_ROOT,
        },
        "eligibility_rule": "eligible iff primary status is completed, verification status is "
        "completed, and replay state is matched",
        "snapshot_id_convention": "SHA-256 of compact sorted strict JSON mapping the five "
        "pre-action filenames (case.json, world.xml, geometry.json, observation.bin, "
        "action_stdin.json) to their lowercase SHA-256 hex digests",
        "counts": {
            "total": len(entries),
            "eligible": eligible_count,
            "ineligible": len(entries) - eligible_count,
            "primary_status": {key: primary_counts[key] for key in sorted(primary_counts)},
            "replay_state": {key: replay_counts[key] for key in sorted(replay_counts)},
        },
        "dispositions": dispositions,
    }
