"""PRISM-TASK-0035: read-only bundle ledger and companion audit.

One synchronous keyword-only `audit_bundles(*, root, companion_root, plan, entries,
blind_audit, blind_audit_sha256) -> dict` over caller-authenticated inputs and exclusive
quiescent roots. It performs a bounded shallow metadata inventory of both roots before
generic 0013 inspection and any content read, verifies the ordered 40-item 0021 handoff
through the pinned 0029 index projection and closed 0031 report, independently
reconstructs expected 0033 plans/closures and audits completed roles through 0034, and
accounts for partial and orphan evidence in every other unit without promoting it. No
ledger writer, planner, recorder, executor, WORLD, detector, worker, child process,
recovery, scoring or production/archive read occurs here. Synthetic controls only;
P5-01 is not released.

Report schema (`prism-attribution-bundle-audit-v1`): top-level keys `schema`,
`ledger_plan_sha256`, `snapshot_manifest_sha256`, `frame_index_sha256`,
`blind_audit_sha256`, `protocol_sha256`, `invocation_count`, `ledger_bytes`,
`structural_bytes`, `evidence_bytes`, `companion_bytes`, `accounted_bytes`,
`staging_inventory`, `ledger_counts`, `all_positions_terminal`,
`partial_inventory`, `orphan_inventory` and 39 ordered `rows`. The short anchor
aliases `plan_sha256`, `manifest_sha256` and `index_sha256` name the same
ledger-plan, manifest and frame-index digests. Each row carries
`ledger_index`, `primary_position`, `unit_sha256`, `packet_sha256`,
`ledger_status`, `ledger_diagnostic`, `evidence`, `companions`, `partial_files`,
`partial_bytes`, `orphan_companions` and `orphan_bytes`. Raw arrays, payload bytes,
diagnostics beyond the sealed ledger summary, plans, skips and role summaries are
returned only as the compact metadata described below, and `plans`, `skips` and
`roles` appear only on completed ledger units.

Resource bounds (D55/D73/D74/D79/D85/D96): lock <=1 B, committed plan and each
invocation/intent/terminal/staging record <=65,536 B; <=128 invocations, <=256 staging
files, <=39 intents, <=39 terminals, <=39 unit directories each with <=39 exact
evidence names (35 role + four bundle) and <=2,029 ledger descendants; bundle plan
<=8,192 B, nonpriv closure <=8,192 B, optional oracle plan <=4,096 B and final closure
<=8,192 B (<=28,672 B per unit); per-arm metadata <=65,536 B and <=4,131,072 B; unit
evidence <=20,684,032 B; evidence <=806,677,248 B; structural <=30,343,169 B; ledger
<=837,020,417 B (within the 900,000,000 B plan budget); companion flat store <=312
files with <=3 derived inputs and <=5 traces per unit, input <=1,048,576 B, trace
<=2,000,000 B, unit <=13,145,728 B and total <=512,683,392 B. All counts, names,
links, regular-file identities and byte caps are checked during metadata enumeration
before content reads, and excessive trees fail closed without cleanup.

Trust and proof limits: the caller independently authenticates the 0021 tuple, its
0031/0029 provenance, the D101 plan, execution environment and supervisor evidence.
This module opens no snapshot, archive, production root, blind ledger, detector, WORLD
or worker. It proves retained byte consistency, expected plan/closure rederivation and
internal chronology only; it cannot prove execution origin, physical execution order,
monitor health, durable closeout or scientific validity, and consistency grants no
execution authorization.
"""

from __future__ import annotations

import math
import os
import stat
from pathlib import Path

from prism import attribution_arm as _arm
from prism import attribution_arm_audit as _arm_audit
from prism import attribution_arm_record as _record
from prism import attribution_blind_audit as _blind_audit
from prism import attribution_bundle as _bundle
from prism import attribution_frames as _frames
from prism import attribution_oracle as _oracle
from prism import attribution_snapshot as _snapshot
from prism import ledger as _ledger
from prism import pilot as _pilot

__all__ = ("audit_bundles",)

REPORT_SCHEMA = "prism-attribution-bundle-audit-v1"

LEDGER_BUDGET_BYTES = 900_000_000
MAX_INVOCATION_FILES = 128
MAX_STAGING_FILES = 256
MAX_INTENT_FILES = 39
MAX_TERMINAL_FILES = 39
MAX_UNIT_DIRS = 39
MAX_LEDGER_DESCENDANTS = 2_029
MAX_STRUCT_FILES_BYTES = 65_536
MAX_LOCK_BYTES = 1
MAX_STRUCTURAL_BYTES = 30_343_169
MAX_EVIDENCE_BYTES = 806_677_248
MAX_LEDGER_TREE_BYTES = 837_020_417
MAX_UNIT_EVIDENCE_BYTES = 20_684_032
MAX_BUNDLE_METADATA_BYTES = 28_672
MAX_COMPANION_FILES = 312
MAX_COMPANION_INPUT_BYTES = _record.MAX_COMPANION_INPUT_BYTES
MAX_TRACE_BYTES = _record.MAX_TRACE_BYTES
MAX_COMPANION_UNIT_BYTES = 13_145_728
MAX_COMPANION_TOTAL_BYTES = 512_683_392

_ROLES = ("factual", "unchanged", "sham", "correction", "oracle")
_NONPRIV_ROLES = ("factual", "unchanged", "sham", "correction")
_CONTROL_ROLES = frozenset({"factual", "unchanged"})
_DERIVED_ROLES = frozenset({"sham", "correction", "oracle"})
_PREFIX = {role: _record._role_prefix(role) for role in _ROLES}
_STAGE_FILES = {
    "start": _record._START_FILE,
    "input": _record._INPUT_FILE,
    "stdout": _record._STDOUT_FILE,
    "stderr": _record._STDERR_FILE,
    "exchange": _record._EXCHANGE_FILE,
    "trace": _record._TRACE_FILE,
    "terminal": _record._TERMINAL_FILE,
}
_NONTERMINAL_STAGES = ("start", "input", "stdout", "stderr", "exchange", "trace")
_JSON_STAGES = frozenset({"start", "input", "exchange", "trace", "terminal"})
_BUNDLE_FILE_CAPS = {
    "bundle-plan.json": _bundle.MAX_PLAN_BYTES,
    "nonpriv-closure.json": _bundle.MAX_NONPRIV_BYTES,
    "oracle-plan.json": _bundle.MAX_ORACLE_BYTES,
    "bundle-closure.json": _bundle.MAX_CLOSURE_BYTES,
}
_EVIDENCE_INFO: dict[str, tuple[str | None, str | None, int]] = {}
for _name, _cap in _BUNDLE_FILE_CAPS.items():
    _EVIDENCE_INFO[_name] = (None, None, _cap)
for _role in _ROLES:
    for _stage, _filename in _STAGE_FILES.items():
        _cap = (
            _record.MAX_STDOUT_BYTES
            if _stage == "stdout"
            else _record.MAX_STDERR_BYTES
            if _stage == "stderr"
            else _record.MAX_METADATA_BYTES
        )
        _EVIDENCE_INFO[f"{_PREFIX[_role]}.{_filename}"] = (_role, _stage, _cap)
_ALLOWED_EVIDENCE_NAMES = frozenset(_EVIDENCE_INFO)
_ROLE_STAGE_NAME = {
    (role, stage): f"{_PREFIX[role]}.{filename}"
    for role in _ROLES
    for stage, filename in _STAGE_FILES.items()
}
_ROLE_COMPANION_NAMES: dict[str, dict[str, str]] = {}
_COMPANION_INFO: dict[str, tuple[int, str, str]] = {}
for _index in range(39):
    for _role in _ROLES:
        _names: dict[str, str] = {}
        if _role in _DERIVED_ROLES:
            _input_name = _record._companion_input_name(_index, _PREFIX[_role])
            _names["input"] = _input_name
            _COMPANION_INFO[_input_name] = (_index, _role, "input")
        _trace_name = _record._companion_trace_name(_index, _PREFIX[_role])
        _names["trace"] = _trace_name
        _COMPANION_INFO[_trace_name] = (_index, _role, "trace")
        _ROLE_COMPANION_NAMES[f"{_index}:{_role}"] = _names
_PATH_TYPE = type(Path("."))
_MAX_ERROR = 320
_BLIND_COUNTS = (
    "planned",
    "started",
    "completed",
    "failed",
    "interrupted",
    "pending",
    "unstarted",
)


class _BundleAuditError(ValueError):
    """Contextual bounded audit rejection."""


def _fail(message: str) -> None:
    text = " ".join(str(message).split())[:_MAX_ERROR]
    raise _BundleAuditError(f"bundle audit: {text}")


def _short(value: object) -> str:
    return " ".join(str(value).split())[:_MAX_ERROR]


def _companion_names(index: int, role: str) -> dict[str, str]:
    return _ROLE_COMPANION_NAMES[f"{index}:{role}"]


# ---------------------------------------------------------------------------
# Path, identity and bounded metadata inventory
# ---------------------------------------------------------------------------


def _validate_root_path(value: object, what: str) -> Path:
    if type(value) is not _PATH_TYPE:
        _fail(f"{what} must be an exact pathlib.Path")
    if not value.is_absolute():
        _fail(f"{what} must be absolute")
    if "\x00" in str(value):
        _fail(f"{what} contains NUL")
    if any(part in ("", ".", "..") for part in value.parts):
        _fail(f"{what} contains path traversal")
    return value


def _validate_chain(path: Path, what: str) -> list[Path]:
    parts = path.parts
    current = Path(parts[0])
    chain = [current]
    for part in parts[1:]:
        current = current / part
        chain.append(current)
    for item in chain:
        try:
            st = os.lstat(item)
        except FileNotFoundError:
            _fail(f"{what} missing directory component")
        if _ledger._is_linklike(st) or not stat.S_ISDIR(st.st_mode):
            _fail(f"{what} path component must be a non-link directory")
    return chain


def _validate_roots(root: object, companion_root: object) -> tuple[Path, Path]:
    root_path = _validate_root_path(root, "root")
    companion_path = _validate_root_path(companion_root, "companion_root")
    root_chain = _validate_chain(root_path, "root")
    companion_chain = _validate_chain(companion_path, "companion_root")
    root_norm = os.path.normcase(os.path.normpath(str(root_path)))
    companion_norm = os.path.normcase(os.path.normpath(str(companion_path)))
    if _record._within(companion_norm, root_norm) or _record._within(root_norm, companion_norm):
        _fail("root and companion_root must be disjoint")
    for candidate in companion_chain:
        if os.path.samefile(root_path, candidate):
            _fail("companion_root overlaps root by filesystem identity")
    for candidate in root_chain:
        if os.path.samefile(companion_path, candidate):
            _fail("companion_root overlaps root by filesystem identity")
    return root_path, companion_path


class _BundleWalk(_blind_audit._Walk):
    """Specialized 0031 metadata walk with D55/D73/D74/D79/D85/D96 caps."""

    __slots__ = (
        "evidence_total",
        "structural_total",
        "units",
        "staging_files",
        "staging_bytes",
    )

    def __init__(self, root: Path) -> None:
        super().__init__(root, MAX_LEDGER_TREE_BYTES)
        self.entry_limit = MAX_LEDGER_DESCENDANTS
        self.unit_limit = MAX_UNIT_DIRS
        self.evidence_total = 0
        self.structural_total = 0
        self.units: dict[int, dict[str, int]] = {}
        self.staging_files = 0
        self.staging_bytes = 0

    def add_bytes(self, rel: str, size: int) -> None:
        if rel.startswith("evidence/"):
            self.evidence_total += size
            if self.evidence_total > MAX_EVIDENCE_BYTES:
                _fail("evidence aggregate byte cap exceeded")
        else:
            self.structural_total += size
            if self.structural_total > MAX_STRUCTURAL_BYTES:
                _fail("structural byte cap exceeded")
        super().add_bytes(rel, size)

    def walk_struct(self, directory: Path, name: str) -> None:
        limit = (
            MAX_INVOCATION_FILES
            if name == "invocations"
            else MAX_INTENT_FILES
            if name == "intents"
            else MAX_TERMINAL_FILES
            if name == "terminals"
            else 0
        )
        if limit == 0:
            _fail("unexpected structural directory")
        self.require_dir(directory, name)
        seen: set[str] = set()
        count = 0
        for entry_name, path_text in self.scan_dir(directory, name):
            count += 1
            if count > limit:
                _fail(f"{name} count cap exceeded")
            if not _blind_audit._NUM_NAME.fullmatch(entry_name):
                _fail(f"{name} contains an unexpected entry")
            idx_text = entry_name[:-5]
            if entry_name != f"{int(idx_text):06d}.json":
                _fail(f"{name} contains a non-canonical record name")
            folded = entry_name.casefold()
            if folded in seen:
                _fail(f"{name} contains conflicting names")
            seen.add(folded)
            size = self.require_file(Path(path_text), f"{name} record", MAX_STRUCT_FILES_BYTES)
            self.add_bytes(f"{name}/{entry_name}", size)

    def walk_staging(self, directory: Path) -> None:
        self.require_dir(directory, ".staging")
        seen: set[str] = set()
        count = 0
        for entry_name, path_text in self.scan_dir(directory, ".staging"):
            count += 1
            if count > MAX_STAGING_FILES:
                _fail("staging count cap exceeded")
            if not _blind_audit._valid_filename(entry_name):
                _fail("staging contains an invalid entry name")
            folded = entry_name.casefold()
            if folded in seen:
                _fail("staging contains conflicting names")
            seen.add(folded)
            size = self.require_file(Path(path_text), "staging entry", MAX_STRUCT_FILES_BYTES)
            self.staging_files += 1
            self.staging_bytes += size
            self.add_bytes(f".staging/{entry_name}", size)

    def walk_evidence(self, directory: Path) -> None:
        self.require_dir(directory, "evidence")
        seen: set[str] = set()
        count = 0
        for entry_name, path_text in self.scan_dir(directory, "evidence"):
            if not _blind_audit._POS_NAME.fullmatch(entry_name):
                _fail("evidence contains an unexpected entry")
            idx = int(entry_name)
            if idx >= MAX_UNIT_DIRS or entry_name != f"{idx:06d}":
                _fail("evidence contains a non-canonical unit directory")
            count += 1
            if count > MAX_UNIT_DIRS:
                _fail("evidence unit directory count cap exceeded")
            folded = entry_name.casefold()
            if folded in seen:
                _fail("evidence contains conflicting names")
            seen.add(folded)
            unit_dir = Path(path_text)
            self.require_dir(unit_dir, "evidence unit directory")
            self.units[idx] = {}
            self.walk_unit(unit_dir, entry_name, idx)

    def walk_unit(self, directory: Path, pos_name: str, idx: int) -> None:
        seen: set[str] = set()
        count = 0
        unit_total = 0
        bundle_total = 0
        role_total: dict[str, int] = {role: 0 for role in _ROLES}
        role_metadata: dict[str, int] = {role: 0 for role in _ROLES}
        for entry_name, path_text in self.scan_dir(directory, "evidence unit"):
            count += 1
            if count > 39:
                _fail("evidence unit file count cap exceeded")
            info = _EVIDENCE_INFO.get(entry_name)
            if info is None:
                _fail("evidence unit contains an unexpected entry")
            folded = entry_name.casefold()
            if folded in seen:
                _fail("evidence unit contains conflicting names")
            seen.add(folded)
            role, stage, cap = info
            size = self.require_file(Path(path_text), "evidence file", cap)
            unit_total += size
            if unit_total > MAX_UNIT_EVIDENCE_BYTES:
                _fail("unit evidence byte cap exceeded")
            if role is None:
                bundle_total += size
                if bundle_total > MAX_BUNDLE_METADATA_BYTES:
                    _fail("bundle metadata byte cap exceeded")
            else:
                role_total[role] += size
                if role_total[role] > _record.MAX_LEDGER_BYTES:
                    _fail("per-arm ledger byte cap exceeded")
                if stage in _JSON_STAGES:
                    role_metadata[role] += size
                if role_metadata[role] > _record.MAX_METADATA_BYTES:
                    _fail("per-arm metadata byte cap exceeded")
            self.units[idx][entry_name] = size
            self.add_bytes(f"evidence/{pos_name}/{entry_name}", size)


def _walk_companions(companion_root: Path) -> tuple[dict[str, int], int, int]:
    sizes: dict[str, int] = {}
    seen_folded: set[str] = set()
    total = 0
    count = 0
    unit_counts: dict[int, dict[str, int]] = {}
    unit_bytes = 0
    try:
        iterator = os.scandir(companion_root)
    except FileNotFoundError:
        _fail("companion_root missing")
    with iterator as entries:
        for entry in entries:
            count += 1
            if count > MAX_COMPANION_FILES:
                _fail("companion file count cap exceeded")
            name = entry.name
            info = _COMPANION_INFO.get(name)
            if info is None:
                _fail("companion root contains an unexpected entry")
            folded = name.casefold()
            if folded in seen_folded:
                _fail("companion root contains conflicting names")
            seen_folded.add(folded)
            try:
                st = os.lstat(entry.path)
            except FileNotFoundError:
                _fail("companion entry vanished")
            if _ledger._is_linklike(st) or not stat.S_ISREG(st.st_mode):
                _fail("companion entry must be a regular non-link file")
            if getattr(st, "st_nlink", 1) != 1:
                _fail("companion entry must not be multiply linked")
            size = st.st_size
            if type(size) is not int or size < 0:
                _fail("companion entry has invalid size")
            index, _role, kind = info
            cap = MAX_COMPANION_INPUT_BYTES if kind == "input" else MAX_TRACE_BYTES
            if size > cap:
                _fail("companion entry exceeds size bound")
            counts = unit_counts.setdefault(index, {"input": 0, "trace": 0})
            counts[kind] += 1
            if counts["input"] > 3 or counts["trace"] > 5:
                _fail("per-unit companion count cap exceeded")
            total += size
            if total > MAX_COMPANION_TOTAL_BYTES:
                _fail("companion store byte cap exceeded")
            unit_bytes = sum(
                value for key, value in sizes.items() if _COMPANION_INFO[key][0] == index
            ) + size
            if unit_bytes > MAX_COMPANION_UNIT_BYTES:
                _fail("per-unit companion byte cap exceeded")
            sizes[name] = size
    return sizes, total, count


# ---------------------------------------------------------------------------
# Pure input/index/report validation and per-unit plan derivation
# ---------------------------------------------------------------------------


def _validate_manifest_and_index(entries: object):
    if type(entries) is not tuple or len(entries) != 40:
        _fail("entries must be an ordered 40-item tuple")
    for position, entry in enumerate(entries):
        if type(entry) is not _snapshot.SnapshotEntry:
            _fail("entries must contain exact SnapshotEntry values")
        if type(entry.position) is not int or entry.position != position:
            _fail("entries are not in original primary order")
    try:
        manifest = _snapshot.snapshot_manifest(entries)
        manifest_raw = _pilot._strict_bytes(manifest)
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(f"snapshot manifest rejected: {_short(exc)}")
    try:
        index_raw = _frames.build_frame_index(manifest_raw)
        index_entries = _frames.parse_frame_index(
            index_raw, expected_sha256=_ledger._sha(index_raw)
        )
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(f"frame index rejected: {_short(exc)}")
    if type(index_entries) is not tuple or len(index_entries) != 39:
        _fail("parsed frame index did not yield 39 entries")
    for position, entry in enumerate(entries):
        if not _ledger._is_hex64(entry.case_digest):
            _fail("handoff entry case digest invalid")
        if not _ledger._is_hex64(entry.primary_evidence_manifest_sha256):
            _fail("handoff primary evidence manifest digest invalid")
        diag_pair = (entry.diagnostic_type, entry.diagnostic_reason)
        if diag_pair != (None, None) and not all(type(v) is str for v in diag_pair):
            _fail("handoff entry diagnostic fields invalid")
        if position == 32:
            if (
                entry.eligible is not False
                or entry.primary_status != "interrupted"
                or entry.snapshot is not None
                or entry.expected_evidence is not None
                or type(entry.reason) is not str
                or entry.reason == ""
            ):
                _fail("position 32 must remain interrupted, ineligible and unreconstructed")
            continue
        ledger_index = position if position < 32 else position - 1
        index_entry = index_entries[ledger_index]
        if index_entry.ledger_index != ledger_index or index_entry.primary_position != position:
            _fail("frame index mapping mismatch")
        if entry.eligible is not True or entry.primary_status != "completed" or entry.replay_state != "matched":
            _fail("eligible handoff entry status mismatch")
        if entry.reason is not None or diag_pair != (None, None):
            _fail("eligible handoff entry carries eligibility reason or diagnostic")
        if type(entry.snapshot) is not _snapshot.PreActionSnapshot:
            _fail("eligible handoff entry lacks exact snapshot")
        if type(entry.expected_evidence) is not _snapshot.ExpectedEvidence:
            _fail("eligible handoff entry lacks exact expected evidence")
        for name in (
            "case_json",
            "world_xml",
            "geometry_json",
            "observation_bin",
            "action_stdin_json",
        ):
            if type(getattr(entry.snapshot, name)) is not bytes:
                _fail("handoff snapshot fields must be built-in bytes")
        for name in ("decision_json", "trace_json"):
            if type(getattr(entry.expected_evidence, name)) is not bytes:
                _fail("handoff expected evidence fields must be built-in bytes")
        if len(entry.snapshot.observation_bin) != _frames.PACKET_SIZE:
            _fail("handoff snapshot observation size mismatch")
        if _ledger._sha(entry.snapshot.observation_bin) != index_entry.sha256:
            _fail("handoff snapshot packet digest disagrees with rebuilt index")
    return manifest, manifest_raw, index_raw, index_entries


def _validate_blind_report(blind_audit: object, blind_audit_sha256: object, entries, index_raw, index_entries):
    if type(blind_audit_sha256) is not str or not _ledger._is_hex64(blind_audit_sha256):
        _fail("blind_audit_sha256 must be lowercase 64-hex")
    try:
        report = _bundle._validate_report(blind_audit, blind_audit_sha256)
    except _ledger.LedgerCapacityError:
        raise
    except ValueError:
        raise
    if report["index_sha256"] != _ledger._sha(index_raw):
        _fail("closed blind report index digest mismatch")
    rows = report["rows"]
    for ledger_index, index_entry in enumerate(index_entries):
        row = rows[ledger_index]
        primary = index_entry.primary_position
        entry = entries[primary]
        if row["ledger_index"] != ledger_index or row["primary_position"] != primary:
            _fail("blind row index mapping mismatch")
        if row["packet_sha256"] != index_entry.sha256:
            _fail("blind row packet digest disagrees with frame index")
        if row["unit_sha256"] != index_entry.unit_sha256:
            _fail("blind row unit digest disagrees with frame index")
        if _ledger._sha(entry.snapshot.observation_bin) != row["packet_sha256"]:
            _fail("blind row packet digest disagrees with handoff packet")
    return report


def _validate_plan(plan: object, blind_audit_sha256: str, index_entries) -> tuple[dict, str]:
    try:
        clean, _raw, plan_sha = _ledger._validate_plan(plan)
    except _ledger.LedgerCapacityError:
        raise
    except _ledger.LedgerError as exc:
        _fail(f"plan rejected: {_short(exc)}")
    if clean["budget_bytes"] != LEDGER_BUDGET_BYTES:
        _fail("bundle ledger plan budget must equal 900000000")
    if clean["config_sha256"] != blind_audit_sha256:
        _fail("bundle ledger plan config_sha256 must match authenticated blind audit digest")
    expected_units = [entry.unit_sha256 for entry in index_entries]
    if clean["units"] != expected_units:
        _fail("bundle ledger plan units must equal ordered frame-index unit digests")
    return clean, plan_sha


def _validate_report_identity(report: dict, plan: dict) -> None:
    expected_keys = {
        "schema",
        "run_id",
        "split",
        "plan",
        "plan_sha256",
        "invocation_count",
        "counts",
        "units",
    }
    if type(report) is not dict or set(report) != expected_keys:
        _fail("ledger report fields mismatch")
    if report["run_id"] != plan["run_id"] or report["split"] != plan["split"]:
        _fail("ledger report run identity mismatch")
    projection = {
        "config_sha256": plan["config_sha256"],
        "code_sha256": plan["code_sha256"],
        "environment_sha256": plan["environment_sha256"],
        "model_sha256": plan["model_sha256"],
        "budget_bytes": plan["budget_bytes"],
        "units": list(plan["units"]),
    }
    if report["plan"] != projection:
        _fail("ledger report plan projection mismatch")
    if report["plan_sha256"] != _ledger._sha(_ledger._canonical(plan)):
        _fail("ledger report plan digest mismatch")


def _derive_unit_plan(
    *,
    ledger_index: int,
    position: int,
    entry,
    blind_row: dict,
    blind_report: dict,
    blind_audit_sha256: str,
):
    if type(entry) is not _snapshot.SnapshotEntry:
        _fail("handoff entry type mismatch")
    if type(entry.position) is not int or entry.position != position:
        _fail("handoff entry position mismatch")
    if entry.eligible is not True or entry.primary_status != "completed" or entry.replay_state != "matched":
        _fail("handoff entry is not eligible completed/matched")
    if entry.reason is not None or entry.diagnostic_type is not None or entry.diagnostic_reason is not None:
        _fail("eligible handoff entry carries unexpected reason or diagnostic")
    if entry.primary_evidence_manifest_sha256 is None or not _ledger._is_hex64(entry.primary_evidence_manifest_sha256):
        _fail("handoff primary evidence manifest digest invalid")
    if type(entry.snapshot) is not _snapshot.PreActionSnapshot:
        _fail("handoff snapshot type mismatch")
    if type(entry.expected_evidence) is not _snapshot.ExpectedEvidence:
        _fail("handoff expected evidence type mismatch")
    try:
        case, canonical_case = _arm._validate_snapshot(position, entry.snapshot)
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(f"handoff snapshot rejected: {_short(exc)}")
    if entry.case_digest != case.digest or _ledger._sha(canonical_case) != case.digest:
        _fail("handoff case digest disagrees with canonical case")
    try:
        _arm._validate_role_inputs("factual", entry.expected_evidence, None)
        original = _arm._choose_action_bytes("factual", entry.snapshot, None)
        unchanged = _arm._choose_action_bytes("unchanged", entry.snapshot, None)
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(f"handoff role inputs rejected: {_short(exc)}")
    if unchanged != original or original != entry.snapshot.action_stdin_json:
        _fail("handoff unchanged payload is not byte-identical to original")
    if type(original) is not bytes:
        _fail("handoff original payload is not bytes")
    original_size = len(original)
    original_sha = _ledger._sha(original)
    snapshot_id = _snapshot._snapshot_identifier(entry.snapshot)
    if not _ledger._is_hex64(snapshot_id):
        _fail("handoff snapshot identifier is invalid")
    observation = entry.snapshot.observation_bin
    if len(observation) != _frames.PACKET_SIZE:
        _fail("handoff observation packet size mismatch")
    packet_sha = _ledger._sha(observation)
    unit_sha = _frames.FrameEntry(
        ledger_index=ledger_index,
        primary_position=position,
        size=len(observation),
        sha256=packet_sha,
    ).unit_sha256
    if blind_row["ledger_index"] != ledger_index or blind_row["primary_position"] != position:
        _fail("selected blind row indices mismatch")
    if blind_row["packet_sha256"] != packet_sha:
        _fail("selected blind row packet digest mismatch")
    if blind_row["unit_sha256"] != unit_sha:
        _fail("selected blind row unit digest mismatch")
    row_sha = _ledger._sha(_ledger._canonical(blind_row))
    try:
        edit_obj, sham_plan, correction_plan, sham_bytes, correction_bytes = _bundle._build_edit(
            original, blind_row
        )
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(f"edit planning rejected: {_short(exc)}")
    roles_plan = {
        "factual": {
            "defined": True,
            "source": "snapshot",
            "size": original_size,
            "sha256": original_sha,
        },
        "unchanged": {
            "defined": True,
            "source": "snapshot",
            "size": original_size,
            "sha256": original_sha,
        },
        "sham": sham_plan,
        "correction": correction_plan,
    }
    for name in _NONPRIV_ROLES:
        try:
            _bundle._validate_role_plan(roles_plan[name], name)
        except _ledger.LedgerCapacityError:
            raise
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            _fail(f"planned role definition rejected: {_short(exc)}")
    plan_obj = {
        "schema": _bundle.PLAN_SCHEMA,
        "ledger_index": ledger_index,
        "primary_position": position,
        "case_digest": case.digest,
        "snapshot_id": snapshot_id,
        "primary_evidence_manifest_sha256": entry.primary_evidence_manifest_sha256,
        "protocol_sha256": _frames.PROTOCOL_SHA256,
        "snapshot_manifest_sha256": _frames.MANIFEST_SHA256,
        "blind_audit_sha256": blind_audit_sha256,
        "blind_plan_sha256": blind_report["plan_sha256"],
        "blind_index_sha256": blind_report["index_sha256"],
        "blind_row_sha256": row_sha,
        "blind_status": blind_row["ledger_status"],
        "blind_disposition": blind_row["disposition"],
        "blind_validation_category": blind_row["validation_category"],
        "blind_box": None if blind_row["box"] is None else list(blind_row["box"]),
        "unit_sha256": unit_sha,
        "packet_size": len(observation),
        "packet_sha256": packet_sha,
        "original_size": original_size,
        "original_sha256": original_sha,
        "edit": edit_obj,
        "roles": roles_plan,
        "oracle_deferred": True,
    }
    try:
        plan_bytes = _ledger._canonical(plan_obj)
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(f"expected plan canonicalization failed: {_short(exc)}")
    if len(plan_bytes) > _bundle.MAX_PLAN_BYTES:
        _fail("expected bundle plan exceeds byte cap")
    plan_sha = _ledger._sha(plan_bytes)
    return {
        "plan_obj": plan_obj,
        "plan_bytes": plan_bytes,
        "plan_sha": plan_sha,
        "roles_plan": roles_plan,
        "original": original,
        "sham_bytes": sham_bytes,
        "correction_bytes": correction_bytes,
        "case": case,
        "snapshot": entry.snapshot,
        "expected_evidence": entry.expected_evidence,
        "snapshot_id": snapshot_id,
        "case_digest": case.digest,
        "row": blind_row,
    }


def _classify_json(raw: bytes, what: str) -> tuple[dict | None, bool]:
    """Return (object, True) for complete canonical dict; (None, False) if strict parse fails."""
    if type(raw) is not bytes:
        _fail(f"{what} must be built-in bytes")
    try:
        parsed = _ledger._loads_strict(raw, what)
    except _ledger.LedgerCapacityError:
        raise
    except _ledger.LedgerError:
        return None, False
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None, False
    if type(parsed) is not dict:
        _fail(f"{what} must be a JSON object")
    try:
        canonical = _ledger._canonical(parsed)
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(f"{what} is not canonical JSON: {_short(exc)}")
    if canonical != raw:
        _fail(f"{what} is not compact sorted canonical JSON")
    return parsed, True


def _detach_evidence(items: object) -> list:
    if type(items) is not list:
        return []
    out = []
    for item in items:
        if type(item) is dict:
            out.append(
                {
                    "path": item.get("path"),
                    "bytes": item.get("bytes"),
                    "sha256": item.get("sha256"),
                }
            )
    return out


def _detach_ledger_diagnostic(value: object) -> object:
    if value is None:
        return None
    if type(value) is dict:
        return {"type": value.get("type"), "reason": value.get("reason")}
    return value


def _parse_utc(value: object, what: str):
    try:
        return _blind_audit._parse_utc(value, what)
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError) as exc:
        _fail(f"{what} invalid UTC timestamp: {_short(exc)}")


def _read_noncompleted_times(root: Path, walk: _BundleWalk, plan: dict, pos: int, status: str):
    size_name = f"{pos:06d}.json"
    intent_size = walk.sizes.get(f"intents/{size_name}")
    terminal_size = walk.sizes.get(f"terminals/{size_name}")
    if intent_size is None:
        _fail(f"position {pos} missing ledger intent")
    try:
        intent = _blind_audit._read_ledger_record(
            root / "intents" / size_name,
            intent_size,
            _blind_audit._INTENT_KEYS,
            f"position {pos} intent",
        )
    except _ledger.LedgerCapacityError:
        raise
    except Exception as exc:
        if isinstance(exc, (OSError, MemoryError)):
            raise
        _fail(f"position {pos} intent rejected: {_short(exc)}")
    if type(intent["schema"]) is not str or intent["schema"] != _ledger.INTENT_SCHEMA:
        _fail(f"position {pos} intent schema mismatch")
    if type(intent["position"]) is not int or intent["position"] != pos:
        _fail(f"position {pos} intent position mismatch")
    if intent["unit_sha256"] != plan["units"][pos]:
        _fail(f"position {pos} intent unit identity mismatch")
    intent_started = _parse_utc(intent["started_utc"], f"position {pos} intent")
    if status == "pending":
        if terminal_size is not None:
            _fail(f"position {pos} pending unit has a committed terminal")
        return intent_started, None
    if terminal_size is None:
        _fail(f"position {pos} {status} unit lacks a ledger terminal")
    try:
        terminal = _blind_audit._read_ledger_record(
            root / "terminals" / size_name,
            terminal_size,
            _blind_audit._TERMINAL_KEYS,
            f"position {pos} terminal",
        )
    except _ledger.LedgerCapacityError:
        raise
    except Exception as exc:
        if isinstance(exc, (OSError, MemoryError)):
            raise
        _fail(f"position {pos} terminal rejected: {_short(exc)}")
    if type(terminal["schema"]) is not str or terminal["schema"] != _ledger.TERMINAL_SCHEMA:
        _fail(f"position {pos} terminal schema mismatch")
    if type(terminal["position"]) is not int or terminal["position"] != pos:
        _fail(f"position {pos} terminal position mismatch")
    if terminal["unit_sha256"] != plan["units"][pos]:
        _fail(f"position {pos} terminal unit identity mismatch")
    if terminal["status"] != status:
        _fail(f"position {pos} terminal status disagrees with report")
    terminal_started = _parse_utc(terminal["started_utc"], f"position {pos} terminal")
    terminal_finished = _parse_utc(terminal["finished_utc"], f"position {pos} terminal")
    if terminal_started != intent_started:
        _fail(f"position {pos} ledger intent/terminal start times differ")
    if terminal_finished < terminal_started:
        _fail(f"position {pos} ledger terminal finish predates start")
    return intent_started, terminal_finished


# ---------------------------------------------------------------------------
# Completed and partial unit processing
# ---------------------------------------------------------------------------


def _role_expected_inputs(role: str, info: dict):
    if role in _CONTROL_ROLES:
        return info["expected_evidence"], None, info["original"]
    if role == "sham":
        payload = info["sham_bytes"]
    elif role == "correction":
        payload = info["correction_bytes"]
    else:
        payload = info.get("oracle_payload")
    if type(payload) is not bytes:
        _fail(f"planned {role} payload missing")
    return None, payload, payload


class _Chronology:
    """Shared D95 start/terminal chronology bounds for complete and partial arms."""

    __slots__ = (
        "intent_started",
        "terminal_finished",
        "common_effective",
        "prev_completed_monotonic",
        "prev_completed_utc",
    )

    def __init__(self, intent_started, terminal_finished) -> None:
        self.intent_started = intent_started
        self.terminal_finished = terminal_finished
        self.common_effective: float | None = None
        self.prev_completed_monotonic: float | None = None
        self.prev_completed_utc = None

    def check_start(
        self,
        *,
        effective: float,
        started_utc: str,
        monotonic_start: float,
        completed_utc: str | None = None,
        completed_monotonic: float | None = None,
    ) -> None:
        if type(effective) is not float or not math.isfinite(effective):
            _fail("arm effective deadline invalid")
        if type(monotonic_start) is not float or not math.isfinite(monotonic_start):
            _fail("arm monotonic start invalid")
        if self.common_effective is None:
            self.common_effective = effective
        elif effective != self.common_effective:
            _fail("bundle effective deadlines differ across executed arms")
        if not (monotonic_start < effective <= monotonic_start + _arm.MAX_ARM_S):
            _fail("arm start cutoff relation invalid")
        started_dt = _parse_utc(started_utc, "arm started_utc")
        if started_dt < self.intent_started:
            _fail("arm start UTC predates ledger intent")
        if self.terminal_finished is not None and started_dt > self.terminal_finished:
            _fail("arm start UTC exceeds ledger terminal")
        if self.prev_completed_monotonic is not None:
            if monotonic_start < self.prev_completed_monotonic:
                _fail("bundle arms are not serially monotonic")
            if started_dt < self.prev_completed_utc:
                _fail("bundle arm UTC order is not serial")
        if completed_utc is not None:
            if type(completed_monotonic) is not float or not math.isfinite(completed_monotonic):
                _fail("arm completed monotonic invalid")
            completed_dt = _parse_utc(completed_utc, "arm completed_utc")
            if completed_dt < started_dt:
                _fail("arm completion UTC predates its start")
            if not (monotonic_start <= completed_monotonic < effective):
                _fail("arm completion monotonic is outside the arm cutoff interval")
            if self.terminal_finished is not None and completed_dt > self.terminal_finished:
                _fail("arm completion UTC exceeds ledger terminal")
            self.prev_completed_monotonic = completed_monotonic
            self.prev_completed_utc = completed_dt


def _validate_role_partial(
    *,
    role: str,
    info: dict,
    ledger_index: int,
    position: int,
    expected_bundle_sha: str,
    expected_chosen: bytes,
    raw: dict[str, bytes],
    companion_raw: dict[str, bytes],
    accounted_evidence: set[str],
    accounted_companions: set[str],
    orphans: set[str],
    geom_ids_cache: dict,
    chronology: _Chronology,
) -> None:
    stage_names = {stage: _ROLE_STAGE_NAME[(role, stage)] for stage in _STAGE_FILES}
    comp_names = _companion_names(ledger_index, role)
    m = 0
    while m < len(_NONTERMINAL_STAGES) and stage_names[_NONTERMINAL_STAGES[m]] in raw:
        m += 1
    for stage in _NONTERMINAL_STAGES[m:]:
        if stage_names[stage] in raw:
            _fail("impossible role evidence prefix gap")
    terminal_in = stage_names["terminal"] in raw
    if terminal_in and m not in (1, 2, 5, 6):
        _fail("impossible terminal evidence prefix boundary")
    if m == 0 and not terminal_in:
        _fail("role has companions or closure without evidence")
    last_stage = "terminal" if terminal_in else (_NONTERMINAL_STAGES[m - 1] if m else None)
    parsed: dict[str, dict] = {}
    parse_failed: set[str] = set()
    for stage in ("start", "input", "exchange", "trace"):
        name = stage_names[stage]
        if name not in raw:
            continue
        obj, complete = _classify_json(raw[name], f"position {position} {role} {stage}")
        if complete:
            parsed[stage] = obj
        else:
            if stage != last_stage:
                _fail(f"{stage} record is not complete canonical JSON before prefix end")
            parse_failed.add(stage)
    if terminal_in:
        obj, complete = _classify_json(raw[stage_names["terminal"]], f"position {position} {role} terminal")
        if complete:
            _fail("complete terminal role must be audited as a complete prefix")
        if "terminal" != last_stage:
            _fail("terminal record is not final evidence file")
        parse_failed.add("terminal")
    if "start" in parsed:
        try:
            _arm_audit._validate_start(
                parsed["start"],
                ledger_index=ledger_index,
                position=position,
                role=role,
                bundle_sha256=expected_bundle_sha,
                snapshot_id=info["snapshot_id"],
                case_digest=info["case_digest"],
                chosen=expected_chosen,
            )
        except _ledger.LedgerCapacityError:
            raise
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            _fail(f"partial start record rejected: {_short(exc)}")
        chronology.check_start(
            effective=parsed["start"]["effective_deadline"],
            started_utc=parsed["start"]["started_utc"],
            monotonic_start=parsed["start"]["monotonic_start"],
        )
    elif stage_names["start"] in raw:
        # The last start file may be empty or torn; no successor or companion
        # is permitted by the structural and companion checks below.
        pass
    else:
        _fail("role files present without a start record")
    input_name = stage_names["input"]
    input_complete = "input" in parsed
    if input_name in raw:
        if "input" in parse_failed:
            if role in _DERIVED_ROLES:
                comp_input = comp_names.get("input")
                if comp_input is None or comp_input not in companion_raw:
                    _fail("partial derived input reference lacks its companion")
                orphans.add(comp_input)
        else:
            try:
                _arm_audit._validate_input_record(
                    parsed["input"],
                    role=role,
                    start_sha=_ledger._sha(raw[stage_names["start"]]),
                    chosen=expected_chosen,
                    comp_input_name=comp_names.get("input") or "",
                )
            except _ledger.LedgerCapacityError:
                raise
            except (TypeError, ValueError, OverflowError, RecursionError) as exc:
                _fail(f"partial input record rejected: {_short(exc)}")
            if role in _DERIVED_ROLES:
                comp_input = comp_names["input"]
                if comp_input not in companion_raw:
                    _fail("complete derived input reference lacks its companion")
                if companion_raw[comp_input] != expected_chosen:
                    _fail("companion input bytes disagree with planned input")
                accounted_companions.add(comp_input)
    exchange_obj = None
    exchange_valid = False
    if stage_names["exchange"] in raw and "exchange" not in parse_failed:
        if "start" not in parsed or not input_complete:
            _fail("exchange record without complete start/input prefix")
        try:
            exchange_obj, received = _arm_audit._validate_exchange_record(
                parsed["exchange"],
                raw_stdout=raw[stage_names["stdout"]],
                raw_stderr=raw[stage_names["stderr"]],
                input_sha=_ledger._sha(raw[input_name]),
                chosen_len=len(expected_chosen),
            )
        except _ledger.LedgerCapacityError:
            raise
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            _fail(f"partial exchange record rejected: {_short(exc)}")
        start_m = parsed["start"]["monotonic_start"]
        if received < start_m:
            _fail("partial exchange received monotonic precedes start")
        if exchange_obj.elapsed > received - start_m:
            _fail("partial exchange elapsed exceeds start-to-receive span")
        exchange_valid = True
    trace_name = stage_names["trace"]
    if trace_name in raw and "trace" not in parse_failed:
        if not exchange_valid or exchange_obj is None:
            _fail("complete trace reference lacks complete exchange prefix")
        comp_trace = comp_names["trace"]
        if comp_trace not in companion_raw:
            _fail("complete trace reference lacks its companion")
        trace_bytes = companion_raw[comp_trace]
        try:
            _arm_audit._validate_trace_record(
                parsed["trace"],
                exchange_sha=_ledger._sha(raw[stage_names["exchange"]]),
                trace_bytes=trace_bytes,
                comp_trace_name=comp_trace,
            )
            reply, rejected = _arm_audit._reply_or_rejection(expected_chosen, exchange_obj)
            if reply is None:
                _fail("trace reference retained without a valid ACTION reply")
            decision = reply["decision"]
            if "geom" not in geom_ids_cache:
                geom_ids_cache["geom"] = _arm_audit._geometry_ids(info["snapshot"], info["case"], position)
            _arm_audit._fresh_trace_summary(
                trace_bytes,
                decision=decision,
                case=info["case"],
                position=position,
                geom_ids=geom_ids_cache["geom"],
            )
            if role in _CONTROL_ROLES:
                passed_decision, _decision_reproduced = _arm_audit._decision_or_rejection(
                    position=position,
                    snapshot=info["snapshot"],
                    chosen=expected_chosen,
                    reply=reply,
                    expected=info["expected_evidence"],
                )
                if not passed_decision:
                    _fail("partial control decision rejects expected evidence")
                # The trace is written before 0025 comparison. A failed comparison
                # is possible after this valid trace and before/while a failed
                # terminal is written; never require comparison success here.
        except _ledger.LedgerCapacityError:
            raise
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            _fail(f"partial trace or companion rejected: {_short(exc)}")
        accounted_companions.add(comp_trace)
    elif trace_name in raw and "trace" in parse_failed:
        comp_trace = comp_names["trace"]
        if comp_trace not in companion_raw:
            _fail("partial trace reference lacks its companion")
        orphans.add(comp_trace)
    for kind in ("input", "trace"):
        comp_name = comp_names.get(kind)
        if comp_name is None or comp_name not in companion_raw:
            continue
        if comp_name in accounted_companions:
            continue
        if kind == "input":
            if role not in _DERIVED_ROLES:
                _fail("unexpected input companion for control role")
            if "start" not in parsed:
                _fail("companion input present without a complete start record")
            orphans.add(comp_name)
        else:
            if not exchange_valid or "exchange" not in parsed:
                _fail("companion trace present without a complete exchange record")
            orphans.add(comp_name)
    if terminal_in and orphans:
        _fail("partial terminal carries an orphan companion")
    for name in raw:
        if name in stage_names.values():
            accounted_evidence.add(name)
    for name in companion_raw:
        if name in comp_names.values():
            accounted_companions.add(name)


def _explain_error(exc: BaseException) -> str:
    return _short(f"{type(exc).__name__}: {exc}")


def _check_no_unconsumed(
    raw: dict[str, bytes],
    companion_raw: dict[str, bytes],
    accounted_evidence: set[str],
    accounted_companions: set[str],
    context: str,
) -> None:
    if set(raw) - accounted_evidence:
        _fail(f"{context}: evidence present after stopped prefix")
    if set(companion_raw) - accounted_companions:
        _fail(f"{context}: companion present after stopped prefix")


def _process_unit(
    *,
    root: Path,
    walk: _BundleWalk,
    plan: dict,
    companion_root: Path,
    companion_raw: dict[str, bytes],
    raw: dict[str, bytes],
    report_unit: dict,
    entry,
    blind_row: dict,
    blind_report: dict,
    blind_audit_sha256: str,
    status: str,
    completed: bool,
    ledger_index: int,
    position: int,
):
    if not completed and not raw and not companion_raw:
        return {
            "completed": False,
            "partial_evidence_files": 0,
            "partial_evidence_bytes": 0,
            "partial_companion_files": 0,
            "partial_companion_bytes": 0,
            "orphans": [],
        }
    info = _derive_unit_plan(
        ledger_index=ledger_index,
        position=position,
        entry=entry,
        blind_row=blind_row,
        blind_report=blind_report,
        blind_audit_sha256=blind_audit_sha256,
    )
    if completed:
        intent_started, terminal_finished = _blind_audit._validate_completed_ledger_times(
            root, walk, plan, ledger_index, report_unit
        )
    elif status in ("pending", "failed", "interrupted"):
        intent_started, terminal_finished = _read_noncompleted_times(
            root, walk, plan, ledger_index, status
        )
    else:
        _fail("unexpected unit status")
    accounted_evidence: set[str] = set()
    accounted_companions: set[str] = set()
    orphans: set[str] = set()
    role_results: list[dict] = []
    role_summaries: list[dict] = []
    stop_reason: str | None = None
    stopped = False
    chronology = _Chronology(intent_started, terminal_finished)
    geom_ids_cache: dict[str, object] = {}
    plan_sha = info["plan_sha"]
    plan_bytes = info["plan_bytes"]

    def record_summary(summary: dict) -> None:
        chronology.check_start(
            effective=summary["effective_deadline"],
            started_utc=summary["started_utc"],
            monotonic_start=summary["monotonic_start"],
            completed_utc=summary["completed_utc"],
            completed_monotonic=summary["completed_monotonic"],
        )

    def run_audited_role(role: str, bundle_sha: str, expected_arg, action_arg) -> dict:
        stage_names = {stage: _ROLE_STAGE_NAME[(role, stage)] for stage in _STAGE_FILES}
        records = {name: raw[name] for name in raw if name in stage_names.values()}
        comp_names = _companion_names(ledger_index, role)
        comps = {
            name: companion_raw[name]
            for name in companion_raw
            if name in comp_names.values()
        }
        terminal_name = stage_names["terminal"]
        if terminal_name not in records:
            _fail(f"{role} role lacks terminal record")
        terminal_sha = _ledger._sha(records[terminal_name])
        try:
            summary = _arm_audit.audit_arm(
                ledger_index=ledger_index,
                position=position,
                role=role,
                bundle_sha256=bundle_sha,
                terminal_sha256=terminal_sha,
                snapshot=info["snapshot"],
                expected_evidence=expected_arg,
                action_bytes=action_arg,
                records=records,
                companions=comps,
            )
        except _ledger.LedgerCapacityError:
            raise
        except (OSError, MemoryError):
            raise
        except (ValueError, TypeError, OverflowError, RecursionError) as exc:
            _fail(f"{role} arm audit rejected: {_short(exc)}")
        record_summary(summary)
        accounted_evidence.update(records)
        accounted_companions.update(comps)
        role_summaries.append(summary)
        result = {
            "role": role,
            "ordinal": _record.ROLE_ORDINALS[role],
            "status": summary["status"],
            "terminal_sha256": terminal_sha,
            "skip_reason": None,
        }
        return result

    # Bundle plan.
    bp = "bundle-plan.json"
    if bp in raw:
        bp_obj, bp_complete = _classify_json(raw[bp], "bundle plan")
        if not bp_complete:
            if completed:
                _fail("bundle plan is not complete canonical JSON")
            accounted_evidence.add(bp)
            if companion_raw:
                _fail("companion present without a complete committed bundle plan")
            if len(raw) > 1:
                _fail("evidence present after partial bundle plan")
            return {
                "completed": False,
                "partial_evidence_files": len(raw),
                "partial_evidence_bytes": sum(len(v) for v in raw.values()),
                "partial_companion_files": len(companion_raw),
                "partial_companion_bytes": sum(len(v) for v in companion_raw.values()),
                "orphans": [],
            }
        if raw[bp] != plan_bytes:
            _fail("bundle plan bytes disagree with independently reconstructed plan")
        accounted_evidence.add(bp)
    else:
        if completed:
            _fail("missing bundle plan")
        if raw or companion_raw:
            _fail("files present without a committed bundle plan")
        return {
            "completed": False,
            "partial_evidence_files": len(raw),
            "partial_evidence_bytes": sum(len(v) for v in raw.values()),
            "partial_companion_files": len(companion_raw),
            "partial_companion_bytes": sum(len(v) for v in companion_raw.values()),
            "orphans": [],
        }

    def finish_partial() -> dict:
        _check_no_unconsumed(
            raw, companion_raw, accounted_evidence, accounted_companions, f"position {ledger_index}"
        )
        if completed:
            _fail("completed unit ended on a partial or stopped prefix")
        if orphans and any(name not in companion_raw for name in orphans):
            _fail("orphan inventory inconsistency")
        return {
            "completed": False,
            "partial_evidence_files": len(raw),
            "partial_evidence_bytes": sum(len(v) for v in raw.values()),
            "partial_companion_files": len(companion_raw),
            "partial_companion_bytes": sum(len(v) for v in companion_raw.values()),
            "orphans": sorted(orphans),
        }

    def run_defined_role_partial(role: str, bundle_sha: str, expected_arg, action_arg, chosen: bytes) -> None:
        # Caller sets stopped and finishes.
        _validate_role_partial(
            role=role,
            info=info,
            ledger_index=ledger_index,
            position=position,
            expected_bundle_sha=bundle_sha,
            expected_chosen=chosen,
            raw=raw,
            companion_raw=companion_raw,
            accounted_evidence=accounted_evidence,
            accounted_companions=accounted_companions,
            orphans=orphans,
            geom_ids_cache=geom_ids_cache,
            chronology=chronology,
        )

    # Nonprivileged roles in fixed order.
    for role in _NONPRIV_ROLES:
        stage_names = {stage: _ROLE_STAGE_NAME[(role, stage)] for stage in _STAGE_FILES}
        comp_names = _companion_names(ledger_index, role)
        present_ev = [name for name in raw if name in stage_names.values()]
        present_comp = [name for name in companion_raw if name in comp_names.values()]
        if stop_reason is not None:
            if present_ev or present_comp:
                _fail(f"evidence or companion present for skipped {role} role")
            role_results.append(
                {
                    "role": role,
                    "ordinal": _record.ROLE_ORDINALS[role],
                    "status": "skipped",
                    "terminal_sha256": None,
                    "skip_reason": stop_reason,
                }
            )
            continue
        defn = info["roles_plan"][role]
        if defn["defined"] is not True:
            if present_ev or present_comp:
                _fail(f"evidence or companion present for undefined {role} role")
            role_results.append(
                {
                    "role": role,
                    "ordinal": _record.ROLE_ORDINALS[role],
                    "status": "skipped",
                    "terminal_sha256": None,
                    "skip_reason": defn["reason"],
                }
            )
            continue
        if not present_ev and not present_comp:
            if completed:
                _fail(f"missing evidence for defined {role} role")
            stopped = True
            break
        if not present_ev and present_comp:
            _fail(f"companion present for {role} without evidence")
        expected_arg, action_arg, chosen = _role_expected_inputs(role, info)
        terminal_name = stage_names["terminal"]
        terminal_complete = False
        if terminal_name in raw:
            _obj, terminal_complete = _classify_json(raw[terminal_name], f"position {position} {role} terminal")
        if terminal_complete:
            result = run_audited_role(role, plan_sha, expected_arg, action_arg)
            role_results.append(result)
            if result["status"] == "failed" and role in _CONTROL_ROLES:
                stop_reason = f"control_{role}_failed"
            continue
        # Partial role cutoff.
        run_defined_role_partial(role, plan_sha, expected_arg, action_arg, chosen)
        stopped = True
        break

    if stopped:
        return finish_partial()

    control_passed = (
        role_results[0]["status"] == "ok" and role_results[1]["status"] == "ok"
    )
    if not control_passed and stop_reason is None:
        _fail("control gate failed without control stop reason")
    if control_passed and stop_reason is not None:
        _fail("control stop reason set while both controls passed")
    nonpriv_obj = {
        "schema": _bundle.NONPRIV_SCHEMA,
        "plan_sha256": plan_sha,
        "roles": role_results,
        "control_gate": "passed" if control_passed else "stopped",
    }
    try:
        nonpriv_bytes = _ledger._canonical(nonpriv_obj)
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(f"expected nonpriv closure canonicalization failed: {_short(exc)}")
    if len(nonpriv_bytes) > _bundle.MAX_NONPRIV_BYTES:
        _fail("expected nonpriv closure exceeds byte cap")
    nonpriv_sha = _ledger._sha(nonpriv_bytes)
    nc = "nonpriv-closure.json"
    if nc in raw:
        nc_obj, nc_complete = _classify_json(raw[nc], "nonpriv closure")
        if not nc_complete:
            if completed:
                _fail("nonpriv closure is not complete canonical JSON")
            accounted_evidence.add(nc)
            return finish_partial()
        if raw[nc] != nonpriv_bytes:
            _fail("nonpriv closure bytes disagree with independently reconstructed closure")
        accounted_evidence.add(nc)
    else:
        if completed:
            _fail("missing nonpriv closure")
        return finish_partial()

    oracle_plan_obj = None
    oracle_plan_sha = None
    if not control_passed:
        oracle_result = {
            "role": "oracle",
            "ordinal": _record.ROLE_ORDINALS["oracle"],
            "status": "skipped",
            "terminal_sha256": None,
            "skip_reason": stop_reason,
        }
        if "oracle-plan.json" in raw:
            _fail("oracle plan present when controls failed")
        oracle_ev = [_ROLE_STAGE_NAME[("oracle", stage)] for stage in _STAGE_FILES]
        oracle_names = _companion_names(ledger_index, "oracle")
        if any(name in raw for name in oracle_ev) or any(
            name in companion_raw for name in oracle_names.values()
        ):
            _fail("oracle evidence present when controls failed")
        final_roles = role_results + [oracle_result]
    else:
        # Nonpriv closure matched before any oracle planning.
        op = "oracle-plan.json"
        bc = "bundle-closure.json"
        oracle_ev = [_ROLE_STAGE_NAME[("oracle", stage)] for stage in _STAGE_FILES]
        oracle_names = _companion_names(ledger_index, "oracle")
        if op not in raw:
            if completed:
                _fail("missing oracle plan")
            if any(name in raw for name in oracle_ev) or any(
                name in companion_raw for name in oracle_names.values()
            ) or bc in raw:
                _fail("files present after missing oracle plan")
            return finish_partial()
        op_obj, op_complete = _classify_json(raw[op], "oracle plan")
        if not op_complete:
            if completed:
                _fail("oracle plan is not complete canonical JSON")
            accounted_evidence.add(op)
            return finish_partial()
        try:
            present, center_m, radius_m = _bundle._derive_oracle_geometry(
                info["snapshot"], info["case"], position
            )
            oracle_plan_result = _oracle.plan_oracle(
                info["original"], present=present, center_m=center_m, radius_m=radius_m
            )
            disposition, oracle_payload, box, appended_index = _bundle._validate_oracle_payload(
                oracle_plan_result, info["original"]
            )
        except _ledger.LedgerCapacityError:
            raise
        except (OSError, MemoryError):
            raise
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            _fail(f"oracle plan rejected: {_short(exc)}")
        oracle_plan_obj = {
            "schema": _bundle.ORACLE_SCHEMA,
            "ledger_index": ledger_index,
            "primary_position": position,
            "initial_plan_sha256": plan_sha,
            "nonpriv_closure_sha256": nonpriv_sha,
            "privileged_disposition": disposition,
            "box": None if box is None else [float(value) for value in box],
            "appended_index": appended_index,
            "input_size": len(oracle_payload),
            "input_sha256": _ledger._sha(oracle_payload),
        }
        try:
            oracle_plan_bytes = _ledger._canonical(oracle_plan_obj)
        except _ledger.LedgerCapacityError:
            raise
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            _fail(f"expected oracle plan canonicalization failed: {_short(exc)}")
        if len(oracle_plan_bytes) > _bundle.MAX_ORACLE_BYTES:
            _fail("expected oracle plan exceeds byte cap")
        if raw[op] != oracle_plan_bytes:
            _fail("oracle plan bytes disagree with independently reconstructed oracle plan")
        oracle_plan_sha = _ledger._sha(oracle_plan_bytes)
        accounted_evidence.add(op)
        info["oracle_payload"] = oracle_payload
        # Oracle role (always executed when controls pass).
        present_ev = [name for name in raw if name in oracle_ev]
        present_comp = [name for name in companion_raw if name in oracle_names.values()]
        if not present_ev and not present_comp:
            if completed:
                _fail("missing evidence for defined oracle role")
            stopped = True
            return finish_partial()
        if not present_ev and present_comp:
            _fail("oracle companion present without evidence")
        expected_arg = None
        action_arg = oracle_payload
        oracle_terminal = _ROLE_STAGE_NAME[("oracle", "terminal")]
        terminal_complete = False
        if oracle_terminal in raw:
            _obj, terminal_complete = _classify_json(raw[oracle_terminal], "position oracle terminal")
        if terminal_complete:
            oracle_result = run_audited_role("oracle", oracle_plan_sha, expected_arg, action_arg)
        else:
            run_defined_role_partial("oracle", oracle_plan_sha, expected_arg, action_arg, oracle_payload)
            return finish_partial()
        final_roles = role_results + [oracle_result]

    expected_closure = {
        "schema": _bundle.CLOSURE_SCHEMA,
        "plan_sha256": plan_sha,
        "nonpriv_closure_sha256": nonpriv_sha,
        "oracle_plan_sha256": oracle_plan_sha,
        "roles": final_roles,
    }
    try:
        closure_bytes = _ledger._canonical(expected_closure)
    except _ledger.LedgerCapacityError:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(f"expected bundle closure canonicalization failed: {_short(exc)}")
    if len(closure_bytes) > _bundle.MAX_CLOSURE_BYTES:
        _fail("expected bundle closure exceeds byte cap")
    bc = "bundle-closure.json"
    if bc in raw:
        bc_obj, bc_complete = _classify_json(raw[bc], "bundle closure")
        if not bc_complete:
            if completed:
                _fail("bundle closure is not complete canonical JSON")
            accounted_evidence.add(bc)
            return finish_partial()
        if raw[bc] != closure_bytes:
            _fail("bundle closure bytes disagree with independently reconstructed closure")
        accounted_evidence.add(bc)
    else:
        if completed:
            _fail("missing bundle closure")
        return finish_partial()
    _check_no_unconsumed(
        raw, companion_raw, accounted_evidence, accounted_companions, f"position {ledger_index}"
    )
    if any(name not in companion_raw for name in orphans):
        _fail("orphan inventory inconsistency")
    if not completed:
        return {
            "completed": False,
            "partial_evidence_files": len(raw),
            "partial_evidence_bytes": sum(len(v) for v in raw.values()),
            "partial_companion_files": len(companion_raw),
            "partial_companion_bytes": sum(len(v) for v in companion_raw.values()),
            "orphans": sorted(orphans),
        }
    if orphans:
        _fail("orphan companions present in completed unit")
    plans = {
        "bundle_plan": info["plan_obj"],
        "nonpriv_closure": nonpriv_obj,
        "oracle_plan": oracle_plan_obj,
        "bundle_closure": expected_closure,
    }
    skips = [
        {"role": item["role"], "reason": item["skip_reason"]}
        for item in final_roles
        if item["status"] == "skipped"
    ]
    return {
        "completed": True,
        "plans": plans,
        "skips": skips,
        "roles": role_summaries,
        "partial_evidence_files": 0,
        "partial_evidence_bytes": 0,
        "partial_companion_files": 0,
        "partial_companion_bytes": 0,
        "orphans": [],
    }


# ---------------------------------------------------------------------------
# Public audit entry point
# ---------------------------------------------------------------------------


def _audit_bundles(
    *,
    root,
    companion_root,
    plan,
    entries,
    blind_audit,
    blind_audit_sha256,
) -> dict:
    manifest, manifest_raw, index_raw, index_entries = _validate_manifest_and_index(entries)
    report = _validate_blind_report(blind_audit, blind_audit_sha256, entries, index_raw, index_entries)
    plan_clean, plan_sha = _validate_plan(plan, blind_audit_sha256, index_entries)
    root_path, companion_path = _validate_roots(root, companion_root)
    walk = _BundleWalk(root_path)
    walk.walk_root()
    companion_sizes, companion_total, _companion_count = _walk_companions(companion_path)
    ledger_report = _ledger.inspect_run(root_path, plan_clean)
    try:
        _blind_audit._validate_report_shape(ledger_report, plan_clean)
    except _ledger.LedgerCapacityError:
        raise
    except (OSError, MemoryError):
        raise
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(f"ledger report rejected: {_short(exc)}")
    _validate_report_identity(ledger_report, plan_clean)

    rows: list[dict] = []
    partial_inventory = {
        "units": 0,
        "evidence_files": 0,
        "evidence_bytes": 0,
        "companion_files": 0,
        "companion_bytes": 0,
    }
    orphan_inventory = {"files": 0, "bytes": 0}
    counts = ledger_report["counts"]

    for ledger_index, report_unit in enumerate(ledger_report["units"]):
        primary = ledger_index if ledger_index < 32 else ledger_index + 1
        index_entry = index_entries[ledger_index]
        entry = entries[primary]
        status = report_unit["status"]
        unit_files = walk.units.get(ledger_index, {})
        companion_names = sorted(
            name for name in companion_sizes if _COMPANION_INFO[name][0] == ledger_index
        )
        base_row = {
            "ledger_index": ledger_index,
            "primary_position": primary,
            "unit_sha256": index_entry.unit_sha256,
            "packet_sha256": index_entry.sha256,
            "ledger_status": status,
            "ledger_diagnostic": _detach_ledger_diagnostic(report_unit.get("diagnostic")),
            "evidence": _detach_evidence(report_unit.get("evidence")),
        }
        if status == "unstarted":
            if unit_files or companion_names:
                _fail("files or companions present for unstarted position")
            base_row.update(
                {
                    "companions": [],
                    "partial_files": 0,
                    "partial_bytes": 0,
                    "orphan_companions": [],
                    "orphan_bytes": 0,
                }
            )
            rows.append(base_row)
            continue

        raw: dict[str, bytes] = {}
        unit_dir = root_path / "evidence" / f"{ledger_index:06d}"
        for name, size in sorted(unit_files.items()):
            cap = _EVIDENCE_INFO[name][2]
            raw[name] = _blind_audit._read_bound(
                unit_dir / name,
                size,
                cap,
                f"position {ledger_index} {name}",
            )
        if status in ("completed", "failed", "interrupted"):
            sealed = report_unit.get("evidence")
            if type(sealed) is not list:
                _fail("ledger report evidence list missing")
            expected_prefix = f"evidence/{ledger_index:06d}/"
            sealed_by_name = {}
            for ref in sealed:
                if type(ref) is not dict or set(ref) != {"path", "bytes", "sha256"}:
                    _fail("ledger report evidence reference invalid")
                path_value = ref["path"]
                if type(path_value) is not str or not path_value.startswith(expected_prefix):
                    _fail("ledger report evidence path invalid")
                name = path_value[len(expected_prefix):]
                if name in sealed_by_name:
                    _fail("duplicate sealed evidence name")
                sealed_by_name[name] = ref
            if set(sealed_by_name) != set(raw):
                _fail("unit files disagree with sealed evidence manifest")
            for name, data in raw.items():
                ref = sealed_by_name[name]
                if type(ref["bytes"]) is not int or ref["bytes"] != len(data):
                    _fail("sealed evidence size mismatch at read")
                if type(ref["sha256"]) is not str or _ledger._sha(data) != ref["sha256"]:
                    _fail("sealed evidence digest mismatch at read")
        elif status == "pending":
            if report_unit.get("evidence") != []:
                _fail("pending unit unexpectedly has sealed evidence")

        companion_raw: dict[str, bytes] = {}
        companion_refs = []
        for name in companion_names:
            size = companion_sizes[name]
            info = _COMPANION_INFO[name]
            kind = info[2]
            cap = MAX_COMPANION_INPUT_BYTES if kind == "input" else MAX_TRACE_BYTES
            data = _blind_audit._read_bound(
                companion_path / name,
                size,
                cap,
                f"companion {name}",
            )
            companion_raw[name] = data
            companion_refs.append(
                {
                    "basename": name,
                    "ledger_index": info[0],
                    "role": info[1],
                    "kind": kind,
                    "bytes": len(data),
                    "sha256": _ledger._sha(data),
                }
            )

        processed = _process_unit(
            root=root_path,
            walk=walk,
            plan=plan_clean,
            companion_root=companion_path,
            companion_raw=companion_raw,
            raw=raw,
            report_unit=report_unit,
            entry=entry,
            blind_row=report["rows"][ledger_index],
            blind_report=report,
            blind_audit_sha256=blind_audit_sha256,
            status=status,
            completed=status == "completed",
            ledger_index=ledger_index,
            position=primary,
        )
        orphans = processed["orphans"]
        orphan_bytes = sum(len(companion_raw[name]) for name in orphans)
        partial_files = processed["partial_evidence_files"] + processed["partial_companion_files"]
        partial_bytes = processed["partial_evidence_bytes"] + processed["partial_companion_bytes"]
        base_row.update(
            {
                "companions": companion_refs,
                "partial_files": partial_files,
                "partial_bytes": partial_bytes,
                "orphan_companions": list(orphans),
                "orphan_bytes": orphan_bytes,
            }
        )
        if status == "completed":
            base_row.update(
                {
                    "plans": processed["plans"],
                    "skips": processed["skips"],
                    "roles": processed["roles"],
                }
            )
        else:
            partial_inventory["units"] += 1 if partial_files else 0
            partial_inventory["evidence_files"] += processed["partial_evidence_files"]
            partial_inventory["evidence_bytes"] += processed["partial_evidence_bytes"]
            partial_inventory["companion_files"] += processed["partial_companion_files"]
            partial_inventory["companion_bytes"] += processed["partial_companion_bytes"]
            orphan_inventory["files"] += len(orphans)
            orphan_inventory["bytes"] += orphan_bytes
        rows.append(base_row)
        del raw
        del companion_raw

    ledger_counts = {key: counts[key] for key in _BLIND_COUNTS}
    all_terminal = ledger_counts["pending"] == 0 and ledger_counts["unstarted"] == 0
    if len(rows) != 39:
        _fail("audit rows must contain 39 units")
    return {
        "schema": REPORT_SCHEMA,
        "ledger_plan_sha256": plan_sha,
        "snapshot_manifest_sha256": _ledger._sha(manifest_raw),
        "frame_index_sha256": _ledger._sha(index_raw),
        "blind_audit_sha256": blind_audit_sha256,
        "protocol_sha256": _frames.PROTOCOL_SHA256,
        "plan_sha256": plan_sha,
        "manifest_sha256": _ledger._sha(manifest_raw),
        "index_sha256": _ledger._sha(index_raw),
        "invocation_count": ledger_report["invocation_count"],
        "ledger_bytes": walk.total,
        "structural_bytes": walk.structural_total,
        "evidence_bytes": walk.evidence_total,
        "companion_bytes": companion_total,
        "accounted_bytes": walk.total + companion_total,
        "staging_inventory": {
            "files": walk.staging_files,
            "bytes": walk.staging_bytes,
        },
        "ledger_counts": ledger_counts,
        "all_positions_terminal": all_terminal,
        "partial_inventory": partial_inventory,
        "orphan_inventory": orphan_inventory,
        "rows": rows,
    }


def audit_bundles(
    *,
    root,
    companion_root,
    plan,
    entries,
    blind_audit,
    blind_audit_sha256,
) -> dict:
    """Audit one immutable bundle ledger and companion store without writes or execution."""
    try:
        return _audit_bundles(
            root=root,
            companion_root=companion_root,
            plan=plan,
            entries=entries,
            blind_audit=blind_audit,
            blind_audit_sha256=blind_audit_sha256,
        )
    except (OSError, MemoryError, _ledger.LedgerCapacityError):
        raise
    except _BundleAuditError:
        raise
    except Exception as exc:
        raise _BundleAuditError(
            f"bundle audit: {type(exc).__name__}: {_short(exc)}"
        ) from None
