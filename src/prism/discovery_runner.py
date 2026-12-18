"""PRISM-TASK-0018: recoverable two-pass discovery runner and acquisition gate.

Composes the accepted TASK-0013 ledger, TASK-0017 episode callback and pinned
TASK-0016 forced preflight into one private fixed local coordinator.  It is not a
general scheduler or CLI and does not launch acquisition on import.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import stat
import time
import uuid
from pathlib import Path
from typing import Any

from prism import detector as detector_module
from prism import discovery as discovery_module
from prism import discovery_episode as episode_module
from prism import discovery_preflight as preflight_module
from prism import ledger as ledger_module
from prism import pilot as pilot_module
from prism.discovery import DiscoveryCase
from prism.discovery_episode import record_episode
from research.phase0 import replay as replay_module

TASK = "PRISM-TASK-0018"
VERSION = 1
PREFLIGHT_SCHEMA = "prism-discovery-runner-preflight-v1"
REPORT_SCHEMA = "prism-discovery-runner-report-v1"
BINDING_SCHEMA = "prism-discovery-binding-v1"

ROOT = Path(__file__).resolve().parents[2]
DISCOVERY_REL = Path("artifacts") / "discovery-v1"
PRIMARY_REL = DISCOVERY_REL / "primary"
VERIFICATION_REL = DISCOVERY_REL / "verification"
BINDING_REL = DISCOVERY_REL / "binding.json"
PREFLIGHT_REPORT_REL = Path("artifacts") / "discovery-preflight-02" / "preflight.json"
CHECKPOINT_REL = Path(".cache") / detector_module.WEIGHTS_FILENAME
DISCOVERY_PROTOCOL_REL = Path("docs") / "PRISM-003_DISCOVERY.md"
PILOT_PROTOCOL_REL = Path("docs") / "PRISM-003_PILOT.md"

CHECKPOINT_SHA256 = (
    "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
)
DISCOVERY_PROTOCOL_SHA256 = (
    "bfca688a413a6347d30611578863df620e0c64a0d976adee568aec268c65acee"
)
PILOT_PROTOCOL_SHA256 = pilot_module.PROTOCOL_SHA256
PREFLIGHT_REPORT_SHA256 = episode_module.ACCEPTED_PREFLIGHT_SHA256
MANIFEST_AGGREGATE_SHA256 = (
    "785de161923b209c4bde094ced94025d5edd9d4c5fe98de3d6b11fa3fecf61da"
)
VERIFICATION_ORDER_SHA256 = (
    "babb724ee4938f77b37316f017ee1b82feb383fb6173588e22746b532eb2a4d8"
)
EXPECTED_SIM_PYTHON = "3.12.10"
EXPECTED_VISION_PYTHON = "3.11.0"

MAX_CALLBACK_BYTES = episode_module.MAX_CALLBACK_BYTES
CALLBACK_RESERVE_BYTES = 5_100_000
CLOSEOUT_RESERVE_BYTES = 1_000_000
LEDGER_BUDGET_BYTES = 900_000_000
MAX_LEDGER_BUDGET_BYTES = 900_000_000
MAX_DISCOVERY_TOTAL_BYTES = 2_000_000_000
DISK_HEADROOM_BYTES = 100_000_000

PRIMARY = "primary"
VERIFICATION = "verification"
ROLES = (PRIMARY, VERIFICATION)

_REPARSE_POINT = 0x400
_O_BINARY = getattr(os, "O_BINARY", 0)
_DEPENDENCY_FILES = tuple(
    sorted(
        set(pilot_module.CODE_FILES)
        | {
            "src/prism/discovery.py",
            "src/prism/discovery_preflight.py",
            "src/prism/discovery_episode.py",
            "src/prism/ledger.py",
            "src/prism/discovery_runner.py",
            "docs/PRISM-003_DISCOVERY.md",
            "src/prism/__init__.py",
        }
    )
)
_ALLOWED_DISCOVERY_ENTRIES = frozenset({"binding.json", "primary", "verification"})


class RunnerError(OSError):
    """Validation, provenance, tree or role-precondition rejection."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(obj: object) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_hex64(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _is_linklike(st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode) or bool(
        getattr(st, "st_file_attributes", 0) & _REPARSE_POINT
    )


def _paths() -> dict[str, Path]:
    return {
        "root": ROOT,
        "discovery": ROOT / DISCOVERY_REL,
        "binding": ROOT / BINDING_REL,
        "primary": ROOT / PRIMARY_REL,
        "verification": ROOT / VERIFICATION_REL,
    }


def _optional_lstat(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def _require_regular_file(path: Path, label: str) -> os.stat_result:
    st = _optional_lstat(path)
    if st is None:
        raise RunnerError(f"{label} missing")
    if _is_linklike(st) or not stat.S_ISREG(st.st_mode):
        raise RunnerError(f"{label} must be a regular non-link file")
    return st


def _read_regular_bytes(path: Path, label: str) -> bytes:
    _require_regular_file(path, label)
    with open(path, "rb") as handle:
        return handle.read()


def _require_binding_file(path: Path) -> os.stat_result:
    st = _optional_lstat(path)
    if st is None:
        raise RunnerError("binding.json missing")
    if _is_linklike(st) or not stat.S_ISREG(st.st_mode):
        raise RunnerError("binding.json must be a regular non-link file")
    if st.st_nlink != 1:
        raise RunnerError("binding.json must not be hard-linked")
    return st


def _read_binding_bytes(path: Path) -> bytes:
    _require_binding_file(path)
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except FileNotFoundError:
        raise RunnerError("binding.json missing") from None


def _verify_binding_current(context: dict[str, Any], path: Path) -> None:
    if _read_binding_bytes(path) != context["binding_bytes"]:
        raise RunnerError("binding.json does not match current provenance")


def _read_pinned(rel: Path, expected_sha: str, label: str) -> bytes:
    raw = _read_regular_bytes(ROOT / rel, label)
    actual = _sha256(raw)
    if actual != expected_sha:
        raise RunnerError(f"{label} SHA-256 mismatch")
    return raw


def _git_identity(root: Path) -> dict[str, Any]:
    provenance = pilot_module._git_provenance(root)
    head = provenance.get("revision")
    dirty = provenance.get("dirty")
    if not (
        type(head) is str
        and len(head) == 40
        and all(ch in "0123456789abcdef" for ch in head)
        and type(dirty) is bool
    ):
        raise RunnerError("git HEAD/dirty provenance unavailable")
    return {"head": head, "dirty": dirty}


def _environment_probe(vision_python: object) -> tuple[Path, dict[str, Any]]:
    if "PYTHONPATH" in os.environ:
        raise RunnerError("inherited PYTHONPATH is not allowed")
    os.environ["PYTHONNOUSERSITE"] = "1"
    if not isinstance(vision_python, Path):
        raise RunnerError("vision_python must be a pathlib.Path")
    try:
        sim_info = replay_module._sim_info()
        replay_module.validate_locked(
            sim_info, replay_module.SIM_LOCK, EXPECTED_SIM_PYTHON, "sim"
        )
    except replay_module.ReplayError as exc:
        raise RunnerError(f"sim environment check failed: {exc}") from None
    try:
        resolved = Path(vision_python).resolve(strict=True)
    except OSError:
        raise RunnerError("vision interpreter unavailable") from None
    if not resolved.is_file():
        raise RunnerError("vision interpreter unavailable")
    try:
        vision_info = replay_module.run_vision_probe(resolved)
        replay_module.validate_vision(vision_info, resolved)
        replay_module.validate_locked(
            vision_info, replay_module.VISION_LOCK, EXPECTED_VISION_PYTHON, "vision"
        )
    except replay_module.ReplayError as exc:
        raise RunnerError(f"vision environment check failed: {exc}") from None
    sim_packages = {
        name: {
            "version": str(package["version"]),
            "origin": str(Path(package["origin"]).resolve()),
        }
        for name, package in sorted(sim_info["packages"].items())
    }
    vision_packages = {
        name: {
            "version": str(vision_info["packages"][name]["version"]),
            "origin": str(Path(vision_info["packages"][name]["origin"]).resolve()),
        }
        for name in ("numpy", "pillow", "torch", "torchvision")
    }
    environment = {
        "sim": {
            "python": sim_info["version"],
            "executable": str(Path(sim_info["executable"]).resolve()),
            "prefix": str(Path(sim_info["prefix"]).resolve()),
            "packages": sim_packages,
        },
        "vision": {
            "python": vision_info["version"],
            "executable": str(resolved),
            "prefix": str(Path(vision_info["prefix"]).resolve()),
            "packages": vision_packages,
        },
    }
    return resolved, environment


def _validate_manifest() -> tuple[
    tuple[DiscoveryCase, ...], list[str], list[int]
]:
    cases = discovery_module.discovery_cases()
    if type(cases) is not tuple or len(cases) != 40:
        raise RunnerError("discovery manifest must be a tuple of 40 cases")
    digests: list[str] = []
    seen: set[str] = set()
    raw_parts: list[bytes] = []
    for position, case in enumerate(cases):
        if type(case) is not DiscoveryCase:
            raise RunnerError(f"manifest position {position} is not an exact DiscoveryCase")
        try:
            raw = case.to_bytes()
            rebuilt = DiscoveryCase.from_bytes(raw)
        except (TypeError, ValueError) as exc:
            raise RunnerError(f"manifest position {position} round trip failed: {exc}") from None
        if rebuilt != case or rebuilt.to_bytes() != raw or rebuilt.digest != case.digest:
            raise RunnerError(f"manifest position {position} round trip mismatch")
        if not _is_hex64(case.digest) or case.digest in seen:
            raise RunnerError(f"manifest position {position} digest invalid or duplicate")
        seen.add(case.digest)
        digests.append(case.digest)
        raw_parts.append(raw)
    if _sha256(b"".join(raw_parts)) != MANIFEST_AGGREGATE_SHA256:
        raise RunnerError("discovery manifest aggregate SHA-256 mismatch")
    order = discovery_module.verification_order()
    if type(order) is not tuple or len(order) != 40:
        raise RunnerError("verification order must be a tuple of 40 positions")
    for value in order:
        if type(value) is not int:
            raise RunnerError("verification order must contain built-in integers")
    if (
        any(value < 0 or value >= 40 for value in order)
        or len(set(order)) != 40
        or sorted(order) != list(range(40))
    ):
        raise RunnerError("verification order must be an exact integer permutation")
    if _sha256(bytes(order)) != VERIFICATION_ORDER_SHA256:
        raise RunnerError("verification order SHA-256 mismatch")
    return cases, digests, list(order)


def _code_locks_sha256() -> dict[str, str]:
    result: dict[str, str] = {}
    for relative in _DEPENDENCY_FILES:
        raw = _read_regular_bytes(ROOT / relative, f"dependency {relative}")
        result[relative] = _sha256(raw)
    return result


def _validate_preflight_report(
    cases: tuple[DiscoveryCase, ...], environment: dict[str, Any]
) -> tuple[dict[str, Any], str]:
    raw = _read_pinned(
        PREFLIGHT_REPORT_REL, PREFLIGHT_REPORT_SHA256, "accepted discovery preflight report"
    )
    try:
        report = pilot_module._parse_strict_json(raw, single_line=False)
    except ValueError as exc:
        raise RunnerError(f"accepted discovery preflight report is not strict JSON: {exc}") from None
    if type(report) is not dict:
        raise RunnerError("accepted discovery preflight report must be a JSON object")
    if report.get("schema") != preflight_module.SCHEMA:
        raise RunnerError("accepted discovery preflight report schema mismatch")
    if not _is_int(report.get("version")) or report.get("version") != preflight_module.VERSION:
        raise RunnerError("accepted discovery preflight report version mismatch")
    if report.get("task") != preflight_module.TASK:
        raise RunnerError("accepted discovery preflight report task mismatch")
    if report.get("forced_only") is not True:
        raise RunnerError("accepted discovery preflight report is not forced-only")
    if report.get("label") != preflight_module.FORCED_ONLY_LABEL:
        raise RunnerError("accepted discovery preflight report label mismatch")
    if report.get("manifest_digest") != MANIFEST_AGGREGATE_SHA256:
        raise RunnerError("accepted discovery preflight manifest digest mismatch")
    if report.get("manifest_expected_digest") != MANIFEST_AGGREGATE_SHA256:
        raise RunnerError("accepted discovery preflight expected manifest digest mismatch")
    if report.get("manifest_valid") is not True:
        raise RunnerError("accepted discovery preflight manifest was not valid")
    if report.get("passed") is not True:
        raise RunnerError("accepted discovery preflight report did not pass")
    if report.get("errors") != [] or type(report.get("errors")) is not list:
        raise RunnerError("accepted discovery preflight report contains errors")
    if report.get("identity_errors") != [] or type(report.get("identity_errors")) is not list:
        raise RunnerError("accepted discovery preflight report has identity errors")
    calibration = report.get("calibration")
    if type(calibration) is not dict or calibration.get("passed") is not True:
        raise RunnerError("accepted discovery preflight calibration did not pass")
    if calibration.get("errors") != [] or type(calibration.get("errors")) is not list:
        raise RunnerError("accepted discovery preflight calibration contains errors")
    if not preflight_module._calibration_summary_ok(calibration):
        raise RunnerError("accepted discovery preflight calibration validation failed")
    orientation_check = preflight_module.check_calibration(calibration.get("orientation"))
    if type(orientation_check) is not dict or orientation_check.get("passed") is not True:
        raise RunnerError("accepted discovery preflight orientation validation failed")
    counts = report.get("counts")
    if type(counts) is not dict:
        raise RunnerError("accepted discovery preflight counts missing")
    expected_counts = {
        "planned_cases": 40,
        "executed_cases": 40,
        "passed_cases": 40,
        "failed_cases": 0,
        "planned_controls": 80,
        "controls_passed": 80,
        "go_controls_passed": 40,
        "hold_controls_passed": 40,
    }
    for key, value in expected_counts.items():
        if not _is_int(counts.get(key)) or counts.get(key) != value:
            raise RunnerError(f"accepted discovery preflight count mismatch: {key}")
    records = report.get("records")
    if type(records) is not list or len(records) != 40:
        raise RunnerError("accepted discovery preflight must contain 40 ordered records")
    identity_errors = preflight_module._identity_errors(cases, records)
    if identity_errors:
        raise RunnerError("accepted discovery preflight identities are not ordered")
    validated_rows: list[dict[str, Any]] = []
    for position, (record, case) in enumerate(zip(records, cases)):
        if type(record) is not dict:
            raise RunnerError(f"accepted discovery preflight record {position} is not an object")
        if not preflight_module._record_ok(record):
            raise RunnerError(f"accepted discovery preflight record {position} did not pass checks")
        if not preflight_module._control_passed(record, "go"):
            raise RunnerError(f"accepted discovery preflight record {position} GO control failed")
        if not preflight_module._control_passed(record, "hold"):
            raise RunnerError(f"accepted discovery preflight record {position} HOLD control failed")
        try:
            episode_module._validate_control(record, position, case)
        except (TypeError, ValueError) as exc:
            raise RunnerError(
                f"accepted discovery preflight record {position} is not a usable trusted row: {exc}"
            ) from None
        validated_rows.append(record)
    source_digests = report.get("source_digests")
    if type(source_digests) is not dict or set(source_digests) != set(
        preflight_module._SOURCE_FILES
    ):
        raise RunnerError("accepted discovery preflight source digests mismatch")
    for relative in sorted(preflight_module._SOURCE_FILES):
        expected = source_digests[relative]
        if not _is_hex64(expected):
            raise RunnerError(f"accepted discovery preflight source digest invalid: {relative}")
        actual = _sha256(_read_regular_bytes(ROOT / relative, f"preflight source {relative}"))
        if actual != expected:
            raise RunnerError(f"accepted discovery preflight source digest mismatch: {relative}")
    versions = report.get("versions")
    if type(versions) is not dict:
        raise RunnerError("accepted discovery preflight versions missing")
    if versions.get("python") != environment["sim"]["python"]:
        raise RunnerError("accepted discovery preflight Python version mismatch")
    if versions.get("numpy") != environment["sim"]["packages"]["numpy"]["version"]:
        raise RunnerError("accepted discovery preflight NumPy version mismatch")
    if versions.get("mujoco") != environment["sim"]["packages"]["mujoco"]["version"]:
        raise RunnerError("accepted discovery preflight simulator version mismatch")
    if type(versions.get("python_executable")) is not str:
        raise RunnerError("accepted discovery preflight interpreter field invalid")
    report["records"] = validated_rows
    return report, _sha256(raw)


def _build_context(vision_python: object) -> dict[str, Any]:
    if "PYTHONPATH" in os.environ:
        raise RunnerError("inherited PYTHONPATH is not allowed")
    os.environ["PYTHONNOUSERSITE"] = "1"
    resolved_vision, environment = _environment_probe(vision_python)
    _read_pinned(CHECKPOINT_REL, CHECKPOINT_SHA256, "cached checkpoint")
    _read_pinned(DISCOVERY_PROTOCOL_REL, DISCOVERY_PROTOCOL_SHA256, "discovery protocol")
    _read_pinned(PILOT_PROTOCOL_REL, PILOT_PROTOCOL_SHA256, "pilot protocol")
    cases, case_digests, verification_positions = _validate_manifest()
    code_hashes = _code_locks_sha256()
    report, report_sha = _validate_preflight_report(cases, environment)
    git = _git_identity(ROOT)
    binding = {
        "schema": BINDING_SCHEMA,
        "version": VERSION,
        "task": TASK,
        "code_locks_sha256": code_hashes,
        "checkpoint": {"path": CHECKPOINT_REL.as_posix(), "sha256": CHECKPOINT_SHA256},
        "preflight_report": {
            "path": PREFLIGHT_REPORT_REL.as_posix(),
            "sha256": PREFLIGHT_REPORT_SHA256,
        },
        "protocols": {
            "pilot": {
                "path": PILOT_PROTOCOL_REL.as_posix(),
                "sha256": PILOT_PROTOCOL_SHA256,
            },
            "discovery": {
                "path": DISCOVERY_PROTOCOL_REL.as_posix(),
                "sha256": DISCOVERY_PROTOCOL_SHA256,
            },
        },
        "manifest": {
            "aggregate_sha256": MANIFEST_AGGREGATE_SHA256,
            "primary_positions": list(range(40)),
            "primary_case_digests": list(case_digests),
            "verification_positions": list(verification_positions),
            "verification_case_digests": [
                case_digests[position] for position in verification_positions
            ],
            "verification_order_sha256": VERIFICATION_ORDER_SHA256,
        },
        "environment": environment,
        "git": git,
    }
    binding_bytes = _canonical(binding)
    return {
        "resolved_vision": resolved_vision,
        "environment": environment,
        "cases": cases,
        "case_digests": list(case_digests),
        "verification_positions": list(verification_positions),
        "report": report,
        "report_sha256": report_sha,
        "controls": list(report["records"]),
        "binding": binding,
        "binding_bytes": binding_bytes,
        "binding_sha256": _sha256(binding_bytes),
        "code_hashes": code_hashes,
    }


def preflight(*, vision_python: Path) -> dict:
    """Read-only deterministic provenance check before any acquisition."""
    context = _build_context(vision_python)
    report = context["report"]
    return {
        "schema": PREFLIGHT_SCHEMA,
        "version": VERSION,
        "task": TASK,
        "binding": context["binding"],
        "binding_sha256": context["binding_sha256"],
        "preflight_report": {
            "path": PREFLIGHT_REPORT_REL.as_posix(),
            "sha256": context["report_sha256"],
            "schema": report["schema"],
            "version": report["version"],
            "records": len(report["records"]),
            "counts": report["counts"],
        },
        "checks": {
            "inherited_pythonpath_absent": True,
            "sim_environment_locked": True,
            "vision_environment_locked": True,
            "checkpoint_sha256": True,
            "protocols_sha256": True,
            "manifest_and_order_sha256": True,
            "preflight_report_sha256": True,
            "preflight_report_strict_valid": True,
            "preflight_forced_only": True,
            "preflight_calibration": True,
            "preflight_ordered_identities": True,
            "preflight_40_passed_records_and_checks": True,
            "preflight_source_digests": True,
            "preflight_versions": True,
            "git_provenance": True,
        },
    }


def _reject_links_and_special(path: Path) -> None:
    st = os.lstat(path)
    if _is_linklike(st):
        raise RunnerError(f"link or junction not allowed: {path.name}")
    if stat.S_ISDIR(st.st_mode):
        with os.scandir(path) as iterator:
            entries = [Path(entry.path) for entry in iterator]
        for child in entries:
            _reject_links_and_special(child)
    elif not stat.S_ISREG(st.st_mode):
        raise RunnerError(f"non-regular entry not allowed: {path.name}")


def _validate_tree_layout(paths: dict[str, Path]) -> None:
    root = paths["root"]
    root_stat = _optional_lstat(root)
    if root_stat is None:
        raise RunnerError("repository root missing")
    if _is_linklike(root_stat) or not stat.S_ISDIR(root_stat.st_mode):
        raise RunnerError("repository root must be a non-link directory")
    artifacts = root / "artifacts"
    st = _optional_lstat(artifacts)
    if st is not None and (_is_linklike(st) or not stat.S_ISDIR(st.st_mode)):
        raise RunnerError("artifacts path must be a non-link directory")
    discovery = paths["discovery"]
    st = _optional_lstat(discovery)
    if st is None:
        return
    if _is_linklike(st) or not stat.S_ISDIR(st.st_mode):
        raise RunnerError("discovery-v1 root must be a non-link directory")
    _reject_links_and_special(discovery)
    with os.scandir(discovery) as iterator:
        names = sorted(entry.name for entry in iterator)
    unexpected = [name for name in names if name not in _ALLOWED_DISCOVERY_ENTRIES]
    if unexpected:
        raise RunnerError(f"unexpected entry in discovery-v1 root: {unexpected[0]}")
    if "binding.json" in names:
        _require_binding_file(paths["binding"])
    for name in ("primary", "verification"):
        if name in names:
            st = _optional_lstat(paths[name])
            if st is None or _is_linklike(st) or not stat.S_ISDIR(st.st_mode):
                raise RunnerError(f"{name} path must be a non-link directory")


def _publish_no_replace(target: Path, data: bytes) -> None:
    temp = target.parent / f".binding-{os.getpid()}-{uuid.uuid4().hex}.tmp"
    fd: int | None = None
    try:
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY, 0o600)
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
        os.close(fd)
        fd = None
        if _optional_lstat(target) is not None:
            raise RunnerError("binding.json already exists; refusing to overwrite")
        try:
            if os.name == "nt":
                os.rename(temp, target)
            else:
                os.link(temp, target)
                os.unlink(temp)
        except FileExistsError:
            raise RunnerError("binding.json already exists; refusing to overwrite") from None
        if os.name != "nt":
            dir_fd = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if _optional_lstat(temp) is not None:
            try:
                os.unlink(temp)
            except OSError:
                pass


def _publish_binding_if_needed(context: dict[str, Any], paths: dict[str, Path]) -> None:
    if _optional_lstat(paths["binding"]) is not None:
        _verify_binding_current(context, paths["binding"])
        return
    if (
        _optional_lstat(paths["primary"]) is not None
        or _optional_lstat(paths["verification"]) is not None
    ):
        raise RunnerError("existing ledger without binding.json; refusing to recreate binding")
    artifacts = paths["root"] / "artifacts"
    if _optional_lstat(artifacts) is None:
        artifacts.mkdir(parents=True)
    if _optional_lstat(paths["discovery"]) is None:
        paths["discovery"].mkdir()
    else:
        st = _optional_lstat(paths["discovery"])
        assert st is not None
        if _is_linklike(st) or not stat.S_ISDIR(st.st_mode):
            raise RunnerError("discovery-v1 root must be a non-link directory")
        with os.scandir(paths["discovery"]) as iterator:
            if any(True for _ in iterator):
                raise RunnerError("unexpected content in discovery-v1 root before binding")
    _publish_no_replace(paths["binding"], context["binding_bytes"])


def _build_plan(
    role: str,
    context: dict[str, Any],
    positions: list[int],
    primary_report_sha256: str | None = None,
) -> dict[str, Any]:
    units = [context["case_digests"][position] for position in positions]
    config = {
        "task": TASK,
        "version": VERSION,
        "role": role,
        "binding_sha256": context["binding_sha256"],
        "positions": list(positions),
        "budget_bytes": LEDGER_BUDGET_BYTES,
    }
    if role == VERIFICATION:
        if not _is_hex64(primary_report_sha256):
            raise RunnerError("verification plan requires primary report digest")
        config["primary_report_sha256"] = primary_report_sha256
    return {
        "run_id": f"prism-discovery-v1-{role}",
        "split": "development",
        "config_sha256": _sha256(_canonical(config)),
        "code_sha256": _sha256(_canonical(context["binding"]["code_locks_sha256"])),
        "environment_sha256": _sha256(_canonical(context["binding"]["environment"])),
        "model_sha256": context["binding"]["checkpoint"]["sha256"],
        "units": units,
        "budget_bytes": LEDGER_BUDGET_BYTES,
    }


def _is_sealed(report: dict[str, Any], planned: int) -> bool:
    if type(report) is not dict or report.get("schema") != ledger_module.REPORT_SCHEMA:
        raise RunnerError("validated ledger report schema mismatch")
    counts = report.get("counts")
    if type(counts) is not dict:
        raise RunnerError("validated ledger counts missing")
    if counts.get("planned") != planned:
        raise RunnerError("validated ledger planned count mismatch")
    return bool(
        counts.get("started") == planned
        and counts.get("pending") == 0
        and counts.get("unstarted") == 0
        and counts.get("completed", 0)
        + counts.get("failed", 0)
        + counts.get("interrupted", 0)
        == planned
    )


def _tree_bytes(path: Path) -> int:
    st = _optional_lstat(path)
    if st is None:
        return 0
    total = 0
    stack = [path]
    while stack:
        current = stack.pop()
        st = _optional_lstat(current)
        if st is None:
            raise RunnerError(f"measured tree entry missing: {current.name}")
        if _is_linklike(st):
            raise RunnerError(f"link or junction in measured tree: {current.name}")
        if stat.S_ISDIR(st.st_mode):
            with os.scandir(current) as iterator:
                for entry in iterator:
                    stack.append(Path(entry.path))
        elif stat.S_ISREG(st.st_mode):
            total += st.st_size
        else:
            raise RunnerError(f"non-regular entry in measured tree: {current.name}")
    return total


def _discovery_artifacts_bytes() -> int:
    artifacts = ROOT / "artifacts"
    st = _optional_lstat(artifacts)
    if st is None:
        return 0
    if _is_linklike(st) or not stat.S_ISDIR(st.st_mode):
        raise RunnerError("artifacts path must be a non-link directory")
    total = 0
    with os.scandir(artifacts) as iterator:
        entries = [Path(entry.path) for entry in iterator]
    for entry in entries:
        if entry.name.lower().startswith("discovery-"):
            total += _tree_bytes(entry)
    return total


def _free_disk(path: Path) -> int:
    return int(shutil.disk_usage(path).free)


def _enforce_capacity(
    ledger_root: Path, remaining: int, *, extra_bytes: int = 0
) -> None:
    if remaining <= 0:
        return
    reservation = remaining * CALLBACK_RESERVE_BYTES + CLOSEOUT_RESERVE_BYTES
    ledger_bytes = _tree_bytes(ledger_root)
    if ledger_bytes + reservation > MAX_LEDGER_BUDGET_BYTES:
        raise ledger_module.LedgerCapacityError(
            "ledger capacity reservation exceeds the 900,000,000 byte allowance"
        )
    discovery_total = _discovery_artifacts_bytes()
    if discovery_total + extra_bytes + reservation > MAX_DISCOVERY_TOTAL_BYTES:
        raise ledger_module.LedgerCapacityError(
            "discovery artifacts capacity reservation exceeds the 2,000,000,000 byte allowance"
        )
    if _free_disk(ROOT) < reservation + extra_bytes + DISK_HEADROOM_BYTES:
        raise ledger_module.LedgerCapacityError(
            "insufficient free disk headroom beyond reserved bytes"
        )


def _check_return_capacity(ledger_root: Path) -> None:
    ledger_bytes = _tree_bytes(ledger_root)
    if ledger_bytes > MAX_LEDGER_BUDGET_BYTES:
        raise ledger_module.LedgerCapacityError(
            "ledger usage exceeds the 900,000,000 byte allowance on return"
        )
    discovery_total = _discovery_artifacts_bytes()
    if discovery_total > MAX_DISCOVERY_TOTAL_BYTES:
        raise ledger_module.LedgerCapacityError(
            "discovery artifacts usage exceeds the 2,000,000,000 byte allowance on return"
        )
    if _free_disk(ROOT) < DISK_HEADROOM_BYTES:
        raise ledger_module.LedgerCapacityError(
            "insufficient free disk headroom on return"
        )


def _empty_counts() -> dict[str, int]:
    return {
        "planned": 0,
        "started": 0,
        "completed": 0,
        "failed": 0,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 0,
    }


def _invocation_observations(
    *,
    started_utc: str,
    started: float,
    ledger_root: Path,
    ledger_bytes: int,
    binding_bytes: int,
) -> dict[str, Any]:
    finished_utc = _utc_now()
    return {
        "utc": finished_utc,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "elapsed_s": round(max(0.0, time.monotonic() - started), 6),
        "bytes": {
            "binding": binding_bytes,
            "ledger": ledger_bytes,
            "discovery_artifacts_total": _discovery_artifacts_bytes(),
        },
        "free_disk_bytes": _free_disk(ROOT),
        "parent_peak_working_set_bytes": pilot_module._peak_working_set(),
    }


def _zero_eligible_report(
    context: dict[str, Any],
    *,
    started_utc: str,
    started: float,
    primary_report_sha256: str,
) -> dict[str, Any]:
    counts = _empty_counts()
    return {
        "schema": REPORT_SCHEMA,
        "version": VERSION,
        "task": TASK,
        "role": VERIFICATION,
        "provenance_digest": context["binding_sha256"],
        "binding_sha256": context["binding_sha256"],
        "binding_path": BINDING_REL.as_posix(),
        "original_position_mapping": [],
        "original_positions": [],
        "eligible_positions": [],
        "eligible_count": 0,
        "primary_report_sha256": primary_report_sha256,
        "completed_count": 0,
        "failed_count": 0,
        "interrupted_count": 0,
        "completion_status": "no_eligible",
        "complete": False,
        "zero_eligible": True,
        "counts": counts,
        "ledger": None,
        "invocation": _invocation_observations(
            started_utc=started_utc,
            started=started,
            ledger_root=ROOT / VERIFICATION_REL,
            ledger_bytes=0,
            binding_bytes=len(context["binding_bytes"]),
        ),
    }


def run_pass(role: str, *, vision_python: Path) -> dict:
    """Run or resume exactly one explicit primary or verification role."""
    started = time.monotonic()
    started_utc = _utc_now()
    if type(role) is not str or role not in ROLES:
        raise RunnerError("role must be an explicit 'primary' or 'verification'")
    paths = _paths()
    _validate_tree_layout(paths)
    context = _build_context(vision_python)
    binding_exists = _optional_lstat(paths["binding"]) is not None
    if binding_exists:
        _verify_binding_current(context, paths["binding"])
    if not binding_exists and (
        _optional_lstat(paths["primary"]) is not None
        or _optional_lstat(paths["verification"]) is not None
    ):
        raise RunnerError("existing ledger without binding.json; refusing to recreate binding")
    primary_plan = _build_plan(PRIMARY, context, list(range(40)))
    primary_report_sha256: str | None = None
    if role == PRIMARY:
        primary_report = ledger_module.inspect_run(paths["primary"], primary_plan)
        if _optional_lstat(paths["verification"]) is not None and not _is_sealed(
            primary_report, 40
        ):
            raise RunnerError("verification exists while primary is missing or not sealed")
        ledger_root = paths["primary"]
        positions = list(range(40))
        plan = primary_plan
        inspected = primary_report
        eligible_count = 40
        if not _is_sealed(inspected, 40):
            counts = inspected["counts"]
            remaining = int(counts["unstarted"]) + int(counts["pending"])
            extra_bytes = 0 if binding_exists else len(context["binding_bytes"])
            _enforce_capacity(ledger_root, remaining, extra_bytes=extra_bytes)
        _publish_binding_if_needed(context, paths)
    else:
        primary_report = ledger_module.inspect_run(paths["primary"], primary_plan)
        if not _is_sealed(primary_report, 40):
            raise RunnerError("primary sweep is not complete and sealed; verification blocked")
        if not binding_exists:
            raise RunnerError("existing primary ledger without binding.json")
        primary_report_sha256 = _sha256(_canonical(primary_report))
        eligible_positions = [
            position
            for position in context["verification_positions"]
            if primary_report["units"][position]["status"] == "completed"
        ]
        eligible_count = len(eligible_positions)
        if eligible_count == 0:
            if _optional_lstat(paths["verification"]) is not None:
                raise RunnerError("verification ledger exists with no eligible positions")
            _check_return_capacity(paths["verification"])
            return _zero_eligible_report(
                context,
                started_utc=started_utc,
                started=started,
                primary_report_sha256=primary_report_sha256,
            )
        ledger_root = paths["verification"]
        positions = eligible_positions
        plan = _build_plan(VERIFICATION, context, positions, primary_report_sha256)
        inspected = ledger_module.inspect_run(paths["verification"], plan)
        if not _is_sealed(inspected, len(positions)):
            counts = inspected["counts"]
            remaining = int(counts["unstarted"]) + int(counts["pending"])
            _enforce_capacity(ledger_root, remaining)
    unit_count = len(positions)

    def work(position: int, evidence_dir: Path) -> None:
        try:
            _enforce_capacity(ledger_root, unit_count - position)
            _verify_binding_current(context, paths["binding"])
        except RunnerError as exc:
            raise OSError(f"runner global integrity fault: {exc}") from exc
        original_position = positions[position]
        record_episode(
            evidence_dir,
            position=original_position,
            control=context["controls"][original_position],
            vision_python=context["resolved_vision"],
        )

    ledger_report = ledger_module.run(ledger_root, plan, work)
    _verify_binding_current(context, paths["binding"])
    _check_return_capacity(ledger_root)
    counts = ledger_report["counts"]
    complete = bool(
        counts.get("pending") == 0
        and counts.get("unstarted") == 0
        and counts.get("completed", 0)
        + counts.get("failed", 0)
        + counts.get("interrupted", 0)
        == counts.get("planned", 0)
    )
    ledger_bytes = _tree_bytes(ledger_root)
    return {
        "schema": REPORT_SCHEMA,
        "version": VERSION,
        "task": TASK,
        "role": role,
        "provenance_digest": context["binding_sha256"],
        "binding_sha256": context["binding_sha256"],
        "binding_path": BINDING_REL.as_posix(),
        "original_position_mapping": list(positions),
        "original_positions": list(positions),
        "eligible_positions": list(positions),
        "eligible_count": eligible_count,
        "primary_report_sha256": primary_report_sha256,
        "completed_count": int(counts["completed"]),
        "failed_count": int(counts["failed"]),
        "interrupted_count": int(counts["interrupted"]),
        "completion_status": "complete" if complete else "incomplete",
        "complete": complete,
        "zero_eligible": False,
        "counts": counts,
        "ledger": ledger_report,
        "invocation": _invocation_observations(
            started_utc=started_utc,
            started=started,
            ledger_root=ledger_root,
            ledger_bytes=ledger_bytes,
            binding_bytes=len(context["binding_bytes"]),
        ),
    }
