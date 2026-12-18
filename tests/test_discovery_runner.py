"""Focused synthetic controls for PRISM-TASK-0018 discovery runner."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from prism import discovery as discovery_module
from prism import discovery_episode as episode_module
from prism import discovery_preflight as preflight_module
from prism import discovery_runner as runner
from prism import ledger
from prism import pilot as pilot_module
from research.phase0 import replay as replay_module

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _snapshot(root: Path) -> dict[str, object]:
    result: dict[str, object] = {}
    if not root.exists():
        return result
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        st = os.lstat(path)
        if os.path.isdir(path):
            result[rel] = ("dir", None)
        else:
            result[rel] = ("file", path.read_bytes(), st.st_mtime_ns)
    return result


def _fixture_record(position: int, case: discovery_module.DiscoveryCase) -> dict:
    obstacle = case.obstacle_mm
    classification = "absent" if obstacle is None else ("clear" if case.level == 0 else "partial")
    if classification == "absent":
        target, reference, fraction = 0, None, None
    elif classification == "clear":
        reference, target = 1000, 995
        fraction = target / reference
    else:
        reference, target = 1000, 500
        fraction = target / reference
    visibility = {
        "classification": classification,
        "target_pixels": target,
        "reference_pixels": reference,
        "fraction": fraction,
        "mask_pixels": target,
        "mask_count_matches": True,
        "errors": [],
        "passed": True,
    }
    measurement = {
        key: visibility[key]
        for key in (
            "classification",
            "target_pixels",
            "reference_pixels",
            "fraction",
            "mask_pixels",
        )
    }
    clearance = {
        "carriage_screen_clearance_m": 0.02,
        "obstacle_screen_clearance_m": None if obstacle is None else 0.01,
    }
    geometry = {
        "clearance": clearance,
        "obstacle_mm": None if obstacle is None else list(obstacle),
        "screen_mm": list(case.screen_mm),
    }

    def digest(label: str) -> str:
        return _sha(f"fixture:{position}:{label}".encode())

    files = {
        "xml": {"bytes": 123, "path": f"cases/{position:02d}/world.xml", "sha256": digest("xml")},
        "observation": {
            "bytes": 307211,
            "path": f"cases/{position:02d}/observation.bin",
            "sha256": digest("observation"),
        },
        "mask": {"bytes": 102528, "path": f"cases/{position:02d}/mask.npy", "sha256": digest("mask")},
    }
    return {
        "position": position,
        "seed": case.seed,
        "lateral_mm": case.lateral_mm,
        "level": case.level,
        "case_digest": case.digest,
        "files": files,
        "geometry": geometry,
        "rgb_sha256": digest("rgb"),
        "observation_sha256": digest("pixel"),
        "visibility": visibility,
        "measurements": {"visibility": measurement},
        "forced": {
            "go": {"checks": {"expected_target_contact": True}, "errors": [], "passed": True},
            "hold": {
                "checks": {"stationary_within_tolerance": True},
                "errors": [],
                "passed": True,
            },
        },
        "checks": {
            "case_identity": True,
            "clearance": True,
            "observation_roundtrip": True,
            "reset_rgb_identical": True,
            "visibility": True,
            "forced_go": True,
            "forced_hold": True,
        },
        "errors": [],
        "passed": True,
        "elapsed_s": 0.0,
    }


def _make_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    root = tmp_path / "fixture-repo"
    assert root.resolve() != REPO_ROOT.resolve()
    root.mkdir(parents=True)
    for relative in runner._DEPENDENCY_FILES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"fixture dependency {relative}\n".encode())
    checkpoint_rel = runner.CHECKPOINT_REL
    checkpoint_path = root / checkpoint_rel
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_bytes(b"fixture cached checkpoint bytes")
    discovery_protocol_path = root / runner.DISCOVERY_PROTOCOL_REL
    pilot_protocol_path = root / runner.PILOT_PROTOCOL_REL
    vision_exe = root / "vision_venv" / "Scripts" / "python.exe"
    vision_exe.parent.mkdir(parents=True, exist_ok=True)
    vision_exe.write_bytes(b"fixture vision interpreter")
    sim_exe = root / "sim_venv" / "Scripts" / "python.exe"
    sim_exe.parent.mkdir(parents=True, exist_ok=True)
    sim_exe.write_bytes(b"fixture sim interpreter")
    sim_prefix = (root / "sim_venv").resolve()
    vision_prefix = (root / "vision_venv").resolve()

    def package(prefix: Path, name: str, version: str) -> dict[str, str]:
        return {
            "version": version,
            "origin": str((prefix / "site-packages" / name / "__init__.py").resolve()),
        }

    environment = {
        "sim": {
            "python": "3.12.10",
            "executable": str(sim_exe.resolve()),
            "prefix": str(sim_prefix),
            "packages": {
                "numpy": package(sim_prefix, "numpy", "2.2.6"),
                "mujoco": package(sim_prefix, "mujoco", "3.3.7"),
                "pyopengl": package(sim_prefix, "opengl", "4.0.0"),
            },
        },
        "vision": {
            "python": "3.11.0",
            "executable": str(vision_exe.resolve()),
            "prefix": str(vision_prefix),
            "packages": {
                "numpy": package(vision_prefix, "numpy", "2.4.6"),
                "pillow": package(vision_prefix, "PIL", "12.1.1"),
                "torch": package(vision_prefix, "torch", "2.10.0+cpu"),
                "torchvision": package(vision_prefix, "torchvision", "0.25.0+cpu"),
            },
        },
    }
    cases = discovery_module.discovery_cases()
    records = [_fixture_record(pos, case) for pos, case in enumerate(cases)]
    source_digests = {
        relative: _sha((root / relative).read_bytes())
        for relative in preflight_module._SOURCE_FILES
    }
    report = {
        "schema": preflight_module.SCHEMA,
        "version": preflight_module.VERSION,
        "task": preflight_module.TASK,
        "forced_only": True,
        "label": preflight_module.FORCED_ONLY_LABEL,
        "manifest_digest": runner.MANIFEST_AGGREGATE_SHA256,
        "manifest_expected_digest": runner.MANIFEST_AGGREGATE_SHA256,
        "manifest_valid": True,
        "source_digests": source_digests,
        "versions": {
            "python": "3.12.10",
            "python_executable": str(sim_exe.resolve()),
            "platform": "fixture-platform",
            "mujoco": "3.3.7",
            "numpy": "2.2.6",
        },
        "calibration": {
            "schema": "prism-discovery-calibration-v1",
            "passed": True,
            "errors": [],
            "orientation": {
                "passed": True,
                "failures": [],
                "rgb_orientation_passed": True,
                "segmentation_checked": True,
                "segmentation_orientation_passed": True,
                "max_rgb_error_px": 0.125,
                "max_segmentation_error_px": 0.125,
            },
            "files": {},
        },
        "records": records,
        "counts": {
            "planned_cases": 40,
            "executed_cases": 40,
            "passed_cases": 40,
            "failed_cases": 0,
            "planned_controls": 80,
            "go_controls_passed": 40,
            "hold_controls_passed": 40,
            "controls_passed": 80,
        },
        "duplicate_groups": [],
        "identity_errors": [],
        "errors": [],
        "passed": True,
    }
    report_path = root / runner.PREFLIGHT_REPORT_REL
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_bytes = (json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    report_path.write_bytes(report_bytes)
    pins = {
        "checkpoint": _sha(checkpoint_path.read_bytes()),
        "discovery_protocol": _sha(discovery_protocol_path.read_bytes()),
        "pilot_protocol": _sha(pilot_protocol_path.read_bytes()),
        "preflight_report": _sha(report_bytes),
    }
    monkeypatch.setattr(runner, "ROOT", root)
    monkeypatch.setattr(runner, "CHECKPOINT_SHA256", pins["checkpoint"])
    monkeypatch.setattr(runner, "DISCOVERY_PROTOCOL_SHA256", pins["discovery_protocol"])
    monkeypatch.setattr(runner, "PILOT_PROTOCOL_SHA256", pins["pilot_protocol"])
    monkeypatch.setattr(runner, "PREFLIGHT_REPORT_SHA256", pins["preflight_report"])
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    monkeypatch.setattr(
        runner,
        "_environment_probe",
        lambda vision_python: (vision_exe.resolve(), copy.deepcopy(environment)),
    )
    monkeypatch.setattr(
        runner,
        "_git_identity",
        lambda repo: {"head": "0123456789abcdef0123456789abcdef01234567", "dirty": False},
    )
    return {
        "root": root,
        "paths": runner._paths(),
        "report": report,
        "report_path": report_path,
        "report_bytes": report_bytes,
        "records": records,
        "cases": cases,
        "environment": environment,
        "pins": pins,
        "vision_python": vision_exe,
        "vision_resolved": vision_exe.resolve(),
        "checkpoint_path": checkpoint_path,
        "discovery_protocol_path": discovery_protocol_path,
        "pilot_protocol_path": pilot_protocol_path,
    }


@pytest.fixture
def fx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    return _make_fixture(tmp_path, monkeypatch)


class _Stub:
    def __init__(
        self,
        *,
        fail: set[int] | None = None,
        fatal: dict[int, BaseException] | None = None,
        interrupt: set[int] | None = None,
        on_call: object | None = None,
    ) -> None:
        self.calls: list[dict] = []
        self.fail = set() if fail is None else set(fail)
        self.fatal = {} if fatal is None else dict(fatal)
        self.interrupt = set() if interrupt is None else set(interrupt)
        self.on_call = on_call

    def __call__(self, directory: Path, *, position: int, control: dict, vision_python: Path) -> None:
        assert directory.is_dir()
        assert directory.parent.name == "evidence"
        assert not any(directory.iterdir())
        self.calls.append(
            {
                "position": position,
                "control": control,
                "vision_python": vision_python,
                "directory": directory,
            }
        )
        (directory / "result.json").write_bytes(
            f'{{"position":{position},"fixture":true}}'.encode()
        )
        if self.on_call is not None:
            self.on_call(position)
        if position in self.interrupt:
            raise KeyboardInterrupt("synthetic interrupt")
        if position in self.fail:
            raise RuntimeError("synthetic ordinary episode failure")
        if position in self.fatal:
            raise self.fatal[position]


def _stored_plan(root: Path, name: str) -> dict:
    return json.loads((root / "artifacts" / "discovery-v1" / name / "plan.json").read_text())


def test_preflight_is_deterministic_strict_json_read_only(fx: dict) -> None:
    before = _snapshot(fx["root"])
    first = runner.preflight(vision_python=fx["vision_python"])
    second = runner.preflight(vision_python=fx["vision_python"])
    assert first == second
    assert runner._canonical(first) == runner._canonical(second)
    assert json.loads(json.dumps(first, allow_nan=False)) == first
    assert first["schema"] == runner.PREFLIGHT_SCHEMA
    assert first["version"] == runner.VERSION
    assert all(value is True for value in first["checks"].values())
    binding = first["binding"]
    assert binding["schema"] == runner.BINDING_SCHEMA
    assert set(binding["code_locks_sha256"]) == set(runner._DEPENDENCY_FILES)
    assert binding["checkpoint"]["sha256"] == fx["pins"]["checkpoint"]
    assert binding["preflight_report"]["sha256"] == fx["pins"]["preflight_report"]
    assert set(binding["protocols"]) == {"pilot", "discovery"}
    assert binding["manifest"]["primary_positions"] == list(range(40))
    assert binding["manifest"]["primary_case_digests"] == [
        case.digest for case in discovery_module.discovery_cases()
    ]
    assert binding["manifest"]["verification_positions"] == list(
        discovery_module.verification_order()
    )
    assert binding["environment"] == fx["environment"]
    assert set(binding["git"]) == {"head", "dirty"}
    assert binding["git"] == {
        "head": "0123456789abcdef0123456789abcdef01234567",
        "dirty": False,
    }
    text = runner._canonical(binding).decode("ascii")
    for forbidden in (
        '"pid"',
        '"elapsed_s"',
        '"wall_time',
        '"started_utc"',
        '"finished_utc"',
        '"free_disk',
        '"parent_peak',
        '"status"',
        '"sys_path"',
    ):
        assert forbidden not in text
    assert first["binding_sha256"] == _sha(runner._canonical(binding))
    assert not (fx["root"] / "artifacts" / "discovery-v1").exists()
    assert _snapshot(fx["root"]) == before


def test_primary_order_controls_binding_and_complete_report(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = _Stub()
    monkeypatch.setattr(runner, "record_episode", stub)
    report = runner.run_pass("primary", vision_python=fx["vision_python"])
    assert [call["position"] for call in stub.calls] == list(range(40))
    for index, call in enumerate(stub.calls):
        assert call["control"] == fx["records"][index]
        assert call["vision_python"] == fx["vision_resolved"]
    assert report["schema"] == runner.REPORT_SCHEMA
    assert report["version"] == runner.VERSION
    assert report["role"] == "primary"
    context = runner._build_context(fx["vision_python"])
    assert report["provenance_digest"] == context["binding_sha256"]
    assert report["binding_sha256"] == context["binding_sha256"]
    assert report["original_positions"] == list(range(40))
    assert report["original_position_mapping"] == list(range(40))
    assert report["eligible_count"] == 40
    assert report["primary_report_sha256"] is None
    assert report["completed_count"] == 40
    assert report["failed_count"] == 0
    assert report["interrupted_count"] == 0
    assert report["completion_status"] == "complete"
    assert report["complete"] is True
    assert report["zero_eligible"] is False
    assert report["ledger"]["counts"] == {
        "planned": 40,
        "started": 40,
        "completed": 40,
        "failed": 0,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 0,
    }
    for position, unit in enumerate(report["ledger"]["units"]):
        assert unit["position"] == position
        assert unit["unit_sha256"] == fx["cases"][position].digest
        assert unit["status"] == "completed"
        assert unit["diagnostic"] is None
        assert [entry["path"] for entry in unit["evidence"]] == [
            f"evidence/{position:06d}/result.json"
        ]
    binding_path = fx["paths"]["binding"]
    assert binding_path.read_bytes() == context["binding_bytes"]
    assert sorted(p.name for p in fx["paths"]["discovery"].iterdir()) == ["binding.json", "primary"]
    invocation = report["invocation"]
    assert "utc" in invocation and "started_utc" in invocation and "finished_utc" in invocation
    assert invocation["elapsed_s"] >= 0.0
    assert invocation["bytes"]["binding"] == len(context["binding_bytes"])
    assert invocation["bytes"]["ledger"] == runner._tree_bytes(fx["paths"]["primary"])
    assert invocation["bytes"]["discovery_artifacts_total"] >= invocation["bytes"]["ledger"]
    assert invocation["free_disk_bytes"] > 0
    assert invocation["parent_peak_working_set_bytes"] is None or isinstance(
        invocation["parent_peak_working_set_bytes"], int
    )
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_partial_failure_preserves_failures_and_continues_then_complete_noop(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = _Stub(fail={2, 5})
    monkeypatch.setattr(runner, "record_episode", stub)
    report = runner.run_pass("primary", vision_python=fx["vision_python"])
    assert [call["position"] for call in stub.calls] == list(range(40))
    assert report["completed_count"] == 38
    assert report["failed_count"] == 2
    assert report["interrupted_count"] == 0
    assert report["completion_status"] == "complete"
    assert report["complete"] is True
    failed_units = [unit for unit in report["ledger"]["units"] if unit["status"] == "failed"]
    assert [unit["position"] for unit in failed_units] == [2, 5]
    for unit in failed_units:
        assert unit["diagnostic"] == {
            "type": "RuntimeError",
            "reason": "synthetic ordinary episode failure",
        }
        assert [entry["path"] for entry in unit["evidence"]] == [
            f"evidence/{unit['position']:06d}/result.json"
        ]
    before = _snapshot(fx["paths"]["discovery"])
    def forbidden(*args, **kwargs):
        raise AssertionError("complete no-op must not call record_episode")
    monkeypatch.setattr(runner, "record_episode", forbidden)
    again = runner.run_pass("primary", vision_python=fx["vision_python"])
    assert _snapshot(fx["paths"]["discovery"]) == before
    assert again["ledger"] == report["ledger"]
    assert again["ledger"]["invocation_count"] == 1
    assert again["completed_count"] == 38 and again["failed_count"] == 2
    assert again["complete"] is True


def test_sparse_eligible_verification_retains_reverse_level_original_positions(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _Stub(interrupt={5})
    monkeypatch.setattr(runner, "record_episode", first)
    with pytest.raises(KeyboardInterrupt):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert [call["position"] for call in first.calls] == [0, 1, 2, 3, 4, 5]
    second = _Stub(fail={7})
    monkeypatch.setattr(runner, "record_episode", second)
    primary_report = runner.run_pass("primary", vision_python=fx["vision_python"])
    assert [call["position"] for call in second.calls] == list(range(6, 40))
    assert primary_report["completed_count"] == 38
    assert primary_report["failed_count"] == 1
    assert primary_report["interrupted_count"] == 1
    assert primary_report["complete"] is True
    inspect_primary = ledger.inspect_run(
        fx["paths"]["primary"], _stored_plan(fx["root"], "primary")
    )
    assert inspect_primary == primary_report["ledger"]
    expected_primary_digest = _sha(runner._canonical(inspect_primary))
    expected_positions = [
        position
        for position in discovery_module.verification_order()
        if position not in {5, 7}
    ]
    assert expected_positions[:8] == [0, 3, 2, 1, 4, 6, 8, 11]
    verification_stub = _Stub()
    monkeypatch.setattr(runner, "record_episode", verification_stub)
    verification = runner.run_pass("verification", vision_python=fx["vision_python"])
    assert [call["position"] for call in verification_stub.calls] == expected_positions
    for call in verification_stub.calls:
        assert call["control"] == fx["records"][call["position"]]
    assert verification["primary_report_sha256"] == expected_primary_digest
    assert verification["original_positions"] == expected_positions
    assert verification["original_position_mapping"] == expected_positions
    assert verification["eligible_positions"] == expected_positions
    assert verification["eligible_count"] == len(expected_positions) == 38
    assert verification["completed_count"] == 38
    assert verification["failed_count"] == 0
    assert verification["interrupted_count"] == 0
    assert verification["completion_status"] == "complete"
    assert verification["complete"] is True
    assert verification["ledger"]["plan"]["units"] == [
        fx["cases"][position].digest for position in expected_positions
    ]
    assert verification["ledger"]["counts"]["planned"] == 38
    verification_plan = _stored_plan(fx["root"], "verification")
    context = runner._build_context(fx["vision_python"])
    expected_config = {
        "task": runner.TASK,
        "version": runner.VERSION,
        "role": "verification",
        "binding_sha256": context["binding_sha256"],
        "positions": expected_positions,
        "budget_bytes": runner.LEDGER_BUDGET_BYTES,
        "primary_report_sha256": expected_primary_digest,
    }
    assert verification_plan["config_sha256"] == _sha(runner._canonical(expected_config))
    before = _snapshot(fx["paths"]["discovery"])
    def forbidden(*args, **kwargs):
        raise AssertionError("sealed verification must not be redelivered")
    monkeypatch.setattr(runner, "record_episode", forbidden)
    again = runner.run_pass("verification", vision_python=fx["vision_python"])
    assert _snapshot(fx["paths"]["discovery"]) == before
    assert again["ledger"] == verification["ledger"]
    assert again["ledger"]["invocation_count"] == verification["ledger"]["invocation_count"]
    assert again["complete"] is True


def test_all_ineligible_verification_reports_zero_without_ledger_work(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    failing = _Stub(fail=set(range(40)))
    monkeypatch.setattr(runner, "record_episode", failing)
    primary = runner.run_pass("primary", vision_python=fx["vision_python"])
    assert primary["failed_count"] == 40 and primary["complete"] is True
    assert not fx["paths"]["verification"].exists()
    before = _snapshot(fx["paths"]["discovery"])
    def forbidden(*args, **kwargs):
        raise AssertionError("zero eligible verification must not call record_episode")
    monkeypatch.setattr(runner, "record_episode", forbidden)
    result = runner.run_pass("verification", vision_python=fx["vision_python"])
    assert _snapshot(fx["paths"]["discovery"]) == before
    assert not fx["paths"]["verification"].exists()
    assert result["role"] == "verification"
    assert result["eligible_count"] == 0
    assert result["completed_count"] == 0
    assert result["failed_count"] == 0
    assert result["interrupted_count"] == 0
    assert result["original_positions"] == []
    assert result["original_position_mapping"] == []
    assert result["eligible_positions"] == []
    assert result["completion_status"] == "no_eligible"
    assert result["complete"] is False
    assert result["zero_eligible"] is True
    assert result["ledger"] is None
    assert result["counts"] == runner._empty_counts()
    assert isinstance(result["primary_report_sha256"], str)
    assert len(result["primary_report_sha256"]) == 64


def test_stale_evidence_rejected_and_preserved(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = _Stub()
    monkeypatch.setattr(runner, "record_episode", stub)
    runner.run_pass("primary", vision_python=fx["vision_python"])
    evidence_file = fx["paths"]["primary"] / "evidence" / "000000" / "result.json"
    evidence_file.write_bytes(evidence_file.read_bytes() + b"stale")
    before = _snapshot(fx["paths"]["discovery"])
    forbidden = _Stub()
    monkeypatch.setattr(runner, "record_episode", forbidden)
    with pytest.raises(ledger.LedgerError):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert forbidden.calls == []
    assert _snapshot(fx["paths"]["discovery"]) == before


def test_blocked_premature_verification_and_existing_verification_guard(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = _Stub()
    monkeypatch.setattr(runner, "record_episode", stub)
    before = _snapshot(fx["root"])
    with pytest.raises(runner.RunnerError, match="primary"):
        runner.run_pass("verification", vision_python=fx["vision_python"])
    assert stub.calls == []
    assert _snapshot(fx["root"]) == before
    assert not fx["paths"]["discovery"].exists()

    fatal = _Stub(fatal={2: OSError("synthetic fatal")})
    monkeypatch.setattr(runner, "record_episode", fatal)
    with pytest.raises(OSError):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert [call["position"] for call in fatal.calls] == [0, 1, 2]
    before_primary = _snapshot(fx["paths"]["discovery"])
    blocked = _Stub()
    monkeypatch.setattr(runner, "record_episode", blocked)
    with pytest.raises(runner.RunnerError, match="sealed"):
        runner.run_pass("verification", vision_python=fx["vision_python"])
    assert blocked.calls == []
    assert not fx["paths"]["verification"].exists()
    assert _snapshot(fx["paths"]["discovery"]) == before_primary

    fx["paths"]["verification"].mkdir()
    before_guard = _snapshot(fx["paths"]["discovery"])
    with pytest.raises(runner.RunnerError, match="verification exists"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert blocked.calls == []
    assert _snapshot(fx["paths"]["discovery"]) == before_guard


def test_anchor_and_environment_validation_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fresh(name: str) -> dict:
        return _make_fixture(tmp_path / name, monkeypatch)

    fx = fresh("checkpoint")
    fx["checkpoint_path"].write_bytes(b"tampered checkpoint")
    with pytest.raises(runner.RunnerError, match="checkpoint SHA-256 mismatch"):
        runner.preflight(vision_python=fx["vision_python"])

    fx = fresh("discovery-protocol")
    fx["discovery_protocol_path"].write_bytes(b"tampered discovery protocol")
    with pytest.raises(runner.RunnerError, match="discovery protocol SHA-256 mismatch"):
        runner.preflight(vision_python=fx["vision_python"])

    fx = fresh("pilot-protocol")
    fx["pilot_protocol_path"].write_bytes(b"tampered pilot protocol")
    with pytest.raises(runner.RunnerError, match="pilot protocol SHA-256 mismatch"):
        runner.preflight(vision_python=fx["vision_python"])

    fx = fresh("report-hash")
    fx["report_path"].write_bytes(b"not json but hash checked first")
    with pytest.raises(runner.RunnerError, match="preflight report SHA-256 mismatch"):
        runner.preflight(vision_python=fx["vision_python"])

    fx = fresh("report-semantic")
    report = copy.deepcopy(fx["report"])
    report["passed"] = False
    raw = (json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    fx["report_path"].write_bytes(raw)
    monkeypatch.setattr(runner, "PREFLIGHT_REPORT_SHA256", _sha(raw))
    with pytest.raises(runner.RunnerError, match="did not pass"):
        runner.preflight(vision_python=fx["vision_python"])

    fx = fresh("report-source")
    report = copy.deepcopy(fx["report"])
    report["source_digests"]["src/prism/world.py"] = "0" * 64
    raw = (json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    fx["report_path"].write_bytes(raw)
    monkeypatch.setattr(runner, "PREFLIGHT_REPORT_SHA256", _sha(raw))
    with pytest.raises(runner.RunnerError, match="source digest mismatch"):
        runner.preflight(vision_python=fx["vision_python"])

    fx = fresh("report-version")
    report = copy.deepcopy(fx["report"])
    report["versions"]["numpy"] = "9.9.9"
    raw = (json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    fx["report_path"].write_bytes(raw)
    monkeypatch.setattr(runner, "PREFLIGHT_REPORT_SHA256", _sha(raw))
    with pytest.raises(runner.RunnerError, match="NumPy version mismatch"):
        runner.preflight(vision_python=fx["vision_python"])

    fx = fresh("order-permutation")
    monkeypatch.setattr(discovery_module, "verification_order", lambda: (0,) * 40)
    with pytest.raises(runner.RunnerError, match="exact integer permutation"):
        runner.preflight(vision_python=fx["vision_python"])

    fx = fresh("order-bool")
    bad = (True,) + tuple(range(1, 40))
    monkeypatch.setattr(discovery_module, "verification_order", lambda: bad)
    with pytest.raises(runner.RunnerError, match="built-in integers"):
        runner.preflight(vision_python=fx["vision_python"])

    fx = fresh("pythonpath")
    monkeypatch.setenv("PYTHONPATH", "foreign")
    with pytest.raises(runner.RunnerError, match="PYTHONPATH"):
        runner.preflight(vision_python=fx["vision_python"])
    monkeypatch.delenv("PYTHONPATH", raising=False)


def test_binding_mismatch_absent_binding_and_changed_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _make_fixture(tmp_path / "binding", monkeypatch)
    stub = _Stub()
    monkeypatch.setattr(runner, "record_episode", stub)
    runner.run_pass("primary", vision_python=fx["vision_python"])
    binding_path = fx["paths"]["binding"]
    original_binding = binding_path.read_bytes()

    binding_path.write_bytes(original_binding + b" ")
    before = _snapshot(fx["paths"]["discovery"])
    forbidden = _Stub()
    monkeypatch.setattr(runner, "record_episode", forbidden)
    with pytest.raises(runner.RunnerError, match="binding.json does not match"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert forbidden.calls == []
    assert _snapshot(fx["paths"]["discovery"]) == before
    binding_path.write_bytes(original_binding)

    dependency = fx["root"] / "src" / "prism" / "ledger.py"
    original_dep = dependency.read_bytes()
    dependency.write_bytes(original_dep + b"\n# changed")
    before_code = _snapshot(fx["paths"]["discovery"])
    with pytest.raises(runner.RunnerError, match="binding.json does not match"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert _snapshot(fx["paths"]["discovery"]) == before_code
    dependency.write_bytes(original_dep)

    binding_path.unlink()
    before_missing = _snapshot(fx["paths"]["discovery"])
    with pytest.raises(runner.RunnerError, match="existing ledger without binding"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert not binding_path.exists()
    assert _snapshot(fx["paths"]["discovery"]) == before_missing
    binding_path.write_bytes(original_binding)

    original_builder = runner._build_plan
    def changed(role: str, context: dict, positions: list[int], *args, **kwargs):
        plan = original_builder(role, context, positions, *args, **kwargs)
        if role == "primary":
            plan = dict(plan)
            plan["run_id"] = "changed-plan-run-id"
        return plan
    monkeypatch.setattr(runner, "_build_plan", changed)
    before_plan = _snapshot(fx["paths"]["discovery"])
    with pytest.raises(ledger.LedgerError, match="plan"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert forbidden.calls == []
    assert _snapshot(fx["paths"]["discovery"]) == before_plan


def test_output_path_integrity_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _make_fixture(tmp_path / "root-file", monkeypatch)
    discovery = fx["paths"]["discovery"]
    discovery.write_bytes(b"not a directory")
    before = _snapshot(fx["root"])
    with pytest.raises(runner.RunnerError, match="root must be a non-link directory"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert _snapshot(fx["root"]) == before

    fx = _make_fixture(tmp_path / "stray", monkeypatch)
    fx["paths"]["discovery"].mkdir(parents=True)
    (fx["paths"]["discovery"] / "stray.txt").write_bytes(b"stale")
    before = _snapshot(fx["paths"]["discovery"])
    with pytest.raises(runner.RunnerError, match="unexpected entry"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert _snapshot(fx["paths"]["discovery"]) == before

    fx = _make_fixture(tmp_path / "primary-file", monkeypatch)
    fx["paths"]["discovery"].mkdir(parents=True)
    fx["paths"]["primary"].write_bytes(b"conflict")
    before = _snapshot(fx["paths"]["discovery"])
    with pytest.raises(runner.RunnerError, match="primary path must be a non-link directory"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert _snapshot(fx["paths"]["discovery"]) == before

    fx = _make_fixture(tmp_path / "binding-dir", monkeypatch)
    fx["paths"]["discovery"].mkdir(parents=True)
    fx["paths"]["binding"].mkdir()
    before = _snapshot(fx["paths"]["discovery"])
    with pytest.raises(runner.RunnerError, match="binding.json must be a regular non-link file"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert _snapshot(fx["paths"]["discovery"]) == before

    fx = _make_fixture(tmp_path / "junction", monkeypatch)
    fx["paths"]["discovery"].mkdir(parents=True)
    target = tmp_path / "junction-target"
    target.mkdir()
    junction = fx["paths"]["primary"]
    created = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(junction), str(target)],
        capture_output=True,
        text=True,
    )
    try:
        assert created.returncode == 0, created.stderr
        before = [p.name for p in fx["paths"]["discovery"].iterdir()]
        with pytest.raises(runner.RunnerError, match="link or junction"):
            runner.run_pass("primary", vision_python=fx["vision_python"])
        assert sorted(p.name for p in fx["paths"]["discovery"].iterdir()) == sorted(before)
    finally:
        if junction.exists():
            subprocess.run(["cmd", "/c", "rmdir", str(junction)], capture_output=True)


def test_insufficient_capacity_old_artifacts_orphans_global_and_free_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _make_fixture(tmp_path / "global", monkeypatch)
    old_dir = fx["root"] / "artifacts" / "discovery-runner-check-old"
    old_dir.mkdir(parents=True)
    (old_dir / "blob.bin").write_bytes(b"x" * 4096)
    remaining = 40
    reservation = remaining * runner.CALLBACK_RESERVE_BYTES + runner.CLOSEOUT_RESERVE_BYTES
    existing_total = runner._discovery_artifacts_bytes()
    monkeypatch.setattr(runner, "MAX_DISCOVERY_TOTAL_BYTES", existing_total + reservation - 1)
    stub = _Stub()
    monkeypatch.setattr(runner, "record_episode", stub)
    with pytest.raises(ledger.LedgerCapacityError, match="2,000,000,000"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert stub.calls == []
    assert not fx["paths"]["primary"].exists()
    assert (old_dir / "blob.bin").read_bytes() == b"x" * 4096
    monkeypatch.setattr(runner, "MAX_DISCOVERY_TOTAL_BYTES", 2_000_000_000)

    fx = _make_fixture(tmp_path / "orphan", monkeypatch)
    monkeypatch.setattr(runner, "record_episode", _Stub(fatal={2: OSError("synthetic fatal")}))
    with pytest.raises(OSError):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    staging = fx["paths"]["primary"] / ".staging"
    staging.mkdir(exist_ok=True)
    orphan = staging / "orphan.tmp"
    orphan.write_bytes(b"o" * 12345)
    stub = _Stub()
    monkeypatch.setattr(runner, "record_episode", stub)
    remaining_after = 37
    reservation_after = (
        remaining_after * runner.CALLBACK_RESERVE_BYTES + runner.CLOSEOUT_RESERVE_BYTES
    )
    ledger_bytes = runner._tree_bytes(fx["paths"]["primary"])
    monkeypatch.setattr(
        runner,
        "MAX_LEDGER_BUDGET_BYTES",
        (ledger_bytes - len(b"o" * 12345)) + reservation_after,
    )
    before = _snapshot(fx["paths"]["primary"])
    with pytest.raises(ledger.LedgerCapacityError, match="900,000,000"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert stub.calls == []
    assert _snapshot(fx["paths"]["primary"]) == before
    monkeypatch.setattr(runner, "MAX_LEDGER_BUDGET_BYTES", 900_000_000)

    fx = _make_fixture(tmp_path / "free-disk", monkeypatch)
    remaining = 40
    reservation = remaining * runner.CALLBACK_RESERVE_BYTES + runner.CLOSEOUT_RESERVE_BYTES
    monkeypatch.setattr(
        runner, "_free_disk", lambda path: reservation + runner.DISK_HEADROOM_BYTES - 1
    )
    stub = _Stub()
    monkeypatch.setattr(runner, "record_episode", stub)
    with pytest.raises(ledger.LedgerCapacityError, match="free disk headroom"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert stub.calls == []
    assert not fx["paths"]["primary"].exists()


def test_capacity_is_rechecked_before_each_callback(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def mutate(position: int) -> None:
        if position == 0:
            monkeypatch.setattr(runner, "MAX_DISCOVERY_TOTAL_BYTES", 0)
    stub = _Stub(on_call=mutate)
    monkeypatch.setattr(runner, "record_episode", stub)
    with pytest.raises(ledger.LedgerCapacityError, match="2,000,000,000"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert [call["position"] for call in stub.calls] == [0]
    inspected = ledger.inspect_run(fx["paths"]["primary"], _stored_plan(fx["root"], "primary"))
    assert inspected["counts"]["completed"] == 1
    assert inspected["counts"]["failed"] == 1
    assert inspected["counts"]["unstarted"] == 38
    unit_one = inspected["units"][1]
    assert unit_one["status"] == "failed"
    assert unit_one["diagnostic"] == {
        "type": "LedgerCapacityError",
        "reason": "discovery artifacts capacity reservation exceeds the 2,000,000,000 byte allowance",
    }
    assert (fx["paths"]["primary"] / "evidence" / "000000" / "result.json").is_file()


def test_unreadable_capacity_tree_propagates_not_skipped(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    old_dir = fx["root"] / "artifacts" / "discovery-runner-check-unreadable"
    old_dir.mkdir(parents=True)
    (old_dir / "blob.bin").write_bytes(b"x")
    real_scandir = os.scandir
    bad = old_dir.resolve()
    def guarded(path):
        if Path(path).resolve() == bad:
            raise PermissionError("synthetic unreadable path")
        return real_scandir(path)
    monkeypatch.setattr(runner.os, "scandir", guarded)
    stub = _Stub()
    monkeypatch.setattr(runner, "record_episode", stub)
    with pytest.raises(PermissionError):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert stub.calls == []
    assert not fx["paths"]["primary"].exists()


@pytest.mark.parametrize("kind", ["oserror", "memoryerror", "capacityerror"])
def test_fatal_callback_faults_propagate_and_stop_further_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    fx = _make_fixture(tmp_path / kind, monkeypatch)
    if kind == "oserror":
        exc: BaseException = OSError("synthetic fatal storage")
    elif kind == "memoryerror":
        exc = MemoryError("synthetic fatal memory")
    else:
        exc = ledger.LedgerCapacityError("synthetic fatal capacity")
    stub = _Stub(fatal={1: exc})
    monkeypatch.setattr(runner, "record_episode", stub)
    with pytest.raises(type(exc)):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert [call["position"] for call in stub.calls] == [0, 1]
    inspected = ledger.inspect_run(fx["paths"]["primary"], _stored_plan(fx["root"], "primary"))
    assert inspected["counts"] == {
        "planned": 40,
        "started": 2,
        "completed": 1,
        "failed": 1,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 38,
    }
    unit = inspected["units"][1]
    assert unit["status"] == "failed"
    assert unit["diagnostic"]["type"] == type(exc).__name__
    assert [entry["path"] for entry in unit["evidence"]] == ["evidence/000001/result.json"]
    assert (fx["paths"]["primary"] / "evidence" / "000001" / "result.json").is_file()


def _lock_info(
    lock_path: Path,
    *,
    prefix: Path,
    executable: Path,
    version: str,
    package_names: tuple[str, ...],
) -> dict:
    expected = replay_module.load_lock(lock_path)
    distributions = {name: str(value) for name, value in expected.items()}
    packages = {
        name: {
            "version": str(expected[name]),
            "origin": str((prefix / "site-packages" / name / "__init__.py").resolve()),
        }
        for name in package_names
    }
    return {
        "version": version,
        "prefix": str(prefix),
        "base_prefix": str(prefix.parent / "base-python"),
        "executable": str(executable.resolve()),
        "resolved_executable": str(executable.resolve()),
        "platform": "fixture-platform",
        "sys_path": [str((prefix / "Lib" / "site-packages").resolve())],
        "packages": packages,
        "distributions": distributions,
        "user_site_enabled": False,
        "no_user_site": True,
    }


def test_real_environment_probe_uses_accepted_replay_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    sim_prefix = tmp_path / "sim-venv"
    sim_exe = sim_prefix / "Scripts" / "python.exe"
    sim_exe.parent.mkdir(parents=True)
    sim_exe.write_bytes(b"fixture")
    vision_prefix = tmp_path / "vision-venv"
    vision_exe = vision_prefix / "Scripts" / "python.exe"
    vision_exe.parent.mkdir(parents=True)
    vision_exe.write_bytes(b"fixture")
    sim_info = _lock_info(
        replay_module.SIM_LOCK,
        prefix=sim_prefix,
        executable=sim_exe,
        version="3.12.10",
        package_names=("numpy", "mujoco", "pyopengl"),
    )
    vision_info = _lock_info(
        replay_module.VISION_LOCK,
        prefix=vision_prefix,
        executable=vision_exe,
        version="3.11.0",
        package_names=("numpy", "pillow", "torch", "torchvision"),
    )
    monkeypatch.setattr(replay_module, "_sim_info", lambda: copy.deepcopy(sim_info))
    monkeypatch.setattr(
        replay_module, "run_vision_probe", lambda python: copy.deepcopy(vision_info)
    )
    resolved, environment = runner._environment_probe(vision_exe)
    assert resolved == vision_exe.resolve()
    assert environment["sim"]["python"] == "3.12.10"
    assert environment["sim"]["packages"]["numpy"]["version"] == "2.2.6"
    assert environment["vision"]["python"] == "3.11.0"
    assert set(environment["vision"]["packages"]) == {
        "numpy",
        "pillow",
        "torch",
        "torchvision",
    }
    _, environment_again = runner._environment_probe(vision_exe)
    assert environment_again == environment
    text = runner._canonical(environment).decode("ascii")
    assert '"pid"' not in text and '"version":2' not in text

    bad_sim = copy.deepcopy(sim_info)
    bad_sim["user_site_enabled"] = True
    monkeypatch.setattr(replay_module, "_sim_info", lambda: copy.deepcopy(bad_sim))
    with pytest.raises(runner.RunnerError, match="sim environment check failed"):
        runner._environment_probe(vision_exe)

    bad_vision = copy.deepcopy(vision_info)
    bad_vision["version"] = "3.10.0"
    monkeypatch.setattr(replay_module, "_sim_info", lambda: copy.deepcopy(sim_info))
    monkeypatch.setattr(
        replay_module, "run_vision_probe", lambda python: copy.deepcopy(bad_vision)
    )
    with pytest.raises(runner.RunnerError, match="vision environment check failed"):
        runner._environment_probe(vision_exe)

    with pytest.raises(runner.RunnerError, match="vision interpreter unavailable"):
        runner._environment_probe(tmp_path / "missing-python")
    monkeypatch.setenv("PYTHONPATH", "foreign")
    with pytest.raises(runner.RunnerError, match="PYTHONPATH"):
        runner._environment_probe(vision_exe)


def test_actual_isolated_subprocess_abrupt_exit_and_new_process_suffix_resume(
    fx: dict, tmp_path: Path
) -> None:
    script = tmp_path / "child_driver.py"
    script.write_text(
        """
import json, os, sys
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_text())
sys.path.insert(0, cfg["src"])
sys.path.insert(0, cfg["repo"])
import prism.discovery_runner as R
R.ROOT = Path(cfg["root"])
R.CHECKPOINT_SHA256 = cfg["pins"]["checkpoint"]
R.DISCOVERY_PROTOCOL_SHA256 = cfg["pins"]["discovery_protocol"]
R.PILOT_PROTOCOL_SHA256 = cfg["pins"]["pilot_protocol"]
R.PREFLIGHT_REPORT_SHA256 = cfg["pins"]["preflight_report"]
vision = Path(cfg["vision_python"])
R._environment_probe = lambda vp: (vision.resolve(), cfg["environment"])
R._git_identity = lambda root: cfg["git"]

def stub(directory, *, position, control, vision_python):
    assert directory.is_dir() and not any(directory.iterdir())
    with open(cfg["log_path"], "ab") as handle:
        handle.write((str(position) + chr(10)).encode())
        handle.flush()
    (directory / "result.json").write_bytes(("result:" + str(position)).encode())
    if cfg.get("exit_at") == position:
        (directory / "partial.bin").write_bytes(("partial:" + str(position)).encode())
        os._exit(17)

R.record_episode = stub
report = R.run_pass(cfg["role"], vision_python=vision)
print(json.dumps(report, sort_keys=True, allow_nan=False))
""".lstrip(),
        encoding="utf-8",
    )
    log_path = tmp_path / "child-calls.log"
    config = {
        "src": str(SRC),
        "repo": str(REPO_ROOT),
        "root": str(fx["root"]),
        "pins": fx["pins"],
        "environment": fx["environment"],
        "vision_python": str(fx["vision_python"]),
        "git": {"head": "0123456789abcdef0123456789abcdef01234567", "dirty": False},
        "log_path": str(log_path),
        "role": "primary",
        "exit_at": 2,
    }
    config_path = tmp_path / "child_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    first = subprocess.run(
        [sys.executable, str(script), str(config_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert first.returncode == 17, first.stderr
    binding_before = fx["paths"]["binding"].read_bytes()
    assert log_path.read_text(encoding="utf-8").splitlines() == ["0", "1", "2"]
    partial_path = fx["paths"]["primary"] / "evidence" / "000002" / "partial.bin"
    assert partial_path.read_bytes() == b"partial:2"
    assert (fx["paths"]["primary"] / "evidence" / "000002" / "result.json").read_bytes() == b"result:2"
    inspect_plan = _stored_plan(fx["root"], "primary")
    partial_report = ledger.inspect_run(fx["paths"]["primary"], inspect_plan)
    assert partial_report["counts"] == {
        "planned": 40,
        "started": 3,
        "completed": 2,
        "failed": 0,
        "interrupted": 0,
        "pending": 1,
        "unstarted": 37,
    }
    config["exit_at"] = None
    config_path.write_text(json.dumps(config), encoding="utf-8")
    second = subprocess.run(
        [sys.executable, str(script), str(config_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert second.returncode == 0, second.stderr
    resumed = json.loads(second.stdout.strip())
    assert resumed["role"] == "primary"
    assert resumed["completed_count"] == 39
    assert resumed["failed_count"] == 0
    assert resumed["interrupted_count"] == 1
    assert resumed["complete"] is True
    assert resumed["ledger"]["invocation_count"] == 2
    calls = log_path.read_text(encoding="utf-8").splitlines()
    assert calls == [str(position) for position in [0, 1, 2] + list(range(3, 40))]
    unit_two = resumed["ledger"]["units"][2]
    assert unit_two["status"] == "interrupted"
    assert unit_two["diagnostic"]["type"] == "Interrupted"
    assert sorted(entry["path"] for entry in unit_two["evidence"]) == [
        "evidence/000002/partial.bin",
        "evidence/000002/result.json",
    ]
    assert partial_path.read_bytes() == b"partial:2"
    assert fx["paths"]["binding"].read_bytes() == binding_before
    assert resumed["original_positions"] == list(range(40))



def _make_junction(link: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def _remove_junction(link: Path) -> None:
    if os.path.lexists(link):
        subprocess.run(["cmd", "/c", "rmdir", str(link)], capture_output=True)


def test_r1_global_fault_between_callbacks_is_fatal_and_stops_suffix(
    fx: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "fault-target"
    junction = fx["root"] / "artifacts" / "discovery-link"

    def create_fault(position: int) -> None:
        if position == 0:
            _make_junction(junction, target)

    stub = _Stub(on_call=create_fault)
    monkeypatch.setattr(runner, "record_episode", stub)
    try:
        with pytest.raises(OSError) as caught:
            runner.run_pass("primary", vision_python=fx["vision_python"])
        assert type(caught.value) is OSError
        assert isinstance(caught.value.__cause__, runner.RunnerError)
        assert "link or junction" in str(caught.value.__cause__)
        assert [call["position"] for call in stub.calls] == [0]
        inspected = ledger.inspect_run(
            fx["paths"]["primary"], _stored_plan(fx["root"], "primary")
        )
        assert inspected["counts"] == {
            "planned": 40,
            "started": 2,
            "completed": 1,
            "failed": 1,
            "interrupted": 0,
            "pending": 0,
            "unstarted": 38,
        }
        assert inspected["units"][0]["status"] == "completed"
        assert inspected["units"][1]["status"] == "failed"
        assert inspected["units"][1]["diagnostic"]["type"] == "OSError"
        assert "link or junction" in inspected["units"][1]["diagnostic"]["reason"]
        assert (fx["paths"]["primary"] / "evidence" / "000000" / "result.json").read_bytes() == (
            b'{"position":0,"fixture":true}'
        )
        assert not (fx["paths"]["primary"] / "evidence" / "000001" / "result.json").exists()
        assert all(unit["status"] == "unstarted" for unit in inspected["units"][2:])
    finally:
        _remove_junction(junction)


def test_r1_capacity_counts_case_insensitive_discovery_name_before_binding(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_total = runner._discovery_artifacts_bytes()
    old = fx["root"] / "artifacts" / "Discovery-old"
    old.mkdir(parents=True)
    (old / "old.log").write_bytes(b"a" * 20000)
    assert runner._discovery_artifacts_bytes() == base_total + 20000
    context = runner._build_context(fx["vision_python"])
    binding_len = len(context["binding_bytes"])
    monkeypatch.setattr(runner, "CALLBACK_RESERVE_BYTES", 1000)
    monkeypatch.setattr(runner, "CLOSEOUT_RESERVE_BYTES", 100)
    reservation = 40 * 1000 + 100
    monkeypatch.setattr(
        runner, "MAX_DISCOVERY_TOTAL_BYTES", base_total + binding_len + reservation
    )
    stub = _Stub()
    monkeypatch.setattr(runner, "record_episode", stub)
    with pytest.raises(ledger.LedgerCapacityError, match="2,000,000,000"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert stub.calls == []
    assert not fx["paths"]["discovery"].exists()
    assert not fx["paths"]["binding"].exists()
    assert (old / "old.log").read_bytes() == b"a" * 20000


def test_r1_capacity_lstat_permission_error_fails_closed_before_binding(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = fx["root"] / "artifacts" / "discovery-old"
    old.mkdir(parents=True)
    (old / "old.log").write_bytes(b"x")
    real_lstat = os.lstat

    def guarded_lstat(path):
        if Path(path).resolve() == old.resolve():
            raise PermissionError("synthetic lstat denial")
        return real_lstat(path)

    monkeypatch.setattr(runner.os, "lstat", guarded_lstat)
    stub = _Stub()
    monkeypatch.setattr(runner, "record_episode", stub)
    with pytest.raises(PermissionError, match="synthetic lstat denial"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert stub.calls == []
    assert not fx["paths"]["discovery"].exists()
    assert not fx["paths"]["binding"].exists()


def test_r1_low_total_cap_rejects_before_binding_publication(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "MAX_DISCOVERY_TOTAL_BYTES", 50)
    stub = _Stub()
    monkeypatch.setattr(runner, "record_episode", stub)
    with pytest.raises(ledger.LedgerCapacityError):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert stub.calls == []
    assert not fx["paths"]["discovery"].exists()
    assert not fx["paths"]["binding"].exists()


@pytest.mark.parametrize("overage_kind", ["global", "ledger", "free_disk"])
def test_r1_final_callback_overage_rejected_without_rewriting_terminals(
    fx: dict, monkeypatch: pytest.MonkeyPatch, overage_kind: str
) -> None:
    def shrink_during_final(position: int) -> None:
        if position != 39:
            return
        if overage_kind == "global":
            monkeypatch.setattr(runner, "MAX_DISCOVERY_TOTAL_BYTES", 0)
        elif overage_kind == "ledger":
            monkeypatch.setattr(runner, "MAX_LEDGER_BUDGET_BYTES", 0)
        else:
            monkeypatch.setattr(
                runner, "_free_disk", lambda path: runner.DISK_HEADROOM_BYTES - 1
            )

    stub = _Stub(on_call=shrink_during_final)
    monkeypatch.setattr(runner, "record_episode", stub)
    context = runner._build_context(fx["vision_python"])
    with pytest.raises(ledger.LedgerCapacityError):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert [call["position"] for call in stub.calls] == list(range(40))
    inspected = ledger.inspect_run(
        fx["paths"]["primary"], _stored_plan(fx["root"], "primary")
    )
    assert inspected["counts"] == {
        "planned": 40,
        "started": 40,
        "completed": 40,
        "failed": 0,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 0,
    }
    for position in range(40):
        path = fx["paths"]["primary"] / "evidence" / f"{position:06d}" / "result.json"
        assert path.read_bytes() == f'{{"position":{position},"fixture":true}}'.encode()
    assert fx["paths"]["binding"].read_bytes() == context["binding_bytes"]


def test_r1_hardlinked_binding_rejected_before_any_callback(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = runner._build_context(fx["vision_python"])
    fx["paths"]["discovery"].mkdir(parents=True)
    fx["paths"]["binding"].write_bytes(context["binding_bytes"])
    alias = fx["root"] / "binding-alias.json"
    os.link(fx["paths"]["binding"], alias)
    assert os.lstat(fx["paths"]["binding"]).st_nlink >= 2
    stub = _Stub()
    monkeypatch.setattr(runner, "record_episode", stub)
    before = _snapshot(fx["paths"]["discovery"])
    with pytest.raises(runner.RunnerError, match="hard-linked"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert stub.calls == []
    assert not fx["paths"]["primary"].exists()
    assert _snapshot(fx["paths"]["discovery"]) == before


def test_r1_binding_hardlink_during_first_callback_is_fatal_and_preserved(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    alias = fx["root"] / "binding-alias.json"

    def add_hardlink(position: int) -> None:
        if position == 0:
            os.link(fx["paths"]["binding"], alias)

    stub = _Stub(on_call=add_hardlink)
    monkeypatch.setattr(runner, "record_episode", stub)
    with pytest.raises(OSError) as caught:
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert type(caught.value) is OSError
    assert isinstance(caught.value.__cause__, runner.RunnerError)
    assert "hard-linked" in str(caught.value.__cause__)
    assert [call["position"] for call in stub.calls] == [0]
    inspected = ledger.inspect_run(
        fx["paths"]["primary"], _stored_plan(fx["root"], "primary")
    )
    assert inspected["counts"] == {
        "planned": 40,
        "started": 2,
        "completed": 1,
        "failed": 1,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 38,
    }
    assert inspected["units"][1]["diagnostic"]["type"] == "OSError"
    assert "hard-linked" in inspected["units"][1]["diagnostic"]["reason"]
    assert all(unit["status"] == "unstarted" for unit in inspected["units"][2:])
    assert os.lstat(fx["paths"]["binding"]).st_nlink >= 2


def test_r1_binding_bytes_replaced_during_first_callback_fatal_no_repair(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def replace_binding(position: int) -> None:
        if position == 0:
            binding_path = fx["paths"]["binding"]
            binding_path.write_bytes(binding_path.read_bytes() + b" ")

    stub = _Stub(on_call=replace_binding)
    monkeypatch.setattr(runner, "record_episode", stub)
    context = runner._build_context(fx["vision_python"])
    with pytest.raises(OSError) as caught:
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert type(caught.value) is OSError
    assert isinstance(caught.value.__cause__, runner.RunnerError)
    assert "does not match current provenance" in str(caught.value.__cause__)
    assert [call["position"] for call in stub.calls] == [0]
    inspected = ledger.inspect_run(
        fx["paths"]["primary"], _stored_plan(fx["root"], "primary")
    )
    assert inspected["counts"] == {
        "planned": 40,
        "started": 2,
        "completed": 1,
        "failed": 1,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 38,
    }
    assert inspected["units"][1]["diagnostic"]["type"] == "OSError"
    assert "does not match current provenance" in inspected["units"][1]["diagnostic"]["reason"]
    assert all(unit["status"] == "unstarted" for unit in inspected["units"][2:])
    assert fx["paths"]["binding"].read_bytes() != context["binding_bytes"]
    assert not (fx["paths"]["primary"] / "evidence" / "000001" / "result.json").exists()


def test_r1_binding_bytes_replaced_during_final_callback_rejected_at_return(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def replace_binding(position: int) -> None:
        if position == 39:
            binding_path = fx["paths"]["binding"]
            binding_path.write_bytes(binding_path.read_bytes() + b" ")

    stub = _Stub(on_call=replace_binding)
    monkeypatch.setattr(runner, "record_episode", stub)
    context = runner._build_context(fx["vision_python"])
    with pytest.raises(runner.RunnerError, match="does not match current provenance"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert isinstance(fx["paths"]["binding"].read_bytes(), bytes)
    assert [call["position"] for call in stub.calls] == list(range(40))
    inspected = ledger.inspect_run(
        fx["paths"]["primary"], _stored_plan(fx["root"], "primary")
    )
    assert inspected["counts"]["completed"] == 40
    assert inspected["counts"]["failed"] == 0
    assert inspected["counts"]["unstarted"] == 0
    for position in range(40):
        path = fx["paths"]["primary"] / "evidence" / f"{position:06d}" / "result.json"
        assert path.read_bytes() == f'{{"position":{position},"fixture":true}}'.encode()
    assert fx["paths"]["binding"].read_bytes() != context["binding_bytes"]


def test_r1_binding_deleted_during_final_callback_rejected_without_repair(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def delete_binding(position: int) -> None:
        if position == 39:
            fx["paths"]["binding"].unlink()

    stub = _Stub(on_call=delete_binding)
    monkeypatch.setattr(runner, "record_episode", stub)
    with pytest.raises(runner.RunnerError, match="binding.json missing"):
        runner.run_pass("primary", vision_python=fx["vision_python"])
    assert not fx["paths"]["binding"].exists()
    assert [call["position"] for call in stub.calls] == list(range(40))
    inspected = ledger.inspect_run(
        fx["paths"]["primary"], _stored_plan(fx["root"], "primary")
    )
    assert inspected["counts"]["completed"] == 40
    assert inspected["counts"]["failed"] == 0
    for position in range(40):
        path = fx["paths"]["primary"] / "evidence" / f"{position:06d}" / "result.json"
        assert path.read_bytes() == f'{{"position":{position},"fixture":true}}'.encode()


def test_r1_binding_checks_do_not_rehash_code_model_or_probe_environment_in_loop(
    fx: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    counts = {"env": 0, "code": 0, "pinned": 0}
    real_env = runner._environment_probe
    real_code = runner._code_locks_sha256
    real_pinned = runner._read_pinned

    def counted_env(vision_python):
        counts["env"] += 1
        return real_env(vision_python)

    def counted_code():
        counts["code"] += 1
        return real_code()

    def counted_pinned(rel, expected_sha, label):
        counts["pinned"] += 1
        return real_pinned(rel, expected_sha, label)

    monkeypatch.setattr(runner, "_environment_probe", counted_env)
    monkeypatch.setattr(runner, "_code_locks_sha256", counted_code)
    monkeypatch.setattr(runner, "_read_pinned", counted_pinned)
    stub = _Stub()
    monkeypatch.setattr(runner, "record_episode", stub)
    report = runner.run_pass("primary", vision_python=fx["vision_python"])
    assert report["completed_count"] == 40
    assert [call["position"] for call in stub.calls] == list(range(40))
    assert counts == {"env": 1, "code": 1, "pinned": 4}
