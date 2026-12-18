"""PRISM-TASK-0014 offline evaluation regression controls (synthetic fixtures only)."""

from __future__ import annotations

import copy
import errno
import hashlib
import json
import os
import stat
from pathlib import Path

import pytest

from prism import audit, evaluation, ledger
from prism.evaluation import evaluate

ROLES = ("primary", "verification")
METRICS = {"schema": "synthetic-metrics-v1", "rows": [{"position": i} for i in range(49)]}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canon(obj: object) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def _tree_snapshot(root: Path) -> dict:
    snapshot = {}
    if not root.exists():
        return snapshot
    for path in sorted(root.rglob("*")):
        st = os.lstat(path)
        rel = path.relative_to(root).as_posix()
        if stat.S_ISDIR(st.st_mode):
            snapshot[rel] = ("dir", None, None)
        else:
            snapshot[rel] = ("file", path.read_bytes(), st.st_mtime_ns)
    return snapshot


def _write_monitor(path: Path, rows=None, exit_code=0):
    if rows is None:
        rows = [
            {"t_s": 0.1, "rss": 1000, "sum_peaks": 1100, "n": 2, "miss": 0, "device_bytes": 100},
            {"t_s": 0.2, "rss": 2000, "sum_peaks": 2100, "n": 2, "miss": 0, "device_bytes": None},
            {"t_s": 0.3, "rss": 1500, "sum_peaks": 1600, "n": 2, "miss": 1, "device_bytes": 300},
        ]
    header = {"t_s": 0.0, "argv": ["python", "-c", "synthetic"], "initial_gpu": 1}
    exit_row = {"t_s": 0.4, "exit_code": exit_code}
    lines = [json.dumps(header), *(json.dumps(row) for row in rows), json.dumps(exit_row)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def _default_stage(pos: int) -> dict:
    return {
        "prepare_ms": 1.0 + pos,
        "inference_ms": 10.0 + pos,
        "action_ms": 2.0,
        "decision_persist_ms": 0.5,
        "execute_ms": 3.0,
    }


def _default_worker(pos: int) -> dict:
    return {"transform": 0.1, "model_load": 1.0, "forward": 2.0}


def _write_pass(repo: Path, role: str, elapsed_fn, stage_fn, worker_fn, resources_fn):
    pass_dir = repo / "artifacts" / f"pilot-{role}-01"
    pass_dir.mkdir(parents=True)
    records = []
    for pos in range(49):
        name = f"{pos:02d}_3001_on_clear"
        rec_dir = pass_dir / "records" / name
        rec_dir.mkdir(parents=True)
        inference = {
            "schema": "prism-pilot-inference-v1",
            "status": "ok",
            "worker_timings_ms": worker_fn(pos),
        }
        inference_bytes = _canon(inference)
        (rec_dir / "inference.json").write_bytes(inference_bytes)
        terminal = {
            "schema": "prism-pilot-terminal-v1",
            "status": "completed",
            "stage_timings_ms": stage_fn(pos),
            "files": [
                {
                    "path": f"records/{name}/inference.json",
                    "bytes": len(inference_bytes),
                    "sha256": _sha(inference_bytes),
                }
            ],
        }
        terminal_bytes = _canon(terminal)
        (rec_dir / "terminal.json").write_bytes(terminal_bytes)
        records.append(
            {
                "position": pos,
                "seed": 3001,
                "condition": "on_clear",
                "status": "completed",
                "error": None,
                "decision": "HOLD",
                "route_intersection": True,
                "unsafe_go": False,
                "target_contact": False,
                "collision": False,
                "success": False,
                "abstention": True,
                "record_path": f"records/{name}",
                "terminal_path": f"records/{name}/terminal.json",
                "terminal_sha256": _sha(terminal_bytes),
                "bytes_written": 1,
                "elapsed_s": elapsed_fn(pos),
            }
        )
    pass_result = {
        "schema": "prism-pilot-pass-v1",
        "task": "PRISM-TASK-0010",
        "attempt_id": f"pilot-{role}-01@2026-01-01T00:00:00.000000Z",
        "status": "completed",
        "exit_code": 0,
        "counts": {"planned": 49, "started": 49, "completed": 49, "failed": 0, "unstarted": 0},
        "records": records,
        "unstarted": [],
        "stop_reason": None,
        "finalization_error": None,
        "files_before_summary": [],
        "resources": resources_fn(role),
    }
    pass_result_bytes = _canon(pass_result)
    (pass_dir / "pass_result.json").write_bytes(pass_result_bytes)
    return pass_result, pass_result_bytes


def _summary(role: str, pass_result: dict, anchor: str, metrics_obj: dict, *, complete=True) -> dict:
    records = [
        {
            "position": rec["position"],
            "recorded_status": rec["status"],
            "status": "completed" if rec["status"] == "completed" else "failed",
        }
        for rec in pass_result["records"]
    ]
    summary = {
        "schema": "prism-audit-pass-v1",
        "task": "PRISM-TASK-0012",
        "attempt_id": pass_result["attempt_id"],
        "root_sha256": anchor,
        "status": pass_result["status"] if complete else "failed",
        "stop_reason": None,
        "pass_counts": dict(pass_result["counts"]),
        "counts": {
            "planned": 49,
            "started": len(records),
            "completed": len(records),
            "decided": 0,
            "failed": 0,
            "unstarted": 49 - len(records),
        },
        "raw_status_counts": {"completed": len(records)},
        "raw_failures": [],
        "unstarted": [],
        "preflight": {"status": "passed", "checks": {}, "provenance": {}},
        "records": records,
        "metrics": copy.deepcopy(metrics_obj),
    }
    summary["metrics_canonical_sha256"] = _sha(_canon(metrics_obj))
    return summary


def _comparison(primary_summary: dict, verification_summary: dict) -> dict:
    positions = []
    for pos in range(49):
        positions.append(
            {
                "position": pos,
                "seed": 3001,
                "condition": "on_clear",
                "primary_status": "completed",
                "verification_status": "completed",
                "comparable": True,
                "match": True,
                "reasons": [],
                "max_abs_differences": {
                    "x_m": 0.0,
                    "normal_n": 0.0,
                    "other_normal_n": 0.0,
                },
            }
        )
    return {
        "schema": "prism-audit-compare-v1",
        "task": "PRISM-TASK-0012",
        "primary": copy.deepcopy(primary_summary),
        "verification": copy.deepcopy(verification_summary),
        "verification_adds_units": 0,
        "provenance_agreement": {
            "equal": True,
            "provenance_sha256": "0" * 64,
            "code_locks_sha256_equal": True,
            "protocol_sha256_equal": True,
            "frozen_plan_sha256_equal": True,
            "checkpoint_sha256_equal": True,
            "accepted_validation_sha256_equal": True,
        },
        "metrics_canonical_sha256_equal": True,
        "reproduced": True,
        "summary": {
            "positions": 49,
            "complete_pairs": 49,
            "matching_pairs": 49,
            "differing_pairs": 0,
            "non_comparable_pairs": 0,
            "max_abs_differences": {"x_m": 0.0, "normal_n": 0.0, "other_normal_n": 0.0},
        },
        "positions": positions,
        "differences": [],
        "non_comparable": [],
        "repeated_primary_rgb_groups": [],
        "full_pair_rgb_agreement": [],
    }


def _install(
    monkeypatch,
    tmp_path,
    *,
    elapsed_fn=None,
    stage_fn=None,
    worker_fn=None,
    resources_fn=None,
    monitor_rows_fn=None,
    metrics=None,
    fail_audit=None,
    fail_compare=False,
    storage_error=None,
    comparison_mutator=None,
):
    repo = tmp_path / "repo"
    (repo / "src" / "prism").mkdir(parents=True)
    (repo / "src" / "prism" / "dummy.py").write_text("# synthetic evaluator source\n", encoding="utf-8")
    elapsed_fn = elapsed_fn or (lambda pos: pos * 0.25)
    stage_fn = stage_fn or _default_stage
    worker_fn = worker_fn or _default_worker
    if resources_fn is None:
        resources_fn = lambda role: {"peak_working_set_bytes": 1_000_000, "wall_time_s": 10.0}
    if monitor_rows_fn is None:
        monitor_rows_fn = lambda role: None
    metrics = metrics or {role: copy.deepcopy(METRICS) for role in ROLES}
    pass_results = {}
    pass_bytes = {}
    for role in ROLES:
        pass_results[role], pass_bytes[role] = _write_pass(
            repo, role, elapsed_fn, stage_fn, worker_fn, resources_fn
        )
        _write_monitor(repo / evaluation.MONITOR_PATHS[role], monitor_rows_fn(role))
    shas = {
        f"{evaluation.PASS_DIRS[role]}/{evaluation.PASS_RESULT_REL}": _sha(pass_bytes[role])
        for role in ROLES
    }
    for role in ROLES:
        rel = evaluation.MONITOR_PATHS[role]
        shas[rel] = _sha((repo / rel).read_bytes())
    monkeypatch.setattr(evaluation, "REPO_ROOT", repo)
    monkeypatch.setattr(evaluation, "SOURCE_SHA256", shas)
    expected_metrics = {role: _sha(_canon(metrics[role])) for role in ROLES}
    monkeypatch.setattr(evaluation, "EXPECTED_METRICS_SHA256", expected_metrics)
    summaries = {
        role: _summary(
            role, pass_results[role], shas[f"{evaluation.PASS_DIRS[role]}/{evaluation.PASS_RESULT_REL}"],
            metrics[role],
        )
        for role in ROLES
    }
    comparison = _comparison(summaries["primary"], summaries["verification"])
    if comparison_mutator is not None:
        comparison_mutator(comparison)
    monkeypatch.setattr(
        evaluation, "EXPECTED_COMPARISON_SHA256", _sha(_canon(comparison))
    )
    calls = {"audit": [], "compare": 0}

    def fake_audit(pass_root, expected_sha):
        role = "primary" if "primary" in Path(pass_root).name else "verification"
        calls["audit"].append(role)
        if storage_error == role or storage_error == "all":
            raise OSError("synthetic storage failure")
        if fail_audit == role or fail_audit == "all":
            raise ValueError("synthetic audit failure")
        return copy.deepcopy(summaries[role])

    def fake_compare(primary_root, primary_sha, verification_root, verification_sha):
        calls["compare"] += 1
        if fail_compare:
            raise ValueError("synthetic compare failure")
        return copy.deepcopy(comparison)

    monkeypatch.setattr(audit, "audit_pass", fake_audit)
    monkeypatch.setattr(audit, "compare_passes", fake_compare)
    return {
        "repo": repo,
        "shas": shas,
        "summaries": summaries,
        "comparison": comparison,
        "pass_results": pass_results,
        "metrics": metrics,
        "calls": calls,
    }


def test_normal_evaluation_repeat_idempotent_and_evidence(tmp_path, monkeypatch):
    fx = _install(monkeypatch, tmp_path)
    root = tmp_path / "out" / "ledger"
    report = evaluate(root)
    assert report["passed"] is True
    assert report["regression_failures"] == []
    assert report["schema"] == evaluation.REPORT_SCHEMA
    assert report["version"] == evaluation.EVALUATION_VERSION
    assert [unit["status"] for unit in report["ledger"]["units"]] == ["completed"] * 3
    for position in range(3):
        unit = report["ledger"]["units"][position]
        assert len(unit["evidence"]) == 1
        entry = unit["evidence"][0]
        assert entry["path"] == f"evidence/{position:06d}/{evaluation.STAGE_EVIDENCE[position]}"
        assert entry["sha256"] == _sha((root / entry["path"]).read_bytes())
        assert len(list((root / "evidence" / f"{position:06d}").iterdir())) == 1
    primary = report["profiles"]["primary"]
    episode = primary["timings_ms"]["episode_total"]
    assert episode["count"] == 49
    assert len(episode["samples"]) == 49
    assert episode["samples"][0] == 0.0
    assert episode["samples"][48] == 12000.0
    assert episode["median"] == 6000.0
    assert episode["p95"] == 11400.0
    assert episode["maximum"] == 12000.0
    assert primary["checks"]["episode_seconds"]["observed_max"] == 12.0
    assert all(check["passed"] is True for check in primary["checks"].values())
    assert fx["calls"]["audit"] == ["primary", "verification"]
    assert fx["calls"]["compare"] == 1
    assert _canon(report)
    before = _tree_snapshot(root)
    repeated = evaluate(root)
    assert repeated == report
    assert _tree_snapshot(root) == before
    assert fx["calls"]["audit"] == ["primary", "verification"]
    assert fx["calls"]["compare"] == 1


def test_interruption_seals_complete_looking_evidence_and_resumes_only_suffix(tmp_path, monkeypatch):
    fx = _install(monkeypatch, tmp_path)
    plan = evaluation._build_plan()
    root = tmp_path / "out" / "ledger"
    payload = _canon(
        {
            "schema": evaluation.PROFILE_SCHEMA,
            "task": evaluation.TASK,
            "role": "primary",
            "audit": {},
            "profile": {"passed": True},
        }
    )

    def interrupted_work(pos, ev_dir):
        if pos == 0:
            (ev_dir / evaluation.STAGE_EVIDENCE[0]).write_bytes(payload)
            raise KeyboardInterrupt()
        raise AssertionError("only position 0 may start in this interruption")

    with pytest.raises(KeyboardInterrupt):
        ledger.run(root, plan, interrupted_work)
    report = evaluate(root)
    assert report["passed"] is False
    assert "stage_0_interrupted" in report["regression_failures"]
    units = report["ledger"]["units"]
    assert [unit["status"] for unit in units] == ["interrupted", "completed", "completed"]
    assert report["ledger"]["invocation_count"] == 2
    assert units[0]["evidence"][0]["path"] == f"evidence/000000/{evaluation.STAGE_EVIDENCE[0]}"
    assert (root / units[0]["evidence"][0]["path"]).read_bytes() == payload
    assert report["profiles"]["primary"] is None
    assert report["profiles"]["verification"] is not None
    assert fx["calls"]["audit"] == ["verification"]
    assert fx["calls"]["compare"] == 1
    repeat = evaluate(root)
    assert repeat == report
    assert fx["calls"]["audit"] == ["verification"]
    assert fx["calls"]["compare"] == 1


def test_stage_failure_is_recorded_not_retried(tmp_path, monkeypatch):
    fx = _install(monkeypatch, tmp_path, fail_audit="verification")
    root = tmp_path / "out" / "ledger"
    report = evaluate(root)
    assert report["passed"] is False
    assert "stage_1_failed" in report["regression_failures"]
    unit = report["ledger"]["units"][1]
    assert unit["status"] == "failed"
    assert unit["diagnostic"] == {"type": "ValueError", "reason": "synthetic audit failure"}
    assert report["profiles"]["primary"] is not None
    assert report["profiles"]["verification"] is None
    assert report["comparison"] is not None
    assert fx["calls"]["compare"] == 1
    repeat = evaluate(root)
    assert repeat == report
    assert fx["calls"]["audit"] == ["primary", "verification"]
    assert fx["calls"]["compare"] == 1


def test_unexpected_metric_and_comparison_digests_preserve_computed_results(tmp_path, monkeypatch):
    fx = _install(monkeypatch, tmp_path)
    monkeypatch.setattr(
        evaluation,
        "EXPECTED_METRICS_SHA256",
        {"primary": "0" * 64, "verification": _sha(_canon(fx["metrics"]["verification"]))},
    )
    monkeypatch.setattr(evaluation, "EXPECTED_COMPARISON_SHA256", "f" * 64)
    root = tmp_path / "out" / "ledger"
    report = evaluate(root)
    assert report["passed"] is False
    failures = set(report["regression_failures"])
    assert "primary_metrics_digest_mismatch" in failures
    assert "comparison_digest_mismatch" in failures
    assert report["profiles"]["primary"] is not None
    assert report["profiles"]["verification"] is not None
    assert report["comparison"] is not None
    assert report["metrics"]["primary"]["matched"] is False
    assert report["comparison_digest"]["matched"] is False
    assert all(unit["status"] == "completed" for unit in report["ledger"]["units"])
    assert evaluate(root) == report


def test_comparison_regressions_are_named(tmp_path, monkeypatch):
    def mutate(comparison):
        comparison["verification_adds_units"] = 1
        comparison["positions"] = comparison["positions"][:48]
        comparison["differences"] = [{"position": 0, "reasons": ["synthetic"]}]
        comparison["summary"]["matching_pairs"] = 48
        comparison["reproduced"] = False

    fx = _install(monkeypatch, tmp_path, comparison_mutator=mutate)
    report = evaluate(tmp_path / "out" / "ledger")
    assert report["passed"] is False
    failures = set(report["regression_failures"])
    for name in (
        "comparison_not_reproduced",
        "comparison_extra_verification_units",
        "comparison_positions_not_matching",
        "comparison_differences_present",
        "comparison_matching_pairs",
    ):
        assert name in failures
    assert report["comparison"] is not None
    assert report["comparison_digest"]["matched"] is True


def test_changed_inputs_fresh_vs_existing_ledger(tmp_path, monkeypatch):
    fx = _install(monkeypatch, tmp_path)
    root = tmp_path / "out" / "ledger"
    report = evaluate(root)
    assert report["passed"] is True
    pass_result = fx["repo"] / evaluation.PASS_DIRS["primary"] / evaluation.PASS_RESULT_REL
    before = _tree_snapshot(root)
    pass_result.write_bytes(pass_result.read_bytes() + b" ")
    # A completed ledger returns the historical result without rescoring or rewriting.
    assert evaluate(root) == report
    assert _tree_snapshot(root) == before
    # A fresh ledger rechecks the anchored input bytes and fails the stage.
    fresh = evaluate(tmp_path / "out" / "fresh-ledger")
    assert fresh["passed"] is False
    assert "stage_0_failed" in fresh["regression_failures"]
    assert fresh["profiles"]["primary"] is None
    assert fresh["profiles"]["verification"] is not None
    # Changing evaluator source changes the plan and is rejected by the existing ledger.
    (fx["repo"] / "src" / "prism" / "dummy.py").write_text("# changed\n", encoding="utf-8")
    with pytest.raises(ledger.LedgerError):
        evaluate(root)


def test_corrupt_sealed_output_propagates_ledger_integrity_error(tmp_path, monkeypatch):
    _install(monkeypatch, tmp_path)
    root = tmp_path / "out" / "ledger"
    report = evaluate(root)
    assert report["passed"] is True
    evidence = root / "evidence" / "000000" / evaluation.STAGE_EVIDENCE[0]
    data = evidence.read_bytes()
    evidence.write_bytes(data[:-1] + (b" " if data.endswith(b"}") else b" "))
    with pytest.raises(ledger.LedgerError):
        evaluate(root)
    assert report["passed"] is True


def test_destination_overlap_rejected_without_writing(tmp_path, monkeypatch):
    fx = _install(monkeypatch, tmp_path)
    repo = fx["repo"]
    before = _tree_snapshot(repo)
    destinations = [
        repo,
        repo / "artifacts",
        repo / "artifacts" / "pilot-primary-01",
        repo / "artifacts" / "pilot-primary-01" / "nested" / "ledger",
        repo / "artifacts" / "pilot-verification-01" / "records",
        repo / "artifacts" / "pilot-review-01" / "primary.jsonl",
    ]
    for destination in destinations:
        with pytest.raises(ValueError, match="overlaps"):
            evaluate(destination)
    assert _tree_snapshot(repo) == before
    assert not (repo / "artifacts" / "pilot-primary-01" / "nested").exists()


def test_destination_resolved_alias_overlap_rejected(tmp_path, monkeypatch):
    fx = _install(monkeypatch, tmp_path)
    target = fx["repo"] / "artifacts" / "pilot-primary-01"
    alias = tmp_path / "alias-pass"
    made = False
    try:
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(target), str(alias))
            made = True
        else:
            os.symlink(target, alias, target_is_directory=True)
            made = True
    except (OSError, AttributeError, NotImplementedError):
        try:
            os.symlink(target, alias, target_is_directory=True)
            made = True
        except (OSError, NotImplementedError):
            made = False
    if not made:
        pytest.fail("could not create a synthetic symlink or junction on this host")
    with pytest.raises(ValueError, match="overlaps"):
        evaluate(alias / "ledger")
    assert not (target / "ledger").exists()


def test_profile_arithmetic_substages_and_monitor_metrics(tmp_path, monkeypatch):
    def stage_fn(pos):
        return {
            "prepare_ms": pos * 2.0,
            "inference_ms": 100.0 + pos,
            "action_ms": 1.0,
            "decision_persist_ms": 0.5,
            "execute_ms": 2.0,
        }

    def worker_fn(pos):
        return {"transform": 0.25 * pos, "model_load": 10.0, "forward": 1.0 + pos * 0.5}

    rows = [
        {"t_s": 0.1, "rss": 4000, "sum_peaks": 4100, "n": 3, "miss": 0, "device_bytes": 900},
        {"t_s": 0.2, "rss": 2500, "sum_peaks": 2600, "n": 3, "miss": 2, "device_bytes": None},
        {"t_s": 0.3, "rss": 3000, "sum_peaks": 3100, "n": 3, "miss": 1, "device_bytes": 700},
    ]
    _install(monkeypatch, tmp_path, stage_fn=stage_fn, worker_fn=worker_fn, monitor_rows_fn=lambda role: rows)
    report = evaluate(tmp_path / "out" / "ledger")
    assert report["passed"] is True
    profile = report["profiles"]["primary"]
    assert profile["timings_ms"]["episode_total"]["median"] == 6000.0
    assert profile["timings_ms"]["episode_total"]["p95"] == 11400.0
    prepare = profile["timings_ms"]["stage"]["prepare_ms"]
    assert prepare["samples"][24] == 48.0
    assert prepare["count"] == 49
    assert prepare["median"] == 48.0
    assert prepare["p95"] == 91.2
    assert prepare["maximum"] == 96.0
    forward = profile["timings_ms"]["worker"]["forward"]
    assert forward["samples"][0] == 1.0
    assert forward["samples"][48] == 25.0
    assert forward["count"] == 49
    monitor = profile["resources"]["monitor"]
    assert monitor["path"] == evaluation.MONITOR_PATHS["primary"]
    assert monitor["sha256"] == _sha((tmp_path / "repo" / evaluation.MONITOR_PATHS["primary"]).read_bytes())
    assert monitor["sample_count"] == 3
    assert monitor["max_tree_rss_bytes"] == 4000
    assert monitor["device_sample_count"] == 2
    assert monitor["max_whole_device_bytes"] == 900
    assert monitor["miss_total"] == 3
    assert monitor["exit_code"] == 0
    assert any("missed" in item for item in profile["limitations"])
    assert any("whole-device" in item for item in profile["limitations"])


def test_unavailable_substage_timings_are_limitations_not_zero(tmp_path, monkeypatch):
    def stage_fn(pos):
        timing = _default_stage(pos)
        if pos == 5:
            del timing["action_ms"]
        return timing

    _install(monkeypatch, tmp_path, stage_fn=stage_fn)
    report = evaluate(tmp_path / "out" / "ledger")
    assert report["passed"] is False
    assert "primary_timing_samples_incomplete" in report["regression_failures"]
    profile = report["profiles"]["primary"]
    action = profile["timings_ms"]["stage"]["action_ms"]
    assert action["samples"][5] is None
    assert action["samples"][0] == 2.0
    assert action["count"] == 48
    assert action["median"] == 2.0
    assert any("stage_timings_ms.action_ms unavailable at positions [5]" in item for item in profile["limitations"])


def test_invalid_monitor_values_and_exit_are_rejected(tmp_path, monkeypatch):
    fx = _install(monkeypatch, tmp_path)
    monitor_path = fx["repo"] / evaluation.MONITOR_PATHS["primary"]
    rows = [
        {"t_s": 0.1, "rss": -1, "sum_peaks": 1, "n": 1, "miss": 0, "device_bytes": 100},
    ]
    _write_monitor(monitor_path, rows=rows)
    fx["shas"][evaluation.MONITOR_PATHS["primary"]] = _sha(monitor_path.read_bytes())
    report = evaluate(tmp_path / "out" / "ledger")
    assert report["passed"] is False
    assert report["ledger"]["units"][0]["status"] == "failed"
    assert report["ledger"]["units"][0]["diagnostic"]["type"] == "ValueError"
    assert "rss must be a finite non-negative number" in report["ledger"]["units"][0]["diagnostic"]["reason"]


def test_invalid_monitor_bool_and_exit_error_rejected(tmp_path, monkeypatch):
    fx = _install(monkeypatch, tmp_path)
    monitor_path = fx["repo"] / evaluation.MONITOR_PATHS["primary"]
    rows = [
        {"t_s": 0.1, "rss": 100, "sum_peaks": 100, "n": 1, "miss": 0, "device_bytes": True},
    ]
    _write_monitor(monitor_path, rows=rows)
    fx["shas"][evaluation.MONITOR_PATHS["primary"]] = _sha(monitor_path.read_bytes())
    report = evaluate(tmp_path / "out" / "ledger")
    assert report["passed"] is False
    assert "device_bytes must be a finite non-negative number" in report["ledger"]["units"][0]["diagnostic"]["reason"]


def test_unavailable_monitor_is_stage_failure(tmp_path, monkeypatch):
    fx = _install(monkeypatch, tmp_path)
    (fx["repo"] / evaluation.MONITOR_PATHS["primary"]).unlink()
    report = evaluate(tmp_path / "out" / "ledger")
    assert report["passed"] is False
    unit = report["ledger"]["units"][0]
    assert unit["status"] == "failed"
    assert unit["diagnostic"]["type"] == "ValueError"
    assert "cannot stat source" in unit["diagnostic"]["reason"]


def test_monitor_nonzero_exit_rejected(tmp_path, monkeypatch):
    fx = _install(monkeypatch, tmp_path)
    monitor_path = fx["repo"] / evaluation.MONITOR_PATHS["primary"]
    _write_monitor(monitor_path, exit_code=1)
    fx["shas"][evaluation.MONITOR_PATHS["primary"]] = _sha(monitor_path.read_bytes())
    report = evaluate(tmp_path / "out" / "ledger")
    assert report["passed"] is False
    assert "exit_code 1 is not successful" in report["ledger"]["units"][0]["diagnostic"]["reason"]


def test_invalid_terminal_timing_value_rejected(tmp_path, monkeypatch):
    def stage_fn(pos):
        timing = _default_stage(pos)
        if pos == 7:
            timing["prepare_ms"] = -0.5
        return timing

    _install(monkeypatch, tmp_path, stage_fn=stage_fn)
    report = evaluate(tmp_path / "out" / "ledger")
    assert report["passed"] is False
    unit = report["ledger"]["units"][0]
    assert unit["status"] == "failed"
    assert "stage_timings_ms.prepare_ms must be a finite non-negative number" in unit["diagnostic"]["reason"]


def test_resource_limits_preserve_computed_profile_and_name_failures(tmp_path, monkeypatch):
    def elapsed_fn(pos):
        return 301.0 if pos == 48 else 1.0

    def resources_fn(role):
        return {"peak_working_set_bytes": 24_000_000_001, "wall_time_s": 9.0}

    rows = [
        {"t_s": 0.1, "rss": 24_000_000_001, "sum_peaks": 1, "n": 1, "miss": 0, "device_bytes": 7_000_000_001},
    ]
    _install(
        monkeypatch,
        tmp_path,
        elapsed_fn=elapsed_fn,
        resources_fn=resources_fn,
        monitor_rows_fn=lambda role: rows,
    )
    monkeypatch.setattr(
        evaluation, "LIMITS", {**evaluation.LIMITS, "pass_bytes": 1}
    )
    report = evaluate(tmp_path / "out" / "ledger")
    assert report["passed"] is False
    failures = set(report["regression_failures"])
    for role in ROLES:
        for name in (
            "episode_limit_exceeded",
            "pass_bytes_limit_exceeded",
            "parent_peak_limit_exceeded",
            "sampled_tree_rss_limit_exceeded",
            "whole_device_limit_exceeded",
        ):
            assert f"{role}_{name}" in failures
    profile = report["profiles"]["primary"]
    assert profile["resources"]["pass_file_bytes_total"] > 1
    assert profile["resources"]["monitor"]["max_whole_device_bytes"] == 7_000_000_001
    assert all(check["passed"] is False for check in profile["checks"].values())
    assert report["profiles"]["verification"] is not None


def test_storage_exception_follows_ledger_propagation(tmp_path, monkeypatch):
    _install(monkeypatch, tmp_path, storage_error="primary")
    root = tmp_path / "out" / "ledger"
    with pytest.raises(OSError, match="synthetic storage failure"):
        evaluate(root)


def _inject_first_read_error(monkeypatch, target: Path):
    original = Path.read_bytes
    target_key = os.path.normcase(os.path.abspath(os.fspath(target)))
    hits = []

    def failing_read_bytes(self):
        key = os.path.normcase(os.path.abspath(os.fspath(self)))
        if key == target_key and not hits:
            hits.append(key)
            raise OSError(errno.EIO, "review source read failure")
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", failing_read_bytes)
    return hits


def _assert_fatal_stopped_ledger(root: Path) -> dict:
    plan = evaluation._build_plan()
    report = ledger.inspect_run(root, plan)
    assert report["invocation_count"] == 1
    assert report["counts"] == {
        "planned": 3,
        "started": 1,
        "completed": 0,
        "failed": 1,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 2,
    }
    assert [unit["status"] for unit in report["units"]] == ["failed", "unstarted", "unstarted"]
    assert report["units"][0]["diagnostic"]["type"] == "OSError"
    assert "review source read failure" in report["units"][0]["diagnostic"]["reason"]
    assert (root / "terminals" / "000000.json").is_file()
    assert not (root / "terminals" / "000001.json").exists()
    assert len(list((root / "intents").iterdir())) == 1
    return report


def test_extended_and_device_windows_destination_spellings_rejected_without_writes(tmp_path, monkeypatch):
    fx = _install(monkeypatch, tmp_path)
    protected_child = fx["repo"] / evaluation.PASS_DIRS["primary"] / "output"
    before = _tree_snapshot(fx["repo"])
    destinations = []
    if os.name == "nt":
        destinations = [
            Path("\\\\?\\" + str(protected_child)),
            Path("//?/" + str(protected_child).replace("\\", "/")),
            Path("\\\\.\\" + str(protected_child)),
            Path("//./" + str(protected_child).replace("\\", "/")),
        ]
    for destination in destinations:
        with pytest.raises(ValueError, match="namespace|overlaps"):
            evaluate(destination)
        assert not protected_child.exists()
        assert _tree_snapshot(fx["repo"]) == before
    assert not (fx["repo"] / evaluation.PASS_DIRS["primary"] / "output").exists()


def test_fatal_io_on_profile_monitor_read_propagates_and_stops_suffix(tmp_path, monkeypatch):
    fx = _install(monkeypatch, tmp_path)
    target = fx["repo"] / evaluation.MONITOR_PATHS["primary"]
    hits = _inject_first_read_error(monkeypatch, target)
    root = tmp_path / "out" / "ledger"
    with pytest.raises(OSError) as excinfo:
        evaluate(root)
    assert getattr(excinfo.value, "errno", None) == errno.EIO
    assert len(hits) == 1
    _assert_fatal_stopped_ledger(root)
    assert fx["calls"]["audit"] == ["primary"]
    assert fx["calls"]["compare"] == 0


def test_fatal_io_on_profile_pass_result_read_propagates_and_stops_suffix(tmp_path, monkeypatch):
    fx = _install(monkeypatch, tmp_path)
    target = fx["repo"] / evaluation.PASS_DIRS["primary"] / evaluation.PASS_RESULT_REL
    hits = _inject_first_read_error(monkeypatch, target)
    root = tmp_path / "out" / "ledger"
    with pytest.raises(OSError) as excinfo:
        evaluate(root)
    assert getattr(excinfo.value, "errno", None) == errno.EIO
    assert len(hits) == 1
    _assert_fatal_stopped_ledger(root)
    assert fx["calls"]["audit"] == ["primary"]
    assert fx["calls"]["compare"] == 0


def test_fatal_io_through_real_audit_read_propagates_and_stops_suffix(tmp_path, monkeypatch):
    real_audit_pass = audit.audit_pass
    fx = _install(monkeypatch, tmp_path)
    monkeypatch.setattr(audit, "audit_pass", real_audit_pass)
    target = fx["repo"] / evaluation.PASS_DIRS["primary"] / evaluation.PASS_RESULT_REL
    hits = _inject_first_read_error(monkeypatch, target)
    root = tmp_path / "out" / "ledger"
    with pytest.raises(OSError) as excinfo:
        evaluate(root)
    assert getattr(excinfo.value, "errno", None) == errno.EIO
    assert len(hits) == 1
    _assert_fatal_stopped_ledger(root)
