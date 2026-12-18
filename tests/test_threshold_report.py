"""Synthetic-only tests for the PRISM-TASK-0073 offline B3 threshold sweep report."""

import copy
import csv
import hashlib
import io
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import threshold_report as report
from prism import controller, detector, guard_baselines, model_screen, observation

PROTOCOL = b"# Synthetic B3 protocol\n\nSynthetic test fixture only.\n"
PANEL_COLOR = (100, 110, 128)
EMPTY = {"boxes": [], "labels": [], "scores": []}
HOLD_BOX = {"boxes": [[120.0, 120.0, 200.0, 200.0]], "labels": [1], "scores": [0.9]}
_TEMPLATE = None


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _frame_rgb(kind):
    rgb = np.zeros((320, 320, 3), dtype=np.uint8)
    if kind == "blocked44":
        rgb[160, 50:72] = PANEL_COLOR
    elif kind == "blocked45":
        rgb[160, 50:71] = PANEL_COLOR
        rgb[160, 160] = PANEL_COLOR
    elif kind == "conflict44":
        rgb[100:160, 50:270] = PANEL_COLOR
        rgb[160, 50:72] = PANEL_COLOR
    elif kind == "conflict45":
        rgb[100:160, 50:270] = PANEL_COLOR
        rgb[160, 50:71] = PANEL_COLOR
        rgb[160, 160] = PANEL_COLOR
    elif kind == "blocked441":
        rgb[150:170, 0:320] = PANEL_COLOR
    elif kind == "usable_left":
        rgb[0:8, 0:8] = (200, 200, 200)
    elif kind != "black":
        raise ValueError(kind)
    return observation.Observation.from_rgb(rgb).to_bytes()


FRAMES = {
    kind: _frame_rgb(kind)
    for kind in (
        "black",
        "usable_left",
        "blocked44",
        "blocked45",
        "conflict44",
        "conflict45",
        "blocked441",
    )
}
FRAMES["clear"] = FRAMES["black"]


def make_trace(outcome: str) -> bytes:
    x_m = [-0.22] * 1501
    normal = [0.0] * 1500
    other_n = [0.0] * 1500
    other_contacts = []
    if outcome == "success":
        x_m[-1] = 0.22
    elif outcome == "contact":
        x_m[-1] = 0.10
        normal[500] = 12.5
    elif outcome == "fail":
        x_m[-1] = -0.05
    elif outcome == "other":
        x_m[-1] = 0.15
        other_n[600] = 0.5
        other_contacts = [[600, 1, 2]]
    elif outcome == "other_force_only":
        x_m[-1] = 0.15
        other_n[600] = 0.5
    elif outcome == "other_contacts_only":
        x_m[-1] = 0.15
        other_contacts = [[600, 1, 2]]
    elif outcome != "hold":
        raise ValueError(outcome)
    trace = {
        "x_m": x_m,
        "normal_n": normal,
        "other_normal_n": other_n,
        "other_contacts": other_contacts,
    }
    return json.dumps(trace, separators=(",", ":"), allow_nan=False).encode("utf-8")


def detector_record(frame: bytes, prediction: dict, provenance: dict) -> bytes:
    record = {
        "schema": detector.SCHEMA,
        "pixel_sha256": sha256(frame[len(observation._HEADER):]),
        "prediction": prediction,
        "provenance": provenance,
        "timings_ms": {"model_load": 1.0, "transform": 0.1, "forward": 2.0},
    }
    return json.dumps(record, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"


def _compute_rows(base_frame: bytes, left_frame: bytes, base_pred: dict, left_pred: dict):
    base = controller.decide(base_pred)["decision"]
    if base == "HOLD":
        return None, {
            policy: {"decision": "HOLD", "view": None, "reason": "base_hold_preserved"}
            for policy in report.POLICIES
        }
    try:
        path_plan = guard_baselines.plan("path_visibility_left", base_frame, base_pred)
        blocked = path_plan["evidence"]["blocked_count"]
        rows = {
            "unchanged": {
                "decision": base,
                "view": None,
                "reason": "frozen_controller_base_decision",
            }
        }
        fixed_update = guard_baselines.update(
            "fixed_left", base_frame, base_pred, "left", left_frame, left_pred
        )
        rows["fixed_left"] = {
            "decision": fixed_update["decision"],
            "view": "left",
            "reason": fixed_update["reason"],
        }
        conflict_plan = guard_baselines.plan("conflict_left", base_frame, base_pred)
        if conflict_plan["decision"] is None:
            conflict_update = guard_baselines.update(
                "conflict_left", base_frame, base_pred, "left", left_frame, left_pred
            )
            rows["conflict_left"] = {
                "decision": conflict_update["decision"],
                "view": "left",
                "reason": conflict_update["reason"],
            }
        else:
            rows["conflict_left"] = {
                "decision": conflict_plan["decision"],
                "view": None,
                "reason": conflict_plan["reason"],
            }
    except Exception as exc:
        raise RuntimeError(f"fixture policy computation failed: {exc}") from exc
    return blocked, rows


def _all_clear():
    return [
        {
            "frame": "clear",
            "left_go": True,
            "hold_models": (),
            "go_outcome": "success",
        }
        for _ in range(54)
    ]


def strata_scene():
    scene = _all_clear()
    scene[0].update(frame="conflict44")
    scene[18].update(frame="blocked45")
    return scene


def default_scene():
    return strata_scene()


def write_fixture(tmp_path, scene=None, *, root_name="root", run_name="run"):
    root = tmp_path / root_name
    run = tmp_path / run_name
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / "docs" / "PRISM-003_B3.md").write_bytes(PROTOCOL)
    sources = {}
    for relative in report.REQUIRED_SOURCES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        data = f"# synthetic {relative}\n".encode("utf-8")
        path.write_bytes(data)
        sources[relative] = sha256(data)
    if scene is None:
        scene = default_scene()
    assert len(scene) == len(report.FROZEN_CASES) == 54
    provenance = {}
    for model in report.MODEL_IDS:
        fixed = dict(model_screen.FIXED_PROVENANCE_BY_MODEL[model])
        fixed["python_executable"] = "C:/synthetic/python.exe"
        fixed["venv_prefix"] = "C:/synthetic/venv"
        provenance[model] = fixed
    study_cases = []
    trace_cache = {}
    for expected in report.FROZEN_CASES:
        index = expected["index"]
        entry = scene[index]
        base_frame = FRAMES[entry.get("frame", "clear")]
        left_frame = FRAMES["usable_left" if entry.get("left_go", True) else "black"]
        hold_models = set(entry.get("hold_models", ()))
        rows_by_model = {}
        blocked_by_model = {}
        for model in report.MODEL_IDS:
            base_pred = HOLD_BOX if model in hold_models else EMPTY
            blocked, rows = _compute_rows(base_frame, left_frame, base_pred, EMPTY)
            blocked_by_model[model] = blocked
            for row in rows.values():
                key = (index, row["decision"])
                if key not in trace_cache:
                    outcome = (
                        "hold"
                        if row["decision"] == "HOLD"
                        else entry.get("go_outcome", "success")
                    )
                    trace_cache[key] = make_trace(outcome)
                row["trace_sha256"] = sha256(trace_cache[key])
            rows_by_model[model] = rows
            case_dir = run / model / "raw" / f"{index:02d}"
            case_dir.mkdir(parents=True, exist_ok=True)
            (case_dir / "base.bin").write_bytes(base_frame)
            (case_dir / "left.bin").write_bytes(left_frame)
            (case_dir / "base.out").write_bytes(
                detector_record(base_frame, base_pred, provenance[model])
            )
            (case_dir / "left.out").write_bytes(
                detector_record(left_frame, EMPTY, provenance[model])
            )
            for policy in report.POLICIES:
                row = rows[policy]
                policy_dir = case_dir / policy
                policy_dir.mkdir(parents=True, exist_ok=True)
                (policy_dir / "trace.json").write_bytes(
                    trace_cache[(index, row["decision"])]
                )
        study_cases.append(
            {
                "index": index,
                "layout": expected["layout"],
                "condition": expected["condition"],
                "screen_mm": expected["screen_mm"],
                "obstacle_mm": expected["obstacle_mm"],
                "models": {
                    model: {
                        "blocked": blocked_by_model[model],
                        "rows": {
                            policy: {
                                "decision": rows_by_model[model][policy]["decision"],
                                "view": rows_by_model[model][policy]["view"],
                                "trace_sha256": rows_by_model[model][policy]["trace_sha256"],
                                "reason": rows_by_model[model][policy]["reason"],
                            }
                            for policy in report.POLICIES
                        },
                    }
                    for model in report.MODEL_IDS
                },
            }
        )
    study = {
        "schema": report.SCHEMA,
        "run_id": "0123456789abcdef0123456789abcdef",
        "started_utc": "2026-12-18T10:00:00Z",
        "finished_utc": "2026-12-18T10:05:00Z",
        "protocol_sha256": sha256(PROTOCOL),
        "sources": sources,
        "versions": {"python": "3.12.10", "mujoco": "3.3.7", "numpy": "2.4.6"},
        "detector_calls": report.DETECTOR_CALLS,
        "executions": report.EXECUTIONS,
        "cases": study_cases,
    }
    (run / "study.json").write_text(
        json.dumps(study, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return root, run, study


@pytest.fixture(scope="module", autouse=True)
def _pristine_fixture(tmp_path_factory):
    global _TEMPLATE
    base = tmp_path_factory.mktemp("pristine")
    _TEMPLATE = write_fixture(base)
    yield


def setup(tmp_path, monkeypatch, *, scene=None, run_name="run", root_name="root"):
    if scene is None and _TEMPLATE is not None:
        root = tmp_path / root_name
        run = tmp_path / run_name
        shutil.copytree(_TEMPLATE[0], root)
        shutil.copytree(_TEMPLATE[1], run)
        study = json.loads((run / "study.json").read_text(encoding="utf-8"))
    else:
        root, run, study = write_fixture(
            tmp_path, scene, root_name=root_name, run_name=run_name
        )
    monkeypatch.setattr(report, "ROOT", root)
    return root, run, study


def write_study(run: Path, study: dict) -> None:
    (run / "study.json").write_text(
        json.dumps(study, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _csv_rows(path: Path):
    return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))


def sweep_rows(results: Path):
    return _csv_rows(results / "sweep.csv")


def sweep_map(results: Path):
    return {
        (row["model"], row["scope"], int(row["k"])): row
        for row in sweep_rows(results)
    }


def case_rows(results: Path):
    return _csv_rows(results / "cases.csv")


def reference_rows(results: Path):
    return _csv_rows(results / "reference.csv")


def reference_map(results: Path):
    return {(row["model"], row["scope"]): row for row in reference_rows(results)}


def test_geometry_contract_constants():
    assert report.SCHEMA == "prism-b3-v1"
    assert report.PROTOCOL_REL == "docs/PRISM-003_B3.md"
    assert report.ZIP_NAME == "PRISM-B3.zip"
    assert report.CASES == 54
    assert report.DETECTOR_CALLS == 216
    assert report.EXECUTIONS == 324
    assert report.REFERENCE_K == 45
    assert report.MAX_K == 442
    assert report.MODEL_IDS == ("ssdlite", "fasterrcnn")
    assert report.POLICIES == ("unchanged", "fixed_left", "conflict_left")
    assert len(report.FROZEN_CASES) == 54
    assert list(dict.fromkeys(case["layout"] for case in report.FROZEN_CASES)) == list(
        range(6501, 6519)
    )
    assert [case["index"] for case in report.FROZEN_CASES] == list(range(54))
    assert report.FROZEN_CASES[0] == {
        "index": 0,
        "layout": 6501,
        "condition": "on_route",
        "depth_mm": -150,
        "screen_mm": [125, -150, 120],
        "obstacle_mm": [75, 0, 65],
    }
    assert report.FROZEN_CASES[1]["obstacle_mm"] == [75, 120, 65]
    assert report.FROZEN_CASES[2]["condition"] == "absent"
    assert report.FROZEN_CASES[2]["obstacle_mm"] is None
    assert report.FROZEN_CASES[3]["layout"] == 6502
    assert report.FROZEN_CASES[3]["screen_mm"] == [205, -150, 120]
    assert report.FROZEN_CASES[3]["obstacle_mm"] == [115, -25, 65]
    assert report.FROZEN_CASES[9]["layout"] == 6504
    assert report.FROZEN_CASES[9]["screen_mm"] == [-125, -150, 120]
    assert report.FROZEN_CASES[9]["obstacle_mm"] == [-75, 0, 65]
    assert report.FROZEN_CASES[18]["layout"] == 6507
    assert report.FROZEN_CASES[18]["screen_mm"] == [125, -305, 120]
    assert report.FROZEN_CASES[18]["obstacle_mm"] == [75, 0, 65]
    assert report.FROZEN_CASES[19]["obstacle_mm"] == [75, -120, 65]
    assert report.FROZEN_CASES[36]["layout"] == 6513
    assert report.FROZEN_CASES[36]["screen_mm"] == [125, -420, 120]
    assert report.FROZEN_CASES[37]["obstacle_mm"] == [75, -105, 65]
    assert report.FROZEN_CASES[51]["layout"] == 6518
    assert report.FROZEN_CASES[51]["screen_mm"] == [-245, -420, 120]
    assert report.FROZEN_CASES[51]["obstacle_mm"] == [-105, 45, 65]
    assert report.FROZEN_CASES[53]["obstacle_mm"] is None
    assert sum(1 for c in report.FROZEN_CASES if c["depth_mm"] == -150) == 18
    assert sum(1 for c in report.FROZEN_CASES if c["depth_mm"] == -305) == 18
    assert sum(1 for c in report.FROZEN_CASES if c["depth_mm"] == -420) == 18
    assert "run_thresholds.py" in report.REQUIRED_SOURCES
    assert "threshold_report.py" in report.REQUIRED_SOURCES
    assert "run_online.py" in report.REQUIRED_SOURCES
    source = (ROOT / "threshold_report.py").read_text(encoding="utf-8")
    for needle in (
        "import run_thresholds",
        "from run_thresholds",
        "import run_online",
        "from run_online",
    ):
        assert needle not in source
    code = (
        "import sys; sys.path.insert(0, r'" + str(ROOT) + "'); "
        "sys.path.insert(0, r'" + str(ROOT / "src") + "'); import threshold_report; print('ok')"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert completed.stdout.strip() == "ok"


def test_valid_build_exports_dashboard_and_ranges(tmp_path, monkeypatch):
    root, run, study = setup(tmp_path, monkeypatch)
    before = {
        str(path.relative_to(run)): path.read_bytes()
        for path in run.rglob("*")
        if path.is_file()
    }
    results = report.build(run)
    assert results == run / "results"
    expected_files = {
        "cases.csv",
        "index.html",
        "protocol.md",
        "reference.csv",
        "report.md",
        "sweep.csv",
        "SHA256SUMS",
        "PRISM-B3.zip",
    }
    assert {path.name for path in results.iterdir()} == expected_files
    assert (results / "protocol.md").read_bytes() == PROTOCOL
    after = {
        str(path.relative_to(run)): path.read_bytes()
        for path in run.rglob("*")
        if path.is_file() and not path.is_relative_to(results)
    }
    assert after == before
    rows = sweep_rows(results)
    assert len(rows) == 8 * 443
    for model in report.MODEL_IDS:
        for scope, depth, _label in report.STRATA:
            subset = [r for r in rows if r["model"] == model and r["scope"] == scope]
            assert len(subset) == 443
            assert [int(r["k"]) for r in subset] == list(range(443))
            assert {int(r["n"]) for r in subset} == {54 if scope == "all" else 18}
            assert {r["depth_mm"] for r in subset} == {
                "" if depth is None else str(depth)
            }
            assert {r["false_stops_den"] for r in subset} == {
                "36" if scope == "all" else "12"
            }
    cases = case_rows(results)
    assert len(cases) == 54 * 2 * 3
    assert list(cases[0]) == list(report.CASE_COLUMNS)
    assert len({(r["model"], r["case_index"], r["policy"]) for r in cases}) == 324
    refs = reference_rows(results)
    assert len(refs) == 8
    assert list(refs[0]) == list(report.REFERENCE_COLUMNS)
    assert {r["k"] for r in refs} == {"45"}
    by_key = sweep_map(results)
    for model in report.MODEL_IDS:
        for scope in ("all",):
            k0 = by_key[model, scope, 0]
            assert k0["logical_requests"] == "54"
            assert k0["conflict_logical_requests"] == "1"
            assert k0["c1_identical_requests"] == "false"
            assert k0["c2_identical_commands_no_more_requests"] == "false"
            assert k0["c3_practical_match_or_better"] == "false"
            assert k0["strict_conflict_win"] == "true"
            assert k0["status"] == "strict_conflict_win"
            k44 = by_key[model, scope, 44]
            assert k44["logical_requests"] == "2"
            assert k44["request_discordant_cases"] == '["#18"]'
            assert k44["status"] == "strict_conflict_win"
            k45 = by_key[model, scope, 45]
            assert k45["logical_requests"] == "1"
            assert k45["identical_commands"] == "true"
            assert k45["c1_identical_requests"] == "false"
            assert k45["c2_identical_commands_no_more_requests"] == "true"
            assert k45["c3_practical_match_or_better"] == "true"
            assert k45["strict_cutoff_win"] == "false"
            assert k45["strict_conflict_win"] == "false"
            assert k45["request_discordant_cases"] == '["#00","#18"]'
            assert k45["discordant_cases"] == '["#00","#18"]'
            assert k45["status"] == "practical_match"
            k46 = by_key[model, scope, 46]
            assert k46["logical_requests"] == "0"
            assert k46["conflict_logical_requests"] == "1"
            assert k46["c1_identical_requests"] == "false"
            assert k46["c2_identical_commands_no_more_requests"] == "true"
            assert k46["c3_practical_match_or_better"] == "true"
            assert k46["strict_cutoff_win"] == "true"
            assert k46["strict_conflict_win"] == "false"
            assert k46["status"] == "strict_cutoff_win"
            assert by_key[model, scope, 442]["status"] == "strict_cutoff_win"
    ranges = {
        (model, scope): {
            key: report._range_text(by_key_ranges)
            for key, by_key_ranges in {
                "c1": report._ranges(
                    [int(r["k"]) for r in rows if r["model"] == model and r["scope"] == scope and r["c1_identical_requests"] == "true"]
                ),
                "c2": report._ranges(
                    [int(r["k"]) for r in rows if r["model"] == model and r["scope"] == scope and r["c2_identical_commands_no_more_requests"] == "true"]
                ),
                "c3": report._ranges(
                    [int(r["k"]) for r in rows if r["model"] == model and r["scope"] == scope and r["c3_practical_match_or_better"] == "true"]
                ),
                "strict_cutoff": report._ranges(
                    [int(r["k"]) for r in rows if r["model"] == model and r["scope"] == scope and r["strict_cutoff_win"] == "true"]
                ),
                "strict_conflict": report._ranges(
                    [int(r["k"]) for r in rows if r["model"] == model and r["scope"] == scope and r["strict_conflict_win"] == "true"]
                ),
            }.items()
        }
        for model in report.MODEL_IDS
        for scope in ("all", "depth_-150", "depth_-305", "depth_-420")
    }
    for model in report.MODEL_IDS:
        assert ranges[model, "all"] == {
            "c1": "none",
            "c2": "45-442",
            "c3": "45-442",
            "strict_cutoff": "46-442",
            "strict_conflict": "0-44",
        }
        assert ranges[model, "depth_-150"] == {
            "c1": "1-44",
            "c2": "1-442",
            "c3": "1-442",
            "strict_cutoff": "45-442",
            "strict_conflict": "0",
        }
        assert ranges[model, "depth_-305"] == {
            "c1": "46-442",
            "c2": "46-442",
            "c3": "46-442",
            "strict_cutoff": "none",
            "strict_conflict": "0-45",
        }
        assert ranges[model, "depth_-420"] == {
            "c1": "1-442",
            "c2": "1-442",
            "c3": "1-442",
            "strict_cutoff": "none",
            "strict_conflict": "0",
        }
    ref = reference_map(results)
    for model in report.MODEL_IDS:
        row = ref[model, "all"]
        assert row["status"] == "practical_match"
        assert row["request_matching_possible"] == "false"
        assert row["witness_requested_case"] == "0"
        assert row["witness_requested_blocked"] == "44"
        assert row["witness_skipped_go_case"] == "18"
        assert row["witness_skipped_go_blocked"] == "45"
        for scope in ("depth_-150", "depth_-305", "depth_-420"):
            depth_ref = ref[model, scope]
            assert depth_ref["request_matching_possible"] == "true"
            assert depth_ref["witness_requested_case"] == ""
            assert depth_ref["witness_requested_blocked"] == ""
            assert depth_ref["witness_skipped_go_case"] == ""
            assert depth_ref["witness_skipped_go_blocked"] == ""
    first_cases = {
        (r["model"], r["case_index"], r["policy"]): r for r in cases
    }
    assert first_cases["ssdlite", "0", "unchanged"]["blocked_samples"] == "44"
    assert first_cases["ssdlite", "0", "fixed_left"]["view"] == "left"
    assert first_cases["ssdlite", "0", "conflict_left"]["view"] == "left"
    assert first_cases["ssdlite", "18", "unchanged"]["blocked_samples"] == "45"
    assert first_cases["ssdlite", "18", "unchanged"]["view"] == ""
    assert first_cases["ssdlite", "18", "fixed_left"]["view"] == "left"
    assert first_cases["ssdlite", "18", "conflict_left"]["view"] == ""
    assert first_cases["ssdlite", "0", "unchanged"]["depth_mm"] == "-150"
    html_text = (results / "index.html").read_text(encoding="utf-8")
    assert "Primary practical result" in html_text
    assert html_text.index("Primary practical result") < html_text.index("<details")
    assert '<details class="panel">' in html_text
    assert '<details class="panel" open' not in html_text
    assert "<script" not in html_text
    assert "http://" not in html_text and "https://" not in html_text
    assert "viewport" in html_text
    assert "PRISM-B3.zip" not in html_text
    for link in (
        "report.md",
        "sweep.csv",
        "cases.csv",
        "reference.csv",
        "protocol.md",
        "SHA256SUMS",
    ):
        assert f'href="{link}"' in html_text
    assert "requested #00 (blocked 44)" in html_text
    assert "skipped GO #18 (blocked 45)" in html_text
    md = (results / "report.md").read_text(encoding="utf-8")
    assert "## Primary practical result (criterion 3)" in md
    assert "## Complete inclusive cutoff ranges" in md
    assert "## Common cutoffs across detectors and depths" in md
    assert "## B2 fixed reference cutoff k=45" in md
    assert "## Measured policy endpoints" in md
    assert "## Limitations" in md
    assert "| 1. Identical request flags to conflict_left | none | none |" in md
    assert "| 2. Identical commands to conflict_left and no more aggregate requests | 45-442 | 46-442 |" in md
    assert "| 3. Primary practical match or better | 45-442 | 46-442 |" in md
    assert "#00 (44)" in md and "#18 (45)" in md
    for path in results.iterdir():
        if path.suffix in (".html", ".md", ".csv") or path.name == "SHA256SUMS":
            text = path.read_text(encoding="utf-8")
            assert str(root) not in text
            assert str(run) not in text


def test_cutoff_endpoints_match_measured_policies(tmp_path, monkeypatch):
    scene = _all_clear()
    scene[1].update(hold_models=("ssdlite",))
    scene[2].update(frame="blocked441", left_go=True)
    scene[3].update(frame="blocked45", left_go=False)
    root, run, study = setup(tmp_path, monkeypatch, scene=scene)
    results = report.build(run)
    by_key = sweep_map(results)
    cases = case_rows(results)
    by_case = {(r["model"], r["case_index"], r["policy"]): r for r in cases}
    assert by_case["ssdlite", "1", "unchanged"]["blocked_samples"] == ""
    assert by_case["ssdlite", "1", "unchanged"]["decision"] == "HOLD"
    assert by_case["ssdlite", "1", "fixed_left"]["view"] == ""
    assert by_case["fasterrcnn", "1", "unchanged"]["blocked_samples"] == "0"
    assert by_case["fasterrcnn", "1", "fixed_left"]["view"] == "left"
    assert by_case["ssdlite", "2", "unchanged"]["blocked_samples"] == "441"
    assert by_case["ssdlite", "3", "unchanged"]["blocked_samples"] == "45"
    assert by_case["ssdlite", "3", "unchanged"]["decision"] == "GO"
    assert by_case["ssdlite", "3", "unchanged"]["success"] == "true"
    assert by_case["ssdlite", "3", "fixed_left"]["decision"] == "HOLD"
    assert by_case["ssdlite", "3", "fixed_left"]["view"] == "left"
    assert by_case["ssdlite", "3", "fixed_left"]["success"] == "false"

    def aggregate(model, policy):
        subset = [r for r in cases if r["model"] == model and r["policy"] == policy]
        return {
            "go": sum(1 for r in subset if r["decision"] == "GO"),
            "target_contacts": sum(1 for r in subset if r["target_contact"] == "true"),
            "other_contacts": sum(1 for r in subset if r["other_contact"] == "true"),
            "successes": sum(1 for r in subset if r["success"] == "true"),
            "false_stops": sum(1 for r in subset if r["false_stop"] == "true"),
            "logical_requests": sum(1 for r in subset if r["logical_request"] == "true"),
        }

    for model in report.MODEL_IDS:
        fixed = aggregate(model, "fixed_left")
        unchanged = aggregate(model, "unchanged")
        row0 = by_key[model, "all", 0]
        row442 = by_key[model, "all", 442]
        for key, value in fixed.items():
            assert int(row0[key]) == value, (model, key)
        for key, value in unchanged.items():
            assert int(row442[key]) == value, (model, key)
        assert int(by_key[model, "all", 441]["logical_requests"]) == 1
        assert int(row442["logical_requests"]) == 0
    assert int(by_key["ssdlite", "all", 0]["logical_requests"]) == 53
    assert int(by_key["fasterrcnn", "all", 0]["logical_requests"]) == 54
    assert int(by_key["ssdlite", "all", 45]["logical_requests"]) == 2
    assert int(by_key["ssdlite", "all", 46]["logical_requests"]) == 1
    assert int(by_key["ssdlite", "all", 45]["successes"]) == int(
        by_key["ssdlite", "all", 46]["successes"]
    ) - 1
    assert int(by_key["ssdlite", "all", 441]["logical_requests"]) == 1
    assert int(by_key["ssdlite", "all", 442]["logical_requests"]) == 0


def test_impossible_request_witness_and_matched_outcomes(tmp_path, monkeypatch):
    root, run, study = setup(tmp_path, monkeypatch)
    results = report.build(run)
    by_key = sweep_map(results)
    refs = reference_map(results)
    for model in report.MODEL_IDS:
        assert refs[model, "all"]["request_matching_possible"] == "false"
        assert refs[model, "all"]["witness_requested_case"] == "0"
        assert refs[model, "all"]["witness_requested_blocked"] == "44"
        assert refs[model, "all"]["witness_skipped_go_case"] == "18"
        assert refs[model, "all"]["witness_skipped_go_blocked"] == "45"
        k45 = by_key[model, "all", 45]
        assert k45["c1_identical_requests"] == "false"
        assert k45["identical_commands"] == "true"
        assert k45["c2_identical_commands_no_more_requests"] == "true"
        assert k45["c3_practical_match_or_better"] == "true"
        assert k45["strict_cutoff_win"] == "false"
        assert k45["status"] == "practical_match"
        assert k45["request_discordant_cases"] == '["#00","#18"]'
        k46 = by_key[model, "all", 46]
        assert k46["c1_identical_requests"] == "false"
        assert k46["identical_commands"] == "true"
        assert k46["c2_identical_commands_no_more_requests"] == "true"
        assert k46["c3_practical_match_or_better"] == "true"
        assert k46["strict_cutoff_win"] == "true"
        assert k46["status"] == "strict_cutoff_win"
        assert k46["request_discordant_cases"] == '["#00"]'
    md = (results / "report.md").read_text(encoding="utf-8")
    assert "#00 (44)" in md
    assert "#18 (45)" in md
    assert "Exact request mismatch alone cannot establish practical advantage" in md
    # A possible request match: conflict requests blocked45, skips blocked44/0 -> k=45.
    scene = _all_clear()
    scene[0].update(frame="conflict45")
    scene[1].update(frame="blocked44")
    root2, run2, study2 = setup(
        tmp_path, monkeypatch, scene=scene, run_name="run2", root_name="root2"
    )
    results2 = report.build(run2)
    by_key2 = sweep_map(results2)
    refs2 = reference_map(results2)
    for model in report.MODEL_IDS:
        row = refs2[model, "all"]
        assert row["request_matching_possible"] == "true"
        assert row["witness_requested_case"] == ""
        assert by_key2[model, "all", 45]["c1_identical_requests"] == "true"
        assert by_key2[model, "all", 44]["c1_identical_requests"] == "false"
        assert by_key2[model, "all", 46]["c1_identical_requests"] == "false"


def test_strata_intersections_differ_from_overall(tmp_path, monkeypatch):
    root, run, study = setup(tmp_path, monkeypatch)
    results = report.build(run)
    md = (results / "report.md").read_text(encoding="utf-8")
    assert "| SSDLite | y = -150 mm | 18 | 1-44 | 1-442 | 1-442 | 45-442 | 0 | 1-44 | none |" in md
    assert "| SSDLite | y = -305 mm | 18 | 46-442 | 46-442 | 46-442 | none | 0-45 | 46-442 | none |" in md
    assert "| SSDLite | y = -420 mm | 18 | 1-442 | 1-442 | 1-442 | none | 0 | 1-442 | none |" in md
    assert "| Faster R-CNN | y = -305 mm | 18 | 46-442 | 46-442 | 46-442 | none | 0-45 | 46-442 | none |" in md
    assert "| 1. Identical request flags to conflict_left | none | none |" in md
    assert "| 2. Identical commands to conflict_left and no more aggregate requests | 45-442 | 46-442 |" in md
    assert "| 3. Primary practical match or better | 45-442 | 46-442 |" in md
    html_text = (results / "index.html").read_text(encoding="utf-8")
    assert "45-442" in html_text and "46-442" in html_text
    assert "Every depth and detector simultaneously" in html_text


def test_pairwise_tradeoff_inconclusive_and_contact_metrics(tmp_path, monkeypatch):
    scene = _all_clear()
    scene[0].update(frame="conflict44", left_go=False, go_outcome="contact")
    scene[1].update(go_outcome="other_force_only")
    scene[2].update(go_outcome="other_contacts_only")
    scene[3].update(go_outcome="fail")
    scene[4].update(go_outcome="contact")
    root, run, study = setup(tmp_path, monkeypatch, scene=scene)
    results = report.build(run)
    by_key = sweep_map(results)
    cases = case_rows(results)
    by_case = {(r["model"], r["case_index"], r["policy"]): r for r in cases}
    for model in report.MODEL_IDS:
        k45 = by_key[model, "all", 45]
        assert k45["status"] == "inconclusive"
        assert k45["c3_practical_match_or_better"] == "false"
        assert k45["strict_cutoff_win"] == "false"
        assert k45["strict_conflict_win"] == "false"
        assert k45["added_target_contacts"] == "1"
        assert k45["added_target_cases"] == '["#00"]'
        assert k45["lost_successes"] == "0"
        k44 = by_key[model, "all", 44]
        assert k44["c1_identical_requests"] == "true"
        assert k44["c2_identical_commands_no_more_requests"] == "true"
        assert k44["c3_practical_match_or_better"] == "true"
        assert k44["status"] == "practical_match"
    assert by_case["ssdlite", "0", "unchanged"]["target_contact"] == "true"
    assert by_case["ssdlite", "0", "conflict_left"]["decision"] == "HOLD"
    assert by_case["ssdlite", "0", "conflict_left"]["target_contact"] == "false"
    assert by_case["ssdlite", "1", "unchanged"]["other_contact"] == "true"
    assert by_case["ssdlite", "1", "unchanged"]["success"] == "false"
    assert by_case["ssdlite", "2", "unchanged"]["other_contact"] == "true"
    assert by_case["ssdlite", "3", "unchanged"]["decision"] == "GO"
    assert by_case["ssdlite", "3", "unchanged"]["success"] == "false"
    assert by_case["ssdlite", "3", "unchanged"]["false_stop"] == "false"
    assert by_case["ssdlite", "4", "unchanged"]["target_contact"] == "true"
    assert by_case["ssdlite", "4", "unchanged"]["condition"] == "off_route"
    assert by_case["ssdlite", "4", "unchanged"]["false_stop"] == "false"
    # All-HOLD fixture: contacts per GO undefined and no cutoff requests.
    scene_hold = _all_clear()
    for entry in scene_hold:
        entry["hold_models"] = ("ssdlite", "fasterrcnn")
    root2, run2, study2 = setup(
        tmp_path, monkeypatch, scene=scene_hold, run_name="run2", root_name="root2"
    )
    results2 = report.build(run2)
    rows2 = sweep_map(results2)
    for model in report.MODEL_IDS:
        k0 = rows2[model, "all", 0]
        assert k0["go"] == "0"
        assert k0["logical_requests"] == "0"
        assert k0["contact_given_go_den"] == "0"
        assert k0["contact_given_go_rate"] == "N/A"
        assert k0["false_stops"] == "36"
        assert k0["false_stops_den"] == "36"
        assert k0["c1_identical_requests"] == "true"
        assert k0["status"] == "practical_match"
    md2 = (results2 / "report.md").read_text(encoding="utf-8")
    html2 = (results2 / "index.html").read_text(encoding="utf-8")
    assert "N/A" in md2 and "N/A" in html2


def test_rejects_malformed_evidence(tmp_path, monkeypatch):
    root, run, study = setup(tmp_path, monkeypatch)
    (run / "FAILED.txt").write_text("failed", encoding="utf-8")
    with pytest.raises(report.ThresholdReportError, match="FAILED.txt"):
        report.build(run)
    assert not (run / "results").exists()
    missing = tmp_path / "missing_run"
    with pytest.raises(report.ThresholdReportError, match="does not exist"):
        report.build(missing)

    def expect_reject(name, mutate):
        root, run, study = setup(
            tmp_path, monkeypatch, run_name=f"run_{name}", root_name=f"root_{name}"
        )
        mutate(root, run, study)
        with pytest.raises(report.ThresholdReportError):
            report.build(run)
        assert not (run / "results").exists()

    def set_field(path, value):
        def mutate(root, run, study):
            obj = study
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            write_study(run, study)
        return mutate

    mutations = [
        ("schema", set_field(["schema"], "other")),
        ("protocol", set_field(["protocol_sha256"], "0" * 64)),
        ("run_id", set_field(["run_id"], "short")),
        ("detector_calls", set_field(["detector_calls"], 215)),
        ("executions", set_field(["executions"], 323)),
        ("cases_len", lambda r, ru, s: (s.__setitem__("cases", s["cases"][:-1]), write_study(ru, s))),
        ("case_index", set_field(["cases", 1, "index"], 2)),
        ("layout", set_field(["cases", 0, "layout"], 9999)),
        ("condition", set_field(["cases", 0, "condition"], "other")),
        ("screen", set_field(["cases", 0, "screen_mm"], [0, 0, 0])),
        ("obstacle", set_field(["cases", 0, "obstacle_mm"], [0, 0, 0])),
        ("models", lambda r, ru, s: (s["cases"][0]["models"].pop("fasterrcnn"), write_study(ru, s))),
        ("rows_extra", lambda r, ru, s: (s["cases"][0]["models"]["ssdlite"]["rows"].__setitem__("visibility_10_left", copy.deepcopy(s["cases"][0]["models"]["ssdlite"]["rows"]["unchanged"])), write_study(ru, s))),
        ("rows_missing", lambda r, ru, s: (s["cases"][0]["models"]["ssdlite"]["rows"].pop("fixed_left"), write_study(ru, s))),
        ("row_field", lambda r, ru, s: (s["cases"][0]["models"]["ssdlite"]["rows"]["unchanged"].pop("reason"), write_study(ru, s))),
        ("reason_blank", set_field(["cases", 0, "models", "ssdlite", "rows", "unchanged", "reason"], "   ")),
        ("decision_invalid", set_field(["cases", 0, "models", "ssdlite", "rows", "unchanged", "decision"], "MAYBE")),
        ("decision_mismatch", set_field(["cases", 0, "models", "ssdlite", "rows", "fixed_left", "decision"], "HOLD")),
        ("view_invalid", set_field(["cases", 0, "models", "ssdlite", "rows", "unchanged", "view"], "right")),
        ("view_mismatch", set_field(["cases", 18, "models", "ssdlite", "rows", "conflict_left", "view"], "left")),
        ("blocked_wrong", set_field(["cases", 0, "models", "ssdlite", "blocked"], 45)),
        ("blocked_bool", set_field(["cases", 0, "models", "ssdlite", "blocked"], True)),
        ("blocked_go_null", set_field(["cases", 0, "models", "ssdlite", "blocked"], None)),
        ("drop_driver_source", lambda r, ru, s: (s["sources"].pop("run_thresholds.py"), write_study(ru, s))),
        ("drop_report_source", lambda r, ru, s: (s["sources"].pop("threshold_report.py"), write_study(ru, s))),
        ("wrong_source", set_field(["sources", "threshold_report.py"], "1" * 64)),
        ("source_parent", set_field(["sources", "../evil.py"], "1" * 64)),
        ("tamper_driver_file", lambda r, ru, s: (r / "run_thresholds.py").write_bytes(b"tampered\n")),
        ("tamper_protocol_file", lambda r, ru, s: (r / "docs" / "PRISM-003_B3.md").write_bytes(PROTOCOL + b"changed\n")),
        ("missing_driver_file", lambda r, ru, s: (r / "run_thresholds.py").unlink()),
        ("started_after_finished", lambda r, ru, s: (s.__setitem__("started_utc", "2026-12-18T10:06:00Z"), write_study(ru, s))),
    ]
    for name, mutate in mutations:
        expect_reject(name, mutate)

    # Base HOLD must have null blocked and preserve HOLD for every policy.
    scene = _all_clear()
    scene[1]["hold_models"] = ("ssdlite",)
    root_h, run_h, study_h = setup(
        tmp_path, monkeypatch, scene=scene, run_name="run_holdbad", root_name="root_holdbad"
    )
    study_h["cases"][1]["models"]["ssdlite"]["blocked"] = 0
    write_study(run_h, study_h)
    with pytest.raises(report.ThresholdReportError):
        report.build(run_h)
    assert not (run_h / "results").exists()

    # Frame and output mutations.
    frame_mutations = (
        "short_base",
        "bad_header",
        "short_left",
        "missing_base",
        "cross_model_base",
        "cross_model_left",
    )
    for name in frame_mutations:
        root, run, study = setup(
            tmp_path, monkeypatch, run_name=f"run_f_{name}", root_name=f"root_f_{name}"
        )
        raw = run / "ssdlite" / "raw" / "00"
        if name == "short_base":
            (raw / "base.bin").write_bytes((raw / "base.bin").read_bytes()[:-1])
        elif name == "bad_header":
            data = bytearray((raw / "base.bin").read_bytes())
            data[0] = ord("X")
            (raw / "base.bin").write_bytes(bytes(data))
        elif name == "short_left":
            (raw / "left.bin").write_bytes(b"PRISM-RGB1\n" + b"\x00" * 10)
        elif name == "missing_base":
            (raw / "base.bin").unlink()
        elif name == "cross_model_base":
            other = run / "fasterrcnn" / "raw" / "00" / "base.bin"
            data = bytearray(other.read_bytes())
            data[-1] ^= 1
            other.write_bytes(bytes(data))
        elif name == "cross_model_left":
            other = run / "fasterrcnn" / "raw" / "00" / "left.bin"
            data = bytearray(other.read_bytes())
            data[-1] ^= 1
            other.write_bytes(bytes(data))
        with pytest.raises(report.ThresholdReportError):
            report.build(run)
        assert not (run / "results").exists()

    output_mutations = (
        "bad_json",
        "schema",
        "pixel_digest",
        "bad_prediction",
        "weights_pin",
        "model_pin",
        "transform_pin",
        "missing_provenance_key",
        "bad_timings",
        "missing_out",
    )
    for name in output_mutations:
        root, run, study = setup(
            tmp_path, monkeypatch, run_name=f"run_o_{name}", root_name=f"root_o_{name}"
        )
        path = run / "ssdlite" / "raw" / "00" / "base.out"
        if name == "missing_out":
            path.unlink()
        else:
            record = json.loads(path.read_text(encoding="utf-8"))
            if name == "bad_json":
                path.write_bytes(b"{not json")
            elif name == "schema":
                record["schema"] = "other-schema"
            elif name == "pixel_digest":
                record["pixel_sha256"] = "0" * 64
            elif name == "bad_prediction":
                record["prediction"] = {
                    "boxes": [[-1.0, 1.0, 2.0, 3.0]],
                    "labels": [1],
                    "scores": [0.5],
                }
            elif name == "weights_pin":
                record["provenance"]["weights_sha256"] = "1" * 64
            elif name == "model_pin":
                record["provenance"]["model"] = "fasterrcnn_mobilenet_v3_large_320_fpn"
            elif name == "transform_pin":
                record["provenance"]["transform"] = "other"
            elif name == "missing_provenance_key":
                del record["provenance"]["model"]
            elif name == "bad_timings":
                record["timings_ms"]["forward"] = -1.0
            if name != "bad_json":
                path.write_bytes(json.dumps(record).encode("utf-8") + b"\n")
        with pytest.raises(report.ThresholdReportError):
            report.build(run)
        assert not (run / "results").exists()

    trace_mutations = (
        "hash_mismatch",
        "missing_trace",
        "bad_json",
        "bad_length",
        "negative_force",
        "start_x",
        "same_command_mismatch",
    )
    for name in trace_mutations:
        root, run, study = setup(
            tmp_path, monkeypatch, run_name=f"run_t_{name}", root_name=f"root_t_{name}"
        )
        trace_path = run / "ssdlite" / "raw" / "02" / "unchanged" / "trace.json"
        if name == "hash_mismatch":
            study["cases"][2]["models"]["ssdlite"]["rows"]["unchanged"]["trace_sha256"] = "0" * 64
            write_study(run, study)
        elif name == "missing_trace":
            trace_path.unlink()
        elif name == "bad_json":
            trace_path.write_bytes(b"{broken")
        elif name == "bad_length":
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            trace["normal_n"] = trace["normal_n"][:-1]
            data = json.dumps(trace, separators=(",", ":")).encode("utf-8")
            trace_path.write_bytes(data)
            study["cases"][2]["models"]["ssdlite"]["rows"]["unchanged"]["trace_sha256"] = sha256(data)
            write_study(run, study)
        elif name == "negative_force":
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            trace["normal_n"][10] = -1.0
            data = json.dumps(trace, separators=(",", ":")).encode("utf-8")
            trace_path.write_bytes(data)
            study["cases"][2]["models"]["ssdlite"]["rows"]["unchanged"]["trace_sha256"] = sha256(data)
            write_study(run, study)
        elif name == "start_x":
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            trace["x_m"][0] = 0.0
            data = json.dumps(trace, separators=(",", ":")).encode("utf-8")
            trace_path.write_bytes(data)
            study["cases"][2]["models"]["ssdlite"]["rows"]["unchanged"]["trace_sha256"] = sha256(data)
            write_study(run, study)
        elif name == "same_command_mismatch":
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
            trace["x_m"][-1] = 0.21
            data = json.dumps(trace, separators=(",", ":")).encode("utf-8")
            trace_path.write_bytes(data)
            study["cases"][2]["models"]["ssdlite"]["rows"]["unchanged"]["trace_sha256"] = sha256(data)
            write_study(run, study)
        with pytest.raises(report.ThresholdReportError):
            report.build(run)
        assert not (run / "results").exists()


def test_deterministic_package_checksums_and_no_overwrite(tmp_path, monkeypatch):
    root, run, study = setup(tmp_path, monkeypatch)
    results = report.build(run)
    files = {path.name: path.read_bytes() for path in results.iterdir()}
    lines = files["SHA256SUMS"].decode("utf-8").splitlines()
    assert len(lines) == len(report.CONTENT_FILES)
    parsed = {}
    for line in lines:
        digest, name = line.split("  ", 1)
        parsed[name] = digest
    assert list(parsed) == sorted(report.CONTENT_FILES)
    for name, digest in parsed.items():
        assert sha256(files[name]) == digest
    with zipfile.ZipFile(io.BytesIO(files["PRISM-B3.zip"])) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        assert names == sorted((*report.CONTENT_FILES, "SHA256SUMS"))
        assert "PRISM-B3.zip" not in names
        for name in names:
            assert archive.read(name) == files[name]
            info = archive.getinfo(name)
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert info.compress_type == zipfile.ZIP_DEFLATED
    second_root, second_run, _ = setup(
        tmp_path, monkeypatch, run_name="run2", root_name="root2"
    )
    second = report.build(second_run)
    assert {path.name: path.read_bytes() for path in second.iterdir()} == files
    marker = results / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    before = {path.name: path.read_bytes() for path in results.iterdir()}
    with pytest.raises(report.ThresholdReportError, match="results already exists"):
        report.build(run)
    assert {path.name: path.read_bytes() for path in results.iterdir()} == before
    assert marker.read_text(encoding="utf-8") == "keep"
    file_root, file_run, _ = setup(
        tmp_path, monkeypatch, run_name="file_run", root_name="file_root"
    )
    (file_run / "results").write_text("marker", encoding="utf-8")
    with pytest.raises(report.ThresholdReportError, match="results already exists"):
        report.build(file_run)
    assert (file_run / "results").read_text(encoding="utf-8") == "marker"


def test_zip_written_last_exclusive_and_partial_failure(tmp_path, monkeypatch):
    root, run, study = setup(tmp_path, monkeypatch, run_name="run1", root_name="root1")
    original_open = Path.open
    writes = []

    def recording_open(self, mode="r", *args, **kwargs):
        if "xb" in mode:
            writes.append(self.name)
        return original_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", recording_open)
    report.build(run)
    assert writes == [*sorted(report.CONTENT_FILES), "SHA256SUMS", "PRISM-B3.zip"]
    root2, run2, study2 = setup(
        tmp_path, monkeypatch, run_name="run2", root_name="root2"
    )
    calls = []
    original_open2 = Path.open

    def failing_open(self, mode="r", *args, **kwargs):
        if "xb" in mode:
            calls.append(self.name)
            if len(calls) == 2:
                raise OSError("injected write failure")
        return original_open2(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)
    with pytest.raises(report.ThresholdReportError, match="cannot write"):
        report.build(run2)
    results = run2 / "results"
    assert results.is_dir()
    assert sorted(path.name for path in results.iterdir()) == [
        sorted(report.CONTENT_FILES)[0]
    ]
    assert not (run2 / "FAILED.txt").exists()
