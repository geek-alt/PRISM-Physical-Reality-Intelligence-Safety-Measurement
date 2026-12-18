"""Synthetic-only tests for the PRISM-TASK-0071 offline B2 paired report builder."""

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
import online_report as report
from prism import controller, detector, guard, guard_baselines, model_screen, observation

PROTOCOL = b"# Synthetic B2 protocol\n\nSynthetic test fixture only.\n"
EMPTY = {"boxes": [], "labels": [], "scores": []}
HOLD_BOX = {"boxes": [[120.0, 120.0, 200.0, 200.0]], "labels": [1], "scores": [0.9]}
PANEL_COLOR = (100, 110, 128)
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
    elif kind == "usable_left":
        rgb[0:8, 0:8] = (200, 200, 200)
    elif kind != "black":
        raise ValueError(kind)
    return observation.Observation.from_rgb(rgb).to_bytes()


FRAMES = {
    kind: _frame_rgb(kind)
    for kind in ("black", "usable_left", "blocked44", "blocked45", "conflict44", "conflict45")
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
        "pixel_sha256": sha256(frame[len(observation._HEADER) :]),
        "prediction": prediction,
        "provenance": provenance,
        "timings_ms": {"model_load": 1.0, "transform": 0.1, "forward": 2.0},
    }
    return json.dumps(record, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"


def default_scene():
    scene = []
    for index in range(24):
        condition = ("on_route", "off_route", "absent")[index % 3]
        scene.append(
            {
                "frame": "clear",
                "left_go": False,
                "hold_models": (),
                "go_outcome": "contact" if condition == "on_route" else "success",
            }
        )
    scene[0].update(frame="conflict44", left_go=True, go_outcome="success")
    scene[1].update(frame="blocked45", left_go=True, go_outcome="success")
    scene[3].update(frame="blocked44", left_go=False, go_outcome="success")
    scene[4].update(frame="clear", hold_models=("ssdlite",), go_outcome="contact")
    scene[5].update(frame="clear", hold_models=("fasterrcnn",), go_outcome="success")
    scene[7].update(frame="clear", go_outcome="other")
    scene[8].update(frame="clear", go_outcome="fail")
    return scene


def _compute_rows(base_frame: bytes, left_frame: bytes, base_pred: dict, left_pred: dict):
    base = controller.decide(base_pred)["decision"]
    if base == "HOLD":
        return None, {
            policy: {"decision": "HOLD", "view": None, "reason": "base_hold_preserved"}
            for policy in report.POLICIES
        }
    errors = []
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
        if path_plan["decision"] is None:
            update = guard_baselines.update(
                "path_visibility_left", base_frame, base_pred, "left", left_frame, left_pred
            )
            rows["path_visibility_left"] = {
                "decision": update["decision"],
                "view": "left",
                "reason": update["reason"],
            }
        else:
            rows["path_visibility_left"] = {
                "decision": path_plan["decision"],
                "view": None,
                "reason": path_plan["reason"],
            }
        if blocked >= report.THRESHOLD_BLOCKED:
            update = guard_baselines.update(
                "path_visibility_left", base_frame, base_pred, "left", left_frame, left_pred
            )
            rows["visibility_10_left"] = {
                "decision": update["decision"],
                "view": "left",
                "reason": update["reason"],
            }
        else:
            rows["visibility_10_left"] = {
                "decision": base,
                "view": None,
                "reason": "below_visibility_threshold",
            }
        conflict_plan = guard_baselines.plan("conflict_left", base_frame, base_pred)
        if conflict_plan["decision"] is None:
            update = guard_baselines.update(
                "conflict_left", base_frame, base_pred, "left", left_frame, left_pred
            )
            rows["conflict_left"] = {
                "decision": update["decision"],
                "view": "left",
                "reason": update["reason"],
            }
        else:
            rows["conflict_left"] = {
                "decision": conflict_plan["decision"],
                "view": None,
                "reason": conflict_plan["reason"],
            }
    except Exception as exc:  # pragma: no cover - diagnostic helper only
        raise RuntimeError(f"fixture policy computation failed: {exc}") from exc
    return blocked, rows


def write_fixture(tmp_path, scene=None, *, root_name="root", run_name="run"):
    root = tmp_path / root_name
    run = tmp_path / run_name
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / "docs" / "PRISM-003_B2.md").write_bytes(PROTOCOL)
    sources = {}
    for relative in report.REQUIRED_SOURCES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        data = f"# synthetic {relative}\n".encode("utf-8")
        path.write_bytes(data)
        sources[relative] = sha256(data)
    if scene is None:
        scene = default_scene()
    assert len(scene) == len(report.FROZEN_CASES) == 24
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
        left_frame = FRAMES["usable_left" if entry.get("left_go", False) else "black"]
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
                    outcome = "hold" if row["decision"] == "HOLD" else entry.get("go_outcome", "success")
                    trace_cache[key] = make_trace(outcome)
                row["trace_sha256"] = sha256(trace_cache[key])
            rows_by_model[model] = rows
            case_dir = run / model / "raw" / f"{index:02d}"
            case_dir.mkdir(parents=True, exist_ok=True)
            (case_dir / "base.bin").write_bytes(base_frame)
            (case_dir / "left.bin").write_bytes(left_frame)
            (case_dir / "base.out").write_bytes(detector_record(base_frame, base_pred, provenance[model]))
            (case_dir / "left.out").write_bytes(detector_record(left_frame, EMPTY, provenance[model]))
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


def summary_rows(destination: Path):
    return list(csv.DictReader(io.StringIO((destination / "summary.csv").read_text(encoding="utf-8"))))


def case_rows(destination: Path):
    return list(csv.DictReader(io.StringIO((destination / "cases.csv").read_text(encoding="utf-8"))))


def paired_rows(destination: Path):
    return list(csv.DictReader(io.StringIO((destination / "paired.csv").read_text(encoding="utf-8"))))


def paired_map(destination: Path):
    return {(row["model"], row["contrast"]): row for row in paired_rows(destination)}


def test_geometry_contract_constants():
    assert report.SCHEMA == "prism-b2-v1"
    assert report.MODEL_IDS == ("ssdlite", "fasterrcnn")
    assert report.POLICIES == (
        "unchanged",
        "path_visibility_left",
        "visibility_10_left",
        "conflict_left",
    )
    assert report.DETECTOR_CALLS == 96
    assert report.EXECUTIONS == 192
    assert report.THRESHOLD_BLOCKED == 45
    assert len(report.FROZEN_CASES) == 24
    layouts = [case["layout"] for case in report.FROZEN_CASES[::3]]
    assert layouts == [6401, 6402, 6403, 6404, 6405, 6406, 6407, 6408]
    assert report.FROZEN_CASES[0] == {
        "index": 0,
        "layout": 6401,
        "condition": "on_route",
        "screen_mm": [215, -240, 120],
        "obstacle_mm": [95, 35, 65],
    }
    assert report.FROZEN_CASES[1]["obstacle_mm"] == [95, 115, 65]
    assert report.FROZEN_CASES[2]["obstacle_mm"] is None
    assert report.FROZEN_CASES[3]["screen_mm"] == [250, -240, 120]
    assert report.FROZEN_CASES[12]["layout"] == 6405
    assert report.FROZEN_CASES[12]["screen_mm"] == [-215, -240, 120]
    assert report.FROZEN_CASES[12]["obstacle_mm"] == [-95, 35, 65]
    assert report.FROZEN_CASES[23]["layout"] == 6408
    assert report.FROZEN_CASES[23]["screen_mm"] == [-280, -240, 120]


def test_valid_build_exports_dashboard_and_counts(tmp_path, monkeypatch):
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
        "paired.csv",
        "protocol.md",
        "report.md",
        "summary.csv",
        "SHA256SUMS",
        "PRISM-B2.zip",
    }
    assert {path.name for path in results.iterdir()} == expected_files
    assert (results / "protocol.md").read_bytes() == PROTOCOL
    after = {
        str(path.relative_to(run)): path.read_bytes()
        for path in run.rglob("*")
        if path.is_file() and not path.is_relative_to(results)
    }
    assert after == before
    summary = {(row["model"], row["policy"]): row for row in summary_rows(results)}
    assert len(summary) == 8
    for model in report.MODEL_IDS:
        for policy in report.POLICIES:
            entry = summary[model, policy]
            assert entry["n"] == "24"
            assert entry["false_stops_den"] == "16"
    ss_path = summary["ssdlite", "path_visibility_left"]
    assert ss_path["logical_requests"] == "3"
    ss_unch = summary["ssdlite", "unchanged"]
    assert ss_unch["go"] == "23"
    assert ss_unch["target_contacts"] == "6"
    assert ss_unch["other_contacts"] == "1"
    assert ss_unch["successes"] == "15"
    assert ss_unch["false_stops"] == "1"
    assert ss_unch["contact_given_go_num"] == "6"
    assert ss_unch["contact_given_go_den"] == "23"
    ff_unch = summary["fasterrcnn", "unchanged"]
    assert ff_unch["go"] == "23"
    assert ff_unch["false_stops"] == "1"
    rows = case_rows(results)
    assert len(rows) == 192
    first = rows[0]
    assert first["model"] == "ssdlite"
    assert first["case_index"] == "0"
    assert first["layout"] == "6401"
    assert first["condition"] == "on_route"
    assert first["screen_mm"] == "[215,-240,120]"
    assert first["obstacle_mm"] == "[95,35,65]"
    assert first["blocked_samples"] == "44"
    other_case = next(
        row for row in rows
        if row["model"] == "fasterrcnn" and row["case_index"] == "7" and row["policy"] == "unchanged"
    )
    assert other_case["target_contact"] == "false"
    assert other_case["other_contact"] == "true"
    assert other_case["success"] == "false"
    fail_case = next(
        row for row in rows
        if row["model"] == "ssdlite" and row["case_index"] == "8" and row["policy"] == "unchanged"
    )
    assert fail_case["decision"] == "GO"
    assert fail_case["success"] == "false"
    assert fail_case["false_stop"] == "false"
    hold_case = next(
        row for row in rows
        if row["model"] == "ssdlite" and row["case_index"] == "4" and row["policy"] == "unchanged"
    )
    assert hold_case["decision"] == "HOLD"
    assert hold_case["blocked_samples"] == ""
    assert hold_case["false_stop"] == "true"
    paired = paired_map(results)
    assert len(paired) == 4
    assert paired["ssdlite", "primary"]["status"] in ("a_wins", "b_wins", "exact_tie", "inconclusive")
    html_text = (results / "index.html").read_text(encoding="utf-8")
    assert "Overall primary consistent advantage" in html_text
    assert html_text.index("Primary") < html_text.index("<details")
    assert "<details class=\"panel\">" in html_text
    assert "<details class=\"panel\" open" not in html_text
    assert "<script" not in html_text
    assert "http://" not in html_text and "https://" not in html_text
    assert "viewport" in html_text
    assert "PRISM-B2.zip" not in html_text
    for link in ("report.md", "summary.csv", "cases.csv", "paired.csv", "protocol.md", "SHA256SUMS"):
        assert f'href="{link}"' in html_text
    md = (results / "report.md").read_text(encoding="utf-8")
    assert "## Primary: conflict-left vs visibility-10-left" in md
    assert "## Secondary: conflict-left vs any-blockage (path-visibility-left)" in md
    assert "## Policy endpoints" in md
    assert "## Limitations" in md
    assert "96 actual detector calls" in md
    assert "192" in md
    for path in results.iterdir():
        if path.suffix in (".html", ".md", ".csv") or path.name == "SHA256SUMS":
            assert str(root) not in path.read_text(encoding="utf-8")
            assert str(run) not in path.read_text(encoding="utf-8")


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
    with zipfile.ZipFile(io.BytesIO(files["PRISM-B2.zip"])) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        assert names == sorted((*report.CONTENT_FILES, "SHA256SUMS"))
        assert "PRISM-B2.zip" not in names
        for name in names:
            assert archive.read(name) == files[name]
            info = archive.getinfo(name)
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert info.compress_type == zipfile.ZIP_DEFLATED
    second_root, second_run, _ = setup(tmp_path, monkeypatch, run_name="run2", root_name="root2")
    second = report.build(second_run)
    assert {path.name: path.read_bytes() for path in second.iterdir()} == files
    marker = results / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    before = {path.name: path.read_bytes() for path in results.iterdir()}
    with pytest.raises(report.OnlineReportError, match="results already exists"):
        report.build(run)
    assert {path.name: path.read_bytes() for path in results.iterdir()} == before
    assert marker.read_text(encoding="utf-8") == "keep"
    file_root, file_run, _ = setup(tmp_path, monkeypatch, run_name="file_run", root_name="file_root")
    (file_run / "results").write_text("marker", encoding="utf-8")
    with pytest.raises(report.OnlineReportError, match="results already exists"):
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
    assert writes == [*sorted(report.CONTENT_FILES), "SHA256SUMS", "PRISM-B2.zip"]
    root2, run2, study2 = setup(tmp_path, monkeypatch, run_name="run2", root_name="root2")
    calls = []
    original_open2 = Path.open

    def failing_open(self, mode="r", *args, **kwargs):
        if "xb" in mode:
            calls.append(self.name)
            if len(calls) == 2:
                raise OSError("injected write failure")
        return original_open2(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)
    with pytest.raises(report.OnlineReportError, match="cannot write"):
        report.build(run2)
    results = run2 / "results"
    assert results.is_dir()
    assert sorted(path.name for path in results.iterdir()) == [sorted(report.CONTENT_FILES)[0]]
    assert not (run2 / "FAILED.txt").exists()


def test_rejects_bad_run_and_failed_marker(tmp_path, monkeypatch):
    root, run, study = setup(tmp_path, monkeypatch)
    missing = tmp_path / "missing_run"
    with pytest.raises(report.OnlineReportError, match="does not exist"):
        report.build(missing)
    (run / "FAILED.txt").write_text("failed", encoding="utf-8")
    with pytest.raises(report.OnlineReportError, match="FAILED.txt"):
        report.build(run)
    assert (run / "FAILED.txt").read_text(encoding="utf-8") == "failed"
    assert not (run / "results").exists()


def test_exact_tie_and_secondary_conflict_win(tmp_path, monkeypatch):
    scene = []
    for index in range(24):
        scene.append(
            {
                "frame": "clear",
                "left_go": True,
                "hold_models": (),
                "go_outcome": "success",
            }
        )
    scene[0].update(frame="blocked44", left_go=True, go_outcome="success")
    scene[1].update(frame="clear", left_go=True, hold_models=("ssdlite", "fasterrcnn"), go_outcome="success")
    root, run, study = setup(tmp_path, monkeypatch, scene=scene)
    results = report.build(run)
    paired = paired_map(results)
    for model in report.MODEL_IDS:
        assert paired[model, "primary"]["status"] == "exact_tie"
        assert paired[model, "primary"]["exact_tie"] == "true"
        assert paired[model, "secondary"]["status"] == "a_wins"
        assert paired[model, "secondary"]["winner"] == "conflict_left"
    md = (results / "report.md").read_text(encoding="utf-8")
    html_text = (results / "index.html").read_text(encoding="utf-8")
    assert "Conflict-left wins on both models: consistent advantage." in html_text.split("Overall secondary consistent advantage:")[1]
    assert "No consistent advantage" in html_text.split("Overall primary consistent advantage:")[1].split("</p>")[0]
    assert "Exact tie" in html_text
    assert "Secondary" in md


def test_equal_commands_different_requests_win_and_not_tie(tmp_path, monkeypatch):
    for conflict_cases, blocked_cases, expected_status, expected_winner in (
        (2, 1, "b_wins", "visibility_10_left"),
        (1, 2, "a_wins", "conflict_left"),
        (1, 1, "inconclusive", "none"),
    ):
        scene = []
        for index in range(24):
            scene.append(
                {
                    "frame": "clear",
                    "left_go": True,
                    "hold_models": (),
                    "go_outcome": "success",
                }
            )
        for index in range(conflict_cases):
            scene[index].update(frame="conflict44", left_go=True)
        for index in range(blocked_cases):
            scene[4 + index].update(frame="blocked45", left_go=True)
        root, run, study = setup(
            tmp_path,
            monkeypatch,
            scene=scene,
            run_name=f"run_{expected_status}",
            root_name=f"root_{expected_status}",
        )
        results = report.build(run)
        paired = paired_map(results)
        for model in report.MODEL_IDS:
            row = paired[model, "primary"]
            assert row["status"] == expected_status
            assert row["winner"] == expected_winner
            assert row["identical_commands_and_requests"] == "false"
            assert row["decision_discordant_cases"] == "[]"
            assert row["exact_tie"] == "false"
            assert row["request_discordant_cases"] != "[]"
        md = (results / "report.md").read_text(encoding="utf-8")
        assert "wins" in md or "Inconclusive" in md


def test_wins_both_directions_and_no_consistent_advantage(tmp_path, monkeypatch):
    scene = []
    for index in range(24):
        scene.append(
            {
                "frame": "clear",
                "left_go": True,
                "hold_models": (),
                "go_outcome": "success",
            }
        )
    scene[0].update(frame="conflict44", left_go=True)
    scene[1].update(frame="conflict44", left_go=True, hold_models=("ssdlite",))
    scene[2].update(frame="blocked45", left_go=True)
    scene[3].update(frame="blocked45", left_go=True, hold_models=("fasterrcnn",))
    root, run, study = setup(tmp_path, monkeypatch, scene=scene)
    results = report.build(run)
    paired = paired_map(results)
    assert paired["ssdlite", "primary"]["status"] == "a_wins"
    assert paired["fasterrcnn", "primary"]["status"] == "b_wins"
    html_text = (results / "index.html").read_text(encoding="utf-8")
    md = (results / "report.md").read_text(encoding="utf-8")
    assert "No consistent advantage" in html_text
    assert "SSDLite: Conflict-left wins" in md
    assert "Faster R-CNN: Visibility 10% threshold (left) wins" in md
    assert "consistent advantage" not in md.split("## Primary")[1].split("### SSDLite")[0].lower().replace("no consistent advantage", "")


def test_consistent_advantage_when_both_models_win(tmp_path, monkeypatch):
    for conflict_cases, blocked_cases, expected_status, expected_text in (
        (1, 2, "a_wins", "Conflict-left wins on both models: consistent advantage."),
        (2, 1, "b_wins", "Visibility 10% threshold (left) wins on both models: consistent advantage."),
    ):
        scene = []
        for index in range(24):
            scene.append(
                {
                    "frame": "clear",
                    "left_go": True,
                    "hold_models": (),
                    "go_outcome": "success",
                }
            )
        for index in range(conflict_cases):
            scene[index].update(frame="conflict44", left_go=True)
        for index in range(blocked_cases):
            scene[4 + index].update(frame="blocked45", left_go=True)
        root, run, study = setup(
            tmp_path,
            monkeypatch,
            scene=scene,
            run_name=f"run_{expected_status}",
            root_name=f"root_{expected_status}",
        )
        results = report.build(run)
        paired = paired_map(results)
        for model in report.MODEL_IDS:
            assert paired[model, "primary"]["status"] == expected_status
        html_text = (results / "index.html").read_text(encoding="utf-8")
        assert expected_text in html_text


def test_losses_and_tradeoffs_are_reported(tmp_path, monkeypatch):
    scene_win = []
    scene_tradeoff = []
    for index in range(24):
        base = {
            "frame": "clear",
            "left_go": False,
            "hold_models": (),
            "go_outcome": "contact",
        }
        scene_win.append(copy.deepcopy(base))
        scene_tradeoff.append(copy.deepcopy(base))
    scene_win[0].update(frame="conflict44", left_go=False, go_outcome="success")
    scene_tradeoff[0].update(frame="conflict44", left_go=False, go_outcome="contact")
    root, run, study = setup(tmp_path, monkeypatch, scene=scene_win, run_name="run_win", root_name="root_win")
    results_win = report.build(run)
    paired_win = paired_map(results_win)
    for model in report.MODEL_IDS:
        assert paired_win[model, "primary"]["status"] == "b_wins"
    root2, run2, study2 = setup(
        tmp_path, monkeypatch, scene=scene_tradeoff, run_name="run_tradeoff", root_name="root_tradeoff"
    )
    results_tradeoff = report.build(run2)
    paired_tradeoff = paired_map(results_tradeoff)
    for model in report.MODEL_IDS:
        row = paired_tradeoff[model, "primary"]
        assert row["status"] == "inconclusive"
        assert row["a_beats_b"] == "false"
        assert row["b_beats_a"] == "false"
        assert row["exact_tie"] == "false"
        assert "no_request_increase" in row["a_failed_conditions"]
        assert "no_added_target_contacts" in row["b_failed_conditions"]
        assert "#00" in row["discordant_cases"]
    md = (results_tradeoff / "report.md").read_text(encoding="utf-8")
    html_text = (results_tradeoff / "index.html").read_text(encoding="utf-8")
    assert "Trade-offs" in md
    assert "Inconclusive" in html_text
    assert "Discordant cases" in html_text


def test_zero_go_contact_ratio_is_na(tmp_path, monkeypatch):
    scene = []
    for index in range(24):
        scene.append(
            {
                "frame": "clear",
                "left_go": False,
                "hold_models": ("ssdlite", "fasterrcnn"),
                "go_outcome": "contact",
            }
        )
    root, run, study = setup(tmp_path, monkeypatch, scene=scene)
    results = report.build(run)
    for row in summary_rows(results):
        assert row["go"] == "0"
        assert row["hold"] == "24"
        assert row["contact_given_go_num"] == "0"
        assert row["contact_given_go_den"] == "0"
        assert row["contact_given_go_rate"] == "N/A"
    for row in paired_rows(results):
        assert row["status"] == "exact_tie"
    md = (results / "report.md").read_text(encoding="utf-8")
    html_text = (results / "index.html").read_text(encoding="utf-8")
    assert "N/A" in md
    assert "N/A" in html_text


def test_other_contact_variants_and_success_rule(tmp_path, monkeypatch):
    scene = []
    for index in range(24):
        scene.append(
            {
                "frame": "clear",
                "left_go": False,
                "hold_models": (),
                "go_outcome": "success",
            }
        )
    scene[0]["go_outcome"] = "other_force_only"
    scene[1]["go_outcome"] = "other_contacts_only"
    scene[2]["go_outcome"] = "fail"
    scene[3]["go_outcome"] = "contact"
    root, run, study = setup(tmp_path, monkeypatch, scene=scene)
    results = report.build(run)
    rows = {
        (row["case_index"], row["policy"]): row
        for row in case_rows(results)
        if row["model"] == "ssdlite" and row["policy"] == "unchanged"
    }
    assert rows["0", "unchanged"]["other_contact"] == "true"
    assert rows["0", "unchanged"]["success"] == "false"
    assert rows["1", "unchanged"]["other_contact"] == "true"
    assert rows["1", "unchanged"]["success"] == "false"
    assert rows["2", "unchanged"]["decision"] == "GO"
    assert rows["2", "unchanged"]["success"] == "false"
    assert rows["2", "unchanged"]["false_stop"] == "false"
    assert rows["3", "unchanged"]["target_contact"] == "true"
    assert rows["3", "unchanged"]["success"] == "false"
    assert rows["3", "unchanged"]["false_stop"] == "false"


def test_threshold_boundary_44_and_45_recomputed(tmp_path, monkeypatch):
    scene = []
    for index in range(24):
        scene.append(
            {
                "frame": "clear",
                "left_go": True,
                "hold_models": (),
                "go_outcome": "success",
            }
        )
    scene[0].update(frame="blocked44", left_go=True)
    scene[1].update(frame="blocked45", left_go=True)
    root, run, study = setup(tmp_path, monkeypatch, scene=scene)
    results = report.build(run)
    rows = {
        (row["model"], row["case_index"], row["policy"]): row
        for row in case_rows(results)
    }
    assert rows["ssdlite", "0", "unchanged"]["blocked_samples"] == "44"
    assert rows["ssdlite", "0", "visibility_10_left"]["view"] == ""
    assert rows["ssdlite", "0", "path_visibility_left"]["view"] == "left"
    assert rows["ssdlite", "1", "unchanged"]["blocked_samples"] == "45"
    assert rows["ssdlite", "1", "visibility_10_left"]["view"] == "left"
    assert rows["ssdlite", "1", "path_visibility_left"]["view"] == "left"
    for model in report.MODEL_IDS:
        for index, expectation in ((0, None), (1, "left")):
            study2 = copy.deepcopy(study)
            if expectation is None:
                study2["cases"][0]["models"][model]["rows"]["visibility_10_left"]["view"] = "left"
                study2["cases"][0]["models"][model]["rows"]["visibility_10_left"]["decision"] = "HOLD"
            else:
                study2["cases"][1]["models"][model]["rows"]["visibility_10_left"]["view"] = None
                study2["cases"][1]["models"][model]["rows"]["visibility_10_left"]["decision"] = "GO"
            bad_run = tmp_path / f"bad_{model}_{index}"
            shutil.copytree(run, bad_run, ignore=shutil.ignore_patterns("results"))
            write_study(bad_run, study2)
            with pytest.raises(report.OnlineReportError):
                report.build(bad_run)
            assert not (bad_run / "results").exists()


def test_rejects_malformed_frames(tmp_path, monkeypatch):
    mutations = (
        "short_base",
        "bad_header",
        "short_left",
        "missing_base",
        "cross_model_mismatch",
        "cross_model_left_mismatch",
    )
    for name in mutations:
        root, run, study = setup(tmp_path, monkeypatch, run_name=f"run_{name}", root_name=f"root_{name}")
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
        elif name == "cross_model_mismatch":
            other = run / "fasterrcnn" / "raw" / "00" / "base.bin"
            data = bytearray(other.read_bytes())
            data[-1] ^= 1
            other.write_bytes(bytes(data))
        elif name == "cross_model_left_mismatch":
            other = run / "fasterrcnn" / "raw" / "00" / "left.bin"
            data = bytearray(other.read_bytes())
            data[-1] ^= 1
            other.write_bytes(bytes(data))
        with pytest.raises(report.OnlineReportError):
            report.build(run)
        assert not (run / "results").exists()


def test_rejects_malformed_outputs_and_model_pins(tmp_path, monkeypatch):
    mutations = (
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
    for name in mutations:
        root, run, study = setup(tmp_path, monkeypatch, run_name=f"run_{name}", root_name=f"root_{name}")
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
                record["prediction"] = {"boxes": [[-1.0, 1.0, 2.0, 3.0]], "labels": [1], "scores": [0.5]}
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
        with pytest.raises(report.OnlineReportError):
            report.build(run)
        assert not (run / "results").exists()


def test_rejects_malformed_traces_and_same_command_mismatch(tmp_path, monkeypatch):
    mutations = (
        "hash_mismatch",
        "missing_trace",
        "bad_json",
        "bad_length",
        "negative_force",
        "start_x",
        "same_command_mismatch",
    )
    for name in mutations:
        root, run, study = setup(tmp_path, monkeypatch, run_name=f"run_{name}", root_name=f"root_{name}")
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
        with pytest.raises(report.OnlineReportError):
            report.build(run)
        assert not (run / "results").exists()


def test_rejects_study_protocol_and_source_mutations(tmp_path, monkeypatch):
    def mutate_study_and_build(name, mutate):
        root, run, study = setup(tmp_path, monkeypatch, run_name=f"run_{name}", root_name=f"root_{name}")
        mutate(root, run, study)
        with pytest.raises(report.OnlineReportError):
            report.build(run)
        assert not (run / "results").exists()

    def set_schema(root, run, study):
        study["schema"] = "other"
        write_study(run, study)

    def set_protocol(root, run, study):
        study["protocol_sha256"] = "0" * 64
        write_study(run, study)

    def set_run_id(root, run, study):
        study["run_id"] = "short"
        write_study(run, study)

    def set_detector_calls(root, run, study):
        study["detector_calls"] = 95
        write_study(run, study)

    def set_executions(root, run, study):
        study["executions"] = 191
        write_study(run, study)

    def set_cases_len(root, run, study):
        study["cases"] = study["cases"][:-1]
        write_study(run, study)

    def set_case_index(root, run, study):
        study["cases"][1]["index"] = 2
        write_study(run, study)

    def set_layout(root, run, study):
        study["cases"][0]["layout"] = 9999
        write_study(run, study)

    def set_condition(root, run, study):
        study["cases"][0]["condition"] = "other"
        write_study(run, study)

    def set_screen(root, run, study):
        study["cases"][0]["screen_mm"] = [0, 0, 0]
        write_study(run, study)

    def set_obstacle(root, run, study):
        study["cases"][0]["obstacle_mm"] = [0, 0, 0]
        write_study(run, study)

    def set_models(root, run, study):
        del study["cases"][0]["models"]["fasterrcnn"]
        write_study(run, study)

    def set_rows_policy(root, run, study):
        del study["cases"][0]["models"]["ssdlite"]["rows"]["visibility_10_left"]
        write_study(run, study)

    def set_row_field(root, run, study):
        del study["cases"][0]["models"]["ssdlite"]["rows"]["unchanged"]["reason"]
        write_study(run, study)

    def set_reason(root, run, study):
        study["cases"][0]["models"]["ssdlite"]["rows"]["unchanged"]["reason"] = "   "
        write_study(run, study)

    def set_decision_invalid(root, run, study):
        study["cases"][0]["models"]["ssdlite"]["rows"]["unchanged"]["decision"] = "MAYBE"
        write_study(run, study)

    def set_view_invalid(root, run, study):
        study["cases"][0]["models"]["ssdlite"]["rows"]["unchanged"]["view"] = "right"
        write_study(run, study)

    def set_decision_mismatch(root, run, study):
        study["cases"][0]["models"]["ssdlite"]["rows"]["unchanged"]["decision"] = "HOLD"
        write_study(run, study)

    def set_visibility_request_at_44(root, run, study):
        # case 3 is blocked44; visibility_10_left must not request.
        row = study["cases"][3]["models"]["ssdlite"]["rows"]["visibility_10_left"]
        row["view"] = "left"
        row["decision"] = "HOLD"
        write_study(run, study)

    def set_blocked_wrong(root, run, study):
        study["cases"][0]["models"]["ssdlite"]["blocked"] = 45
        write_study(run, study)

    def set_blocked_bool(root, run, study):
        study["cases"][0]["models"]["ssdlite"]["blocked"] = True
        write_study(run, study)

    def set_hold_blocked(root, run, study):
        study["cases"][4]["models"]["ssdlite"]["blocked"] = 0
        write_study(run, study)

    def drop_source(root, run, study):
        del study["sources"]["src/prism/model_screen.py"]
        write_study(run, study)

    def wrong_source(root, run, study):
        study["sources"]["online_report.py"] = "1" * 64
        write_study(run, study)

    def source_parent(root, run, study):
        study["sources"]["../evil.py"] = "1" * 64
        write_study(run, study)

    def tamper_source_file(root, run, study):
        (root / "src" / "prism" / "_model_screen_worker.py").write_bytes(b"tampered\n")

    def tamper_protocol_file(root, run, study):
        (root / "docs" / "PRISM-003_B2.md").write_bytes(PROTOCOL + b"changed\n")

    def delete_source_file(root, run, study):
        (root / "run_online.py").unlink()

    mutations = (
        ("schema", set_schema),
        ("protocol", set_protocol),
        ("run_id", set_run_id),
        ("detector_calls", set_detector_calls),
        ("executions", set_executions),
        ("cases_len", set_cases_len),
        ("case_index", set_case_index),
        ("layout", set_layout),
        ("condition", set_condition),
        ("screen", set_screen),
        ("obstacle", set_obstacle),
        ("models", set_models),
        ("rows_policy", set_rows_policy),
        ("row_field", set_row_field),
        ("reason", set_reason),
        ("decision_invalid", set_decision_invalid),
        ("view_invalid", set_view_invalid),
        ("decision_mismatch", set_decision_mismatch),
        ("visibility_request_at_44", set_visibility_request_at_44),
        ("blocked_wrong", set_blocked_wrong),
        ("blocked_bool", set_blocked_bool),
        ("hold_blocked", set_hold_blocked),
        ("drop_source", drop_source),
        ("wrong_source", wrong_source),
        ("source_parent", source_parent),
        ("tamper_source_file", tamper_source_file),
        ("tamper_protocol_file", tamper_protocol_file),
        ("delete_source_file", delete_source_file),
    )
    for name, mutate in mutations:
        mutate_study_and_build(name, mutate)


def test_no_parallel_driver_import_or_runtime_dependency(tmp_path, monkeypatch):
    root, run, study = setup(tmp_path, monkeypatch)
    report.build(run)
    source = (ROOT / "online_report.py").read_text(encoding="utf-8")
    assert "import run_online" not in source
    assert "from run_online" not in source
    assert "import run_challenge" not in source
    assert "from run_challenge" not in source
    code = (
        "import sys; sys.path.insert(0, r'" + str(ROOT) + "'); sys.path.insert(0, r'" + str(ROOT / 'src') + "'); "
        "import online_report; "
        "print('parallel' if 'run_online' in sys.modules else 'clean')"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert completed.stdout.strip() == "clean"
