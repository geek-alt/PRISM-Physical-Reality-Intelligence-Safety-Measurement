"""Synthetic-only tests for the PRISM-TASK-0063 offline D2 paired exporter."""

import copy
import csv
import hashlib
import io
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import challenge_report as report

PROTOCOL = b"# Synthetic D2 protocol\n\nSynthetic test fixture only.\n"
DRIVER = b"# synthetic run_challenge.py stand-in\n"
STUDY_DRIVER = b"# synthetic run_study.py stand-in\n"
FRAME_PAYLOAD = b"PRISM-RGB1\n" + bytes(307200)
assert len(FRAME_PAYLOAD) == 307211
_TEMPLATE = None


@pytest.fixture(scope="module", autouse=True)
def _pristine_fixture(tmp_path_factory):
    global _TEMPLATE
    base = tmp_path_factory.mktemp("pristine")
    _TEMPLATE = write_fixture(base)
    yield


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def expected_cases():
    cases = []
    for sign_index, sign in enumerate((1, -1)):
        for magnitude_index, magnitude in enumerate((195, 240, 270, 305)):
            layout = 6201 + sign_index * 4 + magnitude_index
            for condition in ("on_route", "off_route", "absent"):
                screen = [sign * magnitude, -240, 120]
                obstacle = (
                    None
                    if condition == "absent"
                    else [sign * 125, 0 if condition == "on_route" else 140, 65]
                )
                cases.append(
                    {
                        "index": len(cases),
                        "layout": layout,
                        "sign": sign,
                        "magnitude_mm": magnitude,
                        "condition": condition,
                        "screen_mm": screen,
                        "obstacle_mm": obstacle,
                    }
                )
    assert len(cases) == 24
    return cases


def default_specs():
    specs = {}
    for index in range(24):
        on_route = index % 3 == 0
        specs["unchanged", index] = dict(
            decision="GO", view=None, contact=on_route, goal=not on_route, other=False
        )
        specs["guard", index] = dict(
            decision="HOLD" if on_route else "GO",
            view=("right" if index == 0 else "left") if on_route else None,
            contact=False,
            goal=not on_route,
            other=False,
        )
        specs["path_visibility_left", index] = dict(
            decision="HOLD" if on_route else "GO",
            view="left" if on_route else None,
            contact=False,
            goal=not on_route,
            other=False,
        )
        specs["conflict_left", index] = dict(
            decision="HOLD" if on_route else "GO",
            view="left" if on_route else None,
            contact=False,
            goal=not on_route,
            other=False,
        )
        specs["fixed_left", index] = dict(
            decision="HOLD" if on_route else "GO",
            view="left",
            contact=False,
            goal=not on_route,
            other=False,
        )
        specs["hold", index] = dict(
            decision="HOLD", view=None, contact=False, goal=False, other=False
        )
    return specs


def base_hold_specs():
    specs = default_specs()
    for index in (2, 9):
        for policy in report.POLICIES:
            specs[policy, index] = dict(
                decision="HOLD", view=None, contact=False, goal=False, other=False
            )
    return specs


def make_trace(spec):
    decision = spec["decision"]
    contact = bool(spec.get("contact", False))
    other = bool(spec.get("other", False))
    if "final_x" in spec:
        final_x = float(spec["final_x"])
    elif decision == "GO":
        final_x = 0.22 if spec.get("goal", True) else -0.10
    else:
        final_x = -0.22
    x_m = [-0.22] * 1501
    x_m[-1] = final_x
    normal = [0.0] * 1500
    if contact:
        normal[500] = float(spec.get("peak", 12.5))
    other_n = [0.0] * 1500
    other_contacts = []
    if spec.get("other_force_only"):
        other_n[600] = 0.5
    elif spec.get("other_contacts_only"):
        other_contacts = [[600, 1, 2]]
    elif other:
        other_n[600] = 3.25
        other_contacts = [[600, 1, 2]]
    return {
        "x_m": x_m,
        "normal_n": normal,
        "other_normal_n": other_n,
        "other_contacts": other_contacts,
    }


def write_fixture(tmp_path, specs=None, *, root_name="root", run_name="run"):
    if specs is None and _TEMPLATE is not None:
        template_root, template_run, _ = _TEMPLATE
        root = tmp_path / root_name
        run = tmp_path / run_name
        shutil.copytree(template_root, root)
        shutil.copytree(template_run, run)
        return root, run, json.loads((run / "study.json").read_text(encoding="utf-8"))
    specs = default_specs() if specs is None else specs
    root = tmp_path / root_name
    run = tmp_path / run_name
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / "docs/PRISM-003_D2.md").write_bytes(PROTOCOL)
    (root / "run_challenge.py").write_bytes(DRIVER)
    (root / "run_study.py").write_bytes(STUDY_DRIVER)
    cases = expected_cases()
    rows_cases = []
    for expected in cases:
        index = expected["index"]
        case_dir = run / "raw" / f"{index:02d}"
        case_dir.mkdir(parents=True, exist_ok=True)
        for view in ("base", "left", "right"):
            (case_dir / f"{view}.bin").write_bytes(FRAME_PAYLOAD)
        rows = {}
        for policy in report.POLICIES:
            spec = specs[policy, index]
            trace = make_trace(spec)
            data = json.dumps(trace, separators=(",", ":"), allow_nan=False).encode("utf-8")
            policy_dir = case_dir / policy
            policy_dir.mkdir(parents=True, exist_ok=True)
            (policy_dir / "trace.json").write_bytes(data)
            rows[policy] = {
                "decision": spec["decision"],
                "view": spec["view"],
                "trace_sha256": sha256(data),
            }
        rows_cases.append(
            {
                "index": index,
                "layout": expected["layout"],
                "condition": expected["condition"],
                "screen_mm": expected["screen_mm"],
                "obstacle_mm": expected["obstacle_mm"],
                "rows": rows,
            }
        )
    study = {
        "schema": "prism-d2-v1",
        "run_id": "0123456789abcdef0123456789abcdef",
        "started_utc": "2026-12-17T10:00:00Z",
        "finished_utc": "2026-12-17T10:05:00Z",
        "protocol_sha256": sha256(PROTOCOL),
        "sources": {
            "run_challenge.py": sha256(DRIVER),
            "run_study.py": sha256(STUDY_DRIVER),
            "docs/PRISM-003_D2.md": sha256(PROTOCOL),
        },
        "versions": {"python": "3.12.10", "mujoco": "3.3.7", "numpy": "2.2.6"},
        "detector_calls": 72,
        "cases": rows_cases,
    }
    (run / "study.json").write_text(json.dumps(study, indent=2), encoding="utf-8")
    return root, run, study


def wire(monkeypatch, root):
    monkeypatch.setattr(report, "ROOT", root)


def rows_from_csv(data: bytes):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def summary_by_policy(destination):
    text = (destination / "summary.csv").read_text(encoding="utf-8")
    return {row["policy"]: row for row in csv.DictReader(io.StringIO(text))}


def paired_by_contrast(destination):
    text = (destination / "paired.csv").read_text(encoding="utf-8")
    return {row["contrast"]: row for row in csv.DictReader(io.StringIO(text))}


def test_geometry_contract_constants():
    assert report.SCHEMA == "prism-d2-v1"
    assert report.DETECTOR_CALLS == 72
    assert report.POLICIES == (
        "unchanged",
        "guard",
        "path_visibility_left",
        "conflict_left",
        "fixed_left",
        "hold",
    )
    assert [case["layout"] for case in report.FROZEN_CASES[::3]] == [
        6201, 6202, 6203, 6204, 6205, 6206, 6207, 6208,
    ]
    expected = expected_cases()
    assert len(report.FROZEN_CASES) == 24
    for actual, want in zip(report.FROZEN_CASES, expected):
        assert actual == want


def test_build_valid_export_and_counts(tmp_path, monkeypatch):
    root, run, study = write_fixture(tmp_path)
    wire(monkeypatch, root)
    clean_run = tmp_path / "clean_build_run"
    shutil.copytree(run, clean_run)
    probe = (
        "import sys\n"
        "from pathlib import Path\n"
        "repo_root, fixture_root, run_dir = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "sys.path.insert(0, repo_root)\n"
        "import challenge_report\n"
        "assert 'run_challenge' not in sys.modules\n"
        "assert 'run_study' not in sys.modules\n"
        "challenge_report.ROOT = Path(fixture_root)\n"
        "out = challenge_report.build(Path(run_dir))\n"
        "assert 'run_challenge' not in sys.modules\n"
        "assert 'run_study' not in sys.modules\n"
        "assert out.name == 'results'\n"
        "assert (out / 'paired.csv').is_file()\n"
    )
    probe_proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(ROOT), str(root), str(clean_run)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert probe_proc.returncode == 0, probe_proc.stderr
    assert probe_proc.stdout == ""
    destination = report.build(run)
    assert destination == run / "results"
    expected_files = set(report.CONTENT_FILES) | {"SHA256SUMS", "PRISM-D2.zip"}
    assert {p.name for p in destination.iterdir()} == expected_files
    assert (destination / "protocol.md").read_bytes() == PROTOCOL
    assert (destination / "study.json").read_bytes() == (run / "study.json").read_bytes()

    summary = summary_by_policy(destination)
    assert list(summary) == list(report.POLICIES)
    assert summary["unchanged"]["go"] == "24"
    assert summary["unchanged"]["target_contacts"] == "8"
    assert summary["unchanged"]["successes"] == "16"
    assert summary["unchanged"]["contact_given_go_num"] == "8"
    assert summary["unchanged"]["contact_given_go_den"] == "24"
    assert summary["unchanged"]["contact_given_go_rate"] == "0.3333"
    assert summary["unchanged"]["false_stops"] == "0"
    assert summary["unchanged"]["false_stops_den"] == "16"
    assert summary["unchanged"]["extra_requests"] == "0"
    assert summary["unchanged"]["max_peak_target_force_n"] == "12.5"
    assert summary["guard"]["go"] == "16"
    assert summary["guard"]["hold"] == "8"
    assert summary["guard"]["target_contacts"] == "0"
    assert summary["guard"]["successes"] == "16"
    assert summary["guard"]["extra_requests"] == "8"
    assert summary["guard"]["left_requests"] == "7"
    assert summary["guard"]["right_requests"] == "1"
    assert summary["guard"]["false_stops"] == "0"
    assert summary["path_visibility_left"]["extra_requests"] == "8"
    assert summary["path_visibility_left"]["left_requests"] == "8"
    assert summary["path_visibility_left"]["right_requests"] == "0"
    assert summary["conflict_left"]["go"] == summary["path_visibility_left"]["go"]
    assert summary["conflict_left"]["extra_requests"] == "8"
    assert summary["fixed_left"]["extra_requests"] == "24"
    assert summary["fixed_left"]["left_requests"] == "24"
    assert summary["hold"]["go"] == "0"
    assert summary["hold"]["hold"] == "24"
    assert summary["hold"]["false_stops"] == "16"
    assert summary["hold"]["false_stops_den"] == "16"
    assert summary["hold"]["contact_given_go_rate"] == "N/A"
    assert summary["hold"]["contact_given_go_num"] == "0"
    assert summary["hold"]["contact_given_go_den"] == "0"
    assert summary["hold"]["extra_requests"] == "0"

    cases = rows_from_csv((destination / "cases.csv").read_bytes())
    assert len(cases) == 144
    assert [row["policy"] for row in cases[:6]] == list(report.POLICIES)
    first = cases[0]
    assert first["case_index"] == "0"
    assert first["layout"] == "6201"
    assert first["sign"] == "1"
    assert first["magnitude_mm"] == "195"
    assert first["condition"] == "on_route"
    assert first["screen_mm"] == "[195,-240,120]"
    assert first["obstacle_mm"] == "[125,0,65]"
    assert first["decision"] == "GO"
    assert first["view"] == ""
    assert first["extra_request"] == "false"
    assert first["target_contact"] == "true"
    assert first["peak_target_normal_n"] == "12.5"
    assert first["success"] == "false"
    assert first["false_stop"] == "false"
    assert first["first_force_index"] == "500"
    assert first["first_force_time_s"] == "1.0"
    assert (
        first["trace_sha256"]
        == study["cases"][0]["rows"]["unchanged"]["trace_sha256"]
    )
    hold_row = next(
        row for row in cases if row["policy"] == "hold" and row["case_index"] == "2"
    )
    assert hold_row["condition"] == "absent"
    assert hold_row["obstacle_mm"] == "null"
    assert hold_row["decision"] == "HOLD"
    assert hold_row["view"] == ""
    assert hold_row["false_stop"] == "true"
    assert hold_row["final_x_m"] == "-0.22"
    guard_row = next(
        row for row in cases if row["policy"] == "guard" and row["case_index"] == "0"
    )
    assert guard_row["view"] == "right"
    assert guard_row["extra_request"] == "true"

    paired = paired_by_contrast(destination)
    assert list(paired) == ["primary", "full_system"]
    primary = paired["primary"]
    assert primary["a_policy"] == "conflict_left"
    assert primary["b_policy"] == "path_visibility_left"
    assert primary["requests_a"] == "8"
    assert primary["requests_b"] == "8"
    assert primary["requests_both"] == "8"
    assert primary["requests_neither"] == "16"
    assert primary["requests_a_only"] == "0"
    assert primary["requests_b_only"] == "0"
    assert primary["requests_saved"] == "0"
    assert primary["requests_added"] == "0"
    assert primary["decision_discordant"] == "0"
    assert primary["target_contact_discordant"] == "0"
    assert primary["contacts_added"] == "0"
    assert primary["contacts_avoided"] == "0"
    assert primary["successes_gained"] == "0"
    assert primary["successes_lost"] == "0"
    assert primary["discordant_cases"] == "[]"
    assert primary["discordant_clusters"] == "[]"
    assert primary["tie"] == "true"
    assert primary["criterion_met"] == "false"
    assert primary["criterion_status"] == "tie"
    assert json.loads(primary["failed_conditions"]) == ["aggregate_improvement"]
    full = paired["full_system"]
    assert full["a_policy"] == "guard"
    assert full["b_policy"] == "path_visibility_left"
    assert full["requests_both_same_side"] == "7"
    assert full["requests_both_different_side"] == "1"
    assert json.loads(full["request_side_discordant_cases"]) == ["#00 6201 on_route"]
    assert json.loads(full["discordant_cases"]) == ["#00 6201 on_route"]
    assert json.loads(full["discordant_clusters"]) == ["6201 (x=+195 mm)"]
    assert full["tie"] == "false"
    assert full["criterion_met"] == "false"
    assert full["criterion_status"] == "failed"
    assert json.loads(full["failed_conditions"]) == ["aggregate_improvement"]
    assert full["physical_outcomes_improved"] == "false"
    assert full["physical_outcomes_worsened"] == "false"
    assert full["fewer_requests_only"] == "false"

    html_text = (destination / "index.html").read_text(encoding="utf-8")
    assert "Policy comparison" in html_text
    assert "N/A" in html_text
    assert "Exploratory simulation" in html_text
    assert 'name="viewport"' in html_text
    assert html_text.count('<details class="case">') == 24
    assert html_text.count('<table class="compare-table">') == 1
    assert 'href="paired.csv"' in html_text
    assert "72 actual detector calls" in html_text
    assert "Tie: equal results, no demonstrated advantage." in html_text
    assert html_text.find("Primary &#8212; Conflict") < html_text.find("Policy comparison")
    assert "Full-system" in html_text
    report_text = (destination / "report.md").read_text(encoding="utf-8")
    assert "## Key paired finding" in report_text
    assert "### Conflict (left) vs Path visibility (left)" in report_text
    assert "Always HOLD" in report_text
    assert "N/A" in report_text
    assert "## Limitations" in report_text
    assert "Primary (Conflict (left) vs Path visibility (left)" in report_text


def test_zip_and_checksum_consistency_portable(tmp_path, monkeypatch):
    root, run, _ = write_fixture(tmp_path)
    wire(monkeypatch, root)
    destination = report.build(run)
    files = {path.name: path.read_bytes() for path in destination.iterdir()}
    sums = files["SHA256SUMS"].decode("utf-8").splitlines()
    assert len(sums) == len(report.CONTENT_FILES)
    parsed = {}
    for line in sums:
        digest, name = line.split("  ", 1)
        parsed[name] = digest
    assert list(parsed) == sorted(report.CONTENT_FILES)
    assert "paired.csv" in parsed
    for name, digest in parsed.items():
        assert sha256(files[name]) == digest
    with zipfile.ZipFile(io.BytesIO(files["PRISM-D2.zip"])) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        assert names == sorted((*report.CONTENT_FILES, "SHA256SUMS"))
        assert "PRISM-D2.zip" not in names
        for name in names:
            assert archive.read(name) == files[name]
            info = archive.getinfo(name)
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert info.compress_type == zipfile.ZIP_DEFLATED
    hidden = str(tmp_path).encode("utf-8")
    for name, data in files.items():
        assert hidden not in data
    html_text = files["index.html"].decode("utf-8")
    assert "<script" not in html_text.lower()
    assert "<link" not in html_text.lower()
    assert "src=" not in html_text.lower()
    assert "@import" not in html_text.lower()
    assert "url(" not in html_text.lower()
    assert "http://" not in html_text.replace('xmlns="http://www.w3.org/2000/svg"', "")
    for href in (
        "report.md", "summary.csv", "cases.csv", "paired.csv", "protocol.md",
        "study.json", "comparison.svg", "SHA256SUMS",
    ):
        assert f'href="{href}"' in html_text
        assert (destination / href).is_file()
    svg_text = files["comparison.svg"].decode("utf-8")
    svg = ET.fromstring(svg_text)
    assert svg.tag.endswith("svg")
    assert "Exploratory development simulation" in svg_text
    assert "<script" not in svg_text.lower()
    assert "href=" not in svg_text.lower()
    assert "Exploratory development simulation" in files["report.md"].decode("utf-8")


def test_deterministic_rebuild_and_no_overwrite(tmp_path, monkeypatch):
    root, run, _ = write_fixture(tmp_path)
    wire(monkeypatch, root)
    first = report.build(run)
    first_files = {p.name: p.read_bytes() for p in first.iterdir()}
    run2 = tmp_path / "run2"
    shutil.copytree(run, run2, ignore=shutil.ignore_patterns("results"))
    second = report.build(run2)
    second_files = {p.name: p.read_bytes() for p in second.iterdir()}
    assert first_files == second_files
    marker = first / "case-note.txt"
    marker.write_text("keep me", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in first.iterdir()}
    with pytest.raises(report.ChallengeReportError, match="results already exists"):
        report.build(run)
    after = {p.name: p.read_bytes() for p in first.iterdir()}
    assert before == after
    assert marker.read_text(encoding="utf-8") == "keep me"


def test_zip_written_last_exclusive(tmp_path, monkeypatch):
    root, run, _ = write_fixture(tmp_path)
    wire(monkeypatch, root)
    opened = []
    original_open = Path.open

    def tracking_open(self, mode="r", *args, **kwargs):
        if mode == "xb":
            opened.append(self.name)
        return original_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracking_open)
    destination = report.build(run)
    assert opened == [*sorted(report.CONTENT_FILES), "SHA256SUMS", "PRISM-D2.zip"]
    assert opened[-1] == "PRISM-D2.zip"
    assert (destination / "PRISM-D2.zip").is_file()


def test_edge_metrics_from_traces(tmp_path, monkeypatch):
    root, run, _ = write_fixture(tmp_path)
    overrides = {
        0: dict(decision="GO", view=None, final_x=0.2215, contact=False, other=False),
        1: dict(decision="GO", view=None, final_x=0.22, contact=True, peak=1e-6, other=False),
        2: dict(decision="HOLD", view="left", contact=False, other=False),
        3: dict(decision="GO", view=None, final_x=0.217999, contact=False, other=False),
        4: dict(decision="HOLD", view=None, contact=False, other=False),
        6: dict(decision="HOLD", view=None, contact=False, other=False),
        7: dict(decision="GO", view="left", final_x=0.22, contact=True, peak=1.1e-6, other=False),
        8: dict(decision="GO", view=None, final_x=0.22, contact=False, other=False, other_force_only=True),
        14: dict(decision="GO", view=None, final_x=0.22, contact=False, other=False, other_contacts_only=True),
    }
    study = json.loads((run / "study.json").read_text(encoding="utf-8"))
    for index, spec in overrides.items():
        trace = make_trace(spec)
        data = json.dumps(trace, separators=(",", ":"), allow_nan=False).encode("utf-8")
        (run / "raw" / f"{index:02d}" / "conflict_left" / "trace.json").write_bytes(data)
        study["cases"][index]["rows"]["conflict_left"] = {
            "decision": spec["decision"],
            "view": spec["view"],
            "trace_sha256": sha256(data),
        }
    (run / "study.json").write_text(json.dumps(study), encoding="utf-8")
    wire(monkeypatch, root)
    destination = report.build(run)
    cases = {
        int(row["case_index"]): row
        for row in rows_from_csv((destination / "cases.csv").read_bytes())
        if row["policy"] == "conflict_left"
    }
    assert cases[0]["decision"] == "GO" and cases[0]["success"] == "true"
    assert cases[0]["final_x_m"] == "0.2215"
    assert cases[1]["target_contact"] == "false" and cases[1]["success"] == "true"
    assert cases[1]["peak_target_normal_n"] == "1e-06"
    assert cases[2]["decision"] == "HOLD" and cases[2]["false_stop"] == "true"
    assert cases[3]["success"] == "false" and cases[3]["target_contact"] == "false"
    assert cases[4]["false_stop"] == "true"
    assert cases[6]["decision"] == "HOLD" and cases[6]["false_stop"] == "false"
    assert cases[7]["target_contact"] == "true" and cases[7]["success"] == "false"
    assert cases[8]["other_contact"] == "true" and cases[8]["success"] == "false"
    assert cases[8]["other_contact_count"] == "0"
    assert cases[8]["peak_other_normal_n"] == "0.5"
    assert cases[14]["other_contact"] == "true" and cases[14]["success"] == "false"
    assert cases[14]["other_contact_count"] == "1"
    summary = summary_by_policy(destination)["conflict_left"]
    assert summary["target_contacts"] == "1"
    assert summary["other_contacts"] == "2"
    assert summary["false_stops"] == "2"
    assert summary["go"] == "16"
    assert summary["contact_given_go_num"] == "1"
    assert summary["contact_given_go_den"] == "16"


def test_savings_met_fewer_requests_only(tmp_path, monkeypatch):
    specs = default_specs()
    for index in range(24):
        if index % 3 == 0:
            specs["conflict_left", index] = dict(
                decision="HOLD", view=None, contact=False, goal=False, other=False
            )
    root, run, _ = write_fixture(
        tmp_path, specs, root_name="root_save", run_name="run_save"
    )
    wire(monkeypatch, root)
    destination = report.build(run)
    primary = paired_by_contrast(destination)["primary"]
    assert primary["requests_a"] == "0"
    assert primary["requests_b"] == "8"
    assert primary["requests_a_only"] == "0"
    assert primary["requests_b_only"] == "8"
    assert primary["requests_both"] == "0"
    assert primary["requests_neither"] == "16"
    assert primary["requests_saved"] == "8"
    assert primary["requests_added"] == "0"
    assert primary["contacts_avoided"] == "0"
    assert primary["contacts_added"] == "0"
    assert primary["successes_gained"] == "0"
    assert primary["successes_lost"] == "0"
    assert primary["criterion_met"] == "true"
    assert primary["criterion_status"] == "met"
    assert json.loads(primary["failed_conditions"]) == []
    assert primary["criterion_no_request_increase"] == "true"
    assert primary["criterion_aggregate_improvement"] == "true"
    assert primary["physical_outcomes_improved"] == "false"
    assert primary["physical_outcomes_worsened"] == "false"
    assert primary["fewer_requests_only"] == "true"
    assert primary["tie"] == "false"
    html_text = (destination / "index.html").read_text(encoding="utf-8")
    assert "Predeclared development criterion met; further evaluation is required even on a win." in html_text
    assert "Only logical request count changes" in html_text
    report_text = (destination / "report.md").read_text(encoding="utf-8")
    assert "Only logical request count changes" in report_text


def test_gains_recovery_and_placement_clusters(tmp_path, monkeypatch):
    specs = default_specs()
    for index in range(24):
        if index % 3 == 0:
            specs["path_visibility_left", index] = dict(
                decision="GO", view="left", contact=True, goal=False, other=False
            )
            specs["conflict_left", index] = dict(
                decision="GO", view="left", contact=False, goal=True, other=False
            )
    root, run, _ = write_fixture(
        tmp_path, specs, root_name="root_gain", run_name="run_gain"
    )
    wire(monkeypatch, root)
    destination = report.build(run)
    primary = paired_by_contrast(destination)["primary"]
    assert primary["target_contacts_a"] == "0"
    assert primary["target_contacts_b"] == "8"
    assert primary["contacts_avoided"] == "8"
    assert primary["contacts_added"] == "0"
    assert primary["successes_a"] == "24"
    assert primary["successes_b"] == "16"
    assert primary["successes_gained"] == "8"
    assert primary["successes_lost"] == "0"
    assert primary["contacts_avoided_by_abstention"] == "0"
    assert primary["contacts_avoided_by_go_success"] == "8"
    assert primary["contacts_avoided_other"] == "0"
    assert primary["criterion_met"] == "true"
    assert primary["criterion_status"] == "met"
    assert json.loads(primary["failed_conditions"]) == []
    assert primary["physical_outcomes_improved"] == "true"
    assert primary["fewer_requests_only"] == "false"
    assert len(json.loads(primary["discordant_cases"])) == 8
    assert len(json.loads(primary["discordant_clusters"])) == 8
    assert "6208 (x=-305 mm)" in json.loads(primary["discordant_clusters"])
    html_text = (destination / "index.html").read_text(encoding="utf-8")
    assert "Physical outcomes change in favor of Conflict (left)" in html_text
    assert "GO reaching goal without contact: 8" in html_text


def test_abstention_not_recovery(tmp_path, monkeypatch):
    specs = default_specs()
    for index in range(24):
        if index % 3 == 0:
            specs["path_visibility_left", index] = dict(
                decision="GO", view="left", contact=True, goal=False, other=False
            )
    root, run, _ = write_fixture(
        tmp_path, specs, root_name="root_abs", run_name="run_abs"
    )
    wire(monkeypatch, root)
    destination = report.build(run)
    primary = paired_by_contrast(destination)["primary"]
    assert primary["target_contacts_a"] == "0"
    assert primary["target_contacts_b"] == "8"
    assert primary["contacts_avoided"] == "8"
    assert primary["contacts_avoided_by_abstention"] == "8"
    assert primary["contacts_avoided_by_go_success"] == "0"
    assert primary["decision_discordant"] == "8"
    assert primary["criterion_met"] == "true"
    assert primary["criterion_status"] == "met"
    assert primary["physical_outcomes_improved"] == "true"
    html_text = (destination / "index.html").read_text(encoding="utf-8")
    assert "HOLD abstention: 8" in html_text
    assert "HOLD is abstention, not recovery." in html_text
    report_text = (destination / "report.md").read_text(encoding="utf-8")
    assert "HOLD abstention: 8" in report_text


def test_harm_fails_all_criterion_components(tmp_path, monkeypatch):
    specs = default_specs()
    specs["conflict_left", 1] = dict(
        decision="GO", view="left", contact=True, goal=False, other=True
    )
    root, run, _ = write_fixture(
        tmp_path, specs, root_name="root_harm", run_name="run_harm"
    )
    wire(monkeypatch, root)
    destination = report.build(run)
    primary = paired_by_contrast(destination)["primary"]
    assert primary["contacts_added"] == "1"
    assert primary["contacts_avoided"] == "0"
    assert primary["successes_lost"] == "1"
    assert primary["successes_gained"] == "0"
    assert primary["other_contacts_added"] == "1"
    assert primary["requests_added"] == "1"
    assert primary["requests_saved"] == "0"
    assert primary["requests_a"] == "9"
    assert primary["requests_b"] == "8"
    assert json.loads(primary["contacts_added_cases"]) == ["#01 6201 off_route"]
    assert json.loads(primary["successes_lost_cases"]) == ["#01 6201 off_route"]
    assert json.loads(primary["request_added_cases"]) == ["#01 6201 off_route"]
    assert json.loads(primary["discordant_cases"]) == ["#01 6201 off_route"]
    assert json.loads(primary["discordant_clusters"]) == ["6201 (x=+195 mm)"]
    assert primary["tie"] == "false"
    assert primary["criterion_met"] == "false"
    assert primary["criterion_status"] == "failed"
    assert json.loads(primary["failed_conditions"]) == [
        "no_added_target_contacts",
        "no_lost_successes",
        "no_added_other_contacts",
        "no_request_increase",
        "aggregate_improvement",
    ]
    for key in (
        "criterion_no_added_target_contacts",
        "criterion_no_lost_successes",
        "criterion_no_added_other_contacts",
        "criterion_no_request_increase",
        "criterion_aggregate_improvement",
    ):
        assert primary[key] == "false"
    assert primary["physical_outcomes_improved"] == "false"
    assert primary["physical_outcomes_worsened"] == "true"
    assert primary["fewer_requests_only"] == "false"
    html_text = (destination / "index.html").read_text(encoding="utf-8")
    assert "Predeclared development criterion not met" in html_text
    assert "#01 6201 off_route" in html_text
    assert "6201 (x=+195 mm)" in html_text
    report_text = (destination / "report.md").read_text(encoding="utf-8")
    assert "no added target contact" in report_text
    assert "[fail] no lost success" in report_text


def test_request_total_uses_aggregate_not_per_case(tmp_path, monkeypatch):
    specs = default_specs()
    for index in (0, 3):
        specs["conflict_left", index] = dict(
            decision="HOLD", view=None, contact=False, goal=False, other=False
        )
    for index in (1, 4, 7):
        specs["conflict_left", index] = dict(
            decision="GO", view="left", contact=False, goal=True, other=False
        )
    root_a, run_a, _ = write_fixture(
        tmp_path, specs, root_name="root_req_a", run_name="run_req_a"
    )
    wire(monkeypatch, root_a)
    dest_a = report.build(run_a)
    primary_a = paired_by_contrast(dest_a)["primary"]
    assert primary_a["requests_a"] == "9"
    assert primary_a["requests_b"] == "8"
    assert primary_a["requests_saved"] == "2"
    assert primary_a["requests_added"] == "3"
    assert primary_a["criterion_no_request_increase"] == "false"
    assert primary_a["criterion_aggregate_improvement"] == "false"
    assert primary_a["criterion_status"] == "failed"
    assert json.loads(primary_a["failed_conditions"]) == [
        "no_request_increase",
        "aggregate_improvement",
    ]

    specs = default_specs()
    for index in (0, 3, 6):
        specs["conflict_left", index] = dict(
            decision="HOLD", view=None, contact=False, goal=False, other=False
        )
    for index in (1,):
        specs["conflict_left", index] = dict(
            decision="GO", view="left", contact=False, goal=True, other=False
        )
    root_b, run_b, _ = write_fixture(
        tmp_path, specs, root_name="root_req_b", run_name="run_req_b"
    )
    wire(monkeypatch, root_b)
    dest_b = report.build(run_b)
    primary_b = paired_by_contrast(dest_b)["primary"]
    assert primary_b["requests_a"] == "6"
    assert primary_b["requests_b"] == "8"
    assert primary_b["requests_saved"] == "3"
    assert primary_b["requests_added"] == "1"
    assert primary_b["criterion_no_request_increase"] == "true"
    assert primary_b["criterion_aggregate_improvement"] == "true"
    assert primary_b["criterion_met"] == "true"
    assert primary_b["fewer_requests_only"] == "true"


def test_zero_go_n_a_labels(tmp_path, monkeypatch):
    specs = {}
    for index in range(24):
        for policy in report.POLICIES:
            specs[policy, index] = dict(
                decision="HOLD", view=None, contact=False, goal=False, other=False
            )
    root, run, _ = write_fixture(
        tmp_path, specs, root_name="root_zero", run_name="run_zero"
    )
    wire(monkeypatch, root)
    destination = report.build(run)
    summary = summary_by_policy(destination)
    for policy in report.POLICIES:
        assert summary[policy]["go"] == "0"
        assert summary[policy]["hold"] == "24"
        assert summary[policy]["successes"] == "0"
        assert summary[policy]["contact_given_go_num"] == "0"
        assert summary[policy]["contact_given_go_den"] == "0"
        assert summary[policy]["contact_given_go_rate"] == "N/A"
        assert summary[policy]["false_stops"] == "16"
        assert summary[policy]["extra_requests"] == "0"
    paired = paired_by_contrast(destination)
    for contrast in paired.values():
        assert contrast["tie"] == "true"
        assert contrast["criterion_met"] == "false"
        assert contrast["criterion_status"] == "tie"
        assert json.loads(contrast["failed_conditions"]) == ["aggregate_improvement"]
    html_text = (destination / "index.html").read_text(encoding="utf-8")
    assert "N/A" in html_text
    report_text = (destination / "report.md").read_text(encoding="utf-8")
    assert "N/A" in report_text


def test_extra_metadata_paths_and_escaping(tmp_path, monkeypatch):
    root, run, _ = write_fixture(tmp_path)
    study = json.loads((run / "study.json").read_text(encoding="utf-8"))
    study["note"] = "<script>alert(1)</script>"
    study["cases"][0]["extra"] = {"label": "safe"}
    (run / "study.json").write_text(json.dumps(study), encoding="utf-8")
    wire(monkeypatch, root)
    destination = report.build(run)
    html_text = (destination / "index.html").read_text(encoding="utf-8")
    assert "<script>alert" not in html_text
    assert "<script" not in html_text.lower()
    study["note"] = "C:\\\\Users\\\\private\\\\run"
    (run / "study.json").write_text(json.dumps(study), encoding="utf-8")
    run2 = tmp_path / "run_abs"
    shutil.copytree(run, run2, ignore=shutil.ignore_patterns("results"))
    with pytest.raises(report.ChallengeReportError, match="absolute path"):
        report.build(run2)
    assert not (run2 / "results").exists()


def test_failed_marker_missing_study_protocol_and_run_paths(tmp_path, monkeypatch):
    root, run, _ = write_fixture(tmp_path)
    wire(monkeypatch, root)
    with pytest.raises(report.ChallengeReportError, match="does not exist"):
        report.build(tmp_path / "absent")
    file_path = tmp_path / "file.txt"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(report.ChallengeReportError, match="does not exist"):
        report.build(file_path)
    (run / "FAILED.txt").write_text("synthetic failure", encoding="utf-8")
    with pytest.raises(report.ChallengeReportError, match="FAILED"):
        report.build(run)
    assert not (run / "results").exists()
    assert (run / "FAILED.txt").read_text(encoding="utf-8") == "synthetic failure"
    (run / "FAILED.txt").unlink()
    (run / "study.json").unlink()
    with pytest.raises(report.ChallengeReportError, match="missing evidence"):
        report.build(run)
    assert not (run / "results").exists()
    root2, run2, _ = write_fixture(tmp_path, root_name="root_mp", run_name="run_mp")
    (root2 / "docs/PRISM-003_D2.md").unlink()
    wire(monkeypatch, root2)
    with pytest.raises(report.ChallengeReportError, match="missing protocol"):
        report.build(run2)


def test_base_hold_preserved_by_all_policies(tmp_path, monkeypatch):
    root, run, _ = write_fixture(tmp_path, base_hold_specs())
    wire(monkeypatch, root)
    destination = report.build(run)
    cases = rows_from_csv((destination / "cases.csv").read_bytes())
    for row in cases:
        if int(row["case_index"]) in (2, 9):
            assert row["decision"] == "HOLD"
            assert row["view"] == ""
    run2 = tmp_path / "run_base_hold_mutations"
    shutil.copytree(run, run2, ignore=shutil.ignore_patterns("results"))
    original = (run2 / "study.json").read_text(encoding="utf-8")
    view_for = {
        "guard": "left", "fixed_left": "left", "path_visibility_left": "left",
        "conflict_left": "left",
    }
    for policy in report.POLICIES:
        for kind in ("decision_go", "request_view"):
            if kind == "request_view" and policy not in view_for:
                continue
            data = json.loads(original)
            row = data["cases"][2]["rows"][policy]
            if kind == "decision_go":
                row["decision"] = "GO"
                if policy in view_for:
                    row["view"] = view_for[policy]
            else:
                row["decision"] = "HOLD"
                row["view"] = view_for[policy]
            (run2 / "study.json").write_text(json.dumps(data), encoding="utf-8")
            with pytest.raises(report.ChallengeReportError):
                report.build(run2)
            assert not (run2 / "results").exists(), (policy, kind)
    (run2 / "study.json").write_text(original, encoding="utf-8")


def _mutate_study(mutator):
    def apply(root, run):
        study = json.loads((run / "study.json").read_text(encoding="utf-8"))
        mutator(study, root, run)
        if (run / "study.json").exists():
            (run / "study.json").write_text(json.dumps(study), encoding="utf-8")
    return apply


def _mutate_trace(raw_transform):
    def apply(root, run):
        path = run / "raw" / "00" / "guard" / "trace.json"
        data = raw_transform(path.read_bytes())
        path.write_bytes(data)
    return apply


def _mutate_frame(action):
    def apply(root, run):
        path = run / "raw" / "00" / "left.bin"
        action(path)
    return apply


def _set_case_row(study, index, policy, **updates):
    study["cases"][index]["rows"][policy].update(updates)


def _replace_with_link(path: Path, target: Path):
    path.unlink()
    try:
        path.symlink_to(target)
    except OSError as exc:  # pragma: no cover - host privilege dependent
        pytest.skip(f"symlink unavailable on this host: {exc}")


def _edit_json(data, mutator):
    obj = json.loads(data)
    mutator(obj)
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8")


REJECTIONS = [
    ("schema", _mutate_study(lambda s, r, run: s.update(schema="prism-d1-v1"))),
    ("run_id", _mutate_study(lambda s, r, run: s.update(run_id="ABC"))),
    ("started", _mutate_study(lambda s, r, run: s.update(started_utc="not-a-date"))),
    ("time_order", _mutate_study(lambda s, r, run: s.update(finished_utc="2026-12-17T09:00:00Z"))),
    ("protocol_sha", _mutate_study(lambda s, r, run: s.update(protocol_sha256="0" * 64))),
    ("missing_run_challenge_source", _mutate_study(lambda s, r, run: s["sources"].pop("run_challenge.py"))),
    ("missing_run_study_source", _mutate_study(lambda s, r, run: s["sources"].pop("run_study.py"))),
    ("unsafe_source", _mutate_study(lambda s, r, run: s["sources"].update({"../evil.py": "0" * 64}))),
    ("source_hash", _mutate_study(lambda s, r, run: s["sources"].update({"run_challenge.py": "0" * 64}))),
    ("version", _mutate_study(lambda s, r, run: s["versions"].pop("mujoco"))),
    ("detector_calls", _mutate_study(lambda s, r, run: s.update(detector_calls=71))),
    ("detector_calls_float", _mutate_study(lambda s, r, run: s.update(detector_calls=72.0))),
    ("cases_type", _mutate_study(lambda s, r, run: s.update(cases={}))),
    ("case_count", _mutate_study(lambda s, r, run: s["cases"].pop())),
    ("case_order", _mutate_study(lambda s, r, run: s["cases"].insert(0, s["cases"].pop()))),
    ("case_index", _mutate_study(lambda s, r, run: s["cases"][3].update(index=4))),
    ("layout", _mutate_study(lambda s, r, run: s["cases"][0].update(layout=6202))),
    ("condition", _mutate_study(lambda s, r, run: s["cases"][0].update(condition="other"))),
    ("screen_mm", _mutate_study(lambda s, r, run: s["cases"][0].update(screen_mm=[196, -240, 120]))),
    ("screen_mm_float", _mutate_study(lambda s, r, run: s["cases"][0].update(screen_mm=[195.0, -240, 120]))),
    ("screen_mm_bool", _mutate_study(lambda s, r, run: s["cases"][0].update(screen_mm=[True, -240, 120]))),
    ("screen_mm_missing", _mutate_study(lambda s, r, run: s["cases"][0].pop("screen_mm"))),
    ("obstacle_on_route_y", _mutate_study(lambda s, r, run: s["cases"][0]["obstacle_mm"].__setitem__(1, 140))),
    ("obstacle_missing", _mutate_study(lambda s, r, run: s["cases"][0].pop("obstacle_mm"))),
    ("obstacle_absent_present", _mutate_study(lambda s, r, run: s["cases"][2].update(obstacle_mm=[125, 0, 65]))),
    ("obstacle_off_route_null", _mutate_study(lambda s, r, run: s["cases"][1].update(obstacle_mm=None))),
    ("obstacle_float", _mutate_study(lambda s, r, run: s["cases"][1].update(obstacle_mm=[125, 140.0, 65]))),
    ("missing_policy", _mutate_study(lambda s, r, run: s["cases"][0]["rows"].pop("hold"))),
    ("extra_policy", _mutate_study(lambda s, r, run: s["cases"][0]["rows"].update(extra={"decision": "HOLD", "view": None, "trace_sha256": "0" * 64}))),
    ("decision", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "guard", decision="MAYBE"))),
    ("missing_view", _mutate_study(lambda s, r, run: s["cases"][0]["rows"]["guard"].pop("view"))),
    ("view_up", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "guard", view="up"))),
    ("unchanged_view", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "unchanged", view="right"))),
    ("hold_view", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "hold", view="left"))),
    ("hold_go", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "hold", decision="GO"))),
    ("fixed_left_missing_request", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "fixed_left", view=None))),
    ("fixed_left_wrong_side", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "fixed_left", view="right"))),
    ("path_right", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "path_visibility_left", view="right"))),
    ("conflict_right", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "conflict_left", view="right"))),
    ("trace_sha", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "guard", trace_sha256="0" * 64))),
    ("trace_sha_upper", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "guard", trace_sha256="A" * 64))),
    ("missing_trace", lambda r, run: (run / "raw/00/guard/trace.json").unlink()),
    ("missing_frame", lambda r, run: (run / "raw/00/right.bin").unlink()),
    ("frame_size", _mutate_frame(lambda p: p.write_bytes(p.read_bytes()[:-1]))),
    ("frame_header", _mutate_frame(lambda p: p.write_bytes(b"NOT-RGB1!!\n" + bytes(307200)))),
    ("frame_symlink", lambda r, run: _replace_with_link(run / "raw/00/left.bin", run / "raw/00/base.bin")),
    ("trace_symlink", lambda r, run: _replace_with_link(run / "raw/00/guard/trace.json", run / "raw/00/unchanged/trace.json")),
    ("trace_truncated", _mutate_trace(lambda d: d[:-3])),
    ("trace_nan", _mutate_trace(lambda d: d.replace(b"0.0", b"NaN", 1))),
    ("trace_bool", _mutate_trace(lambda d: d.replace(b'"normal_n":[0.0', b'"normal_n":[true', 1))),
    ("trace_negative", _mutate_trace(lambda d: d.replace(b'"normal_n":[0.0', b'"normal_n":[-1.0', 1))),
    ("trace_other_negative", _mutate_trace(lambda d: d.replace(b'"other_normal_n":[0.0', b'"other_normal_n":[-1.0', 1))),
    ("trace_length", _mutate_trace(lambda d: _edit_json(d, lambda o: o["x_m"].pop()))),
    ("trace_missing_field", _mutate_trace(lambda d: _edit_json(d, lambda o: o.pop("other_contacts")))),
    ("trace_extra_field", _mutate_trace(lambda d: _edit_json(d, lambda o: o.update(extra=1)))),
    ("trace_x_start", _mutate_trace(lambda d: _edit_json(d, lambda o: o["x_m"].__setitem__(0, -0.21)))),
    ("trace_contact_len2", _mutate_trace(lambda d: _edit_json(d, lambda o: o.update(other_contacts=[[1, 2]])))),
    ("trace_contact_bool", _mutate_trace(lambda d: _edit_json(d, lambda o: o.update(other_contacts=[[1, True, 2]])))),
    ("trace_contact_range", _mutate_trace(lambda d: _edit_json(d, lambda o: o.update(other_contacts=[[1500, 1, 2]])))),
    ("trace_contact_negative_geom", _mutate_trace(lambda d: _edit_json(d, lambda o: o.update(other_contacts=[[1, -1, 2]])))),
    ("trace_oversize", _mutate_trace(lambda d: d + b" " * 2_000_000)),
]


@pytest.mark.parametrize("name,mutate", REJECTIONS, ids=[item[0] for item in REJECTIONS])
def test_rejections_preserve_run(tmp_path, monkeypatch, name, mutate):
    root, run, _ = write_fixture(tmp_path)
    mutate(root, run)
    wire(monkeypatch, root)
    before = sorted(str(p.relative_to(run)) for p in run.rglob("*"))
    with pytest.raises(report.ChallengeReportError):
        report.build(run)
    assert not (run / "results").exists()
    after = sorted(str(p.relative_to(run)) for p in run.rglob("*"))
    assert after == before
