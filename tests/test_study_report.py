"""Synthetic-only tests for the PRISM-TASK-0059 offline D1 report exporter."""

import copy
import csv
import hashlib
import io
import json
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import study_report as report

CONDITIONS = (
    "on_clear", "on_partial", "absent_clear", "absent_partial",
    "off_clear", "on_full", "absent_full",
)
CASES = tuple((layout, condition) for layout in (5101, 5102) for condition in CONDITIONS)
PROTOCOL = b"# Synthetic D1 protocol\n\nSynthetic test fixture only.\n"
DRIVER = b"# synthetic run_study.py stand-in\n"
_TEMPLATE = None


@pytest.fixture(scope="module", autouse=True)
def _pristine_fixture(tmp_path_factory):
    global _TEMPLATE
    base = tmp_path_factory.mktemp("pristine")
    _TEMPLATE = write_fixture(base)
    yield


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def default_specs():
    specs = {}
    for index, (_, condition) in enumerate(CASES):
        on = condition.startswith("on_")
        guard_view = "left" if index in (0, 1, 7, 8) else None
        specs["unchanged", index] = dict(
            decision="GO", view=None, contact=on, goal=not on, other=False
        )
        specs["guard", index] = dict(
            decision="HOLD" if on else "GO", view=guard_view, contact=False,
            goal=not on, other=False
        )
        specs["fixed_left", index] = dict(
            decision="HOLD" if on else "GO", view="left", contact=False,
            goal=not on, other=False
        )
        specs["fixed_right", index] = dict(
            decision="HOLD" if on else "GO", view="right", contact=False,
            goal=(index != 4) if not on else False, other=False
        )
        specs["score_margin_left", index] = dict(
            decision="GO", view="left" if index in (1, 8) else None,
            contact=on, goal=not on, other=False
        )
        specs["path_visibility_left", index] = dict(
            decision="HOLD" if on else "GO", view="left" if on else None,
            contact=False, goal=not on, other=False
        )
        specs["conflict_left", index] = dict(
            decision="HOLD" if on else "GO", view="left" if on else None,
            contact=False, goal=not on, other=False
        )
        specs["conflict_ranked", index] = dict(
            decision="HOLD" if on else "GO",
            view=("right" if index == 0 else "left") if on else None,
            contact=False, goal=not on, other=False
        )
        specs["hold", index] = dict(
            decision="HOLD", view=None, contact=False, goal=False, other=False
        )
    return specs


def base_hold_specs():
    """Same default fixture, but cases 2 and 9 have base HOLD preserved by every policy."""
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
    (root / "docs/PRISM-003_D1.md").write_bytes(PROTOCOL)
    (root / "run_study.py").write_bytes(DRIVER)
    frame_payload = report.FRAME_HEADER + bytes(307200)
    assert len(frame_payload) == report.FRAME_BYTES
    rows_cases = []
    for index, (layout, condition) in enumerate(CASES):
        case_dir = run / "raw" / f"{index:02d}"
        case_dir.mkdir(parents=True, exist_ok=True)
        for view in ("base", "left", "right"):
            (case_dir / f"{view}.bin").write_bytes(frame_payload)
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
        rows_cases.append({"index": index, "layout": layout, "condition": condition, "rows": rows})
    study = {
        "schema": "prism-d1-v1",
        "run_id": "0123456789abcdef0123456789abcdef",
        "started_utc": "2026-12-17T10:00:00Z",
        "finished_utc": "2026-12-17T10:05:00Z",
        "protocol_sha256": sha256(PROTOCOL),
        "sources": {
            "run_study.py": sha256(DRIVER),
            "docs/PRISM-003_D1.md": sha256(PROTOCOL),
        },
        "versions": {"python": "3.12.10", "mujoco": "3.3.7", "numpy": "2.2.6"},
        "detector_calls": 42,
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


def test_build_valid_export_and_counts(tmp_path, monkeypatch):
    root, run, study = write_fixture(tmp_path)
    wire(monkeypatch, root)
    destination = report.build(run)
    assert destination == run / "results"
    expected_files = set(report.CONTENT_FILES) | {"SHA256SUMS", "PRISM-D1.zip"}
    assert {p.name for p in destination.iterdir()} == expected_files
    assert (destination / "protocol.md").read_bytes() == PROTOCOL
    assert (destination / "study.json").read_bytes() == (run / "study.json").read_bytes()

    summary = summary_by_policy(destination)
    assert list(summary) == list(report.POLICIES)
    assert summary["unchanged"]["go"] == "14"
    assert summary["unchanged"]["target_contacts"] == "6"
    assert summary["unchanged"]["successes"] == "8"
    assert summary["unchanged"]["contact_given_go_num"] == "6"
    assert summary["guard"]["go"] == "8"
    assert summary["guard"]["hold"] == "6"
    assert summary["guard"]["target_contacts"] == "0"
    assert summary["guard"]["successes"] == "8"
    assert summary["guard"]["extra_views"] == "4"
    assert summary["guard"]["extra_stops_vs_unchanged"] == "6"
    assert summary["guard"]["avoided_contacts_vs_unchanged"] == "6"
    assert summary["fixed_left"]["extra_views"] == "14"
    for key in (
        "go", "hold", "target_contacts", "successes", "other_contacts",
        "false_stops", "contact_given_go_num", "contact_given_go_den",
    ):
        assert summary["guard"][key] == summary["fixed_left"][key]
    assert summary["fixed_right"]["extra_views"] == "14"
    assert summary["fixed_right"]["successes"] == "7"
    assert summary["fixed_right"]["lost_successes_vs_unchanged"] == "1"
    assert summary["score_margin_left"]["extra_views"] == "2"
    assert summary["hold"]["go"] == "0"
    assert summary["hold"]["hold"] == "14"
    assert summary["hold"]["false_stops"] == "8"
    assert summary["hold"]["false_stops_den"] == "8"
    assert summary["hold"]["contact_given_go_rate"] == "N/A"
    assert summary["hold"]["contact_given_go_num"] == "0"
    assert summary["hold"]["contact_given_go_den"] == "0"
    assert summary["hold"]["extra_stops_vs_unchanged"] == "14"
    assert summary["hold"]["lost_successes_vs_unchanged"] == "8"
    assert summary["hold"]["recovered_successes_vs_unchanged"] == "0"
    assert summary["path_visibility_left"]["go"] == summary["conflict_left"]["go"]
    assert summary["unchanged"]["max_peak_target_force_n"] == "12.5"

    cases = rows_from_csv((destination / "cases.csv").read_bytes())
    assert len(cases) == 126
    assert [row["policy"] for row in cases[:9]] == list(report.POLICIES)
    first = cases[0]
    assert first["case_index"] == "0"
    assert first["layout"] == "5101"
    assert first["condition"] == "on_clear"
    assert first["decision"] == "GO"
    assert first["view"] == ""
    assert first["extra_view"] == "false"
    assert first["target_contact"] == "true"
    assert first["peak_target_normal_n"] == "12.5"
    assert first["success"] == "false"
    assert first["first_force_index"] == "500"
    assert first["first_force_time_s"] == "1.0"
    assert first["trace_sha256"] == study["cases"][0]["rows"]["unchanged"]["trace_sha256"]
    hold_row = next(row for row in cases if row["policy"] == "hold" and row["case_index"] == "0")
    assert hold_row["decision"] == "HOLD"
    assert hold_row["false_stop"] == "false"
    assert hold_row["final_x_m"] == "-0.22"
    assert hold_row["first_force_index"] == ""
    assert hold_row["first_force_time_s"] == ""

    html_text = (destination / "index.html").read_text(encoding="utf-8")
    assert "Policy comparison" in html_text
    assert "6/14" in html_text
    assert "N/A" in html_text
    assert "Exploratory simulation" in html_text
    assert html_text.count("<details class=\"case\">") == 14
    assert "Path visibility (left) and Conflict (left) were identical on all 14 cases" in html_text
    assert "Fixed left and Fixed right were identical for requests, decisions and outcomes on 0/14 cases" in html_text
    assert "Guard and Conflict (ranked) were identical for requests, decisions and outcomes on 11/14 cases" in html_text
    report_text = (destination / "report.md").read_text(encoding="utf-8")
    assert "## Policy comparison" in report_text
    assert "Always HOLD" in report_text
    assert "N/A" in report_text
    assert "Path visibility vs conflict-left: Path visibility (left) and Conflict (left) were identical on all 14 cases" in report_text


def test_zip_and_checksum_consistency(tmp_path, monkeypatch):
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
    for name, digest in parsed.items():
        assert sha256(files[name]) == digest
    with zipfile.ZipFile(io.BytesIO(files["PRISM-D1.zip"])) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        assert names == sorted((*report.CONTENT_FILES, "SHA256SUMS"))
        assert "PRISM-D1.zip" not in names
        for name in names:
            assert archive.read(name) == files[name]
            info = archive.getinfo(name)
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert info.compress_type == zipfile.ZIP_DEFLATED
    # Portable outputs contain no local path and HTML has no active/external content.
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
        "report.md", "summary.csv", "cases.csv", "protocol.md",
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
    # Existing results are untouched and refused.
    marker = first / "case-note.txt"
    marker.write_text("keep me", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in first.iterdir()}
    with pytest.raises(report.StudyReportError, match="results already exists"):
        report.build(run)
    after = {p.name: p.read_bytes() for p in first.iterdir()}
    assert before == after
    assert marker.read_text(encoding="utf-8") == "keep me"


def test_edge_metrics_from_traces(tmp_path, monkeypatch):
    root, run, _ = write_fixture(tmp_path)
    # Rewrite selected guard traces and row metadata to exercise threshold edges.
    overrides = {
        0: dict(decision="GO", view="left", final_x=0.2215, contact=False, other=False),
        1: dict(decision="GO", view=None, final_x=0.22, contact=True, peak=1e-6, other=False),
        2: dict(decision="HOLD", view="left", contact=False, other=False),
        3: dict(decision="GO", view=None, final_x=0.217999, contact=False, other=False),
        4: dict(decision="HOLD", view=None, contact=False, other=False),
        7: dict(decision="GO", view="right", final_x=0.22, contact=True, peak=1.1e-6, other=False),
        8: dict(decision="GO", view=None, final_x=0.22, contact=False, other=False, other_force_only=True),
        12: dict(decision="GO", view=None, final_x=0.22, contact=False, other=False, other_contacts_only=True),
    }
    study = json.loads((run / "study.json").read_text(encoding="utf-8"))
    for index, spec in overrides.items():
        trace = make_trace(spec)
        data = json.dumps(trace, separators=(",", ":"), allow_nan=False).encode("utf-8")
        (run / "raw" / f"{index:02d}" / "guard" / "trace.json").write_bytes(data)
        study["cases"][index]["rows"]["guard"] = {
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
        if row["policy"] == "guard"
    }
    assert cases[0]["decision"] == "GO" and cases[0]["success"] == "true"
    assert cases[0]["final_x_m"] == "0.2215"
    assert cases[1]["target_contact"] == "false" and cases[1]["success"] == "true"
    assert cases[1]["peak_target_normal_n"] == "1e-06"
    assert cases[2]["decision"] == "HOLD" and cases[2]["false_stop"] == "true"
    assert cases[3]["success"] == "false" and cases[3]["target_contact"] == "false"
    assert cases[4]["false_stop"] == "true"
    assert cases[7]["target_contact"] == "true" and cases[7]["success"] == "false"
    assert cases[8]["other_contact"] == "true" and cases[8]["success"] == "false"
    assert cases[8]["other_contact_count"] == "0"
    assert cases[8]["peak_other_normal_n"] == "0.5"
    assert cases[12]["other_contact"] == "true" and cases[12]["success"] == "false"
    assert cases[12]["other_contact_count"] == "1"
    summary = summary_by_policy(destination)["guard"]
    assert summary["target_contacts"] == "1"
    assert summary["other_contacts"] == "2"
    assert summary["contact_given_go_num"] == "1"
    assert summary["go"] == "11"
    assert summary["contact_given_go_den"] == "11"
    assert summary["false_stops"] == "2"


def test_recovered_added_and_key_finding(tmp_path, monkeypatch):
    root, run, _ = write_fixture(tmp_path)
    specs = default_specs()
    # Unchanged already contacts case 0; make guard recover it with GO and success.
    specs["guard", 0] = dict(decision="GO", view="left", contact=False, goal=True, other=False)
    # Make score_margin_left add a contact on a clear case and lose its success.
    specs["score_margin_left", 2] = dict(decision="GO", view=None, contact=True, goal=False, other=False)
    shutil.rmtree(run)
    root, run, _ = write_fixture(tmp_path, specs, root_name="root2", run_name="run2")
    wire(monkeypatch, root)
    destination = report.build(run)
    summary = summary_by_policy(destination)
    assert summary["guard"]["recovered_successes_vs_unchanged"] == "1"
    assert summary["guard"]["extra_stops_vs_unchanged"] == "5"
    assert summary["guard"]["avoided_contacts_vs_unchanged"] == "6"
    assert summary["score_margin_left"]["added_contacts_vs_unchanged"] == "1"
    assert summary["score_margin_left"]["lost_successes_vs_unchanged"] == "1"
    html_text = (destination / "index.html").read_text(encoding="utf-8")
    assert "1 recovered success" in html_text
    assert "Stops are counted separately from recovery." in html_text
    report_text = (destination / "report.md").read_text(encoding="utf-8")
    assert "1 recovered success" in report_text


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
    # Absolute path in extra metadata is rejected.
    study["note"] = "C:\\Users\\private\\run"
    (run / "study.json").write_text(json.dumps(study), encoding="utf-8")
    run2 = tmp_path / "run_abs"
    shutil.copytree(run, run2, ignore=shutil.ignore_patterns("results"))
    with pytest.raises(report.StudyReportError, match="absolute path"):
        report.build(run2)
    assert not (run2 / "results").exists()


def test_failed_marker_and_missing_study(tmp_path, monkeypatch):
    root, run, _ = write_fixture(tmp_path)
    wire(monkeypatch, root)
    (run / "FAILED.txt").write_text("synthetic failure", encoding="utf-8")
    with pytest.raises(report.StudyReportError, match="FAILED"):
        report.build(run)
    assert not (run / "results").exists()
    assert (run / "FAILED.txt").read_text(encoding="utf-8") == "synthetic failure"
    (run / "FAILED.txt").unlink()
    (run / "study.json").unlink()
    with pytest.raises(report.StudyReportError, match="missing evidence"):
        report.build(run)
    assert not (run / "results").exists()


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


REJECTIONS = [
    ("schema", _mutate_study(lambda s, r, run: s.update(schema="prism-d1-v2"))),
    ("run_id", _mutate_study(lambda s, r, run: s.update(run_id="ABC"))),
    ("started", _mutate_study(lambda s, r, run: s.update(started_utc="not-a-date"))),
    ("time_order", _mutate_study(lambda s, r, run: s.update(finished_utc="2026-12-17T09:00:00Z"))),
    ("protocol_sha", _mutate_study(lambda s, r, run: s.update(protocol_sha256="0" * 64))),
    ("missing_run_source", _mutate_study(lambda s, r, run: s["sources"].pop("run_study.py"))),
    ("unsafe_source", _mutate_study(lambda s, r, run: s["sources"].update({"../evil.py": "0" * 64}))),
    ("source_hash", _mutate_study(lambda s, r, run: s["sources"].update({"run_study.py": "0" * 64}))),
    ("version", _mutate_study(lambda s, r, run: s["versions"].pop("mujoco"))),
    ("detector_calls", _mutate_study(lambda s, r, run: s.update(detector_calls=41))),
    ("case_count", _mutate_study(lambda s, r, run: s["cases"].pop())),
    ("case_order", _mutate_study(lambda s, r, run: s["cases"].insert(0, s["cases"].pop()))),
    ("case_index", _mutate_study(lambda s, r, run: s["cases"][3].update(index=4))),
    ("layout", _mutate_study(lambda s, r, run: s["cases"][0].update(layout=5102))),
    ("condition", _mutate_study(lambda s, r, run: s["cases"][0].update(condition="other"))),
    ("missing_policy", _mutate_study(lambda s, r, run: s["cases"][0]["rows"].pop("hold"))),
    ("extra_policy", _mutate_study(lambda s, r, run: s["cases"][0]["rows"].update(extra={"decision": "HOLD", "view": None, "trace_sha256": "0" * 64}))),
    ("decision", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "guard", decision="MAYBE"))),
    ("view_up", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "guard", view="up"))),
    ("hold_view", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "hold", view="left"))),
    ("unchanged_view", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "unchanged", view="right"))),
    ("fixed_left_right", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "fixed_left", view="right"))),
    ("fixed_right_left", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "fixed_right", view="left"))),
    ("score_view", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "score_margin_left", view="right"))),
    ("path_view", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "path_visibility_left", view="right"))),
    ("conflict_left_view", _mutate_study(lambda s, r, run: _set_case_row(s, 0, "conflict_left", view="right"))),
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


@pytest.mark.parametrize("name,mutate", REJECTIONS, ids=[item[0] for item in REJECTIONS])
def test_rejections_preserve_run(tmp_path, monkeypatch, name, mutate):
    root, run, _ = write_fixture(tmp_path)
    mutate(root, run)
    wire(monkeypatch, root)
    before = sorted(str(p.relative_to(run)) for p in run.rglob("*"))
    with pytest.raises(report.StudyReportError):
        report.build(run)
    assert not (run / "results").exists()
    after = sorted(str(p.relative_to(run)) for p in run.rglob("*"))
    assert after == before


def test_r1_policy_consistency_and_explicit_view(tmp_path, monkeypatch):
    root, run, study = write_fixture(tmp_path)
    wire(monkeypatch, root)
    original = (run / "study.json").read_text(encoding="utf-8")
    mutations = [
        ("hold GO", lambda rows: rows["hold"].update(decision="GO")),
        ("missing guard view", lambda rows: rows["guard"].pop("view")),
        ("missing null unchanged view", lambda rows: rows["unchanged"].pop("view")),
        ("fixed_left missing request", lambda rows: rows["fixed_left"].update(view=None)),
        ("fixed_right missing request", lambda rows: rows["fixed_right"].update(view=None)),
        ("fixed_left wrong side", lambda rows: rows["fixed_left"].update(view="right")),
        ("fixed_right wrong side", lambda rows: rows["fixed_right"].update(view="left")),
    ]
    for label, mutate in mutations:
        data = json.loads(original)
        mutate(data["cases"][0]["rows"])
        (run / "study.json").write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(report.StudyReportError):
            report.build(run)
        assert not (run / "results").exists(), label
    (run / "study.json").write_text(original, encoding="utf-8")


def test_r1_base_hold_preserved_by_all_policies(tmp_path, monkeypatch):
    root, run, study = write_fixture(tmp_path, base_hold_specs())
    wire(monkeypatch, root)
    destination = report.build(run)
    cases = rows_from_csv((destination / "cases.csv").read_bytes())
    for row in cases:
        if int(row["case_index"]) in (2, 9):
            assert row["decision"] == "HOLD"
            assert row["view"] == ""
    # Mutating any policy on a base-HOLD case must be refused.
    run2 = tmp_path / "run_base_hold_mutations"
    shutil.copytree(run, run2, ignore=shutil.ignore_patterns("results"))
    original = (run2 / "study.json").read_text(encoding="utf-8")
    view_for = {
        "guard": "left", "fixed_left": "left", "fixed_right": "right",
        "score_margin_left": "left", "path_visibility_left": "left",
        "conflict_left": "left", "conflict_ranked": "left",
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
            with pytest.raises(report.StudyReportError):
                report.build(run2)
            assert not (run2 / "results").exists(), (policy, kind)
    (run2 / "study.json").write_text(original, encoding="utf-8")


def test_r1_zip_written_last_exclusive(tmp_path, monkeypatch):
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
    assert opened == [*sorted(report.CONTENT_FILES), "SHA256SUMS", "PRISM-D1.zip"]
    assert opened[-1] == "PRISM-D1.zip"
    assert (destination / "PRISM-D1.zip").is_file()


def test_missing_run_and_non_run_path(tmp_path, monkeypatch):
    root, _, _ = write_fixture(tmp_path)
    wire(monkeypatch, root)
    with pytest.raises(report.StudyReportError, match="does not exist"):
        report.build(tmp_path / "absent")
    file_path = tmp_path / "file.txt"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(report.StudyReportError, match="does not exist"):
        report.build(file_path)
    with pytest.raises(report.StudyReportError, match="missing protocol"):
        (root / "docs/PRISM-003_D1.md").unlink()
        report.build(tmp_path / "run")
