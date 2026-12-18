"""Synthetic-only tests for the PRISM-TASK-0069 B1 comparison report builder."""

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

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import budget_report as report

PROTOCOL = b"# Synthetic B1 protocol\n\nSynthetic test fixture only.\n"
INTERFACE = b"# Synthetic B1 interface\n"
ANALYSIS = b"# synthetic budget_analysis.py stand-in\n"
HOLD_INDICES = {1, 7, 10, 15, 22}
REQUESTED_POSITIONS = {0, 2, 4, 5, 6, 8, 10, 12, 14, 16, 18}
REFERENCE = {
    "go": 15,
    "contact": 3,
    "other": 0,
    "success": 8,
    "false_stop": 3,
    "requests": 11,
    "changed": 0,
    "new_contact": 0,
    "new_other": 0,
    "lost": 0,
    "gained": 0,
    "avoided": 0,
}
VISIBILITY_BINS = [
    {
        "count": 1, "go": 15, "contact": 3, "other": 0, "success": 8,
        "false_stop": 3, "requests": 11, "changed": 0, "new_contact": 0,
        "new_other": 0, "lost": 0, "gained": 0, "avoided": 0,
    },
    {
        "count": 1, "go": 14, "contact": 4, "other": 1, "success": 7,
        "false_stop": 4, "requests": 11, "changed": 1, "new_contact": 1,
        "new_other": 1, "lost": 1, "gained": 0, "avoided": 0,
    },
    {
        "count": 1, "go": 14, "contact": 2, "other": 0, "success": 8,
        "false_stop": 4, "requests": 11, "changed": 1, "new_contact": 0,
        "new_other": 0, "lost": 0, "gained": 0, "avoided": 1,
    },
]
UNIFORM_BINS = [
    {
        "count": 50000, "go": 15, "contact": 3, "other": 0, "success": 8,
        "false_stop": 3, "requests": 11, "changed": 0, "new_contact": 0,
        "new_other": 0, "lost": 0, "gained": 0, "avoided": 0,
    },
    {
        "count": 25582, "go": 13, "contact": 5, "other": 1, "success": 6,
        "false_stop": 5, "requests": 11, "changed": 4, "new_contact": 2,
        "new_other": 1, "lost": 2, "gained": 0, "avoided": 0,
    },
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_cases():
    cases = []
    position = 0
    for index in range(24):
        if index in HOLD_INDICES:
            cases.append({
                "index": index,
                "base": "HOLD",
                "blocked": None,
                "requested": False,
                "left": None,
                "clear": index in (1, 10),
                "unchanged": {"contact": False, "other": False, "success": False},
                "fixed_left": {"contact": False, "other": False, "success": False},
            })
            continue
        p = position
        position += 1
        if p < 9:
            blocked = 5
        elif p < 12:
            blocked = 2
        else:
            blocked = 0
        left = "HOLD" if p < 6 else "GO"
        clear = p % 2 == 1
        contact = p % 4 == 0
        other = p == 5
        success = (not contact) and (not other) and (p % 2 == 1)
        unchanged = {"contact": contact, "other": other, "success": success}
        if left == "HOLD":
            fixed_left = {"contact": False, "other": False, "success": False}
        else:
            fixed_left = dict(unchanged)
        cases.append({
            "index": index,
            "base": "GO",
            "blocked": blocked,
            "requested": p in REQUESTED_POSITIONS,
            "left": left,
            "clear": clear,
            "unchanged": unchanged,
            "fixed_left": fixed_left,
        })
    assert position == 19
    return cases


def make_root(tmp_path, monkeypatch):
    root = tmp_path / "root"
    (root / "docs").mkdir(parents=True)
    (root / "tasks").mkdir()
    (root / "docs" / "PRISM-003_B1.md").write_bytes(PROTOCOL)
    (root / "tasks" / "B1_INTERFACE.md").write_bytes(INTERFACE)
    (root / "budget_analysis.py").write_bytes(ANALYSIS)
    sources = {
        "docs/PRISM-003_B1.md": sha256(PROTOCOL),
        "tasks/B1_INTERFACE.md": sha256(INTERFACE),
        "budget_analysis.py": sha256(ANALYSIS),
    }
    monkeypatch.setattr(report, "ROOT", root)
    return root, sources


def make_payload(sources):
    strategies = {
        "conflict_left": [dict(REFERENCE, count=1)],
        "visibility": copy.deepcopy(VISIBILITY_BINS),
        "uniform": copy.deepcopy(UNIFORM_BINS),
    }
    models = {}
    for model in report.MODEL_IDS:
        models[model] = {
            "study_sha256": report.STUDY_SHA256[model],
            "cases": make_cases(),
            "strategies": copy.deepcopy(strategies),
        }
    return {
        "schema": "prism-b1-v1",
        "protocol_sha256": sha256(PROTOCOL),
        "sources": dict(sources),
        "models": models,
    }


def setup(tmp_path, monkeypatch, name="run"):
    base = tmp_path / name
    root, sources = make_root(base, monkeypatch)
    run = base / "run"
    run.mkdir()
    (run / "analysis.json").write_text("{}", encoding="utf-8")
    return root, sources, run, make_payload(sources)


def parse_csv(data: bytes):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def summary_rows(results):
    return {(row["model"], row["strategy"]): row
            for row in parse_csv((results / "summary.csv").read_bytes())}


def test_build_valid_report_primary_and_exports(tmp_path, monkeypatch):
    root, sources, run, payload = setup(tmp_path, monkeypatch)
    before_payload = copy.deepcopy(payload)
    before_files = {p.name: p.read_bytes() for p in run.iterdir()}
    results = report.build(run, payload)
    assert results == run / "results"
    assert payload == before_payload
    for name, data in before_files.items():
        assert (run / name).read_bytes() == data

    expected = set(report.CONTENT_FILES) | {"SHA256SUMS", "PRISM-B1.zip"}
    assert {p.name for p in results.iterdir()} == expected
    assert (results / "protocol.md").read_bytes() == PROTOCOL

    rows = summary_rows(results)
    assert list(rows) == [(model, strategy)
                          for model in report.MODEL_IDS
                          for strategy in report.STRATEGIES]
    vis = rows["ssdlite", "visibility"]
    assert vis["allocations"] == "3"
    assert vis["match_or_better_allocations"] == "2"
    assert vis["match_or_better_fraction"] == f"{2/3:.6f}"
    assert vis["strict_improvement_allocations"] == "1"
    assert vis["strict_improvement_fraction"] == f"{1/3:.6f}"
    assert vis["exact_command_match_allocations"] == "1"
    assert vis["exact_command_match_fraction"] == f"{1/3:.6f}"
    assert vis["classification"] == "tie dependent"
    assert vis["aggregate_go"] == "43"
    assert vis["aggregate_contact"] == "9"
    assert vis["aggregate_contact_given_go"] == f"{9/43:.6f}"
    assert vis["go_mean"] == f"{43/3:.6f}"
    assert vis["go_min"] == "14" and vis["go_max"] == "15"
    assert vis["contact_mean"] == "3.000000"
    assert vis["contact_min"] == "2" and vis["contact_max"] == "4"
    assert vis["other_mean"] == f"{1/3:.6f}"
    assert vis["success_mean"] == f"{23/3:.6f}"
    assert vis["false_stop_mean"] == f"{11/3:.6f}"
    assert vis["requests_mean"] == "11.000000"
    assert vis["changed_mean"] == f"{2/3:.6f}"
    assert vis["new_contact_mean"] == f"{1/3:.6f}"
    assert vis["new_other_mean"] == f"{1/3:.6f}"
    assert vis["lost_mean"] == f"{1/3:.6f}"
    assert vis["gained_mean"] == "0.000000"
    assert vis["avoided_mean"] == f"{1/3:.6f}"

    conflict = rows["ssdlite", "conflict_left"]
    assert conflict["allocations"] == "1"
    assert conflict["classification"] == "reference"
    assert conflict["match_or_better_allocations"] == "1"
    assert conflict["strict_improvement_allocations"] == "0"
    assert conflict["exact_command_match_allocations"] == "1"
    assert conflict["aggregate_go"] == "15"
    assert conflict["aggregate_contact"] == "3"
    assert conflict["aggregate_contact_given_go"] == f"{3/15:.6f}"

    uniform = rows["fasterrcnn", "uniform"]
    assert uniform["allocations"] == "75582"
    assert uniform["match_or_better_allocations"] == "50000"
    assert uniform["match_or_better_fraction"] == f"{50000/75582:.6f}"
    assert uniform["strict_improvement_allocations"] == "0"
    assert uniform["exact_command_match_allocations"] == "50000"
    assert uniform["classification"] == "tie dependent"
    agg_go = 15 * 50000 + 13 * 25582
    agg_contact = 3 * 50000 + 5 * 25582
    assert uniform["aggregate_go"] == str(agg_go)
    assert uniform["aggregate_contact"] == str(agg_contact)
    assert uniform["aggregate_contact_given_go"] == f"{agg_contact/agg_go:.6f}"

    hist = parse_csv((results / "histogram.csv").read_bytes())
    assert len(hist) == 2 * sum(len(v) for v in (payload["models"]["ssdlite"]["strategies"].values()))
    assert [row["bin"] for row in hist[:6]] == ["0", "0", "1", "2", "0", "1"]
    assert hist[0]["strategy"] == "conflict_left" and hist[0]["count"] == "1"
    assert hist[1]["strategy"] == "visibility" and hist[1]["go"] == "15"
    assert hist[2]["new_contact"] == "1" and hist[2]["lost"] == "1"
    assert hist[4]["strategy"] == "uniform" and hist[4]["count"] == "50000"
    for row in hist:
        assert set(row) == set(["model", "strategy", "bin", *report.BIN_FIELDS])

    cases = parse_csv((results / "cases.csv").read_bytes())
    assert len(cases) == 48
    first = cases[0]
    assert first["model"] == "ssdlite" and first["index"] == "0"
    assert first["base"] == "GO" and first["blocked"] == "5"
    assert first["requested"] == "true" and first["left"] == "HOLD"
    assert first["clear"] == "false"
    assert first["unchanged_contact"] == "true"
    assert first["fixed_left_contact"] == "false"
    hold_row = cases[1]
    assert hold_row["base"] == "HOLD" and hold_row["blocked"] == ""
    assert hold_row["left"] == "" and hold_row["requested"] == "false"
    assert cases[24]["model"] == "fasterrcnn" and cases[24]["index"] == "0"

    html_text = (results / "index.html").read_text(encoding="utf-8")
    md = (results / "report.md").read_text(encoding="utf-8")
    assert "2 / 3" in html_text and "tie dependent" in html_text
    assert "50,000 / 75,582" in html_text
    assert "0.209302" in html_text
    assert "robust match or better" in html_text
    assert "never matches or better" in html_text
    assert "2 / 3 allocations match or better" in md
    assert "tie dependent" in md
    assert "0.209302" in md
    assert html_text.count('<details class="panel">') == 4
    assert "<details open" not in html_text
    assert html_text.index('id="primary"') < html_text.index('<details class="panel">')
    assert 'lang="en"' in html_text and 'name="viewport"' in html_text
    assert 'class="skip"' in html_text
    assert 'role="region"' in html_text and 'tabindex="0"' in html_text
    for name in report.CONTENT_FILES:
        if name != "index.html":
            assert f'href="{name}"' in html_text
        assert (results / name).is_file()

    hidden = str(tmp_path).encode("utf-8")
    for path in results.iterdir():
        data = path.read_bytes()
        assert hidden not in data
        if path.suffix == ".html" or path.suffix == ".md":
            text = data.decode("utf-8")
            assert "<script" not in text.lower()
            assert "<link" not in text.lower()
            assert "src=" not in text.lower()
            assert "@import" not in text.lower()
            assert "url(" not in text.lower()
            assert "http://" not in text.lower()
            assert "https://" not in text.lower()


def test_classification_all_and_none(tmp_path, monkeypatch):
    for label, bins, expected in (
        ("all", [dict(REFERENCE, count=3)], "robust match or better"),
        ("none", [{
            "count": 3, "go": 14, "contact": 4, "other": 0, "success": 7,
            "false_stop": 4, "requests": 11, "changed": 1, "new_contact": 1,
            "new_other": 0, "lost": 1, "gained": 0, "avoided": 0,
        }], "never matches or better"),
    ):
        root, sources, run, payload = setup(tmp_path / label, monkeypatch)
        for model in report.MODEL_IDS:
            payload["models"][model]["strategies"]["visibility"] = copy.deepcopy(bins)
        results = report.build(run, payload)
        vis = summary_rows(results)["ssdlite", "visibility"]
        assert vis["classification"] == expected
        assert vis["match_or_better_fraction"] in ("1.000000", "0.000000")
        html_text = (results / "index.html").read_text(encoding="utf-8")
        assert expected in html_text
        if label == "all":
            assert vis["match_or_better_allocations"] == "3"
            assert vis["strict_improvement_allocations"] == "0"
        else:
            assert vis["match_or_better_allocations"] == "0"
            assert vis["strict_improvement_allocations"] == "0"


def test_zero_go_contact_ratio_is_na(tmp_path, monkeypatch):
    root, sources, run, payload = setup(tmp_path, monkeypatch)
    bins = [
        {
            "count": 1, "go": 0, "contact": 3, "other": 0, "success": 0,
            "false_stop": 3, "requests": 11, "changed": 15, "new_contact": 0,
            "new_other": 0, "lost": 8, "gained": 0, "avoided": 0,
        },
        {
            "count": 2, "go": 0, "contact": 5, "other": 1, "success": 0,
            "false_stop": 3, "requests": 11, "changed": 15, "new_contact": 2,
            "new_other": 1, "lost": 8, "gained": 0, "avoided": 0,
        },
    ]
    for model in report.MODEL_IDS:
        payload["models"][model]["strategies"]["visibility"] = copy.deepcopy(bins)
    results = report.build(run, payload)
    vis = summary_rows(results)["ssdlite", "visibility"]
    assert vis["aggregate_go"] == "0"
    assert vis["aggregate_contact"] == "13"
    assert vis["aggregate_contact_given_go"] == "N/A"
    assert vis["go_mean"] == "0.000000"
    html_text = (results / "index.html").read_text(encoding="utf-8")
    md = (results / "report.md").read_text(encoding="utf-8")
    assert "N/A (0 GO across allocations)" in html_text
    assert "N/A (0 GO)" in md


def test_deterministic_package_zip_and_no_overwrite(tmp_path, monkeypatch):
    root, sources, run, payload = setup(tmp_path, monkeypatch, "run1")
    first = report.build(run, payload)
    files = {p.name: p.read_bytes() for p in first.iterdir()}
    sums = files["SHA256SUMS"].decode("utf-8").splitlines()
    assert len(sums) == len(report.CONTENT_FILES)
    parsed = {}
    for line in sums:
        digest, name = line.split("  ", 1)
        parsed[name] = digest
    assert list(parsed) == sorted(report.CONTENT_FILES)
    for name, digest in parsed.items():
        assert sha256(files[name]) == digest
    with zipfile.ZipFile(io.BytesIO(files["PRISM-B1.zip"])) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        assert names == sorted((*report.CONTENT_FILES, "SHA256SUMS"))
        assert "PRISM-B1.zip" not in names
        for name in names:
            assert archive.read(name) == files[name]
            info = archive.getinfo(name)
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert info.compress_type == zipfile.ZIP_DEFLATED

    run2 = tmp_path / "second_run"
    run2.mkdir()
    second = report.build(run2, payload)
    assert {p.name: p.read_bytes() for p in second.iterdir()} == files

    marker = first / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    before = {p.name: p.read_bytes() for p in first.iterdir()}
    with pytest.raises(report.BudgetReportError, match="results already exists"):
        report.build(run, payload)
    assert {p.name: p.read_bytes() for p in first.iterdir()} == before
    assert marker.read_text(encoding="utf-8") == "keep"

    file_run = tmp_path / "file_run"
    file_run.mkdir()
    (file_run / "results").write_text("marker", encoding="utf-8")
    with pytest.raises(report.BudgetReportError, match="results already exists"):
        report.build(file_run, payload)
    assert (file_run / "results").read_text(encoding="utf-8") == "marker"


def test_zip_written_last_exclusive_and_partial_failure(tmp_path, monkeypatch):
    root, sources, run, payload = setup(tmp_path, monkeypatch, "run1")
    original_open = Path.open
    writes = []

    def recording_open(self, mode="r", *args, **kwargs):
        if "xb" in mode:
            writes.append(self.name)
        return original_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", recording_open)
    report.build(run, payload)
    assert writes == [*sorted(report.CONTENT_FILES), "SHA256SUMS", "PRISM-B1.zip"]

    root2, sources2, run2, payload2 = setup(tmp_path, monkeypatch, "run2")
    calls = []
    original_open2 = Path.open

    def failing_open(self, mode="r", *args, **kwargs):
        if "xb" in mode:
            calls.append(self.name)
            if len(calls) == 2:
                raise OSError("injected write failure")
        return original_open2(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)
    with pytest.raises(report.BudgetReportError, match="cannot write"):
        report.build(run2, payload2)
    results = run2 / "results"
    assert results.is_dir()
    assert sorted(p.name for p in results.iterdir()) == [sorted(report.CONTENT_FILES)[0]]
    assert not (run2 / "FAILED.txt").exists()


def mutation_cases():
    def set_protocol(payload):
        payload["protocol_sha256"] = "0" * 64

    def source_wrong(payload):
        payload["sources"]["budget_analysis.py"] = "1" * 64

    def source_abs(payload):
        payload["sources"]["C:/evil.py"] = "2" * 64

    def source_backslash(payload):
        payload["sources"]["docs\\x.md"] = "2" * 64

    def source_parent(payload):
        payload["sources"]["../x"] = "2" * 64

    def source_missing(payload):
        payload["sources"]["missing.py"] = "2" * 64

    def source_protocol_mismatch(payload):
        payload["sources"]["docs/PRISM-003_B1.md"] = "3" * 64

    def bad_model(payload):
        payload["models"]["other"] = payload["models"].pop("fasterrcnn")

    def bad_study(payload):
        payload["models"]["ssdlite"]["study_sha256"] = "4" * 64

    def bad_case_len(payload):
        payload["models"]["ssdlite"]["cases"] = payload["models"]["ssdlite"]["cases"][:-1]

    def bad_index(payload):
        payload["models"]["ssdlite"]["cases"][0]["index"] = 1

    def bad_base(payload):
        payload["models"]["ssdlite"]["cases"][0]["base"] = "MAYBE"

    def hold_blocked(payload):
        payload["models"]["ssdlite"]["cases"][1]["blocked"] = 0

    def go_blocked_null(payload):
        payload["models"]["ssdlite"]["cases"][0]["blocked"] = None

    def go_blocked_negative(payload):
        payload["models"]["ssdlite"]["cases"][0]["blocked"] = -1

    def go_blocked_bool(payload):
        payload["models"]["ssdlite"]["cases"][0]["blocked"] = True

    def hold_requested(payload):
        payload["models"]["ssdlite"]["cases"][1]["requested"] = True

    def request_count(payload):
        payload["models"]["ssdlite"]["cases"][0]["requested"] = False

    def hold_left(payload):
        payload["models"]["ssdlite"]["cases"][1]["left"] = "GO"

    def go_left_bad(payload):
        payload["models"]["ssdlite"]["cases"][0]["left"] = "MAYBE"

    def fixed_hold_success(payload):
        payload["models"]["ssdlite"]["cases"][0]["fixed_left"] = {
            "contact": False, "other": False, "success": True
        }

    def outcome_fields(payload):
        payload["models"]["ssdlite"]["cases"][0]["unchanged"] = {
            "contact": False, "other": False
        }

    def outcome_bool(payload):
        payload["models"]["ssdlite"]["cases"][0]["clear"] = "yes"

    def success_contact(payload):
        payload["models"]["ssdlite"]["cases"][0]["unchanged"] = {
            "contact": True, "other": False, "success": True
        }

    def strategy_missing(payload):
        del payload["models"]["ssdlite"]["strategies"]["uniform"]

    def bins_empty(payload):
        payload["models"]["ssdlite"]["strategies"]["visibility"] = []

    def bin_extra(payload):
        payload["models"]["ssdlite"]["strategies"]["visibility"][0]["extra"] = 1

    def bin_missing(payload):
        del payload["models"]["ssdlite"]["strategies"]["visibility"][0]["avoided"]

    def bin_bool(payload):
        payload["models"]["ssdlite"]["strategies"]["visibility"][1]["new_contact"] = True

    def bin_float(payload):
        payload["models"]["ssdlite"]["strategies"]["visibility"][1]["new_contact"] = 1.5

    def bin_negative(payload):
        payload["models"]["ssdlite"]["strategies"]["visibility"][2]["go"] = -1

    def bin_count_zero(payload):
        payload["models"]["ssdlite"]["strategies"]["visibility"][0]["count"] = 0

    def bin_over_case(payload):
        payload["models"]["ssdlite"]["strategies"]["visibility"][0]["other"] = 25

    def bin_requests(payload):
        for row in payload["models"]["ssdlite"]["strategies"]["visibility"]:
            row["requests"] = 10

    def bin_success_gt_go(payload):
        payload["models"]["ssdlite"]["strategies"]["visibility"][1]["success"] = 15

    def bin_duplicate(payload):
        payload["models"]["ssdlite"]["strategies"]["visibility"][2] = copy.deepcopy(
            payload["models"]["ssdlite"]["strategies"]["visibility"][1]
        )

    def bin_identity_contact(payload):
        payload["models"]["ssdlite"]["strategies"]["visibility"][1]["contact"] = 2

    def bin_identity_success(payload):
        payload["models"]["ssdlite"]["strategies"]["visibility"][1]["success"] = 8

    def bin_changed_go(payload):
        payload["models"]["ssdlite"]["strategies"]["visibility"][1]["changed"] = 0

    def bin_changed_zero(payload):
        payload["models"]["ssdlite"]["strategies"]["visibility"][2]["changed"] = 0
        payload["models"]["ssdlite"]["strategies"]["visibility"][2]["go"] = 15

    def visibility_total(payload):
        payload["models"]["ssdlite"]["strategies"]["visibility"][0]["count"] = 2

    def uniform_total(payload):
        payload["models"]["ssdlite"]["strategies"]["uniform"][0]["count"] = 49999

    def blocked_no_tie(payload):
        position = 0
        for case in payload["models"]["ssdlite"]["cases"]:
            if case["base"] == "GO":
                case["blocked"] = 100 - position
                position += 1

    def conflict_multiple(payload):
        payload["models"]["ssdlite"]["strategies"]["conflict_left"].append(
            copy.deepcopy(payload["models"]["ssdlite"]["strategies"]["conflict_left"][0])
        )

    def conflict_count(payload):
        payload["models"]["ssdlite"]["strategies"]["conflict_left"][0]["count"] = 2

    def conflict_mismatch(payload):
        payload["models"]["ssdlite"]["strategies"]["conflict_left"][0]["go"] += 1
        payload["models"]["ssdlite"]["strategies"]["conflict_left"][0]["changed"] = 1
        payload["models"]["ssdlite"]["strategies"]["conflict_left"][0]["new_contact"] = 1
        payload["models"]["ssdlite"]["strategies"]["conflict_left"][0]["contact"] += 1

    def top_extra(payload):
        payload["extra"] = 1

    def top_schema(payload):
        payload["schema"] = "other"

    return [
        ("not_dict", lambda payload: (_ for _ in ()).throw(ValueError())),
        ("schema", top_schema),
        ("extra_top", top_extra),
        ("protocol", set_protocol),
        ("sources_empty", lambda payload: payload.__setitem__("sources", {})),
        ("source_wrong", source_wrong),
        ("source_abs", source_abs),
        ("source_backslash", source_backslash),
        ("source_parent", source_parent),
        ("source_missing", source_missing),
        ("source_protocol_mismatch", source_protocol_mismatch),
        ("bad_model", bad_model),
        ("bad_study", bad_study),
        ("bad_case_len", bad_case_len),
        ("bad_index", bad_index),
        ("bad_base", bad_base),
        ("hold_blocked", hold_blocked),
        ("go_blocked_null", go_blocked_null),
        ("go_blocked_negative", go_blocked_negative),
        ("go_blocked_bool", go_blocked_bool),
        ("hold_requested", hold_requested),
        ("request_count", request_count),
        ("hold_left", hold_left),
        ("go_left_bad", go_left_bad),
        ("fixed_hold_success", fixed_hold_success),
        ("outcome_fields", outcome_fields),
        ("outcome_bool", outcome_bool),
        ("success_contact", success_contact),
        ("strategy_missing", strategy_missing),
        ("bins_empty", bins_empty),
        ("bin_extra", bin_extra),
        ("bin_missing", bin_missing),
        ("bin_bool", bin_bool),
        ("bin_float", bin_float),
        ("bin_negative", bin_negative),
        ("bin_count_zero", bin_count_zero),
        ("bin_over_case", bin_over_case),
        ("bin_requests", bin_requests),
        ("bin_success_gt_go", bin_success_gt_go),
        ("bin_duplicate", bin_duplicate),
        ("bin_identity_contact", bin_identity_contact),
        ("bin_identity_success", bin_identity_success),
        ("bin_changed_go", bin_changed_go),
        ("bin_changed_zero", bin_changed_zero),
        ("visibility_total", visibility_total),
        ("uniform_total", uniform_total),
        ("blocked_no_tie", blocked_no_tie),
        ("conflict_multiple", conflict_multiple),
        ("conflict_count", conflict_count),
        ("conflict_mismatch", conflict_mismatch),
    ]


@pytest.mark.parametrize("name,mutate", mutation_cases())
def test_rejects_malformed_payload_without_results(tmp_path, monkeypatch, name, mutate):
    root, sources, run, payload = setup(tmp_path, monkeypatch)
    before = copy.deepcopy(payload)
    if name == "not_dict":
        bad = ["not", "a", "dict"]
    else:
        bad = copy.deepcopy(payload)
        mutate(bad)
    with pytest.raises(report.BudgetReportError):
        report.build(run, bad)
    assert not (run / "results").exists()
    assert payload == before
    assert (run / "analysis.json").read_text(encoding="utf-8") == "{}"


def test_rejects_bad_run_and_failed_marker(tmp_path, monkeypatch):
    root, sources = make_root(tmp_path, monkeypatch)
    payload = make_payload(sources)
    missing = tmp_path / "missing_run"
    with pytest.raises(report.BudgetReportError, match="does not exist"):
        report.build(missing, payload)
    run = tmp_path / "run"
    run.mkdir()
    (run / "FAILED.txt").write_text("failed", encoding="utf-8")
    with pytest.raises(report.BudgetReportError, match="FAILED.txt"):
        report.build(run, payload)
    assert (run / "FAILED.txt").read_text(encoding="utf-8") == "failed"
    assert not (run / "results").exists()


def test_rejects_modified_protocol_file(tmp_path, monkeypatch):
    root, sources, run, payload = setup(tmp_path, monkeypatch)
    (root / "docs" / "PRISM-003_B1.md").write_bytes(PROTOCOL + b"changed\n")
    with pytest.raises(report.BudgetReportError, match="protocol_sha256"):
        report.build(run, payload)
    assert not (run / "results").exists()


def test_no_parallel_module_import_or_runtime_dependency(tmp_path, monkeypatch):
    sys.modules.pop("budget_analysis", None)
    root, sources, run, payload = setup(tmp_path, monkeypatch)
    report.build(run, payload)
    assert "budget_analysis" not in sys.modules
    source = (ROOT / "budget_report.py").read_text(encoding="utf-8")
    assert "import budget_analysis" not in source
    assert "from budget_analysis" not in source
    code = (
        "import sys; sys.path.insert(0, r'" + str(ROOT) + "'); "
        "import budget_report; "
        "assert 'budget_analysis' not in sys.modules; "
        "print('ok')"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"
