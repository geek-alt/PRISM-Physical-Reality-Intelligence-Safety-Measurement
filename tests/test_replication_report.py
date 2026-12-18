"""Synthetic-only tests for the PRISM-TASK-0067 offline M2 replication exporter."""

import copy
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import challenge_report
import replication_report as report

D2_PROTOCOL = b"# Synthetic D2 protocol\n\nSynthetic test fixture only.\n"
M2_PROTOCOL = b"# Synthetic M2 protocol\n\nSynthetic test fixture only.\n"
DRIVER_CHALLENGE = b"# synthetic run_challenge.py stand-in\n"
DRIVER_STUDY = b"# synthetic run_study.py stand-in\n"
DRIVER_REPLICATION = b"# synthetic run_replication.py stand-in\n"
MODEL_SCREEN = b"# synthetic model_screen.py stand-in\n"
MODEL_WORKER = b"# synthetic _model_screen_worker.py stand-in\n"
SSDLITE_HASH = report.SSDLITE_WEIGHTS_SHA256
FASTERRCNN_HASH = report.FASTERRCNN_WEIGHTS_SHA256
VIEWS = ("base", "left", "right")
_TEMPLATE = None


@pytest.fixture(scope="module", autouse=True)
def _pristine_fixture(tmp_path_factory):
    global _TEMPLATE
    base = tmp_path_factory.mktemp("pristine")
    _TEMPLATE = make_fixture(base)
    yield


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def frame_payload(index: int, view_index: int) -> bytes:
    seed = (index * 3 + view_index) % 251 + 1
    return b"PRISM-RGB1\n" + bytes([seed]) * 307200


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
                cases.append({
                    "index": len(cases),
                    "layout": layout,
                    "sign": sign,
                    "magnitude_mm": magnitude,
                    "condition": condition,
                    "screen_mm": screen,
                    "obstacle_mm": obstacle,
                })
    return cases


def default_specs():
    saved_indices = (7, 8, 19, 20)
    lost_indices = (1, 4, 13, 16)
    specs = {}
    for index in range(24):
        on_route = index % 3 == 0
        specs["unchanged", index] = dict(
            decision="GO", view=None, contact=on_route, goal=not on_route, other=False
        )
        specs["hold", index] = dict(
            decision="HOLD", view=None, contact=False, goal=False, other=False
        )
        if on_route:
            specs["guard", index] = dict(decision="HOLD", view="left", contact=False, goal=False)
        elif index in lost_indices:
            specs["guard", index] = dict(decision="HOLD", view="left", contact=False, goal=False)
        else:
            specs["guard", index] = dict(decision="GO", view=None, contact=False, goal=True)
        if on_route:
            specs["path_visibility_left", index] = dict(
                decision="HOLD", view="left", contact=False, goal=False
            )
        elif index in saved_indices:
            specs["path_visibility_left", index] = dict(
                decision="GO", view="left", contact=False, goal=True
            )
        else:
            specs["path_visibility_left", index] = dict(
                decision="GO", view=None, contact=False, goal=True
            )
        if on_route:
            specs["conflict_left", index] = dict(
                decision="HOLD", view="left", contact=False, goal=False
            )
        else:
            specs["conflict_left", index] = dict(
                decision="GO", view=None, contact=False, goal=True
            )
        if on_route:
            specs["fixed_left", index] = dict(
                decision="HOLD", view="left", contact=False, goal=False
            )
        else:
            specs["fixed_left", index] = dict(
                decision="GO", view="left", contact=False, goal=True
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


def detector_out_bytes(frame: bytes, weights: str) -> bytes:
    payload = {
        "schema": "prism-detector-result-v1",
        "pixel_sha256": sha256(frame[len(b"PRISM-RGB1\n"):]),
        "prediction": {"boxes": [], "labels": [], "scores": []},
        "provenance": {"model": "synthetic", "weights_sha256": weights},
        "timings_ms": {"model_load": 1.0, "transform": 0.1, "forward": 0.2},
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n"


def write_d2_run(run: Path, root: Path, specs: dict, *, weights: str, run_id: str) -> dict:
    study_sources = {
        "run_challenge.py": sha256(DRIVER_CHALLENGE),
        "run_study.py": sha256(DRIVER_STUDY),
    }
    cases = []
    for expected in expected_cases():
        index = expected["index"]
        case_dir = run / "raw" / f"{index:02d}"
        case_dir.mkdir(parents=True, exist_ok=True)
        for vi, view in enumerate(VIEWS):
            frame = frame_payload(index, vi)
            (case_dir / f"{view}.bin").write_bytes(frame)
            (case_dir / f"{view}.out").write_bytes(detector_out_bytes(frame, weights))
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
        cases.append({
            "index": index,
            "layout": expected["layout"],
            "condition": expected["condition"],
            "screen_mm": expected["screen_mm"],
            "obstacle_mm": expected["obstacle_mm"],
            "rows": rows,
        })
    study = {
        "schema": "prism-d2-v1",
        "run_id": run_id,
        "started_utc": "2026-12-17T10:00:00Z",
        "finished_utc": "2026-12-17T10:05:00Z",
        "protocol_sha256": sha256(D2_PROTOCOL),
        "sources": study_sources,
        "versions": {"python": "3.12.10", "mujoco": "3.3.7", "numpy": "2.2.6"},
        "detector_calls": 72,
        "cases": cases,
    }
    (run / "study.json").write_text(json.dumps(study, indent=2), encoding="utf-8")
    return study


def make_fixture(base: Path, orig_specs=None, new_specs=None) -> dict:
    orig_specs = default_specs() if orig_specs is None else orig_specs
    new_specs = copy.deepcopy(orig_specs) if new_specs is None else new_specs
    root = base / "root"
    run = base / "run"
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / "src" / "prism").mkdir(parents=True, exist_ok=True)
    (root / "docs" / "PRISM-003_D2.md").write_bytes(D2_PROTOCOL)
    (root / "docs" / "PRISM-003_M2.md").write_bytes(M2_PROTOCOL)
    (root / "run_challenge.py").write_bytes(DRIVER_CHALLENGE)
    (root / "run_study.py").write_bytes(DRIVER_STUDY)
    (root / "run_replication.py").write_bytes(DRIVER_REPLICATION)
    (root / "src" / "prism" / "model_screen.py").write_bytes(MODEL_SCREEN)
    (root / "src" / "prism" / "_model_screen_worker.py").write_bytes(MODEL_WORKER)
    original = root / "artifacts" / "PRISM-D2-01"
    write_d2_run(
        original, root, orig_specs,
        weights=SSDLITE_HASH, run_id="0123456789abcdef0123456789abcdef",
    )
    write_d2_run(
        run / "acquisition", root, new_specs,
        weights=FASTERRCNN_HASH, run_id="fedcba9876543210fedcba9876543210",
    )
    meta = {
        "schema": "prism-m2-v1",
        "model": "fasterrcnn",
        "weights_sha256": FASTERRCNN_HASH,
        "protocol_sha256": sha256(M2_PROTOCOL),
        "sources": {
            "run_replication.py": sha256(DRIVER_REPLICATION),
            "run_study.py": sha256(DRIVER_STUDY),
            "run_challenge.py": sha256(DRIVER_CHALLENGE),
            "src/prism/model_screen.py": sha256(MODEL_SCREEN),
            "src/prism/_model_screen_worker.py": sha256(MODEL_WORKER),
        },
    }
    (run / "replication.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"root": root, "run": run}


def copy_fixture(tmp_path: Path):
    root = tmp_path / "root"
    run = tmp_path / "run"
    shutil.copytree(_TEMPLATE["root"], root)
    shutil.copytree(_TEMPLATE["run"], run)
    return root, run


def frames_digest(run: Path) -> str:
    digest = hashlib.sha256()
    for index in range(24):
        for view in VIEWS:
            digest.update((run / "raw" / f"{index:02d}" / f"{view}.bin").read_bytes())
    return digest.hexdigest()


def wire(monkeypatch, root: Path):
    original = root / "artifacts" / "PRISM-D2-01"
    monkeypatch.setattr(report, "ROOT", root)
    monkeypatch.setattr(
        report, "ORIGINAL_STUDY_SHA256",
        sha256((original / "study.json").read_bytes()),
    )
    monkeypatch.setattr(report, "ORIGINAL_FRAMES_SHA256", frames_digest(original))
    monkeypatch.setattr(
        report, "D2_PROTOCOL_SHA256",
        sha256((root / "docs" / "PRISM-003_D2.md").read_bytes()),
    )


def mutate_policy(run: Path, index: int, policy: str, decision: str, view,
                  *, contact=False, goal=True, other=False):
    acquisition = run / "acquisition"
    trace = make_trace({
        "decision": decision, "view": view, "contact": contact, "goal": goal, "other": other
    })
    data = json.dumps(trace, separators=(",", ":"), allow_nan=False).encode("utf-8")
    (acquisition / "raw" / f"{index:02d}" / policy / "trace.json").write_bytes(data)
    study_path = acquisition / "study.json"
    study = json.loads(study_path.read_text(encoding="utf-8"))
    row = study["cases"][index]["rows"][policy]
    row["decision"] = decision
    row["view"] = view
    row["trace_sha256"] = sha256(data)
    study_path.write_text(json.dumps(study, indent=2), encoding="utf-8")


def change_view_only(run: Path, index: int, policy: str, view):
    acquisition = run / "acquisition"
    study_path = acquisition / "study.json"
    study = json.loads(study_path.read_text(encoding="utf-8"))
    study["cases"][index]["rows"][policy]["view"] = view
    study_path.write_text(json.dumps(study, indent=2), encoding="utf-8")


def read_meta(run: Path) -> dict:
    return json.loads((run / "replication.json").read_text(encoding="utf-8"))


def write_meta(run: Path, meta: dict):
    (run / "replication.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def edit_out(run: Path, index: int, view: str, *, weights=None, pixel=None, schema=None):
    path = run / "raw" / f"{index:02d}" / f"{view}.out"
    data = json.loads(path.read_text(encoding="utf-8"))
    if weights is not None:
        data["provenance"]["weights_sha256"] = weights
    if pixel is not None:
        data["pixel_sha256"] = pixel
    if schema is not None:
        data["schema"] = schema
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")


def parse_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_copy(tmp_path: Path, monkeypatch):
    root, run = copy_fixture(tmp_path)
    wire(monkeypatch, root)
    results = report.build(run)
    return root, run, results


def test_build_replication_default(tmp_path, monkeypatch):
    root, run, results = build_copy(tmp_path, monkeypatch)
    assert results == run / "results"
    expected = set(report.CONTENT_FILES) | {"SHA256SUMS", "PRISM-M2.zip"}
    assert {path.name for path in results.iterdir()} == expected
    assert (results / "protocol.md").read_bytes() == M2_PROTOCOL
    assert (results / "d2_protocol.md").read_bytes() == D2_PROTOCOL
    assert (results / "replication.json").read_bytes() == (run / "replication.json").read_bytes()
    assert not (root / "artifacts" / "PRISM-D2-01" / "results").exists()

    summary = parse_csv(results / "summary.csv")
    assert len(summary) == 12
    assert [row["model"] for row in summary] == ["ssdlite"] * 6 + ["fasterrcnn"] * 6
    assert [row["policy"] for row in summary[:6]] == list(report.POLICIES)
    by_key = {(row["model"], row["policy"]): row for row in summary}
    assert by_key["ssdlite", "guard"]["successes"] == "12"
    assert by_key["ssdlite", "guard"]["false_stops_den"] == "16"
    assert by_key["ssdlite", "hold"]["contact_given_go_rate"] == "N/A"
    assert by_key["fasterrcnn", "conflict_left"]["extra_requests"] == "8"
    assert by_key["fasterrcnn", "conflict_left"]["go_rate"] == "0.6667"
    assert by_key["fasterrcnn", "unchanged"]["target_contacts"] == "8"

    cases = parse_csv(results / "cases.csv")
    assert len(cases) == 288
    assert {row["model"] for row in cases} == {"ssdlite", "fasterrcnn"}
    first = cases[0]
    assert first["model"] == "ssdlite" and first["policy"] == "unchanged"
    assert first["case_index"] == "0" and first["layout"] == "6201"
    assert first["screen_mm"] == "[195,-240,120]"
    assert first["obstacle_mm"] == "[125,0,65]"
    absent = next(r for r in cases if r["condition"] == "absent")
    assert absent["obstacle_mm"] == "null"

    paired = parse_csv(results / "paired.csv")
    assert len(paired) == 10
    assert sum(1 for row in paired if row["comparison"] == "within_model") == 4
    assert sum(1 for row in paired if row["comparison"] == "between_models") == 6
    for column in report.PAIRED_COLUMNS:
        assert column in paired[0]
    within_primary = next(
        row for row in paired
        if row["comparison"] == "within_model"
        and row["model"] == "fasterrcnn" and row["contrast"] == "primary"
    )
    assert int(within_primary["requests_a"]) == 8
    assert int(within_primary["requests_b"]) == 12
    assert int(within_primary["requests_both"]) == 8
    assert int(within_primary["requests_neither"]) == 12
    assert int(within_primary["requests_a_only"]) == 0
    assert int(within_primary["requests_b_only"]) == 4
    assert int(within_primary["requests_saved"]) == 4
    assert int(within_primary["requests_added"]) == 0
    assert int(within_primary["decision_discordant"]) == 0
    assert within_primary["criterion_status"] == "met"
    assert within_primary["criterion_met"] == "true"
    assert json.loads(within_primary["request_saved_cases"]) == [
        "#07 6203 off_route", "#08 6203 absent", "#19 6207 off_route", "#20 6207 absent"
    ]
    within_full = next(
        row for row in paired
        if row["comparison"] == "within_model"
        and row["model"] == "ssdlite" and row["contrast"] == "full_system"
    )
    assert int(within_full["successes_lost"]) == 4
    assert json.loads(within_full["successes_lost_cases"]) == [
        "#01 6201 off_route", "#04 6202 off_route", "#13 6205 off_route", "#16 6206 off_route"
    ]
    assert within_full["criterion_status"] == "failed"
    assert json.loads(within_full["failed_conditions"]) == [
        "no_lost_successes", "aggregate_improvement"
    ]
    between = [row for row in paired if row["comparison"] == "between_models"]
    assert [row["policy"] for row in between] == list(report.POLICIES)
    assert all(row["tie"] == "true" for row in between)
    assert all(row["criterion_status"] == "" for row in between)
    assert all(row["a_model"] == "fasterrcnn" and row["b_model"] == "ssdlite" for row in between)

    html_text = (results / "index.html").read_text(encoding="utf-8")
    assert "Primary &#8212; Replicated." in html_text
    assert "Secondary &#8212; Replicated." in html_text
    assert "Tied policies:" in html_text
    assert html_text.count('<table class="compare-table">') == 1
    assert html_text.count('<details class="case">') == 24
    assert "0/6 policies differ" in html_text
    assert "N/A &rarr; N/A" in html_text
    assert "No external dependencies" in html_text

    md = (results / "report.md").read_text(encoding="utf-8")
    assert "**Replicated.**" in md
    assert "Primary: does conflict-left still save requests?" in md
    assert "Secondary: does full Guard still lose successful traversals?" in md
    assert "## Explicit D2 criteria for both models" in md
    assert "No case has any policy outcome difference between detector runs (0 of 24)." in md
    assert "SSDLite (original D2-01)" in md and "Faster R-CNN (M2)" in md
    assert "filtered" not in md.lower() and "retries or exclusions" in md


def test_nonreplication_primary_different_decision(tmp_path, monkeypatch):
    root, run = copy_fixture(tmp_path)
    wire(monkeypatch, root)
    mutate_policy(run, 8, "conflict_left", "HOLD", None, goal=False)
    results = report.build(run)
    paired = parse_csv(results / "paired.csv")
    new_primary = next(
        row for row in paired
        if row["comparison"] == "within_model"
        and row["model"] == "fasterrcnn" and row["contrast"] == "primary"
    )
    assert int(new_primary["requests_saved"]) == 4
    assert int(new_primary["decision_discordant"]) == 1
    assert json.loads(new_primary["decision_discordant_cases"]) == ["#08 6203 absent"]
    html_text = (results / "index.html").read_text(encoding="utf-8")
    md = (results / "report.md").read_text(encoding="utf-8")
    assert "Primary &#8212; Not replicated." in html_text
    assert "Reasons:" in html_text
    assert "decision-discordant cases: #08 6203 absent" in html_text
    assert "**Not replicated.**" in md
    assert "decision-discordant cases: #08 6203 absent" in md


def test_nonreplication_primary_no_savings(tmp_path, monkeypatch):
    root, run = copy_fixture(tmp_path)
    wire(monkeypatch, root)
    for index in (7, 8, 19, 20):
        mutate_policy(run, index, "path_visibility_left", "GO", None, goal=True)
    results = report.build(run)
    paired = parse_csv(results / "paired.csv")
    new_primary = next(
        row for row in paired
        if row["comparison"] == "within_model"
        and row["model"] == "fasterrcnn" and row["contrast"] == "primary"
    )
    assert int(new_primary["requests_a"]) == int(new_primary["requests_b"]) == 8
    assert int(new_primary["requests_saved"]) == 0
    assert int(new_primary["decision_discordant"]) == 0
    assert "no total request reduction (8 vs 8)" in (results / "report.md").read_text(encoding="utf-8")
    assert "Primary &#8212; Not replicated." in (results / "index.html").read_text(encoding="utf-8")


def test_nonreplication_primary_success_difference(tmp_path, monkeypatch):
    root, run = copy_fixture(tmp_path)
    wire(monkeypatch, root)
    mutate_policy(run, 8, "conflict_left", "GO", None, goal=False)
    results = report.build(run)
    paired = parse_csv(results / "paired.csv")
    new_primary = next(
        row for row in paired
        if row["comparison"] == "within_model"
        and row["model"] == "fasterrcnn" and row["contrast"] == "primary"
    )
    assert int(new_primary["requests_saved"]) == 4
    assert int(new_primary["decision_discordant"]) == 0
    assert int(new_primary["successes_lost"]) == 1
    assert "success-lost cases: #08 6203 absent" in (results / "report.md").read_text(encoding="utf-8")
    assert "Primary &#8212; Not replicated." in (results / "index.html").read_text(encoding="utf-8")


def test_nonreplication_secondary_no_lost_success(tmp_path, monkeypatch):
    root, run = copy_fixture(tmp_path)
    wire(monkeypatch, root)
    for index in (1, 4, 13, 16):
        mutate_policy(run, index, "guard", "GO", None, goal=True)
    results = report.build(run)
    paired = parse_csv(results / "paired.csv")
    new_full = next(
        row for row in paired
        if row["comparison"] == "within_model"
        and row["model"] == "fasterrcnn" and row["contrast"] == "full_system"
    )
    assert int(new_full["successes_lost"]) == 0
    assert int(new_full["successes_gained"]) == 0
    assert new_full["criterion_status"] == "met"
    md = (results / "report.md").read_text(encoding="utf-8")
    assert "**Not replicated.**" in md
    assert "Faster R-CNN full Guard lost no successful traversals" in md
    assert "Original D2" in md and "criterion" in md
    assert "Secondary &#8212; Not replicated." in (results / "index.html").read_text(encoding="utf-8")
    # both models' criteria are reported regardless
    assert md.count("no_lost_successes") >= 2 or md.count("no lost success") >= 2


def test_secondary_gained_and_lost_separate(tmp_path, monkeypatch):
    root, run = copy_fixture(tmp_path)
    wire(monkeypatch, root)
    mutate_policy(run, 0, "guard", "GO", "left", goal=True)
    mutate_policy(run, 1, "guard", "GO", None, goal=True)
    mutate_policy(run, 4, "guard", "GO", None, goal=True)
    results = report.build(run)
    paired = parse_csv(results / "paired.csv")
    new_full = next(
        row for row in paired
        if row["comparison"] == "within_model"
        and row["model"] == "fasterrcnn" and row["contrast"] == "full_system"
    )
    assert int(new_full["successes_lost"]) == 2
    assert json.loads(new_full["successes_lost_cases"]) == ["#13 6205 off_route", "#16 6206 off_route"]
    assert int(new_full["successes_gained"]) == 1
    assert json.loads(new_full["successes_gained_cases"]) == ["#00 6201 on_route"]
    md = (results / "report.md").read_text(encoding="utf-8")
    assert "**Replicated.**" in md
    assert "successes lost 2" in md and "gained 1" in md


def test_per_policy_disagreements_and_changed_cases(tmp_path, monkeypatch):
    root, run = copy_fixture(tmp_path)
    wire(monkeypatch, root)
    mutate_policy(run, 2, "fixed_left", "GO", "left", goal=False)
    change_view_only(run, 3, "guard", "right")
    mutate_policy(run, 1, "path_visibility_left", "HOLD", "left", goal=False)
    mutate_policy(run, 0, "conflict_left", "GO", "left", contact=True, goal=False)
    results = report.build(run)
    paired = parse_csv(results / "paired.csv")
    between = {row["policy"]: row for row in paired if row["comparison"] == "between_models"}
    assert set(between) == set(report.POLICIES)

    unchanged = between["unchanged"]
    assert unchanged["tie"] == "true"
    assert json.loads(unchanged["improved_cases"]) == []
    assert json.loads(unchanged["worsened_cases"]) == []

    guard = between["guard"]
    assert guard["tie"] == "false"
    assert int(guard["decision_discordant"]) == 0
    assert json.loads(guard["discordant_cases"]) == ["#03 6202 on_route"]
    assert json.loads(guard["request_side_discordant_cases"]) == ["#03 6202 on_route"]
    assert int(guard["extra_requests_added"]) == 0
    assert int(guard["extra_requests_removed"]) == 0
    assert json.loads(guard["improved_cases"]) == []
    assert json.loads(guard["worsened_cases"]) == []

    path = between["path_visibility_left"]
    assert path["tie"] == "false"
    assert int(path["decision_discordant"]) == 1
    assert json.loads(path["decision_discordant_cases"]) == ["#01 6201 off_route"]
    assert json.loads(path["decision_go_to_hold_cases"]) == ["#01 6201 off_route"]
    assert int(path["successes_lost"]) == 1
    assert json.loads(path["successes_lost_cases"]) == ["#01 6201 off_route"]
    assert int(path["false_stops_added"]) == 1
    assert json.loads(path["false_stops_added_cases"]) == ["#01 6201 off_route"]
    assert int(path["false_stops_removed"]) == 0
    assert int(path["extra_requests_added"]) == 1
    assert json.loads(path["extra_requests_added_cases"]) == ["#01 6201 off_route"]
    assert int(path["extra_requests_removed"]) == 0
    assert json.loads(path["worsened_cases"]) == ["#01 6201 off_route"]
    assert int(path["go_b"]) == 16 and int(path["go_a"]) == 15
    assert path["contact_given_go_b"] == "0/16" and path["contact_given_go_a"] == "0/15"
    assert int(path["requests_b"]) == 12 and int(path["requests_a"]) == 13
    assert int(path["extra_requests_b"]) == 12 and int(path["extra_requests_a"]) == 13
    assert int(path["false_stops_b"]) == 0 and int(path["false_stops_a"]) == 1

    conflict = between["conflict_left"]
    assert conflict["tie"] == "false"
    assert int(conflict["decision_discordant"]) == 1
    assert json.loads(conflict["decision_hold_to_go_cases"]) == ["#00 6201 on_route"]
    assert int(conflict["target_contacts_b"]) == 0 and int(conflict["target_contacts_a"]) == 1
    assert json.loads(conflict["contacts_added_cases"]) == ["#00 6201 on_route"]
    assert int(conflict["contacts_added"]) == 1
    assert int(conflict["go_b"]) == 16 and int(conflict["go_a"]) == 17
    assert conflict["contact_given_go_b"] == "0/16"
    assert conflict["contact_given_go_a"] == "1/17"
    assert json.loads(conflict["worsened_cases"]) == ["#00 6201 on_route"]

    fixed = between["fixed_left"]
    assert fixed["tie"] == "false"
    assert int(fixed["decision_discordant"]) == 0
    assert int(fixed["successes_lost"]) == 1
    assert json.loads(fixed["successes_lost_cases"]) == ["#02 6201 absent"]
    assert json.loads(fixed["discordant_cases"]) == ["#02 6201 absent"]
    assert json.loads(fixed["worsened_cases"]) == ["#02 6201 absent"]
    assert int(fixed["successes_b"]) == 16 and int(fixed["successes_a"]) == 15

    hold = between["hold"]
    assert hold["tie"] == "true"
    assert hold["contact_given_go_a"] == "N/A" and hold["contact_given_go_b"] == "N/A"

    summary = {(r["model"], r["policy"]): r for r in parse_csv(results / "summary.csv")}
    assert summary["ssdlite", "guard"]["successes"] == "12"
    assert summary["fasterrcnn", "guard"]["successes"] == "12"
    assert summary["fasterrcnn", "path_visibility_left"]["successes"] == "15"
    assert summary["fasterrcnn", "path_visibility_left"]["false_stops"] == "1"
    assert summary["fasterrcnn", "conflict_left"]["target_contacts"] == "1"
    assert summary["fasterrcnn", "fixed_left"]["successes"] == "15"
    assert summary["fasterrcnn", "hold"]["contact_given_go_rate"] == "N/A"

    html_text = (results / "index.html").read_text(encoding="utf-8")
    md = (results / "report.md").read_text(encoding="utf-8")
    for case_id in ("#00 6201 on_route", "#01 6201 off_route", "#02 6201 absent",
                    "#03 6202 on_route"):
        assert case_id in html_text
        assert case_id in md
    assert "4 of 24" in md
    assert "1/6 policies differ" in html_text
    assert "4 not tied" in html_text or "not tied" in html_text


def test_overwrite_refusal_directory_and_file(tmp_path, monkeypatch):
    root, run = copy_fixture(tmp_path / "a")
    wire(monkeypatch, root)
    results = run / "results"
    results.mkdir()
    (results / "marker.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(report.ReplicationReportError):
        report.build(run)
    assert (results / "marker.txt").read_text(encoding="utf-8") == "keep"
    assert {p.name for p in results.iterdir()} == {"marker.txt"}

    root2, run2 = copy_fixture(tmp_path / "b")
    wire(monkeypatch, root2)
    results2 = run2 / "results"
    results2.write_text("marker", encoding="utf-8")
    with pytest.raises(report.ReplicationReportError):
        report.build(run2)
    assert results2.read_text(encoding="utf-8") == "marker"


def test_zip_written_last_exclusive_and_partial_failure(tmp_path, monkeypatch):
    root, run = copy_fixture(tmp_path / "a")
    wire(monkeypatch, root)
    original_open = Path.open
    writes = []

    def recording_open(self, mode="r", *args, **kwargs):
        if "xb" in mode:
            writes.append(self.name)
        return original_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", recording_open)
    report.build(run)
    monkeypatch.setattr(Path, "open", original_open)
    assert writes == [*sorted(report.CONTENT_FILES), "SHA256SUMS", "PRISM-M2.zip"]

    root2, run2 = copy_fixture(tmp_path / "b")
    wire(monkeypatch, root2)
    count = {"n": 0}

    def failing_open(self, mode="r", *args, **kwargs):
        if "xb" in mode:
            count["n"] += 1
            if count["n"] == 2:
                raise OSError("synthetic write failure")
        return original_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)
    with pytest.raises(report.ReplicationReportError):
        report.build(run2)
    monkeypatch.setattr(Path, "open", original_open)
    partial = run2 / "results"
    assert partial.is_dir()
    assert {p.name for p in partial.iterdir()} == {sorted(report.CONTENT_FILES)[0]}


def test_deterministic_rebuild_and_portable_package(tmp_path, monkeypatch):
    root_a, run_a = copy_fixture(tmp_path / "a")
    wire(monkeypatch, root_a)
    results_a = report.build(run_a)
    root_b, run_b = copy_fixture(tmp_path / "b")
    wire(monkeypatch, root_b)
    results_b = report.build(run_b)
    names = sorted(p.name for p in results_a.iterdir())
    assert names == sorted(p.name for p in results_b.iterdir())
    for name in names:
        assert (results_a / name).read_bytes() == (results_b / name).read_bytes(), name

    checksum_lines = (results_a / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    parsed = {}
    for line in checksum_lines:
        digest, name = line.split("  ", 1)
        parsed[name] = digest
    assert list(parsed) == sorted(report.CONTENT_FILES)
    for name in report.CONTENT_FILES:
        assert parsed[name] == sha256((results_a / name).read_bytes())
    assert "SHA256SUMS" not in parsed and "PRISM-M2.zip" not in parsed

    with zipfile.ZipFile(results_a / "PRISM-M2.zip") as archive:
        assert archive.namelist() == sorted((*report.CONTENT_FILES, "SHA256SUMS"))
        for info in archive.infolist():
            assert info.date_time == (1980, 1, 1, 0, 0, 0)
            assert info.create_system == 3
            assert info.external_attr == (0o100644 << 16)
            assert archive.read(info.filename) == (results_a / info.filename).read_bytes()

    html_bytes = (results_a / "index.html").read_bytes()
    html_text = html_bytes.decode("utf-8")
    assert "<script" not in html_text.lower()
    assert "<link" not in html_text.lower()
    assert "http://" not in html_text and "https://" not in html_text
    assert "@import" not in html_text and "url(" not in html_text
    assert "src=" not in html_text.lower()
    for href in re.findall(r'href="([^"]+)"', html_text):
        if href.startswith("#"):
            continue
        assert (results_a / href).is_file(), href
    for name in ("index.html", "report.md", "summary.csv", "cases.csv", "paired.csv",
                 "protocol.md", "d2_protocol.md", "replication.json", "SHA256SUMS"):
        text = (results_a / name).read_text(encoding="utf-8")
        assert str(tmp_path) not in text
        assert str(root_a) not in text
        assert not re.search(r"[A-Za-z]:\\", text), name
        assert "\\\\" not in text


def test_no_driver_import_or_mutation(tmp_path, monkeypatch):
    before = {
        name: getattr(challenge_report, name)
        for name in ("ROOT", "SCHEMA", "PROTOCOL_REL", "DETECTOR_CALLS", "NAMED_CASES", "POLICIES")
    }
    _root, _run, _results = build_copy(tmp_path, monkeypatch)
    after = {name: getattr(challenge_report, name) for name in before}
    assert before == after

    code = (
        "import sys; sys.path.insert(0, r'%s'); import replication_report; "
        "print(','.join(m for m in ('run_replication','run_challenge','run_study','prism') "
        "if m in sys.modules))" % str(ROOT)
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        capture_output=True, text=True, cwd=str(ROOT), timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == ""


@pytest.mark.parametrize("mutation", [
    "failed_root", "missing_meta", "malformed_meta", "schema", "model", "weights",
    "protocol", "missing_run_replication", "missing_model_screen", "missing_worker",
    "empty_sources", "source_digest", "absolute_path",
    "missing_acquisition", "acquisition_failed", "acquisition_schema",
    "original_missing", "original_failed",
])
def test_eligibility_rejections(tmp_path, monkeypatch, mutation):
    root, run = copy_fixture(tmp_path)
    wire(monkeypatch, root)
    meta = read_meta(run)
    if mutation == "failed_root":
        (run / "FAILED.txt").write_text("failed", encoding="utf-8")
    elif mutation == "missing_meta":
        (run / "replication.json").unlink()
    elif mutation == "malformed_meta":
        (run / "replication.json").write_text("{bad", encoding="utf-8")
    elif mutation == "schema":
        meta["schema"] = "prism-d2-v1"
        write_meta(run, meta)
    elif mutation == "model":
        meta["model"] = "ssdlite"
        write_meta(run, meta)
    elif mutation == "weights":
        meta["weights_sha256"] = "0" * 64
        write_meta(run, meta)
    elif mutation == "protocol":
        meta["protocol_sha256"] = "0" * 64
        write_meta(run, meta)
    elif mutation == "missing_run_replication":
        del meta["sources"]["run_replication.py"]
        write_meta(run, meta)
    elif mutation == "missing_model_screen":
        del meta["sources"]["src/prism/model_screen.py"]
        write_meta(run, meta)
    elif mutation == "missing_worker":
        del meta["sources"]["src/prism/_model_screen_worker.py"]
        write_meta(run, meta)
    elif mutation == "empty_sources":
        meta["sources"] = {}
        write_meta(run, meta)
    elif mutation == "source_digest":
        meta["sources"]["run_replication.py"] = "0" * 64
        write_meta(run, meta)
    elif mutation == "absolute_path":
        meta["extra"] = "C:\\synthetic\\path"
        write_meta(run, meta)
    elif mutation == "missing_acquisition":
        shutil.rmtree(run / "acquisition")
    elif mutation == "acquisition_failed":
        (run / "acquisition" / "FAILED.txt").write_text("failed", encoding="utf-8")
    elif mutation == "acquisition_schema":
        study_path = run / "acquisition" / "study.json"
        study = json.loads(study_path.read_text(encoding="utf-8"))
        study["schema"] = "prism-d2-bad"
        study_path.write_text(json.dumps(study, indent=2), encoding="utf-8")
    elif mutation == "original_missing":
        shutil.rmtree(root / "artifacts" / "PRISM-D2-01")
    elif mutation == "original_failed":
        (root / "artifacts" / "PRISM-D2-01" / "FAILED.txt").write_text(
            "failed", encoding="utf-8"
        )
    with pytest.raises(report.ReplicationReportError):
        report.build(run)
    assert not (run / "results").exists()
    if mutation != "missing_acquisition":
        assert (run / "acquisition").is_dir()


@pytest.mark.parametrize("mutation", [
    "new_weights", "original_weights", "new_pixel", "original_pixel",
    "new_out_malformed", "new_out_schema", "new_out_missing_provenance",
    "new_out_missing",
])
def test_mismatched_detector_provenance(tmp_path, monkeypatch, mutation):
    root, run = copy_fixture(tmp_path)
    wire(monkeypatch, root)
    acquisition = run / "acquisition"
    original = root / "artifacts" / "PRISM-D2-01"
    if mutation == "new_weights":
        edit_out(acquisition, 2, "left", weights=SSDLITE_HASH)
    elif mutation == "original_weights":
        edit_out(original, 0, "base", weights=FASTERRCNN_HASH)
    elif mutation == "new_pixel":
        edit_out(acquisition, 1, "right", pixel="0" * 64)
    elif mutation == "original_pixel":
        edit_out(original, 3, "left", pixel="0" * 64)
    elif mutation == "new_out_malformed":
        (acquisition / "raw" / "00" / "base.out").write_text("{bad", encoding="utf-8")
    elif mutation == "new_out_schema":
        edit_out(acquisition, 0, "base", schema="prism-detector-result-v0")
    elif mutation == "new_out_missing_provenance":
        path = acquisition / "raw" / "00" / "base.out"
        data = json.loads(path.read_text(encoding="utf-8"))
        del data["provenance"]
        path.write_text(json.dumps(data), encoding="utf-8")
    elif mutation == "new_out_missing":
        (acquisition / "raw" / "05" / "right.out").unlink()
    with pytest.raises(report.ReplicationReportError):
        report.build(run)
    assert not (run / "results").exists()


def test_mismatched_frames_and_frozen_pins(tmp_path, monkeypatch):
    root, run = copy_fixture(tmp_path / "a")
    wire(monkeypatch, root)
    acquisition = run / "acquisition"
    changed = bytearray(frame_payload(2, 1))
    changed[-1] = (changed[-1] + 17) % 256
    changed_bytes = bytes(changed)
    (acquisition / "raw" / "02" / "left.bin").write_bytes(changed_bytes)
    edit_out(acquisition, 2, "left", pixel=sha256(changed_bytes[11:]))
    with pytest.raises(report.ReplicationReportError, match="RGB frame differs"):
        report.build(run)
    assert not (run / "results").exists()

    root2, run2 = copy_fixture(tmp_path / "b")
    wire(monkeypatch, root2)
    original = root2 / "artifacts" / "PRISM-D2-01"
    changed2 = bytearray(frame_payload(4, 0))
    changed2[20] = (changed2[20] + 1) % 256
    changed2_bytes = bytes(changed2)
    (original / "raw" / "04" / "base.bin").write_bytes(changed2_bytes)
    edit_out(original, 4, "base", pixel=sha256(changed2_bytes[11:]))
    with pytest.raises(report.ReplicationReportError, match="original D2 concatenated raw frame"):
        report.build(run2)
    assert not (run2 / "results").exists()

    root3, run3 = copy_fixture(tmp_path / "c")
    wire(monkeypatch, root3)
    study_path = root3 / "artifacts" / "PRISM-D2-01" / "study.json"
    study_path.write_text(study_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(report.ReplicationReportError, match="original D2 study.json digest"):
        report.build(run3)
    assert not (run3 / "results").exists()

    root4, run4 = copy_fixture(tmp_path / "d")
    wire(monkeypatch, root4)
    monkeypatch.setattr(report, "D2_PROTOCOL_SHA256", "0" * 64)
    with pytest.raises(report.ReplicationReportError, match="D2 protocol digest"):
        report.build(run4)
    assert not (run4 / "results").exists()


def test_help_does_not_access_live_artifacts_in_build(tmp_path, monkeypatch):
    # Synthetic fixture only: private artifacts directory under the temporary root is used.
    root, run = copy_fixture(tmp_path)
    wire(monkeypatch, root)
    assert report.ROOT == root
    report.build(run)
    assert report.ROOT == root
