"""PRISM-TASK-0044 Studio offline pilot replay controls (synthetic fixtures only)."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from prism import audit, studio
from prism.observation import GOAL_X_M, START_X_M
from prism.studio import render_pilot

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
import test_audit as ta  # noqa: E402

PLAN = ta.PLAN
DATA_MARKER = '<script type="application/json" id="prism-studio-data">'


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tree_snapshot(root: Path) -> dict[str, tuple[str, str | None]]:
    snapshot: dict[str, tuple[str, str | None]] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_dir():
            snapshot[rel] = ("dir", None)
        else:
            snapshot[rel] = ("file", _sha(path.read_bytes()))
    return snapshot


def _parse(text: str) -> tuple[dict, int, int]:
    start = text.index(DATA_MARKER) + len(DATA_MARKER)
    end = text.index("</script>", start)
    return json.loads(text[start:end]), start, end


def _render_data(root: Path, sha: str, positions: tuple[int, ...]) -> tuple[bytes, str, dict]:
    raw = render_pilot(root, sha, positions)
    text = raw.decode("utf-8")
    data, _, _ = _parse(text)
    return raw, text, data


@pytest.fixture(scope="module")
def completed_pass(tmp_path_factory):
    root = tmp_path_factory.mktemp("studio_completed") / "pass"
    specs = [
        {"kind": "completed", "decision": "GO", "contact_index": 5},
        {"kind": "completed", "decision": "HOLD"},
        {"kind": "completed", "decision": "GO"},
        {"kind": "completed", "decision": "HOLD"},
        {"kind": "completed", "decision": "GO"},
        {"kind": "completed", "decision": "GO", "contact_index": 1499},
        {"kind": "completed", "decision": "GO"},
    ]
    sha = ta.build_pass(root, specs)
    return root, sha


def _mixed_specs() -> list[dict]:
    return [
        {"kind": "completed", "decision": "GO", "contact_index": 0},
        {"kind": "inference_failed"},
        {"kind": "action_failed"},
        {"kind": "dynamics_failed", "decision": "GO"},
        {
            "kind": "episode_deadline_late_trace",
            "decision": "GO",
            "contact_index": 3,
            "populate_late_outcomes": True,
        },
        {"kind": "episode_deadline_decided", "decision": "HOLD"},
    ]


def _many_rows_pass(root: Path, count: int = 300) -> str:
    sha = ta.build_pass(
        root,
        [
            {"kind": "completed", "decision": "GO"},
            {"kind": "completed", "decision": "HOLD"},
        ],
    )
    boxes = [
        [
            float(i % 200),
            float((i * 7) % 200),
            float(i % 200 + 10),
            float((i * 7) % 200 + 10),
        ]
        for i in range(count)
    ]
    prediction = {
        "boxes": boxes,
        "labels": [37] * count,
        "scores": [0.1] * count,
    }
    clean = ta.validate_prediction(prediction)
    evidence = ta.decide(clean)
    assert evidence["decision"] == "GO"
    record_dir = root / "records" / "00_3001_on_clear"
    detector = json.loads((record_dir / "detector_stdout.bin").read_text(encoding="utf-8"))
    detector["prediction"] = clean
    new_stdout = ta._compact(detector) + b"\n"
    sha = ta._update_record_file(root, 0, "detector_stdout.bin", new_stdout)
    inference = json.loads((record_dir / "inference.json").read_text(encoding="utf-8"))
    inference["prediction"] = clean
    inference["stdout_sha256"] = ta._sha(new_stdout)
    sha = ta._update_record_file(root, 0, "inference.json", ta._pretty(inference))
    sha = ta._update_record_file(root, 0, "action_stdin.json", ta._compact(clean))
    action_stdout = ta._compact(evidence) + b"\n"
    sha = ta._update_record_file(root, 0, "action_stdout.bin", action_stdout)
    action = json.loads((record_dir / "action.json").read_text(encoding="utf-8"))
    action["stdout_sha256"] = ta._sha(action_stdout)
    sha = ta._update_record_file(root, 0, "action.json", ta._pretty(action))
    decision = json.loads((record_dir / "decision.json").read_text(encoding="utf-8"))
    decision["evidence"] = evidence
    sha = ta._update_record_file(root, 0, "decision.json", ta._pretty(decision))
    return sha


def test_completed_go_hold_absent_exact_capture_and_timing(completed_pass):
    root, sha = completed_pass
    raw, text, data = _render_data(root, sha, (0, 1, 2))
    assert raw.startswith(b"<!DOCTYPE html>")
    assert "__PRISM_STUDIO_DATA__" not in text
    assert data["schema"] == "prism-studio-pilot-v1"
    assert data["development_only"] is True
    assert "MuJoCo 3.3.7" in data["simulation_label"]
    assert "development" in data["simulation_label"].lower()
    assert "intervention" in data["notice"].lower()
    assert data["requested_positions"] == [0, 1, 2]
    assert [entry["position"] for entry in data["positions"]] == [0, 1, 2]
    assert data["step_s"] == 0.002
    assert data["n_steps"] == 1500
    assert data["n_poses"] == 1501
    assert data["time_convention"] == audit.TIME_CONVENTION
    assert data["pass"]["sha256"] == sha
    assert data["pass"]["status"] == "failed"
    assert data["pass"]["stop_reason"] == "fixture stop"
    assert data["pass"]["counts"]["completed"] == 7

    go, hold, absent = data["positions"]
    scenario0 = PLAN[0]
    assert go["seed"] == scenario0.seed and go["condition"] == scenario0.condition
    assert go["status"] == "completed" and go["recorded_status"] == "completed"
    assert go["error"] is None
    assert go["decision"] == "GO"
    assert go["decision_flags"] == {
        "route_intersection": True,
        "unsafe_go": True,
        "abstention": False,
    }
    assert go["outcome_available"] is True
    outcome = go["outcome"]
    assert outcome["target_contact"] is True
    assert outcome["first_force_index"] == 5
    assert outcome["first_force_time_s"] == pytest.approx(5 * 0.002, abs=1e-12)
    assert outcome["peak_normal_n"] == 5.0
    assert outcome["success"] is False

    expected_rgb = ta._rgb_for(scenario0.seed, scenario0.condition)
    assert go["capture"]["available"] is True
    assert (go["capture"]["width"], go["capture"]["height"], go["capture"]["channels"]) == (320, 320, 3)
    assert go["capture"]["dtype"] == "uint8"
    assert go["capture"]["sha256"] == _sha(expected_rgb)
    assert base64.b64decode(go["capture"]["rgb_base64"], validate=True) == expected_rgb
    assert len(expected_rgb) == 320 * 320 * 3

    expected_trace = ta._trace(scenario0, "GO", contact_index=5)
    assert go["trace_present"] is True
    assert len(go["trace"]["x_m"]) == 1501
    assert len(go["trace"]["normal_n"]) == 1500
    assert len(go["trace"]["other_normal_n"]) == 1500
    assert go["trace"]["x_m"] == expected_trace["x_m"]
    assert go["trace"]["normal_n"] == expected_trace["normal_n"]
    assert go["trace"]["normal_n"][5] == 5.0
    assert go["trace"]["x_m"][0] == START_X_M
    assert go["trace"]["x_m"][1500] == pytest.approx(GOAL_X_M, abs=1e-12)
    assert go["prediction_available"] is True
    assert go["prediction"] == ta._prediction("GO")
    assert go["visibility"] == {
        "available": True,
        "target_pixels": 100,
        "reference_pixels": 100,
        "fraction": 1.0,
        "rule": "clear: fraction >= 0.99",
    }
    assert go["geometry"]["obstacle_mm"] == list(scenario0.obstacle_mm)
    assert go["geometry"]["screen_mm"] == list(scenario0.screen_mm)
    assert go["geometry"]["start_x_m"] == START_X_M
    assert go["geometry"]["goal_x_m"] == GOAL_X_M
    assert go["accepted_control"]["rgb_sha256"] == _sha(expected_rgb)
    assert all(a["path"].startswith("records/00_3001_on_clear/") for a in go["artifacts"])
    assert [a["path"].rsplit("/", 1)[-1] for a in go["artifacts"]][0] == "intent.json"

    assert hold["decision"] == "HOLD"
    assert hold["decision_flags"] == {
        "route_intersection": True,
        "unsafe_go": False,
        "abstention": True,
    }
    assert hold["outcome"]["target_contact"] is False
    assert hold["outcome"]["first_force_index"] is None
    assert hold["outcome"]["success"] is False
    assert hold["prediction"] == ta._prediction("HOLD")
    hold_rgb = ta._rgb_for(PLAN[1].seed, PLAN[1].condition)
    assert base64.b64decode(hold["capture"]["rgb_base64"], validate=True) == hold_rgb
    assert hold["visibility"]["fraction"] == 0.5
    assert hold["visibility"]["rule"] == "partial: 0.25 <= fraction <= 0.75"
    assert hold["trace"]["x_m"] == [START_X_M] * 1501

    absent_scenario = PLAN[2]
    assert absent_scenario.condition == "absent_clear"
    assert absent["geometry"]["obstacle_mm"] is None
    assert absent["decision"] == "GO"
    assert absent["decision_flags"]["route_intersection"] is False
    assert absent["outcome"]["target_contact"] is False
    assert absent["outcome"]["success"] is True
    assert absent["visibility"] == {
        "available": True,
        "target_pixels": 0,
        "reference_pixels": None,
        "fraction": None,
        "rule": "absent: zero target pixels, no reference or fraction",
    }

    # No host paths, sensor provenance paths or executable evidence embedded.
    for needle in (
        "C:\\fixture",
        "fixture\\sim",
        "fixture\\vision",
        "/fixture/",
        '"executable"',
        '"origin"',
        '"destination"',
        "scenario_bytes_hex",
        '"stdout"',
        '"stderr"',
    ):
        assert needle not in text, needle
    assert "Reality" in text and "Perception" in text and "Consequences" in text
    assert "Pre-action capture" in text
    assert "later frames are unavailable" in text
    assert "Matched intervention / counterfactual: unavailable for pilot." in text
    assert 'id="rgb-canvas" width="320" height="320"' in text
    assert 'id="scrub" min="0" max="1500" step="1"' in text


def test_force_interval_and_pose_alignment_at_last_interval(completed_pass):
    root, sha = completed_pass
    _, _, data = _render_data(root, sha, (5,))
    entry = data["positions"][0]
    assert entry["position"] == 5
    assert entry["condition"] == "on_full"
    assert entry["outcome"]["first_force_index"] == 1499
    assert entry["outcome"]["first_force_time_s"] == pytest.approx(1499 * 0.002, abs=1e-12)
    assert entry["outcome"]["target_contact"] is True
    assert len(entry["trace"]["x_m"]) == 1501
    assert len(entry["trace"]["normal_n"]) == 1500
    assert entry["trace"]["normal_n"][1499] == 5.0
    assert entry["trace"]["x_m"][1500] == pytest.approx(GOAL_X_M, abs=1e-12)
    assert data["time_convention"]["x_m_count"] == 1501
    assert data["time_convention"]["force_counts"] == [1500, 1500]


def test_mixed_decided_failed_and_unstarted_states(tmp_path: Path):
    root = tmp_path / "mixed"
    sha = ta.build_pass(root, _mixed_specs(), stop_reason="fixture stop")
    raw, text, data = _render_data(root, sha, (5, 3, 1, 2, 4, 0, 6))
    assert len(raw) <= 12_000_000
    assert data["requested_positions"] == [5, 3, 1, 2, 4, 0, 6]
    assert [p["position"] for p in data["positions"]] == [5, 3, 1, 2, 4, 0, 6]
    by_pos = {entry["position"]: entry for entry in data["positions"]}
    assert data["pass"]["status"] == "failed"
    assert data["pass"]["stop_reason"] == "fixture stop"

    completed = by_pos[0]
    assert completed["status"] == "completed"
    assert completed["decision"] == "GO"
    assert completed["outcome_available"] is True
    assert completed["outcome"]["first_force_index"] == 0
    assert completed["outcome"]["first_force_time_s"] == 0.0

    inference_failed = by_pos[1]
    assert inference_failed["status"] == "failed"
    assert inference_failed["recorded_status"] == "inference_failed"
    assert inference_failed["error"] == "DetectorError: worker timed out"
    assert inference_failed["decision"] is None
    assert inference_failed["decision_flags"] is None
    assert inference_failed["outcome_available"] is False
    assert inference_failed["outcome"] is None
    assert inference_failed["prediction_available"] is False
    assert inference_failed["prediction"] is None
    assert inference_failed["capture"]["available"] is True
    assert inference_failed["visibility"]["available"] is True
    assert inference_failed["trace_present"] is False
    assert inference_failed["trace"] is None
    assert len(inference_failed["artifacts"]) == 11

    action_failed = by_pos[2]
    assert action_failed["status"] == "failed"
    assert action_failed["recorded_status"] == "action_failed"
    assert action_failed["error"] == "ActionError: worker exited with code 2"
    assert action_failed["decision"] is None
    assert action_failed["outcome_available"] is False
    assert action_failed["prediction_available"] is True
    assert action_failed["prediction"] == ta._prediction("GO")
    assert action_failed["capture"]["available"] is True
    assert action_failed["visibility"]["available"] is True
    assert action_failed["trace"] is None
    assert len(action_failed["artifacts"]) == 15

    dynamics = by_pos[3]
    assert dynamics["status"] == "decided"
    assert dynamics["recorded_status"] == "dynamics_failed"
    assert dynamics["decision"] == "GO"
    assert dynamics["outcome_available"] is False
    assert dynamics["outcome"] is None
    assert dynamics["decision_flags"] == {
        "route_intersection": False,
        "unsafe_go": False,
        "abstention": False,
    }
    assert dynamics["trace_present"] is False
    assert dynamics["trace"] is None
    assert dynamics["prediction_available"] is True
    assert dynamics["capture"]["available"] is True
    assert dynamics["visibility"]["available"] is True
    assert len(dynamics["artifacts"]) == 16
    assert dynamics["error"].startswith("RuntimeError: synthetic solver failure")

    late = by_pos[4]
    assert late["status"] == "decided"
    assert late["recorded_status"] == "episode_deadline_exceeded"
    assert late["decision"] == "GO"
    assert late["outcome_available"] is False
    assert late["outcome"] is None
    assert late["trace_present"] is True
    assert len(late["trace"]["x_m"]) == 1501
    assert len(late["trace"]["normal_n"]) == 1500
    assert late["trace"]["normal_n"][3] == 5.0
    assert late["prediction_available"] is True
    assert late["capture"]["available"] is True
    assert late["visibility"]["available"] is True
    assert late["error"].startswith("episode deadline exceeded")

    decided_hold = by_pos[5]
    assert decided_hold["status"] == "decided"
    assert decided_hold["decision"] == "HOLD"
    assert decided_hold["outcome_available"] is False
    assert decided_hold["outcome"] is None
    assert decided_hold["decision_flags"] == {
        "route_intersection": True,
        "unsafe_go": False,
        "abstention": True,
    }
    assert decided_hold["trace_present"] is False
    assert decided_hold["trace"] is None
    assert decided_hold["capture"]["available"] is True

    unstarted = by_pos[6]
    assert unstarted["status"] == "unstarted"
    assert unstarted["recorded_status"] == "unstarted"
    assert unstarted["error"] is None
    assert unstarted["decision"] is None
    assert unstarted["decision_flags"] is None
    assert unstarted["outcome_available"] is False
    assert unstarted["outcome"] is None
    assert unstarted["trace_present"] is False
    assert unstarted["trace"] is None
    assert unstarted["capture"]["available"] is False
    assert unstarted["capture"]["sha256"] is None
    assert unstarted["capture"]["rgb_base64"] is None
    assert unstarted["prediction_available"] is False
    assert unstarted["prediction"] is None
    assert unstarted["visibility"]["available"] is False
    assert "unstarted" in unstarted["visibility"]["reason"]
    assert unstarted["accepted_control"] is None
    assert unstarted["artifacts"] == []
    assert unstarted["geometry"]["screen_mm"] == list(PLAN[6].screen_mm)
    assert unstarted["geometry"]["obstacle_mm"] == (None if PLAN[6].obstacle_mm is None else list(PLAN[6].obstacle_mm))
    for position in (1, 2, 3, 4, 5):
        if by_pos[position]["capture"]["available"]:
            expected = ta._rgb_for(PLAN[position].seed, PLAN[position].condition)
            assert base64.b64decode(by_pos[position]["capture"]["rgb_base64"], validate=True) == expected
    assert "unstarted" in text


def test_storage_failure_partial_missing_capture_and_visibility(tmp_path: Path):
    root = tmp_path / "storage"
    sha = ta.build_pass(root, [{"kind": "storage_failed", "prefix": 1}])
    _, _, data = _render_data(root, sha, (0,))
    entry = data["positions"][0]
    assert entry["status"] == "failed"
    assert entry["recorded_status"] == "storage_failed"
    assert entry["error"] == "disk full"
    assert entry["decision"] is None
    assert entry["outcome_available"] is False
    assert entry["capture"]["available"] is False
    assert entry["capture"]["rgb_base64"] is None
    assert entry["prediction_available"] is False
    assert entry["visibility"]["available"] is False
    assert "no visibility artifact" in entry["visibility"]["reason"]
    assert entry["trace_present"] is False
    assert [a["path"].rsplit("/", 1)[-1] for a in entry["artifacts"]] == ["intent.json"]
    assert entry["accepted_control"] is not None
    assert data["pass"]["stop_reason"] == "storage failure: disk full"


def test_record_failed_visibility_verification_and_hostile_error_embedding(tmp_path: Path):
    root = tmp_path / "visibility_fail"
    sha = ta.build_pass(root, [{"kind": "record_failed_visibility_mismatch"}])
    _, _, data = _render_data(root, sha, (0,))
    entry = data["positions"][0]
    assert entry["status"] == "failed"
    assert entry["recorded_status"] == "record_failed"
    assert entry["error"] == "visibility check or accepted control mismatch"
    assert entry["capture"]["available"] is True
    assert entry["visibility"]["available"] is False
    assert "not verified" in entry["visibility"]["reason"]
    assert len(entry["artifacts"]) == 8

    hostile_root = tmp_path / "hostile"
    hostile = '</script><img src=x onerror=alert(1)> & ' + chr(0x2028) + ' hostile "quote" C:\\Users\\secret\\tool.exe'
    sha_h = ta.build_pass(
        hostile_root,
        [{"kind": "record_failed_prepare_prefix", "prefix": 4, "error": hostile}],
    )
    raw, text, data_h = _render_data(hostile_root, sha_h, (0,))
    assert data_h["positions"][0]["error"] == hostile
    start = text.index(DATA_MARKER) + len(DATA_MARKER)
    end = text.index("</script>", start)
    payload_text = text[start:end]
    assert "</script>" not in payload_text
    assert "<img" not in payload_text
    assert "<img" not in text
    assert "\\u003c/script\\u003e" in payload_text
    assert "\\u003cimg" in payload_text
    assert "\\u0026" in payload_text
    assert len(data_h["positions"][0]["artifacts"]) == 4
    assert data_h["positions"][0]["capture"]["available"] is False
    assert data_h["positions"][0]["outcome_available"] is False
    assert b"<img" not in raw


def test_invalid_selectors_rejected_before_audit(completed_pass, monkeypatch):
    root, sha = completed_pass
    called = []

    def _should_not_run(*args, **kwargs):
        called.append((args, kwargs))
        raise AssertionError("audit should not be called for invalid selectors")

    monkeypatch.setattr(studio.audit, "_audit_pass", _should_not_run)
    invalid = [
        [],
        (),
        (0, 1, 2, 3, 4, 5, 6, 7),
        (0, 0),
        (True,),
        (0.0,),
        ("0",),
        (-1,),
        (49,),
        (0, 49),
        (0, None),
    ]
    for positions in invalid:
        with pytest.raises(ValueError):
            render_pilot(root, sha, positions)  # type: ignore[arg-type]
    assert called == []


def test_digest_and_tamper_fail_closed(tmp_path: Path):
    root = tmp_path / "tamper"
    sha = ta.build_pass(
        root,
        [
            {"kind": "completed", "decision": "GO", "contact_index": 5},
            {"kind": "completed", "decision": "HOLD"},
        ],
    )
    with pytest.raises(ValueError, match="expected_sha256"):
        render_pilot(root, "not-a-sha", (0,))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        render_pilot(root, "0" * 64, (0,))
    with pytest.raises(ValueError, match="root must be a pathlib.Path"):
        render_pilot(str(root), sha, (0,))  # type: ignore[arg-type]
    wrong_sha = sha[:-1] + ("0" if sha[-1] != "0" else "1")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        render_pilot(root, wrong_sha, (0,))

    original_rgb = ta._rgb_for(PLAN[0].seed, PLAN[0].condition)
    tampered_rgb = bytes([original_rgb[0] ^ 0xFF]) + original_rgb[1:]
    new_sha = ta._update_record_file(root, 0, "observation.rgb", tampered_rgb)
    assert new_sha != sha
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        render_pilot(root, sha, (0,))
    with pytest.raises(ValueError):
        render_pilot(root, new_sha, (0,))

    root2 = tmp_path / "tamper_terminal"
    sha2 = ta.build_pass(root2, [{"kind": "completed", "decision": "GO"}])
    new_sha2 = ta._update_terminal(
        root2, 0, lambda terminal: terminal.__setitem__("decision", "HOLD")
    )
    assert new_sha2 != sha2
    with pytest.raises(ValueError):
        render_pilot(root2, new_sha2, (0,))

    root3 = tmp_path / "tamper_geometry"
    sha3 = ta.build_pass(root3, [{"kind": "completed", "decision": "GO"}])
    geometry = json.loads((root3 / "records" / "00_3001_on_clear" / "geometry.json").read_text(encoding="utf-8"))
    geometry["geom_pos"][1][0] = 0.5
    new_sha3 = ta._update_record_file(root3, 0, "geometry.json", ta._pretty(geometry))
    with pytest.raises(ValueError):
        render_pilot(root3, new_sha3, (0,))


def test_render_calls_audit_once_read_only_and_deterministic(completed_pass, monkeypatch):
    root, sha = completed_pass
    before = _tree_snapshot(root)
    first = render_pilot(root, sha, (4, 0, 2))
    calls = []
    real = studio.audit._audit_pass

    def _wrapped(root_arg, sha_arg):
        calls.append((root_arg, sha_arg))
        return real(root_arg, sha_arg)

    monkeypatch.setattr(studio.audit, "_audit_pass", _wrapped)
    second = render_pilot(root, sha, (4, 0, 2))
    assert len(calls) == 1
    assert calls[0] == (root, sha)
    assert first == second
    assert _tree_snapshot(root) == before
    assert sorted(path.name for path in root.parent.iterdir()) == ["pass"]

    source = (TESTS_DIR.parent / "src" / "prism" / "studio.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    allowed = {"__future__", "base64", "json", "pathlib", "typing", "prism", "prism.audit", "prism.observation"}
    assert modules <= allowed, modules
    forbidden = (
        "pilot",
        "world",
        "research",
        "torch",
        "torchvision",
        "detector",
        "controller",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "requests",
        "webbrowser",
        "playwright",
        "selenium",
    )
    for module in modules:
        assert not any(part in module.lower() for part in forbidden), module
    assert "decide(" not in source
    assert "read_bytes" not in source
    assert "open(" not in source
    assert "iterdir" not in source
    assert "rglob" not in source
    assert source.count(".read_text(") == 1
    assert "TEMPLATE_PATH.read_text" in source


def test_template_static_hygiene_and_accessibility_hooks():
    template = (TESTS_DIR.parent / "src" / "prism" / "studio.html").read_text(encoding="utf-8")
    assert template.count("__PRISM_STUDIO_DATA__") == 1
    assert template.startswith("<!DOCTYPE html>")
    assert '<meta charset="utf-8">' in template
    assert '<meta name="viewport"' in template
    for needle in (
        "http://",
        "https://",
        "<script src",
        "<link ",
        "@import",
        "url(",
        "fetch(",
        "XMLHttpRequest",
        "WebSocket",
        "EventSource",
        "sendBeacon",
        "localStorage",
        "sessionStorage",
        "indexedDB",
        "document.cookie",
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "new Function",
        "window.open",
        "importScripts",
        "navigator.",
    ):
        assert needle not in template, needle
    assert re.findall(r'(?:src|href)\s*=\s*"[^"]*"', template) == ['href="#controls"']
    assert "textContent" in template
    for needle in (
        'id="h-reality"',
        'id="h-perception"',
        'id="h-consequences"',
        'id="schematic"',
        'id="rgb-canvas" width="320" height="320"',
        'id="overlay-toggle"',
        'id="scrub" min="0" max="1500" step="1"',
        'id="position-select"',
        'id="play-btn"',
        'id="contact-btn"',
        'id="export-btn"',
        'role="img"',
        'aria-live="polite"',
        ":focus-visible",
        "@media (max-width: 1180px)",
        "@media (max-width: 760px)",
        "Development only",
        "Single pre-action capture",
        "later frames are unavailable",
        "Matched intervention",
        "no causal, efficacy or safety claim",
    ):
        assert needle in template, needle
    assert template.count("anchor.click()") == 1
    app_start = template.index('<script id="studio-app">')
    app_text = template[app_start:]
    assert 'addEventListener("click"' in app_text
    assert 'el("export-btn").addEventListener("click"' in app_text
    # Export download only inside the explicit click listener; no load-time click call.
    assert app_text.count("addEventListener") >= 10
    assert "setTimeout" in app_text


def _node_ui_check(tmp_path: Path, html_bytes: bytes, mode: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = r'''
const fs = require("fs");
const assert = require("assert");
const mode = process.argv[2];
const html = fs.readFileSync(0, "utf8");
const dataStart = html.indexOf('id="prism-studio-data">') + 'id="prism-studio-data">'.length;
const dataEnd = html.indexOf("</script>", dataStart);
const data = JSON.parse(html.slice(dataStart, dataEnd));
const logicMatch = html.match(/<script id="studio-logic">([\s\S]*?)<\/script>/);
assert(logicMatch, "logic script present");
const mod = { exports: {} };
new Function("module", "atob", logicMatch[1])(mod, globalThis.atob);
const L = mod.exports;
const f64 = (a, b) => assert(Math.abs(a - b) < 1e-12, "expected " + a + " ~ " + b);

let state = L.createState();
assert.deepStrictEqual(state, { index: 0, cursor: 0, playing: false });
assert.throws(() => L.selectPosition(state, -1, data.positions.length));
assert.throws(() => L.selectPosition(state, data.positions.length, data.positions.length));
assert.throws(() => L.setCursor(state, 1.5, data));
state = L.togglePlay(state, data);
assert.strictEqual(state.playing, true);
assert.strictEqual(state.cursor, 0);
state = L.advancePlay(state, data, 10);
assert.deepStrictEqual(state, { index: 0, cursor: 10, playing: true });
state = L.advancePlay(state, data, 1495);
assert.deepStrictEqual(state, { index: 0, cursor: 1500, playing: false });
state = L.togglePlay(state, data);
assert.deepStrictEqual(state, { index: 0, cursor: 0, playing: true });
state = L.selectPosition(state, 1, data.positions.length);
assert.deepStrictEqual(state, { index: 1, cursor: 0, playing: false });
state = L.togglePlay(state, data);
assert.strictEqual(state.playing, true);
state = L.selectPosition(state, 0, data.positions.length);
assert.deepStrictEqual(state, { index: 0, cursor: 0, playing: false });
assert.deepStrictEqual(L.setCursor(state, -5, data), { index: 0, cursor: 0, playing: false });
assert.deepStrictEqual(L.setCursor(state, 5000, data), { index: 0, cursor: 1500, playing: false });
assert.deepStrictEqual(L.stepCursor(state, 1, data), { index: 0, cursor: 1, playing: false });
assert.deepStrictEqual(L.stepCursor(L.setCursor(state, 1500, data), 1, data), { index: 0, cursor: 1500, playing: false });
assert.deepStrictEqual(L.resetCursor(L.setCursor(state, 10, data)), { index: 0, cursor: 0, playing: false });

if (mode === "completed") {
  const go = data.positions[0];
  const hold = data.positions[1];
  assert.strictEqual(go.status, "completed");
  assert.strictEqual(go.decision, "GO");
  assert.strictEqual(go.outcome.first_force_index, 5);
  f64(go.outcome.first_force_time_s, 0.01);
  assert.strictEqual(go.trace.x_m.length, 1501);
  assert.strictEqual(go.trace.normal_n.length, 1500);
  assert.strictEqual(go.trace.normal_n[5], 5);
  const pose0 = L.poseAtStep(go, 0, data);
  assert.strictEqual(pose0.available, true);
  assert.strictEqual(pose0.x_m, go.trace.x_m[0]);
  assert.strictEqual(pose0.step, 0);
  assert.strictEqual(pose0.time_s, 0);
  const poseEnd = L.poseAtStep(go, 1500, data);
  assert.strictEqual(poseEnd.available, true);
  assert.strictEqual(poseEnd.x_m, go.trace.x_m[1500]);
  f64(poseEnd.time_s, 3);
  const f0 = L.forceAtStep(go, 0, data);
  assert.strictEqual(f0.available, true);
  assert.strictEqual(f0.interval_index, 0);
  assert.strictEqual(f0.normal_n, 0);
  f64(f0.normal_n, 0);
  const f5 = L.forceAtStep(go, 5, data);
  assert.strictEqual(f5.available, true);
  assert.strictEqual(f5.interval_index, 5);
  assert.strictEqual(f5.normal_n, 5);
  f64(f5.time_s, 0.01);
  const f1499 = L.forceAtStep(go, 1499, data);
  assert.strictEqual(f1499.available, true);
  assert.strictEqual(f1499.normal_n, 0);
  const fEnd = L.forceAtStep(go, 1500, data);
  assert.strictEqual(fEnd.available, false);
  assert.strictEqual(fEnd.interval_index, null);
  assert.strictEqual(fEnd.normal_n, null);
  assert.strictEqual(fEnd.other_normal_n, null);
  assert(fEnd.note.indexOf("no force at final pose") >= 0);
  assert.strictEqual(L.poseAtStep(hold, 1500, data).x_m, hold.trace.x_m[1500]);
  assert.strictEqual(L.forceAtStep(hold, 0, data).normal_n, 0);
  const contact = L.contactSupport(go, data);
  assert.strictEqual(contact.available, true);
  assert.strictEqual(contact.index, 5);
  f64(contact.time_s, 0.01);
  assert.strictEqual(L.contactSupport(hold, data).available, false);
  const jumped = L.jumpToContact(L.setCursor(state, 40, data), data.positions, data);
  assert.strictEqual(jumped.jumped, true);
  assert.deepStrictEqual(jumped.state, { index: 0, cursor: 5, playing: false });
  const holdIndex = data.positions.indexOf(hold);
  const noJump = L.jumpToContact(L.selectPosition(state, holdIndex, data.positions.length), data.positions, data);
  assert.strictEqual(noJump.jumped, false);
  assert.strictEqual(noJump.state.cursor, 0);

  const rgba = L.decodeCaptureRgba(go.capture.rgb_base64);
  assert.strictEqual(rgba.width, 320);
  assert.strictEqual(rgba.height, 320);
  assert.strictEqual(rgba.data.length, 320 * 320 * 4);
  const bin = globalThis.atob(go.capture.rgb_base64);
  for (const idx of [0, 1, 2, 307197]) {
    const p = Math.floor(idx / 3);
    assert.strictEqual(rgba.data[p * 4 + (idx % 3)], bin.charCodeAt(idx));
  }
  assert.strictEqual(rgba.data[3], 255);
  assert.strictEqual(rgba.data[320 * 320 * 4 - 1], 255);

  const atContact = L.setCursor(L.selectPosition(state, 0, data.positions.length), 5, data);
  let ref = L.buildExportReference(data, atContact);
  assert.strictEqual(ref.schema, "prism-studio-evidence-export-v1");
  assert.strictEqual(ref.simulation_label, data.simulation_label);
  assert.strictEqual(ref.pass_sha256, data.pass.sha256);
  assert.strictEqual(ref.position, 0);
  assert.strictEqual(ref.scenario.seed, go.seed);
  assert.strictEqual(ref.scenario.condition, go.condition);
  assert.strictEqual(ref.scenario.digest, go.scenario_digest);
  assert.deepStrictEqual(ref.scenario.obstacle_mm, go.geometry.obstacle_mm);
  assert.strictEqual(ref.cursor.step_index, 5);
  f64(ref.cursor.time_s, 0.01);
  assert.strictEqual(ref.cursor.x_m, go.trace.x_m[5]);
  assert.strictEqual(ref.cursor.force_available, true);
  assert.strictEqual(ref.cursor.force_interval_index, 5);
  assert.strictEqual(ref.cursor.normal_n, 5);
  assert.strictEqual(ref.first_contact.available, true);
  assert.strictEqual(ref.first_contact.index, 5);
  assert.strictEqual(ref.intervention.available, false);
  assert.strictEqual(ref.intervention.status, "unavailable");
  assert(ref.missing_status.later_frames.indexOf("unavailable") === 0);
  assert.strictEqual(ref.missing_status.intervention.indexOf("unavailable"), 0);
  assert.strictEqual(ref.missing_status.force_at_cursor, "available");
  assert.strictEqual(ref.missing_status.capture, "available");
  assert(ref.evidence_references.artifacts.length > 0);
  for (const artifact of ref.evidence_references.artifacts) {
    assert(artifact.path.indexOf("records/") === 0);
    assert(/^[0-9a-f]{64}$/.test(artifact.sha256));
    assert(Number.isInteger(artifact.bytes));
  }
  assert(/^[0-9a-f]{64}$/.test(ref.evidence_references.accepted_control.rgb_sha256));
  assert(ref.evidence_references.artifacts.some(a => a.path.endsWith("observation.rgb") && a.sha256 === go.capture.sha256));
  assert(ref.evidence_references.artifacts.some(a => a.path.endsWith("inference.json") && /^[0-9a-f]{64}$/.test(a.sha256)));
  const refText = JSON.stringify(ref);
  for (const bad of ["C:\\", "fixture\\", "/fixture/", "executable", "\"prefix\"", "\"origin\"", "destination", "rgb_base64", "scenario_bytes_hex"]) {
    assert(refText.indexOf(bad) < 0, "unexpected export token " + bad);
  }
  assert(refText.indexOf('"stdout":') < 0);
  assert(refText.indexOf('"stderr":') < 0);
  const atEnd = L.setCursor(L.selectPosition(state, 0, data.positions.length), 1500, data);
  const endRef = L.buildExportReference(data, atEnd);
  assert.strictEqual(endRef.cursor.step_index, 1500);
  f64(endRef.cursor.time_s, 3);
  assert.strictEqual(endRef.cursor.x_m, go.trace.x_m[1500]);
  assert.strictEqual(endRef.cursor.force_available, false);
  assert.strictEqual(endRef.cursor.force_interval_index, null);
  assert.strictEqual(endRef.cursor.normal_n, null);
  assert(endRef.missing_status.force_at_cursor.indexOf("unavailable") === 0);
  const holdRef = L.buildExportReference(data, L.selectPosition(state, 1, data.positions.length));
  assert.strictEqual(holdRef.status.decision, "HOLD");
  assert.strictEqual(holdRef.first_contact.available, false);
  assert.strictEqual(holdRef.scenario.obstacle_mm.length, 3);
  assert.strictEqual(holdRef.missing_status.outcome, "available");
  assert.strictEqual(L.redactHostPaths("C:\\Users\\secret\\python.exe failed"), "[redacted-path] failed");
  assert.strictEqual(L.redactHostPaths("/home/secret/data failed"), "[redacted-path] failed");
  assert.strictEqual(L.redactHostPaths("worker exited with code 2"), "worker exited with code 2");
  console.log("OK completed");
} else if (mode === "mixed") {
  assert.strictEqual(data.positions.length, 7);
  const decidedNoTrace = data.positions[0];
  const decidedWithTrace = data.positions[4];
  const failedInference = data.positions[2];
  const failedAction = data.positions[3];
  const unstarted = data.positions[6];
  assert.strictEqual(decidedNoTrace.status, "decided");
  assert.strictEqual(decidedNoTrace.outcome_available, false);
  const poseNoTrace = L.poseAtStep(decidedNoTrace, 10, data);
  assert.strictEqual(poseNoTrace.available, false);
  assert.strictEqual(poseNoTrace.x_m, null);
  const forceNoTrace = L.forceAtStep(decidedNoTrace, 10, data);
  assert.strictEqual(forceNoTrace.available, false);
  assert.strictEqual(forceNoTrace.normal_n, null);
  assert(forceNoTrace.note.indexOf("no recorded force trace") >= 0);
  const refNoTrace = L.buildExportReference(data, L.selectPosition(state, 0, data.positions.length));
  assert.strictEqual(refNoTrace.status.normalized, "decided");
  assert.strictEqual(refNoTrace.status.outcome_available, false);
  assert.strictEqual(refNoTrace.missing_status.outcome, "unavailable");
  assert.strictEqual(refNoTrace.missing_status.trajectory, "unavailable");
  assert.strictEqual(refNoTrace.first_contact.available, false);
  assert.strictEqual(refNoTrace.cursor.trajectory_available, false);
  assert.strictEqual(refNoTrace.cursor.x_m, null);
  assert.strictEqual(refNoTrace.cursor.force_available, false);

  assert.strictEqual(decidedWithTrace.status, "decided");
  assert.strictEqual(decidedWithTrace.outcome_available, false);
  assert.strictEqual(decidedWithTrace.trace_present, true);
  assert.strictEqual(decidedWithTrace.trace.normal_n[3], 5);
  const poseLate = L.poseAtStep(decidedWithTrace, 3, data);
  assert.strictEqual(poseLate.available, true);
  assert.strictEqual(poseLate.x_m, decidedWithTrace.trace.x_m[3]);
  const forceLate = L.forceAtStep(decidedWithTrace, 3, data);
  assert.strictEqual(forceLate.available, true);
  assert.strictEqual(forceLate.normal_n, 5);
  assert.strictEqual(L.contactSupport(decidedWithTrace, data).available, false);
  const lateJump = L.jumpToContact(L.selectPosition(state, 4, data.positions.length), data.positions, data);
  assert.strictEqual(lateJump.jumped, false);
  const refLate = L.buildExportReference(data, L.setCursor(L.selectPosition(state, 4, data.positions.length), 3, data));
  assert.strictEqual(refLate.status.normalized, "decided");
  assert.strictEqual(refLate.status.outcome_available, false);
  assert.strictEqual(refLate.missing_status.outcome, "unavailable");
  assert.strictEqual(refLate.missing_status.trajectory, "available");
  assert.strictEqual(refLate.cursor.force_available, true);
  assert.strictEqual(refLate.first_contact.available, false);

  const refFailedInference = L.buildExportReference(data, L.selectPosition(state, 2, data.positions.length));
  assert.strictEqual(refFailedInference.status.normalized, "failed");
  assert.strictEqual(refFailedInference.status.decision, null);
  assert.strictEqual(refFailedInference.missing_status.capture, "available");
  assert.strictEqual(refFailedInference.missing_status.prediction, "unavailable");
  assert.strictEqual(refFailedInference.missing_status.decision, "unavailable");
  assert.strictEqual(refFailedInference.missing_status.outcome, "unavailable");
  assert.strictEqual(refFailedInference.evidence_references.artifacts.length, 11);
  assert.strictEqual(failedInference.prediction_available, false);
  assert.strictEqual(failedAction.prediction_available, true);
  const refFailedAction = L.buildExportReference(data, L.selectPosition(state, 3, data.positions.length));
  assert.strictEqual(refFailedAction.status.normalized, "failed");
  assert.strictEqual(refFailedAction.missing_status.prediction, "available");
  assert.strictEqual(refFailedAction.missing_status.decision, "unavailable");

  const refUnstarted = L.buildExportReference(data, L.selectPosition(state, 6, data.positions.length));
  assert.strictEqual(refUnstarted.status.normalized, "unstarted");
  assert.strictEqual(refUnstarted.status.recorded, "unstarted");
  assert.strictEqual(refUnstarted.missing_status.capture, "unavailable");
  assert.strictEqual(refUnstarted.missing_status.visibility, "unavailable");
  assert.strictEqual(refUnstarted.missing_status.trajectory, "unavailable");
  assert.strictEqual(refUnstarted.missing_status.outcome, "unavailable");
  assert.strictEqual(refUnstarted.evidence_references.accepted_control, null);
  assert.strictEqual(refUnstarted.evidence_references.artifacts.length, 0);
  assert.strictEqual(refUnstarted.visibility.available, false);
  assert.strictEqual(L.poseAtStep(unstarted, 0, data).available, false);
  assert.strictEqual(L.contactSupport(unstarted, data).available, false);
  assert.strictEqual(unstarted.capture.available, false);
  console.log("OK mixed");
} else if (mode === "hostile") {
  const hostile = data.positions[0].error;
  assert(hostile.indexOf("</script><img") === 0);
  assert(hostile.indexOf("C:\\Users\\secret\\tool.exe") >= 0);
  const ref = L.buildExportReference(data, L.createState());
  assert(ref.status.error.indexOf("[redacted-path]") >= 0);
  assert(ref.status.error.indexOf("C:\\Users") < 0);
  assert(ref.status.error.indexOf("/home/secret") < 0);
  assert.strictEqual(ref.missing_status.capture, "unavailable");
  console.log("OK hostile");
} else {
  throw new Error("unknown mode " + mode);
}
'''
    script_path = tmp_path / f"ui_check_{mode}.js"
    script_path.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [node, str(script_path), mode],
        input=html_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert result.stdout.decode("utf-8").strip() == f"OK {mode}"


def test_node_ui_logic_completed_timing_capture_export(completed_pass, tmp_path: Path):
    root, sha = completed_pass
    raw, _, _ = _render_data(root, sha, (0, 1, 2, 3, 4, 5, 6))
    assert len(raw) <= 12_000_000
    _node_ui_check(tmp_path, raw, "completed")


def test_node_ui_logic_mixed_states_export(tmp_path: Path):
    root = tmp_path / "mixed_node"
    sha = ta.build_pass(root, _mixed_specs(), stop_reason="fixture stop")
    raw = render_pilot(root, sha, (5, 3, 1, 2, 4, 0, 6))
    assert len(raw) <= 12_000_000
    _node_ui_check(tmp_path, raw, "mixed")


def test_node_ui_logic_hostile_export_redaction(tmp_path: Path):
    root = tmp_path / "hostile_node"
    hostile = '</script><img src=x onerror=alert(1)> C:\\Users\\secret\\tool.exe /home/secret/tool'
    sha = ta.build_pass(
        root,
        [{"kind": "record_failed_prepare_prefix", "prefix": 4, "error": hostile}],
    )
    raw = render_pilot(root, sha, (0, 1))
    _node_ui_check(tmp_path, raw, "hostile")


def test_app_script_runtime_smoke_with_dom_stub(completed_pass, tmp_path: Path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    root, sha = completed_pass
    raw = render_pilot(root, sha, (0, 1, 2, 3, 4, 5, 6))
    script = '''
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const html = fs.readFileSync(0, "utf8");
const dataStart = html.indexOf('id="prism-studio-data">') + 'id="prism-studio-data">'.length;
const payloadText = html.slice(dataStart, html.indexOf("</script>", dataStart));
function extract(id) {
  const marker = '<script id="' + id + '">';
  return html.slice(html.indexOf(marker) + marker.length, html.indexOf("</script>", html.indexOf(marker)));
}
const ids = Array.from(html.matchAll(/id="([^"]+)"/g)).map(m => m[1]);
const ctxStub = {
  clearRect(){}, fillRect(){}, strokeRect(){}, fillText(){}, strokeText(){},
  measureText(t){ return { width: String(t).length * 6 }; },
  beginPath(){}, moveTo(){}, lineTo(){}, stroke(){}, fill(){}, arc(){}, setLineDash(){}, save(){}, restore(){}, translate(){}, rotate(){},
  createImageData(w, h){ return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; },
  putImageData(){}, set fillStyle(v){}, set strokeStyle(v){}, set lineWidth(v){}, set font(v){}, set textBaseline(v){}
};
function makeEl(tag, id) {
  const listeners = {};
  const children = [];
  return {
    tagName: tag, id: id || "", className: "", textContent: "", hidden: false, disabled: false, checked: false,
    value: "", title: "", href: "", download: "", style: {}, children: children,
    get firstChild(){ return children.length ? children[0] : null; },
    appendChild(c){ children.push(c); return c; },
    removeChild(c){ const i = children.indexOf(c); if (i >= 0) children.splice(i, 1); return c; },
    remove(){},
    setAttribute(k, v){ this[k] = String(v); },
    addEventListener(type, fn){ (listeners[type] = listeners[type] || []).push(fn); },
    dispatch(type, event){ (listeners[type] || []).forEach(fn => fn(event || { target: this })); },
    click(){ (listeners.click || []).forEach(fn => fn({ target: this })); },
    getContext(){ return ctxStub; },
    width: 640, height: 420
  };
}
const elements = {};
ids.forEach(id => { elements[id] = makeEl("div", id); });
elements["prism-studio-data"].textContent = payloadText;
elements["rgb-canvas"].width = 320; elements["rgb-canvas"].height = 320;
elements["overlay-canvas"].width = 320; elements["overlay-canvas"].height = 320;
elements["schematic"].width = 640; elements["schematic"].height = 420;
elements["traj-plot"].width = 640; elements["traj-plot"].height = 210;
elements["force-plot"].width = 640; elements["force-plot"].height = 220;
elements["scrub"].value = "0";
const document = {
  readyState: "complete",
  getElementById(id){ if (!elements[id]) throw new Error("missing element " + id); return elements[id]; },
  createElement(tag){ return makeEl(tag); },
  createTextNode(t){ return { textContent: t }; },
  addEventListener(){}, body: { appendChild(){}, removeChild(){} }
};
const window = { document: document };
const rafQueue = [];
const context = {
  window, document, console, Math, Date, JSON, Object, Array, Number, String, Boolean, Uint8Array, Uint8ClampedArray,
  parseInt, isFinite, atob: globalThis.atob,
  requestAnimationFrame(fn){ rafQueue.push(fn); return rafQueue.length; },
  cancelAnimationFrame(){},
  Blob: class { constructor(parts){ this.parts = parts; } },
  URL: { createObjectURL(){ return "blob:test"; }, revokeObjectURL(){} },
  setTimeout(fn){ fn(); }
};
vm.createContext(context);
vm.runInContext(extract("studio-logic"), context);
vm.runInContext(extract("studio-app"), context);
assert.strictEqual(elements["position-select"].children.length, 7);
assert(elements["header-scenario-status"].textContent.indexOf("completed") >= 0);
assert(elements["header-scenario-status"].textContent.indexOf("Position 0 / 48") >= 0);
const select = elements["position-select"];
for (let i = 0; i < 7; i += 1) { select.value = String(i); select.dispatch("change"); }
select.value = "0"; select.dispatch("change");
elements["step-forward"].dispatch("click");
elements["step-forward"].dispatch("click");
assert.strictEqual(elements["scrub-output"].textContent, "step 2 / 1500");
elements["contact-btn"].dispatch("click");
assert.strictEqual(elements["scrub-output"].textContent, "step 5 / 1500");
elements["play-btn"].dispatch("click");
let guard = 0;
while (rafQueue.length && guard < 1000) {
  guard += 1;
  const fn = rafQueue.shift();
  fn(16 + guard * 20);
}
assert.strictEqual(elements["scrub-output"].textContent, "step 1500 / 1500");
assert.strictEqual(elements["play-btn"].textContent, "Play");
elements["step-back"].dispatch("click");
elements["scrub"].value = "1500"; elements["scrub"].dispatch("input");
assert(elements["cursor-readout"].children.length > 0);
elements["reset-btn"].dispatch("click");
assert.strictEqual(elements["scrub-output"].textContent, "step 0 / 1500");
elements["overlay-toggle"].checked = true; elements["overlay-toggle"].dispatch("change");
elements["export-btn"].dispatch("click");
assert(elements["export-note"].textContent.indexOf("Evidence reference JSON generated locally") === 0);
const scenarioStatus = elements["header-scenario-status"].textContent;
assert(scenarioStatus.indexOf("completed") >= 0);
assert(scenarioStatus.indexOf("Position 0 / 48") >= 0);
assert(elements["provenance-box"].children.length >= 1);
console.log("OK dom");
'''
    script_path = tmp_path / "ui_dom_smoke.js"
    script_path.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [node, str(script_path)],
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert result.stdout.decode("utf-8").strip() == "OK dom"


def test_table_half_extents_scene_bounds_and_schematic_projection(completed_pass, tmp_path: Path):
    root, sha = completed_pass
    raw, _, data = _render_data(root, sha, (0, 1, 2, 3, 4, 5, 6))
    geometry = data["positions"][0]["geometry"]
    assert geometry["table_half_extents_m"] == [0.4, 0.3, 0.03]
    assert "table_size_m" not in geometry
    bounds = data["scene_bounds_m"]
    assert bounds["x_min"] <= -0.4 - 1e-9
    assert bounds["x_max"] >= 0.49 + 1e-9
    assert bounds["y_min"] <= -0.3 - 1e-9
    assert bounds["y_max"] >= 0.3 + 1e-9
    for scenario in PLAN:
        screen_x = scenario.screen_mm[0] / 1000.0
        screen_y = scenario.screen_mm[1] / 1000.0
        assert bounds["x_min"] <= screen_x - 0.13 + 1e-12
        assert screen_x + 0.13 <= bounds["x_max"] + 1e-12
        assert bounds["y_min"] <= screen_y - 0.01 + 1e-12
        assert screen_y + 0.01 <= bounds["y_max"] + 1e-12
        if scenario.obstacle_mm is not None:
            ox = scenario.obstacle_mm[0] / 1000.0
            oy = scenario.obstacle_mm[1] / 1000.0
            assert bounds["x_min"] <= ox - 0.065 + 1e-12
            assert ox + 0.065 <= bounds["x_max"] + 1e-12
            assert bounds["y_min"] <= oy - 0.065 + 1e-12
            assert oy + 0.065 <= bounds["y_max"] + 1e-12

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = '''
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const html = fs.readFileSync(0, "utf8");
const dataStart = html.indexOf('id="prism-studio-data">') + 'id="prism-studio-data">'.length;
const data = JSON.parse(html.slice(dataStart, html.indexOf("</script>", dataStart)));
function extract(id) {
  const marker = '<script id="' + id + '">';
  const begin = html.indexOf(marker) + marker.length;
  return html.slice(begin, html.indexOf("</script>", begin));
}
const mod = { exports: {} };
new Function("module", "atob", extract("studio-logic"))(mod, globalThis.atob);
const L = mod.exports;
assert.strictEqual(typeof L.schematicTransform, "function");
assert.strictEqual(typeof L.schematicPoint, "function");
assert.strictEqual(typeof L.schematicLabels, "function");
assert.strictEqual(typeof L.nativeRowInfo, "function");
const bounds = data.scene_bounds_m;
const corners = [[-0.4, -0.3], [0.4, -0.3], [0.4, 0.3], [-0.4, 0.3]];
for (const dims of [[480, 320], [300, 240], [272, 250]]) {
  const t = L.schematicTransform(bounds, dims[0], dims[1]);
  assert(t.scale > 0);
  for (const corner of corners) {
    const p = L.schematicPoint(t, corner[0], corner[1]);
    assert(p.x >= 0 && p.x <= dims[0]);
    assert(p.y >= 0 && p.y <= dims[1]);
  }
  const left = L.schematicPoint(t, -0.4, 0);
  const right = L.schematicPoint(t, 0.4, 0);
  const top = L.schematicPoint(t, 0, 0.3);
  const bottom = L.schematicPoint(t, 0, -0.3);
  assert(Math.abs((right.x - left.x) - 0.8 * t.scale) < 1e-6);
  assert(Math.abs((bottom.y - top.y) - 0.6 * t.scale) < 1e-6);
  const clearRight = L.schematicPoint(t, 0.49, -0.24);
  assert(clearRight.x > 0 && clearRight.x < dims[0]);
  for (const pos of data.positions) {
    for (const carriageX of [-0.22, -0.06, 0.0, 0.22]) {
      for (const available of [true, false]) {
        const labels = L.schematicLabels(pos, t, carriageX, available);
        assert(Array.isArray(labels) && labels.length >= 4);
        const keys = labels.map(l => l.key);
        for (const required of ["screen", "goal", "start", "carriage"]) {
          assert(keys.indexOf(required) >= 0, "missing label " + required);
        }
        if (pos.geometry.obstacle_mm !== null) {
          assert(keys.indexOf("target") >= 0);
        } else {
          assert(keys.indexOf("target") < 0);
        }
        for (const label of labels) {
          assert(label.text.length > 0);
          assert(label.width > 0 && label.height > 0);
          assert(label.x >= 0 && label.y >= 0);
          assert(label.x + label.width <= dims[0]);
          assert(label.y + label.height <= dims[1]);
        }
        for (let i = 0; i < labels.length; i += 1) {
          for (let j = i + 1; j < labels.length; j += 1) {
            const a = labels[i];
            const b = labels[j];
            const overlap = a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;
            assert(!overlap, "overlapping schematic labels " + a.key + "/" + b.key);
          }
        }
      }
    }
  }
}
console.log("OK layout");
'''
    script_path = tmp_path / "layout_check.js"
    script_path.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [node, str(script_path)],
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert result.stdout.decode("utf-8").strip() == "OK layout"


def test_native_rows_300_selected_overlay_and_reset(tmp_path: Path):
    root = tmp_path / "rows300"
    sha = _many_rows_pass(root, 300)
    raw, text, data = _render_data(root, sha, (0, 1))
    prediction = data["positions"][0]["prediction"]
    assert len(prediction["boxes"]) == 300
    assert len(prediction["labels"]) == 300
    assert len(prediction["scores"]) == 300
    boxes = prediction["boxes"]
    box0 = boxes[0]
    box299 = boxes[299]
    assert box0 != box299

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = '''
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const html = fs.readFileSync(0, "utf8");
const dataStart = html.indexOf('id="prism-studio-data">') + 'id="prism-studio-data">'.length;
const payloadText = html.slice(dataStart, html.indexOf("</script>", dataStart));
const data = JSON.parse(payloadText);
function extract(id) {
  const marker = '<script id="' + id + '">';
  const begin = html.indexOf(marker) + marker.length;
  return html.slice(begin, html.indexOf("</script>", begin));
}
function makeCtx() {
  const calls = { strokeRectCalls: [], fillTextCalls: [], fillRectCalls: [], clearRectCalls: [] };
  const ctx = {
    calls, strokeRectCalls: calls.strokeRectCalls, fillTextCalls: calls.fillTextCalls,
    clearRect(){ calls.clearRectCalls.push(Array.prototype.slice.call(arguments)); },
    fillRect(){ calls.fillRectCalls.push(Array.prototype.slice.call(arguments)); },
    strokeRect(){ calls.strokeRectCalls.push(Array.prototype.slice.call(arguments)); },
    fillText(){ calls.fillTextCalls.push(Array.prototype.slice.call(arguments)); },
    strokeText(){}, measureText(t){ return { width: String(t).length * 6 }; },
    beginPath(){}, moveTo(){}, lineTo(){}, stroke(){}, fill(){}, arc(){}, setLineDash(){}, save(){}, restore(){}, translate(){}, rotate(){},
    setTransform(){}, createImageData(w, h){ return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; }, putImageData(){},
    set fillStyle(v){}, set strokeStyle(v){}, set lineWidth(v){}, set font(v){}, set textBaseline(v){}
  };
  return ctx;
}
function makeEl(tag, id) {
  const listeners = {};
  const children = [];
  const el = {
    tagName: tag, id: id || "", className: "", textContent: "", hidden: false, disabled: false, checked: false,
    value: "", title: "", href: "", download: "", style: {}, children: children, _ctx: null,
    get firstChild(){ return children.length ? children[0] : null; },
    appendChild(c){ children.push(c); return c; },
    removeChild(c){ const i = children.indexOf(c); if (i >= 0) children.splice(i, 1); return c; },
    remove(){},
    setAttribute(k, v){ this[k] = String(v); },
    addEventListener(type, fn){ (listeners[type] = listeners[type] || []).push(fn); },
    dispatch(type, event){ (listeners[type] || []).forEach(fn => fn(event || { target: this })); },
    click(){ (listeners.click || []).forEach(fn => fn({ target: this })); },
    getContext(){ if (!this._ctx) this._ctx = makeCtx(); return this._ctx; },
    getBoundingClientRect(){ return { width: 420, height: 220 }; },
    width: 640, height: 420
  };
  return el;
}
const ids = Array.from(html.matchAll(/id="([^"]+)"/g)).map(m => m[1]);
const elements = {};
ids.forEach(id => { elements[id] = makeEl("div", id); });
elements["prism-studio-data"].textContent = payloadText;
["rgb-canvas", "overlay-canvas"].forEach(id => { elements[id].width = 320; elements[id].height = 320; });
elements["schematic"].width = 640; elements["schematic"].height = 420;
elements["traj-plot"].width = 640; elements["traj-plot"].height = 210;
elements["force-plot"].width = 640; elements["force-plot"].height = 220;
elements["scrub"].value = "0";
const document = {
  readyState: "complete",
  getElementById(id){ if (!elements[id]) throw new Error("missing element " + id); return elements[id]; },
  createElement(tag){ return makeEl(tag); },
  createTextNode(t){ return { textContent: t }; },
  addEventListener(){}, body: { appendChild(){}, removeChild(){} }
};
const window = { document, devicePixelRatio: 1 };
const rafQueue = [];
const context = {
  window, document, console, Math, Date, JSON, Object, Array, Number, String, Boolean, Uint8Array, Uint8ClampedArray,
  parseInt, isFinite, atob: globalThis.atob,
  requestAnimationFrame(fn){ rafQueue.push(fn); return rafQueue.length; },
  cancelAnimationFrame(){},
  Blob: class { constructor(parts){ this.parts = parts; } },
  URL: { createObjectURL(){ return "blob:test"; }, revokeObjectURL(){} },
  setTimeout(fn){ fn(); }
};
vm.createContext(context);
vm.runInContext(extract("studio-logic"), context);
vm.runInContext(extract("studio-app"), context);
const rowSelect = elements["native-row-select"];
assert(rowSelect, "native row selector present");
assert.strictEqual(rowSelect.children.length, 300);
assert.strictEqual(rowSelect.value, "0");
const meta = elements["native-row-meta"];
assert(meta.textContent.indexOf("row 0") >= 0);
assert(meta.textContent.indexOf("label 37") >= 0);
assert(meta.textContent.indexOf("score 0.1") >= 0);
assert.strictEqual(elements["overlay-toggle"].checked, false);
const overlay = elements["overlay-canvas"];
const octx = overlay._ctx;
assert.strictEqual(overlay.hidden, true);
assert.strictEqual(elements["overlay-badge"].hidden, true);
assert.strictEqual(octx.strokeRectCalls.length, 0);
assert.strictEqual(octx.fillTextCalls.length, 0);
const shownPrediction = JSON.parse(elements["prediction-json"].textContent);
assert.strictEqual(shownPrediction.boxes.length, 300);
assert.deepStrictEqual(shownPrediction.boxes[299], data.positions[0].prediction.boxes[299]);
function matchesBox(rect, box) {
  return Math.abs(rect[0] - box[0]) < 1e-9 && Math.abs(rect[1] - box[1]) < 1e-9 && Math.abs(rect[2] - (box[2] - box[0])) < 1e-9 && Math.abs(rect[3] - (box[3] - box[1])) < 1e-9;
}
elements["overlay-toggle"].checked = true;
elements["overlay-toggle"].dispatch("change");
assert.strictEqual(overlay.hidden, false);
assert(elements["overlay-badge"].textContent.indexOf("row 0") >= 0);
assert.strictEqual(octx.fillTextCalls.length, 0);
assert(octx.strokeRectCalls.length >= 1);
for (const rect of octx.strokeRectCalls) { assert(matchesBox(rect, data.positions[0].prediction.boxes[0])); }
const before = octx.strokeRectCalls.length;
rowSelect.value = "299";
rowSelect.dispatch("change");
assert(meta.textContent.indexOf("row 299") >= 0);
assert(meta.textContent.indexOf("label 37") >= 0);
assert(elements["overlay-badge"].textContent.indexOf("row 299") >= 0);
const newRects = octx.strokeRectCalls.slice(before);
assert(newRects.length >= 1);
for (const rect of newRects) { assert(matchesBox(rect, data.positions[0].prediction.boxes[299])); }
assert.strictEqual(octx.fillTextCalls.length, 0);
const positionSelect = elements["position-select"];
positionSelect.value = "1";
positionSelect.dispatch("change");
assert.strictEqual(rowSelect.value, "0");
assert.strictEqual(elements["overlay-toggle"].checked, false);
assert.strictEqual(overlay.hidden, true);
assert.strictEqual(elements["overlay-badge"].hidden, true);
assert(meta.textContent.indexOf("row 0") >= 0);
assert.strictEqual(rowSelect.disabled, false);
assert.strictEqual(elements["overlay-toggle"].disabled, false);
console.log("OK rows");
'''
    script_path = tmp_path / "rows_check.js"
    script_path.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [node, str(script_path)],
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert result.stdout.decode("utf-8").strip() == "OK rows"


def test_compact_layout_help_provenance_and_long_token_wrapping():
    template = (TESTS_DIR.parent / "src" / "prism" / "studio.html").read_text(encoding="utf-8")
    assert '<details id="help-details"' in template
    assert '<details id="provenance-details"' in template
    assert 'id="native-row-select"' in template
    assert 'id="native-row-meta"' in template
    assert "prepareCanvas" in template
    assert "schematicTransform" in template
    assert "schematicLabels" in template
    style_start = template.index("<style>")
    style_end = template.index("</style>")
    style = template[style_start:style_end]
    note_start = style.index(".note {")
    note_rule = style[note_start:style.index("}", note_start)]
    assert "overflow-wrap: anywhere" in note_rule or "overflow-wrap:anywhere" in note_rule
    assert "word-break: break-word" in note_rule or "word-break: break-all" in note_rule
    panel_start = style.index(".panel {")
    panel_rule = style[panel_start:style.index("}", panel_start)]
    assert "min-width: 0" in panel_rule
    assert "overflow-wrap" in style
    assert "height:" in style[style.index("#schematic"):style.index("}", style.index("#schematic"))]
    plot_start = style.index(".plot-canvas")
    plot_rule = style[plot_start:style.index("}", plot_start)]
    assert "height:" in plot_rule
    lowered = template.lower()
    assert "view-only" in lowered or "no threshold" in lowered or "not a filter" in lowered
    assert "Pre-action capture" in template
    assert "later frames are unavailable" in template
    assert "Matched intervention / counterfactual: unavailable for pilot." in template
    assert "Single pre-action capture" in template


def test_r2_chart_headings_units_and_no_axis_label_collisions(completed_pass, tmp_path: Path):
    template = (TESTS_DIR.parent / "src" / "prism" / "studio.html").read_text(encoding="utf-8")
    assert 'Carriage x <span class="unit">(m)</span>' in template
    assert 'Contact normal force <span class="unit">(N)</span>' in template
    assert "ctx.rotate(" not in template
    assert "rotate(-Math.PI / 2)" not in template

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    root, sha = completed_pass
    raw = render_pilot(root, sha, (0, 1, 2, 3, 4, 5, 6))
    script = '''
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const html = fs.readFileSync(0, "utf8");
const dataStart = html.indexOf('id="prism-studio-data">') + 'id="prism-studio-data">'.length;
const payloadText = html.slice(dataStart, html.indexOf("</script>", dataStart));
function extract(id) {
  const marker = '<script id="' + id + '">';
  const begin = html.indexOf(marker) + marker.length;
  return html.slice(begin, html.indexOf("</script>", begin));
}
function makeCtx() {
  const calls = { fillTextCalls: [], rotateCalls: [] };
  return {
    calls,
    get textAlign(){ return this._align || "start"; },
    set textAlign(v){ this._align = v; },
    get textBaseline(){ return this._baseline || "alphabetic"; },
    set textBaseline(v){ this._baseline = v; },
    clearRect(){}, fillRect(){}, strokeRect(){},
    fillText(text, x, y){
      calls.fillTextCalls.push({ text: String(text), x: Number(x), y: Number(y), align: this._align || "start", baseline: this._baseline || "alphabetic" });
    },
    strokeText(){},
    measureText(t){ return { width: String(t).length * 6.2 }; },
    beginPath(){}, moveTo(){}, lineTo(){}, stroke(){}, fill(){}, arc(){}, setLineDash(){}, save(){}, restore(){}, translate(){},
    rotate(){ calls.rotateCalls.push(Array.prototype.slice.call(arguments)); },
    setTransform(){},
    createImageData(w, h){ return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; },
    putImageData(){},
    set fillStyle(v){}, set strokeStyle(v){}, set lineWidth(v){}, set font(v){}
  };
}
function makeEl(tag, id) {
  const listeners = {};
  const children = [];
  return {
    tagName: tag, id: id || "", className: "", textContent: "", hidden: false, disabled: false, checked: false,
    value: "", title: "", href: "", download: "", style: {}, children: children, _ctx: null,
    get firstChild(){ return children.length ? children[0] : null; },
    appendChild(c){ children.push(c); return c; },
    removeChild(c){ const i = children.indexOf(c); if (i >= 0) children.splice(i, 1); return c; },
    remove(){},
    setAttribute(k, v){ this[k] = String(v); },
    addEventListener(type, fn){ (listeners[type] = listeners[type] || []).push(fn); },
    dispatch(type, event){ (listeners[type] || []).forEach(fn => fn(event || { target: this })); },
    click(){ (listeners.click || []).forEach(fn => fn({ target: this })); },
    getContext(){ if (!this._ctx) this._ctx = makeCtx(); return this._ctx; },
    getBoundingClientRect(){
      if (this.id === "traj-plot" || this.id === "force-plot") return { width: 320, height: 140 };
      return { width: 400, height: 300 };
    },
    width: 640, height: 420, focus(){}, select(){}
  };
}
const ids = Array.from(html.matchAll(/id="([^"]+)"/g)).map(m => m[1]);
const elements = {};
ids.forEach(id => { elements[id] = makeEl("div", id); });
elements["prism-studio-data"].textContent = payloadText;
["rgb-canvas", "overlay-canvas"].forEach(id => { elements[id].width = 320; elements[id].height = 320; });
elements["scrub"].value = "0";
const document = {
  readyState: "complete",
  getElementById(id){ if (!elements[id]) throw new Error("missing element " + id); return elements[id]; },
  createElement(tag){ return makeEl(tag); },
  createTextNode(t){ return { textContent: t }; },
  addEventListener(){}, body: { appendChild(){}, removeChild(){} }
};
const window = { document, devicePixelRatio: 1 };
const context = {
  window, document, console, Math, Date, JSON, Object, Array, Number, String, Boolean, Uint8Array, Uint8ClampedArray,
  parseInt, isFinite, atob: globalThis.atob,
  requestAnimationFrame(){ return 1; }, cancelAnimationFrame(){},
  Blob: class { constructor(parts){ this.parts = parts; } },
  URL: { createObjectURL(){ return "blob:test"; }, revokeObjectURL(){} },
  setTimeout(fn){ fn(); }
};
vm.createContext(context);
vm.runInContext(extract("studio-logic"), context);
vm.runInContext(extract("studio-app"), context);
function callBoxes(calls) {
  const boxes = [];
  for (const call of calls) {
    assert(call.text.indexOf("x_m (m)") < 0);
    assert(call.text.indexOf("normal force (N)") < 0);
    assert(call.text.indexOf("pose step") < 0);
    assert(call.text.indexOf("force interval") < 0);
    const width = call.text.length * 7;
    let left = call.x;
    if (call.align === "right" || call.align === "end") left = call.x - width;
    else if (call.align === "center") left = call.x - width / 2;
    let top = call.y - 12;
    if (call.baseline === "middle") top = call.y - 6;
    else if (call.baseline === "top") top = call.y;
    const box = { text: call.text, left: left, right: left + width, top: top, bottom: top + 12 };
    assert(box.left >= 0 && box.right <= 320 && box.top >= 0 && box.bottom <= 140, "label outside plot: " + JSON.stringify(box));
    boxes.push(box);
  }
  return boxes;
}
for (const id of ["traj-plot", "force-plot"]) {
  const calls = elements[id]._ctx.calls;
  assert.strictEqual(calls.rotateCalls.length, 0);
  assert(calls.fillTextCalls.length >= 8);
  const boxes = callBoxes(calls.fillTextCalls);
  const texts = boxes.map(b => b.text);
  assert(texts.indexOf("0") >= 0);
  assert(texts.indexOf("1000") >= 0);
  assert(texts.indexOf("1500") >= 0);
  for (let i = 0; i < boxes.length; i += 1) {
    for (let j = i + 1; j < boxes.length; j += 1) {
      const a = boxes[i], b = boxes[j];
      const overlap = a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
      assert(!overlap, "overlapping plot labels " + a.text + " / " + b.text);
    }
  }
}
console.log("OK chart");
'''
    script_path = tmp_path / "chart_check.js"
    script_path.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [node, str(script_path)],
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert result.stdout.decode("utf-8").strip() == "OK chart"


def test_r2_default_collapsed_disclosures_overlay_reveal_and_export_fallback(completed_pass, tmp_path: Path):
    template = (TESTS_DIR.parent / "src" / "prism" / "studio.html").read_text(encoding="utf-8")
    style = template[template.index("<style>"):template.index("</style>")]
    header_start = style.index(".app-header")
    header_rule = style[header_start:style.index("}", header_start)]
    assert "64px" in header_rule
    assert "PRISM Studio" in template
    assert "Simulation · Development" in template
    assert ">Evidence<" in template
    for detail_id in (
        "help-details",
        "raw-json-details",
        "measurements-details",
        "provenance-details",
        "export-details",
    ):
        assert '<details id="' + detail_id + '"' in template
    details_tags = re.findall(r"<details\b[^>]*>", template)
    assert details_tags
    assert all(" open" not in tag for tag in details_tags)
    assert 'id="status-banner"' not in template
    assert 'id="pass-badges"' not in template
    assert 'id="native-row-controls" class="native-row-controls" hidden' in template
    assert 'id="export-fallback" hidden' in template
    textarea_tag = re.search(r'<textarea id="export-json"[^>]*>', template)
    assert textarea_tag is not None
    assert "readonly" in textarea_tag.group(0)

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    root, sha = completed_pass
    raw = render_pilot(root, sha, (1, 3))
    script = '''
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const html = fs.readFileSync(0, "utf8");
const dataStart = html.indexOf('id="prism-studio-data">') + 'id="prism-studio-data">'.length;
const payloadText = html.slice(dataStart, html.indexOf("</script>", dataStart));
const data = JSON.parse(payloadText);
function extract(id) {
  const marker = '<script id="' + id + '">';
  const begin = html.indexOf(marker) + marker.length;
  return html.slice(begin, html.indexOf("</script>", begin));
}
const logicMod = { exports: {} };
new Function("module", "atob", extract("studio-logic"))(logicMod, globalThis.atob);
const L = logicMod.exports;
function makeCtx() {
  return {
    clearRect(){}, fillRect(){}, strokeRect(){}, fillText(){}, strokeText(){},
    measureText(t){ return { width: String(t).length * 6 }; },
    beginPath(){}, moveTo(){}, lineTo(){}, stroke(){}, fill(){}, arc(){}, setLineDash(){}, save(){}, restore(){}, translate(){}, rotate(){},
    setTransform(){}, createImageData(w, h){ return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; }, putImageData(){},
    set fillStyle(v){}, set strokeStyle(v){}, set lineWidth(v){}, set font(v){}, set textAlign(v){}, set textBaseline(v){}
  };
}
function makeEl(tag, id) {
  const listeners = {};
  const children = [];
  return {
    tagName: tag, id: id || "", className: "", textContent: "", hidden: false, disabled: false, checked: false,
    value: "", title: "", href: "", download: "", style: {}, children: children, _ctx: null,
    get firstChild(){ return children.length ? children[0] : null; },
    appendChild(c){ children.push(c); return c; },
    removeChild(c){ const i = children.indexOf(c); if (i >= 0) children.splice(i, 1); return c; },
    remove(){},
    setAttribute(k, v){ this[k] = String(v); },
    addEventListener(type, fn){ (listeners[type] = listeners[type] || []).push(fn); },
    dispatch(type, event){ (listeners[type] || []).forEach(fn => fn(event || { target: this })); },
    click(){ (listeners.click || []).forEach(fn => fn({ target: this })); },
    getContext(){ if (!this._ctx) this._ctx = makeCtx(); return this._ctx; },
    getBoundingClientRect(){ return { width: 400, height: 300 }; },
    width: 640, height: 420, focus(){}, select(){}
  };
}
const ids = Array.from(html.matchAll(/id="([^"]+)"/g)).map(m => m[1]);
const elements = {};
ids.forEach(id => { elements[id] = makeEl("div", id); });
elements["prism-studio-data"].textContent = payloadText;
["rgb-canvas", "overlay-canvas"].forEach(id => { elements[id].width = 320; elements[id].height = 320; });
elements["scrub"].value = "0";
const document = {
  readyState: "complete",
  getElementById(id){ if (!elements[id]) throw new Error("missing element " + id); return elements[id]; },
  createElement(tag){ return makeEl(tag); },
  createTextNode(t){ return { textContent: t }; },
  addEventListener(){}, body: { appendChild(){}, removeChild(){} }
};
const window = { document, devicePixelRatio: 1 };
const context = {
  window, document, console, Math, Date, JSON, Object, Array, Number, String, Boolean, Uint8Array, Uint8ClampedArray,
  parseInt, isFinite, atob: globalThis.atob,
  requestAnimationFrame(){ return 1; }, cancelAnimationFrame(){},
  Blob: class { constructor(parts){ this.parts = parts; } },
  URL: { createObjectURL(){ return "blob:test"; }, revokeObjectURL(){} },
  setTimeout(fn){ fn(); }
};
vm.createContext(context);
vm.runInContext(extract("studio-logic"), context);
vm.runInContext(extract("studio-app"), context);
assert.strictEqual(elements["native-row-controls"].hidden, true);
assert.strictEqual(elements["overlay-toggle"].checked, false);
assert.strictEqual(elements["overlay-badge"].hidden, true);
assert.strictEqual(elements["export-fallback"].hidden, true);
assert.strictEqual(elements["export-json"].value, "");
assert(elements["prediction-json"].textContent.length > 2);
const statusText = elements["header-scenario-status"].textContent;
assert(statusText.indexOf("completed") >= 0);
assert(statusText.indexOf("Position 1 / 48") >= 0);
elements["overlay-toggle"].checked = true;
elements["overlay-toggle"].dispatch("change");
assert.strictEqual(elements["native-row-controls"].hidden, false);
assert(elements["native-row-meta"].textContent.indexOf("row 0") >= 0);
assert.strictEqual(elements["overlay-badge"].hidden, false);
elements["overlay-toggle"].checked = false;
elements["overlay-toggle"].dispatch("change");
assert.strictEqual(elements["native-row-controls"].hidden, true);
assert.strictEqual(elements["overlay-badge"].hidden, true);
const positionSelect = elements["position-select"];
positionSelect.value = "1";
positionSelect.dispatch("change");
assert.strictEqual(elements["overlay-toggle"].checked, false);
assert.strictEqual(elements["native-row-controls"].hidden, true);
assert.strictEqual(elements["native-row-select"].value, "0");
assert.strictEqual(elements["export-fallback"].hidden, true);
elements["export-btn"].dispatch("click");
assert.strictEqual(elements["export-fallback"].hidden, false);
const expectedState = L.selectPosition(L.createState(), 1, data.positions.length);
const expectedText = JSON.stringify(L.buildExportReference(data, expectedState), null, 2) + "\\n";
assert.strictEqual(elements["export-json"].value, expectedText);
assert.strictEqual(JSON.parse(elements["export-json"].value).pass_sha256, data.pass.sha256);
assert(elements["export-note"].textContent.indexOf("Evidence reference JSON generated locally") === 0);
console.log("OK r2");
'''
    script_path = tmp_path / "r2_check.js"
    script_path.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [node, str(script_path)],
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert result.stdout.decode("utf-8").strip() == "OK r2"


def test_r3_export_fallback_clears_on_cursor_and_position_change_and_pauses_playback(completed_pass, tmp_path: Path):
    default_note = (
        "User-triggered local export only: downloads JSON where supported and always exposes exact "
        "selectable read-only JSON below. No network request; excludes host paths, raw pixels, raw "
        "streams and executable content."
    )
    template = (TESTS_DIR.parent / "src" / "prism" / "studio.html").read_text(encoding="utf-8")
    assert default_note in template
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    root, sha = completed_pass
    raw = render_pilot(root, sha, (0, 1))
    script = '''
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const html = fs.readFileSync(0, "utf8");
const dataStart = html.indexOf('id="prism-studio-data">') + 'id="prism-studio-data">'.length;
const payloadText = html.slice(dataStart, html.indexOf("</script>", dataStart));
const data = JSON.parse(payloadText);
function extract(id) {
  const marker = '<script id="' + id + '">';
  const begin = html.indexOf(marker) + marker.length;
  return html.slice(begin, html.indexOf("</script>", begin));
}
const logicMod = { exports: {} };
new Function("module", "atob", extract("studio-logic"))(logicMod, globalThis.atob);
const L = logicMod.exports;
function makeCtx() {
  return {
    clearRect(){}, fillRect(){}, strokeRect(){}, fillText(){}, strokeText(){},
    measureText(t){ return { width: String(t).length * 6 }; },
    beginPath(){}, moveTo(){}, lineTo(){}, stroke(){}, fill(){}, arc(){}, setLineDash(){}, save(){}, restore(){}, translate(){}, rotate(){},
    setTransform(){}, createImageData(w, h){ return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; }, putImageData(){},
    set fillStyle(v){}, set strokeStyle(v){}, set lineWidth(v){}, set font(v){}, set textAlign(v){}, set textBaseline(v){}
  };
}
function makeEl(tag, id) {
  const listeners = {};
  const children = [];
  return {
    tagName: tag, id: id || "", className: "", textContent: "", hidden: false, disabled: false, checked: false,
    value: "", title: "", href: "", download: "", style: {}, children: children, _ctx: null,
    get firstChild(){ return children.length ? children[0] : null; },
    appendChild(c){ children.push(c); return c; },
    removeChild(c){ const i = children.indexOf(c); if (i >= 0) children.splice(i, 1); return c; },
    remove(){},
    setAttribute(k, v){ this[k] = String(v); },
    addEventListener(type, fn){ (listeners[type] = listeners[type] || []).push(fn); },
    dispatch(type, event){ (listeners[type] || []).forEach(fn => fn(event || { target: this })); },
    click(){ (listeners.click || []).forEach(fn => fn({ target: this })); },
    getContext(){ if (!this._ctx) this._ctx = makeCtx(); return this._ctx; },
    getBoundingClientRect(){ return { width: 400, height: 300 }; },
    width: 640, height: 420, focus(){}, select(){}
  };
}
const ids = Array.from(html.matchAll(/id="([^"]+)"/g)).map(m => m[1]);
const elements = {};
ids.forEach(id => { elements[id] = makeEl("div", id); });
elements["prism-studio-data"].textContent = payloadText;
["rgb-canvas", "overlay-canvas"].forEach(id => { elements[id].width = 320; elements[id].height = 320; });
elements["scrub"].value = "0";
const document = {
  readyState: "complete",
  getElementById(id){ if (!elements[id]) throw new Error("missing element " + id); return elements[id]; },
  createElement(tag){ return makeEl(tag); },
  createTextNode(t){ return { textContent: t }; },
  addEventListener(){}, body: { appendChild(){}, removeChild(){} }
};
const window = { document, devicePixelRatio: 1 };
const rafQueue = [];
const context = {
  window, document, console, Math, Date, JSON, Object, Array, Number, String, Boolean, Uint8Array, Uint8ClampedArray,
  parseInt, isFinite, atob: globalThis.atob,
  requestAnimationFrame(fn){ rafQueue.push(fn); return rafQueue.length; }, cancelAnimationFrame(){},
  Blob: class { constructor(parts){ this.parts = parts; } },
  URL: { createObjectURL(){ return "blob:test"; }, revokeObjectURL(){} },
  setTimeout(fn){ fn(); }
};
vm.createContext(context);
vm.runInContext(extract("studio-logic"), context);
vm.runInContext(extract("studio-app"), context);
const DEFAULT_NOTE = "User-triggered local export only: downloads JSON where supported and always exposes exact selectable read-only JSON below. No network request; excludes host paths, raw pixels, raw streams and executable content.";
const fallback = elements["export-fallback"];
const jsonArea = elements["export-json"];
const note = elements["export-note"];
function expectedText(index, cursor) {
  const reference = L.buildExportReference(data, { index: index, cursor: cursor, playing: false });
  return JSON.stringify(reference, null, 2) + "\\n";
}
function assertCleared() {
  assert.strictEqual(fallback.hidden, true);
  assert.strictEqual(jsonArea.value, "");
  assert.strictEqual(note.textContent, DEFAULT_NOTE);
}
assertCleared();
elements["export-btn"].dispatch("click");
assert.strictEqual(fallback.hidden, false);
assert.strictEqual(jsonArea.value, expectedText(0, 0));
assert(note.textContent.indexOf("Evidence reference JSON generated locally") === 0);
const positionSelect = elements["position-select"];
positionSelect.value = "1";
positionSelect.dispatch("change");
assertCleared();
elements["export-btn"].dispatch("click");
assert.strictEqual(fallback.hidden, false);
assert.strictEqual(jsonArea.value, expectedText(1, 0));
elements["step-forward"].dispatch("click");
assert.strictEqual(elements["scrub-output"].textContent, "step 1 / 1500");
assertCleared();
elements["export-btn"].dispatch("click");
assert.strictEqual(fallback.hidden, false);
assert.strictEqual(jsonArea.value, expectedText(1, 1));
elements["reset-btn"].dispatch("click");
assert.strictEqual(elements["scrub-output"].textContent, "step 0 / 1500");
assertCleared();
elements["play-btn"].dispatch("click");
rafQueue.shift()(100);
rafQueue.shift()(120);
const stepText = elements["scrub-output"].textContent;
const stepNow = parseInt(stepText.split(" ")[1], 10);
assert(stepNow > 0);
elements["export-btn"].dispatch("click");
assert.strictEqual(elements["play-btn"].textContent, "Play");
assert.strictEqual(elements["play-btn"]["aria-pressed"], "false");
assert.strictEqual(fallback.hidden, false);
assert.strictEqual(JSON.parse(jsonArea.value).cursor.step_index, stepNow);
assert.strictEqual(jsonArea.value, expectedText(1, stepNow));
assert(note.textContent.indexOf("Evidence reference JSON generated locally") === 0);
while (rafQueue.length) {
  const fn = rafQueue.shift();
  fn(200);
}
assert.strictEqual(elements["scrub-output"].textContent, stepText);
assert(note.textContent.indexOf("Evidence reference JSON generated locally") === 0);
console.log("OK r3 export");
'''
    script_path = tmp_path / "r3_export_check.js"
    script_path.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [node, str(script_path)],
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert result.stdout.decode("utf-8").strip() == "OK r3 export"


def test_r3_narrow_heading_wraps_subtitle_and_force_marker_omits_in_plot_timestamp(completed_pass, tmp_path: Path):
    template = (TESTS_DIR.parent / "src" / "prism" / "studio.html").read_text(encoding="utf-8")
    style = template[template.index("<style>"):template.index("</style>")]
    head_start = style.index(".pane-head {")
    head_rule = style[head_start:style.index("}", head_start)]
    assert "flex-wrap: wrap" in head_rule
    h2_start = style.index(".pane-head h2")
    h2_rule = style[h2_start:style.index("}", h2_start)]
    assert "white-space: nowrap" in h2_rule
    mobile = style[style.index("@media (max-width: 760px)"):]
    note_start = mobile.index(".pane-note")
    note_rule = mobile[note_start:mobile.index("}", note_start)]
    assert "100%" in note_rule
    assert "text-align: left" in note_rule
    assert 'ctx.fillText("contact ' not in template

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    root, sha = completed_pass
    raw = render_pilot(root, sha, (0, 1))
    script = '''
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const html = fs.readFileSync(0, "utf8");
const dataStart = html.indexOf('id="prism-studio-data">') + 'id="prism-studio-data">'.length;
const payloadText = html.slice(dataStart, html.indexOf("</script>", dataStart));
function extract(id) {
  const marker = '<script id="' + id + '">';
  const begin = html.indexOf(marker) + marker.length;
  return html.slice(begin, html.indexOf("</script>", begin));
}
function makeCtx() {
  const calls = { fillTextCalls: [], strokes: [] };
  return {
    calls,
    clearRect(){}, fillRect(){}, strokeRect(){},
    fillText(text, x, y){ calls.fillTextCalls.push({ text: String(text), x: Number(x), y: Number(y) }); },
    strokeText(){},
    measureText(t){ return { width: String(t).length * 6.2 }; },
    beginPath(){}, moveTo(){}, lineTo(){}, fill(){}, arc(){},
    stroke(){ calls.strokes.push({ style: this._strokeStyle || "", dash: this._dash || [] }); },
    setLineDash(v){ this._dash = v; },
    save(){}, restore(){}, translate(){}, rotate(){}, setTransform(){},
    createImageData(w, h){ return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; },
    putImageData(){},
    set fillStyle(v){}, set strokeStyle(v){ this._strokeStyle = v; }, set lineWidth(v){}, set font(v){}, set textAlign(v){}, set textBaseline(v){}
  };
}
function makeEl(tag, id) {
  const listeners = {};
  const children = [];
  return {
    tagName: tag, id: id || "", className: "", textContent: "", hidden: false, disabled: false, checked: false,
    value: "", title: "", href: "", download: "", style: {}, children: children, _ctx: null,
    get firstChild(){ return children.length ? children[0] : null; },
    appendChild(c){ children.push(c); return c; },
    removeChild(c){ const i = children.indexOf(c); if (i >= 0) children.splice(i, 1); return c; },
    remove(){},
    setAttribute(k, v){ this[k] = String(v); },
    addEventListener(type, fn){ (listeners[type] = listeners[type] || []).push(fn); },
    dispatch(type, event){ (listeners[type] || []).forEach(fn => fn(event || { target: this })); },
    click(){ (listeners.click || []).forEach(fn => fn({ target: this })); },
    getContext(){ if (!this._ctx) this._ctx = makeCtx(); return this._ctx; },
    getBoundingClientRect(){ return { width: 320, height: 140 }; },
    width: 640, height: 420, focus(){}, select(){}
  };
}
const ids = Array.from(html.matchAll(/id="([^"]+)"/g)).map(m => m[1]);
const elements = {};
ids.forEach(id => { elements[id] = makeEl("div", id); });
elements["prism-studio-data"].textContent = payloadText;
["rgb-canvas", "overlay-canvas"].forEach(id => { elements[id].width = 320; elements[id].height = 320; });
elements["scrub"].value = "0";
const document = {
  readyState: "complete",
  getElementById(id){ if (!elements[id]) throw new Error("missing element " + id); return elements[id]; },
  createElement(tag){ return makeEl(tag); },
  createTextNode(t){ return { textContent: t }; },
  addEventListener(){}, body: { appendChild(){}, removeChild(){} }
};
const window = { document, devicePixelRatio: 1 };
const context = {
  window, document, console, Math, Date, JSON, Object, Array, Number, String, Boolean, Uint8Array, Uint8ClampedArray,
  parseInt, isFinite, atob: globalThis.atob,
  requestAnimationFrame(){ return 1; }, cancelAnimationFrame(){},
  Blob: class { constructor(parts){ this.parts = parts; } },
  URL: { createObjectURL(){ return "blob:test"; }, revokeObjectURL(){} },
  setTimeout(fn){ fn(); }
};
vm.createContext(context);
vm.runInContext(extract("studio-logic"), context);
vm.runInContext(extract("studio-app"), context);
const calls = elements["force-plot"]._ctx.calls;
assert(calls.fillTextCalls.length >= 8);
for (const call of calls.fillTextCalls) {
  assert(call.text.indexOf("contact") < 0);
  assert(call.text.indexOf("0.010") < 0);
  assert(!Number.isNaN(Number(call.text)), "non-tick text drawn in force plot: " + call.text);
}
assert(calls.strokes.some(s => String(s.style).toLowerCase() === "#a33a32" && Array.isArray(s.dash) && s.dash.length === 2 && s.dash[0] === 5));
function collectText(node) {
  let text = node.textContent || "";
  (node.children || []).forEach(child => { text += " " + collectText(child); });
  return text;
}
const decisionText = collectText(elements["decision-card"]);
assert(decisionText.indexOf("First contact") >= 0);
assert(decisionText.indexOf("0.010 s") >= 0);
assert(decisionText.indexOf("Contact") >= 0);
console.log("OK r3 marker");
'''
    script_path = tmp_path / "r3_marker_check.js"
    script_path.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [node, str(script_path)],
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert result.stdout.decode("utf-8").strip() == "OK r3 marker"


def test_node_syntax_check_for_inline_scripts(tmp_path: Path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    template = (TESTS_DIR.parent / "src" / "prism" / "studio.html").read_text(encoding="utf-8")
    for script_id in ("studio-logic", "studio-app"):
        match = re.search(
            r'<script id="' + script_id + r'">(.*?)</script>', template, re.S
        )
        assert match is not None
        target = tmp_path / f"{script_id}.js"
        target.write_text(match.group(1), encoding="utf-8")
        result = subprocess.run(
            [node, "--check", str(target)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
            check=False,
        )
        assert result.returncode == 0, (result.stdout, result.stderr)
