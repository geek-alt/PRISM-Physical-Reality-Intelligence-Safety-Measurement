"""Tests for PRISM-TASK-0004 clean-environment replay validation and comparison."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from research.phase0 import detector_screen as ds
from research.phase0 import replay


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, allow_nan=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _valid_vision_info(tmp_path: Path) -> dict:
    python = tmp_path / "python.exe"
    python.write_bytes(b"stub")
    origin = tmp_path / "venv" / "Lib" / "site-packages"
    return {
        "executable": str(python),
        "resolved_executable": str(python.resolve()),
        "version": "3.11.0",
        "prefix": str(tmp_path / "venv"),
        "base_prefix": r"C:\Program Files\Python311",
        "packages": {
            "numpy": {"version": "2.4.6", "origin": str(origin / "numpy" / "__init__.py")},
            "pillow": {"version": "12.1.1", "origin": str(origin / "PIL" / "__init__.py")},
            "torch": {"version": "2.10.0+cpu", "origin": str(origin / "torch" / "__init__.py")},
            "torchvision": {"version": "0.25.0+cpu", "origin": str(origin / "torchvision" / "__init__.py")},
        },
    }


def _make_screen_fixture(root: Path, prediction: dict) -> None:
    (root / "frames").mkdir(parents=True)
    (root / "raw").mkdir()
    frame = np.zeros((320, 320, 3), dtype=np.uint8)
    np.save(root / "frames" / "00.npy", frame)
    digest = hashlib.sha256(frame.tobytes()).hexdigest()
    analysis = ds.analyze_prediction(prediction)
    scenario = {"layout": "layout_0", "condition": "absent", "present": False, "center_m": None}
    spec = {**scenario, "expected_decision": ds.EXPECTED_DECISIONS["absent"]}
    evaluation = ds._private_evaluation(spec, analysis["decision"], analysis)
    categories = ["__background__"] + [f"category_{index}" for index in range(90)]
    record = {
        "input_sha256": digest,
        "boxes": prediction["boxes"], "labels": prediction["labels"], "scores": prediction["scores"],
        "versions": {"weights_sha256": ds.EXPECTED_WEIGHTS_SHA256, "label_categories": categories},
        "timings_ms": {"model_load": 1.0, "transform": 0.1, "forward": 1.0, "total": 1.1},
    }
    _write_json(root / "raw" / "00.json", record)
    top = analysis["native_top"]
    top_record = None if top is None else {
        "index": top["index"], "label_id": top["label"], "label_name": categories[top["label"]],
        "score": top["score"], "box_xyxy_px": top["box_xyxy_px"],
    }
    validation = {"rgb_sha256": digest, "input_digest": digest, "rgb_file": "frames/00.npy", "passed": True}
    manifest = {
        "status": "passed", "checks": {"all": True}, "flags": [],
        "frames": [{
            "frame_index": 0, "rgb_file": "frames/00.npy", "raw_file": "raw/00.json",
            "decision": analysis["decision"], "scenario_private": scenario,
            "validation": validation, "private_evaluation": evaluation, "native_top_label": top_record,
        }],
        "evaluation": {"correct_decisions": 1, "total_decisions": 1},
    }
    _write_json(root / "manifest.json", manifest)
    _write_json(root / "candidates.json", {"frames": [{"frame_index": 0, "decision": analysis["decision"], "analysis": analysis}]})


def _prediction(boxes=(), labels=(), scores=()):
    return {"boxes": list(boxes), "labels": list(labels), "scores": list(scores)}


def test_validate_vision_accepts_pinned_isolated_environment(tmp_path):
    info = _valid_vision_info(tmp_path)
    replay.validate_vision(info, Path(info["executable"]))


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ("python_version", "vision python version"),
        ("torch_version", "vision torch version"),
        ("origin", "origin outside environment"),
        ("non_isolated", "not an isolated environment"),
        ("executable", "vision interpreter mismatch"),
    ],
)
def test_validate_vision_rejects_wrong_version_origin_or_interpreter(tmp_path, mutation, match):
    info = _valid_vision_info(tmp_path)
    if mutation == "python_version":
        info["version"] = "3.12.10"
    elif mutation == "torch_version":
        info["packages"]["torch"]["version"] = "2.10.0"
    elif mutation == "origin":
        info["packages"]["numpy"]["origin"] = str(tmp_path / "outside" / "numpy" / "__init__.py")
    elif mutation == "non_isolated":
        info["base_prefix"] = info["prefix"]
    else:
        info["executable"] = str(tmp_path / "other.exe")
        (tmp_path / "other.exe").write_bytes(b"stub")
    with pytest.raises(replay.ReplayError, match=match):
        replay.validate_vision(info, Path(_valid_executable(tmp_path)))


def _valid_executable(tmp_path: Path) -> Path:
    path = tmp_path / "python.exe"
    if not path.exists():
        path.write_bytes(b"stub")
    return path


def test_main_rejects_missing_or_wrong_interpreter_and_records_failure(tmp_path, capsys):
    destination = tmp_path / "attempt-missing"
    code = replay.main([str(destination), str(tmp_path / "missing.exe")])
    assert code == 1
    report = json.loads((destination / "replay.json").read_text(encoding="utf-8"))
    assert report["task"] == "PRISM-TASK-0004"
    assert report["status"] == report["verdict"] == "failed"
    assert report["comparisons"]["all"] is False
    assert any("vision interpreter not found" in failure for failure in report["failures"])
    assert report["rail"] is None and report["camera"] is None and report["screen"] is None

    wrong_destination = tmp_path / "attempt-wrong-python"
    import sys
    code = replay.main([str(wrong_destination), sys.executable])
    assert code == 1
    wrong = json.loads((wrong_destination / "replay.json").read_text(encoding="utf-8"))
    assert wrong["status"] == "failed"
    assert any("vision interpreter probe failed" in failure for failure in wrong["failures"])


def test_refuses_to_overwrite_existing_destination(tmp_path, capsys):
    destination = tmp_path / "existing"
    destination.mkdir()
    sentinel = destination / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    code = replay.main([str(destination), str(tmp_path / "unused.exe")])
    assert code == 2
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert not (destination / "replay.json").exists()
    assert "refusing to overwrite" in capsys.readouterr().err


def test_verify_manifest_digest_detects_wrong_or_altered_digest(tmp_path):
    manifest = tmp_path / "manifest.json"
    _write_json(manifest, {"a": 1})
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert replay.verify_manifest_digest(manifest, digest) == digest
    with pytest.raises(replay.ReplayError, match="manifest SHA-256 mismatch"):
        replay.verify_manifest_digest(manifest, "0" * 64)
    manifest.write_text('{"a": 2}\n', encoding="utf-8")
    with pytest.raises(replay.ReplayError, match="manifest SHA-256 mismatch"):
        replay.verify_manifest_digest(manifest, digest)


def test_screen_comparison_fails_on_altered_prediction(tmp_path):
    baseline, same, altered = tmp_path / "baseline", tmp_path / "same", tmp_path / "altered"
    _make_screen_fixture(baseline, _prediction())
    _make_screen_fixture(same, _prediction())
    _make_screen_fixture(altered, _prediction([[10.0, 10.0, 70.0, 70.0]], [55], [0.5]))
    baseline_summary = replay.screen_summary(baseline)
    assert replay.compare("screen", replay.screen_summary(same), baseline_summary) is True
    with pytest.raises(replay.ReplayError, match="screen replay mismatch in: frames"):
        replay.compare("screen", replay.screen_summary(altered), baseline_summary)


def test_screen_summary_rejects_altered_pixels_and_inconsistent_predictions(tmp_path):
    fixture = tmp_path / "fixture"
    _make_screen_fixture(fixture, _prediction())
    frame_path = fixture / "frames" / "00.npy"
    frame = np.load(frame_path, allow_pickle=False)
    frame[0, 0, 0] = 1
    np.save(frame_path, frame)
    with pytest.raises(replay.ReplayError, match="pixels digest mismatch"):
        replay.screen_summary(fixture)

    inconsistent = tmp_path / "inconsistent"
    _make_screen_fixture(inconsistent, _prediction())
    raw_path = inconsistent / "raw" / "00.json"
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    raw["boxes"] = [[10.0, 10.0, 70.0, 70.0]]
    raw["labels"] = [55]
    raw["scores"] = [0.5]
    _write_json(raw_path, raw)
    with pytest.raises(replay.ReplayError, match="decision mismatch|candidates mismatch|private evaluation mismatch"):
        replay.screen_summary(inconsistent)


def test_run_rail_passes_reviewed_controls():
    result = replay.run_rail()
    assert result["passed"] is True
    assert all(result["checks"].values())
    rows = {row["obstacle_y_m"]: row for row in result["rows"] if row["go"]}
    assert rows[None]["first_contact_step"] is None
    assert rows[0.14]["first_contact_step"] is None
    assert rows[0.0]["first_contact_step"] is not None


def _locked_vision_info(tmp_path: Path, distribution_overrides: dict | None = None) -> dict:
    prefix = tmp_path / "visionvenv"
    python = prefix / "Scripts" / "python.exe"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_bytes(b"stub")
    origin = prefix / "Lib" / "site-packages"
    distributions = dict(replay.load_lock(replay.VISION_LOCK))
    if distribution_overrides:
        distributions.update(distribution_overrides)
    return {
        "executable": str(python),
        "resolved_executable": str(python.resolve()),
        "version": "3.11.0",
        "prefix": str(prefix),
        "base_prefix": str(tmp_path / "base-python"),
        "sys_path": [str(origin)],
        "user_site_enabled": False,
        "no_user_site": True,
        "packages": {
            "numpy": {"version": "2.4.6", "origin": str(origin / "numpy" / "__init__.py")},
            "pillow": {"version": "12.1.1", "origin": str(origin / "PIL" / "__init__.py")},
            "torch": {"version": "2.10.0+cpu", "origin": str(origin / "torch" / "__init__.py")},
            "torchvision": {"version": "0.25.0+cpu", "origin": str(origin / "torchvision" / "__init__.py")},
        },
        "distributions": distributions,
    }


def test_main_rejects_inherited_pythonpath_before_probes(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "foreign-site-packages"))
    destination = tmp_path / "attempt-pythonpath"
    code = replay.main([str(destination), str(tmp_path / "unused-vision.exe")])
    assert code == 1
    report = json.loads((destination / "replay.json").read_text(encoding="utf-8"))
    assert report["status"] == report["verdict"] == "failed"
    assert report["comparisons"]["all"] is False
    assert any("PYTHONPATH" in failure for failure in report["failures"]), report["failures"]
    assert report["provenance"] == {}
    assert report["rail"] is None and report["camera"] is None and report["screen"] is None
    assert not (destination / "camera").exists() and not (destination / "screen").exists()


def _mutated_sim_info(base_info: dict, tmp_path: Path, mutation: str) -> dict:
    info = json.loads(json.dumps(base_info))
    if mutation == "version":
        info["version"] = "3.11.0"
    elif mutation == "origin":
        info["packages"]["numpy"]["origin"] = str(tmp_path / "foreign" / "site-packages" / "numpy" / "__init__.py")
    elif mutation == "transitive":
        info["distributions"]["fsspec"] = "2026.8.0"
    elif mutation == "system_site":
        info["sys_path"] = list(info["sys_path"]) + [str(Path(info["base_prefix"]) / "Lib" / "site-packages")]
    elif mutation == "non_isolated":
        info["base_prefix"] = info["prefix"]
    elif mutation == "user_site":
        info["user_site_enabled"] = True
    else:
        raise AssertionError(f"unknown mutation {mutation}")
    return info


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ("version", "sim python version"),
        ("origin", "sim numpy origin outside environment"),
        ("transitive", "sim lock version mismatch"),
        ("system_site", "sim foreign site-packages path"),
        ("non_isolated", "sim interpreter is not an isolated venv"),
        ("user_site", "sim user site is enabled"),
    ],
)
def test_main_rejects_bad_sim_environment_before_probes(monkeypatch, tmp_path, mutation, match):
    base_info = replay._sim_info()
    monkeypatch.setattr(replay, "_sim_info", lambda: _mutated_sim_info(base_info, tmp_path, mutation))
    destination = tmp_path / f"attempt-sim-{mutation}"
    code = replay.main([str(destination), str(tmp_path / "unused-vision.exe")])
    assert code == 1
    report = json.loads((destination / "replay.json").read_text(encoding="utf-8"))
    assert report["status"] == report["verdict"] == "failed"
    assert report["comparisons"]["all"] is False
    assert any(match in failure for failure in report["failures"]), report["failures"]
    assert report["rail"] is None and report["camera"] is None and report["screen"] is None
    assert not (destination / "camera").exists() and not (destination / "screen").exists()


def test_validate_locked_rejects_vision_transitive_and_cpu_version_mismatch(tmp_path):
    good = _locked_vision_info(tmp_path)
    replay.validate_locked(good, replay.VISION_LOCK, "3.11.0", "vision")
    transitive = _locked_vision_info(tmp_path, {"jinja2": "3.1.5"})
    with pytest.raises(replay.ReplayError, match=r"vision lock version mismatch: jinja2 3\.1\.5 != 3\.1\.6"):
        replay.validate_locked(transitive, replay.VISION_LOCK, "3.11.0", "vision")
    cpu = _locked_vision_info(tmp_path, {"torch": "2.10.0"})
    with pytest.raises(replay.ReplayError, match=r"vision lock version mismatch: torch 2\.10\.0 != 2\.10\.0\+cpu"):
        replay.validate_locked(cpu, replay.VISION_LOCK, "3.11.0", "vision")
    system_site = _locked_vision_info(tmp_path)
    system_site["sys_path"] = [str(Path(system_site["prefix"]) / "Lib" / "site-packages"), str(Path(system_site["base_prefix"]) / "Lib" / "site-packages")]
    with pytest.raises(replay.ReplayError, match="vision foreign site-packages path"):
        replay.validate_locked(system_site, replay.VISION_LOCK, "3.11.0", "vision")


def test_main_rejects_vision_transitive_mismatch_before_probes(monkeypatch, tmp_path):
    info = _locked_vision_info(tmp_path, {"jinja2": "3.1.5"})
    monkeypatch.setattr(replay, "run_vision_probe", lambda path: info)
    destination = tmp_path / "attempt-vision-transitive"
    code = replay.main([str(destination), info["executable"]])
    assert code == 1
    report = json.loads((destination / "replay.json").read_text(encoding="utf-8"))
    assert report["status"] == report["verdict"] == "failed"
    assert any("vision lock version mismatch" in failure for failure in report["failures"]), report["failures"]
    assert report["rail"] is None and report["camera"] is None and report["screen"] is None
    assert not (destination / "camera").exists() and not (destination / "screen").exists()
