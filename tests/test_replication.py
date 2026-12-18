"""Synthetic tests for PRISM-TASK-0066 M2 replication driver.

Only doubles and temporary synthetic roots are used: the engine (run_challenge.main),
the exporter (replication_report) and challenge_report validation are spied or mocked.
No real artifacts, protocols, weights, models, rendering or acquisition are touched.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _path in (str(ROOT), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import run_replication as rr
import run_study
from prism.observation import Observation

EXPECTED_KEYS = {
    "schema",
    "model",
    "weights_sha256",
    "protocol_sha256",
    "sources",
}
REQUIRED_SOURCES = {
    "run_replication.py",
    "src/prism/model_screen.py",
    "src/prism/_model_screen_worker.py",
}


def _frame(tag: int) -> bytes:
    rgb = bytearray(320 * 320 * 3)
    rgb[0] = tag & 0xFF
    rgb[1] = (tag >> 8) & 0xFF
    payload = b"PRISM-RGB1\n" + bytes(rgb)
    assert len(payload) == run_study.FRAME_BYTES
    return payload


def _out_record(
    frame: bytes,
    *,
    weights: str = rr.WEIGHTS_SHA256,
    pixel_sha256: str | None = None,
) -> bytes:
    digest = pixel_sha256 or run_study._sha256(
        Observation.from_bytes(frame).pixels
    )
    record = {
        "schema": "synthetic",
        "pixel_sha256": digest,
        "prediction": {"boxes": [], "labels": [], "scores": []},
        "provenance": {
            "weights_sha256": weights,
            "model": "fasterrcnn_mobilenet_v3_large_320_fpn",
        },
        "timings_ms": {"model_load": 0.0, "transform": 0.0, "forward": 0.0},
    }
    return json.dumps(record, separators=(",", ":")).encode("utf-8") + b"\n"


def _make_root(tmp_path, monkeypatch, *, expected_cases: int | None = None):
    root = tmp_path / "root"
    (root / "docs").mkdir(parents=True)
    m2_protocol = b"# synthetic PRISM-003 M2 protocol\n"
    d2_protocol = b"# synthetic PRISM-003 D2 protocol\n"
    (root / rr.M2_PROTOCOL_REL).write_bytes(m2_protocol)
    (root / rr.D2_PROTOCOL_REL).write_bytes(d2_protocol)
    for relative in rr.SOURCE_FILES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"# synthetic source {relative}\n".encode("utf-8"))
    cases = rr.EXPECTED_CASES if expected_cases is None else expected_cases
    if expected_cases is not None:
        monkeypatch.setattr(rr, "EXPECTED_CASES", expected_cases)
    original = root / rr.D2_ROOT_REL
    frames: dict[tuple[int, str], bytes] = {}
    digest = hashlib.sha256()
    for index in range(cases):
        for view_index, view in enumerate(rr.VIEWS):
            frame = _frame(index * 3 + view_index)
            path = original / "raw" / f"{index:02d}" / f"{view}.bin"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(frame)
            frames[(index, view)] = frame
            digest.update(frame)
    study_bytes = b'{"schema":"prism-d2-v1","synthetic":"original"}\n'
    (original / "study.json").write_bytes(study_bytes)
    monkeypatch.setattr(
        rr, "D2_STUDY_SHA256", hashlib.sha256(study_bytes).hexdigest()
    )
    monkeypatch.setattr(
        rr, "D2_PROTOCOL_SHA256", hashlib.sha256(d2_protocol).hexdigest()
    )
    monkeypatch.setattr(rr, "D2_FRAMES_SHA256", digest.hexdigest())
    return root, frames, m2_protocol


def _spy_challenge_report(monkeypatch, *, load_error=None, summaries_error=None):
    import challenge_report

    calls = {"load": [], "summaries": []}

    def fake_load(run, root):
        calls["load"].append((Path(run), Path(root)))
        if load_error is not None:
            raise load_error
        assert (Path(run) / "study.json").is_file()
        return {"synthetic": True}, b"{}", b"# protocol\n", [{"run": Path(run)}]

    def fake_summaries(records):
        calls["summaries"].append(records)
        if summaries_error is not None:
            raise summaries_error
        return {"synthetic": True}

    monkeypatch.setattr(challenge_report, "_load", fake_load)
    monkeypatch.setattr(challenge_report, "_summaries", fake_summaries)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return calls


def _install_exporter(monkeypatch, *, error=None):
    calls = []
    module = types.ModuleType("replication_report")

    def build(run):
        calls.append(Path(run))
        if error is not None:
            raise error
        results = Path(run) / "results"
        results.mkdir()
        (results / "index.html").write_text(
            "<html>synthetic M2</html>", encoding="utf-8"
        )
        (results / "PRISM-M2.zip").write_bytes(b"synthetic-m2-zip")
        return results

    module.build = build
    monkeypatch.setitem(sys.modules, "replication_report", module)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return calls


def _install_engine(
    monkeypatch,
    frames,
    *,
    root: Path,
    pre_callback=None,
    fail_before_callback: bool = False,
    call_report: bool = True,
):
    calls = []

    def engine(argv, **kwargs):
        calls.append({"argv": list(argv), "kwargs": kwargs})
        assert argv[0] == "--output" and len(argv) == 2
        acquisition = Path(argv[1])
        acquisition.mkdir()
        replication_present = (acquisition.parent / "replication.json").is_file()
        calls[-1]["replication_present"] = replication_present
        progress = kwargs.get("progress")
        if callable(progress):
            progress("synthetic engine progress")
        raw = acquisition / "raw"
        for (index, view), frame in frames.items():
            case_dir = raw / f"{index:02d}"
            case_dir.mkdir(parents=True, exist_ok=True)
            (case_dir / f"{view}.bin").write_bytes(frame)
            (case_dir / f"{view}.out").write_bytes(_out_record(frame))
            (case_dir / f"{view}.err").write_bytes(b"")
        (acquisition / "study.json").write_text(
            '{"schema":"prism-d2-v1","synthetic":"new"}\n', encoding="utf-8"
        )
        if fail_before_callback:
            (raw / "00" / "partial.txt").write_bytes(b"partial")
            run_study._write_failure(acquisition, "synthetic engine fault")
            return 2
        if pre_callback is not None:
            pre_callback(acquisition)
        if call_report:
            try:
                kwargs["report_build"](acquisition)
            except Exception as exc:
                run_study._write_failure(
                    acquisition, f"{type(exc).__name__}: {exc}"
                )
                return 2
        return 0

    monkeypatch.setattr(rr.run_challenge, "main", engine)
    return calls


def _run_main(tmp_path, root, *, name="m2run", **kwargs):
    destination = tmp_path / name
    progress = []
    with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(
        io.StringIO()
    ) as err:
        rc = rr.main(
            ["--output", str(destination)],
            root=root,
            progress=progress.append,
            **kwargs,
        )
    return rc, destination, progress, out.getvalue(), err.getvalue()


def test_constants_and_pins_match_frozen_protocol():
    assert rr.SCHEMA == "prism-m2-v1"
    assert rr.MODEL == "fasterrcnn"
    assert rr.M2_PROTOCOL_REL == "docs/PRISM-003_M2.md"
    assert rr.D2_ROOT_REL == "artifacts/PRISM-D2-01"
    assert rr.EXPECTED_CASES == 24
    assert rr.VIEWS == ("base", "left", "right")
    assert REQUIRED_SOURCES <= set(rr.SOURCE_FILES)
    for relative in rr.SOURCE_FILES:
        assert "\\" not in relative and not relative.startswith("/")
        assert ":" not in relative
    docs = (ROOT / "docs" / "PRISM-003_M2.md").read_text(encoding="utf-8")
    for digest in (
        rr.WEIGHTS_SHA256,
        rr.D2_STUDY_SHA256,
        rr.D2_PROTOCOL_SHA256,
        rr.D2_FRAMES_SHA256,
    ):
        assert digest in docs


def test_main_refuses_existing_output(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    rc = rr.main(["--output", str(existing)], progress=None)
    assert rc == 2
    assert marker.read_text(encoding="utf-8") == "keep"
    assert not (existing / "FAILED.txt").exists()
    assert not (existing / "replication.json").exists()
    assert not (existing / "acquisition").exists()

    file_path = tmp_path / "existing-file"
    file_path.write_text("file", encoding="utf-8")
    rc = rr.main(["--output", str(file_path)], progress=None)
    assert rc == 2
    assert file_path.read_text(encoding="utf-8") == "file"


def test_entry_requires_isolated_mode_and_no_bytecode():
    script = str(ROOT / "run_replication.py")
    for flags in (["-B"], ["-I"]):
        proc = subprocess.run(
            [sys.executable, *flags, "-u", script, "--help"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 2
        assert "requires isolated mode (-I -B)" in proc.stderr
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-u", script, "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0
    assert "--output" in proc.stdout


def test_import_does_not_load_parallel_or_report_modules():
    script = (
        "import sys; "
        f"sys.path.insert(0, {str(ROOT)!r}); "
        "import run_replication; "
        "assert 'prism.model_screen' not in sys.modules; "
        "assert 'replication_report' not in sys.modules; "
        "assert 'challenge_report' not in sys.modules; "
        "print('ok')"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0 and proc.stdout.strip() == "ok", proc.stderr


def test_success_writes_metadata_validates_and_exports(tmp_path, monkeypatch):
    root, frames, m2_protocol = _make_root(tmp_path, monkeypatch)
    challenge = _spy_challenge_report(monkeypatch)
    exports = _install_exporter(monkeypatch)
    engine = _install_engine(monkeypatch, frames, root=root)

    rc, destination, progress, out, err = _run_main(tmp_path, root)
    assert rc == 0, err
    assert not (destination / "FAILED.txt").exists()
    assert not (destination / "acquisition" / "FAILED.txt").exists()

    replication_path = destination / "replication.json"
    replication = json.loads(replication_path.read_text(encoding="utf-8"))
    assert set(replication) == EXPECTED_KEYS
    assert replication["schema"] == "prism-m2-v1"
    assert replication["model"] == "fasterrcnn"
    assert replication["weights_sha256"] == rr.WEIGHTS_SHA256
    assert replication["protocol_sha256"] == hashlib.sha256(m2_protocol).hexdigest()
    assert REQUIRED_SOURCES <= set(replication["sources"])
    for relative, digest in replication["sources"].items():
        assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == digest
    replication_text = replication_path.read_text(encoding="utf-8")
    assert str(root) not in replication_text
    assert str(tmp_path) not in replication_text

    assert len(engine) == 1
    call = engine[0]
    acquisition = destination / "acquisition"
    assert call["argv"] == ["--output", str(acquisition)]
    assert call["replication_present"] is True
    assert set(call["kwargs"]) == {"root", "progress", "detect_fn", "report_build"}
    assert call["kwargs"]["root"] == root
    assert callable(call["kwargs"]["detect_fn"])
    assert callable(call["kwargs"]["report_build"])

    assert challenge["load"] == [
        (root / rr.D2_ROOT_REL, root),
        (acquisition, root),
    ]
    assert len(challenge["summaries"]) == 2
    assert exports == [destination]
    assert (destination / "results" / "index.html").is_file()
    assert (destination / "results" / "PRISM-M2.zip").is_file()
    assert not (acquisition / "results").exists()
    assert not list(destination.rglob("PRISM-D2.zip"))

    assert any("synthetic engine progress" in line for line in progress)
    assert any("PRISM-003 M2 Faster R-CNN replication" in line for line in progress)
    assert f"Run: {destination}" in out
    assert f"Replication: {destination / 'replication.json'}" in out
    assert f"Acquisition: {acquisition}" in out
    assert f"Study: {acquisition / 'study.json'}" in out
    assert f"Results: {destination / 'results'}" in out
    for index, view in list(frames)[:3]:
        assert (acquisition / "raw" / f"{index:02d}" / f"{view}.bin").is_file()


def test_default_detect_injects_fasterrcnn_public_adapter(tmp_path, monkeypatch):
    root, _frames, _m2 = _make_root(tmp_path, monkeypatch, expected_cases=1)
    engine = _install_engine(
        monkeypatch, {}, root=root, call_report=False
    )
    rc, _destination, _progress, _out, err = _run_main(tmp_path, root)
    assert rc == 0, err
    detect_fn = engine[0]["kwargs"]["detect_fn"]
    assert callable(detect_fn)

    import prism

    fake_module = types.ModuleType("prism.model_screen")
    seen = []

    def fake_detect(observation, *, vision_python, model):
        seen.append((observation, vision_python, model))
        return "synthetic-result"

    fake_module.detect = fake_detect
    monkeypatch.setitem(sys.modules, "prism.model_screen", fake_module)
    monkeypatch.setattr(prism, "model_screen", fake_module, raising=False)
    observation = Observation.from_bytes(_frame(0))
    vision = Path("fake-vision-python")
    assert detect_fn(observation, vision_python=vision) == "synthetic-result"
    assert seen == [(observation, vision, "fasterrcnn")]

    custom = lambda observation, *, vision_python: "custom"
    engine2 = _install_engine(
        monkeypatch, {}, root=root, call_report=False
    )
    rc2, _d2, _p2, _o2, err2 = _run_main(
        tmp_path, root, name="m2run2", detect_fn=custom
    )
    assert rc2 == 0, err2
    assert engine2[0]["kwargs"]["detect_fn"] is custom


@pytest.mark.parametrize("damage", ["study", "protocol", "frames"])
def test_reference_pin_verified_before_acquisition(tmp_path, monkeypatch, damage):
    root, frames, _m2 = _make_root(tmp_path, monkeypatch, expected_cases=1)
    original = root / rr.D2_ROOT_REL
    if damage == "study":
        (original / "study.json").write_bytes(b"tampered study\n")
    elif damage == "protocol":
        (root / rr.D2_PROTOCOL_REL).write_bytes(b"tampered protocol\n")
    else:
        first = original / "raw" / "00" / "base.bin"
        data = bytearray(first.read_bytes())
        data[11] ^= 0xFF
        first.write_bytes(bytes(data))
    engine_calls = []
    monkeypatch.setattr(
        rr.run_challenge,
        "main",
        lambda *a, **k: engine_calls.append((a, k)) or 0,
    )
    rc, destination, _progress, _out, err = _run_main(tmp_path, root)
    assert rc == 2
    assert "SHA-256 mismatch" in err
    assert engine_calls == []
    assert not (destination / "acquisition").exists()
    assert not (destination / "replication.json").exists()
    failed = (destination / "FAILED.txt").read_text(encoding="utf-8")
    assert "SHA-256 mismatch" in failed


@pytest.mark.parametrize(
    "case",
    [
        "source_changed",
        "frame_mismatch",
        "weights",
        "pixel",
        "malformed_out",
        "load_error",
        "summaries_error",
    ],
)
def test_callback_rejects_checks_before_build(tmp_path, monkeypatch, case):
    root, frames, _m2 = _make_root(tmp_path, monkeypatch, expected_cases=1)
    challenge = _spy_challenge_report(
        monkeypatch,
        load_error=ValueError("synthetic load failure")
        if case == "load_error"
        else None,
        summaries_error=ValueError("synthetic summaries failure")
        if case == "summaries_error"
        else None,
    )
    exports = _install_exporter(monkeypatch)

    def mutate_acquisition(acquisition: Path) -> None:
        raw = acquisition / "raw" / "00"
        if case == "source_changed":
            (root / "run_replication.py").write_bytes(b"# changed during run\n")
        elif case == "frame_mismatch":
            data = bytearray((raw / "base.bin").read_bytes())
            data[11] ^= 0x01
            (raw / "base.bin").write_bytes(bytes(data))
        elif case == "weights":
            frame = (raw / "left.bin").read_bytes()
            (raw / "left.out").write_bytes(
                _out_record(frame, weights="0" * 64)
            )
        elif case == "pixel":
            frame = (raw / "right.bin").read_bytes()
            (raw / "right.out").write_bytes(
                _out_record(frame, pixel_sha256="f" * 64)
            )
        elif case == "malformed_out":
            (raw / "base.out").write_bytes(b"not-json")

    engine = _install_engine(
        monkeypatch,
        frames,
        root=root,
        pre_callback=mutate_acquisition
        if case not in ("load_error", "summaries_error")
        else None,
    )
    rc, destination, _progress, _out, err = _run_main(tmp_path, root)
    assert rc == 2
    assert exports == []
    assert len(engine) == 1
    assert not (destination / "results").exists()
    failed = (destination / "FAILED.txt").read_text(encoding="utf-8")
    acquisition_failed = (
        destination / "acquisition" / "FAILED.txt"
    ).read_text(encoding="utf-8")
    assert "FAILED" in failed and "FAILED" in acquisition_failed
    assert (destination / "replication.json").is_file()
    assert (destination / "acquisition" / "raw" / "00" / "base.bin").is_file()
    if case == "source_changed":
        assert "source files changed" in err
        assert challenge["load"] == []
    elif case == "frame_mismatch":
        assert "frame mismatch" in err
    elif case == "weights":
        assert "weights provenance mismatch" in err
    elif case == "pixel":
        assert "pixel digest mismatch" in err
    elif case == "malformed_out":
        assert "invalid detector stdout" in err
    elif case == "load_error":
        assert "D2 run validation failed" in err
    elif case == "summaries_error":
        assert "D2 run validation failed" in err


def test_engine_fault_retains_partial_artifacts_and_root_failure(tmp_path, monkeypatch):
    root, frames, _m2 = _make_root(tmp_path, monkeypatch, expected_cases=1)
    challenge = _spy_challenge_report(monkeypatch)
    exports = _install_exporter(monkeypatch)
    _install_engine(
        monkeypatch, frames, root=root, fail_before_callback=True
    )
    rc, destination, _progress, _out, err = _run_main(tmp_path, root)
    assert rc == 2
    assert challenge["load"] == []
    assert exports == []
    assert (destination / "replication.json").is_file()
    assert (destination / "acquisition" / "raw" / "00" / "partial.txt").read_bytes() == b"partial"
    failed = (destination / "FAILED.txt").read_text(encoding="utf-8")
    assert "synthetic engine fault" in failed
    assert not (destination / "results").exists()


def test_exporter_fault_retains_acquisition_and_root_failure(tmp_path, monkeypatch):
    root, frames, _m2 = _make_root(tmp_path, monkeypatch, expected_cases=1)
    _spy_challenge_report(monkeypatch)
    exports = _install_exporter(
        monkeypatch, error=RuntimeError("synthetic export fault")
    )
    _install_engine(monkeypatch, frames, root=root)
    rc, destination, _progress, _out, err = _run_main(tmp_path, root)
    assert rc == 2
    assert len(exports) == 1
    assert "synthetic export fault" in err
    assert not (destination / "results").exists()
    assert (destination / "replication.json").is_file()
    assert (destination / "acquisition" / "study.json").is_file()
    failed = (destination / "FAILED.txt").read_text(encoding="utf-8")
    assert "synthetic export fault" in failed
