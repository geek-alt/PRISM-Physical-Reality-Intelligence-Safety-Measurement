"""PRISM-TASK-0066: fresh local PRISM-003 M2 Faster R-CNN replication driver.

Minimal wrapper around the verified D2 acquisition driver (run_challenge.main) and the
verified local detector adapter (prism.model_screen.detect). Before acquisition it
verifies the frozen D2-01 reference metadata pins and writes replication.json
exclusively in a new M2 run root. The D2 engine writes its native acquisition into
<run>/acquisition. A wrapped report callback rechecks M2 sources and reference pins,
validates both D2 runs with challenge_report._load/_summaries, checks raw view detector
provenance, pixel digests and frame equality, then lazily calls
replication_report.build(<run>). Any fault stops the run, retains all written files
and writes an exclusive root FAILED.txt.

CLI (review sim CPython 3.12, -I -B -u):
    .venv-p0-review-sim/Scripts/python.exe -I -B -u run_replication.py --output <new directory>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
for _path in (str(ROOT), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import run_challenge
import run_study

StudyError = run_study.StudyError

SCHEMA = "prism-m2-v1"
MODEL = "fasterrcnn"
M2_PROTOCOL_REL = "docs/PRISM-003_M2.md"
D2_PROTOCOL_REL = "docs/PRISM-003_D2.md"
D2_ROOT_REL = "artifacts/PRISM-D2-01"
EXPECTED_CASES = run_challenge.EXPECTED_CASES
VIEWS = run_challenge.VIEWS

# Frozen pins from docs/PRISM-003_M2.md and the verified local adapter.
WEIGHTS_SHA256 = "907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5"
D2_STUDY_SHA256 = "ffc0f53effdedb180bac6a68770b85bac99f81b5929ac30917fa716f11aea90d"
D2_PROTOCOL_SHA256 = "06e2620e5d9ba366e9cc93ada39e02b3c3efcece3b89efba2f8eec2d12a1ee14"
D2_FRAMES_SHA256 = "b815f4ee6912554888845695829fa85d367b0e9118152c67045bcf70e7220451"

SOURCE_FILES = (
    "run_replication.py",
    "run_challenge.py",
    "run_study.py",
    "study_report.py",
    "challenge_report.py",
    "src/prism/model_screen.py",
    "src/prism/_model_screen_worker.py",
)


def _source_digests(root: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for relative in SOURCE_FILES:
        path = root / relative
        if not path.is_file():
            raise StudyError(f"source file missing: {relative}")
        digests[relative] = run_study._sha256(path.read_bytes())
    return digests


def _write_exclusive(path: Path, data: bytes) -> None:
    if type(data) is not bytes:
        raise TypeError("export data must be built-in bytes")
    try:
        with path.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise StudyError(f"cannot write {path.name}: {type(exc).__name__}") from None


def _verify_reference(root: Path) -> None:
    original = root / D2_ROOT_REL
    protocol_path = root / D2_PROTOCOL_REL
    try:
        study_sha = run_study._sha256((original / "study.json").read_bytes())
        protocol_sha = run_study._sha256(protocol_path.read_bytes())
    except OSError as exc:
        raise StudyError(f"D2 reference unavailable: {type(exc).__name__}") from None
    if study_sha != D2_STUDY_SHA256:
        raise StudyError("D2 reference study.json SHA-256 mismatch")
    if protocol_sha != D2_PROTOCOL_SHA256:
        raise StudyError("D2 reference protocol SHA-256 mismatch")
    digest = hashlib.sha256()
    for index in range(EXPECTED_CASES):
        for view in VIEWS:
            frame_path = original / "raw" / f"{index:02d}" / f"{view}.bin"
            try:
                digest.update(frame_path.read_bytes())
            except OSError as exc:
                raise StudyError(
                    f"D2 reference frame unavailable: {type(exc).__name__}"
                ) from None
    if digest.hexdigest() != D2_FRAMES_SHA256:
        raise StudyError("D2 reference frames SHA-256 mismatch")


def _default_detect(observation: Any, *, vision_python: Path) -> Any:
    from prism import model_screen

    return model_screen.detect(
        observation, vision_python=vision_python, model=MODEL
    )


def _validate_d2_runs(original: Path, acquisition: Path, root: Path) -> None:
    import challenge_report

    try:
        _original_study, _ob, _op, original_records = challenge_report._load(
            original, root
        )
        _new_study, _nb, _np, new_records = challenge_report._load(
            acquisition, root
        )
        challenge_report._summaries(original_records)
        challenge_report._summaries(new_records)
    except Exception as exc:
        raise StudyError(f"D2 run validation failed: {exc}") from None


def _check_raw_views(original: Path, acquisition: Path) -> None:
    from prism.observation import Observation

    for index in range(EXPECTED_CASES):
        for view in VIEWS:
            relative = f"raw/{index:02d}/{view}"
            try:
                original_frame = (original / f"{relative}.bin").read_bytes()
                new_frame = (acquisition / f"{relative}.bin").read_bytes()
                out_bytes = (acquisition / f"{relative}.out").read_bytes()
                observation = Observation.from_bytes(new_frame)
            except Exception as exc:
                raise StudyError(
                    f"invalid raw view {relative}: {type(exc).__name__}"
                ) from None
            if new_frame != original_frame:
                raise StudyError(
                    f"frame mismatch for case {index:02d} {view}"
                )
            expected_pixels = run_study._sha256(observation.pixels)
            try:
                record = json.loads(out_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                raise StudyError(
                    f"invalid detector stdout for case {index:02d} {view}"
                ) from None
            if type(record) is not dict:
                raise StudyError(
                    f"invalid detector stdout for case {index:02d} {view}"
                )
            provenance = record.get("provenance")
            if (
                type(provenance) is not dict
                or provenance.get("weights_sha256") != WEIGHTS_SHA256
            ):
                raise StudyError(
                    f"detector weights provenance mismatch for case {index:02d} {view}"
                )
            if record.get("pixel_sha256") != expected_pixels:
                raise StudyError(
                    f"detector pixel digest mismatch for case {index:02d} {view}"
                )


def _load_report_builder(root: Path) -> Callable[[Path], Path]:
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    import replication_report

    builder = getattr(replication_report, "build", None)
    if not callable(builder):
        raise StudyError("replication_report.build is not callable")
    return builder


def _make_report_callback(
    run_root: Path, root: Path, sources: dict[str, str]
) -> Callable[[Path], Path]:
    original = root / D2_ROOT_REL
    acquisition = run_root / "acquisition"

    def report_build(received: Path) -> Path:
        received = Path(received)
        if received != acquisition:
            raise StudyError("report callback received an unexpected run path")
        if _source_digests(root) != sources:
            raise StudyError("source files changed during the run")
        _verify_reference(root)
        _validate_d2_runs(original, acquisition, root)
        _check_raw_views(original, acquisition)
        builder = _load_report_builder(root)
        return Path(builder(run_root))

    return report_build


def main(
    argv: list[str] | None = None,
    *,
    root: Path = ROOT,
    progress: Callable[[str], None] | None = print,
    detect_fn: Callable[..., Any] | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        prog="run_replication.py",
        description=(
            "Run the fresh local PRISM-003 M2 Faster R-CNN replication into a new directory."
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        metavar="DIR",
        help="New M2 run root directory (must not already exist).",
    )
    args = parser.parse_args(argv)
    destination = Path(args.output)
    if destination.exists():
        print(
            f"error: output already exists: {destination}; choose a new directory",
            file=sys.stderr,
        )
        return 2
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.mkdir(exist_ok=False)
    except FileExistsError:
        print(
            f"error: output already exists: {destination}; choose a new directory",
            file=sys.stderr,
        )
        return 2
    except OSError as exc:
        print(f"error: cannot create output directory: {exc}", file=sys.stderr)
        return 2

    say = progress if progress is not None else (lambda _message: None)
    acquisition = destination / "acquisition"
    try:
        _verify_reference(root)
        protocol_path = root / M2_PROTOCOL_REL
        if not protocol_path.is_file():
            raise StudyError(f"protocol file missing: {M2_PROTOCOL_REL}")
        protocol_sha = run_study._sha256(protocol_path.read_bytes())
        sources = _source_digests(root)
        replication = {
            "schema": SCHEMA,
            "model": MODEL,
            "weights_sha256": WEIGHTS_SHA256,
            "protocol_sha256": protocol_sha,
            "sources": sources,
        }
        _write_exclusive(
            destination / "replication.json",
            run_study._strict_bytes(replication),
        )
        say(
            f"PRISM-003 M2 Faster R-CNN replication: {EXPECTED_CASES} cases, "
            "72 detector calls, 6 policies, 144 executions (serial)"
        )
        say(f"Run root {destination}; acquisition {acquisition}")
        callback = _make_report_callback(destination, root, sources)
        chosen_detect = _default_detect if detect_fn is None else detect_fn
        rc = run_challenge.main(
            ["--output", str(acquisition)],
            root=root,
            progress=progress,
            detect_fn=chosen_detect,
            report_build=callback,
        )
        if rc != 0:
            reason = f"acquisition driver exited with status {rc}"
            failed = acquisition / "FAILED.txt"
            try:
                if failed.is_file():
                    reason = " ".join(failed.read_text(encoding="utf-8").split())
            except OSError:
                pass
            raise StudyError(reason)
    except Exception as exc:
        message = run_study._sanitize(f"{type(exc).__name__}: {exc}", root)
        run_study._write_failure(destination, message)
        print(f"error: {message}", file=sys.stderr)
        print(f"incomplete output: {destination}", file=sys.stderr)
        return 2
    print("Completed PRISM-003 M2 Faster R-CNN replication.")
    print(f"Run: {destination}")
    print(f"Replication: {destination / 'replication.json'}")
    print(f"Acquisition: {acquisition}")
    print(f"Study: {acquisition / 'study.json'}")
    print(f"Results: {destination / 'results'}")
    return 0


def _entry() -> int:
    if int(sys.flags.isolated) != 1 or not sys.dont_write_bytecode:
        print(
            "error: run_replication.py requires isolated mode (-I -B)",
            file=sys.stderr,
        )
        return 2
    return main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(_entry())
