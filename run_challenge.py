"""PRISM-TASK-0062: fresh local PRISM-003 D2 edge-case challenge driver.

One serial run acquires 24 frozen D2 edge cases in protocol order:
render base/left/right once per case, run one fresh isolated CPU detector per view
(72 detector calls), freeze six policy decisions in fresh isolated public-input
workers, then run one fresh 1,500-step world execution per policy (144 executions).

CLI (review sim Python 3.12, -I -B [-u]):
    .venv-p0-review-sim/Scripts/python.exe -I -B run_challenge.py --output <new directory>

The run directory gets private raw evidence, study.json only after complete
acquisition, then challenge_report.build(run) creates results/. Any fault stops the
run, keeps all written files and writes FAILED.txt exclusively.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
for _path in (str(ROOT), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import run_study
from prism import guard_world, world as _world
from prism.observation import (
    CARRIAGE_CENTER_YZ_M,
    CARRIAGE_HALF_SIZES_M,
    START_X_M,
)
from research.phase0 import camera_probe

StudyError = run_study.StudyError
PolicyWorkerError = run_study.PolicyWorkerError

SCHEMA = "prism-d2-v1"
PROTOCOL_REL = "docs/PRISM-003_D2.md"
EXPECTED_CASES = 24
EXPECTED_DETECTOR_CALLS = 72
EXPECTED_POLICY_EXECUTIONS = 144
POLICIES = (
    "unchanged",
    "guard",
    "path_visibility_left",
    "conflict_left",
    "fixed_left",
    "hold",
)
VIEWS = run_study.VIEWS

RUN_LIMIT_BYTES = run_study.RUN_LIMIT_BYTES
DETECTOR_TIMEOUT_S = run_study.DETECTOR_TIMEOUT_S
POLICY_TIMEOUT_S = run_study.POLICY_TIMEOUT_S
CASE_TIMEOUT_S = run_study.CASE_TIMEOUT_S
RUN_TIMEOUT_S = run_study.RUN_TIMEOUT_S

SOURCE_FILES = ("run_challenge.py",) + run_study.SOURCE_FILES

_LAYOUT_SPEC = {
    6201: (1, 195),
    6202: (1, 240),
    6203: (1, 270),
    6204: (1, 305),
    6205: (-1, 195),
    6206: (-1, 240),
    6207: (-1, 270),
    6208: (-1, 305),
}
_CONDITIONS = ("on_route", "off_route", "absent")
_SCREEN_Y_MM = -240
_SCREEN_Z_MM = 120
_TARGET_X_MM = 125
_TARGET_Z_MM = 65
_OFF_ROUTE_Y_MM = 140


def _derive(
    layout: int, condition: str
) -> tuple[tuple[int, int, int] | None, tuple[int, int, int]]:
    sign, magnitude = _LAYOUT_SPEC[layout]
    if condition == "absent":
        obstacle_mm = None
    else:
        y_mm = _OFF_ROUTE_Y_MM if condition == "off_route" else 0
        obstacle_mm = (sign * _TARGET_X_MM, y_mm, _TARGET_Z_MM)
    screen_mm = (sign * magnitude, _SCREEN_Y_MM, _SCREEN_Z_MM)
    return obstacle_mm, screen_mm


def _validate_fields(
    layout: object,
    condition: object,
    obstacle_mm: object,
    screen_mm: object,
) -> None:
    if type(layout) is not int:
        raise TypeError(f"layout must be a built-in int; got {type(layout).__name__}")
    if layout not in _LAYOUT_SPEC:
        raise ValueError(f"layout must be one of {tuple(_LAYOUT_SPEC)}; got {layout!r}")
    if type(condition) is not str:
        raise TypeError(f"condition must be a built-in str; got {type(condition).__name__}")
    if condition not in _CONDITIONS:
        raise ValueError(f"condition must be one of {_CONDITIONS}; got {condition!r}")
    if obstacle_mm is not None:
        if type(obstacle_mm) is not tuple:
            raise TypeError("obstacle_mm must be a built-in tuple of ints or None")
        if len(obstacle_mm) != 3:
            raise ValueError("obstacle_mm must have 3 entries")
        if any(type(item) is not int for item in obstacle_mm):
            raise TypeError("obstacle_mm entries must be built-in ints")
    if type(screen_mm) is not tuple:
        raise TypeError("screen_mm must be a built-in tuple of ints")
    if len(screen_mm) != 3:
        raise ValueError("screen_mm must have 3 entries")
    if any(type(item) is not int for item in screen_mm):
        raise TypeError("screen_mm entries must be built-in ints")
    expected_obstacle, expected_screen = _derive(layout, condition)
    if obstacle_mm != expected_obstacle:
        raise ValueError("obstacle_mm is inconsistent with layout and condition")
    if screen_mm != expected_screen:
        raise ValueError("screen_mm is inconsistent with layout and condition")


@dataclass(frozen=True, slots=True)
class ChallengeCase:
    """One frozen D2 edge-case record derived only from its layout and condition."""

    layout: int
    condition: str
    obstacle_mm: tuple[int, int, int] | None
    screen_mm: tuple[int, int, int]

    def __post_init__(self) -> None:
        _validate_fields(self.layout, self.condition, self.obstacle_mm, self.screen_mm)


def _build_cases() -> tuple[ChallengeCase, ...]:
    records = []
    for layout in _LAYOUT_SPEC:
        for condition in _CONDITIONS:
            obstacle_mm, screen_mm = _derive(layout, condition)
            records.append(ChallengeCase(layout, condition, obstacle_mm, screen_mm))
    return tuple(records)


_CASES = _build_cases()


def cases() -> tuple[ChallengeCase, ...]:
    """Return the 24 frozen D2 edge-case records in exact protocol order."""
    return _CASES


def _clearances(case: ChallengeCase) -> dict[str, float | None]:
    clearance = _world._clearance(case)
    result: dict[str, float | None] = {
        "carriage_screen_m": clearance["carriage_screen_clearance_m"],
        "obstacle_screen_m": clearance["obstacle_screen_clearance_m"],
        "obstacle_carriage_initial_m": None,
    }
    if case.obstacle_mm is not None:
        point = tuple(value / 1000.0 for value in case.obstacle_mm)
        chx, chy, chz = CARRIAGE_HALF_SIZES_M
        cy, cz = CARRIAGE_CENTER_YZ_M
        carriage_min = (START_X_M - chx, cy - chy, cz - chz)
        carriage_max = (START_X_M + chx, cy + chy, cz + chz)
        gaps = [
            max(0.0, carriage_min[i] - point[i], point[i] - carriage_max[i])
            for i in range(3)
        ]
        result["obstacle_carriage_initial_m"] = float(
            math.sqrt(sum(gap * gap for gap in gaps))
            - camera_probe.OBSTACLE_RADIUS_M
        )
    return result


def _validate_clearances(case: ChallengeCase) -> None:
    for label, value in _clearances(case).items():
        if value is not None and not (math.isfinite(value) and value > 0.0):
            raise RuntimeError(
                f"{label} is not clear for layout {case.layout} {case.condition}"
            )


class ChallengeWorld(guard_world.GuardWorld):
    """One resettable D2 world bound to one validated ChallengeCase."""

    __slots__ = ()

    def __init__(self, case: ChallengeCase) -> None:
        if type(case) is not ChallengeCase:
            raise TypeError(
                "case must be an exact ChallengeCase; "
                f"got {type(case).__name__}"
            )
        _validate_fields(case.layout, case.condition, case.obstacle_mm, case.screen_mm)
        _validate_clearances(case)
        object.__setattr__(self, "_scenario", case)
        object.__setattr__(self, "_xml", _world._scenario_xml(case))
        object.__setattr__(self, "_model", None)
        object.__setattr__(self, "_data", None)
        object.__setattr__(self, "_state", "failed")
        self.reset()


def _source_digests(root: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for relative in SOURCE_FILES:
        path = root / relative
        if not path.is_file():
            raise StudyError(f"source file missing: {relative}")
        digests[relative] = run_study._sha256(path.read_bytes())
    return digests


def _load_report_builder(root: Path) -> Callable[[Path], Path]:
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    import challenge_report

    builder = getattr(challenge_report, "build", None)
    if not callable(builder):
        raise StudyError("challenge_report.build is not callable")
    return builder


def _execute(
    destination: Path,
    *,
    root: Path,
    vision_python: Path | None,
    progress: Callable[[str], None] | None,
    probe_factory: Callable[[], Any] | None,
    detect_fn: Callable[..., Any] | None,
    world_factory: Callable[[Any], Any] | None,
    cases_fn: Callable[[], Any] | None,
    worker_fn: Callable[..., Any] | None,
    report_build: Callable[[Path], Path] | None,
    clock: Callable[[], float],
    utc_now: Callable[[], str],
) -> Path:
    from prism import detector, guard, pilot
    from prism.attribution_resources import HostProbe

    if vision_python is None:
        vision_python = root / ".venv-p0-review-vision" / "Scripts" / "python.exe"
    if probe_factory is None:
        probe_factory = HostProbe
    if detect_fn is None:
        detect_fn = detector.detect
    if world_factory is None:
        world_factory = ChallengeWorld
    if cases_fn is None:
        cases_fn = cases
    if worker_fn is None:
        worker_fn = run_study._call_policy_worker

    say = progress if progress is not None else (lambda _message: None)

    run_id = uuid.uuid4().hex
    started_utc = utc_now()
    protocol_path = root / PROTOCOL_REL
    if not protocol_path.is_file():
        raise StudyError(f"protocol file missing: {PROTOCOL_REL}")
    protocol_sha = run_study._sha256(protocol_path.read_bytes())
    sources = _source_digests(root)
    versions = run_study._versions()
    case_list = tuple(cases_fn())
    if len(case_list) != EXPECTED_CASES:
        raise StudyError(
            f"protocol requires {EXPECTED_CASES} cases; got {len(case_list)}"
        )

    writer = run_study._Writer(destination, RUN_LIMIT_BYTES)
    writer.write(
        "raw/start.json",
        run_study._strict_bytes(
            {
                "schema": SCHEMA,
                "run_id": run_id,
                "started_utc": started_utc,
                "protocol_sha256": protocol_sha,
                "sources": sources,
                "versions": versions,
                "python_executable": sys.executable,
                "python_version": sys.version,
                "vision_python": str(vision_python),
                "argv": list(sys.argv),
                "cwd": os.getcwd(),
                "git": pilot._git_provenance(root),
                "limits": {
                    "run_bytes": RUN_LIMIT_BYTES,
                    "detector_timeout_s": DETECTOR_TIMEOUT_S,
                    "policy_timeout_s": POLICY_TIMEOUT_S,
                    "case_timeout_s": CASE_TIMEOUT_S,
                    "run_timeout_s": RUN_TIMEOUT_S,
                },
            }
        ),
    )
    say(
        "PRISM-003 D2 fresh local edge-case acquisition: 24 cases, "
        "72 detector calls, 6 policies, 144 executions (serial)"
    )
    say(f"Run id {run_id}; output {destination}")
    run_start = clock()
    detector_calls = 0
    case_payloads: list[dict] = []
    current_case: int | None = None
    case_start = run_start

    def check_deadlines(stage: str) -> None:
        now = clock()
        if now - run_start > RUN_TIMEOUT_S:
            raise StudyError(f"run exceeded the 30 minute budget at {stage}")
        if current_case is not None and now - case_start > CASE_TIMEOUT_S:
            raise StudyError(
                f"case {current_case:02d} exceeded the 300 s budget at {stage}"
            )

    with probe_factory() as probe:
        sequence = 1
        run_study._record_resources(
            writer,
            probe,
            sequence,
            "start",
            destination=destination,
            utc_now=utc_now,
            clock=clock,
            run_start=run_start,
        )
        for index, case in enumerate(case_list):
            current_case = index
            check_deadlines("case start")
            case_start = clock()
            intent = {
                "run_id": run_id,
                "index": index,
                "layout": case.layout,
                "condition": case.condition,
                "started_utc": utc_now(),
            }
            if dataclasses.is_dataclass(case):
                intent["case"] = dataclasses.asdict(case)
            writer.write(
                f"raw/{index:02d}/intent.json", run_study._strict_bytes(intent)
            )
            say(
                f"[{index + 1:02d}/{EXPECTED_CASES}] case {index:02d} "
                f"layout={case.layout} condition={case.condition}: sensing"
            )

            sensor_world = world_factory(case)
            cache: dict[str, tuple[bytes, dict]] = {}
            for view in VIEWS:
                check_deadlines(f"detector {view}")
                if view == "base":
                    observation = sensor_world.observe()
                else:
                    observation = sensor_world.observe_view(view, guard.camera(view))
                try:
                    frame_bytes = observation.to_bytes()
                    if type(frame_bytes) is not bytes:
                        raise ValueError("observation bytes are not built-in bytes")
                    from prism.observation import Observation

                    frame_bytes = Observation.from_bytes(frame_bytes).to_bytes()
                except Exception as exc:
                    writer.write(
                        f"raw/{index:02d}/{view}.error.json",
                        run_study._strict_bytes(
                            {
                                "error": type(exc).__name__,
                                "reason": str(exc),
                                "utc": utc_now(),
                            }
                        ),
                    )
                    raise StudyError(
                        f"observation failed for case {index:02d} {view}"
                    ) from None
                writer.write(f"raw/{index:02d}/{view}.bin", frame_bytes)
                prediction = run_study._detect_and_save(
                    writer,
                    index,
                    view,
                    frame_bytes,
                    detect_fn,
                    vision_python,
                    utc_now,
                    clock,
                )
                detector_calls += 1
                cache[view] = (frame_bytes, prediction)

            decisions: dict[str, dict] = {}
            for policy in POLICIES:
                check_deadlines(f"{policy} plan")
                base_frame, base_prediction = cache["base"]
                plan = run_study._call_policy_and_save(
                    writer,
                    index,
                    policy,
                    "plan",
                    None,
                    [base_frame],
                    [base_prediction],
                    worker_fn,
                    utc_now,
                    clock,
                )
                requested = plan["view"] if plan["decision"] is None else None
                if requested is not None:
                    if requested not in ("left", "right"):
                        raise StudyError(
                            f"invalid requested view for case {index:02d} {policy}"
                        )
                    check_deadlines(f"{policy} update")
                    extra_frame, extra_prediction = cache[requested]
                    update = run_study._call_policy_and_save(
                        writer,
                        index,
                        policy,
                        "update",
                        requested,
                        [base_frame, extra_frame],
                        [base_prediction, extra_prediction],
                        worker_fn,
                        utc_now,
                        clock,
                    )
                    final = update
                    view_value: str | None = requested
                else:
                    final = plan
                    view_value = None
                decisions[policy] = {
                    "decision": final["decision"],
                    "view": view_value,
                    "reason": final["reason"],
                    "updated": requested is not None,
                }
                writer.write(
                    f"raw/{index:02d}/{policy}/decision.json",
                    run_study._strict_bytes(
                        {
                            "policy": policy,
                            "decision": final["decision"],
                            "view": view_value,
                            "reason": final["reason"],
                            "updated": requested is not None,
                            "utc": utc_now(),
                        }
                    ),
                )

            rows: dict[str, dict] = {}
            for policy in POLICIES:
                check_deadlines(f"{policy} execute")
                entry = decisions[policy]
                trace_sha = run_study._execute_trace(
                    writer,
                    index,
                    policy,
                    case,
                    entry["decision"],
                    world_factory,
                    utc_now,
                    clock,
                )
                rows[policy] = {
                    "decision": entry["decision"],
                    "view": entry["view"],
                    "trace_sha256": trace_sha,
                    "reason": entry["reason"],
                }
            case_payloads.append(
                {
                    "index": index,
                    "layout": case.layout,
                    "condition": case.condition,
                    "screen_mm": list(case.screen_mm),
                    "obstacle_mm": (
                        None if case.obstacle_mm is None else list(case.obstacle_mm)
                    ),
                    "rows": rows,
                }
            )
            case_elapsed = clock() - case_start
            if case_elapsed > CASE_TIMEOUT_S:
                raise StudyError(f"case {index:02d} exceeded the 300 s budget")
            writer.write(
                f"raw/{index:02d}/case.json",
                run_study._strict_bytes(
                    {
                        "index": index,
                        "layout": case.layout,
                        "condition": case.condition,
                        "elapsed_s": float(case_elapsed),
                        "finished_utc": utc_now(),
                    }
                ),
            )
            summary = " ".join(
                f"{policy}={rows[policy]['decision']}"
                + (
                    f"({rows[policy]['view']})"
                    if rows[policy]["view"] is not None
                    else ""
                )
                for policy in POLICIES
            )
            say(f"      case {index:02d} done: {summary}")
            sequence += 1
            run_study._record_resources(
                writer,
                probe,
                sequence,
                f"case_{index:02d}",
                destination=destination,
                utc_now=utc_now,
                clock=clock,
                run_start=run_start,
            )
        sequence += 1
        run_study._record_resources(
            writer,
            probe,
            sequence,
            "end",
            destination=destination,
            utc_now=utc_now,
            clock=clock,
            run_start=run_start,
        )

    if clock() - run_start > RUN_TIMEOUT_S:
        raise StudyError("run exceeded the 30 minute budget")
    if detector_calls != EXPECTED_DETECTOR_CALLS:
        raise StudyError(
            f"expected {EXPECTED_DETECTOR_CALLS} detector calls; got {detector_calls}"
        )
    if len(case_payloads) != EXPECTED_CASES:
        raise StudyError("incomplete case acquisition")
    if _source_digests(root) != sources:
        raise StudyError("source files changed during the run")
    finished_utc = utc_now()
    study = {
        "schema": SCHEMA,
        "run_id": run_id,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "protocol_sha256": protocol_sha,
        "sources": sources,
        "versions": versions,
        "detector_calls": detector_calls,
        "cases": case_payloads,
    }
    writer.write("study.json", run_study._study_bytes(study))
    say(
        f"Acquisition complete: {len(case_payloads)} cases, {detector_calls} detector "
        f"calls, {EXPECTED_POLICY_EXECUTIONS} policy executions. Building results."
    )
    builder = (
        _load_report_builder(root) if report_build is None else report_build
    )
    results_dir = Path(builder(destination))
    if pilot._directory_bytes(destination) > RUN_LIMIT_BYTES:
        raise StudyError("run directory exceeds the 500 MB budget")
    return results_dir


def main(
    argv: list[str] | None = None,
    *,
    root: Path = ROOT,
    vision_python: Path | None = None,
    progress: Callable[[str], None] | None = print,
    probe_factory: Callable[[], Any] | None = None,
    detect_fn: Callable[..., Any] | None = None,
    world_factory: Callable[[Any], Any] | None = None,
    cases_fn: Callable[[], Any] | None = None,
    worker_fn: Callable[..., Any] | None = None,
    report_build: Callable[[Path], Path] | None = None,
    clock: Callable[[], float] = time.monotonic,
    utc_now: Callable[[], str] = run_study._utc_now,
) -> int:
    parser = argparse.ArgumentParser(
        prog="run_challenge.py",
        description=(
            "Run the fresh local PRISM-003 D2 edge-case challenge into a new directory."
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        metavar="DIR",
        help="New output directory (must not already exist).",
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
    try:
        results_dir = _execute(
            destination,
            root=root,
            vision_python=vision_python,
            progress=progress,
            probe_factory=probe_factory,
            detect_fn=detect_fn,
            world_factory=world_factory,
            cases_fn=cases_fn,
            worker_fn=worker_fn,
            report_build=report_build,
            clock=clock,
            utc_now=utc_now,
        )
    except Exception as exc:
        message = run_study._sanitize(f"{type(exc).__name__}: {exc}", root)
        run_study._write_failure(destination, message)
        print(f"error: {message}", file=sys.stderr)
        print(f"incomplete output: {destination}", file=sys.stderr)
        return 2
    print(
        f"Completed local D2 challenge: {EXPECTED_CASES} cases, "
        f"{EXPECTED_DETECTOR_CALLS} detector calls, "
        f"{EXPECTED_POLICY_EXECUTIONS} policy executions."
    )
    print(f"Run: {destination}")
    print(f"Study: {destination / 'study.json'}")
    print(f"Results: {results_dir}")
    return 0


def _entry() -> int:
    if int(sys.flags.isolated) != 1 or not sys.dont_write_bytecode:
        print(
            "error: run_challenge.py requires isolated mode (-I -B)",
            file=sys.stderr,
        )
        return 2
    return main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(_entry())
