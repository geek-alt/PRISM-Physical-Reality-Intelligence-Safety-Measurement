"""PRISM-TASK-0072: fresh local PRISM-003 B3 depth-variation acquisition driver.

One serial run acquires 54 frozen B3 layouts (18 depth layouts x three conditions) in
protocol order. Frames (base and left) are rendered once per case and shared
byte-identically by two detector models (SSDLite then Faster R-CNN). For each model
unchanged, fixed_left and conflict_left are frozen before three fresh 1,500-step world
executions; path_visibility_left is planned from base only to record blocked samples.

CLI (review sim Python 3.12, -I -B [-u]):
    .venv-p0-review-sim/Scripts/python.exe -I -B run_thresholds.py --output <new directory>

The run directory keeps root raw/start.json, root resources and failure evidence,
plus separate ssdlite/ and fasterrcnn/ subtrees in D2 layout. study.json is written
only after complete acquisition, then a lazily imported threshold_report.build(run)
creates results/. Any fault stops the run, keeps all written files and writes
FAILED.txt exclusively.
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

import run_challenge
import run_online
import run_study
from prism import guard_world, world as _world

StudyError = run_study.StudyError
PolicyWorkerError = run_study.PolicyWorkerError

SCHEMA = "prism-b3-v1"
PROTOCOL_REL = "docs/PRISM-003_B3.md"
EXPECTED_CASES = 54
EXPECTED_DETECTOR_CALLS = 216
EXPECTED_EXECUTIONS = 324
MODELS = run_online.MODELS
VIEWS = run_online.VIEWS
POLICIES = ("unchanged", "fixed_left", "conflict_left")
PATH_POLICY = "path_visibility_left"
THRESHOLD_SAMPLES = 441

RUN_LIMIT_BYTES = run_study.RUN_LIMIT_BYTES
DETECTOR_TIMEOUT_S = run_study.DETECTOR_TIMEOUT_S
POLICY_TIMEOUT_S = run_study.POLICY_TIMEOUT_S
CASE_TIMEOUT_S = run_study.CASE_TIMEOUT_S
RUN_TIMEOUT_S = run_study.RUN_TIMEOUT_S

SOURCE_FILES = tuple(
    dict.fromkeys(
        ("run_thresholds.py", "threshold_report.py", *run_online.SOURCE_FILES)
    )
)

_SCREEN_YS_MM = (-150, -305, -420)
_OFF_ROUTE_Y_MM = {-150: 120, -305: -120, -420: -105}
_SIGNS = (1, -1)
_TUPLES = ((125, 75, 0), (205, 115, -25), (245, 105, 45))
_SCREEN_Z_MM = 120
_TARGET_Z_MM = 65
_CONDITIONS = ("on_route", "off_route", "absent")

# layout: (sign, screen magnitude, sphere magnitude, on-route y, off-route y, screen y)
_LAYOUT_SPEC: dict[int, tuple[int, int, int, int, int, int]] = {}
for _screen_y in _SCREEN_YS_MM:
    for _sign in _SIGNS:
        for _screen_magnitude, _sphere_magnitude, _on_y in _TUPLES:
            _LAYOUT_SPEC[6501 + len(_LAYOUT_SPEC)] = (
                _sign,
                _screen_magnitude,
                _sphere_magnitude,
                _on_y,
                _OFF_ROUTE_Y_MM[_screen_y],
                _screen_y,
            )


def _derive(
    layout: int, condition: str
) -> tuple[tuple[int, int, int] | None, tuple[int, int, int]]:
    sign, screen_mag, sphere_mag, on_y, off_y, screen_y = _LAYOUT_SPEC[layout]
    if condition == "absent":
        obstacle_mm = None
    else:
        y_mm = on_y if condition == "on_route" else off_y
        obstacle_mm = (sign * sphere_mag, y_mm, _TARGET_Z_MM)
    screen_mm = (sign * screen_mag, screen_y, _SCREEN_Z_MM)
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
class ThresholdCase:
    """One frozen B3 case record derived only from its layout and condition."""

    layout: int
    condition: str
    obstacle_mm: tuple[int, int, int] | None
    screen_mm: tuple[int, int, int]

    def __post_init__(self) -> None:
        _validate_fields(self.layout, self.condition, self.obstacle_mm, self.screen_mm)


def _build_cases() -> tuple[ThresholdCase, ...]:
    records = []
    for layout in _LAYOUT_SPEC:
        for condition in _CONDITIONS:
            obstacle_mm, screen_mm = _derive(layout, condition)
            records.append(ThresholdCase(layout, condition, obstacle_mm, screen_mm))
    return tuple(records)


_CASES = _build_cases()


def cases() -> tuple[ThresholdCase, ...]:
    """Return the 54 frozen B3 case records in exact protocol order."""
    return _CASES


_clearances = run_challenge._clearances


def _clearance_error(case: ThresholdCase) -> str | None:
    values = _clearances(case)
    carriage = values["carriage_screen_m"]
    if not (
        type(carriage) in (int, float)
        and math.isfinite(float(carriage))
        and float(carriage) > 0.0
    ):
        return f"carriage_screen_m is not clear for layout {case.layout} {case.condition}"
    if case.obstacle_mm is None:
        if (
            values["obstacle_screen_m"] is not None
            or values["obstacle_carriage_initial_m"] is not None
        ):
            return f"absent case has unexpected obstacle clearance for layout {case.layout}"
        return None
    for key in ("obstacle_screen_m", "obstacle_carriage_initial_m"):
        value = values[key]
        if not (
            type(value) in (int, float)
            and math.isfinite(float(value))
            and float(value) > 0.0
        ):
            return f"{key} is not clear for layout {case.layout} {case.condition}"
    return None


def _validate_clearances(case: ThresholdCase) -> None:
    error = _clearance_error(case)
    if error is not None:
        raise RuntimeError(error)


def _validate_static_geometries(case_list: tuple[ThresholdCase, ...]) -> None:
    if len(case_list) != EXPECTED_CASES:
        raise StudyError(
            f"protocol requires {EXPECTED_CASES} cases; got {len(case_list)}"
        )
    layouts = tuple(_LAYOUT_SPEC)
    for position, case in enumerate(case_list):
        expected_layout = layouts[position // len(_CONDITIONS)]
        expected_condition = _CONDITIONS[position % len(_CONDITIONS)]
        if type(case) is not ThresholdCase:
            raise StudyError(f"case {position} is not a ThresholdCase")
        if case.layout != expected_layout or case.condition != expected_condition:
            raise StudyError(
                f"case {position} order mismatch: got layout {case.layout} "
                f"{case.condition}"
            )
        try:
            error = _clearance_error(case)
        except Exception as exc:
            raise StudyError(
                f"clearance computation failed for case {position}: {exc}"
            ) from None
        if error is not None:
            raise StudyError(error)


class ThresholdWorld(guard_world.GuardWorld):
    """One resettable B3 world bound to one validated ThresholdCase."""

    __slots__ = ()

    def __init__(self, case: ThresholdCase) -> None:
        if type(case) is not ThresholdCase:
            raise TypeError(
                "case must be an exact ThresholdCase; "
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
        data = self._data
        if data is None:
            raise RuntimeError("initial state data unavailable after reset")
        try:
            contacts = int(data.ncon)
        except (AttributeError, TypeError, ValueError):
            raise RuntimeError("initial contact count unavailable after reset") from None
        if contacts != 0:
            raise RuntimeError("initial state has active contacts")


# Reuse the verified B2 acquisition helpers unchanged.
_PrefixWriter = run_online._PrefixWriter
_path_blocked = run_online._path_blocked
_bound_detect = run_online._bound_detect
_default_detect = run_online._default_detect
_acquire_frames = run_online._acquire_frames
_compiled_geometry = run_online._compiled_geometry
_model_pins = run_online._model_pins


def _validate_left_plan(plan: dict, base_decision: str) -> None:
    if plan.get("base") != base_decision:
        raise StudyError("left plan base decision mismatch")
    decision = plan.get("decision")
    view = plan.get("view")
    if base_decision == "HOLD":
        if decision != "HOLD" or view is not None:
            raise StudyError("left plan does not preserve base HOLD")
        return
    if decision is None:
        if view != "left":
            raise StudyError("left plan may request only left")
    elif decision != "GO" or view is not None:
        raise StudyError("left plan has invalid base GO decision")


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
    import threshold_report

    builder = getattr(threshold_report, "build", None)
    if not callable(builder):
        raise StudyError("threshold_report.build is not callable")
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
    from prism import guard, pilot
    from prism.attribution_resources import HostProbe

    if vision_python is None:
        vision_python = root / ".venv-p0-review-vision" / "Scripts" / "python.exe"
    if probe_factory is None:
        probe_factory = HostProbe
    if detect_fn is None:
        detect_fn = _default_detect
    if world_factory is None:
        world_factory = ThresholdWorld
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
    _validate_static_geometries(case_list)
    sensor_worlds = tuple(world_factory(case) for case in case_list)
    compiled_worlds: list[dict[str, Any]] = []
    for index, world in enumerate(sensor_worlds):
        geometry = _compiled_geometry(world)
        if type(geometry) is not dict:
            raise StudyError(
                f"compiled geometry preflight failed for case {index:02d}"
            )
        compiled_worlds.append(geometry)
    model_pins = _model_pins()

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
                "models": list(MODELS),
                "model_pins": model_pins,
                "preflight": {
                    "cases": len(case_list),
                    "static_clearances_checked": True,
                    "compiled_worlds_checked": len(compiled_worlds),
                },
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
    for index, (case, geometry) in enumerate(zip(case_list, compiled_worlds)):
        writer.write(
            f"raw/preflight/{index:02d}.json",
            run_study._strict_bytes(
                {
                    "schema": "prism-b3-preflight-v1",
                    "index": index,
                    "layout": case.layout,
                    "condition": case.condition,
                    "screen_mm": list(case.screen_mm),
                    "obstacle_mm": (
                        None if case.obstacle_mm is None else list(case.obstacle_mm)
                    ),
                    "clearances": _clearances(case),
                    "compiled": geometry,
                    "xml_sha256": run_study._sha256(
                        str(getattr(sensor_worlds[index], "xml", "")).encode("utf-8")
                    ),
                    "utc": utc_now(),
                }
            ),
        )
    say(
        "PRISM-003 B3 depth variation acquisition: 54 cases, 2 models, "
        "216 detector calls, 3 policies, 324 executions (serial)"
    )
    say(f"Run id {run_id}; output {destination}")
    run_start = clock()
    detector_calls = 0
    execution_count = 0
    case_payloads: list[dict[str, Any]] = []
    current_case: int | None = None
    case_start = run_start
    model_writers = {model: _PrefixWriter(writer, model) for model in MODELS}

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
            writer.write(f"raw/{index:02d}/intent.json", run_study._strict_bytes(intent))
            say(
                f"[{index + 1:02d}/{EXPECTED_CASES}] case {index:02d} "
                f"layout={case.layout} condition={case.condition}: sensing"
            )
            frames = _acquire_frames(
                writer,
                model_writers,
                index,
                sensor_worlds[index],
                guard,
                utc_now,
            )
            models_payload: dict[str, dict[str, Any]] = {}
            for model in MODELS:
                check_deadlines(f"{model} detect")
                model_writer = model_writers[model]
                detect_bound = _bound_detect(detect_fn, model)
                base_pred = run_study._detect_and_save(
                    model_writer,
                    index,
                    "base",
                    frames["base"],
                    detect_bound,
                    vision_python,
                    utc_now,
                    clock,
                )
                detector_calls += 1
                check_deadlines(f"{model} detect left")
                left_pred = run_study._detect_and_save(
                    model_writer,
                    index,
                    "left",
                    frames["left"],
                    detect_bound,
                    vision_python,
                    utc_now,
                    clock,
                )
                detector_calls += 1

                def call_policy(
                    policy: str,
                    mode: str,
                    view: str | None,
                    policy_frames: list[bytes],
                    policy_predictions: list[dict],
                ) -> dict:
                    return run_study._call_policy_and_save(
                        model_writer,
                        index,
                        policy,
                        mode,
                        view,
                        policy_frames,
                        policy_predictions,
                        worker_fn,
                        utc_now,
                        clock,
                    )

                base_frames = [frames["base"]]
                base_predictions = [base_pred]
                left_frames = [frames["base"], frames["left"]]
                left_predictions = [base_pred, left_pred]

                check_deadlines("unchanged plan")
                unchanged_plan = call_policy(
                    "unchanged", "plan", None, base_frames, base_predictions
                )
                base_decision = unchanged_plan["decision"]

                check_deadlines("path_visibility_left plan")
                path_plan = call_policy(
                    PATH_POLICY, "plan", None, base_frames, base_predictions
                )
                if path_plan["base"] != base_decision:
                    raise StudyError(
                        f"path plan base mismatch for case {index:02d} {model}"
                    )
                blocked = _path_blocked(path_plan)
                # The isolated path plan is kept as recorded evidence; no path update runs.

                check_deadlines("fixed_left plan")
                fixed_plan = call_policy(
                    "fixed_left", "plan", None, base_frames, base_predictions
                )
                _validate_left_plan(fixed_plan, base_decision)
                if base_decision == "GO" and fixed_plan["decision"] is not None:
                    raise StudyError(
                        f"fixed_left must request left on base GO for case {index:02d} {model}"
                    )
                if fixed_plan["decision"] is None:
                    check_deadlines("fixed_left update")
                    fixed_final = call_policy(
                        "fixed_left",
                        "update",
                        "left",
                        left_frames,
                        left_predictions,
                    )
                    fixed_view: str | None = "left"
                else:
                    fixed_final = fixed_plan
                    fixed_view = None

                check_deadlines("conflict_left plan")
                conflict_plan = call_policy(
                    "conflict_left", "plan", None, base_frames, base_predictions
                )
                _validate_left_plan(conflict_plan, base_decision)
                if conflict_plan["decision"] is None:
                    check_deadlines("conflict_left update")
                    conflict_final = call_policy(
                        "conflict_left",
                        "update",
                        "left",
                        left_frames,
                        left_predictions,
                    )
                    conflict_view: str | None = "left"
                else:
                    conflict_final = conflict_plan
                    conflict_view = None

                decisions = {
                    "unchanged": {
                        "decision": unchanged_plan["decision"],
                        "view": None,
                        "reason": unchanged_plan["reason"],
                    },
                    "fixed_left": {
                        "decision": fixed_final["decision"],
                        "view": fixed_view,
                        "reason": fixed_final["reason"],
                    },
                    "conflict_left": {
                        "decision": conflict_final["decision"],
                        "view": conflict_view,
                        "reason": conflict_final["reason"],
                    },
                }
                for policy in POLICIES:
                    entry = decisions[policy]
                    model_writer.write(
                        f"raw/{index:02d}/{policy}/decision.json",
                        run_study._strict_bytes(
                            {
                                "policy": policy,
                                "decision": entry["decision"],
                                "view": entry["view"],
                                "reason": entry["reason"],
                                "utc": utc_now(),
                            }
                        ),
                    )
                model_writer.write(
                    f"raw/{index:02d}/frozen.json",
                    run_study._strict_bytes(
                        {
                            "index": index,
                            "model": model,
                            "decisions": decisions,
                            "utc": utc_now(),
                        }
                    ),
                )
                rows: dict[str, dict[str, Any]] = {}
                for policy in POLICIES:
                    check_deadlines(f"{policy} execute")
                    entry = decisions[policy]
                    trace_sha = run_study._execute_trace(
                        model_writer,
                        index,
                        policy,
                        case,
                        entry["decision"],
                        world_factory,
                        utc_now,
                        clock,
                    )
                    execution_count += 1
                    rows[policy] = {
                        "decision": entry["decision"],
                        "view": entry["view"],
                        "trace_sha256": trace_sha,
                        "reason": entry["reason"],
                    }
                models_payload[model] = {
                    "blocked": blocked,
                    "rows": rows,
                }
                summary = " ".join(
                    f"{policy}={rows[policy]['decision']}"
                    + (
                        f"({rows[policy]['view']})"
                        if rows[policy]["view"] is not None
                        else ""
                    )
                    for policy in POLICIES
                )
                say(
                    f"      case {index:02d} {model}: blocked={blocked} {summary}"
                )
            case_payloads.append(
                {
                    "index": index,
                    "layout": case.layout,
                    "condition": case.condition,
                    "screen_mm": list(case.screen_mm),
                    "obstacle_mm": (
                        None if case.obstacle_mm is None else list(case.obstacle_mm)
                    ),
                    "models": models_payload,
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
            say(f"      case {index:02d} done")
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
    if execution_count != EXPECTED_EXECUTIONS:
        raise StudyError(
            f"expected {EXPECTED_EXECUTIONS} executions; got {execution_count}"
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
        "executions": execution_count,
        "cases": case_payloads,
    }
    writer.write("study.json", run_study._study_bytes(study))
    say(
        f"Acquisition complete: {len(case_payloads)} cases, {detector_calls} detector "
        f"calls, {execution_count} executions. Building results."
    )
    builder = _load_report_builder(root) if report_build is None else report_build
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
        prog="run_thresholds.py",
        description=(
            "Run the fresh local PRISM-003 B3 depth variation acquisition into a new directory."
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
        f"Completed PRISM-003 B3 depth variation acquisition: {EXPECTED_CASES} cases, "
        f"{EXPECTED_DETECTOR_CALLS} detector calls, {EXPECTED_EXECUTIONS} executions."
    )
    print(f"Run: {destination}")
    print(f"Study: {destination / 'study.json'}")
    print(f"Results: {results_dir}")
    return 0


def _entry() -> int:
    if int(sys.flags.isolated) != 1 or not sys.dont_write_bytecode:
        print(
            "error: run_thresholds.py requires isolated mode (-I -B)",
            file=sys.stderr,
        )
        return 2
    return main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(_entry())
