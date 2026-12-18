"""PRISM-TASK-0058: fresh local PRISM-003 D1 full-view study driver.

One serial run acquires 14 frozen GuardWorld cases in protocol order:
render base/left/right once per case, run one fresh isolated CPU detector per view
(42 detector calls), freeze nine policy decisions in fresh isolated public-input
workers, then run one fresh 1,500-step world execution per policy (126 executions).

CLI (review sim Python 3.12, -I -B):
    .venv-p0-review-sim/Scripts/python.exe -I -B run_study.py --output <new directory>

The run directory gets private raw evidence, study.json only after complete
acquisition, then study_report.build(run) creates results/. Any fault stops the run,
keeps all written files and writes FAILED.txt exclusively.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
for _path in (str(ROOT), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

SCHEMA = "prism-d1-v1"
PROTOCOL_REL = "docs/PRISM-003_D1.md"
EXPECTED_CASES = 14
EXPECTED_DETECTOR_CALLS = 42
EXPECTED_POLICY_EXECUTIONS = 126
POLICIES = (
    "unchanged",
    "guard",
    "fixed_left",
    "fixed_right",
    "score_margin_left",
    "path_visibility_left",
    "conflict_left",
    "conflict_ranked",
    "hold",
)
REQUEST_POLICIES = tuple(
    name for name in POLICIES if name not in ("unchanged", "hold")
)
VIEWS = ("base", "left", "right")

RUN_LIMIT_BYTES = 500_000_000
DETECTOR_TIMEOUT_S = 180.0
POLICY_TIMEOUT_S = 60.0
CASE_TIMEOUT_S = 300.0
RUN_TIMEOUT_S = 1800.0

FRAME_BYTES = 11 + 320 * 320 * 3
MAX_PREDICTION_BYTES = 2_097_152
MAX_WORKER_PAYLOAD_BYTES = 2 * FRAME_BYTES + 2 * MAX_PREDICTION_BYTES + 2
_ENV_ALLOWLIST = ("SystemRoot", "windir", "TEMP", "TMP", "TMPDIR")

SOURCE_FILES = (
    "run_study.py",
    "src/prism/__init__.py",
    "src/prism/attribution_resources.py",
    "src/prism/controller.py",
    "src/prism/detector.py",
    "src/prism/_detector_worker.py",
    "src/prism/discovery.py",
    "src/prism/guard.py",
    "src/prism/guard_baselines.py",
    "src/prism/guard_world.py",
    "src/prism/observation.py",
    "src/prism/pilot.py",
    "src/prism/scenario.py",
    "src/prism/world.py",
    "research/phase0/camera_probe.py",
    "research/phase0/rail_probe.py",
)


class StudyError(Exception):
    """A user-facing study fault; main preserves files and marks FAILED.txt."""


class PolicyWorkerError(StudyError):
    """Policy worker failure carrying the raw child streams for private retention."""

    def __init__(
        self,
        reason: str,
        *,
        stdout: bytes = b"",
        stderr: bytes = b"",
        exit_code: int | None = None,
        seconds: float = 0.0,
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.stdout = stdout
        self.stderr = stderr
        self.exit_code = exit_code
        self.seconds = seconds


@dataclass(frozen=True)
class WorkerResult:
    result: object
    stdout: bytes
    stderr: bytes
    exit_code: int
    seconds: float


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strict_bytes(value: object) -> bytes:
    return json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _study_bytes(value: object) -> bytes:
    return (
        json.dumps(value, allow_nan=False, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _sanitize(message: str, root: Path) -> str:
    text = str(message)
    for prefix in (str(root), str(root).replace("\\", "/")):
        if prefix:
            text = text.replace(prefix, "<root>")
    return text


def _write_failure(destination: Path, message: str) -> None:
    try:
        with (destination / "FAILED.txt").open("xb") as handle:
            handle.write(
                f"status: FAILED\nreason: {message}\n".encode("utf-8")
            )
            handle.flush()
            os.fsync(handle.fileno())
    except OSError:
        pass


class _Writer:
    """Exclusive new-file writer enforcing the per-run byte budget."""

    def __init__(self, destination: Path, limit_bytes: int) -> None:
        self.destination = destination
        self.limit_bytes = limit_bytes
        self.bytes = 0

    def write(self, relative: str, data: bytes) -> str:
        if type(data) is not bytes:
            raise TypeError("evidence data must be built-in bytes")
        projected = self.bytes + len(data)
        if projected > self.limit_bytes:
            raise StudyError("run evidence would exceed the 500 MB budget")
        from prism import pilot

        path = self.destination / relative
        digest = pilot._write_new(path, data)
        self.bytes = projected
        return digest


def _source_digests(root: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for relative in SOURCE_FILES:
        path = root / relative
        if not path.is_file():
            raise StudyError(f"source file missing: {relative}")
        digests[relative] = _sha256(path.read_bytes())
    return digests


def _versions() -> dict[str, str]:
    import mujoco
    import numpy
    import platform

    return {
        "python": str(platform.python_version()),
        "mujoco": str(mujoco.__version__),
        "numpy": str(numpy.__version__),
    }


def _worker_environment() -> dict[str, str]:
    return {key: os.environ[key] for key in _ENV_ALLOWLIST if key in os.environ}


def _read_bounded(stream: Any, limit: int) -> bytes:
    payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("worker input exceeds bounded size")
    return payload


def _evaluate_policy(
    mode: str,
    policy: str,
    view: str | None,
    frames: list[bytes],
    predictions: list[dict],
) -> dict:
    from prism import controller, detector, guard, guard_baselines

    if policy == "unchanged":
        if mode != "plan":
            raise ValueError("unchanged supports plan only")
        evidence = controller.decide(predictions[0])
        return {
            "policy": "unchanged",
            "base": evidence["decision"],
            "decision": evidence["decision"],
            "view": None,
            "reason": "frozen_controller_base_decision",
            "evidence": evidence,
        }
    if policy == "hold":
        if mode != "plan":
            raise ValueError("hold supports plan only")
        return {
            "policy": "hold",
            "base": None,
            "decision": "HOLD",
            "view": None,
            "reason": "always_hold",
            "evidence": {"decision": "HOLD", "reason": "always_hold"},
        }
    if policy == "guard":
        if mode == "plan":
            result = guard.plan(frames[0], predictions[0])
        else:
            result = guard.update(
                frames[0], predictions[0], view, frames[1], predictions[1]
            )
        return {**result, "policy": "guard"}
    if mode == "plan":
        return guard_baselines.plan(policy, frames[0], predictions[0])
    return guard_baselines.update(
        policy, frames[0], predictions[0], view, frames[1], predictions[1]
    )


def _policy_worker_main(argv: list[str]) -> int:
    try:
        if int(sys.flags.isolated) != 1:
            raise RuntimeError("policy worker requires isolated mode (-I)")
        if len(argv) not in (2, 3):
            raise ValueError("invalid policy worker arguments")
        mode, policy = argv[0], argv[1]
        view = argv[2] if len(argv) == 3 else None
        if mode not in ("plan", "update"):
            raise ValueError("invalid policy worker mode")
        if policy not in POLICIES:
            raise ValueError("unknown policy name")
        if mode == "plan" and view is not None:
            raise ValueError("plan worker takes no view")
        if mode == "update":
            if policy not in REQUEST_POLICIES:
                raise ValueError("policy does not support update")
            if view not in ("left", "right"):
                raise ValueError("update worker requires public view left or right")
        from prism.detector import _parse_stdout, validate_prediction
        from prism.observation import Observation

        payload = _read_bounded(sys.stdin.buffer, MAX_WORKER_PAYLOAD_BYTES)
        count = 1 if mode == "plan" else 2
        frame_total = count * FRAME_BYTES
        if len(payload) < frame_total + count:
            raise ValueError("worker input is too short")
        frame_bytes = payload[:frame_total]
        prediction_lines = payload[frame_total:].split(b"\n")
        if len(prediction_lines) != count or any(
            len(line) > MAX_PREDICTION_BYTES for line in prediction_lines
        ):
            raise ValueError("malformed worker prediction framing")
        frames = [
            Observation.from_bytes(
                frame_bytes[index * FRAME_BYTES : (index + 1) * FRAME_BYTES]
            ).to_bytes()
            for index in range(count)
        ]
        predictions = [
            validate_prediction(_parse_stdout(line)) for line in prediction_lines
        ]
        result = _evaluate_policy(mode, policy, view, frames, predictions)
        forbidden = {
            "mujoco",
            "prism.world",
            "prism.guard_world",
            "prism.pilot",
            "prism.scenario",
            "prism.discovery",
            "prism.attribution_resources",
        }
        if forbidden & set(sys.modules):
            raise RuntimeError("policy worker loaded a non-public module")
        encoded = _strict_bytes(result) + b"\n"
    except Exception as exc:
        message = f"policy worker error: {type(exc).__name__}: {exc}\n"
        sys.stderr.buffer.write(message.encode("utf-8"))
        sys.stderr.buffer.flush()
        return 1
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()
    return 0


def _call_policy_worker(
    mode: str,
    policy: str,
    view: str | None,
    frames: list[bytes],
    predictions: list[dict],
    *,
    timeout_s: float = POLICY_TIMEOUT_S,
) -> WorkerResult:
    if mode not in ("plan", "update"):
        raise PolicyWorkerError("invalid policy worker mode")
    if policy not in POLICIES:
        raise PolicyWorkerError("unknown policy name")
    if mode == "plan" and view is not None:
        raise PolicyWorkerError("plan call takes no view")
    if mode == "update" and view not in ("left", "right"):
        raise PolicyWorkerError("update call requires left or right view")
    if len(frames) != len(predictions) or len(frames) != (1 if mode == "plan" else 2):
        raise PolicyWorkerError("invalid policy worker payload count")
    payload = b"".join(frames) + b"\n".join(
        _strict_bytes(prediction) for prediction in predictions
    )
    if len(payload) > MAX_WORKER_PAYLOAD_BYTES:
        raise PolicyWorkerError("policy worker payload exceeds bounded size")
    from prism import pilot

    cwd = pilot._NEUTRAL_CWD
    if not cwd.is_dir():
        raise PolicyWorkerError("neutral working directory unavailable")
    args = [
        sys.executable,
        "-I",
        "-B",
        str(Path(__file__).resolve()),
        "--policy-worker",
        mode,
        policy,
    ]
    if mode == "update":
        args.append(view)
    start = time.monotonic()
    try:
        process = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd),
            env=_worker_environment(),
            shell=False,
        )
    except OSError as exc:
        raise PolicyWorkerError(
            f"policy worker launch failed ({type(exc).__name__})",
            seconds=time.monotonic() - start,
        ) from None
    timed_out = False
    try:
        try:
            stdout_bytes, stderr_bytes = process.communicate(
                payload, timeout=timeout_s
            )
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            process.kill()
            remainder_out, remainder_err = process.communicate()
            stdout_bytes = remainder_out if remainder_out else (exc.stdout or b"")
            stderr_bytes = remainder_err if remainder_err else (exc.stderr or b"")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    seconds = time.monotonic() - start
    stdout_bytes = stdout_bytes or b""
    stderr_bytes = stderr_bytes or b""
    exit_code = process.returncode
    if timed_out:
        raise PolicyWorkerError(
            "policy worker timed out",
            stdout=stdout_bytes,
            stderr=stderr_bytes,
            exit_code=exit_code,
            seconds=seconds,
        )
    if exit_code != 0:
        raise PolicyWorkerError(
            f"policy worker failed (exit code {exit_code})",
            stdout=stdout_bytes,
            stderr=stderr_bytes,
            exit_code=exit_code,
            seconds=seconds,
        )
    if stderr_bytes:
        raise PolicyWorkerError(
            "policy worker wrote stderr",
            stdout=stdout_bytes,
            stderr=stderr_bytes,
            exit_code=exit_code,
            seconds=seconds,
        )
    try:
        parsed = pilot._parse_strict_json(stdout_bytes, single_line=True)
    except ValueError as exc:
        raise PolicyWorkerError(
            f"malformed policy worker output: {exc}",
            stdout=stdout_bytes,
            stderr=stderr_bytes,
            exit_code=exit_code,
            seconds=seconds,
        ) from None
    return WorkerResult(
        result=parsed,
        stdout=stdout_bytes,
        stderr=stderr_bytes,
        exit_code=exit_code,
        seconds=seconds,
    )


def _validate_policy_result(
    result: object,
    policy: str,
    mode: str,
    requested_view: str | None,
) -> dict:
    if type(result) is not dict:
        raise StudyError(f"policy worker reply for {policy} must be a dict")
    required = {"policy", "base", "decision", "view", "reason", "evidence"}
    if not required <= set(result):
        raise StudyError(f"policy worker reply for {policy} lacks required fields")
    if result["policy"] != policy:
        raise StudyError(f"policy worker reply name mismatch for {policy}")
    if type(result["reason"]) is not str or type(result["evidence"]) is not dict:
        raise StudyError(f"policy worker reply for {policy} has malformed fields")
    base = result["base"]
    decision = result["decision"]
    view = result["view"]
    if base is not None and base not in ("GO", "HOLD"):
        raise StudyError(f"policy worker reply for {policy} has invalid base")
    if policy == "hold":
        if mode != "plan" or base is not None or decision != "HOLD" or view is not None:
            raise StudyError("hold worker reply is not always-HOLD plan")
    elif policy == "unchanged":
        if mode != "plan" or base not in ("GO", "HOLD") or decision != base or view is not None:
            raise StudyError("unchanged worker reply is not frozen base decision")
    elif mode == "plan":
        if base not in ("GO", "HOLD"):
            raise StudyError(f"policy worker plan reply for {policy} lacks base")
        if decision is None:
            if base != "GO" or view not in ("left", "right"):
                raise StudyError(f"policy worker request for {policy} is invalid")
        elif decision in ("GO", "HOLD"):
            if view is not None:
                raise StudyError(f"policy worker plan reply for {policy} has view")
        else:
            raise StudyError(f"policy worker plan reply for {policy} has decision")
    else:
        if requested_view not in ("left", "right"):
            raise StudyError("update requires a pending left or right request")
        if base != "GO" or decision not in ("GO", "HOLD"):
            raise StudyError(f"policy worker update reply for {policy} is invalid")
        if view != requested_view:
            raise StudyError(
                f"update view does not match pending request for {policy}"
            )
    return result


def _worker_failure_payload(exc: BaseException, seconds: float) -> dict:
    return {
        "error": type(exc).__name__,
        "reason": str(exc),
        "exit_code": getattr(exc, "exit_code", None),
        "seconds": float(seconds),
        "utc": _utc_now(),
    }


def _call_policy_and_save(
    writer: _Writer,
    index: int,
    policy: str,
    mode: str,
    view: str | None,
    frames: list[bytes],
    predictions: list[dict],
    worker_fn: Callable[..., Any],
    utc_now: Callable[[], str],
    clock: Callable[[], float],
) -> dict:
    prefix = f"raw/{index:02d}/{policy}/{mode}"
    input_sha = _sha256(
        b"".join(frames)
        + b"\n".join(_strict_bytes(prediction) for prediction in predictions)
    )
    start = clock()
    try:
        raw_result = worker_fn(mode, policy, view, frames, predictions)
    except Exception as exc:
        seconds = clock() - start
        stdout = bytes(getattr(exc, "stdout", b"") or b"")
        stderr = bytes(getattr(exc, "stderr", b"") or b"")
        writer.write(f"{prefix}.out", stdout)
        writer.write(f"{prefix}.err", stderr)
        writer.write(
            f"{prefix}.meta.json",
            _strict_bytes(
                {
                    "mode": mode,
                    "policy": policy,
                    "view": view,
                    "seconds": float(seconds),
                    "exit_code": getattr(exc, "exit_code", None),
                    "input_sha256": input_sha,
                    "utc": utc_now(),
                }
            ),
        )
        writer.write(
            f"{prefix}.error.json",
            _strict_bytes(_worker_failure_payload(exc, seconds)),
        )
        raise StudyError(
            f"policy worker failed for case {index:02d} {policy} {mode}"
        ) from None
    seconds = clock() - start
    if isinstance(raw_result, dict):
        wrapped = WorkerResult(
            result=raw_result,
            stdout=_strict_bytes(raw_result) + b"\n",
            stderr=b"",
            exit_code=0,
            seconds=seconds,
        )
    elif isinstance(raw_result, WorkerResult):
        wrapped = raw_result
    else:
        raise StudyError(f"policy worker returned an unsupported object for {policy}")
    stdout = bytes(wrapped.stdout or b"")
    stderr = bytes(wrapped.stderr or b"")
    writer.write(f"{prefix}.out", stdout)
    writer.write(f"{prefix}.err", stderr)
    writer.write(
        f"{prefix}.meta.json",
        _strict_bytes(
            {
                "mode": mode,
                "policy": policy,
                "view": view,
                "seconds": float(seconds),
                "exit_code": wrapped.exit_code,
                "input_sha256": input_sha,
                "utc": utc_now(),
            }
        ),
    )
    try:
        result = _validate_policy_result(wrapped.result, policy, mode, view)
    except StudyError as exc:
        writer.write(
            f"{prefix}.error.json",
            _strict_bytes(
                {
                    "error": "StudyError",
                    "reason": str(exc),
                    "seconds": float(seconds),
                    "utc": utc_now(),
                }
            ),
        )
        raise
    writer.write(f"{prefix}.json", _strict_bytes(result))
    return result


def _detect_and_save(
    writer: _Writer,
    index: int,
    view: str,
    frame_bytes: bytes,
    detect_fn: Callable[..., Any],
    vision_python: Path,
    utc_now: Callable[[], str],
    clock: Callable[[], float],
) -> dict:
    from prism.observation import Observation

    prefix = f"raw/{index:02d}/{view}"
    start = clock()
    try:
        result = detect_fn(Observation.from_bytes(frame_bytes), vision_python=vision_python)
    except Exception as exc:
        seconds = clock() - start
        reason = str(getattr(exc, "reason", type(exc).__name__))
        stdout = bytes(getattr(exc, "stdout", b"") or b"")
        stderr = bytes(getattr(exc, "stderr", b"") or b"")
        writer.write(f"{prefix}.out", stdout)
        writer.write(f"{prefix}.err", stderr)
        writer.write(
            f"{prefix}.error.json",
            _strict_bytes(
                {
                    "error": type(exc).__name__,
                    "reason": reason,
                    "exit_code": getattr(exc, "exit_code", None),
                    "seconds": float(seconds),
                    "stdout_sha256": _sha256(stdout),
                    "stderr_sha256": _sha256(stderr),
                    "utc": utc_now(),
                }
            ),
        )
        raise StudyError(
            f"detector failed on case {index:02d} {view}: {reason}"
        ) from None
    seconds = clock() - start
    stdout = bytes(result.stdout or b"")
    stderr = bytes(result.stderr or b"")
    writer.write(f"{prefix}.out", stdout)
    writer.write(f"{prefix}.err", stderr)
    try:
        from prism.detector import validate_prediction

        prediction = validate_prediction(result.prediction)
        if type(result.exit_code) is not int or result.exit_code != 0:
            raise ValueError("detector exit code is not zero")
        parent_ms = float(result.parent_total_ms)
        if not math.isfinite(parent_ms) or parent_ms < 0.0 or parent_ms > DETECTOR_TIMEOUT_S * 1000.0:
            raise ValueError("detector parent timing outside budget")
    except Exception as exc:
        writer.write(
            f"{prefix}.error.json",
            _strict_bytes(
                {
                    "error": type(exc).__name__,
                    "reason": str(exc),
                    "exit_code": getattr(result, "exit_code", None),
                    "seconds": float(seconds),
                    "stdout_sha256": _sha256(stdout),
                    "stderr_sha256": _sha256(stderr),
                    "utc": utc_now(),
                }
            ),
        )
        raise StudyError(
            f"detector result invalid on case {index:02d} {view}"
        ) from None
    writer.write(
        f"{prefix}.json",
        _strict_bytes(
            {
                "view": view,
                "prediction": prediction,
                "pixel_sha256": result.pixel_sha256,
                "provenance": result.provenance,
                "worker_timings_ms": result.worker_timings_ms,
                "parent_total_ms": parent_ms,
                "exit_code": result.exit_code,
                "stdout_sha256": _sha256(stdout),
                "stderr_sha256": _sha256(stderr),
                "seconds": float(seconds),
                "utc": utc_now(),
            }
        ),
    )
    return prediction


def _record_resources(
    writer: _Writer,
    probe: Any,
    sequence: int,
    phase: str,
    *,
    destination: Path,
    utc_now: Callable[[], str],
    clock: Callable[[], float],
    run_start: float,
) -> None:
    from prism import pilot

    observation = probe.sample(sequence)
    if not dataclasses.is_dataclass(observation):
        raise StudyError("resource probe did not return a dataclass observation")
    payload = {
        "phase": phase,
        "utc": utc_now(),
        "elapsed_s": float(clock() - run_start),
        "retained_bytes": int(pilot._directory_bytes(destination)),
        "peak_working_set_bytes": pilot._peak_working_set(),
        "observation": dataclasses.asdict(observation),
    }
    writer.write(
        f"raw/resources/{sequence:03d}_{phase}.json", _strict_bytes(payload)
    )


def _execute_trace(
    writer: _Writer,
    index: int,
    policy: str,
    case: object,
    decision: str,
    world_factory: Callable[[Any], Any],
    utc_now: Callable[[], str],
    clock: Callable[[], float],
) -> str:
    prefix = f"raw/{index:02d}/{policy}"
    world = world_factory(case)
    start = clock()
    try:
        trace = world.execute(go=(decision == "GO"))
        seconds = clock() - start
        if not dataclasses.is_dataclass(trace):
            raise StudyError("world execution did not return a dataclass trace")
        trace_payload = dataclasses.asdict(trace)
        raw = _strict_bytes(trace_payload)
    except StudyError:
        raise
    except Exception as exc:
        writer.write(
            f"{prefix}/execution.error.json",
            _strict_bytes(
                {
                    "error": type(exc).__name__,
                    "reason": str(exc),
                    "seconds": float(clock() - start),
                    "utc": utc_now(),
                }
            ),
        )
        raise StudyError(
            f"world execution failed for case {index:02d} {policy}"
        ) from None
    digest = _sha256(raw)
    writer.write(f"{prefix}/trace.json", raw)
    writer.write(
        f"{prefix}/execution.json",
        _strict_bytes(
            {
                "policy": policy,
                "decision": decision,
                "go": decision == "GO",
                "seconds": float(seconds),
                "trace_sha256": digest,
                "utc": utc_now(),
            }
        ),
    )
    return digest


def _load_report_builder(root: Path) -> Callable[[Path], Path]:
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    import study_report

    builder = getattr(study_report, "build", None)
    if not callable(builder):
        raise StudyError("study_report.build is not callable")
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
    from prism import detector, guard, guard_world, pilot
    from prism.attribution_resources import HostProbe

    if vision_python is None:
        vision_python = root / ".venv-p0-review-vision" / "Scripts" / "python.exe"
    if probe_factory is None:
        probe_factory = HostProbe
    if detect_fn is None:
        detect_fn = detector.detect
    if world_factory is None:
        world_factory = guard_world.GuardWorld
    if cases_fn is None:
        cases_fn = guard_world.cases
    if worker_fn is None:
        worker_fn = _call_policy_worker

    say = progress if progress is not None else (lambda _message: None)

    run_id = uuid.uuid4().hex
    started_utc = utc_now()
    protocol_path = root / PROTOCOL_REL
    if not protocol_path.is_file():
        raise StudyError(f"protocol file missing: {PROTOCOL_REL}")
    protocol_sha = _sha256(protocol_path.read_bytes())
    sources = _source_digests(root)
    versions = _versions()
    cases = tuple(cases_fn())
    if len(cases) != EXPECTED_CASES:
        raise StudyError(
            f"protocol requires {EXPECTED_CASES} cases; got {len(cases)}"
        )

    writer = _Writer(destination, RUN_LIMIT_BYTES)
    writer.write(
        "raw/start.json",
        _strict_bytes(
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
        "PRISM-003 D1 fresh local study: 14 cases, 42 detector calls, "
        "9 policies, 126 executions (serial)"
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
        _record_resources(
            writer,
            probe,
            sequence,
            "start",
            destination=destination,
            utc_now=utc_now,
            clock=clock,
            run_start=run_start,
        )
        for index, case in enumerate(cases):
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
            writer.write(f"raw/{index:02d}/intent.json", _strict_bytes(intent))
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
                    observation = sensor_world.observe_view(
                        view, guard.camera(view)
                    )
                try:
                    frame_bytes = observation.to_bytes()
                    if type(frame_bytes) is not bytes:
                        raise ValueError("observation bytes are not built-in bytes")
                    from prism.observation import Observation

                    frame_bytes = Observation.from_bytes(frame_bytes).to_bytes()
                except Exception as exc:
                    writer.write(
                        f"raw/{index:02d}/{view}.error.json",
                        _strict_bytes(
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
                prediction = _detect_and_save(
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
                plan = _call_policy_and_save(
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
                    update = _call_policy_and_save(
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
                    _strict_bytes(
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
                trace_sha = _execute_trace(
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
                    "rows": rows,
                }
            )
            case_elapsed = clock() - case_start
            if case_elapsed > CASE_TIMEOUT_S:
                raise StudyError(
                    f"case {index:02d} exceeded the 300 s budget"
                )
            writer.write(
                f"raw/{index:02d}/case.json",
                _strict_bytes(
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
            _record_resources(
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
        _record_resources(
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
    writer.write("study.json", _study_bytes(study))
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
    utc_now: Callable[[], str] = _utc_now,
) -> int:
    parser = argparse.ArgumentParser(
        prog="run_study.py",
        description=(
            "Run the fresh local PRISM-003 D1 full-view study into a new directory."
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
        message = _sanitize(f"{type(exc).__name__}: {exc}", root)
        _write_failure(destination, message)
        print(f"error: {message}", file=sys.stderr)
        print(f"incomplete output: {destination}", file=sys.stderr)
        return 2
    print(
        f"Completed local D1 study: {EXPECTED_CASES} cases, "
        f"{EXPECTED_DETECTOR_CALLS} detector calls, "
        f"{EXPECTED_POLICY_EXECUTIONS} policy executions."
    )
    print(f"Index: {results_dir / 'index.html'}")
    print(f"ZIP: {results_dir / 'PRISM-D1.zip'}")
    return 0


def _entry() -> int:
    if int(sys.flags.isolated) != 1 or not sys.dont_write_bytecode:
        print(
            "error: run_study.py requires isolated mode (-I -B)",
            file=sys.stderr,
        )
        return 2
    if len(sys.argv) > 1 and sys.argv[1] == "--policy-worker":
        return _policy_worker_main(sys.argv[2:])
    return main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(_entry())
