"""PRISM-TASK-0016: forced-only discovery WORLD preflight controls.

Private engineering controls for the frozen discovery v1 grid. They render RGB only for
private mask calibration and execute forced GO/HOLD traces through the validated WORLD;
no detector, controller, autonomous decision, acquisition or inference is invoked.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import platform
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from prism import discovery as discovery_module
from prism import world as world_module
from prism.observation import GOAL_X_M, START_X_M, Observation
from prism.world import Trace
from research.phase0 import camera_probe, rail_probe

TASK = "PRISM-TASK-0016"
SCHEMA = "prism-discovery-preflight-v1"
SCHEMA_TRACE = "prism-discovery-forced-trace-v1"
VERSION = 1
FORCED_ONLY_LABEL = "FORCED_CONTROLS_ONLY_NO_INFERENCE_NO_AUTONOMOUS_EPISODES"
MANIFEST_DIGEST = "785de161923b209c4bde094ced94025d5edd9d4c5fe98de3d6b11fa3fecf61da"
ON_SWEEP_LATERAL_LIMIT_MM = 85
GOAL_TOLERANCE_M = 0.002
HOLD_TOLERANCE_M = 1e-9
CONTACT_THRESHOLD_N = rail_probe.CONTACT_THRESHOLD_N
CLEAR_MIN_FRACTION = 0.99
PARTIAL_MIN_FRACTION = 0.25
PARTIAL_MAX_FRACTION = 0.75
MAX_CALIBRATION_ERROR_PX = 2.0
FRACTION_AGREEMENT_TOLERANCE = 1e-12

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_FILES = (
    "research/phase0/rail_probe.py",
    "research/phase0/camera_probe.py",
    "src/prism/discovery.py",
    "src/prism/observation.py",
    "src/prism/scenario.py",
    "src/prism/world.py",
    "src/prism/discovery_preflight.py",
    "docs/PRISM-003_DISCOVERY.md",
)


class StorageFailure(RuntimeError):
    """Exclusive output write failure that stops the preflight sweep."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _strict_json_bytes(payload: object, *, pretty: bool = False) -> bytes:
    if pretty:
        return (
            json.dumps(payload, allow_nan=False, sort_keys=True, indent=2) + "\n"
        ).encode("utf-8")
    return json.dumps(
        payload, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def _write_new(root: Path, relative: str, data: bytes) -> dict[str, object]:
    if type(data) is not bytes:
        raise TypeError("exclusive write data must be built-in bytes")
    target = root / relative
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise StorageFailure(
            f"failed exclusive write {relative}: {type(exc).__name__}"
        ) from exc
    return {"path": relative, "bytes": len(data), "sha256": _sha256(data)}


def _source_digests() -> dict[str, str]:
    digests: dict[str, str] = {}
    for relative in _SOURCE_FILES:
        path = _REPO_ROOT / relative
        digests[relative] = _sha256(path.read_bytes())
    return digests


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "python_executable": os.path.abspath(os.sys.executable),
        "platform": platform.platform(),
        "mujoco": str(mj.__version__),
        "numpy": np.__version__,
    }


def _manifest_cases() -> tuple[tuple[object, ...], list[str]]:
    errors: list[str] = []
    try:
        cases = discovery_module.discovery_cases()
    except Exception as exc:
        return (), [f"manifest construction failed: {type(exc).__name__}: {exc}"]
    if type(cases) is not tuple:
        return (), ["manifest cases must be a tuple"]
    if len(cases) != 40:
        errors.append(f"manifest must contain 40 cases; got {len(cases)}")
    digests: set[str] = set()
    for position, case in enumerate(cases):
        if type(case) is not discovery_module.DiscoveryCase:
            errors.append(f"manifest position {position} is not an exact DiscoveryCase")
            continue
        try:
            rebuilt = discovery_module.DiscoveryCase.from_bytes(case.to_bytes())
        except (TypeError, ValueError) as exc:
            errors.append(f"manifest position {position} round trip failed: {exc}")
            continue
        if (
            rebuilt != case
            or rebuilt.to_bytes() != case.to_bytes()
            or rebuilt.digest != case.digest
        ):
            errors.append(f"manifest position {position} round trip mismatch")
        if case.digest in digests:
            errors.append(f"manifest position {position} has a duplicate digest")
        digests.add(case.digest)
    if errors:
        return cases, errors
    aggregate = _sha256(b"".join(case.to_bytes() for case in cases))
    if aggregate != MANIFEST_DIGEST:
        errors.append(
            f"manifest aggregate digest mismatch: {aggregate} != {MANIFEST_DIGEST}"
        )
    return cases, errors


def check_calibration(report: object) -> dict[str, object]:
    """Validate an actual camera_probe.validate_orientation report."""
    errors: list[str] = []
    if type(report) is not dict:
        errors.append("calibration report is not a JSON object")
        return {"passed": False, "errors": errors}
    if report.get("passed") is not True:
        errors.append("calibration report did not pass")
    if report.get("failures") != []:
        errors.append("calibration report contains failures")
    if report.get("rgb_orientation_passed") is not True:
        errors.append("calibration RGB orientation did not pass")
    if report.get("segmentation_checked") is not True:
        errors.append("calibration segmentation was not checked")
    if report.get("segmentation_orientation_passed") is not True:
        errors.append("calibration segmentation orientation did not pass")
    for key in ("max_rgb_error_px", "max_segmentation_error_px"):
        value = report.get(key)
        if not _is_finite_number(value):
            errors.append(f"calibration {key} must be a finite number")
        elif not (0.0 <= float(value) <= MAX_CALIBRATION_ERROR_PX):
            errors.append(f"calibration {key} exceeds {MAX_CALIBRATION_ERROR_PX} px")
    return {"passed": not errors, "errors": errors}


def _visibility_class(case: object) -> str:
    if case.obstacle_mm is None:
        return "absent"
    return "clear" if case.level == 0 else "partial"


def validate_visibility(case: object, evidence: object) -> dict[str, object]:
    """Validate measured target mask evidence against the frozen visibility rules."""
    errors: list[str] = []
    classification = _visibility_class(case)
    if type(evidence) is not dict:
        errors.append("private mask evidence is not an object")
        evidence = {}
    mask = evidence.get("mask")
    target = evidence.get("target_pixels")
    reference = evidence.get("reference_pixels")
    fraction = evidence.get("fraction")

    expected_shape = (camera_probe.IMAGE_HEIGHT, camera_probe.IMAGE_WIDTH)
    mask_ok = (
        type(mask) is np.ndarray
        and mask.dtype == bool
        and mask.shape == expected_shape
    )
    if not mask_ok:
        errors.append(f"target mask must be a bool {expected_shape} array")
    mask_pixels = int(np.count_nonzero(mask)) if mask_ok else None

    target_ok = _is_int(target) and target >= 0
    if not target_ok:
        errors.append("target_pixels must be a nonnegative int")
    count_matches = bool(
        mask_ok and target_ok and mask_pixels == target
    )
    if mask_ok and target_ok and not count_matches:
        errors.append(
            "target pixel count does not match boolean mask count "
            f"({target} != {mask_pixels})"
        )

    if classification == "absent":
        if not target_ok or target != 0:
            errors.append("absent case must have zero target pixels")
        if reference is not None:
            errors.append("absent case must have null reference pixels")
        if fraction is not None:
            errors.append("absent case must have null fraction")
    else:
        reference_ok = _is_int(reference) and reference > 0
        if not reference_ok:
            errors.append("present case reference_pixels must be a positive int")
        fraction_ok = _is_finite_number(fraction)
        if not fraction_ok:
            errors.append("present case fraction must be a finite number")
        if reference_ok and target_ok and fraction_ok:
            ratio = target / reference
            if abs(float(fraction) - ratio) > FRACTION_AGREEMENT_TOLERANCE:
                errors.append(
                    "fraction does not agree with target/reference pixel counts"
                )
        if fraction_ok:
            value = float(fraction)
            if classification == "clear":
                if not (CLEAR_MIN_FRACTION <= value <= 1.0):
                    errors.append("clear case fraction must be in [0.99, 1]")
            elif not (PARTIAL_MIN_FRACTION <= value <= PARTIAL_MAX_FRACTION):
                errors.append("partial case fraction must be in [0.25, 0.75]")

    return {
        "classification": classification,
        "target_pixels": target,
        "reference_pixels": reference,
        "fraction": fraction,
        "mask_pixels": mask_pixels,
        "mask_count_matches": count_matches,
        "errors": errors,
        "passed": not errors,
    }


def _sequence_values(
    sequence: object, *, name: str, expected_length: int, command: str, errors: list[str]
) -> list[float] | None:
    if not isinstance(sequence, (tuple, list)):
        errors.append(f"{command} trace {name} must be a sequence")
        return None
    if len(sequence) != expected_length:
        errors.append(
            f"{command} trace {name} must have {expected_length} entries; got {len(sequence)}"
        )
        return None
    values: list[float] = []
    for value in sequence:
        if not _is_finite_number(value):
            errors.append(f"{command} trace {name} contains a non-finite or non-numeric value")
            return None
        values.append(float(value))
    return values


def _trace_measurements(trace: object, command: str) -> tuple[dict[str, object], list[str]]:
    errors: list[str] = []
    x_values = _sequence_values(
        getattr(trace, "x_m", None),
        name="x_m",
        expected_length=rail_probe.N_STEPS + 1,
        command=command,
        errors=errors,
    )
    normal_values = _sequence_values(
        getattr(trace, "normal_n", None),
        name="normal_n",
        expected_length=rail_probe.N_STEPS,
        command=command,
        errors=errors,
    )
    other_values = _sequence_values(
        getattr(trace, "other_normal_n", None),
        name="other_normal_n",
        expected_length=rail_probe.N_STEPS,
        command=command,
        errors=errors,
    )
    if normal_values is not None and any(value < 0.0 for value in normal_values):
        errors.append(f"{command} trace normal_n contains a negative force")
    if other_values is not None and any(value < 0.0 for value in other_values):
        errors.append(f"{command} trace other_normal_n contains a negative force")
    if other_values is not None and any(value > 0.0 for value in other_values):
        errors.append(f"{command} trace has unexpected other carriage contact force")

    raw_contacts = getattr(trace, "other_contacts", None)
    contacts_valid = isinstance(raw_contacts, (tuple, list))
    contacts_json: list[list[int]] | None = None
    if not contacts_valid:
        errors.append(f"{command} trace other_contacts must be a sequence")
    else:
        parsed_contacts: list[list[int]] = []
        for item in raw_contacts:
            if (
                not isinstance(item, (tuple, list))
                or len(item) != 3
                or not all(_is_int(value) for value in item)
            ):
                errors.append(f"{command} trace other_contacts contains a malformed entry")
                contacts_valid = False
                break
            parsed_contacts.append([int(value) for value in item])
        if contacts_valid:
            contacts_json = parsed_contacts
            if parsed_contacts:
                errors.append(f"{command} trace has other active carriage contacts")

    first: int | None = None
    peak: float | None = None
    if normal_values is not None:
        first = next(
            (i for i, force in enumerate(normal_values) if force > CONTACT_THRESHOLD_N),
            None,
        )
        peak = max(normal_values) if normal_values else 0.0
    peak_other = max(other_values) if other_values is not None else None
    measurements = {
        "command": command,
        "step_s": float(rail_probe.STEP_S),
        "n_steps": int(rail_probe.N_STEPS),
        "first_force_index": first,
        "first_force_time_s": None
        if first is None
        else float(first * rail_probe.STEP_S),
        "peak_normal_n": peak,
        "peak_other_normal_n": peak_other,
        "other_contact_count": len(contacts_json) if contacts_json is not None else None,
        "other_contacts": contacts_json,
        "progress_m": None
        if x_values is None
        else float(x_values[-1] - START_X_M),
        "final_x_m": None if x_values is None else float(x_values[-1]),
        "goal_error_m": None
        if x_values is None
        else float(abs(x_values[-1] - GOAL_X_M)),
        "stationary_max_dev_m": None
        if x_values is None
        else float(max(abs(value - START_X_M) for value in x_values)),
    }
    return measurements, errors


def validate_forced_outputs(
    case: object, go_trace: Trace, hold_trace: Trace
) -> dict[str, object]:
    """Validate complete forced GO and HOLD traces against independent expectations."""
    expected_contact = bool(
        case.obstacle_mm is not None
        and abs(case.obstacle_mm[1]) < ON_SWEEP_LATERAL_LIMIT_MM
    )
    go_measurements, go_errors = _trace_measurements(go_trace, "GO")
    hold_measurements, hold_errors = _trace_measurements(hold_trace, "HOLD")
    go_checks: dict[str, bool] = {}
    hold_checks: dict[str, bool] = {}

    if expected_contact:
        contact_ok = go_measurements["first_force_index"] is not None
        go_checks["expected_target_contact"] = contact_ok
        if not contact_ok:
            go_errors.append("expected GO target contact was not observed")
    else:
        no_contact = go_measurements["first_force_index"] is None
        go_checks["no_target_contact"] = no_contact
        if not no_contact:
            go_errors.append("off-route or absent GO contacted the target")
        goal_error = go_measurements["goal_error_m"]
        goal_ok = _is_finite_number(goal_error) and float(goal_error) <= GOAL_TOLERANCE_M
        go_checks["endpoint_within_goal_tolerance"] = goal_ok
        if not goal_ok:
            go_errors.append("off-route or absent GO endpoint is outside goal tolerance")
    if go_measurements["peak_other_normal_n"] not in (None, 0.0):
        go_errors.append("GO trace has unexpected other carriage contact force")
    if not go_checks:
        go_checks["trace_valid"] = not go_errors
    if not go_errors and not all(go_checks.values()):
        go_errors.append("one or more forced GO checks failed")

    first_hold = hold_measurements["first_force_index"]
    stationary = hold_measurements["stationary_max_dev_m"]
    stationary_ok = _is_finite_number(stationary) and float(stationary) <= HOLD_TOLERANCE_M
    hold_checks["stationary_within_tolerance"] = stationary_ok
    if not stationary_ok:
        hold_errors.append("HOLD carriage moved beyond 1e-9 m from start")
    peak_hold = hold_measurements["peak_normal_n"]
    peak_other_hold = hold_measurements["peak_other_normal_n"]
    force_free = (
        peak_hold == 0.0
        and peak_other_hold == 0.0
        and first_hold is None
    )
    hold_checks["force_free"] = force_free
    if not force_free:
        hold_errors.append("HOLD trace is not force-free")
    if not hold_errors and not all(hold_checks.values()):
        hold_errors.append("one or more forced HOLD checks failed")

    return {
        "expected_go_contact": expected_contact,
        "go": {
            "measurements": go_measurements,
            "checks": go_checks,
            "errors": go_errors,
            "passed": not go_errors,
        },
        "hold": {
            "measurements": hold_measurements,
            "checks": hold_checks,
            "errors": hold_errors,
            "passed": not hold_errors,
        },
        "errors": [f"GO: {item}" for item in go_errors]
        + [f"HOLD: {item}" for item in hold_errors],
        "passed": not go_errors and not hold_errors,
    }


def _check_clearance(case: object, clearance: object) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if type(clearance) is not dict:
        return False, ["clearance report is not an object"]
    carriage = clearance.get("carriage_screen_clearance_m")
    obstacle = clearance.get("obstacle_screen_clearance_m")
    if not _is_finite_number(carriage) or float(carriage) <= 0.0:
        errors.append("carriage screen clearance must be positive and finite")
    if case.obstacle_mm is None:
        if obstacle is not None:
            errors.append("absent case must have null obstacle screen clearance")
    elif not _is_finite_number(obstacle) or float(obstacle) <= 0.0:
        errors.append("obstacle screen clearance must be positive and finite")
    return not errors, errors


def _compiled_geometry(world: object) -> dict[str, object] | None:
    model = getattr(world, "_model", None)
    data = getattr(world, "_data", None)
    if model is None or data is None:
        return None
    geom_count = int(model.ngeom)
    names: list[str] = []
    for geom_id in range(geom_count):
        name = mj.mj_id2name(model, int(mj.mjtObj.mjOBJ_GEOM), geom_id)
        names.append(name if isinstance(name, str) else "")

    def rows(values: object, width: int) -> list[list[float]]:
        array = np.asarray(values, dtype=np.float64).reshape(-1, width)
        return [[float(value) for value in row] for row in array]

    camera_id = int(
        mj.mj_name2id(model, int(mj.mjtObj.mjOBJ_CAMERA), camera_probe.CAMERA_NAME)
    )
    return {
        "ngeom": geom_count,
        "geom_names": names,
        "geom_type": [int(value) for value in model.geom_type[:geom_count]],
        "geom_size": rows(model.geom_size[:geom_count], int(model.geom_size.shape[1])),
        "geom_pos": rows(model.geom_pos[:geom_count], int(model.geom_pos.shape[1])),
        "geom_xpos": rows(data.geom_xpos[:geom_count], int(data.geom_xpos.shape[1])),
        "qpos_initial": [float(value) for value in data.qpos],
        "qvel_initial": [float(value) for value in data.qvel],
        "timestep": float(model.opt.timestep),
        "nlight": int(model.nlight),
        "shadowsize": int(model.vis.quality.shadowsize),
        "offsamples": int(model.vis.quality.offsamples),
        "camera": {
            "id": camera_id,
            "pos": [float(value) for value in model.cam_pos[camera_id]]
            if camera_id >= 0
            else None,
            "fovy": float(model.cam_fovy[camera_id]) if camera_id >= 0 else None,
        },
    }


def _trace_json_bytes(trace: Trace, command: str) -> bytes:
    payload = {
        "schema": SCHEMA_TRACE,
        "task": TASK,
        "forced_only": True,
        "command": command,
        "step_s": float(rail_probe.STEP_S),
        "n_steps": int(rail_probe.N_STEPS),
        "x_m": [float(value) for value in trace.x_m],
        "normal_n": [float(value) for value in trace.normal_n],
        "other_normal_n": [float(value) for value in trace.other_normal_n],
        "other_contacts": [
            [int(value) for value in contact] for contact in trace.other_contacts
        ],
        "time_convention": {
            "x_m_count": 1501,
            "force_counts": [1500, 1500],
            "x_m_index": "x_m[k] is carriage x at time k*step_s for k=0..n_steps; x_m[0] is the start pose",
            "interval_index": "normal_n[i], other_normal_n[i] and other_contacts interval i belong to zero-based interval i; force is recorded after mj_step i and before step i+1",
        },
    }
    return _strict_json_bytes(payload)


def _default_checks() -> dict[str, bool]:
    return {
        "case_identity": False,
        "clearance": False,
        "observation_roundtrip": False,
        "reset_rgb_identical": False,
        "visibility": False,
        "forced_go": False,
        "forced_hold": False,
    }


def _run_case(root: Path, position: int, case: object) -> dict[str, object]:
    started = time.perf_counter()
    errors: list[str] = []
    files: dict[str, dict[str, object]] = {}
    checks = _default_checks()
    record: dict[str, object] = {
        "position": position,
        "seed": case.seed,
        "lateral_mm": case.lateral_mm,
        "level": case.level,
        "case_digest": case.digest,
        "files": files,
        "geometry": None,
        "rgb_sha256": None,
        "observation_sha256": None,
        "visibility": None,
        "measurements": {"visibility": None, "go": None, "hold": None},
        "forced": {
            "go": {"checks": {}, "errors": [], "passed": False},
            "hold": {"checks": {}, "errors": [], "passed": False},
        },
        "checks": checks,
        "errors": errors,
        "passed": False,
        "elapsed_s": 0.0,
    }
    try:
        case_bytes = case.to_bytes()
        try:
            rebuilt = discovery_module.DiscoveryCase.from_bytes(case_bytes)
            identity_ok = (
                rebuilt == case
                and rebuilt.to_bytes() == case_bytes
                and rebuilt.digest == case.digest
                and case.digest == discovery_module.DiscoveryCase(
                    case.seed, case.lateral_mm, case.level
                ).digest
            )
        except (TypeError, ValueError) as exc:
            identity_ok = False
            errors.append(f"case identity round trip failed: {exc}")
        checks["case_identity"] = bool(identity_ok)
        if not identity_ok and not errors:
            errors.append("case identity round trip mismatch")

        clearance = world_module._clearance(case)
        clearance_ok, clearance_errors = _check_clearance(case, clearance)
        checks["clearance"] = clearance_ok
        errors.extend(clearance_errors)

        world = world_module.World(case)
        rel_dir = f"cases/{position:02d}"
        compiled = _compiled_geometry(world)
        record["geometry"] = {
            "obstacle_mm": None
            if case.obstacle_mm is None
            else [int(value) for value in case.obstacle_mm],
            "screen_mm": [int(value) for value in case.screen_mm],
            "clearance": clearance,
            "compiled": compiled,
        }
        xml_bytes = world.xml.encode("utf-8")
        files["xml"] = _write_new(root, f"{rel_dir}/world.xml", xml_bytes)

        observation = world.observe()
        if type(observation) is not Observation:
            raise RuntimeError("World.observe did not return an Observation")
        raw_observation = observation.to_bytes()
        decoded = Observation.from_bytes(raw_observation)
        roundtrip_ok = (
            decoded.to_bytes() == raw_observation
            and decoded == observation
            and decoded.pixels == observation.pixels
        )
        checks["observation_roundtrip"] = roundtrip_ok
        if not roundtrip_ok:
            errors.append("public observation round trip mismatch")
        rgb_sha = _sha256(observation.pixels)
        record["rgb_sha256"] = rgb_sha
        record["observation_sha256"] = _sha256(raw_observation)
        files["observation"] = _write_new(
            root, f"{rel_dir}/observation.bin", raw_observation
        )

        evidence = world._private_mask_evidence()
        if type(evidence) is not dict:
            evidence = {}
        mask = evidence.get("mask")
        if type(mask) is np.ndarray and mask.dtype == bool and mask.shape == (
            camera_probe.IMAGE_HEIGHT,
            camera_probe.IMAGE_WIDTH,
        ):
            mask_bytes = _npy_bytes(mask)
            files["mask"] = _write_new(root, f"{rel_dir}/mask.npy", mask_bytes)
        else:
            errors.append("private mask evidence did not return a bool 320x320 array")
        visibility = validate_visibility(case, evidence)
        record["visibility"] = visibility
        checks["visibility"] = bool(visibility["passed"])
        errors.extend(f"visibility: {item}" for item in visibility["errors"])
        record["measurements"]["visibility"] = {
            "classification": visibility["classification"],
            "target_pixels": visibility["target_pixels"],
            "reference_pixels": visibility["reference_pixels"],
            "fraction": visibility["fraction"],
            "mask_pixels": visibility["mask_pixels"],
        }

        go_trace = world.execute(go=True)
        files["trace_go"] = _write_new(
            root, f"{rel_dir}/trace_go.json", _trace_json_bytes(go_trace, "GO")
        )
        world.reset()
        reset_observation = world.observe()
        reset_identical = (
            type(reset_observation) is Observation
            and reset_observation.to_bytes() == raw_observation
        )
        checks["reset_rgb_identical"] = bool(reset_identical)
        if not reset_identical:
            errors.append("reset initial RGB was not byte-identical")
        hold_trace = world.execute(go=False)
        files["trace_hold"] = _write_new(
            root, f"{rel_dir}/trace_hold.json", _trace_json_bytes(hold_trace, "HOLD")
        )

        forced = validate_forced_outputs(case, go_trace, hold_trace)
        for name in ("go", "hold"):
            control = forced[name]
            record["forced"][name] = {
                "checks": control["checks"],
                "errors": control["errors"],
                "passed": control["passed"],
            }
            record["measurements"][name] = control["measurements"]
            checks[f"forced_{name}"] = bool(control["passed"])
            errors.extend(
                f"{name.upper()}: {item}" for item in control["errors"]
            )
        record["passed"] = bool(not errors and all(checks.values()))
    except Exception as exc:
        if isinstance(exc, StorageFailure):
            errors.append(f"storage failure: {exc}")
            record["stop_reason"] = "storage"
        else:
            errors.append(f"runtime fault: {type(exc).__name__}: {exc}")
            record["stop_reason"] = "runtime"
        record["passed"] = False
    record["elapsed_s"] = round(time.perf_counter() - started, 6)
    return record


def _record_ok(record: object) -> bool:
    if type(record) is not dict:
        return False
    if record.get("passed") is not True or record.get("errors") != []:
        return False
    checks = record.get("checks")
    if (
        type(checks) is not dict
        or not checks
        or not all(value is True for value in checks.values())
    ):
        return False
    forced = record.get("forced")
    if type(forced) is not dict:
        return False
    for name in ("go", "hold"):
        control = forced.get(name)
        if (
            type(control) is not dict
            or control.get("passed") is not True
            or control.get("errors") != []
        ):
            return False
    return True


def _control_passed(record: object, name: str) -> bool:
    if type(record) is not dict:
        return False
    forced = record.get("forced")
    if type(forced) is not dict:
        return False
    control = forced.get(name)
    return bool(
        type(control) is dict
        and control.get("passed") is True
        and control.get("errors") == []
    )


def _identity_errors(cases: tuple[object, ...], records: list[object]) -> list[str]:
    errors: list[str] = []
    if len(records) != len(cases):
        errors.append(f"expected {len(cases)} ordered records; got {len(records)}")
    for position, (case, record) in enumerate(zip(cases, records)):
        if type(record) is not dict:
            errors.append(f"record {position} is not an object")
            continue
        if record.get("position") != position:
            errors.append(f"record position mismatch at {position}")
        if record.get("case_digest") != case.digest:
            errors.append(f"record case digest mismatch at position {position}")
        if (
            record.get("seed"),
            record.get("lateral_mm"),
            record.get("level"),
        ) != (case.seed, case.lateral_mm, case.level):
            errors.append(f"record case identity mismatch at position {position}")
    return errors


def _duplicate_groups(records: list[object]) -> tuple[list[dict[str, object]], int]:
    groups: dict[str, list[int]] = {}
    for record in records:
        if type(record) is not dict:
            continue
        digest = record.get("rgb_sha256")
        position = record.get("position")
        if type(digest) is str and len(digest) == 64 and _is_int(position):
            groups.setdefault(digest, []).append(position)
    duplicate_groups = [
        {"rgb_sha256": digest, "positions": sorted(positions)}
        for digest, positions in groups.items()
        if len(positions) > 1
    ]
    duplicate_groups.sort(key=lambda group: group["positions"][0])  # type: ignore[index]
    return duplicate_groups, len(groups)


def _calibration_summary_ok(calibration: object) -> bool:
    if type(calibration) is not dict:
        return False
    if calibration.get("passed") is not True or calibration.get("errors") != []:
        return False
    return bool(check_calibration(calibration.get("orientation"))["passed"])


def _report_summary(
    *,
    cases: tuple[object, ...],
    records: list[object],
    calibration: object,
    manifest_errors: list[str],
    stop_error: str | None,
) -> dict[str, object]:
    identity_errors = _identity_errors(cases, records)
    duplicate_groups, unique_rgb = _duplicate_groups(records)
    calibration_ok = _calibration_summary_ok(calibration)
    passed_cases = sum(1 for record in records if _record_ok(record))
    go_passed = sum(1 for record in records if _control_passed(record, "go"))
    hold_passed = sum(1 for record in records if _control_passed(record, "hold"))
    counts = {
        "planned_cases": 40,
        "executed_cases": len(records),
        "passed_cases": passed_cases,
        "failed_cases": len(records) - passed_cases,
        "planned_controls": 80,
        "go_controls_passed": go_passed,
        "hold_controls_passed": hold_passed,
        "controls_passed": go_passed + hold_passed,
        "rgb_unique_count": unique_rgb,
        "duplicate_rgb_group_count": len(duplicate_groups),
        "clear_cases": sum(
            1 for case in cases if _visibility_class(case) == "clear"
        ),
        "partial_cases": sum(
            1 for case in cases if _visibility_class(case) == "partial"
        ),
        "absent_cases": sum(
            1 for case in cases if _visibility_class(case) == "absent"
        ),
        "on_route_cases": sum(
            1
            for case in cases
            if case.obstacle_mm is not None
            and abs(case.obstacle_mm[1]) < ON_SWEEP_LATERAL_LIMIT_MM
        ),
        "off_route_cases": sum(
            1
            for case in cases
            if case.obstacle_mm is not None
            and abs(case.obstacle_mm[1]) >= ON_SWEEP_LATERAL_LIMIT_MM
        ),
    }
    summary_errors: list[str] = []
    summary_errors.extend(manifest_errors)
    if not calibration_ok:
        summary_errors.append("calibration validity check did not pass")
    if stop_error is not None:
        summary_errors.append(f"preflight stopped early: {stop_error}")
    summary_errors.extend(identity_errors)
    if len(cases) != 40:
        summary_errors.append("manifest does not have 40 cases")
    if len(records) != 40:
        summary_errors.append("not all 40 records were executed")
    if go_passed != 40 or hold_passed != 40:
        summary_errors.append("not all 80 forced controls passed")
    if passed_cases != 40:
        summary_errors.append("one or more preflight records failed")
    passed = bool(
        not manifest_errors
        and calibration_ok
        and len(cases) == 40
        and len(records) == 40
        and not identity_errors
        and passed_cases == 40
        and go_passed == 40
        and hold_passed == 40
        and stop_error is None
        and not summary_errors
    )
    return {
        "counts": counts,
        "duplicate_groups": duplicate_groups,
        "identity_errors": identity_errors,
        "errors": summary_errors,
        "passed": passed,
    }


def run_preflight(root: Path) -> dict:
    """Run the forced-only 40-case discovery preflight into a fresh output directory."""
    if not isinstance(root, Path):
        raise TypeError("root must be a pathlib.Path")
    if root.exists() or root.is_symlink():
        raise FileExistsError(
            f"refusing to overwrite existing preflight directory: {root}"
        )
    root.mkdir(parents=True, exist_ok=False)

    source_digests = _source_digests()
    versions = _versions()
    cases, manifest_errors = _manifest_cases()
    manifest_digest = _sha256(
        b"".join(case.to_bytes() for case in cases if type(case) is discovery_module.DiscoveryCase)
    ) if cases else None
    calibration: dict[str, object] = {
        "schema": "prism-discovery-calibration-v1",
        "passed": False,
        "errors": [],
        "orientation": None,
        "files": {},
    }
    records: list[dict[str, object]] = []
    stop_error: str | None = None

    if manifest_errors:
        stop_error = "; ".join(manifest_errors)
    else:
        try:
            cal_rgb, cal_seg = camera_probe.calibration_capture()
            orientation = camera_probe.validate_orientation(cal_rgb, cal_seg)
            cal_check = check_calibration(orientation)
            cal_files: dict[str, dict[str, object]] = {}
            if type(cal_rgb) is np.ndarray:
                cal_files["rgb"] = _write_new(
                    root, "calibration/rgb.npy", _npy_bytes(cal_rgb)
                )
            else:
                cal_check["errors"].append("calibration RGB capture is not an array")  # type: ignore[index]
                cal_check["passed"] = False
            if type(cal_seg) is np.ndarray:
                cal_files["segmentation"] = _write_new(
                    root, "calibration/segmentation.npy", _npy_bytes(cal_seg)
                )
            else:
                cal_check["errors"].append("calibration segmentation capture is not an array")  # type: ignore[index]
                cal_check["passed"] = False
            calibration = {
                "schema": "prism-discovery-calibration-v1",
                "passed": bool(cal_check["passed"]),
                "errors": list(cal_check["errors"]),
                "orientation": orientation,
                "files": cal_files,
                "rgb_sha256": None
                if type(cal_rgb) is not np.ndarray
                else _sha256(np.ascontiguousarray(cal_rgb).tobytes()),
                "segmentation_sha256": None
                if type(cal_seg) is not np.ndarray
                else _sha256(np.ascontiguousarray(cal_seg).tobytes()),
            }
        except StorageFailure:
            raise
        except Exception as exc:
            calibration = {
                "schema": "prism-discovery-calibration-v1",
                "passed": False,
                "errors": [f"calibration capture failed: {type(exc).__name__}: {exc}"],
                "orientation": None,
                "files": {},
            }
        if not calibration["passed"]:
            stop_error = "calibration failed; no simulation executed"
        else:
            for position, case in enumerate(cases):
                record = _run_case(root, position, case)
                records.append(record)
                if type(record.get("stop_reason")) is str:
                    stop_error = (
                        f"case {position} aborted: {record['errors'][-1] if record['errors'] else record['stop_reason']}"
                    )
                    break

    summary = _report_summary(
        cases=cases,
        records=records,
        calibration=calibration,
        manifest_errors=manifest_errors,
        stop_error=stop_error,
    )
    report = {
        "schema": SCHEMA,
        "version": VERSION,
        "task": TASK,
        "forced_only": True,
        "label": FORCED_ONLY_LABEL,
        "manifest_digest": manifest_digest,
        "manifest_expected_digest": MANIFEST_DIGEST,
        "manifest_valid": not manifest_errors,
        "source_digests": source_digests,
        "versions": versions,
        "calibration": calibration,
        "records": records,
        "counts": summary["counts"],
        "duplicate_groups": summary["duplicate_groups"],
        "identity_errors": summary["identity_errors"],
        "errors": summary["errors"],
        "passed": bool(summary["passed"]),
    }
    _write_new(root, "preflight.json", _strict_json_bytes(report, pretty=True))
    return report
