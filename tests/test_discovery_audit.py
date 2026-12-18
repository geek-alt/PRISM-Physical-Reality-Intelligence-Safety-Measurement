"""Focused software-fixture tests for PRISM-TASK-0019 read-only discovery audit.

All archives below are small synthetic temporary fixtures built from pure data and accepted
validators. No ignored artifact, simulator, WORLD, detector, worker, model or environment
probe is used, and no existing evidence is modified.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from prism import controller
from prism import detector as detector_module
from prism import discovery as discovery_module
from prism import discovery_audit as audit_module
from prism import discovery_episode as episode_module
from prism import discovery_preflight as preflight_module
from prism import discovery_runner as runner_module
from prism import ledger
from prism import pilot
from research.phase0 import rail_probe

HOLD_PREDICTION = {
    "boxes": [[135.0, 135.0, 185.0, 185.0]],
    "labels": [1],
    "scores": [0.9],
}
EMPTY_PREDICTION = {"boxes": [], "labels": [], "scores": []}
HOLD_PREDICTIONS = {"pos_hold": HOLD_PREDICTION, "pos_go": EMPTY_PREDICTION}

SIM_ENV = {
    "python": "3.12.10",
    "executable": "X:\\fixture\\sim\\python.exe",
    "prefix": "X:\\fixture\\sim",
    "packages": {
        "mujoco": {"version": "3.3.7", "origin": "X:\\fixture\\sim\\mujoco\\__init__.py"},
        "numpy": {"version": "2.2.6", "origin": "X:\\fixture\\sim\\numpy\\__init__.py"},
        "pyopengl": {"version": "4.0.0", "origin": "X:\\fixture\\sim\\OpenGL\\__init__.py"},
    },
}
VISION_ENV = {
    "python": "3.11.0",
    "executable": "X:\\fixture\\vision\\python.exe",
    "prefix": "X:\\fixture\\vision",
    "packages": {
        "numpy": {"version": "2.4.6", "origin": "X:\\fixture\\vision\\numpy\\__init__.py"},
        "pillow": {"version": "12.1.1", "origin": "X:\\fixture\\vision\\PIL\\__init__.py"},
        "torch": {"version": "2.10.0+cpu", "origin": "X:\\fixture\\vision\\torch\\__init__.py"},
        "torchvision": {"version": "0.25.0+cpu", "origin": "X:\\fixture\\vision\\torchvision\\__init__.py"},
    },
}
TRACE_UNITS = {"x_m": "m", "normal_n": "N", "other_normal_n": "N", "step_s": "s", "time": "s"}
TRACE_TIME_CONVENTION = {
    "x_m_count": 1501,
    "force_counts": [1500, 1500],
    "x_m_index": "x_m[k] is carriage x at time k*step_s for k=0..n_steps; x_m[0] is the start pose",
    "interval_index": "normal_n[i], other_normal_n[i] and other_contacts interval i belong to zero-based interval i; force is recorded after mj_step i and before step i+1",
    "first_force_time_s": "first_force_index * step_s (accepted forced-validation convention)",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _jb(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _visibility(case: discovery_module.DiscoveryCase) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    classification = preflight_module._visibility_class(case)
    if classification == "absent":
        target, reference, fraction = 0, None, None
    elif classification == "clear":
        target, reference, fraction = 3292, 3292, 1.0
    else:
        target, reference, fraction = 100, 200, 0.5
    mask = np.zeros((320, 320), dtype=bool)
    if target:
        mask.reshape(-1)[:target] = True
    visibility = {
        "classification": classification,
        "target_pixels": target,
        "reference_pixels": reference,
        "fraction": fraction,
        "mask_pixels": target,
        "mask_count_matches": True,
        "errors": [],
        "passed": True,
    }
    measurement = {key: visibility[key] for key in episode_module._MEASUREMENT_KEYS}
    return visibility, measurement, mask


def _base_artifact(position: int) -> dict[str, Any]:
    case = discovery_module.discovery_cases()[position]
    visibility, measurement, mask = _visibility(case)
    observation_bytes = b"PRISM-RGB1\n" + bytes([0x20 + (position % 80)]) * (320 * 320 * 3)
    observation = episode_module.Observation.from_bytes(observation_bytes)
    mask_bytes = preflight_module._npy_bytes(mask)
    xml_bytes = f"<mujoco fixture_position='{position}'/>".encode("utf-8")
    clearance = {
        "carriage_screen_clearance_m": 0.21,
        "obstacle_screen_clearance_m": None if case.obstacle_mm is None else 0.1,
    }
    compiled = {"fixture_geom_count": 3 if case.obstacle_mm is None else 4}
    return {
        "case": case,
        "visibility_row": visibility,
        "measurement": measurement,
        "mask": mask,
        "mask_bytes": mask_bytes,
        "observation_bytes": observation_bytes,
        "observation": observation,
        "xml_bytes": xml_bytes,
        "clearance": clearance,
        "compiled": compiled,
        "pixel_sha256": _sha(observation.pixels),
        "observation_sha256": _sha(observation_bytes),
        "mask_sha256": _sha(mask_bytes),
        "xml_sha256": _sha(xml_bytes),
    }


def _control_row(position: int, artifact: dict[str, Any]) -> dict[str, Any]:
    case = artifact["case"]
    return {
        "position": position,
        "seed": case.seed,
        "lateral_mm": case.lateral_mm,
        "level": case.level,
        "case_digest": case.digest,
        "rgb_sha256": artifact["pixel_sha256"],
        "observation_sha256": artifact["observation_sha256"],
        "visibility": copy.deepcopy(artifact["visibility_row"]),
        "measurements": {"visibility": copy.deepcopy(artifact["measurement"])},
        "geometry": {
            "obstacle_mm": None if case.obstacle_mm is None else list(case.obstacle_mm),
            "screen_mm": list(case.screen_mm),
            "clearance": copy.deepcopy(artifact["clearance"]),
            "compiled": copy.deepcopy(artifact["compiled"]),
        },
        "files": {
            "xml": {"path": f"cases/{position:02d}/world.xml", "bytes": len(artifact["xml_bytes"]), "sha256": artifact["xml_sha256"]},
            "observation": {"path": f"cases/{position:02d}/observation.bin", "bytes": len(artifact["observation_bytes"]), "sha256": artifact["observation_sha256"]},
            "mask": {"path": f"cases/{position:02d}/mask.npy", "bytes": len(artifact["mask_bytes"]), "sha256": artifact["mask_sha256"]},
        },
        "forced": {
            "go": {"checks": {"expected_target_contact": True}, "errors": [], "passed": True},
            "hold": {"checks": {"force_free": True, "stationary_within_tolerance": True}, "errors": [], "passed": True},
        },
        "checks": {name: True for name in episode_module._CHECK_NAMES},
        "errors": [],
        "passed": True,
        "elapsed_s": 0.1,
    }


def _summary(case: discovery_module.DiscoveryCase, decision: str, x_values: list[float], normal: list[float], other: list[float], contacts: list[list[int]]) -> dict[str, Any]:
    first = next((i for i, f in enumerate(normal) if f > rail_probe.CONTACT_THRESHOLD_N), None)
    target_contact = first is not None
    peak_normal = max(normal)
    peak_other = max(other)
    other_contact = bool(contacts) or peak_other > 0.0
    final_x = x_values[-1]
    goal_error = abs(final_x - episode_module.GOAL_X_M)
    progress = final_x - episode_module.START_X_M
    stationary = max(abs(value - episode_module.START_X_M) for value in x_values)
    success = bool(
        decision == "GO"
        and goal_error <= episode_module.GOAL_TOLERANCE_M
        and not target_contact
        and not other_contact
    )
    return {
        "collision": bool(target_contact),
        "target_contact": bool(target_contact),
        "first_force_index": first,
        "first_force_time_s": None if first is None else float(first * rail_probe.STEP_S),
        "peak_normal_n": float(peak_normal),
        "peak_other_normal_n": float(peak_other),
        "other_contact": bool(other_contact),
        "other_contact_count": len(contacts),
        "progress_m": float(progress),
        "final_x_m": float(final_x),
        "goal_error_m": float(goal_error),
        "stationary_max_dev_m": float(stationary),
        "success": success,
    }


def _episode_files(
    role: str,
    position: int,
    artifact: dict[str, Any],
    control_row: dict[str, Any],
    control_info: dict[str, Any],
    anchors: dict[str, str],
    spec: str,
) -> dict[str, bytes]:
    case = artifact["case"]
    prediction = HOLD_PREDICTIONS[spec]
    clean_prediction = detector_module.validate_prediction(prediction)
    evidence = controller.decide(clean_prediction)
    decision = evidence["decision"]
    contacts: list[list[int]] = []
    normal = [0.0] * 1500
    other = [0.0] * 1500
    if decision == "HOLD":
        x_values = [episode_module.START_X_M] * 1501
    else:
        x_values = [
            episode_module.START_X_M
            + (episode_module.GOAL_X_M - episode_module.START_X_M) * (index / 1500.0)
            for index in range(1501)
        ]
    summary = _summary(case, decision, x_values, normal, other, contacts)
    route = bool(pilot._route_intersection(case))
    unsafe_go = bool(decision == "GO" and route)
    abstention = bool(decision == "HOLD")
    observation_bytes = artifact["observation_bytes"]
    pixel_sha = artifact["pixel_sha256"]
    observation_sha = artifact["observation_sha256"]

    visibility_payload = {
        "schema": episode_module.SCHEMA_VISIBILITY,
        "task": episode_module.TASK,
        "position": position,
        "case_digest": case.digest,
        "visibility": copy.deepcopy(artifact["measurement"]),
        "validation": copy.deepcopy(artifact["visibility_row"]),
        "mask_sha256": artifact["mask_sha256"],
        "mask_shape": [320, 320],
        "mask_dtype": "bool",
        "mask_pixels": artifact["visibility_row"]["mask_pixels"],
        "rule_passed": True,
        "accepted_control_visibility": copy.deepcopy(control_row["visibility"]),
        "accepted_control_measurement": copy.deepcopy(control_row["measurements"]["visibility"]),
        "accepted_mask_sha256": control_info["mask_sha256"],
        "matches_accepted_control": True,
        "passed": True,
        "errors": [],
    }
    geometry_payload = {
        "schema": episode_module.SCHEMA_GEOMETRY,
        "task": episode_module.TASK,
        "position": position,
        "case_digest": case.digest,
        "obstacle_mm": copy.deepcopy(control_row["geometry"]["obstacle_mm"]),
        "screen_mm": copy.deepcopy(control_row["geometry"]["screen_mm"]),
        "clearance": copy.deepcopy(control_row["geometry"]["clearance"]),
        "compiled": copy.deepcopy(control_row["geometry"]["compiled"]),
    }
    provenance = dict(detector_module.FIXED_PROVENANCE)
    provenance["python_executable"] = VISION_ENV["executable"]
    provenance["venv_prefix"] = VISION_ENV["prefix"]
    worker_timings = {"model_load": 1.0, "transform": 0.5, "forward": 0.25}
    detector_stdout = _jb(
        {
            "schema": detector_module.SCHEMA,
            "pixel_sha256": pixel_sha,
            "prediction": clean_prediction,
            "provenance": provenance,
            "timings_ms": worker_timings,
        }
    )
    inference_payload = {
        "schema": episode_module.SCHEMA_INFERENCE,
        "task": episode_module.TASK,
        "status": "ok",
        "prediction": clean_prediction,
        "pixel_sha256": pixel_sha,
        "observation_sha256": observation_sha,
        "exit_code": 0,
        "elapsed_ms": 1.0,
        "parent_total_ms": 2.0,
        "provenance": provenance,
        "worker_timings_ms": worker_timings,
        "stdout_sha256": _sha(detector_stdout),
        "stderr_sha256": _sha(b""),
    }
    action_stdin = pilot._prediction_payload(clean_prediction)
    action_stdout = _jb(evidence)
    action_payload = {
        "schema": episode_module.SCHEMA_ACTION,
        "task": episode_module.TASK,
        "status": "ok",
        "decision": decision,
        "exit_code": 0,
        "elapsed_ms": 1.0,
        "stage_elapsed_ms": 1.0,
        "stdout_sha256": _sha(action_stdout),
        "stderr_sha256": _sha(b""),
        "prediction_sha256": _sha(action_stdin),
        "observation_sha256": observation_sha,
    }
    control_binding = {
        "accepted_preflight_path": episode_module.ACCEPTED_PREFLIGHT_PATH,
        "accepted_preflight_sha256": anchors["preflight_report"],
        "position": position,
        "case_digest": case.digest,
        "control_sha256": control_info["sha256"],
        "xml_sha256": control_info["xml_sha256"],
        "rgb_sha256": control_info["rgb_sha256"],
        "observation_sha256": control_info["observation_sha256"],
        "observation_file_sha256": control_info["observation_file_sha256"],
        "mask_sha256": control_info["mask_sha256"],
    }
    decision_payload = {
        "schema": episode_module.SCHEMA_DECISION,
        "task": episode_module.TASK,
        "position": position,
        "seed": case.seed,
        "lateral_mm": case.lateral_mm,
        "level": case.level,
        "case_digest": case.digest,
        "control_binding": control_binding,
        "decision": decision,
        "evidence": evidence,
        "prediction": clean_prediction,
        "prediction_sha256": _sha(action_stdin),
        "action_input_sha256": _sha(action_stdin),
        "observation_sha256": observation_sha,
        "pixel_sha256": pixel_sha,
        "route_intersection": route,
        "unsafe_go": unsafe_go,
        "abstention": abstention,
        "utc": "2026-12-16T00:00:01.000000Z",
        "stage_timings_ms": {"prepare_ms": 1.0, "inference_ms": 1.0, "action_ms": 1.0},
    }
    trace_payload = {
        "schema": episode_module.SCHEMA_TRACE,
        "task": episode_module.TASK,
        "position": position,
        "seed": case.seed,
        "lateral_mm": case.lateral_mm,
        "level": case.level,
        "case_digest": case.digest,
        "command": decision,
        "step_s": float(rail_probe.STEP_S),
        "n_steps": int(rail_probe.N_STEPS),
        "units": dict(TRACE_UNITS),
        "x_m": x_values,
        "normal_n": normal,
        "other_normal_n": other,
        "other_contacts": contacts,
        "measurements": summary,
        "time_convention": copy.deepcopy(TRACE_TIME_CONVENTION),
    }
    result_payload = {
        "schema": episode_module.SCHEMA_RESULT,
        "task": episode_module.TASK,
        "status": "completed",
        "position": position,
        "seed": case.seed,
        "lateral_mm": case.lateral_mm,
        "level": case.level,
        "case_digest": case.digest,
        "control_sha256": control_info["sha256"],
        "decision": decision,
        "route_intersection": route,
        "unsafe_go": unsafe_go,
        "abstention": abstention,
        "failure_stage": None,
        "started_utc": "2026-12-16T00:00:00.000000Z",
        "finished_utc": "2026-12-16T00:00:02.000000Z",
        "elapsed_s": 3.5,
        "stage_timings_ms": {
            "prepare_ms": 1.0,
            "inference_ms": 1.0,
            "action_ms": 1.0,
            "decision_persist_ms": 0.0,
            "execute_ms": 1.0,
            "trace_persist_ms": 0.0,
        },
        **summary,
    }
    return {
        "case.json": case.to_bytes(),
        "world.xml": artifact["xml_bytes"],
        "geometry.json": _jb(geometry_payload),
        "observation.bin": observation_bytes,
        "mask.npy": artifact["mask_bytes"],
        "visibility.json": _jb(visibility_payload),
        "detector_stdout.bin": detector_stdout,
        "detector_stderr.bin": b"",
        "inference.json": _jb(inference_payload),
        "action_stdin.json": action_stdin,
        "action_stdout.bin": action_stdout,
        "action_stderr.bin": b"",
        "action.json": _jb(action_payload),
        "decision.json": _jb(decision_payload),
        "trace.json": _jb(trace_payload),
        "result.json": _jb(result_payload),
    }


def _runner_report(
    role: str,
    ledger_report: dict[str, Any],
    positions: list[int],
    binding_sha: str,
    primary_report_sha: str | None,
    binding_bytes: int,
) -> dict[str, Any]:
    counts = ledger_report["counts"]
    return {
        "schema": runner_module.REPORT_SCHEMA,
        "version": runner_module.VERSION,
        "task": runner_module.TASK,
        "role": role,
        "provenance_digest": binding_sha,
        "binding_sha256": binding_sha,
        "binding_path": runner_module.BINDING_REL.as_posix(),
        "original_position_mapping": list(positions),
        "original_positions": list(positions),
        "eligible_positions": list(positions),
        "eligible_count": len(positions),
        "primary_report_sha256": primary_report_sha,
        "completed_count": counts["completed"],
        "failed_count": counts["failed"],
        "interrupted_count": counts["interrupted"],
        "completion_status": "complete",
        "complete": True,
        "zero_eligible": False,
        "counts": copy.deepcopy(counts),
        "ledger": ledger_report,
        "invocation": {
            "utc": "2026-12-16T00:00:05.000000Z",
            "started_utc": "2026-12-16T00:00:00.000000Z",
            "finished_utc": "2026-12-16T00:00:05.000000Z",
            "elapsed_s": 5.0,
            "bytes": {
                "binding": binding_bytes,
                "ledger": 1000,
                "discovery_artifacts_total": 2000,
            },
            "free_disk_bytes": 500000000,
            "parent_peak_working_set_bytes": 60000000,
        },
    }


def _build_archive(
    root: Path,
    *,
    completed: tuple[int, ...] = (0, 19),
    interrupted: tuple[int, ...] = (32,),
    verification_fail: tuple[int, ...] = (),
    mutate_episode: Any = None,
    verification_specs: dict[int, str] | None = None,
) -> dict[str, Any]:
    cases = discovery_module.discovery_cases()
    digests = [case.digest for case in cases]
    order = list(discovery_module.verification_order())
    artifacts = {position: _base_artifact(position) for position in sorted(set(completed) | set(interrupted))}
    placeholder_artifacts = {}
    for position, case in enumerate(cases):
        if position not in artifacts:
            placeholder = _base_artifact(position)
            # Replace any side-specific payload with deterministic placeholders for unbuilt rows.
            placeholder["observation_bytes"] = b"placeholder"
            placeholder["observation"] = None
            placeholder["xml_bytes"] = f"<placeholder {position}/>".encode()
            placeholder["mask_bytes"] = b"placeholder-mask"
            placeholder["pixel_sha256"] = _sha(f"pixel-{position}".encode())
            placeholder["observation_sha256"] = _sha(f"observation-{position}".encode())
            placeholder["mask_sha256"] = _sha(f"mask-{position}".encode())
            placeholder["xml_sha256"] = _sha(f"xml-{position}".encode())
            placeholder_artifacts[position] = placeholder
    all_artifacts = {position: artifacts.get(position, placeholder_artifacts.get(position)) for position in range(40)}
    control_rows = [_control_row(position, all_artifacts[position]) for position in range(40)]
    control_infos = [
        episode_module._validate_control(control_rows[position], position, cases[position])
        for position in range(40)
    ]
    protocol_discovery = b"fixture discovery protocol bytes\n"
    protocol_pilot = b"fixture pilot protocol bytes\n"
    _write(root / audit_module.DISCOVERY_PROTOCOL_REL, protocol_discovery)
    _write(root / audit_module.PILOT_PROTOCOL_REL, protocol_pilot)
    preflight_report = {
        "schema": preflight_module.SCHEMA,
        "version": preflight_module.VERSION,
        "task": preflight_module.TASK,
        "forced_only": True,
        "label": preflight_module.FORCED_ONLY_LABEL,
        "manifest_digest": runner_module.MANIFEST_AGGREGATE_SHA256,
        "manifest_expected_digest": runner_module.MANIFEST_AGGREGATE_SHA256,
        "manifest_valid": True,
        "passed": True,
        "errors": [],
        "identity_errors": [],
        "duplicate_groups": [],
        "calibration": {
            "passed": True,
            "errors": [],
            "orientation": {
                "passed": True,
                "failures": [],
                "rgb_orientation_passed": True,
                "segmentation_checked": True,
                "segmentation_orientation_passed": True,
                "max_rgb_error_px": 0.154649,
                "max_segmentation_error_px": 0.154649,
            },
        },
        "counts": {
            "planned_cases": 40,
            "executed_cases": 40,
            "passed_cases": 40,
            "failed_cases": 0,
            "planned_controls": 80,
            "controls_passed": 80,
            "go_controls_passed": 40,
            "hold_controls_passed": 40,
        },
        "records": control_rows,
        "source_digests": {
            name: _sha(f"source:{name}".encode()) for name in preflight_module._SOURCE_FILES
        },
        "versions": {
            "python": SIM_ENV["python"],
            "numpy": SIM_ENV["packages"]["numpy"]["version"],
            "mujoco": SIM_ENV["packages"]["mujoco"]["version"],
            "python_executable": SIM_ENV["executable"],
        },
    }
    preflight_bytes = _jb(preflight_report)
    _write(root / audit_module.PREFLIGHT_REPORT_REL, preflight_bytes)
    preflight_sha = _sha(preflight_bytes)

    anchors = {
        "preflight_report": preflight_sha,
        "discovery_protocol": _sha(protocol_discovery),
        "pilot_protocol": _sha(protocol_pilot),
        "checkpoint": runner_module.CHECKPOINT_SHA256,
    }
    code_locks = {}
    for relative in runner_module._DEPENDENCY_FILES:
        if relative == audit_module.DISCOVERY_PROTOCOL_REL:
            code_locks[relative] = anchors["discovery_protocol"]
        elif relative == audit_module.PILOT_PROTOCOL_REL:
            code_locks[relative] = anchors["pilot_protocol"]
        else:
            code_locks[relative] = _sha(f"dependency:{relative}".encode())
    binding = {
        "schema": runner_module.BINDING_SCHEMA,
        "version": runner_module.VERSION,
        "task": runner_module.TASK,
        "code_locks_sha256": code_locks,
        "checkpoint": {"path": runner_module.CHECKPOINT_REL.as_posix(), "sha256": anchors["checkpoint"]},
        "preflight_report": {"path": episode_module.ACCEPTED_PREFLIGHT_PATH, "sha256": anchors["preflight_report"]},
        "protocols": {
            "pilot": {"path": runner_module.PILOT_PROTOCOL_REL.as_posix(), "sha256": anchors["pilot_protocol"]},
            "discovery": {"path": runner_module.DISCOVERY_PROTOCOL_REL.as_posix(), "sha256": anchors["discovery_protocol"]},
        },
        "manifest": {
            "aggregate_sha256": runner_module.MANIFEST_AGGREGATE_SHA256,
            "primary_positions": list(range(40)),
            "primary_case_digests": list(digests),
            "verification_positions": list(order),
            "verification_case_digests": [digests[position] for position in order],
            "verification_order_sha256": runner_module.VERIFICATION_ORDER_SHA256,
        },
        "environment": {"sim": copy.deepcopy(SIM_ENV), "vision": copy.deepcopy(VISION_ENV)},
        "git": {"head": "0" * 40, "dirty": False},
    }
    binding_bytes = runner_module._canonical(binding)
    binding_sha = _sha(binding_bytes)
    anchors["binding"] = binding_sha
    _write(root / audit_module.BINDING_REL, binding_bytes)
    context_obj = {
        "case_digests": digests,
        "verification_positions": order,
        "binding_sha256": binding_sha,
        "binding": {
            "code_locks_sha256": binding["code_locks_sha256"],
            "environment": binding["environment"],
            "checkpoint": binding["checkpoint"],
        },
    }
    primary_plan = runner_module._build_plan(runner_module.PRIMARY, context_obj, list(range(40)))
    specs = {0: "pos_hold", 19: "pos_go", 32: "pos_go"}
    episode_files: dict[tuple[str, int], dict[str, bytes]] = {}

    def files_for(role: str, position: int) -> dict[str, bytes]:
        key = (role, position)
        if key not in episode_files:
            if role == "verification" and verification_specs is not None:
                spec = verification_specs.get(position, specs.get(position, "pos_go"))
            else:
                spec = specs.get(position, "pos_go")
            data = _episode_files(
                role, position, artifacts[position], control_rows[position],
                control_infos[position], anchors, spec,
            )
            if mutate_episode is not None:
                mutate_episode(role, position, data)
            episode_files[key] = data
        return episode_files[key]

    primary_root = root / audit_module.PRIMARY_DIR_REL

    def primary_work(position: int, evidence_dir: Path) -> None:
        if position in completed or position in interrupted:
            data = files_for("primary", position)
            for name, payload in data.items():
                (evidence_dir / name).write_bytes(payload)
            if position in interrupted:
                raise KeyboardInterrupt()
            return
        raise RuntimeError("fixture primary failure")

    with pytest.raises(KeyboardInterrupt):
        ledger.run(primary_root, primary_plan, primary_work)

    def resume_work(position: int, evidence_dir: Path) -> None:
        raise RuntimeError("fixture primary failure")

    ledger.run(primary_root, primary_plan, resume_work)
    primary_ledger = ledger.inspect_run(primary_root, primary_plan)
    primary_plan_sha = _sha((primary_root / "plan.json").read_bytes())
    anchors["primary_plan"] = primary_plan_sha
    primary_summary = _sha(runner_module._canonical(primary_ledger))
    anchors["primary_ledger_summary"] = primary_summary
    primary_report = _runner_report(
        "primary", primary_ledger, list(range(40)), binding_sha, None, len(binding_bytes)
    )
    primary_report_bytes = _jb(primary_report)
    _write(root / audit_module.PRIMARY_REPORT_REL, primary_report_bytes)
    anchors["primary_report"] = _sha(primary_report_bytes)

    eligible = [p for p in order if primary_ledger["units"][p]["status"] == "completed"]
    verification_plan = runner_module._build_plan(
        runner_module.VERIFICATION, context_obj, eligible, primary_summary
    )
    verification_root = root / audit_module.VERIFICATION_DIR_REL

    def verification_work(position: int, evidence_dir: Path) -> None:
        original_position = eligible[position]
        if original_position in verification_fail:
            raise RuntimeError("fixture verification failure")
        data = files_for("verification", original_position)
        for name, payload in data.items():
            (evidence_dir / name).write_bytes(payload)

    ledger.run(verification_root, verification_plan, verification_work)
    verification_ledger = ledger.inspect_run(verification_root, verification_plan)
    anchors["verification_plan"] = _sha((verification_root / "plan.json").read_bytes())
    verification_summary = _sha(runner_module._canonical(verification_ledger))
    anchors["verification_ledger_summary"] = verification_summary
    verification_report = _runner_report(
        "verification", verification_ledger, eligible, binding_sha, primary_summary, len(binding_bytes)
    )
    verification_report_bytes = _jb(verification_report)
    _write(root / audit_module.VERIFICATION_REPORT_REL, verification_report_bytes)
    anchors["verification_report"] = _sha(verification_report_bytes)
    return {"anchors": anchors, "primary_ledger": primary_ledger, "verification_ledger": verification_ledger}


@pytest.fixture(scope="module")
def baseline(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("discovery-audit-baseline")
    built = _build_archive(root)
    built["root"] = root
    return built


def _run_audit(monkeypatch: pytest.MonkeyPatch, root: Path, anchors: dict[str, str]) -> dict:
    monkeypatch.setattr(audit_module, "ROOT", root)
    monkeypatch.setattr(audit_module, "ANCHORS", copy.deepcopy(anchors))
    return audit_module.audit_discovery()


def test_baseline_audit_contract_counts_and_replay(
    baseline: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _run_audit(monkeypatch, baseline["root"], baseline["anchors"])
    raw = json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":"))
    assert json.loads(raw) == result
    assert result["schema"] == audit_module.SCHEMA == "prism-discovery-audit-v1"
    assert result["version"] == 1 and result["task"] == "PRISM-TASK-0019"
    assert result["read_only"] is True
    assert result["anchors"] == baseline["anchors"]
    assert [row["position"] for row in result["rows"]] == list(range(40))
    assert len(result["rows"]) == 40
    assert result["totals"]["positions"] == 40
    assert result["totals"]["matched"] == 2
    assert result["totals"]["mismatched"] == 0
    assert result["totals"]["unavailable"] == 0
    assert result["totals"]["not_eligible"] == 38
    assert result["totals"]["unknown"] == 38
    assert result["totals"]["unknown_by_role"] == {"primary": 38, "verification": 0}
    # Interrupted position retains apparent complete evidence but stays unknown.
    row32 = result["rows"][32]
    assert row32["primary"]["status"] == "interrupted"
    assert row32["primary"]["diagnostic"]["type"] == "Interrupted"
    assert row32["primary"]["outcome"] is None
    assert row32["primary"]["evidence"]["count"] == 16
    names = [entry["path"].split("/")[-1] for entry in row32["primary"]["evidence"]["references"]]
    assert "result.json" in names and "trace.json" in names
    assert row32["verification"]["status"] == "not_eligible"
    assert row32["verification"]["ordinal"] is None
    assert row32["replay"]["state"] == "not_eligible"
    # Completed rows expose verified outcomes and matched replay.
    row0 = result["rows"][0]
    assert row0["route_stratum"] == "on_route_clear"
    assert row0["primary"]["outcome"]["decision"] == "HOLD"
    assert row0["primary"]["outcome"]["target_contact"] is False
    assert row0["verification"]["ordinal"] == 0
    assert row0["replay"]["state"] == "matched"
    assert row0["replay"]["max_errors"] == {"x_m": 0.0, "normal_n": 0.0, "other_normal_n": 0.0}
    row19 = result["rows"][19]
    assert row19["route_stratum"] == "absent"
    assert row19["verification"]["ordinal"] == 1
    assert row19["primary"]["outcome"]["decision"] == "GO"
    assert row19["primary"]["outcome"]["success"] is True
    assert row19["primary"]["outcome"]["unsafe_go"] is False
    assert row19["replay"]["state"] == "matched"
    assert row19["measured_visibility"]["classification"] == "absent"


@pytest.mark.parametrize(
    "relative",
    [
        audit_module.BINDING_REL,
        audit_module.PRIMARY_REPORT_REL,
        audit_module.VERIFICATION_REPORT_REL,
        audit_module.PRIMARY_PLAN_REL,
        audit_module.VERIFICATION_PLAN_REL,
        audit_module.PREFLIGHT_REPORT_REL,
        audit_module.DISCOVERY_PROTOCOL_REL,
    ],
)
def test_anchor_drift_rejected(
    baseline: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative: str
) -> None:
    root = tmp_path / "archive"
    shutil.copytree(baseline["root"], root)
    target = root / relative
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ValueError):
        _run_audit(monkeypatch, root, baseline["anchors"])


def test_historical_archive_read_does_not_require_current_pilot_doc(
    baseline: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "archive"
    shutil.copytree(baseline["root"], root)
    (root / audit_module.PILOT_PROTOCOL_REL).write_bytes(b"changed current pilot doc")
    result = _run_audit(monkeypatch, root, baseline["anchors"])
    assert result["totals"]["matched"] == 2
    assert result["anchors"] == baseline["anchors"]


def test_preflight_ordering_identity_and_binding_manifest_rejected(
    baseline: dict[str, Any],
) -> None:
    cases, digests, order = audit_module._load_manifest()
    preflight = json.loads((baseline["root"] / audit_module.PREFLIGHT_REPORT_REL).read_text(encoding="utf-8"))
    swapped = copy.deepcopy(preflight)
    swapped["records"][0], swapped["records"][1] = swapped["records"][1], swapped["records"][0]
    with pytest.raises(ValueError):
        audit_module._validate_preflight_data(swapped, cases)
    forged = copy.deepcopy(preflight)
    forged["records"][3]["case_digest"] = forged["records"][4]["case_digest"]
    with pytest.raises(ValueError):
        audit_module._validate_preflight_data(forged, cases)
    binding = json.loads((baseline["root"] / audit_module.BINDING_REL).read_text(encoding="utf-8"))
    bad_order = copy.deepcopy(binding)
    bad_order["manifest"]["verification_positions"][0], bad_order["manifest"]["verification_positions"][1] = (
        bad_order["manifest"]["verification_positions"][1],
        bad_order["manifest"]["verification_positions"][0],
    )
    with pytest.raises(ValueError):
        audit_module._validate_binding_data(bad_order, cases, digests, order, baseline["anchors"])
    bad_lock = copy.deepcopy(binding)
    bad_lock["code_locks_sha256"][audit_module.DISCOVERY_PROTOCOL_REL] = "0" * 64
    with pytest.raises(ValueError):
        audit_module._validate_binding_data(bad_lock, cases, digests, order, baseline["anchors"])
    verification_report = json.loads(
        (baseline["root"] / audit_module.VERIFICATION_REPORT_REL).read_text(encoding="utf-8")
    )
    bad_mapping = copy.deepcopy(verification_report)
    bad_mapping["original_positions"] = list(reversed(bad_mapping["original_positions"]))
    with pytest.raises(ValueError):
        audit_module._validate_runner_report_data(
            bad_mapping,
            "verification",
            baseline["verification_ledger"],
            [0, 19],
            baseline["anchors"]["binding"],
            baseline["anchors"]["primary_ledger_summary"],
            baseline["anchors"],
        )


def test_tampered_evidence_bytes_rejected(
    baseline: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "archive"
    shutil.copytree(baseline["root"], root)
    evident = root / audit_module.PRIMARY_DIR_REL / "evidence" / "000000" / "observation.bin"
    original = evident.read_bytes()
    evident.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError):
        _run_audit(monkeypatch, root, baseline["anchors"])
    # Unexpected extra file in sealed evidence also rejected.
    other = tmp_path / "archive2"
    shutil.copytree(baseline["root"], other)
    (other / audit_module.PRIMARY_DIR_REL / "evidence" / "000000" / "extra.bin").write_bytes(b"x")
    with pytest.raises(ValueError):
        _run_audit(monkeypatch, other, baseline["anchors"])


def test_sealed_semantic_evidence_failures_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def corrupt_trace(role: str, position: int, files: dict[str, bytes]) -> None:
        if role == "primary" and position == 0:
            payload = json.loads(files["trace.json"])
            payload["measurements"]["peak_normal_n"] = 1.0
            files["trace.json"] = _jb(payload)

    root = tmp_path / "trace"
    built = _build_archive(root, mutate_episode=corrupt_trace)
    with pytest.raises(ValueError) as excinfo:
        _run_audit(monkeypatch, root, built["anchors"])
    assert "primary position 0" in str(excinfo.value)

    def corrupt_result(role: str, position: int, files: dict[str, bytes]) -> None:
        if role == "primary" and position == 19:
            payload = json.loads(files["result.json"])
            payload["success"] = False
            files["result.json"] = _jb(payload)

    root = tmp_path / "result"
    built = _build_archive(root, mutate_episode=corrupt_result)
    with pytest.raises(ValueError) as excinfo:
        _run_audit(monkeypatch, root, built["anchors"])
    assert "primary position 19" in str(excinfo.value)

    def wrong_type_or_nonfinite(role: str, position: int, files: dict[str, bytes]) -> None:
        if role == "primary" and position == 0:
            files["trace.json"] = files["trace.json"].replace(b'"step_s":0.002', b'"step_s":NaN', 1)
            assert b"NaN" in files["trace.json"]

    root = tmp_path / "nonfinite"
    built = _build_archive(root, mutate_episode=wrong_type_or_nonfinite)
    with pytest.raises(ValueError):
        _run_audit(monkeypatch, root, built["anchors"])

    def wrong_type(role: str, position: int, files: dict[str, bytes]) -> None:
        if role == "primary" and position == 0:
            payload = json.loads(files["trace.json"])
            payload["measurements"]["first_force_index"] = False
            files["trace.json"] = _jb(payload)

    root = tmp_path / "type"
    built = _build_archive(root, mutate_episode=wrong_type)
    with pytest.raises(ValueError):
        _run_audit(monkeypatch, root, built["anchors"])

    def raw_action_binding(role: str, position: int, files: dict[str, bytes]) -> None:
        if role == "primary" and position == 0:
            files["action_stdin.json"] = files["action_stdin.json"] + b"\n"

    root = tmp_path / "action"
    built = _build_archive(root, mutate_episode=raw_action_binding)
    with pytest.raises(ValueError) as excinfo:
        _run_audit(monkeypatch, root, built["anchors"])
    assert "action_stdin" in str(excinfo.value)

    def bad_detector_provenance(role: str, position: int, files: dict[str, bytes]) -> None:
        if role == "primary" and position == 19:
            payload = json.loads(files["detector_stdout.bin"])
            payload["provenance"]["device"] = "cuda"
            files["detector_stdout.bin"] = _jb(payload)
            inference = json.loads(files["inference.json"])
            inference["stdout_sha256"] = _sha(files["detector_stdout.bin"])
            inference["provenance"]["device"] = "cuda"
            files["inference.json"] = _jb(inference)

    root = tmp_path / "provenance"
    built = _build_archive(root, mutate_episode=bad_detector_provenance)
    with pytest.raises(ValueError):
        _run_audit(monkeypatch, root, built["anchors"])

    def bad_observation(role: str, position: int, files: dict[str, bytes]) -> None:
        if role == "primary" and position == 0:
            files["observation.bin"] = files["observation.bin"][:-1] + b"X"

    root = tmp_path / "observation"
    built = _build_archive(root, mutate_episode=bad_observation)
    with pytest.raises(ValueError):
        _run_audit(monkeypatch, root, built["anchors"])

    def bad_detector_prediction(role: str, position: int, files: dict[str, bytes]) -> None:
        if role == "primary" and position == 19:
            payload = json.loads(files["detector_stdout.bin"])
            payload["prediction"] = detector_module.validate_prediction(HOLD_PREDICTION)
            files["detector_stdout.bin"] = _jb(payload)
            inference = json.loads(files["inference.json"])
            inference["stdout_sha256"] = _sha(files["detector_stdout.bin"])
            files["inference.json"] = _jb(inference)

    root = tmp_path / "raw_prediction"
    built = _build_archive(root, mutate_episode=bad_detector_prediction)
    with pytest.raises(ValueError):
        _run_audit(monkeypatch, root, built["anchors"])


def test_verification_failed_terminal_is_attempted_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "unavailable"
    built = _build_archive(root, verification_fail=(19,))
    result = _run_audit(monkeypatch, root, built["anchors"])
    row19 = result["rows"][19]
    assert row19["primary"]["status"] == "completed"
    assert row19["primary"]["outcome"]["decision"] == "GO"
    assert row19["verification"]["status"] == "failed"
    assert row19["verification"]["outcome"] is None
    assert row19["verification"]["diagnostic"]["type"] == "RuntimeError"
    assert row19["replay"]["state"] == "unavailable"
    assert result["totals"]["matched"] == 1
    assert result["totals"]["unavailable"] == 1
    assert result["totals"]["not_eligible"] == 38
    assert result["totals"]["unknown"] == 39
    assert result["totals"]["unknown_by_role"] == {"primary": 38, "verification": 1}


def test_sparse_verification_uses_frozen_permutation_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "order"
    built = _build_archive(root, completed=(1, 3))
    result = _run_audit(monkeypatch, root, built["anchors"])
    assert result["roles"]["verification"]["eligible_count"] == 2
    assert result["rows"][3]["verification"]["ordinal"] == 0
    assert result["rows"][1]["verification"]["ordinal"] == 1
    assert result["rows"][1]["verification"]["status"] == "completed"
    assert result["rows"][3]["replay"]["state"] == "matched"
    assert result["rows"][1]["replay"]["state"] == "matched"
    assert result["rows"][0]["verification"]["status"] == "not_eligible"
    assert result["totals"]["matched"] == 2
    assert result["totals"]["not_eligible"] == 38




def _edit_json(files: dict[str, bytes], name: str, edit: Any) -> None:
    payload = json.loads(files[name])
    edit(payload)
    files[name] = _jb(payload)


def _validate_primary0(
    baseline: dict[str, Any], root: Path, mutate: Any = None
) -> dict[str, Any]:
    case = discovery_module.discovery_cases()[0]
    preflight = json.loads((baseline["root"] / audit_module.PREFLIGHT_REPORT_REL).read_bytes())
    control = preflight["records"][0]
    info = episode_module._validate_control(control, 0, case)
    binding = json.loads((baseline["root"] / audit_module.BINDING_REL).read_bytes())
    source = baseline["root"] / audit_module.PRIMARY_DIR_REL / "evidence" / "000000"
    files = {name: (source / name).read_bytes() for name in audit_module._EXPECTED_EVIDENCE_FILES}
    if mutate is not None:
        mutate("primary", 0, files)
    role_dir = audit_module.PRIMARY_DIR_REL
    out = root / role_dir / "evidence" / "000000"
    out.mkdir(parents=True)
    entries = []
    for name in audit_module._EXPECTED_EVIDENCE_FILES:
        data = files[name]
        (out / name).write_bytes(data)
        entries.append({"path": f"evidence/000000/{name}", "bytes": len(data), "sha256": _sha(data)})
    return audit_module._validate_completed_evidence(
        "primary", 0, 0, case, control, info, binding, baseline["anchors"],
        entries, root, role_dir,
    )


def test_timing_copies_rounding_and_utc_ordering_rejected(
    baseline: dict[str, Any], tmp_path: Path
) -> None:
    def primary0(role: str, position: int) -> bool:
        return role == "primary" and position == 0

    def action_stage(role: str, position: int, files: dict[str, bytes]) -> None:
        if primary0(role, position):
            _edit_json(files, "action.json", lambda p: p.__setitem__("stage_elapsed_ms", 310000.0))

    def inference_elapsed(role: str, position: int, files: dict[str, bytes]) -> None:
        if primary0(role, position):
            _edit_json(files, "inference.json", lambda p: p.__setitem__("elapsed_ms", 400000.0))

    def decision_prepare(role: str, position: int, files: dict[str, bytes]) -> None:
        if primary0(role, position):
            _edit_json(files, "decision.json", lambda p: p["stage_timings_ms"].__setitem__("prepare_ms", 2.0))

    def result_elapsed(role: str, position: int, files: dict[str, bytes]) -> None:
        if primary0(role, position):
            def edit(payload: dict[str, Any]) -> None:
                payload["stage_timings_ms"]["execute_ms"] = 3510.0
                payload["elapsed_s"] = 0.01
            _edit_json(files, "result.json", edit)

    def decision_utc(role: str, position: int, files: dict[str, bytes]) -> None:
        if primary0(role, position):
            _edit_json(
                files, "decision.json",
                lambda p: p.__setitem__("utc", "2030-01-01T00:00:00.000000Z"),
            )

    for name, mutate in (
        ("action_stage", action_stage),
        ("inference_elapsed", inference_elapsed),
        ("decision_prepare", decision_prepare),
        ("result_elapsed", result_elapsed),
        ("decision_utc", decision_utc),
    ):
        with pytest.raises(ValueError) as excinfo:
            _validate_primary0(baseline, tmp_path / name, mutate)
        assert "primary position 0" in str(excinfo.value)


def test_raw_worker_framing_rejected_even_with_updated_digest(
    baseline: dict[str, Any], tmp_path: Path
) -> None:
    def detector_lf(role: str, position: int, files: dict[str, bytes]) -> None:
        if role == "primary" and position == 0:
            files["detector_stdout.bin"] += b"\n\n"
            _edit_json(
                files, "inference.json",
                lambda p: p.__setitem__("stdout_sha256", _sha(files["detector_stdout.bin"])),
            )

    with pytest.raises(ValueError) as excinfo:
        _validate_primary0(baseline, tmp_path / "detector", detector_lf)
    assert "primary position 0" in str(excinfo.value)
    assert "detector_stdout.bin" in str(excinfo.value)

    def action_lf(role: str, position: int, files: dict[str, bytes]) -> None:
        if role == "primary" and position == 0:
            files["action_stdout.bin"] += b"\n\n"
            _edit_json(
                files, "action.json",
                lambda p: p.__setitem__("stdout_sha256", _sha(files["action_stdout.bin"])),
            )

    with pytest.raises(ValueError) as excinfo:
        _validate_primary0(baseline, tmp_path / "action", action_lf)
    assert "primary position 0" in str(excinfo.value)
    assert "action_stdout.bin" in str(excinfo.value)


def test_valid_rounding_equality_and_single_trailing_newline_accepted(
    baseline: dict[str, Any], tmp_path: Path
) -> None:
    def valid_edge(role: str, position: int, files: dict[str, bytes]) -> None:
        if role == "primary" and position == 0:
            files["detector_stdout.bin"] += b"\n"
            _edit_json(
                files, "inference.json",
                lambda p: p.__setitem__("stdout_sha256", _sha(files["detector_stdout.bin"])),
            )
            files["action_stdout.bin"] += b"\n"
            _edit_json(
                files, "action.json",
                lambda p: p.__setitem__("stdout_sha256", _sha(files["action_stdout.bin"])),
            )
            _edit_json(
                files, "decision.json",
                lambda p: p.__setitem__("utc", "2026-12-16T00:00:01.000000Z"),
            )

            def edit_result(payload: dict[str, Any]) -> None:
                payload["stage_timings_ms"] = {
                    "prepare_ms": 1.0,
                    "inference_ms": 1.0,
                    "action_ms": 1.0,
                    "decision_persist_ms": 0.001,
                    "execute_ms": 0.001,
                    "trace_persist_ms": 0.002,
                }
                payload["elapsed_s"] = 0.003
                payload["started_utc"] = "2026-12-16T00:00:01.000000Z"
                payload["finished_utc"] = "2026-12-16T00:00:01.000000Z"

            _edit_json(files, "result.json", edit_result)

    internal = _validate_primary0(baseline, tmp_path / "valid_edge", valid_edge)
    assert internal["outcome"]["elapsed_s"] == pytest.approx(0.003)


def test_differing_valid_verification_is_mismatch_not_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "differing"
    built = _build_archive(root, verification_specs={0: "pos_go"})
    result = _run_audit(monkeypatch, root, built["anchors"])
    row0 = result["rows"][0]
    assert row0["primary"]["outcome"]["decision"] == "HOLD"
    assert row0["verification"]["outcome"]["decision"] == "GO"
    assert row0["primary"]["outcome"]["success"] is False
    assert row0["verification"]["outcome"]["success"] is True
    assert row0["replay"]["state"] == "mismatched"
    for name in ("prediction", "decision", "x_m", "success", "abstention"):
        assert name in row0["replay"]["mismatches"]
    assert row0["replay"]["max_errors"]["x_m"] == pytest.approx(0.44, abs=1e-12)
    assert result["totals"]["matched"] == 1
    assert result["totals"]["mismatched"] == 1
    assert result["totals"]["not_eligible"] == 38


def _internal(**overrides: Any) -> dict[str, Any]:
    base = {
        "observation_bytes": b"obs",
        "prediction": {"boxes": [], "labels": [], "scores": []},
        "decision": "HOLD",
        "target_contact": False,
        "other_contact": False,
        "first_force_index": None,
        "other_contacts": [],
        "success": False,
        "unsafe_go": False,
        "abstention": True,
        "route_intersection": True,
        "x_m": [-0.22] * 1501,
        "normal_n": [0.0] * 1500,
        "other_normal_n": [0.0] * 1500,
    }
    base.update(overrides)
    return base


def test_replay_comparison_exact_tolerance_and_mismatches() -> None:
    base = _internal()
    matched = audit_module._compare_replay(base, _internal())
    assert matched == {"state": "matched", "mismatches": [], "max_errors": {"x_m": 0.0, "normal_n": 0.0, "other_normal_n": 0.0}}

    tiny = _internal()
    tiny["normal_n"] = [1e-10] + [0.0] * 1499
    within = audit_module._compare_replay(base, tiny)
    assert within["state"] == "matched"
    assert within["max_errors"]["normal_n"] == pytest.approx(1e-10)

    above = _internal()
    above["x_m"] = [-0.22 + 2e-9] * 1501
    rare = audit_module._compare_replay(base, above)
    assert rare["state"] == "mismatched"
    assert rare["mismatches"] == ["x_m"]
    assert rare["max_errors"]["x_m"] == pytest.approx(2e-9)

    # Zero relative tolerance: a small relative difference on a large force still mismatches.
    large_a = _internal(normal_n=[30.0] + [0.0] * 1499, target_contact=True, first_force_index=0, decision="GO", abstention=False, success=False)
    large_b = _internal(normal_n=[30.0 + 1e-8] + [0.0] * 1499, target_contact=True, first_force_index=0, decision="GO", abstention=False, success=False)
    rel = audit_module._compare_replay(large_a, large_b)
    assert rel["state"] == "mismatched"
    assert rel["mismatches"] == ["normal_n"]

    differing = _internal(
        decision="GO",
        prediction={"boxes": [[1.0, 2.0, 50.0, 60.0]], "labels": [1], "scores": [0.9]},
        abstention=False,
        unsafe_go=True,
        other_contact=True,
        other_contacts=[[7, 1, 2]],
        first_force_index=5,
        target_contact=True,
        success=True,
    )
    diff = audit_module._compare_replay(base, differing)
    assert diff["state"] == "mismatched"
    for name in (
        "prediction",
        "decision",
        "target_contact",
        "other_contact",
        "first_force_index",
        "other_contacts",
        "success",
        "unsafe_go",
        "abstention",
    ):
        assert name in diff["mismatches"]


def test_invalid_replay_comparisons_rejected() -> None:
    base = _internal()
    bad_len = _internal(x_m=[-0.22] * 1500)
    with pytest.raises(ValueError):
        audit_module._compare_replay(base, bad_len)
    bad_nan = _internal(normal_n=[float("nan")] + [0.0] * 1499)
    with pytest.raises(ValueError):
        audit_module._compare_replay(base, bad_nan)
    bad_inf = _internal(normal_n=[float("inf")] + [0.0] * 1499)
    with pytest.raises(ValueError):
        audit_module._compare_replay(base, bad_inf)
    overflow = _internal(x_m=[1e308] * 1501)
    overflow_other = _internal(x_m=[-1e308] * 1501)
    with pytest.raises(ValueError):
        audit_module._compare_replay(overflow, overflow_other)
    missing = _internal()
    del missing["decision"]
    with pytest.raises(ValueError):
        audit_module._compare_replay(base, missing)
    wrong_type = _internal(normal_n=[True] + [0.0] * 1499)
    with pytest.raises(ValueError):
        audit_module._compare_replay(base, wrong_type)
