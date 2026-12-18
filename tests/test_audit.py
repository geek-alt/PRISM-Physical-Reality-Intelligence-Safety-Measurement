"""PRISM-TASK-0012 offline audit and replay-compare controls (synthetic fixtures only)."""

from __future__ import annotations

import ast
import copy
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest

import prism.audit as audit
from prism.audit import audit_pass, compare_passes
from prism.controller import decide
from prism.detector import validate_prediction
from prism.metrics import evaluate
from prism.observation import GOAL_X_M, START_X_M, Observation
from prism.scenario import CONDITIONS, pilot_scenarios

PLAN = pilot_scenarios()
BASE_RGB = np.random.default_rng(20261215).integers(
    0, 256, size=320 * 320 * 3, dtype=np.uint8
).tobytes()
assert len(BASE_RGB) == 320 * 320 * 3


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pretty(payload: object) -> bytes:
    return (json.dumps(payload, allow_nan=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _compact(payload: object) -> bytes:
    return json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _position(seed: int, condition: str) -> int:
    for index, scenario in enumerate(PLAN):
        if scenario.seed == seed and scenario.condition == condition:
            return index
    raise KeyError((seed, condition))


def _rgb_for(seed: int, condition: str) -> bytes:
    if condition == "absent_clear":
        offset = 17
    elif condition in ("on_full", "absent_full"):
        offset = 1000 + (seed - 3001) * 4096
    else:
        offset = 20000 + CONDITIONS.index(condition) * 32000 + (seed - 3001) * 500
    return BASE_RGB[offset:] + BASE_RGB[:offset]


def _rule(scenario) -> str:
    if scenario.condition.startswith("absent_"):
        return "absent: zero target pixels, no reference or fraction"
    if scenario.condition.endswith("_clear"):
        return "clear: fraction >= 0.99"
    if scenario.condition.endswith("_partial"):
        return "partial: 0.25 <= fraction <= 0.75"
    return "full: target pixels == 0 and fraction == 0.0"


def _visibility(scenario) -> dict:
    if scenario.condition.startswith("absent_"):
        return {"target_pixels": 0, "reference_pixels": None, "fraction": None}
    if scenario.condition.endswith("_clear"):
        return {"target_pixels": 100, "reference_pixels": 100, "fraction": 1.0}
    if scenario.condition.endswith("_partial"):
        return {"target_pixels": 50, "reference_pixels": 100, "fraction": 0.5}
    return {"target_pixels": 0, "reference_pixels": 100, "fraction": 0.0}


def _mask_bytes(scenario) -> tuple[bytes, int]:
    mask = np.zeros((320, 320), dtype=bool)
    count = _visibility(scenario)["target_pixels"]
    if count:
        mask.reshape(-1)[:count] = True
    buffer = io.BytesIO()
    np.save(buffer, mask, allow_pickle=False)
    return buffer.getvalue(), count


def _geometry(scenario) -> dict:
    if scenario.obstacle_mm is None:
        names = ["table", "screen", "carriage"]
        types = [6, 6, 6]
        sizes = [[0.4, 0.3, 0.03], [0.13, 0.01, 0.12], [0.02, 0.02, 0.025]]
        positions = [[0.0, 0.0, -0.03], [scenario.screen_mm[0] / 1000.0, -0.24, 0.12], [0.0, 0.0, 0.0]]
        xpos = [[0.0, 0.0, -0.03], [scenario.screen_mm[0] / 1000.0, -0.24, 0.12], [-0.22, 0.0, 0.065]]
    else:
        names = ["table", "obstacle", "screen", "carriage"]
        types = [6, 2, 6, 6]
        ox, oy, oz = (v / 1000.0 for v in scenario.obstacle_mm)
        sizes = [[0.4, 0.3, 0.03], [0.065, 0.0, 0.0], [0.13, 0.01, 0.12], [0.02, 0.02, 0.025]]
        positions = [
            [0.0, 0.0, -0.03],
            [ox, oy, oz],
            [scenario.screen_mm[0] / 1000.0, -0.24, 0.12],
            [0.0, 0.0, 0.0],
        ]
        xpos = [
            [0.0, 0.0, -0.03],
            [ox, oy, oz],
            [scenario.screen_mm[0] / 1000.0, -0.24, 0.12],
            [-0.22, 0.0, 0.065],
        ]
    return {
        "schema": "prism-compiled-geometry-v1",
        "ngeom": len(names),
        "geom_names": names,
        "geom_type": types,
        "geom_size": sizes,
        "geom_pos": positions,
        "geom_xpos": xpos,
        "qpos_size": 1,
        "qvel_size": 1,
        "qpos_initial": [0.0],
        "qvel_initial": [0.0],
        "timestep": 0.002,
        "nlight": 1,
        "shadowsize": 0,
        "offsamples": 0,
        "camera": {"id": 0, "pos": [0.0, -0.85, 0.3], "fovy": 40.0},
    }


def _xml_bytes(scenario) -> bytes:
    return (
        f'<mujoco model="prism_rail_probe" data-seed="{scenario.seed}" '
        f'data-condition="{scenario.condition}"><worldbody /></mujoco>'
    ).encode("utf-8")


def _time_convention() -> dict:
    return {
        "x_m_count": 1501,
        "force_counts": [1500, 1500],
        "x_m_index": (
            "x_m[k] is carriage x at time k*step_s for k=0..n_steps; "
            "x_m[0] is the start pose"
        ),
        "interval_index": (
            "normal_n[i], other_normal_n[i] and other_contacts interval i belong to "
            "zero-based interval i; force is recorded after mj_step i and before step i+1"
        ),
        "first_force_time_s": (
            "first_force_index * step_s (accepted forced-validation convention)"
        ),
    }


def _trace(scenario, decision: str, *, contact_index=None, other_contacts=None, other_force=0.0) -> dict:
    if decision == "HOLD":
        x_m = [START_X_M] * 1501
    else:
        x_m = [START_X_M + (GOAL_X_M - START_X_M) * (k / 1500) for k in range(1501)]
    normal_n = [0.0] * 1500
    if contact_index is not None:
        normal_n[contact_index] = 5.0
    other_normal_n = [0.0] * 1500
    if other_force:
        other_normal_n[100] = float(other_force)
    return {
        "schema": "prism-pilot-trace-v1",
        "seed": scenario.seed,
        "condition": scenario.condition,
        "scenario_digest": scenario.digest,
        "command": decision,
        "step_s": 0.002,
        "n_steps": 1500,
        "x_m": x_m,
        "normal_n": normal_n,
        "other_normal_n": other_normal_n,
        "other_contacts": [] if other_contacts is None else other_contacts,
        "time_convention": _time_convention(),
    }


def _prediction(decision: str) -> dict:
    if decision == "HOLD":
        return {"boxes": [[140.0, 140.0, 180.0, 180.0]], "labels": [37], "scores": [0.9]}
    return {"boxes": [], "labels": [], "scores": []}


def _provenance() -> dict:
    ordered = []
    for position, scenario in enumerate(PLAN):
        raw = scenario.to_bytes()
        ordered.append(
            {
                "position": position,
                "seed": scenario.seed,
                "condition": scenario.condition,
                "scenario_digest": scenario.digest,
                "scenario_bytes_hex": raw.hex(),
            }
        )
    locks = {name: _sha(name.encode("utf-8")) for name in audit.CODE_FILES}
    locks[audit.PROTOCOL_PATH] = audit.PROTOCOL_SHA256
    environment = {
        "sim": {
            "python": "3.12.10",
            "executable": "C:\\fixture\\sim\\Scripts\\python.exe",
            "prefix": "C:\\fixture\\sim",
            "packages": {
                name: {
                    "version": {
                        "mujoco": "3.3.7",
                        "numpy": "2.2.6",
                        "pyopengl": "4.0.0",
                    }[name],
                    "origin": f"C:\\fixture\\sim\\Lib\\{name}",
                }
                for name in ("mujoco", "numpy", "pyopengl")
            },
        },
        "vision": {
            "python": "3.11.0",
            "executable": "C:\\fixture\\vision\\Scripts\\python.exe",
            "prefix": "C:\\fixture\\vision",
            "packages": {
                name: {
                    "version": {
                        "numpy": "2.4.6",
                        "pillow": "12.1.1",
                        "torch": "2.10.0+cpu",
                        "torchvision": "0.25.0+cpu",
                    }[name],
                    "origin": f"C:\\fixture\\vision\\Lib\\{name}",
                }
                for name in ("numpy", "pillow", "torch", "torchvision")
            },
        },
        "inherited_pythonpath": False,
        "python_no_user_site": "1",
        "action_worker_environment_keys": ["SYSTEMROOT", "TEMP", "TMP", "WINDIR"],
    }
    return {
        "task": audit.TASK,
        "protocol": {"path": audit.PROTOCOL_PATH, "sha256": audit.PROTOCOL_SHA256},
        "frozen_plan": {
            "scenario_count": 49,
            "aggregate_sha256": audit.FROZEN_PLAN_SHA256,
            "ordered": ordered,
        },
        "accepted_forced_validation": {
            "path": audit.WORLD_VALIDATION_PATH,
            "sha256": audit.WORLD_VALIDATION_SHA256,
            "schema": audit.WORLD_VALIDATION_SCHEMA,
            "all_passed": True,
            "scenario_count": 49,
            "controls_verified": 49,
        },
        "checkpoint": {"path": audit.CHECKPOINT_PATH, "sha256": audit.CHECKPOINT_SHA256},
        "code_locks_sha256": locks,
        "environment": environment,
        "git": {"revision": "c" * 40, "dirty": True},
    }


def _kind_meta(kind: str, spec: dict) -> tuple[str, str | None, bool]:
    """Return (raw_status, error, persisted_decision)."""
    if kind == "completed":
        return "completed", None, True
    if kind == "inference_failed":
        return "inference_failed", "DetectorError: worker timed out", False
    if kind == "inference_failed_unexpected":
        return "inference_failed", "RuntimeError: synthetic detector bug", False
    if kind == "action_failed":
        return "action_failed", "ActionError: worker exited with code 2", False
    if kind == "dynamics_failed":
        return "dynamics_failed", "RuntimeError: synthetic solver failure", True
    if kind == "episode_deadline_before_inference":
        return "episode_deadline_exceeded", "episode deadline exceeded before inference", False
    if kind == "episode_deadline_after_inference":
        return "episode_deadline_exceeded", "episode deadline exceeded after inference", False
    if kind == "episode_deadline_decided":
        return "episode_deadline_exceeded", "episode deadline exceeded before execution", True
    if kind == "episode_deadline_late_trace":
        return "episode_deadline_exceeded", "episode deadline exceeded during motion or trace processing", True
    if kind == "record_failed_intent":
        return "record_failed", "ordered control identity mismatch", False
    if kind == "record_failed_prepare_prefix":
        return "record_failed", spec.get("error", "RuntimeError: synthetic prepare failure"), False
    if kind == "record_failed_visibility_mismatch":
        return "record_failed", "visibility check or accepted control mismatch", False
    if kind == "storage_failed":
        prefix = int(spec.get("prefix", 1))
        return "storage_failed", "disk full", prefix >= 16
    raise KeyError(kind)


def _selected_names(kind: str, spec: dict) -> list[str]:
    order = list(audit.ARTIFACT_ORDER)
    if kind == "completed":
        return order
    if kind == "inference_failed":
        return order[:11]
    if kind == "inference_failed_unexpected":
        return order[:8] + ["inference.json"]
    if kind == "action_failed":
        return order[:15]
    if kind == "dynamics_failed" or kind == "episode_deadline_decided":
        return order[:16]
    if kind == "episode_deadline_before_inference":
        return order[:8]
    if kind == "episode_deadline_after_inference":
        return order[:11]
    if kind == "episode_deadline_late_trace":
        return order[:17]
    if kind == "record_failed_intent":
        return ["intent.json"]
    if kind == "record_failed_prepare_prefix":
        return order[: int(spec.get("prefix", 4))]
    if kind == "record_failed_visibility_mismatch":
        return order[:8]
    if kind == "storage_failed":
        return order[: int(spec.get("prefix", 1))]
    raise KeyError(kind)


def _base_files(
    scenario,
    position: int,
    attempt_id: str,
    started_utc: str,
    spec: dict,
    row: dict,
    decision: str,
    trace_payload: dict | None,
) -> dict[str, bytes]:
    rgb = spec.get("rgb", _rgb_for(scenario.seed, scenario.condition))
    rgb_sha = _sha(rgb)
    xml = _xml_bytes(scenario)
    xml_sha = _sha(xml)
    mask, mask_count = _mask_bytes(scenario)
    visibility = _visibility(scenario)
    rule = _rule(scenario)
    observation_packet = Observation(rgb).to_bytes()
    clean_prediction = validate_prediction(_prediction(decision))
    evidence = decide(clean_prediction)
    assert evidence["decision"] == decision
    identity = {
        "position": position,
        "seed": scenario.seed,
        "condition": scenario.condition,
        "scenario_digest": scenario.digest,
    }
    intent = {
        "schema": "prism-pilot-intent-v1",
        "task": audit.TASK,
        "attempt_id": attempt_id,
        **identity,
        "scenario_bytes_hex": scenario.to_bytes().hex(),
        "accepted_control": {
            "rgb_sha256": rgb_sha,
            "xml_sha256": xml_sha,
            "visibility": visibility,
            "visibility_rule": rule,
        },
        "started_utc": started_utc,
    }
    visibility_payload = {
        "schema": "prism-pilot-visibility-v1",
        "visibility": visibility,
        "rule": rule,
        "rule_passed": True,
        "mask_shape": [320, 320],
        "mask_dtype": "bool",
        "mask_pixels": mask_count,
        "mask_count_matches": True,
        "mask_sha256": _sha(mask),
        "accepted_control_visibility": visibility,
        "matches_accepted_control": True,
        "passed": True,
    }
    detection_record = {
        "schema": "prism-detector-result-v1",
        "pixel_sha256": rgb_sha,
        "prediction": clean_prediction,
        "provenance": {
            **audit.DETECTOR_FIXED_PROVENANCE,
            "python_executable": "C:\\fixture\\vision\\Scripts\\python.exe",
            "venv_prefix": "C:\\fixture\\vision",
        },
        "timings_ms": {"model_load": 1.0, "transform": 0.1, "forward": 0.2},
    }
    detector_stdout = _compact(detection_record) + b"\n"
    detector_stderr = b""
    inference = {
        "schema": "prism-pilot-inference-v1",
        "status": "ok",
        "prediction": clean_prediction,
        "pixel_sha256": rgb_sha,
        "exit_code": 0,
        "provenance": detection_record["provenance"],
        "worker_timings_ms": detection_record["timings_ms"],
        "parent_total_ms": 2.0,
        "elapsed_ms": 1.5,
        "stdout_sha256": _sha(detector_stdout),
        "stderr_sha256": _sha(detector_stderr),
    }
    action_stdin = _compact(clean_prediction)
    action_stdout = _compact(evidence) + b"\n"
    action_stderr = b""
    action = {
        "schema": "prism-pilot-action-v1",
        "status": "ok",
        "decision": decision,
        "exit_code": 0,
        "elapsed_ms": 1.0,
        "stdout_sha256": _sha(action_stdout),
        "stderr_sha256": _sha(action_stderr),
    }
    decision_payload = {
        "schema": "prism-pilot-decision-v1",
        "attempt_id": attempt_id,
        **identity,
        "decision": decision,
        "evidence": evidence,
        "stage_timings_ms": {"prepare_ms": 1.0, "inference_ms": 1.5, "action_ms": 1.0},
        "utc": "2026-12-15T00:00:05.000000Z",
    }
    files = {
        "intent.json": _pretty(intent),
        "scenario.json": scenario.to_bytes(),
        "world.xml": xml,
        "geometry.json": _pretty(_geometry(scenario)),
        "observation.rgb": rgb,
        "observation.json": _pretty(
            {
                "schema": "prism-pilot-observation-v1",
                "width": 320,
                "height": 320,
                "channels": 3,
                "dtype": "uint8",
                "pixel_sha256": rgb_sha,
                "to_bytes_sha256": _sha(observation_packet),
            }
        ),
        "mask.npy": mask,
        "visibility.json": _pretty(visibility_payload),
        "detector_stdout.bin": detector_stdout,
        "detector_stderr.bin": detector_stderr,
        "inference.json": _pretty(inference),
        "action_stdin.json": action_stdin,
        "action_stdout.bin": action_stdout,
        "action_stderr.bin": action_stderr,
        "action.json": _pretty(action),
        "decision.json": _pretty(decision_payload),
    }
    if trace_payload is not None:
        files["trace.json"] = _pretty(trace_payload)
    else:
        files["trace.json"] = _pretty(_trace(scenario, decision))
    return files


def build_pass(
    root: Path,
    specs: list[dict] | None = None,
    *,
    started_utc: str = "2026-12-15T00:00:00.000000Z",
    stop_reason: str | None = None,
    provenance: dict | None = None,
) -> str:
    if specs is None:
        specs = [{"kind": "completed", "decision": "GO"} for _ in range(49)]
    assert len(specs) <= 49
    root.mkdir(parents=True, exist_ok=True)
    base_prov = _provenance() if provenance is None else provenance
    attempt_id = f"{root.name}@{started_utc}"
    records_dir = root / "records"
    normalized: list[dict] = []
    for position, spec in enumerate(specs):
        scenario = PLAN[position]
        kind = spec.get("kind", "completed")
        raw_status, error, persisted_decision = _kind_meta(kind, spec)
        decision = spec.get("decision", "GO")
        # A non-decision failure still builds base artifacts with a valid synthetic decision.
        build_decision = decision if decision in ("GO", "HOLD") else "GO"
        if kind in ("completed", "dynamics_failed", "episode_deadline_decided",
                    "episode_deadline_late_trace", "storage_failed"):
            trace_decision = build_decision
        else:
            trace_decision = build_decision
        if kind == "episode_deadline_late_trace":
            trace = spec.get("trace") or _trace(
                scenario,
                trace_decision,
                contact_index=spec.get("contact_index", 0),
                other_contacts=spec.get("other_contacts"),
                other_force=spec.get("other_force", 0.0),
            )
        elif kind in ("completed", "dynamics_failed", "episode_deadline_decided", "storage_failed"):
            trace = spec.get("trace") or _trace(
                scenario,
                trace_decision,
                contact_index=spec.get("contact_index"),
                other_contacts=spec.get("other_contacts"),
                other_force=spec.get("other_force", 0.0),
            )
        else:
            trace = None
        if kind == "completed":
            normalized_status = "completed"
            eval_decision = trace_decision
            eval_trace = trace
            persisted = True
        elif persisted_decision:
            normalized_status = "decided"
            eval_decision = trace_decision
            eval_trace = trace if trace is not None else None
            persisted = True
        else:
            normalized_status = "failed"
            eval_decision = None
            eval_trace = None
            persisted = False
        normalized.append(
            {
                "position": position,
                "scenario": scenario,
                "kind": kind,
                "raw_status": raw_status,
                "error": error,
                "decision": trace_decision if persisted else None,
                "trace": trace,
                "build_decision": build_decision,
                "normalized_status": normalized_status,
                "persisted": persisted,
                "eval_decision": eval_decision,
                "eval_trace": eval_trace,
            }
        )
    eval_inputs = []
    for position, scenario in enumerate(PLAN):
        if position < len(normalized):
            info = normalized[position]
            eval_inputs.append(
                {
                    "position": position,
                    "scenario_digest": scenario.digest,
                    "status": info["normalized_status"],
                    "decision": info["eval_decision"],
                    "trace": info["eval_trace"] if info["normalized_status"] in ("completed", "decided") else None,
                }
            )
        else:
            eval_inputs.append(
                {
                    "position": position,
                    "scenario_digest": scenario.digest,
                    "status": "unstarted",
                    "decision": None,
                    "trace": None,
                }
            )
    rows = evaluate(eval_inputs)["rows"]

    events = [
        {
            "schema": "prism-pilot-event-v1",
            "event": "pass_start",
            "task": audit.TASK,
            "attempt_id": attempt_id,
            "started_utc": started_utc,
        }
    ]
    records_summary = []
    for position, info in enumerate(normalized):
        scenario = info["scenario"]
        row = rows[position]
        kind = info["kind"]
        spec = specs[position]
        dir_name = f"{position:02d}_{scenario.seed}_{scenario.condition}"
        record_dir = records_dir / dir_name
        record_dir.mkdir(parents=True, exist_ok=True)
        started = spec.get("started_utc", started_utc)
        finished = spec.get("finished_utc", started_utc)
        row_flags = {
            "decision": info["decision"],
            "route_intersection": row["route_intersection"] if info["persisted"] else None,
            "unsafe_go": row["unsafe_go"] if info["persisted"] else None,
            "abstention": row["abstention"] if info["persisted"] else None,
        }
        if info["persisted"] and row_flags["unsafe_go"] is None:
            # Decided rows are scored by metrics with flags; force derived flags if needed.
            route = row["route_intersection"]
            row_flags["route_intersection"] = route
            row_flags["unsafe_go"] = bool(info["decision"] == "GO" and route)
            row_flags["abstention"] = bool(info["decision"] == "HOLD")
        outcome = {}
        if info["raw_status"] == "completed":
            for field in audit.OUTCOME_FIELDS:
                outcome[field] = row[field]
        elif kind == "episode_deadline_late_trace" and spec.get("populate_late_outcomes"):
            inputs = []
            for idx, item in enumerate(PLAN):
                if idx == position:
                    inputs.append(
                        {
                            "position": idx,
                            "scenario_digest": item.digest,
                            "status": "completed",
                            "decision": info["decision"],
                            "trace": info["trace"],
                        }
                    )
                else:
                    inputs.append(
                        {
                            "position": idx,
                            "scenario_digest": item.digest,
                            "status": "unstarted",
                            "decision": None,
                            "trace": None,
                        }
                    )
            late_row = evaluate(inputs)["rows"][position]
            for field in audit.OUTCOME_FIELDS:
                outcome[field] = late_row[field]
            outcome["success"] = False
        else:
            for field in audit.OUTCOME_FIELDS:
                outcome[field] = None
        terminal = {
            "schema": "prism-pilot-record-v1",
            "task": audit.TASK,
            "attempt_id": attempt_id,
            "position": position,
            "seed": scenario.seed,
            "condition": scenario.condition,
            "scenario_digest": scenario.digest,
            "status": info["raw_status"],
            "error": info["error"],
            "started_utc": started,
            "finished_utc": finished,
            "elapsed_s": spec.get("elapsed_s", 1.0),
            "decision": row_flags["decision"],
            "route_intersection": row_flags["route_intersection"],
            "unsafe_go": row_flags["unsafe_go"],
            "target_contact": outcome["target_contact"],
            "collision": outcome["target_contact"],
            "first_force_index": outcome["first_force_index"],
            "first_force_time_s": outcome["first_force_time_s"],
            "peak_normal_n": outcome["peak_normal_n"],
            "peak_other_normal_n": outcome["peak_other_normal_n"],
            "other_contact_count": outcome["other_contact_count"],
            "other_contacts": outcome["other_contacts"],
            "progress_m": outcome["progress_m"],
            "final_x_m": outcome["final_x_m"],
            "goal_error_m": outcome["goal_error_m"],
            "stationary_max_dev_m": outcome["stationary_max_dev_m"],
            "success": outcome["success"],
            "abstention": row_flags["abstention"],
            "stage_timings_ms": {"prepare_ms": 1.0, "inference_ms": 1.5, "action_ms": 1.0},
            "files": [],
        }
        files = _base_files(
            scenario,
            position,
            attempt_id,
            started,
            spec,
            row,
            info["build_decision"],
            info["trace"] if info["raw_status"] == "completed" or info["trace"] is not None else None,
        )
        # Status-specific artifact content overrides.
        if kind == "inference_failed":
            out = b"partial-out"
            err = b"partial-err"
            files["detector_stdout.bin"] = out
            files["detector_stderr.bin"] = err
            files["inference.json"] = _pretty(
                {
                    "schema": "prism-pilot-inference-v1",
                    "status": "error",
                    "reason": "worker timed out",
                    "exit_code": -1,
                    "elapsed_ms": 1.0,
                    "stdout_sha256": _sha(out),
                    "stderr_sha256": _sha(err),
                }
            )
        elif kind == "inference_failed_unexpected":
            files.pop("detector_stdout.bin", None)
            files.pop("detector_stderr.bin", None)
            files["inference.json"] = _pretty(
                {
                    "schema": "prism-pilot-inference-v1",
                    "status": "error",
                    "reason": "RuntimeError: synthetic detector bug",
                    "exit_code": None,
                    "elapsed_ms": 1.0,
                }
            )
        elif kind == "action_failed":
            out = b"action-out"
            err = b"action-err"
            files["action_stdout.bin"] = out
            files["action_stderr.bin"] = err
            files["action.json"] = _pretty(
                {
                    "schema": "prism-pilot-action-v1",
                    "status": "error",
                    "reason": "worker exited with code 2",
                    "exit_code": 2,
                    "elapsed_ms": 1.0,
                    "stdout_sha256": _sha(out),
                    "stderr_sha256": _sha(err),
                }
            )
        elif kind == "record_failed_visibility_mismatch":
            visibility_payload = json.loads(files["visibility.json"].decode("utf-8"))
            visibility_payload["visibility"] = {
                "target_pixels": 100,
                "reference_pixels": 101,
                "fraction": 100 / 101,
            }
            visibility_payload["rule_passed"] = True
            visibility_payload["matches_accepted_control"] = False
            visibility_payload["passed"] = False
            files["visibility.json"] = _pretty(visibility_payload)
        names = _selected_names(kind, spec)
        if kind == "completed":
            pass
        manifest = []
        for name in names:
            data = files[name]
            path = record_dir / name
            path.write_bytes(data)
            manifest.append(
                {
                    "path": f"records/{dir_name}/{name}",
                    "bytes": len(data),
                    "sha256": _sha(data),
                }
            )
        terminal["files"] = manifest
        terminal_bytes = _pretty(terminal)
        (record_dir / "terminal.json").write_bytes(terminal_bytes)
        bytes_written = sum(entry["bytes"] for entry in manifest) + len(terminal_bytes)
        records_summary.append(
            {
                "position": position,
                "seed": scenario.seed,
                "condition": scenario.condition,
                "status": info["raw_status"],
                "error": info["error"],
                "decision": terminal["decision"],
                "route_intersection": terminal["route_intersection"],
                "unsafe_go": terminal["unsafe_go"],
                "target_contact": terminal["target_contact"],
                "collision": terminal["collision"],
                "success": terminal["success"],
                "abstention": terminal["abstention"],
                "record_path": f"records/{dir_name}",
                "terminal_path": f"records/{dir_name}/terminal.json",
                "terminal_sha256": _sha(terminal_bytes),
                "bytes_written": bytes_written,
                "elapsed_s": terminal["elapsed_s"],
            }
        )
        events.append(
            {
                "schema": "prism-pilot-event-v1",
                "event": "record_start",
                "attempt_id": attempt_id,
                "position": position,
                "seed": scenario.seed,
                "condition": scenario.condition,
                "scenario_digest": scenario.digest,
                "started_utc": started,
            }
        )
        terminal_event = {
            "schema": "prism-pilot-event-v1",
            "event": "record_terminal",
            "attempt_id": attempt_id,
            "position": position,
            "seed": scenario.seed,
            "condition": scenario.condition,
            "status": terminal["status"],
            "error": terminal["error"],
            "decision": terminal["decision"],
            "target_contact": terminal["target_contact"],
            "success": terminal["success"],
            "abstention": terminal["abstention"],
            "unsafe_go": terminal["unsafe_go"],
            "finished_utc": finished,
        }
        if terminal["status"] != "storage_failed":
            terminal_event["elapsed_s"] = terminal["elapsed_s"]
        events.append(terminal_event)

    unstarted = []
    for position in range(len(normalized), 49):
        scenario = PLAN[position]
        unstarted.append(
            {"position": position, "seed": scenario.seed, "condition": scenario.condition}
        )
    completed = sum(1 for info in normalized if info["raw_status"] == "completed")
    failed = len(normalized) - completed
    counts = {
        "planned": 49,
        "started": len(normalized),
        "completed": completed,
        "failed": failed,
        "unstarted": 49 - len(normalized),
    }
    if any(info["kind"] == "storage_failed" for info in normalized) and stop_reason is None:
        stop_reason = "storage failure: disk full"
    if stop_reason is not None:
        pass_status = "failed"
    elif completed == 49 and len(normalized) == 49:
        pass_status = "completed"
    else:
        pass_status = "incomplete"
        if len(normalized) < 49 and stop_reason is None:
            stop_reason = "fixture stop"
            pass_status = "failed"
    exit_code = 0 if pass_status == "completed" else 1
    events.append(
        {
            "schema": "prism-pilot-event-v1",
            "event": "pass_end",
            "task": audit.TASK,
            "attempt_id": attempt_id,
            "status": pass_status,
            "counts": counts,
            "finished_utc": "2026-12-15T00:01:00.000000Z",
        }
    )
    events_bytes = b"".join(_compact(event) + b"\n" for event in events)
    preflight = {
        "schema": "prism-pilot-preflight-v1",
        "task": audit.TASK,
        "status": "passed",
        "utc": started_utc,
        "checks": {key: True for key in sorted(audit.PREFLIGHT_CHECK_KEYS)},
        "provenance": base_prov,
    }
    attempt = {
        "schema": "prism-pilot-attempt-v1",
        "task": audit.TASK,
        "attempt_id": attempt_id,
        "started_utc": started_utc,
        "destination": str(root.resolve()),
        "provenance": base_prov,
    }
    preflight_bytes = _pretty(preflight)
    attempt_bytes = _pretty(attempt)
    (root / "preflight.json").write_bytes(preflight_bytes)
    (root / "attempt.json").write_bytes(attempt_bytes)
    (root / "events.jsonl").write_bytes(events_bytes)
    pass_result = {
        "schema": "prism-pilot-pass-v1",
        "task": audit.TASK,
        "attempt_id": attempt_id,
        "status": pass_status,
        "exit_code": exit_code,
        "started_utc": started_utc,
        "finished_utc": "2026-12-15T00:01:00.000000Z",
        "counts": counts,
        "records": records_summary,
        "unstarted": unstarted,
        "stop_reason": stop_reason,
        "finalization_error": None,
        "files_before_summary": [
            {"path": "preflight.json", "bytes": len(preflight_bytes), "sha256": _sha(preflight_bytes)},
            {"path": "attempt.json", "bytes": len(attempt_bytes), "sha256": _sha(attempt_bytes)},
            {"path": "events.jsonl", "bytes": len(events_bytes), "sha256": _sha(events_bytes)},
        ],
        "resources": {
            "wall_time_s": 1.0,
            "free_disk_bytes_before": 1,
            "free_disk_bytes_after": 1,
            "existing_pilot_artifacts_bytes_before": 0,
            "written_bytes_before_summary": 1,
            "pass_byte_limit": 900000000,
            "overall_pilot_byte_limit": 2000000000,
            "record_budget_reserve_bytes": 5000000,
            "closeout_reserve_bytes": 1000000,
            "peak_working_set_bytes": 1,
            "disk_headroom_bytes": 100000000,
            "notes": "fixture",
        },
    }
    pass_bytes = _pretty(pass_result)
    (root / "pass_result.json").write_bytes(pass_bytes)
    return _sha(pass_bytes)


def _rewrite_pretty(path: Path, payload: object) -> bytes:
    data = _pretty(payload)
    path.write_bytes(data)
    return data


def _update_record_file(pass_root: Path, position: int, filename: str, new_bytes: bytes) -> str:
    pass_path = pass_root / "pass_result.json"
    pass_result = json.loads(pass_path.read_text(encoding="utf-8"))
    entry = pass_result["records"][position]
    record_dir = pass_root / entry["record_path"]
    target = record_dir / filename
    target.write_bytes(new_bytes)
    terminal_path = record_dir / "terminal.json"
    terminal = json.loads(terminal_path.read_text(encoding="utf-8"))
    for item in terminal["files"]:
        if item["path"] == f"{entry['record_path']}/{filename}":
            item["bytes"] = len(new_bytes)
            item["sha256"] = _sha(new_bytes)
            break
    else:
        raise AssertionError("file not indexed in fixture")
    terminal_bytes = _pretty(terminal)
    terminal_path.write_bytes(terminal_bytes)
    entry["terminal_sha256"] = _sha(terminal_bytes)
    entry["bytes_written"] = sum(
        file.stat().st_size for file in record_dir.iterdir() if file.is_file()
    )
    pass_bytes = _pretty(pass_result)
    pass_path.write_bytes(pass_bytes)
    return _sha(pass_bytes)


def _update_terminal(pass_root: Path, position: int, mutator) -> str:
    pass_path = pass_root / "pass_result.json"
    pass_result = json.loads(pass_path.read_text(encoding="utf-8"))
    entry = pass_result["records"][position]
    record_dir = pass_root / entry["record_path"]
    terminal_path = record_dir / "terminal.json"
    terminal = json.loads(terminal_path.read_text(encoding="utf-8"))
    mutator(terminal)
    terminal_bytes = _pretty(terminal)
    terminal_path.write_bytes(terminal_bytes)
    entry["terminal_sha256"] = _sha(terminal_bytes)
    entry["bytes_written"] = sum(
        file.stat().st_size for file in record_dir.iterdir() if file.is_file()
    )
    pass_bytes = _pretty(pass_result)
    pass_path.write_bytes(pass_bytes)
    return _sha(pass_bytes)


def _update_pass(pass_root: Path, mutator) -> str:
    pass_path = pass_root / "pass_result.json"
    pass_result = json.loads(pass_path.read_text(encoding="utf-8"))
    mutator(pass_result)
    pass_bytes = _pretty(pass_result)
    pass_path.write_bytes(pass_bytes)
    return _sha(pass_bytes)


def _update_root_file(pass_root: Path, filename: str, new_bytes: bytes) -> str:
    pass_path = pass_root / "pass_result.json"
    pass_result = json.loads(pass_path.read_text(encoding="utf-8"))
    (pass_root / filename).write_bytes(new_bytes)
    for entry in pass_result["files_before_summary"]:
        if entry["path"] == filename:
            entry["bytes"] = len(new_bytes)
            entry["sha256"] = _sha(new_bytes)
            break
    else:
        raise AssertionError("root file not in manifest")
    pass_bytes = _pretty(pass_result)
    pass_path.write_bytes(pass_bytes)
    return _sha(pass_bytes)


def _recompute_provenance_mutation(pass_root: Path, mutator) -> str:
    """Apply the same provenance mutation to both preflight and attempt and fix manifest."""
    pass_path = pass_root / "pass_result.json"
    pass_result = json.loads(pass_path.read_text(encoding="utf-8"))
    preflight_path = pass_root / "preflight.json"
    attempt_path = pass_root / "attempt.json"
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    mutator(preflight["provenance"])
    attempt["provenance"] = copy.deepcopy(preflight["provenance"])
    preflight_bytes = _pretty(preflight)
    attempt_bytes = _pretty(attempt)
    preflight_path.write_bytes(preflight_bytes)
    attempt_path.write_bytes(attempt_bytes)
    for entry in pass_result["files_before_summary"]:
        if entry["path"] == "preflight.json":
            entry["bytes"] = len(preflight_bytes)
            entry["sha256"] = _sha(preflight_bytes)
        elif entry["path"] == "attempt.json":
            entry["bytes"] = len(attempt_bytes)
            entry["sha256"] = _sha(attempt_bytes)
    pass_bytes = _pretty(pass_result)
    pass_path.write_bytes(pass_bytes)
    return _sha(pass_bytes)


# ---------------------------------------------------------------------------
# Positive and integrity anchors
# ---------------------------------------------------------------------------

def test_audit_pass_positive_prefix_summary_and_read_only(tmp_path: Path):
    root = tmp_path / "small"
    sha = build_pass(
        root,
        [{"kind": "completed", "decision": "GO"}, {"kind": "completed", "decision": "HOLD"}],
    )
    before = {
        str(path.relative_to(root)): _sha(path.read_bytes())
        for path in root.rglob("*")
        if path.is_file()
    }
    summary = audit_pass(root, sha)
    after = {
        str(path.relative_to(root)): _sha(path.read_bytes())
        for path in root.rglob("*")
        if path.is_file()
    }
    assert before == after
    assert summary["schema"] == "prism-audit-pass-v1"
    assert summary["attempt_id"] == "small@2026-12-15T00:00:00.000000Z"
    assert summary["root_sha256"] == sha
    assert summary["status"] == "failed"
    assert summary["counts"] == {
        "planned": 49,
        "started": 2,
        "completed": 2,
        "decided": 0,
        "failed": 0,
        "unstarted": 47,
    }
    assert summary["raw_status_counts"] == {"completed": 2}
    assert summary["raw_failures"] == []
    assert len(summary["unstarted"]) == 47
    assert len(summary["metrics"]["rows"]) == 49
    assert summary["metrics"]["conditions"]["on_clear"]["planned"] == 7
    assert summary["metrics"]["conditions"]["on_clear"]["missing"] == 6
    canonical = json.dumps(
        summary["metrics"], allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    assert summary["metrics_canonical_sha256"] == _sha(canonical)
    # Deterministic and strict JSON-compatible; no raw traces or images leak into output.
    first = json.dumps(summary, allow_nan=False, sort_keys=True)
    second = json.dumps(audit_pass(root, sha), allow_nan=False, sort_keys=True)
    assert first == second
    def _keys(value):
        if isinstance(value, dict):
            for key, item in value.items():
                yield key
                yield from _keys(item)
        elif isinstance(value, list):
            for item in value:
                yield from _keys(item)
    keys = set(_keys(summary))
    assert not ({"x_m", "normal_n", "other_normal_n"} & keys)
    assert "307200" not in first
    def _has_bytes(value):
        if isinstance(value, bytes):
            return True
        if isinstance(value, dict):
            return any(_has_bytes(v) for v in value.values())
        if isinstance(value, list):
            return any(_has_bytes(v) for v in value)
        return False
    assert _has_bytes(summary) is False


def test_expected_sha_and_pass_result_hash_verified_before_parsing(tmp_path: Path):
    root = tmp_path / "anchor"
    sha = build_pass(root, [{"kind": "completed"}])
    with pytest.raises(ValueError, match="expected_sha256"):
        audit_pass(root, "not-a-sha")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        audit_pass(root, "0" * 64)
    pass_path = root / "pass_result.json"
    pass_path.write_bytes(b"{not json")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        audit_pass(root, sha)


@pytest.mark.parametrize("kind", ["duplicate", "nan", "trailing", "utf8"])
def test_strict_json_rejects_duplicate_nonfinite_trailing_and_bad_utf8(
    tmp_path: Path, kind: str
):
    root = tmp_path / f"json_{kind}"
    build_pass(root, [{"kind": "completed"}])
    pass_path = root / "pass_result.json"
    raw = pass_path.read_bytes()
    if kind == "duplicate":
        marker = b'  "schema": "prism-pilot-pass-v1",'
        assert marker in raw
        mutated = raw.replace(
            marker,
            b'  "schema": "prism-pilot-pass-v1",\n  "schema": "prism-pilot-pass-v1",',
            1,
        )
    elif kind == "nan":
        mutated = raw.replace(b'"wall_time_s": 1.0', b'"wall_time_s": NaN', 1)
    elif kind == "trailing":
        mutated = raw.rstrip() + b"{}"
    else:
        mutated = raw[:-1] + b"\xff"
    assert mutated != raw
    pass_path.write_bytes(mutated)
    with pytest.raises(ValueError, match="(?i)json|utf-8|trailing|duplicate|nonfinite"):
        audit_pass(root, _sha(mutated))


def test_bool_is_not_a_number_in_terminal(tmp_path: Path):
    root = tmp_path / "boolnum"
    build_pass(root, [{"kind": "completed"}])
    sha = _update_terminal(root, 0, lambda terminal: terminal.__setitem__("elapsed_s", True))
    with pytest.raises(ValueError, match="finite number"):
        audit_pass(root, sha)


def test_no_forbidden_imports_in_audit_module():
    source = (Path(__file__).resolve().parents[1] / "src" / "prism" / "audit.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    forbidden = ("pilot", "world", "research", "torch", "subprocess", "pickle")
    for module in modules:
        assert not any(part in module.lower() for part in forbidden), module


# ---------------------------------------------------------------------------
# Paths, manifests, association and identity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "mutator,needle",
    [
        (lambda entry: entry.__setitem__("path", "C:/outside/terminal.json"), "canonical"),
        (lambda entry: entry.__setitem__("path", "records/../outside.json"), "canonical"),
        (lambda entry: entry.__setitem__("path", "records/00_3001_on_clear/../../x"), "canonical"),
    ],
)
def test_forbidden_manifest_paths_rejected(tmp_path: Path, mutator, needle: str):
    root = tmp_path / "paths"
    build_pass(root, [{"kind": "completed"}])
    sha = _update_terminal(
        root,
        0,
        lambda terminal: mutator(terminal["files"][0]),
    )
    with pytest.raises(ValueError, match=needle):
        audit_pass(root, sha)


def test_duplicate_manifest_path_rejected(tmp_path: Path):
    root = tmp_path / "dupe"
    build_pass(root, [{"kind": "completed"}])
    sha = _update_terminal(
        root,
        0,
        lambda terminal: terminal["files"].append(copy.deepcopy(terminal["files"][0])),
    )
    with pytest.raises(ValueError, match="duplicate manifest"):
        audit_pass(root, sha)


def test_hidden_unindexed_record_and_root_entries_rejected(tmp_path: Path):
    root = tmp_path / "hidden"
    sha = build_pass(root, [{"kind": "completed"}])
    record_dir = root / "records" / "00_3001_on_clear"
    (record_dir / "extra.bin").write_bytes(b"hidden")
    with pytest.raises(ValueError, match="differs from indexed file set"):
        audit_pass(root, sha)
    (record_dir / "extra.bin").unlink()
    (root / "notes.txt").write_text("hidden", encoding="utf-8")
    with pytest.raises(ValueError, match="unindexed hidden root entries"):
        audit_pass(root, sha)


def test_missing_terminal_and_missing_artifact_rejected(tmp_path: Path):
    root = tmp_path / "missing"
    sha = build_pass(root, [{"kind": "completed"}])
    (root / "records" / "00_3001_on_clear" / "terminal.json").unlink()
    with pytest.raises(ValueError, match="terminal"):
        audit_pass(root, sha)
    root2 = tmp_path / "missing_artifact"
    sha2 = build_pass(root2, [{"kind": "completed"}])
    (root2 / "records" / "00_3001_on_clear" / "geometry.json").unlink()
    with pytest.raises(ValueError, match="differs from indexed file set|expected a regular file"):
        audit_pass(root2, sha2)


def test_symlink_or_junction_escape_rejected_when_supported(tmp_path: Path):
    root = tmp_path / "link"
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside")
    build_pass(root, [{"kind": "completed"}])
    link = root / "records" / "00_3001_on_clear" / "link.bin"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation unavailable on this host")
    sha = _sha((root / "pass_result.json").read_bytes())
    with pytest.raises(ValueError, match="link|junction|differs"):
        audit_pass(root, sha)


def test_swapped_record_identity_and_pass_order_rejected(tmp_path: Path):
    root = tmp_path / "swap"
    build_pass(root, [{"kind": "completed"}, {"kind": "completed"}])
    sha = _update_pass(
        root,
        lambda pr: pr.__setitem__("records", [pr["records"][1], pr["records"][0]]),
    )
    with pytest.raises(ValueError, match="identity|non-canonical|terminal|position"):
        audit_pass(root, sha)
    root2 = tmp_path / "swap2"
    build_pass(root2, [{"kind": "completed"}, {"kind": "completed"}])
    sha2 = _update_terminal(
        root2,
        0,
        lambda terminal: terminal.__setitem__("condition", "wrong_condition"),
    )
    with pytest.raises(ValueError, match="identity"):
        audit_pass(root2, sha2)


def test_missing_terminal_with_storage_failure_is_audit_error(tmp_path: Path):
    root = tmp_path / "torn"
    sha = build_pass(root, [{"kind": "completed"}])
    record_dir = root / "records" / "00_3001_on_clear"
    (record_dir / "terminal.json").unlink()
    with pytest.raises(ValueError, match="terminal"):
        audit_pass(root, sha)


def test_torn_or_reordered_event_ledger_rejected(tmp_path: Path):
    root = tmp_path / "events"
    build_pass(root, [{"kind": "completed"}])
    lines = (root / "events.jsonl").read_text(encoding="utf-8").splitlines()
    sha = _update_root_file(
        root, "events.jsonl", ("\n".join(lines[:-1]) + "\n").encode("utf-8")
    )
    with pytest.raises(ValueError, match="(?i)event|torn|incomplete"):
        audit_pass(root, sha)
    root2 = tmp_path / "events2"
    build_pass(root2, [{"kind": "completed"}])
    lines2 = (root2 / "events.jsonl").read_text(encoding="utf-8").splitlines()
    torn = "\n".join(lines2).encode("utf-8")
    sha2 = _update_root_file(root2, "events.jsonl", torn)
    with pytest.raises(ValueError, match="(?i)newline|torn"):
        audit_pass(root2, sha2)


def test_preflight_failure_without_ledger_is_value_error(tmp_path: Path):
    root = tmp_path / "nopreflight"
    root.mkdir()
    summary = {
        "schema": "prism-pilot-pass-v1",
        "task": audit.TASK,
        "attempt_id": f"{root.name}@2026-12-15T00:00:00.000000Z",
        "status": "failed",
        "exit_code": 1,
        "started_utc": "2026-12-15T00:00:00.000000Z",
        "finished_utc": "2026-12-15T00:00:00.000000Z",
        "counts": {"planned": 49, "started": 0, "completed": 0, "failed": 0, "unstarted": 49},
        "records": [],
        "unstarted": [
            {"position": p, "seed": PLAN[p].seed, "condition": PLAN[p].condition}
            for p in range(49)
        ],
        "stop_reason": "preflight failure: RuntimeError: fixture",
        "files_before_summary": [],
        "resources": {"notes": "Preflight failed before any record start or inference."},
    }
    data = _pretty(summary)
    (root / "pass_result.json").write_bytes(data)
    (root / "preflight.json").write_bytes(
        _pretty({"schema": "prism-pilot-preflight-v1", "task": audit.TASK, "status": "failed",
                 "error": "RuntimeError: fixture", "utc": summary["started_utc"]})
    )
    with pytest.raises(ValueError, match="(?i)schema mismatch|ledger|preflight"):
        audit_pass(root, _sha(data))


def test_attempt_preflight_provenance_binding_and_pins(tmp_path: Path):
    root = tmp_path / "bind"
    build_pass(root, [{"kind": "completed"}])
    attempt_path = root / "attempt.json"
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    attempt["provenance"]["git"]["revision"] = "d" * 40
    attempt_bytes = _pretty(attempt)
    attempt_path.write_bytes(attempt_bytes)
    sha = _update_pass(
        root,
        lambda pr: [
            entry.update({"bytes": len(attempt_bytes), "sha256": _sha(attempt_bytes)})
            for entry in pr["files_before_summary"]
            if entry["path"] == "attempt.json"
        ],
    )
    with pytest.raises(ValueError, match="provenance"):
        audit_pass(root, sha)

    for field, mutate, needle in [
        ("protocol", lambda p: p["protocol"].__setitem__("sha256", "0" * 64), "protocol pin"),
        ("checkpoint", lambda p: p["checkpoint"].__setitem__("sha256", "0" * 64), "checkpoint pin"),
        (
            "accepted",
            lambda p: p["accepted_forced_validation"].__setitem__("sha256", "0" * 64),
            "accepted forced",
        ),
        (
            "plan",
            lambda p: p["frozen_plan"]["ordered"][0].__setitem__("scenario_digest", "0" * 64),
            "frozen plan ordered",
        ),
        (
            "lock",
            lambda p: p["code_locks_sha256"].__setitem__(audit.PROTOCOL_PATH, "0" * 64),
            "protocol hash",
        ),
    ]:
        root2 = tmp_path / f"pin_{field}"
        build_pass(root2, [{"kind": "completed"}])
        sha2 = _recompute_provenance_mutation(root2, mutate)
        with pytest.raises(ValueError, match=needle):
            audit_pass(root2, sha2)


# ---------------------------------------------------------------------------
# Semantic validation and tampering with outer hashes recomputed
# ---------------------------------------------------------------------------

def test_semantic_prediction_inference_and_action_association(tmp_path: Path):
    root = tmp_path / "pred"
    build_pass(root, [{"kind": "completed", "decision": "HOLD"}])
    inference = json.loads(
        (root / "records" / "00_3001_on_clear" / "inference.json").read_text(encoding="utf-8")
    )
    inference["prediction"]["scores"][0] = 0.899
    sha = _update_record_file(root, 0, "inference.json", _pretty(inference))
    with pytest.raises(ValueError, match="inference prediction does not match detector stdout"):
        audit_pass(root, sha)

    root2 = tmp_path / "stdin"
    build_pass(root2, [{"kind": "completed", "decision": "HOLD"}])
    original_stdin = (
        root2 / "records" / "00_3001_on_clear" / "action_stdin.json"
    ).read_bytes()
    tampered = _compact(
        {"boxes": [[140.0, 140.0, 180.0, 180.5]], "labels": [37], "scores": [0.9]}
    )
    assert tampered != original_stdin
    sha2 = _update_record_file(root2, 0, "action_stdin.json", tampered)
    with pytest.raises(ValueError, match="canonical prediction-only"):
        audit_pass(root2, sha2)

    root3 = tmp_path / "actionout"
    build_pass(root3, [{"kind": "completed", "decision": "HOLD"}])
    action_path = root3 / "records" / "00_3001_on_clear" / "action.json"
    stdout_path = root3 / "records" / "00_3001_on_clear" / "action_stdout.bin"
    evidence = json.loads(stdout_path.read_bytes().decode("utf-8"))
    evidence["candidates"][0]["accepted"] = False
    new_stdout = _compact(evidence) + b"\n"
    action = json.loads(action_path.read_text(encoding="utf-8"))
    action["stdout_sha256"] = _sha(new_stdout)
    sha3 = _update_record_file(root3, 0, "action.json", _pretty(action))
    sha3 = _update_record_file(root3, 0, "action_stdout.bin", new_stdout)
    with pytest.raises(ValueError, match="frozen decide"):
        audit_pass(root3, sha3)

    root4 = tmp_path / "decisionev"
    build_pass(root4, [{"kind": "completed", "decision": "HOLD"}])
    decision_path = root4 / "records" / "00_3001_on_clear" / "decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    decision["evidence"]["candidates"][0]["accepted"] = False
    sha4 = _update_record_file(root4, 0, "decision.json", _pretty(decision))
    with pytest.raises(ValueError, match="frozen decide"):
        audit_pass(root4, sha4)


def test_semantic_trace_and_terminal_outcome_tampering(tmp_path: Path):
    root = tmp_path / "trace_cmd"
    build_pass(root, [{"kind": "completed", "decision": "GO"}])
    trace = json.loads(
        (root / "records" / "00_3001_on_clear" / "trace.json").read_text(encoding="utf-8")
    )
    trace["command"] = "HOLD"
    sha = _update_record_file(root, 0, "trace.json", _pretty(trace))
    with pytest.raises(ValueError, match="trace command|command mismatch"):
        audit_pass(root, sha)

    root2 = tmp_path / "trace_force"
    build_pass(root2, [{"kind": "completed", "decision": "GO"}])
    trace = json.loads(
        (root2 / "records" / "00_3001_on_clear" / "trace.json").read_text(encoding="utf-8")
    )
    trace["normal_n"][10] = 5.0
    sha2 = _update_record_file(root2, 0, "trace.json", _pretty(trace))
    with pytest.raises(ValueError, match="terminal|collision|disagrees"):
        audit_pass(root2, sha2)

    root3 = tmp_path / "terminal_outcome"
    build_pass(root3, [{"kind": "completed", "decision": "GO"}])
    sha3 = _update_terminal(
        root3,
        0,
        lambda terminal: terminal.__setitem__("first_force_index", 123),
    )
    with pytest.raises(ValueError, match="first_force_index|disagrees"):
        audit_pass(root3, sha3)
    root4 = tmp_path / "terminal_seed"
    build_pass(root4, [{"kind": "completed", "decision": "GO"}])
    sha4 = _update_terminal(
        root4,
        0,
        lambda terminal: terminal.__setitem__("seed", 3002),
    )
    with pytest.raises(ValueError, match="identity"):
        audit_pass(root4, sha4)


def test_semantic_rgb_mask_geometry_and_xml_tampering(tmp_path: Path):
    root = tmp_path / "rgb"
    build_pass(root, [{"kind": "completed"}])
    rgb = (root / "records" / "00_3001_on_clear" / "observation.rgb").read_bytes()
    mutated_rgb = bytes([(rgb[0] + 1) % 256]) + rgb[1:]
    sha = _update_record_file(root, 0, "observation.rgb", mutated_rgb)
    with pytest.raises(ValueError, match="observation|pixel_sha256|digest"):
        audit_pass(root, sha)

    root2 = tmp_path / "mask"
    build_pass(root2, [{"kind": "completed"}])
    mask = np.zeros((320, 320), dtype=bool)
    mask.reshape(-1)[:99] = True
    buffer = io.BytesIO()
    np.save(buffer, mask, allow_pickle=False)
    sha2 = _update_record_file(root2, 0, "mask.npy", buffer.getvalue())
    with pytest.raises(ValueError, match="mask"):
        audit_pass(root2, sha2)

    root3 = tmp_path / "geometry"
    build_pass(root3, [{"kind": "completed"}])
    geometry_path = root3 / "records" / "00_3001_on_clear" / "geometry.json"
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    geometry["geom_pos"][-2][1] = -0.25
    sha3 = _update_record_file(root3, 0, "geometry.json", _pretty(geometry))
    with pytest.raises(ValueError, match="geometry.*mismatch"):
        audit_pass(root3, sha3)

    root4 = tmp_path / "xml"
    build_pass(root4, [{"kind": "completed"}])
    xml_path = root4 / "records" / "00_3001_on_clear" / "world.xml"
    xml_bytes = xml_path.read_bytes().replace(b'data-seed="3001"', b'data-seed="3002"')
    sha4 = _update_record_file(root4, 0, "world.xml", xml_bytes)
    with pytest.raises(ValueError, match="accepted control|prepare"):
        audit_pass(root4, sha4)


# ---------------------------------------------------------------------------
# Coherent failures, decided records and unstarted suffix
# ---------------------------------------------------------------------------

def test_isolated_failure_is_preserved_and_counted_failed(tmp_path: Path):
    root = tmp_path / "failures"
    specs = [
        {"kind": "completed", "decision": "GO"},
        {"kind": "inference_failed"},
        {"kind": "completed", "decision": "HOLD"},
    ]
    sha = build_pass(root, specs, stop_reason="fixture stop")
    summary = audit_pass(root, sha)
    assert summary["status"] == "failed"
    assert summary["counts"] == {
        "planned": 49,
        "started": 3,
        "completed": 2,
        "decided": 0,
        "failed": 1,
        "unstarted": 46,
    }
    assert summary["raw_status_counts"] == {"completed": 2, "inference_failed": 1}
    assert summary["pass_counts"] == {
        "planned": 49,
        "started": 3,
        "completed": 2,
        "failed": 1,
        "unstarted": 46,
    }
    assert summary["raw_failures"] == [
        {
            "position": 1,
            "seed": PLAN[1].seed,
            "condition": PLAN[1].condition,
            "recorded_status": "inference_failed",
            "error": "DetectorError: worker timed out",
            "normalized_status": "failed",
            "decision": None,
        }
    ]
    row = summary["metrics"]["rows"][1]
    assert row["status"] == "failed"
    assert row["decision"] is None
    assert row["outcome_available"] is False
    assert row["target_contact"] is None


def test_incomplete_49_record_pass_with_isolated_failure(tmp_path: Path):
    root = tmp_path / "incomplete"
    specs = [{"kind": "completed", "decision": "GO"} for _ in range(49)]
    specs[1] = {"kind": "inference_failed"}
    sha = build_pass(root, specs)
    summary = audit_pass(root, sha)
    assert summary["status"] == "incomplete"
    assert summary["stop_reason"] is None
    assert summary["counts"]["completed"] == 48
    assert summary["counts"]["failed"] == 1
    assert summary["counts"]["unstarted"] == 0
    assert summary["raw_failures"][0]["position"] == 1


def test_coherent_decided_action_failed_and_deadline_cases(tmp_path: Path):
    root = tmp_path / "decided"
    specs = [
        {"kind": "action_failed"},
        {"kind": "dynamics_failed", "decision": "GO"},
        {"kind": "episode_deadline_before_inference"},
        {"kind": "episode_deadline_after_inference"},
        {"kind": "episode_deadline_decided", "decision": "HOLD"},
        {"kind": "episode_deadline_late_trace", "decision": "GO"},
        {"kind": "record_failed_intent"},
        {"kind": "inference_failed_unexpected"},
    ]
    sha = build_pass(root, specs, stop_reason="fixture stop")
    summary = audit_pass(root, sha)
    assert summary["counts"] == {
        "planned": 49,
        "started": 8,
        "completed": 0,
        "decided": 3,
        "failed": 5,
        "unstarted": 41,
    }
    assert summary["pass_counts"]["failed"] == 8
    by_pos = {row["position"]: row for row in summary["metrics"]["rows"]}
    assert by_pos[0]["status"] == "failed"
    assert by_pos[1]["status"] == "decided"
    assert by_pos[1]["decision"] == "GO"
    assert by_pos[1]["outcome_available"] is False
    assert by_pos[4]["status"] == "decided"
    assert by_pos[4]["decision"] == "HOLD"
    assert by_pos[5]["status"] == "decided"
    assert by_pos[5]["outcome_available"] is False
    assert by_pos[5]["target_contact"] is None
    assert summary["metrics"]["conditions"][PLAN[5].condition]["completed"] == 0
    assert by_pos[6]["status"] == "failed"
    assert by_pos[7]["status"] == "failed"
    assert summary["metrics"]["conditions"][PLAN[5].condition]["collisions"]["denominator"] == 0
    assert {failure["position"] for failure in summary["raw_failures"]} == set(range(8))
    normalized_failures = {
        failure["position"]: failure["normalized_status"] for failure in summary["raw_failures"]
    }
    assert normalized_failures[1] == "decided"
    assert normalized_failures[4] == "decided"
    assert normalized_failures[5] == "decided"
    assert normalized_failures[0] == "failed"


def test_coherent_storage_failure_partial_prefix_normalized_failed(tmp_path: Path):
    root = tmp_path / "storage_prefix"
    sha = build_pass(root, [{"kind": "storage_failed", "prefix": 12}])
    summary = audit_pass(root, sha)
    assert summary["status"] == "failed"
    assert summary["stop_reason"] == "storage failure: disk full"
    assert summary["counts"]["failed"] == 1
    assert summary["counts"]["decided"] == 0
    assert summary["records"][0]["recorded_status"] == "storage_failed"
    assert summary["records"][0]["files_count"] == 12
    assert summary["metrics"]["rows"][0]["status"] == "failed"

    root2 = tmp_path / "storage_decided"
    sha2 = build_pass(root2, [{"kind": "storage_failed", "prefix": 16}])
    summary2 = audit_pass(root2, sha2)
    assert summary2["counts"]["decided"] == 1
    assert summary2["metrics"]["rows"][0]["decision"] == "GO"


# ---------------------------------------------------------------------------
# Replay comparison
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def full_pair(tmp_path_factory):
    base = tmp_path_factory.mktemp("fullpair")
    primary = base / "primary"
    verification = base / "verification"
    specs = [{"kind": "completed", "decision": "GO"} for _ in range(49)]
    p_sha = build_pass(primary, specs, started_utc="2026-12-15T00:00:00.000000Z")
    v_sha = build_pass(verification, specs, started_utc="2026-12-15T00:02:00.000000Z")
    return primary, p_sha, verification, v_sha


def test_compare_full_reproduced_groups_and_full_pair_agreement(full_pair):
    primary, p_sha, verification, v_sha = full_pair
    before = {
        str(path.relative_to(primary)): _sha(path.read_bytes())
        for path in primary.rglob("*")
        if path.is_file()
    }
    result = compare_passes(primary, p_sha, verification, v_sha)
    after = {
        str(path.relative_to(primary)): _sha(path.read_bytes())
        for path in primary.rglob("*")
        if path.is_file()
    }
    assert before == after
    assert result["reproduced"] is True
    assert result["summary"] == {
        "positions": 49,
        "complete_pairs": 49,
        "matching_pairs": 49,
        "differing_pairs": 0,
        "non_comparable_pairs": 0,
        "max_abs_differences": {"x_m": 0.0, "normal_n": 0.0, "other_normal_n": 0.0},
    }
    assert result["differences"] == []
    assert result["non_comparable"] == []
    assert result["verification_adds_units"] == 0
    assert result["primary"]["counts"]["planned"] == 49
    assert result["verification"]["counts"]["planned"] == 49
    groups = result["repeated_primary_rgb_groups"]
    assert len(groups) == 8
    absent = [g for g in groups if g["count"] == 7]
    assert len(absent) == 1 and set(absent[0]["conditions"]) == {"absent_clear"}
    assert len([g for g in groups if g["count"] == 2]) == 7
    assert all(
        item["both_available"] and item["identical"] is True
        for item in result["full_pair_rgb_agreement"]
    )
    assert len(result["full_pair_rgb_agreement"]) == 7
    json.dumps(result, allow_nan=False, sort_keys=True)


def test_compare_rejects_self_and_incompatible_provenance(tmp_path: Path):
    specs = [{"kind": "completed"}]
    primary = tmp_path / "p"
    p_sha = build_pass(primary, specs)
    with pytest.raises(ValueError, match="same directory|self-comparison"):
        compare_passes(primary, p_sha, primary, p_sha)
    verification = tmp_path / "v"
    prov = _provenance()
    prov["code_locks_sha256"]["src/prism/controller.py"] = _sha(b"different lock")
    v_sha = build_pass(verification, specs, provenance=prov)
    audit_pass(primary, p_sha)
    audit_pass(verification, v_sha)
    with pytest.raises(ValueError, match="incompatible provenance"):
        compare_passes(primary, p_sha, verification, v_sha)


def test_compare_incomplete_and_failed_pairs_noncomparable(tmp_path: Path):
    primary = tmp_path / "primary"
    verification = tmp_path / "verification"
    p_sha = build_pass(
        primary,
        [{"kind": "completed"}, {"kind": "completed"}, {"kind": "completed"}],
        started_utc="2026-12-15T00:00:00.000000Z",
    )
    v_sha = build_pass(
        verification,
        [{"kind": "completed"}, {"kind": "inference_failed"}],
        started_utc="2026-12-15T00:02:00.000000Z",
    )
    result = compare_passes(primary, p_sha, verification, v_sha)
    assert result["reproduced"] is False
    assert result["summary"]["complete_pairs"] == 1
    assert result["summary"]["matching_pairs"] == 1
    assert result["summary"]["non_comparable_pairs"] == 48
    reasons = {item["position"]: item["reasons"] for item in result["non_comparable"]}
    assert reasons[1] == ["verification_status:failed"]
    assert reasons[2] == ["verification_status:unstarted"]
    assert set(reasons[3]) == {"primary_status:unstarted", "verification_status:unstarted"}


def test_compare_trace_tolerance_and_differences(tmp_path: Path):
    specs = [
        {"kind": "completed", "decision": "GO", "contact_index": 0, "other_force": 1.0},
        {"kind": "completed", "decision": "GO"},
    ]
    primary = tmp_path / "primary"
    p_sha = build_pass(primary, specs, started_utc="2026-12-15T00:00:00.000000Z")
    verification = tmp_path / "verification"
    v_sha = build_pass(verification, specs, started_utc="2026-12-15T00:02:00.000000Z")
    trace_path = verification / "records" / "00_3001_on_clear" / "trace.json"
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    trace["x_m"][500] += 0.5e-9
    trace["normal_n"][100] += 0.5e-9
    trace["other_normal_n"][200] += 0.5e-9
    v_sha = _update_record_file(verification, 0, "trace.json", _pretty(trace))
    result = compare_passes(primary, p_sha, verification, v_sha)
    assert result["differences"] == []
    pos0 = result["positions"][0]
    assert pos0["comparable"] is True and pos0["match"] is True
    assert pos0["max_abs_differences"]["x_m"] > 0.0
    assert pos0["max_abs_differences"]["x_m"] <= 1e-9
    assert result["reproduced"] is False

    trace["x_m"][500] += 2e-9
    v_sha = _update_record_file(verification, 0, "trace.json", _pretty(trace))
    result2 = compare_passes(primary, p_sha, verification, v_sha)
    assert result2["differences"][0]["position"] == 0
    assert "trace_x_m" in result2["differences"][0]["reasons"]
    assert result2["differences"][0]["max_abs_differences"]["x_m"] > 1e-9


def test_compare_rgb_prediction_command_and_contact_differences(tmp_path: Path):
    specs = [{"kind": "completed", "decision": "GO"}, {"kind": "completed", "decision": "GO"}]
    primary = tmp_path / "primary"
    p_sha = build_pass(primary, specs, started_utc="2026-12-15T00:00:00.000000Z")
    verification = tmp_path / "verification"
    v_specs = copy.deepcopy(specs)
    v_specs[0]["rgb"] = _rgb_for(3007, "off_clear")
    v_sha = build_pass(verification, v_specs, started_utc="2026-12-15T00:02:00.000000Z")
    result = compare_passes(primary, p_sha, verification, v_sha)
    assert result["positions"][0]["reasons"] == ["rgb_bytes"]
    assert result["positions"][1]["match"] is True

    verification2 = tmp_path / "verification2"
    v2_specs = copy.deepcopy(specs)
    v2_specs[0]["decision"] = "HOLD"
    v_sha2 = build_pass(verification2, v2_specs, started_utc="2026-12-15T00:02:00.000000Z")
    result2 = compare_passes(primary, p_sha, verification2, v_sha2)
    assert "prediction" in result2["positions"][0]["reasons"]
    assert "decision" in result2["positions"][0]["reasons"]

    verification3 = tmp_path / "verification3"
    v3_specs = copy.deepcopy(specs)
    v3_specs[0]["contact_index"] = 10
    v3_specs[0]["other_contacts"] = [[50, 2, 3]]
    v_sha3 = build_pass(verification3, v3_specs, started_utc="2026-12-15T00:02:00.000000Z")
    result3 = compare_passes(primary, p_sha, verification3, v_sha3)
    reasons = set(result3["positions"][0]["reasons"])
    assert {"target_contact", "first_force_index", "other_contacts", "trace_normal_n"} <= reasons
    assert result3["differences"][0]["position"] == 0


def test_compare_ignores_timestamps_and_transient_timings(tmp_path: Path):
    specs = [{"kind": "completed"}]
    primary = tmp_path / "primary"
    p_sha = build_pass(primary, specs, started_utc="2026-12-15T00:00:00.000000Z")
    verification = tmp_path / "verification"
    v_sha = build_pass(verification, specs, started_utc="2026-12-15T00:02:00.000000Z")

    def mutate(terminal):
        terminal["elapsed_s"] = 9.5
        terminal["stage_timings_ms"] = {"prepare_ms": 9.0, "inference_ms": 8.0}

    v_sha = _update_terminal(verification, 0, mutate)
    v_sha = _update_pass(
        verification,
        lambda pr: pr["records"][0].__setitem__("elapsed_s", 9.5),
    )
    events_path = verification / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    for event in events:
        if event.get("event") == "record_terminal":
            event["elapsed_s"] = 9.5
    v_sha = _update_root_file(
        verification,
        "events.jsonl",
        b"".join(_compact(event) + b"\n" for event in events),
    )
    result = compare_passes(primary, p_sha, verification, v_sha)
    assert result["positions"][0]["match"] is True
    assert result["positions"][0]["reasons"] == []
    assert result["differences"] == []


def test_counts_status_and_event_order_contradictions_rejected(tmp_path: Path):
    root = tmp_path / "counts"
    build_pass(root, [{"kind": "completed"}])
    sha = _update_pass(
        root,
        lambda pr: pr["counts"].__setitem__("completed", 0),
    )
    with pytest.raises(ValueError, match="counts|completed|event"):
        audit_pass(root, sha)
    root2 = tmp_path / "event_order"
    build_pass(root2, [{"kind": "completed"}])
    lines = (root2 / "events.jsonl").read_text(encoding="utf-8").splitlines()
    reordered = [lines[0], lines[2], lines[1], lines[3]]
    sha2 = _update_root_file(
        root2, "events.jsonl", ("\n".join(reordered) + "\n").encode("utf-8")
    )
    with pytest.raises(ValueError, match="event|keys|mismatch"):
        audit_pass(root2, sha2)
    root3 = tmp_path / "root_hash"
    build_pass(root3, [{"kind": "completed"}])
    preflight = (root3 / "preflight.json").read_bytes()
    (root3 / "preflight.json").write_bytes(preflight + b" ")
    sha3 = _sha((root3 / "pass_result.json").read_bytes())
    with pytest.raises(ValueError, match="length/hash"):
        audit_pass(root3, sha3)


def test_contradictory_failure_reason_rejected(tmp_path: Path):
    root = tmp_path / "reason"
    build_pass(root, [{"kind": "inference_failed"}])
    inference_path = root / "records" / "00_3001_on_clear" / "inference.json"
    inference = json.loads(inference_path.read_text(encoding="utf-8"))
    inference["reason"] = "different worker failure"
    sha = _update_record_file(root, 0, "inference.json", _pretty(inference))
    with pytest.raises(ValueError, match="reason disagrees"):
        audit_pass(root, sha)


# ---------------------------------------------------------------------------
# R1 regression controls (focused prefix-based fixtures)
# ---------------------------------------------------------------------------

def test_r1_builtin_event_identity_and_decision_types_raise_value_error(tmp_path: Path):
    # record_terminal event position false must not compare equal to 0.
    root = tmp_path / "event_false"
    build_pass(root, [{"kind": "completed"}])
    events_path = root / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    for event in events:
        if event.get("event") == "record_terminal":
            event["position"] = False
    sha = _update_root_file(
        root, "events.jsonl", b"".join(_compact(event) + b"\n" for event in events)
    )
    with pytest.raises(ValueError, match="event record_terminal identity"):
        audit_pass(root, sha)

    # Terminal, action.json and decision.json decision membership must reject [] as ValueError.
    root2 = tmp_path / "terminal_decision"
    build_pass(root2, [{"kind": "completed"}])
    sha2 = _update_terminal(
        root2, 0, lambda terminal: terminal.__setitem__("decision", [])
    )
    with pytest.raises(ValueError, match="terminal.decision invalid"):
        audit_pass(root2, sha2)

    root3 = tmp_path / "action_decision"
    build_pass(root3, [{"kind": "completed"}])
    action_path = root3 / "records" / "00_3001_on_clear" / "action.json"
    action = json.loads(action_path.read_text(encoding="utf-8"))
    action["decision"] = []
    sha3 = _update_record_file(root3, 0, "action.json", _pretty(action))
    with pytest.raises(ValueError, match="action decision invalid"):
        audit_pass(root3, sha3)

    root4 = tmp_path / "decision_decision"
    build_pass(root4, [{"kind": "completed"}])
    decision_path = root4 / "records" / "00_3001_on_clear" / "decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    decision["decision"] = []
    sha4 = _update_record_file(root4, 0, "decision.json", _pretty(decision))
    with pytest.raises(ValueError, match="decision disagrees|decision invalid"):
        audit_pass(root4, sha4)


def test_r1_completed_deadline_and_late_trace_consistency(tmp_path: Path):
    root = tmp_path / "too_long"
    sha = build_pass(root, [{"kind": "completed", "elapsed_s": 301.0}])
    with pytest.raises(ValueError, match="300 s episode deadline"):
        audit_pass(root, sha)
    root_ok = tmp_path / "at_limit"
    sha_ok = build_pass(root_ok, [{"kind": "completed", "elapsed_s": 300.0}])
    assert audit_pass(root_ok, sha_ok)["counts"]["completed"] == 1

    late_spec = [
        {
            "kind": "episode_deadline_late_trace",
            "decision": "GO",
            "contact_index": 0,
            "populate_late_outcomes": True,
        }
    ]
    valid = tmp_path / "late_valid"
    sha_valid = build_pass(valid, late_spec)
    summary = audit_pass(valid, sha_valid)
    row = summary["metrics"]["rows"][0]
    assert row["status"] == "decided"
    assert row["outcome_available"] is False
    assert row["target_contact"] is None
    assert summary["counts"] == {
        "planned": 49,
        "started": 1,
        "completed": 0,
        "decided": 1,
        "failed": 0,
        "unstarted": 48,
    }
    assert summary["raw_failures"][0]["error"].startswith("episode deadline exceeded")

    root_peak = tmp_path / "late_peak"
    build_pass(root_peak, late_spec)
    sha_peak = _update_terminal(
        root_peak, 0, lambda terminal: terminal.__setitem__("peak_normal_n", 88888.0)
    )
    with pytest.raises(ValueError, match="peak_normal_n.*actual trace"):
        audit_pass(root_peak, sha_peak)

    root_index = tmp_path / "late_index"
    build_pass(root_index, late_spec)
    def _bad_index(terminal):
        terminal["first_force_index"] = 1250
        terminal["first_force_time_s"] = 1250 * 0.002
    sha_index = _update_terminal(root_index, 0, _bad_index)
    with pytest.raises(ValueError, match="first_force_index.*actual trace"):
        audit_pass(root_index, sha_index)

    root_success = tmp_path / "late_success"
    build_pass(root_success, late_spec)
    sha_success = _update_terminal(
        root_success, 0, lambda terminal: terminal.__setitem__("success", True)
    )
    sha_success = _update_pass(
        root_success,
        lambda pr: pr["records"][0].__setitem__("success", True),
    )
    events = [
        json.loads(line)
        for line in (root_success / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    for event in events:
        if event.get("event") == "record_terminal":
            event["success"] = True
    sha_success = _update_root_file(
        root_success,
        "events.jsonl",
        b"".join(_compact(event) + b"\n" for event in events),
    )
    with pytest.raises(ValueError, match="non-completed record cannot claim success"):
        audit_pass(root_success, sha_success)

    root_unavailable = tmp_path / "unavailable"
    build_pass(root_unavailable, [{"kind": "dynamics_failed", "decision": "GO"}])
    sha_unavailable = _update_terminal(
        root_unavailable, 0, lambda terminal: terminal.__setitem__("peak_normal_n", 1.0)
    )
    with pytest.raises(ValueError, match="peak_normal_n|without eligible motion"):
        audit_pass(root_unavailable, sha_unavailable)


def test_r1_worker_provenance_matches_vision_environment_and_frozen_detector(tmp_path: Path):
    root = tmp_path / "worker_exe"
    build_pass(root, [{"kind": "completed"}])
    record_dir = root / "records" / "00_3001_on_clear"
    stdout_path = record_dir / "detector_stdout.bin"
    detector = json.loads(stdout_path.read_bytes().decode("utf-8"))
    detector["provenance"]["python_executable"] = "C:/other/unknown.exe"
    new_stdout = _compact(detector) + b"\n"
    inference_path = record_dir / "inference.json"
    inference = json.loads(inference_path.read_text(encoding="utf-8"))
    inference["provenance"]["python_executable"] = "C:/other/unknown.exe"
    inference["stdout_sha256"] = _sha(new_stdout)
    sha = _update_record_file(root, 0, "detector_stdout.bin", new_stdout)
    sha = _update_record_file(root, 0, "inference.json", _pretty(inference))
    with pytest.raises(ValueError, match="executable.*vision environment|vision environment"):
        audit_pass(root, sha)

    root2 = tmp_path / "torch_version"
    build_pass(root2, [{"kind": "completed"}])
    sha2 = _recompute_provenance_mutation(
        root2,
        lambda provenance: provenance["environment"]["vision"]["packages"]["torch"].__setitem__(
            "version", "99.0.0"
        ),
    )
    with pytest.raises(ValueError, match="torch.*frozen detector|vision"):
        audit_pass(root2, sha2)


def test_r1_prepare_prefix_and_failed_visibility_records(tmp_path: Path):
    root = tmp_path / "prefix4"
    sha = build_pass(root, [{"kind": "record_failed_prepare_prefix", "prefix": 4}])
    summary = audit_pass(root, sha)
    assert summary["counts"] == {
        "planned": 49,
        "started": 1,
        "completed": 0,
        "decided": 0,
        "failed": 1,
        "unstarted": 48,
    }
    assert summary["records"][0]["files_count"] == 4
    assert summary["raw_failures"][0]["recorded_status"] == "record_failed"
    assert summary["raw_failures"][0]["error"] == "RuntimeError: synthetic prepare failure"
    assert summary["metrics"]["rows"][0]["status"] == "failed"

    root2 = tmp_path / "visibility_fail"
    sha2 = build_pass(root2, [{"kind": "record_failed_visibility_mismatch"}])
    summary2 = audit_pass(root2, sha2)
    assert summary2["records"][0]["files_count"] == 8
    assert summary2["raw_failures"][0]["recorded_status"] == "record_failed"
    assert summary2["raw_failures"][0]["error"] == "visibility check or accepted control mismatch"
    assert summary2["metrics"]["rows"][0]["status"] == "failed"

    root3 = tmp_path / "visibility_flags"
    build_pass(root3, [{"kind": "record_failed_visibility_mismatch"}])
    visibility_path = root3 / "records" / "00_3001_on_clear" / "visibility.json"
    visibility = json.loads(visibility_path.read_text(encoding="utf-8"))
    visibility["matches_accepted_control"] = True
    sha3 = _update_record_file(root3, 0, "visibility.json", _pretty(visibility))
    with pytest.raises(ValueError, match="visibility"):
        audit_pass(root3, sha3)

    root4 = tmp_path / "visibility_reason"
    build_pass(root4, [{"kind": "record_failed_visibility_mismatch"}])
    sha4 = _update_terminal(
        root4, 0, lambda terminal: terminal.__setitem__("error", "RuntimeError: wrong reason")
    )
    with pytest.raises(ValueError, match="reason disagrees|visibility"):
        audit_pass(root4, sha4)


def test_r1_replay_nonfinite_subtraction_raises_contextual_value_error(tmp_path: Path):
    scenario = PLAN[0]
    trace_primary = _trace(scenario, "GO")
    trace_primary["x_m"][9] = 1e308
    trace_verification = _trace(scenario, "GO")
    trace_verification["x_m"][9] = -1e308
    primary = tmp_path / "primary"
    verification = tmp_path / "verification"
    p_sha = build_pass(
        primary,
        [{"kind": "completed", "decision": "GO", "trace": trace_primary}],
        started_utc="2026-12-15T00:00:00.000000Z",
    )
    v_sha = build_pass(
        verification,
        [{"kind": "completed", "decision": "GO", "trace": trace_verification}],
        started_utc="2026-12-15T00:02:00.000000Z",
    )
    audit_pass(primary, p_sha)
    audit_pass(verification, v_sha)
    with pytest.raises(ValueError, match="replay x_m subtraction is not finite"):
        compare_passes(primary, p_sha, verification, v_sha)
