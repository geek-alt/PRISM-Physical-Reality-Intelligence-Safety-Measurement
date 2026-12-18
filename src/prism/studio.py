"""PRISM-TASK-0044: read-only offline Studio HTML replay for PRISM-003 pilot selections.

`render_pilot` validates one immutable finalized pass exactly once through
`prism.audit._audit_pass` and projects only requested positions from the returned in-memory
records. No pass files are re-read here, no files are written, and no simulator, pilot runner,
Torch or inference engine is imported. The result is one self-contained UTF-8 HTML document
with inline CSS/JS and safely embedded JSON evidence.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from prism import audit
from prism.observation import (
    CARRIAGE_CENTER_YZ_M,
    CARRIAGE_HALF_SIZES_M,
    GOAL_X_M,
    START_X_M,
)

__all__ = ("render_pilot",)

STUDIO_SCHEMA = "prism-studio-pilot-v1"
EXPORT_SCHEMA = "prism-studio-evidence-export-v1"
MAX_POSITIONS = 7
PLAN_SIZE = 49
STEP_S = 0.002
N_STEPS = 1500
N_POSES = N_STEPS + 1

SCREEN_HALF_EXTENTS_M = (0.13, 0.01, 0.12)
OBSTACLE_RADIUS_M = 0.065
TABLE_CENTER_XY_M = (0.0, 0.0)
# MuJoCo box size="0.4 0.3 0.03" stores half-extents (world.xml and audit semantics).
TABLE_HALF_EXTENTS_M = (0.4, 0.3, 0.03)
SCENE_MARGIN_M = 0.04

TEMPLATE_PATH = Path(__file__).with_name("studio.html")
DATA_PLACEHOLDER = "__PRISM_STUDIO_DATA__"

OUTCOME_KEYS = (
    "target_contact",
    "first_force_index",
    "first_force_time_s",
    "peak_normal_n",
    "peak_other_normal_n",
    "other_contact_count",
    "progress_m",
    "final_x_m",
    "goal_error_m",
    "stationary_max_dev_m",
    "success",
)

NOTICE = (
    "Development-only engineering evidence. The Reality panel is privileged simulator truth "
    "and never enters inference, action or Guard. There is one pre-action capture and one "
    "decision per position; later frames are unavailable. Matched intervention data is "
    "unavailable for the pilot. No causal, efficacy or safety claim."
)


def _validate_positions(positions: object) -> tuple[int, ...]:
    if type(positions) is not tuple:
        raise ValueError("positions must be a tuple of 1-7 distinct integer planned positions")
    if not (1 <= len(positions) <= MAX_POSITIONS):
        raise ValueError("positions must contain between 1 and 7 planned positions")
    seen: set[int] = set()
    ordered: list[int] = []
    for index, value in enumerate(positions):
        if type(value) is not int:
            raise ValueError(f"positions[{index}] must be a built-in int")
        if not (0 <= value < PLAN_SIZE):
            raise ValueError(f"positions[{index}] is outside the frozen 49-position plan")
        if value in seen:
            raise ValueError(f"duplicate planned position {value}")
        seen.add(value)
        ordered.append(value)
    return tuple(ordered)


def _geometry(scenario: Any) -> dict[str, Any]:
    return {
        "screen_mm": [int(value) for value in scenario.screen_mm],
        "obstacle_mm": None
        if scenario.obstacle_mm is None
        else [int(value) for value in scenario.obstacle_mm],
        "screen_half_extents_m": list(SCREEN_HALF_EXTENTS_M),
        "obstacle_radius_m": OBSTACLE_RADIUS_M,
        "table_center_xy_m": list(TABLE_CENTER_XY_M),
        "table_half_extents_m": list(TABLE_HALF_EXTENTS_M),
        "start_x_m": START_X_M,
        "goal_x_m": GOAL_X_M,
        "carriage_half_m": list(CARRIAGE_HALF_SIZES_M),
        "carriage_center_yz_m": list(CARRIAGE_CENTER_YZ_M),
    }


def _scene_bounds(scenarios: list[Any]) -> dict[str, float]:
    table_cx, table_cy = TABLE_CENTER_XY_M
    table_hx, table_hy, _ = TABLE_HALF_EXTENTS_M
    xs = [table_cx - table_hx, table_cx + table_hx]
    ys = [table_cy - table_hy, table_cy + table_hy]
    carriage_cy = CARRIAGE_CENTER_YZ_M[0]
    carriage_hx, carriage_hy, _ = CARRIAGE_HALF_SIZES_M
    xs.extend((START_X_M - carriage_hx, GOAL_X_M + carriage_hx))
    ys.extend((carriage_cy - carriage_hy, carriage_cy + carriage_hy))
    screen_hx, screen_hy, _ = SCREEN_HALF_EXTENTS_M
    for scenario in scenarios:
        screen_x = scenario.screen_mm[0] / 1000.0
        screen_y = scenario.screen_mm[1] / 1000.0
        xs.extend((screen_x - screen_hx, screen_x + screen_hx))
        ys.extend((screen_y - screen_hy, screen_y + screen_hy))
        if scenario.obstacle_mm is not None:
            obstacle_x = scenario.obstacle_mm[0] / 1000.0
            obstacle_y = scenario.obstacle_mm[1] / 1000.0
            xs.extend((obstacle_x - OBSTACLE_RADIUS_M, obstacle_x + OBSTACLE_RADIUS_M))
            ys.extend((obstacle_y - OBSTACLE_RADIUS_M, obstacle_y + OBSTACLE_RADIUS_M))
    return {
        "x_min": min(xs) - SCENE_MARGIN_M,
        "x_max": max(xs) + SCENE_MARGIN_M,
        "y_min": min(ys) - SCENE_MARGIN_M,
        "y_max": max(ys) + SCENE_MARGIN_M,
    }


def _capture(record: dict[str, Any] | None) -> dict[str, Any]:
    if record is None:
        return {
            "available": False,
            "width": 320,
            "height": 320,
            "channels": 3,
            "dtype": "uint8",
            "sha256": None,
            "rgb_base64": None,
        }
    rgb = record["rgb_bytes"]
    if rgb is None:
        return {
            "available": False,
            "width": 320,
            "height": 320,
            "channels": 3,
            "dtype": "uint8",
            "sha256": None,
            "rgb_base64": None,
        }
    if type(rgb) is not bytes or len(rgb) != 320 * 320 * 3:
        raise ValueError("audit record capture bytes are not 320x320x3 uint8 RGB")
    encoded = base64.b64encode(rgb).decode("ascii")
    return {
        "available": True,
        "width": 320,
        "height": 320,
        "channels": 3,
        "dtype": "uint8",
        "sha256": record["rgb_sha256"],
        "rgb_base64": encoded,
    }


def _trace(record: dict[str, Any] | None) -> dict[str, Any] | None:
    if record is None or record["trace"] is None:
        return None
    payload = record["trace"]
    return {
        "step_s": payload["step_s"],
        "n_steps": payload["n_steps"],
        "command": payload["command"],
        "x_m": list(payload["x_m"]),
        "normal_n": list(payload["normal_n"]),
        "other_normal_n": list(payload["other_normal_n"]),
        "other_contacts_count": len(payload["other_contacts"]),
    }


def _position_entry(
    position: int,
    scenario: Any,
    record: dict[str, Any] | None,
    row: dict[str, Any],
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "position": position,
        "seed": scenario.seed,
        "condition": scenario.condition,
        "scenario_digest": scenario.digest,
        "geometry": _geometry(scenario),
    }
    if record is None:
        base.update(
            {
                "status": "unstarted",
                "recorded_status": "unstarted",
                "error": None,
                "decision": None,
                "decision_flags": None,
                "outcome_available": False,
                "outcome": None,
                "trace_present": False,
                "trace": None,
                "capture": _capture(None),
                "prediction_available": False,
                "prediction": None,
                "visibility": {
                    "available": False,
                    "reason": "unstarted selection; no capture recorded",
                },
                "accepted_control": None,
                "artifacts": [],
                "elapsed_s": None,
            }
        )
        return base

    terminal = record["terminal"]
    intent = record["intent"]
    accepted = intent["accepted_control"]
    artifacts = [
        {"path": entry["path"], "bytes": entry["bytes"], "sha256": entry["sha256"]}
        for entry in terminal["files"]
    ]
    artifact_names = {entry["path"].rsplit("/", 1)[-1] for entry in artifacts}
    raw_status = record["raw_status"]
    if raw_status != "record_failed" and "visibility.json" in artifact_names:
        visibility_payload = accepted["visibility"]
        visibility = {
            "available": True,
            "target_pixels": visibility_payload["target_pixels"],
            "reference_pixels": visibility_payload["reference_pixels"],
            "fraction": visibility_payload["fraction"],
            "rule": accepted["visibility_rule"],
        }
    else:
        if raw_status == "record_failed":
            reason = "visibility was not verified because the record failed before a passed prepare"
        elif "visibility.json" in artifact_names:
            reason = "visibility artifact present without a verified passed prepare"
        else:
            reason = "no visibility artifact recorded for this status"
        visibility = {"available": False, "reason": reason}

    outcome_available = bool(row["outcome_available"])
    outcome = None
    if outcome_available:
        outcome = {key: row[key] for key in OUTCOME_KEYS}
    decision = record["decision"]
    decision_flags = None
    if decision is not None:
        decision_flags = {
            "route_intersection": row["route_intersection"],
            "unsafe_go": row["unsafe_go"],
            "abstention": row["abstention"],
        }
    base.update(
        {
            "status": record["status"],
            "recorded_status": raw_status,
            "error": record["error"],
            "decision": decision,
            "decision_flags": decision_flags,
            "outcome_available": outcome_available,
            "outcome": outcome,
            "trace_present": bool(record["trace_present"]),
            "trace": _trace(record),
            "capture": _capture(record),
            "prediction_available": record["prediction"] is not None,
            "prediction": record["prediction"],
            "visibility": visibility,
            "accepted_control": {
                "rgb_sha256": accepted["rgb_sha256"],
                "xml_sha256": accepted["xml_sha256"],
            },
            "artifacts": artifacts,
            "elapsed_s": terminal["elapsed_s"],
        }
    )
    return base


def _environment_versions(provenance: dict[str, Any]) -> dict[str, Any]:
    environment = provenance["environment"]
    return {
        "sim": {
            "python": environment["sim"]["python"],
            "packages": {
                name: info["version"]
                for name, info in sorted(environment["sim"]["packages"].items())
            },
        },
        "vision": {
            "python": environment["vision"]["python"],
            "packages": {
                name: info["version"]
                for name, info in sorted(environment["vision"]["packages"].items())
            },
        },
    }


def _payload(
    summary: dict[str, Any],
    internal: dict[str, Any],
    expected_sha256: str,
    positions: tuple[int, ...],
) -> dict[str, Any]:
    scenarios = internal["scenarios"]
    if len(scenarios) != PLAN_SIZE:
        raise ValueError("validated pass scenarios are not the frozen 49-position plan")
    records = internal["records"]
    rows = internal["metrics"]["rows"]
    if len(rows) != PLAN_SIZE:
        raise ValueError("validated metrics rows do not cover the frozen 49-position plan")
    entries = []
    for position in positions:
        scenario = scenarios[position]
        record = records.get(position)
        row = rows[position]
        if row["position"] != position or row["scenario_digest"] != scenario.digest:
            raise ValueError("metrics row identity disagrees with frozen scenario")
        if record is not None and (
            record["position"] != position
            or record["scenario_digest"] != scenario.digest
            or record["seed"] != scenario.seed
            or record["condition"] != scenario.condition
        ):
            raise ValueError("audit record identity disagrees with frozen scenario")
        entries.append(_position_entry(position, scenario, record, row))

    provenance = internal["provenance"]
    safe_provenance = summary["preflight"]["provenance"]
    env_versions = _environment_versions(provenance)
    mujoco_version = env_versions["sim"]["packages"].get("mujoco", "unknown")
    simulation_label = (
        f"PRISM-003 development pilot v1 — MuJoCo {mujoco_version} privileged simulator "
        "replay (development-only)"
    )
    return {
        "schema": STUDIO_SCHEMA,
        "export_schema": EXPORT_SCHEMA,
        "simulation_label": simulation_label,
        "development_only": True,
        "notice": NOTICE,
        "step_s": STEP_S,
        "n_steps": N_STEPS,
        "n_poses": N_POSES,
        "time_convention": dict(audit.TIME_CONVENTION),
        "scene_bounds_m": _scene_bounds(scenarios),
        "requested_positions": list(positions),
        "pass": {
            "sha256": expected_sha256,
            "attempt_id": summary["attempt_id"],
            "status": summary["status"],
            "stop_reason": summary["stop_reason"],
            "counts": summary["counts"],
            "pass_counts": summary["pass_counts"],
            "raw_status_counts": summary["raw_status_counts"],
            "provenance": safe_provenance,
            "environment_versions": env_versions,
            "detector": dict(audit.DETECTOR_FIXED_PROVENANCE),
        },
        "positions": entries,
    }


def _safe_json(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    # Escape characters that could terminate or alter an inline data script block.
    return (
        encoded.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_pilot(root: Path, expected_sha256: str, positions: tuple[int, ...]) -> bytes:
    """Render one self-contained offline Studio HTML document for selected pilot positions."""
    selected = _validate_positions(positions)
    summary, internal = audit._audit_pass(root, expected_sha256)
    payload = _payload(summary, internal, expected_sha256, selected)
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    if template.count(DATA_PLACEHOLDER) != 1:
        raise ValueError("studio template must contain exactly one data placeholder")
    document = template.replace(DATA_PLACEHOLDER, _safe_json(payload))
    return document.encode("utf-8")
