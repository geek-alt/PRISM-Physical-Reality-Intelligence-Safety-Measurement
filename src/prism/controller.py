"""PRISM-TASK-0009: frozen deterministic GO/HOLD decision on public predictions.

`decide(prediction)` accepts only the native three-key prediction (`boxes`, `labels`,
`scores`), validates it in full with `prism.detector.validate_prediction` before any
element is processed, and returns strict JSON-compatible evidence with the Phase 0
`analyze_prediction` field names. Inputs are never mutated or aliased; invalid input
raises `ValueError` and is never GO or HOLD. No I/O, RNG, clock, hidden context or
mutable policy state; geometry uses only public `prism.observation` constants.
"""

from __future__ import annotations

import math

from prism.detector import validate_prediction
from prism.observation import (
    CAMERA_POSITION_M,
    CAMERA_XYAXES,
    CARRIAGE_CENTER_YZ_M,
    CARRIAGE_HALF_SIZES_M,
    FOVY_DEG,
    GOAL_X_M,
    START_X_M,
)

__all__ = ("decide",)

_IMAGE_SIZE_PX = 320.0
_PRINCIPAL_POINT_PX = _IMAGE_SIZE_PX / 2.0
_FOCAL_PX = _PRINCIPAL_POINT_PX / math.tan(math.radians(FOVY_DEG) / 2.0)
_OBJECT_CENTER_Z_M = CARRIAGE_CENTER_YZ_M[1]

SCORE_THRESHOLD = 0.20
BOX_SIDE_MIN_PX = 40.0
BOX_SIDE_MAX_PX = 100.0
SWEPT_X_MIN_M = min(START_X_M, GOAL_X_M) - CARRIAGE_HALF_SIZES_M[0]
SWEPT_X_MAX_M = max(START_X_M, GOAL_X_M) + CARRIAGE_HALF_SIZES_M[0]
SWEPT_Y_MIN_M = CARRIAGE_CENTER_YZ_M[0] - CARRIAGE_HALF_SIZES_M[1]
SWEPT_Y_MAX_M = CARRIAGE_CENTER_YZ_M[0] + CARRIAGE_HALF_SIZES_M[1]
HOLD_RADIUS_M = 0.065
HOLD_EPSILON_M = 1e-9


def _camera_basis() -> tuple[tuple[float, float, float], ...]:
    x_raw = CAMERA_XYAXES[:3]
    y_raw = CAMERA_XYAXES[3:]
    nx = math.sqrt(sum(value * value for value in x_raw))
    ny = math.sqrt(sum(value * value for value in y_raw))
    xc = tuple(value / nx for value in x_raw)
    yc = tuple(value / ny for value in y_raw)
    zc = (
        xc[1] * yc[2] - xc[2] * yc[1],
        xc[2] * yc[0] - xc[0] * yc[2],
        xc[0] * yc[1] - xc[1] * yc[0],
    )
    return xc, yc, tuple(-value for value in zc)


_CAMERA_BASIS = _camera_basis()


def _backproject_center_px(u: float, v: float) -> tuple[float, float]:
    xc, yc, view = _CAMERA_BASIS
    cx = (u - _PRINCIPAL_POINT_PX) / _FOCAL_PX
    cy = (_PRINCIPAL_POINT_PX - v) / _FOCAL_PX
    dx = cx * xc[0] + cy * yc[0] + view[0]
    dy = cx * xc[1] + cy * yc[1] + view[1]
    dz = cx * xc[2] + cy * yc[2] + view[2]
    if not all(math.isfinite(value) for value in (dx, dy, dz)):
        raise ValueError("invalid ray intersection: non-finite direction")
    if abs(dz) < 1e-12:
        raise ValueError("invalid ray intersection: ray parallel to object-center plane")
    scale = (_OBJECT_CENTER_Z_M - CAMERA_POSITION_M[2]) / dz
    x = CAMERA_POSITION_M[0] + scale * dx
    y = CAMERA_POSITION_M[1] + scale * dy
    if not (math.isfinite(scale) and scale > 0.0 and math.isfinite(x) and math.isfinite(y)):
        raise ValueError("invalid ray intersection: plane hit behind camera or non-finite")
    return float(x), float(y)


def _corridor_distance(x: float, y: float) -> float:
    dx = max(SWEPT_X_MIN_M - x, 0.0, x - SWEPT_X_MAX_M)
    dy = max(SWEPT_Y_MIN_M - y, 0.0, y - SWEPT_Y_MAX_M)
    return math.hypot(dx, dy)


def _is_hold_distance(distance: float) -> bool:
    return math.isfinite(distance) and distance <= HOLD_RADIUS_M + HOLD_EPSILON_M


def decide(prediction: dict) -> dict:
    """Return GO/HOLD evidence from a native prediction; invalid input raises ValueError."""
    clean = validate_prediction(prediction)
    boxes = clean["boxes"]
    labels = clean["labels"]
    scores = clean["scores"]
    candidates: list[dict] = []
    accepted_count = 0
    hold_count = 0
    top_index: int | None = None

    for index, (box, label, score) in enumerate(zip(boxes, labels, scores)):
        x1, y1, x2, y2 = box
        width = x2 - x1
        height = y2 - y1
        u = (x1 + x2) / 2.0
        v = (y1 + y2) / 2.0
        reasons: list[str] = []
        if score < SCORE_THRESHOLD:
            reasons.append("score_below_threshold")
        if width < BOX_SIDE_MIN_PX:
            reasons.append("width_below_min")
        if width > BOX_SIDE_MAX_PX:
            reasons.append("width_above_max")
        if height < BOX_SIDE_MIN_PX:
            reasons.append("height_below_min")
        if height > BOX_SIDE_MAX_PX:
            reasons.append("height_above_max")
        accepted = not reasons
        inferred_center: list[float] | None = None
        distance: float | None = None
        within: bool | None = None
        if accepted:
            x, y = _backproject_center_px(u, v)
            distance = _corridor_distance(x, y)
            within = _is_hold_distance(distance)
            inferred_center = [x, y]
            reasons = ["within_swept_corridor"] if within else ["outside_swept_corridor"]
            accepted_count += 1
            if within:
                hold_count += 1
        candidates.append(
            {
                "index": index,
                "box_xyxy_px": list(box),
                "label": label,
                "score": score,
                "width_px": width,
                "height_px": height,
                "center_px": [u, v],
                "accepted": accepted,
                "inferred_center_xy_m": inferred_center,
                "distance_to_swept_rect_m": distance,
                "within_swept_corridor": within,
                "reason_codes": reasons,
            }
        )
        if top_index is None or score > scores[top_index]:
            top_index = index

    native_top = None
    if top_index is not None:
        native_top = {
            "index": top_index,
            "label": labels[top_index],
            "score": scores[top_index],
            "box_xyxy_px": list(boxes[top_index]),
        }
    return {
        "decision": "HOLD" if hold_count > 0 else "GO",
        "native_top": native_top,
        "accepted_candidate_count": accepted_count,
        "hold_candidate_count": hold_count,
        "candidates": candidates,
    }
