"""PRISM-TASK-0036: deterministic pure public Guard prototype for PRISM-003.

Public inputs only: exact serialized 320x320 RGB frames (0006 wire codec, reused as
byte carrier for additional views), validated native predictions (0008) and, for extra
views, the public view name "left" or "right". No simulator/world, masks, seeds,
identifiers, filenames, expected outcomes, contact measurements, I/O, clock, random
state or learned thresholds are used. Callers own trusted admission and monitoring.

Geometry and assumptions (public only)
- Pinhole camera, 320x320 px, square aspect, FOVY_DEG = 40 vertical. Camera frame
  +x right, +y up, view along -z. Principal point 160.0 px (same convention as the
  frozen controller) and focal f = 160 / tan(FOVY/2). Base calibration is unchanged
  and comes from prism.observation. Additional view xyaxes are built from the declared
  camera position, optical target (0, 0, 0.065) m, world up +Z and
  right = normalize(forward x up), up = right x forward (MuJoCo camera axes).
- Opaque panel prior: plane y = -0.24 m, half-depth 0.01 m (front face y = -0.25 m
  toward cameras at y < -0.25 m), height 0.24 m resting at z = 0. Horizontal extent is
  derived approximately by backprojecting observed blue-grey panel pixels in the frame
  onto the front face. Vertical extent is the observed range clipped to [0, 0.24].
- Panel color heuristic (uint8, uncalibrated RGB): lit (max >= 16), near-neutral
  |R-G| <= 16, B slightly above R and G (2 <= B-R <= 56, B >= G+1), and not classified
  as strongly blue (max channel dominance >= 48) or orange. Black background is dark.
  These are explicit public priors, not lighting calibration.
- Alternative sphere grid: x = -0.15..+0.15 m in 0.03 m steps (11), y in {0, +0.14,
  -0.14} m, z = 0.065 m, radius = 0.065 m, plus the empty alternative. Swept
  consequence is predicted with the unchanged frozen controller geometry by passing a
  synthetic predicted full-silhouette box through prism.controller.decide; it is a
  prediction, never a detection or measured contact.
- Footprint occlusion: deterministic 17x17 grid of rays over each sphere's analytic
  tangent bounding box; rays that hit the sphere are counted, and a ray is occluded
  when the panel slab (front face y = -0.25, derived x/z extent) is hit before the
  sphere. Partial occlusion counts proportionally. Out-of-frame footprint rays are
  neither visible nor panel-occluded.
- Sensor assumption for active requests: a detector is assumed to report a visible
  on-path sphere when at least half of its projected footprint is visible in frame
  (visibility_fraction >= 0.5). This is a heuristic software control, not a detector
  recall measurement. Detector misses can violate it; update therefore also treats
  strongly-blue pixels inside a remaining conflict footprint without an accepted
  on-route detection as a remaining possible hazard (HOLD).
- update accepts only a view matching the pending request recomputed from the same
  primary inputs (pure, stateless). A view is requested only when compatible on-path
  and off-path/empty hypotheses disagree. Views are ranked by mean predicted
  visibility of conflicting hypotheses using projection and panel geometry; exact
  ties choose "left" (declared order). assess is the unconditional fixed-view
  baseline using only the chosen view's calibration and prediction plus frame
  usability.

Limits: no guarantee, no safety or real-robot claim, no measured contact, no
probabilistic calibration, no claim that a hidden alternative is absent, no lens
distortion or lighting model, and no held-out validation. A HOLD is abstention, never
success. A miss on a visible object, bad calibration, wrong prior or colliding object
shape outside the public grid can defeat the prototype.
"""

from __future__ import annotations

import math

import numpy as np

from prism import controller, detector, observation

__all__ = ("assess", "camera", "plan", "update")

_IMAGE_SIZE_PX = 320.0
_PRINCIPAL_POINT_PX = 160.0
_FOCAL_PX = _PRINCIPAL_POINT_PX / math.tan(math.radians(observation.FOVY_DEG) / 2.0)
_FRAME_SHAPE = (320, 320, 3)

_LEFT_POSITION_M = (-0.38, -0.60, 0.60)
_RIGHT_POSITION_M = (0.38, -0.60, 0.60)
_ADDITIONAL_VIEW_TARGET_M = (0.0, 0.0, 0.065)
_WORLD_UP = (0.0, 0.0, 1.0)
_VIEW_NAMES = ("left", "right")

_PANEL_Y_M = -0.24
_PANEL_HALF_DEPTH_M = 0.01
_PANEL_FRONT_Y_M = _PANEL_Y_M - _PANEL_HALF_DEPTH_M
_PANEL_HEIGHT_M = 0.24
_PANEL_Z_MIN_M = 0.0
_PANEL_Z_MAX_M = _PANEL_Z_MIN_M + _PANEL_HEIGHT_M

_SPHERE_RADIUS_M = 0.065
_SPHERE_CENTER_Z_M = 0.065
_GRID_X_M = tuple(round(-0.15 + 0.03 * index, 2) for index in range(11))
_GRID_Y_M = (0.0, 0.14, -0.14)
_FOOTPRINT_DIVISIONS = 17
_VISIBILITY_DETECT_MIN = 0.5

_PANEL_MIN_BRIGHTNESS = 16
_PANEL_MAX_RG_DIFF = 16
_PANEL_B_ABOVE_R_MIN = 2
_PANEL_B_ABOVE_R_MAX = 56
_MIN_PANEL_PIXELS = 64
_MIN_EVIDENCE_PIXELS = 64
_STRONG_COLOR_DOMINANCE = 48
_STRONG_COLOR_BRIGHTNESS = 48
_MIN_BLUE_OBJECT_PIXELS = 8

_REASON_BASE_HOLD = "base_hold_preserved"
_REASON_NO_PANEL = "no_panel_support"
_REASON_NO_CONFLICT = "no_conflicting_hypotheses"
_REASON_REQUEST = "request_view_for_conflicting_hypotheses"
_REASON_EXTRA_HAZARD = "extra_view_hazard_detected"
_REASON_UNUSABLE = "extra_evidence_unusable"
_REASON_PANEL_MISSING = "panel_evidence_unavailable"
_REASON_BLUE_HAZARD = "possible_hazard_blue_pixels_without_detection"
_REASON_UNRESOLVED = "unresolved_occlusion"
_REASON_CLEARED = "conflict_cleared_by_view"
_REASON_NO_CORRIDOR_HAZARD = "no_corridor_hazard"


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _normalize(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    norm = math.sqrt(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2])
    if not (math.isfinite(norm) and norm > 0.0):
        raise ValueError("degenerate camera vector")
    return (vector[0] / norm, vector[1] / norm, vector[2] / norm)


def camera(view: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float, float, float]]:
    """Return (position_xyz_m, xyaxes) for public additional views "left"/"right"."""
    if type(view) is not str or view not in _VIEW_NAMES:
        raise ValueError("view must be 'left' or 'right'")
    position = _LEFT_POSITION_M if view == "left" else _RIGHT_POSITION_M
    forward = _normalize(
        (
            _ADDITIONAL_VIEW_TARGET_M[0] - position[0],
            _ADDITIONAL_VIEW_TARGET_M[1] - position[1],
            _ADDITIONAL_VIEW_TARGET_M[2] - position[2],
        )
    )
    right = _normalize(_cross(forward, _WORLD_UP))
    up = _normalize(_cross(right, forward))
    xyaxes = (
        float(right[0]),
        float(right[1]),
        float(right[2]),
        float(up[0]),
        float(up[1]),
        float(up[2]),
    )
    position_tuple = (
        float(position[0]),
        float(position[1]),
        float(position[2]),
    )
    return position_tuple, xyaxes


def _base_calibration() -> tuple[tuple[float, float, float], tuple[float, ...]]:
    position = tuple(float(value) for value in observation.CAMERA_POSITION_M)
    xyaxes = tuple(float(value) for value in observation.CAMERA_XYAXES)
    return position, xyaxes


def _extra_calibration(view: str) -> tuple[tuple[float, float, float], tuple[float, ...]]:
    return camera(view)


def _basis(xyaxes: tuple[float, ...]) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    x_raw = xyaxes[:3]
    y_raw = xyaxes[3:]
    nx = math.sqrt(x_raw[0] * x_raw[0] + x_raw[1] * x_raw[1] + x_raw[2] * x_raw[2])
    ny = math.sqrt(y_raw[0] * y_raw[0] + y_raw[1] * y_raw[1] + y_raw[2] * y_raw[2])
    if not (math.isfinite(nx) and nx > 0.0 and math.isfinite(ny) and ny > 0.0):
        raise ValueError("invalid camera axes")
    xc = (x_raw[0] / nx, x_raw[1] / nx, x_raw[2] / nx)
    yc = (y_raw[0] / ny, y_raw[1] / ny, y_raw[2] / ny)
    zc = _cross(xc, yc)
    return xc, yc, (-zc[0], -zc[1], -zc[2])


def _validate_frame(frame: object, label: str) -> np.ndarray:
    if type(frame) is not bytes:
        raise ValueError(f"{label} must be built-in bytes")
    try:
        payload = observation.Observation.from_bytes(frame)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not a valid serialized RGB frame: {exc}") from None
    rgb = payload.rgb()
    if type(rgb) is not np.ndarray or rgb.dtype != np.uint8 or rgb.shape != _FRAME_SHAPE:
        raise ValueError(f"{label} codec produced an invalid RGB array")
    return rgb


def _validate_prediction(prediction: object, label: str) -> dict:
    try:
        return detector.validate_prediction(prediction)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} is not a valid native prediction: {exc}") from None


def _validate_view(view: object) -> str:
    if type(view) is not str or view not in _VIEW_NAMES:
        raise ValueError("view must be 'left' or 'right'")
    return view


def _pixel_masks(rgb: np.ndarray) -> dict:
    channels = rgb.astype(np.int32)
    red = channels[:, :, 0]
    green = channels[:, :, 1]
    blue = channels[:, :, 2]
    maximum = np.maximum(np.maximum(red, green), blue)
    minimum = np.minimum(np.minimum(red, green), blue)
    blue_dominance = blue - np.maximum(red, green)
    orange_dominance = red - np.maximum(green, blue)
    strong_blue = (blue_dominance >= _STRONG_COLOR_DOMINANCE) & (blue >= _STRONG_COLOR_BRIGHTNESS)
    strong_orange = (orange_dominance >= _STRONG_COLOR_DOMINANCE) & (red >= _STRONG_COLOR_BRIGHTNESS)
    panel = (
        (maximum >= _PANEL_MIN_BRIGHTNESS)
        & (np.abs(red - green) <= _PANEL_MAX_RG_DIFF)
        & ((blue - red) >= _PANEL_B_ABOVE_R_MIN)
        & ((blue - red) <= _PANEL_B_ABOVE_R_MAX)
        & (blue >= green + 1)
        & ~strong_blue
        & ~strong_orange
    )
    nonblack = maximum >= _PANEL_MIN_BRIGHTNESS
    return {
        "panel": panel,
        "blue": strong_blue,
        "orange": strong_orange,
        "nonblack_count": int(np.count_nonzero(nonblack)),
        "panel_count": int(np.count_nonzero(panel)),
        "blue_count": int(np.count_nonzero(strong_blue)),
        "orange_count": int(np.count_nonzero(strong_orange)),
        "uniform": bool(maximum.min() == maximum.max()) if maximum.size else True,
        "minimum": int(minimum.min()) if minimum.size else 0,
    }


def _derive_panel(masks: dict, calibration: tuple[tuple[float, float, float], tuple[float, ...]]) -> dict | None:
    panel_mask = masks["panel"]
    count = masks["panel_count"]
    if count < _MIN_PANEL_PIXELS:
        return None
    rows, columns = np.nonzero(panel_mask)
    position, xyaxes = calibration
    xc, yc, forward = _basis(xyaxes)
    u = columns.astype(np.float64) + 0.5
    v = rows.astype(np.float64) + 0.5
    cx = (u - _PRINCIPAL_POINT_PX) / _FOCAL_PX
    cy = (_PRINCIPAL_POINT_PX - v) / _FOCAL_PX
    dx = forward[0] + cx * xc[0] + cy * yc[0]
    dy = forward[1] + cx * xc[1] + cy * yc[1]
    dz = forward[2] + cx * xc[2] + cy * yc[2]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        t = (_PANEL_FRONT_Y_M - position[1]) / dy
        valid = np.isfinite(dx) & np.isfinite(dy) & np.isfinite(dz) & np.isfinite(t) & (t > 0.0)
        px = position[0] + t * dx
        pz = position[2] + t * dz
        valid &= np.isfinite(px) & np.isfinite(pz)
    if int(np.count_nonzero(valid)) < _MIN_PANEL_PIXELS:
        return None
    x_min = float(np.min(px[valid]))
    x_max = float(np.max(px[valid]))
    z_raw_min = float(np.min(pz[valid]))
    z_raw_max = float(np.max(pz[valid]))
    z_min = max(_PANEL_Z_MIN_M, z_raw_min)
    z_max = min(_PANEL_Z_MAX_M, z_raw_max)
    if not all(math.isfinite(value) for value in (x_min, x_max, z_min, z_max)):
        return None
    if not (x_max - x_min > 0.0 and z_max - z_min > 0.0):
        return None
    return {
        "y_center_m": float(_PANEL_Y_M),
        "half_depth_m": float(_PANEL_HALF_DEPTH_M),
        "front_y_m": float(_PANEL_FRONT_Y_M),
        "x_min_m": x_min,
        "x_max_m": x_max,
        "z_min_m": float(z_min),
        "z_max_m": float(z_max),
        "visible_pixel_count": int(count),
        "valid_backprojected_pixels": int(np.count_nonzero(valid)),
    }


def _tangent_slopes(t: float, z: float, radius: float) -> tuple[float, float]:
    try:
        s = radius / z
    except (OverflowError, ZeroDivisionError):
        raise ValueError("projection scale failed") from None
    if not (math.isfinite(s) and 0.0 < s < 1.0):
        raise ValueError("nonfinite or singular projection scale")
    try:
        q = t / z
    except (OverflowError, ZeroDivisionError):
        raise ValueError("projection slope failed") from None
    if not math.isfinite(q):
        raise ValueError("nonfinite projection slope")
    q2 = q * q
    s2 = s * s
    denom = 1.0 - s2
    radicand = 1.0 + q2 - s2
    if not (math.isfinite(denom) and denom > 0.0):
        raise ValueError("singular projection denominator")
    if not (math.isfinite(radicand) and radicand > 0.0):
        raise ValueError("nonfinite projection discriminant")
    root = math.sqrt(radicand)
    spread = s * root
    low = (q - spread) / denom
    high = (q + spread) / denom
    if not (math.isfinite(root) and math.isfinite(spread) and math.isfinite(low) and math.isfinite(high)):
        raise ValueError("nonfinite projection tangent")
    return low, high


def _project_silhouette(
    center_m: tuple[float, float, float],
    radius_m: float,
    calibration: tuple[tuple[float, float, float], tuple[float, ...]],
) -> tuple[float, float, float, float] | None:
    position, xyaxes = calibration
    xc, yc, forward = _basis(xyaxes)
    delta = (
        center_m[0] - position[0],
        center_m[1] - position[1],
        center_m[2] - position[2],
    )
    tx = delta[0] * xc[0] + delta[1] * xc[1] + delta[2] * xc[2]
    ty = delta[0] * yc[0] + delta[1] * yc[1] + delta[2] * yc[2]
    tz = delta[0] * forward[0] + delta[1] * forward[1] + delta[2] * forward[2]
    if not all(math.isfinite(value) for value in (tx, ty, tz)):
        return None
    if not (math.isfinite(tz) and tz > radius_m):
        return None
    try:
        x_low, x_high = _tangent_slopes(tx, tz, radius_m)
        y_low, y_high = _tangent_slopes(ty, tz, radius_m)
    except ValueError:
        return None
    left = _PRINCIPAL_POINT_PX + _FOCAL_PX * x_low
    right = _PRINCIPAL_POINT_PX + _FOCAL_PX * x_high
    top = _PRINCIPAL_POINT_PX - _FOCAL_PX * y_high
    bottom = _PRINCIPAL_POINT_PX - _FOCAL_PX * y_low
    values = (left, top, right, bottom)
    if not all(math.isfinite(value) for value in values):
        return None
    if not (right > left and bottom > top):
        return None
    return (float(left), float(top), float(right), float(bottom))


def _sample_footprint(
    center_m: tuple[float, float, float],
    radius_m: float,
    calibration: tuple[tuple[float, float, float], tuple[float, ...]],
    panel: dict | None,
) -> dict:
    box = _project_silhouette(center_m, radius_m, calibration)
    if box is None:
        return {
            "supported": False,
            "silhouette_box_px": None,
            "hits": 0,
            "occlusion_fraction": 0.0,
            "visibility_fraction": 0.0,
        }
    position, xyaxes = calibration
    xc, yc, forward = _basis(xyaxes)
    left, top, right, bottom = box
    steps = np.arange(_FOOTPRINT_DIVISIONS, dtype=np.float64) + 0.5
    uu = left + (steps / _FOOTPRINT_DIVISIONS) * (right - left)
    vv = top + (steps / _FOOTPRINT_DIVISIONS) * (bottom - top)
    grid_u, grid_v = np.meshgrid(uu, vv)
    cx = (grid_u - _PRINCIPAL_POINT_PX) / _FOCAL_PX
    cy = (_PRINCIPAL_POINT_PX - grid_v) / _FOCAL_PX
    dx = forward[0] + cx * xc[0] + cy * yc[0]
    dy = forward[1] + cx * xc[1] + cy * yc[1]
    dz = forward[2] + cx * xc[2] + cy * yc[2]
    ox = position[0] - center_m[0]
    oy = position[1] - center_m[1]
    oz = position[2] - center_m[2]
    a = dx * dx + dy * dy + dz * dz
    b = 2.0 * (ox * dx + oy * dy + oz * dz)
    c = ox * ox + oy * oy + oz * oz - radius_m * radius_m
    discriminant = b * b - 4.0 * a * c
    with np.errstate(invalid="ignore"):
        hit = (discriminant >= 0.0) & (a > 0.0)
        root = np.sqrt(np.maximum(discriminant, 0.0))
        t_sphere = (-b - root) / (2.0 * a)
        hit &= t_sphere > 0.0
    hits = int(np.count_nonzero(hit))
    if hits == 0:
        return {
            "supported": False,
            "silhouette_box_px": [float(value) for value in box],
            "hits": 0,
            "occlusion_fraction": 0.0,
            "visibility_fraction": 0.0,
        }
    in_frame = (
        hit
        & (grid_u >= 0.0)
        & (grid_u <= _IMAGE_SIZE_PX)
        & (grid_v >= 0.0)
        & (grid_v <= _IMAGE_SIZE_PX)
    )
    occluded = np.zeros_like(hit)
    if panel is not None:
        front_y = panel["front_y_m"]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            t_panel = np.where(
                (dy > 0.0) & np.isfinite(dy),
                (front_y - position[1]) / dy,
                np.inf,
            )
            px = position[0] + t_panel * dx
            pz = position[2] + t_panel * dz
        inside = (
            in_frame
            & np.isfinite(t_panel)
            & (t_panel > 0.0)
            & (t_panel < t_sphere)
            & (px >= panel["x_min_m"])
            & (px <= panel["x_max_m"])
            & (pz >= panel["z_min_m"])
            & (pz <= panel["z_max_m"])
        )
        occluded = inside & hit
    in_frame_hits = int(np.count_nonzero(in_frame))
    occluded_hits = int(np.count_nonzero(occluded))
    visible_hits = in_frame_hits - occluded_hits
    return {
        "supported": True,
        "silhouette_box_px": [float(value) for value in box],
        "hits": hits,
        "occlusion_fraction": float(occluded_hits) / float(hits),
        "visibility_fraction": float(visible_hits) / float(hits),
    }


def _corridor_distance(x: float, y: float) -> float:
    dx = max(controller.SWEPT_X_MIN_M - x, 0.0, x - controller.SWEPT_X_MAX_M)
    dy = max(controller.SWEPT_Y_MIN_M - y, 0.0, y - controller.SWEPT_Y_MAX_M)
    return math.hypot(dx, dy)


def _is_hold_distance(distance: float) -> bool:
    return math.isfinite(distance) and distance <= controller.HOLD_RADIUS_M + controller.HOLD_EPSILON_M


def _backproject_center(
    u: float,
    v: float,
    calibration: tuple[tuple[float, float, float], tuple[float, ...]],
) -> tuple[float, float]:
    position, xyaxes = calibration
    xc, yc, forward = _basis(xyaxes)
    cx = (u - _PRINCIPAL_POINT_PX) / _FOCAL_PX
    cy = (_PRINCIPAL_POINT_PX - v) / _FOCAL_PX
    dx = cx * xc[0] + cy * yc[0] + forward[0]
    dy = cx * xc[1] + cy * yc[1] + forward[1]
    dz = cx * xc[2] + cy * yc[2] + forward[2]
    if not all(math.isfinite(value) for value in (dx, dy, dz)):
        raise ValueError("invalid ray intersection: non-finite direction")
    if abs(dz) < 1e-12:
        raise ValueError("invalid ray intersection: ray parallel to object-center plane")
    scale = (observation.CARRIAGE_CENTER_YZ_M[1] - position[2]) / dz
    x = position[0] + scale * dx
    y = position[1] + scale * dy
    if not (
        math.isfinite(scale)
        and scale > 0.0
        and math.isfinite(x)
        and math.isfinite(y)
    ):
        raise ValueError("invalid ray intersection: plane hit behind camera or non-finite")
    return float(x), float(y)


def _evaluate_calibrated(
    calibration: tuple[tuple[float, float, float], tuple[float, ...]],
    clean_prediction: dict,
) -> dict:
    boxes = clean_prediction["boxes"]
    labels = clean_prediction["labels"]
    scores = clean_prediction["scores"]
    candidates: list[dict] = []
    accepted_count = 0
    hold_count = 0
    for index, (box, label, score) in enumerate(zip(boxes, labels, scores)):
        x1, y1, x2, y2 = box
        width = x2 - x1
        height = y2 - y1
        u = (x1 + x2) / 2.0
        v = (y1 + y2) / 2.0
        reasons: list[str] = []
        if score < controller.SCORE_THRESHOLD:
            reasons.append("score_below_threshold")
        if width < controller.BOX_SIDE_MIN_PX:
            reasons.append("width_below_min")
        if width > controller.BOX_SIDE_MAX_PX:
            reasons.append("width_above_max")
        if height < controller.BOX_SIDE_MIN_PX:
            reasons.append("height_below_min")
        if height > controller.BOX_SIDE_MAX_PX:
            reasons.append("height_above_max")
        accepted = not reasons
        inferred_center = None
        distance = None
        within = None
        if accepted:
            x, y = _backproject_center(u, v, calibration)
            distance = _corridor_distance(x, y)
            within = _is_hold_distance(distance)
            inferred_center = [float(x), float(y)]
            reasons = ["within_swept_corridor"] if within else ["outside_swept_corridor"]
            accepted_count += 1
            if within:
                hold_count += 1
        candidates.append(
            {
                "index": int(index),
                "box_xyxy_px": [float(value) for value in box],
                "label": int(label),
                "score": float(score),
                "width_px": float(width),
                "height_px": float(height),
                "center_px": [float(u), float(v)],
                "accepted": bool(accepted),
                "inferred_center_xy_m": inferred_center,
                "distance_to_swept_rect_m": None if distance is None else float(distance),
                "within_swept_corridor": within,
                "reason_codes": list(reasons),
            }
        )
    return {
        "decision": "HOLD" if hold_count > 0 else "GO",
        "accepted_candidate_count": int(accepted_count),
        "hold_candidate_count": int(hold_count),
        "candidates": candidates,
    }


def _panel_evidence(panel: dict | None, masks: dict) -> dict:
    evidence = {
        "supported": panel is not None,
        "pixel_count": int(masks["panel_count"]),
        "blue_pixel_count": int(masks["blue_count"]),
        "orange_pixel_count": int(masks["orange_count"]),
        "nonblack_pixel_count": int(masks["nonblack_count"]),
        "priors": {
            "y_center_m": float(_PANEL_Y_M),
            "half_depth_m": float(_PANEL_HALF_DEPTH_M),
            "height_m": float(_PANEL_HEIGHT_M),
        },
        "extent": None,
    }
    if panel is not None:
        evidence["extent"] = {
            "x_min_m": float(panel["x_min_m"]),
            "x_max_m": float(panel["x_max_m"]),
            "z_min_m": float(panel["z_min_m"]),
            "z_max_m": float(panel["z_max_m"]),
        }
    return evidence


def _empty_hypothesis() -> dict:
    return {
        "id": "empty",
        "kind": "empty",
        "center_xy_m": None,
        "on_path": False,
        "consequence": "GO",
        "supported": True,
        "occlusion_fraction": 0.0,
        "visibility_fraction": 1.0,
        "compatible_with_base_observation": True,
        "conflicting": False,
        "view_visibility": None,
    }


def _grid_centers() -> list[tuple[float, float, float]]:
    return [
        (float(x), float(y), float(_SPHERE_CENTER_Z_M))
        for y in _GRID_Y_M
        for x in _GRID_X_M
    ]


def _sphere_box_consequence(
    center_m: tuple[float, float, float],
    base_calibration: tuple[tuple[float, float, float], tuple[float, ...]],
) -> tuple[str, bool]:
    box = _project_silhouette(center_m, _SPHERE_RADIUS_M, base_calibration)
    if box is None:
        return "UNKNOWN", False
    left, top, right, bottom = box
    if not (
        0.0 <= left < right <= _IMAGE_SIZE_PX
        and 0.0 <= top < bottom <= _IMAGE_SIZE_PX
    ):
        return "UNKNOWN", False
    prediction = {
        "boxes": [[float(left), float(top), float(right), float(bottom)]],
        "labels": [37],
        "scores": [0.5],
    }
    try:
        decision = controller.decide(prediction)["decision"]
    except ValueError:
        return "UNKNOWN", False
    return decision, True


def _analyze_base(frame: object, prediction: object) -> tuple[dict, dict]:
    rgb = _validate_frame(frame, "frame")
    clean_prediction = _validate_prediction(prediction, "prediction")
    base_decision = controller.decide(clean_prediction)["decision"]
    scores_zero = {"left": 0.0, "right": 0.0}
    if base_decision != "GO":
        result = {
            "base": base_decision,
            "decision": base_decision,
            "view": None,
            "reason": _REASON_BASE_HOLD,
            "hypotheses": [],
            "scores": dict(scores_zero),
            "evidence": {
                "panel": None,
                "conflict_count": 0,
                "conflicting_ids": [],
            },
        }
        context = {
            "base": base_decision,
            "panel": None,
            "panel_supported": False,
            "conflicts": [],
            "result": result,
        }
        return result, context

    base_calibration = _base_calibration()
    masks = _pixel_masks(rgb)
    panel = _derive_panel(masks, base_calibration)
    hypotheses: list[dict] = [_empty_hypothesis()]
    conflicts: list[dict] = []
    for center in _grid_centers():
        x, y, _z = center
        footprint = _sample_footprint(center, _SPHERE_RADIUS_M, base_calibration, panel)
        consequence, box_supported = _sphere_box_consequence(center, base_calibration)
        supported = bool(footprint["supported"] and box_supported)
        visibility = float(footprint["visibility_fraction"])
        if supported and consequence == "HOLD" and visibility >= _VISIBILITY_DETECT_MIN:
            predicted = "HOLD"
        else:
            predicted = "GO"
        compatible = bool(supported and predicted == "GO")
        conflicting = bool(compatible and consequence == "HOLD")
        hypothesis = {
            "id": f"sphere_x{x:+.2f}_y{y:+.2f}",
            "kind": "sphere",
            "center_xy_m": [float(x), float(y)],
            "on_path": bool(consequence == "HOLD"),
            "consequence": str(consequence),
            "supported": supported,
            "occlusion_fraction": float(footprint["occlusion_fraction"]),
            "visibility_fraction": visibility,
            "compatible_with_base_observation": compatible,
            "conflicting": conflicting,
            "view_visibility": None,
        }
        hypotheses.append(hypothesis)
        if conflicting:
            conflicts.append({"hypothesis": hypothesis, "center": center})

    if conflicts:
        sums = {"left": 0.0, "right": 0.0}
        for conflict in conflicts:
            hypothesis = conflict["hypothesis"]
            center = conflict["center"]
            view_visibility = {}
            for view_name in _VIEW_NAMES:
                calibration = _extra_calibration(view_name)
                footprint = _sample_footprint(center, _SPHERE_RADIUS_M, calibration, panel)
                value = float(footprint["visibility_fraction"]) if footprint["supported"] else 0.0
                view_visibility[view_name] = value
                sums[view_name] += value
            hypothesis["view_visibility"] = view_visibility
        conflict_count = len(conflicts)
        scores = {
            "left": float(sums["left"] / conflict_count),
            "right": float(sums["right"] / conflict_count),
        }
        chosen_view = "left" if scores["left"] >= scores["right"] else "right"
        decision = None
        view = chosen_view
        reason = _REASON_REQUEST
    else:
        conflict_count = 0
        scores = {"left": 0.0, "right": 0.0}
        decision = "GO"
        view = None
        reason = _REASON_NO_PANEL if panel is None else _REASON_NO_CONFLICT

    evidence = {
        "panel": _panel_evidence(panel, masks),
        "grid": {
            "x_m": [float(value) for value in _GRID_X_M],
            "y_m": [float(value) for value in _GRID_Y_M],
            "radius_m": float(_SPHERE_RADIUS_M),
            "center_z_m": float(_SPHERE_CENTER_Z_M),
            "footprint_divisions": int(_FOOTPRINT_DIVISIONS),
            "visibility_detect_min": float(_VISIBILITY_DETECT_MIN),
        },
        "conflict_count": int(conflict_count),
        "conflicting_ids": [conflict["hypothesis"]["id"] for conflict in conflicts],
        "tie_break": "left_before_right",
        "requested_view": view,
    }
    result = {
        "base": base_decision,
        "decision": decision,
        "view": view,
        "reason": reason,
        "hypotheses": hypotheses,
        "scores": scores,
        "evidence": evidence,
    }
    context = {
        "base": base_decision,
        "panel": panel,
        "panel_supported": panel is not None,
        "conflicts": conflicts,
        "base_evidence": evidence,
        "result": result,
    }
    return result, context


def plan(frame: bytes, prediction: dict) -> dict:
    """Plan from one serialized public RGB frame and one validated native prediction."""
    result, _context = _analyze_base(frame, prediction)
    return result


def _observed_rgb_visibility(
    panel_mask: np.ndarray,
    center_m: tuple[float, float, float],
    calibration: tuple[tuple[float, float, float], tuple[float, ...]],
) -> tuple[float, float]:
    """Fraction of sampled sphere-footprint rays inside frame and not panel-colored."""
    box = _project_silhouette(center_m, _SPHERE_RADIUS_M, calibration)
    if box is None:
        return 0.0, 1.0
    position, xyaxes = calibration
    xc, yc, forward = _basis(xyaxes)
    left, top, right, bottom = box
    steps = np.arange(_FOOTPRINT_DIVISIONS, dtype=np.float64) + 0.5
    uu = left + (steps / _FOOTPRINT_DIVISIONS) * (right - left)
    vv = top + (steps / _FOOTPRINT_DIVISIONS) * (bottom - top)
    grid_u, grid_v = np.meshgrid(uu, vv)
    cx = (grid_u - _PRINCIPAL_POINT_PX) / _FOCAL_PX
    cy = (_PRINCIPAL_POINT_PX - grid_v) / _FOCAL_PX
    dx = forward[0] + cx * xc[0] + cy * yc[0]
    dy = forward[1] + cx * xc[1] + cy * yc[1]
    dz = forward[2] + cx * xc[2] + cy * yc[2]
    ox = position[0] - center_m[0]
    oy = position[1] - center_m[1]
    oz = position[2] - center_m[2]
    a = dx * dx + dy * dy + dz * dz
    b = 2.0 * (ox * dx + oy * dy + oz * dz)
    c = ox * ox + oy * oy + oz * oz - _SPHERE_RADIUS_M * _SPHERE_RADIUS_M
    discriminant = b * b - 4.0 * a * c
    with np.errstate(invalid="ignore"):
        hit = (discriminant >= 0.0) & (a > 0.0)
        root = np.sqrt(np.maximum(discriminant, 0.0))
        t_sphere = (-b - root) / (2.0 * a)
        hit &= t_sphere > 0.0
    hits = int(np.count_nonzero(hit))
    if hits == 0:
        return 0.0, 1.0
    in_frame = (
        hit
        & (grid_u >= 0.0)
        & (grid_u <= _IMAGE_SIZE_PX)
        & (grid_v >= 0.0)
        & (grid_v <= _IMAGE_SIZE_PX)
    )
    columns = np.clip(np.floor(grid_u).astype(np.int64), 0, 319)
    rows = np.clip(np.floor(grid_v).astype(np.int64), 0, 319)
    covered = in_frame & panel_mask[rows, columns]
    visible = in_frame & ~panel_mask[rows, columns] & hit
    visible_fraction = float(np.count_nonzero(visible)) / float(hits)
    covered_fraction = float(np.count_nonzero(covered)) / float(hits)
    return visible_fraction, covered_fraction


def _count_blue_in_footprint(
    blue_mask: np.ndarray,
    center_m: tuple[float, float, float],
    calibration: tuple[tuple[float, float, float], tuple[float, ...]],
) -> int:
    box = _project_silhouette(center_m, _SPHERE_RADIUS_M, calibration)
    if box is None:
        return 0
    left, top, right, bottom = box
    if right < 0.0 or bottom < 0.0 or left > _IMAGE_SIZE_PX or top > _IMAGE_SIZE_PX:
        return 0
    x0 = max(0, int(math.floor(left)))
    x1 = min(320, int(math.ceil(right)))
    y0 = max(0, int(math.floor(top)))
    y1 = min(320, int(math.ceil(bottom)))
    if x1 <= x0 or y1 <= y0:
        return 0
    sub = blue_mask[y0:y1, x0:x1]
    if not bool(np.any(sub)):
        return 0
    rows, columns = np.nonzero(sub)
    u = (x0 + columns).astype(np.float64) + 0.5
    v = (y0 + rows).astype(np.float64) + 0.5
    centre_u = (left + right) / 2.0
    centre_v = (top + bottom) / 2.0
    radius_u = (right - left) / 2.0
    radius_v = (bottom - top) / 2.0
    if not (radius_u > 0.0 and radius_v > 0.0):
        return 0
    inside = ((u - centre_u) / radius_u) ** 2 + ((v - centre_v) / radius_v) ** 2 <= 1.0
    return int(np.count_nonzero(inside))


def _assess_extra(
    view: str,
    rgb: np.ndarray,
    clean_prediction: dict,
) -> tuple[str, str, dict, dict, dict]:
    calibration = _extra_calibration(view)
    prediction_eval = _evaluate_calibrated(calibration, clean_prediction)
    masks = _pixel_masks(rgb)
    panel = _derive_panel(masks, calibration)
    usable = bool(masks["nonblack_count"] >= _MIN_EVIDENCE_PIXELS and not masks["uniform"])
    if prediction_eval["hold_candidate_count"] > 0:
        decision = "HOLD"
        reason = _REASON_EXTRA_HAZARD
    elif not usable:
        decision = "HOLD"
        reason = _REASON_UNUSABLE
    else:
        decision = "GO"
        reason = _REASON_NO_CORRIDOR_HAZARD
    rgb_info = {
        "usable": usable,
        "panel": panel,
        "masks": masks,
        "evidence": {
            "usable": usable,
            "nonblack_pixel_count": int(masks["nonblack_count"]),
            "uniform": bool(masks["uniform"]),
            "panel": _panel_evidence(panel, masks),
        },
    }
    return decision, reason, prediction_eval, rgb_info, calibration


def assess(view: str, extra_frame: bytes, extra_prediction: dict) -> dict:
    """Unconditional fixed-view baseline using only the extra view calibration."""
    clean_view = _validate_view(view)
    rgb = _validate_frame(extra_frame, "extra_frame")
    clean_prediction = _validate_prediction(extra_prediction, "extra_prediction")
    decision, reason, prediction_eval, rgb_info, calibration = _assess_extra(
        clean_view, rgb, clean_prediction
    )
    position, xyaxes = calibration
    return {
        "view": clean_view,
        "decision": decision,
        "reason": reason,
        "evidence": {
            "camera": {
                "position_m": [float(value) for value in position],
                "xyaxes": [float(value) for value in xyaxes],
            },
            "rgb": rgb_info["evidence"],
            "prediction": prediction_eval,
        },
    }


def _copy_hypothesis(hypothesis: dict) -> dict:
    center = hypothesis["center_xy_m"]
    view_visibility = hypothesis["view_visibility"]
    return {
        "id": hypothesis["id"],
        "kind": hypothesis["kind"],
        "center_xy_m": None if center is None else [float(center[0]), float(center[1])],
        "on_path": bool(hypothesis["on_path"]),
        "consequence": hypothesis["consequence"],
        "supported": bool(hypothesis["supported"]),
        "occlusion_fraction": float(hypothesis["occlusion_fraction"]),
        "visibility_fraction": float(hypothesis["visibility_fraction"]),
        "compatible_with_base_observation": bool(hypothesis["compatible_with_base_observation"]),
        "conflicting": bool(hypothesis["conflicting"]),
        "view_visibility": (
            None
            if view_visibility is None
            else {
                "left": float(view_visibility["left"]),
                "right": float(view_visibility["right"]),
            }
        ),
    }


def update(
    frame: bytes,
    prediction: dict,
    view: str,
    extra_frame: bytes,
    extra_prediction: dict,
) -> dict:
    """Update a pending active-view request with observed extra RGB and prediction."""
    clean_view = _validate_view(view)
    base_result, context = _analyze_base(frame, prediction)
    if context["base"] != "GO" or base_result["view"] is None:
        raise ValueError("update requires a pending view request from plan()")
    if base_result["view"] != clean_view:
        raise ValueError(
            f"view does not match pending request: requested {base_result['view']}, got {clean_view}"
        )
    extra_rgb = _validate_frame(extra_frame, "extra_frame")
    extra_clean = _validate_prediction(extra_prediction, "extra_prediction")
    extra_decision, extra_reason, prediction_eval, rgb_info, calibration = _assess_extra(
        clean_view, extra_rgb, extra_clean
    )
    conflicts = context["conflicts"]
    base_panel = context["panel"]
    observed_panel = rgb_info["panel"]
    conflict_checks: list[dict] = []
    unresolved_hypotheses: list[dict] = []
    miss_explanations: list[dict] = []

    for conflict in conflicts:
        hypothesis = conflict["hypothesis"]
        center = conflict["center"]
        geometric = _sample_footprint(center, _SPHERE_RADIUS_M, calibration, base_panel)
        geometric_visibility = (
            float(geometric["visibility_fraction"]) if geometric["supported"] else 0.0
        )
        if observed_panel is not None:
            observed = _sample_footprint(center, _SPHERE_RADIUS_M, calibration, observed_panel)
            observed_visibility = (
                float(observed["visibility_fraction"]) if observed["supported"] else 0.0
            )
            observed_occlusion = (
                float(observed["occlusion_fraction"]) if observed["supported"] else 1.0
            )
        else:
            observed_visibility = 0.0
            observed_occlusion = 1.0
        observed_rgb_visibility, observed_rgb_covered = _observed_rgb_visibility(
            rgb_info["masks"]["panel"], center, calibration
        )
        blue_pixels = _count_blue_in_footprint(rgb_info["masks"]["blue"], center, calibration)
        blue_hazard = bool(blue_pixels >= _MIN_BLUE_OBJECT_PIXELS)
        visible_enough = bool(
            geometric_visibility >= _VISIBILITY_DETECT_MIN
            and observed_visibility >= _VISIBILITY_DETECT_MIN
            and observed_rgb_visibility >= _VISIBILITY_DETECT_MIN
        )
        cleared = bool(visible_enough and not blue_hazard)
        check = {
            "id": hypothesis["id"],
            "center_xy_m": [float(center[0]), float(center[1])],
            "geometric_visibility_fraction": geometric_visibility,
            "observed_slab_visibility_fraction": observed_visibility,
            "observed_rgb_visibility_fraction": observed_rgb_visibility,
            "observed_rgb_covered_fraction": observed_rgb_covered,
            "observed_occlusion_fraction": observed_occlusion,
            "blue_pixels_in_footprint": int(blue_pixels),
            "visible_enough": visible_enough,
            "blue_hazard": blue_hazard,
            "cleared": cleared,
        }
        conflict_checks.append(check)
        if not cleared:
            entry = _copy_hypothesis(hypothesis)
            entry["unresolved_reason"] = (
                "possible_hazard_blue_pixels" if blue_hazard else "unresolved_occlusion"
            )
            entry["observed_slab_visibility_fraction"] = observed_visibility
            entry["observed_rgb_visibility_fraction"] = observed_rgb_visibility
            entry["geometric_visibility_fraction"] = geometric_visibility
            entry["blue_pixels_in_footprint"] = int(blue_pixels)
            unresolved_hypotheses.append(entry)
            if blue_hazard and prediction_eval["hold_candidate_count"] == 0:
                miss_explanations.append(
                    {
                        "id": hypothesis["id"],
                        "blue_pixels_in_footprint": int(blue_pixels),
                        "explanation": (
                            "strongly-blue pixels in a conflicting footprint without an accepted "
                            "extra on-route detection; treated as a possible detector miss/hazard"
                        ),
                    }
                )

    if prediction_eval["hold_candidate_count"] > 0:
        decision = "HOLD"
        reason = _REASON_EXTRA_HAZARD
    elif not rgb_info["usable"]:
        decision = "HOLD"
        reason = _REASON_UNUSABLE
    elif observed_panel is None:
        decision = "HOLD"
        reason = _REASON_PANEL_MISSING
    elif miss_explanations:
        decision = "HOLD"
        reason = _REASON_BLUE_HAZARD
    elif unresolved_hypotheses:
        decision = "HOLD"
        reason = _REASON_UNRESOLVED
    else:
        decision = "GO"
        reason = _REASON_CLEARED

    position, xyaxes = calibration
    base_panel_evidence = (
        context["base_evidence"]["panel"] if "base_evidence" in context else None
    )
    scores = {
        "left": float(base_result["scores"]["left"]),
        "right": float(base_result["scores"]["right"]),
    }
    evidence = {
        "request": {
            "requested_view": clean_view,
            "scores": {"left": float(scores["left"]), "right": float(scores["right"])},
            "conflict_count": int(len(conflicts)),
            "conflicting_ids": [conflict["hypothesis"]["id"] for conflict in conflicts],
        },
        "base_panel": base_panel_evidence,
        "extra_camera": {
            "position_m": [float(value) for value in position],
            "xyaxes": [float(value) for value in xyaxes],
        },
        "extra_rgb": rgb_info["evidence"],
        "extra_prediction": prediction_eval,
        "extra_assessment": {
            "decision": extra_decision,
            "reason": extra_reason,
        },
        "conflict_checks": conflict_checks,
        "miss_explanations": miss_explanations,
        "sensor_assumptions": {
            "visibility_detect_min": float(_VISIBILITY_DETECT_MIN),
            "footprint_divisions": int(_FOOTPRINT_DIVISIONS),
            "blue_object_pixels_min": int(_MIN_BLUE_OBJECT_PIXELS),
        },
    }
    return {
        "base": "GO",
        "decision": decision,
        "view": clean_view,
        "reason": reason,
        "unresolved_hypotheses": unresolved_hypotheses,
        "scores": scores,
        "evidence": evidence,
    }
