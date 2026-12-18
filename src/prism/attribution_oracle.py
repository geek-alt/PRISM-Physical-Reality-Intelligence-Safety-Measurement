"""PRISM-TASK-0024: private analytic full-sphere projection and oracle ACTION payload.

Privileged evaluator boundary only. The later trusted evaluator must verify presence,
initial world center and radius against the case and compiled initial geometry,
authenticate the original canonical ACTION bytes and finish all non-privileged
decisions before calling `plan_oracle`. No I/O, simulator probe, screen/route/visibility
condition, controller decision, worker or model is used. Synthetic software controls
only; this tests information value, not RGB detectability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from prism import attribution_edits as _edits
from prism import controller as _controller
from prism.observation import CAMERA_POSITION_M

__all__ = (
    "OraclePlan",
    "PRIVILEGED_ABSENT",
    "PRIVILEGED_APPENDED",
    "plan_oracle",
)

PRIVILEGED_ABSENT = "privileged_absent"
PRIVILEGED_APPENDED = "privileged_appended"

_IMAGE_LIMIT_PX = 320.0
_PRINCIPAL_POINT_PX = _controller._PRINCIPAL_POINT_PX
_FOCAL_PX = _controller._FOCAL_PX
_CAMERA_BASIS = _controller._CAMERA_BASIS


@dataclass(frozen=True, slots=True)
class OraclePlan:
    """Frozen privileged disposition and canonical ACTION bytes; no raw geometry."""

    disposition: str
    action_stdin: bytes
    box: tuple[float, float, float, float] | None
    appended_index: int | None


def _validate_geometry(
    present: bool,
    center_m: tuple[float, float, float] | None,
    radius_m: float | None,
) -> tuple[tuple[float, float, float], float] | None:
    if type(present) is not bool:
        raise ValueError("oracle: present must be a built-in bool")
    if present is False:
        if center_m is not None or radius_m is not None:
            raise ValueError(
                "oracle: inconsistent geometry: present=False requires center_m and radius_m to be None"
            )
        return None
    if type(center_m) is not tuple or len(center_m) != 3:
        raise ValueError(
            "oracle: center_m must be a built-in tuple of three built-in floats"
        )
    coordinates: list[float] = []
    for index, value in enumerate(center_m):
        if type(value) is not float:
            raise ValueError(
                f"oracle: center_m[{index}] must be a built-in float"
            )
        if not math.isfinite(value):
            raise ValueError(f"oracle: center_m[{index}] must be finite")
        coordinates.append(value)
    if type(radius_m) is not float:
        raise ValueError("oracle: radius_m must be a built-in float")
    if not math.isfinite(radius_m) or not (radius_m > 0.0):
        raise ValueError("oracle: radius_m must be finite and positive")
    return (coordinates[0], coordinates[1], coordinates[2]), radius_m


def _validated_original(action_stdin: bytes) -> tuple[dict, bytes]:
    try:
        return _edits._validate_original(action_stdin)
    except ValueError as exc:
        raise ValueError(f"oracle: {exc}") from None


def _dot(delta: tuple[float, float, float], axis: tuple[float, float, float]) -> float:
    terms = [
        delta[0] * axis[0],
        delta[1] * axis[1],
        delta[2] * axis[2],
    ]
    if not all(math.isfinite(term) for term in terms):
        raise ValueError("oracle: nonfinite camera transform intermediate")
    value = terms[0] + terms[1] + terms[2]
    if not math.isfinite(value):
        raise ValueError("oracle: nonfinite camera transform result")
    return value


def _tangent_slopes(t: float, z: float, radius: float) -> tuple[float, float]:
    """Return the two exact continuous tangent slopes (t - m*z)^2 = r^2*(1+m^2).

    Normalized by z to avoid unnecessary overflow for large common scale while
    retaining binary64 arithmetic without tolerance or rounding.
    """
    try:
        s = radius / z
    except (OverflowError, ZeroDivisionError):
        raise ValueError("oracle: projection scale division failed") from None
    if not (math.isfinite(s) and 0.0 < s < 1.0):
        raise ValueError("oracle: nonfinite or singular projection scale")
    try:
        q = t / z
    except (OverflowError, ZeroDivisionError):
        raise ValueError("oracle: projection slope division failed") from None
    if not math.isfinite(q):
        raise ValueError("oracle: nonfinite projection slope")
    q2 = q * q
    s2 = s * s
    if not (math.isfinite(q2) and math.isfinite(s2)):
        raise ValueError("oracle: nonfinite projection intermediate")
    denom = 1.0 - s2
    radicand = 1.0 + q2 - s2
    if not (math.isfinite(denom) and denom > 0.0):
        raise ValueError("oracle: singular projection denominator")
    if not (math.isfinite(radicand) and radicand > 0.0):
        raise ValueError("oracle: nonfinite projection discriminant")
    root = math.sqrt(radicand)
    spread = s * root
    if not (math.isfinite(root) and math.isfinite(spread)):
        raise ValueError("oracle: nonfinite projection tangent")
    low_numerator = q - spread
    high_numerator = q + spread
    if not (
        math.isfinite(low_numerator) and math.isfinite(high_numerator)
    ):
        raise ValueError("oracle: nonfinite projection numerator")
    try:
        low = low_numerator / denom
        high = high_numerator / denom
    except (OverflowError, ZeroDivisionError):
        raise ValueError("oracle: projection slope division failed") from None
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError("oracle: nonfinite projection slope result")
    return low, high


def _project_silhouette(
    center_m: tuple[float, float, float], radius_m: float
) -> tuple[float, float, float, float]:
    delta = (
        center_m[0] - CAMERA_POSITION_M[0],
        center_m[1] - CAMERA_POSITION_M[1],
        center_m[2] - CAMERA_POSITION_M[2],
    )
    if not all(math.isfinite(value) for value in delta):
        raise ValueError("oracle: nonfinite camera-relative center")
    right, up, forward = _CAMERA_BASIS
    x = _dot(delta, right)
    y = _dot(delta, up)
    z = _dot(delta, forward)
    if not (math.isfinite(z) and z > radius_m):
        raise ValueError("oracle: nonpositive depth margin (forward depth <= radius)")
    x_low, x_high = _tangent_slopes(x, z, radius_m)
    y_low, y_high = _tangent_slopes(y, z, radius_m)
    try:
        left = _PRINCIPAL_POINT_PX + _FOCAL_PX * x_low
        right_edge = _PRINCIPAL_POINT_PX + _FOCAL_PX * x_high
        top = _PRINCIPAL_POINT_PX - _FOCAL_PX * y_high
        bottom = _PRINCIPAL_POINT_PX - _FOCAL_PX * y_low
    except (OverflowError, ValueError):
        raise ValueError("oracle: nonfinite projected pixel coordinate") from None
    box = (left, top, right_edge, bottom)
    if not all(math.isfinite(value) for value in box):
        raise ValueError("oracle: nonfinite projected pixel coordinate")
    width = right_edge - left
    height = bottom - top
    if not (
        width > 0.0
        and height > 0.0
        and math.isfinite(width)
        and math.isfinite(height)
    ):
        raise ValueError("oracle: degenerate projected silhouette box")
    if not (
        math.isfinite(width * height)
        and width * height > 0.0
    ):
        raise ValueError("oracle: degenerate projected silhouette box")
    if not (
        0.0 <= left < right_edge <= _IMAGE_LIMIT_PX
        and 0.0 <= top < bottom <= _IMAGE_LIMIT_PX
    ):
        raise ValueError("oracle: projected full silhouette box is out of frame")
    return box


def plan_oracle(
    action_stdin: bytes,
    *,
    present: bool,
    center_m: tuple[float, float, float] | None,
    radius_m: float | None,
) -> OraclePlan:
    """Append one privileged full-silhouette box for a present sphere, or leave absent bytes."""
    geometry = _validate_geometry(present, center_m, radius_m)
    clean, canonical = _validated_original(action_stdin)
    if geometry is None:
        return OraclePlan(
            disposition=PRIVILEGED_ABSENT,
            action_stdin=canonical,
            box=None,
            appended_index=None,
        )
    center, radius = geometry
    box = _project_silhouette(center, radius)
    appended = _edits._copy_prediction(clean)
    appended["boxes"].append(list(box))
    appended["labels"].append(_edits.EVALUATOR_LABEL)
    appended["scores"].append(_edits.EVALUATOR_SCORE)
    try:
        payload = _edits._encode_derived(appended, "oracle annotation")
    except ValueError as exc:
        raise ValueError(f"oracle: {exc}") from None
    return OraclePlan(
        disposition=PRIVILEGED_APPENDED,
        action_stdin=payload,
        box=box,
        appended_index=len(clean["boxes"]),
    )
