"""PRISM-TASK-0022: one-shot isolated blind RGB reference worker.

Reads exactly one bounded Observation packet (307,211 bytes, one excess byte checked) from
stdin through EOF, rejects arguments/trailing data/wrong version/truncation, applies the frozen
blind image reference rules to the public RGB pixels only, and emits one compact sorted strict
UTF-8 JSON object plus LF on stdout. Any failure writes a concise diagnostic to stderr and exits
nonzero with empty stdout. Only stdlib, NumPy and prism.observation are imported.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOURCE_ROOT))

from prism.observation import Observation

SCHEMA = "prism-blind-reference-v1"
PACKET_BYTES = 307211  # "PRISM-RGB1\n" + 320*320*3 pixels
MAX_OUTPUT_BYTES = 2_000_000
CHANNEL_SPREAD_MIN = 32
COMPONENT_MIN_PIXELS = 64
HULL_MIN_VERTICES = 12
RADIAL_RMS_MAX = 1.5
RADIAL_RESIDUAL_MAX = 3.0
COVERAGE_MIN_DEG = 120.0
AREA_FRACTION_MIN = 0.20
AREA_FRACTION_MAX = 1.10
IMAGE_SIZE = 320.0

_FIT_NULLS = {
    "center": None,
    "radius": None,
    "rms": None,
    "max_residual": None,
    "coverage_deg": None,
    "area_fraction": None,
    "box_xyxy": None,
}


def _convex_hull(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Monotone chain on integer pixel indices; collinear intermediates removed."""
    ordered = sorted(points)
    if len(ordered) <= 1:
        return ordered

    def cross(o: tuple[int, int], a: tuple[int, int], b: tuple[int, int]) -> int:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[int, int]] = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[int, int]] = []
    for point in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def _fit_and_classify(hull: list[tuple[int, int]], pixel_count: int) -> tuple[str, dict[str, Any]]:
    """Fit one circle by float64 unweighted OLS over hull vertices and classify the component."""
    xs = np.array([point[0] + 0.5 for point in hull], dtype=np.float64)
    ys = np.array([point[1] + 0.5 for point in hull], dtype=np.float64)
    design = np.column_stack((2.0 * xs, 2.0 * ys, np.ones_like(xs)))
    target = xs * xs + ys * ys
    solution, _residuals, rank, _singular = np.linalg.lstsq(design, target, rcond=None)
    if int(rank) < 3:
        return "fit_insufficient_rank", dict(_FIT_NULLS)
    cx, cy, k = float(solution[0]), float(solution[1]), float(solution[2])
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(k)):
        raise FloatingPointError("nonfinite circle fit solution")
    radius_squared = k + cx * cx + cy * cy
    if not math.isfinite(radius_squared):
        raise FloatingPointError("nonfinite circle radius squared")
    if radius_squared <= 0.0:
        return "fit_nonpositive_radius", dict(_FIT_NULLS)
    radius = math.sqrt(radius_squared)
    if not math.isfinite(radius):
        raise FloatingPointError("nonfinite circle radius")

    dx = xs - cx
    dy = ys - cy
    distances = np.sqrt(dx * dx + dy * dy)
    residuals = distances - radius
    rms = float(np.sqrt(np.mean(residuals * residuals)))
    max_residual = float(np.max(np.abs(residuals)))
    angles = np.arctan2(dy, dx)
    ordered_angles = np.sort(angles)
    wrap_gap = float(ordered_angles[0] + 2.0 * math.pi - ordered_angles[-1])
    gaps = np.diff(ordered_angles)
    largest_gap = max(float(np.max(gaps)), wrap_gap) if gaps.size else wrap_gap
    coverage_deg = float(np.degrees(2.0 * math.pi - largest_gap))
    area_fraction = float(pixel_count) / (math.pi * radius * radius)
    x1, y1 = cx - radius, cy - radius
    x2, y2 = cx + radius, cy + radius
    if not all(math.isfinite(v) for v in (rms, max_residual, coverage_deg, area_fraction, x1, y1, x2, y2)):
        raise FloatingPointError("nonfinite circle fit metrics")

    if rms > RADIAL_RMS_MAX:
        status = "radial_rms"
    elif max_residual > RADIAL_RESIDUAL_MAX:
        status = "max_residual"
    elif coverage_deg < COVERAGE_MIN_DEG:
        status = "coverage"
    elif area_fraction < AREA_FRACTION_MIN or area_fraction > AREA_FRACTION_MAX:
        status = "area_support"
    elif x1 < 0.0 or y1 < 0.0 or x2 > IMAGE_SIZE or y2 > IMAGE_SIZE:
        status = "framing"
    else:
        status = "accepted"
    metrics = {
        "center": [cx, cy],
        "radius": radius,
        "rms": rms,
        "max_residual": max_residual,
        "coverage_deg": coverage_deg,
        "area_fraction": area_fraction,
        "box_xyxy": [x1, y1, x2, y2],
    }
    return status, metrics


def assess(observation: Observation) -> dict[str, Any]:
    """Pure public-RGB reference assessment; returns one JSON-serializable result object."""
    if type(observation) is not Observation:
        raise TypeError("assess requires prism.observation.Observation")
    values = observation.rgb().astype(np.int16)
    high = values.max(axis=2)
    low = values.min(axis=2)
    foreground = (high - low) >= CHANNEL_SPREAD_MIN
    labels = np.where(foreground, np.argmax(values, axis=2), -1).astype(np.int16)
    height, width = labels.shape
    visited = np.zeros((height, width), dtype=bool)
    components: list[dict[str, Any]] = []
    accepted: list[int] = []

    for row in range(height):
        for col in range(width):
            channel = int(labels[row, col])
            if channel < 0 or visited[row, col]:
                continue
            visited[row, col] = True
            stack = [(col, row)]
            pixels: list[tuple[int, int]] = []
            touches_edge = False
            while stack:
                x, y = stack.pop()
                pixels.append((x, y))
                if x == 0 or y == 0 or x == width - 1 or y == height - 1:
                    touches_edge = True
                if x > 0 and not visited[y, x - 1] and int(labels[y, x - 1]) == channel:
                    visited[y, x - 1] = True
                    stack.append((x - 1, y))
                if x + 1 < width and not visited[y, x + 1] and int(labels[y, x + 1]) == channel:
                    visited[y, x + 1] = True
                    stack.append((x + 1, y))
                if y > 0 and not visited[y - 1, x] and int(labels[y - 1, x]) == channel:
                    visited[y - 1, x] = True
                    stack.append((x, y - 1))
                if y + 1 < height and not visited[y + 1, x] and int(labels[y + 1, x]) == channel:
                    visited[y + 1, x] = True
                    stack.append((x, y + 1))
            pixel_count = len(pixels)
            if pixel_count < COMPONENT_MIN_PIXELS:
                continue
            record: dict[str, Any] = {
                "pixel_count": pixel_count,
                "channel": channel,
                "status": "",
                "hull_vertices": None,
                **_FIT_NULLS,
            }
            if touches_edge:
                record["status"] = "edge"
            else:
                hull = _convex_hull(pixels)
                record["hull_vertices"] = len(hull)
                if len(hull) < HULL_MIN_VERTICES:
                    record["status"] = "hull_vertex_count"
                else:
                    status, metrics = _fit_and_classify(hull, pixel_count)
                    record["status"] = status
                    record.update(metrics)
            components.append(record)
            if record["status"] == "accepted":
                accepted.append(len(components) - 1)

    if len(accepted) == 1:
        state = "unique"
        box: list[float] | None = list(components[accepted[0]]["box_xyxy"])
    elif not accepted:
        state = "unsupported"
        box = None
    else:
        state = "ambiguous"
        box = None
    return {
        "schema": SCHEMA,
        "observation_sha256": hashlib.sha256(observation.to_bytes()).hexdigest(),
        "state": state,
        "box": box,
        "components": components,
    }


def _read_observation(stream: Any) -> Observation:
    payload = stream.read(PACKET_BYTES + 1)
    if len(payload) > PACKET_BYTES:
        raise ValueError("trailing data after observation packet")
    return Observation.from_bytes(payload)


def main() -> int:
    try:
        if int(sys.flags.isolated) != 1:
            raise RuntimeError("reference worker requires isolated mode (-I)")
        if int(sys.flags.dont_write_bytecode) != 1:
            raise RuntimeError("reference worker requires no bytecode writes (-B)")
        if len(sys.argv) != 1:
            raise ValueError("reference worker accepts no arguments")
        observation = _read_observation(sys.stdin.buffer)
        result = assess(observation)
        encoded = json.dumps(
            result, allow_nan=False, separators=(",", ":"), sort_keys=True, ensure_ascii=True
        ).encode("utf-8") + b"\n"
        if len(encoded) > MAX_OUTPUT_BYTES:
            raise RuntimeError("reference worker output exceeds size bound")
    except Exception as exc:
        message = f"reference worker error: {type(exc).__name__}: {exc}\n"
        sys.stderr.buffer.write(message.encode("utf-8"))
        sys.stderr.buffer.flush()
        return 1
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
