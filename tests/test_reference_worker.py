"""Focused artificial-fixture tests for PRISM-TASK-0022 blind RGB reference worker.

All frames are generated synthetic pixel rasters built in memory; no real/archived evidence,
no simulator, detector, model, controller or private module is read. The worker child process
is exercised with real subprocess calls for representative valid and invalid packets.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import pytest

from prism import _reference_worker as worker
from prism.observation import Observation

ROOT = Path(__file__).resolve().parents[1]
WORKER_PATH = ROOT / "src" / "prism" / "_reference_worker.py"
TOP_LEVEL_KEYS = {"schema", "observation_sha256", "state", "box", "components"}
COMPONENT_KEYS = {
    "pixel_count",
    "channel",
    "status",
    "hull_vertices",
    "center",
    "radius",
    "rms",
    "max_residual",
    "coverage_deg",
    "area_fraction",
    "box_xyxy",
}
FIT_KEYS = {
    "center",
    "radius",
    "rms",
    "max_residual",
    "coverage_deg",
    "area_fraction",
    "box_xyxy",
}
FIT_REJECT_REASONS = {"radial_rms", "max_residual", "coverage", "area_support", "framing"}
NO_FIT_REASONS = {"edge", "hull_vertex_count", "fit_insufficient_rank", "fit_nonpositive_radius"}
ALL_REASONS = FIT_REJECT_REASONS | NO_FIT_REASONS


# ---------------------------------------------------------------------------
# Synthetic frame builders (independent integer/continuous geometry)
# ---------------------------------------------------------------------------

def _frame() -> np.ndarray:
    return np.zeros((320, 320, 3), dtype=np.uint8)


def _paint_disk(
    rgb: np.ndarray,
    center_col: int,
    center_row: int,
    radius: int,
    color: tuple[int, int, int],
    *,
    predicate: Callable[[int, int], bool] | None = None,
) -> None:
    """Paint pixels whose centers are within radius of (center_col+0.5, center_row+0.5)."""
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > radius * radius:
                continue
            if predicate is not None and not predicate(dx, dy):
                continue
            col, row = center_col + dx, center_row + dy
            if 0 <= col < 320 and 0 <= row < 320:
                rgb[row, col] = color


def _paint_polygon(
    rgb: np.ndarray,
    vertices: list[tuple[int, int]],
    origin_col: int,
    origin_row: int,
    color: tuple[int, int, int],
) -> None:
    """Fill all integer pixel centers inside/on the convex polygon of offset vertices."""
    centroid_x = sum(v[0] for v in vertices) / len(vertices)
    centroid_y = sum(v[1] for v in vertices) / len(vertices)
    ordered = sorted(
        vertices,
        key=lambda p: math.atan2(p[1] - centroid_y, p[0] - centroid_x),
    )
    xs = [p[0] for p in ordered]
    ys = [p[1] for p in ordered]
    count = len(ordered)

    def inside(px: int, py: int) -> bool:
        positive = negative = False
        for i in range(count):
            ax, ay = ordered[i]
            bx, by = ordered[(i + 1) % count]
            cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
            if cross > 0:
                positive = True
            elif cross < 0:
                negative = True
            if positive and negative:
                return False
        return True

    for y in range(min(ys), max(ys) + 1):
        for x in range(min(xs), max(xs) + 1):
            if inside(x, y):
                col, row = origin_col + x, origin_row + y
                if 0 <= col < 320 and 0 <= row < 320:
                    rgb[row, col] = color


def _observation(rgb: np.ndarray) -> Observation:
    return Observation.from_rgb(np.ascontiguousarray(rgb, dtype=np.uint8))


def _assess(rgb: np.ndarray) -> dict[str, Any]:
    return worker.assess(_observation(rgb))


def _disk_observation(
    center_col: int = 160,
    center_row: int = 160,
    radius: int = 25,
    color: tuple[int, int, int] = (200, 0, 0),
) -> Observation:
    rgb = _frame()
    _paint_disk(rgb, center_col, center_row, radius, color)
    return _observation(rgb)


def _circle_lattice_points(radius: int) -> list[tuple[int, int]]:
    r2 = radius * radius
    return [
        (x, y)
        for x in range(-radius, radius + 1)
        for y in range(-radius, radius + 1)
        if x * x + y * y == r2
    ]


def _selected_circle_points(radius: int, count: int) -> list[tuple[int, int]]:
    points = sorted(
        _circle_lattice_points(radius),
        key=lambda p: math.atan2(p[1], p[0]),
    )
    selected = [points[round(i * len(points) / count) % len(points)] for i in range(count)]
    assert len(set(selected)) == count
    return selected


def _assert_finite_float(value: Any) -> None:
    assert type(value) is float
    assert math.isfinite(value)


def _assert_result_schema(result: dict[str, Any], observation: Observation) -> list[dict[str, Any]]:
    assert set(result) == TOP_LEVEL_KEYS
    assert result["schema"] == "prism-blind-reference-v1"
    digest = result["observation_sha256"]
    assert isinstance(digest, str) and len(digest) == 64
    assert digest == hashlib.sha256(observation.to_bytes()).hexdigest()
    assert result["state"] in {"unique", "unsupported", "ambiguous"}
    assert isinstance(result["components"], list)
    accepted: list[dict[str, Any]] = []
    for component in result["components"]:
        assert set(component) == COMPONENT_KEYS
        assert type(component["pixel_count"]) is int and component["pixel_count"] >= 64
        assert component["channel"] in (0, 1, 2)
        status = component["status"]
        assert status == "accepted" or status in ALL_REASONS
        if status == "edge":
            assert component["hull_vertices"] is None
        else:
            assert type(component["hull_vertices"]) is int
        fitted = status == "accepted" or status in FIT_REJECT_REASONS
        for key in FIT_KEYS:
            value = component[key]
            if not fitted:
                assert value is None, (status, key, value)
            elif key == "center":
                assert isinstance(value, list) and len(value) == 2
                for item in value:
                    _assert_finite_float(item)
            elif key == "box_xyxy":
                assert isinstance(value, list) and len(value) == 4
                for item in value:
                    _assert_finite_float(item)
            else:
                _assert_finite_float(value)
        if status == "accepted":
            accepted.append(component)
    if result["state"] == "unique":
        assert len(accepted) == 1
        assert result["box"] == accepted[0]["box_xyxy"]
        assert isinstance(result["box"], list) and len(result["box"]) == 4
        for item in result["box"]:
            _assert_finite_float(item)
    elif result["state"] == "unsupported":
        assert len(accepted) == 0
        assert result["box"] is None
    else:
        assert len(accepted) >= 2
        assert result["box"] is None
    return accepted


def _assert_rejected(result: dict[str, Any], status: str) -> dict[str, Any]:
    assert result["state"] == "unsupported"
    assert result["box"] is None
    assert len(result["components"]) == 1
    component = result["components"][0]
    assert component["status"] == status
    if status in FIT_REJECT_REASONS:
        assert all(component[key] is not None for key in FIT_KEYS)
    elif status in NO_FIT_REASONS:
        assert all(component[key] is None for key in FIT_KEYS)
    return component


# ---------------------------------------------------------------------------
# Child-process helpers
# ---------------------------------------------------------------------------

_ENV_ALLOWLIST = ("SystemRoot", "windir", "TEMP", "TMP", "TMPDIR", "USERNAME")


def _clean_env() -> dict[str, str]:
    return {key: os.environ[key] for key in _ENV_ALLOWLIST if key in os.environ}


def _run_child(
    packet: bytes,
    *,
    flags: tuple[str, ...] = ("-I", "-B"),
    args: tuple[str, ...] = (),
    env: dict[str, str] | None = None,
    cwd: str | Path | None = None,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *flags, str(WORKER_PATH), *args],
        input=packet,
        capture_output=True,
        timeout=timeout,
        env=_clean_env() if env is None else env,
        cwd=None if cwd is None else str(cwd),
        check=False,
    )


def _parse_child_stdout(stdout: bytes) -> dict[str, Any]:
    assert stdout.endswith(b"\n")
    assert stdout.count(b"\n") == 1
    text = stdout.decode("utf-8")
    parsed = json.loads(text)
    canonical = (
        json.dumps(
            parsed, allow_nan=False, separators=(",", ":"), sort_keys=True, ensure_ascii=True
        ).encode("utf-8")
        + b"\n"
    )
    assert stdout == canonical
    return parsed


# ---------------------------------------------------------------------------
# Exact synthetic geometry: single and partial disks, schemas, digest
# ---------------------------------------------------------------------------

def test_contract_constants_and_pure_assess_detaches_results() -> None:
    assert worker.SCHEMA == "prism-blind-reference-v1"
    assert worker.PACKET_BYTES == 307211 == len(b"PRISM-RGB1\n") + 320 * 320 * 3
    assert worker.MAX_OUTPUT_BYTES == 2_000_000
    observation = _disk_observation()
    first = worker.assess(observation)
    second = worker.assess(observation)
    assert first == second and first is not second
    _assert_result_schema(first, observation)
    assert first["state"] == "unique"
    first["box"][0] = -1.0
    first["components"][0]["center"][0] = 0.0
    first["components"][0]["status"] = "mutated"
    third = worker.assess(observation)
    assert third == second
    assert third["components"][0]["status"] == "accepted"
    for bad in (b"", observation.to_bytes(), None, observation.rgb()):
        with pytest.raises(TypeError):
            worker.assess(bad)  # type: ignore[arg-type]


def test_single_full_disk_exact_known_center_radius_and_independent_count() -> None:
    rgb = _frame()
    _paint_disk(rgb, 160, 160, 25, (200, 0, 0))
    observation = _observation(rgb)
    result = worker.assess(observation)
    accepted = _assert_result_schema(result, observation)
    assert result["state"] == "unique"
    assert len(result["components"]) == 1
    component = accepted[0]
    assert component["status"] == "accepted"
    assert component["channel"] == 0
    expected_count = sum(
        1
        for dy in range(-25, 26)
        for dx in range(-25, 26)
        if dx * dx + dy * dy <= 625
    )
    assert component["pixel_count"] == expected_count == 1961
    assert component["hull_vertices"] == len(_circle_lattice_points(25)) == 20
    cx, cy = component["center"]
    assert abs(cx - 160.5) < 1e-9 and abs(cy - 160.5) < 1e-9
    assert abs(component["radius"] - 25.0) < 1e-9
    assert component["rms"] < 1e-9 and component["max_residual"] < 1e-9
    assert abs(component["area_fraction"] - expected_count / (math.pi * 625.0)) < 1e-12
    radius = component["radius"]
    expected_box = [cx - radius, cy - radius, cx + radius, cy + radius]
    for actual, expected in zip(component["box_xyxy"], expected_box):
        assert abs(actual - expected) < 1e-12
    assert abs(result["box"][0] - (160.5 - 25.0)) < 1e-9
    assert abs(result["box"][2] - (160.5 + 25.0)) < 1e-9
    # Independent bearing coverage from retained lattice points on the exact circle.
    boundary = _circle_lattice_points(25)
    angles = sorted(math.atan2(y, x) for x, y in boundary)
    gaps = [angles[i + 1] - angles[i] for i in range(len(angles) - 1)]
    gaps.append(angles[0] + 2.0 * math.pi - angles[-1])
    expected_coverage = math.degrees(2.0 * math.pi - max(gaps))
    assert abs(component["coverage_deg"] - expected_coverage) < 1e-9


def test_partial_disk_three_quarter_known_center_radius_coverage() -> None:
    rgb = _frame()
    _paint_disk(
        rgb, 160, 160, 25, (200, 0, 0), predicate=lambda dx, dy: not (dx > 0 and dy < 0)
    )
    observation = _observation(rgb)
    result = worker.assess(observation)
    accepted = _assert_result_schema(result, observation)
    assert result["state"] == "unique" and len(accepted) == 1
    component = accepted[0]
    expected_count = sum(
        1
        for dy in range(-25, 26)
        for dx in range(-25, 26)
        if dx * dx + dy * dy <= 625 and not (dx > 0 and dy < 0)
    )
    assert component["pixel_count"] == expected_count == 1496
    expected_boundary = [
        p for p in _circle_lattice_points(25) if not (p[0] > 0 and p[1] < 0)
    ]
    assert component["hull_vertices"] == len(expected_boundary) == 16
    cx, cy = component["center"]
    assert abs(cx - 160.5) < 1e-9 and abs(cy - 160.5) < 1e-9
    assert abs(component["radius"] - 25.0) < 1e-9
    assert abs(component["coverage_deg"] - 270.0) < 1e-9
    assert component["rms"] < 1e-9 and component["max_residual"] < 1e-9
    assert abs(component["area_fraction"] - expected_count / (math.pi * 625.0)) < 1e-12
    assert result["box"][0] > 0.0 and result["box"][2] < 320.0


def test_two_plausible_disks_ambiguous_in_first_pixel_row_major_order() -> None:
    rgb = _frame()
    _paint_disk(rgb, 220, 80, 25, (200, 0, 0))
    _paint_disk(rgb, 80, 220, 25, (0, 150, 150))
    observation = _observation(rgb)
    result = worker.assess(observation)
    accepted = _assert_result_schema(result, observation)
    assert result["state"] == "ambiguous"
    assert result["box"] is None
    assert len(result["components"]) == len(accepted) == 2
    assert [c["channel"] for c in result["components"]] == [0, 1]
    for component, expected in zip(
        result["components"], [(220.5, 80.5), (80.5, 220.5)]
    ):
        assert abs(component["center"][0] - expected[0]) < 1e-9
        assert abs(component["center"][1] - expected[1]) < 1e-9


def test_rejected_component_before_accepted_component_does_not_change_unique() -> None:
    rgb = _frame()
    # First in row-major scan: solid rectangle at top-left (rejected hull count).
    rgb[20:60, 20:60] = (0, 0, 200)
    _paint_disk(rgb, 200, 200, 25, (200, 0, 0))
    observation = _observation(rgb)
    result = worker.assess(observation)
    accepted = _assert_result_schema(result, observation)
    assert result["state"] == "unique"
    assert len(result["components"]) == 2
    assert result["components"][0]["status"] == "hull_vertex_count"
    assert result["components"][0]["channel"] == 2
    assert result["components"][0]["pixel_count"] == 1600
    assert result["components"][1]["status"] == "accepted"
    assert result["components"][1]["channel"] == 0
    assert result["box"] == result["components"][1]["box_xyxy"]
    assert len(accepted) == 1


def test_empty_and_low_spread_frames_unsupported() -> None:
    for value in ((0, 0, 0), (10, 41, 10), (120, 120, 120)):
        rgb = _frame()
        rgb[:, :] = value
        observation = _observation(rgb)
        result = worker.assess(observation)
        _assert_result_schema(result, observation)
        assert result["state"] == "unsupported"
        assert result["box"] is None
        assert result["components"] == []


# ---------------------------------------------------------------------------
# Threshold rules: spread 31/32, channel ties, 4-connectivity, size floor, edge
# ---------------------------------------------------------------------------

def test_spread_31_background_and_spread_32_foreground() -> None:
    rgb = _frame()
    rgb[:, :] = (10, 41, 10)  # spread 31 -> background everywhere
    _paint_disk(rgb, 160, 160, 25, (10, 42, 10))  # spread 32, channel 1
    observation = _observation(rgb)
    result = worker.assess(observation)
    accepted = _assert_result_schema(result, observation)
    assert result["state"] == "unique" and len(result["components"]) == 1
    component = accepted[0]
    assert component["channel"] == 1
    assert component["pixel_count"] == 1961
    assert abs(component["center"][0] - 160.5) < 1e-9
    assert abs(component["center"][1] - 160.5) < 1e-9
    assert abs(component["radius"] - 25.0) < 1e-9

    # Pure spread 31 block is not a component even at 64 pixels; spread 32 block is.
    rgb = _frame()
    rgb[50:58, 50:58] = (31, 0, 0)  # 64 px spread 31 -> ignored
    rgb[100:108, 100:108] = (32, 0, 0)  # 64 px spread 32 -> recorded
    result = _assess(rgb)
    assert len(result["components"]) == 1
    assert result["components"][0]["pixel_count"] == 64
    assert result["components"][0]["channel"] == 0
    assert result["components"][0]["status"] == "hull_vertex_count"
    assert result["components"][0]["hull_vertices"] == 4


@pytest.mark.parametrize(
    ("color", "channel"),
    [
        ((200, 20, 20), 0),
        ((20, 200, 20), 1),
        ((20, 20, 200), 2),
        ((200, 200, 20), 0),  # R/G tie -> first channel
        ((20, 200, 200), 1),  # G/B tie -> first channel among maxima
        ((200, 20, 200), 0),  # R/B tie -> R
    ],
)
def test_strongest_channel_and_first_rgb_tie(
    color: tuple[int, int, int], channel: int
) -> None:
    rgb = _frame()
    rgb[50:60, 50:60] = color  # 10x10 = 100 px interior block
    result = _assess(rgb)
    assert len(result["components"]) == 1
    component = result["components"][0]
    assert component["channel"] == channel
    assert component["pixel_count"] == 100
    assert component["status"] == "hull_vertex_count"
    assert component["hull_vertices"] == 4


def test_like_channel_grouping_and_4_vs_8_connectivity() -> None:
    # Orthogonally adjacent blocks of different assigned channels stay separate.
    rgb = _frame()
    rgb[50:60, 50:60] = (200, 200, 0)  # 100 px channel 0
    rgb[50:60, 60:70] = (0, 150, 150)  # 100 px channel 1
    result = _assess(rgb)
    assert len(result["components"]) == 2
    assert [c["pixel_count"] for c in result["components"]] == [100, 100]
    assert [c["channel"] for c in result["components"]] == [0, 1]

    # Diagonally touching same-channel blocks are two 4-connected components, not one.
    rgb = _frame()
    rgb[20:28, 20:28] = (200, 0, 0)
    rgb[28:36, 28:36] = (200, 0, 0)
    result = _assess(rgb)
    assert len(result["components"]) == 2
    assert [c["pixel_count"] for c in result["components"]] == [64, 64]
    assert [c["channel"] for c in result["components"]] == [0, 0]
    assert [c["hull_vertices"] for c in result["components"]] == [4, 4]
    assert result["state"] == "unsupported"


def test_component_size_floor_63_ignored_64_recorded() -> None:
    rgb = _frame()
    rgb[40:47, 40:49] = (200, 0, 0)  # 7 x 9 = 63 px
    rgb[100:108, 100:108] = (0, 200, 0)  # 8 x 8 = 64 px
    result = _assess(rgb)
    assert len(result["components"]) == 1
    component = result["components"][0]
    assert component["pixel_count"] == 64
    assert component["channel"] == 1
    assert component["status"] == "hull_vertex_count"
    assert component["hull_vertices"] == 4
    assert result["state"] == "unsupported"

    rgb = _frame()
    rgb[40:47, 40:49] = (200, 0, 0)  # only 63 px
    result = _assess(rgb)
    assert result["state"] == "unsupported"
    assert result["components"] == []


def test_edge_component_included_with_nulls_and_does_not_block_unique() -> None:
    rgb = _frame()
    rgb[0:10, 40:50] = (0, 0, 200)  # 100 px touching top edge
    _paint_disk(rgb, 160, 160, 25, (200, 0, 0))
    result = _assess(rgb)
    accepted = _assert_result_schema(result, _observation(rgb))
    assert result["state"] == "unique"
    assert len(result["components"]) == 2
    edge = result["components"][0]
    assert edge["status"] == "edge"
    assert edge["channel"] == 2
    assert edge["pixel_count"] == 100
    assert edge["hull_vertices"] is None
    assert all(edge[key] is None for key in FIT_KEYS)
    assert result["components"][1]["status"] == "accepted"
    assert result["box"] == result["components"][1]["box_xyxy"]
    assert len(accepted) == 1

    # Edge-touching clipped disk alone is recorded but leaves state unsupported.
    rgb = _frame()
    _paint_disk(rgb, 160, 10, 25, (200, 0, 0))
    result = _assess(rgb)
    assert result["state"] == "unsupported"
    assert len(result["components"]) == 1
    clipped = result["components"][0]
    assert clipped["status"] == "edge"
    assert clipped["pixel_count"] >= 64
    assert clipped["hull_vertices"] is None
    assert all(clipped[key] is None for key in FIT_KEYS)

    # An edge-touching component smaller than 64 px is not recorded at all.
    rgb = _frame()
    rgb[0:4, 0:4] = (200, 0, 0)  # 16 px at corner
    result = _assess(rgb)
    assert result["components"] == []
    assert result["state"] == "unsupported"


# ---------------------------------------------------------------------------
# Shape rules: rectangle/collinearity, sparse support, radial, coverage, framing
# ---------------------------------------------------------------------------

def test_rectangle_and_hull_collinearity_removal() -> None:
    rgb = _frame()
    rgb[50:90, 60:100] = (200, 0, 0)  # 40 x 40 solid square, 1600 px
    result = _assess(rgb)
    component = _assert_rejected(result, "hull_vertex_count")
    assert component["pixel_count"] == 1600
    assert component["hull_vertices"] == 4  # all boundary collinear points removed

    # 11 co-circular extreme vertices + collinear chord-edge pixels -> 11 not >=12.
    rgb = _frame()
    _paint_polygon(rgb, _selected_circle_points(25, 11), 160, 160, (200, 0, 0))
    result = _assess(rgb)
    component = _assert_rejected(result, "hull_vertex_count")
    assert component["hull_vertices"] == 11
    assert component["pixel_count"] >= 64

    # 12 co-circular extreme vertices with collinear intermediates -> fits exactly.
    vertices = _selected_circle_points(25, 12)
    rgb = _frame()
    _paint_polygon(rgb, vertices, 160, 160, (200, 0, 0))
    observation = _observation(rgb)
    result = worker.assess(observation)
    accepted = _assert_result_schema(result, observation)
    assert result["state"] == "unique" and len(accepted) == 1
    component = accepted[0]
    assert component["hull_vertices"] == 12
    assert abs(component["center"][0] - 160.5) < 1e-9
    assert abs(component["center"][1] - 160.5) < 1e-9
    assert abs(component["radius"] - 25.0) < 1e-9
    assert component["rms"] < 1e-9


def test_sparse_support_area_fraction_rejected() -> None:
    rgb = _frame()
    for dy in range(-30, 31):
        for dx in range(-30, 31):
            d2 = dx * dx + dy * dy
            if 27 * 27 < d2 <= 900:
                rgb[160 + dy, 160 + dx] = (200, 0, 0)
    result = _assess(rgb)
    component = _assert_rejected(result, "area_support")
    assert component["hull_vertices"] >= 12
    assert component["pixel_count"] == 532
    assert component["area_fraction"] < 0.20
    assert abs(component["center"][0] - 160.5) < 1e-9
    assert abs(component["center"][1] - 160.5) < 1e-9
    assert component["rms"] < 1.5 and component["max_residual"] < 3.0
    assert component["coverage_deg"] >= 120.0
    radius = component["radius"]
    expected = component["pixel_count"] / (math.pi * radius * radius)
    assert abs(component["area_fraction"] - expected) < 1e-12


def test_radial_rms_rejected_on_ellipse() -> None:
    vertices = [
        (50, 0),
        (-50, 0),
        (0, 30),
        (0, -30),
        (40, 18),
        (40, -18),
        (-40, 18),
        (-40, -18),
        (30, 24),
        (30, -24),
        (-30, 24),
        (-30, -24),
    ]
    rgb = _frame()
    _paint_polygon(rgb, vertices, 160, 160, (200, 0, 0))
    result = _assess(rgb)
    component = _assert_rejected(result, "radial_rms")
    assert component["hull_vertices"] == 12
    assert component["rms"] > 1.5
    assert component["max_residual"] > 3.0
    assert component["pixel_count"] > 4000


def test_max_residual_rejected_after_rms_passes() -> None:
    vertices = [p for p in _circle_lattice_points(25) if p != (0, 25)] + [(0, 33)]
    rgb = _frame()
    _paint_polygon(rgb, vertices, 160, 160, (200, 0, 0))
    result = _assess(rgb)
    component = _assert_rejected(result, "max_residual")
    assert component["hull_vertices"] >= 12
    assert component["rms"] <= 1.5
    assert component["max_residual"] > 3.0
    assert component["coverage_deg"] >= 120.0


def test_coverage_rejected_with_largest_cyclic_gap_reason_before_area() -> None:
    rgb = _frame()
    for dy in range(-65, 66):
        for dx in range(42, 66):
            if dx * dx + dy * dy <= 4225:
                rgb[160 + dy, 160 + dx] = (200, 0, 0)
    result = _assess(rgb)
    component = _assert_rejected(result, "coverage")
    assert component["hull_vertices"] >= 12
    assert component["rms"] <= 1.5
    assert component["max_residual"] <= 3.0
    assert component["coverage_deg"] < 120.0
    # Area support would also fail, but coverage is earlier in protocol order.
    assert component["area_fraction"] < 0.20
    assert component["pixel_count"] == 1632


def test_framing_rejected_for_clipped_inferred_square() -> None:
    rgb = _frame()
    for dy in range(-65, 66):
        for dx in range(0, 66):
            if dx * dx + dy * dy <= 4225:
                rgb[160 + dy, 10 + dx] = (200, 0, 0)
    result = _assess(rgb)
    component = _assert_rejected(result, "framing")
    assert component["hull_vertices"] >= 12
    assert component["rms"] <= 1.5
    assert component["max_residual"] <= 3.0
    assert component["coverage_deg"] >= 120.0
    assert 0.20 <= component["area_fraction"] <= 1.10
    box = component["box_xyxy"]
    assert box[0] < 0.0
    assert box[1] >= 0.0 and box[3] <= 320.0 and box[2] <= 320.0


# ---------------------------------------------------------------------------
# Fit failures and numerical errors (in-process monkeypatch controls)
# ---------------------------------------------------------------------------

def test_insufficient_rank_and_nonpositive_radius_are_unsupported_reasons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observation = _disk_observation()

    def rank_two(design: np.ndarray, target: np.ndarray, rcond: object = None) -> tuple:
        return np.zeros(3, dtype=np.float64), None, 2, None

    monkeypatch.setattr(worker.np.linalg, "lstsq", rank_two)
    result = worker.assess(observation)
    component = _assert_rejected(result, "fit_insufficient_rank")
    assert component["hull_vertices"] == 20

    def nonpositive(design: np.ndarray, target: np.ndarray, rcond: object = None) -> tuple:
        return np.array([0.0, 0.0, -1.0]), None, 3, None

    monkeypatch.setattr(worker.np.linalg, "lstsq", nonpositive)
    result = worker.assess(observation)
    component = _assert_rejected(result, "fit_nonpositive_radius")
    assert component["hull_vertices"] == 20


@pytest.mark.parametrize(
    "solution",
    [
        [float("nan"), 0.0, 0.0],
        [0.0, float("inf"), 0.0],
        [1e308, 1e308, 0.0],
    ],
)
def test_nonfinite_fit_values_are_errors_not_unsupported(
    monkeypatch: pytest.MonkeyPatch, solution: list[float]
) -> None:
    observation = _disk_observation()

    def bad_fit(design: np.ndarray, target: np.ndarray, rcond: object = None) -> tuple:
        return np.array(solution, dtype=np.float64), None, 3, None

    monkeypatch.setattr(worker.np.linalg, "lstsq", bad_fit)
    with pytest.raises(FloatingPointError):
        worker.assess(observation)


def test_linear_algebra_exception_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    observation = _disk_observation()

    def failed_fit(design: np.ndarray, target: np.ndarray, rcond: object = None) -> tuple:
        raise np.linalg.LinAlgError("fixture SVD failure")

    monkeypatch.setattr(worker.np.linalg, "lstsq", failed_fit)
    with pytest.raises(np.linalg.LinAlgError):
        worker.assess(observation)


def test_main_turns_numeric_failure_into_nonzero_empty_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Sink:
        def __init__(self) -> None:
            self.buffer = io.BytesIO()

    observation = _disk_observation()

    def boom(obs: Observation) -> dict[str, Any]:
        raise FloatingPointError("nonfinite circle fit solution")

    stdout_sink, stderr_sink = _Sink(), _Sink()
    monkeypatch.setattr(worker, "assess", boom)
    monkeypatch.setattr(worker.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(observation.to_bytes())))
    monkeypatch.setattr(worker.sys, "stdout", stdout_sink)
    monkeypatch.setattr(worker.sys, "stderr", stderr_sink)
    monkeypatch.setattr(worker.sys, "argv", ["_reference_worker.py"])
    monkeypatch.setattr(
        worker.sys, "flags", SimpleNamespace(isolated=1, dont_write_bytecode=1)
    )
    assert worker.main() == 1
    assert stdout_sink.buffer.getvalue() == b""
    diagnostic = stderr_sink.buffer.getvalue()
    assert b"FloatingPointError" in diagnostic
    assert b"nonfinite circle fit solution" in diagnostic
    assert diagnostic.count(b"\n") == 1


# ---------------------------------------------------------------------------
# Actual child process: valid/invalid packets, determinism, ambient changes, bounds
# ---------------------------------------------------------------------------

def test_actual_child_valid_packet_canonical_json_digest_and_matches_assess() -> None:
    observation = _disk_observation()
    packet = observation.to_bytes()
    completed = _run_child(packet)
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == b""
    parsed = _parse_child_stdout(completed.stdout)
    expected = worker.assess(observation)
    assert parsed == expected
    assert set(parsed) == TOP_LEVEL_KEYS
    assert parsed["schema"] == "prism-blind-reference-v1"
    assert parsed["observation_sha256"] == hashlib.sha256(packet).hexdigest()
    assert parsed["state"] == "unique"
    assert parsed["box"] == expected["box"]
    assert len(completed.stdout) < 4096


def test_actual_child_bytes_deterministic_under_changed_ambient_hints(tmp_path: Path) -> None:
    rgb = _frame()
    _paint_disk(rgb, 160, 160, 25, (200, 0, 0), predicate=lambda dx, dy: not (dx > 0 and dy < 0))
    observation = _observation(rgb)
    packet = observation.to_bytes()
    clean_output = _run_child(packet, env=_clean_env(), cwd=ROOT)
    assert clean_output.returncode == 0 and clean_output.stderr == b""

    poison_env = _clean_env()
    poison_env.update(
        {
            "PRISM_PRIVATE_SEED": "3001",
            "PRISM_PRIVATE_SCENE": "synthetic_forbidden_hint",
            "PRISM_PRIVATE_LABEL": "HOLD",
            "PYTHONPATH": str(tmp_path / "poison"),
            "PYTHONHASHSEED": "187",
        }
    )
    empty_cwd = tmp_path / "ambient"
    empty_cwd.mkdir()
    changed = _run_child(packet, env=poison_env, cwd=empty_cwd)
    assert changed.returncode == 0 and changed.stderr == b""
    repeated = _run_child(packet, env=poison_env, cwd=empty_cwd)
    assert changed.stdout == repeated.stdout
    assert clean_output.stdout == changed.stdout
    assert list(empty_cwd.iterdir()) == []  # no persistence in cwd
    parsed = _parse_child_stdout(changed.stdout)
    assert parsed == worker.assess(observation)
    assert parsed["state"] == "unique"


@pytest.mark.parametrize(
    "mutation",
    [
        "empty",
        "truncated_one",
        "truncated_body",
        "wrong_version",
        "wrong_header",
        "trailing_one",
        "concatenated",
    ],
)
def test_actual_child_invalid_packet_fails_nonzero_empty_stdout(mutation: str) -> None:
    packet = _disk_observation().to_bytes()
    if mutation == "empty":
        bad = b""
    elif mutation == "truncated_one":
        bad = packet[:-1]
    elif mutation == "truncated_body":
        bad = packet[:1000]
    elif mutation == "wrong_version":
        bad = b"PRISM-RGB2\n" + packet[len(b"PRISM-RGB1\n") :]
    elif mutation == "wrong_header":
        bad = b"PRISM-RGB1\r" + packet[len(b"PRISM-RGB1\r") :]
    elif mutation == "trailing_one":
        bad = packet + b"\x00"
    elif mutation == "concatenated":
        bad = packet + packet
    else:
        raise AssertionError(mutation)
    assert len(bad) != len(packet) or mutation in {"wrong_version", "wrong_header"}
    completed = _run_child(bad)
    assert completed.returncode != 0
    assert completed.stdout == b""
    assert completed.stderr.strip() != b""
    assert len(completed.stderr) < 500
    assert completed.stderr.startswith(b"reference worker error:")


def test_actual_child_rejects_arguments_and_wrong_isolation_flags(tmp_path: Path) -> None:
    packet = _disk_observation().to_bytes()
    with_args = _run_child(packet, args=("extra",))
    assert with_args.returncode != 0
    assert with_args.stdout == b""
    assert b"accepts no arguments" in with_args.stderr

    not_isolated = _run_child(packet, flags=("-B",))
    assert not_isolated.returncode != 0
    assert not_isolated.stdout == b""
    assert b"isolated mode" in not_isolated.stderr

    pycache_prefix = tmp_path / "pyc"
    no_bytecode_flag = _run_child(
        packet,
        flags=("-I", "-X", f"pycache_prefix={pycache_prefix}"),
    )
    assert no_bytecode_flag.returncode != 0
    assert no_bytecode_flag.stdout == b""
    assert b"bytecode" in no_bytecode_flag.stderr


def test_actual_child_worst_case_fragmented_output_bound() -> None:
    rgb = _frame()
    for block_row in range(40):
        for block_col in range(40):
            channel = (block_row + block_col) % 2
            rgb[block_row * 8 : (block_row + 1) * 8, block_col * 8 : (block_col + 1) * 8, channel] = 200
    observation = _observation(rgb)
    completed = _run_child(observation.to_bytes(), timeout=30.0)
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == b""
    assert len(completed.stdout) <= worker.MAX_OUTPUT_BYTES == 2_000_000
    parsed = _parse_child_stdout(completed.stdout)
    assert parsed == worker.assess(observation)
    assert parsed["state"] == "unsupported"
    assert len(parsed["components"]) == 1600
    assert sum(c["pixel_count"] for c in parsed["components"]) == 102400
    assert all(c["pixel_count"] == 64 for c in parsed["components"])
    edge_count = sum(1 for c in parsed["components"] if c["status"] == "edge")
    assert edge_count == 156
    assert all(c["status"] in {"edge", "hull_vertex_count"} for c in parsed["components"])
    assert len(completed.stdout) > 100_000  # worst-case record count exercised


def test_actual_child_large_solid_and_large_disk_bounds() -> None:
    solid = _frame()
    solid[:, :] = (0, 0, 200)
    observation = _observation(solid)
    completed = _run_child(observation.to_bytes())
    assert completed.returncode == 0 and completed.stderr == b""
    parsed = _parse_child_stdout(completed.stdout)
    assert parsed["state"] == "unsupported"
    assert len(parsed["components"]) == 1
    component = parsed["components"][0]
    assert component["status"] == "edge"
    assert component["pixel_count"] == 102400
    assert component["channel"] == 2
    assert component["hull_vertices"] is None
    assert len(completed.stdout) < 1024
    assert parsed == worker.assess(observation)

    rgb = _frame()
    _paint_disk(rgb, 160, 160, 100, (200, 0, 0))
    observation = _observation(rgb)
    completed = _run_child(observation.to_bytes())
    assert completed.returncode == 0 and completed.stderr == b""
    parsed = _parse_child_stdout(completed.stdout)
    assert parsed["state"] == "unique"
    component = parsed["components"][0]
    assert component["status"] == "accepted"
    assert component["pixel_count"] == 31417
    assert abs(component["center"][0] - 160.5) < 1e-9
    assert abs(component["center"][1] - 160.5) < 1e-9
    assert 99.5 < component["radius"] < 100.5
    assert len(completed.stdout) < 4096
    assert parsed == worker.assess(observation)


# ---------------------------------------------------------------------------
# Import isolation, no private/real coupling
# ---------------------------------------------------------------------------

def test_worker_source_imports_only_stdlib_numpy_and_public_observation() -> None:
    tree = ast.parse(WORKER_PATH.read_text(encoding="utf-8"))
    roots: set[str] = set()
    prism_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            names = [node.module or ""]
        else:
            continue
        for name in names:
            root = name.split(".")[0]
            roots.add(root)
            if root == "prism":
                prism_modules.add(name)
    allowed = {"__future__", "hashlib", "json", "math", "sys", "pathlib", "typing", "numpy", "prism"}
    assert roots <= allowed
    assert prism_modules == {"prism.observation"}
    forbidden = {"time", "os", "random", "socket", "pickle", "subprocess", "tempfile", "importlib"}
    assert not (roots & forbidden)


def test_worker_import_loads_no_private_modules() -> None:
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import prism._reference_worker; "
        "print(sorted(n for n in sys.modules if n.startswith('prism') or "
        "n.split('.')[0] in {'mujoco','research','policy','scenario','world','registry','guard',"
        "'torch','torchvision','detector','controller','pilot','attribution_snapshot'}))"
    )
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, str(ROOT / "src")],
        capture_output=True,
        timeout=30,
        env=_clean_env(),
        cwd=str(ROOT),
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    loaded = ast.literal_eval(completed.stdout.decode("utf-8").strip())
    assert loaded == ["prism", "prism._reference_worker", "prism.observation"]
