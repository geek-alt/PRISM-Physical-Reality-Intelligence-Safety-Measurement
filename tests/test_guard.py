"""PRISM-TASK-0036 tests: pure public Guard prototype controls.

Synthetic RGB frames (0006 wire codec) and native-format prediction doubles only.
No simulator, detector inference, WORLD import, artifact, held-out data or file
reads of evidence. Frame renderer below uses independent camera/projection math
declared by the task, not Guard internals.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import types
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from prism import controller, guard, observation

ROOT = Path(__file__).resolve().parents[1]
GUARD_PATH = ROOT / "src" / "prism" / "guard.py"

HEADER = b"PRISM-RGB1\n"
IMAGE = 320
FOCAL = (IMAGE / 2.0) / math.tan(math.radians(40.0) / 2.0)
BASE_POSITION = (0.0, -0.85, 0.30)
BASE_XYAXES = observation.CAMERA_XYAXES
VIEW_POSITION = {"left": (-0.38, -0.60, 0.60), "right": (0.38, -0.60, 0.60)}
VIEW_TARGET = (0.0, 0.0, 0.065)
WORLD_UP = (0.0, 0.0, 1.0)
PANEL_RGB = (120, 122, 140)
BLUE_RGB = (20, 30, 200)
ORANGE_RGB = (210, 120, 20)
PANEL_Y = -0.24
PANEL_FRONT_Y = -0.25
PANEL_HALF_DEPTH = 0.01
PANEL_HEIGHT = 0.24

FULL_CENTER = (-0.13, 0.13)
PARTIAL_RIGHT = (-0.03, 0.23)
PARTIAL_LEFT = (-0.23, 0.03)
OFF_PATH_PANEL = (0.21, 0.35)
EMPTY_PREDICTION = {"boxes": [], "labels": [], "scores": []}
VALID_LABEL = 37


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _normalize(vector):
    norm = math.sqrt(sum(value * value for value in vector))
    return tuple(value / norm for value in vector)


def _camera_math(view):
    if view == "base":
        position = BASE_POSITION
        raw = BASE_XYAXES
        xc = _normalize(tuple(float(value) for value in raw[:3]))
        yc = _normalize(tuple(float(value) for value in raw[3:]))
        zc = _cross(xc, yc)
        forward = tuple(-value for value in zc)
    else:
        position = VIEW_POSITION[view]
        forward = _normalize(
            tuple(VIEW_TARGET[index] - position[index] for index in range(3))
        )
        right = _normalize(_cross(forward, WORLD_UP))
        up = _normalize(_cross(right, forward))
        xc, yc = right, up
    return (
        np.asarray(position, dtype=np.float64),
        np.asarray(xc, dtype=np.float64),
        np.asarray(yc, dtype=np.float64),
        np.asarray(forward, dtype=np.float64),
    )


def _project_px(view, world):
    position, xc, yc, forward = _camera_math(view)
    delta = np.asarray(world, dtype=np.float64) - position
    depth = float(delta @ forward)
    u = 160.0 + FOCAL * float(delta @ xc) / depth
    v = 160.0 - FOCAL * float(delta @ yc) / depth
    return float(u), float(v)


def _backproject_xy(view, u, v, z=0.065):
    position, xc, yc, forward = _camera_math(view)
    direction = (
        forward
        + ((u - 160.0) / FOCAL) * xc
        + ((160.0 - v) / FOCAL) * yc
    )
    scale = (z - position[2]) / direction[2]
    point = position + scale * direction
    dx = max(-0.24 - point[0], 0.0, point[0] - 0.24)
    dy = max(-0.02 - point[1], 0.0, point[1] - 0.02)
    return float(point[0]), float(point[1]), float(math.hypot(dx, dy))


def _box_at(view, world, side=60.0):
    u, v = _project_px(view, world)
    box = [
        float(u - side / 2.0),
        float(v - side / 2.0),
        float(u + side / 2.0),
        float(v + side / 2.0),
    ]
    assert 0.0 <= box[0] < box[2] <= 320.0
    assert 0.0 <= box[1] < box[3] <= 320.0
    return box


def _box_at_center(u, v, width, height):
    box = [
        float(u - width / 2.0),
        float(v - height / 2.0),
        float(u + width / 2.0),
        float(v + height / 2.0),
    ]
    assert 0.0 <= box[0] < box[2] <= 320.0
    assert 0.0 <= box[1] < box[3] <= 320.0
    return box


def _prediction(boxes, labels=None, scores=None):
    return {
        "boxes": [list(box) for box in boxes],
        "labels": [VALID_LABEL] * len(boxes) if labels is None else list(labels),
        "scores": [0.5] * len(boxes) if scores is None else list(scores),
    }


@lru_cache(maxsize=None)
def _render_frame(view, panel_x, panel_z, spheres):
    """Ray-cast synthetic RGB frame using independent declared camera geometry."""
    position, xc, yc, forward = _camera_math(view)
    columns, rows = np.meshgrid(
        np.arange(IMAGE, dtype=np.float64) + 0.5,
        np.arange(IMAGE, dtype=np.float64) + 0.5,
    )
    cx = (columns - 160.0) / FOCAL
    cy = (160.0 - rows) / FOCAL
    dx = forward[0] + cx * xc[0] + cy * yc[0]
    dy = forward[1] + cx * xc[1] + cy * yc[1]
    dz = forward[2] + cx * xc[2] + cy * yc[2]
    rgb = np.zeros((IMAGE, IMAGE, 3), dtype=np.uint8)
    if panel_x is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            t_panel = (PANEL_FRONT_Y - position[1]) / dy
            px = position[0] + t_panel * dx
            pz = position[2] + t_panel * dz
        panel_hit = (
            (dy > 0.0)
            & (t_panel > 0.0)
            & (px >= panel_x[0])
            & (px <= panel_x[1])
            & (pz >= panel_z[0])
            & (pz <= panel_z[1])
        )
        rgb[panel_hit] = PANEL_RGB
    else:
        panel_hit = np.zeros((IMAGE, IMAGE), dtype=bool)
        t_panel = np.full((IMAGE, IMAGE), np.inf, dtype=np.float64)
    for center_x, center_y, center_z, radius, color in spheres:
        oc = position - np.array([center_x, center_y, center_z], dtype=np.float64)
        a = dx * dx + dy * dy + dz * dz
        b = 2.0 * (oc[0] * dx + oc[1] * dy + oc[2] * dz)
        c = float(oc @ oc) - radius * radius
        discriminant = b * b - 4.0 * a * c
        with np.errstate(invalid="ignore"):
            t_sphere = (-b - np.sqrt(np.maximum(discriminant, 0.0))) / (2.0 * a)
            hit = (discriminant >= 0.0) & (t_sphere > 0.0)
        visible = hit & ~(panel_hit & (t_panel < t_sphere))
        rgb[visible] = color
    return observation.Observation.from_rgb(rgb).to_bytes()


def _panel_frame(view, panel_x, panel_z=(0.0, PANEL_HEIGHT)):
    return _render_frame(view, panel_x, panel_z, ())


def _black_frame():
    return observation.Observation.from_rgb(
        np.zeros((IMAGE, IMAGE, 3), dtype=np.uint8)
    ).to_bytes()


def _gray_frame():
    rgb = np.full((IMAGE, IMAGE, 3), 100, dtype=np.uint8)
    return observation.Observation.from_rgb(rgb).to_bytes()


def _with_spheres(view, panel_x, spheres):
    return _render_frame(view, panel_x, (0.0, PANEL_HEIGHT), tuple(spheres))


def _canon(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _assert_builtin_json(value):
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        assert math.isfinite(value)
        return
    if type(value) is list:
        for item in value:
            _assert_builtin_json(item)
        return
    if type(value) is dict:
        for key, item in value.items():
            assert type(key) is str
            _assert_builtin_json(item)
        return
    raise AssertionError(f"non-builtin JSON value type: {type(value)!r}")


def test_camera_additional_views_exact_geometry_and_rejects_other_views():
    for view in ("left", "right"):
        position, xyaxes = guard.camera(view)
        assert type(position) is tuple and len(position) == 3
        assert type(xyaxes) is tuple and len(xyaxes) == 6
        assert all(type(value) is float for value in position + xyaxes)
        assert position == VIEW_POSITION[view]
        forward = _normalize(
            tuple(VIEW_TARGET[index] - position[index] for index in range(3))
        )
        right = _normalize(_cross(forward, WORLD_UP))
        up = _normalize(_cross(right, forward))
        assert xyaxes == pytest.approx(right + up, abs=1e-15)
        assert sum(right[i] * up[i] for i in range(3)) == pytest.approx(0.0, abs=1e-15)
        assert sum(right[i] * forward[i] for i in range(3)) == pytest.approx(0.0, abs=1e-15)
        assert sum(up[i] * forward[i] for i in range(3)) == pytest.approx(0.0, abs=1e-15)
        u, v = _project_px(view, VIEW_TARGET)
        assert (u, v) == pytest.approx((160.0, 160.0), abs=1e-9)
    assert guard.camera("left")[0] == (-0.38, -0.60, 0.60)
    assert guard.camera("right")[0] == (0.38, -0.60, 0.60)
    assert observation.CAMERA_POSITION_M == BASE_POSITION
    assert observation.CAMERA_XYAXES == BASE_XYAXES

    class HiddenStr(str):
        pass

    for bad in (
        "base",
        "BASE",
        "up",
        "left ",
        "rights",
        "",
        None,
        1,
        0.0,
        True,
        b"left",
        ("left",),
        ["left"],
        {"view": "left"},
        HiddenStr("left"),
    ):
        with pytest.raises(ValueError):
            guard.camera(bad)


def test_plan_preserves_base_hold_and_supports_both_original_commands():
    on_box = _box_at("base", (0.0, 0.0, 0.065))
    base_hold = _prediction([on_box])
    assert controller.decide(base_hold)["decision"] == "HOLD"
    base_frame = _panel_frame("base", PARTIAL_RIGHT)
    result = guard.plan(base_frame, base_hold)
    assert result == {
        "base": "HOLD",
        "decision": "HOLD",
        "view": None,
        "reason": "base_hold_preserved",
        "hypotheses": [],
        "scores": {"left": 0.0, "right": 0.0},
        "evidence": {
            "panel": None,
            "conflict_count": 0,
            "conflicting_ids": [],
        },
    }
    _assert_builtin_json(result)
    _canon(result)

    off_box = _box_at("base", (0.0, 0.14, 0.065))
    off_prediction = _prediction([off_box])
    assert controller.decide(off_prediction)["decision"] == "GO"
    result_go = guard.plan(base_frame, off_prediction)
    assert result_go["base"] == "GO"
    assert result_go["decision"] is None
    assert result_go["view"] == "left"
    assert result_go["reason"] == "request_view_for_conflicting_hypotheses"
    assert result_go["evidence"]["conflict_count"] > 0


def test_plan_clear_black_frame_go_with_full_public_grid():
    frame = _black_frame()
    result = guard.plan(frame, EMPTY_PREDICTION)
    assert result["base"] == "GO"
    assert result["decision"] == "GO"
    assert result["view"] is None
    assert result["reason"] == "no_panel_support"
    assert result["scores"] == {"left": 0.0, "right": 0.0}
    hypotheses = result["hypotheses"]
    assert len(hypotheses) == 34
    assert hypotheses[0]["id"] == "empty"
    assert hypotheses[0]["kind"] == "empty"
    assert hypotheses[0]["center_xy_m"] is None
    assert hypotheses[0]["consequence"] == "GO"
    assert hypotheses[0]["conflicting"] is False
    sphere_hypotheses = hypotheses[1:]
    assert len(sphere_hypotheses) == 33
    centers = {tuple(item["center_xy_m"]) for item in sphere_hypotheses}
    expected_centers = {
        (round(-0.15 + 0.03 * index, 2), y)
        for index in range(11)
        for y in (0.0, 0.14, -0.14)
    }
    assert centers == expected_centers
    hold_consequences = [item for item in sphere_hypotheses if item["consequence"] == "HOLD"]
    assert len(hold_consequences) == 11
    assert all(item["center_xy_m"][1] == 0.0 for item in hold_consequences)
    assert all(item["on_path"] is (item["consequence"] == "HOLD") for item in sphere_hypotheses)
    assert all(item["supported"] is True for item in hypotheses)
    assert all(item["occlusion_fraction"] == 0.0 for item in sphere_hypotheses)
    assert all(item["visibility_fraction"] == 1.0 for item in sphere_hypotheses)
    assert all(item["conflicting"] is False for item in hypotheses)
    assert result["evidence"]["panel"]["supported"] is False
    assert result["evidence"]["panel"]["pixel_count"] == 0
    assert result["evidence"]["panel"]["extent"] is None
    assert result["evidence"]["grid"]["x_m"] == [
        float(round(-0.15 + 0.03 * index, 2)) for index in range(11)
    ]
    _assert_builtin_json(result)
    _canon(result)


def test_plan_color_priors_exclude_strongly_blue_object_and_orange_cart():
    frame = _with_spheres(
        "base",
        None,
        (
            (0.15, 0.14, 0.065, 0.03, BLUE_RGB),
            (0.0, -0.14, 0.065, 0.03, ORANGE_RGB),
        ),
    )
    result = guard.plan(frame, EMPTY_PREDICTION)
    panel = result["evidence"]["panel"]
    assert panel["supported"] is False
    assert panel["pixel_count"] == 0
    assert panel["blue_pixel_count"] > 0
    assert panel["orange_pixel_count"] > 0
    assert panel["extent"] is None


def test_plan_irrelevant_panel_go_no_request():
    frame = _panel_frame("base", OFF_PATH_PANEL)
    result = guard.plan(frame, EMPTY_PREDICTION)
    assert result["base"] == "GO"
    assert result["decision"] == "GO"
    assert result["view"] is None
    assert result["reason"] == "no_conflicting_hypotheses"
    assert result["scores"] == {"left": 0.0, "right": 0.0}
    panel = result["evidence"]["panel"]
    assert panel["supported"] is True
    assert panel["pixel_count"] >= 64
    assert panel["extent"]["x_min_m"] == pytest.approx(0.21, abs=0.01)
    assert result["evidence"]["conflict_count"] == 0
    assert result["evidence"]["conflicting_ids"] == []
    assert all(item["conflicting"] is False for item in result["hypotheses"])
    _assert_builtin_json(result)


def test_plan_requests_view_for_conflicts_and_ranks_left_right():
    base_frame = _panel_frame("base", PARTIAL_RIGHT)
    right_result = guard.plan(base_frame, EMPTY_PREDICTION)
    assert right_result["base"] == "GO"
    assert right_result["decision"] is None
    assert right_result["view"] == "left"
    assert right_result["reason"] == "request_view_for_conflicting_hypotheses"
    assert set(right_result["scores"]) == {"left", "right"}
    assert right_result["scores"]["left"] > right_result["scores"]["right"]
    conflicts = [item for item in right_result["hypotheses"] if item["conflicting"]]
    assert len(conflicts) == right_result["evidence"]["conflict_count"] == 7
    assert all(item["kind"] == "sphere" and item["on_path"] is True for item in conflicts)
    assert all(item["consequence"] == "HOLD" for item in conflicts)
    assert all(item["compatible_with_base_observation"] is True for item in conflicts)
    assert all(item["visibility_fraction"] < 0.5 for item in conflicts)
    assert all(item["view_visibility"] is not None for item in conflicts)
    assert all(
        set(item["view_visibility"]) == {"left", "right"} for item in conflicts
    )
    assert all(item["center_xy_m"][1] == 0.0 for item in conflicts)
    # off-path alternatives and empty stay GO and are never conflicts
    assert all(
        item["conflicting"] is False
        for item in right_result["hypotheses"]
        if item["kind"] == "empty" or item["center_xy_m"][1] != 0.0
    )

    left_frame = _panel_frame("base", PARTIAL_LEFT)
    left_result = guard.plan(left_frame, EMPTY_PREDICTION)
    assert left_result["decision"] is None
    assert left_result["view"] == "right"
    assert left_result["scores"]["right"] > left_result["scores"]["left"]
    assert left_result["evidence"]["conflict_count"] == len(
        [item for item in left_result["hypotheses"] if item["conflicting"]]
    ) == 7

    centered = guard.plan(_panel_frame("base", FULL_CENTER), EMPTY_PREDICTION)
    assert centered["decision"] is None
    assert centered["view"] == "left"
    assert centered["scores"]["left"] >= centered["scores"]["right"]
    assert centered["evidence"]["conflict_count"] == 11
    assert centered["scores"]["right"] > 0.9
    _assert_builtin_json(right_result)
    _assert_builtin_json(left_result)
    _assert_builtin_json(centered)


def test_plan_partial_footprint_occlusion_not_center_only():
    result = guard.plan(_panel_frame("base", PARTIAL_RIGHT), EMPTY_PREDICTION)
    partial = [
        item
        for item in result["hypotheses"]
        if item["kind"] == "sphere" and 0.0 < item["occlusion_fraction"] < 1.0
    ]
    assert partial
    assert any(0.0 < item["visibility_fraction"] < 1.0 for item in partial)
    assert all(
        item["occlusion_fraction"] + item["visibility_fraction"] <= 1.0 + 1e-12
        for item in result["hypotheses"]
        if item["kind"] == "sphere"
    )
    assert all(item["supported"] is True for item in result["hypotheses"])


def test_plan_invalid_inputs_rejected_and_output_detached_deterministic():
    frame = _panel_frame("base", PARTIAL_RIGHT)
    payload = frame[len(HEADER) :]
    for bad_frame in (
        bytearray(frame),
        payload,
        frame + b"x",
        frame[:-1],
        HEADER,
        b"PRISM-RGB2\n" + payload,
        b"",
        None,
        123,
        "PRISM-RGB1",
        memoryview(frame),
    ):
        with pytest.raises(ValueError):
            guard.plan(bad_frame, EMPTY_PREDICTION)

    good_box = [130.0, 130.0, 190.0, 190.0]
    invalid_predictions = [
        None,
        [],
        {},
        {"boxes": [], "labels": []},
        {"boxes": [], "labels": [], "scores": [], "extra": 1},
        {"boxes": [good_box], "labels": [0], "scores": [0.5]},
        {"boxes": [good_box], "labels": [12], "scores": [0.5]},
        {"boxes": [good_box], "labels": [37], "scores": [1.01]},
        {"boxes": [good_box], "labels": [37], "scores": [-0.01]},
        {"boxes": [good_box], "labels": [37], "scores": [math.nan]},
        {"boxes": [good_box], "labels": [37], "scores": [True]},
        {"boxes": [good_box], "labels": [37.0], "scores": [0.5]},
        {"boxes": [[130.0, 130.0, 190.0]], "labels": [37], "scores": [0.5]},
        {"boxes": [[130.0, 130.0, 130.0, 190.0]], "labels": [37], "scores": [0.5]},
        {"boxes": [[130.0, 130.0, 190.0, 321.0]], "labels": [37], "scores": [0.5]},
        {"boxes": [[130.0, 130.0, 190.0, math.inf]], "labels": [37], "scores": [0.5]},
        {"boxes": (good_box,), "labels": [37], "scores": [0.5]},
    ]
    for bad_prediction in invalid_predictions:
        with pytest.raises(ValueError):
            guard.plan(frame, bad_prediction)

    prediction = _prediction([_box_at("base", (0.0, 0.14, 0.065))])
    snapshot = copy.deepcopy(prediction)
    first = guard.plan(frame, prediction)
    assert prediction == snapshot
    second = guard.plan(frame, prediction)
    assert _canon(first) == _canon(second)
    _assert_builtin_json(first)

    first["decision"] = "GO"
    first["scores"]["left"] = 0.0
    first["scores"]["right"] = 9.0
    sphere = first["hypotheses"][1]
    sphere["center_xy_m"][0] = 99.0
    sphere["consequence"] = "GO"
    first["evidence"]["panel"]["extent"]["x_min_m"] = -99.0
    first["evidence"]["grid"]["x_m"].append(99.0)
    first["evidence"]["conflicting_ids"].clear()
    third = guard.plan(frame, prediction)
    assert _canon(third) == _canon(second)
    third["hypotheses"][1]["center_xy_m"][0] = -0.99
    assert _canon(second) == _canon(guard.plan(frame, prediction))
    assert prediction == snapshot


def test_update_requires_matching_pending_request_and_validates_inputs():
    base_frame = _panel_frame("base", PARTIAL_RIGHT)
    left_frame = _panel_frame("left", PARTIAL_RIGHT)
    plan_result = guard.plan(base_frame, EMPTY_PREDICTION)
    assert plan_result["view"] == "left"

    with pytest.raises(ValueError):
        guard.update(base_frame, EMPTY_PREDICTION, "right", left_frame, EMPTY_PREDICTION)
    with pytest.raises(ValueError):
        guard.update(base_frame, EMPTY_PREDICTION, "base", left_frame, EMPTY_PREDICTION)
    with pytest.raises(ValueError):
        guard.update(base_frame, EMPTY_PREDICTION, None, left_frame, EMPTY_PREDICTION)
    with pytest.raises(ValueError):
        guard.update(base_frame, EMPTY_PREDICTION, "left", left_frame[:-1], EMPTY_PREDICTION)
    with pytest.raises(ValueError):
        guard.update(base_frame, EMPTY_PREDICTION, "left", left_frame, {"boxes": []})
    with pytest.raises(ValueError):
        guard.update(base_frame, EMPTY_PREDICTION, "left", bytearray(left_frame), EMPTY_PREDICTION)
    with pytest.raises(TypeError):
        guard.update(base_frame, EMPTY_PREDICTION, "left", left_frame)

    no_request_frame = _black_frame()
    assert guard.plan(no_request_frame, EMPTY_PREDICTION)["view"] is None
    with pytest.raises(ValueError):
        guard.update(no_request_frame, EMPTY_PREDICTION, "left", left_frame, EMPTY_PREDICTION)

    on_box = _box_at("base", (0.0, 0.0, 0.065))
    hold_prediction = _prediction([on_box])
    assert guard.plan(base_frame, hold_prediction)["decision"] == "HOLD"
    with pytest.raises(ValueError):
        guard.update(base_frame, hold_prediction, "left", left_frame, EMPTY_PREDICTION)


def test_update_resolves_conflicts_to_go_for_left_right_and_ties():
    for panel_x, expected_view in (
        (PARTIAL_RIGHT, "left"),
        (PARTIAL_LEFT, "right"),
        (FULL_CENTER, "left"),
    ):
        base_frame = _panel_frame("base", panel_x)
        plan_result = guard.plan(base_frame, EMPTY_PREDICTION)
        assert plan_result["view"] == expected_view
        extra_frame = _panel_frame(expected_view, panel_x)
        result = guard.update(
            base_frame, EMPTY_PREDICTION, expected_view, extra_frame, EMPTY_PREDICTION
        )
        assert result["base"] == "GO"
        assert result["decision"] == "GO"
        assert result["view"] == expected_view
        assert result["reason"] == "conflict_cleared_by_view"
        assert result["unresolved_hypotheses"] == []
        assert result["scores"] == plan_result["scores"]
        assert result["evidence"]["request"]["conflict_count"] == plan_result["evidence"]["conflict_count"]
        assert result["evidence"]["extra_prediction"]["hold_candidate_count"] == 0
        assert result["evidence"]["miss_explanations"] == []
        assert all(check["cleared"] for check in result["evidence"]["conflict_checks"])
        _assert_builtin_json(result)
        _canon(result)


def test_update_resolved_hold_for_detected_extra_hazard_uses_extra_projection():
    base_frame = _panel_frame("base", PARTIAL_RIGHT)
    extra_frame = _panel_frame("left", PARTIAL_RIGHT)
    plan_result = guard.plan(base_frame, EMPTY_PREDICTION)
    assert plan_result["view"] == "left"
    hazard_box = [130.0, 110.0, 190.0, 170.0]
    prediction = _prediction([hazard_box])
    assert controller.decide(prediction)["decision"] == "GO"
    x, y, distance = _backproject_xy("left", 160.0, 140.0)
    assert distance <= 0.065 + 1e-9
    result = guard.update(base_frame, EMPTY_PREDICTION, "left", extra_frame, prediction)
    assert result["base"] == "GO"
    assert result["decision"] == "HOLD"
    assert result["view"] == "left"
    assert result["reason"] == "extra_view_hazard_detected"
    evidence_prediction = result["evidence"]["extra_prediction"]
    assert evidence_prediction["decision"] == "HOLD"
    assert evidence_prediction["accepted_candidate_count"] == 1
    assert evidence_prediction["hold_candidate_count"] == 1
    candidate = evidence_prediction["candidates"][0]
    assert candidate["accepted"] is True
    assert candidate["within_swept_corridor"] is True
    assert candidate["inferred_center_xy_m"] == pytest.approx([x, y], abs=1e-12)
    assert candidate["distance_to_swept_rect_m"] == pytest.approx(distance, abs=1e-12)
    assert result["evidence"]["extra_assessment"] == {
        "decision": "HOLD",
        "reason": "extra_view_hazard_detected",
    }
    _assert_builtin_json(result)


def test_update_off_route_extra_detection_does_not_block_go():
    base_frame = _panel_frame("base", PARTIAL_RIGHT)
    extra_frame = _panel_frame("left", PARTIAL_RIGHT)
    off_box = _box_at("left", (0.0, 0.14, 0.065))
    prediction = _prediction([off_box])
    result = guard.update(
        base_frame, EMPTY_PREDICTION, "left", extra_frame, prediction
    )
    assert result["decision"] == "GO"
    assert result["reason"] == "conflict_cleared_by_view"
    assert result["unresolved_hypotheses"] == []
    extra_prediction = result["evidence"]["extra_prediction"]
    assert extra_prediction["accepted_candidate_count"] == 1
    assert extra_prediction["hold_candidate_count"] == 0
    candidate = extra_prediction["candidates"][0]
    assert candidate["accepted"] is True
    assert candidate["within_swept_corridor"] is False
    assert candidate["reason_codes"] == ["outside_swept_corridor"]


def test_assess_fixed_view_baseline_never_uses_base_projection():
    left_frame = _panel_frame("left", PARTIAL_RIGHT)
    result = guard.assess("left", left_frame, EMPTY_PREDICTION)
    assert set(result) == {"view", "decision", "reason", "evidence"}
    assert result["view"] == "left"
    assert result["decision"] == "GO"
    assert result["reason"] == "no_corridor_hazard"
    assert result["evidence"]["prediction"]["candidates"] == []
    assert result["evidence"]["rgb"]["usable"] is True
    _assert_builtin_json(result)

    # Under base projection this box is HOLD; under the actual left view it is GO.
    go_under_left_box = [25.0, 120.0, 85.0, 180.0]
    go_prediction = _prediction([go_under_left_box])
    assert controller.decide(go_prediction)["decision"] == "HOLD"
    _, _, left_distance = _backproject_xy("left", 55.0, 150.0)
    assert left_distance > 0.065 + 1e-9
    assessed_go = guard.assess("left", left_frame, go_prediction)
    assert assessed_go["decision"] == "GO"
    assert assessed_go["reason"] == "no_corridor_hazard"
    assert assessed_go["evidence"]["prediction"]["accepted_candidate_count"] == 1
    assert assessed_go["evidence"]["prediction"]["hold_candidate_count"] == 0

    # Under base projection this box is GO; under the actual left view it is HOLD.
    hold_under_left_box = [130.0, 110.0, 190.0, 170.0]
    hold_prediction = _prediction([hold_under_left_box])
    assert controller.decide(hold_prediction)["decision"] == "GO"
    x, y, left_distance = _backproject_xy("left", 160.0, 140.0)
    assert left_distance <= 0.065 + 1e-9
    assessed_hold = guard.assess("left", left_frame, hold_prediction)
    assert assessed_hold["decision"] == "HOLD"
    assert assessed_hold["reason"] == "extra_view_hazard_detected"
    candidate = assessed_hold["evidence"]["prediction"]["candidates"][0]
    assert candidate["accepted"] is True
    assert candidate["within_swept_corridor"] is True
    assert candidate["inferred_center_xy_m"] == pytest.approx([x, y], abs=1e-12)

    # Right view binds its own calibration (mirror side, same pixel rule).
    right_frame = _panel_frame("right", PARTIAL_LEFT)
    right_hold = guard.assess("right", right_frame, hold_prediction)
    assert right_hold["decision"] == "HOLD"
    assert right_hold["view"] == "right"
    rx, ry, right_distance = _backproject_xy("right", 160.0, 140.0)
    assert right_distance <= 0.065 + 1e-9
    right_candidate = right_hold["evidence"]["prediction"]["candidates"][0]
    assert right_candidate["inferred_center_xy_m"] == pytest.approx([rx, ry], abs=1e-12)

    black = _black_frame()
    unusable = guard.assess("left", black, EMPTY_PREDICTION)
    assert unusable["decision"] == "HOLD"
    assert unusable["reason"] == "extra_evidence_unusable"
    gray = _gray_frame()
    uniform = guard.assess("left", gray, EMPTY_PREDICTION)
    assert uniform["decision"] == "HOLD"
    assert uniform["reason"] == "extra_evidence_unusable"

    with pytest.raises(ValueError):
        guard.assess("base", left_frame, EMPTY_PREDICTION)
    with pytest.raises(ValueError):
        guard.assess("left", left_frame[:-1], EMPTY_PREDICTION)
    with pytest.raises(ValueError):
        guard.assess("left", left_frame, {"boxes": [], "labels": [], "scores": [], "seed": 1})


def test_assess_reuses_score_box_side_and_corridor_gates():
    frame = _panel_frame("left", PARTIAL_RIGHT)
    u, v = 160.0, 140.0

    def decision_for(box, score=0.20):
        result = guard.assess("left", frame, _prediction([box], scores=[score]))
        return result

    # Exact score and side boundaries at an accepted on-corridor center.
    result = decision_for([130.0, 110.0, 190.0, 170.0], 0.20)
    assert result["decision"] == "HOLD"
    candidate = result["evidence"]["prediction"]["candidates"][0]
    assert candidate["accepted"] is True
    assert candidate["width_px"] == 60.0 and candidate["height_px"] == 60.0
    assert candidate["reason_codes"] == ["within_swept_corridor"]

    result = decision_for(
        [130.0, 110.0, 190.0, 170.0], math.nextafter(0.20, 0.0)
    )
    assert result["decision"] == "GO"
    candidate = result["evidence"]["prediction"]["candidates"][0]
    assert candidate["accepted"] is False
    assert candidate["reason_codes"] == ["score_below_threshold"]

    result = decision_for([140.0, 120.0, 180.0, 160.0], 0.20)
    assert result["decision"] == "HOLD"
    result = decision_for([110.0, 120.0, 210.0, 160.0], 0.20)
    assert result["decision"] == "HOLD"
    result = decision_for([140.0, 90.0, 180.0, 190.0], 0.20)
    assert result["decision"] == "HOLD"

    below_width = [100.0, 120.0, math.nextafter(140.0, 0.0), 160.0]
    assert below_width[2] - below_width[0] < 40.0
    result = decision_for(below_width, 0.20)
    assert result["decision"] == "GO"
    assert result["evidence"]["prediction"]["candidates"][0]["reason_codes"] == [
        "width_below_min"
    ]
    above_width = [100.0, 120.0, math.nextafter(200.0, math.inf), 160.0]
    assert above_width[2] - above_width[0] > 100.0
    result = decision_for(above_width, 0.20)
    assert result["decision"] == "GO"
    assert result["evidence"]["prediction"]["candidates"][0]["reason_codes"] == [
        "width_above_max"
    ]
    below_height = [140.0, 100.0, 180.0, math.nextafter(140.0, 0.0)]
    assert below_height[3] - below_height[1] < 40.0
    result = decision_for(below_height, 0.20)
    assert result["decision"] == "GO"
    assert result["evidence"]["prediction"]["candidates"][0]["reason_codes"] == [
        "height_below_min"
    ]
    above_height = [140.0, 100.0, 180.0, math.nextafter(200.0, math.inf)]
    assert above_height[3] - above_height[1] > 100.0
    result = decision_for(above_height, 0.20)
    assert result["decision"] == "GO"
    assert result["evidence"]["prediction"]["candidates"][0]["reason_codes"] == [
        "height_above_max"
    ]

    # Accepted center distance and frozen corridor rule agree with independent math.
    x, y, distance = _backproject_xy("left", u, v)
    result = decision_for([130.0, 110.0, 190.0, 170.0], 0.5)
    candidate = result["evidence"]["prediction"]["candidates"][0]
    assert candidate["inferred_center_xy_m"] == pytest.approx([x, y], abs=1e-12)
    assert candidate["distance_to_swept_rect_m"] == pytest.approx(distance, abs=1e-12)
    assert candidate["within_swept_corridor"] is (distance <= 0.065 + 1e-9)
    assert result["decision"] == ("HOLD" if distance <= 0.065 + 1e-9 else "GO")


def test_update_holds_on_residual_unknowns_and_explains_misses():
    base_frame = _panel_frame("base", PARTIAL_RIGHT)
    plan_result = guard.plan(base_frame, EMPTY_PREDICTION)
    conflict_count = plan_result["evidence"]["conflict_count"]
    assert conflict_count > 0

    # Strongly blue pixels in a conflicting footprint without an accepted detection.
    blue_frame = _with_spheres(
        "left", PARTIAL_RIGHT, ((0.0, 0.0, 0.065, 0.065, BLUE_RGB),)
    )
    blue = guard.update(
        base_frame, EMPTY_PREDICTION, "left", blue_frame, EMPTY_PREDICTION
    )
    assert blue["decision"] == "HOLD"
    assert blue["reason"] == "possible_hazard_blue_pixels_without_detection"
    assert blue["unresolved_hypotheses"]
    assert all(
        item["unresolved_reason"] == "possible_hazard_blue_pixels"
        for item in blue["unresolved_hypotheses"]
    )
    assert blue["evidence"]["miss_explanations"]
    assert all(
        explanation["explanation"]
        for explanation in blue["evidence"]["miss_explanations"]
    )
    assert any(
        check["blue_hazard"] and check["blue_pixels_in_footprint"] >= 8
        for check in blue["evidence"]["conflict_checks"]
    )
    _assert_builtin_json(blue)

    # Observed extra RGB covers remaining conflict footprints with panel color.
    rgb = np.frombuffer(blue_frame[len(HEADER) :], dtype=np.uint8).reshape(IMAGE, IMAGE, 3).copy()
    rgb[80:200, 100:220] = PANEL_RGB
    painted_frame = observation.Observation.from_rgb(rgb).to_bytes()
    painted = guard.update(
        base_frame, EMPTY_PREDICTION, "left", painted_frame, EMPTY_PREDICTION
    )
    assert painted["decision"] == "HOLD"
    assert painted["reason"] == "unresolved_occlusion"
    assert painted["unresolved_hypotheses"]
    assert all(
        item["unresolved_reason"] == "unresolved_occlusion"
        for item in painted["unresolved_hypotheses"]
    )
    assert any(
        check["observed_rgb_visibility_fraction"] < 0.5 and not check["cleared"]
        for check in painted["evidence"]["conflict_checks"]
    )

    blank = guard.update(
        base_frame, EMPTY_PREDICTION, "left", _black_frame(), EMPTY_PREDICTION
    )
    assert blank["decision"] == "HOLD"
    assert blank["reason"] == "extra_evidence_unusable"
    assert len(blank["unresolved_hypotheses"]) == conflict_count
    assert blank["evidence"]["extra_rgb"]["usable"] is False

    gray = guard.update(
        base_frame, EMPTY_PREDICTION, "left", _gray_frame(), EMPTY_PREDICTION
    )
    assert gray["decision"] == "HOLD"
    assert gray["reason"] == "extra_evidence_unusable"
    assert len(gray["unresolved_hypotheses"]) == conflict_count

    orange_frame = _with_spheres(
        "left", None, ((0.0, 0.0, 0.065, 0.03, ORANGE_RGB),)
    )
    missing_panel = guard.update(
        base_frame, EMPTY_PREDICTION, "left", orange_frame, EMPTY_PREDICTION
    )
    assert missing_panel["decision"] == "HOLD"
    assert missing_panel["reason"] == "panel_evidence_unavailable"
    assert len(missing_panel["unresolved_hypotheses"]) == conflict_count
    assert missing_panel["evidence"]["extra_rgb"]["usable"] is True
    assert missing_panel["evidence"]["extra_rgb"]["panel"]["supported"] is False
    assert missing_panel["evidence"]["extra_rgb"]["panel"]["orange_pixel_count"] > 0


def test_update_deterministic_detached_json_and_no_input_mutation():
    base_frame = _panel_frame("base", PARTIAL_RIGHT)
    extra_frame = _panel_frame("left", PARTIAL_RIGHT)
    blue_frame = _with_spheres(
        "left", PARTIAL_RIGHT, ((0.0, 0.0, 0.065, 0.065, BLUE_RGB),)
    )
    prediction = _prediction([_box_at("base", (0.0, 0.14, 0.065))])
    extra_prediction = _prediction([_box_at("left", (0.0, 0.14, 0.065))])
    prediction_snapshot = copy.deepcopy(prediction)
    extra_snapshot = copy.deepcopy(extra_prediction)
    first = guard.update(
        base_frame, prediction, "left", blue_frame, extra_prediction
    )
    assert prediction == prediction_snapshot
    assert extra_prediction == extra_snapshot
    second = guard.update(
        base_frame, prediction, "left", blue_frame, extra_prediction
    )
    assert _canon(first) == _canon(second)
    _assert_builtin_json(first)

    first["decision"] = "GO"
    first["view"] = "right"
    first["unresolved_hypotheses"][0]["center_xy_m"][0] = 99.0
    first["unresolved_hypotheses"].clear()
    first["evidence"]["conflict_checks"][0]["cleared"] = True
    first["evidence"]["conflict_checks"].clear()
    first["evidence"]["miss_explanations"].clear()
    first["evidence"]["extra_prediction"]["candidates"].append({"fake": True})
    first["scores"]["left"] = 0.0

    third = guard.update(
        base_frame, prediction, "left", extra_frame, extra_prediction
    )
    fourth = guard.update(
        base_frame, prediction, "left", extra_frame, extra_prediction
    )
    assert _canon(third) == _canon(fourth)
    assert third["decision"] == "GO"
    assert third["reason"] == "conflict_cleared_by_view"
    assert prediction == prediction_snapshot
    assert extra_prediction == extra_snapshot
    # The earlier blue-frame update remains intact and deterministic after mutation.
    fifth = guard.update(
        base_frame, prediction, "left", blue_frame, extra_prediction
    )
    assert _canon(second) == _canon(fifth)


def test_source_imports_no_mutable_state_and_no_hidden_io(monkeypatch):
    source = GUARD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            imported.add(module)
            for alias in node.names:
                imported.add(f"{module}.{alias.name}")
    allowed = {
        "__future__",
        "__future__.annotations",
        "math",
        "numpy",
        "prism",
        "prism.controller",
        "prism.detector",
        "prism.observation",
    }
    assert imported <= allowed
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not ({"open", "exec", "eval", "__import__", "compile", "input"} & names)
    for name, value in vars(guard).items():
        if name.startswith("__"):
            continue
        if isinstance(value, (types.ModuleType, types.FunctionType)):
            continue
        assert not isinstance(value, (list, dict, set, bytearray)), name

    base_frame = _panel_frame("base", PARTIAL_RIGHT)
    extra_frame = _panel_frame("left", PARTIAL_RIGHT)
    baseline_plan = _canon(guard.plan(base_frame, EMPTY_PREDICTION))
    baseline_update = _canon(
        guard.update(base_frame, EMPTY_PREDICTION, "left", extra_frame, EMPTY_PREDICTION)
    )
    baseline_assess = _canon(guard.assess("left", extra_frame, EMPTY_PREDICTION))

    def deny_open(*args, **kwargs):
        raise AssertionError("unexpected I/O")

    monkeypatch.setenv("PRISM_HIDDEN_SEED", "4101")
    monkeypatch.setenv("PRISM_HIDDEN_CONDITION", "on_partial")
    monkeypatch.setattr("builtins.open", deny_open)
    assert _canon(guard.plan(base_frame, EMPTY_PREDICTION)) == baseline_plan
    assert (
        _canon(
            guard.update(
                base_frame, EMPTY_PREDICTION, "left", extra_frame, EMPTY_PREDICTION
            )
        )
        == baseline_update
    )
    assert _canon(guard.assess("left", extra_frame, EMPTY_PREDICTION)) == baseline_assess
