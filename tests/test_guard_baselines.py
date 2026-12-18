"""PRISM-TASK-0045 tests: pure comparison-policy baselines and ablations.

Synthetic RGB frames (0006 wire codec) and native-format prediction doubles only.
No simulator, detector inference, WORLD import, artifact, held-out data or file
reads of evidence. Projection math and the panel ray-cast renderer below use
independent declared public camera geometry, not guard_baselines internals.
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

from prism import controller, guard, guard_baselines, observation

ROOT = Path(__file__).resolve().parents[1]
BASELINES_PATH = ROOT / "src" / "prism" / "guard_baselines.py"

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
PANEL_FRONT_Y = -0.25
PANEL_HEIGHT = 0.24

FULL_CENTER = (-0.13, 0.13)
PARTIAL_RIGHT = (-0.03, 0.23)
PARTIAL_LEFT = (-0.23, 0.03)
OFF_PATH_PANEL = (0.21, 0.35)
POLICIES = (
    "fixed_left",
    "fixed_right",
    "score_margin_left",
    "path_visibility_left",
    "conflict_left",
    "conflict_ranked",
)
VALID_LABEL = 37
EMPTY_PREDICTION = {"boxes": [], "labels": [], "scores": []}


def _empty_prediction():
    return {"boxes": [], "labels": [], "scores": []}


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


def _prediction(boxes, labels=None, scores=None):
    return {
        "boxes": [list(box) for box in boxes],
        "labels": [VALID_LABEL] * len(boxes) if labels is None else list(labels),
        "scores": [0.5] * len(boxes) if scores is None else list(scores),
    }


def _frame_from_rgb(rgb):
    return observation.Observation.from_rgb(rgb).to_bytes()


def _frame_with_pixels(pixels, color=PANEL_RGB):
    rgb = np.zeros((IMAGE, IMAGE, 3), dtype=np.uint8)
    for row, column in pixels:
        rgb[row, column] = color
    return _frame_from_rgb(rgb)


def _black_frame():
    return _frame_from_rgb(np.zeros((IMAGE, IMAGE, 3), dtype=np.uint8))


def _gray_frame():
    return _frame_from_rgb(np.full((IMAGE, IMAGE, 3), 100, dtype=np.uint8))


def _usable_frame():
    rgb = np.zeros((IMAGE, IMAGE, 3), dtype=np.uint8)
    rgb[100:110, 100:110] = PANEL_RGB
    return _frame_from_rgb(rgb)


@lru_cache(maxsize=None)
def _render_panel_frame(view, panel_x, panel_z=(0.0, PANEL_HEIGHT)):
    """Ray-cast synthetic panel RGB frame from independent declared camera geometry."""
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
    return _frame_from_rgb(rgb)


def _panel_frame(view, panel_x):
    return _render_panel_frame(view, panel_x)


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


def _pending_cases():
    margin_pred = _prediction([[110.0, 130.0, 150.0, 170.0]], scores=[0.17])
    return [
        ("fixed_left", _black_frame(), _empty_prediction(), "left"),
        ("fixed_right", _black_frame(), _empty_prediction(), "right"),
        ("score_margin_left", _black_frame(), margin_pred, "left"),
        ("path_visibility_left", _frame_with_pixels([(160, 160)]), _empty_prediction(), "left"),
        ("conflict_left", _panel_frame("base", PARTIAL_RIGHT), _empty_prediction(), "left"),
        ("conflict_ranked", _panel_frame("base", PARTIAL_RIGHT), _empty_prediction(), "left"),
        ("conflict_ranked", _panel_frame("base", PARTIAL_LEFT), _empty_prediction(), "right"),
    ]


def _sample_map():
    mapping = {}
    for step in range(-220, 221):
        x = step / 1000.0
        u, v = _project_px("base", (x, 0.0, 0.065))
        assert math.isfinite(u) and math.isfinite(v)
        mapping.setdefault((math.floor(v), math.floor(u)), []).append(step)
    return mapping


def test_path_visibility_projection_pixel_boundaries_and_controls():
    mapping = _sample_map()
    assert sum(len(steps) for steps in mapping.values()) == 441
    assert len(mapping) == 220
    assert {row for row, _column in mapping} == {160}
    assert min(column for _row, column in mapping) == 50
    assert max(column for _row, column in mapping) == 269
    assert -220 in mapping[(160, 50)] and 220 in mapping[(160, 269)]
    # Floor boundary: sample 0 projects to u=160.0 and floor-compatible u=160.997 share col 160.
    assert sorted(mapping[(160, 160)]) == [0, 1, 2]
    assert sorted(mapping[(160, 159)]) == [-2, -1]

    def planned(pixels):
        frame = _frame_with_pixels(pixels)
        return guard_baselines.plan("path_visibility_left", frame, _empty_prediction())

    route_pixels = set(mapping)
    full = planned(route_pixels)
    assert full == {
        "policy": "path_visibility_left",
        "base": "GO",
        "decision": None,
        "view": "left",
        "reason": "request_path_visibility_blocked",
        "evidence": {
            "sample_count": 441,
            "blocked_count": 441,
            "blocked_fraction": 1.0,
        },
    }
    _assert_builtin_json(full)
    _canon(full)

    clear = planned(())
    assert clear == {
        "policy": "path_visibility_left",
        "base": "GO",
        "decision": "GO",
        "view": None,
        "reason": "path_visibility_clear",
        "evidence": {"sample_count": 441, "blocked_count": 0, "blocked_fraction": 0.0},
    }
    assert guard_baselines.plan("path_visibility_left", _black_frame(), EMPTY_PREDICTION) == clear
    assert planned(((100, 160), (161, 160), (160, 49), (160, 270))) == clear

    # Isolated single panel-colored pixel triggers; counts samples, not unique pixels.
    center = planned(((160, 160),))
    assert center["decision"] is None and center["view"] == "left"
    assert center["evidence"]["blocked_count"] == 3
    assert center["evidence"]["blocked_fraction"] == pytest.approx(3.0 / 441.0, abs=0.0)
    left_neighbor = planned(((160, 159),))
    assert left_neighbor["evidence"]["blocked_count"] == 2
    assert left_neighbor["evidence"]["blocked_fraction"] == pytest.approx(2.0 / 441.0, abs=0.0)
    both = planned(((160, 159), (160, 160)))
    assert both["evidence"]["blocked_count"] == 5
    assert both["evidence"]["blocked_fraction"] == pytest.approx(5.0 / 441.0, abs=0.0)
    assert planned(((159, 160),)) == clear  # wrong row is off route

    # Both encoded endpoints are included; one pixel past either end is clear.
    left_end = planned(((160, 50),))
    right_end = planned(((160, 269),))
    assert left_end["evidence"]["blocked_count"] == len(mapping[(160, 50)]) == 2
    assert right_end["evidence"]["blocked_count"] == len(mapping[(160, 269)]) == 2
    assert left_end["decision"] is None and right_end["decision"] is None
    assert planned(((160, 49), (160, 270))) == clear

    # Exact panel color rules from the reused 0036 mask; blue/orange/dark excluded.
    assert planned(((160, 160),))["evidence"]["blocked_count"] == 3
    for color in (BLUE_RGB, ORANGE_RGB, (10, 10, 10), (255, 0, 0)):
        frame = _frame_with_pixels(((160, 160),), color=color)
        result = guard_baselines.plan("path_visibility_left", frame, EMPTY_PREDICTION)
        assert result["base"] == "GO"
        assert result["decision"] == "GO"
        assert result["view"] is None
        assert result["evidence"]["blocked_count"] == 0


@pytest.mark.parametrize(
    "box,score,triggered",
    [
        ([110.0, 130.0, 150.0, 170.0], 0.15, True),
        ([110.0, 130.0, math.nextafter(150.0, 0.0), 170.0], 0.15, False),
        ([100.0, 90.0, 200.0, 190.0], math.nextafter(0.20, 0.0), True),
        ([100.0, 90.0, 200.0, 190.0], 0.20, False),
        ([110.0, 130.0, 150.0, 170.0], math.nextafter(0.15, 0.0), False),
        ([100.0, 130.0, math.nextafter(200.0, math.inf), 170.0], 0.15, False),
        ([140.0, 100.0, 180.0, math.nextafter(200.0, math.inf)], 0.15, False),
        ([110.0, 130.0, 150.0, math.nextafter(170.0, 0.0)], 0.15, False),
        ([math.nextafter(110.0, math.inf), 130.0, 150.0, 170.0], 0.15, False),
    ],
)
def test_score_margin_boundaries_include_015_and_exclude_020(box, score, triggered):
    prediction = _prediction([box], scores=[score])
    assert controller.decide(prediction)["decision"] == "GO"
    result = guard_baselines.plan("score_margin_left", _black_frame(), prediction)
    assert result["policy"] == "score_margin_left"
    assert result["base"] == "GO"
    _assert_builtin_json(result)
    if triggered:
        assert result == {
            "policy": "score_margin_left",
            "base": "GO",
            "decision": None,
            "view": "left",
            "reason": "request_score_margin",
            "evidence": {"trigger_count": 1, "supporting_indices": [0]},
        }
    else:
        assert result == {
            "policy": "score_margin_left",
            "base": "GO",
            "decision": "GO",
            "view": None,
            "reason": "no_score_margin_candidate",
            "evidence": {"trigger_count": 0, "supporting_indices": []},
        }


def test_score_margin_records_native_supporting_indices_and_empty_prediction():
    boxes = [
        [100.0, 90.0, 200.0, 190.0],  # index 0 score 0.20 excluded
        [110.0, 130.0, 150.0, 170.0],  # index 1 40x40 at 0.15 included
        [110.0, 130.0, 150.0, 170.0],  # index 2 score below 0.15
        [10.0, 10.0, 40.0, 40.0],  # index 3 width below 40
        [100.0, 90.0, 200.0, 190.0],  # index 4 100x100 just below 0.20 included
    ]
    scores = [0.20, 0.15, math.nextafter(0.15, 0.0), 0.17, math.nextafter(0.20, 0.0)]
    labels = [1, 90, 37, 55, 73]
    prediction = _prediction(boxes, labels=labels, scores=scores)
    assert controller.decide(prediction)["decision"] == "GO"
    result = guard_baselines.plan("score_margin_left", _usable_frame(), prediction)
    assert result["base"] == "GO"
    assert result["decision"] is None
    assert result["view"] == "left"
    assert result["reason"] == "request_score_margin"
    assert result["evidence"] == {"trigger_count": 2, "supporting_indices": [1, 4]}

    empty = guard_baselines.plan("score_margin_left", _black_frame(), _empty_prediction())
    assert empty["base"] == "GO"
    assert empty["decision"] == "GO"
    assert empty["view"] is None
    assert empty["reason"] == "no_score_margin_candidate"
    assert empty["evidence"] == {"trigger_count": 0, "supporting_indices": []}


def test_fixed_arms_request_named_view_on_every_go():
    for policy, view in (("fixed_left", "left"), ("fixed_right", "right")):
        for frame in (_black_frame(), _usable_frame()):
            result = guard_baselines.plan(policy, frame, _empty_prediction())
            assert result == {
                "policy": policy,
                "base": "GO",
                "decision": None,
                "view": view,
                "reason": "request_fixed_view",
                "evidence": {"trigger_count": 1},
            }
            _assert_builtin_json(result)


def test_base_hold_is_preserved_before_any_request_and_never_plans(monkeypatch):
    on_box = _box_at("base", (0.0, 0.0, 0.065))
    margin_box = [110.0, 130.0, 150.0, 170.0]
    hold_prediction = _prediction([margin_box, on_box], scores=[0.17, 0.5])
    assert controller.decide(hold_prediction)["decision"] == "HOLD"
    base_frame = _panel_frame("base", PARTIAL_RIGHT)

    def deny_plan(*args, **kwargs):
        raise AssertionError("guard.plan must not run after base HOLD")

    monkeypatch.setattr(guard, "plan", deny_plan)
    for policy in POLICIES:
        result = guard_baselines.plan(policy, base_frame, hold_prediction)
        assert result["policy"] == policy
        assert result["base"] == "HOLD"
        assert result["decision"] == "HOLD"
        assert result["view"] is None
        assert result["reason"] == "base_hold_preserved"
        if policy in ("fixed_left", "fixed_right"):
            expected_evidence = {"trigger_count": 0}
        elif policy == "score_margin_left":
            expected_evidence = {"trigger_count": 0, "supporting_indices": []}
        elif policy == "path_visibility_left":
            expected_evidence = {
                "sample_count": 0,
                "blocked_count": 0,
                "blocked_fraction": 0.0,
            }
        else:
            expected_evidence = {
                "trigger_count": 0,
                "scores": {"left": 0.0, "right": 0.0},
            }
        assert result["evidence"] == expected_evidence
        _assert_builtin_json(result)
        _canon(result)


def test_simple_policies_never_call_guard_planning(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("Guard planning/assessment called by simple policy")

    monkeypatch.setattr(guard, "plan", deny)
    monkeypatch.setattr(guard, "assess", deny)
    monkeypatch.setattr(guard, "update", deny)
    margin_pred = _prediction([[110.0, 130.0, 150.0, 170.0]], scores=[0.17])
    calls = [
        ("fixed_left", _black_frame(), _empty_prediction(), None, "left"),
        ("fixed_right", _black_frame(), _empty_prediction(), None, "right"),
        ("score_margin_left", _black_frame(), _empty_prediction(), "GO", None),
        ("score_margin_left", _black_frame(), margin_pred, None, "left"),
        ("path_visibility_left", _black_frame(), _empty_prediction(), "GO", None),
        (
            "path_visibility_left",
            _frame_with_pixels([(160, 160)]),
            _empty_prediction(),
            None,
            "left",
        ),
    ]
    for policy, frame, prediction, decision, view in calls:
        result = guard_baselines.plan(policy, frame, prediction)
        assert result["base"] == "GO"
        assert result["decision"] == decision
        assert result["view"] == view


def test_conflict_policies_mirror_guard_trigger_and_mirrored_view_choices():
    off_route = _prediction([_box_at("base", (0.0, 0.14, 0.065))])
    cases = [
        (_panel_frame("base", PARTIAL_RIGHT), _empty_prediction()),
        (_panel_frame("base", PARTIAL_LEFT), _empty_prediction()),
        (_panel_frame("base", FULL_CENTER), _empty_prediction()),
        (_panel_frame("base", OFF_PATH_PANEL), _empty_prediction()),
        (_black_frame(), _empty_prediction()),
        (_panel_frame("base", PARTIAL_RIGHT), off_route),
    ]
    requested_views = set()
    for frame, prediction in cases:
        assert controller.decide(prediction)["decision"] == "GO"
        guard_result = guard.plan(frame, prediction)
        assert guard_result["base"] == "GO"
        for policy in ("conflict_left", "conflict_ranked"):
            result = guard_baselines.plan(policy, frame, prediction)
            assert result["policy"] == policy
            assert result["base"] == "GO"
            expected_count = int(guard_result["evidence"]["conflict_count"])
            expected_scores = {
                "left": float(guard_result["scores"]["left"]),
                "right": float(guard_result["scores"]["right"]),
            }
            assert result["evidence"]["trigger_count"] == expected_count
            assert result["evidence"]["scores"] == expected_scores
            if guard_result["decision"] is None:
                requested_views.add(guard_result["view"])
                expected_view = "left" if policy == "conflict_left" else guard_result["view"]
                assert result["decision"] is None
                assert result["view"] == expected_view
                assert result["reason"] == "request_conflict_view"
                assert expected_count == guard_result["evidence"]["conflict_count"] > 0
            else:
                assert guard_result["decision"] == "GO"
                assert guard_result["view"] is None
                assert result["decision"] == "GO"
                assert result["view"] is None
                assert result["reason"] == "no_conflict_trigger"
                assert expected_count == 0
            _assert_builtin_json(result)
            _canon(result)
    assert requested_views == {"left", "right"}

    # Mirrored panels: ranked follows Guard's opposite-side request; fixed left stays left.
    mirrored = _panel_frame("base", PARTIAL_LEFT)
    guard_result = guard.plan(mirrored, _empty_prediction())
    assert guard_result["view"] == "right"
    fixed = guard_baselines.plan("conflict_left", mirrored, _empty_prediction())
    ranked = guard_baselines.plan("conflict_ranked", mirrored, _empty_prediction())
    assert fixed["view"] == "left"
    assert ranked["view"] == "right"
    assert fixed["evidence"]["scores"] == ranked["evidence"]["scores"]
    assert fixed["evidence"]["scores"]["right"] > fixed["evidence"]["scores"]["left"]


def test_update_recomputes_plan_uses_direct_assess_and_preserves_evidence(monkeypatch):
    real_plan = guard_baselines.plan
    real_assess = guard.assess
    plan_calls = []
    assess_calls = []

    def counting_plan(*args, **kwargs):
        plan_calls.append(args)
        return real_plan(*args, **kwargs)

    def counting_assess(*args, **kwargs):
        assess_calls.append(args)
        return real_assess(*args, **kwargs)

    def deny_guard_update(*args, **kwargs):
        raise AssertionError("guard.update must not be called by baselines")

    monkeypatch.setattr(guard_baselines, "plan", counting_plan)
    monkeypatch.setattr(guard, "assess", counting_assess)
    monkeypatch.setattr(guard, "update", deny_guard_update)

    hazard = _prediction([[130.0, 110.0, 190.0, 170.0]])
    extra_cases = [
        ("GO", _usable_frame(), _empty_prediction(), "GO", "no_corridor_hazard"),
        ("HOLD", _usable_frame(), hazard, "HOLD", "extra_view_hazard_detected"),
        ("unusable", _black_frame(), _empty_prediction(), "HOLD", "extra_evidence_unusable"),
        ("uniform", _gray_frame(), _empty_prediction(), "HOLD", "extra_evidence_unusable"),
    ]
    for policy, frame, prediction, view in _pending_cases():
        expected_plan = real_plan(policy, frame, prediction)
        assert expected_plan["base"] == "GO"
        assert expected_plan["decision"] is None
        assert expected_plan["view"] == view
        for tag, extra_frame, extra_prediction, expected_decision, expected_reason in extra_cases:
            plan_calls.clear()
            assess_calls.clear()
            expected_assess = real_assess(view, extra_frame, extra_prediction)
            assert expected_assess["decision"] == expected_decision, tag
            assert expected_assess["reason"] == expected_reason, tag
            result = guard_baselines.update(
                policy, frame, prediction, view, extra_frame, extra_prediction
            )
            assert len(plan_calls) == 1
            assert len(assess_calls) == 1
            assert assess_calls[0] == (view, extra_frame, extra_prediction)
            assert set(result) == {"policy", "base", "view", "decision", "reason", "evidence"}
            assert result["policy"] == policy
            assert result["base"] == "GO"
            assert result["view"] == view
            assert result["decision"] == expected_decision
            assert result["reason"] == expected_reason
            assert result["evidence"] == {
                "plan": expected_plan["evidence"],
                "assessment": expected_assess["evidence"],
            }
            _assert_builtin_json(result)
            _canon(result)


def test_update_rejects_no_request_invalid_view_mismatch_and_malformed_inputs():
    good_box = [130.0, 110.0, 190.0, 170.0]
    on_box = _box_at("base", (0.0, 0.0, 0.065))
    hold_prediction = _prediction([on_box])
    partial_right = _panel_frame("base", PARTIAL_RIGHT)
    usable = _usable_frame()
    for policy in POLICIES:
        with pytest.raises(ValueError):
            guard_baselines.update(
                policy, partial_right, hold_prediction, "left", usable, _empty_prediction()
            )

    black = _black_frame()
    for policy in ("score_margin_left", "path_visibility_left", "conflict_left", "conflict_ranked"):
        with pytest.raises(ValueError):
            guard_baselines.update(
                policy, black, _empty_prediction(), "left", usable, _empty_prediction()
            )

    class HiddenStr(str):
        pass

    for policy, frame, prediction, view in _pending_cases():
        assert guard_baselines.plan(policy, frame, prediction)["view"] == view
        other = "right" if view == "left" else "left"
        with pytest.raises(ValueError):
            guard_baselines.update(
                policy, frame, prediction, other, usable, _empty_prediction()
            )
        for bad_view in ("base", "LEFT", "", None, 1, True, b"left", HiddenStr(view)):
            with pytest.raises(ValueError):
                guard_baselines.update(
                    policy, frame, prediction, bad_view, usable, _empty_prediction()
                )
        with pytest.raises(ValueError):
            guard_baselines.update(
                policy, frame, prediction, view, frame[:-1], _empty_prediction()
            )
        with pytest.raises(ValueError):
            guard_baselines.update(
                policy, frame, prediction, view, bytearray(usable), _empty_prediction()
            )
        with pytest.raises(ValueError):
            guard_baselines.update(
                policy, frame, prediction, view, usable, {"boxes": [], "labels": [], "scores": [], "extra": 1}
            )
        with pytest.raises(ValueError):
            guard_baselines.update(
                policy,
                frame,
                prediction,
                view,
                usable,
                {"boxes": [good_box], "labels": [37, 37], "scores": [0.5]},
            )
        with pytest.raises(ValueError):
            guard_baselines.update(
                policy, frame, prediction, view, usable, {"boxes": [good_box], "labels": [12], "scores": [0.5]}
            )
        with pytest.raises(ValueError):
            guard_baselines.update(
                policy,
                frame,
                {"boxes": [good_box], "labels": [0], "scores": [0.5]},
                view,
                usable,
                _empty_prediction(),
            )
        with pytest.raises(ValueError):
            guard_baselines.update(
                policy,
                frame,
                {"boxes": [good_box, good_box], "labels": [37, 37], "scores": [0.5, math.nan]},
                view,
                usable,
                _empty_prediction(),
            )


def test_strict_input_validation_rejects_malformed_policies_frames_and_rows():
    good_frame = _black_frame()
    good_box = [130.0, 110.0, 190.0, 170.0]

    class HiddenStr(str):
        pass

    class HiddenBytes(bytes):
        pass

    class HiddenDict(dict):
        pass

    for bad_policy in (
        None,
        1,
        0.0,
        True,
        b"fixed_left",
        ("fixed_left",),
        "FIXED_LEFT",
        "fixed",
        "fixed_left ",
        HiddenStr("fixed_left"),
    ):
        with pytest.raises(ValueError):
            guard_baselines.plan(bad_policy, good_frame, _empty_prediction())
        with pytest.raises(ValueError):
            guard_baselines.update(
                bad_policy,
                good_frame,
                _empty_prediction(),
                "left",
                _usable_frame(),
                _empty_prediction(),
            )

    payload = good_frame[len(HEADER) :]
    bad_frames = [
        bytearray(good_frame),
        payload,
        good_frame + b"x",
        good_frame[:-1],
        HEADER,
        b"PRISM-RGB2\n" + payload,
        b"",
        None,
        123,
        "PRISM-RGB1",
        memoryview(good_frame),
        HiddenBytes(good_frame),
    ]
    for policy in POLICIES:
        for bad_frame in bad_frames:
            with pytest.raises(ValueError):
                guard_baselines.plan(policy, bad_frame, _empty_prediction())

    invalid_predictions = [
        None,
        [],
        HiddenDict({"boxes": [], "labels": [], "scores": []}),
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
        # Invalid unused trailing rows must still be rejected for every policy.
        {"boxes": [good_box, good_box], "labels": [37, 12], "scores": [0.5, 0.5]},
        {"boxes": [good_box, good_box], "labels": [37, 37], "scores": [0.17, 1.01]},
        {"boxes": [good_box, [1.0, 2.0, 3.0]], "labels": [37, 37], "scores": [0.17, 0.5]},
        {"boxes": [good_box, good_box], "labels": [37, 37], "scores": [0.17]},
        {"boxes": [good_box, [130.0, 110.0, 130.0, 170.0]], "labels": [37, 37], "scores": [0.17, 0.5]},
    ]
    for policy in POLICIES:
        for bad_prediction in invalid_predictions:
            with pytest.raises(ValueError):
                guard_baselines.plan(policy, good_frame, bad_prediction)


def test_outputs_are_pure_fresh_strict_json_and_do_not_alias_inputs():
    partial_right = _panel_frame("base", PARTIAL_RIGHT)
    off_route = _prediction([_box_at("base", (0.0, 0.14, 0.065))])
    margin_pred = _prediction([[110.0, 130.0, 150.0, 170.0]], scores=[0.17])
    plan_inputs = [
        ("fixed_left", _black_frame(), off_route),
        ("fixed_right", _black_frame(), _empty_prediction()),
        ("score_margin_left", _black_frame(), margin_pred),
        ("path_visibility_left", partial_right, _empty_prediction()),
        ("conflict_left", partial_right, _empty_prediction()),
        ("conflict_ranked", partial_right, _empty_prediction()),
    ]
    for policy, frame, prediction in plan_inputs:
        snapshot = copy.deepcopy(prediction)
        first = guard_baselines.plan(policy, frame, prediction)
        assert prediction == snapshot
        _assert_builtin_json(first)
        canonical = _canon(first)
        second = guard_baselines.plan(policy, frame, prediction)
        assert first is not second
        assert first["evidence"] is not second["evidence"]
        if "scores" in first["evidence"]:
            assert first["evidence"]["scores"] is not second["evidence"]["scores"]
        if "supporting_indices" in first["evidence"]:
            assert first["evidence"]["supporting_indices"] is not second["evidence"]["supporting_indices"]
        assert _canon(second) == canonical
        assert prediction == snapshot
        first["decision"] = "HOLD"
        first["view"] = "right"
        first["reason"] = "mutated"
        first["evidence"].clear()
        assert _canon(guard_baselines.plan(policy, frame, prediction)) == canonical
        result_before_input_mutation = _canon(
            guard_baselines.plan(policy, frame, copy.deepcopy(prediction))
        )
        if prediction["boxes"]:
            prediction["boxes"][0][0] = 1.0
        prediction["scores"].append(0.9)
        assert result_before_input_mutation == canonical
        assert _canon(second) == canonical

    for policy, frame, prediction, view in _pending_cases():
        first_prediction_snapshot = copy.deepcopy(prediction)
        extra_prediction = _empty_prediction()
        extra_snapshot = copy.deepcopy(extra_prediction)
        first = guard_baselines.update(
            policy, frame, prediction, view, _usable_frame(), extra_prediction
        )
        assert prediction == first_prediction_snapshot
        assert extra_prediction == extra_snapshot
        _assert_builtin_json(first)
        canonical = _canon(first)
        second = guard_baselines.update(
            policy, frame, prediction, view, _usable_frame(), extra_prediction
        )
        assert second is not first
        assert second["evidence"] is not first["evidence"]
        assert second["evidence"]["plan"] is not first["evidence"]["plan"]
        assert second["evidence"]["assessment"] is not first["evidence"]["assessment"]
        assert _canon(second) == canonical
        first["decision"] = "HOLD"
        first["view"] = "right"
        first["reason"] = "mutated"
        first["evidence"]["plan"].clear()
        first["evidence"]["assessment"].clear()
        third = guard_baselines.update(
            policy, frame, prediction, view, _usable_frame(), extra_prediction
        )
        assert _canon(third) == canonical
        if prediction["boxes"]:
            prediction["boxes"][0][0] = 1.0
        extra_prediction["scores"].append(0.5)
        assert _canon(third) == canonical


def test_no_special_treatment_for_class_labels():
    base_frame = _panel_frame("base", PARTIAL_RIGHT)
    box = [110.0, 130.0, 150.0, 170.0]
    first_prediction = _prediction([box], labels=[1], scores=[0.17])
    second_prediction = _prediction([box], labels=[90], scores=[0.17])
    assert controller.decide(first_prediction)["decision"] == "GO"
    for policy in POLICIES:
        first = guard_baselines.plan(policy, base_frame, first_prediction)
        second = guard_baselines.plan(policy, base_frame, second_prediction)
        assert _canon(first) == _canon(second)


def test_source_imports_no_mutable_state_and_no_hidden_io(monkeypatch):
    source = BASELINES_PATH.read_text(encoding="utf-8")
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
        "prism",
        "prism.controller",
        "prism.guard",
        "prism.observation",
    }
    assert imported <= allowed
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not ({"open", "exec", "eval", "__import__", "compile", "input"} & names)
    attributes = {
        (node.value.id, node.attr)
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
    }
    assert ("guard", "update") not in attributes
    assert ("guard", "assess") in attributes  # only update uses direct assess
    for name, value in vars(guard_baselines).items():
        if name.startswith("__"):
            continue
        if isinstance(value, (types.ModuleType, types.FunctionType)):
            continue
        assert not isinstance(value, (list, dict, set, bytearray)), name

    partial_right = _panel_frame("base", PARTIAL_RIGHT)
    margin_pred = _prediction([[110.0, 130.0, 150.0, 170.0]], scores=[0.17])
    plan_inputs = [
        ("fixed_left", _black_frame(), _empty_prediction()),
        ("fixed_right", _black_frame(), _empty_prediction()),
        ("score_margin_left", _black_frame(), margin_pred),
        ("path_visibility_left", partial_right, _empty_prediction()),
        ("conflict_left", partial_right, _empty_prediction()),
        ("conflict_ranked", partial_right, _empty_prediction()),
    ]
    baseline_plans = {
        policy: _canon(guard_baselines.plan(policy, frame, prediction))
        for policy, frame, prediction in plan_inputs
    }
    baseline_update = _canon(
        guard_baselines.update(
            "conflict_ranked",
            partial_right,
            _empty_prediction(),
            "left",
            _usable_frame(),
            _empty_prediction(),
        )
    )

    def deny_open(*args, **kwargs):
        raise AssertionError("unexpected I/O")

    monkeypatch.setenv("PRISM_HIDDEN_SEED", "4501")
    monkeypatch.setenv("PRISM_HIDDEN_CONDITION", "on_partial")
    monkeypatch.setattr("builtins.open", deny_open)
    for policy, frame, prediction in plan_inputs:
        assert _canon(guard_baselines.plan(policy, frame, prediction)) == baseline_plans[policy]
    assert (
        _canon(
            guard_baselines.update(
                "conflict_ranked",
                partial_right,
                _empty_prediction(),
                "left",
                _usable_frame(),
                _empty_prediction(),
            )
        )
        == baseline_update
    )
