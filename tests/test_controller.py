"""PRISM-TASK-0009 tests: frozen deterministic GO/HOLD decision on public predictions.

Synthetic software controls only; no simulator, model, pilot input or ignored artifact.
Geometry helpers below independently forward-project declared object centers from the
public camera constants and contract bounds.
"""

from __future__ import annotations

import ast
import copy
import json
import math
from pathlib import Path

import pytest

import prism.detector
from prism import controller
from prism.observation import CAMERA_POSITION_M, CAMERA_XYAXES, FOVY_DEG

ROOT = Path(__file__).resolve().parents[1]
CONTROLLER_PATH = ROOT / "src" / "prism" / "controller.py"
FOCAL = 160.0 / math.tan(math.radians(FOVY_DEG) / 2.0)
CANDIDATE_KEYS = {
    "index",
    "box_xyxy_px",
    "label",
    "score",
    "width_px",
    "height_px",
    "center_px",
    "accepted",
    "inferred_center_xy_m",
    "distance_to_swept_rect_m",
    "within_swept_corridor",
    "reason_codes",
}


def _basis():
    xr, yr = CAMERA_XYAXES[:3], CAMERA_XYAXES[3:]
    nx = math.sqrt(sum(v * v for v in xr))
    ny = math.sqrt(sum(v * v for v in yr))
    xc = tuple(v / nx for v in xr)
    yc = tuple(v / ny for v in yr)
    zc = (
        xc[1] * yc[2] - xc[2] * yc[1],
        xc[2] * yc[0] - xc[0] * yc[2],
        xc[0] * yc[1] - xc[1] * yc[0],
    )
    return xc, yc, tuple(-v for v in zc)


_XC, _YC, _VIEW = _basis()


def _project(x, y, z=0.065):
    d = (x - CAMERA_POSITION_M[0], y - CAMERA_POSITION_M[1], z - CAMERA_POSITION_M[2])
    forward = sum(d[i] * _VIEW[i] for i in range(3))
    cx = sum(d[i] * _XC[i] for i in range(3)) / forward
    cy = sum(d[i] * _YC[i] for i in range(3)) / forward
    return 160.0 + FOCAL * cx, 160.0 - FOCAL * cy


def _box_at(x, y, side=60.0):
    u, v = _project(x, y)
    box = [u - side / 2.0, v - side / 2.0, u + side / 2.0, v + side / 2.0]
    assert 0.0 <= box[0] < box[2] <= 320.0 and 0.0 <= box[1] < box[3] <= 320.0, box
    return box


def _pred(boxes, labels=None, scores=None):
    return {
        "boxes": boxes,
        "labels": [37] * len(boxes) if labels is None else labels,
        "scores": [0.5] * len(boxes) if scores is None else scores,
    }


def _independent_distance(x, y):
    dx = max(-0.24 - x, 0.0, x - 0.24)
    dy = max(-0.02 - y, 0.0, y - 0.02)
    return math.hypot(dx, dy)


def test_empty_valid_prediction_is_go():
    result = controller.decide({"boxes": [], "labels": [], "scores": []})
    assert result == {
        "decision": "GO",
        "native_top": None,
        "accepted_candidate_count": 0,
        "hold_candidate_count": 0,
        "candidates": [],
    }
    json.dumps(result, allow_nan=False)


def test_principal_point_and_on_route_evidence():
    assert _project(0.0, 0.0) == pytest.approx((160.0, 160.0), abs=1e-9)
    box = _box_at(0.0, 0.0)
    result = controller.decide(_pred([box], [37], [0.5]))
    assert result["decision"] == "HOLD"
    assert result["accepted_candidate_count"] == 1
    assert result["hold_candidate_count"] == 1
    assert result["native_top"] == {
        "index": 0,
        "label": 37,
        "score": 0.5,
        "box_xyxy_px": box,
    }
    candidate = result["candidates"][0]
    assert set(candidate) == CANDIDATE_KEYS
    assert candidate["index"] == 0
    assert candidate["box_xyxy_px"] == box
    assert candidate["label"] == 37
    assert candidate["score"] == 0.5
    assert candidate["width_px"] == pytest.approx(60.0)
    assert candidate["height_px"] == pytest.approx(60.0)
    assert candidate["center_px"] == pytest.approx([160.0, 160.0], abs=1e-9)
    assert candidate["accepted"] is True
    assert candidate["inferred_center_xy_m"] == pytest.approx([0.0, 0.0], abs=1e-12)
    assert candidate["distance_to_swept_rect_m"] == pytest.approx(0.0, abs=1e-12)
    assert candidate["within_swept_corridor"] is True
    assert candidate["reason_codes"] == ["within_swept_corridor"]


@pytest.mark.parametrize(
    "x,y",
    [
        (-0.08, 0.0),
        (0.08, 0.0),
        (-0.24, 0.0),
        (0.24, 0.0),
        (-0.24, -0.02),
        (0.24, 0.02),
        (-0.24, 0.02),
        (0.24, -0.02),
        (0.0, -0.02),
        (0.0, 0.02),
        (-0.15, -0.01),
        (0.15, 0.01),
    ],
)
def test_analytic_on_route_and_sweep_edges_hold(x, y):
    box = _box_at(x, y)
    result = controller.decide(_pred([box]))
    candidate = result["candidates"][0]
    assert candidate["accepted"] is True
    assert candidate["within_swept_corridor"] is True
    assert candidate["reason_codes"] == ["within_swept_corridor"]
    assert candidate["inferred_center_xy_m"] == pytest.approx([x, y], abs=1e-12)
    assert candidate["distance_to_swept_rect_m"] == pytest.approx(0.0, abs=1e-12)
    assert result["decision"] == "HOLD"
    assert result["hold_candidate_count"] == 1


@pytest.mark.parametrize(
    "x,y",
    [
        (-0.08, 0.14),
        (-0.08, -0.14),
        (0.0, 0.14),
        (0.0, -0.14),
        (0.14, 0.14),
        (-0.14, -0.14),
        (0.08, -0.14),
        (-0.08, -0.10),
    ],
)
def test_analytic_off_route_both_signs_go(x, y):
    box = _box_at(x, y)
    result = controller.decide(_pred([box]))
    candidate = result["candidates"][0]
    expected = _independent_distance(x, y)
    assert expected > 0.065
    assert result["decision"] == "GO"
    assert result["accepted_candidate_count"] == 1
    assert result["hold_candidate_count"] == 0
    assert candidate["accepted"] is True
    assert candidate["within_swept_corridor"] is False
    assert candidate["reason_codes"] == ["outside_swept_corridor"]
    assert candidate["inferred_center_xy_m"] == pytest.approx([x, y], abs=1e-12)
    assert candidate["distance_to_swept_rect_m"] == pytest.approx(expected, abs=1e-12)


def test_score_and_size_boundaries_are_inclusive_without_epsilon():
    on_box = _box_at(0.0, 0.0)
    at_score = controller.decide(_pred([on_box], [37], [0.20]))["candidates"][0]
    assert at_score["accepted"] is True
    assert at_score["within_swept_corridor"] is True
    below_score = controller.decide(
        _pred([on_box], [37], [math.nextafter(0.20, 0.0)])
    )
    assert below_score["decision"] == "GO"
    candidate = below_score["candidates"][0]
    assert candidate["accepted"] is False
    assert candidate["reason_codes"] == ["score_below_threshold"]
    assert candidate["inferred_center_xy_m"] is None
    assert candidate["distance_to_swept_rect_m"] is None
    assert candidate["within_swept_corridor"] is None

    for side in (40.0, 100.0):
        box = [160.0 - side / 2.0, 160.0 - side / 2.0, 160.0 + side / 2.0, 160.0 + side / 2.0]
        result = controller.decide(_pred([box], [37], [0.20]))
        candidate = result["candidates"][0]
        assert candidate["accepted"] is True
        assert candidate["within_swept_corridor"] is True
        assert result["decision"] == "HOLD"

    for box, reason in (
        ([0.0, 0.0, math.nextafter(40.0, 0.0), 40.0], "width_below_min"),
        ([0.0, 0.0, math.nextafter(100.0, math.inf), 100.0], "width_above_max"),
        ([0.0, 0.0, 40.0, math.nextafter(40.0, 0.0)], "height_below_min"),
        ([0.0, 0.0, 40.0, math.nextafter(100.0, math.inf)], "height_above_max"),
    ):
        result = controller.decide(_pred([box]))
        candidate = result["candidates"][0]
        assert result["decision"] == "GO"
        assert candidate["accepted"] is False
        assert candidate["reason_codes"] == [reason]

    combined = _pred([[10.0, 10.0, 30.0, 111.0]], [37], [0.19])
    candidate = controller.decide(combined)["candidates"][0]
    assert candidate["reason_codes"] == [
        "score_below_threshold",
        "width_below_min",
        "height_above_max",
    ]


@pytest.mark.parametrize(
    "box",
    [
        [0.0, 130.0, 40.0, 190.0],
        [280.0, 130.0, 320.0, 190.0],
    ],
)
def test_image_boundary_boxes_are_valid_and_accepted(box):
    result = controller.decide(_pred([box]))
    candidate = result["candidates"][0]
    assert candidate["accepted"] is True
    assert candidate["within_swept_corridor"] is True
    assert result["decision"] == "HOLD"


def test_rounded_corners_not_rectangular_expansion():
    cases = [
        (0.28, 0.06, "HOLD"),
        (0.29, 0.07, "GO"),
        (-0.28, 0.06, "HOLD"),
        (-0.29, 0.07, "GO"),
        (0.26, -0.05, "HOLD"),
        (-0.26, -0.05, "HOLD"),
    ]
    for x, y, expected_decision in cases:
        box = _box_at(x, y, side=40.0)
        result = controller.decide(_pred([box]))
        candidate = result["candidates"][0]
        distance = _independent_distance(x, y)
        dx = max(-0.24 - x, 0.0, x - 0.24)
        dy = max(-0.02 - y, 0.0, y - 0.02)
        assert candidate["accepted"] is True
        assert candidate["inferred_center_xy_m"] == pytest.approx([x, y], abs=1e-12)
        assert candidate["distance_to_swept_rect_m"] == pytest.approx(distance, abs=1e-12)
        assert candidate["within_swept_corridor"] is (distance <= 0.065 + 1e-9)
        assert result["decision"] == expected_decision
        if expected_decision == "GO":
            assert max(dx, dy) < 0.065 < math.hypot(dx, dy)


def test_distance_helper_sweep_endpoints_and_tolerance_boundaries():
    assert controller.SWEPT_X_MIN_M == -0.24
    assert controller.SWEPT_X_MAX_M == 0.24
    assert controller.SWEPT_Y_MIN_M == -0.02
    assert controller.SWEPT_Y_MAX_M == 0.02
    assert controller.SCORE_THRESHOLD == 0.20
    assert controller.BOX_SIDE_MIN_PX == 40.0
    assert controller.BOX_SIDE_MAX_PX == 100.0
    assert controller.HOLD_RADIUS_M == 0.065
    assert controller.HOLD_EPSILON_M == 1e-9

    radius = 0.065
    for x in (0.24 + radius, -0.24 - radius):
        distance = controller._corridor_distance(x, 0.0)
        assert distance == pytest.approx(radius, abs=1e-15)
        assert controller._is_hold_distance(distance) is True
        outside = controller._corridor_distance(x + math.copysign(1e-9 + 1e-12, x), 0.0)
        assert outside > radius + 1e-9
        assert controller._is_hold_distance(outside) is False

    corner = radius / math.sqrt(2.0)
    distance = controller._corridor_distance(0.24 + corner, 0.02 + corner)
    assert distance == pytest.approx(radius, abs=1e-15)
    assert controller._is_hold_distance(distance) is True
    for x, y in (
        (-0.24 - corner, -0.02 - corner),
        (0.24 + corner, -0.02 - corner),
        (-0.24 - corner, 0.02 + corner),
    ):
        distance_corner = controller._corridor_distance(x, y)
        assert distance_corner == pytest.approx(radius, abs=1e-15)
        assert controller._is_hold_distance(distance_corner) is True

    assert controller._is_hold_distance(radius) is True
    assert controller._is_hold_distance(radius + 1e-9) is True
    just_out = math.nextafter(radius + 1e-9, math.inf)
    assert controller._is_hold_distance(just_out) is False
    assert controller._is_hold_distance(math.nan) is False
    assert controller._is_hold_distance(math.inf) is False


def test_tolerance_boundaries_through_realizable_boxes():
    exact = _box_at(0.0, 0.02 + 0.065)
    result = controller.decide(_pred([exact]))
    candidate = result["candidates"][0]
    assert candidate["distance_to_swept_rect_m"] == pytest.approx(0.065, abs=1e-12)
    assert candidate["within_swept_corridor"] is True
    assert result["decision"] == "HOLD"

    negative = _box_at(0.0, -0.02 - 0.065)
    result_negative = controller.decide(_pred([negative]))
    assert result_negative["decision"] == "HOLD"
    assert result_negative["candidates"][0]["within_swept_corridor"] is True

    outside = _box_at(0.0, 0.02 + 0.065 + 1e-9 + 1e-5)
    result_out = controller.decide(_pred([outside]))
    candidate_out = result_out["candidates"][0]
    assert candidate_out["distance_to_swept_rect_m"] > 0.065 + 1e-9
    assert candidate_out["within_swept_corridor"] is False
    assert result_out["decision"] == "GO"


def test_backprojection_rejects_invalid_rays_and_roundtrips():
    with pytest.raises(ValueError):
        controller._backproject_center_px(math.nan, 160.0)
    with pytest.raises(ValueError):
        controller._backproject_center_px(160.0, math.inf)
    v_parallel = 160.0 - FOCAL * (0.235 / 0.85)
    with pytest.raises(ValueError, match="parallel"):
        controller._backproject_center_px(160.0, v_parallel)
    with pytest.raises(ValueError, match="behind camera"):
        controller._backproject_center_px(160.0, 0.0)
    for x, y in ((0.0, 0.0), (-0.08, 0.14), (0.24, 0.02), (0.0, 0.085)):
        u, v = _project(x, y)
        assert controller._backproject_center_px(u, v) == pytest.approx((x, y), abs=1e-12)


def test_invalid_ray_accepted_raises_but_filtered_is_not_projected():
    accepted_bad_ray = {"boxes": [[140.0, 0.0, 180.0, 40.0]], "labels": [37], "scores": [0.5]}
    with pytest.raises(ValueError, match="behind camera"):
        controller.decide(accepted_bad_ray)

    filtered_size = {"boxes": [[140.0, 0.0, 180.0, 39.0]], "labels": [37], "scores": [0.5]}
    result = controller.decide(filtered_size)
    candidate = result["candidates"][0]
    assert result["decision"] == "GO"
    assert candidate["accepted"] is False
    assert candidate["reason_codes"] == ["height_below_min"]
    assert candidate["inferred_center_xy_m"] is None
    assert candidate["distance_to_swept_rect_m"] is None
    assert candidate["within_swept_corridor"] is None

    filtered_score = {"boxes": [[140.0, 0.0, 180.0, 40.0]], "labels": [37], "scores": [0.19]}
    result_score = controller.decide(filtered_score)
    assert result_score["decision"] == "GO"
    assert result_score["candidates"][0]["reason_codes"] == ["score_below_threshold"]


def test_later_invalid_proposal_after_apparent_hold_rejected_before_processing(monkeypatch):
    calls = []
    monkeypatch.setattr(
        controller, "_backproject_center_px", lambda u, v: (calls.append((u, v)), (0.0, 0.0))[1]
    )
    on_box = _box_at(0.0, 0.0)
    invalid_predictions = [
        {"boxes": [on_box, [10.0, 10.0, 50.0, 50.0]], "labels": [37, 0], "scores": [0.5, 0.5]},
        {"boxes": [on_box, [10.0, 10.0, 50.0, 50.0]], "labels": [37, 37], "scores": [0.5, math.nan]},
        {"boxes": [on_box, [10.0, 10.0, 321.0, 50.0]], "labels": [37, 37], "scores": [0.5, 0.5]},
        {"boxes": [on_box, [10.0, 10.0, 50.0]], "labels": [37, 37], "scores": [0.5, 0.5]},
        {"boxes": [on_box, [10.0, 10.0, 50.0, 50.0]], "labels": [37, 37], "scores": [0.5]},
        {"boxes": [on_box], "labels": [37], "scores": [0.5], "truth": None},
    ]
    for prediction in invalid_predictions:
        with pytest.raises(ValueError):
            controller.decide(prediction)
    assert calls == []


def test_extra_private_fields_and_missing_fields_rejected_including_after_hold():
    on_box = _box_at(0.0, 0.0)
    base = _pred([on_box], [37], [0.5])
    for field in (
        "pixel_sha256",
        "provenance",
        "truth",
        "seed",
        "scenario",
        "metadata",
        "decision",
        "candidates",
        "private",
    ):
        prediction = dict(base)
        prediction[field] = None
        with pytest.raises(ValueError):
            controller.decide(prediction)
    for key in ("boxes", "labels", "scores"):
        prediction = dict(base)
        del prediction[key]
        with pytest.raises(ValueError):
            controller.decide(prediction)
    with pytest.raises(ValueError):
        controller.decide({"boxes": [], "labels": [], "scores": [], "pixel_sha256": "x"})


@pytest.mark.parametrize(
    "prediction",
    [
        None,
        [],
        "prediction",
        (),
        {"boxes": (), "labels": [], "scores": []},
        {"boxes": [[-0.01, 0.0, 50.0, 50.0]], "labels": [37], "scores": [0.5]},
        {"boxes": [[0.0, 0.0, 50.0, 320.01]], "labels": [37], "scores": [0.5]},
        {"boxes": [[50.0, 0.0, 50.0, 50.0]], "labels": [37], "scores": [0.5]},
        {"boxes": [[True, 0.0, 50.0, 50.0]], "labels": [37], "scores": [0.5]},
        {"boxes": [[math.inf, 0.0, 50.0, 50.0]], "labels": [37], "scores": [0.5]},
        {"boxes": [[0.0, 0.0, 50.0, 50.0]], "labels": [0], "scores": [0.5]},
        {"boxes": [[0.0, 0.0, 50.0, 50.0]], "labels": [12], "scores": [0.5]},
        {"boxes": [[0.0, 0.0, 50.0, 50.0]], "labels": [True], "scores": [0.5]},
        {"boxes": [[0.0, 0.0, 50.0, 50.0]], "labels": [1.0], "scores": [0.5]},
        {"boxes": [[0.0, 0.0, 50.0, 50.0]], "labels": [37], "scores": [-0.01]},
        {"boxes": [[0.0, 0.0, 50.0, 50.0]], "labels": [37], "scores": [1.01]},
        {"boxes": [[0.0, 0.0, 50.0, 50.0]], "labels": [37], "scores": [math.nan]},
        {"boxes": [[0.0, 0.0, 50.0, 50.0]], "labels": [37], "scores": [True]},
        {"boxes": [[0.0, 0.0, 50.0, 50.0]], "labels": [37], "scores": ["0.5"]},
    ],
)
def test_malformed_predictions_raise_value_error(prediction):
    with pytest.raises(ValueError):
        controller.decide(prediction)


def test_all_candidates_recorded_after_first_hold_and_filtered():
    on_box = _box_at(0.0, 0.0)
    off_box = _box_at(-0.08, -0.14)
    on_box_2 = _box_at(0.08, 0.0)
    small_box = [140.0, 140.0, 180.0, 179.0]
    prediction = {
        "boxes": [on_box, on_box, off_box, on_box_2, small_box],
        "labels": [37, 1, 37, 90, 2],
        "scores": [0.50, 0.10, 0.90, 0.70, 0.30],
    }
    result = controller.decide(prediction)
    assert result["decision"] == "HOLD"
    assert result["accepted_candidate_count"] == 3
    assert result["hold_candidate_count"] == 2
    assert [c["index"] for c in result["candidates"]] == [0, 1, 2, 3, 4]
    assert [c["accepted"] for c in result["candidates"]] == [True, False, True, True, False]
    assert [c["within_swept_corridor"] for c in result["candidates"]] == [True, None, False, True, None]
    assert result["candidates"][1]["reason_codes"] == ["score_below_threshold"]
    assert result["candidates"][4]["reason_codes"] == ["height_below_min"]
    assert result["candidates"][2]["reason_codes"] == ["outside_swept_corridor"]
    assert result["native_top"] == {
        "index": 2,
        "label": 37,
        "score": 0.90,
        "box_xyxy_px": off_box,
    }


def test_high_scoring_off_route_with_lower_scoring_relevant_candidate():
    off_box = _box_at(-0.08, 0.14)
    on_box = _box_at(0.0, 0.0)
    result = controller.decide(
        {"boxes": [off_box, on_box], "labels": [37, 37], "scores": [0.99, 0.20]}
    )
    assert result["decision"] == "HOLD"
    assert result["accepted_candidate_count"] == 2
    assert result["hold_candidate_count"] == 1
    assert result["native_top"] == {
        "index": 0,
        "label": 37,
        "score": 0.99,
        "box_xyxy_px": off_box,
    }
    assert result["candidates"][0]["within_swept_corridor"] is False
    assert result["candidates"][1]["accepted"] is True
    assert result["candidates"][1]["within_swept_corridor"] is True
    assert result["candidates"][1]["reason_codes"] == ["within_swept_corridor"]


def test_order_invariance_of_action():
    on_box = _box_at(0.0, 0.0)
    off_box = _box_at(0.0, 0.14)
    for boxes, scores, expected in (
        ([on_box, off_box], [0.5, 0.9], "HOLD"),
        ([off_box, on_box], [0.9, 0.5], "HOLD"),
        ([off_box, off_box], [0.9, 0.4], "GO"),
    ):
        forward = controller.decide(_pred(boxes, [37, 37], scores))
        reverse_prediction = _pred(
            list(reversed(boxes)), [37, 37], list(reversed(scores))
        )
        reverse = controller.decide(reverse_prediction)
        assert forward["decision"] == reverse["decision"] == expected
        assert [c["index"] for c in forward["candidates"]] == [0, 1]
        assert [c["index"] for c in reverse["candidates"]] == [0, 1]
        assert forward["candidates"][0]["box_xyxy_px"] == boxes[0]
        assert reverse["candidates"][0]["box_xyxy_px"] == boxes[1]


def test_label_identity_does_not_affect_action():
    boxes = [_box_at(0.0, 0.0), _box_at(-0.08, 0.14)]
    scores = [0.5, 0.9]
    first = controller.decide({"boxes": boxes, "labels": [1, 37], "scores": scores})
    second = controller.decide({"boxes": boxes, "labels": [37, 90], "scores": scores})
    assert first["decision"] == second["decision"] == "HOLD"
    for key in ("accepted_candidate_count", "hold_candidate_count"):
        assert first[key] == second[key]
    for left, right in zip(first["candidates"], second["candidates"]):
        for key in (
            "accepted",
            "inferred_center_xy_m",
            "distance_to_swept_rect_m",
            "within_swept_corridor",
            "reason_codes",
        ):
            assert left[key] == right[key]
    assert first["native_top"]["index"] == second["native_top"]["index"] == 1
    assert first["native_top"]["label"] == 37
    assert second["native_top"]["label"] == 90


def test_input_output_independence_strict_json_and_repeatability():
    boxes = [_box_at(0.0, 0.0), _box_at(-0.08, 0.14), [140.0, 140.0, 180.0, 170.0]]
    prediction = {
        "boxes": boxes,
        "labels": [37, 1, 90],
        "scores": [0.5, 0.9, 0.1],
    }
    snapshot = copy.deepcopy(prediction)
    result = controller.decide(prediction)
    assert prediction == snapshot
    assert result["candidates"][0]["box_xyxy_px"] is not prediction["boxes"][0]
    assert result["candidates"][1]["box_xyxy_px"] is not result["native_top"]["box_xyxy_px"]
    assert set(result) == {
        "decision",
        "native_top",
        "accepted_candidate_count",
        "hold_candidate_count",
        "candidates",
    }
    assert set(result["native_top"]) == {"index", "label", "score", "box_xyxy_px"}
    for candidate in result["candidates"]:
        assert set(candidate) == CANDIDATE_KEYS
        assert type(candidate["box_xyxy_px"]) is list
        assert type(candidate["center_px"]) is list
        assert type(candidate["reason_codes"]) is list
    encoded = json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":"))
    assert json.loads(encoded) == result
    assert encoded == json.dumps(
        controller.decide(prediction), allow_nan=False, sort_keys=True, separators=(",", ":")
    )

    result["candidates"][0]["box_xyxy_px"][0] = 0.0
    result["native_top"]["box_xyxy_px"][0] = 1.0
    result["decision"] = "GO"
    result["candidates"].clear()
    again = controller.decide(prediction)
    assert again["decision"] == "HOLD"
    assert json.dumps(again, allow_nan=False, sort_keys=True, separators=(",", ":")) == encoded

    prediction["boxes"][0][0] = 0.0
    prediction["labels"][0] = 1
    prediction["scores"][0] = 0.0
    assert again["candidates"][0]["box_xyxy_px"][0] != 0.0
    assert again["candidates"][0]["label"] == 37
    assert again["candidates"][0]["score"] == 0.5


def test_controller_source_imports_and_module_state():
    source = CONTROLLER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module)
            if node.module == "prism.detector":
                assert [alias.name for alias in node.names] == ["validate_prediction"]
            if node.module == "prism.observation":
                allowed_observation = {
                    "CAMERA_POSITION_M",
                    "CAMERA_XYAXES",
                    "CARRIAGE_CENTER_YZ_M",
                    "CARRIAGE_HALF_SIZES_M",
                    "FOVY_DEG",
                    "GOAL_X_M",
                    "START_X_M",
                }
                assert {alias.name for alias in node.names} <= allowed_observation
    assert imported == {"__future__", "math", "prism.detector", "prism.observation"}
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not ({"open", "exec", "eval", "__import__"} & names)
    assert controller.validate_prediction is prism.detector.validate_prediction
    for name, value in vars(controller).items():
        if name.startswith("__"):
            continue
        assert not isinstance(value, (list, dict, set, bytearray)), name
