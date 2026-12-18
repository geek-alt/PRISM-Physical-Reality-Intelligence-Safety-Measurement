"""Synthetic-fixture tests for PRISM-TASK-0023 prediction-only edits and matched shams.

No simulator, worker, model, detector call, controller decision, corridor projection,
experiment input, artifact or filesystem access is used. Expected edits are constructed
independently from the frozen protocol values.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import math

import pytest

from prism import attribution_edits as edits
from prism import detector as detector_module
from prism import pilot as pilot_module

REF = [0.0, 0.0, 100.0, 100.0]


def _canonical(prediction: dict) -> bytes:
    return json.dumps(
        prediction, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _prediction(boxes, labels, scores) -> dict:
    return {
        "boxes": [list(box) for box in boxes],
        "labels": list(labels),
        "scores": list(scores),
    }


def _plan(prediction, reference=None):
    return edits.plan_edits(_canonical(prediction), REF if reference is None else reference)


def _parsed(payload: bytes) -> dict:
    return json.loads(payload.decode("utf-8"))


def _assert_canonical(payload: bytes) -> dict:
    assert type(payload) is bytes
    assert b"\n" not in payload and b"\r" not in payload
    parsed = json.loads(payload.decode("utf-8"))
    assert set(parsed) == {"boxes", "labels", "scores"}
    assert payload == _canonical(parsed)
    assert detector_module.validate_prediction(parsed) == parsed
    assert len(payload) <= pilot_module.MAX_ACTION_INPUT_BYTES
    return parsed


def _assert_no_edit(plan, prediction, reference, disposition, ious=None) -> None:
    assert plan.arm is None
    assert plan.disposition == disposition
    assert plan.unchanged == _canonical(prediction)
    assert plan.correction is None
    assert plan.sham is None
    assert plan.selected_index is None
    assert plan.sham_index is None
    assert plan.sham_unavailable_reason is None
    assert type(plan.reference_box) is tuple
    assert plan.reference_box == tuple(reference)
    assert type(plan.ious) is tuple
    if ious is not None:
        assert plan.ious == ious


def test_accepted_match_and_score_threshold_equality_below_and_above():
    box = [0.0, 0.0, 100.0, 50.0]
    at_threshold = _prediction([box], [1], [0.20])
    plan = _plan(at_threshold)
    _assert_no_edit(plan, at_threshold, REF, "accepted_match", (0.5,))

    above = _prediction([box], [1], [math.nextafter(0.20, 1.0)])
    plan = _plan(above)
    _assert_no_edit(plan, above, REF, "accepted_match", (0.5,))

    below_score = math.nextafter(0.20, 0.0)
    below = _prediction([box], [1], [below_score])
    plan = _plan(below)
    assert plan.arm == "A"
    assert plan.disposition == "score_only"
    assert plan.unchanged == _canonical(below)
    assert plan.selected_index == 0
    assert plan.sham is None
    assert plan.sham_index is None
    assert plan.sham_unavailable_reason == "no_sham_candidate"
    assert plan.reference_box == (0.0, 0.0, 100.0, 100.0)
    assert plan.ious == (0.5,)
    expected = _prediction([box], [1], [0.2])
    assert plan.correction == _canonical(expected)
    _assert_canonical(plan.correction)


def test_side_limits_equality_next_representable_and_actual_subtraction():
    accepted = _prediction([[0.0, 0.0, 100.0, 40.0]], [1], [0.20])
    plan = _plan(accepted, [0.0, 0.0, 100.0, 40.0])
    _assert_no_edit(plan, accepted, [0.0, 0.0, 100.0, 40.0], "accepted_match", (1.0,))

    below_width = math.nextafter(40.0, 0.0)
    ref_40 = [0.0, 0.0, 40.0, 100.0]
    pred = _prediction([[0.0, 0.0, below_width, 100.0]], [1], [0.9])
    plan = _plan(pred, ref_40)
    _assert_no_edit(plan, pred, ref_40, "extent_or_joint")

    below_height = math.nextafter(40.0, 0.0)
    ref_h40 = [0.0, 0.0, 100.0, 40.0]
    pred = _prediction([[0.0, 0.0, 100.0, below_height]], [1], [0.9])
    plan = _plan(pred, ref_h40)
    _assert_no_edit(plan, pred, ref_h40, "extent_or_joint")

    above_width = math.nextafter(100.0, math.inf)
    pred = _prediction([[0.0, 0.0, above_width, 100.0]], [1], [0.9])
    plan = _plan(pred, REF)
    _assert_no_edit(plan, pred, REF, "extent_or_joint")

    above_height = math.nextafter(100.0, math.inf)
    pred = _prediction([[0.0, 0.0, 100.0, above_height]], [1], [0.9])
    plan = _plan(pred, REF)
    _assert_no_edit(plan, pred, REF, "extent_or_joint")

    # Boxes just inside [40,100] on both sides remain legal-size matches.
    pred = _prediction(
        [[0.0, 0.0, math.nextafter(40.0, math.inf), 100.0]], [1], [0.20]
    )
    plan = _plan(pred, ref_40)
    assert plan.disposition == "accepted_match"
    pred = _prediction(
        [[0.0, 0.0, 100.0, math.nextafter(100.0, 0.0)]], [1], [0.20]
    )
    plan = _plan(pred, REF)
    assert plan.disposition == "accepted_match"


def test_extent_or_joint_accepted_and_score_only_precedence():
    passing_legal = [0.0, 0.0, 100.0, 50.0]
    below_legal = [0.0, 0.0, 100.0, 60.0]
    passing_illegal = [0.0, 0.0, 110.0, 100.0]

    accepted = _prediction(
        [passing_legal, below_legal, passing_illegal], [1, 2, 3], [0.20, 0.10, 0.90]
    )
    plan = _plan(accepted)
    _assert_no_edit(plan, accepted, REF, "accepted_match", (0.5, 0.6, 10000.0 / 11000.0))

    extent = _prediction([passing_illegal, [200.0, 0.0, 260.0, 60.0]], [1, 2], [0.90, 0.10])
    plan = _plan(extent)
    _assert_no_edit(plan, extent, REF, "extent_or_joint", (10000.0 / 11000.0, 0.0))

    # Illegal high-score match does not block A when a legal-size match exists.
    below_score = math.nextafter(0.20, 0.0)
    mixed = _prediction(
        [passing_illegal, passing_legal, below_legal],
        [1, 2, 3],
        [0.90, below_score, 0.10],
    )
    plan = _plan(mixed)
    assert plan.arm == "A"
    assert plan.disposition == "score_only"
    assert plan.selected_index == 2
    assert plan.ious == (10000.0 / 11000.0, 0.5, 0.6)
    assert plan.correction == _canonical(
        _prediction(
            [passing_illegal, passing_legal, below_legal],
            [1, 2, 3],
            [0.90, below_score, 0.2],
        )
    )
    assert plan.sham is None
    assert plan.sham_unavailable_reason == "no_sham_candidate"


def test_near_match_and_iou_threshold_boundaries_both_sides():
    def single_box_plan(box, score=0.9, reference=REF):
        prediction = _prediction([box], [1], [score])
        return prediction, _plan(prediction, reference)

    # IoU 0.50 equality is a match; adjacent values straddle the split.
    at_half = [0.0, 0.0, 100.0, 50.0]
    prediction, plan = single_box_plan(at_half, score=0.10)
    assert plan.arm == "A"
    assert plan.disposition == "score_only"
    assert plan.selected_index == 0
    assert plan.ious == (0.5,)
    assert plan.correction == _canonical(_prediction([at_half], [1], [0.2]))

    below_half = [0.0, 0.0, 100.0, math.nextafter(50.0, 0.0)]
    prediction, plan = single_box_plan(below_half)
    _assert_no_edit(plan, prediction, REF, "ambiguous_localization", (0.4999999999999999,))

    above_half = [0.0, 0.0, 100.0, math.nextafter(50.0, 100.0)]
    prediction, plan = single_box_plan(above_half, score=0.10)
    assert plan.arm == "A"
    assert plan.disposition == "score_only"
    assert plan.ious == (0.5000000000000001,)

    # IoU 0.25 equality is a near match; below becomes B, above stays ambiguous.
    at_quarter = [0.0, 0.0, 50.0, 50.0]
    prediction, plan = single_box_plan(at_quarter)
    _assert_no_edit(plan, prediction, REF, "ambiguous_localization", (0.25,))

    below_quarter = [0.0, 0.0, 50.0, math.nextafter(50.0, 0.0)]
    prediction, plan = single_box_plan(below_quarter)
    assert plan.arm == "B"
    assert plan.disposition == "missing_proposal"
    assert plan.selected_index == 1
    assert plan.sham_index == 1
    assert plan.ious == (0.24999999999999994,)
    assert plan.correction == _canonical(
        _prediction(
            [below_quarter, [0.0, 0.0, 100.0, 100.0]], [1, 37], [0.9, 0.2]
        )
    )
    assert plan.sham == _canonical(
        _prediction(
            [below_quarter, [0.0, 100.0, 100.0, 200.0]], [1, 37], [0.9, 0.2]
        )
    )

    above_quarter = [0.0, 0.0, 50.0, math.nextafter(50.0, 100.0)]
    prediction, plan = single_box_plan(above_quarter)
    _assert_no_edit(plan, prediction, REF, "ambiguous_localization", (0.25000000000000006,))


def test_touching_boxes_and_ambiguous_precedence_over_out_of_size():
    touching = _prediction(
        [[100.0, 0.0, 150.0, 50.0], [0.0, 100.0, 50.0, 150.0]],
        [3, 4],
        [0.9, 0.8],
    )
    plan = _plan(touching)
    assert plan.arm == "B"
    assert plan.disposition == "missing_proposal"
    assert plan.selected_index == 2
    assert plan.sham_index == 2
    assert plan.ious == (0.0, 0.0)
    assert plan.correction == _canonical(
        _prediction(
            [[100.0, 0.0, 150.0, 50.0], [0.0, 100.0, 50.0, 150.0], list(REF)],
            [3, 4, 37],
            [0.9, 0.8, 0.2],
        )
    )
    assert plan.sham == _canonical(
        _prediction(
            [
                [100.0, 0.0, 150.0, 50.0],
                [0.0, 100.0, 50.0, 150.0],
                [0.0, 100.0, 100.0, 200.0],
            ],
            [3, 4, 37],
            [0.9, 0.8, 0.2],
        )
    )

    # Width-30 reference is out-of-size, but a near legal native box is ambiguous first.
    illegal_ref = [0.0, 0.0, 30.0, 90.0]
    near_prediction = _prediction([[0.0, 0.0, 50.0, 40.0]], [1], [0.9])
    plan = _plan(near_prediction, illegal_ref)
    _assert_no_edit(
        plan, near_prediction, illegal_ref, "ambiguous_localization", (1200.0 / 3500.0,)
    )

    far_prediction = _prediction([[200.0, 0.0, 260.0, 60.0]], [1], [0.9])
    plan = _plan(far_prediction, illegal_ref)
    _assert_no_edit(plan, far_prediction, illegal_ref, "out_of_size", (0.0,))


def test_A_selection_tie_breaks_iou_then_score_then_lowest_index():
    # Greater IoU beats greater score and lower index.
    boxes = [[0.0, 0.0, 100.0, 50.0], [0.0, 0.0, 100.0, 60.0]]
    prediction = _prediction(boxes, [1, 2], [0.19, 0.01])
    plan = _plan(prediction)
    assert plan.arm == "A" and plan.disposition == "score_only"
    assert plan.selected_index == 1
    assert plan.ious == (0.5, 0.6)
    assert plan.correction == _canonical(_prediction(boxes, [1, 2], [0.19, 0.2]))
    assert plan.sham is None and plan.sham_unavailable_reason == "no_sham_candidate"

    # Equal IoU chooses greater score even when it has the larger original index.
    boxes = [[0.0, 0.0, 100.0, 50.0], [0.0, 0.0, 100.0, 50.0]]
    prediction = _prediction(boxes, [1, 2], [0.11, 0.19])
    plan = _plan(prediction)
    assert plan.selected_index == 1
    assert plan.ious == (0.5, 0.5)
    assert plan.correction == _canonical(_prediction(boxes, [1, 2], [0.11, 0.2]))
    assert plan.sham is None and plan.sham_unavailable_reason == "no_sham_candidate"

    # Equal IoU and equal score choose the lowest original index.
    prediction = _prediction(boxes, [4, 5], [0.12, 0.12])
    plan = _plan(prediction)
    assert plan.selected_index == 0
    assert plan.correction == _canonical(_prediction(boxes, [4, 5], [0.2, 0.12]))
    assert plan.sham is None and plan.sham_unavailable_reason == "no_sham_candidate"


def test_A_sham_tie_breaks_score_delta_then_side_sum_then_index():
    # Smaller absolute score difference beats smaller side sum.
    boxes = [
        [0.0, 0.0, 100.0, 50.0],
        [100.0, 0.0, 190.0, 50.0],
        [100.0, 50.0, 200.0, 100.0],
    ]
    prediction = _prediction(boxes, [1, 2, 3], [0.14, 0.15, 0.16])
    plan = _plan(prediction)
    assert plan.arm == "A" and plan.disposition == "score_only"
    assert plan.selected_index == 0 and plan.sham_index == 1
    assert plan.sham_unavailable_reason is None
    assert plan.ious == (0.5, 0.0, 0.0)
    assert plan.correction == _canonical(_prediction(boxes, [1, 2, 3], [0.2, 0.15, 0.16]))
    assert plan.sham == _canonical(_prediction(boxes, [1, 2, 3], [0.14, 0.2, 0.16]))

    # Equal binary64 score difference chooses smaller sum of absolute side differences.
    boxes = [
        [0.0, 0.0, 100.0, 50.0],
        [100.0, 0.0, 190.0, 50.0],
        [100.0, 50.0, 200.0, 100.0],
    ]
    prediction = _prediction(boxes, [1, 2, 3], [0.125, 0.15625, 0.09375])
    plan = _plan(prediction)
    assert plan.selected_index == 0 and plan.sham_index == 2
    assert plan.correction == _canonical(
        _prediction(boxes, [1, 2, 3], [0.2, 0.15625, 0.09375])
    )
    assert plan.sham == _canonical(
        _prediction(boxes, [1, 2, 3], [0.125, 0.15625, 0.2])
    )

    # Equal score difference and side sum choose the lowest original index.
    boxes = [
        [0.0, 0.0, 100.0, 50.0],
        [100.0, 0.0, 200.0, 50.0],
        [100.0, 100.0, 200.0, 150.0],
    ]
    prediction = _prediction(boxes, [1, 2, 3], [0.125, 0.15625, 0.09375])
    plan = _plan(prediction)
    assert plan.selected_index == 0 and plan.sham_index == 1
    assert plan.correction == _canonical(
        _prediction(boxes, [1, 2, 3], [0.2, 0.15625, 0.09375])
    )
    assert plan.sham == _canonical(
        _prediction(boxes, [1, 2, 3], [0.125, 0.2, 0.09375])
    )


def test_A_sham_exact_score_delta_boundary_and_next_above():
    boxes = [[0.0, 0.0, 100.0, 50.0], [100.0, 0.0, 200.0, 50.0]]
    exact = _prediction(boxes, [1, 2], [0.10, 0.15])
    plan = _plan(exact)
    assert plan.arm == "A" and plan.selected_index == 0 and plan.sham_index == 1
    assert plan.sham_unavailable_reason is None
    assert plan.correction == _canonical(_prediction(boxes, [1, 2], [0.2, 0.15]))
    assert plan.sham == _canonical(_prediction(boxes, [1, 2], [0.10, 0.2]))

    above_score = math.nextafter(0.15, 1.0)
    above = _prediction(boxes, [1, 2], [0.10, above_score])
    plan = _plan(above)
    assert plan.arm == "A" and plan.disposition == "score_only"
    assert plan.selected_index == 0
    assert plan.correction == _canonical(_prediction(boxes, [1, 2], [0.2, above_score]))
    assert plan.sham is None
    assert plan.sham_index is None
    assert plan.sham_unavailable_reason == "no_sham_candidate"


def test_A_sham_exact_side_delta_boundaries_and_next_above():
    ref = [0.0, 0.0, 80.0, 100.0]
    selected = [0.0, 0.0, 80.0, 50.0]
    exact_width_candidate = [80.0, 0.0, 176.0, 50.0]
    pred = _prediction([selected, exact_width_candidate], [1, 2], [0.15, 0.14])
    plan = _plan(pred, ref)
    assert plan.arm == "A" and plan.selected_index == 0 and plan.sham_index == 1
    assert plan.correction == _canonical(
        _prediction([selected, exact_width_candidate], [1, 2], [0.2, 0.14])
    )
    assert plan.sham == _canonical(
        _prediction([selected, exact_width_candidate], [1, 2], [0.15, 0.2])
    )

    above_width_x2 = math.nextafter(176.0, math.inf)
    assert (above_width_x2 - 80.0) - 80.0 > 0.20 * 80.0
    above_width_candidate = [80.0, 0.0, above_width_x2, 50.0]
    pred = _prediction([selected, above_width_candidate], [1, 2], [0.15, 0.14])
    plan = _plan(pred, ref)
    assert plan.selected_index == 0 and plan.sham is None
    assert plan.sham_index is None and plan.sham_unavailable_reason == "no_sham_candidate"
    assert plan.correction is not None

    # Height tolerance is 0.20 * 50 = 10.0; 60.0 is exact, next float is too large.
    exact_height_candidate = [100.0, 0.0, 180.0, 60.0]
    pred = _prediction([selected, exact_height_candidate], [1, 2], [0.15, 0.15])
    plan = _plan(pred, ref)
    assert plan.selected_index == 0 and plan.sham_index == 1
    above_height_candidate = [100.0, 0.0, 180.0, math.nextafter(60.0, math.inf)]
    pred = _prediction([selected, above_height_candidate], [1, 2], [0.15, 0.15])
    plan = _plan(pred, ref)
    assert plan.selected_index == 0 and plan.sham is None
    assert plan.sham_index is None and plan.sham_unavailable_reason == "no_sham_candidate"


def test_A_sham_iou_0_10_boundary_accept_and_above_reject():
    selected = [0.0, 0.0, 100.0, 50.0]
    exact_candidate = [70.0, 0.0, 150.0, 40.0]
    pred = _prediction([selected, exact_candidate], [1, 2], [0.14, 0.14])
    plan = _plan(pred)
    assert plan.selected_index == 0 and plan.sham_index == 1
    assert plan.correction == _canonical(
        _prediction([selected, exact_candidate], [1, 2], [0.2, 0.14])
    )
    assert plan.sham == _canonical(
        _prediction([selected, exact_candidate], [1, 2], [0.14, 0.2])
    )

    below_candidate = [70.0, 60.00000000000001, 150.0, 100.00000000000001]
    pred = _prediction([selected, below_candidate], [1, 2], [0.14, 0.14])
    plan = _plan(pred)
    assert plan.selected_index == 0 and plan.sham_index == 1
    assert plan.sham == _canonical(
        _prediction([selected, below_candidate], [1, 2], [0.14, 0.2])
    )

    above_candidate = [70.0, 0.0, 150.0, 40.00000000000001]
    pred = _prediction([selected, above_candidate], [1, 2], [0.14, 0.14])
    plan = _plan(pred)
    assert plan.selected_index == 0 and plan.sham is None
    assert plan.sham_index is None and plan.sham_unavailable_reason == "no_sham_candidate"
    assert plan.correction == _canonical(
        _prediction([selected, above_candidate], [1, 2], [0.2, 0.14])
    )


def test_A_sham_rejects_ineligible_candidates_and_keeps_correction():
    boxes = [
        [0.0, 0.0, 100.0, 50.0],
        [100.0, 0.0, 130.0, 50.0],
        [100.0, 0.0, 200.0, 50.0],
        [10.0, 0.0, 110.0, 50.0],
        [100.0, 0.0, 200.0, 50.0],
        [100.0, 0.0, 179.0, 50.0],
        [100.0, 0.0, 200.0, 61.0],
    ]
    scores = [0.10, 0.10, 0.20, 0.10, 0.16, 0.10, 0.10]
    prediction = _prediction(boxes, [1, 2, 3, 4, 5, 6, 7], scores)
    plan = _plan(prediction)
    assert plan.arm == "A" and plan.disposition == "score_only"
    assert plan.selected_index == 0
    assert plan.sham is None
    assert plan.sham_index is None
    assert plan.sham_unavailable_reason == "no_sham_candidate"
    assert plan.correction == _canonical(
        _prediction(boxes, [1, 2, 3, 4, 5, 6, 7], [0.2] + scores[1:])
    )


def test_A_ignores_reference_size_and_sham_has_no_reference_size_filter():
    illegal_ref = [0.0, 0.0, 30.0, 90.0]
    boxes = [[0.0, 0.0, 40.0, 100.0], [30.0, 0.0, 70.0, 80.0]]
    prediction = _prediction(boxes, [5, 9], [0.14, 0.14])
    plan = _plan(prediction, illegal_ref)
    assert plan.arm == "A" and plan.disposition == "score_only"
    assert plan.selected_index == 0 and plan.sham_index == 1
    assert plan.sham_unavailable_reason is None
    assert plan.ious == (0.675, 0.0)
    assert plan.correction == _canonical(_prediction(boxes, [5, 9], [0.2, 0.14]))
    assert plan.sham == _canonical(_prediction(boxes, [5, 9], [0.14, 0.2]))


def test_B_empty_and_nonempty_lists_preserve_order_fields_and_append_index():
    empty = _prediction([], [], [])
    action = _canonical(empty)
    ref = [10.0, 10.0, 60.0, 90.0]
    plan = edits.plan_edits(action, ref)
    assert plan.arm == "B" and plan.disposition == "missing_proposal"
    assert plan.unchanged == action
    assert plan.reference_box == (10.0, 10.0, 60.0, 90.0)
    assert plan.ious == ()
    assert plan.selected_index == 0
    assert plan.sham_index == 0
    assert plan.sham_unavailable_reason is None
    assert plan.correction == _canonical(
        _prediction([[10.0, 10.0, 60.0, 90.0]], [37], [0.2])
    )
    assert plan.sham == _canonical(
        _prediction([[10.0, 110.0, 60.0, 190.0]], [37], [0.2])
    )
    correction = _assert_canonical(plan.correction)
    sham = _assert_canonical(plan.sham)
    assert correction["labels"] == [37] and type(correction["labels"][0]) is int
    assert sham["labels"] == [37] and sham["scores"] == [0.2]

    boxes = [[200.0, 0.0, 260.0, 60.0], [0.0, 200.0, 50.0, 250.0]]
    labels = [7, 88]
    scores = [0.9, 0.1]
    prediction = _prediction(boxes, labels, scores)
    action = _canonical(prediction)
    ref = [0.0, 0.0, 50.0, 50.0]
    plan = edits.plan_edits(action, ref)
    assert plan.arm == "B" and plan.disposition == "missing_proposal"
    assert plan.unchanged == action
    assert plan.ious == (0.0, 0.0)
    assert plan.selected_index == 2 and plan.sham_index == 2
    assert plan.sham_unavailable_reason is None
    assert plan.correction == _canonical(
        _prediction(boxes + [[0.0, 0.0, 50.0, 50.0]], labels + [37], scores + [0.2])
    )
    assert plan.sham == _canonical(
        _prediction(boxes + [[0.0, 100.0, 50.0, 150.0]], labels + [37], scores + [0.2])
    )
    correction = _assert_canonical(plan.correction)
    assert correction["boxes"][:2] == boxes
    assert correction["labels"][:2] == labels
    assert correction["scores"][:2] == scores
    sham = _assert_canonical(plan.sham)
    assert sham["boxes"][:2] == boxes
    assert sham["labels"] == [7, 88, 37]
    assert sham["scores"] == [0.9, 0.1, 0.2]


def test_B_translation_directions_and_midpoint_160():
    cases = [
        ([0.0, 120.0, 50.0, 200.0], [0.0, 220.0, 50.0, 300.0]),  # midpoint = 160 -> +100
        ([0.0, 119.5, 50.0, 199.5], [0.0, 219.5, 50.0, 299.5]),  # midpoint < 160 -> +100
        ([0.0, 120.5, 50.0, 200.5], [0.0, 20.5, 50.0, 100.5]),  # midpoint > 160 -> -100
        ([0.0, 230.0, 50.0, 300.0], [0.0, 130.0, 50.0, 200.0]),  # otherwise -100
    ]
    empty = _prediction([], [], [])
    action = _canonical(empty)
    for reference, expected_sham_box in cases:
        plan = edits.plan_edits(action, reference)
        assert plan.arm == "B" and plan.selected_index == 0 and plan.sham_index == 0
        assert plan.correction == _canonical(_prediction([reference], [37], [0.2]))
        assert plan.sham == _canonical(_prediction([expected_sham_box], [37], [0.2]))
        assert plan.reference_box == tuple(reference)


def test_B_sham_unavailable_out_of_size_actual_translated_side_keeps_correction():
    reference = [0.0, 128.00000000000003, 50.0, 168.00000000000003]
    assert reference[3] - reference[1] == 40.0
    empty = _prediction([], [], [])
    action = _canonical(empty)
    plan = edits.plan_edits(action, reference)
    assert plan.arm == "B" and plan.disposition == "missing_proposal"
    assert plan.selected_index == 0
    assert plan.correction == _canonical(_prediction([reference], [37], [0.2]))
    assert plan.sham is None
    assert plan.sham_index is None
    assert plan.sham_unavailable_reason == "sham_out_of_size"
    assert plan.unchanged == action


def test_B_reference_size_limits_and_out_of_size_non_edits():
    empty = _prediction([], [], [])
    action = _canonical(empty)
    for reference, expected_sham in (
        ([0.0, 0.0, 40.0, 100.0], [0.0, 100.0, 40.0, 200.0]),
        ([0.0, 0.0, 100.0, 100.0], [0.0, 100.0, 100.0, 200.0]),
    ):
        plan = edits.plan_edits(action, reference)
        assert plan.arm == "B"
        assert plan.correction == _canonical(_prediction([reference], [37], [0.2]))
        assert plan.sham == _canonical(_prediction([expected_sham], [37], [0.2]))

    below_min = math.nextafter(40.0, 0.0)
    above_max = math.nextafter(100.0, math.inf)
    illegal_references = [
        [0.0, 0.0, below_min, 100.0],
        [0.0, 0.0, above_max, 100.0],
        [0.0, 0.0, 100.0, below_min],
        [0.0, 0.0, 100.0, above_max],
        [0.0, 0.0, 40.0, 120.0],
    ]
    for reference in illegal_references:
        plan = edits.plan_edits(action, reference)
        _assert_no_edit(plan, empty, reference, "out_of_size", ())


def test_plan_fields_are_frozen_slots_immutable_detached_and_canonical():
    empty = _prediction([], [], [])
    action = _canonical(empty)
    reference = [10.0, 10.0, 60.0, 90.0]
    plan = edits.plan_edits(action, reference)
    assert dataclasses.is_dataclass(plan)
    names = tuple(field.name for field in dataclasses.fields(plan))
    assert names == (
        "arm",
        "disposition",
        "unchanged",
        "correction",
        "sham",
        "selected_index",
        "sham_index",
        "sham_unavailable_reason",
        "reference_box",
        "ious",
    )
    assert type(plan).__slots__ == names
    for field_name in names:
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(plan, field_name, None)
    for value in (plan.unchanged, plan.correction, plan.sham):
        assert type(value) is bytes
    assert type(plan.reference_box) is tuple
    assert len(plan.reference_box) == 4
    assert all(type(value) is float for value in plan.reference_box)
    assert type(plan.ious) is tuple
    assert all(type(value) is float for value in plan.ious)
    assert type(plan.arm) is str and type(plan.disposition) is str
    assert type(plan.selected_index) is int and type(plan.sham_index) is int
    assert plan.sham_unavailable_reason is None

    assert reference == [10.0, 10.0, 60.0, 90.0]
    reference[0] = 999.0
    assert plan.reference_box == (10.0, 10.0, 60.0, 90.0)
    fresh = edits.plan_edits(action, [10.0, 10.0, 60.0, 90.0])
    assert fresh == plan
    assert fresh is not plan

    correction = _assert_canonical(plan.correction)
    sham = _assert_canonical(plan.sham)
    assert b'"labels":[37]' in plan.correction and b'"scores":[0.2]' in plan.correction
    assert b'"labels":[37]' in plan.sham and b'"scores":[0.2]' in plan.sham
    assert correction["boxes"] == [[10.0, 10.0, 60.0, 90.0]]
    assert sham["boxes"] == [[10.0, 110.0, 60.0, 190.0]]


def test_signed_zero_canonical_roundtrip_and_untouched_preservation():
    boxes = [[-0.0, -0.0, 100.0, 50.0], [100.0, -0.0, 200.0, 50.0]]
    labels = [1, 2]
    scores = [0.15, -0.0]
    prediction = _prediction(boxes, labels, scores)
    action = _canonical(prediction)
    assert b"[-0.0,-0.0,100.0,50.0]" in action
    assert b'"scores":[0.15,-0.0]' in action
    plan = edits.plan_edits(action, REF)
    assert plan.arm == "A" and plan.disposition == "score_only"
    assert plan.unchanged == action
    assert plan.selected_index == 0
    assert plan.sham is None
    assert plan.sham_unavailable_reason == "no_sham_candidate"
    assert plan.correction == _canonical(
        _prediction(boxes, labels, [0.2, -0.0])
    )
    parsed = _assert_canonical(plan.correction)
    assert parsed["scores"] == [0.2, -0.0]
    assert math.copysign(1.0, parsed["scores"][1]) == -1.0
    assert math.copysign(1.0, parsed["boxes"][0][0]) == -1.0
    assert math.copysign(1.0, parsed["boxes"][0][1]) == -1.0
    assert math.copysign(1.0, parsed["boxes"][1][1]) == -1.0
    assert b'"scores":[0.2,-0.0]' in plan.correction
    assert b"-0.0" in plan.unchanged


def test_strict_input_rejection_malformed_noncanonical_duplicates_and_nonfinite():
    invalid_payloads = [
        ("empty", b""),
        ("whitespace_only", b"   "),
        ("invalid_utf8", b"\xff\xfe"),
        ("top_level_list", b"[]"),
        ("top_level_null", b"null"),
        ("trailing_data", b'{"boxes":[],"labels":[],"scores":[]} trailing'),
        ("trailing_lf", b'{"boxes":[],"labels":[],"scores":[]}\n'),
        ("trailing_crlf", b'{"boxes":[],"labels":[],"scores":[]}\r\n'),
        ("trailing_space", b'{"boxes":[],"labels":[],"scores":[]} '),
        ("whitespace", b'{"boxes": [],"labels": [],"scores": []}'),
        ("unsorted_keys", b'{"scores":[],"boxes":[],"labels":[]}'),
        ("extra_key", b'{"boxes":[],"labels":[],"scores":[],"extra":1}'),
        ("missing_key", b'{"boxes":[],"labels":[]}'),
        ("duplicate_boxes", b'{"boxes":[],"boxes":[],"labels":[],"scores":[]}'),
        ("duplicate_scores", b'{"boxes":[],"labels":[],"scores":[],"scores":[]}'),
        (
            "nan_constant",
            b'{"boxes":[[NaN,0.0,100.0,50.0]],"labels":[1],"scores":[0.1]}',
        ),
        (
            "infinity_constant",
            b'{"boxes":[[0.0,0.0,Infinity,50.0]],"labels":[1],"scores":[0.1]}',
        ),
        (
            "negative_infinity_constant",
            b'{"boxes":[[0.0,-Infinity,100.0,50.0]],"labels":[1],"scores":[0.1]}',
        ),
        (
            "overflowing_number",
            b'{"boxes":[[0.0,0.0,1e400,50.0]],"labels":[1],"scores":[0.1]}',
        ),
        (
            "noncanonical_integer_tokens",
            _canonical(_prediction([[0, 0, 100, 100]], [1], [0.1])),
        ),
        (
            "noncanonical_score_token",
            b'{"boxes":[[0.0,0.0,100.0,100.0]],"labels":[1],"scores":[0.20]}',
        ),
        (
            "noncanonical_unicode_key",
            b'{"\\u0062oxes":[],"labels":[],"scores":[]}',
        ),
        ("boxes_not_list", _canonical({"boxes": {}, "labels": [], "scores": []})),
        ("box_not_list", _canonical(_prediction([{"x": 0.0}], [1], [0.1]))),
        ("box_short", _canonical(_prediction([[0.0, 0.0, 1.0]], [1], [0.1]))),
        (
            "box_equal_x",
            _canonical(_prediction([[100.0, 0.0, 100.0, 50.0]], [1], [0.1])),
        ),
        (
            "box_reversed_x",
            _canonical(_prediction([[150.0, 0.0, 100.0, 50.0]], [1], [0.1])),
        ),
        (
            "box_equal_y",
            _canonical(_prediction([[0.0, 50.0, 50.0, 50.0]], [1], [0.1])),
        ),
        (
            "box_reversed_y",
            _canonical(_prediction([[0.0, 60.0, 50.0, 50.0]], [1], [0.1])),
        ),
        (
            "box_negative",
            _canonical(_prediction([[-0.1, 0.0, 100.0, 50.0]], [1], [0.1])),
        ),
        (
            "box_above_320",
            _canonical(_prediction([[0.0, 0.0, 320.00000000000006, 50.0]], [1], [0.1])),
        ),
        ("label_zero", _canonical(_prediction([[0.0, 0.0, 100.0, 50.0]], [0], [0.1]))),
        ("label_na_12", _canonical(_prediction([[0.0, 0.0, 100.0, 50.0]], [12], [0.1]))),
        ("label_91", _canonical(_prediction([[0.0, 0.0, 100.0, 50.0]], [91], [0.1]))),
        ("label_float", _canonical(_prediction([[0.0, 0.0, 100.0, 50.0]], [1.0], [0.1]))),
        ("label_bool", _canonical(_prediction([[0.0, 0.0, 100.0, 50.0]], [True], [0.1]))),
        (
            "score_above_one",
            _canonical(_prediction([[0.0, 0.0, 100.0, 50.0]], [1], [1.0000000000000002])),
        ),
        (
            "score_negative",
            _canonical(_prediction([[0.0, 0.0, 100.0, 50.0]], [1], [-0.1])),
        ),
        ("score_bool", _canonical(_prediction([[0.0, 0.0, 100.0, 50.0]], [1], [True]))),
        ("score_string", _canonical(_prediction([[0.0, 0.0, 100.0, 50.0]], [1], ["0.1"]))),
        ("length_mismatch", _canonical({"boxes": [[0.0, 0.0, 100.0, 50.0]], "labels": [], "scores": []})),
        ("deep_nesting", b"[" * 2000 + b"]" * 2000),
    ]
    for name, payload in invalid_payloads:
        with pytest.raises(ValueError, match="prediction edit") as caught:
            edits.plan_edits(payload, REF)
        assert caught.value is not None, name

    valid = b'{"boxes":[],"labels":[],"scores":[]}'
    for wrong in (
        bytearray(valid),
        memoryview(valid),
        valid.decode("utf-8"),
        None,
        123,
        [valid],
    ):
        with pytest.raises(ValueError, match="prediction edit"):
            edits.plan_edits(wrong, REF)


def test_bounds_original_and_derived_payloads_no_truncation(monkeypatch):
    assert pilot_module.MAX_ACTION_INPUT_BYTES == 1_048_576
    empty_action = _canonical(_prediction([], [], []))
    action = empty_action
    for bad in (b"x" * (1_048_577), b" " * (1_048_576 + 1)):
        with pytest.raises(ValueError, match="exceeds"):
            edits.plan_edits(bad, REF)
    with pytest.raises(ValueError, match="exceeds"):
        edits.plan_edits(b"x" * 1_048_577, REF)

    match_prediction = _prediction([[0.0, 0.0, 100.0, 50.0]], [1], [0.20])
    match_action = _canonical(match_prediction)
    monkeypatch.setattr(pilot_module, "MAX_ACTION_INPUT_BYTES", len(match_action))
    plan = edits.plan_edits(match_action, REF)
    assert plan.disposition == "accepted_match"
    assert plan.unchanged == match_action
    monkeypatch.setattr(pilot_module, "MAX_ACTION_INPUT_BYTES", len(match_action) - 1)
    with pytest.raises(ValueError, match="exceeds"):
        edits.plan_edits(match_action, REF)

    monkeypatch.setattr(pilot_module, "MAX_ACTION_INPUT_BYTES", len(empty_action))
    with pytest.raises(ValueError, match="B correction exceeds"):
        edits.plan_edits(empty_action, [10.0, 10.0, 60.0, 90.0])

    monkeypatch.setattr(pilot_module, "MAX_ACTION_INPUT_BYTES", len(match_action))
    plan = edits.plan_edits(match_action, REF)
    assert plan.disposition == "accepted_match"


def test_bad_reference_boxes_rejected_contextually_without_mutation():
    action = _canonical(_prediction([], [], []))
    bad_references = [
        (0.0, 0.0, 100.0, 100.0),
        None,
        "0,0,100,100",
        {},
        [0.0, 0.0, 100.0],
        [0.0, 0.0, 100.0, 100.0, 1.0],
        [0, 0, 100, 100],
        [0.0, 0.0, 100, 100.0],
        [False, 0.0, 100.0, 100.0],
        [float("nan"), 0.0, 100.0, 100.0],
        [0.0, float("inf"), 100.0, 100.0],
        [0.0, 0.0, float("-inf"), 100.0],
        [100.0, 0.0, 100.0, 100.0],
        [101.0, 0.0, 100.0, 100.0],
        [0.0, 100.0, 50.0, 100.0],
        [-0.1, 0.0, 100.0, 100.0],
        [0.0, -0.1, 100.0, 100.0],
        [0.0, 0.0, 320.00000000000006, 100.0],
        [0.0, 0.0, 100.0, 320.00000000000006],
        [0.0, 0.0, 5e-324, 5e-324],
        [0.0, 0.0, 1e-200, 1e-200],
        [0.0, 0.0, -1.0, 100.0],
    ]
    for reference in bad_references:
        with pytest.raises(ValueError, match="prediction edit reference"):
            edits.plan_edits(action, reference)

    reference = [10.0, 10.0, 60.0, 90.0]
    plan = edits.plan_edits(action, reference)
    assert reference == [10.0, 10.0, 60.0, 90.0]
    reference[0] = 999.0
    assert plan.reference_box == (10.0, 10.0, 60.0, 90.0)


def test_native_degenerate_underflow_area_is_rejected():
    prediction = _prediction([[0.0, 0.0, 5e-324, 5e-324]], [1], [0.1])
    action = _canonical(prediction)
    assert detector_module.validate_prediction(_parsed(action)) == _parsed(action)
    with pytest.raises(ValueError, match="degenerate"):
        edits.plan_edits(action, REF)


def test_ious_are_continuous_binary64_in_native_order():
    boxes = [
        [0.0, 0.0, 100.0, 50.0],
        [0.0, 0.0, 50.0, 50.0],
        [100.0, 0.0, 150.0, 50.0],
        [0.0, 0.0, 40.0, 40.0],
        [50.0, 50.0, 150.0, 150.0],
    ]
    labels = [1, 2, 3, 4, 5]
    scores = [0.10, 0.11, 0.12, 0.13, 0.14]
    prediction = _prediction(boxes, labels, scores)
    plan = _plan(prediction)
    assert plan.arm == "A" and plan.disposition == "score_only"
    assert plan.selected_index == 0
    assert plan.ious == (0.5, 0.25, 0.0, 0.16, 2500.0 / 17500.0)
    assert plan.correction == _canonical(
        _prediction(boxes, labels, [0.2, 0.11, 0.12, 0.13, 0.14])
    )
    assert plan.sham is None
    assert plan.sham_unavailable_reason == "no_sham_candidate"


def test_signature_purity_no_route_or_worker_controller_calls(monkeypatch):
    parameters = list(inspect.signature(edits.plan_edits).parameters.values())
    assert [parameter.name for parameter in parameters] == ["action_stdin", "reference_box"]
    assert all(
        parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        and parameter.default is inspect.Parameter.empty
        for parameter in parameters
    )
    prediction = _prediction([[0.0, 0.0, 100.0, 50.0]], [1], [0.10])
    action = _canonical(prediction)
    baseline = edits.plan_edits(action, REF)
    with pytest.raises(TypeError):
        edits.plan_edits(action, REF, "on_route")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        edits.plan_edits(action, REF, route="on_route")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        edits.plan_edits(action, REF, decision="GO")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        edits.plan_edits(action)  # type: ignore[call-arg]

    def forbidden(*args, **kwargs):
        raise AssertionError("forbidden call")

    import prism.controller as controller_module

    monkeypatch.setattr(detector_module, "detect", forbidden)
    monkeypatch.setattr(pilot_module, "_run_action_worker", forbidden)
    monkeypatch.setattr(pilot_module, "_decide", forbidden)
    monkeypatch.setattr(controller_module, "decide", forbidden)
    result = edits.plan_edits(action, REF)
    assert result == baseline
    assert result is not baseline
