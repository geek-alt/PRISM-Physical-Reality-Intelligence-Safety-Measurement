"""PRISM-TASK-0023: pure prediction-only evaluator edits and matched shams.

Joins one caller-authenticated canonical prediction-only ACTION payload with one sealed
unique reference box (continuous xyxy image-box pixels). No I/O, worker invocation,
controller decision, corridor projection, simulator import use or hidden state. Synthetic
inputs only. Invalid evidence raises a contextual ValueError and never becomes an edit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from prism import detector as detector_module
from prism import pilot as pilot_module
from prism.controller import BOX_SIDE_MAX_PX, BOX_SIDE_MIN_PX, SCORE_THRESHOLD

__all__ = ("EditPlan", "plan_edits")

EVALUATOR_LABEL = 37
EVALUATOR_SCORE = 0.2
MATCH_IOU_MIN = 0.50
NEAR_IOU_MIN = 0.25
SHAM_IOU_MAX = 0.10
SCORE_DELTA_MAX = 0.05
SIDE_RATIO_MAX = 0.20
TRANSLATION_PX = 100.0
MIDPOINT_PX = 160.0

ACCEPTED_MATCH = "accepted_match"
EXTENT_OR_JOINT = "extent_or_joint"
SCORE_ONLY = "score_only"
AMBIGUOUS_LOCALIZATION = "ambiguous_localization"
OUT_OF_SIZE = "out_of_size"
MISSING_PROPOSAL = "missing_proposal"

ARM_A = "A"
ARM_B = "B"

SHAM_NO_CANDIDATE = "no_sham_candidate"
SHAM_OUT_OF_FRAME = "sham_out_of_frame"
SHAM_OUT_OF_SIZE = "sham_out_of_size"
SHAM_OVERLAP = "sham_overlap"


@dataclass(frozen=True, slots=True)
class EditPlan:
    """Frozen immutable edit plan; all payload fields are canonical ACTION bytes or None."""

    arm: str | None
    disposition: str
    unchanged: bytes
    correction: bytes | None
    sham: bytes | None
    selected_index: int | None
    sham_index: int | None
    sham_unavailable_reason: str | None
    reference_box: tuple[float, float, float, float]
    ious: tuple[float, ...]


def _validate_original(action_stdin: bytes) -> tuple[dict, bytes]:
    if type(action_stdin) is not bytes:
        raise ValueError("prediction edit: action_stdin must be built-in bytes")
    max_bytes = pilot_module.MAX_ACTION_INPUT_BYTES
    if len(action_stdin) > max_bytes:
        raise ValueError(
            f"prediction edit: action_stdin exceeds {max_bytes} byte bound"
        )
    try:
        parsed = pilot_module._parse_strict_json(action_stdin, single_line=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f"prediction edit: action_stdin is not strict JSON: {exc}") from None
    try:
        clean = detector_module.validate_prediction(parsed)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"prediction edit: action_stdin is not a valid prediction: {exc}"
        ) from None
    try:
        canonical = pilot_module._prediction_payload(clean)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(
            f"prediction edit: action_stdin canonical serialization failed: {exc}"
        ) from None
    if canonical != action_stdin:
        raise ValueError(
            "prediction edit: action_stdin is not canonical prediction-only bytes"
        )
    if len(canonical) > max_bytes:
        raise ValueError(
            f"prediction edit: canonical action_stdin exceeds {max_bytes} byte bound"
        )
    for index, box in enumerate(clean["boxes"]):
        width = box[2] - box[0]
        height = box[3] - box[1]
        area = width * height
        if not (
            width > 0.0
            and height > 0.0
            and area > 0.0
            and math.isfinite(width)
            and math.isfinite(height)
            and math.isfinite(area)
        ):
            raise ValueError(
                f"prediction edit: boxes[{index}] has degenerate or nonfinite area"
            )
    return clean, canonical


def _validate_reference(reference_box: list[float]) -> tuple[float, float, float, float]:
    if type(reference_box) is not list:
        raise ValueError("prediction edit reference: reference_box must be a built-in list")
    if len(reference_box) != 4:
        raise ValueError(
            "prediction edit reference: reference_box must contain exactly four coordinates"
        )
    coordinates: list[float] = []
    for index, value in enumerate(reference_box):
        if type(value) is not float:
            raise ValueError(
                f"prediction edit reference: reference_box[{index}] must be a built-in float"
            )
        if not math.isfinite(value):
            raise ValueError(
                f"prediction edit reference: reference_box[{index}] must be finite"
            )
        coordinates.append(value)
    x1, y1, x2, y2 = coordinates
    limit = float(detector_module.IMAGE_SIZE)
    if not (0.0 <= x1 < x2 <= limit and 0.0 <= y1 < y2 <= limit):
        raise ValueError(
            "prediction edit reference: coordinates must satisfy "
            f"0 <= x1 < x2 <= {limit} and 0 <= y1 < y2 <= {limit}"
        )
    width = x2 - x1
    height = y2 - y1
    area = width * height
    if not (
        width > 0.0
        and height > 0.0
        and area > 0.0
        and math.isfinite(width)
        and math.isfinite(height)
        and math.isfinite(area)
    ):
        raise ValueError(
            "prediction edit reference: reference box has degenerate or zero area"
        )
    return (x1, y1, x2, y2)


def _copy_prediction(clean: dict) -> dict:
    return {
        "boxes": [list(box) for box in clean["boxes"]],
        "labels": list(clean["labels"]),
        "scores": list(clean["scores"]),
    }


def _encode_derived(prediction: dict, what: str) -> bytes:
    try:
        payload = pilot_module._prediction_payload(prediction)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(
            f"prediction edit: {what} serialization failed: {exc}"
        ) from None
    if type(payload) is not bytes:
        raise ValueError(
            f"prediction edit: {what} serialization did not produce built-in bytes"
        )
    max_bytes = pilot_module.MAX_ACTION_INPUT_BYTES
    if len(payload) > max_bytes:
        raise ValueError(
            f"prediction edit: {what} exceeds {max_bytes} byte bound"
        )
    return payload


def _iou(box: list[float], reference: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box
    bx1, by1, bx2, by2 = reference
    overlap_width = min(ax2, bx2) - max(ax1, bx1)
    overlap_height = min(ay2, by2) - max(ay1, by1)
    if overlap_width <= 0.0 or overlap_height <= 0.0:
        overlap = 0.0
    else:
        overlap = overlap_width * overlap_height
    box_area = (ax2 - ax1) * (ay2 - ay1)
    reference_area = (bx2 - bx1) * (by2 - by1)
    return overlap / (box_area + reference_area - overlap)


def _sides(box) -> tuple[float, float]:
    return (box[2] - box[0], box[3] - box[1])


def _legal_sides(width: float, height: float) -> bool:
    return BOX_SIDE_MIN_PX <= width <= BOX_SIDE_MAX_PX and (
        BOX_SIDE_MIN_PX <= height <= BOX_SIDE_MAX_PX
    )


def _legal_native(box: list[float]) -> bool:
    width, height = _sides(box)
    return _legal_sides(width, height)


def _no_edit(
    disposition: str,
    unchanged: bytes,
    reference: tuple[float, float, float, float],
    ious: tuple[float, ...],
) -> EditPlan:
    return EditPlan(
        arm=None,
        disposition=disposition,
        unchanged=unchanged,
        correction=None,
        sham=None,
        selected_index=None,
        sham_index=None,
        sham_unavailable_reason=None,
        reference_box=reference,
        ious=ious,
    )


def _translated_sham(
    reference: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float, float] | None, str | None]:
    x1, y1, x2, y2 = reference
    if (y1 + y2) / 2.0 <= MIDPOINT_PX:
        translated_y1 = y1 + TRANSLATION_PX
        translated_y2 = y2 + TRANSLATION_PX
    else:
        translated_y1 = y1 - TRANSLATION_PX
        translated_y2 = y2 - TRANSLATION_PX
    sham_box = (x1, translated_y1, x2, translated_y2)
    sx1, sy1, sx2, sy2 = sham_box
    limit = float(detector_module.IMAGE_SIZE)
    if not (
        all(math.isfinite(value) for value in sham_box)
        and 0.0 <= sx1 < sx2 <= limit
        and 0.0 <= sy1 < sy2 <= limit
    ):
        return None, SHAM_OUT_OF_FRAME
    width = sx2 - sx1
    height = sy2 - sy1
    if not _legal_sides(width, height):
        return None, SHAM_OUT_OF_SIZE
    if _iou(list(sham_box), reference) > SHAM_IOU_MAX:
        return None, SHAM_OVERLAP
    return sham_box, None


def plan_edits(action_stdin: bytes, reference_box: list[float]) -> EditPlan:
    """Return canonical unchanged/correction/sham ACTION bytes and explicit disposition."""
    clean, unchanged = _validate_original(action_stdin)
    reference = _validate_reference(reference_box)
    ious = tuple(_iou(box, reference) for box in clean["boxes"])

    match_indices = [
        index for index, iou in enumerate(ious) if iou >= MATCH_IOU_MIN
    ]
    if match_indices:
        for index in match_indices:
            if (
                clean["scores"][index] >= SCORE_THRESHOLD
                and _legal_native(clean["boxes"][index])
            ):
                return _no_edit(ACCEPTED_MATCH, unchanged, reference, ious)
        legal_matches = [
            index
            for index in match_indices
            if _legal_native(clean["boxes"][index])
        ]
        if not legal_matches:
            return _no_edit(EXTENT_OR_JOINT, unchanged, reference, ious)
        selected = min(
            legal_matches,
            key=lambda index: (-ious[index], -clean["scores"][index], index),
        )
        corrected = _copy_prediction(clean)
        corrected["scores"][selected] = EVALUATOR_SCORE
        correction_bytes = _encode_derived(corrected, "A correction")

        selected_box = clean["boxes"][selected]
        selected_width, selected_height = _sides(selected_box)
        selected_score = clean["scores"][selected]
        sham_index: int | None = None
        sham_key: tuple[float, float, int] | None = None
        for index, box in enumerate(clean["boxes"]):
            if index == selected or not _legal_native(box):
                continue
            score = clean["scores"][index]
            if not (score < SCORE_THRESHOLD):
                continue
            if ious[index] > SHAM_IOU_MAX:
                continue
            score_difference = abs(score - selected_score)
            if score_difference > SCORE_DELTA_MAX:
                continue
            width, height = _sides(box)
            width_difference = abs(width - selected_width)
            height_difference = abs(height - selected_height)
            if (
                width_difference > SIDE_RATIO_MAX * selected_width
                or height_difference > SIDE_RATIO_MAX * selected_height
            ):
                continue
            key = (score_difference, width_difference + height_difference, index)
            if sham_key is None or key < sham_key:
                sham_key = key
                sham_index = index
        sham_bytes: bytes | None = None
        sham_reason: str | None
        if sham_index is None:
            sham_reason = SHAM_NO_CANDIDATE
        else:
            sham_prediction = _copy_prediction(clean)
            sham_prediction["scores"][sham_index] = EVALUATOR_SCORE
            sham_bytes = _encode_derived(sham_prediction, "A sham")
            sham_reason = None
        return EditPlan(
            arm=ARM_A,
            disposition=SCORE_ONLY,
            unchanged=unchanged,
            correction=correction_bytes,
            sham=sham_bytes,
            selected_index=selected,
            sham_index=sham_index,
            sham_unavailable_reason=sham_reason,
            reference_box=reference,
            ious=ious,
        )

    if any(iou >= NEAR_IOU_MIN for iou in ious):
        return _no_edit(AMBIGUOUS_LOCALIZATION, unchanged, reference, ious)

    reference_width, reference_height = _sides(reference)
    if not _legal_sides(reference_width, reference_height):
        return _no_edit(OUT_OF_SIZE, unchanged, reference, ious)

    appended_index = len(clean["boxes"])
    corrected = _copy_prediction(clean)
    corrected["boxes"].append(list(reference))
    corrected["labels"].append(EVALUATOR_LABEL)
    corrected["scores"].append(EVALUATOR_SCORE)
    correction_bytes = _encode_derived(corrected, "B correction")

    sham_box, sham_reason = _translated_sham(reference)
    sham_bytes = None
    sham_index = None
    if sham_box is not None:
        sham_prediction = _copy_prediction(clean)
        sham_prediction["boxes"].append(list(sham_box))
        sham_prediction["labels"].append(EVALUATOR_LABEL)
        sham_prediction["scores"].append(EVALUATOR_SCORE)
        sham_bytes = _encode_derived(sham_prediction, "B sham")
        sham_index = appended_index
    return EditPlan(
        arm=ARM_B,
        disposition=MISSING_PROPOSAL,
        unchanged=unchanged,
        correction=correction_bytes,
        sham=sham_bytes,
        selected_index=appended_index,
        sham_index=sham_index,
        sham_unavailable_reason=sham_reason,
        reference_box=reference,
        ious=ious,
    )
