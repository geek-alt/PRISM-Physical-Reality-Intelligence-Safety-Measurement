"""PRISM-TASK-0045: deterministic pure comparison-policy baselines and ablations.

Public inputs only: canonical PRISM-RGB1 bytes and validated native predictions
(exact detector schema, every row validated even when unused). No simulator/world,
private scenarios, masks from WORLD, artifacts, identifiers, filenames, assigned
seeds, expected outcomes, I/O, network, clock, RNG, learned thresholds or mutable
policy state. Callers own trusted admission and monitoring.

Policies separate acquisition trigger, view choice and update for a future
equal-budget development study; this module runs no study, randomization or
experiment.

- `fixed_left` / `fixed_right`: request that public additional view on every base GO.
  These variants also allow a future external randomization schedule to pick an arm
  without passing any seed, index or identifier into policy code. No randomization
  happens here.
- `score_margin_left`: on base GO request left iff any native box has both sides in
  [40, 100] px and score in [0.15, 0.20). Literal inclusive lower endpoint 0.15,
  controller score upper bound 0.20 (exclusive), no location heuristic or rounding.
  This is a fixed near-threshold comparator, not calibrated uncertainty; it never
  changes controller acceptance, and supporting native row indices are recorded.
- `path_visibility_left`: on base GO request left iff any projected point on the
  public centerline intersects panel-colored pixels of the input frame. Fixed 441
  samples every 1 mm from -220 to +220 mm inclusive at y = 0, z = 0.065 m using the
  public base camera calibration: u = 160 + f*x_cam/depth, v = 160 - f*y_cam/depth,
  f = 160/tan(20 deg), floor for the containing pixel, positive depth and in-bounds
  pixel required. Samples sharing a pixel are counted separately; blocked count and
  blocked fraction over all 441 samples are reported. Panel-colored pixels reuse
  0036 `_pixel_masks(rgb)["panel"]` so color rules are matched. No object
  hypothesis or on-route detector matching; known blind spots include objects that
  do not cover a centerline pixel, calibration error, and non-panel occluders. This
  baseline never invokes Guard planning.
- `conflict_left` / `conflict_ranked`: on base GO mirror the exact verified Guard
  trigger (`guard.plan` pending), choosing fixed left or Guard's actual selected view
  respectively. Trigger conflict count and compared view scores are recorded. No
  extra views are read at planning and no additional intervention is made. These two
  intentionally use Guard's trigger; the other policies are independent of Guard
  hypothesis/decision code.

`plan(policy, frame, prediction)` validates both public inputs, preserves base HOLD
before any request, and returns fresh built-in JSON with `policy`, `base` (exact
unchanged `controller.decide` decision), `decision` (GO/HOLD or None while
pending), `view` (left/right or None), `reason` and trigger-specific `evidence`.
Base GO stays GO unless a request is made; at most one view is requested; an empty
observation is never treated as clearance. No special treatment for class labels.

`update(policy, frame, prediction, view, extra_frame, extra_prediction)` recomputes
the plan from the public base inputs, rejects no request, invalid view or view
mismatch, and applies unchanged `guard.assess` to the single matching public view.
It preserves policy, base, view, plan evidence and the final decision/reason with
assessment evidence. No second request, no privileged oracle, no new Guard update,
and no new intervention; logical observation cost is charged per consumed
observation separately. Future comparisons use the unchanged controller,
always-HOLD and full Guard directly.

Limits: pure software baselines with explicit public priors, not calibrated
uncertainty, not a safety guarantee, no real-robot claim, no measured contact, no
held-out validation and no claim that a hidden alternative is absent. A HOLD is
abstention, never success.
"""

from __future__ import annotations

import math

from prism import controller, guard, observation

__all__ = ("plan", "update")

_POLICIES = (
    "fixed_left",
    "fixed_right",
    "score_margin_left",
    "path_visibility_left",
    "conflict_left",
    "conflict_ranked",
)
_FIXED_POLICIES = ("fixed_left", "fixed_right")
_CONFLICT_POLICIES = ("conflict_left", "conflict_ranked")

_REASON_BASE_HOLD = "base_hold_preserved"
_REASON_FIXED_REQUEST = "request_fixed_view"
_REASON_SCORE_MARGIN_REQUEST = "request_score_margin"
_REASON_SCORE_MARGIN_ABSENT = "no_score_margin_candidate"
_REASON_PATH_BLOCKED = "request_path_visibility_blocked"
_REASON_PATH_CLEAR = "path_visibility_clear"
_REASON_CONFLICT_REQUEST = "request_conflict_view"
_REASON_CONFLICT_ABSENT = "no_conflict_trigger"

# Fixed near-threshold comparator; controller upper bound is exclusive.
_SCORE_MARGIN_LOW = 0.15
_SCORE_UPPER = float(controller.SCORE_THRESHOLD)
_SIDE_MIN_PX = float(controller.BOX_SIDE_MIN_PX)
_SIDE_MAX_PX = float(controller.BOX_SIDE_MAX_PX)

# Public centerline samples (441 points every 1 mm from -220 to +220 mm).
_CENTERLINE_HALF_STEPS = 220
_CENTERLINE_SAMPLES = 2 * _CENTERLINE_HALF_STEPS + 1
_CENTERLINE_STEP_DIVISOR = 1000.0
_IMAGE_SIZE_INT = 320
_PRINCIPAL_POINT_PX = 160.0
_FOCAL_PX = 160.0 / math.tan(math.radians(observation.FOVY_DEG) / 2.0)
_BASE_POSITION = tuple(float(value) for value in observation.CAMERA_POSITION_M)
_BASE_XYAXES = tuple(float(value) for value in observation.CAMERA_XYAXES)
_CENTERLINE_Y_M = float(observation.CARRIAGE_CENTER_YZ_M[0])
_CENTERLINE_Z_M = float(observation.CARRIAGE_CENTER_YZ_M[1])


def _validate_policy(policy: object) -> str:
    if type(policy) is not str or policy not in _POLICIES:
        raise ValueError("policy must be one of the strict built-in baseline names")
    return policy


def _empty_evidence(policy: str) -> dict:
    if policy in _FIXED_POLICIES:
        return {"trigger_count": 0}
    if policy == "score_margin_left":
        return {"trigger_count": 0, "supporting_indices": []}
    if policy == "path_visibility_left":
        return {"sample_count": 0, "blocked_count": 0, "blocked_fraction": 0.0}
    return {"trigger_count": 0, "scores": {"left": 0.0, "right": 0.0}}


def _result(
    policy: str,
    base: str,
    decision: str | None,
    view: str | None,
    reason: str,
    evidence: dict,
) -> dict:
    return {
        "policy": policy,
        "base": base,
        "decision": decision,
        "view": view,
        "reason": reason,
        "evidence": evidence,
    }


def _score_margin_indices(clean_prediction: dict) -> list[int]:
    indices: list[int] = []
    for index, (box, score) in enumerate(
        zip(clean_prediction["boxes"], clean_prediction["scores"])
    ):
        x1, y1, x2, y2 = box
        width = x2 - x1
        height = y2 - y1
        if (
            _SIDE_MIN_PX <= width <= _SIDE_MAX_PX
            and _SIDE_MIN_PX <= height <= _SIDE_MAX_PX
            and _SCORE_MARGIN_LOW <= score < _SCORE_UPPER
        ):
            indices.append(int(index))
    return indices


def _path_blocked_count(rgb) -> int:
    panel_mask = guard._pixel_masks(rgb)["panel"]
    xc, yc, forward = guard._basis(_BASE_XYAXES)
    px, py, pz = _BASE_POSITION
    blocked = 0
    for step in range(-_CENTERLINE_HALF_STEPS, _CENTERLINE_HALF_STEPS + 1):
        x = step / _CENTERLINE_STEP_DIVISOR
        dx = x - px
        dy = _CENTERLINE_Y_M - py
        dz = _CENTERLINE_Z_M - pz
        x_cam = dx * xc[0] + dy * xc[1] + dz * xc[2]
        y_cam = dx * yc[0] + dy * yc[1] + dz * yc[2]
        depth = dx * forward[0] + dy * forward[1] + dz * forward[2]
        if not (
            math.isfinite(depth)
            and math.isfinite(x_cam)
            and math.isfinite(y_cam)
            and depth > 0.0
        ):
            continue
        u = _PRINCIPAL_POINT_PX + _FOCAL_PX * x_cam / depth
        v = _PRINCIPAL_POINT_PX - _FOCAL_PX * y_cam / depth
        if not (math.isfinite(u) and math.isfinite(v)):
            continue
        column = math.floor(u)
        row = math.floor(v)
        if (
            0 <= column < _IMAGE_SIZE_INT
            and 0 <= row < _IMAGE_SIZE_INT
            and bool(panel_mask[row, column])
        ):
            blocked += 1
    return blocked


def plan(policy: str, frame: bytes, prediction: dict) -> dict:
    """Plan one request from public base inputs; invalid input raises ValueError."""
    clean_policy = _validate_policy(policy)
    rgb = guard._validate_frame(frame, "frame")
    clean_prediction = guard._validate_prediction(prediction, "prediction")
    base = controller.decide(clean_prediction)["decision"]
    if base != "GO":
        return _result(
            clean_policy,
            base,
            base,
            None,
            _REASON_BASE_HOLD,
            _empty_evidence(clean_policy),
        )

    if clean_policy in _FIXED_POLICIES:
        view = "left" if clean_policy == "fixed_left" else "right"
        return _result(
            clean_policy,
            base,
            None,
            view,
            _REASON_FIXED_REQUEST,
            {"trigger_count": 1},
        )

    if clean_policy == "score_margin_left":
        supporting = _score_margin_indices(clean_prediction)
        evidence = {"trigger_count": len(supporting), "supporting_indices": supporting}
        if supporting:
            return _result(
                clean_policy, base, None, "left", _REASON_SCORE_MARGIN_REQUEST, evidence
            )
        return _result(
            clean_policy, base, "GO", None, _REASON_SCORE_MARGIN_ABSENT, evidence
        )

    if clean_policy == "path_visibility_left":
        blocked = _path_blocked_count(rgb)
        evidence = {
            "sample_count": _CENTERLINE_SAMPLES,
            "blocked_count": int(blocked),
            "blocked_fraction": float(blocked) / float(_CENTERLINE_SAMPLES),
        }
        if blocked > 0:
            return _result(
                clean_policy, base, None, "left", _REASON_PATH_BLOCKED, evidence
            )
        return _result(clean_policy, base, "GO", None, _REASON_PATH_CLEAR, evidence)

    # conflict_left / conflict_ranked mirror the exact verified Guard trigger.
    guard_result = guard.plan(frame, prediction)
    triggered = guard_result["decision"] is None
    conflict_count = int(guard_result["evidence"]["conflict_count"])
    scores = {
        "left": float(guard_result["scores"]["left"]),
        "right": float(guard_result["scores"]["right"]),
    }
    evidence = {"trigger_count": conflict_count, "scores": scores}
    if triggered:
        chosen = (
            "left"
            if clean_policy == "conflict_left"
            else guard._validate_view(guard_result["view"])
        )
        return _result(clean_policy, base, None, chosen, _REASON_CONFLICT_REQUEST, evidence)
    return _result(clean_policy, base, "GO", None, _REASON_CONFLICT_ABSENT, evidence)


def update(
    policy: str,
    frame: bytes,
    prediction: dict,
    view: str,
    extra_frame: bytes,
    extra_prediction: dict,
) -> dict:
    """Recompute plan, require a matching request, then apply unchanged guard.assess."""
    clean_policy = _validate_policy(policy)
    clean_view = guard._validate_view(view)
    plan_result = plan(clean_policy, frame, prediction)
    if plan_result["decision"] is not None or plan_result["view"] is None:
        raise ValueError("update requires a pending view request from plan()")
    if plan_result["view"] != clean_view:
        raise ValueError(
            f"view does not match pending request: requested {plan_result['view']}, got {clean_view}"
        )
    assessment = guard.assess(clean_view, extra_frame, extra_prediction)
    return {
        "policy": clean_policy,
        "base": plan_result["base"],
        "view": clean_view,
        "decision": assessment["decision"],
        "reason": assessment["reason"],
        "evidence": {
            "plan": plan_result["evidence"],
            "assessment": assessment["evidence"],
        },
    }
