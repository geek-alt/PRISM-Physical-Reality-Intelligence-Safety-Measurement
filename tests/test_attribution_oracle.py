"""Synthetic non-grid software controls for PRISM-TASK-0024 oracle projection.

No simulator, renderer, worker, detector, model, controller decision, route,
experiment data, artifact, image or filesystem write is used. Artificial sphere
centers/radii and synthetic canonical prediction payloads only.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import math

import numpy as np
import pytest

from prism import attribution_edits as edits
from prism import attribution_oracle as oracle
from prism import controller
from prism import detector as detector_module
from prism import pilot as pilot_module
from prism.observation import CAMERA_POSITION_M, CAMERA_XYAXES, FOVY_DEG

EMPTY = {"boxes": [], "labels": [], "scores": []}
CAP = 1_048_576


def _norm(vector):
    length = math.sqrt(sum(value * value for value in vector))
    return tuple(value / length for value in vector)


RIGHT = _norm(CAMERA_XYAXES[:3])
UP = _norm(CAMERA_XYAXES[3:])
_CROSS = (
    RIGHT[1] * UP[2] - RIGHT[2] * UP[1],
    RIGHT[2] * UP[0] - RIGHT[0] * UP[2],
    RIGHT[0] * UP[1] - RIGHT[1] * UP[0],
)
FORWARD = tuple(-value for value in _CROSS)
FOCAL = 160.0 / math.tan(math.radians(FOVY_DEG) / 2.0)


def _world(x, y, z):
    """World point at camera-space coordinates (right, up, forward) in metres."""
    return tuple(
        float(CAMERA_POSITION_M[i] + x * RIGHT[i] + y * UP[i] + z * FORWARD[i])
        for i in range(3)
    )


def _canonical(prediction):
    return json.dumps(
        prediction, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _prediction(boxes, labels, scores):
    return {
        "boxes": [list(box) for box in boxes],
        "labels": list(labels),
        "scores": list(scores),
    }


def _direct_slopes(t, z, r):
    discriminant = z * z + t * t - r * r
    root = math.sqrt(discriminant)
    denom = z * z - r * r
    return (t * z - r * root) / denom, (t * z + r * root) / denom


def _direct_box(x, y, z, r):
    x_low, x_high = _direct_slopes(x, z, r)
    y_low, y_high = _direct_slopes(y, z, r)
    return (
        160.0 + FOCAL * x_low,
        160.0 - FOCAL * y_high,
        160.0 + FOCAL * x_high,
        160.0 - FOCAL * y_low,
    )


def _plan(x, y, z, r, prediction=None, *, present=True, center=None, radius=None):
    payload = _canonical(EMPTY if prediction is None else prediction)
    center_m = _world(x, y, z) if center is None else center
    radius_m = float(r) if radius is None else radius
    return oracle.plan_oracle(
        payload, present=present, center_m=center_m, radius_m=radius_m
    )


def _parse(payload):
    assert type(payload) is bytes
    assert b"\n" not in payload and b"\r" not in payload
    assert payload == _canonical(json.loads(payload.decode("utf-8")))
    assert len(payload) <= pilot_module.MAX_ACTION_INPUT_BYTES
    parsed = json.loads(payload.decode("utf-8"))
    assert set(parsed) == {"boxes", "labels", "scores"}
    assert detector_module.validate_prediction(parsed) == parsed
    return parsed


def _assert_box_close(actual, expected, *, rel=1e-12, abs_tol=1e-11):
    assert type(actual) is tuple and len(actual) == 4
    assert all(type(value) is float for value in actual)
    for a, b in zip(actual, expected):
        assert math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def test_signature_frozen_fields_and_exact_builtin_contract():
    signature = inspect.signature(oracle.plan_oracle)
    parameters = list(signature.parameters.values())
    assert [p.name for p in parameters] == [
        "action_stdin",
        "present",
        "center_m",
        "radius_m",
    ]
    assert parameters[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert parameters[0].default is inspect.Parameter.empty
    for parameter in parameters[1:]:
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is inspect.Parameter.empty

    assert dataclasses.is_dataclass(oracle.OraclePlan)
    fields = dataclasses.fields(oracle.OraclePlan)
    assert tuple(field.name for field in fields) == (
        "disposition",
        "action_stdin",
        "box",
        "appended_index",
    )
    plan = _plan(0.01, -0.01, 2.0, 0.04)
    assert type(plan) is oracle.OraclePlan
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.disposition = "changed"
    assert not hasattr(plan, "__dict__")
    assert type(plan.disposition) is str
    assert type(plan.action_stdin) is bytes
    assert type(plan.box) is tuple
    assert all(type(value) is float for value in plan.box)
    assert type(plan.appended_index) is int
    assert plan.disposition == oracle.PRIVILEGED_APPENDED


def test_absent_is_unchanged_canonical_bytes_with_privileged_absent_disposition():
    payload = b'{"boxes":[],"labels":[],"scores":[]}'
    plan = oracle.plan_oracle(
        payload, present=False, center_m=None, radius_m=None
    )
    assert plan.disposition == oracle.PRIVILEGED_ABSENT
    assert plan.disposition == "privileged_absent"
    assert plan.action_stdin == payload
    assert plan.box is None
    assert plan.appended_index is None

    prediction = _prediction(
        [[1.5, 2.25, 41.75, 52.5], [1.5, 2.25, 41.75, 52.5]],
        [7, 7],
        [0.75, 0.75],
    )
    original = _canonical(prediction)
    plan = oracle.plan_oracle(
        original, present=False, center_m=None, radius_m=None
    )
    assert plan.disposition == oracle.PRIVILEGED_ABSENT
    assert plan.action_stdin == original
    assert plan.box is None and plan.appended_index is None


def test_geometry_types_and_inconsistent_absence_are_errors_never_absence():
    payload = _canonical(EMPTY)
    valid_center = _world(0.031, -0.017, 1.7)
    for present in (0, 1, "true", None, np.bool_(True), 1.0):
        with pytest.raises(ValueError):
            oracle.plan_oracle(
                payload, present=present, center_m=None, radius_m=None
            )
    with pytest.raises(ValueError):
        oracle.plan_oracle(
            payload, present=False, center_m=valid_center, radius_m=None
        )
    with pytest.raises(ValueError):
        oracle.plan_oracle(
            payload, present=False, center_m=None, radius_m=0.08
        )
    with pytest.raises(ValueError):
        oracle.plan_oracle(
            payload, present=False, center_m=valid_center, radius_m=0.08
        )

    class FloatSubclass(float):
        pass

    class TupleSubclass(tuple):
        pass

    bad_centers = [
        None,
        list(valid_center),
        TupleSubclass(valid_center),
        valid_center[:2],
        valid_center + (0.0,),
        (0, 1.5, 2.0),
        (0.0, True, 2.0),
        (0.0, 1.5, 2.0, 3.0),
        (np.float64(0.0), 1.5, 2.0),
        (FloatSubclass(0.0), 1.5, 2.0),
        (math.nan, 1.0, 2.0),
        (0.0, math.inf, 2.0),
        (0.0, 1.0, -math.inf),
    ]
    for center_m in bad_centers:
        with pytest.raises(ValueError):
            oracle.plan_oracle(
                payload, present=True, center_m=center_m, radius_m=0.08
            )
    bad_radii = [
        None,
        1,
        True,
        np.float64(0.08),
        FloatSubclass(0.08),
        0.0,
        -0.0,
        -0.08,
        math.nan,
        math.inf,
    ]
    for radius_m in bad_radii:
        with pytest.raises(ValueError):
            oracle.plan_oracle(
                payload, present=True, center_m=valid_center, radius_m=radius_m
            )
    accepted = oracle.plan_oracle(
        payload,
        present=True,
        center_m=(-0.0, 0.0, 0.0),
        radius_m=0.1,
    )
    assert accepted.disposition == oracle.PRIVILEGED_APPENDED


def test_on_axis_half_extent_continuous_origin_and_canonical_append():
    z = 1.0
    r = 0.05
    plan = _plan(0.0, 0.0, z, r)
    half = FOCAL * r / math.sqrt(z * z - r * r)
    expected = (160.0 - half, 160.0 - half, 160.0 + half, 160.0 + half)
    _assert_box_close(plan.box, expected, rel=1e-13, abs_tol=1e-11)
    assert plan.disposition == "privileged_appended"
    assert plan.appended_index == 0
    assert plan.box[0] == plan.box[1]
    assert plan.box[2] == plan.box[3]
    assert plan.box[0] != math.floor(plan.box[0])
    parsed = _parse(plan.action_stdin)
    assert parsed["boxes"] == [list(plan.box)]
    assert parsed["labels"] == [37]
    assert parsed["scores"] == [0.2]
    assert b'"labels":[37]' in plan.action_stdin
    assert b'"scores":[0.2]' in plan.action_stdin
    assert b"0.200000" not in plan.action_stdin
    assert len(plan.action_stdin) < CAP


def test_off_axis_asymmetric_projection_and_vertical_sign():
    x = 0.137
    y = -0.083
    z = 1.31
    r = 0.074
    plan = _plan(x, y, z, r)
    expected = _direct_box(x, y, z, r)
    _assert_box_close(plan.box, expected)
    x1, y1, x2, y2 = plan.box
    assert (x1 + x2) / 2.0 != 160.0
    assert (y1 + y2) / 2.0 != 160.0
    assert x2 - 160.0 != 160.0 - x1
    assert y2 - 160.0 != 160.0 - y1
    assert (x1 + x2) / 2.0 > 160.0
    assert (y1 + y2) / 2.0 > 160.0
    assert y1 < y2

    above = _plan(x, -y, z, r)
    _assert_box_close(above.box, _direct_box(x, -y, z, r))
    assert (above.box[1] + above.box[3]) / 2.0 < 160.0
    _assert_box_close(
        above.box,
        (plan.box[0], 320.0 - plan.box[3], plan.box[2], 320.0 - plan.box[1]),
        rel=1e-11,
    )


def test_mirrored_camera_axis_displacements_and_tilted_public_basis():
    assert abs(FORWARD[1]) > 0.5 and abs(FORWARD[2]) > 0.1
    assert abs(UP[1]) > 0.1 and abs(UP[2]) > 0.5
    x, y, z, r = 0.153, 0.117, 1.27, 0.086
    base = _plan(x, y, z, r)
    expected = _direct_box(x, y, z, r)
    _assert_box_close(base.box, expected)
    assert (base.box[1] + base.box[3]) / 2.0 < 160.0

    mirror_x = _plan(-x, y, z, r)
    _assert_box_close(
        mirror_x.box,
        (320.0 - base.box[2], base.box[1], 320.0 - base.box[0], base.box[3]),
        rel=1e-11,
    )
    mirror_y = _plan(x, -y, z, r)
    _assert_box_close(
        mirror_y.box,
        (base.box[0], 320.0 - base.box[3], base.box[2], 320.0 - base.box[1]),
        rel=1e-11,
    )
    assert (mirror_y.box[1] + mirror_y.box[3]) / 2.0 > 160.0

    # Camera forward is tilted: 1 m along camera forward is on-axis, while 1 m
    # along world -z from the camera is far outside the vertical field of view.
    assert _world(0.0, 0.0, 1.0) != (
        CAMERA_POSITION_M[0],
        CAMERA_POSITION_M[1],
        CAMERA_POSITION_M[2] - 1.0,
    )
    naive_world_center = (
        CAMERA_POSITION_M[0],
        CAMERA_POSITION_M[1],
        CAMERA_POSITION_M[2] - 1.0,
    )
    with pytest.raises(ValueError):
        oracle.plan_oracle(
            _canonical(EMPTY),
            present=True,
            center_m=naive_world_center,
            radius_m=0.08,
        )


def test_depth_scale_invariance_and_large_common_scale_avoids_overflow():
    x, y, z, r = 0.127, -0.091, 1.43, 0.067
    base_center = _world(x, y, z)
    base = oracle.plan_oracle(
        _canonical(EMPTY),
        present=True,
        center_m=base_center,
        radius_m=r,
    )
    for factor in (2.0, 0.5):
        scaled_center = tuple(
            float(
                CAMERA_POSITION_M[i]
                + factor * (base_center[i] - CAMERA_POSITION_M[i])
            )
            for i in range(3)
        )
        scaled = oracle.plan_oracle(
            _canonical(EMPTY),
            present=True,
            center_m=scaled_center,
            radius_m=r * factor,
        )
        _assert_box_close(scaled.box, base.box, rel=1e-12, abs_tol=1e-10)

    # z=1e200, r=1e199 would overflow z*z in the unnormalized quadratic.
    huge_center = _world(0.0, 0.0, 1.0e200)
    huge = oracle.plan_oracle(
        _canonical(EMPTY),
        present=True,
        center_m=huge_center,
        radius_m=1.0e199,
    )
    half = FOCAL * 0.1 / math.sqrt(1.0 - 0.01)
    expected = (160.0 - half, 160.0 - half, 160.0 + half, 160.0 + half)
    _assert_box_close(huge.box, expected, rel=1e-12, abs_tol=1e-9)


def test_projection_is_not_the_naive_center_plus_radius_approximation():
    x, y, z, r = 0.031, -0.022, 1.0, 0.22
    plan = _plan(x, y, z, r)
    exact_expected = _direct_box(x, y, z, r)
    _assert_box_close(plan.box, exact_expected)
    center_u = 160.0 + FOCAL * x / z
    center_v = 160.0 - FOCAL * y / z
    half = FOCAL * r / z
    naive = (center_u - half, center_v - half, center_u + half, center_v + half)
    assert plan.box != naive
    for actual, approximated in zip(plan.box, naive):
        assert abs(actual - approximated) > 0.5
    exact_width = plan.box[2] - plan.box[0]
    naive_width = naive[2] - naive[0]
    assert exact_width > naive_width
    on_axis = _plan(0.0, 0.0, 1.0, 0.25)
    assert on_axis.box[2] - 160.0 > FOCAL * 0.25


def _plane_distance(x, y, z, m, *, vertical):
    if vertical:
        return (x - m * z) / math.sqrt(1.0 + m * m)
    return (y - m * z) / math.sqrt(1.0 + m * m)


def test_independent_off_axis_tangency_and_straddling_perturbations():
    x, y, z, r = 0.181, 0.123, 1.17, 0.088
    plan = _plan(x, y, z, r)
    left, top, right, bottom = plan.box
    m_x_low = (left - 160.0) / FOCAL
    m_x_high = (right - 160.0) / FOCAL
    m_y_high = (160.0 - top) / FOCAL
    m_y_low = (160.0 - bottom) / FOCAL
    assert m_x_low < x / z < m_x_high
    assert m_y_low < y / z < m_y_high

    signed_planes = (
        (_plane_distance(x, y, z, m_x_low, vertical=True), 1.0),
        (_plane_distance(x, y, z, m_x_high, vertical=True), -1.0),
        (_plane_distance(x, y, z, m_y_high, vertical=False), -1.0),
        (_plane_distance(x, y, z, m_y_low, vertical=False), 1.0),
    )
    for signed, expected_sign in signed_planes:
        assert math.copysign(1.0, signed) == expected_sign
        assert math.isclose(abs(signed), r, rel_tol=1e-12, abs_tol=1e-14)

    epsilon_px = 0.01
    # Each edge plane keeps its inward/outward signed side; inward cuts the
    # sphere and outward misses it, including vertical sign reversal.
    for inward_edge, outward_edge, expected_slope_sign, vertical in (
        (left + epsilon_px, left - epsilon_px, 1.0, True),
        (right - epsilon_px, right + epsilon_px, -1.0, True),
        (top + epsilon_px, top - epsilon_px, -1.0, False),
        (bottom - epsilon_px, bottom + epsilon_px, 1.0, False),
    ):
        if vertical:
            m_in = (inward_edge - 160.0) / FOCAL
            m_out = (outward_edge - 160.0) / FOCAL
            d_in = _plane_distance(x, y, z, m_in, vertical=True)
            d_out = _plane_distance(x, y, z, m_out, vertical=True)
        else:
            m_in = (160.0 - inward_edge) / FOCAL
            m_out = (160.0 - outward_edge) / FOCAL
            d_in = _plane_distance(x, y, z, m_in, vertical=False)
            d_out = _plane_distance(x, y, z, m_out, vertical=False)
        assert math.copysign(1.0, d_in) == expected_slope_sign
        assert math.copysign(1.0, d_out) == expected_slope_sign
        assert abs(d_in) < r - 1e-9
        assert abs(d_out) > r + 1e-9


def test_behind_inside_and_crossing_camera_errors():
    payload = _canonical(EMPTY)
    cases = [
        (_world(0.0, 0.0, -1.0), 0.1),
        (_world(0.0, 0.0, 0.0), 0.1),
        (_world(0.0, 0.0, 0.05), 0.1),
        (_world(0.0, 0.0, 1.0), 1.0000001),
        (_world(0.05, -0.02, 0.2), 0.5),
        (tuple(float(value) for value in CAMERA_POSITION_M), 1.0),
    ]
    for center_m, radius_m in cases:
        with pytest.raises(ValueError):
            oracle.plan_oracle(
                payload,
                present=True,
                center_m=center_m,
                radius_m=radius_m,
            )


def test_nonfinite_overflow_and_unrepresentable_projection_errors():
    payload = _canonical(EMPTY)
    with pytest.raises(ValueError):
        oracle.plan_oracle(
            payload,
            present=True,
            center_m=_world(1.0e308, 0.0, 1.0),
            radius_m=0.1,
        )
    with pytest.raises(ValueError):
        oracle.plan_oracle(
            payload,
            present=True,
            center_m=_world(0.0, 0.0, 1.0),
            radius_m=1.0e-20,
        )
    with pytest.raises(ValueError):
        oracle.plan_oracle(
            payload,
            present=True,
            center_m=_world(0.0, 0.0, 1.0e200),
            radius_m=1.0,
        )
    # A finite failure is never reported as absence.
    with pytest.raises(ValueError):
        oracle.plan_oracle(
            payload,
            present=False,
            center_m=_world(1.0e308, 0.0, 1.0),
            radius_m=0.1,
        )


def test_out_of_frame_silhouettes_raise_without_clipping_or_nudging():
    for x, y, z, r in (
        (0.62, 0.0, 1.0, 0.1),
        (-0.62, 0.0, 1.0, 0.1),
        (0.0, 0.73, 1.0, 0.1),
        (0.0, -0.73, 1.0, 0.1),
    ):
        expected = _direct_box(x, y, z, r)
        out_of_frame = (
            expected[0] < 0.0
            or expected[1] < 0.0
            or expected[2] > 320.0
            or expected[3] > 320.0
        )
        assert out_of_frame
        with pytest.raises(ValueError):
            _plan(x, y, z, r)


def test_valid_small_large_and_off_corridor_boxes_always_append_once():
    small = _plan(0.21, -0.13, 4.3, 0.018)
    assert small.box[2] - small.box[0] < 40.0
    assert small.box[3] - small.box[1] < 40.0
    _parse(small.action_stdin)
    assert small.appended_index == 0

    large = _plan(0.047, -0.039, 1.0, 0.15)
    assert large.box[2] - large.box[0] > 100.0
    assert large.box[3] - large.box[1] > 100.0
    parsed_large = _parse(large.action_stdin)
    assert parsed_large["labels"] == [37]
    assert parsed_large["scores"] == [0.2]

    # Existing overlapping duplicate/high-score native box does not block append.
    original = _prediction(
        [list(large.box), list(large.box)],
        [1, 37],
        [0.99, 0.85],
    )
    plan = oracle.plan_oracle(
        _canonical(original),
        present=True,
        center_m=_world(0.047, -0.039, 1.0),
        radius_m=0.15,
    )
    assert plan.box == large.box
    assert plan.appended_index == 2
    parsed = _parse(plan.action_stdin)
    assert parsed["boxes"] == [list(large.box), list(large.box), list(large.box)]
    assert parsed["labels"] == [1, 37, 37]
    assert parsed["scores"] == [0.99, 0.85, 0.2]


def test_original_validation_canonical_signed_zero_and_duplicate_preservation():
    bad_payloads = [
        "",
        "not bytes",
        bytearray(_canonical(EMPTY)),
        memoryview(_canonical(EMPTY)),
        b'{"boxes": [], "labels": [], "scores": []}',
        b'{"boxes":[],"labels":[],"scores":[]}\n',
        b'{"scores":[],"labels":[],"boxes":[]}',
        b'{"boxes":[],"boxes":[],"labels":[],"scores":[]}',
        b'{"boxes":[],"labels":[],"scores":[],"extra":[]}',
        b'{"boxes":[],"labels":[]}',
        b'{"boxes":[],"labels":[],"scores":[]} trailing',
        b'{"boxes":[NaN],"labels":[1],"scores":[0.5]}',
        b"\xff\xfe",
        _canonical(_prediction([[0.0, 0.0, 10.0, 10.0]], [0], [0.5])),
        _canonical(_prediction([[0.0, 0.0, 10.0, 10.0]], [12], [0.5])),
        _canonical(_prediction([[0.0, 0.0, 10.0, 10.0]], [1], [1.5])),
        _canonical(_prediction([[-1.0, 0.0, 10.0, 10.0]], [1], [0.5])),
        _canonical(_prediction([[0.0, 0.0, 0.0, 10.0]], [1], [0.5])),
        _canonical(_prediction([[0.0, 0.0, 1.0e-320, 1.0e-320]], [1], [0.5])),
    ]
    for payload in bad_payloads:
        with pytest.raises(ValueError):
            oracle.plan_oracle(
                payload, present=False, center_m=None, radius_m=None
            )
        with pytest.raises(ValueError):
            oracle.plan_oracle(
                payload,
                present=True,
                center_m=_world(0.0, 0.0, 1.5),
                radius_m=0.05,
            )

    prediction = _prediction(
        [
            [-0.0, -0.0, 44.25, 51.5],
            [12.0, 12.0, 52.0, 52.0],
            [12.0, 12.0, 52.0, 52.0],
        ],
        [1, 5, 5],
        [-0.0, 0.5, 0.5],
    )
    original = _canonical(prediction)
    assert b"-0.0" in original
    plan = oracle.plan_oracle(
        original,
        present=True,
        center_m=_world(0.013, -0.011, 1.9),
        radius_m=0.05,
    )
    assert plan.appended_index == 3
    parsed = _parse(plan.action_stdin)
    assert len(parsed["boxes"]) == 4
    assert parsed["boxes"][:3] == prediction["boxes"]
    assert parsed["labels"] == [1, 5, 5, 37]
    assert parsed["scores"] == [-0.0, 0.5, 0.5, 0.2]
    assert math.copysign(1.0, parsed["boxes"][0][0]) == -1.0
    assert math.copysign(1.0, parsed["boxes"][0][1]) == -1.0
    assert math.copysign(1.0, parsed["scores"][0]) == -1.0
    assert parsed["boxes"][3] == list(plan.box)
    assert b"-0.0" in plan.action_stdin

    # Absent arm returns exact signed-zero canonical bytes unchanged.
    absent = oracle.plan_oracle(
        original, present=False, center_m=None, radius_m=None
    )
    assert absent.action_stdin == original


def test_one_mib_cap_exact_fit_and_no_truncation():
    box_plan = _plan(0.0, 0.0, 4.0, 0.02)
    box_text = json.dumps(list(box_plan.box), separators=(",", ":"))
    sample_prediction = _prediction(
        [[1.0, 1.0, 2.0, 2.0]], [1], [0.5]
    )
    sample_bytes = _canonical(sample_prediction)
    per_entry = len(
        _canonical(
            _prediction(
                [[1.0, 1.0, 2.0, 2.0], [1.0, 1.0, 2.0, 2.0]],
                [1, 1],
                [0.5, 0.5],
            )
        )
    ) - len(sample_bytes)
    base_len = len(sample_bytes) - per_entry
    append_extra = len(box_text) + len("37") + len("0.2") + 3
    count = (CAP - base_len - append_extra) // per_entry
    assert count > 1
    base_appended_len = base_len + count * per_entry + append_extra
    deficit = CAP - base_appended_len
    assert 0 <= deficit <= per_entry
    assert deficit <= count

    def build_payload(k, long_labels):
        return _canonical(
            _prediction(
                [[1.0, 1.0, 2.0, 2.0]] * k,
                [10] * long_labels + [1] * (k - long_labels),
                [0.5] * k,
            )
        )

    exact_original = build_payload(count, deficit)
    assert len(exact_original) + append_extra == CAP
    center = _world(0.0, 0.0, 4.0)
    fitted = oracle.plan_oracle(
        exact_original,
        present=True,
        center_m=center,
        radius_m=0.02,
    )
    assert len(fitted.action_stdin) == CAP
    parsed = json.loads(fitted.action_stdin.decode("utf-8"))
    assert len(parsed["boxes"]) == count + 1
    assert fitted.appended_index == count
    assert parsed["boxes"][-1] == list(fitted.box)
    assert parsed["labels"][-1] == 37
    assert parsed["scores"][-1] == 0.2
    assert len(fitted.box) == 4

    # One more byte in the appended payload fails; no truncation is returned.
    over_original = build_payload(count, deficit + 1)
    assert len(over_original) + append_extra == CAP + 1
    with pytest.raises(ValueError):
        oracle.plan_oracle(
            over_original,
            present=True,
            center_m=center,
            radius_m=0.02,
        )
    # Oversized original fails the input bound even for the absent arm.
    oversized_input = build_payload(count + 10, 0)
    assert len(oversized_input) > CAP
    with pytest.raises(ValueError):
        oracle.plan_oracle(
            oversized_input, present=False, center_m=None, radius_m=None
        )


def test_no_metadata_and_no_contact_with_decision_or_edit_or_worker_path(monkeypatch):
    calls = []

    def forbidden(name):
        def fail(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"forbidden call to {name}")

        return fail

    monkeypatch.setattr(controller, "decide", forbidden("decide"))
    monkeypatch.setattr(detector_module, "detect", forbidden("detect"))
    monkeypatch.setattr(edits, "plan_edits", forbidden("plan_edits"))
    monkeypatch.setattr(
        pilot_module, "_run_action_worker", forbidden("_run_action_worker")
    )
    prediction = _prediction([[5.0, 6.0, 45.0, 46.0]], [1], [0.4])
    original = _canonical(prediction)
    present_plan = oracle.plan_oracle(
        original,
        present=True,
        center_m=_world(0.014, 0.021, 1.62),
        radius_m=0.061,
    )
    absent_plan = oracle.plan_oracle(
        original, present=False, center_m=None, radius_m=None
    )
    assert calls == []
    assert absent_plan.action_stdin == original
    parsed = _parse(present_plan.action_stdin)
    assert set(parsed) == {"boxes", "labels", "scores"}
    raw_text = present_plan.action_stdin.decode("utf-8")
    for forbidden_token in (
        "center",
        "radius",
        "present",
        "camera",
        "route",
        "decision",
        "seed",
        "case",
    ):
        assert forbidden_token not in raw_text
    assert parsed["boxes"][:1] == prediction["boxes"]
    assert parsed["labels"] == [1, 37]
    assert parsed["scores"] == [0.4, 0.2]
    assert present_plan.appended_index == 1
    assert not hasattr(oracle, "decide")
    assert not hasattr(oracle, "detect")
    assert not hasattr(oracle, "plan_edits")


def test_determinism_fresh_results_and_no_input_mutation():
    center = _world(0.077, -0.052, 1.34)
    payload = _canonical(_prediction([[8.0, 9.0, 48.0, 49.0]], [3], [0.3]))
    original_center = tuple(center)
    first = oracle.plan_oracle(
        payload, present=True, center_m=center, radius_m=0.071
    )
    second = oracle.plan_oracle(
        payload, present=True, center_m=center, radius_m=0.071
    )
    assert center == original_center
    assert first == second
    assert first is not second
    assert first.box == second.box
    assert first.action_stdin == second.action_stdin
    assert type(first.box) is tuple
