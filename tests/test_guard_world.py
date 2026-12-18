"""Focused contract, geometry, warning and calibration tests for PRISM-TASK-0037."""

from __future__ import annotations

import dataclasses
import math
import warnings
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from prism import guard_world as guard_world_module
from prism import world as world_module
from prism.guard_world import GuardCase, GuardWorld, cases
from prism.observation import FOVY_DEG, Observation
from prism.scenario import Scenario
from research.phase0 import camera_probe

_THRESHOLD = 1e-6
_TARGET_MARKERS = (
    ("red", (0.05, 0.04, 0.30), (1.0, 0.0, 0.0)),
    ("green", (-0.055, -0.025, 0.30), (0.0, 1.0, 0.0)),
    ("blue", (-0.07, 0.045, 0.36), (0.0, 0.0, 1.0)),
    ("yellow", (0.07, -0.04, 0.36), (1.0, 1.0, 0.0)),
    ("magenta", (0.03, -0.055, 0.42), (1.0, 0.0, 1.0)),
    ("cyan", (-0.04, 0.05, 0.42), (0.0, 1.0, 1.0)),
)


def _expected_records() -> list[tuple[int, str, tuple[int, int, int] | None, tuple[int, int, int]]]:
    rows = []
    for layout, sign in ((5101, -1), (5102, 1)):
        for condition, screen_x in (
            ("on_clear", 340),
            ("on_partial", 155),
            ("absent_clear", 340),
            ("absent_partial", 155),
            ("off_clear", 340),
            ("on_full", 25),
            ("absent_full", 25),
        ):
            if condition.startswith("absent_"):
                obstacle = None
            else:
                obstacle = (
                    sign * 35,
                    sign * 140 if condition == "off_clear" else 0,
                    65,
                )
            rows.append((layout, condition, obstacle, (sign * screen_x, -240, 120)))
    return rows


def _view_camera(view: str) -> tuple[tuple[float, float, float], tuple[float, ...]]:
    center = np.array((-0.38 if view == "left" else 0.38, -0.60, 0.60), dtype=np.float64)
    back = center - np.array((0.0, 0.0, 0.065), dtype=np.float64)
    back /= np.linalg.norm(back)
    right = np.cross(np.array((0.0, 0.0, 1.0), dtype=np.float64), back)
    right /= np.linalg.norm(right)
    basis = np.stack((right, np.cross(back, right), back))
    return (
        (float(center[0]), float(center[1]), float(center[2])),
        tuple(float(value) for value in basis[:2].ravel()),
    )


def _view_basis(camera: tuple[tuple[float, float, float], tuple[float, ...]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    position = np.asarray(camera[0], dtype=np.float64)
    xy = np.asarray(camera[1], dtype=np.float64)
    x_axis = xy[:3] / np.linalg.norm(xy[:3])
    y_axis = xy[3:] / np.linalg.norm(xy[3:])
    z_axis = np.cross(x_axis, y_axis)
    return position, x_axis, y_axis, z_axis


def _project_view(
    camera: tuple[tuple[float, float, float], tuple[float, ...]],
    point: tuple[float, float, float],
) -> tuple[float, float, float]:
    position, x_axis, y_axis, z_axis = _view_basis(camera)
    delta = np.asarray(point, dtype=np.float64) - position
    x_cam = float(delta @ x_axis)
    y_cam = float(delta @ y_axis)
    depth = float(delta @ (-z_axis))
    focal = 160.0 / math.tan(math.radians(FOVY_DEG) / 2.0)
    return 159.5 + focal * x_cam / depth, 159.5 - focal * y_cam / depth, depth


def _marker_world_points(
    camera: tuple[tuple[float, float, float], tuple[float, ...]]
) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    position, x_axis, y_axis, z_axis = _view_basis(camera)
    points = []
    for _name, (x_cam, y_cam, depth), rgba in _TARGET_MARKERS:
        point = position + x_cam * x_axis + y_cam * y_axis - depth * z_axis
        points.append((tuple(float(v) for v in point), rgba))
    return points


def _inject_markers(monkeypatch: pytest.MonkeyPatch, points: list[tuple[tuple[float, float, float], tuple[float, float, float]]]) -> None:
    real_scenario_xml = world_module._scenario_xml

    def marked_xml(scenario: object, *, with_screen: bool = True) -> str:
        xml = real_scenario_xml(scenario, with_screen=with_screen)  # type: ignore[arg-type]
        if not with_screen:
            return xml
        root = ET.fromstring(xml)
        worldbody = root.find("worldbody")
        assert worldbody is not None
        for index, (point, rgba) in enumerate(points):
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": f"fiducial_{index}",
                    "type": "sphere",
                    "pos": " ".join(repr(float(v)) for v in point),
                    "size": "0.004",
                    "rgba": f"{rgba[0]!r} {rgba[1]!r} {rgba[2]!r} 1.0",
                    "contype": "0",
                    "conaffinity": "0",
                },
            )
        return ET.tostring(root, encoding="unicode")

    monkeypatch.setattr(world_module, "_scenario_xml", marked_xml)


def _fiducial_errors(
    rgb: np.ndarray, camera: tuple[tuple[float, float, float], tuple[float, ...]]
) -> list[tuple[str, float | None, float | None, float | None]]:
    prototypes = np.asarray([rgba for _name, _offset, rgba in _TARGET_MARKERS], dtype=np.int16) * 255
    pixels = rgb.astype(np.int16)
    distances = np.max(np.abs(pixels[None, :, :, :] - prototypes[:, None, None, :]), axis=-1)
    nearest = np.argmin(distances, axis=0)
    nearest_distance = np.min(distances, axis=0)
    points = _marker_world_points(camera)
    rows = []
    for index, (name, _offset, _rgba) in enumerate(_TARGET_MARKERS):
        mask = (nearest == index) & (nearest_distance <= 64)
        expected_u, expected_v, _depth = _project_view(camera, points[index][0])
        if not np.any(mask):
            rows.append((name, None, None, None))
            continue
        ys, xs = np.nonzero(mask)
        centroid_u = float(xs.mean())
        centroid_v = float(ys.mean())
        error = math.hypot(centroid_u - expected_u, centroid_v - expected_v)
        rows.append((name, centroid_u, centroid_v, error))
    return rows


# --- Records, exact layouts and immutability ---

def test_cases_exact_protocol_order_types_and_frozen() -> None:
    records = cases()
    assert type(records) is tuple and len(records) == 14
    expected = _expected_records()
    for record, row in zip(records, expected, strict=True):
        assert type(record) is GuardCase
        assert (record.layout, record.condition, record.obstacle_mm, record.screen_mm) == row
        assert type(record.layout) is int and type(record.condition) is str
        assert type(record.screen_mm) is tuple
        assert all(type(value) is int for value in record.screen_mm)
        if record.obstacle_mm is not None:
            assert type(record.obstacle_mm) is tuple
            assert all(type(value) is int for value in record.obstacle_mm)
        with pytest.raises(dataclasses.FrozenInstanceError):
            record.layout = 5102  # type: ignore[misc]
        with pytest.raises(dataclasses.FrozenInstanceError):
            record.screen_mm = (0, 0, 0)  # type: ignore[misc]
        with pytest.raises((AttributeError, TypeError)):
            record.extra = 1  # type: ignore[attr-defined]
        assert not hasattr(record, "extra")
    assert cases() == records
    assert len({record for record in records}) == 14


@pytest.mark.parametrize(
    ("layout", "condition", "obstacle_mm", "screen_mm", "exc"),
    [
        (True, "on_clear", (-35, 0, 65), (-340, -240, 120), TypeError),
        ("5101", "on_clear", (-35, 0, 65), (-340, -240, 120), TypeError),
        (5101.0, "on_clear", (-35, 0, 65), (-340, -240, 120), TypeError),
        (5103, "on_clear", None, (0, -240, 120), ValueError),
        (5101, 7, (-35, 0, 65), (-340, -240, 120), TypeError),
        (5101, "on_unknown", (-35, 0, 65), (-340, -240, 120), ValueError),
        (5101, "on_clear", [-35, 0, 65], (-340, -240, 120), TypeError),
        (5101, "on_clear", (-35, 0), (-340, -240, 120), ValueError),
        (5101, "on_clear", (-35, 0.0, 65), (-340, -240, 120), TypeError),
        (5101, "on_clear", (-35, True, 65), (-340, -240, 120), TypeError),
        (5101, "on_clear", (-36, 0, 65), (-340, -240, 120), ValueError),
        (5101, "on_clear", None, (-340, -240, 120), ValueError),
        (5101, "absent_clear", (-35, 0, 65), (-340, -240, 120), ValueError),
        (5101, "on_clear", (-35, 0, 65), [-340, -240, 120], TypeError),
        (5101, "on_clear", (-35, 0, 65), (-340, -240), ValueError),
        (5101, "on_clear", (-35, 0, 65), (-340, -240.0, 120), TypeError),
        (5101, "on_clear", (-35, 0, 65), (-341, -240, 120), ValueError),
        (5102, "off_clear", (35, -140, 65), (340, -240, 120), ValueError),
    ],
)
def test_guard_case_rejects_malformed_or_arbitrary_geometry(
    layout: object,
    condition: object,
    obstacle_mm: object,
    screen_mm: object,
    exc: type[Exception],
) -> None:
    with pytest.raises(exc):
        GuardCase(layout, condition, obstacle_mm, screen_mm)  # type: ignore[arg-type]


def test_replace_cannot_forge_geometry() -> None:
    record = cases()[0]
    with pytest.raises(ValueError):
        dataclasses.replace(record, obstacle_mm=(-34, 0, 65))
    with pytest.raises(ValueError):
        dataclasses.replace(record, screen_mm=(-339, -240, 120))
    with pytest.raises(ValueError):
        dataclasses.replace(record, condition="absent_clear")
    with pytest.raises(ValueError):
        dataclasses.replace(record, layout=5102)


# --- Constructor, XML, mask evidence and immutability ---

def test_guard_world_rejects_non_exact_and_forged_cases_before_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called: list[object] = []

    def fail(*args: object, **kwargs: object) -> None:
        called.append(args)
        raise AssertionError("geometry build reached before case rejection")

    monkeypatch.setattr(world_module, "_scenario_xml", fail)
    for bad in (
        None,
        "5101/on_clear",
        (5101, "on_clear"),
        {"layout": 5101, "condition": "on_clear"},
        Scenario(3001, "on_clear"),
        object(),
    ):
        with pytest.raises(TypeError, match="GuardCase"):
            GuardWorld(bad)  # type: ignore[arg-type]
    forged = object.__new__(GuardCase)
    object.__setattr__(forged, "layout", 5101)
    object.__setattr__(forged, "condition", "on_clear")
    object.__setattr__(forged, "obstacle_mm", (-34, 0, 65))
    object.__setattr__(forged, "screen_mm", (-340, -240, 120))
    with pytest.raises(ValueError):
        GuardWorld(forged)
    with pytest.raises(TypeError):
        GuardWorld(cases()[0], xml="<mujoco/>")  # type: ignore[call-arg]
    assert called == []


def test_guard_world_xml_binding_mask_evidence_and_immutability() -> None:
    record = cases()[0]
    world = GuardWorld(record)
    assert world.scenario is record
    root = ET.fromstring(world.xml)
    obstacle = root.find("./worldbody/geom[@name='obstacle']")
    screen = root.find("./worldbody/geom[@name='screen']")
    assert obstacle is not None and obstacle.get("pos") == "-0.035 0.0 0.065"
    assert screen is not None and screen.get("pos") == "-0.34 -0.24 0.12"
    for name, value in (
        ("scenario", cases()[1]),
        ("xml", "<mujoco/>"),
        ("_scenario", cases()[1]),
        ("_xml", "<mujoco/>"),
    ):
        with pytest.raises(AttributeError, match="immutable"):
            setattr(world, name, value)
    assert world.scenario is record and world.xml == ET.tostring(root, encoding="unicode")
    mask = world._private_mask_evidence()
    assert mask["target_pixels"] > 0 and mask["fraction"] >= 0.99
    assert mask["mask"].shape == (320, 320)
    world.reset()
    assert world.scenario is record and world._private_mask_evidence()["fraction"] >= 0.99

    absent = next(record for record in cases() if record.layout == 5102 and record.condition == "absent_full")
    absent_world = GuardWorld(absent)
    absent_mask = absent_world._private_mask_evidence()
    assert absent_mask["target_pixels"] == 0 and absent_mask["fraction"] is None
    assert absent_mask["reference_pixels"] is None
    root = ET.fromstring(absent_world.xml)
    assert root.find("./worldbody/geom[@name='obstacle']") is None
    screen = root.find("./worldbody/geom[@name='screen']")
    assert screen is not None and screen.get("pos") == "0.025 -0.24 0.12"


# --- View and camera validation ---

def test_malformed_views_and_cameras_rejected_before_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = GuardWorld(cases()[0])
    left = _view_camera("left")
    right = _view_camera("right")
    real_build = camera_probe._build_forwarded
    called: list[object] = []

    def fail_build(*args: object, **kwargs: object) -> None:
        called.append(args)
        raise AssertionError("view build reached before input rejection")

    monkeypatch.setattr(camera_probe, "_build_forwarded", fail_build)
    bad_views: tuple[object, ...] = (None, 1, "base", "Left", "up", "", np.str_("left"))
    for bad_view in bad_views:
        with pytest.raises((TypeError, ValueError)):
            world.observe_view(bad_view, left)  # type: ignore[arg-type]

    bad_cameras: tuple[object, ...] = (
        None,
        [left[0], left[1]],
        (left[0],),
        (left[0], left[1], left[1]),
        (list(left[0]), left[1]),
        ((left[0][0], left[0][1]), left[1]),
        ((int(left[0][0]), left[0][1], left[0][2]), left[1]),
        ((left[0][0], left[0][1], left[0][2]), list(left[1])),
        ((left[0][0], left[0][1], left[0][2]), left[1] + (0.0,)),
        ((np.float64(left[0][0]), left[0][1], left[0][2]), left[1]),
    )
    for bad_camera in bad_cameras:
        with pytest.raises((TypeError, ValueError)):
            world.observe_view("left", bad_camera)
    for bad_pose in (
        ((left[0][0] + 1e-9, left[0][1], left[0][2]), left[1]),
        ((left[0][0], left[0][1] + 1e-9, left[0][2]), left[1]),
        ((left[0][0], left[0][1], left[0][2] + 1e-9), left[1]),
        (left[0], (left[1][0] + 1e-9, *left[1][1:])),
        (left[0], (left[1][0], left[1][1], left[1][2], left[1][3], left[1][4], left[1][5] - 1e-9)),
        right,
        ((float("nan"), left[0][1], left[0][2]), left[1]),
        ((left[0][0], float("inf"), left[0][2]), left[1]),
        (left[0], (float("nan"), *left[1][1:])),
        ((0.0, 0.0, 0.0), left[1]),
    ):
        with pytest.raises((TypeError, ValueError)):
            world.observe_view("left", bad_pose)
    with pytest.raises((TypeError, ValueError)):
        world.observe_view("right", left)
    assert called == []
    monkeypatch.setattr(camera_probe, "_build_forwarded", real_build)
    observation = world.observe_view("left", left)
    assert type(observation) is Observation and len(observation.pixels) == 320 * 320 * 3


# --- Deterministic rendering, unchanged physics, post-motion blocking ---

def test_base_and_side_rendering_deterministic_reset_and_no_side_effects() -> None:
    record = cases()[0]
    world = GuardWorld(record)
    base = world.observe()
    left = world.observe_view("left", _view_camera("left"))
    right = world.observe_view("right", _view_camera("right"))
    for observation in (base, left, right):
        assert type(observation) is Observation
        assert type(observation.pixels) is bytes and len(observation.pixels) == 320 * 320 * 3
        rgb = observation.rgb()
        assert type(rgb) is np.ndarray and rgb.dtype == np.uint8 and rgb.shape == (320, 320, 3)
        assert int(np.ptp(rgb)) > 0
        for forbidden in ("scenario", "mask", "segmentation", "world", "xml", "model", "data"):
            assert not hasattr(observation, forbidden)
    assert base.to_bytes() != left.to_bytes()
    assert base.to_bytes() != right.to_bytes()
    assert left.to_bytes() != right.to_bytes()
    assert world.observe() == base
    assert world.observe_view("left", _view_camera("left")) == left
    assert world.observe_view("right", _view_camera("right")) == right
    assert world.xml == GuardWorld(record).xml
    world.reset()
    assert world.observe() == base
    assert world.observe_view("left", _view_camera("left")) == left
    assert world.observe_view("right", _view_camera("right")) == right

    other = GuardWorld(cases()[5])
    assert other.observe().to_bytes() != base.to_bytes()
    assert other.observe_view("left", _view_camera("left")).to_bytes() != left.to_bytes()


def test_side_view_does_not_change_base_or_physics_trace() -> None:
    record = cases()[0]
    observed = GuardWorld(record)
    observed.observe()
    observed.observe_view("left", _view_camera("left"))
    observed.observe_view("right", _view_camera("right"))
    trace_after_views = observed.execute(go=True)
    fresh = GuardWorld(record).execute(go=True)
    assert len(trace_after_views.x_m) == 1501 and len(trace_after_views.normal_n) == 1500
    assert max(abs(a - b) for a, b in zip(trace_after_views.x_m, fresh.x_m, strict=True)) <= 1e-12
    assert max(abs(a - b) for a, b in zip(trace_after_views.normal_n, fresh.normal_n, strict=True)) <= 1e-12
    assert trace_after_views.other_contacts == fresh.other_contacts == ()
    assert max(trace_after_views.normal_n) > _THRESHOLD


def test_post_motion_and_failed_state_block_views_until_reset() -> None:
    world = GuardWorld(cases()[0])
    base = world.observe()
    left = world.observe_view("left", _view_camera("left"))
    with pytest.raises((TypeError, ValueError)):
        world.observe_view("bad", _view_camera("left"))
    assert world.observe_view("left", _view_camera("left")) == left
    trace = world.execute(go=False)
    assert max(abs(x - (-0.22)) for x in trace.x_m) <= 1e-9
    assert max(trace.normal_n) == 0.0
    with pytest.raises(RuntimeError):
        world.observe_view("left", _view_camera("left"))
    with pytest.raises(RuntimeError):
        world.observe_view("right", _view_camera("right"))
    with pytest.raises(RuntimeError):
        world.observe()
    world.reset()
    assert world.observe() == base
    assert world.observe_view("left", _view_camera("left")) == left


@pytest.mark.parametrize("failure", ["python_warning", "native_warning", "exception"])
def test_view_render_failure_rejected_invalidated_and_reset_recovers(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    world = GuardWorld(cases()[0])
    real_render = camera_probe._render_rgb_and_seg
    calls = 0

    def broken_render(model: object, data: object, *, with_backend: bool = False) -> object:
        nonlocal calls
        calls += 1
        if failure == "exception":
            raise RuntimeError("synthetic view render failure")
        result = real_render(model, data, with_backend=with_backend)
        if failure == "python_warning":
            warnings.warn("synthetic view warning", UserWarning, stacklevel=2)
        else:
            data.warning.number[3] += 1  # type: ignore[attr-defined]
        return result

    monkeypatch.setattr(camera_probe, "_render_rgb_and_seg", broken_render)
    with pytest.raises(RuntimeError):
        world.observe_view("left", _view_camera("left"))
    assert calls == 1
    with pytest.raises(RuntimeError):
        world.observe()
    with pytest.raises(RuntimeError):
        world.observe_view("right", _view_camera("right"))
    assert calls == 1
    monkeypatch.setattr(camera_probe, "_render_rgb_and_seg", real_render)
    world.reset()
    observation = world.observe_view("left", _view_camera("left"))
    assert type(observation) is Observation and len(observation.pixels) == 320 * 320 * 3


# --- Side-view calibration control ---

@pytest.mark.parametrize("view", ["left", "right"])
def test_side_view_calibration_and_orientation_from_actual_render(
    monkeypatch: pytest.MonkeyPatch,
    view: str,
) -> None:
    camera = _view_camera(view)
    _inject_markers(monkeypatch, _marker_world_points(camera))
    observation = GuardWorld(cases()[0]).observe_view(view, camera)
    rgb = observation.rgb()
    rows = _fiducial_errors(rgb, camera)
    for name, centroid_u, centroid_v, error in rows:
        assert centroid_u is not None and centroid_v is not None, name
        assert error is not None and error <= 2.0, (name, error)
    centroids = {name: (u, v) for name, u, v, _error in rows}
    assert centroids["red"][0] > centroids["green"][0]
    assert centroids["cyan"][1] < centroids["magenta"][1]
    # Horizontal and vertical flips must fail the same projection check.
    for flipped in (rgb[:, ::-1], rgb[::-1, :]):
        flipped_rows = _fiducial_errors(flipped, camera)
        assert any(error is None or error > 2.0 for _name, _u, _v, error in flipped_rows)
