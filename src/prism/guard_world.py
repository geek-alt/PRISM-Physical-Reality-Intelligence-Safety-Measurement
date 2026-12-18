"""PRISM-TASK-0037: private Guard development worlds and calibrated alternate views.

Private simulator fixture for the G0 development protocol. Records, layout data, masks and
alternate-view calibration stay on the WORLD side; observations contain RGB bytes only.
"""

from __future__ import annotations

import math
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from prism import world as _world
from prism.observation import FOVY_DEG, Observation
from research.phase0 import camera_probe

__all__ = ("GuardCase", "GuardWorld", "cases")

_LAYOUT_SIGN = {5101: -1, 5102: 1}
_CONDITIONS = (
    "on_clear",
    "on_partial",
    "absent_clear",
    "absent_partial",
    "off_clear",
    "on_full",
    "absent_full",
)
_SCREEN_Y_MM = -240
_SCREEN_Z_MM = 120
_TARGET_X_MM = 35
_TARGET_Z_MM = 65
_OFF_ROUTE_Y_MM = 140

_VIEWS = ("left", "right")
_VIEW_POSITIONS = {
    "left": (-0.38, -0.60, 0.60),
    "right": (0.38, -0.60, 0.60),
}
_VIEW_TARGET_M = (0.0, 0.0, 0.065)
_WORLD_UP = (0.0, 0.0, 1.0)
_LOOKAT_ATOL = 1e-10


def _derive(
    layout: int, condition: str
) -> tuple[tuple[int, int, int] | None, tuple[int, int, int]]:
    sign = _LAYOUT_SIGN[layout]
    if condition.startswith("absent_"):
        obstacle_mm = None
    else:
        y_mm = sign * _OFF_ROUTE_Y_MM if condition == "off_clear" else 0
        obstacle_mm = (sign * _TARGET_X_MM, y_mm, _TARGET_Z_MM)
    if condition.endswith("_clear"):
        screen_x_mm = 340
    elif condition.endswith("_partial"):
        screen_x_mm = 155
    elif condition.endswith("_full"):
        screen_x_mm = 25
    else:  # pragma: no cover - guarded by condition validation
        raise ValueError(f"unsupported condition: {condition!r}")
    screen_mm = (sign * screen_x_mm, _SCREEN_Y_MM, _SCREEN_Z_MM)
    return obstacle_mm, screen_mm


def _validate_fields(
    layout: object,
    condition: object,
    obstacle_mm: object,
    screen_mm: object,
) -> None:
    if type(layout) is not int:
        raise TypeError(f"layout must be a built-in int; got {type(layout).__name__}")
    if layout not in _LAYOUT_SIGN:
        raise ValueError(f"layout must be one of {tuple(_LAYOUT_SIGN)}; got {layout!r}")
    if type(condition) is not str:
        raise TypeError(f"condition must be a built-in str; got {type(condition).__name__}")
    if condition not in _CONDITIONS:
        raise ValueError(f"condition must be one of {_CONDITIONS}; got {condition!r}")
    if obstacle_mm is not None:
        if type(obstacle_mm) is not tuple:
            raise TypeError("obstacle_mm must be a built-in tuple of ints or None")
        if len(obstacle_mm) != 3:
            raise ValueError("obstacle_mm must have 3 entries")
        if any(type(item) is not int for item in obstacle_mm):
            raise TypeError("obstacle_mm entries must be built-in ints")
    if type(screen_mm) is not tuple:
        raise TypeError("screen_mm must be a built-in tuple of ints")
    if len(screen_mm) != 3:
        raise ValueError("screen_mm must have 3 entries")
    if any(type(item) is not int for item in screen_mm):
        raise TypeError("screen_mm entries must be built-in ints")
    expected_obstacle, expected_screen = _derive(layout, condition)
    if obstacle_mm != expected_obstacle:
        raise ValueError("obstacle_mm is inconsistent with layout and condition")
    if screen_mm != expected_screen:
        raise ValueError("screen_mm is inconsistent with layout and condition")


@dataclass(frozen=True, slots=True)
class GuardCase:
    """One frozen G0 development record derived only from its layout and condition."""

    layout: int
    condition: str
    obstacle_mm: tuple[int, int, int] | None
    screen_mm: tuple[int, int, int]

    def __post_init__(self) -> None:
        _validate_fields(self.layout, self.condition, self.obstacle_mm, self.screen_mm)


def _build_cases() -> tuple[GuardCase, ...]:
    records = []
    for layout in (5101, 5102):
        for condition in _CONDITIONS:
            obstacle_mm, screen_mm = _derive(layout, condition)
            records.append(GuardCase(layout, condition, obstacle_mm, screen_mm))
    return tuple(records)


_CASES = _build_cases()


def cases() -> tuple[GuardCase, ...]:
    """Return the 14 frozen G0 development records in exact protocol order."""
    return _CASES


def _look_at(
    position: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float, float, float, float]]:
    tx, ty, tz = _VIEW_TARGET_M
    px, py, pz = position
    bx, by, bz = px - tx, py - ty, pz - tz
    bn = math.sqrt(bx * bx + by * by + bz * bz)
    if not math.isfinite(bn) or bn <= 0.0:
        raise RuntimeError("invalid view position for look-at calibration")
    bx, by, bz = bx / bn, by / bn, bz / bn
    ux, uy, uz = _WORLD_UP
    # right = normalize(world_up cross back); camera up = back cross right.
    rx, ry, rz = uy * bz - uz * by, uz * bx - ux * bz, ux * by - uy * bx
    rn = math.sqrt(rx * rx + ry * ry + rz * rz)
    if not math.isfinite(rn) or rn <= 0.0:
        raise RuntimeError("degenerate view look-at basis")
    rx, ry, rz = rx / rn, ry / rn, rz / rn
    vx = by * rz - bz * ry
    vy = bz * rx - bx * rz
    vz = bx * ry - by * rx
    vn = math.sqrt(vx * vx + vy * vy + vz * vz)
    if not math.isfinite(vn) or vn <= 0.0:
        raise RuntimeError("degenerate view look-at vertical axis")
    vx, vy, vz = vx / vn, vy / vn, vz / vn
    return (
        (float(px), float(py), float(pz)),
        (float(rx), float(ry), float(rz), float(vx), float(vy), float(vz)),
    )


_EXPECTED_CAMERAS = {
    view: _look_at(position) for view, position in _VIEW_POSITIONS.items()
}


def _validate_view(view: object) -> str:
    if type(view) is not str:
        raise TypeError("view must be a built-in str")
    if view not in _VIEWS:
        raise ValueError(f"view must be one of {_VIEWS}; got {view!r}")
    return view


def _builtin_float_tuple(value: object, length: int, label: str) -> tuple[float, ...]:
    if type(value) is not tuple:
        raise TypeError(f"{label} must be a built-in tuple of floats")
    if len(value) != length:
        raise ValueError(f"{label} must have {length} entries")
    for item in value:
        if type(item) is not float:
            raise TypeError(f"{label} entries must be built-in floats")
    if not all(math.isfinite(item) for item in value):
        raise ValueError(f"{label} entries must be finite")
    return value  # type: ignore[return-value]


def _validate_camera(
    view: str, camera: object
) -> tuple[tuple[float, float, float], tuple[float, float, float, float, float, float]]:
    if type(camera) is not tuple:
        raise TypeError("camera must be a (position, xyaxes) built-in tuple")
    if len(camera) != 2:
        raise ValueError("camera must be a (position, xyaxes) pair")
    position = _builtin_float_tuple(camera[0], 3, "camera position")
    xyaxes = _builtin_float_tuple(camera[1], 6, "camera xyaxes")
    expected_position, expected_xyaxes = _EXPECTED_CAMERAS[view]
    if any(
        abs(actual - expected) > _LOOKAT_ATOL
        for actual, expected in zip(position, expected_position, strict=True)
    ) or any(
        abs(actual - expected) > _LOOKAT_ATOL
        for actual, expected in zip(xyaxes, expected_xyaxes, strict=True)
    ):
        raise ValueError(
            f"camera pose does not match independent look-at calibration for view {view!r}"
        )
    return (  # type: ignore[return-value]
        position,
        xyaxes,
    )


def _view_xml(
    base_xml: str,
    position: tuple[float, float, float],
    xyaxes: tuple[float, float, float, float, float, float],
) -> str:
    root = ET.fromstring(base_xml)
    if root.tag != "mujoco":
        raise RuntimeError("base XML lacks expected mujoco root")
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("base XML lacks worldbody")
    cameras = worldbody.findall("camera")
    if len(cameras) != 1:
        raise RuntimeError("base XML must contain exactly one camera")
    camera = cameras[0]
    if camera.get("name") != camera_probe.CAMERA_NAME:
        raise RuntimeError("base XML camera name does not match fixture")
    try:
        fovy = float(camera.get("fovy", "nan"))
    except ValueError as exc:
        raise RuntimeError("base XML camera fovy is malformed") from exc
    if fovy != FOVY_DEG:
        raise RuntimeError("base XML camera fovy does not match fixture")
    camera.set("pos", " ".join(repr(float(value)) for value in position))
    camera.set("xyaxes", " ".join(repr(float(value)) for value in xyaxes))
    return ET.tostring(root, encoding="unicode")


def _validate_view_camera(
    model: object,
    data: object,
    position: tuple[float, float, float],
    xyaxes: tuple[float, float, float, float, float, float],
) -> None:
    mj = _world._mj
    cam_id = int(
        mj.mj_name2id(model, _world._CAMERA, camera_probe.CAMERA_NAME)  # type: ignore[arg-type]
    )
    if cam_id < 0:
        raise RuntimeError("compiled view model lacks fixed camera")
    if not _world._close(
        [model.cam_fovy[cam_id]], [FOVY_DEG], atol=1e-12  # type: ignore[attr-defined]
    ):
        raise RuntimeError("compiled view camera fovy does not match fixture")
    if not _world._close(
        data.cam_xpos[cam_id], position, atol=_LOOKAT_ATOL  # type: ignore[attr-defined]
    ):
        raise RuntimeError("compiled view camera position does not match input pose")
    xy = np.asarray(xyaxes, dtype=np.float64)
    xc = xy[:3] / np.linalg.norm(xy[:3])
    yc = xy[3:] / np.linalg.norm(xy[3:])
    zc = np.cross(xc, yc)
    matrix = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)  # type: ignore[attr-defined]
    if not (
        _world._close(matrix[:, 0], xc, atol=_LOOKAT_ATOL)
        and _world._close(matrix[:, 1], yc, atol=_LOOKAT_ATOL)
        and _world._close(matrix[:, 2], zc, atol=_LOOKAT_ATOL)
    ):
        raise RuntimeError("compiled view camera orientation does not match input pose")


class GuardWorld(_world.World):
    """One resettable development world bound to one exact GuardCase."""

    __slots__ = ()

    def __init__(self, case: GuardCase) -> None:
        if type(case) is not GuardCase:
            raise TypeError(
                "case must be an exact GuardCase; "
                f"got {type(case).__name__}"
            )
        _validate_fields(case.layout, case.condition, case.obstacle_mm, case.screen_mm)
        object.__setattr__(self, "_scenario", case)
        object.__setattr__(self, "_xml", _world._scenario_xml(case))
        object.__setattr__(self, "_model", None)
        object.__setattr__(self, "_data", None)
        object.__setattr__(self, "_state", "failed")
        self.reset()

    def observe_view(self, view: str, camera: object) -> Observation:
        """Render one initial-pose alternate view with a separately compiled camera model."""
        if self._state != "ready" or self._model is None or self._data is None:
            raise RuntimeError(
                f"World is not ready for rendering (state={self._state}); reset required"
            )
        view_name = _validate_view(view)
        position, xyaxes = _validate_camera(view_name, camera)
        try:
            view_xml = _view_xml(self._xml, position, xyaxes)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model, data = camera_probe._build_forwarded(view_xml, caught)
                _validate_view_camera(model, data, position, xyaxes)
                rgb, _seg, _ = camera_probe._render_rgb_and_seg(model, data)
                camera_probe._reject_warnings(caught, "view rendering")
                camera_probe._reject_native_warnings(data, "view rendering")
                camera_probe._validate_state(data)
            return Observation.from_rgb(np.array(rgb, dtype=np.uint8, copy=True))
        except BaseException:
            self._invalidate()
            raise
