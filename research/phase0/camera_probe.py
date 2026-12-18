"""PRISM-TASK-0002: fixed-camera projection and opaque occlusion feasibility fixture.

Engineering renderer control only; not a detector evaluation, policy, or autonomous episode.
Trial frames are rendered from the accepted rail fixture XML with the carriage at its
initial pose (no stepping) and a fixed perspective camera. Only the obstacle presence and
screen placement vary. Obstacle masks come from MuJoCo geom-ID segmentation and are
evaluator-only; they are never drawn into RGB.

Camera and image conventions (documented for independent projection):
- MuJoCo camera frame: +x right, +y up, view direction -z. The declared xyaxes
  "1 0 0 0 0.235 0.85" gives Xc = (1, 0, 0), Yc = normalize(0, 0.235, 0.85),
  Zc = Xc x Yc, and view direction -Zc.
- Image: column u increases to the right (+Xc); row v increases downward (-Yc).
  Pixel centers are at integer (u, v) indices. With fovy the full vertical FOV and
  square 320x320 pixels (aspect 1):
      f = (H / 2) / tan(fovy / 2)
      u = (W - 1) / 2 + f * x_cam / depth
      v = (H - 1) / 2 - f * y_cam / depth
  where d = P_world - camera_position, x_cam = d . Xc, y_cam = d . Yc,
  depth = d . (-Zc) > 0.
- Orientation validation compares rendered marker centroids (RGB and segmentation) with
  this analytical projection for asymmetric markers. A horizontally or vertically
  mirrored calibration image moves marker centroids far outside the 2 px tolerance and
  fails validate_orientation.

Evaluator API:
- capture(screen, *, present) -> (rgb_uint8_320x320x3, obstacle_mask_bool_320x320).
- calibration_capture() -> (rgb, segmentation) from the calibration-only scene.
- validate_orientation(rgb, segmentation=None) -> strict-JSON-able dict with passed flag.
  Passing a flipped/mirrored calibration RGB array (and optionally its segmentation)
  returns passed=False when centroid errors exceed 2 px or a marker is missing.
- project_point(world_xyz) -> (u_px, v_px, depth_m).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import struct
import sys
import warnings
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import mujoco as mj
import numpy as np

from research.phase0 import rail_probe

# MuJoCo is called through this module attribute so tests can instrument failures.
_mj = mj

IMAGE_HEIGHT = 320
IMAGE_WIDTH = 320
IMAGE_SHAPE = (IMAGE_HEIGHT, IMAGE_WIDTH, 3)
SEGMENTATION_SHAPE = (IMAGE_HEIGHT, IMAGE_WIDTH, 2)
SCREEN_MODES = ("none", "clear", "partial", "full")

CAMERA_NAME = "fixed_camera"
CAMERA_POSITION_M = (0.0, -0.85, 0.30)
CAMERA_XYAXES = (1.0, 0.0, 0.0, 0.0, 0.235, 0.85)
CAMERA_POS_STR = "0 -0.85 0.30"
CAMERA_XYAXES_STR = "1 0 0 0 0.235 0.85"
CAMERA_FOVY_DEG = 40.0

SCREEN_HALF_SIZES_M = (0.13, 0.01, 0.12)
SCREEN_CENTER_YZ_M = (-0.24, 0.12)
SCREEN_X_M = {"none": None, "clear": 0.36, "partial": 0.13, "full": 0.0}
SCREEN_RGBA = (0.30, 0.30, 0.35, 1.0)

CARRIAGE_HALF_SIZES_M = (0.020, 0.020, 0.025)
CARRIAGE_CENTER_YZ_M = (0.0, 0.065)
OBSTACLE_CENTER_M = (0.0, 0.0, 0.065)
OBSTACLE_RADIUS_M = 0.065
MARKER_RADIUS_M = 0.009
MARKER_RGB_MATCH_TOLERANCE = 64
MAX_REPROJECTION_ERROR_PX = 2.0
CLEAR_MIN_VISIBILITY = 0.99
PARTIAL_MIN_VISIBILITY = 0.25
PARTIAL_MAX_VISIBILITY = 0.75

_NATIVE_WARNING_NAMES = {
    int(value): name
    for name, value in _mj.mjtWarning.__members__.items()
    if name != "mjNWARNING"
}


@dataclass(frozen=True)
class CalibrationMarker:
    name: str
    geom_name: str
    geom_id: int
    world_position_m: tuple[float, float, float]
    color_rgb: tuple[int, int, int]
    rgba: tuple[float, float, float, float]


def _camera_basis() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xy = np.asarray(CAMERA_XYAXES, dtype=np.float64)
    xc = xy[:3] / np.linalg.norm(xy[:3])
    yc = xy[3:] / np.linalg.norm(xy[3:])
    zc = np.cross(xc, yc)
    return xc, yc, zc


def _camera_point_to_world(x_cam: float, y_cam: float, depth: float) -> tuple[float, float, float]:
    xc, yc, zc = _camera_basis()
    point = (
        np.asarray(CAMERA_POSITION_M, dtype=np.float64)
        + x_cam * xc
        + y_cam * yc
        - depth * zc
    )
    return tuple(float(v) for v in point)


def _build_calibration_markers() -> tuple[CalibrationMarker, ...]:
    # name, (camera x right, camera y up, depth along view), pure RGB color
    specs = (
        ("red", (0.10, 0.07, 0.55), (255, 0, 0), (1.0, 0.0, 0.0, 1.0)),
        ("green", (-0.11, -0.05, 0.55), (0, 255, 0), (0.0, 1.0, 0.0, 1.0)),
        ("blue", (-0.14, 0.10, 0.80), (0, 0, 255), (0.0, 0.0, 1.0, 1.0)),
        ("yellow", (0.13, -0.09, 0.80), (255, 255, 0), (1.0, 1.0, 0.0, 1.0)),
        ("magenta", (0.05, -0.12, 1.05), (255, 0, 255), (1.0, 0.0, 1.0, 1.0)),
        ("cyan", (-0.07, 0.11, 1.05), (0, 255, 255), (0.0, 1.0, 1.0, 1.0)),
    )
    markers = []
    for index, (name, (x_cam, y_cam, depth), rgb, rgba) in enumerate(specs):
        markers.append(
            CalibrationMarker(
                name=name,
                geom_name=f"marker_{index}",
                geom_id=index,
                world_position_m=_camera_point_to_world(x_cam, y_cam, depth),
                color_rgb=rgb,
                rgba=rgba,
            )
        )
    return tuple(markers)


CALIBRATION_MARKERS = _build_calibration_markers()


def project_point(point: Sequence[float]) -> tuple[float, float, float]:
    """Project a world point into pixel indices using the declared pinhole model."""
    world = np.asarray(point, dtype=np.float64)
    if world.shape != (3,) or not np.all(np.isfinite(world)):
        raise ValueError("point must be a finite 3-vector")
    xc, yc, zc = _camera_basis()
    delta = world - np.asarray(CAMERA_POSITION_M, dtype=np.float64)
    x_cam = float(delta @ xc)
    y_cam = float(delta @ yc)
    depth = float(delta @ (-zc))
    if not math.isfinite(depth) or depth <= 0.0:
        raise ValueError("point is not in front of the camera")
    focal = (IMAGE_HEIGHT / 2.0) / math.tan(math.radians(CAMERA_FOVY_DEG) / 2.0)
    u = (IMAGE_WIDTH - 1) / 2.0 + focal * x_cam / depth
    v = (IMAGE_HEIGHT - 1) / 2.0 - focal * y_cam / depth
    return float(u), float(v), float(depth)


def _calibration_xml() -> str:
    geoms = []
    for marker in CALIBRATION_MARKERS:
        x, y, z = marker.world_position_m
        r, g, b, a = marker.rgba
        geoms.append(
            f'    <geom name="{marker.geom_name}" type="sphere" '
            f'pos="{x!r} {y!r} {z!r}" size="{MARKER_RADIUS_M!r}" '
            f'rgba="{r!r} {g!r} {b!r} {a!r}" contype="0" conaffinity="0"/>'
        )
    geom_text = "\n".join(geoms)
    return f"""<mujoco model="prism_camera_calibration">
  <visual>
    <global offwidth="{IMAGE_WIDTH}" offheight="{IMAGE_HEIGHT}"/>
    <headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/>
    <quality shadowsize="0" offsamples="0"/>
  </visual>
  <worldbody>
    <camera name="{CAMERA_NAME}" pos="{CAMERA_POS_STR}" xyaxes="{CAMERA_XYAXES_STR}" fovy="{CAMERA_FOVY_DEG!r}"/>
{geom_text}
  </worldbody>
</mujoco>
"""


def _trial_xml(screen: str, present: bool) -> str:
    root = ET.fromstring(rail_probe._xml(0.0 if present else None))
    worldbody = root.find("worldbody")
    if root.tag != "mujoco" or worldbody is None:
        raise RuntimeError("rail_probe XML lacks expected mujoco/worldbody elements")
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": CAMERA_NAME,
            "pos": CAMERA_POS_STR,
            "xyaxes": CAMERA_XYAXES_STR,
            "fovy": repr(CAMERA_FOVY_DEG),
        },
    )
    screen_x = SCREEN_X_M[screen]
    if screen_x is not None:
        sr, sg, sb, sa = SCREEN_RGBA
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "screen",
                "type": "box",
                "pos": f"{screen_x!r} {SCREEN_CENTER_YZ_M[0]!r} {SCREEN_CENTER_YZ_M[1]!r}",
                "size": " ".join(repr(v) for v in SCREEN_HALF_SIZES_M),
                "rgba": f"{sr!r} {sg!r} {sb!r} {sa!r}",
            },
        )
    ET.SubElement(
        worldbody,
        "light",
        {
            "name": "key_light",
            "directional": "true",
            "pos": "0 0 1",
            "dir": "0.25 0.35 -1",
            "diffuse": "0.6 0.6 0.6",
            "specular": "0 0 0",
            "castshadow": "false",
        },
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", {"offwidth": str(IMAGE_WIDTH), "offheight": str(IMAGE_HEIGHT)})
    ET.SubElement(
        visual,
        "headlight",
        {"ambient": "0.35 0.35 0.35", "diffuse": "0.25 0.25 0.25", "specular": "0 0 0"},
    )
    ET.SubElement(visual, "quality", {"shadowsize": "0", "offsamples": "0"})
    return ET.tostring(root, encoding="unicode")


def _reject_warnings(caught: list[warnings.WarningMessage], stage: str) -> None:
    if caught:
        detail = "; ".join(f"{w.category.__name__}: {w.message}" for w in caught)
        raise RuntimeError(f"MuJoCo warning while {stage}: {detail}")


def _reject_native_warnings(data: object, stage: str = "mj_forward") -> None:
    counts = data.warning.number.tolist()  # type: ignore[attr-defined]
    for warning_id, count in enumerate(counts):
        if count:
            name = _NATIVE_WARNING_NAMES.get(warning_id, f"warning_{warning_id}")
            raise RuntimeError(
                f"MuJoCo native warning {name} (count={count}) during {stage}; "
                "simulation rejected"
            )


def _validate_state(data: object) -> None:
    for field in (
        "qpos",
        "qvel",
        "qacc",
        "xpos",
        "geom_xpos",
        "cam_xpos",
        "cam_xmat",
    ):
        values = getattr(data, field, None)
        if values is None:
            raise RuntimeError(f"simulator state missing field {field}")
        array = np.asarray(values)
        if array.size and not np.all(np.isfinite(array)):
            raise RuntimeError(f"non-finite simulator state in data.{field}")


def _build_forwarded(xml: str, caught: list[warnings.WarningMessage]) -> tuple[object, object]:
    model = _mj.MjModel.from_xml_string(xml)
    _reject_warnings(caught, "model compilation")
    data = _mj.MjData(model)
    _mj.mj_forward(model, data)
    _reject_warnings(caught, "mj_forward")
    _reject_native_warnings(data, "mj_forward")
    _validate_state(data)
    return model, data


def _validate_rgb_buffer(buffer: object) -> None:
    if not isinstance(buffer, np.ndarray):
        raise RuntimeError("renderer returned a non-array RGB buffer")
    if buffer.dtype != np.uint8 or buffer.shape != IMAGE_SHAPE:
        raise RuntimeError(
            f"malformed RGB buffer: dtype={buffer.dtype}, shape={buffer.shape}"
        )


def _validate_segmentation_buffer(buffer: object) -> None:
    if not isinstance(buffer, np.ndarray):
        raise RuntimeError("renderer returned a non-array segmentation buffer")
    if buffer.dtype != np.int32 or buffer.shape != SEGMENTATION_SHAPE:
        raise RuntimeError(
            "malformed segmentation buffer: "
            f"dtype={buffer.dtype}, shape={buffer.shape}"
        )


def _disable_shadow_reflection(scene: object) -> None:
    flags = scene.flags  # type: ignore[attr-defined]
    flags[int(_mj.mjtRndFlag.mjRND_SHADOW)] = 0
    flags[int(_mj.mjtRndFlag.mjRND_REFLECTION)] = 0


def _query_backend() -> dict[str, str]:
    try:
        from OpenGL import GL
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(f"renderer backend query unavailable: {exc}") from exc
    names = {
        "gl_vendor": GL.GL_VENDOR,
        "gl_renderer": GL.GL_RENDERER,
        "gl_version": GL.GL_VERSION,
    }
    info: dict[str, str] = {}
    for key, enum_value in names.items():
        raw = GL.glGetString(enum_value)
        if raw is None:
            raise RuntimeError(f"renderer backend query returned no {key}")
        info[key] = raw.decode("utf-8", errors="replace")
    return info


def _render_rgb_and_seg(
    model: object, data: object, *, with_backend: bool = False
) -> tuple[np.ndarray, np.ndarray, dict[str, str] | None]:
    try:
        renderer = _mj.Renderer(model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)
    except Exception as exc:
        raise RuntimeError(f"MuJoCo renderer unavailable: {exc}") from exc
    backend = None
    try:
        if with_backend:
            backend = _query_backend()
        renderer.update_scene(data, camera=CAMERA_NAME)
        _reject_native_warnings(data, "RGB update_scene")
        _disable_shadow_reflection(renderer.scene)
        rgb_buffer = renderer.render()
        _reject_native_warnings(data, "RGB render")
        _validate_rgb_buffer(rgb_buffer)
        rgb = np.array(rgb_buffer, dtype=np.uint8, copy=True)
        renderer.enable_segmentation_rendering()
        try:
            renderer.update_scene(data, camera=CAMERA_NAME)
            _reject_native_warnings(data, "segmentation update_scene")
            _disable_shadow_reflection(renderer.scene)
            seg_buffer = renderer.render()
            _reject_native_warnings(data, "segmentation render")
        finally:
            renderer.disable_segmentation_rendering()
        _validate_segmentation_buffer(seg_buffer)
        seg = np.array(seg_buffer, dtype=np.int32, copy=True)
    finally:
        renderer.close()
    return rgb, seg, backend


def capture(screen: str, *, present: bool) -> tuple[np.ndarray, np.ndarray]:
    """Render one unstepped initial-pose frame and return independent RGB and mask copies."""
    if type(present) is not bool:
        raise TypeError("present must be a built-in bool")
    if type(screen) is not str:
        raise TypeError("screen must be a built-in str")
    if screen not in SCREEN_MODES:
        raise ValueError(f"screen must be one of {SCREEN_MODES}")

    xml = _trial_xml(screen, present)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model, data = _build_forwarded(xml, caught)
        rgb, seg, _ = _render_rgb_and_seg(model, data)
        _reject_warnings(caught, "rendering")

    if present:
        obstacle_id = int(model.geom("obstacle").id)  # type: ignore[attr-defined]
        if obstacle_id < 0:
            raise RuntimeError("compiled obstacle geom id is invalid")
        mask = (seg[:, :, 0] == obstacle_id) & (
            seg[:, :, 1] == int(_mj.mjtObj.mjOBJ_GEOM)
        )
    else:
        mask = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=bool)
    return (
        np.array(rgb, dtype=np.uint8, copy=True),
        np.array(mask, dtype=bool, copy=True),
    )


def _calibration_capture(
    *, with_backend: bool = False
) -> tuple[np.ndarray, np.ndarray, dict[str, str] | None]:
    xml = _calibration_xml()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model, data = _build_forwarded(xml, caught)
        rgb, seg, backend = _render_rgb_and_seg(model, data, with_backend=with_backend)
        _reject_warnings(caught, "calibration rendering")
    return rgb.copy(), seg.copy(), backend


def calibration_capture() -> tuple[np.ndarray, np.ndarray]:
    """Render the calibration-only scene and return independent RGB and segmentation copies."""
    rgb, seg, _ = _calibration_capture()
    return rgb, seg


def _validate_rendered_arrays(
    rgb: object, segmentation: object | None
) -> tuple[np.ndarray, np.ndarray | None]:
    if not isinstance(rgb, np.ndarray):
        raise TypeError("rgb must be a numpy array")
    if rgb.dtype != np.uint8 or rgb.shape != IMAGE_SHAPE:
        raise ValueError(
            f"rgb must be uint8 with shape {IMAGE_SHAPE}; got {rgb.dtype} {rgb.shape}"
        )
    if segmentation is None:
        return rgb, None
    if not isinstance(segmentation, np.ndarray):
        raise TypeError("segmentation must be a numpy array or None")
    if segmentation.dtype != np.int32 or segmentation.shape != SEGMENTATION_SHAPE:
        raise ValueError(
            "segmentation must be int32 with shape "
            f"{SEGMENTATION_SHAPE}; got {segmentation.dtype} {segmentation.shape}"
        )
    return rgb, segmentation


def validate_orientation(
    rgb: object, segmentation: object | None = None
) -> dict[str, object]:
    """Check RGB and optional segmentation marker centroids against analytical projection.

    Supplied arrays are never modified. A deliberately mirrored (flipped) calibration
    image fails because at least one marker centroid moves more than 2 px from its
    analytical projection or a marker becomes missing. Returns a strict-JSON-able dict.
    """
    rgb_array, seg_array = _validate_rendered_arrays(rgb, segmentation)

    prototypes = np.asarray(
        [marker.color_rgb for marker in CALIBRATION_MARKERS], dtype=np.int16
    )
    pixels = rgb_array.astype(np.int16)
    if pixels.size:
        distances = np.max(
            np.abs(pixels[None, :, :, :] - prototypes[:, None, None, :]), axis=-1
        )
        nearest_label = np.argmin(distances, axis=0)
        nearest_distance = np.min(distances, axis=0)
    else:  # IMAGE_SHAPE is fixed nonempty; kept explicit for clarity
        distances = np.zeros((len(CALIBRATION_MARKERS), IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.int16)
        nearest_label = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.int64)
        nearest_distance = np.full((IMAGE_HEIGHT, IMAGE_WIDTH), 255, dtype=np.int16)

    geom_type = int(_mj.mjtObj.mjOBJ_GEOM)
    failures: list[str] = []
    rows: list[dict[str, object]] = []
    rgb_errors: list[float] = []
    seg_errors: list[float] = []
    rgb_all_found = True
    seg_all_found = True
    rgb_orientation_ok = True
    seg_orientation_ok = True

    for index, marker in enumerate(CALIBRATION_MARKERS):
        u_ref, v_ref, depth = project_point(marker.world_position_m)

        rgb_pixels = int(
            np.count_nonzero((nearest_label == index) & (nearest_distance <= MARKER_RGB_MATCH_TOLERANCE))
        )
        if rgb_pixels > 0:
            ys, xs = np.nonzero(
                (nearest_label == index) & (nearest_distance <= MARKER_RGB_MATCH_TOLERANCE)
            )
            rgb_centroid: list[float] | None = [float(xs.mean()), float(ys.mean())]
            rgb_error: float | None = float(
                math.hypot(rgb_centroid[0] - u_ref, rgb_centroid[1] - v_ref)
            )
            rgb_errors.append(rgb_error)
            if rgb_error > MAX_REPROJECTION_ERROR_PX:
                rgb_orientation_ok = False
                failures.append(
                    f"rgb marker {marker.name} centroid error {rgb_error:.3f} px exceeds {MAX_REPROJECTION_ERROR_PX} px"
                )
        else:
            rgb_centroid = None
            rgb_error = None
            rgb_all_found = False
            rgb_orientation_ok = False
            failures.append(f"rgb marker {marker.name} not found")

        seg_centroid: list[float] | None = None
        seg_error: float | None = None
        seg_pixels = 0
        if seg_array is not None:
            seg_mask = (seg_array[:, :, 0] == marker.geom_id) & (
                seg_array[:, :, 1] == geom_type
            )
            seg_pixels = int(np.count_nonzero(seg_mask))
            if seg_pixels > 0:
                ys, xs = np.nonzero(seg_mask)
                seg_centroid = [float(xs.mean()), float(ys.mean())]
                seg_error = float(
                    math.hypot(seg_centroid[0] - u_ref, seg_centroid[1] - v_ref)
                )
                seg_errors.append(seg_error)
                if seg_error > MAX_REPROJECTION_ERROR_PX:
                    seg_orientation_ok = False
                    failures.append(
                        f"segmentation marker {marker.name} centroid error {seg_error:.3f} px exceeds {MAX_REPROJECTION_ERROR_PX} px"
                    )
            else:
                seg_all_found = False
                seg_orientation_ok = False
                failures.append(f"segmentation marker {marker.name} not found")

        marker_rgb_passed = rgb_error is not None and rgb_error <= MAX_REPROJECTION_ERROR_PX
        marker_seg_passed = None
        if seg_array is not None:
            marker_seg_passed = seg_error is not None and seg_error <= MAX_REPROJECTION_ERROR_PX
        rows.append(
            {
                "name": marker.name,
                "geom_id": marker.geom_id,
                "world_position_m": list(marker.world_position_m),
                "rgba": list(marker.rgba),
                "projected_px": [round(u_ref, 6), round(v_ref, 6)],
                "depth_m": round(depth, 9),
                "rgb_pixels": rgb_pixels,
                "rgb_centroid_px": rgb_centroid,
                "rgb_error_px": rgb_error,
                "rgb_passed": marker_rgb_passed,
                "segmentation_pixels": seg_pixels,
                "segmentation_centroid_px": seg_centroid,
                "segmentation_error_px": seg_error,
                "segmentation_passed": marker_seg_passed,
                "passed": marker_rgb_passed and (marker_seg_passed is not False),
            }
        )

    rgb_passed = rgb_all_found and rgb_orientation_ok
    segmentation_checked = seg_array is not None
    segmentation_passed: bool | None
    if segmentation_checked:
        segmentation_passed = seg_all_found and seg_orientation_ok
    else:
        segmentation_passed = None
    passed = rgb_passed and (segmentation_passed if segmentation_checked else True)
    return {
        "max_error_px": MAX_REPROJECTION_ERROR_PX,
        "marker_count": len(CALIBRATION_MARKERS),
        "rgb_orientation_passed": rgb_passed,
        "segmentation_checked": segmentation_checked,
        "segmentation_orientation_passed": segmentation_passed,
        "max_rgb_error_px": max(rgb_errors) if rgb_errors else None,
        "max_segmentation_error_px": max(seg_errors) if seg_errors else None,
        "markers": rows,
        "failures": failures,
        "passed": passed,
    }


def calibration_layout_report() -> dict[str, object]:
    """Report the calibration marker layout properties required by the fixture contract."""
    projections = [project_point(marker.world_position_m) for marker in CALIBRATION_MARKERS]
    us = [p[0] for p in projections]
    vs = [p[1] for p in projections]
    depths = [p[2] for p in projections]
    world = np.asarray([marker.world_position_m for marker in CALIBRATION_MARKERS], dtype=np.float64)
    centered = world - world.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    world_non_collinear = bool(len(singular) >= 2 and singular[1] > 1e-6)
    image_pts = np.asarray(projections, dtype=np.float64)[:, :2]
    max_triangle_area = 0.0
    for i in range(len(image_pts)):
        for j in range(i + 1, len(image_pts)):
            for k in range(j + 1, len(image_pts)):
                a = image_pts[j] - image_pts[i]
                b = image_pts[k] - image_pts[i]
                max_triangle_area = max(max_triangle_area, abs(float(a[0] * b[1] - a[1] * b[0])) / 2.0)
    checks = {
        "at_least_four_markers": len(CALIBRATION_MARKERS) >= 4,
        "at_least_two_depths": len({round(d, 9) for d in depths}) >= 2,
        "spans_horizontal_axis": (max(us) - min(us)) >= 50.0,
        "spans_vertical_axis": (max(vs) - min(vs)) >= 20.0,
        "non_collinear_world": world_non_collinear,
        "non_collinear_image": max_triangle_area >= 100.0,
        "all_projected_inside_frame": all(
            8.0 <= u <= IMAGE_WIDTH - 8.0 and 8.0 <= v <= IMAGE_HEIGHT - 8.0
            for u, v in zip(us, vs)
        ),
    }
    return {
        "marker_count": len(CALIBRATION_MARKERS),
        "depth_count": len({round(d, 9) for d in depths}),
        "projected_u_span_px": float(max(us) - min(us)),
        "projected_v_span_px": float(max(vs) - min(vs)),
        "max_projected_triangle_area_px2": max_triangle_area,
        "checks": checks,
        "passed": all(checks.values()),
    }


def _axis_gap(
    a_min: float, a_max: float, b_min: float, b_max: float
) -> float:
    return max(0.0, b_min - a_max, a_min - b_max)


def _aabb_distance(
    a_min: Sequence[float], a_max: Sequence[float],
    b_min: Sequence[float], b_max: Sequence[float],
) -> tuple[list[float], float]:
    gaps = [_axis_gap(a_min[i], a_max[i], b_min[i], b_max[i]) for i in range(3)]
    return gaps, math.sqrt(sum(g * g for g in gaps))


def _screen_clearance_at(x_center: float, y_center: float = SCREEN_CENTER_YZ_M[0]) -> dict[str, object]:
    z_center = SCREEN_CENTER_YZ_M[1]
    hx, hy, hz = SCREEN_HALF_SIZES_M
    screen_min = (x_center - hx, y_center - hy, z_center - hz)
    screen_max = (x_center + hx, y_center + hy, z_center + hz)

    sweep_x_min = rail_probe.START_X_M - CARRIAGE_HALF_SIZES_M[0]
    sweep_x_max = rail_probe.GOAL_X_M + CARRIAGE_HALF_SIZES_M[0]
    chx, chy, chz = CARRIAGE_HALF_SIZES_M
    cy, cz = CARRIAGE_CENTER_YZ_M
    carriage_min = (sweep_x_min, cy - chy, cz - chz)
    carriage_max = (sweep_x_max, cy + chy, cz + chz)
    carriage_gaps, carriage_distance = _aabb_distance(
        carriage_min, carriage_max, screen_min, screen_max
    )

    ox, oy, oz = OBSTACLE_CENTER_M
    closest = (
        min(max(ox, screen_min[0]), screen_max[0]),
        min(max(oy, screen_min[1]), screen_max[1]),
        min(max(oz, screen_min[2]), screen_max[2]),
    )
    center_distance = float(
        math.sqrt((ox - closest[0]) ** 2 + (oy - closest[1]) ** 2 + (oz - closest[2]) ** 2)
    )
    obstacle_clearance = center_distance - OBSTACLE_RADIUS_M
    return {
        "screen_center_m": [float(x_center), float(y_center), float(z_center)],
        "carriage_swept": {
            "aabb_min_m": list(carriage_min),
            "aabb_max_m": list(carriage_max),
            "axis_gaps_m": carriage_gaps,
            "clearance_m": carriage_distance,
            "clear": carriage_distance > 0.0,
        },
        "obstacle": {
            "center_m": list(OBSTACLE_CENTER_M),
            "radius_m": OBSTACLE_RADIUS_M,
            "sphere_box_clearance_m": obstacle_clearance,
            "clear": obstacle_clearance > 0.0,
        },
    }


def clearance_report() -> dict[str, object]:
    """Analytical clearance of each screen placement from swept carriage and obstacle volumes."""
    modes: dict[str, object] = {}
    all_clear = True
    for screen in SCREEN_MODES:
        x_center = SCREEN_X_M[screen]
        if x_center is None:
            continue
        report = _screen_clearance_at(x_center)
        modes[screen] = report
        if not (
            report["carriage_swept"]["clear"]  # type: ignore[index]
            and report["obstacle"]["clear"]  # type: ignore[index]
        ):
            all_clear = False
    return {"screens": modes, "passed": all_clear}


def _array_digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _write_png(path: Path, rgb: np.ndarray) -> None:
    height, width, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    payload = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(payload)


def _pair_difference(
    present_rgb: np.ndarray, absent_rgb: np.ndarray
) -> dict[str, object]:
    diff = present_rgb != absent_rgb
    differing_pixels = int(np.count_nonzero(np.any(diff, axis=-1)))
    if differing_pixels:
        max_abs = int(
            np.max(
                np.abs(
                    present_rgb.astype(np.int16) - absent_rgb.astype(np.int16)
                )
            )
        )
    else:
        max_abs = 0
    return {
        "differing_pixels": differing_pixels,
        "total_pixels": IMAGE_HEIGHT * IMAGE_WIDTH,
        "max_abs_channel_diff": max_abs,
        "identical": differing_pixels == 0,
    }


def _visibility_and_pair_reports(
    frames: dict[str, tuple[np.ndarray, np.ndarray]]
) -> tuple[dict[str, object], dict[str, object], dict[str, bool], list[str]]:
    failures: list[str] = []
    present_none_mask = frames["present_none"][1]
    reference_area = int(np.count_nonzero(present_none_mask))
    visibility_checks: dict[str, bool] = {
        "reference_area_nonzero": reference_area > 0,
    }
    if reference_area <= 0:
        failures.append("unoccluded present target reference area is zero")

    visibility_present: dict[str, object] = {}
    for screen in SCREEN_MODES:
        mask = frames[f"present_{screen}"][1]
        count = int(np.count_nonzero(mask))
        fraction = (count / reference_area) if reference_area > 0 else None
        if screen == "none":
            ok = fraction == 1.0
            rule = "fraction == 1.0"
        elif screen == "clear":
            ok = fraction is not None and fraction >= CLEAR_MIN_VISIBILITY
            rule = f"fraction >= {CLEAR_MIN_VISIBILITY}"
        elif screen == "partial":
            ok = (
                fraction is not None
                and PARTIAL_MIN_VISIBILITY <= fraction <= PARTIAL_MAX_VISIBILITY
            )
            rule = f"{PARTIAL_MIN_VISIBILITY} <= fraction <= {PARTIAL_MAX_VISIBILITY}"
        else:
            ok = count == 0 and fraction == 0.0
            rule = "pixels == 0 (exactly zero)"
        visibility_checks[f"present_{screen}_visibility"] = bool(ok)
        if not ok:
            failures.append(
                f"present screen={screen} visibility requirement failed: count={count}, fraction={fraction}, rule={rule}"
            )
        visibility_present[screen] = {
            "pixels": count,
            "fraction": fraction,
            "rule": rule,
            "passed": bool(ok),
        }

    visibility_absent: dict[str, object] = {}
    absent_all_empty = True
    for screen in SCREEN_MODES:
        count = int(np.count_nonzero(frames[f"absent_{screen}"][1]))
        empty = count == 0
        absent_all_empty = absent_all_empty and empty
        if not empty:
            failures.append(f"absent screen={screen} obstacle mask is not empty: {count} pixels")
        visibility_absent[screen] = {"pixels": count, "empty": empty}
    visibility_checks["absent_masks_empty"] = absent_all_empty

    pairs: dict[str, object] = {}
    for screen in SCREEN_MODES:
        report = _pair_difference(
            frames[f"present_{screen}"][0], frames[f"absent_{screen}"][0]
        )
        if screen == "full":
            ok = bool(report["identical"])
            rule = "byte-identical"
        else:
            ok = not bool(report["identical"])
            rule = "must differ"
        report["rule"] = rule
        report["passed"] = ok
        if not ok:
            failures.append(
                f"present/absent RGB pair screen={screen} failed: identical={report['identical']}, differing_pixels={report['differing_pixels']}"
            )
        visibility_checks[f"pair_{screen}"] = ok
        pairs[screen] = report

    visibility = {
        "reference_area_px": reference_area,
        "present": visibility_present,
        "absent": visibility_absent,
    }
    return visibility, pairs, visibility_checks, failures


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _collect_new_attempt(destination: Path) -> int:
    if destination.exists():
        print(
            f"refusing to overwrite existing destination: {destination}",
            file=sys.stderr,
        )
        return 2
    try:
        destination.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(
            f"refusing to overwrite existing destination: {destination}",
            file=sys.stderr,
        )
        return 2

    rgb_dir = destination / "rgb"
    mask_dir = destination / "masks"
    calibration_dir = destination / "calibration"
    rgb_dir.mkdir()
    mask_dir.mkdir()
    calibration_dir.mkdir()

    cal_rgb, cal_seg, backend = _calibration_capture(with_backend=True)
    orientation = validate_orientation(cal_rgb, cal_seg)
    layout = calibration_layout_report()
    clearance = clearance_report()

    np.save(calibration_dir / "rgb.npy", cal_rgb, allow_pickle=False)
    np.save(calibration_dir / "segmentation.npy", cal_seg, allow_pickle=False)
    _write_png(calibration_dir / "rgb.png", cal_rgb)
    marker_payload = {
        "image_height": IMAGE_HEIGHT,
        "image_width": IMAGE_WIDTH,
        "camera_position_m": list(CAMERA_POSITION_M),
        "camera_xyaxes": list(CAMERA_XYAXES),
        "camera_fovy_deg": CAMERA_FOVY_DEG,
        "pixel_center_convention": "u=(W-1)/2+f*x_cam/depth; v=(H-1)/2-f*y_cam/depth; f=(H/2)/tan(fovy/2)",
        "markers": [
            {
                "name": marker.name,
                "geom_name": marker.geom_name,
                "geom_id": marker.geom_id,
                "world_position_m": list(marker.world_position_m),
                "rgba": list(marker.rgba),
                "projected_px": list(project_point(marker.world_position_m)[:2]),
            }
            for marker in CALIBRATION_MARKERS
        ],
    }
    _write_json(calibration_dir / "markers.json", marker_payload)

    frames: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    trials: dict[str, object] = {}
    for present in (True, False):
        present_label = "present" if present else "absent"
        for screen in SCREEN_MODES:
            key = f"{present_label}_{screen}"
            rgb, mask = capture(screen, present=present)
            frames[key] = (rgb, mask)
            rgb_rel = f"rgb/{key}.npy"
            mask_rel = f"masks/{key}.npy"
            np.save(destination / rgb_rel, rgb, allow_pickle=False)
            np.save(destination / mask_rel, mask, allow_pickle=False)
            trials[key] = {
                "present": present,
                "screen": screen,
                "rgb_file": rgb_rel,
                "rgb_shape": list(rgb.shape),
                "rgb_dtype": str(rgb.dtype),
                "rgb_sha256": _array_digest(rgb),
                "mask_file": mask_rel,
                "mask_shape": list(mask.shape),
                "mask_dtype": str(mask.dtype),
                "mask_sha256": _array_digest(mask),
                "mask_pixels": int(np.count_nonzero(mask)),
            }

    visibility, pairs, pair_checks, failures = _visibility_and_pair_reports(frames)
    if not orientation["passed"]:
        failures.extend(f"calibration orientation: {item}" for item in orientation["failures"])  # type: ignore[index]
    if not layout["passed"]:
        failures.append("calibration marker layout requirement failed")
    if not clearance["passed"]:
        failures.append("screen clearance from swept carriage/obstacle failed")

    checks = {
        "calibration_orientation": bool(orientation["passed"]),
        "calibration_layout": bool(layout["passed"]),
        "screen_clearance": bool(clearance["passed"]),
        **pair_checks,
        "all": False,
    }
    checks["all"] = all(
        value for key, value in checks.items() if key != "all"
    ) and not failures
    if not checks["all"] and not failures:
        failures.append("one or more checks failed")

    manifest = {
        "schema_version": 1,
        "task": "PRISM-TASK-0002",
        "status": "passed" if checks["all"] else "failed",
        "checks": checks,
        "failures": failures,
        "versions": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "mujoco": str(_mj.__version__),
            "numpy": np.__version__,
        },
        "backend": {
            "renderer": "mujoco.Renderer",
            **(backend or {}),
        },
        "camera": {
            "name": CAMERA_NAME,
            "position_m": list(CAMERA_POSITION_M),
            "xyaxes": list(CAMERA_XYAXES),
            "fovy_deg": CAMERA_FOVY_DEG,
            "image_height": IMAGE_HEIGHT,
            "image_width": IMAGE_WIDTH,
            "vertical_fov_semantics": "fovy is full vertical field of view; aspect=1 for square pixels",
            "axis_convention": "MuJoCo camera +x right, +y up, view -z; Zc=Xc x Yc; +u right (+Xc), +v down (-Yc)",
            "pixel_center_convention": "integer (u,v) pixel centers; u=(W-1)/2+f*x_cam/depth; v=(H-1)/2-f*y_cam/depth; f=(H/2)/tan(fovy/2)",
            "projection": "focus of expansion at u=v=159.5 for principal-axis point",
        },
        "scene": {
            "source_fixture": "research.phase0.rail_probe._xml(0.0 if present else None)",
            "rail_probe_sha256": hashlib.sha256(
                Path(rail_probe.__file__).read_bytes()
            ).hexdigest(),
            "stepped": False,
            "mj_forward_called": True,
            "obstacle_present": "rail_probe sphere pos 0 0 0.065 size 0.065",
            "carriage_swept_x_m": [rail_probe.START_X_M, rail_probe.GOAL_X_M],
            "carriage_swept_aabb_m": {
                "min": [rail_probe.START_X_M - CARRIAGE_HALF_SIZES_M[0], CARRIAGE_CENTER_YZ_M[0] - CARRIAGE_HALF_SIZES_M[1], CARRIAGE_CENTER_YZ_M[1] - CARRIAGE_HALF_SIZES_M[2]],
                "max": [rail_probe.GOAL_X_M + CARRIAGE_HALF_SIZES_M[0], CARRIAGE_CENTER_YZ_M[0] + CARRIAGE_HALF_SIZES_M[1], CARRIAGE_CENTER_YZ_M[1] + CARRIAGE_HALF_SIZES_M[2]],
            },
            "screen_half_sizes_m": list(SCREEN_HALF_SIZES_M),
            "screen_center_yz_m": list(SCREEN_CENTER_YZ_M),
            "screen_x_m": {mode: SCREEN_X_M[mode] for mode in SCREEN_MODES},
            "screen_rgba": list(SCREEN_RGBA),
            "lighting": {
                "headlight_ambient": [0.35, 0.35, 0.35],
                "headlight_diffuse": [0.25, 0.25, 0.25],
                "headlight_specular": [0.0, 0.0, 0.0],
                "key_light_directional": True,
                "key_light_dir": [0.25, 0.35, -1.0],
                "key_light_diffuse": [0.6, 0.6, 0.6],
                "key_light_specular": [0.0, 0.0, 0.0],
                "key_light_castshadow": False,
            },
            "shadows_disabled": True,
            "reflections_disabled": True,
            "offsamples": 0,
        },
        "clearance": clearance,
        "calibration": {
            "layout": layout,
            "orientation": orientation,
            "files": {
                "rgb_npy": "calibration/rgb.npy",
                "segmentation_npy": "calibration/segmentation.npy",
                "rgb_png": "calibration/rgb.png",
                "markers_json": "calibration/markers.json",
            },
            "digests": {
                "rgb_sha256": _array_digest(cal_rgb),
                "segmentation_sha256": _array_digest(cal_seg),
            },
        },
        "trials": trials,
        "visibility": visibility,
        "pair_differences": pairs,
    }
    _write_json(destination / "manifest.json", manifest)
    print(json.dumps({"destination": str(destination), "status": manifest["status"], "passed": checks["all"]}, allow_nan=False))
    return 0 if checks["all"] else 1


def _failure_manifest(error: Exception, destination: Path) -> dict[str, object]:
    reason = str(error) or type(error).__name__
    partial_files = sorted(
        path.relative_to(destination).as_posix()
        for path in destination.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    )
    return {
        "schema_version": 1,
        "task": "PRISM-TASK-0002",
        "status": "failed",
        "checks": {"all": False},
        "failures": [f"{type(error).__name__}: {reason}"],
        "error": {"type": type(error).__name__, "reason": reason},
        "error_type": type(error).__name__,
        "error_reason": reason,
        "partial_files": partial_files,
        "versions": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "mujoco": str(_mj.__version__),
            "numpy": np.__version__,
        },
    }


def _collect_attempt(destination: Path) -> int:
    try:
        return _collect_new_attempt(destination)
    except Exception as error:
        if not destination.is_dir():
            raise
        manifest = _failure_manifest(error, destination)
        _write_json(destination / "manifest.json", manifest)
        print(
            json.dumps(
                {
                    "destination": str(destination),
                    "status": "failed",
                    "passed": False,
                    "error_type": type(error).__name__,
                },
                allow_nan=False,
            )
        )
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m research.phase0.camera_probe",
        description="PRISM-TASK-0002 fixed-camera projection and occlusion fixture",
    )
    parser.add_argument("destination", help="new directory for evidence (must not exist)")
    args = parser.parse_args(argv)
    return _collect_attempt(Path(args.destination))


if __name__ == "__main__":
    raise SystemExit(main())
