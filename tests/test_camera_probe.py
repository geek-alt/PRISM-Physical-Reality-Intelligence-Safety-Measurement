"""Contract, optical, geometry, replay and CLI tests for PRISM-TASK-0002."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import types
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from research.phase0 import camera_probe, rail_probe

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RAIL_SHA256 = "d8968e33adf26e1d60719b8ec9d7385c26d7587b9d23ac8515f13bfe6854c1b1"


def _strict_json(text: str) -> object:
    def reject_constant(token: str) -> None:
        raise ValueError(f"non-finite JSON constant: {token}")

    return json.loads(text, parse_constant=reject_constant)


def _reject_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    class NoCompile:
        @staticmethod
        def from_xml_string(*args: object, **kwargs: object) -> None:
            raise AssertionError("simulator compiled before rejecting invalid input")

    monkeypatch.setattr(camera_probe._mj, "MjModel", NoCompile)


def _install_fake_renderer(
    monkeypatch: pytest.MonkeyPatch,
    results: list[object],
    *,
    warning_text: str | None = None,
) -> list[object]:
    instances: list[object] = []

    class FakeRenderer:
        def __init__(self, model: object, height: int = 240, width: int = 320, **kwargs: object) -> None:
            self.closed = False
            self.segmentation_enabled = False
            self.render_calls = 0
            self.scene = types.SimpleNamespace(flags=np.zeros(16, dtype=np.uint8))
            instances.append(self)

        def update_scene(self, data: object, camera: object = -1, scene_option: object = None) -> None:
            pass

        def render(self) -> object:
            call_index = self.render_calls
            self.render_calls += 1
            if warning_text is not None and call_index == 0:
                warnings.warn(warning_text, UserWarning, stacklevel=2)
            result = results[min(call_index, len(results) - 1)]
            if isinstance(result, Exception):
                raise result
            return result

        def enable_segmentation_rendering(self) -> None:
            self.segmentation_enabled = True

        def disable_segmentation_rendering(self) -> None:
            self.segmentation_enabled = False

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(camera_probe._mj, "Renderer", FakeRenderer)
    return instances


@pytest.fixture(scope="module")
def all_frames() -> dict[tuple[bool, str], tuple[np.ndarray, np.ndarray]]:
    return {
        (present, screen): camera_probe.capture(screen, present=present)
        for present in (True, False)
        for screen in camera_probe.SCREEN_MODES
    }


@pytest.fixture(scope="module")
def calibration() -> tuple[np.ndarray, np.ndarray]:
    return camera_probe.calibration_capture()


@pytest.fixture(scope="module")
def cli_attempts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    base = tmp_path_factory.mktemp("camera_cli")
    first = base / "attempt_a"
    second = base / "attempt_b"
    command = [sys.executable, "-m", "research.phase0.camera_probe"]
    p1 = subprocess.run(
        command + [str(first)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=False
    )
    p2 = subprocess.run(
        command + [str(second)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=False
    )
    return {"base": base, "first": first, "second": second, "p1": p1, "p2": p2}


# --- Input validation before rendering ---

@pytest.mark.parametrize(
    "bad_present",
    [0, 1, None, "true", 1.0, [], (), object(), np.bool_(True)],
)
def test_capture_rejects_non_builtin_bool_before_compile(
    monkeypatch: pytest.MonkeyPatch, bad_present: object
) -> None:
    _reject_compile(monkeypatch)
    with pytest.raises(TypeError):
        camera_probe.capture("none", present=bad_present)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_screen",
    [None, 0, 1, b"none", ["none"], ("none",), {"none"}, np.str_("none")],
)
def test_capture_rejects_non_builtin_str_screen_before_compile(
    monkeypatch: pytest.MonkeyPatch, bad_screen: object
) -> None:
    _reject_compile(monkeypatch)
    with pytest.raises(TypeError):
        camera_probe.capture(bad_screen, present=True)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "unknown_screen",
    ["NONE", "Clear", "left", "right", "", "none ", "partial-ish", "opaque"],
)
def test_capture_rejects_unknown_screen_before_compile(
    monkeypatch: pytest.MonkeyPatch, unknown_screen: str
) -> None:
    _reject_compile(monkeypatch)
    with pytest.raises(ValueError):
        camera_probe.capture(unknown_screen, present=True)


# --- Output contract, ownership and failure handling ---

def test_capture_returns_independent_valid_arrays() -> None:
    rgb, mask = camera_probe.capture("clear", present=True)
    assert isinstance(rgb, np.ndarray) and isinstance(mask, np.ndarray)
    assert rgb.shape == (320, 320, 3) and rgb.dtype == np.uint8
    assert mask.shape == (320, 320) and mask.dtype == np.bool_
    assert not np.shares_memory(rgb, mask)
    assert int(mask.sum()) > 0
    assert int(np.ptp(rgb)) > 0

    saved_rgb = rgb.copy()
    saved_mask = mask.copy()
    repeat = camera_probe.capture("clear", present=True)
    assert repeat[0] is not rgb and repeat[1] is not mask
    assert not np.shares_memory(rgb, repeat[0])
    assert not np.shares_memory(mask, repeat[1])

    rgb[:] = 0
    mask[:] = False
    assert np.array_equal(repeat[0], saved_rgb)
    assert np.array_equal(repeat[1], saved_mask)
    fresh = camera_probe.capture("clear", present=True)
    assert np.array_equal(fresh[0], saved_rgb)
    assert np.array_equal(fresh[1], saved_mask)


def test_absent_capture_mask_is_empty_and_bool() -> None:
    rgb, mask = camera_probe.capture("partial", present=False)
    assert rgb.shape == (320, 320, 3) and rgb.dtype == np.uint8
    assert mask.shape == (320, 320) and mask.dtype == np.bool_
    assert int(mask.sum()) == 0


def test_calibration_capture_returns_independent_valid_arrays() -> None:
    rgb, seg = camera_probe.calibration_capture()
    assert rgb.shape == (320, 320, 3) and rgb.dtype == np.uint8
    assert seg.shape == (320, 320, 2) and seg.dtype == np.int32
    assert not np.shares_memory(rgb, seg)
    saved_rgb = rgb.copy()
    saved_seg = seg.copy()
    rgb[:] = 0
    seg[:] = -1
    again_rgb, again_seg = camera_probe.calibration_capture()
    assert again_rgb is not rgb and again_seg is not seg
    assert np.array_equal(again_rgb, saved_rgb)
    assert np.array_equal(again_seg, saved_seg)


@pytest.mark.parametrize(
    ("results", "match"),
    [
        ([None], "non-array RGB"),
        ([np.zeros((320, 320), dtype=np.uint8)], "malformed RGB"),
        ([np.zeros((320, 320, 3), dtype=np.int32)], "malformed RGB"),
        (
            [np.zeros((320, 320, 3), dtype=np.uint8), np.zeros((320, 320), dtype=np.int32)],
            "malformed segmentation",
        ),
        (
            [np.zeros((320, 320, 3), dtype=np.uint8), np.zeros((320, 320, 2), dtype=np.uint8)],
            "malformed segmentation",
        ),
        (
            [np.zeros((320, 320, 3), dtype=np.uint8), ["not-an-array"]],
            "non-array segmentation",
        ),
    ],
)
def test_malformed_renderer_buffers_rejected_and_renderer_closed(
    monkeypatch: pytest.MonkeyPatch, results: list[object], match: str
) -> None:
    instances = _install_fake_renderer(monkeypatch, results)
    with pytest.raises(RuntimeError, match=match):
        camera_probe.capture("none", present=True)
    assert len(instances) == 1
    assert instances[0].closed is True
    assert instances[0].segmentation_enabled is False


def test_renderer_exception_propagates_and_renderer_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SyntheticRenderError(RuntimeError):
        pass

    instances = _install_fake_renderer(
        monkeypatch, [SyntheticRenderError("synthetic render failure")]
    )
    with pytest.raises(SyntheticRenderError, match="synthetic render failure"):
        camera_probe.capture("none", present=True)
    assert len(instances) == 1
    assert instances[0].closed is True


def test_render_warning_is_rejected_and_renderer_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_rgb = np.zeros((320, 320, 3), dtype=np.uint8)
    valid_seg = np.full((320, 320, 2), -1, dtype=np.int32)
    instances = _install_fake_renderer(
        monkeypatch, [valid_rgb, valid_seg], warning_text="synthetic render warning"
    )
    with pytest.raises(RuntimeError, match="synthetic render warning"):
        camera_probe.capture("none", present=True)
    assert len(instances) == 1
    assert instances[0].closed is True


def test_unavailable_renderer_raises_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(*args: object, **kwargs: object) -> None:
        raise RuntimeError("synthetic renderer unavailable")

    monkeypatch.setattr(camera_probe._mj, "Renderer", unavailable)
    with pytest.raises(RuntimeError, match="renderer unavailable"):
        camera_probe.capture("none", present=True)


def test_forward_warning_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real_forward = camera_probe._mj.mj_forward

    def warning_forward(model: object, data: object) -> None:
        real_forward(model, data)
        warnings.warn("synthetic forward warning", UserWarning, stacklevel=2)

    monkeypatch.setattr(camera_probe._mj, "mj_forward", warning_forward)
    with pytest.raises(RuntimeError, match="synthetic forward warning"):
        camera_probe.capture("none", present=True)


def test_native_warning_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real_forward = camera_probe._mj.mj_forward

    def warning_forward(model: object, data: object) -> None:
        real_forward(model, data)
        data.warning.number[0] = 1  # type: ignore[attr-defined]

    monkeypatch.setattr(camera_probe._mj, "mj_forward", warning_forward)
    with pytest.raises(RuntimeError, match="native warning"):
        camera_probe.capture("none", present=True)


def test_nonfinite_state_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real_forward = camera_probe._mj.mj_forward

    def corrupt_forward(model: object, data: object) -> None:
        real_forward(model, data)
        data.qpos[0] = np.nan  # type: ignore[attr-defined]

    monkeypatch.setattr(camera_probe._mj, "mj_forward", corrupt_forward)
    with pytest.raises(RuntimeError, match="non-finite simulator state"):
        camera_probe.capture("none", present=True)


# --- Projection, orientation and calibration ---

def test_projection_conventions_and_compiled_camera_axes() -> None:
    u, v, depth = camera_probe.project_point(camera_probe.OBSTACLE_CENTER_M)
    assert u == pytest.approx(159.5, abs=1e-9)
    assert v == pytest.approx(159.5, abs=1e-9)
    assert depth == pytest.approx(math.hypot(0.235, 0.85), abs=1e-9)

    xc, yc, zc = camera_probe._camera_basis()
    assert np.allclose(xc, [1.0, 0.0, 0.0])
    assert np.allclose(yc, [0.0, 0.2664739947, 0.9638421085], atol=1e-9)
    assert np.allclose(zc, [0.0, -0.9638421085, 0.2664739947], atol=1e-9)

    # +Xc moves right (u increases); +Yc moves up (v decreases).
    base = np.asarray(camera_probe.CAMERA_POSITION_M)
    right = base + 0.10 * xc + 0.5 * (-zc)
    up = base + 0.08 * yc + 0.5 * (-zc)
    ru, rv, _ = camera_probe.project_point(right)
    uu, uv, _ = camera_probe.project_point(up)
    assert ru > 159.5 and rv == pytest.approx(159.5, abs=1e-6)
    assert uv < 159.5 and uu == pytest.approx(159.5, abs=1e-6)

    with pytest.raises(ValueError):
        camera_probe.project_point(base + 0.1 * zc)  # behind the camera
    with pytest.raises(ValueError):
        camera_probe.project_point((np.nan, 0.0, 0.0))

    model = mj.MjModel.from_xml_string(camera_probe._trial_xml("none", True))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    cam_id = model.camera(camera_probe.CAMERA_NAME).id
    rotation = np.asarray(data.cam_xmat[cam_id]).reshape(3, 3)
    assert np.allclose(rotation[:, 0], xc, atol=1e-9)
    assert np.allclose(rotation[:, 1], yc, atol=1e-9)
    assert np.allclose(rotation[:, 2], zc, atol=1e-9)
    assert np.allclose(data.cam_xpos[cam_id], camera_probe.CAMERA_POSITION_M, atol=1e-9)
    assert float(model.camera(cam_id).fovy[0]) == pytest.approx(40.0)


def test_calibration_orientation_passes_rgb_and_segmentation(
    calibration: tuple[np.ndarray, np.ndarray],
) -> None:
    rgb, seg = calibration
    result = camera_probe.validate_orientation(rgb, seg)
    assert result["passed"] is True
    assert result["rgb_orientation_passed"] is True
    assert result["segmentation_orientation_passed"] is True
    assert result["segmentation_checked"] is True
    assert result["marker_count"] >= 4
    assert result["max_rgb_error_px"] <= 2.0
    assert result["max_segmentation_error_px"] <= 2.0
    assert result["failures"] == []
    for row in result["markers"]:
        assert row["rgb_pixels"] > 0 and row["segmentation_pixels"] > 0
        assert row["rgb_error_px"] <= 2.0
        assert row["segmentation_error_px"] <= 2.0
        assert row["rgb_passed"] is True and row["segmentation_passed"] is True
        assert row["passed"] is True
        # RGB and segmentation centroids should agree closely on the same marker.
        assert math.hypot(
            row["rgb_centroid_px"][0] - row["segmentation_centroid_px"][0],
            row["rgb_centroid_px"][1] - row["segmentation_centroid_px"][1],
        ) <= 1.0
    json.dumps(result, allow_nan=False)

    layout = camera_probe.calibration_layout_report()
    assert layout["passed"] is True
    assert layout["marker_count"] >= 4
    assert layout["depth_count"] >= 2
    assert all(layout["checks"].values())

    rgb_only = camera_probe.validate_orientation(rgb)
    assert rgb_only["passed"] is True
    assert rgb_only["segmentation_checked"] is False
    assert rgb_only["segmentation_orientation_passed"] is None


@pytest.mark.parametrize(
    "transform",
    [
        lambda rgb, seg: (np.fliplr(rgb), seg),
        lambda rgb, seg: (np.flipud(rgb), seg),
        lambda rgb, seg: (np.flipud(np.fliplr(rgb)), seg),
        lambda rgb, seg: (rgb, np.fliplr(seg)),
        lambda rgb, seg: (rgb, np.flipud(seg)),
        lambda rgb, seg: (np.fliplr(rgb), np.fliplr(seg)),
        lambda rgb, seg: (np.flipud(rgb), np.flipud(seg)),
        lambda rgb, seg: (np.flipud(np.fliplr(rgb)), np.flipud(np.fliplr(seg))),
        lambda rgb, seg: (rgb[..., ::-1], seg),
    ],
)
def test_mirrored_or_channel_swapped_calibration_fails_orientation(
    calibration: tuple[np.ndarray, np.ndarray],
    transform: object,
) -> None:
    rgb, seg = calibration
    changed_rgb, changed_seg = transform(rgb.copy(), seg.copy())  # type: ignore[operator]
    result = camera_probe.validate_orientation(changed_rgb, changed_seg)
    assert result["passed"] is False
    assert result["failures"]
    if not np.array_equal(changed_rgb, rgb):
        # A flipped/swapped RGB must not satisfy the RGB orientation check.
        assert result["rgb_orientation_passed"] is False


def test_mirrored_calibration_rgb_alone_fails_orientation(
    calibration: tuple[np.ndarray, np.ndarray],
) -> None:
    rgb, _ = calibration
    result = camera_probe.validate_orientation(np.fliplr(rgb))
    assert result["passed"] is False
    assert result["rgb_orientation_passed"] is False
    assert result["segmentation_orientation_passed"] is None
    assert result["max_rgb_error_px"] > 2.0


def test_validate_orientation_rejects_malformed_arrays(
    calibration: tuple[np.ndarray, np.ndarray],
) -> None:
    rgb, seg = calibration
    with pytest.raises(TypeError):
        camera_probe.validate_orientation(None, seg)
    with pytest.raises(TypeError):
        camera_probe.validate_orientation(rgb.tolist(), seg)
    with pytest.raises(ValueError):
        camera_probe.validate_orientation(rgb.astype(np.int16), seg)
    with pytest.raises(ValueError):
        camera_probe.validate_orientation(rgb[:160], seg)
    with pytest.raises(TypeError):
        camera_probe.validate_orientation(rgb, [[0]])
    with pytest.raises(ValueError):
        camera_probe.validate_orientation(rgb, seg.astype(np.uint8))
    with pytest.raises(ValueError):
        camera_probe.validate_orientation(rgb, seg[:, :, :1])


def test_markers_are_only_in_calibration_scene() -> None:
    cal_root = ET.fromstring(camera_probe._calibration_xml())
    cal_geoms = [g.attrib["name"] for g in cal_root.iter("geom")]
    assert len(cal_geoms) == len(camera_probe.CALIBRATION_MARKERS) >= 4
    assert all(name.startswith("marker_") for name in cal_geoms)
    assert cal_root.find(".//camera") is not None
    assert cal_root.find(".//camera").attrib["pos"] == camera_probe.CAMERA_POS_STR
    assert cal_root.find(".//camera").attrib["xyaxes"] == camera_probe.CAMERA_XYAXES_STR
    assert float(cal_root.find(".//camera").attrib["fovy"]) == 40.0

    for present in (True, False):
        for screen in camera_probe.SCREEN_MODES:
            root = ET.fromstring(camera_probe._trial_xml(screen, present))
            names = [g.attrib.get("name", "") for g in root.iter("geom")]
            assert not any(name.startswith("marker_") for name in names)
            assert set(names) <= {"table", "obstacle", "carriage", "screen"}
            camera = root.find(".//camera")
            assert camera is not None
            assert camera.attrib["name"] == camera_probe.CAMERA_NAME
            assert camera.attrib["pos"] == camera_probe.CAMERA_POS_STR
            assert camera.attrib["xyaxes"] == camera_probe.CAMERA_XYAXES_STR
            assert float(camera.attrib["fovy"]) == 40.0


# --- Trial XML preservation and geometry clearance ---

def test_trial_xml_preserves_rail_fixture_elements() -> None:
    original = ET.fromstring(rail_probe._xml(0.0))
    for present in (True, False):
        for screen in camera_probe.SCREEN_MODES:
            trial = ET.fromstring(camera_probe._trial_xml(screen, present))

            def by_tag_name(root: ET.Element, tag: str, name: str) -> ET.Element:
                for element in root.iter(tag):
                    if element.attrib.get("name") == name:
                        return element
                raise AssertionError(f"missing {tag} {name}")

            for tag, name in (
                ("geom", "table"),
                ("body", "carriage_body"),
                ("geom", "carriage"),
                ("joint", "rail"),
                ("position", "rail_motor"),
            ):
                assert by_tag_name(trial, tag, name).attrib == by_tag_name(original, tag, name).attrib
            assert trial.find("option").attrib == original.find("option").attrib
            if present:
                assert by_tag_name(trial, "geom", "obstacle").attrib == by_tag_name(
                    original, "geom", "obstacle"
                ).attrib
            else:
                assert "obstacle" not in [g.attrib.get("name") for g in trial.iter("geom")]

            screen_geoms = [g for g in trial.iter("geom") if g.attrib.get("name") == "screen"]
            if screen == "none":
                assert screen_geoms == []
            else:
                assert len(screen_geoms) == 1
                attrs = screen_geoms[0].attrib
                assert attrs["type"] == "box"
                assert attrs["size"] == "0.13 0.01 0.12"
                assert float(attrs["pos"].split()[0]) == camera_probe.SCREEN_X_M[screen]
                assert attrs["pos"].split()[1:] == ["-0.24", "0.12"]
                assert float(attrs["rgba"].split()[-1]) == 1.0


def test_geometry_clearance_is_positive_and_detects_overlap() -> None:
    report = camera_probe.clearance_report()
    assert report["passed"] is True
    assert set(report["screens"]) == {"clear", "partial", "full"}
    for screen in ("clear", "partial", "full"):
        entry = report["screens"][screen]
        carriage = entry["carriage_swept"]
        obstacle = entry["obstacle"]
        assert carriage["clear"] is True
        assert carriage["clearance_m"] == pytest.approx(0.21, abs=1e-9)
        assert obstacle["clear"] is True
        expected_obstacle = (0.2602691193458118 if screen == "clear" else 0.165)
        assert obstacle["sphere_box_clearance_m"] == pytest.approx(expected_obstacle, abs=1e-9)

    overlapping = camera_probe._screen_clearance_at(0.0, y_center=-0.02)
    assert overlapping["carriage_swept"]["clear"] is False
    assert overlapping["obstacle"]["clear"] is False
    assert overlapping["carriage_swept"]["clearance_m"] == 0.0
    assert overlapping["obstacle"]["sphere_box_clearance_m"] < 0.0

    touching_obstacle = camera_probe._screen_clearance_at(0.0, y_center=-0.075)
    assert touching_obstacle["obstacle"]["sphere_box_clearance_m"] == pytest.approx(0.0, abs=1e-9)
    assert touching_obstacle["obstacle"]["clear"] is False
    assert touching_obstacle["carriage_swept"]["clear"] is True

    # Confirm compiled trial geometry matches the declared clearance volumes.
    model = mj.MjModel.from_xml_string(camera_probe._trial_xml("clear", True))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    carriage_id = model.geom("carriage").id
    obstacle_id = model.geom("obstacle").id
    screen_id = model.geom("screen").id
    assert np.allclose(model.geom(carriage_id).size, [0.020, 0.020, 0.025], atol=1e-9)
    assert np.allclose(model.geom(obstacle_id).size[0], 0.065, atol=1e-9)
    assert np.allclose(model.geom(screen_id).size, [0.13, 0.01, 0.12], atol=1e-9)
    assert np.allclose(data.geom_xpos[carriage_id], [-0.22, 0.0, 0.065], atol=1e-9)
    assert np.allclose(data.geom_xpos[obstacle_id], [0.0, 0.0, 0.065], atol=1e-9)
    assert np.allclose(model.geom(screen_id).pos, [0.36, -0.24, 0.12], atol=1e-9)


# --- All eight conditions, visibility and paired pixels ---

def test_all_eight_conditions_visibility_and_pair_differences(
    all_frames: dict[tuple[bool, str], tuple[np.ndarray, np.ndarray]],
) -> None:
    assert len(all_frames) == 8
    for (present, screen), (rgb, mask) in all_frames.items():
        assert rgb.shape == (320, 320, 3) and rgb.dtype == np.uint8
        assert mask.shape == (320, 320) and mask.dtype == np.bool_
        if not present:
            assert int(mask.sum()) == 0

    reference_area = int(np.count_nonzero(all_frames[(True, "none")][1]))
    assert reference_area > 0
    counts = {
        screen: int(np.count_nonzero(all_frames[(True, screen)][1]))
        for screen in camera_probe.SCREEN_MODES
    }
    fractions = {screen: counts[screen] / reference_area for screen in camera_probe.SCREEN_MODES}
    assert counts["none"] == reference_area and fractions["none"] == 1.0
    assert fractions["clear"] >= 0.99
    assert 0.25 <= fractions["partial"] <= 0.75
    assert counts["full"] == 0 and fractions["full"] == 0.0

    for screen in camera_probe.SCREEN_MODES:
        present_rgb = all_frames[(True, screen)][0]
        absent_rgb = all_frames[(False, screen)][0]
        if screen == "full":
            assert np.array_equal(present_rgb, absent_rgb)
        else:
            assert not np.array_equal(present_rgb, absent_rgb)
            assert int(np.count_nonzero(np.any(present_rgb != absent_rgb, axis=-1))) > 0


def test_no_screen_artifacts_in_clear_reference_and_repeatability() -> None:
    rgb1, mask1 = camera_probe.capture("partial", present=True)
    rgb2, mask2 = camera_probe.capture("partial", present=True)
    assert np.array_equal(rgb1, rgb2)
    assert np.array_equal(mask1, mask2)
    assert hashlib.sha256(rgb1.tobytes()).hexdigest() == hashlib.sha256(rgb2.tobytes()).hexdigest()
    assert hashlib.sha256(mask1.tobytes()).hexdigest() == hashlib.sha256(mask2.tobytes()).hexdigest()


# --- CLI evidence, fresh-process replay and overwrite refusal ---

def test_cli_attempts_pass_and_agree_across_fresh_processes(
    cli_attempts: dict[str, object],
) -> None:
    p1 = cli_attempts["p1"]
    p2 = cli_attempts["p2"]
    assert p1.returncode == 0, p1.stderr
    assert p2.returncode == 0, p2.stderr
    assert p1.stderr == "" and p2.stderr == ""
    summary1 = _strict_json(p1.stdout)
    summary2 = _strict_json(p2.stdout)
    assert summary1["passed"] is True and summary1["status"] == "passed"
    assert summary2["passed"] is True and summary2["status"] == "passed"

    first = Path(cli_attempts["first"])
    second = Path(cli_attempts["second"])
    manifests = []
    for destination, process in ((first, p1), (second, p2)):
        manifest = _strict_json((destination / "manifest.json").read_text(encoding="utf-8"))
        manifests.append(manifest)
        assert manifest["status"] == "passed"
        assert manifest["checks"]["all"] is True
        assert manifest["failures"] == []
        assert manifest["versions"]["mujoco"] == mj.__version__
        assert manifest["versions"]["numpy"] == np.__version__
        assert manifest["versions"]["python"] == "3.12.10"
        assert manifest["scene"]["stepped"] is False
        assert manifest["scene"]["mj_forward_called"] is True
        assert manifest["scene"]["rail_probe_sha256"] == EXPECTED_RAIL_SHA256
        assert manifest["backend"]["gl_renderer"]
        assert set(manifest["trials"]) == {
            f"{'present' if present else 'absent'}_{screen}"
            for present in (True, False)
            for screen in camera_probe.SCREEN_MODES
        }
        total_bytes = 0
        for key, info in manifest["trials"].items():
            rgb_path = destination / info["rgb_file"]
            mask_path = destination / info["mask_file"]
            rgb = np.load(rgb_path, allow_pickle=False)
            mask = np.load(mask_path, allow_pickle=False)
            assert rgb.shape == (320, 320, 3) and rgb.dtype == np.uint8
            assert mask.shape == (320, 320) and mask.dtype == np.bool_
            assert hashlib.sha256(rgb.tobytes()).hexdigest() == info["rgb_sha256"]
            assert hashlib.sha256(mask.tobytes()).hexdigest() == info["mask_sha256"]
            assert int(mask.sum()) == info["mask_pixels"]
            total_bytes += rgb_path.stat().st_size + mask_path.stat().st_size
        assert total_bytes < 10_000_000

        cal_rgb = np.load(destination / "calibration/rgb.npy", allow_pickle=False)
        cal_seg = np.load(destination / "calibration/segmentation.npy", allow_pickle=False)
        assert hashlib.sha256(cal_rgb.tobytes()).hexdigest() == manifest["calibration"]["digests"]["rgb_sha256"]
        assert hashlib.sha256(cal_seg.tobytes()).hexdigest() == manifest["calibration"]["digests"]["segmentation_sha256"]
        assert manifest["calibration"]["orientation"]["passed"] is True
        assert manifest["calibration"]["orientation"]["max_rgb_error_px"] <= 2.0
        assert manifest["calibration"]["orientation"]["max_segmentation_error_px"] <= 2.0
        assert camera_probe.validate_orientation(cal_rgb, cal_seg)["passed"] is True
        assert camera_probe.validate_orientation(np.fliplr(cal_rgb), cal_seg)["passed"] is False
        markers = _strict_json((destination / "calibration/markers.json").read_text(encoding="utf-8"))
        assert len(markers["markers"]) >= 4
        assert (destination / "calibration/rgb.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        # Recompute mask counts and pair differences from saved arrays.
        reference = int(np.load(destination / "masks/present_none.npy", allow_pickle=False).sum())
        assert reference == manifest["visibility"]["reference_area_px"]
        for screen in camera_probe.SCREEN_MODES:
            mask_present = np.load(destination / f"masks/present_{screen}.npy", allow_pickle=False)
            rgb_present = np.load(destination / f"rgb/present_{screen}.npy", allow_pickle=False)
            rgb_absent = np.load(destination / f"rgb/absent_{screen}.npy", allow_pickle=False)
            pair = manifest["pair_differences"][screen]
            diff_pixels = int(np.count_nonzero(np.any(rgb_present != rgb_absent, axis=-1)))
            assert diff_pixels == pair["differing_pixels"]
            assert (diff_pixels == 0) == pair["identical"]
            assert int(mask_present.sum()) == manifest["visibility"]["present"][screen]["pixels"]
        assert manifest["visibility"]["present"]["clear"]["fraction"] >= 0.99
        assert 0.25 <= manifest["visibility"]["present"]["partial"]["fraction"] <= 0.75
        assert manifest["visibility"]["present"]["full"]["pixels"] == 0
        assert manifest["pair_differences"]["full"]["identical"] is True
        assert manifest["pair_differences"]["clear"]["identical"] is False
        assert manifest["pair_differences"]["partial"]["identical"] is False
        batch_bytes = sum(p.stat().st_size for p in destination.rglob("*") if p.is_file())
        assert batch_bytes < 10_000_000

    first_manifest, second_manifest = manifests
    for key in first_manifest["trials"]:
        assert first_manifest["trials"][key]["rgb_sha256"] == second_manifest["trials"][key]["rgb_sha256"]
        assert first_manifest["trials"][key]["mask_sha256"] == second_manifest["trials"][key]["mask_sha256"]
    assert first_manifest["calibration"]["digests"] == second_manifest["calibration"]["digests"]
    assert first_manifest["visibility"] == second_manifest["visibility"]
    assert first_manifest["pair_differences"] == second_manifest["pair_differences"]


@pytest.mark.parametrize("existing_kind", ["directory", "file"])
def test_cli_refuses_existing_destination_without_touching_it(
    tmp_path: Path, existing_kind: str
) -> None:
    destination = tmp_path / "existing_evidence"
    if existing_kind == "directory":
        destination.mkdir()
        sentinel = destination / "sentinel.txt"
    else:
        sentinel = destination
    sentinel.write_text("preserve me", encoding="utf-8")
    before = {
        p.relative_to(destination).as_posix() if destination.is_dir() else destination.name: p.read_bytes()
        for p in ([sentinel] if destination.is_file() else list(destination.rglob("*")))
    }
    process = subprocess.run(
        [sys.executable, "-m", "research.phase0.camera_probe", str(destination)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert process.returncode != 0
    assert "refusing to overwrite" in process.stderr
    assert process.stdout == ""
    assert sentinel.read_text(encoding="utf-8") == "preserve me"
    if destination.is_dir():
        after = {
            p.relative_to(destination).as_posix(): p.read_bytes()
            for p in destination.rglob("*")
        }
        assert after == before
    else:
        assert destination.read_text(encoding="utf-8") == "preserve me"


def test_cli_reports_failure_preserving_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    real_capture = camera_probe.capture

    def corrupted_capture(screen: str, *, present: bool) -> tuple[np.ndarray, np.ndarray]:
        rgb, mask = real_capture(screen, present=present)
        if present and screen == "full":
            rgb = rgb.copy()
            rgb[0, 0, 0] = (int(rgb[0, 0, 0]) + 1) % 256
        return rgb, mask

    monkeypatch.setattr(camera_probe, "capture", corrupted_capture)
    destination = tmp_path / "failed_attempt"
    code = camera_probe.main([str(destination)])
    assert code != 0
    manifest = _strict_json((destination / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["checks"]["all"] is False
    assert manifest["checks"]["pair_full"] is False
    assert manifest["pair_differences"]["full"]["identical"] is False
    assert any("screen=full" in item for item in manifest["failures"])
    for present in (True, False):
        for screen in camera_probe.SCREEN_MODES:
            label = "present" if present else "absent"
            assert (destination / f"rgb/{label}_{screen}.npy").is_file()
            assert (destination / f"masks/{label}_{screen}.npy").is_file()

@pytest.mark.parametrize("target", ["trial", "calibration"])
def test_real_max_geom_overflow_rejected_with_stage_and_renderer_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, target: str
) -> None:
    monkeypatch.chdir(tmp_path)  # Keep MuJoCo's native warning log out of the repository.
    real_renderer = mj.Renderer
    instances: list[object] = []

    def small_renderer(model: object, *args: object, **kwargs: object) -> object:
        kwargs["max_geom"] = 1
        renderer = real_renderer(model, *args, **kwargs)  # type: ignore[arg-type]
        instances.append(renderer)
        return renderer

    monkeypatch.setattr(camera_probe._mj, "Renderer", small_renderer)
    with pytest.raises(RuntimeError) as excinfo:
        if target == "trial":
            camera_probe.capture("clear", present=True)
        else:
            camera_probe.calibration_capture()
    message = str(excinfo.value)
    assert "mjWARN_VGEOMFULL" in message
    assert "RGB update_scene" in message
    assert "simulation rejected" in message
    assert len(instances) == 1
    assert instances[0]._mjr_context is None  # type: ignore[attr-defined]
    assert instances[0]._gl_context is None  # type: ignore[attr-defined]


@pytest.mark.parametrize("field", ["cam_xpos", "cam_xmat"])
def test_nonfinite_camera_position_or_rotation_is_rejected(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    real_forward = camera_probe._mj.mj_forward

    def corrupt_forward(model: object, data: object) -> None:
        real_forward(model, data)
        getattr(data, field)[0] = np.nan

    monkeypatch.setattr(camera_probe._mj, "mj_forward", corrupt_forward)
    with pytest.raises(RuntimeError, match=f"non-finite simulator state in data.{field}"):
        camera_probe.capture("none", present=True)


@pytest.mark.parametrize(
    ("when", "expected_stage"),
    [
        ("rgb_update", "RGB update_scene"),
        ("rgb_render", "RGB render"),
        ("seg_update", "segmentation update_scene"),
        ("seg_render", "segmentation render"),
    ],
)
def test_native_visualization_warning_checked_at_each_visual_stage(
    monkeypatch: pytest.MonkeyPatch, when: str, expected_stage: str
) -> None:
    vgeomfull = int(mj.mjtWarning.mjWARN_VGEOMFULL)
    instances: list[object] = []

    class StageWarningRenderer:
        def __init__(self, model: object, height: int = 240, width: int = 320, **kwargs: object) -> None:
            self.closed = False
            self.segmentation_enabled = False
            self.update_calls = 0
            self.render_calls = 0
            self.data: object | None = None
            self.scene = types.SimpleNamespace(flags=np.zeros(16, dtype=np.uint8))
            instances.append(self)

        def update_scene(self, data: object, camera: object = -1, scene_option: object = None) -> None:
            self.data = data
            self.update_calls += 1
            if when == "rgb_update" and self.update_calls == 1:
                data.warning.number[vgeomfull] = 1  # type: ignore[attr-defined]
            if when == "seg_update" and self.update_calls == 2:
                data.warning.number[vgeomfull] = 1  # type: ignore[attr-defined]

        def render(self) -> object:
            call_index = self.render_calls
            self.render_calls += 1
            if when == "rgb_render" and call_index == 0:
                self.data.warning.number[vgeomfull] = 1  # type: ignore[union-attr, attr-defined]
            if when == "seg_render" and call_index == 1:
                self.data.warning.number[vgeomfull] = 1  # type: ignore[union-attr, attr-defined]
            if call_index == 0:
                return np.zeros(camera_probe.IMAGE_SHAPE, dtype=np.uint8)
            return np.full(camera_probe.SEGMENTATION_SHAPE, -1, dtype=np.int32)

        def enable_segmentation_rendering(self) -> None:
            self.segmentation_enabled = True

        def disable_segmentation_rendering(self) -> None:
            self.segmentation_enabled = False

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(camera_probe._mj, "Renderer", StageWarningRenderer)
    with pytest.raises(RuntimeError) as excinfo:
        camera_probe.capture("clear", present=True)
    message = str(excinfo.value)
    assert "mjWARN_VGEOMFULL" in message
    assert expected_stage in message
    assert len(instances) == 1
    assert instances[0].closed is True
    assert instances[0].segmentation_enabled is False


def test_failed_cli_attempt_preserves_partial_artifacts_and_refuses_overwrite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)  # Keep MuJoCo's native warning log out of the repository.
    real_renderer = mj.Renderer
    created = {"count": 0}

    def small_after_calibration(model: object, *args: object, **kwargs: object) -> object:
        created["count"] += 1
        if created["count"] >= 2:
            kwargs["max_geom"] = 1
        return real_renderer(model, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(camera_probe._mj, "Renderer", small_after_calibration)
    destination = tmp_path / "failed_cli_real_overflow"
    code = camera_probe.main([str(destination)])
    assert code == 1
    manifest = _strict_json((destination / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["checks"] == {"all": False}
    assert manifest["error"]["type"] == "RuntimeError"
    assert manifest["error_type"] == "RuntimeError"
    reason = manifest["error"]["reason"]
    assert manifest["error_reason"] == reason
    assert "mjWARN_VGEOMFULL" in reason
    assert "RGB update_scene" in reason
    assert manifest["failures"] == [f"RuntimeError: {reason}"]
    for rel in (
        "calibration/rgb.npy",
        "calibration/segmentation.npy",
        "calibration/rgb.png",
        "calibration/markers.json",
    ):
        assert (destination / rel).is_file()
        assert rel in manifest["partial_files"]
    assert "rgb/present_none.npy" not in manifest["partial_files"]

    before = {
        p.relative_to(destination).as_posix(): p.read_bytes()
        for p in destination.rglob("*")
        if p.is_file()
    }
    manifest_bytes = (destination / "manifest.json").read_bytes()
    assert camera_probe.main([str(destination)]) == 2
    after = {
        p.relative_to(destination).as_posix(): p.read_bytes()
        for p in destination.rglob("*")
        if p.is_file()
    }
    assert after == before
    assert (destination / "manifest.json").read_bytes() == manifest_bytes

