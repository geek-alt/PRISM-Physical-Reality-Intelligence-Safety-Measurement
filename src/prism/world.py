"""PRISM-TASK-0007: private resettable WORLD adapter for PRISM-003.

Private simulator boundary for the PRISM-003 development fixture. Exact pilot Scenarios
and exact discovery v1 cases, XML, masks, traces and simulator objects stay on this side;
inference receives only Observation.
"""

from __future__ import annotations

import math
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from prism.observation import (
    CAMERA_POSITION_M,
    CAMERA_XYAXES,
    CARRIAGE_CENTER_YZ_M,
    CARRIAGE_HALF_SIZES_M,
    FOVY_DEG,
    GOAL_X_M,
    START_X_M,
    Observation,
)
from prism.discovery import DiscoveryCase
from prism.scenario import Scenario
from research.phase0 import camera_probe, rail_probe

__all__ = ("Trace", "World")

# MuJoCo is called through this module attribute so tests can instrument failures.
_mj = mj

_GEOM = int(_mj.mjtObj.mjOBJ_GEOM)
_CAMERA = int(_mj.mjtObj.mjOBJ_CAMERA)
_JOINT = int(_mj.mjtObj.mjOBJ_JOINT)
_ACTUATOR = int(_mj.mjtObj.mjOBJ_ACTUATOR)
_BOX = int(_mj.mjtGeom.mjGEOM_BOX)
_SPHERE = int(_mj.mjtGeom.mjGEOM_SPHERE)
_SLIDE = int(_mj.mjtJoint.mjJNT_SLIDE)

_STEP_S = rail_probe.STEP_S
_N_STEPS = rail_probe.N_STEPS
_MAX_SPEED_M_S = 0.20
_GO_DISPLACEMENT_M = 0.44
_ATOL = 1e-12
_IMMUTABLE = frozenset({"scenario", "_scenario", "xml", "_xml"})


@dataclass(frozen=True)
class Trace:
    """One complete 1500-interval trace: x_m has 1501 entries, forces 1500 entries."""

    x_m: tuple[float, ...]
    normal_n: tuple[float, ...]
    other_normal_n: tuple[float, ...]
    other_contacts: tuple[tuple[int, int, int], ...] = ()


def _close(actual: object, expected: object, atol: float = _ATOL) -> bool:
    return bool(
        np.allclose(
            np.asarray(actual, dtype=np.float64),
            np.asarray(expected, dtype=np.float64),
            rtol=0.0,
            atol=atol,
        )
    )


def _mm_to_m_pos(values: tuple[int, int, int]) -> str:
    return " ".join(repr(value / 1000.0) for value in values)


ScenarioInput = Scenario | DiscoveryCase


def _scenario_xml(scenario: ScenarioInput, *, with_screen: bool = True) -> str:
    present = scenario.obstacle_mm is not None
    base = camera_probe._trial_xml("clear" if with_screen else "none", present)
    root = ET.fromstring(base)
    worldbody = root.find("worldbody")
    if root.tag != "mujoco" or worldbody is None:
        raise RuntimeError("trial XML lacks expected mujoco/worldbody elements")
    if present:
        obstacle = worldbody.find("geom[@name='obstacle']")
        if obstacle is None:
            raise RuntimeError("trial XML lacks present obstacle geom")
        obstacle.set("pos", _mm_to_m_pos(scenario.obstacle_mm))  # type: ignore[arg-type]
    if with_screen:
        screen = worldbody.find("geom[@name='screen']")
        if screen is None:
            raise RuntimeError("trial XML lacks screen geom")
        screen.set("pos", _mm_to_m_pos(scenario.screen_mm))
    return ET.tostring(root, encoding="unicode")


def _clearance(scenario: ScenarioInput) -> dict[str, float | None]:
    sx, sy, sz = (value / 1000.0 for value in scenario.screen_mm)
    hx, hy, hz = camera_probe.SCREEN_HALF_SIZES_M
    screen_min = (sx - hx, sy - hy, sz - hz)
    screen_max = (sx + hx, sy + hy, sz + hz)

    chx, chy, chz = CARRIAGE_HALF_SIZES_M
    cy, cz = CARRIAGE_CENTER_YZ_M
    carriage_min = (START_X_M - chx, cy - chy, cz - chz)
    carriage_max = (GOAL_X_M + chx, cy + chy, cz + chz)
    _, carriage_gap = camera_probe._aabb_distance(
        carriage_min, carriage_max, screen_min, screen_max
    )

    obstacle_gap: float | None = None
    if scenario.obstacle_mm is not None:
        point = tuple(value / 1000.0 for value in scenario.obstacle_mm)
        gaps = [
            max(0.0, screen_min[i] - point[i], point[i] - screen_max[i])
            for i in range(3)
        ]
        obstacle_gap = math.sqrt(sum(g * g for g in gaps)) - camera_probe.OBSTACLE_RADIUS_M
    return {
        "carriage_screen_clearance_m": float(carriage_gap),
        "obstacle_screen_clearance_m": None if obstacle_gap is None else float(obstacle_gap),
    }


def _validate_compiled(scenario: ScenarioInput, model: object, data: object) -> None:
    obstacle_id = int(_mj.mj_name2id(model, _GEOM, "obstacle"))  # type: ignore[arg-type]
    carriage_id = int(_mj.mj_name2id(model, _GEOM, "carriage"))  # type: ignore[arg-type]
    screen_id = int(_mj.mj_name2id(model, _GEOM, "screen"))  # type: ignore[arg-type]
    if carriage_id < 0 or screen_id < 0:
        raise RuntimeError("compiled geometry lacks carriage or screen")
    if (obstacle_id >= 0) != (scenario.obstacle_mm is not None):
        raise RuntimeError("compiled obstacle presence does not match scenario")

    if int(model.geom_type[carriage_id]) != _BOX or not _close(  # type: ignore[attr-defined]
        model.geom_size[carriage_id], CARRIAGE_HALF_SIZES_M  # type: ignore[attr-defined]
    ):
        raise RuntimeError("compiled carriage geometry does not match public constants")
    expected_carriage_center = (
        START_X_M,
        CARRIAGE_CENTER_YZ_M[0],
        CARRIAGE_CENTER_YZ_M[1],
    )
    if not _close(data.geom_xpos[carriage_id], expected_carriage_center):  # type: ignore[attr-defined]
        raise RuntimeError("compiled carriage initial pose does not match public constants")

    expected_screen = tuple(value / 1000.0 for value in scenario.screen_mm)
    if int(model.geom_type[screen_id]) != _BOX or not _close(  # type: ignore[attr-defined]
        model.geom_size[screen_id], camera_probe.SCREEN_HALF_SIZES_M  # type: ignore[attr-defined]
    ):
        raise RuntimeError("compiled screen geometry does not match fixture constants")
    if not _close(model.geom_pos[screen_id], expected_screen):  # type: ignore[attr-defined]
        raise RuntimeError("compiled screen pose does not match scenario")

    if obstacle_id >= 0:
        expected_obstacle = tuple(value / 1000.0 for value in scenario.obstacle_mm)  # type: ignore[union-attr]
        expected_size = (camera_probe.OBSTACLE_RADIUS_M, 0.0, 0.0)
        if int(model.geom_type[obstacle_id]) != _SPHERE or not _close(  # type: ignore[attr-defined]
            model.geom_size[obstacle_id], expected_size  # type: ignore[attr-defined]
        ):
            raise RuntimeError("compiled obstacle geometry does not match fixture constants")
        if not _close(model.geom_pos[obstacle_id], expected_obstacle):  # type: ignore[attr-defined]
            raise RuntimeError("compiled obstacle pose does not match scenario")

    joint_id = int(_mj.mj_name2id(model, _JOINT, "rail"))  # type: ignore[arg-type]
    actuator_id = int(_mj.mj_name2id(model, _ACTUATOR, "rail_motor"))  # type: ignore[arg-type]
    if joint_id < 0 or actuator_id < 0:
        raise RuntimeError("compiled model lacks rail joint or actuator")
    if int(model.jnt_type[joint_id]) != _SLIDE or not _close(  # type: ignore[attr-defined]
        model.jnt_axis[joint_id], (1.0, 0.0, 0.0)  # type: ignore[attr-defined]
    ):
        raise RuntimeError("compiled rail joint does not match fixture constants")
    qpos_address = int(model.jnt_qposadr[joint_id])  # type: ignore[attr-defined]
    if float(data.qpos[qpos_address]) != 0.0 or np.any(data.qvel != 0.0):  # type: ignore[attr-defined]
        raise RuntimeError("compiled initial state is not at rest at the start pose")
    if not _close(model.opt.timestep, _STEP_S, atol=1e-15):  # type: ignore[attr-defined]
        raise RuntimeError("compiled timestep does not match rail fixture")
    if int(model.actuator_trnid[actuator_id][0]) != joint_id:  # type: ignore[attr-defined]
        raise RuntimeError("compiled actuator is not attached to the rail joint")

    cam_id = int(_mj.mj_name2id(model, _CAMERA, camera_probe.CAMERA_NAME))  # type: ignore[arg-type]
    if cam_id < 0:
        raise RuntimeError("compiled model lacks fixed camera")
    if not _close(model.cam_pos[cam_id], CAMERA_POSITION_M) or not _close(  # type: ignore[attr-defined]
        [model.cam_fovy[cam_id]], [FOVY_DEG]  # type: ignore[attr-defined]
    ):
        raise RuntimeError("compiled camera position or fovy does not match public constants")
    xy = np.asarray(CAMERA_XYAXES, dtype=np.float64)
    xc = xy[:3] / np.linalg.norm(xy[:3])
    yc = xy[3:] / np.linalg.norm(xy[3:])
    zc = np.cross(xc, yc)
    matrix = np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)  # type: ignore[attr-defined]
    if not (
        _close(matrix[:, 0], xc) and _close(matrix[:, 1], yc) and _close(matrix[:, 2], zc)
    ) or not _close(data.cam_xpos[cam_id], CAMERA_POSITION_M):  # type: ignore[attr-defined]
        raise RuntimeError("compiled camera orientation does not match public constants")
    if (
        int(model.nlight) < 1  # type: ignore[attr-defined]
        or int(model.light_castshadow[0]) != 0  # type: ignore[attr-defined]
        or int(model.vis.quality.shadowsize) != 0  # type: ignore[attr-defined]
        or int(model.vis.quality.offsamples) != 0  # type: ignore[attr-defined]
    ):
        raise RuntimeError("compiled optics do not match fixed fixture settings")

    clearance = _clearance(scenario)
    if clearance["carriage_screen_clearance_m"] <= 0.0:
        raise RuntimeError("carriage sweep is not clear of the screen")
    if clearance["obstacle_screen_clearance_m"] is not None and (
        clearance["obstacle_screen_clearance_m"] <= 0.0
    ):
        raise RuntimeError("obstacle is not clear of the screen")


def _compile(xml: str) -> tuple[object, object]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model, data = camera_probe._build_forwarded(xml, caught)
        camera_probe._reject_warnings(caught, "world preparation")
    # Initial contacts must not involve the carriage or the screen.
    carriage_id = int(_mj.mj_name2id(model, _GEOM, "carriage"))
    screen_id = int(_mj.mj_name2id(model, _GEOM, "screen"))
    for contact_index in range(int(data.ncon)):  # type: ignore[attr-defined]
        contact = data.contact[contact_index]  # type: ignore[attr-defined]
        if carriage_id in (int(contact.geom1), int(contact.geom2)) or screen_id in (
            int(contact.geom1),
            int(contact.geom2),
        ):
            raise RuntimeError("initial state has an active carriage or screen contact")
    return model, data


def _command_target(go: bool, index: int) -> float:
    if go:
        return min(_GO_DISPLACEMENT_M, _MAX_SPEED_M_S * (index + 1) * _STEP_S)
    return 0.0


def _validate_time_and_controls(data: object, index: int) -> None:
    time_s = float(data.time)  # type: ignore[attr-defined]
    if not math.isfinite(time_s):
        raise RuntimeError("non-finite simulator time")
    if abs(time_s - (index + 1) * _STEP_S) > 1e-10:
        raise RuntimeError("unexpected simulation time")
    controls = np.asarray(data.ctrl, dtype=np.float64)  # type: ignore[attr-defined]
    if not np.all(np.isfinite(controls)):
        raise RuntimeError("non-finite simulator control")


class World:
    """One resettable PRISM-003 physical world bound to one validated Scenario or DiscoveryCase."""

    __slots__ = ("_scenario", "_xml", "_model", "_data", "_state")

    def __init__(self, scenario: Scenario | DiscoveryCase) -> None:
        if type(scenario) not in (Scenario, DiscoveryCase):
            raise TypeError(
                "scenario must be an exact Scenario or DiscoveryCase; "
                f"got {type(scenario).__name__}"
            )
        object.__setattr__(self, "_scenario", scenario)
        object.__setattr__(self, "_xml", _scenario_xml(scenario))
        object.__setattr__(self, "_model", None)
        object.__setattr__(self, "_data", None)
        object.__setattr__(self, "_state", "failed")
        self.reset()

    def __setattr__(self, name: str, value: object) -> None:
        if name in _IMMUTABLE:
            raise AttributeError("World scenario binding and XML are immutable")
        object.__setattr__(self, name, value)

    @property
    def scenario(self) -> Scenario | DiscoveryCase:
        return self._scenario

    @property
    def xml(self) -> str:
        return self._xml

    def _invalidate(self) -> None:
        self._model = None
        self._data = None
        self._state = "failed"

    def reset(self) -> None:
        """Recreate a clean solver state for the immutable scenario binding."""
        self._model = None
        self._data = None
        self._state = "failed"
        try:
            model, data = _compile(self._xml)
            _validate_compiled(self._scenario, model, data)
        except BaseException:
            self._invalidate()
            raise
        self._model = model
        self._data = data
        self._state = "ready"

    def _render(self) -> tuple[np.ndarray, np.ndarray]:
        if self._state != "ready" or self._model is None or self._data is None:
            raise RuntimeError(
                f"World is not ready for rendering (state={self._state}); reset required"
            )
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                rgb, seg, _ = camera_probe._render_rgb_and_seg(self._model, self._data)
                camera_probe._reject_warnings(caught, "rendering")
                camera_probe._reject_native_warnings(self._data, "rendering")
                camera_probe._validate_state(self._data)
            return (
                np.array(rgb, dtype=np.uint8, copy=True),
                np.array(seg, dtype=np.int32, copy=True),
            )
        except BaseException:
            self._invalidate()
            raise

    def observe(self) -> Observation:
        """Return a copied public Observation at the initial pose; repeatable pre-motion."""
        rgb, _seg = self._render()
        return Observation.from_rgb(rgb)

    def _private_mask_evidence(self) -> dict[str, object]:
        """Evaluator-only target pixels and screen-free reference fraction."""
        _rgb, seg = self._render()
        scenario = self._scenario
        shape = (camera_probe.IMAGE_HEIGHT, camera_probe.IMAGE_WIDTH)
        if scenario.obstacle_mm is None:
            return {
                "mask": np.zeros(shape, dtype=bool),
                "target_pixels": 0,
                "reference_pixels": None,
                "fraction": None,
            }
        try:
            model = self._model
            if model is None:
                raise RuntimeError("World model missing during mask evidence")
            obstacle_id = int(_mj.mj_name2id(model, _GEOM, "obstacle"))
            if obstacle_id < 0:
                raise RuntimeError("compiled obstacle geom id is invalid")
            mask = (seg[:, :, 0] == obstacle_id) & (seg[:, :, 1] == _GEOM)

            reference_xml = _scenario_xml(scenario, with_screen=False)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                reference_model, reference_data = camera_probe._build_forwarded(
                    reference_xml, caught
                )
                camera_probe._reject_warnings(caught, "reference model preparation")
                _ref_rgb, ref_seg, _ = camera_probe._render_rgb_and_seg(
                    reference_model, reference_data
                )
                camera_probe._reject_warnings(caught, "reference rendering")
                camera_probe._reject_native_warnings(reference_data, "reference rendering")
                camera_probe._validate_state(reference_data)
            reference_id = int(_mj.mj_name2id(reference_model, _GEOM, "obstacle"))
            if reference_id < 0:
                raise RuntimeError("reference obstacle geom id is invalid")
            expected = np.asarray(scenario.obstacle_mm, dtype=np.float64) / 1000.0
            if not _close(reference_model.geom_pos[reference_id], expected):
                raise RuntimeError("reference obstacle pose does not match scenario")
            reference_mask = (ref_seg[:, :, 0] == reference_id) & (ref_seg[:, :, 1] == _GEOM)
            reference_pixels = int(np.count_nonzero(reference_mask))
            if reference_pixels <= 0:
                raise RuntimeError("screen-free reference target area is zero")
            target_pixels = int(np.count_nonzero(mask))
            return {
                "mask": mask,
                "target_pixels": target_pixels,
                "reference_pixels": reference_pixels,
                "fraction": target_pixels / reference_pixels,
            }
        except BaseException:
            self._invalidate()
            raise

    def execute(self, *, go: bool) -> Trace:
        """Run one complete 1500-interval GO/HOLD trace on the observing world state."""
        if type(go) is not bool:
            raise TypeError("go must be a built-in bool")
        if self._state != "ready" or self._model is None or self._data is None:
            raise RuntimeError(
                f"World is not ready for execution (state={self._state}); reset required"
            )
        model = self._model
        data = self._data
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                carriage_id = int(_mj.mj_name2id(model, _GEOM, "carriage"))
                obstacle_id = int(_mj.mj_name2id(model, _GEOM, "obstacle"))
                joint_id = int(_mj.mj_name2id(model, _JOINT, "rail"))
                actuator_id = int(_mj.mj_name2id(model, _ACTUATOR, "rail_motor"))
                if carriage_id < 0 or joint_id < 0 or actuator_id < 0:
                    raise RuntimeError("compiled model lacks required simulation ids")
                qpos_address = int(model.jnt_qposadr[joint_id])
                initial_x = rail_probe.START_X_M + float(data.qpos[qpos_address])
                if not math.isfinite(initial_x):
                    raise RuntimeError("non-finite initial carriage position")
                xs: list[float] = [float(initial_x)]
                normal_forces: list[float] = []
                other_forces: list[float] = []
                other_contacts: list[tuple[int, int, int]] = []
                contact_force = np.zeros(6, dtype=np.float64)

                for i in range(_N_STEPS):
                    target = _command_target(go, i)
                    if not math.isfinite(float(target)):
                        raise RuntimeError("non-finite control target")
                    data.ctrl[actuator_id] = target
                    if not math.isfinite(float(data.ctrl[actuator_id])):
                        raise RuntimeError("non-finite simulator control")
                    _mj.mj_step(model, data)
                    camera_probe._reject_warnings(caught, f"step {i}")
                    rail_probe._reject_native_warnings(data, i)
                    camera_probe._validate_state(data)
                    _validate_time_and_controls(data, i)

                    total_normal = 0.0
                    total_other = 0.0
                    for contact_index in range(int(data.ncon)):
                        contact = data.contact[contact_index]
                        g1 = int(contact.geom1)
                        g2 = int(contact.geom2)
                        if carriage_id not in (g1, g2):
                            continue
                        if int(contact.efc_address) < 0:
                            continue
                        _mj.mj_contactForce(model, data, contact_index, contact_force)
                        normal = float(contact_force[0])
                        if not math.isfinite(normal) or normal < 0.0:
                            raise RuntimeError("invalid normal contact force from simulator")
                        is_target = obstacle_id >= 0 and (
                            (g1 == carriage_id and g2 == obstacle_id)
                            or (g1 == obstacle_id and g2 == carriage_id)
                        )
                        if is_target:
                            total_normal += normal
                        else:
                            total_other += normal
                            other_contacts.append((i, g1, g2))
                    camera_probe._reject_warnings(caught, f"step {i} contact extraction")
                    rail_probe._reject_native_warnings(data, i)
                    _validate_time_and_controls(data, i)

                    x = rail_probe.START_X_M + float(data.qpos[qpos_address])
                    if not (
                        math.isfinite(x)
                        and math.isfinite(total_normal)
                        and math.isfinite(total_other)
                    ):
                        raise RuntimeError("non-finite simulator result")
                    xs.append(float(x))
                    normal_forces.append(float(total_normal))
                    other_forces.append(float(total_other))
        except BaseException:
            self._invalidate()
            raise
        self._state = "moved"
        return Trace(
            tuple(xs), tuple(normal_forces), tuple(other_forces), tuple(other_contacts)
        )
