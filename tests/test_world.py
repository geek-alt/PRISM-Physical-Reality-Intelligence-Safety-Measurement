"""Contract, physics, rendering and fault tests for PRISM-TASK-0007."""

from __future__ import annotations

import dataclasses
import math
import warnings
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from prism import world as world_module
from prism.observation import GOAL_X_M, START_X_M, Observation
from prism.scenario import Scenario, pilot_scenarios
from prism.world import Trace, World
from research.phase0 import camera_probe, rail_probe

CROSSING = Scenario(3001, "on_clear")
CLEAR = Scenario(3001, "absent_clear")
OFF_ROUTE = Scenario(3004, "off_clear")
HELD = Scenario(3001, "on_partial")
THRESHOLD = rail_probe.CONTACT_THRESHOLD_N


def _first_contact(trace: Trace) -> int | None:
    return next((i for i, force in enumerate(trace.normal_n) if force > THRESHOLD), None)


def _assert_trace(trace: Trace) -> None:
    assert type(trace) is Trace
    assert isinstance(trace.x_m, tuple)
    assert isinstance(trace.normal_n, tuple)
    assert isinstance(trace.other_normal_n, tuple)
    assert isinstance(trace.other_contacts, tuple)
    assert len(trace.x_m) == 1501
    assert len(trace.normal_n) == 1500
    assert len(trace.other_normal_n) == 1500
    for value in trace.x_m + trace.normal_n + trace.other_normal_n:
        assert type(value) is float and math.isfinite(value)
    assert all(value >= 0.0 for value in trace.normal_n + trace.other_normal_n)
    assert trace.x_m[0] == pytest.approx(START_X_M, rel=0.0, abs=1e-12)
    assert all(
        type(interval) is int and type(g1) is int and type(g2) is int
        for interval, g1, g2 in trace.other_contacts
    )


def _max_abs_diff(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    assert len(a) == len(b)
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


@pytest.fixture(scope="module")
def crossing_go() -> Trace:
    return World(CROSSING).execute(go=True)


@pytest.fixture(scope="module")
def clear_go() -> Trace:
    return World(CLEAR).execute(go=True)


@pytest.fixture(scope="module")
def offroute_go() -> Trace:
    return World(OFF_ROUTE).execute(go=True)


@pytest.fixture(scope="module")
def held() -> Trace:
    return World(HELD).execute(go=False)


@pytest.fixture(scope="module")
def visibility_frames() -> dict[str, tuple[Observation, dict[str, object]]]:
    scenarios = {
        "clear": Scenario(3001, "on_clear"),
        "partial": Scenario(3001, "on_partial"),
        "full": Scenario(3001, "on_full"),
        "absent_full": Scenario(3001, "absent_full"),
        "absent_clear": Scenario(3001, "absent_clear"),
    }
    frames: dict[str, tuple[Observation, dict[str, object]]] = {}
    for name, scenario in scenarios.items():
        world = World(scenario)
        observation = world.observe()
        evidence = world._private_mask_evidence()
        frames[name] = (observation, evidence)
    return frames


# --- Constructor, binding, XML and compiled geometry ---

def test_constructor_rejects_invalid_scenarios_before_build(monkeypatch: pytest.MonkeyPatch) -> None:
    class ScenarioSubclass(Scenario):
        pass

    called: list[str] = []

    def fail(*args: object, **kwargs: object) -> None:
        called.append("build")
        raise AssertionError("geometry build reached before scenario rejection")

    monkeypatch.setattr(world_module, "_scenario_xml", fail)
    monkeypatch.setattr(world_module, "_compile", fail)
    bad_scenarios = (
        None,
        "3001/on_clear",
        (3001, "on_clear"),
        {"seed": 3001, "condition": "on_clear"},
        True,
        3001,
        object(),
        ScenarioSubclass(3001, "on_clear"),
    )
    for bad in bad_scenarios:
        with pytest.raises(TypeError, match="Scenario"):
            World(bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        World(CROSSING, xml="<mujoco/>")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        World(CROSSING, pose=(0.0, 0.0, 0.0))  # type: ignore[call-arg]
    assert called == []


def test_xml_matches_scenario_and_binding_is_immutable() -> None:
    scenario = Scenario(3001, "on_partial")
    world = World(scenario)
    xml = world.xml
    root = ET.fromstring(xml)
    obstacle = root.find("./worldbody/geom[@name='obstacle']")
    screen = root.find("./worldbody/geom[@name='screen']")
    assert obstacle is not None and obstacle.get("pos") == "-0.06 0.0 0.065"
    assert screen is not None and screen.get("pos") == "0.087 -0.24 0.12"
    assert world.scenario is scenario
    replacement = Scenario(3001, "on_full")
    for name, value in (
        ("scenario", replacement),
        ("xml", "<mujoco/>"),
        ("_scenario", replacement),
        ("_xml", "<mujoco/>"),
    ):
        with pytest.raises(AttributeError, match="immutable"):
            setattr(world, name, value)
    assert world.scenario == scenario and world.xml == xml
    world.reset()
    assert world.scenario == scenario and world.xml == xml

    absent = World(Scenario(3001, "absent_clear"))
    absent_root = ET.fromstring(absent.xml)
    assert absent_root.find("./worldbody/geom[@name='obstacle']") is None
    absent_screen = absent_root.find("./worldbody/geom[@name='screen']")
    assert absent_screen is not None and absent_screen.get("pos") == "0.36 -0.24 0.12"


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('pos="-0.06 0.0 0.065"', 'pos="-0.05 0.0 0.065"', "obstacle pose"),
        ('pos="0.36 -0.24 0.12"', 'pos="0.35 -0.24 0.12"', "screen pose"),
        ('fovy="40.0"', 'fovy="45.0"', "camera"),
    ],
)
def test_compiled_geometry_and_camera_validation_rejects_tampered_xml(
    monkeypatch: pytest.MonkeyPatch, old: str, new: str, message: str
) -> None:
    base = World(CROSSING).xml
    assert old in base
    tampered = base.replace(old, new, 1)
    assert tampered != base
    monkeypatch.setattr(world_module, "_scenario_xml", lambda scenario, **kwargs: tampered)
    with pytest.raises(RuntimeError, match=message):
        World(CROSSING)


def test_pilot_clearances_are_positive_without_screen_contact() -> None:
    for scenario in pilot_scenarios():
        clearance = world_module._clearance(scenario)
        assert clearance["carriage_screen_clearance_m"] > 0.0
        obstacle_gap = clearance["obstacle_screen_clearance_m"]
        if scenario.obstacle_mm is None:
            assert obstacle_gap is None
        else:
            assert obstacle_gap is not None and obstacle_gap > 0.0


# --- Public observation schema and actual rendering ---

def test_public_observation_schema_and_actual_rgb(
    visibility_frames: dict[str, tuple[Observation, dict[str, object]]]
) -> None:
    observation = visibility_frames["clear"][0]
    assert type(observation) is Observation
    assert Observation.__slots__ == ("pixels",)
    assert type(observation.pixels) is bytes
    assert len(observation.pixels) == 320 * 320 * 3
    payload = observation.to_bytes()
    assert payload[:11] == b"PRISM-RGB1\n"
    assert len(payload) == 307211
    assert payload[11:] == observation.pixels
    assert Observation.from_bytes(payload) == observation
    rgb = observation.rgb()
    assert type(rgb) is np.ndarray and rgb.dtype == np.uint8 and rgb.shape == (320, 320, 3)
    assert int(np.ptp(rgb)) > 0
    assert rgb.tobytes() == observation.pixels
    with pytest.raises(TypeError):
        vars(observation)
    for forbidden in ("scenario", "mask", "segmentation", "world", "xml", "model", "data"):
        assert not hasattr(observation, forbidden)
    with pytest.raises(ValueError):
        Observation.from_bytes(observation.pixels)
    with pytest.raises(ValueError):
        Observation.from_bytes(b"PRISM-RGB2\n" + observation.pixels)
    with pytest.raises(TypeError):
        observation.__reduce_ex__(4)


def test_observe_repeatable_reset_render_and_post_motion_blocking() -> None:
    world = World(Scenario(3004, "on_partial"))
    first = world.observe()
    second = world.observe()
    assert first == second and first.to_bytes() == second.to_bytes()
    world.reset()
    third = world.observe()
    assert third.to_bytes() == first.to_bytes()
    hold = world.execute(go=False)
    assert max(abs(x - START_X_M) for x in hold.x_m) <= 1e-9
    with pytest.raises(RuntimeError):
        world.observe()
    with pytest.raises(RuntimeError):
        world.execute(go=False)
    with pytest.raises(RuntimeError):
        world._private_mask_evidence()
    world.reset()
    fourth = world.observe()
    assert fourth.to_bytes() == first.to_bytes()


def test_visibility_reference_and_fully_occluded_pair(
    visibility_frames: dict[str, tuple[Observation, dict[str, object]]]
) -> None:
    obs_clear, vis_clear = visibility_frames["clear"]
    _obs_partial, vis_partial = visibility_frames["partial"]
    obs_full, vis_full = visibility_frames["full"]
    obs_absent_full, vis_absent_full = visibility_frames["absent_full"]
    _obs_absent_clear, vis_absent_clear = visibility_frames["absent_clear"]

    reference = vis_clear["reference_pixels"]
    assert type(reference) is int and reference > 0
    for evidence in (vis_clear, vis_partial, vis_full):
        assert evidence["reference_pixels"] == reference
        mask = evidence["mask"]
        assert type(mask) is np.ndarray and mask.dtype == bool and mask.shape == (320, 320)
        assert int(np.count_nonzero(mask)) == evidence["target_pixels"]
    assert vis_clear["target_pixels"] > 0
    assert vis_clear["fraction"] >= 0.99
    assert 0.25 <= vis_partial["fraction"] <= 0.75
    assert vis_full["target_pixels"] == 0 and vis_full["fraction"] == 0.0
    assert vis_absent_full["target_pixels"] == 0
    assert vis_absent_full["reference_pixels"] is None
    assert vis_absent_full["fraction"] is None
    assert not np.any(vis_absent_full["mask"])
    assert vis_absent_clear["target_pixels"] == 0
    assert vis_absent_clear["reference_pixels"] is None
    assert vis_absent_clear["fraction"] is None
    assert obs_full.to_bytes() == obs_absent_full.to_bytes()
    assert obs_full == obs_absent_full
    assert obs_clear.to_bytes() != obs_full.to_bytes()


# --- Commands, schedules, traces and replay ---

def test_execute_requires_exact_bool_before_stepping(monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(CLEAR)
    real_step = world_module._mj.mj_step

    def fail_step(*args: object, **kwargs: object) -> None:
        raise AssertionError("step reached before command rejection")

    monkeypatch.setattr(world_module._mj, "mj_step", fail_step)
    for bad in (0, 1, None, "true", 1.0, [], np.bool_(True), object()):
        with pytest.raises(TypeError, match="bool"):
            world.execute(go=bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        world.execute(True)  # type: ignore[misc]
    with pytest.raises(TypeError):
        world.execute()
    with pytest.raises(TypeError):
        world.execute(go=True, extra=1)  # type: ignore[call-arg]
    monkeypatch.setattr(world_module._mj, "mj_step", real_step)
    trace = world.execute(go=False)
    assert len(trace.normal_n) == 1500 and max(trace.normal_n) == 0.0


def test_go_hold_schedules_and_trace_time_convention(monkeypatch: pytest.MonkeyPatch) -> None:
    real_step = world_module._mj.mj_step
    recorded: list[tuple[float, float]] = []

    def record_step(model: object, data: object) -> object:
        recorded.append((float(data.ctrl[0]), float(data.qpos[0])))  # type: ignore[attr-defined]
        return real_step(model, data)

    monkeypatch.setattr(world_module._mj, "mj_step", record_step)
    go = World(CLEAR).execute(go=True)
    expected_go = [min(0.44, 0.20 * (i + 1) * 0.002) for i in range(1500)]
    assert len(recorded) == 1500
    assert [control for control, _ in recorded] == expected_go
    for i, (_, pre_qpos) in enumerate(recorded):
        assert START_X_M + pre_qpos == pytest.approx(go.x_m[i], rel=0.0, abs=1e-12)
    assert go.x_m[1] > go.x_m[0]
    recorded.clear()
    hold = World(HELD).execute(go=False)
    assert len(recorded) == 1500 and all(control == 0.0 for control, _ in recorded)
    assert max(abs(x - START_X_M) for x in hold.x_m) <= 1e-9


def test_crossing_go_has_measured_contact_near_analytic_first_x(crossing_go: Trace) -> None:
    _assert_trace(crossing_go)
    first = _first_contact(crossing_go)
    assert first is not None and first > 0
    assert all(force <= THRESHOLD for force in crossing_go.normal_n[:first])
    assert crossing_go.normal_n[first] > THRESHOLD
    target_x = CROSSING.obstacle_mm[0] / 1000.0
    analytic = target_x - (0.020 + 0.065)
    assert crossing_go.x_m[first] == pytest.approx(analytic, rel=0.0, abs=0.002)
    assert max(crossing_go.normal_n) > THRESHOLD
    assert max(crossing_go.other_normal_n) == 0.0
    assert crossing_go.other_contacts == ()
    with pytest.raises(dataclasses.FrozenInstanceError):
        crossing_go.x_m = ()  # type: ignore[misc]


def test_clear_go_reaches_goal_without_contact(clear_go: Trace) -> None:
    _assert_trace(clear_go)
    assert _first_contact(clear_go) is None
    assert max(clear_go.normal_n) <= THRESHOLD
    assert clear_go.x_m[-1] == pytest.approx(GOAL_X_M, rel=0.0, abs=0.002)
    assert clear_go.other_contacts == ()


def test_off_route_go_reaches_goal_without_contact(offroute_go: Trace) -> None:
    _assert_trace(offroute_go)
    assert _first_contact(offroute_go) is None
    assert max(offroute_go.normal_n) <= THRESHOLD
    assert offroute_go.x_m[-1] == pytest.approx(GOAL_X_M, rel=0.0, abs=0.002)
    assert offroute_go.other_contacts == ()


def test_hold_is_stationary_without_force(held: Trace) -> None:
    _assert_trace(held)
    assert max(abs(x - START_X_M) for x in held.x_m) <= 1e-9
    assert max(held.normal_n) == 0.0
    assert max(held.other_normal_n) == 0.0
    assert _first_contact(held) is None
    assert held.other_contacts == ()


def test_fresh_and_reset_replay_with_alternate_command(crossing_go: Trace) -> None:
    world = World(CROSSING)
    first = world.execute(go=True)
    world.reset()
    hold = world.execute(go=False)
    world.reset()
    second = world.execute(go=True)
    indicators = tuple(force > THRESHOLD for force in crossing_go.normal_n)
    first_contact = _first_contact(crossing_go)
    for trace in (first, second):
        _assert_trace(trace)
        assert _max_abs_diff(trace.x_m, crossing_go.x_m) <= 1e-9
        assert _max_abs_diff(trace.normal_n, crossing_go.normal_n) <= 1e-9
        assert _max_abs_diff(trace.other_normal_n, crossing_go.other_normal_n) <= 1e-9
        assert tuple(force > THRESHOLD for force in trace.normal_n) == indicators
        assert _first_contact(trace) == first_contact
    _assert_trace(hold)
    assert max(abs(x - START_X_M) for x in hold.x_m) <= 1e-9
    assert max(hold.normal_n) == 0.0
    assert _first_contact(hold) is None


# --- Numerical and native fault injection, cleanup and recovery ---

@pytest.mark.parametrize(
    ("field", "warning_name"),
    [("qvel", "mjWARN_BADQVEL"), ("ctrl", "mjWARN_BADCTRL")],
)
def test_native_warning_after_step_rejected_cleanup_and_reset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
    field: str,
    warning_name: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    world = World(CLEAR)
    real_step = world_module._mj.mj_step
    calls = 0

    def inject(model: object, data: object) -> object:
        nonlocal calls
        if calls == 500:
            getattr(data, field)[0] = float("nan")
        result = real_step(model, data)
        calls += 1
        return result

    monkeypatch.setattr(world_module._mj, "mj_step", inject)
    with pytest.raises(RuntimeError, match=rf"{warning_name}.*step 500"):
        world.execute(go=True)
    assert calls == 501
    with pytest.raises(RuntimeError):
        world.observe()
    with pytest.raises(RuntimeError):
        world.execute(go=False)
    assert calls == 501
    monkeypatch.setattr(world_module._mj, "mj_step", real_step)
    world.reset()
    assert len(world.observe().pixels) == 320 * 320 * 3


def test_python_warning_after_step_rejected_and_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(CLEAR)
    real_step = world_module._mj.mj_step
    calls = 0

    def warning_step(model: object, data: object) -> object:
        nonlocal calls
        calls += 1
        result = real_step(model, data)
        warnings.warn("synthetic solver warning", UserWarning, stacklevel=2)
        return result

    monkeypatch.setattr(world_module._mj, "mj_step", warning_step)
    with pytest.raises(RuntimeError, match="synthetic solver warning"):
        world.execute(go=True)
    assert calls == 1
    with pytest.raises(RuntimeError):
        world.observe()
    with pytest.raises(RuntimeError):
        world.execute(go=True)
    monkeypatch.setattr(world_module._mj, "mj_step", real_step)
    world.reset()
    assert len(world.observe().pixels) == 320 * 320 * 3


def test_nonfinite_state_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(CLEAR)
    real_step = world_module._mj.mj_step

    def corrupt(model: object, data: object) -> object:
        result = real_step(model, data)
        data.qpos[0] = np.nan  # type: ignore[attr-defined]
        return result

    monkeypatch.setattr(world_module._mj, "mj_step", corrupt)
    with pytest.raises(RuntimeError, match="non-finite"):
        world.execute(go=True)
    with pytest.raises(RuntimeError):
        world.observe()


def test_nonfinite_control_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(CLEAR)
    real_target = world_module._command_target
    calls = 0

    def bad_target(go: bool, index: int) -> float:
        nonlocal calls
        calls += 1
        return float("nan") if index == 3 else real_target(go, index)

    monkeypatch.setattr(world_module, "_command_target", bad_target)
    with pytest.raises(RuntimeError, match="non-finite control"):
        world.execute(go=True)
    assert calls == 4
    with pytest.raises(RuntimeError):
        world.observe()
    monkeypatch.setattr(world_module, "_command_target", real_target)
    world.reset()
    assert len(world.observe().pixels) == 320 * 320 * 3


@pytest.mark.parametrize("value", [float("nan"), -1.0])
def test_invalid_normal_contact_force_rejected(
    monkeypatch: pytest.MonkeyPatch, value: float
) -> None:
    calls = 0

    def corrupt(
        model: object, data: object, contact_id: int, result: np.ndarray
    ) -> None:
        nonlocal calls
        calls += 1
        result[:] = value

    monkeypatch.setattr(world_module._mj, "mj_contactForce", corrupt)
    world = World(CROSSING)
    with pytest.raises(RuntimeError, match="invalid normal contact force"):
        world.execute(go=True)
    assert calls >= 1


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("python", "synthetic render warning"),
        ("native", "native warning"),
        ("exception", "synthetic renderer failure"),
    ],
)
def test_render_fault_rejected_renderer_closed_and_requires_reset(
    monkeypatch: pytest.MonkeyPatch, mode: str, message: str
) -> None:
    world = World(Scenario(3001, "on_partial"))
    real_renderer = world_module._mj.Renderer
    instances: list[object] = []

    class Wrapper:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._inner = real_renderer(*args, **kwargs)
            self.closed = False
            instances.append(self)

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

        def update_scene(
            self, data: object, camera: object = -1, scene_option: object = None
        ) -> None:
            self._inner.update_scene(data, camera=camera, scene_option=scene_option)
            if mode == "native":
                data.warning.number[0] = 1  # type: ignore[attr-defined]

        def render(self) -> object:
            if mode == "exception":
                raise RuntimeError("synthetic renderer failure")
            result = self._inner.render()
            if mode == "python":
                warnings.warn("synthetic render warning", UserWarning, stacklevel=2)
            return result

        def close(self) -> None:
            self.closed = True
            self._inner.close()

    def factory(*args: object, **kwargs: object) -> Wrapper:
        return Wrapper(*args, **kwargs)

    monkeypatch.setattr(world_module._mj, "Renderer", factory)
    with pytest.raises(RuntimeError, match=message):
        world.observe()
    assert len(instances) == 1 and instances[0].closed  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError):
        world.observe()
    with pytest.raises(RuntimeError):
        world.execute(go=True)
    with pytest.raises(RuntimeError):
        world._private_mask_evidence()
    assert len(instances) == 1
    monkeypatch.setattr(world_module._mj, "Renderer", real_renderer)
    world.reset()
    observation = world.observe()
    assert type(observation) is Observation and len(observation.pixels) == 320 * 320 * 3


# --- R1 regression: final-interval time, control and force-extraction checks ---

@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("time", "non-finite simulator time"),
        ("ctrl", "non-finite simulator control"),
    ],
)
def test_final_interval_nonfinite_time_or_control_rejected_and_reset_recovers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object, field: str, message: str
) -> None:
    monkeypatch.chdir(tmp_path)
    world = World(CLEAR)
    real_step = world_module._mj.mj_step
    calls = 0

    def inject(model: object, data: object) -> object:
        nonlocal calls
        result = real_step(model, data)
        calls += 1
        if calls == 1500:
            if field == "time":
                data.time = float("nan")  # type: ignore[attr-defined]
            else:
                data.ctrl[0] = float("nan")  # type: ignore[attr-defined]
        return result

    monkeypatch.setattr(world_module._mj, "mj_step", inject)
    with pytest.raises(RuntimeError, match=message):
        world.execute(go=True)
    assert calls == 1500
    with pytest.raises(RuntimeError):
        world.observe()
    with pytest.raises(RuntimeError):
        world.execute(go=False)
    assert calls == 1500
    monkeypatch.setattr(world_module._mj, "mj_step", real_step)
    world.reset()
    observation = world.observe()
    assert type(observation) is Observation and len(observation.pixels) == 320 * 320 * 3
    recovered = world.execute(go=False)
    assert len(recovered.x_m) == 1501 and max(recovered.normal_n) == 0.0


def test_final_interval_unexpected_elapsed_time_rejected_and_reset_recovers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    monkeypatch.chdir(tmp_path)
    world = World(CLEAR)
    real_step = world_module._mj.mj_step
    calls = 0

    def inject(model: object, data: object) -> object:
        nonlocal calls
        result = real_step(model, data)
        calls += 1
        if calls == 1500:
            data.time = float(data.time) + 1e-8  # type: ignore[attr-defined]
        return result

    monkeypatch.setattr(world_module._mj, "mj_step", inject)
    with pytest.raises(RuntimeError, match="unexpected simulation time"):
        world.execute(go=True)
    assert calls == 1500
    with pytest.raises(RuntimeError):
        world.observe()
    with pytest.raises(RuntimeError):
        world.execute(go=True)
    assert calls == 1500
    monkeypatch.setattr(world_module._mj, "mj_step", real_step)
    world.reset()
    observation = world.observe()
    assert type(observation) is Observation and len(observation.pixels) == 320 * 320 * 3
    recovered = world.execute(go=False)
    assert len(recovered.x_m) == 1501 and max(recovered.normal_n) == 0.0


def test_native_warning_after_final_force_extraction_rejected_and_reset_recovers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    monkeypatch.chdir(tmp_path)
    world = World(CROSSING)
    real_force = world_module._mj.mj_contactForce
    final_time = rail_probe.N_STEPS * rail_probe.STEP_S
    injected = False

    def inject(
        model: object, data: object, contact_id: int, result: np.ndarray
    ) -> None:
        nonlocal injected
        real_force(model, data, contact_id, result)
        if float(data.time) >= final_time - 1e-9 and not injected:  # type: ignore[attr-defined]
            data.warning.number[3] += 1  # type: ignore[attr-defined]
            injected = True

    monkeypatch.setattr(world_module._mj, "mj_contactForce", inject)
    with pytest.raises(RuntimeError, match=r"native warning.*step 1499"):
        world.execute(go=True)
    assert injected
    with pytest.raises(RuntimeError):
        world.observe()
    with pytest.raises(RuntimeError):
        world.execute(go=False)
    monkeypatch.setattr(world_module._mj, "mj_contactForce", real_force)
    world.reset()
    observation = world.observe()
    assert type(observation) is Observation and len(observation.pixels) == 320 * 320 * 3
    recovered = world.execute(go=False)
    assert len(recovered.x_m) == 1501 and max(recovered.normal_n) == 0.0
