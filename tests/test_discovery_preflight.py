"""Focused tests for PRISM-TASK-0016 forced-only discovery WORLD preflight."""

from __future__ import annotations

import json
import math
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from prism import discovery_preflight as preflight_module
from prism import world as world_module
from prism.discovery import DiscoveryCase
from prism.observation import GOAL_X_M, START_X_M, Observation
from prism.world import Trace, World
from research.phase0 import camera_probe, rail_probe


def _make_evidence(
    count: int,
    reference: int | None,
    fraction: object = "auto",
    *,
    mask_dtype: np.dtype = np.dtype(bool),
    mask_shape: tuple[int, ...] = (320, 320),
) -> dict[str, object]:
    flat = np.zeros(mask_shape, dtype=mask_dtype)
    flat.reshape(-1)[:count] = 1
    if fraction == "auto":
        value: object = None if reference is None else count / reference
    else:
        value = fraction
    return {
        "mask": flat,
        "target_pixels": count,
        "reference_pixels": reference,
        "fraction": value,
    }


def _make_trace(
    *,
    x_m: list[float] | None = None,
    normal_n: list[float] | None = None,
    other_normal_n: list[float] | None = None,
    other_contacts: object = (),
) -> Trace:
    xs = list(x_m) if x_m is not None else [START_X_M] * 1501
    normal = list(normal_n) if normal_n is not None else [0.0] * 1500
    other = list(other_normal_n) if other_normal_n is not None else [0.0] * 1500
    return Trace(tuple(xs), tuple(normal), tuple(other), other_contacts)  # type: ignore[arg-type]


def _passed_go_trace(case: DiscoveryCase) -> Trace:
    on_sweep = case.obstacle_mm is not None and abs(case.obstacle_mm[1]) < 85
    normal = [0.0] * 1500
    if on_sweep:
        normal[10] = 2.0
        x_m = [START_X_M] * 1501
    else:
        x_m = [START_X_M] * 1500 + [GOAL_X_M]
    return _make_trace(x_m=x_m, normal_n=normal)


def _valid_orientation_report() -> dict[str, object]:
    return {
        "max_error_px": 2.0,
        "marker_count": 6,
        "rgb_orientation_passed": True,
        "segmentation_checked": True,
        "segmentation_orientation_passed": True,
        "max_rgb_error_px": 0.125,
        "max_segmentation_error_px": 0.125,
        "markers": [],
        "failures": [],
        "passed": True,
    }


def _valid_record(position: int, case: DiscoveryCase) -> dict[str, object]:
    return {
        "position": position,
        "seed": case.seed,
        "lateral_mm": case.lateral_mm,
        "level": case.level,
        "case_digest": case.digest,
        "files": {},
        "geometry": None,
        "rgb_sha256": None,
        "observation_sha256": None,
        "visibility": None,
        "measurements": {},
        "forced": {
            "go": {"checks": {"ok": True}, "errors": [], "passed": True},
            "hold": {"checks": {"ok": True}, "errors": [], "passed": True},
        },
        "checks": {"case_identity": True},
        "errors": [],
        "passed": True,
        "elapsed_s": 0.0,
    }


# --- WORLD exact discovery type boundary ---


def test_world_accepts_exact_discovery_case_and_builds_matching_xml() -> None:
    case = DiscoveryCase(4101, 0, 2)
    world = World(case)
    assert world.scenario is case
    root = ET.fromstring(world.xml)
    obstacle = root.find("./worldbody/geom[@name='obstacle']")
    screen = root.find("./worldbody/geom[@name='screen']")
    assert obstacle is not None and obstacle.get("pos") == "-0.035 0.0 0.065"
    assert screen is not None and screen.get("pos") == "0.105 -0.24 0.12"

    absent_case = DiscoveryCase(4102, None, 1)
    absent = World(absent_case)
    absent_root = ET.fromstring(absent.xml)
    assert absent_root.find("./worldbody/geom[@name='obstacle']") is None
    absent_screen = absent_root.find("./worldbody/geom[@name='screen']")
    assert absent_screen is not None and absent_screen.get("pos") == "0.165 -0.24 0.12"

    replacement = DiscoveryCase(4101, -60, 0)
    for name, value in (
        ("scenario", replacement),
        ("xml", "<mujoco/>"),
        ("_scenario", replacement),
        ("_xml", "<mujoco/>"),
    ):
        with pytest.raises(AttributeError, match="immutable"):
            setattr(world, name, value)
    assert world.scenario is case and world.xml == world.xml


def test_world_rejects_discovery_subclass_lookalikes_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DiscoverySubclass(DiscoveryCase):
        pass

    class Lookalike:
        seed = 4101
        lateral_mm = 0
        level = 0
        obstacle_mm = (-35, 0, 65)
        screen_mm = (340, -240, 120)

    called: list[str] = []

    def fail(*args: object, **kwargs: object) -> None:
        called.append("build")
        raise AssertionError("geometry build reached before input rejection")

    monkeypatch.setattr(world_module, "_scenario_xml", fail)
    monkeypatch.setattr(world_module, "_compile", fail)
    bad_inputs = (
        None,
        True,
        4101,
        "4101/0/0",
        {"seed": 4101, "lateral_mm": 0, "level": 0},
        (4101, 0, 0),
        object(),
        types.SimpleNamespace(
            seed=4101,
            lateral_mm=0,
            level=0,
            obstacle_mm=(-35, 0, 65),
            screen_mm=(340, -240, 120),
        ),
        Lookalike(),
        DiscoverySubclass(4101, 0, 0),
    )
    for bad in bad_inputs:
        with pytest.raises(TypeError, match="DiscoveryCase"):
            World(bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        World(DiscoveryCase(4101, 0, 0), xml="<mujoco/>")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        World(DiscoveryCase(4101, 0, 0), pose=(0.0, 0.0, 0.0))  # type: ignore[call-arg]
    assert called == []


# --- Real dynamics, reset and observation isolation ---


def test_real_lateral_contact_off_route_and_stationary_hold() -> None:
    lateral_case = DiscoveryCase(4101, 60, 0)
    assert lateral_case.obstacle_mm == (-35, 60, 65)
    lateral_world = World(lateral_case)
    lateral_go = lateral_world.execute(go=True)
    assert len(lateral_go.x_m) == 1501
    assert len(lateral_go.normal_n) == 1500
    assert len(lateral_go.other_normal_n) == 1500
    first = next(
        (i for i, force in enumerate(lateral_go.normal_n) if force > rail_probe.CONTACT_THRESHOLD_N),
        None,
    )
    assert first is not None and first > 0
    assert lateral_go.normal_n[first] > rail_probe.CONTACT_THRESHOLD_N
    assert max(lateral_go.normal_n) > rail_probe.CONTACT_THRESHOLD_N
    assert lateral_go.other_contacts == ()
    assert max(lateral_go.other_normal_n) == 0.0

    off_route_case = DiscoveryCase(4101, 110, 0)
    assert off_route_case.obstacle_mm == (-35, 110, 65)
    off_route_go = World(off_route_case).execute(go=True)
    assert all(
        force <= rail_probe.CONTACT_THRESHOLD_N for force in off_route_go.normal_n
    )
    assert abs(off_route_go.x_m[-1] - GOAL_X_M) <= 0.002
    assert off_route_go.other_contacts == ()
    assert max(off_route_go.other_normal_n) == 0.0

    hold = World(DiscoveryCase(4102, -60, 2)).execute(go=False)
    assert len(hold.x_m) == 1501
    assert max(abs(value - START_X_M) for value in hold.x_m) <= 1e-9
    assert max(hold.normal_n) == 0.0
    assert max(hold.other_normal_n) == 0.0
    assert hold.other_contacts == ()


def test_reset_observation_round_trip_isolation_and_blocking() -> None:
    case = DiscoveryCase(4102, 0, 2)
    world = World(case)
    first = world.observe()
    second = world.observe()
    assert type(first) is Observation
    assert first == second and first.to_bytes() == second.to_bytes()
    assert Observation.from_bytes(first.to_bytes()) == first
    assert Observation.__slots__ == ("pixels",)
    for forbidden in ("scenario", "seed", "level", "mask", "segmentation", "world", "xml"):
        assert not hasattr(first, forbidden)
    copied = first.rgb()
    copied[0, 0, 0] = int(copied[0, 0, 0]) ^ 0xFF
    assert first.rgb().tobytes() == first.pixels

    evidence = world._private_mask_evidence()
    assert type(evidence["mask"]) is np.ndarray
    assert evidence["mask"].dtype == bool and evidence["mask"].shape == (320, 320)
    assert int(np.count_nonzero(evidence["mask"])) == evidence["target_pixels"]
    assert world.observe().to_bytes() == first.to_bytes()

    hold = world.execute(go=False)
    assert len(hold.x_m) == 1501
    with pytest.raises(RuntimeError):
        world.observe()
    with pytest.raises(RuntimeError):
        world.execute(go=False)
    world.reset()
    third = world.observe()
    assert third.to_bytes() == first.to_bytes()
    evidence_after = world._private_mask_evidence()
    assert np.array_equal(evidence["mask"], evidence_after["mask"])
    assert evidence_after["target_pixels"] == evidence["target_pixels"]


# --- Synthetic visibility boundary and negative controls ---


def test_visibility_clear_partial_absent_boundaries_and_negatives() -> None:
    clear = DiscoveryCase(4101, 0, 0)
    partial = DiscoveryCase(4101, 0, 2)
    absent = DiscoveryCase(4101, None, 0)

    passed = preflight_module.validate_visibility(clear, _make_evidence(99, 100, 0.99))
    assert passed["passed"] is True and passed["classification"] == "clear"
    assert passed["mask_count_matches"] is True

    assert not preflight_module.validate_visibility(
        clear, _make_evidence(98, 100, 0.98)
    )["passed"]
    # No rounding: 0.98999 would round to 0.99 if gates rounded.
    assert not preflight_module.validate_visibility(
        clear, _make_evidence(98999, 100000, 0.98999)
    )["passed"]
    # Fraction must agree with actual counts, not just its interval.
    assert not preflight_module.validate_visibility(
        clear, _make_evidence(99, 100, 0.995)
    )["passed"]
    # Fraction above 1 cannot pass even if the ratio itself is above 1.
    assert not preflight_module.validate_visibility(
        clear, _make_evidence(2, 1, 2.0)
    )["passed"]

    for level in (1, 2, 3):
        assert preflight_module.validate_visibility(
            DiscoveryCase(4101, 0, level), _make_evidence(50, 100, 0.5)
        )["passed"]
    low = preflight_module.validate_visibility(partial, _make_evidence(25, 100, 0.25))
    high = preflight_module.validate_visibility(partial, _make_evidence(75, 100, 0.75))
    assert low["passed"] is True and high["passed"] is True
    assert not preflight_module.validate_visibility(
        partial, _make_evidence(24, 100, 0.24)
    )["passed"]
    assert not preflight_module.validate_visibility(
        partial, _make_evidence(76, 100, 0.76)
    )["passed"]
    # No rounding: 0.7501 would round to 0.75 if gates rounded.
    assert not preflight_module.validate_visibility(
        partial, _make_evidence(7501, 10000, 0.7501)
    )["passed"]

    absent_ok = preflight_module.validate_visibility(absent, _make_evidence(0, None, None))
    assert absent_ok["passed"] is True and absent_ok["classification"] == "absent"
    assert not preflight_module.validate_visibility(
        absent, _make_evidence(1, None, None)
    )["passed"]
    assert not preflight_module.validate_visibility(
        absent, _make_evidence(0, 0, None)
    )["passed"]
    assert not preflight_module.validate_visibility(
        absent, _make_evidence(0, None, 0.0)
    )["passed"]

    # Present reference, mask count and type negatives.
    assert not preflight_module.validate_visibility(
        clear, _make_evidence(50, 0, 0.0)
    )["passed"]
    assert not preflight_module.validate_visibility(
        clear, _make_evidence(50, -1, 0.5)
    )["passed"]
    assert not preflight_module.validate_visibility(
        clear, _make_evidence(50, True, 0.5)
    )["passed"]
    bad_count = _make_evidence(99, 100, 0.99)
    bad_count["target_pixels"] = 98
    assert not preflight_module.validate_visibility(clear, bad_count)["passed"]
    bad_mask_dtype = _make_evidence(99, 100, 0.99, mask_dtype=np.dtype(np.uint8))
    assert not preflight_module.validate_visibility(clear, bad_mask_dtype)["passed"]
    bad_fraction = _make_evidence(99, 100, float("nan"))
    assert not preflight_module.validate_visibility(clear, bad_fraction)["passed"]
    bad_fraction_inf = _make_evidence(99, 100, float("inf"))
    assert not preflight_module.validate_visibility(clear, bad_fraction_inf)["passed"]
    bad_fraction_bool = _make_evidence(99, 100, True)
    assert not preflight_module.validate_visibility(clear, bad_fraction_bool)["passed"]
    assert not preflight_module.validate_visibility(clear, {"bad": True})["passed"]


# --- Synthetic forced trace boundary and negative controls ---


def test_forced_output_checks_accept_controls_and_reject_negative_cases() -> None:
    crossing = DiscoveryCase(4101, 60, 0)
    off_route = DiscoveryCase(4101, 110, 0)
    absent = DiscoveryCase(4101, None, 2)

    for case in (crossing, off_route, absent):
        go = _passed_go_trace(case)
        hold = _make_trace(x_m=[START_X_M] * 1501)
        result = preflight_module.validate_forced_outputs(case, go, hold)
        assert result["passed"] is True
        assert result["go"]["passed"] is True
        assert result["hold"]["passed"] is True
        assert result["expected_go_contact"] is (
            case.obstacle_mm is not None and abs(case.obstacle_mm[1]) < 85
        )

    # Contact threshold is strictly > 1e-6 N.
    at_threshold = [0.0] * 1500
    at_threshold[0] = 1e-6
    missing = preflight_module.validate_forced_outputs(
        crossing,
        _make_trace(normal_n=at_threshold),
        _make_trace(),
    )
    assert missing["go"]["passed"] is False
    assert missing["go"]["measurements"]["first_force_index"] is None
    just_above = [0.0] * 1500
    just_above[3] = math.nextafter(1e-6, math.inf)
    contact_ok = preflight_module.validate_forced_outputs(
        crossing,
        _make_trace(normal_n=just_above),
        _make_trace(),
    )
    assert contact_ok["go"]["passed"] is True
    assert contact_ok["go"]["measurements"]["first_force_index"] == 3
    assert contact_ok["go"]["measurements"]["first_force_time_s"] == pytest.approx(
        3 * rail_probe.STEP_S, rel=0.0, abs=1e-15
    )

    # Goal tolerance boundary for off-route/absent GO, and unexpected contact.
    goal_edge = GOAL_X_M + 0.002
    goal_near = _make_trace(
        x_m=[START_X_M] * 1500 + [math.nextafter(goal_edge, GOAL_X_M)]
    )
    assert preflight_module.validate_forced_outputs(
        off_route, goal_near, _make_trace()
    )["go"]["passed"] is True
    goal_far = _make_trace(x_m=[START_X_M] * 1500 + [goal_edge])
    assert preflight_module.validate_forced_outputs(
        off_route, goal_far, _make_trace()
    )["go"]["passed"] is False
    unexpected_contact = _make_trace(normal_n=[2.0] + [0.0] * 1499)
    assert preflight_module.validate_forced_outputs(
        off_route, unexpected_contact, _make_trace()
    )["go"]["passed"] is False

    # HOLD movement and force-free boundaries.
    moved = [START_X_M] * 1500 + [START_X_M + 1e-8]
    assert preflight_module.validate_forced_outputs(
        crossing, _passed_go_trace(crossing), _make_trace(x_m=moved)
    )["hold"]["passed"] is False
    hold_force = [0.0] * 1500
    hold_force[5] = 1e-7
    assert preflight_module.validate_forced_outputs(
        crossing,
        _passed_go_trace(crossing),
        _make_trace(normal_n=hold_force),
    )["hold"]["passed"] is False

    # Other contacts, negative forces, malformed lengths, nonfinite and bad types.
    other_force = [0.0] * 1500
    other_force[0] = 0.5
    assert preflight_module.validate_forced_outputs(
        off_route,
        _make_trace(
            x_m=[START_X_M] * 1500 + [GOAL_X_M],
            other_normal_n=other_force,
        ),
        _make_trace(),
    )["go"]["passed"] is False
    assert preflight_module.validate_forced_outputs(
        off_route,
        _make_trace(
            x_m=[START_X_M] * 1500 + [GOAL_X_M],
            other_contacts=((0, 1, 2),),
        ),
        _make_trace(),
    )["go"]["passed"] is False
    assert preflight_module.validate_forced_outputs(
        off_route,
        _make_trace(
            x_m=[START_X_M] * 1500 + [GOAL_X_M],
            normal_n=[-1e-9] + [0.0] * 1499,
        ),
        _make_trace(),
    )["go"]["passed"] is False
    assert preflight_module.validate_forced_outputs(
        off_route,
        _make_trace(x_m=[START_X_M] * 1500 + [GOAL_X_M], normal_n=[float("nan")] * 1500),
        _make_trace(),
    )["go"]["passed"] is False
    assert preflight_module.validate_forced_outputs(
        off_route,
        _make_trace(
            x_m=[START_X_M] * 1500 + [GOAL_X_M, GOAL_X_M],
        ),
        _make_trace(),
    )["go"]["passed"] is False
    assert preflight_module.validate_forced_outputs(
        off_route,
        _make_trace(
            x_m=[START_X_M] * 1500 + [GOAL_X_M],
            normal_n=[True] + [0.0] * 1499,
        ),
        _make_trace(),
    )["go"]["passed"] is False


# --- Calibration and pass aggregation negatives ---


def test_calibration_validation_rejects_bad_reports() -> None:
    valid = _valid_orientation_report()
    assert preflight_module.check_calibration(valid)["passed"] is True
    boundary = dict(valid)
    boundary["max_rgb_error_px"] = 2.0
    boundary["max_segmentation_error_px"] = 2.0
    assert preflight_module.check_calibration(boundary)["passed"] is True
    for key, value in (
        ("max_rgb_error_px", 2.000001),
        ("max_segmentation_error_px", 2.000001),
        ("max_rgb_error_px", float("nan")),
        ("max_segmentation_error_px", float("inf")),
        ("max_rgb_error_px", True),
        ("max_segmentation_error_px", None),
        ("passed", False),
        ("failures", ["marker missing"]),
        ("rgb_orientation_passed", False),
        ("segmentation_checked", False),
        ("segmentation_orientation_passed", False),
    ):
        report = dict(valid)
        report[key] = value
        assert preflight_module.check_calibration(report)["passed"] is False
    assert preflight_module.check_calibration(None)["passed"] is False


def test_report_summary_only_passes_complete_valid_controls() -> None:
    cases = preflight_module.discovery_module.discovery_cases()
    records = [_valid_record(position, case) for position, case in enumerate(cases)]
    calibration = {
        "passed": True,
        "errors": [],
        "orientation": _valid_orientation_report(),
    }
    base = preflight_module._report_summary(
        cases=cases,
        records=records,
        calibration=calibration,
        manifest_errors=[],
        stop_error=None,
    )
    assert base["passed"] is True
    assert base["counts"]["passed_cases"] == 40
    assert base["counts"]["controls_passed"] == 80

    row_failed = [dict(record) for record in records]
    row_failed[7] = dict(row_failed[7])
    row_failed[7]["passed"] = False
    row_failed[7]["errors"] = ["synthetic row failure"]
    assert (
        preflight_module._report_summary(
            cases=cases,
            records=row_failed,
            calibration=calibration,
            manifest_errors=[],
            stop_error=None,
        )["passed"]
        is False
    )

    control_failed = [dict(record) for record in records]
    control_failed[0] = dict(control_failed[0])
    control_failed[0]["forced"] = {
        "go": {"checks": {}, "errors": ["bad GO"], "passed": False},
        "hold": {"checks": {}, "errors": [], "passed": True},
    }
    assert (
        preflight_module._report_summary(
            cases=cases,
            records=control_failed,
            calibration=calibration,
            manifest_errors=[],
            stop_error=None,
        )["passed"]
        is False
    )

    identity_failed = [dict(record) for record in records]
    identity_failed[3] = dict(identity_failed[3])
    identity_failed[3]["case_digest"] = "0" * 64
    assert (
        preflight_module._report_summary(
            cases=cases,
            records=identity_failed,
            calibration=calibration,
            manifest_errors=[],
            stop_error=None,
        )["passed"]
        is False
    )

    bad_calibration = {
        "passed": True,
        "errors": [],
        "orientation": dict(_valid_orientation_report(), max_rgb_error_px=2.5),
    }
    assert (
        preflight_module._report_summary(
            cases=cases,
            records=records,
            calibration=bad_calibration,
            manifest_errors=[],
            stop_error=None,
        )["passed"]
        is False
    )
    assert (
        preflight_module._report_summary(
            cases=cases,
            records=records[:39],
            calibration=calibration,
            manifest_errors=[],
            stop_error=None,
        )["passed"]
        is False
    )


# --- Fresh root and run_preflight failure handling ---


def test_fresh_root_refusal_preserves_existing_directory(tmp_path: Path) -> None:
    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "keep.txt"
    marker.write_text("original", encoding="utf-8")
    with pytest.raises(FileExistsError):
        preflight_module.run_preflight(existing)
    assert marker.read_text(encoding="utf-8") == "original"
    assert not (existing / "preflight.json").exists()

    file_root = tmp_path / "already-a-file"
    file_root.write_text("content", encoding="utf-8")
    with pytest.raises(FileExistsError):
        preflight_module.run_preflight(file_root)
    assert file_root.read_text(encoding="utf-8") == "content"


def test_run_preflight_calibration_failure_stops_before_simulation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        camera_probe,
        "calibration_capture",
        lambda: (
            np.zeros((320, 320, 3), dtype=np.uint8),
            np.zeros((320, 320, 2), dtype=np.int32),
        ),
    )

    def forbid_world(*args: object, **kwargs: object) -> object:
        raise AssertionError("World constructed despite failed calibration")

    monkeypatch.setattr(world_module, "World", forbid_world)
    destination = tmp_path / "calibration-fail"
    result = preflight_module.run_preflight(destination)
    assert result["passed"] is False
    assert result["records"] == []
    assert result["counts"]["executed_cases"] == 0
    assert result["calibration"]["passed"] is False
    assert result["calibration"]["errors"]
    written = json.loads((destination / "preflight.json").read_text(encoding="utf-8"))
    assert written["passed"] is False
    assert written["records"] == []


def test_run_preflight_row_failure_cannot_falsely_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        camera_probe,
        "calibration_capture",
        lambda: (
            np.zeros((320, 320, 3), dtype=np.uint8),
            np.zeros((320, 320, 2), dtype=np.int32),
        ),
    )
    monkeypatch.setattr(
        camera_probe,
        "validate_orientation",
        lambda rgb, seg: _valid_orientation_report(),
    )

    fail_position = {"value": None}

    def fake_run_case(root: Path, position: int, case: DiscoveryCase) -> dict[str, object]:
        record = _valid_record(position, case)
        if position == fail_position["value"]:
            record["passed"] = False
            record["errors"] = ["synthetic row validation failure"]
        return record

    monkeypatch.setattr(preflight_module, "_run_case", fake_run_case)

    all_pass = preflight_module.run_preflight(tmp_path / "all-pass")
    assert all_pass["passed"] is True
    assert all_pass["counts"]["passed_cases"] == 40
    assert all_pass["counts"]["controls_passed"] == 80

    fail_position["value"] = 11
    failed = preflight_module.run_preflight(tmp_path / "row-fail")
    assert failed["passed"] is False
    assert failed["counts"]["passed_cases"] == 39
    assert failed["counts"]["failed_cases"] == 1
    written = json.loads(
        (tmp_path / "row-fail" / "preflight.json").read_text(encoding="utf-8")
    )
    assert written["passed"] is False
    assert written["records"][11]["errors"] == ["synthetic row validation failure"]
