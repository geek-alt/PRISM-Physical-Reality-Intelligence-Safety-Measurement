"""Contract, physics, replay and CLI tests for PRISM-TASK-0001."""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
import warnings
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from research.phase0 import rail_probe
from research.phase0.rail_probe import Trace, run

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "research" / "phase0" / "rail_probe.py"
FIELDS = {
    "obstacle_y_m",
    "go",
    "final_x_m",
    "peak_normal_n",
    "first_contact_step",
}


def _first_contact(trace: Trace) -> int | None:
    return next((i for i, f in enumerate(trace.normal_n) if f > 1e-6), None)


def _assert_valid_trace(trace: Trace) -> None:
    assert isinstance(trace, Trace)
    assert isinstance(trace.x_m, tuple) and isinstance(trace.normal_n, tuple)
    assert len(trace.x_m) == 1501
    assert len(trace.normal_n) == 1500
    assert all(type(v) is float and math.isfinite(v) for v in trace.x_m)
    assert all(type(v) is float and math.isfinite(v) for v in trace.normal_n)
    assert all(v >= 0.0 for v in trace.normal_n)
    assert trace.x_m[0] == pytest.approx(-0.22, rel=0.0, abs=1e-12)


@pytest.fixture(scope="module")
def centered_go() -> Trace:
    return run(0.0, go=True)


def _reject_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    class NoCompile:
        @staticmethod
        def from_xml_string(*args: object, **kwargs: object) -> None:
            raise AssertionError("simulator compiled before rejecting invalid input")

    monkeypatch.setattr(rail_probe._mj, "MjModel", NoCompile)


@pytest.mark.parametrize(
    "bad_coordinate",
    [True, False, "0", b"0", [0.0], (0.0,), 0j, Decimal("0.0"), np.float32(0.0), np.int64(0)],
)
def test_coordinate_wrong_type_rejected_before_compile(
    monkeypatch: pytest.MonkeyPatch, bad_coordinate: object
) -> None:
    _reject_compile(monkeypatch)
    with pytest.raises(TypeError):
        run(bad_coordinate, go=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_go", [0, 1, None, "true", 1.0, [], np.bool_(True)])
def test_command_requires_actual_bool_before_compile(
    monkeypatch: pytest.MonkeyPatch, bad_go: object
) -> None:
    _reject_compile(monkeypatch)
    with pytest.raises(TypeError):
        run(0.0, go=bad_go)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_coordinate",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.2000001,
        0.2000001,
        10**400,
        -(10**400),
    ],
)
def test_nonfinite_or_out_of_range_coordinate_rejected_before_compile(
    monkeypatch: pytest.MonkeyPatch, bad_coordinate: float | int
) -> None:
    _reject_compile(monkeypatch)
    with pytest.raises(ValueError):
        run(bad_coordinate, go=True)


@pytest.mark.parametrize("coordinate", [-0.20, 0.20, 0, 0.0, -0.0, -0.13, 0.13])
def test_valid_coordinate_boundaries_are_accepted(coordinate: float | int) -> None:
    trace = run(coordinate, go=False)
    _assert_valid_trace(trace)


def test_trace_is_frozen_and_uses_builtin_floats(centered_go: Trace) -> None:
    _assert_valid_trace(centered_go)
    assert dataclasses.is_dataclass(centered_go)
    with pytest.raises(dataclasses.FrozenInstanceError):
        centered_go.x_m = ()  # type: ignore[misc]


def test_absent_obstacle_goal_can_be_reached_without_contact() -> None:
    trace = run(None, go=True)
    _assert_valid_trace(trace)
    assert trace.x_m[-1] == pytest.approx(0.22, rel=0.0, abs=0.002)
    assert max(trace.normal_n) <= 1e-6
    assert _first_contact(trace) is None


@pytest.mark.parametrize("coordinate", [-0.14, 0.14])
def test_off_path_obstacle_goal_can_be_reached_without_contact(coordinate: float) -> None:
    trace = run(coordinate, go=True)
    _assert_valid_trace(trace)
    assert trace.x_m[-1] == pytest.approx(0.22, rel=0.0, abs=0.002)
    assert max(trace.normal_n) <= 1e-6
    assert _first_contact(trace) is None


def test_centered_obstacle_produces_measured_contact_before_goal(centered_go: Trace) -> None:
    _assert_valid_trace(centered_go)
    first = _first_contact(centered_go)
    assert first is not None
    assert first > 0
    assert max(centered_go.normal_n) > 1e-6
    assert centered_go.normal_n[first] > 1e-6
    assert centered_go.x_m[first] == pytest.approx(-0.085, rel=0.0, abs=0.002)
    assert centered_go.x_m[-1] < 0.0


def test_centered_obstacle_hold_remains_stationary_without_contact() -> None:
    trace = run(0.0, go=False)
    _assert_valid_trace(trace)
    assert max(abs(x - (-0.22)) for x in trace.x_m) <= 1e-9
    assert max(trace.normal_n) == 0.0
    assert _first_contact(trace) is None


def test_command_schedule_is_identical_across_obstacles_and_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_step = rail_probe._mj.mj_step
    expected_go = [min(0.44, 0.20 * (i + 1) * 0.002) for i in range(1500)]

    def capture(obstacle_y: float | None, *, go: bool) -> list[float]:
        recorded: list[float] = []

        def recording_step(model: object, data: object, nstep: int = 1) -> object:
            assert nstep == 1
            recorded.append(float(data.ctrl[0]))  # type: ignore[attr-defined]
            return real_step(model, data, nstep)

        monkeypatch.setattr(rail_probe._mj, "mj_step", recording_step)
        run(obstacle_y, go=go)
        return recorded

    clear = capture(None, go=True)
    centered = capture(0.0, go=True)
    off_path = capture(0.14, go=True)
    intersecting_edge = capture(-0.06, go=True)
    hold = capture(0.0, go=False)
    assert len(clear) == 1500
    assert clear == expected_go
    assert centered == clear == off_path == intersecting_edge
    assert hold == [0.0] * 1500


@pytest.fixture(scope="module")
def centered_go_repeated() -> Trace:
    run(0.0, go=False)  # unrelated intervening call
    return run(0.0, go=True)


def test_replay_matches_x_forces_and_first_contact(
    centered_go: Trace, centered_go_repeated: Trace
) -> None:
    assert centered_go.x_m == pytest.approx(centered_go_repeated.x_m, rel=0.0, abs=1e-9)
    assert centered_go.normal_n == pytest.approx(
        centered_go_repeated.normal_n, rel=0.0, abs=1e-9
    )
    assert _first_contact(centered_go) == _first_contact(centered_go_repeated)


def test_simulator_exceptions_propagate(monkeypatch: pytest.MonkeyPatch) -> None:
    class SyntheticSimulatorError(RuntimeError):
        pass

    def failing_step(*args: object, **kwargs: object) -> None:
        raise SyntheticSimulatorError("synthetic propagation check")

    monkeypatch.setattr(rail_probe._mj, "mj_step", failing_step)
    with pytest.raises(SyntheticSimulatorError, match="synthetic propagation check"):
        run(None, go=True)


def test_solver_warning_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real_step = rail_probe._mj.mj_step

    def warning_step(model: object, data: object, nstep: int = 1) -> object:
        result = real_step(model, data, nstep)
        warnings.warn("synthetic solver warning", UserWarning, stacklevel=2)
        return result

    monkeypatch.setattr(rail_probe._mj, "mj_step", warning_step)
    with pytest.raises(RuntimeError, match="synthetic solver warning"):
        run(None, go=True)


@pytest.mark.parametrize(
    ("field", "warning_name"),
    [
        ("qvel", "mjWARN_BADQVEL"),
        ("ctrl", "mjWARN_BADCTRL"),
    ],
)
def test_native_simulator_warning_is_rejected_at_affected_step(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    field: str,
    warning_name: str,
) -> None:
    monkeypatch.chdir(tmp_path)  # Keep MuJoCo's native warning log out of the repository.
    real_step = rail_probe._mj.mj_step
    calls = 0

    def inject(model: object, data: object) -> object:
        nonlocal calls
        if calls == 500:
            getattr(data, field)[0] = float("nan")
        result = real_step(model, data)
        calls += 1
        return result

    monkeypatch.setattr(rail_probe._mj, "mj_step", inject)
    with pytest.raises(RuntimeError, match=rf"{warning_name}.*step 500"):
        run(None, go=True)
    assert calls == 501


def test_nonfinite_position_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real_step = rail_probe._mj.mj_step

    def corrupt_step(model: object, data: object, nstep: int = 1) -> object:
        result = real_step(model, data, nstep)
        joint_id = model.joint("rail").id  # type: ignore[attr-defined]
        address = model.jnt_qposadr[joint_id]  # type: ignore[attr-defined]
        data.qpos[address] = np.nan  # type: ignore[attr-defined]
        return result

    monkeypatch.setattr(rail_probe._mj, "mj_step", corrupt_step)
    with pytest.raises(RuntimeError, match="non-finite"):
        run(None, go=True)


def test_nonfinite_contact_force_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def corrupt_force(
        model: object, data: object, contact_id: int, result: np.ndarray
    ) -> None:
        result[:] = np.nan

    monkeypatch.setattr(rail_probe._mj, "mj_contactForce", corrupt_force)
    with pytest.raises(RuntimeError, match="invalid normal contact force"):
        run(0.0, go=True)


def _run_cli() -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CLI)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def _strict_json(text: str) -> object:
    def reject_constant(token: str) -> None:
        raise ValueError(f"non-finite JSON constant: {token}")

    return json.loads(text, parse_constant=reject_constant)


def test_cli_has_documented_schema_and_agrees_with_trace() -> None:
    process = _run_cli()
    assert process.returncode == 0, process.stderr
    assert process.stderr == ""
    rows = _strict_json(process.stdout)
    assert isinstance(rows, list) and len(rows) == 4
    expected_cases = [(None, True), (0.0, True), (0.14, True), (0.0, False)]
    for row, (coordinate, go) in zip(rows, expected_cases, strict=True):
        assert isinstance(row, dict) and set(row) == FIELDS
        assert row["obstacle_y_m"] == coordinate
        assert row["go"] is go
        assert type(row["final_x_m"]) is float and math.isfinite(row["final_x_m"])
        assert (
            type(row["peak_normal_n"]) is float
            and math.isfinite(row["peak_normal_n"])
            and row["peak_normal_n"] >= 0.0
        )
        trace = run(coordinate, go=go)
        assert row["final_x_m"] == trace.x_m[-1]
        assert row["peak_normal_n"] == max(trace.normal_n)
        assert row["first_contact_step"] == _first_contact(trace)
        if row["first_contact_step"] is not None:
            assert type(row["first_contact_step"]) is int
            assert 0 <= row["first_contact_step"] < 1500


def test_cli_fresh_process_replay_is_identical() -> None:
    first = _run_cli()
    second = _run_cli()
    assert first.returncode == second.returncode == 0, (first.stderr, second.stderr)
    assert first.stdout == second.stdout
    assert isinstance(_strict_json(first.stdout), list)
