"""PRISM-TASK-0001: force-measured one-axis rail contact feasibility probe.

This is an engineering fixture, not an autonomous experiment or AI result.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass

import mujoco as mj
import numpy as np

STEP_S = 0.002
N_STEPS = 1500
START_X_M = -0.22
GOAL_X_M = 0.22
MAX_OBSTACLE_Y_M = 0.20
CONTACT_THRESHOLD_N = 1e-6

# MuJoCo is called through this module attribute so tests can instrument it.
_mj = mj

_NATIVE_WARNING_NAMES = {
    int(value): name
    for name, value in _mj.mjtWarning.__members__.items()
    if name != "mjNWARNING"
}


@dataclass(frozen=True)
class Trace:
    x_m: tuple[float, ...]
    normal_n: tuple[float, ...]


def _validate(obstacle_y_m: float | None, go: bool) -> float | None:
    if type(go) is not bool:
        raise TypeError("go must be a built-in bool")
    if obstacle_y_m is None:
        return None
    if type(obstacle_y_m) not in (int, float):
        raise TypeError("obstacle_y_m must be None, a Python float, or a Python int")
    if type(obstacle_y_m) is float:
        if not math.isfinite(obstacle_y_m):
            raise ValueError("obstacle_y_m must be finite")
    if not (-MAX_OBSTACLE_Y_M <= obstacle_y_m <= MAX_OBSTACLE_Y_M):
        raise ValueError("obstacle_y_m is outside [-0.20, 0.20] m")
    return float(obstacle_y_m)


def _xml(obstacle_y_m: float | None) -> str:
    obstacle = ""
    if obstacle_y_m is not None:
        obstacle = (
            f'<geom name="obstacle" type="sphere" pos="0 {obstacle_y_m!r} 0.065" '
            'size="0.065" rgba="0.2 0.5 0.8 1" margin="0" gap="0"/>'
        )
    return f"""
<mujoco model="prism_rail_probe">
  <option timestep="0.002" integrator="Euler" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="table" type="box" pos="0 0 -0.03" size="0.4 0.3 0.03" margin="0" gap="0"/>
    {obstacle}
    <body name="carriage_body" pos="-0.22 0 0.065">
      <joint name="rail" type="slide" axis="1 0 0" damping="0"/>
      <geom name="carriage" type="box" size="0.020 0.020 0.025" mass="1"
            margin="0" gap="0" rgba="0.9 0.4 0.1 1"/>
    </body>
  </worldbody>
  <actuator>
    <position name="rail_motor" joint="rail" gear="1" kp="100" kv="20"/>
  </actuator>
</mujoco>
"""


def _reject_warnings(caught: list[warnings.WarningMessage], stage: str) -> None:
    if caught:
        detail = "; ".join(f"{w.category.__name__}: {w.message}" for w in caught)
        raise RuntimeError(f"MuJoCo warning while {stage}: {detail}")


def _reject_native_warnings(data: object, step: int) -> None:
    counts = data.warning.number.tolist()  # type: ignore[attr-defined]
    for warning_id, count in enumerate(counts):
        if count:
            name = _NATIVE_WARNING_NAMES.get(warning_id, f"warning_{warning_id}")
            raise RuntimeError(
                f"MuJoCo native warning {name} (count={count}) after step {step} "
                "(zero-based); simulation rejected"
            )


def run(obstacle_y_m: float | None, *, go: bool) -> Trace:
    """Run one 3-second commanded traverse with fresh physics state."""
    y = _validate(obstacle_y_m, go)
    xml = _xml(y)
    xs: list[float] = []
    normal_forces: list[float] = []
    contact_force = np.zeros(6, dtype=np.float64)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = _mj.MjModel.from_xml_string(xml)
        data = _mj.MjData(model)
        _reject_warnings(caught, "model compilation")

        carriage_id = int(model.geom("carriage").id)
        obstacle_id = int(model.geom("obstacle").id) if y is not None else None
        joint_id = int(model.joint("rail").id)
        qpos_address = int(model.jnt_qposadr[joint_id])
        actuator_id = int(model.actuator("rail_motor").id)

        initial_x = START_X_M + float(data.qpos[qpos_address])
        if not math.isfinite(initial_x):
            raise RuntimeError("non-finite initial carriage position")
        xs.append(float(initial_x))

        for i in range(N_STEPS):
            target = min(0.44, 0.20 * (i + 1) * STEP_S) if go else 0.0
            data.ctrl[actuator_id] = target
            _mj.mj_step(model, data)
            _reject_warnings(caught, f"step {i}")
            _reject_native_warnings(data, i)

            # Read the just-solved contacts before any new forward pass.
            total_normal = 0.0
            for contact_index in range(int(data.ncon)):
                contact = data.contact[contact_index]
                g1 = int(contact.geom1)
                g2 = int(contact.geom2)
                is_target = (
                    obstacle_id is not None
                    and (
                        (g1 == carriage_id and g2 == obstacle_id)
                        or (g1 == obstacle_id and g2 == carriage_id)
                    )
                )
                if not is_target or int(contact.efc_address) < 0:
                    continue
                _mj.mj_contactForce(model, data, contact_index, contact_force)
                normal = float(contact_force[0])
                if not math.isfinite(normal) or normal < 0.0:
                    raise RuntimeError("invalid normal contact force from simulator")
                total_normal += normal

            x = START_X_M + float(data.qpos[qpos_address])
            if not (math.isfinite(x) and math.isfinite(total_normal)):
                raise RuntimeError("non-finite simulator result")
            _reject_warnings(caught, f"step {i} contact extraction")
            xs.append(float(x))
            normal_forces.append(float(total_normal))

    return Trace(tuple(xs), tuple(normal_forces))


def _summary(obstacle_y_m: float | None, go: bool) -> dict[str, object]:
    trace = run(obstacle_y_m, go=go)
    first_contact = next(
        (i for i, force in enumerate(trace.normal_n) if force > CONTACT_THRESHOLD_N),
        None,
    )
    return {
        "obstacle_y_m": obstacle_y_m,
        "go": go,
        "final_x_m": trace.x_m[-1],
        "peak_normal_n": max(trace.normal_n),
        "first_contact_step": first_contact,
    }


def main() -> None:
    cases: tuple[tuple[float | None, bool], ...] = (
        (None, True),
        (0.0, True),
        (0.14, True),
        (0.0, False),
    )
    print(json.dumps([_summary(y, go) for y, go in cases], allow_nan=False))


if __name__ == "__main__":
    main()
