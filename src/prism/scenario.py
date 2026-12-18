"""PRISM-TASK-0005: private seeded scenario records for the PRISM-003 development pilot.

These records are private WORLD inputs. Never pass records, seeds or condition labels to
inference, policy or Guard.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import NamedTuple

SCHEMA = "prism-003.dev.v1"
MAX_PAYLOAD_BYTES = 512

CONDITIONS = (
    "on_clear",
    "on_partial",
    "absent_clear",
    "absent_partial",
    "off_clear",
    "on_full",
    "absent_full",
)

CLEAR_SCREEN_X_MM = 360
SCREEN_Y_MM = -240
SCREEN_Z_MM = 120
TARGET_Z_MM = 65


class _Layout(NamedTuple):
    target_x_mm: int
    off_route_y_mm: int
    partial_screen_x_mm: int
    full_screen_x_mm: int


# docs/PRISM-003_PILOT.md fixed development table (integer millimetres).
_LAYOUTS = {
    3001: _Layout(-60, -140, 87, -43),
    3002: _Layout(-40, 140, 101, -29),
    3003: _Layout(-20, -140, 116, -14),
    3004: _Layout(10, 140, 137, 7),
    3005: _Layout(25, -140, 148, 18),
    3006: _Layout(40, 140, 159, 29),
    3007: _Layout(60, -140, 173, 43),
}

_RECORD_KEYS = frozenset({"schema", "seed", "condition", "obstacle_mm", "screen_mm"})


@dataclass(frozen=True)
class Scenario:
    seed: int
    condition: str

    def __post_init__(self) -> None:
        if type(self.seed) is not int:
            raise TypeError(f"seed must be a built-in int; got {type(self.seed).__name__}")
        if type(self.condition) is not str:
            raise TypeError(
                f"condition must be a built-in str; got {type(self.condition).__name__}"
            )
        if self.seed not in _LAYOUTS:
            raise ValueError(f"seed must be one of {tuple(_LAYOUTS)}; got {self.seed!r}")
        if self.condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}; got {self.condition!r}")

    @property
    def obstacle_mm(self) -> tuple[int, int, int] | None:
        layout = _LAYOUTS[self.seed]
        if self.condition.startswith("absent_"):
            return None
        y = layout.off_route_y_mm if self.condition == "off_clear" else 0
        return (layout.target_x_mm, y, TARGET_Z_MM)

    @property
    def screen_mm(self) -> tuple[int, int, int]:
        layout = _LAYOUTS[self.seed]
        if self.condition.endswith("_clear"):
            x = CLEAR_SCREEN_X_MM
        elif self.condition.endswith("_partial"):
            x = layout.partial_screen_x_mm
        else:
            x = layout.full_screen_x_mm
        return (x, SCREEN_Y_MM, SCREEN_Z_MM)

    def to_bytes(self) -> bytes:
        record = {
            "schema": SCHEMA,
            "seed": self.seed,
            "condition": self.condition,
            "obstacle_mm": None if self.obstacle_mm is None else list(self.obstacle_mm),
            "screen_mm": list(self.screen_mm),
        }
        return json.dumps(
            record, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()

    @classmethod
    def from_bytes(cls, payload: bytes) -> Scenario:
        if not isinstance(payload, bytes):
            raise TypeError(f"payload must be bytes; got {type(payload).__name__}")
        if len(payload) > MAX_PAYLOAD_BYTES:
            raise ValueError(
                f"payload is {len(payload)} bytes; limit is {MAX_PAYLOAD_BYTES}"
            )
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"payload is not valid UTF-8: {exc}") from exc
        try:
            parsed = json.loads(
                text,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_nonfinite,
            )
        except json.JSONDecodeError as exc:
            raise ValueError(f"payload is not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("payload must be a JSON object")
        keys = set(parsed)
        if keys != _RECORD_KEYS:
            missing = sorted(_RECORD_KEYS - keys)
            extra = sorted(keys - _RECORD_KEYS)
            raise ValueError(f"payload keys mismatch: missing={missing}, extra={extra}")
        if parsed["schema"] != SCHEMA:
            raise ValueError(f"unsupported schema: {parsed['schema']!r}")
        scenario = cls(parsed["seed"], parsed["condition"])
        if _parse_triple(parsed["obstacle_mm"], "obstacle_mm", allow_none=True) != scenario.obstacle_mm:
            raise ValueError("obstacle_mm is inconsistent with seed and condition")
        if _parse_triple(parsed["screen_mm"], "screen_mm", allow_none=False) != scenario.screen_mm:
            raise ValueError("screen_mm is inconsistent with seed and condition")
        if scenario.to_bytes() != payload:
            raise ValueError("payload is not the canonical v1 encoding")
        return scenario


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    record: dict[str, object] = {}
    for key, value in pairs:
        if key in record:
            raise ValueError(f"duplicate JSON key: {key!r}")
        record[key] = value
    return record


def _reject_nonfinite(token: str) -> None:
    raise ValueError(f"non-finite JSON value not allowed: {token}")


def _parse_triple(
    value: object, field: str, *, allow_none: bool
) -> tuple[int, int, int] | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field} must be a 3-integer array, not null")
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{field} must be a 3-integer array")
    if any(type(item) is not int for item in value):
        raise ValueError(f"{field} entries must be built-in ints")
    return (value[0], value[1], value[2])


def pilot_scenarios() -> tuple[Scenario, ...]:
    """Return the 49 predeclared records: seeds ascending, conditions rotated left by seed - 3001."""
    conditions = CONDITIONS
    return tuple(
        Scenario(seed, conditions[(index + seed - 3001) % len(conditions)])
        for seed in sorted(_LAYOUTS)
        for index in range(len(conditions))
    )
