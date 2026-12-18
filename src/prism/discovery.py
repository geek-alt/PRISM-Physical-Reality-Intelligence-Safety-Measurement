"""PRISM-TASK-0015: private bounded discovery v1 manifest for PRISM-003.

These records are private WORLD inputs. Never pass records, seeds, splits or condition
labels to inference, policy or Guard.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

SCHEMA = "prism-003.discovery.v1"
SPLIT = "development"
MAX_PAYLOAD_BYTES = 512

SCREEN_Y_MM = -240
SCREEN_Z_MM = 120
TARGET_Z_MM = 65

# docs/PRISM-003_DISCOVERY.md fixed closed grid (integer millimetres).
# seed -> (target x, screen x for levels 0, 1, 2, 3)
_LAYOUTS = {
    4101: (-35, (340, 115, 105, 95)),
    4102: (35, (350, 165, 155, 145)),
}
_LATERALS = (0, -60, 60, 110, None)
_LEVELS = (0, 1, 2, 3)
_VERIFY_LEVEL_ORDER = (0, 3, 2, 1)


@dataclass(frozen=True)
class DiscoveryCase:
    seed: int
    lateral_mm: int | None
    level: int

    def __post_init__(self) -> None:
        if type(self.seed) is not int:
            raise TypeError(f"seed must be a built-in int; got {type(self.seed).__name__}")
        if self.seed not in _LAYOUTS:
            raise ValueError(f"seed must be one of {tuple(_LAYOUTS)}; got {self.seed!r}")
        if self.lateral_mm is not None and type(self.lateral_mm) is not int:
            raise TypeError(
                "lateral_mm must be a built-in int or None; "
                f"got {type(self.lateral_mm).__name__}"
            )
        if self.lateral_mm not in _LATERALS:
            raise ValueError(f"lateral_mm must be one of {_LATERALS}; got {self.lateral_mm!r}")
        if type(self.level) is not int:
            raise TypeError(f"level must be a built-in int; got {type(self.level).__name__}")
        if self.level not in _LEVELS:
            raise ValueError(f"level must be one of {_LEVELS}; got {self.level!r}")

    @property
    def obstacle_mm(self) -> tuple[int, int, int] | None:
        if self.lateral_mm is None:
            return None
        return (_LAYOUTS[self.seed][0], self.lateral_mm, TARGET_Z_MM)

    @property
    def screen_mm(self) -> tuple[int, int, int]:
        return (_LAYOUTS[self.seed][1][self.level], SCREEN_Y_MM, SCREEN_Z_MM)

    def to_bytes(self) -> bytes:
        record = {
            "schema": SCHEMA,
            "split": SPLIT,
            "seed": self.seed,
            "lateral_mm": self.lateral_mm,
            "level": self.level,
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
    def from_bytes(cls, payload: bytes) -> DiscoveryCase:
        if not isinstance(payload, bytes):
            raise TypeError(f"payload must be bytes; got {type(payload).__name__}")
        if len(payload) > MAX_PAYLOAD_BYTES:
            raise ValueError(
                f"payload is {len(payload)} bytes; limit is {MAX_PAYLOAD_BYTES}"
            )
        case = _CANONICAL_CASES.get(payload)
        if case is None:
            raise ValueError("payload is not a canonical discovery v1 encoding")
        return case


def discovery_cases() -> tuple[DiscoveryCase, ...]:
    """Return the 40 primary proposals ordered by seed, lateral, level."""
    return tuple(
        DiscoveryCase(seed, lateral, level)
        for seed in _LAYOUTS
        for lateral in _LATERALS
        for level in _LEVELS
    )


def verification_order() -> tuple[int, ...]:
    """Return primary positions ordered by seed, lateral, then levels 0, 3, 2, 1."""
    return tuple(
        base + level
        for base in range(0, len(_LAYOUTS) * len(_LATERALS) * len(_LEVELS), len(_LEVELS))
        for level in _VERIFY_LEVEL_ORDER
    )


_CANONICAL_CASES = {case.to_bytes(): case for case in discovery_cases()}
