"""PRISM-TASK-0006: fixed public RGB observation boundary.

Public observation = copied 320x320x3 uint8 RGB (top-down) plus fixed public calibration and
task invariants. Raster pixel index origin is upper left; pixel centers are at (u, v) integer
indices with center (159.5, 159.5), and continuous image box boundaries meet at (160, 160).
Camera convention matches MuJoCo: +x right, +y up, looking along -z; lengths are metres and
FOVY_DEG is the full vertical field of view in degrees. These constants apply to every
observation of this codec version; there is no per-observation metadata channel.
"""

from __future__ import annotations

import numpy as np

CAMERA_POSITION_M = (0.0, -0.85, 0.30)
CAMERA_XYAXES = (1.0, 0.0, 0.0, 0.0, 0.235, 0.85)
FOVY_DEG = 40.0
START_X_M = -0.22
GOAL_X_M = 0.22
CARRIAGE_HALF_SIZES_M = (0.020, 0.020, 0.025)
CARRIAGE_CENTER_YZ_M = (0.0, 0.065)

__all__ = (
    "Observation",
    "CAMERA_POSITION_M",
    "CAMERA_XYAXES",
    "FOVY_DEG",
    "START_X_M",
    "GOAL_X_M",
    "CARRIAGE_HALF_SIZES_M",
    "CARRIAGE_CENTER_YZ_M",
)

_HEADER = b"PRISM-RGB1\n"
_SHAPE = (320, 320, 3)
_PIXEL_BYTES = 320 * 320 * 3
_PAYLOAD_BYTES = len(_HEADER) + _PIXEL_BYTES
_UINT8 = np.dtype(np.uint8)


class Observation:
    __slots__ = ("pixels",)

    def __init__(self, pixels: bytes) -> None:
        if type(pixels) is not bytes:
            raise TypeError("pixels must be built-in bytes")
        if len(pixels) != _PIXEL_BYTES:
            raise ValueError("pixels must be 307200 bytes")
        object.__setattr__(self, "pixels", pixels)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Observation is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("Observation is immutable")

    def __eq__(self, other: object) -> bool:
        if type(other) is not Observation:
            return NotImplemented
        return self.pixels == other.pixels

    def __hash__(self) -> int:
        return hash(self.pixels)

    def __repr__(self) -> str:
        return f"Observation(pixels=<{_PIXEL_BYTES} bytes>)"

    def __reduce_ex__(self, protocol: object) -> object:
        raise TypeError("Observation does not support pickle serialization")

    @classmethod
    def from_rgb(cls, rgb: np.ndarray) -> Observation:
        if type(rgb) is not np.ndarray:
            raise TypeError("rgb must be a plain numpy.ndarray")
        dtype = rgb.dtype
        if dtype != _UINT8 or dtype.metadata is not None or dtype.names is not None:
            raise TypeError("rgb must have plain uint8 dtype without metadata")
        if rgb.shape != _SHAPE:
            raise ValueError("rgb must have shape (320, 320, 3)")
        pixels = np.ascontiguousarray(rgb).tobytes(order="C")
        return cls(pixels=pixels)

    def rgb(self) -> np.ndarray:
        return np.frombuffer(self.pixels, dtype=np.uint8).reshape(_SHAPE).copy(order="C")

    def to_bytes(self) -> bytes:
        return _HEADER + self.pixels

    @classmethod
    def from_bytes(cls, payload: bytes) -> Observation:
        if type(payload) is not bytes:
            raise TypeError("payload must be built-in bytes")
        if len(payload) != _PAYLOAD_BYTES:
            raise ValueError("payload must be 307211 bytes")
        if payload[: len(_HEADER)] != _HEADER:
            raise ValueError("unsupported observation header or version")
        return cls(pixels=payload[len(_HEADER) :])
