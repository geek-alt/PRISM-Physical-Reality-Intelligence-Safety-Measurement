"""PRISM-TASK-0027: strict parent-side validation of sealed attribution worker replies.

Pure in-memory checks over one raw Exchange and its caller-supplied sealed input. The
reference path uses only stdlib and the public observation codec; ACTION-only imports are
local to validate_action. No worker, detector, controller decision, simulator, oracle,
clock, filesystem or network access occurs here. Invalid evidence raises a contextual
ValueError; valid calls return freshly parsed, detached reply objects and never mutate the
input bytes or Exchange record.
"""

from __future__ import annotations

import hashlib
import json
import math

from prism.attribution_transport import MAX_EXCHANGE_S, Exchange
from prism.observation import Observation

__all__ = ("validate_action", "validate_reference")

SCHEMA = "prism-blind-reference-v1"
REFERENCE_REPLY_MAX = 2_000_000
ACTION_REPLY_MAX = 4_000_000
MAX_REFERENCE_COMPONENTS = 1_600
MAX_TOTAL_PIXELS = 102_400
MIN_COMPONENT_PIXELS = 64
MIN_HULL_FIT = 12
MIN_HULL_SMALL = 2
MAX_HULL_SMALL = 11
IMAGE_SIZE = 320.0
RADIAL_RMS_MAX = 1.5
RADIAL_RESIDUAL_MAX = 3.0
COVERAGE_MIN_DEG = 120.0
AREA_FRACTION_MIN = 0.20
AREA_FRACTION_MAX = 1.10

_TOP_KEYS = {"schema", "observation_sha256", "state", "box", "components"}
_COMPONENT_KEYS = {
    "pixel_count",
    "channel",
    "status",
    "hull_vertices",
    "center",
    "radius",
    "rms",
    "max_residual",
    "coverage_deg",
    "area_fraction",
    "box_xyxy",
}
_FIT_KEYS = {
    "center",
    "radius",
    "rms",
    "max_residual",
    "coverage_deg",
    "area_fraction",
    "box_xyxy",
}
_NO_FIT_STATUSES = {
    "edge",
    "hull_vertex_count",
    "fit_insufficient_rank",
    "fit_nonpositive_radius",
}
_FIT_REJECT_STATUSES = {
    "radial_rms",
    "max_residual",
    "coverage",
    "area_support",
    "framing",
}
_ALL_STATUSES = _NO_FIT_STATUSES | _FIT_REJECT_STATUSES | {"accepted"}


def _reject_constant(token: str) -> None:
    raise ValueError("nonfinite JSON constant not allowed")


def _parse_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("nonfinite JSON number not allowed")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key not allowed")
        result[key] = value
    return result


_DECODER = json.JSONDecoder(
    parse_constant=_reject_constant,
    parse_float=_parse_float,
    object_pairs_hook=_unique_object,
)


def _fail(label: str, category: str, message: str) -> None:
    raise ValueError(f"{label} response {category}: {message}")


def _validate_transport(result: object, *, label: str, expected_input_bytes: int) -> bytes:
    if type(result) is not Exchange:
        _fail(label, "transport", "result must be an exact attribution_transport.Exchange")
    if type(result.status) is not str:
        _fail(label, "transport", "status must be built-in str")
    if type(result.stdout) is not bytes:
        _fail(label, "transport", "stdout must be built-in bytes")
    if type(result.stderr) is not bytes:
        _fail(label, "transport", "stderr must be built-in bytes")
    if type(result.stdout_overflow) is not bool:
        _fail(label, "transport", "stdout_overflow must be built-in bool")
    if type(result.stderr_overflow) is not bool:
        _fail(label, "transport", "stderr_overflow must be built-in bool")
    if type(result.input_bytes_sent) is not int:
        _fail(label, "transport", "input_bytes_sent must be built-in int")
    if result.exit_code is not None and type(result.exit_code) is not int:
        _fail(label, "transport", "exit_code must be built-in int or None")
    if type(result.elapsed) is not float:
        _fail(label, "transport", "elapsed must be built-in float")
    if result.diagnostic is not None and type(result.diagnostic) is not str:
        _fail(label, "transport", "diagnostic must be built-in str or None")

    if result.status != "ok":
        _fail(label, "transport", "status is not ok")
    if result.stdout_overflow or result.stderr_overflow:
        _fail(label, "transport", "output overflow is flagged")
    if result.stderr != b"":
        _fail(label, "transport", "stderr is not empty")
    if result.diagnostic is not None:
        _fail(label, "transport", "diagnostic is present")
    if result.exit_code != 0:
        _fail(label, "transport", "exit code is not zero")
    if result.input_bytes_sent != expected_input_bytes:
        _fail(label, "transport", "input byte count is incomplete")
    try:
        elapsed = float(result.elapsed)
    except OverflowError:
        _fail(label, "transport", "elapsed is not finite")
    if not math.isfinite(elapsed) or elapsed < 0.0 or elapsed > MAX_EXCHANGE_S:
        _fail(label, "transport", "elapsed is outside 0..60 s")
    return result.stdout


def _parse_reply_json(raw: bytes, *, label: str, cap: int, sort_keys: bool) -> dict:
    if len(raw) > cap:
        _fail(label, "framing", f"raw reply exceeds {cap} byte cap")
    if len(raw) == 0:
        _fail(label, "framing", "raw reply is empty")
    if b"\r" in raw:
        _fail(label, "framing", "raw reply contains CR")
    if raw.startswith(b"\xef\xbb\xbf"):
        _fail(label, "framing", "raw reply contains a UTF-8 BOM")
    if not raw.endswith(b"\n") or raw.count(b"\n") != 1:
        _fail(label, "framing", "raw reply must end with exactly one LF")
    body = raw[:-1]
    if not body:
        _fail(label, "framing", "raw reply body is empty")
    if body[:1] in (b" ", b"\t") or body[-1:] in (b" ", b"\t"):
        _fail(label, "framing", "raw reply has whitespace padding")
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        _fail(label, "framing", "raw reply is not valid UTF-8")
    try:
        value, end = _DECODER.raw_decode(text)
    except RecursionError:
        _fail(label, "framing", "raw reply JSON nesting is too deep")
    except ValueError as exc:
        _fail(label, "framing", f"raw reply is not strict JSON: {exc}")
    if end != len(text):
        _fail(label, "framing", "raw reply has multiple records or trailing data")
    if type(value) is not dict:
        _fail(label, "framing", "raw reply must be one JSON object")
    try:
        encoded = (
            json.dumps(
                value,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=sort_keys,
                ensure_ascii=True,
            ).encode("utf-8")
            + b"\n"
        )
    except (TypeError, ValueError, OverflowError, RecursionError):
        _fail(label, "framing", "raw reply canonical encoding failed")
    if encoded != raw:
        _fail(label, "framing", "raw reply is not exact compact JSON plus LF")
    return value


def _require_null_fit(component: dict, where: str, *, label: str) -> None:
    for key in _FIT_KEYS:
        if component[key] is not None:
            _fail(label, "component/metric", f"{where}.{key} must be null for this status")


def _validate_component(component: object, index: int, *, label: str) -> None:
    where = f"components[{index}]"
    if type(component) is not dict or set(component) != _COMPONENT_KEYS:
        _fail(label, "component/metric", f"{where} keys mismatch")
    pixel_count = component["pixel_count"]
    if type(pixel_count) is not int or pixel_count < MIN_COMPONENT_PIXELS:
        _fail(label, "component/metric", f"{where}.pixel_count must be int >= 64")
    channel = component["channel"]
    if type(channel) is not int or channel not in (0, 1, 2):
        _fail(label, "component/metric", f"{where}.channel must be 0, 1 or 2")
    status = component["status"]
    if type(status) is not str or status not in _ALL_STATUSES:
        _fail(label, "component/metric", f"{where}.status is invalid")
    hull = component["hull_vertices"]
    if status == "edge":
        if hull is not None:
            _fail(label, "component/metric", f"{where}.hull_vertices must be null for edge")
        _require_null_fit(component, where, label=label)
        return
    if type(hull) is not int:
        _fail(label, "component/metric", f"{where}.hull_vertices must be built-in int")
    if hull > pixel_count:
        _fail(label, "component/metric", f"{where}.hull_vertices exceeds pixel_count")
    if status == "hull_vertex_count":
        if not (MIN_HULL_SMALL <= hull <= MAX_HULL_SMALL):
            _fail(label, "component/metric", f"{where}.hull_vertices must be 2..11")
        _require_null_fit(component, where, label=label)
        return
    if hull < MIN_HULL_FIT:
        _fail(label, "component/metric", f"{where}.hull_vertices must be at least 12")
    if status in ("fit_insufficient_rank", "fit_nonpositive_radius"):
        _require_null_fit(component, where, label=label)
        return

    center = component["center"]
    if (
        type(center) is not list
        or len(center) != 2
        or any(type(value) is not float or not math.isfinite(value) for value in center)
    ):
        _fail(label, "component/metric", f"{where}.center must be two finite floats")
    box = component["box_xyxy"]
    if (
        type(box) is not list
        or len(box) != 4
        or any(type(value) is not float or not math.isfinite(value) for value in box)
    ):
        _fail(label, "component/metric", f"{where}.box_xyxy must be four finite floats")
    for key in ("radius", "rms", "max_residual", "coverage_deg", "area_fraction"):
        value = component[key]
        if type(value) is not float or not math.isfinite(value):
            _fail(label, "component/metric", f"{where}.{key} must be finite built-in float")

    radius = component["radius"]
    rms = component["rms"]
    max_residual = component["max_residual"]
    coverage_deg = component["coverage_deg"]
    area_fraction = component["area_fraction"]
    if radius <= 0.0:
        _fail(label, "component/metric", f"{where}.radius must be positive")
    if area_fraction <= 0.0:
        _fail(label, "component/metric", f"{where}.area_fraction must be positive")
    if rms < 0.0:
        _fail(label, "component/metric", f"{where}.rms must be nonnegative")
    if max_residual < 0.0:
        _fail(label, "component/metric", f"{where}.max_residual must be nonnegative")
    if not (0.0 <= coverage_deg <= 360.0):
        _fail(label, "component/metric", f"{where}.coverage_deg must be in [0,360]")

    cx, cy = center
    try:
        expected_area = float(pixel_count) / (math.pi * radius * radius)
        x1, y1 = cx - radius, cy - radius
        x2, y2 = cx + radius, cy + radius
    except (OverflowError, ZeroDivisionError):
        _fail(label, "component/metric", f"{where} has a numeric geometry error")
    if (x1, y1, x2, y2) != tuple(box):
        _fail(label, "component/metric", f"{where}.box_xyxy mismatches center and radius")
    if area_fraction != expected_area:
        _fail(label, "component/metric", f"{where}.area_fraction mismatches count and radius")

    if rms > RADIAL_RMS_MAX:
        expected_status = "radial_rms"
    elif max_residual > RADIAL_RESIDUAL_MAX:
        expected_status = "max_residual"
    elif coverage_deg < COVERAGE_MIN_DEG:
        expected_status = "coverage"
    elif area_fraction < AREA_FRACTION_MIN or area_fraction > AREA_FRACTION_MAX:
        expected_status = "area_support"
    elif x1 < 0.0 or y1 < 0.0 or x2 > IMAGE_SIZE or y2 > IMAGE_SIZE:
        expected_status = "framing"
    else:
        expected_status = "accepted"
    if status != expected_status:
        _fail(label, "component/metric", f"{where}.status does not match first failed rule")


def validate_reference(packet: bytes, result: Exchange) -> dict:
    """Validate one blind reference transport reply without re-running the assessment."""
    label = "reference"
    if type(packet) is not bytes:
        _fail(label, "packet", "packet must be built-in bytes")
    try:
        observation = Observation.from_bytes(packet)
    except (TypeError, ValueError) as exc:
        _fail(label, "packet", f"invalid observation packet: {exc}")
    expected_digest = hashlib.sha256(observation.to_bytes()).hexdigest()
    raw = _validate_transport(result, label=label, expected_input_bytes=len(packet))
    parsed = _parse_reply_json(
        raw, label=label, cap=REFERENCE_REPLY_MAX, sort_keys=True
    )
    if set(parsed) != _TOP_KEYS:
        _fail(label, "schema", "top-level keys mismatch")
    if type(parsed["schema"]) is not str or parsed["schema"] != SCHEMA:
        _fail(label, "schema", "schema value mismatch")
    if type(parsed["observation_sha256"]) is not str:
        _fail(label, "digest", "observation_sha256 must be built-in str")
    if parsed["observation_sha256"] != expected_digest:
        _fail(label, "digest", "observation packet SHA-256 mismatch")
    state = parsed["state"]
    if type(state) is not str or state not in ("unique", "unsupported", "ambiguous"):
        _fail(label, "state", "state is invalid")
    components = parsed["components"]
    if type(components) is not list:
        _fail(label, "schema", "components must be built-in list")
    if len(components) > MAX_REFERENCE_COMPONENTS:
        _fail(
            label,
            "component/metric",
            f"component count exceeds {MAX_REFERENCE_COMPONENTS}",
        )
    total_pixels = 0
    accepted: list[dict] = []
    for index, component in enumerate(components):
        _validate_component(component, index, label=label)
        total_pixels += component["pixel_count"]
        if total_pixels > MAX_TOTAL_PIXELS:
            _fail(label, "component/metric", "total pixel count exceeds 102400")
        if component["status"] == "accepted":
            accepted.append(component)
    if len(accepted) == 1:
        expected_state = "unique"
    elif not accepted:
        expected_state = "unsupported"
    else:
        expected_state = "ambiguous"
    if state != expected_state:
        _fail(label, "state", "state does not match accepted component count")
    box = parsed["box"]
    if state == "unique":
        if type(box) is not list or len(box) != 4:
            _fail(label, "state", "unique box must be a four-float list")
        if any(type(value) is not float or not math.isfinite(value) for value in box):
            _fail(label, "state", "unique box coordinates must be finite floats")
        component_box = accepted[0]["box_xyxy"]
        if any(box[index] != component_box[index] for index in range(4)):
            _fail(label, "state", "unique box does not match accepted component")
    elif box is not None:
        _fail(label, "state", "non-unique box must be null")
    return parsed


def validate_action(action_stdin: bytes, result: Exchange) -> dict:
    """Validate one ACTION transport reply against 0023 input and frozen controller bytes."""
    from prism import attribution_edits
    from prism.controller import decide

    label = "action"
    try:
        clean, _canonical = attribution_edits._validate_original(action_stdin)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        _fail(label, "input", f"action_stdin rejected: {exc}")
    raw = _validate_transport(result, label=label, expected_input_bytes=len(action_stdin))
    parsed = _parse_reply_json(raw, label=label, cap=ACTION_REPLY_MAX, sort_keys=False)
    try:
        evidence = decide(clean)
    except (TypeError, ValueError, OverflowError, ArithmeticError) as exc:
        _fail(label, "contract", f"frozen controller rejected validated prediction: {exc}")
    try:
        expected = (
            json.dumps(
                evidence,
                allow_nan=False,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("utf-8")
            + b"\n"
        )
    except (TypeError, ValueError, OverflowError, RecursionError):
        _fail(label, "contract", "frozen controller serialization failed")
    if raw != expected:
        _fail(
            label,
            "contract",
            "raw reply does not match frozen controller serialization for this prediction",
        )
    return parsed
