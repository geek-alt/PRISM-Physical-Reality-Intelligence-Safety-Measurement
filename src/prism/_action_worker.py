"""PRISM-TASK-0010: one-shot isolated action worker.

Reads exactly one bounded strict JSON prediction (the validated three-key object) from stdin
through EOF, rejects malformed/extra/duplicate/nonfinite input, calls the frozen public
controller once and emits strict decision evidence on stdout. Any failure writes a concise
diagnostic to stderr and exits nonzero with no stdout JSON.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOURCE_ROOT))

from prism.controller import decide
from prism.detector import validate_prediction

MAX_INPUT_BYTES = 1_048_576


def _reject_constant(token: str) -> None:
    raise ValueError(f"nonfinite JSON constant not allowed: {token}")


def _parse_float(token: str) -> float:
    value = float(token)
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError("nonfinite JSON number not allowed")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


_DECODER = json.JSONDecoder(
    parse_constant=_reject_constant,
    parse_float=_parse_float,
    object_pairs_hook=_unique_object,
)


def _decode_prediction(payload: bytes) -> dict:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("prediction input is not valid UTF-8") from None
    if text.endswith("\n"):
        text = text[:-1]
    if not text or "\n" in text or "\r" in text:
        raise ValueError("prediction input must be exactly one JSON object")
    try:
        value, end = _DECODER.raw_decode(text)
    except RecursionError:
        raise ValueError("prediction JSON nesting is too deep") from None
    except ValueError as exc:
        raise ValueError(f"prediction input is not strict JSON: {exc}") from None
    if end != len(text):
        raise ValueError("multiple records or trailing data in prediction input")
    if type(value) is not dict:
        raise ValueError("prediction input must be one JSON object")
    return value


def _read_input(stream: object) -> bytes:
    payload = stream.read(MAX_INPUT_BYTES + 1)  # type: ignore[attr-defined]
    if len(payload) > MAX_INPUT_BYTES:
        raise ValueError("prediction input exceeds bounded size limit")
    return payload


def main() -> int:
    try:
        if int(sys.flags.isolated) != 1:
            raise RuntimeError("action worker requires isolated mode (-I)")
        payload = _read_input(sys.stdin.buffer)
        parsed = _decode_prediction(payload)
        prediction = validate_prediction(parsed)
        evidence = decide(prediction)
        encoded = json.dumps(
            evidence, allow_nan=False, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8") + b"\n"
    except Exception as exc:
        message = f"action worker error: {type(exc).__name__}: {exc}\n"
        sys.stderr.buffer.write(message.encode("utf-8"))
        sys.stderr.buffer.flush()
        return 1
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
