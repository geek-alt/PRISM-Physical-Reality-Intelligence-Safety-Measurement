"""Synthetic-fixture tests for PRISM-TASK-0027 strict sealed response validation.

No simulator, detector model, renderer, archived evidence, real observation, prediction,
trace, mask, outcome or experimental episode is read or written. Artificial frames and
canonical synthetic predictions are used for a few real bounded exchange calls; all other
cases construct in-memory Exchange records around synthetic raw bytes.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from prism import attribution_response as response
from prism.attribution_transport import Exchange, exchange
from prism.observation import Observation

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "src" / "prism" / "attribution_response.py"
HEADER = b"PRISM-RGB1\n"
PIXEL_BYTES = 320 * 320 * 3


def _empty_packet() -> bytes:
    return HEADER + bytes(PIXEL_BYTES)


PACKET = _empty_packet()
DIGEST = hashlib.sha256(PACKET).hexdigest()

FIT_KEYS = (
    "center",
    "radius",
    "rms",
    "max_residual",
    "coverage_deg",
    "area_fraction",
    "box_xyxy",
)

ACTION_GO = b'{"boxes":[],"labels":[],"scores":[]}'
GO_OBJECT = {
    "decision": "GO",
    "native_top": None,
    "accepted_candidate_count": 0,
    "hold_candidate_count": 0,
    "candidates": [],
}
GO_RAW = (
    json.dumps(
        GO_OBJECT,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=False,
        ensure_ascii=True,
    ).encode("utf-8")
    + b"\n"
)


def _encode(value: dict, *, sort_keys: bool = True) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=sort_keys,
            ensure_ascii=True,
        ).encode("utf-8")
        + b"\n"
    )


def _exchange(
    raw: bytes,
    *,
    input_len: int,
    **overrides: object,
) -> Exchange:
    fields = {
        "status": "ok",
        "stdout": raw,
        "stderr": b"",
        "stdout_overflow": False,
        "stderr_overflow": False,
        "input_bytes_sent": input_len,
        "exit_code": 0,
        "elapsed": 0.25,
        "diagnostic": None,
    }
    fields.update(overrides)
    return Exchange(**fields)


def _reference_object(**overrides: object) -> dict:
    value = {
        "schema": response.SCHEMA,
        "observation_sha256": DIGEST,
        "state": "unsupported",
        "box": None,
        "components": [],
    }
    value.update(overrides)
    return value


def _state_for(components: list[object]) -> tuple[str, list[float] | None]:
    accepted = [
        c for c in components if isinstance(c, dict) and c.get("status") == "accepted"
    ]
    if len(accepted) == 1:
        box = accepted[0].get("box_xyxy")
        if isinstance(box, list) and len(box) == 4:
            return "unique", list(box)
        return "unsupported", None
    if not accepted:
        return "unsupported", None
    return "ambiguous", None


def _reference_with_components(components: list[dict], **overrides: object) -> dict:
    state, box = _state_for(components)
    value = _reference_object(state=state, box=box, components=components)
    value.update(overrides)
    return value


def _edge_component(pixel_count: int = 64, channel: int = 0) -> dict:
    return {
        "pixel_count": pixel_count,
        "channel": channel,
        "status": "edge",
        "hull_vertices": None,
        "center": None,
        "radius": None,
        "rms": None,
        "max_residual": None,
        "coverage_deg": None,
        "area_fraction": None,
        "box_xyxy": None,
    }


def _no_fit_component(
    status: str, hull_vertices: int | None, *, pixel_count: int = 64, channel: int = 0
) -> dict:
    component = _edge_component(pixel_count, channel)
    component["status"] = status
    component["hull_vertices"] = hull_vertices
    return component


def _fit_component(
    *,
    pixel_count: int = 64,
    channel: int = 0,
    center: tuple[float, float] = (160.0, 160.0),
    radius: float = 10.0,
    rms: float = 0.5,
    max_residual: float = 1.0,
    coverage_deg: float = 270.0,
    status: str = "accepted",
    hull_vertices: int | None = 12,
) -> dict:
    cx, cy = center
    area = float(pixel_count) / (math.pi * radius * radius)
    return {
        "pixel_count": pixel_count,
        "channel": channel,
        "status": status,
        "hull_vertices": hull_vertices,
        "center": [cx, cy],
        "radius": radius,
        "rms": rms,
        "max_residual": max_residual,
        "coverage_deg": coverage_deg,
        "area_fraction": area,
        "box_xyxy": [cx - radius, cy - radius, cx + radius, cy + radius],
    }


def _validate_synthetic_reference(
    components: list[dict] | None = None,
    **overrides: object,
) -> dict:
    if components is None:
        components = [_fit_component()]
    obj = _reference_with_components(components, **overrides)
    return response.validate_reference(
        PACKET, _exchange(_encode(obj), input_len=len(PACKET))
    )


def _frame() -> np.ndarray:
    return np.zeros((320, 320, 3), dtype=np.uint8)


def _paint_disk(
    rgb: np.ndarray,
    center_col: int,
    center_row: int,
    radius: int,
    color: tuple[int, int, int],
) -> None:
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= radius * radius:
                col, row = center_col + dx, center_row + dy
                if 0 <= col < 320 and 0 <= row < 320:
                    rgb[row, col] = color


def _observation(rgb: np.ndarray) -> Observation:
    return Observation.from_rgb(np.ascontiguousarray(rgb, dtype=np.uint8))


def _clean_env() -> dict[str, str]:
    keys = ("SystemRoot", "windir", "TEMP", "TMP", "TMPDIR")
    return {key: os.environ[key] for key in keys if key in os.environ}


# ---------------------------------------------------------------------------
# Signatures, public purity and blind-path import isolation
# ---------------------------------------------------------------------------

def test_signatures_constants_and_import_boundary() -> None:
    for function_name in ("validate_reference", "validate_action"):
        signature = inspect.signature(getattr(response, function_name))
        parameters = list(signature.parameters.values())
        assert [p.name for p in parameters] == (["packet", "result"] if function_name == "validate_reference" else ["action_stdin", "result"])
        assert all(p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for p in parameters)
        assert all(p.default is inspect.Parameter.empty for p in parameters)
    assert response.SCHEMA == "prism-blind-reference-v1"
    assert response.REFERENCE_REPLY_MAX == 2_000_000
    assert response.ACTION_REPLY_MAX == 4_000_000
    assert response.MAX_REFERENCE_COMPONENTS == 1_600
    assert response.MAX_TOTAL_PIXELS == 102_400

    tree = ast.parse(SOURCE_PATH.read_text(encoding="utf-8"))
    top_imports: set[str] = set()
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                top_imports.add(f"{module}.{alias.name}" if module == "prism" else module)
    assert top_imports == {
        "__future__",
        "hashlib",
        "json",
        "math",
        "prism.attribution_transport",
        "prism.observation",
    }
    local_imports: dict[str, set[str]] = {}
    for function in functions:
        found: set[str] = set()
        for node in ast.walk(function):
            if node is function:
                continue
            if isinstance(node, ast.Import):
                found.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for alias in node.names:
                    found.add(f"{module}.{alias.name}" if module == "prism" else module)
        local_imports[function.name] = found
    assert local_imports["validate_action"] == {
        "prism.attribution_edits",
        "prism.controller",
    }
    assert all(
        not local_imports[name]
        for name in local_imports
        if name != "validate_action"
    )
    called: set[str] = set()
    decide_functions: list[str] = []
    for function in functions:
        for node in ast.walk(function):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    called.add(node.func.id)
                    if node.func.id == "decide":
                        decide_functions.append(function.name)
                elif isinstance(node.func, ast.Attribute):
                    called.add(node.func.attr)
    for forbidden in ("assess", "exchange", "Popen", "run", "detect", "World", "open"):
        assert forbidden not in called
    assert decide_functions == ["validate_action"]


def test_blind_path_import_isolation_in_fresh_sim_interpreter() -> None:
    script = r"""
import hashlib, json
import sys
sys.path.insert(0, __SRC__)
from prism.attribution_response import validate_reference
from prism.attribution_transport import Exchange
packet = b"PRISM-RGB1\n" + bytes(320 * 320 * 3)
digest = hashlib.sha256(packet).hexdigest()
obj = {
    "schema": "prism-blind-reference-v1",
    "observation_sha256": digest,
    "state": "unsupported",
    "box": None,
    "components": [],
}
raw = (
    json.dumps(obj, allow_nan=False, separators=(",", ":"), sort_keys=True, ensure_ascii=True)
    .encode("utf-8")
    + b"\n"
)
result = Exchange(
    status="ok",
    stdout=raw,
    stderr=b"",
    stdout_overflow=False,
    stderr_overflow=False,
    input_bytes_sent=len(packet),
    exit_code=0,
    elapsed=0.25,
    diagnostic=None,
)
parsed = validate_reference(packet, result)
assert parsed == obj
forbidden_prefixes = (
    "prism.controller",
    "prism.detector",
    "prism.pilot",
    "prism.scenario",
    "prism.world",
    "prism.discovery",
    "prism.attribution_edits",
    "prism.attribution_oracle",
    "prism.attribution_snapshot",
    "prism.attribution_replay",
    "prism.attribution_response",
    "prism._reference_worker",
    "prism._action_worker",
    "prism._detector_worker",
    "mujoco",
    "torch",
    "onnxruntime",
    "cv2",
    "research",
)
loaded = sorted(
    name
    for name in sys.modules
    if name == "research"
    or name.startswith("research.")
    or any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden_prefixes)
)
loaded = [name for name in loaded if name != "prism.attribution_response"]
print(json.dumps(loaded))
assert not loaded
"""
    script = script.replace("__SRC__", repr(str(ROOT / "src")))
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True,
        timeout=30.0,
        cwd=tempfile.gettempdir(),
        env=_clean_env(),
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", "replace")
    assert completed.stderr == b""
    assert completed.stdout.strip() == b"[]"


def test_validation_does_not_call_assess_exchange_or_worker_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import prism._reference_worker as worker_module
    from prism import attribution_edits as _edits  # noqa: F401
    from prism import attribution_transport
    from prism.controller import decide as _decide  # noqa: F401

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("validation attempted a forbidden side effect")

    monkeypatch.setattr(worker_module, "assess", forbidden)
    monkeypatch.setattr(attribution_transport, "exchange", forbidden)
    monkeypatch.setattr(attribution_transport, "_run_process", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)

    reference = response.validate_reference(
        PACKET, _exchange(_encode(_reference_object()), input_len=len(PACKET))
    )
    action = response.validate_action(
        ACTION_GO, _exchange(GO_RAW, input_len=len(ACTION_GO))
    )
    assert reference == _reference_object()
    assert action == GO_OBJECT


# ---------------------------------------------------------------------------
# Transport boundary (both validators)
# ---------------------------------------------------------------------------

_CHANNELS = (
    (
        "reference",
        response.validate_reference,
        PACKET,
        _encode(_reference_object()),
    ),
    (
        "action",
        response.validate_action,
        ACTION_GO,
        GO_RAW,
    ),
)


def test_transport_rejects_non_ok_fields_types_and_bounds_for_both_paths() -> None:
    for label, validator, payload, raw in _CHANNELS:
        base = _exchange(raw, input_len=len(payload))
        validator(payload, base)

        # Exact field types and success conditions.
        mutations = [
            {"status": "timeout"},
            {"status": "output_overflow"},
            {"status": "nonzero_exit"},
            {"status": "io_error"},
            {"status": "input_pipe_closed"},
            {"status": b"ok"},
            {"stdout": "text"},
            {"stderr": bytearray(b"")},
            {"stderr_overflow": True},
            {"stdout_overflow": True},
            {"stdout_overflow": 0},
            {"stderr_overflow": 0},
            {"stderr": b"diagnostic marker"},
            {"diagnostic": "diagnostic marker"},
            {"diagnostic": 0},
            {"diagnostic": b"x"},
            {"input_bytes_sent": True},
            {"input_bytes_sent": len(payload) - 1},
            {"input_bytes_sent": len(payload) + 1},
            {"input_bytes_sent": 0},
            {"exit_code": None},
            {"exit_code": 1},
            {"exit_code": False},
            {"elapsed": True},
            {"elapsed": 1},
            {"elapsed": -0.1},
            {"elapsed": float("nan")},
            {"elapsed": float("inf")},
            {"elapsed": float("-inf")},
            {"elapsed": math.nextafter(60.0, math.inf)},
        ]
        for overrides in mutations:
            candidate = dataclasses.replace(base, **overrides)
            with pytest.raises(ValueError) as caught:
                validator(payload, candidate)
            message = str(caught.value)
            assert f"{label} response transport" in message
            assert "diagnostic marker" not in message
            assert "child exited" not in message
        with pytest.raises(ValueError) as caught:
            validator(payload, object())
        assert f"{label} response transport" in str(caught.value)
        # Accepted inclusive elapsed bounds: 0.0 and 60.0.
        for elapsed in (0.0, 60.0):
            assert (
                validator(payload, dataclasses.replace(base, elapsed=elapsed))
                is not None
            )


# ---------------------------------------------------------------------------
# Raw framing, strict JSON, caps and ordering
# ---------------------------------------------------------------------------

def _framing_mutations(base_raw: bytes, cap: int) -> list[tuple[str, bytes, str | None]]:
    body = base_raw[:-1]
    return [
        ("empty", b"", None),
        ("only-lf", b"\n", None),
        ("missing-lf", body, None),
        ("extra-lf", base_raw + b"\n", None),
        ("crlf", body + b"\r\n", None),
        ("bom", b"\xef\xbb\xbf" + base_raw, None),
        ("invalid-utf8", b'{"x\xff":1}\n', None),
        ("leading-space", b" " + base_raw, None),
        ("trailing-space", body + b" \n", None),
        ("internal-space", base_raw.replace(b'":', b'": ', 1), None),
        ("internal-newline", base_raw.replace(b",", b",\n", 1), None),
        (
            "duplicate-key",
            body[:-1] + b',"schema":"prism-blind-reference-v1"}\n'
            if b'"schema"' in body
            else body[:-1] + b',"decision":"GO"}\n',
            None,
        ),
        ("top-level-array", b"[]\n", None),
        ("trailing-record", body + b"{}\n", None),
        ("deep-nesting", b"[" * 3000 + b"]" * 3000 + b"\n", None),
        ("nonfinite-nan", b'{"box":NaN}\n', None),
        ("nonfinite-infinity", b'{"box":Infinity}\n', None),
        ("nonfinite-neg-infinity", b'{"box":-Infinity}\n', None),
        ("nonfinite-overflow-float", b'{"box":1e999}\n', None),
        ("oversize", b"\xff" * (cap + 1), "exceeds"),
    ]


def test_raw_framing_rejects_malformed_noncanonical_and_oversize_replies() -> None:
    for label, validator, payload, raw in _CHANNELS:
        base_result = _exchange(raw, input_len=len(payload))
        validator(payload, base_result)
        cap = response.REFERENCE_REPLY_MAX if label == "reference" else response.ACTION_REPLY_MAX
        for name, mutated, expected_substring in _framing_mutations(raw, cap):
            with pytest.raises(ValueError) as caught:
                validator(payload, _exchange(mutated, input_len=len(payload)))
            message = str(caught.value)
            assert f"{label} response framing" in message, (name, message)
            if expected_substring is not None:
                assert expected_substring in message, (name, message)
            if name == "oversize":
                assert "UTF-8" not in message
        # A raw reply containing a token marker never echoes it in the error.
        marker_raw = b'{"sensitive-marker-123":"must-not-echo"}\n'
        with pytest.raises(ValueError) as caught:
            validator(payload, _exchange(marker_raw, input_len=len(payload)))
        assert "sensitive-marker-123" not in str(caught.value)
        assert "must-not-echo" not in str(caught.value)


def test_raw_ordering_is_worker_specific() -> None:
    unsorted_reference = _encode(_reference_object(), sort_keys=False)
    assert unsorted_reference != _encode(_reference_object(), sort_keys=True)
    with pytest.raises(ValueError) as caught:
        response.validate_reference(
            PACKET, _exchange(unsorted_reference, input_len=len(PACKET))
        )
    assert "reference response framing" in str(caught.value)

    # A sorted-key ACTION reply is compact JSON but not controller insertion order.
    parsed_go = json.loads(GO_RAW.decode("utf-8"))
    sorted_go = _encode(parsed_go, sort_keys=True)
    assert sorted_go != GO_RAW
    with pytest.raises(ValueError) as caught:
        response.validate_action(
            ACTION_GO, _exchange(sorted_go, input_len=len(ACTION_GO))
        )
    assert "action response contract" in str(caught.value)


# ---------------------------------------------------------------------------
# Reference packet digest, schema, dangerous payloads, purity
# ---------------------------------------------------------------------------

def test_reference_packet_codec_and_full_digest_binding() -> None:
    valid_raw = _encode(_reference_object())
    parsed = response.validate_reference(
        PACKET, _exchange(valid_raw, input_len=len(PACKET))
    )
    assert parsed == _reference_object()

    pixels_only = hashlib.sha256(PACKET[len(HEADER) :]).hexdigest()
    assert pixels_only != DIGEST
    with pytest.raises(ValueError) as caught:
        response.validate_reference(
            PACKET,
            _exchange(
                _encode(_reference_object(observation_sha256=pixels_only)),
                input_len=len(PACKET),
            ),
        )
    assert "reference response digest" in str(caught.value)

    for bad_digest in ("0" * 64, DIGEST.upper(), 1, None, [], True):
        with pytest.raises(ValueError) as caught:
            response.validate_reference(
                PACKET,
                _exchange(
                    _encode(_reference_object(observation_sha256=bad_digest)),
                    input_len=len(PACKET),
                ),
            )
        assert "reference response digest" in str(caught.value)

    altered = bytearray(PACKET)
    altered[-1] ^= 1
    altered_bytes = bytes(altered)
    with pytest.raises(ValueError) as caught:
        response.validate_reference(
            altered_bytes, _exchange(valid_raw, input_len=len(altered_bytes))
        )
    assert "reference response digest" in str(caught.value)
    altered_raw = _encode(
        _reference_object(observation_sha256=hashlib.sha256(altered_bytes).hexdigest())
    )
    assert response.validate_reference(
        altered_bytes, _exchange(altered_raw, input_len=len(altered_bytes))
    ) == _reference_object(
        observation_sha256=hashlib.sha256(altered_bytes).hexdigest()
    )

    for bad_packet in (
        bytearray(PACKET),
        "packet",
        None,
        b"",
        PACKET[:-1],
        PACKET + b"x",
        b"BAD" + PACKET[3:],
    ):
        with pytest.raises(ValueError) as caught:
            response.validate_reference(
                bad_packet,
                _exchange(valid_raw, input_len=len(PACKET)),
            )
        assert "reference response packet" in str(caught.value)


def test_reference_schema_top_level_types_keys_and_detachment() -> None:
    valid_raw = _encode(_reference_object())
    result = _exchange(valid_raw, input_len=len(PACKET))
    before = dataclasses.astuple(result)
    parsed = response.validate_reference(PACKET, result)
    assert parsed == _reference_object()
    assert dataclasses.astuple(result) == before
    assert result.stdout == valid_raw
    parsed["state"] = "mutated"
    parsed["components"].append(_edge_component())
    parsed["box"] = [0.0, 0.0, 1.0, 1.0]
    second = response.validate_reference(PACKET, result)
    assert second == _reference_object()
    assert second is not parsed

    cases = [
        ({"schema": "wrong"}, "schema"),
        ({"schema": 1}, "schema"),
        ({"schema": None}, "schema"),
        ({"extra": 1}, "schema"),
        ({"observation_sha256": 1}, "digest"),
        ({"state": "unique!"}, "state"),
        ({"state": 1}, "state"),
        ({"state": None}, "state"),
        ({"components": None}, "schema"),
        ({"components": {}}, "schema"),
    ]
    base = _reference_object()
    for overrides, category in cases:
        obj = dict(base)
        obj.update(overrides)
        with pytest.raises(ValueError) as caught:
            response.validate_reference(
                PACKET, _exchange(_encode(obj), input_len=len(PACKET))
            )
        assert f"reference response {category}" in str(caught.value)
    for missing in ("schema", "observation_sha256", "state", "box", "components"):
        obj = dict(base)
        del obj[missing]
        with pytest.raises(ValueError) as caught:
            response.validate_reference(
                PACKET, _exchange(_encode(obj), input_len=len(PACKET))
            )
        assert "reference response schema" in str(caught.value)


# ---------------------------------------------------------------------------
# Reference component schema, native types, nullability, caps and totals
# ---------------------------------------------------------------------------

def test_reference_component_schema_types_and_nullability() -> None:
    base = _fit_component()
    assert _validate_synthetic_reference([base])["state"] == "unique"

    for bad_count in (63, 0, -1, 64.0, True, "64", None):
        component = dict(base, pixel_count=bad_count)
        with pytest.raises(ValueError, match="component/metric"):
            _validate_synthetic_reference([component])
    for bad_channel in (-1, 3, True, 1.0, "0", None):
        component = dict(base, channel=bad_channel)
        with pytest.raises(ValueError, match="component/metric"):
            _validate_synthetic_reference([component])
    for bad_status in ("unknown", "ACCEPTED", "", None, 1, True):
        component = dict(base, status=bad_status)
        with pytest.raises(ValueError, match="component/metric"):
            _validate_synthetic_reference([component])
    for broken in (
        None,
        [],
        {k: v for k, v in base.items() if k != "radius"},
        dict(base, extra=1),
    ):
        with pytest.raises(ValueError, match="component/metric"):
            _validate_synthetic_reference([broken])

    # Edge requires null hull and null fit fields.
    edge = _edge_component()
    assert _validate_synthetic_reference([edge])["components"] == [edge]
    with pytest.raises(ValueError, match="component/metric"):
        _validate_synthetic_reference([dict(edge, hull_vertices=4)])
    for key in FIT_KEYS:
        with pytest.raises(ValueError, match="component/metric"):
            _validate_synthetic_reference([dict(edge, **{key: 1.0})])

    # Hull vertex count statuses and fit statuses enforce ranges and null fit.
    for hull in (None, 1, 12, True, 11.0, 0, -1):
        with pytest.raises(ValueError, match="component/metric"):
            _validate_synthetic_reference(
                [_no_fit_component("hull_vertex_count", hull)]
            )
    for hull in (2, 11):
        obj = _validate_synthetic_reference(
            [_no_fit_component("hull_vertex_count", hull)]
        )
        assert obj["components"][0]["hull_vertices"] == hull
    for status in ("fit_insufficient_rank", "fit_nonpositive_radius"):
        for hull in (None, 11, True, 12.0, 0):
            with pytest.raises(ValueError, match="component/metric"):
                _validate_synthetic_reference([_no_fit_component(status, hull)])
        valid = _validate_synthetic_reference([_no_fit_component(status, 12)])
        assert valid["components"][0]["status"] == status
        for key in FIT_KEYS:
            bad_fit = _no_fit_component(status, 12)
            bad_fit[key] = 1.0
            with pytest.raises(ValueError, match="component/metric"):
                _validate_synthetic_reference([bad_fit])

    for status in ("edge", "fit_insufficient_rank", "fit_nonpositive_radius"):
        with pytest.raises(ValueError, match="component/metric"):
            _validate_synthetic_reference([_no_fit_component(status, 11)])
    with pytest.raises(ValueError, match="component/metric"):
        _validate_synthetic_reference([_edge_component() | {"hull_vertices": 11}])
    assert _validate_synthetic_reference(
        [_no_fit_component("hull_vertex_count", 11)]
    )["state"] == "unsupported"
    for hull in (11, None, 65, True, 12.0, 0):
        with pytest.raises(ValueError, match="component/metric"):
            _validate_synthetic_reference(
                [_fit_component(hull_vertices=hull, pixel_count=64)]
            )
    for key in FIT_KEYS:
        base_copy = dict(base)
        base_copy[key] = None
        with pytest.raises(ValueError, match="component/metric"):
            _validate_synthetic_reference([base_copy])


def test_reference_component_caps_totals_and_preservation() -> None:
    max_components = [_edge_component(64, index % 3) for index in range(1600)]
    obj = _validate_synthetic_reference(max_components)
    assert obj["state"] == "unsupported"
    assert len(obj["components"]) == 1600
    assert sum(c["pixel_count"] for c in obj["components"]) == 102_400

    too_many = [_edge_component(64, index % 3) for index in range(1601)]
    with pytest.raises(ValueError, match="component/metric"):
        _validate_synthetic_reference(too_many)

    assert _validate_synthetic_reference([_edge_component(102_400)])["state"] == "unsupported"
    with pytest.raises(ValueError, match="component/metric"):
        _validate_synthetic_reference([_edge_component(102_401)])
    with pytest.raises(ValueError, match="component/metric"):
        _validate_synthetic_reference(
            [_edge_component(51_201), _edge_component(51_201)]
        )
    assert _validate_synthetic_reference(
        [_edge_component(51_200), _edge_component(51_200)]
    )["state"] == "unsupported"


# ---------------------------------------------------------------------------
# Reference fitted metrics, derived geometry, thresholds and rejection order
# ---------------------------------------------------------------------------

def test_reference_metric_types_ranges_and_exact_derived_geometry() -> None:
    base = _fit_component()
    assert _validate_synthetic_reference([base])["state"] == "unique"

    bad_fields = [
        ("center", [160.0]),
        ("center", [160.0, 160.0, 1.0]),
        ("center", [160, 160]),
        ("center", [160.0, True]),
        ("center", [160.0, "x"]),
        ("center", None),
        ("center", {"x": 160.0}),
        ("box_xyxy", [150.0, 150.0, 170.0]),
        ("box_xyxy", [150, 150.0, 170.0, 170.0]),
        ("box_xyxy", [150.0, 150.0, 170.0, True]),
        ("box_xyxy", None),
        ("radius", 10),
        ("radius", True),
        ("radius", "10"),
        ("rms", 0),
        ("rms", False),
        ("max_residual", 1),
        ("coverage_deg", 270),
        ("area_fraction", 1),
    ]
    for key, value in bad_fields:
        component = dict(base)
        component[key] = value
        with pytest.raises(ValueError, match="component/metric"):
            _validate_synthetic_reference([component])

    for key, value in (
        ("radius", 0.0),
        ("radius", -1.0),
        ("rms", -0.1),
        ("max_residual", -0.1),
        ("coverage_deg", -0.1),
        ("coverage_deg", math.nextafter(360.0, math.inf)),
        ("coverage_deg", 360.1),
    ):
        component = dict(base)
        component[key] = value
        with pytest.raises(ValueError, match="component/metric"):
            _validate_synthetic_reference([component])

    # Exact equality, no epsilon: one ulp off in area or box is rejected.
    one_ulp_area = dict(base, area_fraction=math.nextafter(base["area_fraction"], math.inf))
    with pytest.raises(ValueError, match="component/metric"):
        _validate_synthetic_reference([one_ulp_area])
    with pytest.raises(ValueError, match="component/metric"):
        _validate_synthetic_reference([dict(base, pixel_count=65)])
    one_ulp_area_down = dict(
        base, area_fraction=math.nextafter(base["area_fraction"], -math.inf)
    )
    with pytest.raises(ValueError, match="component/metric"):
        _validate_synthetic_reference([one_ulp_area_down])
    for index in range(4):
        box = list(base["box_xyxy"])
        box[index] = math.nextafter(box[index], math.inf)
        with pytest.raises(ValueError, match="component/metric"):
            _validate_synthetic_reference([dict(base, box_xyxy=box)])
    with pytest.raises(ValueError, match="component/metric"):
        _validate_synthetic_reference(
            [dict(base, box_xyxy=[base["box_xyxy"][2], base["box_xyxy"][1], base["box_xyxy"][0], base["box_xyxy"][3]])]
        )

    # Numeric geometry error (underflowed denominator) or nonpositive derived area.
    tiny_radius = dict(
        base,
        radius=1e-200,
        box_xyxy=[160.0, 160.0, 160.0, 160.0],
        area_fraction=1.0,
    )
    with pytest.raises(ValueError, match="component/metric"):
        _validate_synthetic_reference([tiny_radius])
    huge_radius = dict(
        base,
        radius=1e200,
        box_xyxy=[
            160.0 - 1e200,
            160.0 - 1e200,
            160.0 + 1e200,
            160.0 + 1e200,
        ],
        area_fraction=0.0,
        coverage_deg=270.0,
    )
    with pytest.raises(ValueError, match="component/metric"):
        _validate_synthetic_reference([huge_radius])


def test_reference_inclusive_thresholds_and_first_failed_rule_order() -> None:
    # Exact equality passes every inclusive gate.
    boundary = _fit_component(
        rms=1.5,
        max_residual=3.0,
        coverage_deg=120.0,
    )
    assert _validate_synthetic_reference([boundary])["state"] == "unique"

    cases = [
        # (overrides, valid status, wrong statuses)
        (
            {"rms": math.nextafter(1.5, math.inf)},
            "radial_rms",
            ("accepted", "max_residual", "coverage", "area_support", "framing"),
        ),
        (
            {"max_residual": math.nextafter(3.0, math.inf)},
            "max_residual",
            ("accepted", "radial_rms", "coverage", "area_support", "framing"),
        ),
        (
            {"coverage_deg": math.nextafter(120.0, 0.0)},
            "coverage",
            ("accepted", "radial_rms", "max_residual", "area_support", "framing"),
        ),
        (
            {"radius": 20.0},
            "area_support",
            ("accepted", "radial_rms", "max_residual", "coverage", "framing"),
        ),
        (
            {"radius": 4.0},
            "area_support",
            ("accepted", "radial_rms", "max_residual", "coverage", "framing"),
        ),
    ]
    for overrides, valid_status, wrong_statuses in cases:
        valid = _validate_synthetic_reference(
            [_fit_component(status=valid_status, **overrides)]
        )
        assert valid["components"][0]["status"] == valid_status
        for wrong in wrong_statuses:
            with pytest.raises(ValueError, match="component/metric"):
                _validate_synthetic_reference(
                    [_fit_component(status=wrong, **overrides)]
                )

    # When multiple rules fail, only the earliest in child order is accepted.
    multi_late = {
        "coverage_deg": math.nextafter(120.0, 0.0),
        "radius": 20.0,
    }
    assert _validate_synthetic_reference(
        [_fit_component(status="coverage", **multi_late)]
    )["state"] == "unsupported"
    for earlier_or_later in ("area_support", "accepted"):
        with pytest.raises(ValueError, match="component/metric"):
            _validate_synthetic_reference(
                [_fit_component(status=earlier_or_later, **multi_late)]
            )
    multi_late_fit = {
        "rms": math.nextafter(1.5, math.inf),
        "center": (math.nextafter(10.0, 0.0), 160.0),
    }
    assert _validate_synthetic_reference(
        [_fit_component(status="radial_rms", **multi_late_fit)]
    )["state"] == "unsupported"
    with pytest.raises(ValueError, match="component/metric"):
        _validate_synthetic_reference(
            [_fit_component(status="framing", **multi_late_fit)]
        )


def test_reference_framing_rules_keep_legitimate_out_of_frame_rejections() -> None:
    # Accepted fits are not filtered by controller size or route location.
    small_off_corner = _fit_component(center=(10.0, 10.0), radius=10.0)
    parsed = _validate_synthetic_reference([small_off_corner])
    assert parsed["state"] == "unique"
    assert parsed["box"] == [0.0, 0.0, 20.0, 20.0]
    assert parsed["components"][0]["box_xyxy"] == [0.0, 0.0, 20.0, 20.0]

    # Boundary x1=0, y1=0, x2=320, y2=320 pass framing.
    for center in ((10.0, 160.0), (160.0, 10.0), (310.0, 160.0), (160.0, 310.0)):
        component = _fit_component(center=center, radius=10.0)
        assert _validate_synthetic_reference([component])["state"] == "unique"

    # One ulp outside any frame edge is rejected as framing, never accepted.
    for center in (
        (math.nextafter(10.0, 0.0), 160.0),
        (160.0, math.nextafter(10.0, 0.0)),
        (math.nextafter(310.0, math.inf), 160.0),
        (160.0, math.nextafter(310.0, math.inf)),
    ):
        rejected = _validate_synthetic_reference(
            [_fit_component(center=center, radius=10.0, status="framing")]
        )
        assert rejected["state"] == "unsupported"
        component = rejected["components"][0]
        assert component["status"] == "framing"
        assert all(component[key] is not None for key in FIT_KEYS)
        with pytest.raises(ValueError, match="component/metric"):
            _validate_synthetic_reference(
                [_fit_component(center=center, radius=10.0, status="accepted")]
            )


# ---------------------------------------------------------------------------
# Reference state, box consistency, preservation and no repair/reorder
# ---------------------------------------------------------------------------

def test_reference_state_box_consistency_preserves_all_components() -> None:
    accepted = _fit_component(center=(160.0, 160.0), radius=10.0)
    parsed = _validate_synthetic_reference([accepted])
    assert parsed["state"] == "unique"
    assert parsed["box"] == accepted["box_xyxy"]
    assert parsed["components"] == [accepted]

    # Unique top-level box must exactly match the accepted component.
    for wrong_box in (
        math.nextafter(150.0, math.inf),
        [150, 150.0, 170.0, 170.0],
        None,
        [],
        [150.0, 150.0, 170.0],
        [150.0, 150.0, 170.0, 170.0, 1.0],
    ):
        obj = _reference_with_components([accepted])
        if isinstance(wrong_box, float):
            obj["box"][0] = wrong_box
        else:
            obj["box"] = wrong_box
        with pytest.raises(ValueError, match="reference response state"):
            response.validate_reference(
                PACKET, _exchange(_encode(obj), input_len=len(PACKET))
            )

    # State must equal accepted component count; non-unique box must be null.
    for state in ("unsupported", "ambiguous"):
        obj = _reference_with_components([accepted])
        obj["state"] = state
        with pytest.raises(ValueError, match="reference response state"):
            response.validate_reference(
                PACKET, _exchange(_encode(obj), input_len=len(PACKET))
            )
    for bad_box in ([0.0, 0.0, 1.0, 1.0], [], {}, 0):
        obj = _reference_object(state="unsupported", box=bad_box)
        with pytest.raises(ValueError, match="reference response state"):
            response.validate_reference(
                PACKET, _exchange(_encode(obj), input_len=len(PACKET))
            )

    # Two accepted components: ambiguous with null box; diagnostics and order intact.
    second = _fit_component(center=(100.0, 100.0), radius=10.0)
    components = [accepted, second]
    ambiguous = _validate_synthetic_reference(components)
    assert ambiguous["state"] == "ambiguous"
    assert ambiguous["box"] is None
    assert ambiguous["components"] == components
    for bad_state, bad_box in (("unique", list(accepted["box_xyxy"])), ("unsupported", None)):
        obj = _reference_with_components([accepted, second])
        obj["state"] = bad_state
        obj["box"] = bad_box
        with pytest.raises(ValueError, match="reference response state"):
            response.validate_reference(
                PACKET, _exchange(_encode(obj), input_len=len(PACKET))
            )

    # Rejected diagnostic components are retained in original order; unique box binds
    # to the sole accepted component regardless of its position.
    rejected = _fit_component(
        center=(math.nextafter(10.0, 0.0), 160.0), radius=10.0, status="framing"
    )
    edge = _edge_component()
    mixed_components = [edge, rejected, accepted]
    mixed_obj = _reference_with_components(mixed_components)
    mixed = response.validate_reference(
        PACKET, _exchange(_encode(mixed_obj), input_len=len(PACKET))
    )
    assert mixed["state"] == "unique"
    assert mixed["box"] == accepted["box_xyxy"]
    assert [c["status"] for c in mixed["components"]] == ["edge", "framing", "accepted"]
    assert mixed["components"] == mixed_components
    # Mutating the returned object cannot affect a fresh call or the source Exchange.
    result = _exchange(_encode(mixed_obj), input_len=len(PACKET))
    first = response.validate_reference(PACKET, result)
    first["components"][2]["status"] = "mutated"
    first["components"].pop(0)
    second_result = response.validate_reference(PACKET, result)
    assert second_result["components"] == mixed_components
    assert len(second_result["components"]) == 3


# ---------------------------------------------------------------------------
# ACTION input validation, raw equality, commands and detachment
# ---------------------------------------------------------------------------

def test_action_input_is_validated_via_canonical_original_bytes() -> None:
    result = _exchange(GO_RAW, input_len=len(ACTION_GO))
    parsed = response.validate_action(ACTION_GO, result)
    assert parsed == GO_OBJECT

    invalid_inputs = [
        bytearray(ACTION_GO),
        "text",
        None,
        b"",
        b'{"boxes": [], "labels": [], "scores": []}',
        ACTION_GO + b"\n",
        b'{"scores":[],"labels":[],"boxes":[]}',
        b'{"boxes":[],"labels":[],"scores":[],"extra":[]}',
        b'{"boxes":[[1.0,1.0,0.0,2.0]],"labels":[1],"scores":[0.5]}',
        b"not json",
        b" " * (1_048_577),
    ]
    for bad in invalid_inputs:
        with pytest.raises(ValueError) as caught:
            response.validate_action(bad, result)
        assert "action response input" in str(caught.value)


def test_action_exact_controller_bytes_detachment_and_no_invented_command() -> None:
    result = _exchange(GO_RAW, input_len=len(ACTION_GO))
    before = dataclasses.astuple(result)
    parsed = response.validate_action(ACTION_GO, result)
    assert parsed == GO_OBJECT
    assert list(parsed) == [
        "decision",
        "native_top",
        "accepted_candidate_count",
        "hold_candidate_count",
        "candidates",
    ]
    assert dataclasses.astuple(result) == before
    parsed["decision"] = "HOLD"
    parsed["candidates"].append({"invented": True})
    second = response.validate_action(ACTION_GO, result)
    assert second == GO_OBJECT
    assert second is not parsed

    # Well-formed altered evidence is never returned as a command.
    altered_payloads = [
        GO_RAW.replace(b'"decision":"GO"', b'"decision":"HOLD"', 1),
        GO_RAW.replace(b'"accepted_candidate_count":0', b'"accepted_candidate_count":1', 1),
        GO_RAW.replace(b'"accepted_candidate_count":0', b'"accepted_candidate_count":false', 1),
        GO_RAW.replace(b'"hold_candidate_count":0', b'"hold_candidate_count":0.0', 1),
        GO_RAW.replace(b'"hold_candidate_count":0', b'"hold_candidate_count":1', 1),
        GO_RAW.replace(b'"candidates":[]', b'"candidates":[{}]', 1),
        GO_RAW.replace(
            b'"native_top":null',
            b'"native_top":{"index":0,"label":1,"score":0.5,"box_xyxy_px":[130.0,130.0,190.0,190.0]}',
            1,
        ),
    ]
    for altered in altered_payloads:
        with pytest.raises(ValueError) as caught:
            response.validate_action(
                ACTION_GO, _exchange(altered, input_len=len(ACTION_GO))
            )
        assert "action response contract" in str(caught.value)
        assert "HOLD" not in str(caught.value)

    # A different canonical prediction paired with an old GO reply is rejected.
    hold_prediction = {
        "boxes": [[130.0, 130.0, 190.0, 190.0]],
        "labels": [1],
        "scores": [0.5],
    }
    hold_bytes = json.dumps(
        hold_prediction,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    with pytest.raises(ValueError) as caught:
        response.validate_action(
            hold_bytes, _exchange(GO_RAW, input_len=len(hold_bytes))
        )
    assert "action response contract" in str(caught.value)


# ---------------------------------------------------------------------------
# Real bounded isolated synthetic worker replies (artificial packets only)
# ---------------------------------------------------------------------------

def test_real_isolated_reference_replies_unique_ambiguous_unsupported_and_rejected_fit() -> None:
    unique_rgb = _frame()
    _paint_disk(unique_rgb, 160, 160, 25, (200, 0, 0))

    ambiguous_rgb = _frame()
    _paint_disk(ambiguous_rgb, 220, 80, 25, (200, 0, 0))
    _paint_disk(ambiguous_rgb, 80, 220, 25, (0, 150, 150))

    unsupported_rgb = _frame()

    framing_rgb = _frame()
    for dy in range(-65, 66):
        for dx in range(0, 66):
            if dx * dx + dy * dy <= 4225:
                framing_rgb[160 + dy, 10 + dx] = (200, 0, 0)

    cases = [
        (unique_rgb, "unique", "accepted"),
        (ambiguous_rgb, "ambiguous", "accepted"),
        (unsupported_rgb, "unsupported", None),
        (framing_rgb, "unsupported", "framing"),
    ]
    for rgb, expected_state, expected_component_status in cases:
        observation = _observation(rgb)
        packet = observation.to_bytes()
        assert len(packet) == 307_211
        result = exchange("reference", packet, deadline=time.monotonic() + 30.0)
        assert result.status == "ok"
        assert result.exit_code == 0
        assert result.stderr == b""
        parsed = response.validate_reference(packet, result)
        assert parsed["state"] == expected_state
        assert parsed["observation_sha256"] == hashlib.sha256(packet).hexdigest()
        assert result.stdout == _encode(parsed, sort_keys=True)
        if expected_component_status is None:
            assert parsed["components"] == []
            assert parsed["box"] is None
        else:
            assert expected_component_status in [
                c["status"] for c in parsed["components"]
            ]
            if expected_state == "unique":
                assert parsed["box"] == parsed["components"][0]["box_xyxy"]
            else:
                assert parsed["box"] is None
                if expected_component_status == "framing":
                    rejected = [
                        c
                        for c in parsed["components"]
                        if c["status"] == "framing"
                    ]
                    assert rejected
                    assert all(c["radius"] is not None for c in rejected)
        # An altered raw copy of this real result is rejected.
        bad_result = dataclasses.replace(
            result, stdout=result.stdout.replace(b'"state":"', b'"state":"x', 1)
        )
        with pytest.raises(ValueError):
            response.validate_reference(packet, bad_result)


def test_real_isolated_action_replies_go_and_hold() -> None:
    hold_prediction = {
        "boxes": [[130.0, 130.0, 190.0, 190.0]],
        "labels": [1],
        "scores": [0.5],
    }
    hold_input = json.dumps(
        hold_prediction,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    cases = [
        (ACTION_GO, "GO"),
        (hold_input, "HOLD"),
    ]
    for action_stdin, expected_decision in cases:
        result = exchange(
            "action", action_stdin, deadline=time.monotonic() + 30.0
        )
        assert result.status == "ok"
        assert result.exit_code == 0
        assert result.stderr == b""
        parsed = response.validate_action(action_stdin, result)
        assert parsed["decision"] == expected_decision
        assert list(parsed) == [
            "decision",
            "native_top",
            "accepted_candidate_count",
            "hold_candidate_count",
            "candidates",
        ]
        assert result.stdout == _encode(parsed, sort_keys=False)
        other = "HOLD" if expected_decision == "GO" else "GO"
        altered = result.stdout.replace(
            b'"decision":"' + expected_decision.encode() + b'"',
            b'"decision":"' + other.encode() + b'"',
            1,
        )
        assert altered != result.stdout
        with pytest.raises(ValueError, match="action response contract"):
            response.validate_action(
                action_stdin, dataclasses.replace(result, stdout=altered)
            )
