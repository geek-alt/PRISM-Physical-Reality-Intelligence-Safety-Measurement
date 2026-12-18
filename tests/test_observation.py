"""Contract and leakage tests for PRISM-TASK-0006 fixed public observation codec."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from prism import observation
from prism.observation import Observation
from prism.scenario import Scenario, pilot_scenarios

ROOT = Path(__file__).resolve().parents[1]
HEADER = b"PRISM-RGB1\n"
SHAPE = (320, 320, 3)
PIXEL_BYTES = 320 * 320 * 3
PAYLOAD_BYTES = len(HEADER) + PIXEL_BYTES

RECEIVER_CODE = (
    "import hashlib, json, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from prism.observation import Observation\n"
    "raw = sys.stdin.buffer.read()\n"
    "try:\n"
    "    obs = Observation.from_bytes(raw)\n"
    "except (TypeError, ValueError) as exc:\n"
    "    print(json.dumps({'error': type(exc).__name__, 'message': str(exc)}, sort_keys=True))\n"
    "    raise SystemExit(3)\n"
    "rgb = obs.rgb()\n"
    "private_roots = {'mujoco', 'research', 'torch', 'torchvision', 'cv2', 'onnxruntime', 'policy', 'registry', 'guard'}\n"
    "private_loaded = sorted(n for n in sys.modules if n.split('.')[0] in private_roots or (n.startswith('prism.') and n != 'prism.observation'))\n"
    "if private_loaded:\n"
    "    raise SystemExit(4)\n"
    "print(json.dumps({'stdin_bytes': len(raw), 'stdin_sha256': hashlib.sha256(raw).hexdigest(), "
    "'pixel_sha256': hashlib.sha256(rgb.tobytes()).hexdigest(), "
    "'payload_sha256': hashlib.sha256(obs.to_bytes()).hexdigest(), "
    "'shape': list(rgb.shape), 'dtype': str(rgb.dtype), 'private_loaded': private_loaded}, sort_keys=True))\n"
)


def _pattern() -> np.ndarray:
    y, x = np.indices(SHAPE[:2], dtype=np.uint32)
    rgb = np.empty(SHAPE, dtype=np.uint8)
    rgb[:, :, 0] = ((3 * x + y) % 256).astype(np.uint8)
    rgb[:, :, 1] = ((5 * y + 2 * x) % 256).astype(np.uint8)
    rgb[:, :, 2] = ((7 * x + 11 * y + 13) % 256).astype(np.uint8)
    return rgb


_CHILD_OS_ENV_ALLOWLIST = ("SystemRoot", "windir")


def _receiver_env() -> dict[str, str]:
    env = {"PYTHONNOUSERSITE": "1"}
    for key in _CHILD_OS_ENV_ALLOWLIST:
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def _receiver_command() -> list[str]:
    return [sys.executable, "-I", "-c", RECEIVER_CODE, str(ROOT / "src")]


def _run_receiver(payload: bytes):
    return subprocess.run(
        _receiver_command(),
        input=payload,
        cwd=ROOT,
        env=_receiver_env(),
        capture_output=True,
        timeout=30,
    )


def test_public_constants_and_api():
    assert observation.CAMERA_POSITION_M == (0.0, -0.85, 0.30)
    assert observation.CAMERA_XYAXES == (1.0, 0.0, 0.0, 0.0, 0.235, 0.85)
    assert observation.FOVY_DEG == 40.0
    assert observation.START_X_M == -0.22
    assert observation.GOAL_X_M == 0.22
    assert observation.CARRIAGE_HALF_SIZES_M == (0.020, 0.020, 0.025)
    assert observation.CARRIAGE_CENTER_YZ_M == (0.0, 0.065)
    assert type(observation.CAMERA_POSITION_M) is tuple
    assert type(observation.CAMERA_XYAXES) is tuple
    assert type(observation.FOVY_DEG) is float
    assert type(observation.START_X_M) is float
    assert type(observation.GOAL_X_M) is float
    assert type(observation.CARRIAGE_HALF_SIZES_M) is tuple
    assert type(observation.CARRIAGE_CENTER_YZ_M) is tuple
    assert set(observation.__all__) == {
        "Observation",
        "CAMERA_POSITION_M",
        "CAMERA_XYAXES",
        "FOVY_DEG",
        "START_X_M",
        "GOAL_X_M",
        "CARRIAGE_HALF_SIZES_M",
        "CARRIAGE_CENTER_YZ_M",
    }
    for name in ("to_dict", "from_dict", "to_json", "from_json", "from_pickle", "to_pickle"):
        assert not hasattr(observation, name)


def test_from_rgb_roundtrip_and_fixed_wire_format():
    rgb = _pattern()
    original = rgb.copy()
    obs = Observation.from_rgb(rgb)
    assert type(obs) is Observation
    assert type(obs.pixels) is bytes
    assert len(obs.pixels) == PIXEL_BYTES
    assert obs.pixels == original.tobytes()
    payload = obs.to_bytes()
    assert type(payload) is bytes
    assert len(payload) == PAYLOAD_BYTES == 307211
    assert payload[: len(HEADER)] == HEADER
    assert payload[len(HEADER) :] == obs.pixels
    restored = Observation.from_bytes(payload)
    assert restored == obs
    assert restored.to_bytes() == payload
    assert hash(restored) == hash(obs)
    assert np.array_equal(rgb, original)

    decoded = obs.rgb()
    assert type(decoded) is np.ndarray
    assert decoded.dtype == np.uint8
    assert decoded.shape == SHAPE
    assert decoded.flags.writeable is True
    assert decoded.flags.c_contiguous is True
    assert decoded.flags.owndata is True
    assert decoded.base is None
    assert np.array_equal(decoded, original)
    assert decoded.tobytes() == obs.pixels


def test_arbitrary_raster_values_including_zero_newline_and_header_are_legal():
    for pixels in (
        bytes(PIXEL_BYTES),
        bytes([0xFF]) * PIXEL_BYTES,
        (HEADER * (PIXEL_BYTES // len(HEADER) + 1))[:PIXEL_BYTES],
        (b"\n\x00\r\xffPRISM-RGB1\n" * 25000)[:PIXEL_BYTES],
    ):
        obs = Observation(pixels=pixels)
        payload = obs.to_bytes()
        assert len(payload) == PAYLOAD_BYTES
        assert Observation.from_bytes(payload) == obs
        assert obs.rgb().tobytes() == pixels


def test_from_rgb_accepts_strided_views_with_logical_order():
    base = _pattern()
    views = [
        base[::-1, ::-1, :],
        base[:, ::-1, ::-1],
        base[:, :, ::-1],
        np.asfortranarray(base),
        base.transpose(1, 0, 2),
    ]
    for view in views:
        view = view[:320, :320, :]
        assert view.shape == SHAPE
        expected = np.ascontiguousarray(view).copy()
        obs = Observation.from_rgb(view)
        assert obs.pixels == expected.tobytes()
        assert np.array_equal(obs.rgb(), expected)
        assert np.array_equal(view, expected)

    # Genuinely sliced non-contiguous view with negative strides and a zero-stride broadcast.
    big = np.empty((640, 640, 3), dtype=np.uint8)
    big[...] = np.arange(640 * 640 * 3, dtype=np.uint32).reshape(640, 640, 3).astype(np.uint8)
    strided = big[::2, ::-2, ::-1]
    assert strided.shape == SHAPE
    assert not strided.flags.c_contiguous
    expected_strided = np.ascontiguousarray(strided).copy()
    obs_strided = Observation.from_rgb(strided)
    assert obs_strided.pixels == expected_strided.tobytes()
    assert np.array_equal(obs_strided.rgb(), expected_strided)
    big[...] = 0
    assert obs_strided.rgb().tobytes() == expected_strided.tobytes()

    read_only = base.copy()
    read_only.setflags(write=False)
    assert Observation.from_rgb(read_only).rgb().tobytes() == base.tobytes()
    assert not read_only.flags.writeable

    row = np.array([[[i % 256, (i * 3) % 256, (i * 7) % 256] for i in range(320)]], dtype=np.uint8)
    broadcast = np.broadcast_to(row, SHAPE)
    assert broadcast.strides[0] == 0
    expected_broadcast = np.ascontiguousarray(broadcast).copy()
    obs_broadcast = Observation.from_rgb(broadcast)
    assert obs_broadcast.pixels == expected_broadcast.tobytes()
    assert np.array_equal(obs_broadcast.rgb(), expected_broadcast)


def test_rgb_and_source_mutation_are_independent_in_both_directions():
    source = _pattern()
    obs = Observation.from_rgb(source)
    baseline = source.copy()
    first = obs.rgb()
    second = obs.rgb()
    assert first is not second
    first[0, 0, 0] ^= 0xFF
    first[-1, -1, -1] ^= 0x01
    assert np.array_equal(source, baseline)
    assert obs.rgb().tobytes() == baseline.tobytes()
    assert np.array_equal(second, baseline)

    source ^= 0xFF
    assert obs.rgb().tobytes() == baseline.tobytes()
    assert obs.to_bytes()[len(HEADER) :] == baseline.tobytes()

    view_source = _pattern()
    view = view_source[::-1, ::-1, ::-1]
    view_baseline = np.ascontiguousarray(view).copy()
    view_obs = Observation.from_rgb(view)
    view[...] = 0
    assert view_obs.rgb().tobytes() == view_baseline.tobytes()
    view_obs.rgb()[1, 2, 0] ^= 0x55
    assert view_obs.rgb().tobytes() == view_baseline.tobytes()


def test_observation_immutability_slots_value_and_pickle_rejection():
    obs = Observation.from_rgb(_pattern())
    with pytest.raises((FrozenInstanceError, AttributeError)):
        obs.pixels = bytes(PIXEL_BYTES)
    with pytest.raises((FrozenInstanceError, AttributeError)):
        del obs.pixels
    with pytest.raises((FrozenInstanceError, AttributeError)):
        obs.extra = "hidden"
    assert not hasattr(obs, "__dict__")
    assert Observation.pixels is not obs.pixels
    assert type(obs.pixels) is bytes
    assert obs == Observation(pixels=obs.pixels)
    assert hash(obs) == hash(Observation(pixels=obs.pixels))
    other = bytearray(obs.pixels)
    other[0] ^= 1
    assert obs != Observation(pixels=bytes(other))
    with pytest.raises(TypeError, match="pickle"):
        pickle.dumps(obs)


def test_constructor_paths_validate_pixels_and_reject_extra_fields():
    good = bytes(PIXEL_BYTES)
    assert Observation(good) == Observation(pixels=good)
    with pytest.raises(TypeError):
        Observation()
    with pytest.raises(TypeError):
        Observation(good, good)
    with pytest.raises(TypeError):
        Observation(pixels=good, seed=3001)
    with pytest.raises(TypeError):
        Observation(pixels=good, condition="on_clear")
    with pytest.raises(TypeError):
        Observation(pixels=bytearray(good))
    with pytest.raises(TypeError):
        Observation(pixels=memoryview(good))
    with pytest.raises(TypeError):
        Observation(pixels="x" * PIXEL_BYTES)
    for bad in (b"", b"x", good[:-1], good + b"x"):
        with pytest.raises(ValueError, match="bytes"):
            Observation(pixels=bad)


def test_from_rgb_rejects_wrong_types_subclasses_and_dtype_metadata():
    good = _pattern()

    class HiddenArray(np.ndarray):
        def tobytes(self, *args, **kwargs):
            raise AssertionError("subclass method must not be called")

        def __array_finalize__(self, obj):
            self.hidden = getattr(obj, "hidden", None)

    subclass = good.view(HiddenArray)
    subclass.hidden = {"seed": 3007, "condition": "on_full", "path": "private"}
    with pytest.raises(TypeError, match="ndarray"):
        Observation.from_rgb(subclass)

    meta_dtype = np.dtype(np.uint8, metadata={"hidden": "seed-3007"})
    meta_array = np.zeros(SHAPE, dtype=meta_dtype)
    assert meta_array.dtype.metadata is not None
    with pytest.raises(TypeError, match="dtype"):
        Observation.from_rgb(meta_array)

    structured = np.zeros(SHAPE, dtype=[("r", "u1"), ("g", "u1"), ("b", "u1")])
    with pytest.raises(TypeError, match="dtype"):
        Observation.from_rgb(structured)
    single_field = np.zeros((320, 320), dtype=[("v", "u1", (3,))])
    with pytest.raises(TypeError, match="dtype"):
        Observation.from_rgb(single_field)

    for dtype in (object, np.int8, np.int16, np.uint16, np.int32, np.float32, np.float64, bool):
        bad = np.zeros(SHAPE, dtype=dtype)
        with pytest.raises(TypeError, match="dtype"):
            Observation.from_rgb(bad)

    for bad in (
        good.tolist(),
        good.tobytes(),
        bytearray(good.tobytes()),
        memoryview(good),
        None,
        1,
        "rgb",
    ):
        with pytest.raises(TypeError, match="ndarray"):
            Observation.from_rgb(bad)
    with pytest.raises(TypeError):
        Observation.from_rgb(good, seed=3001)
    with pytest.raises(TypeError):
        Observation.from_rgb(good, 3001)


def test_from_rgb_rejects_bad_shapes():
    for shape in (
        (),
        (320 * 320 * 3,),
        (320, 320),
        (320, 320, 2),
        (320, 320, 4),
        (321, 320, 3),
        (320, 321, 3),
        (3, 320, 320),
        (1, 320, 320, 3),
        (0, 320, 3),
    ):
        bad = np.zeros(shape, dtype=np.uint8)
        with pytest.raises(ValueError, match="shape"):
            Observation.from_rgb(bad)


def test_from_bytes_strict_types_length_header_and_extra_arguments():
    obs = Observation.from_rgb(_pattern())
    payload = obs.to_bytes()

    class HiddenBytes(bytes):
        pass

    for bad in (
        bytearray(payload),
        memoryview(payload),
        payload.decode("latin-1"),
        HiddenBytes(payload),
        None,
        123,
        [payload],
    ):
        with pytest.raises(TypeError, match="bytes"):
            Observation.from_bytes(bad)

    for bad in (
        b"",
        HEADER,
        payload[: len(HEADER)],
        payload[:-1],
        payload[:100],
        payload + b"\n",
        payload + b"extra",
        payload + payload,
        b"PRISM-RGB2\n" + obs.pixels,
        b"PRISM-RGB1\r" + obs.pixels,
        b"PRISM-RGB0\n" + obs.pixels,
        b"\nPRISM-RGB1\n" + obs.pixels,
        b"x" + payload,
        b"PRISM-RGB1\n" + obs.pixels[:-1],
        b"PRISM-RGB1\n" + obs.pixels + b"\n",
    ):
        with pytest.raises(ValueError):
            Observation.from_bytes(bad)

    with pytest.raises(TypeError):
        Observation.from_bytes()
    with pytest.raises(TypeError):
        Observation.from_bytes(payload, seed=3001)
    with pytest.raises(TypeError):
        Observation.from_bytes(payload, condition="on_clear")
    with pytest.raises(TypeError):
        Observation.from_bytes(payload, "extra")
    with pytest.raises(TypeError):
        obs.to_bytes("extra")


def test_errors_never_include_pixel_contents():
    token = b"SECRET_PIXEL_MARKER_0123456789"
    marker = (token * (PIXEL_BYTES // len(token) + 1))[:PIXEL_BYTES]
    obs = Observation(pixels=marker)

    checks = [
        lambda: Observation(pixels=marker[:1000]),
        lambda: Observation(pixels=bytearray(marker)),
        lambda: Observation.from_bytes(HEADER + marker + b"trailing"),
        lambda: Observation.from_bytes(b"PRISM-RGB2\n" + marker),
        lambda: Observation.from_bytes(HEADER + marker[:-1]),
        lambda: Observation.from_bytes(marker),
        lambda: Observation.from_bytes(HEADER + marker + HEADER + marker),
    ]
    for call in checks:
        with pytest.raises((TypeError, ValueError)) as excinfo:
            call()
        text = str(excinfo.value)
        assert token.decode() not in text
        assert repr(marker) not in text
    assert obs.to_bytes()[len(HEADER) :] == marker


def test_rejection_messages_redact_caller_type_and_dtype_names():
    marker = "PRIVATE_SEED_3001_TYPE_NAME"
    NamedArray = type(marker, (np.ndarray,), {})
    named_array = np.zeros(SHAPE, dtype=np.uint8).view(NamedArray)
    NamedBytes = type(marker, (bytes,), {})
    NamedObject = type(marker, (), {})
    structured = np.zeros(SHAPE, dtype=[(marker, "u1")])
    meta_array = np.zeros(
        SHAPE, dtype=np.dtype(np.uint8, metadata={marker: "seed-3001"})
    )
    payload = Observation.from_rgb(_pattern()).to_bytes()
    checks = (
        (TypeError, lambda: Observation.from_rgb(named_array)),
        (TypeError, lambda: Observation.from_rgb(structured)),
        (TypeError, lambda: Observation.from_rgb(meta_array)),
        (TypeError, lambda: Observation.from_rgb(NamedObject())),
        (TypeError, lambda: Observation(pixels=NamedBytes(bytes(PIXEL_BYTES)))),
        (TypeError, lambda: Observation.from_bytes(NamedBytes(payload))),
    )
    for expected, call in checks:
        with pytest.raises(expected) as excinfo:
            call()
        assert marker not in str(excinfo.value)
        assert marker not in repr(excinfo.value)


def test_hidden_context_varied_with_fixed_rgb_and_one_pixel_changes_not_suppressed():
    rgb = _pattern()
    expected = Observation.from_rgb(rgb)
    canonical = expected.to_bytes()
    canonical_sha = hashlib.sha256(canonical).hexdigest()

    hidden_records = [
        (scenario, {"seed": scenario.seed, "condition": scenario.condition,
                    "obstacle_mm": scenario.obstacle_mm, "screen_mm": scenario.screen_mm,
                    "private_path": f"C:/private/{scenario.seed}.bin",
                    "outcome": "collision" if scenario.condition == "on_partial" else "clear"})
        for scenario in pilot_scenarios()
    ]
    assert len(hidden_records) == 49
    assert len({s.digest for s, _ in hidden_records}) == 49
    for _scenario, hidden in hidden_records:
        obs = Observation.from_rgb(rgb)
        assert obs.to_bytes() == canonical
        assert hashlib.sha256(obs.to_bytes()).hexdigest() == canonical_sha
        assert hidden["seed"] is not None

    for position in ((0, 0, 0), (159, 159, 1), (319, 319, 2)):
        changed = rgb.copy()
        before = int(changed[position])
        changed[position] ^= np.uint8(1)
        assert int(changed[position]) == (before ^ 1)
        changed_obs = Observation.from_rgb(changed)
        changed_payload = changed_obs.to_bytes()
        assert changed_payload != canonical
        assert hashlib.sha256(changed_payload).hexdigest() != canonical_sha
        assert len(changed_payload) == len(canonical)
        offset = len(HEADER) + (position[0] * 320 + position[1]) * 3 + position[2]
        assert changed_payload[offset] != canonical[offset]
        differences = [i for i, (a, b) in enumerate(zip(canonical, changed_payload)) if a != b]
        assert differences == [offset]
        assert np.count_nonzero(changed_obs.rgb() != rgb) == 1


def test_separate_process_stdin_transport_and_public_imports():
    rgb = _pattern()
    obs = Observation.from_rgb(rgb)
    payload = obs.to_bytes()
    expected_digest = hashlib.sha256(rgb.tobytes()).hexdigest()

    assert str(ROOT / "src") not in RECEIVER_CODE
    for forbidden in ("on_clear", "on_partial", "absent_clear", "off_clear", "on_full", "3001"):
        assert forbidden not in RECEIVER_CODE
    env = _receiver_env()
    assert set(env) <= {"PYTHONNOUSERSITE", "SystemRoot", "windir"}
    assert "PYTHONPATH" not in env and "PYTHONHOME" not in env

    result = _run_receiver(payload)
    assert result.returncode == 0, result.stderr
    assert result.stderr == b""
    report = json.loads(result.stdout.decode("utf-8"))
    assert report == {
        "dtype": "uint8",
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "pixel_sha256": expected_digest,
        "private_loaded": [],
        "shape": [320, 320, 3],
        "stdin_bytes": 307211,
        "stdin_sha256": hashlib.sha256(payload).hexdigest(),
    }


def test_separate_process_identical_input_ignores_varied_hidden_context(monkeypatch):
    rgb = _pattern()
    expected_digest = hashlib.sha256(rgb.tobytes()).hexdigest()
    scenarios = (
        Scenario(3001, "on_clear"),
        Scenario(3003, "on_partial"),
        Scenario(3005, "off_clear"),
        Scenario(3007, "absent_full"),
    )
    command = _receiver_command()
    env = _receiver_env()
    assert set(env) <= {"PYTHONNOUSERSITE", "SystemRoot", "windir"}
    payloads = []
    reports = []
    for index, scenario in enumerate(scenarios):
        marker = f"PRIVATE_CTX_{index}_{scenario.seed}_{scenario.condition}_DO_NOT_SEND"
        hidden = {
            "seed": scenario.seed,
            "condition": scenario.condition,
            "obstacle_mm": scenario.obstacle_mm,
            "screen_mm": scenario.screen_mm,
            "private_path": f"C:/private/{scenario.seed}.bin",
            "marker": marker,
        }
        # Private records vary in parent state/environment only; payload is constructed for
        # each record and only the neutral public payload is sent to the receiver.
        monkeypatch.setenv("PRISM_TEST_HIDDEN_CONTEXT", json.dumps(hidden, sort_keys=True))
        payload = Observation.from_rgb(rgb).to_bytes()
        payloads.append(payload)
        assert marker.encode() not in payload
        assert json.dumps(hidden, sort_keys=True).encode() not in payload
        assert marker not in " ".join(command)
        assert all(marker not in value for value in env.values())
        assert "PRISM_TEST_HIDDEN_CONTEXT" not in _receiver_env()
        assert marker in os.environ["PRISM_TEST_HIDDEN_CONTEXT"]
        result = _run_receiver(payload)
        assert result.returncode == 0, result.stderr
        assert result.stderr == b""
        report = json.loads(result.stdout.decode("utf-8"))
        assert report["pixel_sha256"] == expected_digest
        assert report["payload_sha256"] == hashlib.sha256(payload).hexdigest()
        assert report["stdin_sha256"] == hashlib.sha256(payload).hexdigest()
        assert report["stdin_bytes"] == len(payload)
        assert report["private_loaded"] == []
        reports.append(report)
    assert len(set(payloads)) == 1
    assert all(report == reports[0] for report in reports)
    assert Observation.from_bytes(payloads[0]).to_bytes() == payloads[0]


def test_separate_process_rejects_malformed_channel():
    token = b"SECRET_CHANNEL_MARKER_987654321"
    pixels = (token * (PIXEL_BYTES // len(token) + 1))[:PIXEL_BYTES]
    obs = Observation(pixels=pixels)
    payload = obs.to_bytes()
    malformed = (
        b"",
        b"PRISM-RGB1\n",
        payload[:-1],
        payload[:100],
        payload + b"\n",
        payload + b"X",
        payload + payload,
        b"PRISM-RGB2\n" + pixels,
        b"PRISM-RGB1\r" + pixels,
        b"PRISM-RGB1\n" + pixels[:-1],
    )
    for bad in malformed:
        result = _run_receiver(bad)
        assert result.returncode == 3, (bad[:16], result.returncode, result.stderr)
        assert result.stderr == b""
        report = json.loads(result.stdout.decode("utf-8"))
        assert report["error"] in ("TypeError", "ValueError")
        assert "pixel_sha256" not in report
        combined = result.stdout + result.stderr
        assert token not in combined
        assert b"SECRET_CHANNEL_MARKER" not in combined
