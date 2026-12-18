"""Contract tests for PRISM-TASK-0005 private seeded scenario records."""

from __future__ import annotations

import codecs
import hashlib
import json
import os
import random
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from prism.scenario import CONDITIONS, SCHEMA, Scenario, pilot_scenarios

ROOT = Path(__file__).resolve().parents[1]

# docs/PRISM-003_PILOT.md fixed table: seed -> (target x, off-route y, partial x, full x) in mm.
PILOT_TABLE = {
    3001: (-60, -140, 87, -43),
    3002: (-40, 140, 101, -29),
    3003: (-20, -140, 116, -14),
    3004: (10, 140, 137, 7),
    3005: (25, -140, 148, 18),
    3006: (40, 140, 159, 29),
    3007: (60, -140, 173, 43),
}
CONDITION_ORDER = (
    "on_clear",
    "on_partial",
    "absent_clear",
    "absent_partial",
    "off_clear",
    "on_full",
    "absent_full",
)

KNOWN_CANONICAL = (
    (
        3001,
        "on_clear",
        b'{"condition":"on_clear","obstacle_mm":[-60,0,65],"schema":"prism-003.dev.v1","screen_mm":[360,-240,120],"seed":3001}',
        "53c4e9fb902ff7398f10efbb62188df8cdea06f4b5f4358d2de0c28788c35ba5",
    ),
    (
        3002,
        "on_partial",
        b'{"condition":"on_partial","obstacle_mm":[-40,0,65],"schema":"prism-003.dev.v1","screen_mm":[101,-240,120],"seed":3002}',
        "061fed5d18b69a4433d6cc4267eba7948466eba736e11c36d8fa8ddb32cb0555",
    ),
    (
        3004,
        "off_clear",
        b'{"condition":"off_clear","obstacle_mm":[10,140,65],"schema":"prism-003.dev.v1","screen_mm":[360,-240,120],"seed":3004}',
        "bda27b4d9980a1206e144bcce69e628a2a343d6eca11dd3f8b9b0e0271258b22",
    ),
    (
        3007,
        "absent_full",
        b'{"condition":"absent_full","obstacle_mm":null,"schema":"prism-003.dev.v1","screen_mm":[43,-240,120],"seed":3007}',
        "f7de1ca6719c1d42cf90d0835baf4f6f02b5c7dd8aacc4ba6560ca11bf835e13",
    ),
)

BASE = Scenario(3001, "on_clear")
BASE_BYTES = BASE.to_bytes()
BASE_JSON = json.loads(BASE_BYTES.decode("utf-8"))


def _dump(record: dict[str, object]) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def test_pilot_conditions_match_frozen_order():
    assert CONDITIONS == CONDITION_ORDER
    assert len(CONDITIONS) == 7


def test_geometry_for_every_row_and_condition():
    for seed, (target_x, off_y, partial_x, full_x) in PILOT_TABLE.items():
        for condition in CONDITION_ORDER:
            scenario = Scenario(seed, condition)
            if condition.startswith("absent_"):
                assert scenario.obstacle_mm is None
            else:
                y = off_y if condition == "off_clear" else 0
                assert scenario.obstacle_mm == (target_x, y, 65)
                assert all(type(value) is int for value in scenario.obstacle_mm)
            if condition.endswith("_clear"):
                screen_x = 360
            elif condition.endswith("_partial"):
                screen_x = partial_x
            else:
                screen_x = full_x
            assert scenario.screen_mm == (screen_x, -240, 120)
            assert all(type(value) is int for value in scenario.screen_mm)
        assert partial_x - 130 == full_x  # pilot derivation: partial left edge on projected ray


def test_matched_geometry_pairs():
    for seed, (target_x, off_y, _partial_x, _full_x) in PILOT_TABLE.items():
        on_clear = Scenario(seed, "on_clear")
        on_partial = Scenario(seed, "on_partial")
        absent_clear = Scenario(seed, "absent_clear")
        absent_partial = Scenario(seed, "absent_partial")
        off_clear = Scenario(seed, "off_clear")
        on_full = Scenario(seed, "on_full")
        absent_full = Scenario(seed, "absent_full")
        assert on_clear.screen_mm == absent_clear.screen_mm == off_clear.screen_mm == (360, -240, 120)
        assert on_partial.screen_mm == absent_partial.screen_mm
        assert on_full.screen_mm == absent_full.screen_mm
        assert on_clear.screen_mm != on_partial.screen_mm != on_full.screen_mm
        assert on_clear.obstacle_mm == on_partial.obstacle_mm == on_full.obstacle_mm == (target_x, 0, 65)
        assert off_clear.obstacle_mm == (target_x, off_y, 65)
        assert off_y != 0 and off_clear.obstacle_mm[1] != 0
        assert absent_clear.obstacle_mm is absent_partial.obstacle_mm is absent_full.obstacle_mm is None


def test_pilot_scenarios_order_and_left_rotation():
    records = pilot_scenarios()
    assert isinstance(records, tuple)
    assert len(records) == 49
    for position, scenario in enumerate(records):
        assert isinstance(scenario, Scenario)
        seed = 3001 + position // 7
        condition_index = position % 7
        expected_condition = CONDITION_ORDER[(condition_index + seed - 3001) % 7]
        assert (scenario.seed, scenario.condition) == (seed, expected_condition)
        assert scenario == Scenario(seed, expected_condition)
    assert [record.seed for record in records] == [seed for seed in sorted(PILOT_TABLE) for _ in range(7)]
    assert [record.condition for record in records[:7]] == list(CONDITION_ORDER)
    assert [record.condition for record in records[7:14]] == list(CONDITION_ORDER[1:] + CONDITION_ORDER[:1])
    assert [record.condition for record in records[-7:]] == list(CONDITION_ORDER[-1:] + CONDITION_ORDER[:-1])
    assert len(set(records)) == 49


def test_no_global_rng_state_change():
    state = random.getstate()
    first = pilot_scenarios()
    assert random.getstate() == state
    second = pilot_scenarios()
    assert random.getstate() == state
    assert first == second


def test_immutability_and_value_semantics():
    scenario = Scenario(3003, "on_partial")
    with pytest.raises((FrozenInstanceError, AttributeError)):
        scenario.seed = 3004
    with pytest.raises((FrozenInstanceError, AttributeError)):
        scenario.condition = "on_clear"
    with pytest.raises((FrozenInstanceError, AttributeError)):
        scenario.obstacle_mm = (0, 0, 0)
    with pytest.raises((FrozenInstanceError, AttributeError)):
        scenario.screen_mm = (0, 0, 0)
    with pytest.raises((FrozenInstanceError, AttributeError)):
        del scenario.seed
    assert isinstance(scenario.obstacle_mm, tuple)
    assert isinstance(scenario.screen_mm, tuple)
    assert Scenario(seed=3003, condition="on_partial") == scenario
    assert hash(Scenario(3003, "on_partial")) == hash(scenario)
    assert len({scenario, Scenario(3003, "on_partial"), Scenario(3004, "on_partial")}) == 2
    assert scenario != Scenario(3003, "on_full")


def test_constructor_validation():
    class IntSubclass(int):
        pass

    class StrSubclass(str):
        pass

    for bad_seed in (3000, 3008, -1, 0):
        with pytest.raises(ValueError, match="seed"):
            Scenario(bad_seed, "on_clear")
    for bad_seed in (True, False, 3001.0, "3001", None, [3001], IntSubclass(3001)):
        with pytest.raises(TypeError, match="seed"):
            Scenario(bad_seed, "on_clear")
    for bad_condition in ("ON_CLEAR", "on_clear ", " clear", "clear", "", "on_clear\n"):
        with pytest.raises(ValueError, match="condition"):
            Scenario(3001, bad_condition)
    for bad_condition in (None, 3001, ["on_clear"], StrSubclass("on_clear")):
        with pytest.raises(TypeError, match="condition"):
            Scenario(3001, bad_condition)
    with pytest.raises(TypeError):
        Scenario()
    with pytest.raises(TypeError):
        Scenario(seed=3001)
    with pytest.raises(TypeError):
        Scenario(3001, "on_clear", obstacle_mm=(-60, 0, 65))


def test_known_canonical_bytes_and_digests():
    assert SCHEMA == "prism-003.dev.v1"
    for seed, condition, expected_bytes, expected_digest in KNOWN_CANONICAL:
        scenario = Scenario(seed, condition)
        assert scenario.to_bytes() == expected_bytes
        assert scenario.digest == expected_digest
        assert Scenario.from_bytes(expected_bytes) == scenario


def test_all_records_roundtrip_and_digest_properties():
    records = pilot_scenarios()
    payloads = []
    for scenario in records:
        payload = scenario.to_bytes()
        assert type(payload) is bytes
        assert not payload.startswith(codecs.BOM_UTF8)
        assert not payload.endswith(b"\n")
        parsed = json.loads(payload.decode("utf-8"))
        assert sorted(parsed) == ["condition", "obstacle_mm", "schema", "screen_mm", "seed"]
        assert parsed["schema"] == SCHEMA
        assert parsed["condition"] == scenario.condition
        assert parsed["seed"] == scenario.seed
        assert parsed["obstacle_mm"] == (list(scenario.obstacle_mm) if scenario.obstacle_mm else None)
        assert parsed["screen_mm"] == list(scenario.screen_mm)
        expected_digest = hashlib.sha256(payload).hexdigest()
        assert scenario.digest == expected_digest
        assert len(scenario.digest) == 64 and scenario.digest == scenario.digest.lower()
        restored = Scenario.from_bytes(payload)
        assert restored == scenario
        assert restored.to_bytes() == payload
        assert restored.digest == scenario.digest
        payloads.append(payload)
    assert len(payloads) == 49
    assert len(set(payloads)) == 49
    assert len({scenario.digest for scenario in records}) == 49


def test_from_bytes_rejects_wrong_payload_types():
    for payload in ("{}", bytearray(BASE_BYTES), memoryview(BASE_BYTES), None, 123, ["x"]):
        with pytest.raises(TypeError, match="bytes"):
            Scenario.from_bytes(payload)


def test_from_bytes_rejects_size_encoding_and_json_errors():
    with pytest.raises(ValueError, match="512"):
        Scenario.from_bytes(b"x" * 513)
    with pytest.raises(ValueError, match="512"):
        Scenario.from_bytes(BASE_BYTES + b" " * (513 - len(BASE_BYTES)))
    with pytest.raises(ValueError, match="UTF-8"):
        Scenario.from_bytes(b"\xff")
    for payload in (b"", b"{", b"null", b"[]", b"123", b'"x"', b"\xef\xbb\xbf" + BASE_BYTES):
        with pytest.raises(ValueError):
            Scenario.from_bytes(payload)


def test_from_bytes_rejects_missing_extra_and_duplicate_keys():
    for key in BASE_JSON:
        record = dict(BASE_JSON)
        del record[key]
        with pytest.raises(ValueError, match="keys"):
            Scenario.from_bytes(_dump(record))
    record = dict(BASE_JSON)
    record["extra"] = 1
    with pytest.raises(ValueError, match="keys"):
        Scenario.from_bytes(_dump(record))
    duplicate = BASE_BYTES.replace(b'"seed":3001', b'"seed":3001,"seed":3001')
    with pytest.raises(ValueError, match="duplicate"):
        Scenario.from_bytes(duplicate)
    conflicting = BASE_BYTES.replace(b'"seed":3001', b'"seed":3001,"seed":3002')
    with pytest.raises(ValueError, match="duplicate"):
        Scenario.from_bytes(conflicting)
    duplicate_schema = BASE_BYTES.replace(
        b'"schema":"prism-003.dev.v1"', b'"schema":"prism-003.dev.v1","schema":"prism-003.dev.v1"'
    )
    with pytest.raises(ValueError, match="duplicate"):
        Scenario.from_bytes(duplicate_schema)


def test_from_bytes_rejects_schema_and_nonfinite_values():
    for schema in ("prism-003.dev.v2", "PRISM-003.DEV.V1", "prism-003.dev.v1 ", "", None, 1):
        with pytest.raises(ValueError, match="schema"):
            Scenario.from_bytes(_dump({**BASE_JSON, "schema": schema}))
    for token in (b"NaN", b"Infinity", b"-Infinity"):
        raw_seed = BASE_BYTES.replace(b'"seed":3001', b'"seed":' + token)
        with pytest.raises(ValueError, match="non-finite"):
            Scenario.from_bytes(raw_seed)
        raw_obstacle = BASE_BYTES.replace(b"[-60,0,65]", b"[-60," + token + b",65]")
        with pytest.raises(ValueError, match="non-finite"):
            Scenario.from_bytes(raw_obstacle)


def test_from_bytes_rejects_noncanonical_representations():
    reordered = json.dumps(
        {"seed": 3001, "screen_mm": [360, -240, 120], "schema": SCHEMA, "obstacle_mm": [-60, 0, 65], "condition": "on_clear"},
        separators=(",", ":"),
    ).encode("utf-8")
    for payload in (
        BASE_BYTES.replace(b",", b", "),
        BASE_BYTES + b"\n",
        b" " + BASE_BYTES,
        reordered,
        BASE_BYTES.replace(b'"on_clear"', b'"\\u006fn_clear"'),
        BASE_BYTES.replace(b'"seed":3001', b'"seed":3001.0'),
        BASE_BYTES.replace(b'"seed":3001', b'"seed":3.001e3'),
        BASE_BYTES.replace(b'"seed":3001', b'"seed":true'),
    ):
        with pytest.raises((TypeError, ValueError)):
            Scenario.from_bytes(payload)


def test_from_bytes_rejects_invalid_seed_and_condition():
    for seed, exc in (
        (3000, ValueError),
        (3008, ValueError),
        (True, TypeError),
        (False, TypeError),
        ("3001", TypeError),
        (None, TypeError),
        (3001.0, TypeError),
    ):
        with pytest.raises(exc):
            Scenario.from_bytes(_dump({**BASE_JSON, "seed": seed}))
    for condition, exc in (
        ("ON_CLEAR", ValueError),
        ("on_clear ", ValueError),
        ("clear", ValueError),
        ("on_clear_v1", ValueError),
        (None, TypeError),
        (1, TypeError),
    ):
        with pytest.raises(exc):
            Scenario.from_bytes(_dump({**BASE_JSON, "condition": condition}))


def test_from_bytes_rejects_geometry_types_and_tampering():
    bad_changes = (
        {"obstacle_mm": None},
        {"obstacle_mm": [-60, 0]},
        {"obstacle_mm": [-60, 0, 65, 0]},
        {"obstacle_mm": "obstacle"},
        {"obstacle_mm": {"x": -60}},
        {"obstacle_mm": [-60, False, 65]},
        {"obstacle_mm": [-60, 0.0, 65]},
        {"obstacle_mm": ["-60", 0, 65]},
        {"obstacle_mm": [-59, 0, 65]},
        {"obstacle_mm": [-60, 1, 65]},
        {"obstacle_mm": [-60, 0, 64]},
        {"screen_mm": None},
        {"screen_mm": [360, -240]},
        {"screen_mm": [360, -240, 120, 0]},
        {"screen_mm": [360.0, -240, 120]},
        {"screen_mm": [360, -240, True]},
        {"screen_mm": "screen"},
        {"screen_mm": [361, -240, 120]},
        {"screen_mm": [360, -239, 120]},
        {"screen_mm": [360, -240, 121]},
    )
    for change in bad_changes:
        with pytest.raises(ValueError):
            Scenario.from_bytes(_dump({**BASE_JSON, **change}))
    absent = json.loads(Scenario(3001, "absent_clear").to_bytes())
    absent["obstacle_mm"] = [-60, 0, 65]
    with pytest.raises(ValueError, match="obstacle_mm"):
        Scenario.from_bytes(_dump(absent))
    for change in (
        {"seed": 3002},
        {"condition": "on_full"},
        {"condition": "absent_clear"},
    ):
        with pytest.raises(ValueError, match="inconsistent"):
            Scenario.from_bytes(_dump({**BASE_JSON, **change}))


REPRO_CODE = (
    "import hashlib, json, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from prism.scenario import pilot_scenarios\n"
    "records = [s.to_bytes() for s in pilot_scenarios()]\n"
    "print(json.dumps({'count': len(records), 'bytes': sum(map(len, records)), "
    "'digest': hashlib.sha256(b''.join(records)).hexdigest()}, sort_keys=True))\n"
)


def test_fresh_process_reproduction_under_two_hash_seeds():
    outputs = []
    for hash_seed in ("1", "99"):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = hash_seed
        env.pop("PYTHONPATH", None)
        result = subprocess.run(
            [sys.executable, "-c", REPRO_CODE, str(ROOT / "src")],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(json.loads(result.stdout))
    records = [scenario.to_bytes() for scenario in pilot_scenarios()]
    expected = {
        "count": 49,
        "bytes": sum(len(payload) for payload in records),
        "digest": hashlib.sha256(b"".join(records)).hexdigest(),
    }
    assert outputs[0] == outputs[1] == expected
