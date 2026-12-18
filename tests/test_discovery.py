"""Contract tests for PRISM-TASK-0015 private bounded discovery manifest."""

from __future__ import annotations

import codecs
import hashlib
import json
import random
from dataclasses import FrozenInstanceError

import pytest

from prism.discovery import (
    MAX_PAYLOAD_BYTES,
    SCHEMA,
    SPLIT,
    DiscoveryCase,
    discovery_cases,
    verification_order,
)
from prism.scenario import Scenario, pilot_scenarios

# docs/PRISM-003_DISCOVERY.md fixed closed grid (integer millimetres):
# seed -> (target x, screen x for levels 0, 1, 2, 3).
DISCOVERY_TABLE = {
    4101: (-35, (340, 115, 105, 95)),
    4102: (35, (350, 165, 155, 145)),
}
LATERAL_ORDER = (0, -60, 60, 110, None)
LEVEL_ORDER = (0, 1, 2, 3)
KEYS = ["lateral_mm", "level", "obstacle_mm", "schema", "screen_mm", "seed", "split"]

FIRST_BYTES = (
    b'{"lateral_mm":0,"level":0,"obstacle_mm":[-35,0,65],'
    b'"schema":"prism-003.discovery.v1","screen_mm":[340,-240,120],'
    b'"seed":4101,"split":"development"}'
)
FIRST_DIGEST = "644806d5aff0d0a5af22f3e56f845c07ce9b42e90478e6e05dfee19882c88d75"
AGGREGATE_DIGEST = "785de161923b209c4bde094ced94025d5edd9d4c5fe98de3d6b11fa3fecf61da"

BASE_JSON = json.loads(FIRST_BYTES)


class _IntSubclass(int):
    pass


def _dump(record: dict[str, object]) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )


def test_whole_geometry_table_and_primary_order():
    cases = discovery_cases()
    assert isinstance(cases, tuple)
    assert len(cases) == 40
    expected_keys = [
        (seed, lateral, level)
        for seed in DISCOVERY_TABLE
        for lateral in LATERAL_ORDER
        for level in LEVEL_ORDER
    ]
    assert len(expected_keys) == 40
    assert [(case.seed, case.lateral_mm, case.level) for case in cases] == expected_keys
    for case, (seed, lateral, level) in zip(cases, expected_keys):
        assert isinstance(case, DiscoveryCase)
        target_x, screens = DISCOVERY_TABLE[seed]
        expected_obstacle = None if lateral is None else (target_x, lateral, 65)
        assert case.obstacle_mm == expected_obstacle
        assert case.screen_mm == (screens[level], -240, 120)
        if expected_obstacle is None:
            assert case.obstacle_mm is None
        else:
            assert isinstance(case.obstacle_mm, tuple)
            assert len(case.obstacle_mm) == 3
            assert all(type(value) is int for value in case.obstacle_mm)
        assert isinstance(case.screen_mm, tuple)
        assert len(case.screen_mm) == 3
        assert all(type(value) is int for value in case.screen_mm)

    series = {(case.seed, case.lateral_mm) for case in cases}
    assert len(series) == 10
    assert sum(1 for _seed, lateral in series if lateral is not None and abs(lateral) < 85) == 6
    assert sum(1 for _seed, lateral in series if lateral is not None and abs(lateral) >= 85) == 2
    assert sum(1 for _seed, lateral in series if lateral is None) == 2


def test_schema_constants_known_bytes_and_aggregate_hash():
    assert SCHEMA == "prism-003.discovery.v1"
    assert SPLIT == "development"
    assert MAX_PAYLOAD_BYTES == 512
    first = DiscoveryCase(4101, 0, 0)
    assert first == discovery_cases()[0]
    assert first.to_bytes() == FIRST_BYTES
    assert first.digest == FIRST_DIGEST
    payloads = [case.to_bytes() for case in discovery_cases()]
    assert len(payloads) == 40
    assert len(set(payloads)) == 40
    assert hashlib.sha256(b"".join(payloads)).hexdigest() == AGGREGATE_DIGEST


def test_verification_order_is_schedule_of_primary_positions():
    cases = discovery_cases()
    schedule = verification_order()
    assert isinstance(schedule, tuple)
    assert len(schedule) == 40
    assert all(type(position) is int for position in schedule)
    assert sorted(schedule) == list(range(40))
    expected = tuple(
        base + offset for base in range(0, 40, 4) for offset in (0, 3, 2, 1)
    )
    assert schedule == expected

    groups = [
        [position for position, case in enumerate(cases) if (case.seed, case.lateral_mm) == (seed, lateral)]
        for seed in DISCOVERY_TABLE
        for lateral in LATERAL_ORDER
    ]
    assert len(groups) == 10
    for group in groups:
        assert len(group) == 4
        assert [cases[position].level for position in group] == [0, 1, 2, 3]
        assert len({cases[position].seed for position in group}) == 1
        assert len({cases[position].lateral_mm for position in group}) == 1
    assert schedule == tuple(
        position for group in groups for position in (group[0], group[3], group[2], group[1])
    )
    assert verification_order() == schedule


def test_forty_unique_identities_bytes_digests_and_disjoint_poses():
    cases = discovery_cases()
    assert len(set(cases)) == 40
    assert len({case.to_bytes() for case in cases}) == 40
    assert len({case.digest for case in cases}) == 40
    poses = {(case.obstacle_mm, case.screen_mm) for case in cases}
    assert len(poses) == 40
    pilot = pilot_scenarios()
    assert len(pilot) == 49
    pilot_poses = {(scenario.obstacle_mm, scenario.screen_mm) for scenario in pilot}
    assert poses.isdisjoint(pilot_poses)


def test_pilot_scenario_remains_distinct_and_unwidened():
    assert not issubclass(DiscoveryCase, Scenario)
    assert not issubclass(Scenario, DiscoveryCase)
    assert not any(isinstance(case, Scenario) for case in discovery_cases())
    for seed in (3000, 3001, 3002, 3003, 3004, 3005, 3006, 3007):
        with pytest.raises(ValueError, match="seed"):
            DiscoveryCase(seed, 0, 0)
    with pytest.raises(ValueError, match="seed"):
        Scenario(4101, "on_clear")
    with pytest.raises(ValueError):
        DiscoveryCase.from_bytes(Scenario(3001, "on_clear").to_bytes())


def test_matched_series_invariants_and_absent_screen_alignment():
    cases = discovery_cases()
    for seed, (target_x, screens) in DISCOVERY_TABLE.items():
        for lateral in LATERAL_ORDER:
            series = [case for case in cases if case.seed == seed and case.lateral_mm == lateral]
            assert [case.level for case in series] == list(LEVEL_ORDER)
            assert len({case.obstacle_mm for case in series}) == 1
            if lateral is None:
                assert all(case.obstacle_mm is None for case in series)
            else:
                assert all(case.obstacle_mm == (target_x, lateral, 65) for case in series)
            assert len({case.screen_mm[1:] for case in series}) == 1
            assert [case.screen_mm for case in series] == [
                (screens[level], -240, 120) for level in LEVEL_ORDER
            ]
            assert len({case.screen_mm[0] for case in series}) == 4
        for level in LEVEL_ORDER:
            same_seed_level = [case for case in cases if case.seed == seed and case.level == level]
            assert len(same_seed_level) == 5
            assert {case.lateral_mm for case in same_seed_level} == set(LATERAL_ORDER)
            assert {case.screen_mm for case in same_seed_level} == {
                (screens[level], -240, 120)
            }
            absent = [case for case in same_seed_level if case.lateral_mm is None]
            assert len(absent) == 1
            assert all(case.screen_mm == absent[0].screen_mm for case in same_seed_level)


def test_absent_series_is_shared_and_not_duplicated():
    absents = [case for case in discovery_cases() if case.lateral_mm is None]
    assert len(absents) == 8
    assert [(case.seed, case.level) for case in absents] == [
        (seed, level) for seed in DISCOVERY_TABLE for level in LEVEL_ORDER
    ]
    assert all(case.obstacle_mm is None for case in absents)
    assert DiscoveryCase(4101, None, 0) != DiscoveryCase(4101, 0, 0)


def test_canonical_round_trips_and_encoding_properties():
    cases = discovery_cases()
    for case in cases:
        payload = case.to_bytes()
        assert type(payload) is bytes
        assert not payload.startswith(codecs.BOM_UTF8)
        assert not payload.endswith(b"\n")
        parsed = json.loads(payload.decode("utf-8"))
        assert list(parsed) == KEYS == sorted(parsed)
        assert parsed["schema"] == "prism-003.discovery.v1"
        assert parsed["split"] == "development"
        assert parsed["seed"] == case.seed
        assert parsed["lateral_mm"] == case.lateral_mm
        assert parsed["level"] == case.level
        assert parsed["obstacle_mm"] == (
            None if case.obstacle_mm is None else list(case.obstacle_mm)
        )
        assert parsed["screen_mm"] == list(case.screen_mm)
        assert all(type(value) is int for value in parsed["screen_mm"])
        if parsed["lateral_mm"] is not None:
            assert type(parsed["lateral_mm"]) is int
        if parsed["obstacle_mm"] is not None:
            assert all(type(value) is int for value in parsed["obstacle_mm"])
        assert payload == _dump(parsed)
        expected_digest = hashlib.sha256(payload).hexdigest()
        assert case.digest == expected_digest
        assert len(case.digest) == 64 and case.digest == case.digest.lower()
        restored = DiscoveryCase.from_bytes(payload)
        assert restored == case
        assert restored.to_bytes() == payload
        assert restored.digest == expected_digest
    assert {DiscoveryCase.from_bytes(case.to_bytes()) for case in cases} == set(cases)


def test_no_global_rng_state_and_deterministic_calls():
    state = random.getstate()
    first = discovery_cases()
    assert random.getstate() == state
    second = discovery_cases()
    assert random.getstate() == state
    assert first == second
    schedule = verification_order()
    assert random.getstate() == state
    assert verification_order() == schedule


def test_immutability_and_value_semantics():
    case = DiscoveryCase(4102, 60, 2)
    with pytest.raises((FrozenInstanceError, AttributeError)):
        case.seed = 4101
    with pytest.raises((FrozenInstanceError, AttributeError)):
        case.lateral_mm = -60
    with pytest.raises((FrozenInstanceError, AttributeError)):
        case.level = 3
    with pytest.raises((FrozenInstanceError, AttributeError)):
        case.obstacle_mm = (35, 60, 65)
    with pytest.raises((FrozenInstanceError, AttributeError)):
        case.screen_mm = (155, -240, 120)
    with pytest.raises((FrozenInstanceError, AttributeError)):
        case.extra = 1
    with pytest.raises((FrozenInstanceError, AttributeError)):
        del case.seed
    assert isinstance(case.obstacle_mm, tuple)
    assert isinstance(case.screen_mm, tuple)
    assert all(type(value) is int for value in case.obstacle_mm)
    assert all(type(value) is int for value in case.screen_mm)
    assert DiscoveryCase(seed=4102, lateral_mm=60, level=2) == case
    assert hash(DiscoveryCase(4102, 60, 2)) == hash(case)
    assert len({case, DiscoveryCase(4102, 60, 2), DiscoveryCase(4102, 60, 3)}) == 2
    assert case != DiscoveryCase(4102, 60, 1)
    assert case != DiscoveryCase(4102, -60, 2)
    assert case != DiscoveryCase(4101, 60, 2)


def test_constructor_requires_grid_keys_without_defaults_or_geometry():
    with pytest.raises(TypeError):
        DiscoveryCase()
    with pytest.raises(TypeError):
        DiscoveryCase(4101)
    with pytest.raises(TypeError):
        DiscoveryCase(4101, 0)
    with pytest.raises(TypeError):
        DiscoveryCase(seed=4101, lateral_mm=0)
    with pytest.raises(TypeError):
        DiscoveryCase(4101, 0, 0, 0)
    for keyword, value in (
        ("obstacle_mm", (-35, 0, 65)),
        ("screen_mm", (340, -240, 120)),
        ("schema", "prism-003.discovery.v1"),
        ("split", "development"),
    ):
        with pytest.raises(TypeError):
            DiscoveryCase(4101, 0, 0, **{keyword: value})


def test_constructor_rejects_invalid_seed_values_and_types():
    for bad_seed in (0, 1, 3001, 4100, 4103, -4101, 410100):
        with pytest.raises(ValueError, match="seed"):
            DiscoveryCase(bad_seed, 0, 0)
    for bad_seed in (True, False, 4101.0, "4101", None, [4101], (4101,), _IntSubclass(4101)):
        with pytest.raises(TypeError, match="seed"):
            DiscoveryCase(bad_seed, 0, 0)


def test_constructor_rejects_invalid_lateral_values_and_types():
    for seed in DISCOVERY_TABLE:
        for bad_lateral in (-120, -110, -85, -61, -59, -1, 1, 59, 61, 85, 111, 120):
            with pytest.raises(ValueError, match="lateral_mm"):
                DiscoveryCase(seed, bad_lateral, 0)
        for bad_lateral in (
            True,
            False,
            0.0,
            -60.0,
            60.0,
            110.0,
            "0",
            "-60",
            [0],
            (0,),
            _IntSubclass(0),
            {"x": 0},
        ):
            with pytest.raises(TypeError, match="lateral_mm"):
                DiscoveryCase(seed, bad_lateral, 0)
        for level in LEVEL_ORDER:
            absent = DiscoveryCase(seed, None, level)
            assert absent.lateral_mm is None
            assert absent.obstacle_mm is None


def test_constructor_rejects_invalid_level_values_and_types():
    for bad_level in (-1, 4, 5, 100):
        with pytest.raises(ValueError, match="level"):
            DiscoveryCase(4101, 0, bad_level)
    for bad_level in (True, False, 0.0, 3.0, "0", None, [0], _IntSubclass(0)):
        with pytest.raises(TypeError, match="level"):
            DiscoveryCase(4101, 0, bad_level)


def test_from_bytes_rejects_wrong_payload_types_and_oversize():
    for payload in (
        "{}",
        bytearray(FIRST_BYTES),
        memoryview(FIRST_BYTES),
        None,
        123,
        ["x"],
        {},
    ):
        with pytest.raises(TypeError, match="bytes"):
            DiscoveryCase.from_bytes(payload)
    with pytest.raises(ValueError, match="512"):
        DiscoveryCase.from_bytes(b"x" * 513)
    with pytest.raises(ValueError, match="512"):
        DiscoveryCase.from_bytes(FIRST_BYTES + b" " * (513 - len(FIRST_BYTES)))


def test_from_bytes_rejects_malformed_and_noncanonical_payloads():
    reordered = json.dumps(
        {key: BASE_JSON[key] for key in reversed(KEYS)}, separators=(",", ":")
    ).encode("utf-8")
    payloads = (
        b"",
        b"{",
        b"null",
        b"[]",
        b"123",
        b'"x"',
        b"\xff",
        codecs.BOM_UTF8 + FIRST_BYTES,
        FIRST_BYTES + b"\n",
        b" " + FIRST_BYTES,
        FIRST_BYTES.replace(b",", b", "),
        reordered,
        FIRST_BYTES.replace(b'"development"', b'"\\u0064evelopment"'),
        FIRST_BYTES.replace(b'"seed":4101', b'"seed":4101.0'),
        FIRST_BYTES.replace(b'"seed":4101', b'"seed":4.101e3'),
        FIRST_BYTES.replace(b'"seed":4101', b'"seed":true'),
        FIRST_BYTES.replace(b'"lateral_mm":0', b'"lateral_mm":0.0'),
        FIRST_BYTES.replace(b'"lateral_mm":0', b'"lateral_mm":false'),
        FIRST_BYTES.replace(b'"level":0', b'"level":0.0'),
        FIRST_BYTES.replace(b'"level":0', b'"level":false'),
    )
    for payload in payloads:
        with pytest.raises(ValueError):
            DiscoveryCase.from_bytes(payload)


def test_from_bytes_rejects_missing_extra_and_duplicate_keys():
    for key in KEYS:
        record = dict(BASE_JSON)
        del record[key]
        with pytest.raises(ValueError):
            DiscoveryCase.from_bytes(_dump(record))
    with pytest.raises(ValueError):
        DiscoveryCase.from_bytes(_dump({**BASE_JSON, "extra": 1}))
    duplicate = FIRST_BYTES.replace(b'"seed":4101', b'"seed":4101,"seed":4101')
    conflicting = FIRST_BYTES.replace(b'"seed":4101', b'"seed":4101,"seed":4102')
    duplicate_schema = FIRST_BYTES.replace(
        b'"schema":"prism-003.discovery.v1"',
        b'"schema":"prism-003.discovery.v1","schema":"prism-003.discovery.v1"',
    )
    for payload in (duplicate, conflicting, duplicate_schema):
        with pytest.raises(ValueError):
            DiscoveryCase.from_bytes(payload)


def test_from_bytes_rejects_changed_schema_split_and_geometry():
    for schema in (
        "prism-003.dev.v1",
        "prism-003.discovery.v2",
        "PRISM-003.DISCOVERY.V1",
        "prism-003.discovery.v1 ",
        "",
        None,
        1,
    ):
        with pytest.raises(ValueError):
            DiscoveryCase.from_bytes(_dump({**BASE_JSON, "schema": schema}))
    for split in ("confirmation", "pilot", "development ", "DEVELOPMENT", "", None, 1):
        with pytest.raises(ValueError):
            DiscoveryCase.from_bytes(_dump({**BASE_JSON, "split": split}))
    bad_changes = (
        {"obstacle_mm": None},
        {"obstacle_mm": [-34, 0, 65]},
        {"obstacle_mm": [-35, 1, 65]},
        {"obstacle_mm": [-35, 0, 64]},
        {"obstacle_mm": [-35, 0]},
        {"obstacle_mm": [-35, 0, 65, 0]},
        {"obstacle_mm": [-35, 0.0, 65]},
        {"obstacle_mm": [-35, False, 65]},
        {"obstacle_mm": ["-35", 0, 65]},
        {"obstacle_mm": "obstacle"},
        {"obstacle_mm": {"x": -35, "y": 0, "z": 65}},
        {"screen_mm": None},
        {"screen_mm": [341, -240, 120]},
        {"screen_mm": [340, -239, 120]},
        {"screen_mm": [340, -240, 121]},
        {"screen_mm": [340, -240]},
        {"screen_mm": [340, -240, 120, 0]},
        {"screen_mm": [340.0, -240, 120]},
        {"screen_mm": [340, -240, True]},
        {"screen_mm": "screen"},
        {"screen_mm": {"x": 340, "y": -240, "z": 120}},
        {"seed": 4102},
        {"seed": 3001},
        {"lateral_mm": -60},
        {"lateral_mm": None},
        {"lateral_mm": 110},
        {"level": 1},
        {"level": 3},
        {"level": 4},
    )
    for change in bad_changes:
        with pytest.raises(ValueError):
            DiscoveryCase.from_bytes(_dump({**BASE_JSON, **change}))
    absent_bytes = DiscoveryCase(4101, None, 1).to_bytes()
    absent_json = json.loads(absent_bytes)
    assert absent_json["obstacle_mm"] is None
    with pytest.raises(ValueError):
        DiscoveryCase.from_bytes(_dump({**absent_json, "obstacle_mm": [-35, 0, 65]}))
    with pytest.raises(ValueError):
        DiscoveryCase.from_bytes(_dump({**absent_json, "lateral_mm": 0}))
    with pytest.raises(ValueError):
        DiscoveryCase.from_bytes(_dump({**absent_json, "split": "confirmation"}))
