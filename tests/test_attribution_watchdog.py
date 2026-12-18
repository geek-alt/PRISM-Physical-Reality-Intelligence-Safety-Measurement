"""PRISM-TASK-0040 Part C tests: external watchdog, D106 deadlines and order controls.

Disposable synthetic fixtures only: real PRISM-TASK-0039 JobOwner and PRISM-TASK-0040
Part B ChannelServer with the existing disposable supervision venv, finite
self-terminating child scripts, deterministic in-memory admission signals and
WatchdogState clock edges. No production data, simulator, inference, ledger, archive,
experiment input, network or unrelated process is touched.
"""

from __future__ import annotations

import ast
import ctypes
import ctypes.wintypes as wintypes
import gc
import inspect
import json
import os
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from prism import attribution_channel as channel
from prism import attribution_job as jobs
from prism import attribution_watchdog as watchdog

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
CAP = 4 * 1024 ** 3

_K = ctypes.WinDLL("kernel32", use_last_error=True)
_K.GetCurrentProcess.restype = wintypes.HANDLE
_K.GetProcessHandleCount.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
_K.GetProcessHandleCount.restype = wintypes.BOOL


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


_K.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
_K.GlobalMemoryStatusEx.restype = wintypes.BOOL


def _assert_headroom() -> None:
    status = _MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    assert _K.GlobalMemoryStatusEx(ctypes.byref(status))
    assert status.ullAvailPhys >= 2 * CAP, f"insufficient free physical memory: {status.ullAvailPhys}"
    assert status.ullAvailPageFile >= 2 * CAP, f"insufficient available commit: {status.ullAvailPageFile}"


def _handle_count() -> int:
    count = wintypes.DWORD(0)
    assert _K.GetProcessHandleCount(_K.GetCurrentProcess(), ctypes.byref(count))
    return int(count.value)


def _fixture_threads() -> list[str]:
    return [thread.name for thread in threading.enumerate() if thread.name.startswith("prism-")]


@pytest.fixture(scope="session", autouse=True)
def _warm_runtime(tmp_path_factory: pytest.TempPathFactory) -> None:
    _assert_headroom()
    directory = tmp_path_factory.mktemp("watchdog-warm")
    script = directory / "warm.py"
    script.write_text("pass\n", encoding="utf-8")
    with jobs.JobOwner(CAP) as owner:
        with channel.ChannelServer(owner) as server:
            assert server.pipe_name
        owner.launch_suspended(str(script), (), deadline=time.monotonic() + 20.0)
        owner.resume()
        assert owner.wait_exit(10.0) == 0
        assert owner.abort() == 0


@pytest.fixture(autouse=True)
def _balance_and_headroom() -> object:
    _assert_headroom()
    gc.collect()
    before = _handle_count()
    yield
    gc.collect()
    assert _handle_count() == before
    assert _fixture_threads() == []


# ---------------------------------------------------------------------------
# Pure deterministic order/deadline state tests
# ---------------------------------------------------------------------------


def _state(kind: str = "reference", positions: int = 1, closure_only: bool = False, attempt_start: float = 0.0) -> watchdog.WatchdogState:
    return watchdog.WatchdogState(
        kind=kind,
        positions=positions,
        attempt_start=attempt_start,
        closure_only=closure_only,
    )


def _released(kind: str = "reference", positions: int = 1, closure_only: bool = False) -> watchdog.WatchdogState:
    state = _state(kind, positions, closure_only)
    ticket = state.begin_release(0.1)
    assert ticket.stage == "release" and ticket.position is None
    state.commit_release(0.2)
    return state


def _fresh_position(kind: str = "reference", positions: int = 1, P: float = 70.0) -> watchdog.WatchdogState:
    state = _released(kind, positions)
    ticket = state.accept_request(2.0, sequence=1, event="position", kind=kind, deadline=P)
    assert ticket.stage == "position" and ticket.position == 1
    state.commit_approval(2.01)
    return state


def _complete_blind_unit(
    state: watchdog.WatchdogState,
    *,
    now: float,
    seq: int,
    P: float,
    W: float,
) -> tuple[float, int, float]:
    unit_receipt = now
    state.accept_request(now, sequence=seq, event="position", kind="reference", deadline=P)
    state.commit_approval(now + 0.001)
    seq += 1
    t = now + 0.002
    state.accept_request(t, sequence=seq, event="worker_start", kind="reference", deadline=W)
    state.commit_approval(t + 0.001)
    seq += 1
    t += 0.002
    state.accept_request(t, sequence=seq, event="worker_ready", kind="reference", deadline=W)
    state.commit_approval(t + 0.001)
    seq += 1
    t += 0.002
    state.accept_request(t, sequence=seq, event="worker_return", kind="reference", deadline=W)
    state.commit_approval(t + 0.001)
    seq += 1
    t += 0.002
    unit_receipt = t
    state.accept_request(t, sequence=seq, event="unit_exit", kind="reference", deadline=P)
    state.commit_approval(t + 0.001)
    seq += 1
    t += 0.002
    gate = state.nearest_cutoff()
    assert gate == unit_receipt + watchdog.BLIND_TRANSITION_S
    return t, seq, gate


def test_watchdog_source_contract_constants_and_stdlib_only() -> None:
    assert watchdog.__all__ == (
        "AdmissionGrant",
        "AdmissionTicket",
        "BLIND_POSITION_S",
        "BLIND_TRANSITION_S",
        "BUNDLE_POSITION_S",
        "BUNDLE_TRANSITION_S",
        "EXIT_S",
        "MAX_POSITIONS",
        "STARTUP_S",
        "WORKER_S",
        "Watchdog",
        "WatchdogFault",
        "WatchdogState",
        "WatchdogSummary",
    )
    assert watchdog.STARTUP_S == 20.0
    assert watchdog.BLIND_POSITION_S == 70.0
    assert watchdog.BUNDLE_POSITION_S == 300.0
    assert watchdog.WORKER_S == 60.0
    assert watchdog.BLIND_TRANSITION_S == 10.0
    assert watchdog.BUNDLE_TRANSITION_S == 20.0
    assert watchdog.EXIT_S == 20.0
    assert watchdog.MAX_POSITIONS == 39
    source = (SRC_ROOT / "prism" / "attribution_watchdog.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None
            imported.add(node.module.split(".")[0])
    assert imported <= set(sys.stdlib_module_names) | {"__future__"}, imported
    assert "prism" not in imported
    for forbidden in ("pickle", "json", "subprocess", "socket", "pathlib", "os", "ctypes", "numpy", "threading"):
        assert forbidden not in imported
    assert "time.time" not in source
    assert not hasattr(watchdog, "_reset")
    assert not hasattr(watchdog, "_default_admission")
    signature = inspect.signature(watchdog.Watchdog)
    assert signature.parameters["admission"].default is inspect.Parameter.empty
    assert signature.parameters["closure_only"].default is False
    assert "nonblocking" in source and "AdmissionGrant" in source


def test_watchdog_state_action_grammar_counts_and_all_partial_prefixes() -> None:
    c_arm = ("R", "RSAT", "RSATM")
    f_arm = "RSATM"
    expected_strings = set(c_arm)
    expected_strings.update(f_arm + arm for arm in c_arm)
    for count in (1, 2, 3):
        for arms in product(c_arm, repeat=count):
            expected_strings.add(f_arm + f_arm + "".join(arms))
    expected_prefixes = {""} | {
        text[:index] for text in expected_strings for index in range(1, len(text) + 1)
    }
    assert len(expected_strings) == 45
    assert len(expected_prefixes) == 76
    assert set(watchdog._ACTION_STRINGS) == expected_strings
    assert set(watchdog._ACTION_PREFIXES) == expected_prefixes
    assert Counter(text.count("R") for text in expected_strings) == {
        1: 3,
        2: 3,
        3: 3,
        4: 9,
        5: 27,
    }
    P = 100.0
    W = 50.0
    events = {
        "R": "reconstruct",
        "S": "worker_start",
        "A": "worker_ready",
        "T": "worker_return",
        "M": "motion",
    }

    def replay(prefix: str) -> tuple[watchdog.WatchdogState, float, int]:
        state = _released("action", 1)
        state.accept_request(0.3, sequence=1, event="position", kind="action", deadline=P)
        state.commit_approval(0.305)
        now = 0.4
        seq = 2
        for symbol in prefix:
            deadline = P if symbol in "RM" else W
            state.accept_request(
                now,
                sequence=seq,
                event=events[symbol],
                kind="action",
                deadline=deadline,
            )
            state.commit_approval(now + 0.005)
            now += 0.01
            seq += 1
        return state, now, seq

    legal = forbidden = edges = unit_edges = 0
    for prefix in sorted(expected_prefixes):
        for symbol in "RSATM":
            state, now, seq = replay(prefix)
            before = state.admission_offers
            deadline = P if symbol in "RM" else W
            expected_ok = (prefix + symbol) in expected_prefixes
            try:
                ticket = state.accept_request(
                    now,
                    sequence=seq,
                    event=events[symbol],
                    kind="action",
                    deadline=deadline,
                )
                ok = True
            except watchdog.WatchdogFault:
                ticket = None
                ok = False
            assert ok is expected_ok, (prefix, symbol, ok, expected_ok)
            if ok:
                assert ticket is not None and ticket.stage == events[symbol]
                assert state.admission_offers == before + 1
                legal += 1
                edges += 1
            else:
                assert state.admission_offers == before
                forbidden += 1
        state, now, seq = replay(prefix)
        before = state.admission_offers
        expected_ok = prefix in expected_strings
        try:
            ticket = state.accept_request(
                now,
                sequence=seq,
                event="unit_exit",
                kind="action",
                deadline=P,
            )
            ok = True
        except watchdog.WatchdogFault:
            ticket = None
            ok = False
        assert ok is expected_ok, (prefix, "unit_exit", ok, expected_ok)
        if ok:
            assert ticket is not None and ticket.stage == "unit_exit"
            assert state.admission_offers == before + 1
            legal += 1
            unit_edges += 1
        else:
            assert state.admission_offers == before
            forbidden += 1
    assert legal == 120 and edges == 75 and unit_edges == 45
    assert forbidden == 336 and len(expected_prefixes) * 6 == legal + forbidden

    for text in sorted(expected_strings):
        state, now, seq = replay(text)
        unit_now = now
        state.accept_request(unit_now, sequence=seq, event="unit_exit", kind="action", deadline=P)
        state.commit_approval(unit_now + 0.005)
        assert state.positions_completed == 1
        gate = state.nearest_cutoff()
        assert gate == unit_now + watchdog.BUNDLE_TRANSITION_S
        finish_now = unit_now + 0.01
        finish_deadline = unit_now + 5.0
        state.accept_request(
            finish_now, sequence=seq + 1, event="finish", kind="action", deadline=finish_deadline
        )
        state.commit_approval(finish_now + 0.005)
        assert state.exit_started == finish_now + 0.005
        state.complete_exit(state.exit_deadline - 0.001)
        assert state.phase == "complete"
        assert state.events_approved == len(text) + 3
        assert state.admission_offers == len(text) + 4


def test_watchdog_state_blind_exact_sat_and_forbidden_blind_symbols() -> None:
    P = 50.0
    W = 40.0
    events = {
        "R": "reconstruct",
        "S": "worker_start",
        "A": "worker_ready",
        "T": "worker_return",
        "M": "motion",
    }
    prefixes = ("", "S", "SA", "SAT")

    def replay(prefix: str) -> tuple[watchdog.WatchdogState, float, int]:
        state = _released("reference", 1)
        state.accept_request(0.3, sequence=1, event="position", kind="reference", deadline=P)
        state.commit_approval(0.305)
        now = 0.4
        seq = 2
        for symbol in prefix:
            state.accept_request(
                now,
                sequence=seq,
                event=events[symbol],
                kind="reference",
                deadline=W,
            )
            state.commit_approval(now + 0.005)
            now += 0.01
            seq += 1
        return state, now, seq

    legal = forbidden = 0
    for prefix in prefixes:
        for symbol in "RSATM":
            state, now, seq = replay(prefix)
            before = state.admission_offers
            expected_ok = (prefix + symbol) in prefixes
            try:
                state.accept_request(
                    now,
                    sequence=seq,
                    event=events[symbol],
                    kind="reference",
                    deadline=W,
                )
                ok = True
            except watchdog.WatchdogFault:
                ok = False
            assert ok is expected_ok, (prefix, symbol, ok, expected_ok)
            if ok:
                legal += 1
                assert state.admission_offers == before + 1
            else:
                forbidden += 1
                assert state.admission_offers == before
        state, now, seq = replay(prefix)
        expected_ok = prefix == "SAT"
        try:
            state.accept_request(now, sequence=seq, event="unit_exit", kind="reference", deadline=P)
            ok = True
        except watchdog.WatchdogFault:
            ok = False
        assert ok is expected_ok, (prefix, "unit_exit", ok, expected_ok)
        if ok:
            legal += 1
        else:
            forbidden += 1
    assert legal == 4 and forbidden == 20

    state = _released("reference", 1)
    _complete_blind_unit(state, now=1.0, seq=1, P=P, W=W)
    assert state.positions_completed == 1
    finish_now = 1.02
    gate = state.nearest_cutoff()
    state.accept_request(finish_now, sequence=6, event="finish", kind="reference", deadline=gate - 0.1)
    state.commit_approval(finish_now + 0.005)
    state.complete_exit(state.exit_deadline - 0.001)
    assert state.phase == "complete"


def test_watchdog_state_constructor_and_startup_release_edges() -> None:
    for bad_kind in ("", "blind", None, 1):
        with pytest.raises((TypeError, ValueError)):
            watchdog.WatchdogState(kind=bad_kind, positions=1, attempt_start=0.0)
    for bad_positions in (-1, 40, True, 1.0, "1"):
        with pytest.raises((TypeError, ValueError)):
            watchdog.WatchdogState(kind="reference", positions=bad_positions, attempt_start=0.0)
    with pytest.raises(ValueError):
        watchdog.WatchdogState(kind="reference", positions=0, attempt_start=0.0)
    with pytest.raises(ValueError):
        watchdog.WatchdogState(kind="reference", positions=40, attempt_start=0.0)
    with pytest.raises(ValueError):
        watchdog.WatchdogState(
            kind="reference", positions=1, attempt_start=0.0, closure_only=True
        )
    valid_closure = watchdog.WatchdogState(
        kind="reference", positions=0, attempt_start=0.0, closure_only=True
    )
    assert valid_closure.positions == 0 and valid_closure.startup_deadline == watchdog.STARTUP_S
    full_positions = watchdog.WatchdogState(kind="action", positions=39, attempt_start=0.0)
    assert full_positions.positions == 39 and full_positions.startup_deadline == watchdog.STARTUP_S
    with pytest.raises(TypeError):
        watchdog.WatchdogState(
            kind="reference", positions=0, attempt_start=0.0, closure_only="yes"
        )
    with pytest.raises((TypeError, ValueError)):
        watchdog.WatchdogState(kind="reference", positions=1, attempt_start=float("nan"))
    with pytest.raises((TypeError, ValueError)):
        watchdog.WatchdogState(kind="reference", positions=1, attempt_start=float("inf"))
    with pytest.raises(TypeError):
        watchdog.WatchdogState(kind="reference", positions=1, attempt_start=True)

    state = _state("reference", 1)
    assert state.startup_deadline == watchdog.STARTUP_S
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.commit_release(0.5)
    assert error.value.classification == "invalid_release_commit"
    state = _state("reference", 1)
    ticket = state.begin_release(0.1)
    assert ticket.sequence == 1 and ticket.deadline == 20.0 and ticket.token is not None
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.begin_release(0.2)
    assert error.value.classification == "invalid_release"
    state = _state("reference", 1)
    ticket = state.begin_release(0.1)
    assert ticket.stage == "release"
    state.check_time(19.999)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.check_time(20.0)
    assert error.value.classification == "startup_timeout" and error.value.cutoff == 20.0
    assert state.phase == "faulted"
    offers = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault):
        state.accept_request(20.0, sequence=1, event="position", kind="reference", deadline=21.0)
    assert state.admission_offers == offers

    state = _state("reference", 1)
    state.begin_release(0.1)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.commit_release(20.0)
    assert error.value.classification == "startup_timeout" and error.value.cutoff == 20.0

    state = _released("reference", 1)
    state.check_time(19.999)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.check_time(20.0)
    assert error.value.classification == "startup_timeout"


def test_watchdog_state_position_ceilings_old_caps_and_transition_grants() -> None:
    for kind, ceiling, P in (
        ("reference", watchdog.BLIND_POSITION_S, 72.0),
        ("action", watchdog.BUNDLE_POSITION_S, 302.0),
    ):
        state = _released(kind, 1)
        before = state.admission_offers
        with pytest.raises(watchdog.WatchdogFault) as error:
            state.accept_request(2.0, sequence=1, event="position", kind=kind, deadline=P + 0.001)
        assert error.value.classification == "position_deadline_exceeds_ceiling"
        assert state.admission_offers == before
        state = _released(kind, 1)
        ticket = state.accept_request(2.0, sequence=1, event="position", kind=kind, deadline=P)
        assert ticket.deadline == P and ticket.position == 1
        state.commit_approval(2.5)
        state.check_time(25.0)
        with pytest.raises(watchdog.WatchdogFault) as error:
            state.check_time(P)
        assert error.value.classification == "position_timeout" and error.value.cutoff == P

    state = _released("reference", 1)
    before = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(2.0, sequence=1, event="position", kind="reference", deadline=2.0)
    assert error.value.classification == "position_timeout" and state.admission_offers == before

    state = _released("reference", 1)
    state.accept_request(2.0, sequence=1, event="position", kind="reference", deadline=50.0)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.commit_approval(20.0)
    assert error.value.classification == "startup_timeout" and error.value.cutoff == 20.0
    assert state.events_approved == 0 and state.admission_offers == 2
    with pytest.raises(watchdog.WatchdogFault):
        state.accept_request(20.1, sequence=1, event="position", kind="reference", deadline=50.0)
    assert state.admission_offers == 2

    state = _released("reference", 2)
    gate = _complete_blind_unit(state, now=1.0, seq=1, P=50.0, W=40.0)[2]
    next_receipt = 2.0
    state.accept_request(
        next_receipt, sequence=6, event="position", kind="reference", deadline=50.0
    )
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.commit_approval(gate)
    assert error.value.classification == "transition_timeout" and error.value.cutoff == gate
    assert state.positions_completed == 1

    state = _released("reference", 2)
    gate = _complete_blind_unit(state, now=1.0, seq=1, P=50.0, W=40.0)[2]
    state.accept_request(2.0, sequence=6, event="position", kind="reference", deadline=50.0)
    state.commit_approval(2.5)
    state.check_time(gate + 1.0)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.check_time(50.0)
    assert error.value.classification == "position_timeout" and error.value.cutoff == 50.0


def test_watchdog_state_worker_deadlines_exact_echo_immediate_arm_and_retirement() -> None:
    state = _fresh_position("reference", 1, P=72.0)
    before = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(3.0, sequence=2, event="worker_start", kind="reference", deadline=63.001)
    assert error.value.classification == "worker_deadline_exceeds_ceiling"
    assert state.admission_offers == before

    state = _fresh_position("reference", 1, P=72.0)
    before = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(3.0, sequence=2, event="worker_start", kind="reference", deadline=72.5)
    assert error.value.classification == "worker_deadline_exceeds_position"
    assert state.admission_offers == before

    state = _fresh_position("reference", 1, P=72.0)
    ticket = state.accept_request(3.0, sequence=2, event="worker_start", kind="reference", deadline=63.0)
    assert ticket.stage == "worker_start" and ticket.deadline == 63.0
    assert state.nearest_cutoff() == 63.0
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.check_time(63.0)
    assert error.value.classification == "worker_timeout" and error.value.cutoff == 63.0

    state = _fresh_position("reference", 1, P=72.0)
    state.accept_request(3.0, sequence=2, event="worker_start", kind="reference", deadline=60.0)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.commit_approval(63.0)
    assert error.value.classification == "worker_timeout" and error.value.cutoff == 60.0
    assert state.events_approved == 1

    state = _fresh_position("reference", 1, P=72.0)
    state.accept_request(3.0, sequence=2, event="worker_start", kind="reference", deadline=60.0)
    state.commit_approval(3.01)
    before = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(3.02, sequence=3, event="worker_ready", kind="reference", deadline=60.5)
    assert error.value.classification == "worker_deadline_mismatch"
    assert state.admission_offers == before

    state = _fresh_position("reference", 1, P=72.0)
    state.accept_request(3.0, sequence=2, event="worker_start", kind="reference", deadline=60.0)
    state.commit_approval(3.01)
    before = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(3.02, sequence=3, event="worker_start", kind="reference", deadline=60.0)
    assert error.value.classification == "invalid_order"
    assert state.admission_offers == before

    state = _fresh_position("reference", 1, P=72.0)
    state.accept_request(3.0, sequence=2, event="worker_start", kind="reference", deadline=60.0)
    state.commit_approval(3.01)
    state.accept_request(3.02, sequence=3, event="worker_ready", kind="reference", deadline=60.0)
    state.commit_approval(3.03)
    state.accept_request(3.04, sequence=4, event="worker_return", kind="reference", deadline=60.0)
    assert state.nearest_cutoff() == 60.0
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.commit_approval(60.0)
    assert error.value.classification == "worker_timeout" and error.value.cutoff == 60.0

    state = _fresh_position("reference", 1, P=72.0)
    state.accept_request(3.0, sequence=2, event="worker_start", kind="reference", deadline=60.0)
    state.commit_approval(3.01)
    state.accept_request(3.02, sequence=3, event="worker_ready", kind="reference", deadline=60.0)
    state.commit_approval(3.03)
    state.accept_request(3.04, sequence=4, event="worker_return", kind="reference", deadline=60.0)
    state.commit_approval(3.05)
    state.check_time(60.0)
    before = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(60.1, sequence=5, event="worker_return", kind="reference", deadline=60.0)
    assert error.value.classification == "invalid_order"
    assert state.admission_offers == before
    with pytest.raises(watchdog.WatchdogFault):
        state.check_time(72.0)
    state = _fresh_position("reference", 1, P=72.0)
    state.accept_request(3.0, sequence=2, event="worker_start", kind="reference", deadline=60.0)
    state.commit_approval(3.01)
    state.accept_request(3.02, sequence=3, event="worker_ready", kind="reference", deadline=60.0)
    state.commit_approval(3.03)
    state.accept_request(3.04, sequence=4, event="worker_return", kind="reference", deadline=60.0)
    state.commit_approval(3.05)
    state.check_time(71.999)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.check_time(72.0)
    assert error.value.classification == "position_timeout" and error.value.cutoff == 72.0


def _action_through_worker(state: watchdog.WatchdogState) -> None:
    state.accept_request(3.0, sequence=2, event="reconstruct", kind="action", deadline=100.0)
    state.commit_approval(3.01)
    state.accept_request(3.02, sequence=3, event="worker_start", kind="action", deadline=50.0)
    state.commit_approval(3.03)
    state.accept_request(3.04, sequence=4, event="worker_ready", kind="action", deadline=50.0)
    state.commit_approval(3.05)
    state.accept_request(3.06, sequence=5, event="worker_return", kind="action", deadline=50.0)
    state.commit_approval(3.07)


def test_watchdog_state_action_reconstruct_motion_share_position_deadline() -> None:
    state = _fresh_position("action", 1, P=100.0)
    before = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(3.0, sequence=2, event="reconstruct", kind="action", deadline=99.0)
    assert error.value.classification == "position_deadline_mismatch"
    assert state.admission_offers == before

    state = _fresh_position("action", 1, P=100.0)
    state.accept_request(3.0, sequence=2, event="reconstruct", kind="action", deadline=100.0)
    state.commit_approval(3.01)
    before = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(3.02, sequence=3, event="motion", kind="action", deadline=100.0)
    assert error.value.classification == "invalid_order"
    assert state.admission_offers == before

    state = _fresh_position("action", 1, P=100.0)
    _action_through_worker(state)
    before = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(3.08, sequence=6, event="motion", kind="action", deadline=99.0)
    assert error.value.classification == "position_deadline_mismatch"
    assert state.admission_offers == before

    state = _fresh_position("action", 1, P=100.0)
    _action_through_worker(state)
    state.accept_request(3.08, sequence=6, event="motion", kind="action", deadline=100.0)
    state.commit_approval(3.09)
    state.check_time(99.999)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.check_time(100.0)
    assert error.value.classification == "position_timeout" and error.value.cutoff == 100.0

    state = _fresh_position("action", 1, P=10.0)
    state.accept_request(3.0, sequence=2, event="reconstruct", kind="action", deadline=10.0)
    state.commit_approval(3.01)
    state.accept_request(3.02, sequence=3, event="worker_start", kind="action", deadline=8.0)
    state.commit_approval(3.03)
    state.accept_request(3.04, sequence=4, event="worker_ready", kind="action", deadline=8.0)
    state.commit_approval(3.05)
    state.accept_request(3.06, sequence=5, event="worker_return", kind="action", deadline=8.0)
    state.commit_approval(3.07)
    state.accept_request(3.08, sequence=6, event="motion", kind="action", deadline=10.0)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.commit_approval(10.0)
    assert error.value.classification == "position_timeout" and error.value.cutoff == 10.0


def test_watchdog_state_transition_finish_exit_excess_and_closure() -> None:
    state = _released("reference", 1)
    now, seq, gate = _complete_blind_unit(state, now=1.0, seq=1, P=50.0, W=40.0)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.check_time(gate)
    assert error.value.classification == "transition_timeout" and error.value.cutoff == gate

    state = _released("reference", 1)
    now, seq, gate = _complete_blind_unit(state, now=1.0, seq=1, P=50.0, W=40.0)
    before = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(now, sequence=seq, event="finish", kind="reference", deadline=gate + 0.001)
    assert error.value.classification == "finish_deadline_exceeds_cutoff"
    assert state.admission_offers == before

    state = _released("reference", 1)
    now, seq, gate = _complete_blind_unit(state, now=1.0, seq=1, P=50.0, W=40.0)
    state.accept_request(now, sequence=seq, event="finish", kind="reference", deadline=gate)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.commit_approval(gate)
    assert error.value.classification == "finish_timeout" and error.value.cutoff == gate
    assert state.exit_deadline is None

    state = _released("reference", 1)
    now, seq, gate = _complete_blind_unit(state, now=1.0, seq=1, P=50.0, W=40.0)
    finish_deadline = gate - 1.0
    state.accept_request(now, sequence=seq, event="finish", kind="reference", deadline=finish_deadline)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.commit_approval(finish_deadline)
    assert error.value.classification == "finish_timeout" and error.value.cutoff == finish_deadline

    state = _released("reference", 1)
    now, seq, gate = _complete_blind_unit(state, now=1.0, seq=1, P=50.0, W=40.0)
    finish_deadline = gate - 1.0
    state.accept_request(now, sequence=seq, event="finish", kind="reference", deadline=finish_deadline)
    approved = now + 0.005
    state.commit_approval(approved)
    assert state.phase == "exiting"
    assert state.exit_started == approved
    assert state.exit_deadline == approved + watchdog.EXIT_S
    before = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(
            approved + 0.001,
            sequence=seq + 1,
            event="finish",
            kind="reference",
            deadline=finish_deadline,
        )
    assert error.value.classification == "traffic_after_finish"
    assert state.admission_offers == before

    state = _released("reference", 1)
    now, seq, gate = _complete_blind_unit(state, now=1.0, seq=1, P=50.0, W=40.0)
    state.accept_request(now, sequence=seq, event="finish", kind="reference", deadline=gate - 1.0)
    state.commit_approval(now + 0.005)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.check_time(state.exit_deadline)
    assert error.value.classification == "exit_timeout" and error.value.cutoff == state.exit_deadline

    state = _released("reference", 1)
    now, seq, gate = _complete_blind_unit(state, now=1.0, seq=1, P=50.0, W=40.0)
    state.accept_request(now, sequence=seq, event="finish", kind="reference", deadline=gate - 1.0)
    state.commit_approval(now + 0.005)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.complete_exit(state.exit_deadline)
    assert error.value.classification == "exit_timeout"
    state = _released("reference", 1)
    now, seq, gate = _complete_blind_unit(state, now=1.0, seq=1, P=50.0, W=40.0)
    state.accept_request(now, sequence=seq, event="finish", kind="reference", deadline=gate - 1.0)
    state.commit_approval(now + 0.005)
    state.complete_exit(state.exit_deadline - 0.001)
    assert state.phase == "complete" and state.nearest_cutoff() is None
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(
            state.exit_deadline - 0.002,
            sequence=seq + 1,
            event="finish",
            kind="reference",
            deadline=gate - 1.0,
        )
    assert error.value.classification == "watchdog_complete"

    s2, now, seq = _action_prefix_state("R")
    unit_now = now
    s2.accept_request(unit_now, sequence=seq, event="unit_exit", kind="action", deadline=100.0)
    s2.commit_approval(unit_now + 0.005)
    assert s2.nearest_cutoff() == unit_now + watchdog.BUNDLE_TRANSITION_S

    state = _released("reference", 1)
    before = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(0.5, sequence=1, event="finish", kind="reference", deadline=5.0)
    assert error.value.classification == "incomplete_units"
    assert state.admission_offers == before

    state = _fresh_position("reference", 1, P=50.0)
    before = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(3.0, sequence=2, event="position", kind="reference", deadline=50.0)
    assert error.value.classification == "invalid_order"
    assert state.admission_offers == before

    state = _released("reference", 1)
    _complete_blind_unit(state, now=1.0, seq=1, P=50.0, W=40.0)
    before = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(2.0, sequence=6, event="position", kind="reference", deadline=50.0)
    assert error.value.classification == "excess_units"
    assert state.admission_offers == before

    for kwargs in (
        {"sequence": 1, "event": "position", "kind": "action", "deadline": 10.0},
        {"sequence": 2, "event": "position", "kind": "reference", "deadline": 10.0},
        {"sequence": 1, "event": "bogus", "kind": "reference", "deadline": 10.0},
        {"sequence": 1, "event": "position", "kind": "reference", "deadline": float("nan")},
        {"sequence": 1, "event": "position", "kind": "reference", "deadline": "10"},
        {"sequence": 1, "event": "position", "kind": "reference", "deadline": True},
    ):
        state = _released("reference", 1)
        before = state.admission_offers
        with pytest.raises(watchdog.WatchdogFault) as error:
            state.accept_request(1.0, **kwargs)
        assert error.value.classification in {
            "wrong_kind",
            "invalid_sequence",
            "invalid_event",
            "invalid_deadline",
        }
        assert state.admission_offers == before

    state = _state("reference", 0, closure_only=True)
    state.begin_release(0.1)
    state.commit_release(0.2)
    assert state.phase == "awaiting_position"
    state.check_time(19.999)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.check_time(20.0)
    assert error.value.classification == "startup_timeout"
    state = _released("reference", 0, closure_only=True)
    before = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(1.0, sequence=1, event="position", kind="reference", deadline=10.0)
    assert error.value.classification == "excess_units"
    assert state.admission_offers == before
    state = _released("reference", 0, closure_only=True)
    before = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.accept_request(1.0, sequence=1, event="finish", kind="reference", deadline=20.001)
    assert error.value.classification == "finish_deadline_exceeds_cutoff"
    assert state.admission_offers == before
    state = _released("reference", 0, closure_only=True)
    state.accept_request(1.0, sequence=1, event="finish", kind="reference", deadline=10.0)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.commit_approval(10.0)
    assert error.value.classification == "finish_timeout" and error.value.cutoff == 10.0
    state = _released("reference", 0, closure_only=True)
    state.accept_request(1.0, sequence=1, event="finish", kind="reference", deadline=10.0)
    state.commit_approval(1.1)
    assert state.exit_started == 1.1 and state.exit_deadline == 21.1
    state.complete_exit(21.099)
    assert state.phase == "complete" and state.positions_completed == 0
    assert state.events_approved == 1 and state.admission_offers == 2


def _action_prefix_state(prefix: str) -> tuple[watchdog.WatchdogState, float, int]:
    P = 100.0
    W = 50.0
    events = {
        "R": "reconstruct",
        "S": "worker_start",
        "A": "worker_ready",
        "T": "worker_return",
        "M": "motion",
    }
    state = _released("action", 1)
    state.accept_request(0.3, sequence=1, event="position", kind="action", deadline=P)
    state.commit_approval(0.305)
    now = 0.4
    seq = 2
    for symbol in prefix:
        state.accept_request(
            now,
            sequence=seq,
            event=events[symbol],
            kind="action",
            deadline=P if symbol in "RM" else W,
        )
        state.commit_approval(now + 0.005)
        now += 0.01
        seq += 1
    return state, now, seq


def test_watchdog_state_time_regression_fake_progress_and_terminal_denial() -> None:
    state = _fresh_position("reference", 1, P=50.0)
    state.check_time(2.5)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.check_time(2.4)
    assert error.value.classification == "time_regression"
    assert state.phase == "faulted"
    offers = state.admission_offers
    with pytest.raises(watchdog.WatchdogFault):
        state.accept_request(3.0, sequence=2, event="worker_start", kind="reference", deadline=10.0)
    assert state.admission_offers == offers

    for bad in (float("nan"), float("inf"), "3.0", True, None):
        state = _released("reference", 1)
        with pytest.raises(watchdog.WatchdogFault) as error:
            state.check_time(bad)
        assert error.value.classification == "invalid_time"

    state = _fresh_position("reference", 1, P=5.0)
    state.accept_request(3.0, sequence=2, event="worker_start", kind="reference", deadline=4.0)
    with pytest.raises(watchdog.WatchdogFault) as error:
        state.commit_approval(5.0)
    assert error.value.classification == "worker_timeout" and error.value.cutoff == 4.0
    assert state.events_approved == 1
    with pytest.raises(watchdog.WatchdogFault):
        state.commit_approval(4.1)
    with pytest.raises(watchdog.WatchdogFault):
        state.accept_request(4.2, sequence=2, event="worker_start", kind="reference", deadline=10.0)


# ---------------------------------------------------------------------------
# Real disposable 0039/0040B fixtures and admission boundary tests
# ---------------------------------------------------------------------------


class _Admission:
    """Test-only deterministic nonblocking admission signal; no production default."""

    def __init__(
        self,
        *,
        stall_stage: str | None = None,
        never: bool = False,
        healthy: bool = True,
        bad_offer: bool = False,
        bad_release_token: bool = False,
        stale_at: str | None = None,
    ) -> None:
        self.offers: list[watchdog.AdmissionTicket] = []
        self.polls: list[int] = []
        self.healthy_value = healthy
        self.bad_offer = bad_offer
        self.never = never
        self.stall_stage = stall_stage
        self.bad_release_token = bad_release_token
        self.stale_at = stale_at
        self._previous: watchdog.AdmissionGrant | None = None

    def offer(self, ticket: watchdog.AdmissionTicket) -> object:
        self.offers.append(ticket)
        if self.bad_offer:
            return "unexpected"
        return None

    def healthy(self) -> bool:
        return self.healthy_value

    def poll(self, ticket: watchdog.AdmissionTicket) -> watchdog.AdmissionGrant | None:
        self.polls.append(ticket.sequence)
        if self.never or ticket.stage == self.stall_stage:
            return None
        if ticket.stage == "release" and self.bad_release_token:
            return watchdog.AdmissionGrant(ticket=ticket, token=object())
        if ticket.stage == self.stale_at and self._previous is not None:
            return self._previous
        grant = watchdog.AdmissionGrant(ticket=ticket, token=ticket.token)
        self._previous = grant
        return grant


def _write_child(tmp_path: Path, body: str, *, name: str = "invocation.py") -> tuple[Path, Path]:
    result = tmp_path / (name + ".result.json")
    header = (
        "import ctypes, json, os, struct, sys, time\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "from prism import attribution_channel as channel\n"
        "from prism import attribution_transport as transport\n"
        f"PIPE_NAME = sys.argv[1]\n"
        f"RESULT_PATH = {str(result)!r}\n"
        "def finish(data):\n"
        "    tmp = RESULT_PATH + '.tmp'\n"
        "    with open(tmp, 'w', encoding='utf-8') as handle:\n"
        "        json.dump(data, handle, sort_keys=True)\n"
        "    os.replace(tmp, RESULT_PATH)\n"
    )
    script = tmp_path / name
    script.write_text(header + "\n" + body, encoding="utf-8")
    return script, result


@contextmanager
def _session(
    tmp_path: Path,
    body: str,
    *,
    kind: str = "reference",
    positions: int = 1,
    admission: _Admission,
    closure_only: bool = False,
    startup_remaining: float | None = None,
    attempt_start: float | None = None,
    name: str = "invocation.py",
):
    script, result = _write_child(tmp_path, body, name=name)
    if startup_remaining is not None and attempt_start is not None:
        raise ValueError("choose startup_remaining or attempt_start")
    if startup_remaining is not None:
        attempt_start = time.monotonic() - watchdog.STARTUP_S + startup_remaining
    elif attempt_start is None:
        attempt_start = time.monotonic() - 1.0
    deadline = attempt_start + watchdog.STARTUP_S
    with jobs.JobOwner(CAP) as owner:
        with channel.ChannelServer(owner) as server:
            identity = owner.launch_suspended(
                str(script), (server.pipe_name,), deadline=deadline
            )
            instance = watchdog.Watchdog(
                job=owner,
                server=server,
                identity=identity,
                kind=kind,
                positions=positions,
                attempt_start=attempt_start,
                admission=admission,
                closure_only=closure_only,
            )
            yield owner, server, instance, result, admission


def _read_result(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_real_blind_success_and_admission_binding(tmp_path: Path) -> None:
    body = """
with channel.ChannelClient(PIPE_NAME) as client:
    P = time.monotonic() + 10.0
    assert client.callback("position", "reference", P) is None
    W = time.monotonic() + 5.0
    assert client.callback("worker_start", "reference", W) is None
    assert client.callback("worker_ready", "reference", W) is None
    assert client.callback("worker_return", "reference", W) is None
    assert client.callback("unit_exit", "reference", P) is None
    F = time.monotonic() + 2.0
    assert client.callback("finish", "reference", F) is None
    assert client.finished is True
    finish({"ok": True})
"""
    admission = _Admission()
    with _session(tmp_path, body, admission=admission) as (_, _, instance, result, _):
        summary = instance.run()
        assert summary.clean is True and summary.classification == "clean"
        assert summary.kind == "reference"
        assert summary.positions_expected == 1 and summary.positions_completed == 1
        assert summary.events_approved == 6
        assert summary.admission_offers == 7
        assert summary.finish_wire_deadline is not None
        assert summary.exit_started is not None
        assert summary.exit_deadline == summary.exit_started + watchdog.EXIT_S
        assert summary.fault_cutoff is None and summary.fault_detected is None
        assert summary.termination_lag_s is None
        assert summary.startup_deadline == instance._state.startup_deadline
        assert _read_result(result) == {"ok": True}
    assert [ticket.stage for ticket in admission.offers] == [
        "release",
        "position",
        "worker_start",
        "worker_ready",
        "worker_return",
        "unit_exit",
        "finish",
    ]
    assert [ticket.sequence for ticket in admission.offers] == list(range(1, 8))
    assert len({id(ticket.token) for ticket in admission.offers}) == 7
    assert all(ticket.kind == "reference" for ticket in admission.offers)
    assert admission.offers[0].position is None and admission.offers[0].deadline == summary.startup_deadline
    assert admission.offers[1].position == 1
    assert admission.offers[-1].position is None
    assert admission.polls == [ticket.sequence for ticket in admission.offers]


def test_real_action_success_via_part_a_gate_binding(tmp_path: Path) -> None:
    body = """
with channel.ChannelClient(PIPE_NAME) as client:
    transport._bind_supervisor(client.callback)
    assert transport._require_supervisor() is None
    P = time.monotonic() + 20.0
    assert client.callback("position", "action", P) is None
    assert transport._supervised_gate("reconstruct", "action", P, clock=time.monotonic) is True
    W = time.monotonic() + 15.0
    payload = b'{"boxes":[],"labels":[],"scores":[]}'
    result = transport.exchange("action", payload, deadline=W)
    assert result.status == "ok", result.diagnostic
    assert result.exit_code == 0 and result.stderr == b""
    assert transport._supervised_gate("motion", "action", P, clock=time.monotonic) is True
    assert client.callback("unit_exit", "action", P) is None
    F = time.monotonic() + 2.0
    assert client.callback("finish", "action", F) is None
    assert client.finished is True
    finish({"ok": True, "decision": json.loads(result.stdout.decode("utf-8"))["decision"]})
"""
    admission = _Admission()
    with _session(tmp_path, body, kind="action", admission=admission) as (
        _,
        _,
        instance,
        result,
        _,
    ):
        summary = instance.run()
        assert summary.clean is True and summary.classification == "clean"
        assert summary.kind == "action"
        assert summary.positions_completed == 1
        assert summary.events_approved == 8
        assert summary.admission_offers == 9
        assert summary.exit_deadline == summary.exit_started + watchdog.EXIT_S
        assert summary.exit_baseline_total_processes is not None
        assert summary.exit_baseline_total_processes > 2
        assert summary.exit_max_total_processes == summary.exit_baseline_total_processes
        assert _read_result(result) == {"ok": True, "decision": "GO"}
    stages = [ticket.stage for ticket in admission.offers]
    assert stages == [
        "release",
        "position",
        "reconstruct",
        "worker_start",
        "worker_ready",
        "worker_return",
        "motion",
        "unit_exit",
        "finish",
    ]
    position_ticket = admission.offers[1]
    P = position_ticket.deadline
    assert admission.offers[2].deadline == P and admission.offers[6].deadline == P
    W = admission.offers[3].deadline
    assert W < P and admission.offers[4].deadline == W and admission.offers[5].deadline == W
    assert admission.offers[7].deadline == P


def test_real_action_short_paths_multiple_positions(tmp_path: Path) -> None:
    body = """
with channel.ChannelClient(PIPE_NAME) as client:
    P1 = time.monotonic() + 10.0
    assert client.callback("position", "action", P1) is None
    assert client.callback("reconstruct", "action", P1) is None
    assert client.callback("unit_exit", "action", P1) is None
    P2 = time.monotonic() + 10.0
    assert client.callback("position", "action", P2) is None
    assert client.callback("reconstruct", "action", P2) is None
    W = time.monotonic() + 5.0
    assert client.callback("worker_start", "action", W) is None
    assert client.callback("worker_ready", "action", W) is None
    assert client.callback("worker_return", "action", W) is None
    assert client.callback("unit_exit", "action", P2) is None
    F = time.monotonic() + 2.0
    assert client.callback("finish", "action", F) is None
    finish({"ok": True})
"""
    admission = _Admission()
    with _session(tmp_path, body, kind="action", positions=2, admission=admission) as (
        _,
        _,
        instance,
        result,
        _,
    ):
        summary = instance.run()
        assert summary.clean is True
        assert summary.positions_expected == 2 and summary.positions_completed == 2
        assert summary.events_approved == 10
        assert summary.admission_offers == 11
        assert _read_result(result) == {"ok": True}
    stages = [ticket.stage for ticket in admission.offers]
    assert stages == [
        "release",
        "position",
        "reconstruct",
        "unit_exit",
        "position",
        "reconstruct",
        "worker_start",
        "worker_ready",
        "worker_return",
        "unit_exit",
        "finish",
    ]
    assert [ticket.position for ticket in admission.offers] == [
        None,
        1,
        1,
        1,
        2,
        2,
        2,
        2,
        2,
        2,
        None,
    ]


def test_real_authorized_zero_position_close_and_nonzero_exit(tmp_path: Path) -> None:
    close_body = """
with channel.ChannelClient(PIPE_NAME) as client:
    F = time.monotonic() + 5.0
    assert client.callback("finish", "reference", F) is None
    assert client.finished is True
    finish({"ok": True})
"""
    admission = _Admission()
    with _session(
        tmp_path,
        close_body,
        positions=0,
        closure_only=True,
        admission=admission,
        name="close.py",
    ) as (_, _, instance, result, _):
        summary = instance.run()
        assert summary.clean is True
        assert summary.positions_expected == 0 and summary.positions_completed == 0
        assert summary.events_approved == 1 and summary.admission_offers == 2
        assert summary.exit_deadline == summary.exit_started + watchdog.EXIT_S
        assert _read_result(result) == {"ok": True}
    assert [ticket.stage for ticket in admission.offers] == ["release", "finish"]

    nonzero_body = """
with channel.ChannelClient(PIPE_NAME) as client:
    F = time.monotonic() + 5.0
    assert client.callback("finish", "reference", F) is None
    finish({"ok": True})
    os._exit(3)
"""
    admission = _Admission()
    with _session(
        tmp_path,
        nonzero_body,
        positions=0,
        closure_only=True,
        admission=admission,
        name="nonzero.py",
    ) as (_, _, instance, result, _):
        with pytest.raises(watchdog.WatchdogFault) as error:
            instance.run()
        assert error.value.classification == "nonzero_exit"
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "nonzero_exit"
        assert summary.positions_completed == 0
        assert summary.events_approved == 1
        assert summary.termination_lag_s is not None and summary.termination_lag_s >= 0.0
        assert _read_result(result) == {"ok": True}


def test_real_release_timeout_unavailable_admission_leaves_child_suspended(tmp_path: Path) -> None:
    marker = tmp_path / "ran.marker"
    body = f"""
with open({str(marker)!r}, "w", encoding="utf-8") as handle:
    handle.write("ran")
with channel.ChannelClient(PIPE_NAME) as client:
    F = time.monotonic() + 5.0
    assert client.callback("finish", "reference", F) is None
    finish({{"ok": True}})
"""
    admission = _Admission(never=True)
    with _session(
        tmp_path,
        body,
        positions=0,
        closure_only=True,
        admission=admission,
        startup_remaining=1.0,
        name="release-timeout.py",
    ) as (_, _, instance, result, _):
        started = time.monotonic()
        with pytest.raises(watchdog.WatchdogFault) as error:
            instance.run()
        elapsed = time.monotonic() - started
        assert error.value.classification == "startup_timeout"
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "startup_timeout"
        assert summary.fault_cutoff == summary.startup_deadline
        assert summary.fault_detected is not None and summary.fault_detected >= summary.fault_cutoff
        assert summary.termination_lag_s is not None and summary.termination_lag_s >= 0.0
        assert summary.events_approved == 0 and summary.admission_offers == 1
        assert summary.exit_deadline is None and summary.finish_wire_deadline is None
        assert elapsed < watchdog.STARTUP_S
        assert not marker.exists()
        assert not result.exists()
    assert [ticket.stage for ticket in admission.offers] == ["release"]
    assert len(admission.polls) > 1


def test_real_stalled_connected_client_times_out_after_position(tmp_path: Path) -> None:
    body = """
with channel.ChannelClient(PIPE_NAME) as client:
    P = time.monotonic() + 1.0
    assert client.callback("position", "reference", P) is None
    ctypes.windll.kernel32.Sleep(5000)
"""
    admission = _Admission()
    with _session(tmp_path, body, admission=admission) as (_, _, instance, result, _):
        started = time.monotonic()
        with pytest.raises(watchdog.WatchdogFault) as error:
            instance.run()
        elapsed = time.monotonic() - started
        assert error.value.classification == "position_timeout"
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "position_timeout"
        assert summary.positions_completed == 0 and summary.events_approved == 1
        assert summary.admission_offers == 2
        assert summary.fault_cutoff == admission.offers[1].deadline
        assert summary.termination_lag_s is not None and summary.termination_lag_s >= 0.0
        assert summary.exit_deadline is None
        assert elapsed < 4.0
        assert not result.exists()


def test_real_unavailable_external_approval_times_out_during_pending_position(tmp_path: Path) -> None:
    body = """
with channel.ChannelClient(PIPE_NAME) as client:
    P = time.monotonic() + 0.9
    try:
        client.callback("position", "reference", P)
    except OSError:
        ctypes.windll.kernel32.Sleep(5000)
"""
    admission = _Admission(stall_stage="position")
    with _session(tmp_path, body, admission=admission) as (_, _, instance, result, _):
        started = time.monotonic()
        with pytest.raises(watchdog.WatchdogFault) as error:
            instance.run()
        elapsed = time.monotonic() - started
        assert error.value.classification == "position_timeout"
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "position_timeout"
        assert summary.events_approved == 0 and summary.positions_completed == 0
        assert summary.admission_offers == 2
        assert summary.fault_cutoff == admission.offers[1].deadline
        assert summary.termination_lag_s is not None and summary.termination_lag_s >= 0.0
        assert elapsed < 4.0
        assert not result.exists()
    assert [ticket.stage for ticket in admission.offers] == ["release", "position"]
    assert admission.polls.count(2) > 1


def test_real_worker_return_pending_approval_keeps_worker_cutoff(tmp_path: Path) -> None:
    body = """
with channel.ChannelClient(PIPE_NAME) as client:
    P = time.monotonic() + 10.0
    assert client.callback("position", "reference", P) is None
    W = time.monotonic() + 1.0
    assert client.callback("worker_start", "reference", W) is None
    assert client.callback("worker_ready", "reference", W) is None
    try:
        client.callback("worker_return", "reference", W)
    except OSError:
        ctypes.windll.kernel32.Sleep(5000)
"""
    admission = _Admission(stall_stage="worker_return")
    with _session(tmp_path, body, admission=admission) as (_, _, instance, result, _):
        started = time.monotonic()
        with pytest.raises(watchdog.WatchdogFault) as error:
            instance.run()
        elapsed = time.monotonic() - started
        assert error.value.classification == "worker_timeout"
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "worker_timeout"
        assert summary.positions_completed == 0 and summary.events_approved == 3
        assert summary.admission_offers == 5
        W = admission.offers[2].deadline
        assert admission.offers[3].deadline == W and admission.offers[4].deadline == W
        assert summary.fault_cutoff == W
        assert summary.termination_lag_s is not None and summary.termination_lag_s >= 0.0
        assert elapsed < 4.0
        assert not result.exists()
    assert [ticket.stage for ticket in admission.offers] == [
        "release",
        "position",
        "worker_start",
        "worker_ready",
        "worker_return",
    ]
    assert admission.polls.count(5) > 1


def test_real_finish_pending_approval_times_out_before_exit(tmp_path: Path) -> None:
    body = """
with channel.ChannelClient(PIPE_NAME) as client:
    F = time.monotonic() + 0.9
    try:
        client.callback("finish", "reference", F)
    except OSError:
        ctypes.windll.kernel32.Sleep(5000)
"""
    admission = _Admission(stall_stage="finish")
    with _session(
        tmp_path,
        body,
        positions=0,
        closure_only=True,
        admission=admission,
        name="finish-timeout.py",
    ) as (_, _, instance, result, _):
        with pytest.raises(watchdog.WatchdogFault) as error:
            instance.run()
        assert error.value.classification == "finish_timeout"
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "finish_timeout"
        assert summary.events_approved == 0
        assert summary.finish_wire_deadline == admission.offers[1].deadline
        assert summary.fault_cutoff == admission.offers[1].deadline
        assert summary.exit_started is None and summary.exit_deadline is None
        assert summary.termination_lag_s is not None
        assert not result.exists()


def test_real_unhealthy_stale_duplicate_and_invalid_admission_rejected(tmp_path: Path) -> None:
    marker = tmp_path / "never-ran.marker"
    body = f"""
with open({str(marker)!r}, "w", encoding="utf-8") as handle:
    handle.write("ran")
with channel.ChannelClient(PIPE_NAME) as client:
    F = time.monotonic() + 5.0
    assert client.callback("finish", "reference", F) is None
    finish({{"ok": True}})
"""
    for admission, expected, name in (
        (_Admission(healthy=False), "admission_unavailable", "unhealthy.py"),
        (_Admission(bad_offer=True), "admission_invalid_offer", "bad-offer.py"),
        (_Admission(bad_release_token=True), "admission_stale_or_duplicate", "bad-token.py"),
    ):
        with _session(
            tmp_path,
            body,
            positions=0,
            closure_only=True,
            admission=admission,
            name=name,
        ) as (_, _, instance, _, _):
            with pytest.raises(watchdog.WatchdogFault) as error:
                instance.run()
            assert error.value.classification == expected
            summary = instance.summary
            assert summary is not None
            assert summary.clean is False and summary.classification == expected
            assert summary.events_approved == 0
            assert summary.events_approved == 0 and not marker.exists()
            if expected == "admission_unavailable":
                assert summary.admission_offers == 0
            elif expected == "admission_invalid_offer":
                assert summary.admission_offers == 1
            else:
                assert summary.admission_offers == 1

    stale_marker = tmp_path / "stale-position.marker"
    stale_body = f"""
with open({str(stale_marker)!r}, "w", encoding="utf-8") as handle:
    handle.write("connected")
with channel.ChannelClient(PIPE_NAME) as client:
    P = time.monotonic() + 10.0
    try:
        client.callback("position", "reference", P)
    except OSError:
        ctypes.windll.kernel32.Sleep(5000)
"""
    admission = _Admission(stale_at="position")
    with _session(tmp_path, stale_body, admission=admission, name="stale.py") as (
        _,
        _,
        instance,
        result,
        _,
    ):
        with pytest.raises(watchdog.WatchdogFault) as error:
            instance.run()
        assert error.value.classification == "admission_stale_or_duplicate"
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "admission_stale_or_duplicate"
        assert summary.events_approved == 0 and summary.positions_completed == 0
        assert summary.admission_offers == 2
        assert stale_marker.exists() and not result.exists()
    assert [ticket.stage for ticket in admission.offers] == ["release", "position"]
    assert admission.polls == [1, 2]


def test_real_early_launcher_exit_is_fault_not_clean(tmp_path: Path) -> None:
    body = """
finish({"ok": True})
"""
    admission = _Admission()
    with _session(
        tmp_path,
        body,
        positions=0,
        closure_only=True,
        admission=admission,
        name="early.py",
    ) as (_, _, instance, result, _):
        with pytest.raises(watchdog.WatchdogFault) as error:
            instance.run()
        assert error.value.classification == "launcher_exit_early"
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "launcher_exit_early"
        assert summary.events_approved == 0 and summary.exit_deadline is None
        assert summary.termination_lag_s is not None and summary.termination_lag_s >= 0.0
        assert _read_result(result) == {"ok": True}


def test_watchdog_rejects_invalid_constructor_inputs_and_wrong_identity(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        watchdog.Watchdog(
            job=object(), server=object(), identity=None, kind="reference", positions=0,
            attempt_start=0.0, admission=_Admission(), closure_only=True,
        )
    script, _ = _write_child(tmp_path, "pass\n", name="idle.py")
    attempt_start = time.monotonic() - 1.0
    deadline = attempt_start + watchdog.STARTUP_S
    with jobs.JobOwner(CAP) as owner:
        with channel.ChannelServer(owner) as server:
            identity = owner.launch_suspended(
                str(script), (server.pipe_name,), deadline=deadline
            )
            wrong = jobs.ProcessIdentity(pid=identity.pid + 1, creation_time=identity.creation_time)
            instance = watchdog.Watchdog(
                job=owner,
                server=server,
                identity=wrong,
                kind="reference",
                positions=0,
                attempt_start=attempt_start,
                admission=_Admission(),
                closure_only=True,
            )
            with pytest.raises(watchdog.WatchdogFault) as error:
                instance.run()
            assert error.value.classification == "identity_mismatch"
            summary = instance.summary
            assert summary is not None and summary.clean is False
            assert summary.events_approved == 0 and summary.admission_offers == 0


def test_real_unconnected_silent_invocation_times_out_before_authentication(tmp_path: Path) -> None:
    body = """
ctypes.windll.kernel32.Sleep(5000)
"""
    admission = _Admission()
    with _session(
        tmp_path,
        body,
        positions=0,
        closure_only=True,
        admission=admission,
        startup_remaining=1.2,
        name="silent-auth.py",
    ) as (_, _, instance, result, _):
        started = time.monotonic()
        with pytest.raises(watchdog.WatchdogFault) as error:
            instance.run()
        elapsed = time.monotonic() - started
        assert error.value.classification == "startup_timeout"
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "startup_timeout"
        assert summary.fault_cutoff == summary.startup_deadline
        assert summary.events_approved == 0 and summary.admission_offers == 1
        assert summary.termination_lag_s is not None and summary.termination_lag_s >= 0.0
        assert elapsed < 4.0
        assert not result.exists()
    assert [ticket.stage for ticket in admission.offers] == ["release"]
    assert admission.polls == [1]


class _FailingAdmission:
    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.offers = 0

    def offer(self, ticket: watchdog.AdmissionTicket) -> None:
        self.offers += 1
        raise self.error

    def healthy(self) -> bool:
        return True

    def poll(self, ticket: watchdog.AdmissionTicket) -> watchdog.AdmissionGrant | None:
        raise AssertionError("poll must not be reached after offer failure")


def test_real_interruption_memory_and_unexpected_errors_preserve_policy(tmp_path: Path) -> None:
    marker = tmp_path / "never-resumed.marker"
    body = f"""
with open({str(marker)!r}, "w", encoding="utf-8") as handle:
    handle.write("ran")
with channel.ChannelClient(PIPE_NAME) as client:
    F = time.monotonic() + 5.0
    assert client.callback("finish", "reference", F) is None
    finish({{"ok": True}})
"""
    interrupted = KeyboardInterrupt()
    with _session(
        tmp_path,
        body,
        positions=0,
        closure_only=True,
        admission=_FailingAdmission(interrupted),
        startup_remaining=5.0,
        name="interrupted.py",
    ) as (_, _, instance, result, _):
        with pytest.raises(KeyboardInterrupt) as info:
            instance.run()
        assert info.value is interrupted
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "interrupted"
        assert summary.admission_offers == 1 and summary.events_approved == 0
        assert summary.cleanup_completed is not None
        assert not marker.exists() and not result.exists()

    memory = MemoryError()
    with _session(
        tmp_path,
        body,
        positions=0,
        closure_only=True,
        admission=_FailingAdmission(memory),
        startup_remaining=5.0,
        name="memory.py",
    ) as (_, _, instance, result, _):
        with pytest.raises(MemoryError) as info:
            instance.run()
        assert info.value is memory
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "memory_error"
        assert summary.admission_offers == 1 and summary.events_approved == 0
        assert not marker.exists() and not result.exists()

    unexpected = ValueError("must not be rendered into the watchdog message")
    with _session(
        tmp_path,
        body,
        positions=0,
        closure_only=True,
        admission=_FailingAdmission(unexpected),
        startup_remaining=5.0,
        name="unexpected.py",
    ) as (_, _, instance, result, _):
        with pytest.raises(watchdog.WatchdogFault) as info:
            instance.run()
        assert info.value.classification == "unexpected_error"
        assert info.value.__cause__ is unexpected
        assert str(info.value) == "watchdog fault: unexpected_error"
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "unexpected_error"
        assert summary.admission_offers == 1 and summary.events_approved == 0
        assert not marker.exists() and not result.exists()


def test_repeated_clean_sessions_balance_handles_and_threads(tmp_path: Path) -> None:
    body = """
with channel.ChannelClient(PIPE_NAME) as client:
    F = time.monotonic() + 5.0
    assert client.callback("finish", "reference", F) is None
    finish({"ok": True})
"""
    baseline = _handle_count()
    for index in range(2):
        admission = _Admission()
        with _session(
            tmp_path,
            body,
            positions=0,
            closure_only=True,
            admission=admission,
            name=f"repeat{index}.py",
        ) as (_, _, instance, result, _):
            summary = instance.run()
            assert summary.clean is True
            assert _read_result(result) == {"ok": True}
        gc.collect()
        assert _handle_count() == baseline
        assert _fixture_threads() == []


def test_real_owner_cutoff_tighter_than_wire_deadline_blocks_acknowledgement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = """
with channel.ChannelClient(PIPE_NAME) as client:
    P = time.monotonic() + 30.0
    assert client.callback("position", "reference", P) is None
    finish({"grant": True})
"""
    admission = _Admission()
    with _session(tmp_path, body, admission=admission) as (_, _, instance, result, _):
        clock = time.monotonic
        shift = [0.0]
        writes: list[bytes] = []
        original_write = channel._write_message
        original_check = channel.ChannelServer._check_peer

        def check(server: channel.ChannelServer) -> None:
            original_check(server)
            if server._outstanding is not None:
                shift[0] = 21.0

        def write(handle: int, data: bytes) -> None:
            writes.append(data)
            original_write(handle, data)

        with monkeypatch.context() as patch:
            patch.setattr(channel.ChannelServer, "_check_peer", check)
            patch.setattr(channel, "_write_message", write)
            patch.setattr(time, "monotonic", lambda: clock() + shift[0])
            with pytest.raises(watchdog.WatchdogFault) as error:
                instance.run()
        assert error.value.classification == "startup_timeout"
        assert writes == []
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "startup_timeout"
        assert summary.fault_cutoff == summary.startup_deadline
        assert summary.events_approved == 0 and summary.positions_completed == 0
        assert summary.admission_offers == 2
        assert summary.fault_detected is not None and summary.fault_cutoff is not None
        assert summary.fault_detected >= summary.fault_cutoff
        assert summary.termination_lag_s is not None
        assert not result.exists()
    assert [ticket.stage for ticket in admission.offers] == ["release", "position"]


def test_real_transition_owner_cutoff_tighter_than_wire_deadline_blocks_acknowledgement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = """
with channel.ChannelClient(PIPE_NAME) as client:
    P = time.monotonic() + 40.0
    assert client.callback("position", "reference", P) is None
    W = time.monotonic() + 5.0
    assert client.callback("worker_start", "reference", W) is None
    assert client.callback("worker_ready", "reference", W) is None
    assert client.callback("worker_return", "reference", W) is None
    assert client.callback("unit_exit", "reference", P) is None
    F = time.monotonic() + 2.0
    assert client.callback("finish", "reference", F) is None
    finish({"ok": True})
"""
    admission = _Admission()
    with _session(tmp_path, body, admission=admission) as (_, _, instance, result, _):
        clock = time.monotonic
        shift = [0.0]
        writes: list[tuple] = []
        original_write = channel._write_message
        original_check = channel.ChannelServer._check_peer

        def check(server: channel.ChannelServer) -> None:
            original_check(server)
            outstanding = server._outstanding
            if (
                shift[0] == 0.0
                and outstanding is not None
                and outstanding.event == "unit_exit"
            ):
                shift[0] = 15.0

        def write(handle: int, data: bytes) -> None:
            writes.append(channel._decode_frame(bytes(data)))
            original_write(handle, data)

        with monkeypatch.context() as patch:
            patch.setattr(channel.ChannelServer, "_check_peer", check)
            patch.setattr(channel, "_write_message", write)
            patch.setattr(time, "monotonic", lambda: clock() + shift[0])
            with pytest.raises(watchdog.WatchdogFault) as error:
                instance.run()
        assert error.value.classification == "transition_timeout"
        assert [frame[2] for frame in writes] == [
            "position",
            "worker_start",
            "worker_ready",
            "worker_return",
        ]
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "transition_timeout"
        assert summary.events_approved == 4 and summary.positions_completed == 0
        unit_ticket = admission.offers[-1]
        assert unit_ticket.stage == "unit_exit"
        assert summary.fault_cutoff == error.value.cutoff
        assert summary.fault_cutoff is not None
        assert summary.fault_cutoff < unit_ticket.deadline
        assert summary.termination_lag_s is not None
        assert not result.exists()
    assert [ticket.stage for ticket in admission.offers] == [
        "release",
        "position",
        "worker_start",
        "worker_ready",
        "worker_return",
        "unit_exit",
    ]


def test_real_lost_observer_health_during_exit_stops_closure(tmp_path: Path) -> None:
    body = """
with channel.ChannelClient(PIPE_NAME) as client:
    F = time.monotonic() + 5.0
    assert client.callback("finish", "reference", F) is None
    finish({"ok": True})
    ctypes.windll.kernel32.Sleep(300)
"""
    admission = _Admission()
    with _session(
        tmp_path,
        body,
        positions=0,
        closure_only=True,
        admission=admission,
        name="lost-health-exit.py",
    ) as (_, server, instance, result, _):
        after_finish = [0]

        def healthy() -> bool:
            if server.finished:
                after_finish[0] += 1
                return after_finish[0] < 8
            return True

        admission.healthy = healthy
        started = time.monotonic()
        with pytest.raises(watchdog.WatchdogFault) as error:
            instance.run()
        elapsed = time.monotonic() - started
        assert error.value.classification == "admission_unavailable"
        assert after_finish[0] >= 8
        assert elapsed < 2.0
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "admission_unavailable"
        assert summary.events_approved == 1
        assert summary.exit_started is not None
        assert summary.exit_baseline_total_processes == 2
        assert summary.exit_samples >= 1
        assert summary.termination_lag_s is not None


def test_real_pending_interpreter_is_waited_and_verified_before_clean(tmp_path: Path) -> None:
    body = """
with channel.ChannelClient(PIPE_NAME) as client:
    F = time.monotonic() + 5.0
    assert client.callback("finish", "reference", F) is None
    finish({"ok": True})
    ctypes.windll.kernel32.Sleep(300)
"""
    admission = _Admission()
    with _session(
        tmp_path,
        body,
        positions=0,
        closure_only=True,
        admission=admission,
        name="pending-interpreter.py",
    ) as (_, _, instance, result, _):
        started = time.monotonic()
        summary = instance.run()
        elapsed = time.monotonic() - started
        assert summary.clean is True and summary.classification == "clean"
        assert elapsed >= 0.2
        assert summary.exit_baseline_total_processes == 2
        assert summary.exit_max_total_processes == 2
        assert summary.exit_samples >= 3
        assert summary.exit_peak_members >= 2
        assert summary.exit_transient_samples >= 0
        assert _read_result(result) == {"ok": True}
    assert admission.offers[-1].stage == "finish"


def test_real_residual_descendant_rejected_even_when_short_lived(tmp_path: Path) -> None:
    body = """
with channel.ChannelClient(PIPE_NAME) as client:
    F = time.monotonic() + 5.0
    assert client.callback("finish", "reference", F) is None
    finish({"ok": True})
import subprocess
subprocess.Popen([sys.executable, "-I", "-B", "-c", "import time;time.sleep(0.7)"])
"""
    admission = _Admission()
    with _session(
        tmp_path,
        body,
        positions=0,
        closure_only=True,
        admission=admission,
        name="residual.py",
    ) as (_, _, instance, result, _):
        started = time.monotonic()
        with pytest.raises(watchdog.WatchdogFault) as error:
            instance.run()
        elapsed = time.monotonic() - started
        assert error.value.classification == "residual_member"
        assert elapsed < 2.0
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "residual_member"
        assert summary.events_approved == 1
        assert summary.exit_baseline_total_processes == 2
        assert summary.exit_max_total_processes > summary.exit_baseline_total_processes
        assert summary.exit_samples >= 1
        assert summary.exit_peak_members >= 1
        assert summary.termination_lag_s is not None
        assert _read_result(result) == {"ok": True}


def test_real_late_traffic_after_finish_is_rejected(tmp_path: Path) -> None:
    body = """
with channel.ChannelClient(PIPE_NAME) as client:
    F = time.monotonic() + 5.0
    assert client.callback("finish", "reference", F) is None
    finish({"ok": True})
    frame = channel._encode_frame(
        direction=1,
        event="position",
        kind="reference",
        sequence=client._next_sequence,
        binding=client._binding,
        deadline=time.monotonic() + 5.0,
    )
    channel._write_message(client._pipe, frame)
    ctypes.windll.kernel32.Sleep(100)
"""
    admission = _Admission()
    with _session(
        tmp_path,
        body,
        positions=0,
        closure_only=True,
        admission=admission,
        name="late-traffic.py",
    ) as (_, _, instance, result, _):
        with pytest.raises(OSError) as error:
            instance.run()
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "traffic_after_finish"
        assert summary.events_approved == 1
        assert summary.exit_baseline_total_processes == 2
        assert summary.fault_detected is not None
        assert summary.termination_lag_s is not None
        assert isinstance(error.value, OSError)
        assert _read_result(result) == {"ok": True}


def test_real_finish_inventory_requires_exact_bound_pair_before_acknowledgement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = """
with channel.ChannelClient(PIPE_NAME) as client:
    P = time.monotonic() + 12.0
    W = P - 2.0
    for event in (
        "position",
        "worker_start",
        "worker_ready",
        "worker_return",
        "unit_exit",
    ):
        deadline = W if event.startswith("worker") else P
        assert client.callback(event, "reference", deadline) is None
    assert client.callback("finish", "reference", time.monotonic() + 4.0) is None
    finish({"done": True})
"""
    cases = (
        ("normal", "clean", 0),
        ("unexpected", "residual_member", 0),
        ("wrong_creation", "identity_mismatch", 0),
        ("missing", "verification_unavailable", 0),
        ("unstable_extra", "residual_member", 1),
        ("unstable_pair", "verification_unavailable", 1),
    )
    for index, (mode, expected, transient) in enumerate(cases):
        admission = _Admission()
        with _session(
            tmp_path,
            body,
            admission=admission,
            name=f"finish-inventory-{index}.py",
        ) as (_, server, instance, result, _):
            original = jobs.JobOwner.sample
            changed = [False]

            def sample(owner: jobs.JobOwner) -> object:
                snapshot = original(owner)
                outstanding = server._outstanding
                if (
                    not changed[0]
                    and outstanding is not None
                    and outstanding.event == "finish"
                ):
                    changed[0] = True
                    members = snapshot.members
                    assert snapshot.status == "ok" and len(members) == 2
                    a, b = members
                    extra = replace(b, pid=max(a.pid, b.pid) + 1)
                    if mode == "unexpected":
                        return replace(
                            snapshot,
                            members=(a, b, extra),
                            active_member_count=3,
                            listed_member_count=3,
                            total_processes=snapshot.total_processes + 1,
                            status="ok",
                        )
                    if mode == "wrong_creation":
                        return replace(
                            snapshot,
                            members=(a, replace(b, creation_time=b.creation_time + 1)),
                        )
                    if mode == "missing":
                        return replace(
                            snapshot,
                            members=(a,),
                            active_member_count=1,
                            listed_member_count=1,
                        )
                    if mode == "unstable_extra":
                        return replace(
                            snapshot,
                            members=(a, b, extra),
                            active_member_count=2,
                            listed_member_count=3,
                            total_processes=snapshot.total_processes + 1,
                            status="unstable",
                        )
                    if mode == "unstable_pair":
                        return replace(snapshot, status="unstable")
                return snapshot

            with monkeypatch.context() as patch:
                patch.setattr(jobs.JobOwner, "sample", sample)
                if mode == "normal":
                    summary = instance.run()
                else:
                    with pytest.raises(watchdog.WatchdogFault) as error:
                        instance.run()
            assert changed[0] is True
            if mode == "normal":
                assert summary.clean is True and summary.classification == "clean"
                assert summary.exit_baseline_total_processes is not None
                assert summary.exit_baseline_total_processes >= 2
                assert summary.exit_max_total_processes == summary.exit_baseline_total_processes
                assert server.finished is True
                assert _read_result(result) == {"done": True}
            else:
                assert error.value.classification == expected
                summary = instance.summary
                assert summary is not None
                assert summary.clean is False and summary.classification == expected
                assert summary.events_approved == 5
                assert summary.exit_baseline_total_processes is None
                assert summary.exit_samples == 1
                assert summary.exit_transient_samples == transient
                assert server.finished is False
                assert not result.exists()
    assert [ticket.stage for ticket in admission.offers][-1] == "finish"


def test_real_pending_interpreter_past_exit_budget_is_not_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = """
with channel.ChannelClient(PIPE_NAME) as client:
    F = time.monotonic() + 5.0
    assert client.callback("finish", "reference", F) is None
    finish({"ok": True})
    ctypes.windll.kernel32.Sleep(3000)
"""
    admission = _Admission()
    with _session(
        tmp_path,
        body,
        positions=0,
        closure_only=True,
        admission=admission,
        name="pending-interpreter-timeout.py",
    ) as (_, _, instance, result, _):
        clock = time.monotonic
        shift = [0.0]
        original_signal = channel.ChannelServer.interpreter_signaled

        def signal_after_delay(server: channel.ChannelServer) -> bool:
            value = original_signal(server)
            if shift[0] == 0.0:
                shift[0] = 21.0
            return value

        started = time.monotonic()
        with monkeypatch.context() as patch:
            patch.setattr(
                channel.ChannelServer, "interpreter_signaled", signal_after_delay
            )
            patch.setattr(time, "monotonic", lambda: clock() + shift[0])
            with pytest.raises(watchdog.WatchdogFault) as error:
                instance.run()
        elapsed = time.monotonic() - started
        assert error.value.classification == "exit_timeout"
        assert elapsed < 2.0
        summary = instance.summary
        assert summary is not None
        assert summary.clean is False and summary.classification == "exit_timeout"
        assert summary.events_approved == 1
        assert summary.exit_baseline_total_processes == 2
        assert summary.exit_deadline is not None
        assert summary.fault_cutoff == summary.exit_deadline
        assert summary.fault_detected is not None
        assert summary.fault_detected >= summary.fault_cutoff
        assert summary.termination_lag_s is not None
        if result.exists():
            assert _read_result(result) == {"ok": True}
