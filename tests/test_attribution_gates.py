"""PRISM-TASK-0040 Part A tests: synchronous stage-gate contracts.

Disposable synthetic fixtures only: real isolated synthetic ACTION/reference workers,
in-memory discovery snapshots, fake WORLD/recorders and fresh subprocesses so one-time
process-wide supervisor state is isolated without any production reset.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
TESTS_ROOT = ROOT / "tests"

ACTION_GO = b'{"boxes":[],"labels":[],"scores":[]}'


def _run_child(source: str, *, timeout: float = 120.0) -> dict:
    script = (
        source.replace("__SRC__", repr(str(SRC_ROOT)))
        .replace("__ROOT__", repr(str(ROOT)))
        .replace("__TESTS__", repr(str(TESTS_ROOT)))
    )
    env = {
        key: os.environ[key]
        for key in ("SystemRoot", "windir", "TEMP", "TMP", "TMPDIR")
        if key in os.environ
    }
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True,
        timeout=timeout,
        cwd=tempfile.gettempdir(),
        env=env,
        check=False,
    )
    stderr = completed.stderr.decode("utf-8", "replace")
    assert completed.returncode == 0, stderr
    assert completed.stderr == b"", stderr
    return json.loads(completed.stdout.decode("utf-8"))


# ---------------------------------------------------------------------------
# Real synthetic transports and unsupervised standalone behavior
# ---------------------------------------------------------------------------


def test_real_action_and_reference_transports_exact_events_and_deadlines():
    result = _run_child(
        """
import json
import sys
import time

sys.path.insert(0, __SRC__)
import numpy as np
from prism import attribution_transport as transport
from prism.observation import Observation

events = []

def callback(event, kind, deadline):
    events.append({"event": event, "kind": kind, "deadline": deadline})
    return None

transport._bind_supervisor(callback)
assert transport._require_supervisor() is None

action = b'{"boxes":[],"labels":[],"scores":[]}'
action_deadline = time.monotonic() + 30.0
action_result = transport.exchange("action", action, deadline=action_deadline)
reference = Observation.from_rgb(np.zeros((320, 320, 3), dtype=np.uint8)).to_bytes()
reference_deadline = time.monotonic() + 30.0
reference_result = transport.exchange(
    "reference", reference, deadline=reference_deadline
)

assert len(events) == 6, events
assert all(set(item) == {"event", "kind", "deadline"} for item in events)
action_events = events[:3]
reference_events = events[3:]
assert [item["event"] for item in action_events] == [
    "worker_start", "worker_ready", "worker_return"
]
assert [item["event"] for item in reference_events] == [
    "worker_start", "worker_ready", "worker_return"
]
assert [item["kind"] for item in action_events] == ["action"] * 3
assert [item["kind"] for item in reference_events] == ["reference"] * 3
assert [item["deadline"] for item in action_events] == [action_deadline] * 3
assert [item["deadline"] for item in reference_events] == [reference_deadline] * 3
assert action_result.status == "ok" and action_result.exit_code == 0
assert action_result.stderr == b""
assert action_result.input_bytes_sent == len(action)
assert json.loads(action_result.stdout.decode("utf-8"))["decision"] == "GO"
assert reference_result.status == "ok" and reference_result.exit_code == 0
assert reference_result.stderr == b""
assert reference_result.input_bytes_sent == len(reference) == 307211
assert json.loads(reference_result.stdout.decode("utf-8"))["state"] == "unsupported"
print(json.dumps({"events": len(events)}, sort_keys=True, separators=(",", ":")))
"""
    )
    assert result == {"events": 6}


def test_standalone_unsupervised_and_one_time_binding_validation():
    result = _run_child(
        """
import json
import sys
import time

sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

action = b'{"boxes":[],"labels":[],"scores":[]}'
summary = {}
assert transport.__all__ == ("Exchange", "exchange")
assert not hasattr(transport, "__supervisor__")
try:
    transport._require_supervisor()
    raise AssertionError("missing binding accepted")
except OSError as exc:
    summary["missing"] = type(exc).__name__
unsupervised = transport.exchange("action", action, deadline=time.monotonic() + 30.0)
assert unsupervised.status == "ok", unsupervised.diagnostic
for bad in (None, 42, "callable", object()):
    try:
        transport._bind_supervisor(bad)
        raise AssertionError("noncallable accepted")
    except TypeError:
        pass

events = []

def callback(event, kind, deadline):
    events.append((event, kind, deadline))
    return None

transport._bind_supervisor(callback)
try:
    transport._bind_supervisor(callback)
    raise AssertionError("duplicate binding accepted")
except RuntimeError:
    pass
assert transport._require_supervisor() is None
resolved = []
original_resolve = transport._resolve_interpreter
transport._resolve_interpreter = lambda: (
    resolved.append(True), original_resolve()
)[1]
for kind, payload, deadline in (
    (1, action, time.monotonic() + 30.0),
    ("unknown", action, time.monotonic() + 30.0),
    ("action", bytearray(action), time.monotonic() + 30.0),
    ("action", action, float("nan")),
    ("reference", b"", time.monotonic() + 30.0),
):
    try:
        transport.exchange(kind, payload, deadline=deadline)
        raise AssertionError("malformed input accepted")
    except (TypeError, ValueError):
        pass
assert events == [] and resolved == []
assert transport._require_supervisor() is None
print(json.dumps(summary, sort_keys=True, separators=(",", ":")))
"""
    )
    assert result == {"missing": "OSError"}


def test_private_run_process_standalone_unbound_and_no_supervised_bypass():
    result = _run_child(
        """
import json
import pathlib
import sys
import time

sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

action = b'{"boxes":[],"labels":[],"scores":[]}'
worker = str(pathlib.Path(__SRC__) / "prism" / "_action_worker.py")
arguments = ("-I", "-B", worker)
kwargs = dict(
    deadline=time.monotonic() + 30.0,
    stdout_cap=4_000_000,
    stderr_cap=65_536,
    environment=transport._worker_environment(),
    cwd=str(transport._NEUTRAL_CWD),
)
standalone = transport._run_process(str(pathlib.Path(sys.executable)), arguments, action, **kwargs)
assert standalone.status == "ok", standalone.diagnostic
assert json.loads(standalone.stdout.decode("utf-8"))["decision"] == "GO"
calls = []

def callback(event, kind, deadline):
    calls.append((event, kind, deadline))
    return None

transport._bind_supervisor(callback)
try:
    transport._run_process(
        str(pathlib.Path(sys.executable)), arguments, action,
        deadline=time.monotonic() + 30.0,
        stdout_cap=4_000_000,
        stderr_cap=65_536,
        environment=transport._worker_environment(),
        cwd=str(transport._NEUTRAL_CWD),
    )
    raise AssertionError("supervised _run_process bypass accepted")
except OSError as exc:
    assert "requires exchange entry" in str(exc), str(exc)
assert calls == []
try:
    transport._require_supervisor()
    raise AssertionError("post-bypass fault ignored")
except OSError:
    pass
print(json.dumps({"standalone": standalone.status, "calls": len(calls)}, sort_keys=True))
"""
    )
    assert result == {"standalone": "ok", "calls": 0}


def test_private_run_process_supervisor_kind_cannot_self_authorize_setup():
    result = _run_child(
        """
import json
import pathlib
import sys
import time

sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

__PROXY__

proxy = K32Proxy(transport._K32)
transport._K32 = proxy
calls = []

def callback(event, kind, deadline):
    calls.append(event)
    return None

transport._bind_supervisor(callback)
action = b'{"boxes":[],"labels":[],"scores":[]}'
worker = str(pathlib.Path(__SRC__) / "prism" / "_action_worker.py")
try:
    result = transport._run_process(
        str(pathlib.Path(sys.executable)),
        ("-I", "-B", worker),
        action,
        deadline=time.monotonic() + 30.0,
        stdout_cap=4_000_000,
        stderr_cap=65_536,
        environment=transport._worker_environment(),
        cwd=str(transport._NEUTRAL_CWD),
        _supervisor_kind="action",
    )
    raise AssertionError(("self-authorized supervised setup", result.status))
except BaseException as exc:
    caught = exc
assert type(caught) is OSError, type(caught)
assert calls == [], calls
assert proxy.create_calls == 0, proxy.create_calls
try:
    transport.exchange(
        "action", action, deadline=time.monotonic() + 30.0
    )
    raise AssertionError("post-bypass grant accepted")
except OSError:
    pass
assert calls == [] and proxy.create_calls == 0
print(json.dumps({"calls": len(calls), "created": proxy.create_calls}, sort_keys=True))
""".replace("__PROXY__", _K32_PROXY)
    )
    assert result == {"calls": 0, "created": 0}


# ---------------------------------------------------------------------------
# Binding/thread/reentrancy faults
# ---------------------------------------------------------------------------


def test_reentrant_bind_and_reentrant_gate_are_rejected_and_stickily_fault():
    result = _run_child(
        """
import json
import sys
import time

sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

action = b'{"boxes":[],"labels":[],"scores":[]}'

# Reentrant duplicate binding from inside the gate callback.
seen = {}

def reentrant_bind(event, kind, deadline):
    try:
        transport._bind_supervisor(lambda *args: None)
    except BaseException as exc:
        seen["type"] = type(exc).__name__
        seen["message"] = str(exc)
    return None

transport._bind_supervisor(reentrant_bind)
resolved = []
original = transport._resolve_interpreter
transport._resolve_interpreter = lambda: (resolved.append(True), original())[1]
try:
    transport.exchange("action", action, deadline=time.monotonic() + 30.0)
    raise AssertionError("reentrant bind gate accepted")
except OSError:
    pass
assert seen["type"] == "RuntimeError", seen
assert resolved == []
try:
    transport.exchange("action", action, deadline=time.monotonic() + 30.0)
    raise AssertionError("post-fault grant accepted")
except OSError:
    pass
print(json.dumps({"bind": seen["type"], "resolved": len(resolved)}, sort_keys=True))
"""
    )
    assert result == {"bind": "RuntimeError", "resolved": 0}

    result = _run_child(
        """
import json
import sys
import time

sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

action = b'{"boxes":[],"labels":[],"scores":[]}'
calls = []

def reentrant_gate(event, kind, deadline):
    calls.append(event)
    try:
        transport.exchange("action", action, deadline=deadline)
    except BaseException as exc:
        calls.append(type(exc).__name__)
    return None

transport._bind_supervisor(reentrant_gate)
resolved = []
original = transport._resolve_interpreter
transport._resolve_interpreter = lambda: (resolved.append(True), original())[1]
try:
    transport.exchange("action", action, deadline=time.monotonic() + 30.0)
    raise AssertionError("reentrant gate accepted")
except OSError:
    pass
try:
    transport.exchange("action", action, deadline=time.monotonic() + 30.0)
    raise AssertionError("post-fault grant accepted")
except OSError:
    pass
assert calls == ["worker_start", "OSError"], calls
assert resolved == []
print(json.dumps({"calls": len(calls)}, sort_keys=True))
"""
    )
    assert result == {"calls": 2}


@pytest.mark.parametrize("boundary", ["gate", "require"])
def test_wrong_thread_rejected_and_stickily_faults(boundary):
    result = _run_child(
        """
import json
import sys
import threading
import time

sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

action = b'{"boxes":[],"labels":[],"scores":[]}'
events = []

def callback(event, kind, deadline):
    events.append(event)
    return None

transport._bind_supervisor(callback)
resolved = []
original = transport._resolve_interpreter
transport._resolve_interpreter = lambda: (resolved.append(True), original())[1]
boundary = __BOUNDARY__
thread_result = {}

def worker():
    try:
        if boundary == "gate":
            transport.exchange("action", action, deadline=time.monotonic() + 30.0)
        else:
            transport._require_supervisor()
        thread_result["type"] = "accepted"
    except BaseException as exc:
        thread_result["type"] = type(exc).__name__

thread = threading.Thread(target=worker)
thread.start()
thread.join(timeout=10.0)
assert not thread.is_alive()
assert thread_result["type"] == "OSError", thread_result
for action_call in (
    lambda: transport._require_supervisor(),
    lambda: transport.exchange("action", action, deadline=time.monotonic() + 30.0),
):
    try:
        action_call()
        raise AssertionError("main thread accepted after wrong-thread fault")
    except OSError:
        pass
assert events == [] and resolved == []
print(json.dumps(thread_result, sort_keys=True))
""".replace("__BOUNDARY__", repr(boundary))
    )
    assert result == {"type": "OSError"}


def test_recycled_thread_ident_does_not_admit_distinct_owner():
    result = _run_child(
        """
import json
import sys
import threading
import time
from unittest.mock import patch

sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

events = []
holder = []

def callback(event, kind, deadline):
    events.append((event, kind, deadline))
    return None

def bind_thread():
    transport._bind_supervisor(callback)
    holder.append(threading.get_ident())

first = threading.Thread(target=bind_thread)
first.start()
first.join(timeout=10.0)
assert not first.is_alive()
assert len(holder) == 1
outcomes = {}
with patch.object(transport.threading, "get_ident", return_value=holder[0]):
    try:
        transport._require_supervisor()
        outcomes["require"] = "admitted"
    except OSError:
        outcomes["require"] = "rejected"
with patch.object(transport.threading, "get_ident", return_value=holder[0]):
    try:
        transport.exchange(
            "action", b'{"boxes":[],"labels":[],"scores":[]}',
            deadline=time.monotonic() + 30.0,
        )
        outcomes["exchange"] = "admitted"
    except OSError:
        outcomes["exchange"] = "rejected"
assert outcomes == {"require": "rejected", "exchange": "rejected"}, outcomes
assert events == [], events
print(json.dumps(outcomes, sort_keys=True))
"""
    )
    assert result == {"exchange": "rejected", "require": "rejected"}


# ---------------------------------------------------------------------------
# Invalid acknowledgements and exception identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "return_expr",
    [
        "False",
        "True",
        '"ok"',
        "[None]",
        "(lambda: (lambda f: f())(_coro()))",
        "future",
    ],
)
def test_invalid_acknowledgement_is_fatal_and_sticky(return_expr):
    result = _run_child(
        """
import concurrent.futures
import json
import sys
import time

sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

async def _coro():
    return None

calls = []

def callback(event, kind, deadline):
    calls.append(event)
    future = concurrent.futures.Future()
    return __RETURN__

transport._bind_supervisor(callback)
resolved = []
original = transport._resolve_interpreter
transport._resolve_interpreter = lambda: (resolved.append(True), original())[1]
try:
    transport.exchange(
        "action", b'{"boxes":[],"labels":[],"scores":[]}',
        deadline=time.monotonic() + 30.0,
    )
    raise AssertionError("invalid acknowledgement accepted")
except BaseException as exc:
    error_type = type(exc).__name__
assert error_type == "OSError", error_type
assert calls == ["worker_start"] and resolved == []
try:
    transport.exchange(
        "action", b'{"boxes":[],"labels":[],"scores":[]}',
        deadline=time.monotonic() + 30.0,
    )
    raise AssertionError("post-fault grant accepted")
except OSError:
    pass
assert calls == ["worker_start"] and resolved == []
print(json.dumps({"error": error_type}, sort_keys=True))
""".replace("__RETURN__", return_expr)
    )
    assert result == {"error": "OSError"}


def test_invalid_acknowledgement_never_touches_arbitrary_methods_or_formatting():
    result = _run_child(
        """
import json
import sys
import time

sys.path.insert(0, __SRC__)
sys.path.insert(0, __ROOT__)
from prism import attribution_arm as arm
from prism import attribution_transport as transport

accessed = []
calls = []

class BadAck:
    @property
    def close(self):
        accessed.append("close")
        raise arm.ArmFailure("solver", "motion", "fake local")

    def __getattr__(self, name):
        accessed.append(name)
        raise arm.ArmFailure("solver", "motion", "fake local")

    def __str__(self):
        accessed.append("str")
        raise arm.ArmFailure("solver", "motion", "fake local")

def callback(event, kind, deadline):
    calls.append(event)
    return BadAck()

transport._bind_supervisor(callback)
try:
    transport.exchange(
        "action", b'{"boxes":[],"labels":[],"scores":[]}',
        deadline=time.monotonic() + 30.0,
    )
    raise AssertionError("arbitrary acknowledgement method accepted")
except BaseException as exc:
    caught = exc
assert type(caught) is OSError, type(caught)
assert caught.__cause__ is None
assert accessed == [], accessed
assert calls == ["worker_start"], calls
message = str(caught)
assert "callback" not in message or len(message) <= 240
print(json.dumps({"type": type(caught).__name__, "accessed": len(accessed)}, sort_keys=True))
"""
    )
    assert result == {"type": "OSError", "accessed": 0}

    result = _run_child(
        """
import json
import sys
import time

sys.path.insert(0, __SRC__)
sys.path.insert(0, __ROOT__)
from prism import attribution_arm as arm
from prism import attribution_transport as transport

calls = []
formatted = []

class BadString(Exception):
    def __str__(self):
        formatted.append("str")
        raise arm.ArmFailure("solver", "motion", "unexpected local")

original = BadString()

def callback(event, kind, deadline):
    calls.append(event)
    raise original

transport._bind_supervisor(callback)
try:
    transport.exchange(
        "action", b'{"boxes":[],"labels":[],"scores":[]}',
        deadline=time.monotonic() + 30.0,
    )
    raise AssertionError("callback formatting fault accepted")
except BaseException as exc:
    caught = exc
assert type(caught) is OSError, type(caught)
assert caught.__cause__ is original
assert formatted == [], formatted
assert calls == ["worker_start"], calls
message = str(caught)
assert type(message) is str and 0 < len(message) <= 240
print(json.dumps({"type": type(caught).__name__, "formatted": len(formatted)}, sort_keys=True))
"""
    )
    assert result == {"type": "OSError", "formatted": 0}


@pytest.mark.parametrize("mode", ["value", "oserror", "memory", "keyboard"])
def test_gate_exception_propagation_and_sticky_fault(mode):
    # Existing coverage: callback faults preserve identity or cause without formatting.
    result = _run_child(
        """
import json
import sys
import time

sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

mode = __MODE__
calls = []
original_error = OSError("fixture existing OSError")

def callback(event, kind, deadline):
    calls.append(event)
    if mode == "value":
        raise ValueError("fixture value")
    if mode == "oserror":
        raise original_error
    if mode == "memory":
        raise MemoryError("fixture memory")
    raise KeyboardInterrupt("fixture cancellation")

transport._bind_supervisor(callback)
resolved = []
original_resolve = transport._resolve_interpreter
transport._resolve_interpreter = lambda: (resolved.append(True), original_resolve())[1]
try:
    transport.exchange(
        "action", b'{"boxes":[],"labels":[],"scores":[]}',
        deadline=time.monotonic() + 30.0,
    )
    raise AssertionError("faulted gate accepted")
except BaseException as exc:
    caught = exc
summary = {"type": type(caught).__name__, "message": str(caught)}
if mode == "value":
    assert type(caught) is OSError
    assert type(caught.__cause__) is ValueError
    assert "fixture value" in str(caught.__cause__)
elif mode == "oserror":
    assert caught is original_error
elif mode == "memory":
    assert type(caught) is MemoryError and str(caught) == "fixture memory"
else:
    assert type(caught) is KeyboardInterrupt and str(caught) == "fixture cancellation"
assert calls == ["worker_start"] and resolved == []
try:
    transport.exchange(
        "action", b'{"boxes":[],"labels":[],"scores":[]}',
        deadline=time.monotonic() + 30.0,
    )
    raise AssertionError("post-fault grant accepted")
except OSError:
    pass
assert calls == ["worker_start"] and resolved == []
print(json.dumps(summary, sort_keys=True, separators=(",", ":")))
""".replace("__MODE__", repr(mode))
    )
    expected = {
        "value": "OSError",
        "oserror": "OSError",
        "memory": "MemoryError",
        "keyboard": "KeyboardInterrupt",
    }[mode]
    assert result["type"] == expected


@pytest.mark.parametrize("mode", ["cancel", "oom", "io", "ordinary"])
def test_native_coroutine_cleanup_fault_propagates_by_identity_or_cause(mode):
    result = _run_child(
        """
import json
import sys
import time

sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

mode = __MODE__
fault = {
    "cancel": KeyboardInterrupt("synthetic"),
    "oom": MemoryError("synthetic"),
    "io": OSError("synthetic"),
    "ordinary": ValueError("synthetic"),
}[mode]
calls = []

class Suspend:
    def __await__(self):
        yield None

async def invalid():
    try:
        await Suspend()
    finally:
        calls.append("cleanup")
        raise fault

def callback(event, kind, deadline):
    calls.append("callback")
    result = invalid()
    result.send(None)
    return result

transport._bind_supervisor(callback)
try:
    transport._supervised_gate("worker_start", "action", time.monotonic() + 30.0)
    raise AssertionError("invalid native coroutine acknowledgement accepted")
except BaseException as exc:
    caught = exc
if mode == "ordinary":
    assert type(caught) is OSError, type(caught)
    assert caught.__cause__ is fault
    message = str(caught)
    assert len(message) <= 240
else:
    assert caught is fault
    message = ""
assert calls == ["callback", "cleanup"], calls
try:
    transport._require_supervisor()
    raise AssertionError("cleanup fault was not sticky")
except OSError:
    pass
print(json.dumps({"type": type(caught).__name__, "message": message}, sort_keys=True))
""".replace("__MODE__", repr(mode))
    )
    expected = {"cancel": "KeyboardInterrupt", "oom": "MemoryError", "io": "OSError", "ordinary": "OSError"}[mode]
    assert result["type"] == expected


@pytest.mark.parametrize("mode", ["raised", "returned"])
def test_supervised_worker_ready_denial_with_cleanup_fault_keeps_primary(mode):
    result = _run_child(
        """
import json
import sys
import time

sys.path.insert(0, __SRC__)
sys.path.insert(0, __ROOT__)
from prism import attribution_arm as arm
from prism import attribution_transport as transport

attempts = []

class Denied(OSError):
    def __str__(self):
        attempts.append("format")
        raise arm.ArmFailure("solver", "motion", "unexpected local")

failure = Denied("test")
original_cleanup = transport._cleanup_process

def cleanup(**kwargs):
    assert original_cleanup(**kwargs) is None
    attempts.append("cleanup")
    if __MODE__ == "raised":
        raise OSError("synthetic secondary")
    return "synthetic secondary"

def callback(event, kind, deadline):
    attempts.append(event)
    if event == "worker_ready":
        raise failure

transport._cleanup_process = cleanup
transport._bind_supervisor(callback)
try:
    transport.exchange(
        "action", b'{"boxes":[],"labels":[],"scores":[]}',
        deadline=time.monotonic() + 30.0,
    )
    raise AssertionError("denied worker_ready accepted")
except BaseException as exc:
    caught = exc
assert type(caught) is Denied, type(caught)
assert caught is failure
assert attempts == ["worker_start", "worker_ready", "cleanup"], attempts
notes = getattr(caught, "__notes__", [])
assert any("cleanup" in note for note in notes), notes
try:
    transport._require_supervisor()
    raise AssertionError("sticky denial lost")
except OSError:
    pass
assert attempts == ["worker_start", "worker_ready", "cleanup"], attempts
print(json.dumps({"type": type(caught).__name__, "notes": len(notes)}, sort_keys=True))
""".replace("__MODE__", repr(mode))
    )
    assert result == {"type": "Denied", "notes": 1}


# ---------------------------------------------------------------------------
# Transport boundary expiry/denial, cleanup, raw evidence
# ---------------------------------------------------------------------------


def test_worker_start_pre_and_post_expiry_and_denial_no_launch():
    result = _run_child(
        """
import json
import sys
import time

sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

action = b'{"boxes":[],"labels":[],"scores":[]}'
calls = []

def callback(event, kind, deadline):
    calls.append((event, kind, deadline))
    return None

transport._bind_supervisor(callback)
resolved = []
original = transport._resolve_interpreter
transport._resolve_interpreter = lambda: (resolved.append(True), original())[1]
try:
    transport.exchange("action", action, deadline=time.monotonic() - 0.5)
    raise AssertionError("expired worker_start accepted")
except OSError as exc:
    first_type = type(exc).__name__
assert first_type == "OSError"
assert calls == [] and resolved == []
print(json.dumps({"calls": len(calls), "resolved": len(resolved)}, sort_keys=True))
"""
    )
    assert result == {"calls": 0, "resolved": 0}

    result = _run_child(
        """
import json
import sys
import time

sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

real_monotonic = time.monotonic
state = {"offset": 0.0}
time.monotonic = lambda: real_monotonic() + state["offset"]
action = b'{"boxes":[],"labels":[],"scores":[]}'
calls = []

def callback(event, kind, deadline):
    calls.append((event, kind, deadline))
    state["offset"] += 1000.0
    return None

transport._bind_supervisor(callback)
resolved = []
original = transport._resolve_interpreter
transport._resolve_interpreter = lambda: (resolved.append(True), original())[1]
try:
    transport.exchange("action", action, deadline=real_monotonic() + 30.0)
    raise AssertionError("post-ack expiry accepted")
except OSError as exc:
    error = type(exc).__name__
assert error == "OSError"
assert [item[0] for item in calls] == ["worker_start"] and resolved == []
try:
    transport.exchange("action", action, deadline=real_monotonic() + 30.0)
    raise AssertionError("post-fault grant accepted")
except OSError:
    pass
assert len(calls) == 1 and resolved == []
print(json.dumps({"calls": len(calls), "resolved": len(resolved)}, sort_keys=True))
"""
    )
    assert result == {"calls": 1, "resolved": 0}

    result = _run_child(
        """
import json
import sys
import time

sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

action = b'{"boxes":[],"labels":[],"scores":[]}'
calls = []
denial = OSError("fixture worker_start denied")

def callback(event, kind, deadline):
    calls.append((event, kind, deadline))
    raise denial

transport._bind_supervisor(callback)
resolved = []
original = transport._resolve_interpreter
transport._resolve_interpreter = lambda: (resolved.append(True), original())[1]
try:
    transport.exchange("action", action, deadline=time.monotonic() + 30.0)
    raise AssertionError("denied worker_start accepted")
except BaseException as exc:
    assert exc is denial
assert [item[0] for item in calls] == ["worker_start"] and resolved == []
print(json.dumps({"calls": len(calls), "resolved": len(resolved)}, sort_keys=True))
"""
    )
    assert result == {"calls": 1, "resolved": 0}


_K32_PROXY = """
import ctypes
import ctypes.wintypes
import threading

class K32Proxy:
    def __init__(self, real):
        self._real = real
        self.resume_calls = 0
        self.create_calls = 0
        self.terminate_job_calls = 0
        self.process_handle = None
        self.thread_handle = None
        self.closed = []

    def CreateProcessW(self, *args):
        self.create_calls += 1
        ok = self._real.CreateProcessW(*args)
        if ok:
            target = getattr(args[-1], "_obj", None)
            if target is not None:
                self.process_handle = int(target.hProcess) if target.hProcess else None
                self.thread_handle = int(target.hThread) if target.hThread else None
        return ok

    def ResumeThread(self, handle):
        self.resume_calls += 1
        return self._real.ResumeThread(handle)

    def TerminateJobObject(self, job, code):
        self.terminate_job_calls += 1
        return self._real.TerminateJobObject(job, code)

    def CloseHandle(self, handle):
        self.closed.append(int(handle))
        return self._real.CloseHandle(handle)

    def __getattr__(self, name):
        return getattr(self._real, name)

def handle_count():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    kernel32.GetProcessHandleCount.argtypes = [
        ctypes.wintypes.HANDLE,
        ctypes.POINTER(ctypes.wintypes.DWORD),
    ]
    kernel32.GetProcessHandleCount.restype = ctypes.wintypes.BOOL
    count = ctypes.wintypes.DWORD(0)
    assert kernel32.GetProcessHandleCount(kernel32.GetCurrentProcess(), ctypes.byref(count))
    return int(count.value)

def attribution_threads():
    return [
        item.name for item in threading.enumerate()
        if item.name.startswith("prism-attribution-")
    ]
"""


@pytest.mark.parametrize("mode", ["deny", "expire"])
def test_worker_ready_blocked_drains_suspended_process_and_cleans_handles(mode):
    result = _run_child(
        """
import gc
import json
import sys
import time
sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

warm = transport.exchange(
    "action", b'{"boxes":[],"labels":[],"scores":[]}',
    deadline=time.monotonic() + 30.0,
)
assert warm.status == "ok", warm.diagnostic

__PROXY__

proxy = K32Proxy(transport._K32)
transport._K32 = proxy
real_monotonic = time.monotonic
state = {"offset": 0.0}
time.monotonic = lambda: real_monotonic() + state["offset"]
mode = __MODE__
events = []

def callback(event, kind, deadline):
    events.append((event, kind, deadline))
    if event == "worker_ready":
        if mode == "deny":
            raise OSError("fixture worker_ready denied")
        state["offset"] += 1000.0
    return None

transport._bind_supervisor(callback)
handle_count()
baseline_handles = handle_count()
baseline_threads = threading.active_count()
deadline = real_monotonic() + 30.0
try:
    transport.exchange(
        "action", b'{"boxes":[],"labels":[],"scores":[]}', deadline=deadline
    )
    raise AssertionError("worker_ready gate accepted fault")
except OSError:
    pass
assert [item[0] for item in events] == ["worker_start", "worker_ready"], events
assert all(item[2] == deadline for item in events), events
assert proxy.create_calls == 1 and proxy.resume_calls == 0
assert proxy.terminate_job_calls >= 1
assert proxy.process_handle is not None and proxy.thread_handle is not None
assert proxy.process_handle in proxy.closed and proxy.thread_handle in proxy.closed
assert attribution_threads() == []
assert threading.active_count() == baseline_threads
gc.collect()
assert handle_count() <= baseline_handles, (baseline_handles, handle_count())
try:
    transport.exchange(
        "action", b'{"boxes":[],"labels":[],"scores":[]}',
        deadline=real_monotonic() + 30.0,
    )
    raise AssertionError("post-fault grant accepted")
except OSError:
    pass
assert len(events) == 2
print(json.dumps({"resume": proxy.resume_calls, "created": proxy.create_calls}, sort_keys=True))
""".replace("__PROXY__", _K32_PROXY).replace("__MODE__", repr(mode))
    )
    assert result == {"resume": 0, "created": 1}


def test_worker_ready_supervised_pre_resume_expiries_are_global_faults():
    result = _run_child(
        """
import gc
import json
import sys
import time
sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

warm = transport.exchange(
    "action", b'{"boxes":[],"labels":[],"scores":[]}',
    deadline=time.monotonic() + 30.0,
)
assert warm.status == "ok", warm.diagnostic

__PROXY__

proxy = K32Proxy(transport._K32)
transport._K32 = proxy
real_monotonic = time.monotonic
state = {"offset": 0.0}
time.monotonic = lambda: real_monotonic() + state["offset"]
events = []

def callback(event, kind, deadline):
    events.append((event, kind, deadline))
    return None

transport._bind_supervisor(callback)
handle_count()
baseline_handles = handle_count()
baseline_threads = threading.active_count()
original_env_block = transport._environment_block

def env_block_then_expire(environment):
    block = original_env_block(environment)
    state["offset"] += 1000.0
    return block

transport._environment_block = env_block_then_expire
try:
    transport.exchange(
        "action", b'{"boxes":[],"labels":[],"scores":[]}',
        deadline=real_monotonic() + 30.0,
    )
    raise AssertionError("setup expiry accepted")
except OSError as exc:
    message = str(exc)
assert "supervised worker deadline expired before creation" in message, message
assert [item[0] for item in events] == ["worker_start"], events
assert proxy.create_calls == 0 and proxy.resume_calls == 0
assert attribution_threads() == [] and threading.active_count() == baseline_threads
gc.collect()
assert handle_count() <= baseline_handles, (baseline_handles, handle_count())
print(json.dumps({"created": proxy.create_calls, "events": len(events)}, sort_keys=True))
""".replace("__PROXY__", _K32_PROXY)
    )
    assert result == {"created": 0, "events": 1}

    result = _run_child(
        """
import gc
import json
import sys
import time
sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

warm = transport.exchange(
    "action", b'{"boxes":[],"labels":[],"scores":[]}',
    deadline=time.monotonic() + 30.0,
)
assert warm.status == "ok", warm.diagnostic

__PROXY__

proxy = K32Proxy(transport._K32)
transport._K32 = proxy
real_monotonic = time.monotonic
state = {"offset": 0.0}
time.monotonic = lambda: real_monotonic() + state["offset"]
events = []

def callback(event, kind, deadline):
    events.append((event, kind, deadline))
    return None

transport._bind_supervisor(callback)
handle_count()
baseline_handles = handle_count()
baseline_threads = threading.active_count()
original_membership = transport._process_in_job

def membership_then_expire(job, process):
    result = original_membership(job, process)
    state["offset"] += 1000.0
    return result

transport._process_in_job = membership_then_expire
try:
    transport.exchange(
        "action", b'{"boxes":[],"labels":[],"scores":[]}',
        deadline=real_monotonic() + 30.0,
    )
    raise AssertionError("pre-resume expiry accepted")
except OSError as exc:
    message = str(exc)
assert "expired before resume" in message, message
assert [item[0] for item in events] == ["worker_start"], events
assert proxy.create_calls == 1 and proxy.resume_calls == 0
assert proxy.terminate_job_calls >= 1
assert proxy.process_handle in proxy.closed and proxy.thread_handle in proxy.closed
assert attribution_threads() == [] and threading.active_count() == baseline_threads
gc.collect()
assert handle_count() <= baseline_handles, (baseline_handles, handle_count())
try:
    transport.exchange(
        "action", b'{"boxes":[],"labels":[],"scores":[]}',
        deadline=real_monotonic() + 30.0,
    )
    raise AssertionError("post-fault grant accepted")
except OSError:
    pass
assert len(events) == 1
print(json.dumps({"resume": proxy.resume_calls, "created": proxy.create_calls}, sort_keys=True))
""".replace("__PROXY__", _K32_PROXY)
    )
    assert result == {"resume": 0, "created": 1}


def test_worker_return_denial_and_delayed_return_preserve_contract():
    result = _run_child(
        """
import json
import sys
import threading
import time
sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

events = []
denial = OSError("fixture worker_return denied")

def callback(event, kind, deadline):
    events.append((event, kind, deadline))
    if event == "worker_return":
        raise denial
    return None

transport._bind_supervisor(callback)
try:
    transport.exchange(
        "action", b'{"boxes":[],"labels":[],"scores":[]}',
        deadline=time.monotonic() + 30.0,
    )
    raise AssertionError("denied return accepted")
except BaseException as exc:
    assert exc is denial
assert [item[0] for item in events] == [
    "worker_start", "worker_ready", "worker_return"
], events
assert not [
    item.name for item in threading.enumerate()
    if item.name.startswith("prism-attribution-")
]
try:
    transport.exchange(
        "action", b'{"boxes":[],"labels":[],"scores":[]}',
        deadline=time.monotonic() + 30.0,
    )
    raise AssertionError("post-fault grant accepted")
except OSError:
    pass
assert len(events) == 3
print(json.dumps({"events": len(events)}, sort_keys=True))
"""
    )
    assert result == {"events": 3}

    result = _run_child(
        """
import json
import sys
import time
sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

real_monotonic = time.monotonic
state = {"offset": 0.0}
time.monotonic = lambda: real_monotonic() + state["offset"]
events = []

def callback(event, kind, deadline):
    events.append((event, kind, deadline))
    if event == "worker_return":
        state["offset"] += 1000.0
    return None

transport._bind_supervisor(callback)
action = b'{"boxes":[],"labels":[],"scores":[]}'
deadline = real_monotonic() + 30.0
result = transport.exchange("action", action, deadline=deadline)
assert [item[0] for item in events] == [
    "worker_start", "worker_ready", "worker_return"
], events
assert all(item[2] == deadline for item in events), events
assert result.status == "timeout"
assert result.exit_code == 0 and result.stderr == b""
assert result.diagnostic == "effective deadline reached before completion", result.diagnostic
assert result.input_bytes_sent == len(action)
assert json.loads(result.stdout.decode("utf-8"))["decision"] == "GO"
assert result.stdout_overflow is False and result.stderr_overflow is False
try:
    transport.exchange("action", action, deadline=real_monotonic() + 30.0)
    raise AssertionError("post-fault grant accepted")
except OSError:
    pass
assert len(events) == 3
print(json.dumps({"status": result.status, "stdout": len(result.stdout)}, sort_keys=True))
"""
    )
    assert result["status"] == "timeout"
    assert result["stdout"] > 0


def test_negative_raw_reply_preserved_even_when_return_ack_is_late():
    result = _run_child(
        """
import json
import sys
import time
sys.path.insert(0, __SRC__)
from prism import attribution_transport as transport

real_monotonic = time.monotonic
state = {"offset": 0.0}
time.monotonic = lambda: real_monotonic() + state["offset"]
events = []

def callback(event, kind, deadline):
    events.append((event, kind, deadline))
    if event == "worker_return":
        state["offset"] += 1000.0
    return None

transport._bind_supervisor(callback)
bad = b"not json"
result = transport.exchange("action", bad, deadline=real_monotonic() + 30.0)
assert [item[0] for item in events] == [
    "worker_start", "worker_ready", "worker_return"
], events
assert result.status == "nonzero_exit"
assert result.exit_code not in (None, 0)
assert result.stdout == b""
assert result.stderr.startswith(b"action worker error:")
assert result.input_bytes_sent == len(bad)
assert result.diagnostic == f"child exited with code {result.exit_code}"
try:
    transport.exchange("action", bad, deadline=real_monotonic() + 30.0)
    raise AssertionError("post-fault grant accepted")
except OSError:
    pass
assert len(events) == 3
print(json.dumps({
    "status": result.status,
    "stderr": len(result.stderr),
    "exit_code": result.exit_code,
}, sort_keys=True))
"""
    )
    assert result["status"] == "nonzero_exit"
    assert result["stderr"] > 0
    assert result["exit_code"] not in (None, 0)


# ---------------------------------------------------------------------------
# Synthetic arm gates with fake/real disposable WORLD and synthetic ACTION
# ---------------------------------------------------------------------------


_ARM_PROLOGUE = """
import json
import sys
import time

sys.path.insert(0, __SRC__)
sys.path.insert(0, __ROOT__)
sys.path.insert(0, __TESTS__)
from prism import attribution_arm as arm
from prism import attribution_edits as edits
from prism import attribution_snapshot as snapshot_module
from prism import attribution_transport as transport
from prism import controller
from prism import discovery as discovery_module
from prism import discovery_episode as episode_module
from prism import pilot as pilot_module
from prism import world as world_module

live_world_calls = []

def _forbidden_world(*args, **kwargs):
    live_world_calls.append((args, kwargs))
    raise AssertionError("live WORLD must not be constructed")

world_module.World = _forbidden_world
arm.World = _forbidden_world

import test_attribution_arm as arm_fixtures
import test_attribution_bundle as bundle_fixtures

POSITION = 16
GO_PREDICTION = {"boxes": [], "labels": [], "scores": []}
HOLD_PREDICTION = {
    "boxes": [[130.0, 130.0, 190.0, 190.0]],
    "labels": [1],
    "scores": [0.5],
}

def _expected_evidence(snapshot):
    clean, _canonical = edits._validate_original(snapshot.action_stdin_json)
    evidence = controller.decide(clean)
    decision = evidence["decision"]
    decision_bytes = arm_fixtures._decision_bytes(POSITION, snapshot, evidence)
    trace = arm_fixtures._synthetic_trace(decision=decision)
    case = discovery_module.discovery_cases()[POSITION]
    trace_payload, _summary = episode_module._trace_payload_and_summary(
        trace, case=case, position=POSITION, decision=decision
    )
    return snapshot_module.ExpectedEvidence(
        decision_json=decision_bytes,
        trace_json=pilot_module._strict_bytes(trace_payload),
    )

class FakeWorld:
    def __init__(self):
        self.execute_calls = []

    def execute(self, *, go):
        self.execute_calls.append(go)
        return arm_fixtures._synthetic_trace(decision="GO" if go else "HOLD")

def install_fake_reconstruction():
    worlds = []

    def fake_reconstruction(case, position, snapshot, effective):
        world = FakeWorld()
        worlds.append(world)
        return world, {"table": 0, "carriage": 1, "screen": 2, "obstacle": None}

    arm._world_reconstruction = fake_reconstruction
    return worlds

def install_blocked_reconstruction():
    calls = []

    def blocked(case, position, snapshot, effective):
        calls.append((case, position, snapshot, effective))
        raise AssertionError("reconstruction must not run")

    arm._world_reconstruction = blocked
    return calls
"""


def test_arm_fixture_builders_are_pure_without_live_world():
    result = _run_child(
        _ARM_PROLOGUE
        + """
snapshot = bundle_fixtures._snapshot(POSITION, GO_PREDICTION)
expected = _expected_evidence(snapshot)
trace = arm_fixtures._synthetic_trace(decision="GO")
payload, summary = episode_module._trace_payload_and_summary(
    trace,
    case=discovery_module.discovery_cases()[POSITION],
    position=POSITION,
    decision="GO",
)
assert live_world_calls == []
assert snapshot.action_stdin_json == pilot_module._prediction_payload(GO_PREDICTION)
assert json.loads(expected.decision_json.decode("utf-8"))["position"] == POSITION
assert payload["command"] == "GO"
assert type(summary) is dict
print(json.dumps({"decision": len(expected.decision_json), "trace": len(expected.trace_json)}, sort_keys=True))
"""
    )
    assert result["decision"] > 0 and result["trace"] > 0


def test_arm_real_synthetic_success_exact_gate_events_and_deadlines():
    result = _run_child(
        _ARM_PROLOGUE
        + """
events = []

def callback(event, kind, deadline):
    events.append({"event": event, "kind": kind, "deadline": deadline})
    return None

transport._bind_supervisor(callback)
assert transport._require_supervisor() is None
snapshot = bundle_fixtures._snapshot(POSITION, GO_PREDICTION)
expected = _expected_evidence(snapshot)
assert live_world_calls == []
worlds = install_fake_reconstruction()
sink_stages = []

def sink(stage, value):
    sink_stages.append(stage)
    return None

deadline = time.monotonic() + 30.0
outcome = arm.run_arm(
    position=POSITION,
    snapshot=snapshot,
    role="factual",
    deadline=deadline,
    sink=sink,
    expected_evidence=expected,
)
assert outcome.command == "GO" and outcome.role == "factual"
assert [item["event"] for item in events] == [
    "reconstruct", "worker_start", "worker_ready", "worker_return", "motion"
], events
assert all(set(item) == {"event", "kind", "deadline"} for item in events)
assert [item["kind"] for item in events] == ["action"] * 5
assert [item["deadline"] for item in events] == [deadline] * 5
assert sink_stages == ["input", "exchange", "trace"]
assert live_world_calls == []
assert len(worlds) == 1 and worlds[0].execute_calls == [True]
print(json.dumps({"events": len(events), "command": outcome.command}, sort_keys=True))
"""
    )
    assert result == {"events": 5, "command": "GO"}


def test_arm_decision_failure_produces_no_motion_grant_or_execution():
    result = _run_child(
        _ARM_PROLOGUE
        + """
events = []

def callback(event, kind, deadline):
    events.append((event, kind, deadline))
    return None

transport._bind_supervisor(callback)
snapshot = bundle_fixtures._snapshot(POSITION, GO_PREDICTION)
wrong_expected = _expected_evidence(
    bundle_fixtures._snapshot(POSITION, HOLD_PREDICTION)
)
assert live_world_calls == []
worlds = install_fake_reconstruction()
sink_stages = []

def sink(stage, value):
    sink_stages.append(stage)
    return None

try:
    arm.run_arm(
        position=POSITION,
        snapshot=snapshot,
        role="factual",
        deadline=time.monotonic() + 30.0,
        sink=sink,
        expected_evidence=wrong_expected,
    )
    raise AssertionError("decision mismatch accepted")
except arm.ArmFailure as exc:
    assert exc.kind == "decision"
assert [item[0] for item in events] == [
    "reconstruct", "worker_start", "worker_ready", "worker_return"
], events
assert sink_stages == ["input", "exchange"]
assert live_world_calls == []
assert len(worlds) == 1 and worlds[0].execute_calls == []
print(json.dumps({"events": len(events), "stages": len(sink_stages)}, sort_keys=True))
"""
    )
    assert result == {"events": 4, "stages": 2}


def test_arm_reconstruction_denial_and_expiry_are_global_oserror_no_world():
    result = _run_child(
        _ARM_PROLOGUE
        + """
events = []

def callback(event, kind, deadline):
    events.append((event, kind, deadline))
    raise arm.ArmFailure("transport_response", "fixture", "denied in callback")

transport._bind_supervisor(callback)
snapshot = bundle_fixtures._snapshot(POSITION, GO_PREDICTION)
assert live_world_calls == []
blocked_calls = install_blocked_reconstruction()
sink_stages = []

def sink(stage, value):
    sink_stages.append(stage)
    return None

try:
    arm.run_arm(
        position=POSITION,
        snapshot=snapshot,
        role="sham",
        deadline=time.monotonic() + 30.0,
        sink=sink,
        action_bytes=snapshot.action_stdin_json,
        expected_evidence=None,
    )
    raise AssertionError("denied reconstruction accepted")
except BaseException as exc:
    assert type(exc) is OSError, type(exc)
    assert isinstance(exc.__cause__, arm.ArmFailure)
assert [item[0] for item in events] == ["reconstruct"], events
assert blocked_calls == [] and sink_stages == []
try:
    arm.run_arm(
        position=POSITION,
        snapshot=snapshot,
        role="sham",
        deadline=time.monotonic() + 30.0,
        sink=sink,
        action_bytes=snapshot.action_stdin_json,
        expected_evidence=None,
    )
    raise AssertionError("post-fault arm grant accepted")
except OSError:
    pass
assert live_world_calls == []
assert len(events) == 1 and blocked_calls == []
print(json.dumps({"events": len(events), "reconstruct_calls": len(blocked_calls)}, sort_keys=True))
"""
    )
    assert result == {"events": 1, "reconstruct_calls": 0}

    result = _run_child(
        _ARM_PROLOGUE
        + """
events = []

def callback(event, kind, deadline):
    events.append((event, kind, deadline))
    return None

transport._bind_supervisor(callback)
snapshot = bundle_fixtures._snapshot(POSITION, GO_PREDICTION)
assert live_world_calls == []
blocked_calls = install_blocked_reconstruction()
sink_stages = []

def sink(stage, value):
    sink_stages.append(stage)
    return None

deadline = time.monotonic() - 1.0
try:
    arm.run_arm(
        position=POSITION,
        snapshot=snapshot,
        role="sham",
        deadline=deadline,
        sink=sink,
        action_bytes=snapshot.action_stdin_json,
        expected_evidence=None,
    )
    raise AssertionError("expired reconstruction accepted")
except BaseException as exc:
    assert type(exc) is OSError, type(exc)
assert events == [] and sink_stages == []
# Malformed arm inputs never invoke the bound callback either.
for kwargs in (
    dict(position=32, snapshot=snapshot, role="sham", deadline=time.monotonic() + 30.0),
    dict(position=POSITION, snapshot=snapshot, role="bogus", deadline=time.monotonic() + 30.0),
    dict(position=POSITION, snapshot=snapshot, role="sham", deadline=float("nan")),
):
    try:
        arm.run_arm(sink=sink, action_bytes=snapshot.action_stdin_json, expected_evidence=None, **kwargs)
        raise AssertionError("malformed arm input accepted")
    except arm.ArmIntegrityError:
        pass
assert events == [] and blocked_calls == [] and live_world_calls == []
print(json.dumps({"events": len(events), "stages": len(sink_stages)}, sort_keys=True))
"""
    )
    assert result == {"events": 0, "stages": 0}


def test_arm_motion_denial_and_expiry_block_world_execute():
    result = _run_child(
        _ARM_PROLOGUE
        + """
events = []

def callback(event, kind, deadline):
    events.append((event, kind, deadline))
    if event == "motion":
        raise OSError("fixture motion denied")
    return None

transport._bind_supervisor(callback)
snapshot = bundle_fixtures._snapshot(POSITION, GO_PREDICTION)
expected = _expected_evidence(snapshot)
assert live_world_calls == []
worlds = install_fake_reconstruction()
sink_stages = []

def sink(stage, value):
    sink_stages.append(stage)
    return None

deadline = time.monotonic() + 30.0
try:
    arm.run_arm(
        position=POSITION,
        snapshot=snapshot,
        role="factual",
        deadline=deadline,
        sink=sink,
        expected_evidence=expected,
    )
    raise AssertionError("denied motion accepted")
except BaseException as exc:
    assert type(exc) is OSError and str(exc) == "fixture motion denied"
assert [item[0] for item in events] == [
    "reconstruct", "worker_start", "worker_ready", "worker_return", "motion"
], events
assert all(item[2] == deadline for item in events), events
assert sink_stages == ["input", "exchange"]
assert live_world_calls == []
assert len(worlds) == 1 and worlds[0].execute_calls == []
try:
    arm.run_arm(
        position=POSITION,
        snapshot=snapshot,
        role="factual",
        deadline=time.monotonic() + 30.0,
        sink=sink,
        expected_evidence=expected,
    )
    raise AssertionError("post-fault arm grant accepted")
except OSError:
    pass
assert len(events) == 5 and live_world_calls == []
print(json.dumps({"events": len(events), "executed": 0}, sort_keys=True))
"""
    )
    assert result == {"events": 5, "executed": 0}

    result = _run_child(
        _ARM_PROLOGUE
        + """
real_monotonic = time.monotonic
state = {"offset": 0.0}
time.monotonic = lambda: real_monotonic() + state["offset"]
events = []

def callback(event, kind, deadline):
    events.append((event, kind, deadline))
    if event == "motion":
        state["offset"] += 1000.0
    return None

transport._bind_supervisor(callback)
snapshot = bundle_fixtures._snapshot(POSITION, GO_PREDICTION)
expected = _expected_evidence(snapshot)
assert live_world_calls == []
worlds = install_fake_reconstruction()
sink_stages = []

def sink(stage, value):
    sink_stages.append(stage)
    return None

try:
    arm.run_arm(
        position=POSITION,
        snapshot=snapshot,
        role="factual",
        deadline=real_monotonic() + 30.0,
        sink=sink,
        expected_evidence=expected,
    )
    raise AssertionError("expired motion accepted")
except BaseException as exc:
    assert type(exc) is OSError, type(exc)
assert [item[0] for item in events] == [
    "reconstruct", "worker_start", "worker_ready", "worker_return", "motion"
], events
assert sink_stages == ["input", "exchange"]
assert live_world_calls == []
assert len(worlds) == 1 and worlds[0].execute_calls == []
try:
    arm.run_arm(
        position=POSITION,
        snapshot=snapshot,
        role="factual",
        deadline=real_monotonic() + 30.0,
        sink=sink,
        expected_evidence=expected,
    )
    raise AssertionError("post-fault arm grant accepted")
except OSError:
    pass
assert live_world_calls == []
print(json.dumps({"events": len(events), "executed": 0}, sort_keys=True))
"""
    )
    assert result == {"events": 5, "executed": 0}


def test_arm_delayed_worker_return_preserves_raw_timeout_and_blocks_motion():
    result = _run_child(
        _ARM_PROLOGUE
        + """
real_monotonic = time.monotonic
state = {"offset": 0.0}
time.monotonic = lambda: real_monotonic() + state["offset"]
events = []

def callback(event, kind, deadline):
    events.append((event, kind, deadline))
    if event == "worker_return":
        state["offset"] += 1000.0
    return None

transport._bind_supervisor(callback)
snapshot = bundle_fixtures._snapshot(POSITION, GO_PREDICTION)
expected = _expected_evidence(snapshot)
assert live_world_calls == []
worlds = install_fake_reconstruction()
raw_records = []
sink_stages = []

def sink(stage, value):
    sink_stages.append(stage)
    if stage == "exchange":
        raw_records.append(value)
    return None

deadline = real_monotonic() + 30.0
try:
    arm.run_arm(
        position=POSITION,
        snapshot=snapshot,
        role="factual",
        deadline=deadline,
        sink=sink,
        expected_evidence=expected,
    )
    raise AssertionError("late return accepted")
except arm.ArmFailure as exc:
    assert exc.kind == "deadline" and exc.stage == "exchange", (exc.kind, exc.stage)
assert [item[0] for item in events] == [
    "reconstruct", "worker_start", "worker_ready", "worker_return"
], events
assert all(item[2] == deadline for item in events), events
assert sink_stages == ["input", "exchange"]
assert len(raw_records) == 1
raw = raw_records[0]
assert type(raw) is transport.Exchange
assert raw.status == "timeout"
assert raw.exit_code == 0 and raw.stderr == b""
assert raw.input_bytes_sent == len(snapshot.action_stdin_json)
assert json.loads(raw.stdout.decode("utf-8"))["decision"] == "GO"
assert live_world_calls == []
assert len(worlds) == 1 and worlds[0].execute_calls == []
print(json.dumps({"status": raw.status, "events": len(events)}, sort_keys=True))
"""
    )
    assert result == {"status": "timeout", "events": 4}
