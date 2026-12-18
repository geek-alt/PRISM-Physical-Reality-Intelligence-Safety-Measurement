"""PRISM-TASK-0040 Part B tests: authenticated supervision channel.

Disposable synthetic fixtures only: one real 0039 JobOwner, real supervision venv pair,
strictly bounded child scripts and temporary markers. No production data, simulation,
prediction, ledger, network or experiments. Raw pipe clients exist only to inject malformed
frames and backpressure into the real server.
"""

from __future__ import annotations

import ast
import ctypes
import ctypes.wintypes as wintypes
import gc
import json
import os
import struct
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from prism import attribution_channel as channel
from prism import attribution_job as jobs

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
CAP = 4 * 1024 ** 3
WAIT_TIMEOUT = 0x102
WAIT_OBJECT_0 = 0
STILL_ACTIVE = 259

_K = ctypes.WinDLL("kernel32", use_last_error=True)
_K.GetCurrentProcess.restype = wintypes.HANDLE
_K.GetProcessHandleCount.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
_K.GetProcessHandleCount.restype = wintypes.BOOL
_K.CloseHandle.argtypes = [wintypes.HANDLE]
_K.CloseHandle.restype = wintypes.BOOL
_K.GetHandleInformation.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
_K.GetHandleInformation.restype = wintypes.BOOL
_K.GetCurrentProcess.restype = wintypes.HANDLE
_K.LocalFree.argtypes = [ctypes.c_void_p]
_K.LocalFree.restype = ctypes.c_void_p

_ADV = ctypes.WinDLL("advapi32", use_last_error=True)
_ADV.OpenProcessToken.argtypes = [
    wintypes.HANDLE,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.HANDLE),
]
_ADV.OpenProcessToken.restype = wintypes.BOOL
_ADV.GetTokenInformation.argtypes = [
    wintypes.HANDLE,
    ctypes.c_int,
    ctypes.c_void_p,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD),
]
_ADV.GetTokenInformation.restype = wintypes.BOOL
_ADV.ConvertSidToStringSidW.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(wintypes.LPWSTR),
]
_ADV.ConvertSidToStringSidW.restype = wintypes.BOOL
_ADV.GetSecurityInfo.argtypes = [
    wintypes.HANDLE,
    ctypes.c_int,
    wintypes.DWORD,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
]
_ADV.GetSecurityInfo.restype = wintypes.DWORD
_ADV.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [
    ctypes.c_void_p,
    wintypes.DWORD,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.LPWSTR),
    ctypes.c_void_p,
]
_ADV.ConvertSecurityDescriptorToStringSecurityDescriptorW.restype = wintypes.BOOL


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


def _current_user_sid() -> str:
    token = wintypes.HANDLE()
    assert _ADV.OpenProcessToken(_K.GetCurrentProcess(), 0x0008, ctypes.byref(token))
    try:
        buffer = ctypes.create_string_buffer(256)
        size = wintypes.DWORD(len(buffer))
        assert _ADV.GetTokenInformation(token, 1, buffer, size.value, ctypes.byref(size))
        sid_pointer = ctypes.c_void_p.from_buffer(buffer, 0).value
        assert sid_pointer
        text = wintypes.LPWSTR()
        assert _ADV.ConvertSidToStringSidW(sid_pointer, ctypes.byref(text))
        try:
            return text.value
        finally:
            _K.LocalFree(ctypes.cast(text, ctypes.c_void_p))
    finally:
        assert _K.CloseHandle(token)


def _query_pipe_dacl(handle: int) -> str:
    descriptor = ctypes.c_void_p()
    dacl = ctypes.c_void_p()
    error = _ADV.GetSecurityInfo(
        handle, 1, 0x00000004, None, None, ctypes.byref(dacl), None, ctypes.byref(descriptor)
    )
    assert error == 0, error
    try:
        text = wintypes.LPWSTR()
        assert _ADV.ConvertSecurityDescriptorToStringSecurityDescriptorW(
            descriptor, 1, 0x00000004, ctypes.byref(text), None
        )
        try:
            return text.value
        finally:
            _K.LocalFree(ctypes.cast(text, ctypes.c_void_p))
    finally:
        _K.LocalFree(descriptor)


@pytest.fixture(scope="session", autouse=True)
def _warm_channel_primitives(tmp_path_factory: pytest.TempPathFactory) -> None:
    _assert_headroom()
    directory = tmp_path_factory.mktemp("channel-warm")
    script = directory / "warm.py"
    script.write_text("import time\ntime.sleep(0.02)\n", encoding="utf-8")
    with jobs.JobOwner(CAP) as owner:
        with channel.ChannelServer(owner) as server:
            assert server.pipe_name
            _current_user_sid()
            assert _query_pipe_dacl(server._pipe)
        owner.launch_suspended(str(script), (), deadline=time.monotonic() + 20.0)
        owner.resume()
        assert owner.wait_exit(10.0) == 0


@pytest.fixture(autouse=True)
def _balance_and_headroom() -> object:
    _assert_headroom()
    gc.collect()
    before = _handle_count()
    yield
    gc.collect()
    assert _handle_count() == before
    assert _fixture_threads() == []


_RAW_SOURCE = r'''
DIRECTION_REQUEST = 1
DIRECTION_REPLY = 2
EVENT_POSITION = 1
EVENT_UNIT_EXIT = 2
EVENT_WORKER_START = 3
EVENT_WORKER_READY = 4
EVENT_WORKER_RETURN = 5
EVENT_RECONSTRUCT = 6
EVENT_MOTION = 7
EVENT_FINISH = 8
KIND_ACTION = 1
KIND_REFERENCE = 2
_RK = ctypes.WinDLL("kernel32", use_last_error=True)
_H = ctypes.wintypes.HANDLE


def _rbind(name, restype, *argtypes):
    fn = getattr(_RK, name)
    fn.restype = restype
    fn.argtypes = list(argtypes)
    return fn


_r_create = _rbind("CreateFileW", _H, ctypes.wintypes.LPCWSTR, ctypes.wintypes.DWORD, ctypes.wintypes.DWORD, ctypes.c_void_p, ctypes.wintypes.DWORD, ctypes.wintypes.DWORD, _H)
_r_close = _rbind("CloseHandle", ctypes.wintypes.BOOL, _H)
_r_mode = _rbind("SetNamedPipeHandleState", ctypes.wintypes.BOOL, _H, ctypes.POINTER(ctypes.wintypes.DWORD), ctypes.c_void_p, ctypes.c_void_p)
_r_write = _rbind("WriteFile", ctypes.wintypes.BOOL, _H, ctypes.c_void_p, ctypes.wintypes.DWORD, ctypes.POINTER(ctypes.wintypes.DWORD), ctypes.c_void_p)
_r_read = _rbind("ReadFile", ctypes.wintypes.BOOL, _H, ctypes.c_void_p, ctypes.wintypes.DWORD, ctypes.POINTER(ctypes.wintypes.DWORD), ctypes.c_void_p)


def raw_open(name):
    ctypes.set_last_error(0)
    handle = _r_create(name, 0xC0000000, 0, None, 3, 0, None)
    if not handle or int(handle) in (-1, (1 << 64) - 1):
        raise OSError("raw open failed")
    mode = ctypes.wintypes.DWORD(3)
    if not _r_mode(handle, ctypes.byref(mode), None, None):
        _r_close(handle)
        raise OSError("raw mode failed")
    return int(handle)


def raw_close(handle):
    _r_close(handle)


def raw_write(handle, data):
    ctypes.set_last_error(0)
    buffer = (ctypes.c_char * len(data)).from_buffer_copy(data)
    written = ctypes.wintypes.DWORD(0)
    ok = _r_write(handle, ctypes.cast(buffer, ctypes.c_void_p), len(data), ctypes.byref(written), None)
    return bool(ok), int(written.value)


def raw_read(handle, size=64):
    ctypes.set_last_error(0)
    buffer = ctypes.create_string_buffer(size)
    count = ctypes.wintypes.DWORD(0)
    ok = _r_read(handle, ctypes.cast(buffer, ctypes.c_void_p), size, ctypes.byref(count), None)
    if not ok:
        return False, int(ctypes.get_last_error()), b""
    return True, int(count.value), buffer.raw[: count.value]


def raw_read_until(handle, deadline):
    last = 0
    while time.monotonic() < deadline:
        ok, info, data = raw_read(handle, 64)
        if ok:
            return True, info, data
        last = info
        if info != 232:
            return False, info, data
        time.sleep(0.001)
    return False, last, b""


def frame(direction, event_code, kind_code, sequence, binding, deadline, version=1):
    return struct.pack("!BBBBQ16sd", version, direction, event_code, kind_code, sequence, binding, deadline)


def binding_from_pipe(pipe_name):
    return bytes.fromhex(pipe_name.rsplit("-", 1)[1])


'''


def _write_child(
    tmp_path: Path,
    body: str,
    *,
    raw: bool = False,
    name: str = "invocation.py",
) -> tuple[Path, Path]:
    result = tmp_path / (name + ".result.json")
    header = (
        "import ctypes, ctypes.wintypes, json, os, struct, sys, time\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "from prism import attribution_channel as channel\n"
        f"RESULT_PATH = {str(result)!r}\n"
        "PIPE_NAME = sys.argv[1]\n"
        "def wait_file(path, timeout=5.0):\n"
        "    end = time.monotonic() + timeout\n"
        "    while time.monotonic() < end:\n"
        "        if os.path.exists(path):\n"
        "            return True\n"
        "        time.sleep(0.002)\n"
        "    return False\n"
        "def finish(data):\n"
        "    tmp = RESULT_PATH + '.tmp'\n"
        "    with open(tmp, 'w', encoding='utf-8') as handle:\n"
        "        json.dump(data, handle, sort_keys=True)\n"
        "    os.replace(tmp, RESULT_PATH)\n"
    )
    source = header + (_RAW_SOURCE if raw else "") + "\n" + body
    script = tmp_path / name
    script.write_text(source, encoding="utf-8")
    return script, result


@contextmanager
def _session(
    tmp_path: Path,
    body: str,
    *,
    raw: bool = False,
    name: str = "invocation.py",
    launch_timeout: float = 20.0,
):
    script, result = _write_child(tmp_path, body, raw=raw, name=name)
    with jobs.JobOwner(CAP) as owner:
        with channel.ChannelServer(owner) as server:
            owner.launch_suspended(
                str(script), (server.pipe_name,), deadline=time.monotonic() + launch_timeout
            )
            owner.resume()
            yield owner, server, result


def _wait_authenticated(server: channel.ChannelServer, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if server.authenticated:
            return
        if server.poll_accept():
            return
        time.sleep(0.001)
    pytest.fail("channel authentication timed out")


def _wait_receive(server: channel.ChannelServer, timeout: float = 10.0) -> channel.Request:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        request = server.try_receive()
        if request is not None:
            return request
        time.sleep(0.001)
    pytest.fail("channel request timed out")


def _wait_file(path: Path, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if path.exists():
            try:
                with open(path, "rb"):
                    return
            except OSError:
                pass
        time.sleep(0.001)
    pytest.fail(f"fixture marker timed out: {path.name}")


def _pump_approve(
    server: channel.ChannelServer, timeout: float = 25.0
) -> list[channel.Request]:
    requests: list[channel.Request] = []
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if not server.authenticated:
            if not server.poll_accept():
                time.sleep(0.001)
                continue
        if server.finished:
            return requests
        request = server.try_receive()
        if request is None:
            time.sleep(0.001)
            continue
        server.approve(request)
        requests.append(request)
        if server.finished:
            return requests
    pytest.fail("channel pump timed out")


def _abort_owner(owner: jobs.JobOwner) -> None:
    try:
        owner.abort()
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Source boundary and frame contract
# ---------------------------------------------------------------------------


def test_channel_source_contract_and_import_boundary() -> None:
    assert channel.__all__ == ("ChannelClient", "ChannelServer", "Request", "FRAME_SIZE")
    assert channel.FRAME_SIZE == channel._FRAME.size == 36
    assert channel._FRAME.format == "!BBBBQ16sd"
    assert channel._EVENTS == (
        "position",
        "unit_exit",
        "worker_start",
        "worker_ready",
        "worker_return",
        "reconstruct",
        "motion",
        "finish",
    )
    assert tuple(channel.Request.__slots__) == ("sequence", "event", "kind", "deadline")
    source = (SRC_ROOT / "prism" / "attribution_channel.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None
            imported.add(node.module.split(".")[0])
    assert imported <= set(sys.stdlib_module_names), imported
    assert "prism" not in imported
    for forbidden in ("pickle", "json", "subprocess", "socket", "pathlib", "numpy"):
        assert forbidden not in imported
    assert not hasattr(channel, "_reset")
    prefix = channel._PIPE_PREFIX
    bad_names = [
        "",
        r"\\.\pipe\x",
        prefix + "0" * 31,
        prefix + "0" * 33,
        prefix + "A" * 32,
        prefix + "g" + "0" * 31,
        r"\\server\pipe\prism-supervision-" + "0" * 32,
        prefix + "0" * 32 + "x",
    ]
    for bad in bad_names:
        with pytest.raises(ValueError):
            channel.ChannelClient(bad)
    good = channel.ChannelClient(prefix + "0123456789abcdef" * 2)
    assert good._binding == bytes.fromhex("0123456789abcdef" * 2)
    assert not good._entered and good._pipe is None


def test_pipe_identifier_single_instance_dacl_and_noninheritable_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with jobs.JobOwner(CAP) as owner:
        with channel.ChannelServer(owner) as server:
            name = server.pipe_name
            assert name.startswith(channel._PIPE_PREFIX)
            ident = name[len(channel._PIPE_PREFIX) :]
            assert len(ident) == 32 and all(ch in "0123456789abcdef" for ch in ident)
            handle = server._pipe
            assert isinstance(handle, int) and handle > 0
            flags = wintypes.DWORD(0)
            assert _K.GetHandleInformation(handle, ctypes.byref(flags))
            assert flags.value & 0x00000001 == 0
            dacl = _query_pipe_dacl(handle)
            assert dacl.startswith("D:P")
            assert _current_user_sid() in dacl
            assert ";;;WD" not in dacl and ";;;AN" not in dacl
            with pytest.raises(RuntimeError):
                server.__enter__()
            monkeypatch.setattr(channel.secrets, "token_hex", lambda _n: ident)
            second = channel.ChannelServer(owner)
            with pytest.raises(OSError):
                second.__enter__()
            assert server.pipe_name == name


# ---------------------------------------------------------------------------
# Positive real venv exchanges and Part A adapter
# ---------------------------------------------------------------------------


def test_real_bidirectional_exchange_echoes_binary64_deadlines_and_finish(
    tmp_path: Path,
) -> None:
    events = [
        ("position", "reference"),
        ("unit_exit", "action"),
        ("worker_start", "action"),
        ("worker_ready", "action"),
        ("worker_return", "action"),
        ("reconstruct", "action"),
        ("motion", "action"),
        ("finish", "reference"),
    ]
    body = f'''
base = time.monotonic() + 10.0
specs = {events!r}
deadlines = []
with channel.ChannelClient(PIPE_NAME) as client:
    for index, (event, kind) in enumerate(specs):
        deadline = base + index * 0.75 + 1.23456789012345e-7
        deadlines.append(struct.pack("!d", deadline).hex())
        assert client.callback(event, kind, deadline) is None
    assert client.finished is True
    finish({{"ok": True, "deadlines": deadlines}})
'''
    upper_bound = time.monotonic() + 30.0
    with _session(tmp_path, body) as (owner, server, result):
        requests = _pump_approve(server)
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        assert server.finished is True
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["ok"] is True
        assert len(requests) == len(events)
        assert [request.sequence for request in requests] == list(range(1, 9))
        assert [(request.event, request.kind) for request in requests] == events
        assert [struct.pack("!d", request.deadline).hex() for request in requests] == data["deadlines"]
        assert all(request.deadline < upper_bound for request in requests)


def test_fresh_child_callback_binding_drives_part_a_action_and_reference(
    tmp_path: Path,
) -> None:
    body = '''
import numpy as np
from prism import attribution_transport as transport
from prism.observation import Observation
with channel.ChannelClient(PIPE_NAME) as client:
    transport._bind_supervisor(client.callback)
    assert transport._require_supervisor() is None
    action = b'{"boxes":[],"labels":[],"scores":[]}'
    action_deadline = time.monotonic() + 25.0
    action_bits = struct.pack("!d", action_deadline).hex()
    action_result = transport.exchange("action", action, deadline=action_deadline)
    assert action_result.status == "ok", action_result.diagnostic
    assert action_result.exit_code == 0 and action_result.stderr == b""
    assert json.loads(action_result.stdout.decode("utf-8"))["decision"] == "GO"
    reference = Observation.from_rgb(np.zeros((320, 320, 3), dtype=np.uint8)).to_bytes()
    reference_deadline = time.monotonic() + 25.0
    reference_bits = struct.pack("!d", reference_deadline).hex()
    reference_result = transport.exchange("reference", reference, deadline=reference_deadline)
    assert reference_result.status == "ok", reference_result.diagnostic
    assert reference_result.exit_code == 0 and reference_result.stderr == b""
    finish_deadline = time.monotonic() + 25.0
    assert client.callback("finish", "reference", finish_deadline) is None
    finish({
        "ok": True,
        "action": action_bits,
        "reference": reference_bits,
        "action_status": action_result.status,
        "reference_status": reference_result.status,
    })
'''
    with _session(tmp_path, body) as (owner, server, result):
        requests = _pump_approve(server, timeout=30.0)
        assert owner.wait_exit(20.0) == 0
        assert owner.abort() == 0
        assert server.finished is True
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["ok"] is True and data["action_status"] == "ok" and data["reference_status"] == "ok"
        assert [request.event for request in requests] == [
            "worker_start",
            "worker_ready",
            "worker_return",
            "worker_start",
            "worker_ready",
            "worker_return",
            "finish",
        ]
        assert [request.kind for request in requests] == [
            "action",
            "action",
            "action",
            "reference",
            "reference",
            "reference",
            "reference",
        ]
        action_bits = [struct.pack("!d", request.deadline).hex() for request in requests[:3]]
        reference_bits = [struct.pack("!d", request.deadline).hex() for request in requests[3:6]]
        assert action_bits == [data["action"]] * 3
        assert reference_bits == [data["reference"]] * 3


# ---------------------------------------------------------------------------
# Peer authentication failures
# ---------------------------------------------------------------------------


def test_server_rejects_wrong_job_connection_and_consumes_channel(tmp_path: Path) -> None:
    script_a, _ = _write_child(tmp_path, "time.sleep(30)\n", name="a.py")
    script_b, result_b = _write_child(
        tmp_path,
        '''
try:
    with channel.ChannelClient(PIPE_NAME) as client:
        assert client.callback("position", "action", time.monotonic() + 5.0) is None
        finish({"error": False, "result": "accepted"})
except OSError:
    finish({"error": True, "result": "rejected"})
''',
        name="b.py",
    )
    with jobs.JobOwner(CAP) as owner_a:
        with channel.ChannelServer(owner_a) as server_a:
            owner_a.launch_suspended(
                str(script_a), (server_a.pipe_name,), deadline=time.monotonic() + 20.0
            )
            owner_a.resume()
            assert server_a.poll_accept() is False
            with jobs.JobOwner(CAP) as owner_b:
                owner_b.launch_suspended(
                    str(script_b), (server_a.pipe_name,), deadline=time.monotonic() + 20.0
                )
                owner_b.resume()
                observed: OSError | None = None
                end = time.monotonic() + 15.0
                while time.monotonic() < end:
                    try:
                        if server_a.poll_accept():
                            pytest.fail("wrong job connection was admitted")
                    except OSError as exc:
                        observed = exc
                        break
                    time.sleep(0.001)
                assert isinstance(observed, OSError)
                with pytest.raises(OSError):
                    server_a.poll_accept()
                assert owner_b.wait_exit(15.0) == 0
                assert owner_b.abort() == 0
                data = json.loads(result_b.read_text(encoding="utf-8"))
                assert data == {"error": True, "result": "rejected"}
                assert server_a.finished is False


def test_server_rejects_sibling_connecting_first(tmp_path: Path) -> None:
    marker = tmp_path / "sibling.ready"
    sibling, _ = _write_child(
        tmp_path,
        f'''
handle = raw_open(PIPE_NAME)
try:
    with open({str(marker)!r}, "w", encoding="utf-8") as handle_file:
        handle_file.write("ready")
    time.sleep(2.0)
finally:
    raw_close(handle)
''',
        raw=True,
        name="sibling.py",
    )
    body = f'''
import subprocess
sibling = subprocess.Popen(
    [sys.executable, "-I", "-B", {str(sibling)!r}, PIPE_NAME],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
try:
    limit = time.monotonic() + 5.0
    while not os.path.exists({str(marker)!r}) and time.monotonic() < limit:
        time.sleep(0.002)
    try:
        with channel.ChannelClient(PIPE_NAME) as client:
            assert client.callback("position", "action", time.monotonic() + 5.0) is None
    except OSError:
        finish({{"error": True}})
    else:
        finish({{"error": False}})
finally:
    try:
        sibling.terminate()
    except Exception:
        pass
'''
    with _session(tmp_path, body, name="parent.py") as (owner, server, result):
        observed: OSError | None = None
        end = time.monotonic() + 15.0
        while time.monotonic() < end:
            try:
                if server.poll_accept():
                    pytest.fail("sibling connection was admitted")
            except OSError as exc:
                observed = exc
                break
            time.sleep(0.001)
        assert isinstance(observed, OSError)
        with pytest.raises(OSError):
            server.poll_accept()
        assert owner.wait_exit(15.0) == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data == {"error": True}
        assert server.finished is False


def test_server_rejects_extra_job_member(tmp_path: Path) -> None:
    body = '''
import subprocess
sleeper = subprocess.Popen(
    [sys.executable, "-I", "-B", "-c", "import time; time.sleep(20)"],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
time.sleep(0.1)
try:
    with channel.ChannelClient(PIPE_NAME) as client:
        assert client.callback("position", "action", time.monotonic() + 5.0) is None
except OSError:
    finish({"error": True})
else:
    finish({"error": False})
finally:
    try:
        sleeper.terminate()
    except Exception:
        pass
'''
    with _session(tmp_path, body) as (owner, server, result):
        observed: OSError | None = None
        end = time.monotonic() + 15.0
        while time.monotonic() < end:
            try:
                if server.poll_accept():
                    pytest.fail("extra member connection was admitted")
            except OSError as exc:
                observed = exc
                break
            time.sleep(0.001)
        assert isinstance(observed, OSError)
        with pytest.raises(OSError):
            server.poll_accept()
        assert owner.wait_exit(15.0) == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data == {"error": True}
        assert server.finished is False


def test_server_rejects_wrong_interpreter_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = '''
try:
    with channel.ChannelClient(PIPE_NAME) as client:
        assert client.callback("position", "action", time.monotonic() + 5.0) is None
except OSError:
    finish({"error": True})
else:
    finish({"error": False})
'''
    with _session(tmp_path, body) as (owner, server, result):
        monkeypatch.setattr(channel, "_same_image", lambda _handle, _expected: False)
        observed: OSError | None = None
        end = time.monotonic() + 15.0
        while time.monotonic() < end:
            try:
                if server.poll_accept():
                    pytest.fail("wrong image was admitted")
            except OSError as exc:
                observed = exc
                break
            time.sleep(0.001)
        assert isinstance(observed, OSError)
        with pytest.raises(OSError):
            server.poll_accept()
        assert owner.wait_exit(15.0) == 0
        assert json.loads(result.read_text(encoding="utf-8")) == {"error": True}
        assert server.finished is False


def test_client_rejects_incorrect_server_ancestry_before_bytes(tmp_path: Path) -> None:
    body = '''
original_parents = channel._parent_pids

def bad_parents(pids):
    result = original_parents(pids)
    launcher = os.getppid()
    if launcher in result:
        result[launcher] = -1
    return result

channel._parent_pids = bad_parents
try:
    with channel.ChannelClient(PIPE_NAME) as client:
        assert client.callback("position", "action", time.monotonic() + 5.0) is None
except OSError:
    finish({"error": True})
else:
    finish({"error": False})
'''
    with _session(tmp_path, body) as (owner, server, result):
        server_fault = False
        end = time.monotonic() + 10.0
        while time.monotonic() < end:
            if result.exists() and owner.wait_exit(0.0) is not None and not server.authenticated:
                break
            try:
                if not server.authenticated:
                    if not server.poll_accept():
                        time.sleep(0.001)
                        continue
                    continue
                request = server.try_receive()
                if request is not None:
                    pytest.fail("request was sent despite bad server ancestry")
            except OSError:
                server_fault = True
                break
            time.sleep(0.001)
        assert owner.wait_exit(15.0) == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data == {"error": True}
        assert server.finished is False
        assert server._outstanding is None
        assert server_fault or not server.authenticated


def test_server_rejects_expired_peer_before_approval(tmp_path: Path) -> None:
    written = tmp_path / "written"
    release = tmp_path / "release"
    body = f'''
handle = raw_open(PIPE_NAME)
binding = binding_from_pipe(PIPE_NAME)
deadline = time.monotonic() + 10.0
ok, count = raw_write(handle, frame(DIRECTION_REQUEST, EVENT_POSITION, KIND_ACTION, 1, binding, deadline))
with open({str(written)!r}, "w", encoding="utf-8") as handle_file:
    handle_file.write(str(count))
wait_file({str(release)!r}, 5.0)
raw_close(handle)
finish({{"written": count, "ok": ok, "deadline_bits": struct.pack("!d", deadline).hex()}})
'''
    with _session(tmp_path, body, raw=True) as (owner, server, result):
        _wait_authenticated(server)
        _wait_file(written)
        request = _wait_receive(server)
        assert request.event == "position" and request.sequence == 1
        release.write_text("go", encoding="utf-8")
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["ok"] is True and data["written"] == 36
        assert data["deadline_bits"] == struct.pack("!d", request.deadline).hex()
        with pytest.raises(OSError):
            server.approve(request)
        assert server.finished is False
        with pytest.raises(OSError):
            server.approve(request)


# ---------------------------------------------------------------------------
# Incomplete EOF, finish boundary, repeated use
# ---------------------------------------------------------------------------


def test_eof_before_finish_after_request_is_incomplete(tmp_path: Path) -> None:
    body = '''
with channel.ChannelClient(PIPE_NAME) as client:
    assert client.callback("position", "action", time.monotonic() + 15.0) is None
finish({"ok": True})
'''
    with _session(tmp_path, body) as (owner, server, result):
        _wait_authenticated(server)
        request = _wait_receive(server)
        server.approve(request)
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        assert json.loads(result.read_text(encoding="utf-8")) == {"ok": True}
        observed: OSError | None = None
        end = time.monotonic() + 10.0
        while time.monotonic() < end:
            try:
                assert server.try_receive() is None
            except OSError as exc:
                observed = exc
                break
            time.sleep(0.001)
        assert isinstance(observed, OSError)
        assert server.finished is False
    assert server.finished is False


def test_eof_before_any_unit_is_incomplete_and_teardown_works(tmp_path: Path) -> None:
    release = tmp_path / "release"
    body = f'''
with channel.ChannelClient(PIPE_NAME) as client:
    finish({{"connected": True}})
    wait_file({str(release)!r}, 5.0)
'''
    with _session(tmp_path, body) as (owner, server, result):
        _wait_authenticated(server)
        _wait_file(result)
        assert json.loads(result.read_text(encoding="utf-8")) == {"connected": True}
        release.write_text("go", encoding="utf-8")
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        observed: OSError | None = None
        end = time.monotonic() + 10.0
        while time.monotonic() < end:
            try:
                assert server.try_receive() is None
            except OSError as exc:
                observed = exc
                break
            time.sleep(0.001)
        assert isinstance(observed, OSError)
        assert server.finished is False


def test_client_repeated_use_after_finish_and_exit_rejected(tmp_path: Path) -> None:
    body = '''
result = {}
with channel.ChannelClient(PIPE_NAME) as client:
    assert client.callback("position", "action", time.monotonic() + 15.0) is None
    assert client.callback("finish", "action", time.monotonic() + 15.0) is None
    result["finished"] = bool(client.finished)
    try:
        client.callback("unit_exit", "action", time.monotonic() + 15.0)
    except OSError:
        result["after_finish"] = "rejected"
    else:
        result["after_finish"] = "accepted"
    try:
        client.__enter__()
    except (RuntimeError, OSError):
        result["reenter"] = "rejected"
    else:
        result["reenter"] = "accepted"
try:
    client.callback("motion", "action", time.monotonic() + 15.0)
except OSError:
    result["after_exit"] = "rejected"
else:
    result["after_exit"] = "accepted"
finish(result)
'''
    with _session(tmp_path, body) as (owner, server, result):
        requests = _pump_approve(server)
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        assert server.finished is True
        assert [request.event for request in requests] == ["position", "finish"]
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data == {
            "finished": True,
            "after_finish": "rejected",
            "reenter": "rejected",
            "after_exit": "rejected",
        }


def test_server_rejects_request_after_finish(tmp_path: Path) -> None:
    written = tmp_path / "written"
    release = tmp_path / "release"
    body = f'''
handle = raw_open(PIPE_NAME)
binding = binding_from_pipe(PIPE_NAME)
first = frame(DIRECTION_REQUEST, EVENT_POSITION, KIND_ACTION, 1, binding, time.monotonic() + 10.0)
ok, count = raw_write(handle, first)
assert ok and count == 36
ok, _, ack1 = raw_read_until(handle, time.monotonic() + 5.0)
assert ok and len(ack1) == 36
second = frame(DIRECTION_REQUEST, EVENT_FINISH, KIND_ACTION, 2, binding, time.monotonic() + 10.0)
ok, count = raw_write(handle, second)
assert ok and count == 36
ok, _, ack2 = raw_read_until(handle, time.monotonic() + 5.0)
assert ok and len(ack2) == 36
third = frame(DIRECTION_REQUEST, EVENT_UNIT_EXIT, KIND_ACTION, 3, binding, time.monotonic() + 10.0)
ok, count = raw_write(handle, third)
with open({str(written)!r}, "w", encoding="utf-8") as handle_file:
    handle_file.write(str(count))
wait_file({str(release)!r}, 5.0)
raw_close(handle)
finish({{"ack1": len(ack1), "ack2": len(ack2), "third": count, "third_ok": ok}})
'''
    with _session(tmp_path, body, raw=True) as (owner, server, result):
        _wait_authenticated(server)
        first = _wait_receive(server)
        server.approve(first)
        second = _wait_receive(server)
        server.approve(second)
        assert server.finished is True
        _wait_file(written)
        observed: OSError | None = None
        end = time.monotonic() + 10.0
        while time.monotonic() < end:
            try:
                request = server.try_receive()
                if request is not None:
                    pytest.fail("request after finish was returned")
            except OSError as exc:
                observed = exc
                break
            time.sleep(0.001)
        assert isinstance(observed, OSError)
        release.write_text("go", encoding="utf-8")
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["ack1"] == 36 and data["ack2"] == 36 and data["third_ok"] is True and data["third"] == 36
        assert server.finished is True


# ---------------------------------------------------------------------------
# Wire validation, pipelining, replay, tampered replies, deadlines, backpressure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expression",
    [
        'b"x" * 35',
        'frame(DIRECTION_REQUEST, EVENT_POSITION, KIND_ACTION, 1, binding_from_pipe(PIPE_NAME), time.monotonic() + 10.0) + b"X"',
        'b"X" * 100',
        'frame(DIRECTION_REQUEST, EVENT_POSITION, KIND_ACTION, 1, binding_from_pipe(PIPE_NAME), time.monotonic() + 10.0, version=2)',
        'frame(DIRECTION_REPLY, EVENT_POSITION, KIND_ACTION, 1, binding_from_pipe(PIPE_NAME), time.monotonic() + 10.0)',
        'frame(DIRECTION_REQUEST, 99, KIND_ACTION, 1, binding_from_pipe(PIPE_NAME), time.monotonic() + 10.0)',
        'frame(DIRECTION_REQUEST, EVENT_POSITION, 99, 1, binding_from_pipe(PIPE_NAME), time.monotonic() + 10.0)',
        'frame(DIRECTION_REQUEST, EVENT_POSITION, KIND_ACTION, 1, bytes(16), time.monotonic() + 10.0)',
        'frame(DIRECTION_REQUEST, EVENT_POSITION, KIND_ACTION, 2, binding_from_pipe(PIPE_NAME), time.monotonic() + 10.0)',
        'frame(DIRECTION_REQUEST, EVENT_POSITION, KIND_ACTION, 1, binding_from_pipe(PIPE_NAME), float("nan"))',
        'frame(DIRECTION_REQUEST, EVENT_POSITION, KIND_ACTION, 1, binding_from_pipe(PIPE_NAME), 0.0)',
        'frame(DIRECTION_REQUEST, EVENT_POSITION, KIND_ACTION, 1, binding_from_pipe(PIPE_NAME), -1.0)',
        'frame(DIRECTION_REQUEST, EVENT_POSITION, KIND_ACTION, 1, binding_from_pipe(PIPE_NAME), time.monotonic() - 1.0)',
    ],
    ids=[
        "short",
        "trailing",
        "overflow",
        "bad_version",
        "wrong_direction",
        "wrong_event",
        "wrong_kind",
        "wrong_binding",
        "wrong_sequence",
        "nan_deadline",
        "zero_deadline",
        "negative_deadline",
        "expired_deadline",
    ],
)
def test_server_rejects_malformed_frames(tmp_path: Path, expression: str) -> None:
    written = tmp_path / "written"
    release = tmp_path / "release"
    body = f'''
payload = {expression}
handle = raw_open(PIPE_NAME)
try:
    ok, count = raw_write(handle, payload)
    with open({str(written)!r}, "w", encoding="utf-8") as handle_file:
        handle_file.write(str(count))
    wait_file({str(release)!r}, 5.0)
finally:
    raw_close(handle)
finish({{"ok": ok, "written": count, "length": len(payload)}})
'''
    with _session(tmp_path, body, raw=True) as (owner, server, result):
        _wait_authenticated(server)
        _wait_file(written)
        try:
            with pytest.raises(OSError):
                server.try_receive()
            assert server.finished is False
            with pytest.raises(OSError):
                server.poll_accept()
        finally:
            release.write_text("go", encoding="utf-8")
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["ok"] is True and data["written"] == data["length"]


def test_server_rejects_pipelined_second_request_before_acknowledgement(tmp_path: Path) -> None:
    written = tmp_path / "written"
    release = tmp_path / "release"
    body = f'''
handle = raw_open(PIPE_NAME)
binding = binding_from_pipe(PIPE_NAME)
deadline = time.monotonic() + 10.0
ok1, count1 = raw_write(handle, frame(DIRECTION_REQUEST, EVENT_POSITION, KIND_ACTION, 1, binding, deadline))
ok2, count2 = raw_write(handle, frame(DIRECTION_REQUEST, EVENT_UNIT_EXIT, KIND_ACTION, 2, binding, deadline))
with open({str(written)!r}, "w", encoding="utf-8") as handle_file:
    handle_file.write(str(count1) + "," + str(count2))
wait_file({str(release)!r}, 5.0)
ok, info, data = raw_read(handle, 64)
raw_close(handle)
finish({{"count1": count1, "count2": count2, "ok1": ok1, "ok2": ok2, "read_ok": ok, "read_err": info, "ack_len": len(data)}})
'''
    with _session(tmp_path, body, raw=True) as (owner, server, result):
        _wait_authenticated(server)
        _wait_file(written)
        request = _wait_receive(server)
        assert request.sequence == 1 and request.event == "position"
        try:
            with pytest.raises(OSError):
                server.approve(request)
            assert server.finished is False
        finally:
            release.write_text("go", encoding="utf-8")
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["ok1"] is True and data["ok2"] is True
        assert data["count1"] == 36 and data["count2"] == 36
        assert data["read_ok"] is False and data["ack_len"] == 0
        assert data["read_err"] == 232


def test_server_rejects_replayed_sequence(tmp_path: Path) -> None:
    written = tmp_path / "written"
    release = tmp_path / "release"
    body = f'''
handle = raw_open(PIPE_NAME)
binding = binding_from_pipe(PIPE_NAME)
deadline = time.monotonic() + 10.0
request = frame(DIRECTION_REQUEST, EVENT_POSITION, KIND_ACTION, 1, binding, deadline)
ok, count = raw_write(handle, request)
assert ok and count == 36
ok, _, ack = raw_read_until(handle, time.monotonic() + 5.0)
assert ok and len(ack) == 36
ok, count = raw_write(handle, request)
with open({str(written)!r}, "w", encoding="utf-8") as handle_file:
    handle_file.write(str(count))
wait_file({str(release)!r}, 5.0)
raw_close(handle)
finish({{"ack": len(ack), "replay_written": count}})
'''
    with _session(tmp_path, body, raw=True) as (owner, server, result):
        _wait_authenticated(server)
        request = _wait_receive(server)
        server.approve(request)
        _wait_file(written)
        observed: OSError | None = None
        end = time.monotonic() + 10.0
        while time.monotonic() < end:
            try:
                value = server.try_receive()
                if value is not None:
                    pytest.fail("replayed request was returned")
            except OSError as exc:
                observed = exc
                break
            time.sleep(0.001)
        assert isinstance(observed, OSError)
        release.write_text("go", encoding="utf-8")
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data == {"ack": 36, "replay_written": 36}
        assert server.finished is False


@pytest.mark.parametrize("tamper", ["sequence", "deadline", "binding", "direction"])
def test_client_rejects_tampered_acknowledgement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tamper: str
) -> None:
    body = '''
with channel.ChannelClient(PIPE_NAME) as client:
    failed = False
    returned = False
    try:
        value = client.callback("position", "action", time.monotonic() + 15.0)
        returned = value is None
    except OSError:
        failed = True
    finish({"error": failed, "returned": returned, "finished": bool(client.finished)})
'''
    original = channel._encode_frame

    def tampered(**kwargs):
        raw = original(**kwargs)
        if kwargs.get("direction") == 2:
            version, direction, event, kind, sequence, binding, deadline = channel._FRAME.unpack(raw)
            if tamper == "sequence":
                sequence += 1
            elif tamper == "deadline":
                deadline = deadline + 0.5
            elif tamper == "binding":
                binding = bytes([binding[0] ^ 1]) + binding[1:]
            elif tamper == "direction":
                direction = 1
            raw = channel._FRAME.pack(version, direction, event, kind, sequence, binding, deadline)
        return raw

    with _session(tmp_path, body) as (owner, server, result):
        monkeypatch.setattr(channel, "_encode_frame", tampered)
        _wait_authenticated(server)
        request = _wait_receive(server)
        server.approve(request)
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["error"] is True and data["returned"] is False
        assert data["finished"] is False
        assert server.finished is False


def test_client_deadline_bounded_no_progress_and_late_approval_denied(tmp_path: Path) -> None:
    body = '''
with channel.ChannelClient(PIPE_NAME) as client:
    started = time.monotonic()
    try:
        value = client.callback("position", "action", started + 0.25)
    except OSError:
        finish({"outcome": "rejected", "elapsed": time.monotonic() - started})
    else:
        finish({"outcome": "granted", "value": value is None, "elapsed": time.monotonic() - started})
'''
    with _session(tmp_path, body) as (owner, server, result):
        _wait_authenticated(server)
        request = _wait_receive(server)
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["outcome"] == "rejected"
        assert 0.15 <= data["elapsed"] <= 10.0
        with pytest.raises(OSError):
            server.approve(request)
        assert server.finished is False


def test_acknowledgement_backpressure_zero_byte_write_fails_closed(tmp_path: Path) -> None:
    allow_dir = tmp_path / "allow"
    allow_dir.mkdir()
    release = tmp_path / "release"
    body = f'''
handle = raw_open(PIPE_NAME)
binding = binding_from_pipe(PIPE_NAME)
deadline = time.monotonic() + 20.0
events = [EVENT_POSITION, EVENT_UNIT_EXIT, EVENT_WORKER_START, EVENT_WORKER_READY]
written = []
for sequence in range(1, 5):
    if sequence > 1:
        assert wait_file(os.path.join({str(allow_dir)!r}, "allow" + str(sequence)), 10.0)
    ok, count = raw_write(handle, frame(DIRECTION_REQUEST, events[sequence - 1], KIND_ACTION, sequence, binding, deadline))
    written.append([bool(ok), count])
assert wait_file({str(release)!r}, 10.0)
raw_close(handle)
finish({{"written": written}})
'''
    with _session(tmp_path, body, raw=True) as (owner, server, result):
        _wait_authenticated(server)
        events = ["position", "unit_exit", "worker_start", "worker_ready"]
        for index in range(3):
            request = _wait_receive(server)
            assert request.sequence == index + 1 and request.event == events[index]
            server.approve(request)
            (allow_dir / f"allow{index + 2}").write_text("go", encoding="utf-8")
        fourth = _wait_receive(server)
        assert fourth.sequence == 4 and fourth.event == "worker_ready"
        try:
            with pytest.raises(OSError):
                server.approve(fourth)
            assert server.finished is False
            assert fourth is server._outstanding
        finally:
            release.write_text("go", encoding="utf-8")
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["written"] == [[True, 36]] * 4


def test_another_client_is_rejected_while_channel_in_use(tmp_path: Path) -> None:
    release = tmp_path / "release"
    body1 = f'''
with channel.ChannelClient(PIPE_NAME) as client:
    assert client.callback("position", "action", time.monotonic() + 15.0) is None
    finish({{"connected": True}})
    wait_file({str(release)!r}, 5.0)
'''
    body2 = '''
try:
    with channel.ChannelClient(PIPE_NAME) as client:
        assert client.callback("position", "action", time.monotonic() + 5.0) is None
        finish({"error": False})
except OSError:
    finish({"error": True})
'''
    script2, result2 = _write_child(tmp_path, body2, name="second.py")
    with _session(tmp_path, body1, name="first.py") as (owner, server, result1):
        _wait_authenticated(server)
        request = _wait_receive(server)
        server.approve(request)
        _wait_file(result1)
        assert json.loads(result1.read_text(encoding="utf-8")) == {"connected": True}
        with jobs.JobOwner(CAP) as owner2:
            owner2.launch_suspended(
                str(script2), (server.pipe_name,), deadline=time.monotonic() + 20.0
            )
            owner2.resume()
            assert owner2.wait_exit(15.0) == 0
            assert owner2.abort() == 0
            assert json.loads(result2.read_text(encoding="utf-8")) == {"error": True}
        release.write_text("go", encoding="utf-8")
        assert owner.wait_exit(15.0) == 0
        assert server.finished is False


def test_broken_connection_before_authentication_consumes_channel(tmp_path: Path) -> None:
    body = '''
handle = raw_open(PIPE_NAME)
raw_close(handle)
finish({"closed": True})
'''
    with _session(tmp_path, body, raw=True) as (owner, server, result):
        observed: OSError | None = None
        end = time.monotonic() + 10.0
        while time.monotonic() < end:
            try:
                if server.poll_accept():
                    pytest.fail("closed connection was admitted")
            except OSError as exc:
                observed = exc
                break
            if owner.wait_exit(0.0) is not None and result.exists():
                time.sleep(0.001)
            time.sleep(0.001)
        assert isinstance(observed, OSError)
        with pytest.raises(OSError):
            server.poll_accept()
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        assert json.loads(result.read_text(encoding="utf-8")) == {"closed": True}
        assert server.finished is False


# ---------------------------------------------------------------------------
# No payload or metadata leakage across the channel
# ---------------------------------------------------------------------------


def test_part_a_exchange_carries_only_fixed_frames_without_payload_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = '''
from prism import attribution_transport as transport
payload = b'{"boxes":[[11.0,22.0,33.0,44.0]],"labels":[7],"scores":[0.5]}'
with channel.ChannelClient(PIPE_NAME) as client:
    transport._bind_supervisor(client.callback)
    assert transport._require_supervisor() is None
    deadline = time.monotonic() + 25.0
    result = transport.exchange("action", payload, deadline=deadline)
    assert result.status == "ok", result.diagnostic
    assert result.exit_code == 0
    finish_deadline = time.monotonic() + 25.0
    assert client.callback("finish", "action", finish_deadline) is None
    finish({
        "status": result.status,
        "decision": json.loads(result.stdout.decode("utf-8"))["decision"],
        "deadline_bits": struct.pack("!d", deadline).hex(),
    })
'''
    raw_frames: list[bytes] = []
    original_decode = channel._decode_frame

    def capture(raw: bytes):
        raw_frames.append(bytes(raw))
        return original_decode(raw)

    with _session(tmp_path, body) as (owner, server, result):
        monkeypatch.setattr(channel, "_decode_frame", capture)
        requests = _pump_approve(server, timeout=30.0)
        assert owner.wait_exit(20.0) == 0
        assert owner.abort() == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["status"] == "ok"
        assert [request.event for request in requests] == [
            "worker_start",
            "worker_ready",
            "worker_return",
            "finish",
        ]
        assert [request.kind for request in requests] == ["action"] * 4
        assert [request.sequence for request in requests] == [1, 2, 3, 4]
        assert all(request.__class__ is channel.Request for request in requests)
        assert set(channel.Request.__slots__) == {"sequence", "event", "kind", "deadline"}
        assert len(raw_frames) == 4
        assert all(len(raw) == channel.FRAME_SIZE for raw in raw_frames)
        blob = b"".join(raw_frames)
        markers = [
            b"boxes",
            b"labels",
            b"scores",
            b"11.0",
            b"decision",
            b"worker_start",
            b"position",
            str(SRC_ROOT).encode("utf-8"),
            server.pipe_name.encode("utf-8"),
        ]
        for marker in markers:
            assert marker not in blob
        assert struct.pack("!d", requests[0].deadline).hex() == data["deadline_bits"]
        assert requests[0].deadline == requests[1].deadline == requests[2].deadline


# ---------------------------------------------------------------------------
# Part B Revision 1 regressions: unsolicited/duplicate replies, sticky faults,
# encode boundary, DACL restriction, partial security cleanup, client SQOS
# ---------------------------------------------------------------------------


def test_client_rejects_unsolicited_reply_queued_before_request(tmp_path: Path) -> None:
    ready = tmp_path / "ready"
    deadline = time.monotonic() + 15.0
    body = f'''
deadline = {deadline!r}
with channel.ChannelClient(PIPE_NAME) as client:
    finish({{"connected": True}})
    assert wait_file({str(ready)!r}, 5.0)
    try:
        value = client.callback("position", "action", deadline)
    except OSError:
        finish({{"outcome": "rejected"}})
    else:
        finish({{"outcome": "granted", "value": value is None}})
'''
    with _session(tmp_path, body) as (owner, server, result):
        _wait_authenticated(server)
        _wait_file(result)
        assert json.loads(result.read_text(encoding="utf-8")) == {"connected": True}
        reply = channel._encode_frame(
            direction=2,
            event="position",
            kind="action",
            sequence=1,
            binding=server._binding,
            deadline=deadline,
        )
        channel._write_message(server._pipe, reply)
        ready.write_text("go", encoding="utf-8")
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data == {"outcome": "rejected"}
        assert server.finished is False


def test_client_rejects_duplicate_reply_after_matching_reply(tmp_path: Path) -> None:
    pause = tmp_path / "pause"
    deadline = time.monotonic() + 15.0
    body = f'''
deadline = {deadline!r}
original_write = channel._write_message
def paused_write(handle, data):
    original_write(handle, data)
    assert wait_file({str(pause)!r}, 5.0)
channel._write_message = paused_write
with channel.ChannelClient(PIPE_NAME) as client:
    try:
        value = client.callback("position", "action", deadline)
    except OSError:
        finish({{"outcome": "rejected"}})
    else:
        finish({{"outcome": "granted", "value": value is None}})
'''
    with _session(tmp_path, body) as (owner, server, result):
        _wait_authenticated(server)
        request = _wait_receive(server)
        server.approve(request)
        duplicate = channel._encode_frame(
            direction=2,
            event=request.event,
            kind=request.kind,
            sequence=request.sequence,
            binding=server._binding,
            deadline=request.deadline,
        )
        channel._write_message(server._pipe, duplicate)
        pause.write_text("go", encoding="utf-8")
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        assert server.finished is False
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data == {"outcome": "rejected"}


def test_client_reentrant_callback_faults_outer_request(tmp_path: Path) -> None:
    sent = tmp_path / "sent"
    go = tmp_path / "go"
    deadline = time.monotonic() + 15.0
    body = f'''
deadline = {deadline!r}
with channel.ChannelClient(PIPE_NAME) as client:
    original_write = channel._write_message
    nested = {{"result": "unset"}}
    def reentrant_write(handle, data):
        original_write(handle, data)
        with open({str(sent)!r}, "w", encoding="utf-8") as handle_file:
            handle_file.write("sent")
        assert wait_file({str(go)!r}, 5.0)
        try:
            client.callback("finish", "action", deadline)
        except OSError:
            nested["result"] = "rejected"
        else:
            nested["result"] = "accepted"
    channel._write_message = reentrant_write
    try:
        value = client.callback("position", "action", deadline)
    except OSError:
        finish({{"outcome": "rejected", "nested": nested["result"]}})
    else:
        finish({{"outcome": "granted", "nested": nested["result"], "value": value is None}})
'''
    with _session(tmp_path, body) as (owner, server, result):
        _wait_authenticated(server)
        _wait_file(sent)
        request = _wait_receive(server)
        server.approve(request)
        go.write_text("go", encoding="utf-8")
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data == {"outcome": "rejected", "nested": "rejected"}


def test_server_nested_approval_faults_outer_without_ack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deadline = time.monotonic() + 15.0
    body = f'''
deadline = {deadline!r}
with channel.ChannelClient(PIPE_NAME) as client:
    try:
        value = client.callback("position", "action", deadline)
    except OSError:
        finish({{"outcome": "rejected"}})
    else:
        finish({{"outcome": "granted", "value": value is None}})
'''
    with _session(tmp_path, body) as (owner, server, result):
        _wait_authenticated(server)
        request = _wait_receive(server)
        original_check = channel.ChannelServer._check_peer
        nested_results: list[str] = []

        def reentrant_check(self):
            original_check(self)
            copy = channel.Request(request.sequence, request.event, request.kind, request.deadline)
            try:
                self.approve(copy)
            except OSError:
                nested_results.append("rejected")
            else:
                nested_results.append("accepted")

        monkeypatch.setattr(channel.ChannelServer, "_check_peer", reentrant_check)
        try:
            with pytest.raises(OSError):
                server.approve(request)
            assert nested_results == ["rejected"]
            assert server.finished is False
            assert server._outstanding is request
        finally:
            server.__exit__(None, None, None)
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data == {"outcome": "rejected"}


def test_server_encoding_past_deadline_writes_no_ack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    go = tmp_path / "go"
    deadline = time.monotonic() + 15.0
    body = f'''
deadline = {deadline!r}
original_write = channel._write_message
def delayed_write(handle, data):
    original_write(handle, data)
    assert wait_file({str(go)!r}, 5.0)
channel._write_message = delayed_write
with channel.ChannelClient(PIPE_NAME) as client:
    try:
        value = client.callback("position", "action", deadline)
    except OSError:
        finish({{"outcome": "rejected"}})
    else:
        finish({{"outcome": "granted", "value": value is None}})
'''
    with _session(tmp_path, body) as (owner, server, result):
        _wait_authenticated(server)
        request = _wait_receive(server)
        original_encode = channel._encode_frame
        state = [request.deadline - 1.0]

        def slow_encode(**kwargs):
            packed = original_encode(**kwargs)
            state[0] = request.deadline
            return packed

        monkeypatch.setattr(channel, "_now", lambda: state[0])
        monkeypatch.setattr(channel, "_encode_frame", slow_encode)
        try:
            with pytest.raises(OSError):
                server.approve(request)
            assert server.finished is False
            assert server._outstanding is request
        finally:
            server.__exit__(None, None, None)
            go.write_text("go", encoding="utf-8")
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data == {"outcome": "rejected"}


def test_pipe_dacl_grants_only_current_user() -> None:
    with jobs.JobOwner(CAP) as owner:
        with channel.ChannelServer(owner) as server:
            sddl = channel._current_user_sddl()
            assert sddl.startswith("D:P(")
            assert sddl.count("(A;") == 1
            assert ";;;SY" not in sddl and ";;;BA" not in sddl and ";;;WD" not in sddl
            dacl = _query_pipe_dacl(server._pipe)
            assert dacl.startswith("D:P")
            assert dacl.count("(A;") == 1
            assert _current_user_sid() in dacl
            assert ";;;SY" not in dacl and ";;;BA" not in dacl and ";;;WD" not in dacl


def _assert_partial_security_cleanup(
    monkeypatch: pytest.MonkeyPatch, kind: str, fault_type: type[BaseException]
) -> None:
    real_open = channel._ADVAPI32.OpenProcessToken
    real_convert = channel._ADVAPI32.ConvertSidToStringSidW
    real_close = channel._K32.CloseHandle
    real_free = channel._K32.LocalFree
    kept: list[int | None] = []
    released: list[int | None] = []
    fault = fault_type(kind)

    if kind == "token":

        def injected(*args):
            if not real_open(*args):
                raise AssertionError("real OpenProcessToken failed")
            kept.append(ctypes.cast(args[-1], ctypes.POINTER(ctypes.c_void_p))[0])
            raise fault

        def observe(handle):
            released.append(handle if type(handle) is int else handle.value)
            return real_close(handle)

        before = _handle_count()
        with monkeypatch.context() as context:
            context.setattr(channel._ADVAPI32, "OpenProcessToken", injected)
            context.setattr(channel._K32, "CloseHandle", observe)
            caught: BaseException | None = None
            try:
                channel._current_user_sddl()
            except BaseException as exc:
                caught = exc
        after = _handle_count()
        for item in kept:
            if item is not None and item not in released:
                try:
                    real_close(int(item))
                except Exception:
                    pass
        assert caught is fault
        assert len(kept) == 1 and kept[0] is not None
        assert released.count(kept[0]) == 1
        assert after == before
        assert _handle_count() == before
        return

    assert kind == "sid"

    def injected_convert(*args):
        if not real_convert(*args):
            raise AssertionError("real ConvertSidToStringSidW failed")
        kept.append(ctypes.cast(args[-1], ctypes.POINTER(ctypes.c_void_p))[0])
        raise fault

    def observe_free(pointer):
        released.append(pointer if type(pointer) is int else pointer.value)
        return real_free(pointer)

    before = _handle_count()
    with monkeypatch.context() as context:
        context.setattr(channel._ADVAPI32, "ConvertSidToStringSidW", injected_convert)
        context.setattr(channel._K32, "LocalFree", observe_free)
        caught_sid: BaseException | None = None
        try:
            channel._current_user_sddl()
        except BaseException as exc:
            caught_sid = exc
    after = _handle_count()
    for item in kept:
        if item is not None and item not in released:
            try:
                real_free(ctypes.c_void_p(int(item)))
            except Exception:
                pass
    assert caught_sid is fault
    assert len(kept) == 1 and kept[0] is not None
    assert released.count(kept[0]) == 1
    assert after == before
    assert _handle_count() == before


def test_partial_security_acquisition_cleanup_preserves_faults(monkeypatch: pytest.MonkeyPatch) -> None:
    failures: list[tuple[str, str, str]] = []
    for kind in ("token", "sid"):
        for fault_type in (KeyboardInterrupt, MemoryError):
            try:
                _assert_partial_security_cleanup(monkeypatch, kind, fault_type)
            except AssertionError as exc:
                failures.append((kind, fault_type.__name__, str(exc)))
    assert not failures, failures


def test_client_open_uses_anonymous_security_qos(tmp_path: Path) -> None:
    body = '''
class K32Proxy:
    def __init__(self, real):
        self._real = real
        self.flags = []

    def CreateFileW(self, *args):
        self.flags.append(int(args[5]))
        return self._real.CreateFileW(*args)

    def __getattr__(self, name):
        return getattr(self._real, name)

proxy = K32Proxy(channel._K32)
channel._K32 = proxy
with channel.ChannelClient(PIPE_NAME) as client:
    assert client.callback("position", "action", time.monotonic() + 15.0) is None
    assert client.callback("finish", "action", time.monotonic() + 15.0) is None
    finish({"flags": proxy.flags})
'''
    with _session(tmp_path, body) as (owner, server, result):
        requests = _pump_approve(server)
        assert owner.wait_exit(15.0) == 0
        assert owner.abort() == 0
        assert server.finished is True
        assert [request.event for request in requests] == ["position", "finish"]
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["flags"] == [0x00100000]


def test_server_interpreter_identity_and_signaled_use_held_handle_only(tmp_path: Path) -> None:
    with jobs.JobOwner(CAP) as owner:
        with channel.ChannelServer(owner) as server:
            with pytest.raises(OSError):
                server.interpreter_identity()
            with pytest.raises(OSError):
                server.interpreter_signaled()
    body = '''
deadline = time.monotonic() + 10.0
with channel.ChannelClient(PIPE_NAME) as client:
    value = client.callback("finish", "reference", deadline)
    finish({"ok": value is None, "finished": bool(client.finished)})
'''
    with _session(tmp_path, body) as (owner, server, result):
        _wait_authenticated(server)
        identity = server.interpreter_identity()
        assert type(identity) is tuple and len(identity) == 2
        pid, creation = identity
        assert type(pid) is int and type(creation) is int
        assert pid == server._client_pid and creation == server._client_creation
        assert pid > 0 and creation > 0
        assert server.interpreter_signaled() is False
        request = _wait_receive(server)
        assert request.event == "finish"
        server.approve(request)
        assert owner.wait_exit(10.0) == 0
        assert owner.abort() == 0
        end = time.monotonic() + 3.0
        signaled = False
        while time.monotonic() < end:
            if server.interpreter_signaled():
                signaled = True
                break
            time.sleep(0.001)
        assert signaled is True
        assert server.interpreter_identity() == identity
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data == {"ok": True, "finished": True}
    with pytest.raises(OSError):
        server.interpreter_identity()
    with pytest.raises(OSError):
        server.interpreter_signaled()


def test_server_approve_owner_deadline_validation_and_original_echo(
    tmp_path: Path,
) -> None:
    deadline = time.monotonic() + 15.0
    body = f'''
deadline = {deadline!r}
with channel.ChannelClient(PIPE_NAME) as client:
    try:
        value = client.callback("position", "action", deadline)
    except OSError:
        finish({{"outcome": "rejected"}})
    else:
        finish({{"outcome": "granted", "value": value is None}})
'''
    with _session(tmp_path, body) as (owner, server, result):
        _wait_authenticated(server)
        request = _wait_receive(server)
        assert (request.sequence, request.event, request.kind) == (1, "position", "action")
        with pytest.raises(TypeError):
            server.approve(request, deadline - 1.0)
        for bad in (True, "1.0", object()):
            with pytest.raises(TypeError):
                server.approve(request, owner_deadline=bad)
        for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0):
            with pytest.raises(ValueError):
                server.approve(request, owner_deadline=bad)
        assert server._outstanding is request
        assert server._faulted is False
        assert server.finished is False
        # Owner cutoff later than the request still enforces and echoes the original wire deadline.
        server.approve(request, owner_deadline=request.deadline + 5.0)
        assert owner.wait_exit(10.0) == 0
        assert owner.abort() == 0
        assert server.finished is False
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data == {"outcome": "granted", "value": True}


def test_server_approve_owner_deadline_blocks_late_write_at_every_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deadline = time.monotonic() + 15.0
    body = f'''
deadline = {deadline!r}
with channel.ChannelClient(PIPE_NAME) as client:
    try:
        value = client.callback("position", "action", deadline)
    except OSError:
        finish({{"outcome": "rejected"}})
    else:
        finish({{"outcome": "granted", "value": value is None}})
'''
    for case in ("expired_start", "peer", "peek", "post_write"):
        with _session(tmp_path, body, name=f"late-{case}.py") as (owner, server, result):
            _wait_authenticated(server)
            request = _wait_receive(server)
            writes: list[bytes] = []
            state = {"now": request.deadline - 5.0}
            owner_cutoff = request.deadline - 3.0
            original_write = channel._write_message
            original_check = channel.ChannelServer._check_peer
            original_peek = channel._peek_available

            def write(handle: int, data: bytes) -> None:
                writes.append(data)
                original_write(handle, data)
                if case == "post_write":
                    state["now"] = request.deadline - 1.0

            def check(server_self: channel.ChannelServer) -> None:
                original_check(server_self)
                if case == "peer" and server_self._outstanding is request:
                    state["now"] = request.deadline - 1.0

            def peek(handle: int) -> int:
                value = original_peek(handle)
                if case == "peek":
                    state["now"] = request.deadline - 1.0
                return value

            if case == "expired_start":
                state["now"] = request.deadline - 1.0
            with monkeypatch.context() as patch:
                patch.setattr(channel, "_now", lambda: state["now"])
                patch.setattr(channel, "_write_message", write)
                patch.setattr(channel.ChannelServer, "_check_peer", check)
                patch.setattr(channel, "_peek_available", peek)
                with pytest.raises(OSError):
                    server.approve(request, owner_deadline=owner_cutoff)
            assert server._faulted is True
            assert server._outstanding is request
            assert server.finished is False
            if case == "post_write":
                assert len(writes) == 1
            else:
                assert writes == []

