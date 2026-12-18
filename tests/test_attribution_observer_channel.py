"""PRISM-TASK-0040 Part H tests: local owner/observer message transport.

Disposable synthetic fixtures only: one real 0039 JobOwner, real venv launcher/interpreter
pair, strictly bounded child scripts and temporary markers. No production data, real WORLD,
ledger, experiment inputs, network or inference. Raw pipe clients exist only to inject
malformed and adversarial frames.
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
from prism import attribution_observer_channel as observer

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
CAP = 4 * 1024 ** 3

_K = ctypes.WinDLL("kernel32", use_last_error=True)
_K.GetCurrentProcess.restype = wintypes.HANDLE
_K.GetProcessHandleCount.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
_K.GetProcessHandleCount.restype = wintypes.BOOL
_K.GlobalMemoryStatusEx.argtypes = [ctypes.c_void_p]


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
def _warm_observer_primitives(tmp_path_factory: pytest.TempPathFactory) -> None:
    _assert_headroom()
    directory = tmp_path_factory.mktemp("observer-warm")
    script = directory / "warm.py"
    script.write_text("import time\ntime.sleep(0.02)\n", encoding="utf-8")
    with jobs.JobOwner(CAP) as owner:
        with observer.ObserverChannelServer(owner) as server:
            assert server.pipe_name
            channel._current_user_sddl()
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
_RK = ctypes.WinDLL("kernel32", use_last_error=True)
_H = ctypes.wintypes.HANDLE


def _rbind(name, restype, *argtypes):
    fn = getattr(_RK, name)
    fn.restype = restype
    fn.argtypes = list(argtypes)
    return fn


_r_create = _rbind("CreateFileW", _H, ctypes.wintypes.LPCWSTR, ctypes.wintypes.DWORD,
                   ctypes.wintypes.DWORD, ctypes.c_void_p, ctypes.wintypes.DWORD,
                   ctypes.wintypes.DWORD, _H)
_r_close = _rbind("CloseHandle", ctypes.wintypes.BOOL, _H)
_r_mode = _rbind("SetNamedPipeHandleState", ctypes.wintypes.BOOL, _H,
                 ctypes.POINTER(ctypes.wintypes.DWORD), ctypes.c_void_p, ctypes.c_void_p)
_r_write = _rbind("WriteFile", ctypes.wintypes.BOOL, _H, ctypes.c_void_p,
                  ctypes.wintypes.DWORD, ctypes.POINTER(ctypes.wintypes.DWORD), ctypes.c_void_p)
_r_read = _rbind("ReadFile", ctypes.wintypes.BOOL, _H, ctypes.c_void_p,
                 ctypes.wintypes.DWORD, ctypes.POINTER(ctypes.wintypes.DWORD), ctypes.c_void_p)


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
    ok = _r_write(handle, ctypes.cast(buffer, ctypes.c_void_p), len(data),
                  ctypes.byref(written), None)
    return bool(ok), int(written.value), int(ctypes.get_last_error())


def raw_read(handle, size=5000):
    ctypes.set_last_error(0)
    buffer = ctypes.create_string_buffer(size)
    count = ctypes.wintypes.DWORD(0)
    ok = _r_read(handle, ctypes.cast(buffer, ctypes.c_void_p), size, ctypes.byref(count), None)
    if not ok:
        return False, int(ctypes.get_last_error()), b""
    return True, int(count.value), buffer.raw[: int(count.value)]


def raw_wait_message(handle, deadline):
    while time.monotonic() < deadline:
        ok, info, data = raw_read(handle)
        if ok:
            return data
        if info != 232:
            raise OSError("raw read failed")
        time.sleep(0.001)
    raise AssertionError("raw read timeout")


def raw_frame(direction, op_code, sequence, binding, deadline, payload, version=1):
    return (
        struct.pack("!BBBQ16sdH", version, direction, op_code, sequence, binding, deadline, len(payload))
        + payload
    )


def raw_binding(pipe_name):
    return bytes.fromhex(pipe_name.rsplit("-", 1)[1])
'''


def _write_child(
    tmp_path: Path, body: str, *, raw: bool = False, name: str = "observer.py"
) -> tuple[Path, Path]:
    result = tmp_path / (name + ".result.json")
    header = (
        "import ctypes, ctypes.wintypes, json, os, struct, sys, threading, time\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "from prism import attribution_channel as channel\n"
        "from prism import attribution_observer_channel as observer\n"
        f"RESULT_PATH = {str(result)!r}\n"
        "PIPE_NAME = sys.argv[1]\n"
        "def wait_file(path, timeout=5.0):\n"
        "    end = time.monotonic() + timeout\n"
        "    while time.monotonic() < end:\n"
        "        if os.path.exists(path):\n"
        "            return True\n"
        "        time.sleep(0.002)\n"
        "    return False\n"
        "def recv_request(client, timeout=10.0):\n"
        "    end = time.monotonic() + timeout\n"
        "    while time.monotonic() < end:\n"
        "        request = client.try_receive()\n"
        "        if request is not None:\n"
        "            return request\n"
        "        time.sleep(0.001)\n"
        "    raise AssertionError('observer request timeout')\n"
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
    name: str = "observer.py",
):
    script, result = _write_child(tmp_path, body, raw=raw, name=name)
    with jobs.JobOwner(CAP) as owner:
        with observer.ObserverChannelServer(owner) as server:
            owner.launch_suspended(
                str(script), (server.pipe_name,), deadline=time.monotonic() + 20.0
            )
            owner.resume()
            try:
                yield owner, server, result
            finally:
                try:
                    owner.abort()
                except OSError:
                    pass


def _wait_accepted(server: observer.ObserverChannelServer, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if server.authenticated:
            return
        if server.poll_accept():
            return
        time.sleep(0.001)
    pytest.fail("observer channel authentication timed out")


def _wait_reply(
    server: observer.ObserverChannelServer, timeout: float = 10.0
) -> observer.ObserverReply:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        reply = server.poll_reply()
        if reply is not None:
            return reply
        time.sleep(0.001)
    pytest.fail("observer reply timed out")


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


# ---------------------------------------------------------------------------
# Source boundary, fixed envelope and pipe buffer seam
# ---------------------------------------------------------------------------


def test_observer_source_contract_envelope_and_buffer_seam(monkeypatch: pytest.MonkeyPatch) -> None:
    assert observer.__all__ == (
        "ENVELOPE_SIZE",
        "MAX_PAYLOAD",
        "ObserverChannelClient",
        "ObserverChannelServer",
        "ObserverReply",
        "ObserverRequest",
    )
    assert observer.MAX_PAYLOAD == 4096
    assert observer.ENVELOPE_SIZE == observer._HEADER.size == 37
    assert observer._HEADER.format == "!BBBQ16sdH"
    assert observer._OPERATIONS == ("sample", "event", "close")
    assert tuple(observer.ObserverRequest.__slots__) == (
        "sequence",
        "operation",
        "deadline",
        "payload",
    )
    assert tuple(observer.ObserverReply.__slots__) == ("request", "payload")
    assert channel.__all__ == ("ChannelClient", "ChannelServer", "Request", "FRAME_SIZE")
    assert channel.FRAME_SIZE == 36 and channel._FRAME.format == "!BBBBQ16sd"
    assert channel._PIPE_BUFFER == 128 and channel._OBSERVER_PIPE_BUFFER == 8192
    assert type(channel._PIPE_BUFFER) is int and type(channel._OBSERVER_PIPE_BUFFER) is int
    assert observer._DIRECTION_RECEIPT == 3

    source = (SRC_ROOT / "prism" / "attribution_observer_channel.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 1:
                assert node.module is None
                assert [alias.name for alias in node.names] == ["attribution_channel"]
                continue
            assert node.module is not None
            imported.add(node.module.split(".")[0])
    assert imported <= set(sys.stdlib_module_names), imported
    for forbidden in (
        "pickle",
        "json",
        "subprocess",
        "socket",
        "pathlib",
        "numpy",
        "attribution_transport",
        "attribution_job",
        "attribution_watchdog",
    ):
        assert forbidden not in imported

    for bad in (-1, 0, 129, 8191, 8193, True, "8192", None):
        with pytest.raises(ValueError):
            channel._create_named_pipe(bad)

    calls: list[tuple[object, ...]] = []

    def fake_create(*args: object) -> tuple[int, str, bytes]:
        calls.append(args)
        return (0, "name", b"0" * 16)

    monkeypatch.setattr(channel, "_create_named_pipe", fake_create)
    server = observer.ObserverChannelServer(None)
    assert server._new_pipe() == (0, "name", b"0" * 16)
    assert calls == [(8192,)]
    assert channel.ChannelServer(None)._new_pipe() == (0, "name", b"0" * 16)
    assert calls[-1] == ()

    # Part B-only operations cannot accidentally drive observer envelopes.
    assert isinstance(observer.ObserverChannelServer(None), channel.ChannelServer)
    assert isinstance(observer.ObserverChannelClient(channel._PIPE_PREFIX + "0" * 32), channel.ChannelClient)


def test_observer_envelope_decode_rejects_malformed_and_validates_inputs() -> None:
    binding = b"B" * 16
    deadline = time.monotonic() + 10.0
    valid = observer._encode_frame(
        direction=1, operation="sample", sequence=1, binding=binding, deadline=deadline, payload=b"x"
    )
    assert len(valid) == observer.ENVELOPE_SIZE + 1
    assert observer._decode_frame(valid) == (1, "sample", 1, binding, deadline, b"x")
    max_payload = observer._encode_frame(
        direction=2, operation="close", sequence=9, binding=binding, deadline=deadline, payload=b"z" * 4096
    )
    assert len(max_payload) == observer.ENVELOPE_SIZE + 4096 == 4133
    assert observer._decode_frame(max_payload)[5] == b"z" * 4096
    receipt = observer._encode_frame(
        direction=3, operation="close", sequence=7, binding=binding, deadline=deadline, payload=b""
    )
    assert observer._decode_frame(receipt) == (3, "close", 7, binding, deadline, b"")
    for bad_kwargs in (
        {"direction": 3, "operation": "sample", "sequence": 7, "binding": binding, "deadline": deadline, "payload": b""},
        {"direction": 3, "operation": "close", "sequence": 7, "binding": binding, "deadline": deadline, "payload": b"x"},
    ):
        with pytest.raises(OSError):
            observer._encode_frame(**bad_kwargs)

    bad_frames = [
        b"",
        b"short",
        valid + b"x",
        struct.pack("!BBBQ16sdH", 2, 1, 1, 1, binding, deadline, 1) + b"x",
        struct.pack("!BBBQ16sdH", 1, 4, 1, 1, binding, deadline, 1) + b"x",
        struct.pack("!BBBQ16sdH", 1, 3, 1, 1, binding, deadline, 1) + b"x",
        struct.pack("!BBBQ16sdH", 1, 3, 3, 1, binding, deadline, 0) + b"x",
        struct.pack("!BBBQ16sdH", 1, 3, 1, 1, binding, deadline, 0),
        struct.pack("!BBBQ16sdH", 1, 3, 3, 1, binding, deadline, 1) + b"x",
        struct.pack("!BBBQ16sdH", 1, 1, 4, 1, binding, deadline, 1) + b"x",
        struct.pack("!BBBQ16sdH", 1, 1, 1, 0, binding, deadline, 1) + b"x",
        struct.pack("!BBBQ16sdH", 1, 1, 1, 1, binding, float("nan"), 1) + b"x",
        struct.pack("!BBBQ16sdH", 1, 1, 1, 1, binding, 0.0, 1) + b"x",
        struct.pack("!BBBQ16sdH", 1, 1, 1, 1, binding, deadline, 4097) + b"x",
        struct.pack("!BBBQ16sdH", 1, 1, 1, 1, binding, deadline, 2) + b"x",
        valid + b"x" * 4097,
    ]
    for raw in bad_frames:
        with pytest.raises(OSError):
            observer._decode_frame(raw)

    for bad_operation in ("", "command", None, 1):
        with pytest.raises(ValueError):
            observer._validate_operation(bad_operation)
    for bad_payload in ("text", bytearray(b"x"), None, b"x" * 4097):
        with pytest.raises((TypeError, ValueError)):
            observer._validate_payload(bad_payload)
    for bad_deadline in (True, "1.0", None, float("nan"), float("inf"), 0.0, -1.0):
        with pytest.raises((TypeError, ValueError)):
            observer._validate_deadline(bad_deadline)


def test_observer_supervision_methods_and_setup_cleanup_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for method in ("try_receive", "approve"):
        server = observer.ObserverChannelServer(None)
        with pytest.raises(OSError):
            getattr(server, method)(*((object(),) if method == "approve" else ()))
        assert server._faulted is True
    client = observer.ObserverChannelClient(channel._PIPE_PREFIX + "0" * 32)
    with pytest.raises(OSError):
        client.callback("position", "action", time.monotonic() + 5.0)
    assert client._faulted is True
    with pytest.raises(ValueError):
        observer.ObserverChannelClient("bad-name")

    fault = MemoryError("injected")
    original = channel._create_named_pipe

    def raising(*_args: object, **_kwargs: object):
        raise fault

    monkeypatch.setattr(channel, "_create_named_pipe", raising)
    server = observer.ObserverChannelServer(None)
    with pytest.raises(MemoryError) as caught:
        with server:
            pass
    assert caught.value is fault
    with pytest.raises(RuntimeError):
        server.__enter__()
    with pytest.raises(OSError):
        server.poll_accept()
    monkeypatch.setattr(channel, "_create_named_pipe", original)

    error = OSError("injected")
    monkeypatch.setattr(channel, "_create_named_pipe", lambda *_a, **_k: (_ for _ in ()).throw(error))
    server2 = observer.ObserverChannelServer(None)
    with pytest.raises(OSError) as caught_os:
        with server2:
            pass
    assert caught_os.value is error
    monkeypatch.setattr(channel, "_create_named_pipe", original)

    client2 = observer.ObserverChannelClient(channel._PIPE_PREFIX + "0" * 32)
    with pytest.raises(OSError):
        with client2:
            pass
    with pytest.raises(RuntimeError):
        client2.__enter__()
    with pytest.raises(OSError):
        client2.try_receive()

    with jobs.JobOwner(CAP) as owner:
        srv = observer.ObserverChannelServer(owner)
        srv.__enter__()
        real_close = channel._K32.CloseHandle
        calls: list[object] = []

        def failing_close(handle):
            calls.append(handle)
            real_close(handle)
            return False

        with monkeypatch.context() as patch:
            patch.setattr(channel._K32, "CloseHandle", failing_close)
            with pytest.raises(OSError):
                srv.__exit__(None, None, None)
        assert calls and srv.finished is False


# ---------------------------------------------------------------------------
# Real 0039 observer fixtures: success, peer checks, disconnect and expiry
# ---------------------------------------------------------------------------


def test_real_observer_max_payloads_deadlines_close_and_post_close_rejection(
    tmp_path: Path,
) -> None:
    body = """
with observer.ObserverChannelClient(PIPE_NAME) as client:
    assert client.try_receive() is None
    marker = RESULT_PATH + ".ready"
    with open(marker, "w", encoding="utf-8") as handle:
        handle.write("ready")
    request1 = recv_request(client)
    assert request1.sequence == 1 and request1.operation == "sample"
    assert request1.payload == b"A" * 4096
    assert client.reply(request1, b"B" * 4096) is None
    request2 = recv_request(client)
    assert request2.sequence == 2 and request2.operation == "event"
    assert request2.payload == b""
    assert client.reply(request2, b"reply-event") is None
    request3 = recv_request(client)
    assert request3.sequence == 3 and request3.operation == "close"
    assert request3.payload == b"close"
    assert client.reply(request3, b"bye") is None
    assert client.finished is True
    post_close = []
    for call in (lambda: client.try_receive(), lambda: client.reply(request3, b"")):
        try:
            call()
        except OSError:
            post_close.append(True)
        else:
            post_close.append(False)
    finish({
        "operations": [request1.operation, request2.operation, request3.operation],
        "deadlines": [struct.pack("!d", request1.deadline).hex(),
                      struct.pack("!d", request2.deadline).hex(),
                      struct.pack("!d", request3.deadline).hex()],
        "post_close": post_close,
        "finished": bool(client.finished),
    })
"""
    with _session(tmp_path, body) as (owner, server, result):
        _wait_accepted(server)
        _wait_file(Path(str(result) + ".ready"))
        deadline1 = time.monotonic() + 10.0
        request1 = server.offer("sample", b"A" * 4096, deadline1)
        assert request1.sequence == 1 and request1.operation == "sample"
        assert request1.deadline == deadline1 and request1.payload == b"A" * 4096
        reply1 = _wait_reply(server)
        assert reply1.request is request1
        assert reply1.payload == b"B" * 4096

        deadline2 = time.monotonic() + 10.0
        request2 = server.offer("event", b"", deadline2)
        assert request2.sequence == 2 and request2.operation == "event"
        reply2 = _wait_reply(server)
        assert reply2.request is request2 and reply2.payload == b"reply-event"

        deadline3 = time.monotonic() + 10.0
        request3 = server.offer("close", b"close", deadline3)
        assert request3.sequence == 3 and request3.operation == "close"
        reply3 = _wait_reply(server)
        assert reply3.request is request3 and reply3.payload == b"bye"
        assert server.finished is True
        with pytest.raises(OSError):
            server.offer("sample", b"", time.monotonic() + 5.0)
        with pytest.raises(OSError):
            server.poll_reply()
        assert owner.wait_exit(15.0) == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data == {
            "operations": ["sample", "event", "close"],
            "deadlines": [
                struct.pack("!d", deadline1).hex(),
                struct.pack("!d", deadline2).hex(),
                struct.pack("!d", deadline3).hex(),
            ],
            "post_close": [True, True],
            "finished": True,
        }


def test_real_observer_server_rejects_wrong_job_and_wrong_image(tmp_path: Path) -> None:
    sleeper, _ = _write_child(tmp_path, "time.sleep(30)\n", name="sleeper.py")
    other = _write_child(
        tmp_path,
        """
try:
    with observer.ObserverChannelClient(PIPE_NAME) as client:
        request = recv_request(client, 5.0)
        finish({"error": False, "sequence": request.sequence})
except OSError:
    finish({"error": True})
""",
        name="other.py",
    )[0]
    other_result = tmp_path / "other.py.result.json"
    with jobs.JobOwner(CAP) as owner_a:
        with observer.ObserverChannelServer(owner_a) as server_a:
            owner_a.launch_suspended(
                str(sleeper), (server_a.pipe_name,), deadline=time.monotonic() + 20.0
            )
            owner_a.resume()
            assert server_a.poll_accept() is False
            with jobs.JobOwner(CAP) as owner_b:
                owner_b.launch_suspended(
                    str(other), (server_a.pipe_name,), deadline=time.monotonic() + 20.0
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
                assert json.loads(other_result.read_text(encoding="utf-8")) == {"error": True}
                assert server_a.finished is False

    image_body = """
try:
    with observer.ObserverChannelClient(PIPE_NAME) as client:
        request = recv_request(client, 5.0)
        finish({"error": False, "sequence": request.sequence})
except OSError:
    finish({"error": True})
"""
    with _session(tmp_path, image_body, name="image.py") as (owner, server, result):
        original_same = channel._same_image
        channel._same_image = lambda _handle, _expected: False
        try:
            observed = None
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
        finally:
            channel._same_image = original_same


def test_real_observer_client_rejects_bad_server_ancestry_before_bytes(tmp_path: Path) -> None:
    body = """
original_parents = channel._parent_pids

def bad_parents(pids):
    result = original_parents(pids)
    launcher = os.getppid()
    if launcher in result:
        result[launcher] = -1
    return result

channel._parent_pids = bad_parents
try:
    with observer.ObserverChannelClient(PIPE_NAME) as client:
        request = recv_request(client, 2.0)
        finish({"error": False, "sequence": request.sequence})
except OSError:
    finish({"error": True})
"""
    script, result = _write_child(tmp_path, body, name="ancestry.py")
    with jobs.JobOwner(CAP) as owner:
        with observer.ObserverChannelServer(owner) as server:
            owner.launch_suspended(
                str(script), (server.pipe_name,), deadline=time.monotonic() + 20.0
            )
            owner.resume()
            assert owner.wait_exit(15.0) == 0
            assert json.loads(result.read_text(encoding="utf-8")) == {"error": True}
            assert server.authenticated is False and server.finished is False


def test_real_observer_disconnect_without_close_and_abrupt_loss(tmp_path: Path) -> None:
    body = """
with observer.ObserverChannelClient(PIPE_NAME) as client:
    request = recv_request(client)
    assert client.reply(request, b"first") is None
finish({"replied": True})
"""
    with _session(tmp_path, body, name="noclose.py") as (owner, server, result):
        _wait_accepted(server)
        request = server.offer("sample", b"s", time.monotonic() + 10.0)
        reply = _wait_reply(server)
        assert reply.request is request and reply.payload == b"first"
        assert owner.wait_exit(15.0) == 0
        assert json.loads(result.read_text(encoding="utf-8")) == {"replied": True}
        assert server.finished is False
        with pytest.raises(OSError):
            server.offer("close", b"", time.monotonic() + 5.0)
        assert server.finished is False

    abrupt_body = """
with observer.ObserverChannelClient(PIPE_NAME) as client:
    request = recv_request(client)
    os._exit(0)
"""
    with _session(tmp_path, abrupt_body, name="abrupt.py") as (owner, server, _):
        _wait_accepted(server)
        server.offer("sample", b"s", time.monotonic() + 10.0)
        observed: OSError | None = None
        end = time.monotonic() + 15.0
        while time.monotonic() < end:
            try:
                reply = server.poll_reply()
                if reply is not None:
                    pytest.fail("reply returned after abrupt disconnect")
            except OSError as exc:
                observed = exc
                break
            time.sleep(0.001)
        assert isinstance(observed, OSError)
        assert server.finished is False

    waiting_body = """
with observer.ObserverChannelClient(PIPE_NAME) as client:
    end = time.monotonic() + 10.0
    while time.monotonic() < end:
        try:
            request = client.try_receive()
        except OSError:
            finish({"error": True})
            break
        if request is not None:
            finish({"error": False, "unexpected": request.sequence})
            break
        time.sleep(0.001)
    else:
        finish({"error": False, "timeout": True})
"""
    script, result = _write_child(tmp_path, waiting_body, name="serverdrop.py")
    with jobs.JobOwner(CAP) as owner:
        with observer.ObserverChannelServer(owner) as server:
            owner.launch_suspended(
                str(script), (server.pipe_name,), deadline=time.monotonic() + 20.0
            )
            owner.resume()
            _wait_accepted(server)
        assert owner.wait_exit(15.0) == 0
        assert json.loads(result.read_text(encoding="utf-8")) == {"error": True}

    alive_body = """
with observer.ObserverChannelClient(PIPE_NAME) as client:
    request = recv_request(client)
    finish({"got": True})
    time.sleep(0.15)
finish({"got": True, "closed": True})
time.sleep(2.0)
"""
    with _session(tmp_path, alive_body, name="alive.py") as (owner, server, result):
        _wait_accepted(server)
        server.offer("sample", b"s", time.monotonic() + 10.0)
        _wait_file(result)
        observed = None
        pending = 0
        end = time.monotonic() + 10.0
        while time.monotonic() < end:
            try:
                reply = server.poll_reply()
                if reply is not None:
                    pytest.fail("reply returned after peer closed pipe")
            except OSError as exc:
                observed = exc
                break
            pending += 1
            time.sleep(0.001)
        assert isinstance(observed, OSError)
        assert server.finished is False


def test_real_observer_stalled_observer_does_not_block_owner_and_expiry(tmp_path: Path) -> None:
    body = """
with observer.ObserverChannelClient(PIPE_NAME) as client:
    time.sleep(3.0)
finish({"done": True})
"""
    with _session(tmp_path, body, name="stalled.py") as (owner, server, _):
        _wait_accepted(server)
        deadline = time.monotonic() + 0.35
        started = time.monotonic()
        request = server.offer("sample", b"S" * 4096, deadline)
        assert server._outstanding is request
        assert time.monotonic() - started < 1.0
        pending = 0
        while True:
            started = time.monotonic()
            try:
                reply = server.poll_reply()
            except OSError:
                break
            assert reply is None
            assert time.monotonic() - started < 1.0
            pending += 1
            if time.monotonic() >= deadline:
                pytest.fail("poll_reply did not fail closed at expiry")
            time.sleep(0.005)
        assert pending >= 1
        assert time.monotonic() >= deadline
        assert server._faulted is True and server.finished is False
        with pytest.raises(OSError):
            server.poll_reply()
        with pytest.raises(OSError):
            server.offer("sample", b"", time.monotonic() + 5.0)


def test_real_observer_expiry_before_offer_and_late_reply(tmp_path: Path) -> None:
    waiting = """
with observer.ObserverChannelClient(PIPE_NAME) as client:
    time.sleep(2.0)
finish({"done": True})
"""
    with _session(tmp_path, waiting, name="preoffer.py") as (owner, server, _):
        _wait_accepted(server)
        with pytest.raises(OSError):
            server.offer("sample", b"", time.monotonic() - 1.0)
        assert server._outstanding is None
        assert server._faulted is True

    late = """
with observer.ObserverChannelClient(PIPE_NAME) as client:
    request = recv_request(client)
    time.sleep(0.35)
    try:
        client.reply(request, b"late")
    except OSError:
        finish({"rejected": True})
    else:
        finish({"rejected": False})
"""
    with _session(tmp_path, late, name="latereply.py") as (owner, server, result):
        _wait_accepted(server)
        deadline = time.monotonic() + 0.2
        server.offer("sample", b"", deadline)
        observed: OSError | None = None
        end = time.monotonic() + 10.0
        while time.monotonic() < end:
            try:
                reply = server.poll_reply()
                if reply is not None:
                    pytest.fail("late reply was accepted")
            except OSError as exc:
                observed = exc
                break
            time.sleep(0.002)
        assert isinstance(observed, OSError)
        assert server.finished is False
        assert owner.wait_exit(15.0) == 0
        assert json.loads(result.read_text(encoding="utf-8")) == {"rejected": True}


def test_real_observer_client_rejects_expired_request_and_wrong_thread(tmp_path: Path) -> None:
    expired = """
with observer.ObserverChannelClient(PIPE_NAME) as client:
    time.sleep(0.3)
    try:
        client.try_receive()
    except OSError:
        finish({"rejected": True})
    else:
        finish({"rejected": False})
"""
    with _session(tmp_path, expired, name="expiredrequest.py") as (owner, server, result):
        _wait_accepted(server)
        server.offer("sample", b"", time.monotonic() + 0.15)
        assert owner.wait_exit(15.0) == 0
        assert json.loads(result.read_text(encoding="utf-8")) == {"rejected": True}
        with pytest.raises(OSError):
            server.poll_reply()
        assert server.finished is False

    wrong_thread = """
with observer.ObserverChannelClient(PIPE_NAME) as client:
    seen = []
    def worker():
        try:
            client.try_receive()
        except OSError:
            seen.append("OSError")
        else:
            seen.append("accepted")
    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(5.0)
    assert seen == ["OSError"]
    try:
        client.try_receive()
    except OSError:
        finish({"rejected": True, "faulted": bool(client._faulted)})
    else:
        finish({"rejected": False, "faulted": bool(client._faulted)})
"""
    script, result = _write_child(tmp_path, wrong_thread, name="wrongthread.py")
    with jobs.JobOwner(CAP) as owner:
        with observer.ObserverChannelServer(owner) as server:
            owner.launch_suspended(
                str(script), (server.pipe_name,), deadline=time.monotonic() + 20.0
            )
            owner.resume()
            _wait_accepted(server)
            assert owner.wait_exit(15.0) == 0
            assert json.loads(result.read_text(encoding="utf-8")) == {
                "rejected": True,
                "faulted": True,
            }
            assert server.authenticated is True and server.finished is False


def test_real_observer_server_reentrant_call_faults_without_outstanding(tmp_path: Path) -> None:
    body = """
with observer.ObserverChannelClient(PIPE_NAME) as client:
    time.sleep(2.0)
finish({"done": True})
"""
    with _session(tmp_path, body, name="reentrant.py") as (owner, server, _):
        _wait_accepted(server)
        original_write = observer._write_message

        def reentrant_write(handle: int, data: bytes) -> None:
            rejected = False
            try:
                server.offer("event", b"", time.monotonic() + 5.0)
            except OSError:
                rejected = True
            assert rejected is True
            return original_write(handle, data)

        observer._write_message = reentrant_write
        try:
            with pytest.raises(OSError):
                server.offer("sample", b"", time.monotonic() + 5.0)
        finally:
            observer._write_message = original_write
        assert server._outstanding is None
        assert server._faulted is True
        with pytest.raises(OSError):
            server.offer("sample", b"", time.monotonic() + 5.0)


def test_real_observer_server_wrong_thread_and_reentry_rejected() -> None:
    with jobs.JobOwner(CAP) as owner:
        server = observer.ObserverChannelServer(owner)
        with server:
            seen: list[str] = []

            def worker() -> None:
                try:
                    server.poll_accept()
                except OSError:
                    seen.append("OSError")
                else:
                    seen.append("accepted")

            thread = threading.Thread(target=worker)
            thread.start()
            thread.join(5.0)
            assert seen == ["OSError"]
            assert server._faulted is True
            with pytest.raises(OSError):
                server.offer("sample", b"", time.monotonic() + 5.0)
        with pytest.raises(RuntimeError):
            server.__enter__()
        with pytest.raises(OSError):
            server.offer("sample", b"", time.monotonic() + 5.0)


# ---------------------------------------------------------------------------
# Raw wire hostile traffic
# ---------------------------------------------------------------------------


_RESPONSE_MODES = (
    "short",
    "trailing",
    "huge",
    "wrong_sequence",
    "wrong_binding",
    "wrong_operation",
    "wrong_deadline",
    "duplicate",
)


@pytest.mark.parametrize("mode", _RESPONSE_MODES)
def test_real_observer_rejects_hostile_reply_frames(tmp_path: Path, mode: str) -> None:
    body = f"""
handle = raw_open(PIPE_NAME)
binding = raw_binding(PIPE_NAME)
try:
    request = raw_wait_message(handle, time.monotonic() + 15.0)
    version, direction, op_code, sequence, req_binding, deadline, payload_len = struct.unpack(
        "!BBBQ16sdH", request[: observer.ENVELOPE_SIZE]
    )
    assert (version, direction, sequence, op_code) == (1, 1, 1, 1)
    assert req_binding == binding and deadline > time.monotonic()
    payload = b"r"
    frame = raw_frame(2, op_code, sequence, binding, deadline, payload)
    if {mode!r} == "short":
        written = [raw_write(handle, b"bad")]
    elif {mode!r} == "trailing":
        written = [raw_write(handle, frame + b"x")]
    elif {mode!r} == "huge":
        written = [raw_write(handle, b"x" * (observer.ENVELOPE_SIZE + observer.MAX_PAYLOAD + 1))]
    elif {mode!r} == "wrong_sequence":
        written = [raw_write(handle, raw_frame(2, op_code, sequence + 1, binding, deadline, payload))]
    elif {mode!r} == "wrong_binding":
        written = [raw_write(handle, raw_frame(2, op_code, sequence, b"W" * 16, deadline, payload))]
    elif {mode!r} == "wrong_operation":
        written = [raw_write(handle, raw_frame(2, 2, sequence, binding, deadline, payload))]
    elif {mode!r} == "wrong_deadline":
        written = [raw_write(handle, raw_frame(2, op_code, sequence, binding, deadline + 1.0, payload))]
    else:
        written = [raw_write(handle, frame), raw_write(handle, frame)]
    finish({{"mode": {mode!r}, "written": [[bool(w[0]), w[1]] for w in written]}})
    wait_file(RESULT_PATH + ".release", 5.0)
finally:
    raw_close(handle)
"""
    with _session(tmp_path, body, raw=True, name=f"reply-{mode}.py") as (owner, server, result):
        _wait_accepted(server)
        request = server.offer("sample", b"q", time.monotonic() + 10.0)
        assert request.sequence == 1
        _wait_file(result)
        observed: OSError | None = None
        try:
            end = time.monotonic() + 10.0
            while time.monotonic() < end:
                try:
                    reply = server.poll_reply()
                    if reply is not None:
                        pytest.fail(f"hostile reply accepted: {mode}")
                except OSError as exc:
                    observed = exc
                    break
                time.sleep(0.001)
        finally:
            Path(str(result) + ".release").write_text("go", encoding="utf-8")
        assert isinstance(observed, OSError)
        assert server._faulted is True and server.finished is False
        assert owner.wait_exit(15.0) == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["mode"] == mode
        assert all(item[0] for item in data["written"])


def test_real_observer_rejects_unsolicited_queued_reply_before_offer(tmp_path: Path) -> None:
    body = """
handle = raw_open(PIPE_NAME)
binding = raw_binding(PIPE_NAME)
frame = raw_frame(2, 1, 1, binding, time.monotonic() + 10.0, b"early")
ok, count, error = raw_write(handle, frame)
finish({"written": [bool(ok), count]})
wait_file(RESULT_PATH + ".release", 5.0)
raw_close(handle)
"""
    with _session(tmp_path, body, raw=True, name="unsolicited.py") as (owner, server, result):
        _wait_accepted(server)
        _wait_file(result)
        assert json.loads(result.read_text(encoding="utf-8")) == {"written": [True, len(b"early") + observer.ENVELOPE_SIZE]}
        with pytest.raises(OSError):
            server.offer("sample", b"", time.monotonic() + 10.0)
        assert server._outstanding is None and server._faulted is True
        Path(str(result) + ".release").write_text("go", encoding="utf-8")
        assert owner.wait_exit(15.0) == 0


# ---------------------------------------------------------------------------
# Revision 1: thread identity before acquisition and terminal receipt
# ---------------------------------------------------------------------------


def test_observer_thread_identity_acquired_before_endpoint_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fatal = MemoryError("thread setup")

    def raise_fatal() -> int:
        raise fatal

    with monkeypatch.context() as patch:
        patch.setattr(observer.threading, "get_ident", raise_fatal)
        server = observer.ObserverChannelServer(None)
        with pytest.raises(MemoryError) as caught_server:
            server.__enter__()
        assert caught_server.value is fatal
        assert server._pipe is None and server._closed is True and server._thread_id is None
        with pytest.raises(RuntimeError):
            server.__enter__()
        with pytest.raises(OSError):
            server.poll_accept()

        client = observer.ObserverChannelClient(channel._PIPE_PREFIX + "0" * 32)
        with pytest.raises(MemoryError) as caught_client:
            client.__enter__()
        assert caught_client.value is fatal
        assert client._pipe is None and client._closed is True and client._thread_id is None
        with pytest.raises(RuntimeError):
            client.__enter__()
        with pytest.raises(OSError):
            client.try_receive()


def test_real_observer_receipt_after_delayed_owner_polling(tmp_path: Path) -> None:
    body = """
with observer.ObserverChannelClient(PIPE_NAME) as client:
    request = recv_request(client)
    assert request.operation == "close" and request.sequence == 1
    assert client.finished is False and client.receipt_confirmed is False
    assert client.reply(request, b"done") is None
    assert client.finished is True and client.receipt_confirmed is False
    with open(RESULT_PATH + ".replied", "w", encoding="utf-8") as handle:
        handle.write("replied")
    assert client.poll_receipt() is None
    assert client.finished is True and client.receipt_confirmed is False
    with open(RESULT_PATH + ".pending", "w", encoding="utf-8") as handle:
        handle.write("pending")
    end = time.monotonic() + 10.0
    confirmed = False
    while time.monotonic() < end:
        value = client.poll_receipt()
        if value is True:
            confirmed = True
            break
        assert value is None
        time.sleep(0.001)
    assert confirmed is True
    assert client.finished is True and client.receipt_confirmed is True
    finish({"confirmed": True, "finished": bool(client.finished), "receipt": bool(client.receipt_confirmed)})
"""
    with _session(tmp_path, body, name="receipt-delayed.py") as (owner, server, result):
        _wait_accepted(server)
        deadline = time.monotonic() + 10.0
        request = server.offer("close", b"request-close", deadline)
        _wait_file(Path(str(result) + ".replied"))
        _wait_file(Path(str(result) + ".pending"))
        assert server._outstanding is request and server.finished is False
        reply = _wait_reply(server)
        assert reply.request is request and reply.payload == b"done"
        assert server.finished is True
        assert owner.wait_exit(15.0) == 0
        assert json.loads(result.read_text(encoding="utf-8")) == {
            "confirmed": True,
            "finished": True,
            "receipt": True,
        }
        assert server.finished is True


@pytest.mark.parametrize("mode", ["absent", "malformed", "duplicate"])
def test_real_observer_rejects_missing_malformed_or_duplicate_receipt(
    tmp_path: Path, mode: str
) -> None:
    body = """
with observer.ObserverChannelClient(PIPE_NAME) as client:
    request = recv_request(client)
    assert request.operation == "close"
    assert client.reply(request, b"done") is None
    assert client.finished is True and client.receipt_confirmed is False
    rejected = False
    accepted = False
    pending = 0
    end = time.monotonic() + 10.0
    while time.monotonic() < end:
        try:
            value = client.poll_receipt()
        except OSError:
            rejected = True
            break
        if value is True:
            accepted = True
            break
        pending += 1
        time.sleep(0.001)
    finish({"rejected": rejected, "accepted": accepted, "pending": pending, "receipt": bool(client.receipt_confirmed)})
"""
    with _session(tmp_path, body, name=f"receipt-{mode}.py") as (owner, server, result):
        _wait_accepted(server)
        deadline = time.monotonic() + (0.6 if mode == "absent" else 10.0)
        original_write = observer._write_message

        def patched_write(handle: int, data: bytes) -> None:
            if data[1] != observer._DIRECTION_RECEIPT:
                return original_write(handle, data)
            if mode == "absent":
                return None
            if mode == "malformed":
                return original_write(handle, data + b"x")
            original_write(handle, data)
            return original_write(handle, data)

        observer._write_message = patched_write
        try:
            request = server.offer("close", b"q", deadline)
            reply = _wait_reply(server)
        finally:
            observer._write_message = original_write
        assert reply.request is request and reply.payload == b"done"
        assert server.finished is True
        assert owner.wait_exit(15.0) == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["rejected"] is True and data["accepted"] is False
        assert data["receipt"] is False


def test_real_observer_rejects_expired_receipt(tmp_path: Path) -> None:
    body = """
with observer.ObserverChannelClient(PIPE_NAME) as client:
    request = recv_request(client)
    assert request.operation == "close"
    assert client.reply(request, b"done") is None
    with open(RESULT_PATH + ".replied", "w", encoding="utf-8") as handle:
        handle.write("replied")
    time.sleep(0.95)
    try:
        value = client.poll_receipt()
    except OSError:
        finish({"rejected": True, "receipt": bool(client.receipt_confirmed)})
    else:
        finish({"rejected": False, "value": value, "receipt": bool(client.receipt_confirmed)})
"""
    with _session(tmp_path, body, name="receipt-expired.py") as (owner, server, result):
        _wait_accepted(server)
        deadline = time.monotonic() + 0.8
        request = server.offer("close", b"q", deadline)
        _wait_file(Path(str(result) + ".replied"))
        reply = _wait_reply(server)
        assert reply.request is request and server.finished is True
        assert owner.wait_exit(15.0) == 0
        assert json.loads(result.read_text(encoding="utf-8")) == {
            "rejected": True,
            "receipt": False,
        }


def test_real_observer_receipt_wait_rejects_server_disconnect(tmp_path: Path) -> None:
    body = """
with observer.ObserverChannelClient(PIPE_NAME) as client:
    request = recv_request(client)
    assert request.operation == "close"
    assert client.reply(request, b"done") is None
    with open(RESULT_PATH + ".replied", "w", encoding="utf-8") as handle:
        handle.write("replied")
    rejected = False
    pending = 0
    end = time.monotonic() + 10.0
    while time.monotonic() < end:
        try:
            value = client.poll_receipt()
        except OSError:
            rejected = True
            break
        if value is True:
            break
        pending += 1
        time.sleep(0.001)
    finish({"rejected": rejected, "pending": pending, "receipt": bool(client.receipt_confirmed)})
"""
    script, result = _write_child(tmp_path, body, name="receipt-disconnect.py")
    with jobs.JobOwner(CAP) as owner:
        with observer.ObserverChannelServer(owner) as server:
            owner.launch_suspended(
                str(script), (server.pipe_name,), deadline=time.monotonic() + 20.0
            )
            owner.resume()
            _wait_accepted(server)
            server.offer("close", b"q", time.monotonic() + 10.0)
            _wait_file(Path(str(result) + ".replied"))
        assert owner.wait_exit(15.0) == 0
        data = json.loads(result.read_text(encoding="utf-8"))
        assert data["rejected"] is True and data["receipt"] is False


def test_real_observer_close_reply_from_exited_observer_denied(tmp_path: Path) -> None:
    body = """
with observer.ObserverChannelClient(PIPE_NAME) as client:
    request = recv_request(client)
    assert request.operation == "close"
    assert client.reply(request, b"done") is None
finish({"replied": True})
"""
    with _session(tmp_path, body, name="dead-close.py") as (owner, server, result):
        _wait_accepted(server)
        server.offer("close", b"q", time.monotonic() + 10.0)
        assert owner.wait_exit(15.0) == 0
        assert json.loads(result.read_text(encoding="utf-8")) == {"replied": True}
        observed: OSError | None = None
        try:
            reply = server.poll_reply()
            if reply is not None:
                pytest.fail("prematurely exited observer was admitted")
        except OSError as exc:
            observed = exc
        assert isinstance(observed, OSError)
        assert server.finished is False
