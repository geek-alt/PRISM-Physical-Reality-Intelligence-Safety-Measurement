"""PRISM-TASK-0040 Part B: authenticated supervision channel between 0039 owner and invocation.

One fresh local message pipe per trusted invocation, standard library only. The owner side
(ChannelServer) creates the first/only pipe instance with an explicit current-user DACL,
rejects remote clients and never inherits the handle. The invocation survives through
ChannelClient. Both sides authenticate the connected peer from OS process handles (not
self-reported identities), hold those handles and recheck liveness/identity around traffic.

Fixed 36-byte non-pickle frames carry only version, direction, invocation binding (random
per-pipe identifier), request sequence, event, kind and binary64 absolute monotonic deadline.
No payload, paths, policy data or reason text cross this channel. Receive never grants:
ChannelServer.approve explicitly acknowledges the exact outstanding request after the owner
checks it and after peer/deadline/pipelining are rechecked. Finish ends traffic, not proof of
clean drain. Semantic order, stage-specific budgets, durable approval, resource probes, log
bounds and the independent enforcement loop belong to later supervisor work; this module only
supplies the channel and the synchronous Part A adapter callable.
"""

from __future__ import annotations

import ctypes
import math
import os
import secrets
import struct
import sys
import time
from dataclasses import dataclass
from typing import Any

__all__ = ("ChannelClient", "ChannelServer", "Request", "FRAME_SIZE")

FRAME_VERSION = 1
FRAME_SIZE = 36
_FRAME = struct.Struct("!BBBBQ16sd")
_MAX_SEQUENCE = (1 << 64) - 1
_PIPE_BUFFER = 128
_OBSERVER_PIPE_BUFFER = 8192
_PIPE_PREFIX = "\\\\.\\pipe\\prism-supervision-"
_CLIENT_POLL_S = 0.001

_DIRECTION_REQUEST = 1
_DIRECTION_REPLY = 2

_EVENTS = (
    "position",
    "unit_exit",
    "worker_start",
    "worker_ready",
    "worker_return",
    "reconstruct",
    "motion",
    "finish",
)
_EVENT_TO_CODE = {name: index + 1 for index, name in enumerate(_EVENTS)}
_CODE_TO_EVENT = {index + 1: name for index, name in enumerate(_EVENTS)}
_KIND_TO_CODE = {"action": 1, "reference": 2}
_CODE_TO_KIND = {1: "action", 2: "reference"}

_AUTH_FAILED = "channel peer authentication failed"
_CLEANUP_FAILED = "channel cleanup failed"

_EOF = object()

if sys.platform == "win32":
    from ctypes import wintypes

    _K32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ADVAPI32 = ctypes.WinDLL("advapi32", use_last_error=True)

    _HANDLE_FLAG_INHERIT = 0x00000001
    _INVALID_HANDLE = (1 << 64) - 1
    _ERROR_INSUFFICIENT_BUFFER = 122
    _ERROR_BROKEN_PIPE = 109
    _ERROR_NO_DATA = 232
    _ERROR_PIPE_NOT_CONNECTED = 233
    _ERROR_MORE_DATA = 234
    _ERROR_PIPE_CONNECTED = 535
    _ERROR_PIPE_LISTENING = 536
    _WAIT_OBJECT_0 = 0x00000000
    _WAIT_TIMEOUT = 0x00000102
    _WAIT_FAILED = 0xFFFFFFFF
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x00001000
    _SYNCHRONIZE = 0x00100000
    _GENERIC_READ = 0x80000000
    _GENERIC_WRITE = 0x40000000
    _OPEN_EXISTING = 3
    _PIPE_ACCESS_DUPLEX = 0x00000003
    _FILE_FLAG_FIRST_PIPE_INSTANCE = 0x00080000
    _PIPE_TYPE_MESSAGE = 0x00000004
    _PIPE_READMODE_MESSAGE = 0x00000002
    _PIPE_NOWAIT = 0x00000001
    _PIPE_REJECT_REMOTE_CLIENTS = 0x00000008
    _SECURITY_SQOS_PRESENT = 0x00100000
    _SECURITY_ANONYMOUS = 0x00000000
    _TOOLHELP_SNAPSHOT_PROCESS = 0x00000002
    _TOKEN_QUERY = 0x00000008
    _TOKEN_USER = 1
    _SDDL_REVISION_1 = 1
    _MAX_SNAPSHOT_ENTRIES = 65_536
    _MAX_IMAGE_CHARS = 32_768
    _MAX_SID_TEXT = 184

    class _SECURITY_ATTRIBUTES(ctypes.Structure):
        _fields_ = [
            ("nLength", wintypes.DWORD),
            ("lpSecurityDescriptor", ctypes.c_void_p),
            ("bInheritHandle", wintypes.BOOL),
        ]

    class _PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    _K32.CreateNamedPipeW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(_SECURITY_ATTRIBUTES),
    ]
    _K32.CreateNamedPipeW.restype = wintypes.HANDLE
    _K32.ConnectNamedPipe.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    _K32.ConnectNamedPipe.restype = wintypes.BOOL
    _K32.GetNamedPipeClientProcessId.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _K32.GetNamedPipeClientProcessId.restype = wintypes.BOOL
    _K32.GetNamedPipeServerProcessId.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _K32.GetNamedPipeServerProcessId.restype = wintypes.BOOL
    _K32.SetNamedPipeHandleState.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    _K32.SetNamedPipeHandleState.restype = wintypes.BOOL
    _K32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    _K32.CreateFileW.restype = wintypes.HANDLE
    _K32.ReadFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    _K32.ReadFile.restype = wintypes.BOOL
    _K32.WriteFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    _K32.WriteFile.restype = wintypes.BOOL
    _K32.PeekNamedPipe.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    _K32.PeekNamedPipe.restype = wintypes.BOOL
    _K32.CloseHandle.argtypes = [wintypes.HANDLE]
    _K32.CloseHandle.restype = wintypes.BOOL
    _K32.GetHandleInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _K32.GetHandleInformation.restype = wintypes.BOOL
    _K32.GetCurrentProcess.argtypes = []
    _K32.GetCurrentProcess.restype = wintypes.HANDLE
    _K32.GetCurrentProcessId.argtypes = []
    _K32.GetCurrentProcessId.restype = wintypes.DWORD
    _K32.OpenProcess.argtypes = [
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    ]
    _K32.OpenProcess.restype = wintypes.HANDLE
    _K32.GetProcessId.argtypes = [wintypes.HANDLE]
    _K32.GetProcessId.restype = wintypes.DWORD
    _K32.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
    ]
    _K32.GetProcessTimes.restype = wintypes.BOOL
    _K32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _K32.WaitForSingleObject.restype = wintypes.DWORD
    _K32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _K32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    _K32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    _K32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _K32.Process32FirstW.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESSENTRY32W),
    ]
    _K32.Process32FirstW.restype = wintypes.BOOL
    _K32.Process32NextW.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESSENTRY32W),
    ]
    _K32.Process32NextW.restype = wintypes.BOOL
    _K32.IsProcessInJob.argtypes = [
        wintypes.HANDLE,
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.BOOL),
    ]
    _K32.IsProcessInJob.restype = wintypes.BOOL
    _K32.LocalFree.argtypes = [ctypes.c_void_p]
    _K32.LocalFree.restype = ctypes.c_void_p
    _ADVAPI32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    _ADVAPI32.OpenProcessToken.restype = wintypes.BOOL
    _ADVAPI32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _ADVAPI32.GetTokenInformation.restype = wintypes.BOOL
    _ADVAPI32.ConvertSidToStringSidW.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.LPWSTR),
    ]
    _ADVAPI32.ConvertSidToStringSidW.restype = wintypes.BOOL
    _ADVAPI32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(wintypes.DWORD),
    ]
    _ADVAPI32.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = wintypes.BOOL
else:
    _K32 = None
    _ADVAPI32 = None


def _require_windows() -> None:
    if sys.platform != "win32":
        raise OSError("supervision channel requires Windows")


def _now() -> float:
    return time.monotonic()


def _is_fatal_exception(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or not isinstance(exc, Exception)


def _add_note(exc: BaseException, text: str) -> None:
    try:
        exc.add_note(text)
    except Exception:
        pass


def _close_handles_checked(handles: list[int | None]) -> tuple[str | None, BaseException | None]:
    error: str | None = None
    fatal: BaseException | None = None
    for handle in handles:
        if handle is None or handle == 0:
            continue
        try:
            if not _K32.CloseHandle(handle):
                error = error or "channel handle close failed"
        except BaseException as exc:
            if _is_fatal_exception(exc):
                if fatal is None:
                    fatal = exc
            else:
                error = error or "channel handle close failed"
    return error, fatal


def _reraise_with_cleanup(
    primary: BaseException | None,
    cleanup_error: str | None,
    cleanup_fatal: BaseException | None,
    message: str,
) -> None:
    if primary is not None:
        if _is_fatal_exception(primary):
            if cleanup_error or cleanup_fatal is not None:
                _add_note(primary, "channel cleanup failed")
            if cleanup_fatal is not None and cleanup_fatal is not primary:
                _add_note(primary, "channel cleanup failed")
            raise primary
        if cleanup_fatal is not None:
            raise cleanup_fatal from primary
        if cleanup_error:
            raise OSError(message) from primary
        raise primary
    if cleanup_fatal is not None:
        raise cleanup_fatal
    if cleanup_error:
        raise OSError(message)


def _is_invalid_handle(value: Any) -> bool:
    if not value:
        return True
    try:
        return int(value) in (_INVALID_HANDLE, -1)
    except (TypeError, ValueError):
        return True


def _is_valid_identifier(ident: object) -> bool:
    if type(ident) is not str or len(ident) != 32:
        return False
    return all(ch in "0123456789abcdef" for ch in ident)


def _parse_pipe_name(pipe_name: object) -> tuple[str, bytes]:
    if type(pipe_name) is not str or not pipe_name.startswith(_PIPE_PREFIX):
        raise ValueError("invalid channel pipe name")
    ident = pipe_name[len(_PIPE_PREFIX) :]
    if not _is_valid_identifier(ident):
        raise ValueError("invalid channel pipe name")
    return ident, bytes.fromhex(ident)


def _handle_is_inheritable(handle: int) -> bool:
    flags = wintypes.DWORD(0)
    if not _K32.GetHandleInformation(handle, ctypes.byref(flags)):
        raise OSError("channel handle verification failed")
    return bool(flags.value & _HANDLE_FLAG_INHERIT)


def _current_user_sddl() -> str:
    token_value = wintypes.HANDLE()
    sid_holder = wintypes.LPWSTR()
    primary: BaseException | None = None
    sddl: str | None = None
    try:
        if not _ADVAPI32.OpenProcessToken(
            _K32.GetCurrentProcess(), _TOKEN_QUERY, ctypes.byref(token_value)
        ):
            raise OSError("channel security setup failed")
        if not token_value.value:
            raise OSError("channel security setup failed")
        token = int(token_value.value)
        size = wintypes.DWORD(0)
        if _ADVAPI32.GetTokenInformation(
            token, _TOKEN_USER, None, 0, ctypes.byref(size)
        ):
            raise OSError("channel security setup failed")
        if (
            ctypes.get_last_error() != _ERROR_INSUFFICIENT_BUFFER
            or size.value == 0
            or size.value > 65_536
        ):
            raise OSError("channel security setup failed")
        buffer = ctypes.create_string_buffer(size.value)
        if not _ADVAPI32.GetTokenInformation(
            token, _TOKEN_USER, buffer, size.value, ctypes.byref(size)
        ):
            raise OSError("channel security setup failed")
        sid_pointer = ctypes.c_void_p.from_buffer(buffer, 0).value
        if not sid_pointer:
            raise OSError("channel security setup failed")
        if not _ADVAPI32.ConvertSidToStringSidW(sid_pointer, ctypes.byref(sid_holder)):
            raise OSError("channel security setup failed")
        value = sid_holder.value
        if (
            type(value) is not str
            or not value.startswith("S-1-")
            or len(value) > _MAX_SID_TEXT
            or any(ch not in "0123456789-S" for ch in value)
        ):
            raise OSError("channel security setup failed")
        sddl = f"D:P(A;;GA;;;{value})"
    except BaseException as exc:
        primary = exc
    cleanup_error: str | None = None
    cleanup_fatal: BaseException | None = None
    if sid_holder.value:
        try:
            if _K32.LocalFree(ctypes.cast(sid_holder, ctypes.c_void_p)):
                cleanup_error = "channel security cleanup failed"
        except BaseException as exc:
            if _is_fatal_exception(exc):
                cleanup_fatal = exc
            else:
                cleanup_error = "channel security cleanup failed"
    token_handle: int | None = None
    if token_value.value:
        try:
            token_handle = int(token_value.value)
        except (TypeError, ValueError):
            token_handle = None
    if token_handle is not None:
        error, fatal = _close_handles_checked([token_handle])
        cleanup_error = cleanup_error or error
        cleanup_fatal = cleanup_fatal or fatal
    _reraise_with_cleanup(primary, cleanup_error, cleanup_fatal, "channel security setup failed")
    assert sddl is not None
    return sddl


def _create_named_pipe(buffer_size: int = _PIPE_BUFFER) -> tuple[int, str, bytes]:
    _require_windows()
    if type(buffer_size) is not int or buffer_size not in (_PIPE_BUFFER, _OBSERVER_PIPE_BUFFER):
        raise ValueError("invalid channel pipe buffer size")
    ident = secrets.token_hex(16)
    if not _is_valid_identifier(ident):
        raise OSError("channel identifier invalid")
    name = _PIPE_PREFIX + ident
    binding = bytes.fromhex(ident)
    sddl = _current_user_sddl()
    descriptor = ctypes.c_void_p()
    handle: int | None = None
    primary: BaseException | None = None
    try:
        if not _ADVAPI32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl, _SDDL_REVISION_1, ctypes.byref(descriptor), None
        ) or not descriptor.value:
            raise OSError("channel security setup failed")
        attributes = _SECURITY_ATTRIBUTES()
        attributes.nLength = ctypes.sizeof(attributes)
        attributes.lpSecurityDescriptor = descriptor
        attributes.bInheritHandle = False
        raw = _K32.CreateNamedPipeW(
            name,
            _PIPE_ACCESS_DUPLEX | _FILE_FLAG_FIRST_PIPE_INSTANCE,
            _PIPE_TYPE_MESSAGE
            | _PIPE_READMODE_MESSAGE
            | _PIPE_NOWAIT
            | _PIPE_REJECT_REMOTE_CLIENTS,
            1,
            buffer_size,
            buffer_size,
            0,
            ctypes.byref(attributes),
        )
        if _is_invalid_handle(raw):
            raise OSError("channel pipe creation failed")
        handle = int(raw)
        if _handle_is_inheritable(handle):
            raise OSError("channel pipe handle is inheritable")
    except BaseException as exc:
        primary = exc
    cleanup_error: str | None = None
    cleanup_fatal: BaseException | None = None
    if descriptor.value:
        try:
            if _K32.LocalFree(descriptor):
                cleanup_error = "channel security cleanup failed"
        except BaseException as exc:
            if _is_fatal_exception(exc):
                cleanup_fatal = exc
            else:
                cleanup_error = "channel security cleanup failed"
    if primary is not None or cleanup_error or cleanup_fatal is not None:
        error, fatal = _close_handles_checked([handle])
        cleanup_error = cleanup_error or error
        cleanup_fatal = cleanup_fatal or fatal
        _reraise_with_cleanup(primary, cleanup_error, cleanup_fatal, "channel pipe creation failed")
    assert handle is not None
    return handle, name, binding


def _connect_pipe(name: str) -> int:
    handle: int | None = None
    primary: BaseException | None = None
    try:
        raw = _K32.CreateFileW(
            name,
            _GENERIC_READ | _GENERIC_WRITE,
            0,
            None,
            _OPEN_EXISTING,
            _SECURITY_SQOS_PRESENT | _SECURITY_ANONYMOUS,
            None,
        )
        if _is_invalid_handle(raw):
            raise OSError("channel connection failed")
        handle = int(raw)
        if _handle_is_inheritable(handle):
            raise OSError("channel client handle is inheritable")
        mode = wintypes.DWORD(_PIPE_READMODE_MESSAGE | _PIPE_NOWAIT)
        if not _K32.SetNamedPipeHandleState(handle, ctypes.byref(mode), None, None):
            raise OSError("channel connection failed")
    except BaseException as exc:
        primary = exc
    if primary is not None:
        error, fatal = _close_handles_checked([handle])
        _reraise_with_cleanup(primary, error, fatal, "channel connection failed")
    assert handle is not None
    return handle


def _connect_step(handle: int) -> bool:
    if _K32.ConnectNamedPipe(handle, None):
        return True
    code = int(ctypes.get_last_error())
    if code == _ERROR_PIPE_CONNECTED:
        return True
    if code == _ERROR_PIPE_LISTENING:
        return False
    if code == _ERROR_NO_DATA:
        raise OSError("channel connection lost before authentication")
    raise OSError("channel accept failed")


def _named_pipe_client_pid(handle: int) -> int:
    pid = wintypes.DWORD(0)
    if not _K32.GetNamedPipeClientProcessId(handle, ctypes.byref(pid)):
        raise OSError("channel peer query failed")
    if pid.value <= 0:
        raise OSError("channel peer query failed")
    return int(pid.value)


def _named_pipe_server_pid(handle: int) -> int:
    pid = wintypes.DWORD(0)
    if not _K32.GetNamedPipeServerProcessId(handle, ctypes.byref(pid)):
        raise OSError("channel peer query failed")
    if pid.value <= 0:
        raise OSError("channel peer query failed")
    return int(pid.value)


def _open_process(pid: int) -> int:
    raw = _K32.OpenProcess(
        _PROCESS_QUERY_LIMITED_INFORMATION | _SYNCHRONIZE, False, pid
    )
    if _is_invalid_handle(raw):
        raise OSError("channel process identity query failed")
    return int(raw)


def _process_id(handle: int) -> int:
    pid = int(_K32.GetProcessId(handle))
    if pid <= 0:
        raise OSError("channel process identity query failed")
    return pid


def _creation_time(handle: int) -> int:
    creation = wintypes.FILETIME()
    exit_time = wintypes.FILETIME()
    kernel_time = wintypes.FILETIME()
    user_time = wintypes.FILETIME()
    if not _K32.GetProcessTimes(
        handle,
        ctypes.byref(creation),
        ctypes.byref(exit_time),
        ctypes.byref(kernel_time),
        ctypes.byref(user_time),
    ):
        raise OSError("channel process identity query failed")
    value = (int(creation.dwHighDateTime) << 32) | int(creation.dwLowDateTime)
    if value <= 0:
        raise OSError("channel process identity query failed")
    return value


def _alive(handle: int) -> bool:
    result = int(_K32.WaitForSingleObject(handle, 0))
    if result == _WAIT_FAILED:
        raise OSError("channel process wait failed")
    return result == _WAIT_TIMEOUT


def _process_in_job(job: int, process: int) -> bool:
    contained = wintypes.BOOL(0)
    if not _K32.IsProcessInJob(process, job, ctypes.byref(contained)):
        raise OSError("channel job membership query failed")
    return bool(contained.value)


def _query_image_path(handle: int) -> str:
    buffer = ctypes.create_unicode_buffer(_MAX_IMAGE_CHARS)
    size = wintypes.DWORD(len(buffer))
    if not _K32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
        raise OSError("channel process image query failed")
    if size.value <= 0 or size.value >= len(buffer):
        raise OSError("channel process image query failed")
    return buffer.value


def _same_image(handle: int, expected: str) -> bool:
    if type(expected) is not str or not expected:
        raise OSError("channel process image query failed")
    actual = _query_image_path(handle)
    try:
        actual_path = os.path.normcase(os.path.realpath(actual))
        expected_path = os.path.normcase(os.path.realpath(expected))
    except (OSError, ValueError) as exc:
        raise OSError("channel process image query failed") from exc
    if not actual_path or not expected_path:
        raise OSError("channel process image query failed")
    return actual_path == expected_path


def _parent_pids(pids: set[int]) -> dict[int, int]:
    snapshot: int | None = None
    primary: BaseException | None = None
    result: dict[int, int] | None = None
    try:
        raw = _K32.CreateToolhelp32Snapshot(_TOOLHELP_SNAPSHOT_PROCESS, 0)
        if _is_invalid_handle(raw):
            raise OSError("channel process ancestry query failed")
        snapshot = int(raw)
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(entry)
        if not _K32.Process32FirstW(snapshot, ctypes.byref(entry)):
            raise OSError("channel process ancestry query failed")
        found: dict[int, int] = {}
        for _ in range(_MAX_SNAPSHOT_ENTRIES):
            pid = int(entry.th32ProcessID)
            if pid in pids:
                found[pid] = int(entry.th32ParentProcessID)
                if len(found) == len(pids):
                    break
            if not _K32.Process32NextW(snapshot, ctypes.byref(entry)):
                break
        if set(found) != pids:
            raise OSError("channel process ancestry incomplete")
        result = found
    except BaseException as exc:
        primary = exc
    cleanup_error, cleanup_fatal = _close_handles_checked([snapshot])
    if primary is not None or cleanup_error or cleanup_fatal is not None:
        _reraise_with_cleanup(
            primary, cleanup_error, cleanup_fatal, "channel process ancestry query failed"
        )
    assert result is not None
    return result


def _read_message(handle: int) -> Any:
    buffer = ctypes.create_string_buffer(FRAME_SIZE + 1)
    count = wintypes.DWORD(0)
    if not _K32.ReadFile(
        handle,
        ctypes.cast(buffer, ctypes.c_void_p),
        FRAME_SIZE + 1,
        ctypes.byref(count),
        None,
    ):
        code = int(ctypes.get_last_error())
        if code == _ERROR_NO_DATA:
            return None
        if code in (_ERROR_BROKEN_PIPE, _ERROR_PIPE_NOT_CONNECTED):
            return _EOF
        if code == _ERROR_MORE_DATA:
            raise OSError("invalid channel frame length")
        raise OSError("channel read failed")
    length = int(count.value)
    if length != FRAME_SIZE:
        raise OSError("invalid channel frame length")
    return buffer.raw[:length]


def _write_message(handle: int, data: bytes) -> None:
    if type(data) is not bytes or len(data) != FRAME_SIZE:
        raise OSError("invalid channel frame length")
    buffer = (ctypes.c_char * len(data)).from_buffer_copy(data)
    written = wintypes.DWORD(0)
    if not _K32.WriteFile(
        handle,
        ctypes.cast(buffer, ctypes.c_void_p),
        len(data),
        ctypes.byref(written),
        None,
    ):
        raise OSError("channel write failed")
    if int(written.value) != len(data):
        raise OSError("channel write incomplete")


def _peek_available(handle: int) -> int:
    available = wintypes.DWORD(0)
    if not _K32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(available), None):
        code = int(ctypes.get_last_error())
        if code in (_ERROR_BROKEN_PIPE, _ERROR_PIPE_NOT_CONNECTED, _ERROR_NO_DATA):
            raise OSError("channel peer disconnected")
        raise OSError("channel peek failed")
    return int(available.value)


def _encode_frame(
    *,
    direction: int,
    event: str,
    kind: str,
    sequence: int,
    binding: bytes,
    deadline: float,
) -> bytes:
    if direction not in (_DIRECTION_REQUEST, _DIRECTION_REPLY):
        raise OSError("invalid channel frame")
    if type(event) is not str or event not in _EVENT_TO_CODE:
        raise OSError("invalid channel frame")
    if type(kind) is not str or kind not in _KIND_TO_CODE:
        raise OSError("invalid channel frame")
    if type(sequence) is not int or sequence < 1 or sequence > _MAX_SEQUENCE:
        raise OSError("invalid channel frame")
    if type(binding) is not bytes or len(binding) != 16:
        raise OSError("invalid channel frame")
    if type(deadline) is not float or not math.isfinite(deadline) or not (deadline > 0.0):
        raise OSError("invalid channel frame")
    return _FRAME.pack(
        FRAME_VERSION,
        direction,
        _EVENT_TO_CODE[event],
        _KIND_TO_CODE[kind],
        sequence,
        binding,
        deadline,
    )


def _decode_frame(raw: bytes) -> tuple[int, int, str, str, int, bytes, float]:
    if type(raw) is not bytes or len(raw) != FRAME_SIZE:
        raise OSError("invalid channel frame")
    version, direction, event_code, kind_code, sequence, binding, deadline = _FRAME.unpack(raw)
    if version != FRAME_VERSION or direction not in (_DIRECTION_REQUEST, _DIRECTION_REPLY):
        raise OSError("invalid channel frame")
    event = _CODE_TO_EVENT.get(event_code)
    kind = _CODE_TO_KIND.get(kind_code)
    if event is None or kind is None:
        raise OSError("invalid channel frame")
    if sequence < 1 or sequence > _MAX_SEQUENCE:
        raise OSError("invalid channel frame")
    if type(binding) is not bytes or len(binding) != 16:
        raise OSError("invalid channel frame")
    if not math.isfinite(deadline) or not (deadline > 0.0):
        raise OSError("invalid channel frame")
    return version, direction, event, kind, sequence, binding, deadline


@dataclass(frozen=True, slots=True)
class Request:
    """Validated outstanding request exposed to the owner; carries no payload or path."""

    sequence: int
    event: str
    kind: str
    deadline: float


class ChannelServer:
    """Single-use owner side of one authenticated supervision channel."""

    __slots__ = (
        "_job",
        "_pipe",
        "_client_handle",
        "_pipe_name",
        "_binding",
        "_entered",
        "_closed",
        "_authenticated",
        "_faulted",
        "_finished",
        "_approving",
        "_next_sequence",
        "_outstanding",
        "_client_pid",
        "_client_creation",
        "_root_pid",
        "_root_creation",
    )

    def __init__(self, job: Any) -> None:
        self._job = job
        self._pipe: int | None = None
        self._client_handle: int | None = None
        self._pipe_name: str | None = None
        self._binding: bytes | None = None
        self._entered = False
        self._closed = False
        self._authenticated = False
        self._faulted = False
        self._finished = False
        self._approving = False
        self._next_sequence = 1
        self._outstanding: Request | None = None
        self._client_pid: int | None = None
        self._client_creation: int | None = None
        self._root_pid: int | None = None
        self._root_creation: int | None = None

    def _new_pipe(self) -> tuple[int, str, bytes]:
        return _create_named_pipe()

    def __enter__(self) -> "ChannelServer":
        if self._entered or self._closed:
            raise RuntimeError("channel server is single-use")
        try:
            handle, name, binding = self._new_pipe()
        except BaseException as exc:
            self._closed = True
            if _is_fatal_exception(exc) or isinstance(exc, OSError):
                raise
            raise OSError("channel pipe creation failed") from exc
        self._pipe = handle
        self._pipe_name = name
        self._binding = binding
        self._entered = True
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        if not self._entered or self._closed:
            return False
        self._closed = True
        error, fatal = self._cleanup()
        if fatal is not None:
            if exc is not None:
                if _is_fatal_exception(exc):
                    _add_note(exc, "channel cleanup failed")
                    return False
                raise fatal from exc
            raise fatal
        if error is not None:
            if exc is not None:
                if _is_fatal_exception(exc):
                    _add_note(exc, "channel cleanup failed")
                    return False
                raise OSError(_CLEANUP_FAILED) from exc
            raise OSError(_CLEANUP_FAILED)
        return False

    def _cleanup(self) -> tuple[str | None, BaseException | None]:
        handles = [self._pipe, self._client_handle]
        self._pipe = None
        self._client_handle = None
        return _close_handles_checked(handles)

    @property
    def pipe_name(self) -> str:
        if not self._entered or self._pipe_name is None:
            raise RuntimeError("channel server is not active")
        return self._pipe_name

    @property
    def authenticated(self) -> bool:
        return self._authenticated

    @property
    def finished(self) -> bool:
        return self._finished

    def _require_interpreter_handle(self) -> int:
        if not self._entered or self._closed:
            raise OSError("channel server is not active")
        if not self._authenticated:
            raise OSError("channel not authenticated")
        handle = self._client_handle
        if handle is None or self._client_pid is None or self._client_creation is None:
            raise OSError("channel peer unavailable")
        if _process_id(handle) != self._client_pid:
            raise OSError("channel peer identity mismatch")
        if _creation_time(handle) != self._client_creation:
            raise OSError("channel peer identity mismatch")
        return handle

    def interpreter_identity(self) -> tuple[int, int]:
        """Read-only held (pid, creation_time) of the authenticated interpreter; no handle."""
        handle = self._require_interpreter_handle()
        creation = self._client_creation
        if creation is None:
            raise OSError("channel peer unavailable")
        return _process_id(handle), creation

    def interpreter_signaled(self) -> bool:
        """Read-only held-handle signal check of the authenticated interpreter."""
        handle = self._require_interpreter_handle()
        result = int(_K32.WaitForSingleObject(handle, 0))
        if result == _WAIT_FAILED:
            raise OSError("channel peer wait failed")
        if result == _WAIT_OBJECT_0:
            return True
        if result == _WAIT_TIMEOUT:
            return False
        raise OSError("channel peer wait failed")

    def _require_active(self) -> None:
        if not self._entered or self._closed:
            raise OSError("channel server is not active")
        if self._faulted:
            raise OSError("channel server faulted")

    def poll_accept(self) -> bool:
        self._require_active()
        if self._authenticated:
            return True
        if self._pipe is None:
            self._faulted = True
            raise OSError("channel server faulted")
        try:
            connected = _connect_step(self._pipe)
        except BaseException as exc:
            self._faulted = True
            error, fatal = self._cleanup()
            if _is_fatal_exception(exc):
                if error or fatal is not None:
                    _add_note(exc, "channel cleanup failed")
                if fatal is not None and fatal is not exc:
                    _add_note(exc, "channel cleanup failed")
                raise
            if fatal is not None:
                raise fatal from exc
            if isinstance(exc, OSError):
                if error:
                    _add_note(exc, "channel cleanup failed")
                raise
            raise OSError("channel accept failed") from exc
        if not connected:
            return False
        try:
            self._authenticate()
        except BaseException as exc:
            self._faulted = True
            self._authenticated = False
            error, fatal = self._cleanup()
            if _is_fatal_exception(exc):
                if error or fatal is not None:
                    _add_note(exc, "channel cleanup failed")
                if fatal is not None and fatal is not exc:
                    _add_note(exc, "channel cleanup failed")
                raise
            if fatal is not None:
                raise fatal from exc
            if isinstance(exc, OSError):
                if error:
                    _add_note(exc, "channel cleanup failed")
                raise
            raise OSError(_AUTH_FAILED) from exc
        return True

    def _authenticate(self) -> None:
        try:
            self._authenticate_inner()
        except BaseException as exc:
            if _is_fatal_exception(exc) or isinstance(exc, OSError):
                raise
            raise OSError(_AUTH_FAILED) from exc

    def _authenticate_inner(self) -> None:
        job = self._job
        if job is None or not callable(getattr(job, "identity", None)) or not callable(
            getattr(job, "sample", None)
        ):
            raise OSError(_AUTH_FAILED)
        root_identity = job.identity()
        root_pid = int(root_identity.pid)
        root_creation = int(root_identity.creation_time)
        if root_pid <= 0 or root_creation <= 0:
            raise OSError(_AUTH_FAILED)
        job_handle = getattr(job, "_job", None)
        if type(job_handle) is not int or job_handle <= 0:
            raise OSError(_AUTH_FAILED)
        client_pid = _named_pipe_client_pid(self._pipe)
        if client_pid <= 0 or client_pid == root_pid or client_pid == os.getpid():
            raise OSError(_AUTH_FAILED)
        expected_base = getattr(sys, "_base_executable", None)
        expected_launcher = getattr(sys, "executable", None)
        if type(expected_base) is not str or type(expected_launcher) is not str:
            raise OSError(_AUTH_FAILED)
        client_handle: int | None = None
        root_handle: int | None = None
        primary: BaseException | None = None
        client_creation: int | None = None
        try:
            client_handle = _open_process(client_pid)
            if _process_id(client_handle) != client_pid:
                raise OSError(_AUTH_FAILED)
            client_creation = _creation_time(client_handle)
            if not _alive(client_handle):
                raise OSError(_AUTH_FAILED)
            if not _process_in_job(job_handle, client_handle):
                raise OSError(_AUTH_FAILED)
            if not _same_image(client_handle, expected_base):
                raise OSError(_AUTH_FAILED)
            root_handle = _open_process(root_pid)
            if _process_id(root_handle) != root_pid:
                raise OSError(_AUTH_FAILED)
            if _creation_time(root_handle) != root_creation:
                raise OSError(_AUTH_FAILED)
            if not _alive(root_handle):
                raise OSError(_AUTH_FAILED)
            if not _process_in_job(job_handle, root_handle):
                raise OSError(_AUTH_FAILED)
            if not _same_image(root_handle, expected_launcher):
                raise OSError(_AUTH_FAILED)
            parents = _parent_pids({root_pid, client_pid})
            if parents.get(client_pid) != root_pid:
                raise OSError(_AUTH_FAILED)
            if parents.get(root_pid) != os.getpid():
                raise OSError(_AUTH_FAILED)
            sample = job.sample()
            if (
                sample.status != "ok"
                or sample.dropped_observations != 0
                or sample.active_member_count != 2
                or sample.listed_member_count != 2
                or len(sample.members) != 2
            ):
                raise OSError(_AUTH_FAILED)
            identities: dict[int, int | None] = {}
            for member in sample.members:
                if member.status != "ok" or member.creation_time is None:
                    raise OSError(_AUTH_FAILED)
                identities[member.pid] = member.creation_time
            if identities != {root_pid: root_creation, client_pid: client_creation}:
                raise OSError(_AUTH_FAILED)
        except BaseException as exc:
            primary = exc
        error, fatal = _close_handles_checked([root_handle])
        if primary is not None:
            client_error, client_fatal = _close_handles_checked([client_handle])
            client_handle = None
            error = error or client_error
            if fatal is None:
                fatal = client_fatal
            if _is_fatal_exception(primary):
                if error or fatal is not None:
                    _add_note(primary, "channel cleanup failed")
                if fatal is not None and fatal is not primary:
                    _add_note(primary, "channel cleanup failed")
                raise primary
            if fatal is not None:
                raise fatal from primary
            if isinstance(primary, OSError):
                if error:
                    _add_note(primary, "channel cleanup failed")
                raise primary
            raise OSError(_AUTH_FAILED) from primary
        if error or fatal is not None:
            client_error, client_fatal = _close_handles_checked([client_handle])
            error = error or client_error
            if fatal is None:
                fatal = client_fatal
            _reraise_with_cleanup(None, error, fatal, _AUTH_FAILED)
        if client_handle is None or client_creation is None:
            raise OSError(_AUTH_FAILED)
        self._client_handle = client_handle
        self._client_pid = client_pid
        self._client_creation = client_creation
        self._root_pid = root_pid
        self._root_creation = root_creation
        self._authenticated = True

    def _check_peer(self) -> None:
        if not self._authenticated:
            raise OSError("channel not authenticated")
        handle = self._client_handle
        job = self._job
        if handle is None or self._client_pid is None or self._client_creation is None:
            raise OSError("channel peer unavailable")
        if self._root_pid is None or self._root_creation is None:
            raise OSError("channel peer unavailable")
        if _process_id(handle) != self._client_pid:
            raise OSError("channel peer identity mismatch")
        if not _alive(handle):
            raise OSError("channel peer disconnected")
        if _creation_time(handle) != self._client_creation:
            raise OSError("channel peer identity mismatch")
        job_handle = getattr(job, "_job", None)
        if type(job_handle) is not int or job_handle <= 0:
            raise OSError("channel peer unavailable")
        if not _process_in_job(job_handle, handle):
            raise OSError("channel peer identity mismatch")
        identity = job.identity()
        if int(identity.pid) != self._root_pid or int(identity.creation_time) != self._root_creation:
            raise OSError("channel peer identity mismatch")
        if job.wait_exit(0.0) is not None:
            raise OSError("channel peer launcher exited")

    def try_receive(self) -> Request | None:
        self._require_active()
        if not self._authenticated or self._pipe is None:
            self._faulted = True
            raise OSError("channel not authenticated")
        try:
            message = _read_message(self._pipe)
            if message is None:
                return None
            if message is _EOF:
                if self._finished:
                    return None
                raise OSError("channel peer closed before finish")
            if self._finished:
                raise OSError("channel request after finish")
            if self._outstanding is not None:
                raise OSError("channel request already outstanding")
            _version, direction, event, kind, sequence, binding, deadline = _decode_frame(message)
            if direction != _DIRECTION_REQUEST or binding != self._binding:
                raise OSError("invalid channel frame")
            if sequence != self._next_sequence:
                raise OSError("invalid channel sequence")
            if not (_now() < deadline):
                raise OSError("expired channel request")
            self._check_peer()
            if not (_now() < deadline):
                raise OSError("expired channel request")
            request = Request(
                sequence=sequence,
                event=event,
                kind=kind,
                deadline=deadline,
            )
            self._next_sequence = sequence + 1
            self._outstanding = request
            return request
        except BaseException as exc:
            self._faulted = True
            if _is_fatal_exception(exc) or isinstance(exc, OSError):
                raise
            raise OSError("channel receive failed") from exc

    def approve(self, request: Request, *, owner_deadline: float | None = None) -> None:
        owner_value: float | None = None
        if owner_deadline is not None:
            if type(owner_deadline) not in (int, float):
                raise TypeError("owner_deadline must be a finite number")
            try:
                owner_value = float(owner_deadline)
            except OverflowError:
                raise ValueError("owner_deadline must be finite") from None
            if not math.isfinite(owner_value) or not (owner_value > 0.0):
                raise ValueError("owner_deadline must be finite and positive")
        self._require_active()
        if self._approving:
            self._faulted = True
            raise OSError("channel approval already outstanding")
        if not self._authenticated or self._pipe is None:
            self._faulted = True
            raise OSError("channel not authenticated")
        if self._finished:
            self._faulted = True
            raise OSError("channel finished")
        if request is not self._outstanding or self._outstanding is None:
            self._faulted = True
            raise OSError("no matching outstanding request")
        outstanding = self._outstanding
        approval_deadline = (
            outstanding.deadline
            if owner_value is None
            else min(outstanding.deadline, owner_value)
        )
        self._approving = True
        try:
            acknowledgement = _encode_frame(
                direction=_DIRECTION_REPLY,
                event=outstanding.event,
                kind=outstanding.kind,
                sequence=outstanding.sequence,
                binding=self._binding,
                deadline=outstanding.deadline,
            )
            if self._faulted:
                raise OSError("channel approval faulted")
            if not (_now() < approval_deadline):
                raise OSError("request expired before acknowledgement")
            self._check_peer()
            if self._faulted:
                raise OSError("channel approval faulted")
            if not (_now() < approval_deadline):
                raise OSError("request expired before acknowledgement")
            if _peek_available(self._pipe) != 0:
                raise OSError("second request queued before acknowledgement")
            if self._faulted:
                raise OSError("channel approval faulted")
            if not (_now() < approval_deadline):
                raise OSError("request expired before acknowledgement")
            _write_message(self._pipe, acknowledgement)
            if self._faulted:
                raise OSError("channel approval faulted")
            if not (_now() < approval_deadline):
                raise OSError("request expired during acknowledgement")
            self._outstanding = None
            if outstanding.event == "finish":
                self._finished = True
            return None
        except BaseException as exc:
            self._faulted = True
            if _is_fatal_exception(exc) or isinstance(exc, OSError):
                raise
            raise OSError("channel approval failed") from exc
        finally:
            self._approving = False


class ChannelClient:
    """Single-use invocation side of one authenticated supervision channel."""

    __slots__ = (
        "_pipe",
        "_pipe_name",
        "_binding",
        "_server_handle",
        "_launcher_handle",
        "_server_pid",
        "_server_creation",
        "_launcher_pid",
        "_launcher_creation",
        "_entered",
        "_closed",
        "_faulted",
        "_finished",
        "_busy",
        "_next_sequence",
    )

    def __init__(self, pipe_name: str) -> None:
        _, binding = _parse_pipe_name(pipe_name)
        self._pipe_name = pipe_name
        self._binding = binding
        self._pipe: int | None = None
        self._server_handle: int | None = None
        self._launcher_handle: int | None = None
        self._server_pid: int | None = None
        self._server_creation: int | None = None
        self._launcher_pid: int | None = None
        self._launcher_creation: int | None = None
        self._entered = False
        self._closed = False
        self._faulted = False
        self._finished = False
        self._busy = False
        self._next_sequence = 1

    def __enter__(self) -> "ChannelClient":
        if self._entered or self._closed:
            raise RuntimeError("channel client is single-use")
        if sys.platform != "win32":
            self._closed = True
            raise OSError("supervision channel requires Windows")
        pipe: int | None = None
        server_handle: int | None = None
        launcher_handle: int | None = None
        primary: BaseException | None = None
        try:
            pipe = _connect_pipe(self._pipe_name)
            server_pid = _named_pipe_server_pid(pipe)
            own_pid = os.getpid()
            launcher_pid = os.getppid()
            if (
                server_pid <= 0
                or launcher_pid <= 0
                or server_pid == own_pid
                or launcher_pid == own_pid
                or server_pid == launcher_pid
            ):
                raise OSError(_AUTH_FAILED)
            parents = _parent_pids({own_pid, launcher_pid})
            if parents.get(own_pid) != launcher_pid:
                raise OSError(_AUTH_FAILED)
            if parents.get(launcher_pid) != server_pid:
                raise OSError(_AUTH_FAILED)
            launcher_handle = _open_process(launcher_pid)
            if _process_id(launcher_handle) != launcher_pid:
                raise OSError(_AUTH_FAILED)
            launcher_creation = _creation_time(launcher_handle)
            if not _alive(launcher_handle):
                raise OSError(_AUTH_FAILED)
            expected_launcher = getattr(sys, "executable", None)
            if type(expected_launcher) is not str or not _same_image(
                launcher_handle, expected_launcher
            ):
                raise OSError(_AUTH_FAILED)
            server_handle = _open_process(server_pid)
            if _process_id(server_handle) != server_pid:
                raise OSError(_AUTH_FAILED)
            server_creation = _creation_time(server_handle)
            if not _alive(server_handle):
                raise OSError(_AUTH_FAILED)
        except BaseException as exc:
            primary = exc
        if primary is not None:
            error, fatal = _close_handles_checked([pipe, launcher_handle, server_handle])
            self._closed = True
            if _is_fatal_exception(primary):
                if error or fatal is not None:
                    _add_note(primary, "channel cleanup failed")
                raise primary
            if fatal is not None:
                raise fatal from primary
            if isinstance(primary, OSError):
                if error:
                    _add_note(primary, "channel cleanup failed")
                raise primary
            raise OSError(_AUTH_FAILED) from primary
        assert pipe is not None and server_handle is not None and launcher_handle is not None
        self._pipe = pipe
        self._server_handle = server_handle
        self._launcher_handle = launcher_handle
        self._server_pid = server_pid
        self._server_creation = server_creation
        self._launcher_pid = launcher_pid
        self._launcher_creation = launcher_creation
        self._entered = True
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        if not self._entered or self._closed:
            return False
        self._closed = True
        error, fatal = self._cleanup()
        if fatal is not None:
            if exc is not None:
                if _is_fatal_exception(exc):
                    _add_note(exc, "channel cleanup failed")
                    return False
                raise fatal from exc
            raise fatal
        if error is not None:
            if exc is not None:
                if _is_fatal_exception(exc):
                    _add_note(exc, "channel cleanup failed")
                    return False
                raise OSError(_CLEANUP_FAILED) from exc
            raise OSError(_CLEANUP_FAILED)
        return False

    def _cleanup(self) -> tuple[str | None, BaseException | None]:
        handles = [self._pipe, self._server_handle, self._launcher_handle]
        self._pipe = None
        self._server_handle = None
        self._launcher_handle = None
        return _close_handles_checked(handles)

    @property
    def finished(self) -> bool:
        return self._finished

    def _require_not_faulted(self) -> None:
        if self._faulted:
            raise OSError("channel client faulted")

    def _require_empty_inbound(self) -> None:
        if self._pipe is None:
            raise OSError("channel client is not active")
        if _peek_available(self._pipe) != 0:
            raise OSError("unexpected data queued on channel")

    def _check_server_peer(self) -> None:
        if (
            self._server_handle is None
            or self._launcher_handle is None
            or self._server_pid is None
            or self._server_creation is None
            or self._launcher_pid is None
            or self._launcher_creation is None
        ):
            raise OSError("channel server unavailable")
        if _process_id(self._server_handle) != self._server_pid:
            raise OSError("channel server identity mismatch")
        if _creation_time(self._server_handle) != self._server_creation:
            raise OSError("channel server identity mismatch")
        if not _alive(self._server_handle):
            raise OSError("channel server disconnected")
        if _process_id(self._launcher_handle) != self._launcher_pid:
            raise OSError("channel launcher identity mismatch")
        if _creation_time(self._launcher_handle) != self._launcher_creation:
            raise OSError("channel launcher identity mismatch")
        if not _alive(self._launcher_handle):
            raise OSError("channel launcher exited")
        own_pid = os.getpid()
        parents = _parent_pids({own_pid, self._launcher_pid})
        if parents.get(own_pid) != self._launcher_pid:
            raise OSError("channel launcher identity mismatch")
        if parents.get(self._launcher_pid) != self._server_pid:
            raise OSError("channel server identity mismatch")

    def callback(self, event: str, kind: str, deadline: float) -> None:
        """Synchronous Part A adapter; returns None only after matching timely acknowledgement."""
        if type(event) is not str or event not in _EVENT_TO_CODE:
            raise ValueError("invalid channel event")
        if type(kind) is not str or kind not in _KIND_TO_CODE:
            raise ValueError("invalid channel kind")
        if type(deadline) not in (int, float):
            raise TypeError("channel deadline must be a finite number")
        try:
            deadline_value = float(deadline)
        except OverflowError:
            raise ValueError("channel deadline must be finite") from None
        if not math.isfinite(deadline_value) or not (deadline_value > 0.0):
            raise ValueError("channel deadline must be finite and positive")
        if not self._entered or self._closed:
            raise OSError("channel client is not active")
        if self._faulted:
            raise OSError("channel client faulted")
        if self._finished:
            self._faulted = True
            raise OSError("channel finished")
        if self._busy:
            self._faulted = True
            raise OSError("channel request already outstanding")
        self._busy = True
        try:
            if self._pipe is None:
                raise OSError("channel client is not active")
            if not (_now() < deadline_value):
                raise OSError("request deadline expired before send")
            sequence = self._next_sequence
            frame = _encode_frame(
                direction=_DIRECTION_REQUEST,
                event=event,
                kind=kind,
                sequence=sequence,
                binding=self._binding,
                deadline=deadline_value,
            )
            self._require_not_faulted()
            if not (_now() < deadline_value):
                raise OSError("request deadline expired before send")
            self._check_server_peer()
            self._require_not_faulted()
            if not (_now() < deadline_value):
                raise OSError("request deadline expired before send")
            self._require_empty_inbound()
            self._require_not_faulted()
            if not (_now() < deadline_value):
                raise OSError("request deadline expired before send")
            _write_message(self._pipe, frame)
            self._next_sequence = sequence + 1
            self._require_not_faulted()
            if not (_now() < deadline_value):
                raise OSError("request deadline expired during send")
            while True:
                self._require_not_faulted()
                now = _now()
                if not (now < deadline_value):
                    raise OSError("request deadline expired awaiting acknowledgement")
                message = _read_message(self._pipe)
                if message is _EOF:
                    raise OSError("channel peer disconnected")
                if message is None:
                    remaining = deadline_value - now
                    if remaining <= 0.0:
                        raise OSError("request deadline expired awaiting acknowledgement")
                    time.sleep(min(_CLIENT_POLL_S, remaining))
                    continue
                break
            self._require_not_faulted()
            if not (_now() < deadline_value):
                raise OSError("late acknowledgement")
            _version, direction, ack_event, ack_kind, ack_sequence, ack_binding, ack_deadline = (
                _decode_frame(message)
            )
            if (
                direction != _DIRECTION_REPLY
                or ack_event != event
                or ack_kind != kind
                or ack_sequence != sequence
                or ack_binding != self._binding
                or struct.pack("!d", ack_deadline) != struct.pack("!d", deadline_value)
            ):
                raise OSError("invalid acknowledgement")
            self._require_not_faulted()
            self._check_server_peer()
            self._require_not_faulted()
            if not (_now() < deadline_value):
                raise OSError("late acknowledgement")
            self._require_empty_inbound()
            self._require_not_faulted()
            if not (_now() < deadline_value):
                raise OSError("late acknowledgement")
            if event == "finish":
                self._finished = True
            return None
        except BaseException as exc:
            self._faulted = True
            if _is_fatal_exception(exc) or isinstance(exc, OSError):
                raise
            raise OSError("channel request failed") from exc
        finally:
            self._busy = False
