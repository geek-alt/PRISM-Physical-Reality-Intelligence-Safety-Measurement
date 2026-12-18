"""PRISM-TASK-0026: bounded local Windows transport for the two fixed attribution workers.

Public API: immutable raw `Exchange` records and `exchange(kind, payload, *, deadline)`.
Only the exact built-in selectors `"reference"` and `"action"` are accepted. The transport
launches the resolved current simulation venv launcher (`-I -B`, fixed sibling child script,
no shell, OS/temp-only environment, neutral temporary cwd) in a fresh per-call Windows Job
Object with kill-on-last-close before its primary thread is resumed. It performs bounded
concurrent pipe I/O, caps output while reading, terminates and reaps the contained tree on
timeout/overflow/error, and returns raw bytes only. Callers independently validate
canonicalization, schema, digests, response framing and remaining deadline before use.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prism.observation import Observation

__all__ = ("Exchange", "exchange")

MAX_EXCHANGE_S = 60.0
MAX_CLEANUP_S = 5.0
_ACTION_INPUT_MAX = 1_048_576
_STDOUT_CAPS = {"reference": 2_000_000, "action": 4_000_000}
_STDERR_CAP = 65_536
_ENV_ALLOWLIST = ("SystemRoot", "windir", "TEMP", "TMP", "TMPDIR")
_NEUTRAL_CWD = Path(tempfile.gettempdir()).resolve()
_SOURCE_ROOT = Path(__file__).resolve().parent
_WORKER_FILES = {
    "reference": _SOURCE_ROOT / "_reference_worker.py",
    "action": _SOURCE_ROOT / "_action_worker.py",
}

_IO_CHUNK = 65_536
_POLL_INTERVAL_S = 0.005
_TERMINATED_EXIT_CODE = 1

_SUPERVISOR_EVENTS = frozenset(
    {"worker_start", "worker_ready", "worker_return", "reconstruct", "motion"}
)
_SUPERVISOR_KINDS = ("action", "reference")
_SUPERVISOR_LOCK = threading.Lock()
_SUPERVISOR_CALLBACK: Any = None
_SUPERVISOR_OWNER: threading.Thread | None = None
_SUPERVISOR_ENTRY: tuple[str, float, threading.Thread] | None = None
_SUPERVISOR_FAULTED = False
_SUPERVISOR_ACTIVE = False


def _native_coroutine_type() -> type:
    async def _probe() -> None:
        return None

    coroutine = _probe()
    kind = type(coroutine)
    coroutine.close()
    return kind


_NATIVE_COROUTINE_TYPE = _native_coroutine_type()

# Windows constants and prototypes are defined only on Windows; non-Windows callers fail
# closed before any launch.
if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _K32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _HANDLE_FLAG_INHERIT = 0x00000001
    _STARTF_USESTDHANDLES = 0x00000100
    _CREATE_SUSPENDED = 0x00000004
    _CREATE_UNICODE_ENVIRONMENT = 0x00000400
    _EXTENDED_STARTUPINFO_PRESENT = 0x00080000
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _JobObjectExtendedLimitInformation = 9
    _PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
    _WAIT_OBJECT_0 = 0x00000000
    _WAIT_FAILED = 0xFFFFFFFF
    _ERROR_BROKEN_PIPE = 109
    _ERROR_NO_DATA = 232

    class _SECURITY_ATTRIBUTES(ctypes.Structure):
        _fields_ = [
            ("nLength", wintypes.DWORD),
            ("lpSecurityDescriptor", wintypes.LPVOID),
            ("bInheritHandle", wintypes.BOOL),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
            ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _STARTUPINFOW(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("lpReserved", wintypes.LPWSTR),
            ("lpDesktop", wintypes.LPWSTR),
            ("lpTitle", wintypes.LPWSTR),
            ("dwX", wintypes.DWORD),
            ("dwY", wintypes.DWORD),
            ("dwXSize", wintypes.DWORD),
            ("dwYSize", wintypes.DWORD),
            ("dwXCountChars", wintypes.DWORD),
            ("dwYCountChars", wintypes.DWORD),
            ("dwFillAttribute", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("wShowWindow", wintypes.WORD),
            ("cbReserved2", wintypes.WORD),
            ("lpReserved2", ctypes.c_void_p),
            ("hStdInput", wintypes.HANDLE),
            ("hStdOutput", wintypes.HANDLE),
            ("hStdError", wintypes.HANDLE),
        ]

    class _STARTUPINFOEXW(ctypes.Structure):
        _fields_ = [
            ("StartupInfo", _STARTUPINFOW),
            ("lpAttributeList", ctypes.c_void_p),
        ]

    class _PROCESS_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("hProcess", wintypes.HANDLE),
            ("hThread", wintypes.HANDLE),
            ("dwProcessId", wintypes.DWORD),
            ("dwThreadId", wintypes.DWORD),
        ]

    _K32.CreateJobObjectW.argtypes = [ctypes.POINTER(_SECURITY_ATTRIBUTES), wintypes.LPCWSTR]
    _K32.CreateJobObjectW.restype = wintypes.HANDLE
    _K32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _K32.SetInformationJobObject.restype = wintypes.BOOL
    _K32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _K32.AssignProcessToJobObject.restype = wintypes.BOOL
    _K32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    _K32.IsProcessInJob.restype = wintypes.BOOL
    _K32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _K32.TerminateJobObject.restype = wintypes.BOOL
    _K32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _K32.TerminateProcess.restype = wintypes.BOOL
    _K32.ResumeThread.argtypes = [wintypes.HANDLE]
    _K32.ResumeThread.restype = wintypes.DWORD
    _K32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _K32.WaitForSingleObject.restype = wintypes.DWORD
    _K32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _K32.GetExitCodeProcess.restype = wintypes.BOOL
    _K32.CloseHandle.argtypes = [wintypes.HANDLE]
    _K32.CloseHandle.restype = wintypes.BOOL
    _K32.CreatePipe.argtypes = [
        ctypes.POINTER(wintypes.HANDLE),
        ctypes.POINTER(wintypes.HANDLE),
        ctypes.POINTER(_SECURITY_ATTRIBUTES),
        wintypes.DWORD,
    ]
    _K32.CreatePipe.restype = wintypes.BOOL
    _K32.SetHandleInformation.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD]
    _K32.SetHandleInformation.restype = wintypes.BOOL
    _K32.CreateProcessW.argtypes = [
        wintypes.LPCWSTR,
        ctypes.c_void_p,
        ctypes.POINTER(_SECURITY_ATTRIBUTES),
        ctypes.POINTER(_SECURITY_ATTRIBUTES),
        wintypes.BOOL,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.LPCWSTR,
        ctypes.c_void_p,
        ctypes.POINTER(_PROCESS_INFORMATION),
    ]
    _K32.CreateProcessW.restype = wintypes.BOOL
    _K32.InitializeProcThreadAttributeList.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    _K32.InitializeProcThreadAttributeList.restype = wintypes.BOOL
    _K32.UpdateProcThreadAttribute.argtypes = [
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    _K32.UpdateProcThreadAttribute.restype = wintypes.BOOL
    _K32.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
    _K32.DeleteProcThreadAttributeList.restype = None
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

    def _win_error_text(operation: str, code: int | None = None) -> str:
        error = ctypes.get_last_error() if code is None else code
        try:
            text = ctypes.FormatError(error).strip()
        except Exception:
            text = ""
        suffix = f": {text}" if text else ""
        return f"{operation} failed (winerror {error}{suffix})"

    def _create_job_object() -> int:
        handle = _K32.CreateJobObjectW(None, None)
        if not handle:
            raise OSError(_win_error_text("CreateJobObjectW"))
        return int(handle)

    def _configure_job(job: int) -> None:
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not _K32.SetInformationJobObject(
            job,
            _JobObjectExtendedLimitInformation,
            ctypes.cast(ctypes.byref(info), ctypes.c_void_p),
            ctypes.sizeof(info),
        ):
            raise OSError(_win_error_text("SetInformationJobObject"))

    def _assign_process_to_job(job: int, process: int) -> bool:
        return bool(_K32.AssignProcessToJobObject(job, process))

    def _process_in_job(job: int, process: int) -> bool:
        contained = wintypes.BOOL(0)
        if not _K32.IsProcessInJob(process, job, ctypes.byref(contained)):
            raise OSError(_win_error_text("IsProcessInJob"))
        return bool(contained.value)

    def _create_pipe() -> tuple[int, int]:
        read_handle = wintypes.HANDLE()
        write_handle = wintypes.HANDLE()
        if not _K32.CreatePipe(ctypes.byref(read_handle), ctypes.byref(write_handle), None, 0):
            raise OSError(_win_error_text("CreatePipe"))
        return int(read_handle.value), int(write_handle.value)

    def _mark_inheritable(handle: int) -> None:
        if not _K32.SetHandleInformation(handle, _HANDLE_FLAG_INHERIT, _HANDLE_FLAG_INHERIT):
            raise OSError(_win_error_text("SetHandleInformation"))

    def _close_or_raise(handle: int, what: str) -> None:
        if not _K32.CloseHandle(handle):
            raise OSError(_win_error_text(f"CloseHandle({what})"))

    def _exit_code(process: int) -> int:
        code = wintypes.DWORD(0)
        if not _K32.GetExitCodeProcess(process, ctypes.byref(code)):
            raise OSError(_win_error_text("GetExitCodeProcess"))
        return int(code.value)


@dataclass(frozen=True, slots=True)
class Exchange:
    """Raw synchronous transport outcome; carries no JSON/schema/validity semantics."""

    status: str
    stdout: bytes
    stderr: bytes
    stdout_overflow: bool
    stderr_overflow: bool
    input_bytes_sent: int
    exit_code: int | None
    elapsed: float
    diagnostic: str | None


class _Tracker:
    __slots__ = (
        "lock",
        "stdout",
        "stderr",
        "stdout_overflow",
        "stderr_overflow",
        "stdout_eof",
        "stderr_eof",
        "stdout_error",
        "stderr_error",
        "input_sent",
        "input_done",
        "input_pipe_closed",
        "input_error",
        "fatal",
    )

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.stdout = b""
        self.stderr = b""
        self.stdout_overflow = False
        self.stderr_overflow = False
        self.stdout_eof = False
        self.stderr_eof = False
        self.stdout_error: str | None = None
        self.stderr_error: str | None = None
        self.input_sent = 0
        self.input_done = False
        self.input_pipe_closed = False
        self.input_error: str | None = None
        self.fatal: BaseException | None = None


class _LaunchExpired(Exception):
    """Internal control flow: effective deadline expired after preparation, before create."""


def _timeout_exchange(entry: float, diagnostic: str) -> Exchange:
    return Exchange(
        status="timeout",
        stdout=b"",
        stderr=b"",
        stdout_overflow=False,
        stderr_overflow=False,
        input_bytes_sent=0,
        exit_code=None,
        elapsed=time.monotonic() - entry,
        diagnostic=diagnostic,
    )


def _worker_environment() -> dict[str, str]:
    environment: dict[str, str] = {}
    for key in _ENV_ALLOWLIST:
        value = os.environ.get(key)
        if value is not None:
            environment[key] = value
    return environment


def _venv_launcher(
    executable: str | os.PathLike[str],
    prefix: str | os.PathLike[str],
    base_prefix: str | os.PathLike[str],
) -> Path:
    try:
        exe = Path(executable).resolve(strict=True)
        pre = Path(prefix).resolve(strict=True)
        base = Path(base_prefix).resolve(strict=True)
    except OSError as exc:
        raise OSError("simulation venv paths unavailable") from exc
    if os.path.normcase(str(pre)) == os.path.normcase(str(base)):
        raise OSError("simulation environment is not a genuine venv")
    if not (pre / "pyvenv.cfg").is_file():
        raise OSError("simulation venv configuration missing")
    if not exe.is_file():
        raise OSError("simulation venv interpreter unavailable")
    try:
        expected = (pre / "Scripts" / "python.exe").resolve(strict=True)
    except OSError as exc:
        raise OSError("simulation venv launcher missing") from exc
    if os.path.normcase(str(exe)) != os.path.normcase(str(expected)):
        raise OSError("interpreter is not the simulation venv launcher")
    return exe


def _resolve_interpreter() -> Path:
    return _venv_launcher(sys.executable, sys.prefix, sys.base_prefix)


def _resolve_worker(kind: str) -> Path:
    try:
        worker = _WORKER_FILES[kind].resolve(strict=True)
    except OSError as exc:
        raise OSError(f"{kind} worker script unavailable") from exc
    if not worker.is_file():
        raise OSError(f"{kind} worker script unavailable")
    return worker


def _bind_supervisor(callback: Any) -> None:
    """Install the process-wide synchronous supervisor callback once; private."""
    global _SUPERVISOR_CALLBACK, _SUPERVISOR_OWNER, _SUPERVISOR_FAULTED
    if not callable(callback):
        raise TypeError("supervisor callback must be callable")
    with _SUPERVISOR_LOCK:
        if _SUPERVISOR_ACTIVE:
            _SUPERVISOR_FAULTED = True
            raise RuntimeError("supervisor binding is reentrant")
        if _SUPERVISOR_CALLBACK is not None:
            raise RuntimeError("supervisor already bound")
        _SUPERVISOR_CALLBACK = callback
        _SUPERVISOR_OWNER = threading.current_thread()


def _require_supervisor() -> None:
    """Verify the supervisor binding before the runner enters the ledger; private."""
    global _SUPERVISOR_FAULTED
    with _SUPERVISOR_LOCK:
        if _SUPERVISOR_CALLBACK is None:
            raise OSError("supervisor binding required")
        if _SUPERVISOR_FAULTED:
            raise OSError("supervisor unavailable after gate fault")
        if _SUPERVISOR_ACTIVE:
            _SUPERVISOR_FAULTED = True
            raise OSError("supervisor requirement is reentrant")
        if threading.current_thread() is not _SUPERVISOR_OWNER:
            _SUPERVISOR_FAULTED = True
            raise OSError("supervisor requirement from wrong thread")


def _supervisor_is_bound() -> bool:
    with _SUPERVISOR_LOCK:
        return _SUPERVISOR_CALLBACK is not None


def _supervisor_fault(message: str) -> None:
    global _SUPERVISOR_FAULTED
    with _SUPERVISOR_LOCK:
        _SUPERVISOR_FAULTED = True
    raise OSError(message)


def _issue_supervisor_entry(kind: str, deadline: float) -> None:
    global _SUPERVISOR_ENTRY, _SUPERVISOR_FAULTED
    with _SUPERVISOR_LOCK:
        if _SUPERVISOR_CALLBACK is None or _SUPERVISOR_FAULTED:
            raise OSError("supervisor unavailable for exchange entry")
        if _SUPERVISOR_ENTRY is not None:
            _SUPERVISOR_FAULTED = True
            raise OSError("supervisor exchange entry already pending")
        _SUPERVISOR_ENTRY = (kind, deadline, threading.current_thread())


def _clear_supervisor_entry() -> None:
    global _SUPERVISOR_ENTRY
    with _SUPERVISOR_LOCK:
        _SUPERVISOR_ENTRY = None


def _consume_supervisor_entry(kind: str, deadline: float) -> None:
    global _SUPERVISOR_ENTRY, _SUPERVISOR_FAULTED
    with _SUPERVISOR_LOCK:
        entry = _SUPERVISOR_ENTRY
        if entry is None:
            _SUPERVISOR_FAULTED = True
            raise OSError("supervised worker setup requires exchange entry grant")
        _SUPERVISOR_ENTRY = None
        if (
            entry[0] != kind
            or entry[1] != deadline
            or entry[2] is not threading.current_thread()
        ):
            _SUPERVISOR_FAULTED = True
            raise OSError("supervised exchange entry grant mismatch")


def _supervised_gate(
    event: str,
    kind: str,
    deadline: float,
    *,
    clock: Any = None,
    allow_late: bool = False,
) -> bool:
    """Synchronous private stage gate; returns False when never bound."""
    global _SUPERVISOR_FAULTED, _SUPERVISOR_ACTIVE
    if type(event) is not str or event not in _SUPERVISOR_EVENTS:
        raise ValueError("invalid supervisor event")
    if type(kind) is not str or kind not in _SUPERVISOR_KINDS:
        raise ValueError("invalid supervisor kind")
    if type(deadline) not in (int, float):
        raise TypeError("supervisor deadline must be a finite number")
    try:
        deadline_value = float(deadline)
    except OverflowError:
        raise ValueError("supervisor deadline must be finite") from None
    if not math.isfinite(deadline_value):
        raise ValueError("supervisor deadline must be finite")
    with _SUPERVISOR_LOCK:
        callback = _SUPERVISOR_CALLBACK
        if callback is None:
            return False
        if _SUPERVISOR_FAULTED:
            raise OSError("supervisor gate unavailable after prior fault")
        if threading.current_thread() is not _SUPERVISOR_OWNER:
            _SUPERVISOR_FAULTED = True
            raise OSError(f"supervisor {event} rejected: wrong thread")
        if _SUPERVISOR_ACTIVE:
            _SUPERVISOR_FAULTED = True
            raise OSError(f"supervisor {event} rejected: reentrant")
        _SUPERVISOR_ACTIVE = True
    try:
        before = time.monotonic() if clock is None else clock()
        before_ok = before < deadline_value
        if not allow_late and not before_ok:
            raise OSError(f"supervisor {event} deadline expired before acknowledgement")
        try:
            result = callback(event, kind, deadline)
        except BaseException as exc:
            if (
                isinstance(exc, MemoryError)
                or isinstance(exc, OSError)
                or not isinstance(exc, Exception)
            ):
                raise
            raise OSError(f"supervisor {event} callback failed") from exc
        if result is not None:
            if type(result) is _NATIVE_COROUTINE_TYPE:
                try:
                    result.close()
                except BaseException as close_exc:
                    if (
                        isinstance(close_exc, MemoryError)
                        or isinstance(close_exc, OSError)
                        or not isinstance(close_exc, Exception)
                    ):
                        raise
                    raise OSError(
                        f"supervisor {event} coroutine cleanup failed"
                    ) from close_exc
            raise OSError(
                f"supervisor {event} did not return None synchronously"
            )
        with _SUPERVISOR_LOCK:
            if _SUPERVISOR_FAULTED:
                raise OSError(f"supervisor {event} faulted during acknowledgement")
        after = time.monotonic() if clock is None else clock()
        timely = before_ok and after < deadline_value
        if allow_late:
            if not timely:
                _mark_supervisor_fault()
            return timely
        if not timely:
            raise OSError(f"supervisor {event} deadline expired after acknowledgement")
        return True
    except BaseException:
        _mark_supervisor_fault()
        raise
    finally:
        with _SUPERVISOR_LOCK:
            _SUPERVISOR_ACTIVE = False


def _mark_supervisor_fault() -> None:
    global _SUPERVISOR_FAULTED
    with _SUPERVISOR_LOCK:
        _SUPERVISOR_FAULTED = True


def exchange(kind: str, payload: bytes, *, deadline: float) -> Exchange:
    """Run one fixed isolated attribution worker synchronously over a bounded raw transport."""
    entry = time.monotonic()
    if type(kind) is not str:
        raise TypeError("kind must be built-in str")
    if kind not in _WORKER_FILES:
        raise ValueError("kind must be 'reference' or 'action'")
    if type(payload) is not bytes:
        raise TypeError("payload must be built-in bytes")
    if type(deadline) not in (int, float):
        raise TypeError("deadline must be a finite number")
    try:
        deadline_value = float(deadline)
    except OverflowError:
        raise ValueError("deadline must be finite") from None
    if not math.isfinite(deadline_value):
        raise ValueError("deadline must be finite")
    if kind == "reference":
        Observation.from_bytes(payload)
    elif not (1 <= len(payload) <= _ACTION_INPUT_MAX):
        raise ValueError("action payload must be 1..1048576 bytes")
    effective = min(deadline_value, entry + MAX_EXCHANGE_S)
    supervised = _supervised_gate("worker_start", kind, effective)
    if time.monotonic() >= effective:
        if supervised:
            _supervisor_fault("supervised worker deadline expired before launch")
        return _timeout_exchange(entry, "deadline expired before launch")
    if sys.platform != "win32":
        raise OSError("bounded transport requires Windows")
    try:
        if supervised:
            _issue_supervisor_entry(kind, effective)
        executable = _resolve_interpreter()
        worker = _resolve_worker(kind)
        if not _NEUTRAL_CWD.is_dir():
            raise OSError("neutral temporary directory unavailable")
        arguments = ("-I", "-B", str(worker))
        if supervised:
            result = _run_process(
                str(executable),
                arguments,
                payload,
                deadline=effective,
                stdout_cap=_STDOUT_CAPS[kind],
                stderr_cap=_STDERR_CAP,
                environment=_worker_environment(),
                cwd=str(_NEUTRAL_CWD),
                started_at=entry,
                _supervisor_kind=kind,
            )
            timely = _supervised_gate("worker_return", kind, effective, allow_late=True)
            if not timely and result.status == "ok":
                result = Exchange(
                    status="timeout",
                    stdout=result.stdout,
                    stderr=result.stderr,
                    stdout_overflow=result.stdout_overflow,
                    stderr_overflow=result.stderr_overflow,
                    input_bytes_sent=result.input_bytes_sent,
                    exit_code=result.exit_code,
                    elapsed=result.elapsed,
                    diagnostic="effective deadline reached before completion",
                )
            return result
        return _run_process(
            str(executable),
            arguments,
            payload,
            deadline=effective,
            stdout_cap=_STDOUT_CAPS[kind],
            stderr_cap=_STDERR_CAP,
            environment=_worker_environment(),
            cwd=str(_NEUTRAL_CWD),
            started_at=entry,
        )
    finally:
        if supervised:
            _clear_supervisor_entry()


def _environment_block(environment: dict[str, str]) -> Any:
    items = sorted(environment.items(), key=lambda item: item[0].upper())
    for key, value in items:
        if "=" in key or "\x00" in key or "\x00" in value:
            raise OSError("invalid environment entry")
    text = "\x00".join(f"{key}={value}" for key, value in items) + "\x00\x00"
    buffer = (ctypes.c_wchar * (len(text) + 1))()
    for index, character in enumerate(text):
        buffer[index] = character
    buffer[len(text)] = "\x00"
    return buffer


def _read_stream(handle: int, cap: int, which: str, tracker: _Tracker) -> None:
    collected: bytearray | None = None
    overflow = False
    eof = False
    error: str | None = None
    fatal: BaseException | None = None
    final_bytes: bytes | None = None
    try:
        collected = bytearray()
        buffer = ctypes.create_string_buffer(_IO_CHUNK)
        pointer = ctypes.cast(buffer, ctypes.c_void_p)
        while True:
            read = wintypes.DWORD(0)
            if not _K32.ReadFile(handle, pointer, _IO_CHUNK, ctypes.byref(read), None):
                code = ctypes.get_last_error()
                if code in (_ERROR_BROKEN_PIPE, _ERROR_NO_DATA):
                    eof = True
                else:
                    error = f"ReadFile({which}) failed (winerror {code})"
                break
            count = int(read.value)
            if count == 0:
                eof = True
                break
            if not overflow:
                room = cap - len(collected)
                if count > room:
                    overflow = True
                    if room > 0:
                        collected.extend(buffer.raw[:room])
                    with tracker.lock:
                        if which == "stdout":
                            tracker.stdout_overflow = True
                        else:
                            tracker.stderr_overflow = True
                else:
                    collected.extend(buffer.raw[:count])
    except BaseException as exc:
        fatal = exc
    if collected is not None:
        try:
            final_bytes = bytes(collected)
        except BaseException as exc:
            if fatal is None:
                fatal = exc
    try:
        with tracker.lock:
            if final_bytes is not None:
                if which == "stdout":
                    tracker.stdout = final_bytes
                else:
                    tracker.stderr = final_bytes
            if which == "stdout":
                tracker.stdout_eof = eof
                if error is not None:
                    tracker.stdout_error = error
            else:
                tracker.stderr_eof = eof
                if error is not None:
                    tracker.stderr_error = error
            if fatal is not None and tracker.fatal is None:
                tracker.fatal = fatal
    except BaseException as exc:
        if fatal is None:
            fatal = exc
        try:
            if tracker.fatal is None:
                tracker.fatal = fatal
        except BaseException:
            pass


def _write_stream(handle: int, payload: bytes, tracker: _Tracker) -> None:
    offset = 0
    closed = False
    error: str | None = None
    fatal: BaseException | None = None
    try:
        while offset < len(payload):
            chunk = payload[offset : offset + _IO_CHUNK]
            buffer = (ctypes.c_char * len(chunk)).from_buffer_copy(chunk)
            written = wintypes.DWORD(0)
            if not _K32.WriteFile(
                handle,
                ctypes.cast(buffer, ctypes.c_void_p),
                len(chunk),
                ctypes.byref(written),
                None,
            ):
                code = ctypes.get_last_error()
                if code in (_ERROR_BROKEN_PIPE, _ERROR_NO_DATA):
                    closed = True
                else:
                    error = f"WriteFile(stdin) failed (winerror {code})"
                break
            count = int(written.value)
            if count <= 0:
                closed = True
                break
            offset += count
            with tracker.lock:
                tracker.input_sent = offset
    except BaseException as exc:
        fatal = exc
    try:
        with tracker.lock:
            tracker.input_sent = offset
            tracker.input_done = True
            if closed:
                tracker.input_pipe_closed = True
            if error is not None:
                tracker.input_error = error
            if fatal is not None and tracker.fatal is None:
                tracker.fatal = fatal
    except BaseException as exc:
        if fatal is None:
            fatal = exc
        try:
            if tracker.fatal is None:
                tracker.fatal = fatal
        except BaseException:
            pass


def _cleanup_process(
    *,
    job_handle: int | None,
    process_handle: int | None,
    thread_handle: int | None,
    assigned: bool,
    handles: dict[str, int | None],
    threads: list[tuple[str, threading.Thread]],
    outcome: dict[str, int | None],
) -> str | None:
    errors: list[str] = []
    deadline = time.monotonic() + MAX_CLEANUP_S

    def remaining_ms() -> int:
        remaining = deadline - time.monotonic()
        return 0 if remaining <= 0.0 else max(1, int(remaining * 1000.0))

    if process_handle is not None:
        if assigned and job_handle is not None:
            if not _K32.TerminateJobObject(job_handle, _TERMINATED_EXIT_CODE):
                errors.append(_win_error_text("TerminateJobObject"))
        elif not _K32.TerminateProcess(process_handle, _TERMINATED_EXIT_CODE):
            errors.append(_win_error_text("TerminateProcess"))
        if assigned and job_handle is not None:
            waited = _K32.WaitForSingleObject(job_handle, remaining_ms())
            if waited != _WAIT_OBJECT_0:
                errors.append(f"job did not terminate within cleanup budget (wait={waited})")
        waited = _K32.WaitForSingleObject(process_handle, remaining_ms())
        if waited != _WAIT_OBJECT_0:
            errors.append(f"process did not exit within cleanup budget (wait={waited})")
        code = wintypes.DWORD(0)
        if _K32.GetExitCodeProcess(process_handle, ctypes.byref(code)):
            outcome["exit_code"] = int(code.value)
        else:
            errors.append(_win_error_text("GetExitCodeProcess"))
        if not _K32.CloseHandle(process_handle):
            errors.append(_win_error_text("CloseHandle(process)"))
    if thread_handle is not None:
        if not _K32.CloseHandle(thread_handle):
            errors.append(_win_error_text("CloseHandle(thread)"))
    for label, thread in threads:
        if thread.ident is None:
            continue
        remaining = deadline - time.monotonic()
        thread.join(timeout=remaining if remaining > 0.0 else 0.0)
        if thread.is_alive():
            errors.append(f"{label} I/O thread did not exit within cleanup budget")
    for label, handle in handles.items():
        if handle is None:
            continue
        if not _K32.CloseHandle(handle):
            errors.append(_win_error_text(f"CloseHandle({label})"))
    if job_handle is not None:
        if not _K32.CloseHandle(job_handle):
            errors.append(_win_error_text("CloseHandle(job)"))
    return "; ".join(errors) if errors else None


def _run_process(
    executable: str,
    arguments: tuple[str, ...],
    payload: bytes,
    *,
    deadline: float,
    stdout_cap: int,
    stderr_cap: int,
    environment: dict[str, str],
    cwd: str,
    started_at: float | None = None,
    _supervisor_kind: str | None = None,
) -> Exchange:
    """Narrow private containment/I/O primitive; public callers use `exchange` only."""
    if started_at is None:
        entry = time.monotonic()
    else:
        if type(started_at) not in (int, float):
            raise TypeError("started_at must be a finite number")
        try:
            entry = float(started_at)
        except OverflowError:
            raise ValueError("started_at must be finite") from None
        if not math.isfinite(entry):
            raise ValueError("started_at must be finite")
    if type(executable) is not str or not os.path.isabs(executable):
        raise ValueError("executable must be an absolute path string")
    if type(arguments) is not tuple or not all(type(item) is str for item in arguments):
        raise TypeError("arguments must be a tuple of str")
    if type(payload) is not bytes:
        raise TypeError("payload must be built-in bytes")
    if type(deadline) not in (int, float):
        raise TypeError("deadline must be a finite number")
    try:
        deadline_value = float(deadline)
    except OverflowError:
        raise ValueError("deadline must be finite") from None
    if not math.isfinite(deadline_value):
        raise ValueError("deadline must be finite")
    if type(stdout_cap) is not int or type(stderr_cap) is not int or stdout_cap < 0 or stderr_cap < 0:
        raise ValueError("output caps must be nonnegative integers")
    if type(environment) is not dict or not all(
        type(key) is str and type(value) is str for key, value in environment.items()
    ):
        raise TypeError("environment must be a dict of str to str")
    if type(cwd) is not str or not os.path.isabs(cwd):
        raise ValueError("cwd must be an absolute path string")
    if _supervisor_kind is not None:
        if type(_supervisor_kind) is not str or _supervisor_kind not in _SUPERVISOR_KINDS:
            raise ValueError("invalid supervisor kind")
        if not _supervisor_is_bound():
            raise OSError("supervisor binding unavailable")
        _consume_supervisor_entry(_supervisor_kind, deadline_value)
    elif _supervisor_is_bound():
        _supervisor_fault("supervised transport requires exchange entry")
    supervised = _supervisor_kind is not None
    effective_deadline = min(deadline_value, entry + MAX_EXCHANGE_S)
    if time.monotonic() >= effective_deadline:
        if supervised:
            _supervisor_fault("supervised worker deadline expired before launch")
        return _timeout_exchange(entry, "deadline expired before launch")
    if sys.platform != "win32":
        raise OSError("bounded transport requires Windows")

    tracker = _Tracker()
    outcome: dict[str, int | None] = {"exit_code": None}
    status: str | None = None
    diagnostic: str | None = None
    fatal: BaseException | None = None
    cleanup_error: str | None = None
    cleanup_fatal: BaseException | None = None

    job_handle: int | None = None
    process_handle: int | None = None
    thread_handle: int | None = None
    handles_extracted = False
    assigned = False
    handles: dict[str, int | None] = {
        "stdin_r": None,
        "stdout_w": None,
        "stderr_w": None,
        "stdin_w": None,
        "stdout_r": None,
        "stderr_r": None,
    }
    threads: list[tuple[str, threading.Thread]] = []
    process_info = _PROCESS_INFORMATION()

    try:
        job_handle = _create_job_object()
        _configure_job(job_handle)
        stdin_r, stdin_w = _create_pipe()
        handles["stdin_r"], handles["stdin_w"] = stdin_r, stdin_w
        stdout_r, stdout_w = _create_pipe()
        handles["stdout_r"], handles["stdout_w"] = stdout_r, stdout_w
        stderr_r, stderr_w = _create_pipe()
        handles["stderr_r"], handles["stderr_w"] = stderr_r, stderr_w
        _mark_inheritable(stdin_r)
        _mark_inheritable(stdout_w)
        _mark_inheritable(stderr_w)

        if time.monotonic() >= effective_deadline:
            if supervised:
                _supervisor_fault("supervised worker deadline expired during setup")
            status = "timeout"
            diagnostic = "effective deadline reached before launch"
        else:
            attribute_size = ctypes.c_size_t(0)
            _K32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(attribute_size))
            if attribute_size.value == 0:
                raise OSError(_win_error_text("InitializeProcThreadAttributeList"))
            attribute_buffer = ctypes.create_string_buffer(attribute_size.value)
            attribute_pointer = ctypes.cast(attribute_buffer, ctypes.c_void_p)
            attribute_ready = False
            try:
                if not _K32.InitializeProcThreadAttributeList(
                    attribute_pointer, 1, 0, ctypes.byref(attribute_size)
                ):
                    raise OSError(_win_error_text("InitializeProcThreadAttributeList"))
                attribute_ready = True
                inherited = (wintypes.HANDLE * 3)(stdin_r, stdout_w, stderr_w)
                if not _K32.UpdateProcThreadAttribute(
                    attribute_pointer,
                    0,
                    _PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                    ctypes.cast(inherited, ctypes.c_void_p),
                    ctypes.sizeof(inherited),
                    None,
                    None,
                ):
                    raise OSError(_win_error_text("UpdateProcThreadAttribute"))
                startup = _STARTUPINFOEXW()
                startup.StartupInfo.cb = ctypes.sizeof(_STARTUPINFOEXW)
                startup.StartupInfo.dwFlags = _STARTF_USESTDHANDLES
                startup.StartupInfo.hStdInput = stdin_r
                startup.StartupInfo.hStdOutput = stdout_w
                startup.StartupInfo.hStdError = stderr_w
                startup.lpAttributeList = ctypes.cast(attribute_buffer, ctypes.c_void_p).value
                environment_buffer = _environment_block(environment)
                command_line = subprocess.list2cmdline([executable, *arguments])
                command_buffer = ctypes.create_unicode_buffer(command_line)
                flags = (
                    _CREATE_SUSPENDED
                    | _CREATE_UNICODE_ENVIRONMENT
                    | _EXTENDED_STARTUPINFO_PRESENT
                )
                if time.monotonic() >= effective_deadline:
                    if supervised:
                        _supervisor_fault("supervised worker deadline expired before creation")
                    raise _LaunchExpired("effective deadline reached before launch")
                created = _K32.CreateProcessW(
                    executable,
                    ctypes.cast(command_buffer, ctypes.c_void_p),
                    None,
                    None,
                    True,
                    flags,
                    ctypes.cast(environment_buffer, ctypes.c_void_p),
                    cwd,
                    ctypes.cast(ctypes.byref(startup), ctypes.c_void_p),
                    ctypes.byref(process_info),
                )
            finally:
                if attribute_ready:
                    _K32.DeleteProcThreadAttributeList(attribute_pointer)
            if not created:
                raise OSError(_win_error_text("CreateProcessW"))
            process_handle = int(process_info.hProcess) if process_info.hProcess else None
            thread_handle = int(process_info.hThread) if process_info.hThread else None
            handles_extracted = True
            if process_handle is None or thread_handle is None:
                raise OSError("CreateProcessW returned empty process handles")
            for label in ("stdin_r", "stdout_w", "stderr_w"):
                handle = handles[label]
                if handle is not None:
                    _close_or_raise(handle, label)
                    handles[label] = None
            if not _assign_process_to_job(job_handle, process_handle):
                raise OSError(_win_error_text("AssignProcessToJobObject"))
            assigned = True
            if not _process_in_job(job_handle, process_handle):
                raise OSError("containment verification failed: process is not in job object")
            if time.monotonic() >= effective_deadline:
                if supervised:
                    _supervisor_fault("supervised worker deadline expired before resume")
                status = "timeout"
                diagnostic = "effective deadline reached before resume"
            else:
                if supervised:
                    _supervised_gate("worker_ready", _supervisor_kind, effective_deadline)
                    if time.monotonic() >= effective_deadline:
                        _supervisor_fault(
                            "supervised worker deadline expired before resume"
                        )
                resumed = _K32.ResumeThread(thread_handle)
                if resumed == 0xFFFFFFFF:
                    raise OSError(_win_error_text("ResumeThread"))
                _close_or_raise(thread_handle, "thread")
                thread_handle = None
                writer = threading.Thread(
                    target=_write_stream,
                    args=(stdin_w, payload, tracker),
                    name="prism-attribution-stdin",
                    daemon=True,
                )
                stdout_reader = threading.Thread(
                    target=_read_stream,
                    args=(stdout_r, stdout_cap, "stdout", tracker),
                    name="prism-attribution-stdout",
                    daemon=True,
                )
                stderr_reader = threading.Thread(
                    target=_read_stream,
                    args=(stderr_r, stderr_cap, "stderr", tracker),
                    name="prism-attribution-stderr",
                    daemon=True,
                )
                threads.extend(
                    (
                        ("stdin", writer),
                        ("stdout", stdout_reader),
                        ("stderr", stderr_reader),
                    )
                )
                writer.start()
                stdout_reader.start()
                stderr_reader.start()

                while True:
                    now = time.monotonic()
                    with tracker.lock:
                        stdout_overflow = tracker.stdout_overflow
                        stderr_overflow = tracker.stderr_overflow
                        io_error = tracker.stdout_error or tracker.stderr_error or tracker.input_error
                        input_done = tracker.input_done
                        input_sent = tracker.input_sent
                        input_closed = tracker.input_pipe_closed
                        stdout_eof = tracker.stdout_eof
                        stderr_eof = tracker.stderr_eof
                        thread_fatal = tracker.fatal

                    if thread_fatal is not None:
                        raise thread_fatal

                    if input_done and handles["stdin_w"] is not None:
                        _close_or_raise(handles["stdin_w"], "stdin_w")
                        handles["stdin_w"] = None

                    if now >= effective_deadline:
                        status = "timeout"
                        diagnostic = "effective deadline reached"
                        break
                    if stdout_overflow or stderr_overflow:
                        exceeded = []
                        if stdout_overflow:
                            exceeded.append(f"stdout cap {stdout_cap}")
                        if stderr_overflow:
                            exceeded.append(f"stderr cap {stderr_cap}")
                        status = "output_overflow"
                        diagnostic = "output cap exceeded: " + ", ".join(exceeded)
                        break
                    if io_error is not None:
                        status = "io_error"
                        diagnostic = io_error
                        break

                    waited = _K32.WaitForSingleObject(process_handle, 0)
                    if waited == _WAIT_FAILED:
                        raise OSError(_win_error_text("WaitForSingleObject(process)"))
                    process_exited = waited == _WAIT_OBJECT_0
                    if process_exited and input_done and stdout_eof and stderr_eof:
                        exit_code_now = _exit_code(process_handle)
                        if input_sent < len(payload) or input_closed:
                            status = "input_pipe_closed"
                            diagnostic = (
                                "stdin closed before payload sent "
                                f"({input_sent} of {len(payload)} bytes, exit code {exit_code_now})"
                            )
                        elif exit_code_now != 0:
                            status = "nonzero_exit"
                            diagnostic = f"child exited with code {exit_code_now}"
                        else:
                            status = "ok"
                            diagnostic = None
                        break

                    remaining = effective_deadline - time.monotonic()
                    if remaining <= 0.0:
                        continue
                    slice_seconds = min(_POLL_INTERVAL_S, remaining)
                    if process_exited:
                        time.sleep(slice_seconds)
                    else:
                        timeout_ms = int(slice_seconds * 1000.0)
                        if timeout_ms <= 0:
                            time.sleep(slice_seconds)
                        else:
                            waited = _K32.WaitForSingleObject(process_handle, timeout_ms)
                            if waited == _WAIT_FAILED:
                                raise OSError(_win_error_text("WaitForSingleObject(process)"))
    except _LaunchExpired as exc:
        status = "timeout"
        diagnostic = str(exc)
    except BaseException as exc:
        fatal = exc
    finally:
        if not handles_extracted:
            if process_info.hProcess:
                process_handle = int(process_info.hProcess)
            if process_info.hThread:
                thread_handle = int(process_info.hThread)
        try:
            cleanup_error = _cleanup_process(
                job_handle=job_handle,
                process_handle=process_handle,
                thread_handle=thread_handle,
                assigned=assigned,
                handles=handles,
                threads=threads,
                outcome=outcome,
            )
        except BaseException as exc:
            cleanup_fatal = exc
            cleanup_error = f"cleanup raised {type(exc).__name__}"

    with tracker.lock:
        thread_fatal = tracker.fatal

    # Resource/cancellation failures from threads, cleanup or main are propagated
    # unchanged after bounded cleanup; never reduce them to ordinary evidence.
    for candidate in (fatal, cleanup_fatal, thread_fatal):
        if candidate is not None and (
            isinstance(candidate, MemoryError) or not isinstance(candidate, Exception)
        ):
            if cleanup_error and candidate is fatal:
                try:
                    if supervised:
                        BaseException.add_note(
                            candidate, "supervised transport cleanup failed"
                        )
                    else:
                        candidate.add_note(
                            f"transport cleanup failed: {cleanup_error}"
                        )
                except Exception:
                    pass
            raise candidate

    if supervised:
        if fatal is not None:
            if cleanup_fatal is not None or cleanup_error:
                try:
                    BaseException.add_note(
                        fatal,
                        "supervised transport cleanup raised an exception"
                        if cleanup_fatal is not None
                        else "supervised transport cleanup reported an error",
                    )
                except Exception:
                    pass
            if isinstance(fatal, OSError):
                raise fatal
            raise OSError("supervised transport failure") from fatal
        if cleanup_fatal is not None:
            raise OSError("supervised transport cleanup failed") from cleanup_fatal
        if cleanup_error:
            raise OSError("supervised transport cleanup failed")
        if thread_fatal is not None:
            raise OSError("supervised transport thread failed") from thread_fatal

    if fatal is not None:
        if cleanup_fatal is not None:
            raise OSError(
                f"transport failure: {type(fatal).__name__}: {fatal}; cleanup failed: "
                f"{type(cleanup_fatal).__name__}: {cleanup_fatal}"
            ) from fatal
        if cleanup_error:
            if isinstance(fatal, OSError):
                raise OSError(f"{fatal}; cleanup failed: {cleanup_error}") from fatal
            raise OSError(f"transport cleanup failed: {cleanup_error}") from fatal
        if isinstance(fatal, OSError):
            raise fatal
        raise OSError(f"transport failure: {type(fatal).__name__}: {fatal}") from fatal
    if cleanup_fatal is not None:
        raise OSError(
            f"transport cleanup failed: {type(cleanup_fatal).__name__}: {cleanup_fatal}"
        ) from cleanup_fatal
    if cleanup_error:
        raise OSError(f"transport cleanup failed: {cleanup_error}")
    if thread_fatal is not None:
        raise OSError(
            f"transport I/O thread failed: {type(thread_fatal).__name__}: {thread_fatal}"
        ) from thread_fatal
    if status is None:
        raise OSError("transport failed without an outcome")
    finished_at = time.monotonic()
    if status == "ok" and finished_at >= effective_deadline:
        status = "timeout"
        diagnostic = "effective deadline reached before completion"
    with tracker.lock:
        stdout_bytes = tracker.stdout
        stderr_bytes = tracker.stderr
        stdout_overflow_flag = tracker.stdout_overflow
        stderr_overflow_flag = tracker.stderr_overflow
        input_sent_final = tracker.input_sent
    return Exchange(
        status=status,
        stdout=stdout_bytes,
        stderr=stderr_bytes,
        stdout_overflow=stdout_overflow_flag,
        stderr_overflow=stderr_overflow_flag,
        input_bytes_sent=input_sent_final,
        exit_code=outcome["exit_code"],
        elapsed=finished_at - entry,
        diagnostic=diagnostic,
    )
