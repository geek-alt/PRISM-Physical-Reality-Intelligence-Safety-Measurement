"""PRISM-TASK-0039: Windows creation-time containment owner and job-tree accounting primitive.

Private supervisor primitive for an independently monitored, trusted Python invocation. One
context-managed `JobOwner` owns one unnamed, non-inheritable outer Job Object configured with
KILL_ON_JOB_CLOSE, a validated page-aligned finite per-job commit limit and no breakaway. The
child is created suspended in that job (PROC_THREAD_ATTRIBUTE_JOB_LIST, STARTUPINFOEX, no
handle inheritance, child standard I/O disabled), verified for actual job membership,
immutable PID/creation-time identity and suspend count 1 while the admission deadline is
still valid, and resumed exactly once. Only the owner holds the job handle.

The primitive exposes only the minimum supervisor operations: check a suspended launch,
resume once, query immutable identity, sample the job tree, observe root exit within a
bounded wait, and abort/verify cleanup. All termination uses the exact owned Job Object
(TerminateJobObject and KILL_ON_JOB_CLOSE); there are no process-name scans, no
AssignProcessToJobObject fallback, no shell, no child metadata channel and no capture.
Sampling returns per-member working set and private bytes (sequential reads), active,
ever-created and limit-terminated counts, listed member count, kernel peak job commit and
job limits as distinct values; committed bytes are never equated with RSS and nested job
totals are never summed. Failures to query or prove drain fail closed, while transient
disappearance of a listed process is reported as a dropped observation. No resource
guarantee, no continuous sampler and no production release.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from prism import attribution_transport as transport

__all__ = (
    "JobOwner",
    "JobSample",
    "MemberObservation",
    "ProcessIdentity",
    "MAX_CLEANUP_S",
)

MAX_CLEANUP_S = 5.0
_MAX_JOB_PROCESSES = 4096
_MAX_TRACKED_IDENTITIES = 65_536
_MAX_COMMIT_LIMIT_BYTES = (1 << 63) - 1
_TERMINATED_EXIT_CODE = 1
_WAIT_OBJECT_0 = 0x00000000
_WAIT_TIMEOUT = 0x00000102
_WAIT_FAILED = 0xFFFFFFFF
_ERROR_ACCESS_DENIED = 5
_ERROR_INVALID_PARAMETER = 87
_ERROR_MORE_DATA = 234
_PROCESS_QUERY_LIMITED_INFORMATION = 0x00001000
_PROCESS_VM_READ = 0x0010
_SYNCHRONIZE = 0x00100000
_JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
_JOB_OBJECT_LIMIT_BREAKAWAY_OK = 0x00000800
_JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK = 0x00001000
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_PROC_THREAD_ATTRIBUTE_JOB_LIST = 0x0002000D
_CREATE_SUSPENDED = 0x00000004
_CREATE_UNICODE_ENVIRONMENT = 0x00000400
_EXTENDED_STARTUPINFO_PRESENT = 0x00080000
_STARTF_USESTDHANDLES = 0x00000100
_HANDLE_FLAG_INHERIT = 0x00000001
_JobObjectBasicAccountingInformation = 1
_JobObjectBasicProcessIdList = 3
_JobObjectExtendedLimitInformation = 9
_THREAD_SUSPEND_COUNT = 35

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _K32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _NTDLL = ctypes.WinDLL("ntdll", use_last_error=True)

    class _Win32CallError(OSError):
        def __init__(self, message: str, winerror: int) -> None:
            super().__init__(message)
            self.winerror = winerror

    class _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("TotalUserTime", wintypes.LARGE_INTEGER),
            ("TotalKernelTime", wintypes.LARGE_INTEGER),
            ("ThisPeriodTotalUserTime", wintypes.LARGE_INTEGER),
            ("ThisPeriodTotalKernelTime", wintypes.LARGE_INTEGER),
            ("TotalPageFaultCount", wintypes.DWORD),
            ("TotalProcesses", wintypes.DWORD),
            ("ActiveProcesses", wintypes.DWORD),
            ("TotalTerminatedProcesses", wintypes.DWORD),
        ]

    class _JOBOBJECT_BASIC_PROCESS_ID_LIST_HEADER(ctypes.Structure):
        _fields_ = [
            ("NumberOfAssignedProcesses", wintypes.DWORD),
            ("NumberOfProcessIdsInList", wintypes.DWORD),
        ]

    class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    class _SYSTEM_INFO(ctypes.Structure):
        _fields_ = [
            ("wProcessorArchitecture", wintypes.WORD),
            ("wReserved", wintypes.WORD),
            ("dwPageSize", wintypes.DWORD),
            ("lpMinimumApplicationAddress", ctypes.c_void_p),
            ("lpMaximumApplicationAddress", ctypes.c_void_p),
            ("dwActiveProcessorMask", ctypes.c_size_t),
            ("dwNumberOfProcessors", wintypes.DWORD),
            ("dwProcessorType", wintypes.DWORD),
            ("dwAllocationGranularity", wintypes.DWORD),
            ("wProcessorLevel", wintypes.WORD),
            ("wProcessorRevision", wintypes.WORD),
        ]

    _K32.CreateJobObjectW.argtypes = [
        ctypes.POINTER(transport._SECURITY_ATTRIBUTES),
        wintypes.LPCWSTR,
    ]
    _K32.CreateJobObjectW.restype = wintypes.HANDLE
    _K32.GetHandleInformation.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _K32.GetHandleInformation.restype = wintypes.BOOL
    _K32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    _K32.SetInformationJobObject.restype = wintypes.BOOL
    _K32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_void_p,
    ]
    _K32.QueryInformationJobObject.restype = wintypes.BOOL
    _K32.CloseHandle.argtypes = [wintypes.HANDLE]
    _K32.CloseHandle.restype = wintypes.BOOL
    _K32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _K32.TerminateJobObject.restype = wintypes.BOOL
    _K32.IsProcessInJob.argtypes = [
        wintypes.HANDLE,
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.BOOL),
    ]
    _K32.IsProcessInJob.restype = wintypes.BOOL
    _K32.ResumeThread.argtypes = [wintypes.HANDLE]
    _K32.ResumeThread.restype = wintypes.DWORD
    _K32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _K32.WaitForSingleObject.restype = wintypes.DWORD
    _K32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _K32.GetExitCodeProcess.restype = wintypes.BOOL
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
    _K32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _K32.OpenProcess.restype = wintypes.HANDLE
    _K32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
        wintypes.DWORD,
    ]
    _K32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    _K32.GetSystemInfo.argtypes = [ctypes.POINTER(_SYSTEM_INFO)]
    _K32.GetSystemInfo.restype = None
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
    _K32.CreateProcessW.argtypes = [
        wintypes.LPCWSTR,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.BOOL,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.LPCWSTR,
        ctypes.c_void_p,
        ctypes.POINTER(transport._PROCESS_INFORMATION),
    ]
    _K32.CreateProcessW.restype = wintypes.BOOL
    _NTDLL.NtQueryInformationThread.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.ULONG,
        ctypes.POINTER(wintypes.ULONG),
    ]
    _NTDLL.NtQueryInformationThread.restype = ctypes.c_long

    _page_size_cache: int | None = None
    _REQUIRED_KERNEL32 = (
        "CreateJobObjectW",
        "GetHandleInformation",
        "SetInformationJobObject",
        "QueryInformationJobObject",
        "CloseHandle",
        "TerminateJobObject",
        "IsProcessInJob",
        "ResumeThread",
        "WaitForSingleObject",
        "GetExitCodeProcess",
        "GetProcessId",
        "GetProcessTimes",
        "OpenProcess",
        "K32GetProcessMemoryInfo",
        "GetSystemInfo",
        "InitializeProcThreadAttributeList",
        "UpdateProcThreadAttribute",
        "DeleteProcThreadAttributeList",
        "CreateProcessW",
    )

    def _win_error_text(operation: str, code: int | None = None) -> str:
        error = int(ctypes.get_last_error()) if code is None else code
        try:
            text = ctypes.FormatError(error).strip()
        except Exception:
            text = ""
        suffix = f": {text}" if text else ""
        return f"{operation} failed (winerror {error}{suffix})"

    def _require_supported() -> None:
        for name in _REQUIRED_KERNEL32:
            if not hasattr(_K32, name):
                raise OSError(f"required supervisor API unavailable: kernel32.{name}")
        if not hasattr(_NTDLL, "NtQueryInformationThread"):
            raise OSError("required supervisor API unavailable: ntdll.NtQueryInformationThread")

    def _page_size() -> int:
        global _page_size_cache
        if _page_size_cache is None:
            info = _SYSTEM_INFO()
            _K32.GetSystemInfo(ctypes.byref(info))
            size = int(info.dwPageSize)
            if size <= 0:
                raise OSError("GetSystemInfo returned invalid page size")
            _page_size_cache = size
        return _page_size_cache

    def _create_job_object() -> int:
        attributes = transport._SECURITY_ATTRIBUTES()
        attributes.nLength = ctypes.sizeof(attributes)
        attributes.lpSecurityDescriptor = None
        attributes.bInheritHandle = False
        handle = _K32.CreateJobObjectW(ctypes.byref(attributes), None)
        if not handle:
            error = int(ctypes.get_last_error())
            raise _Win32CallError(_win_error_text("CreateJobObjectW", error), error)
        return int(handle)

    def _handle_is_inheritable(handle: int) -> bool:
        flags = wintypes.DWORD(0)
        if not _K32.GetHandleInformation(handle, ctypes.byref(flags)):
            error = int(ctypes.get_last_error())
            raise _Win32CallError(_win_error_text("GetHandleInformation", error), error)
        return bool(flags.value & _HANDLE_FLAG_INHERIT)

    def _query_extended_limits(job: int) -> tuple[int, int, int, int]:
        info = transport._JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        if not _K32.QueryInformationJobObject(
            job,
            _JobObjectExtendedLimitInformation,
            ctypes.cast(ctypes.byref(info), ctypes.c_void_p),
            ctypes.sizeof(info),
            None,
        ):
            error = int(ctypes.get_last_error())
            raise _Win32CallError(
                _win_error_text("QueryInformationJobObject(extended limits)", error), error
            )
        return (
            int(info.BasicLimitInformation.LimitFlags),
            int(info.JobMemoryLimit),
            int(info.PeakJobMemoryUsed),
            int(info.PeakProcessMemoryUsed),
        )

    def _verify_job_limits(job: int, commit_limit_bytes: int) -> tuple[int, int, int]:
        flags, limit, peak_commit, _peak_process = _query_extended_limits(job)
        if not (flags & _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE):
            raise OSError("job verification failed: KILL_ON_JOB_CLOSE is not set")
        if flags & (_JOB_OBJECT_LIMIT_BREAKAWAY_OK | _JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK):
            raise OSError("job verification failed: breakaway is permitted")
        if not (flags & _JOB_OBJECT_LIMIT_JOB_MEMORY) or limit != commit_limit_bytes:
            raise OSError("job verification failed: job commit limit mismatch")
        return flags, limit, peak_commit

    def _configure_job(job: int, commit_limit_bytes: int) -> None:
        info = transport._JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = (
            _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | _JOB_OBJECT_LIMIT_JOB_MEMORY
        )
        info.JobMemoryLimit = commit_limit_bytes
        if not _K32.SetInformationJobObject(
            job,
            _JobObjectExtendedLimitInformation,
            ctypes.cast(ctypes.byref(info), ctypes.c_void_p),
            ctypes.sizeof(info),
        ):
            error = int(ctypes.get_last_error())
            raise _Win32CallError(_win_error_text("SetInformationJobObject", error), error)
        _verify_job_limits(job, commit_limit_bytes)

    def _initialize_job_attribute_list() -> tuple[Any, Any, Any]:
        size = ctypes.c_size_t(0)
        _K32.InitializeProcThreadAttributeList(None, 1, 0, ctypes.byref(size))
        if size.value == 0:
            error = int(ctypes.get_last_error())
            raise _Win32CallError(_win_error_text("InitializeProcThreadAttributeList", error), error)
        buffer = ctypes.create_string_buffer(size.value)
        pointer = ctypes.cast(buffer, ctypes.c_void_p)
        if not _K32.InitializeProcThreadAttributeList(pointer, 1, 0, ctypes.byref(size)):
            error = int(ctypes.get_last_error())
            raise _Win32CallError(_win_error_text("InitializeProcThreadAttributeList", error), error)
        return pointer, buffer, size

    def _update_job_list_attribute(pointer: Any, storage: Any) -> None:
        if not _K32.UpdateProcThreadAttribute(
            pointer,
            0,
            _PROC_THREAD_ATTRIBUTE_JOB_LIST,
            ctypes.cast(storage, ctypes.c_void_p),
            ctypes.sizeof(storage),
            None,
            None,
        ):
            error = int(ctypes.get_last_error())
            raise _Win32CallError(_win_error_text("UpdateProcThreadAttribute", error), error)

    def _delete_job_attribute_list(pointer: Any) -> None:
        _K32.DeleteProcThreadAttributeList(pointer)

    def _create_process_w(
        executable: str,
        command_buffer: Any,
        environment_buffer: Any,
        cwd: str,
        startup: Any,
        process_info: Any,
    ) -> bool:
        return bool(
            _K32.CreateProcessW(
                executable,
                ctypes.cast(command_buffer, ctypes.c_void_p),
                None,
                None,
                False,
                _CREATE_SUSPENDED | _CREATE_UNICODE_ENVIRONMENT | _EXTENDED_STARTUPINFO_PRESENT,
                ctypes.cast(environment_buffer, ctypes.c_void_p),
                cwd,
                ctypes.cast(ctypes.byref(startup), ctypes.c_void_p),
                ctypes.byref(process_info),
            )
        )

    def _create_process_in_job(
        job: int,
        executable: str,
        command_line: str,
        environment: dict[str, str],
        cwd: str,
        process_info: Any = None,
        deadline: float | None = None,
    ) -> Any:
        pointer: Any = None
        attribute_ready = False
        if process_info is None:
            process_info = transport._PROCESS_INFORMATION()
        original: BaseException | None = None
        try:
            pointer, attribute_buffer, _attribute_size = _initialize_job_attribute_list()
            attribute_ready = True
            job_list_storage = (wintypes.HANDLE * 1)(job)
            _update_job_list_attribute(pointer, job_list_storage)
            startup = transport._STARTUPINFOEXW()
            startup.StartupInfo.cb = ctypes.sizeof(transport._STARTUPINFOEXW)
            startup.StartupInfo.dwFlags = _STARTF_USESTDHANDLES
            startup.lpAttributeList = ctypes.cast(attribute_buffer, ctypes.c_void_p).value
            environment_buffer = transport._environment_block(environment)
            command_buffer = ctypes.create_unicode_buffer(command_line)
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("admission deadline reached before process creation")
            if not _create_process_w(
                executable,
                command_buffer,
                environment_buffer,
                cwd,
                startup,
                process_info,
            ):
                error = int(ctypes.get_last_error())
                raise _Win32CallError(_win_error_text("CreateProcessW", error), error)
            return process_info
        except BaseException as exc:
            original = exc
            raise
        finally:
            if attribute_ready:
                try:
                    _delete_job_attribute_list(pointer)
                except BaseException as close_exc:
                    if original is not None:
                        if _is_fatal_exception(original):
                            _add_note(
                                original,
                                f"cleanup failed: {type(close_exc).__name__}: {close_exc}",
                            )
                        elif _is_fatal_exception(close_exc):
                            raise close_exc from original
                        else:
                            raise OSError(
                                f"process creation failed: {type(original).__name__}: {original}; "
                                f"attribute cleanup failed: {type(close_exc).__name__}: {close_exc}"
                            ) from original
                    else:
                        raise

    def _close_handle(handle: int, what: str) -> None:
        if not _K32.CloseHandle(handle):
            error = int(ctypes.get_last_error())
            raise _Win32CallError(_win_error_text(f"CloseHandle({what})", error), error)

    def _terminate_job(job: int, exit_code: int) -> None:
        if not _K32.TerminateJobObject(job, exit_code):
            error = int(ctypes.get_last_error())
            raise _Win32CallError(_win_error_text("TerminateJobObject", error), error)

    def _wait_for(handle: int, timeout_ms: int) -> int:
        result = _K32.WaitForSingleObject(handle, timeout_ms)
        if result == _WAIT_FAILED:
            error = int(ctypes.get_last_error())
            raise _Win32CallError(_win_error_text("WaitForSingleObject", error), error)
        return int(result)

    def _exit_code(process: int) -> int:
        code = wintypes.DWORD(0)
        if not _K32.GetExitCodeProcess(process, ctypes.byref(code)):
            error = int(ctypes.get_last_error())
            raise _Win32CallError(_win_error_text("GetExitCodeProcess", error), error)
        return int(code.value)

    def _process_in_job(job: int, process: int) -> bool:
        contained = wintypes.BOOL(0)
        if not _K32.IsProcessInJob(process, job, ctypes.byref(contained)):
            error = int(ctypes.get_last_error())
            raise _Win32CallError(_win_error_text("IsProcessInJob", error), error)
        return bool(contained.value)

    def _process_id_from_handle(process: int) -> int:
        pid = int(_K32.GetProcessId(process))
        if pid == 0:
            error = int(ctypes.get_last_error())
            raise _Win32CallError(_win_error_text("GetProcessId", error), error)
        return pid

    def _process_creation_time(process: int) -> int:
        creation = wintypes.FILETIME()
        exit_time = wintypes.FILETIME()
        kernel_time = wintypes.FILETIME()
        user_time = wintypes.FILETIME()
        if not _K32.GetProcessTimes(
            process,
            ctypes.byref(creation),
            ctypes.byref(exit_time),
            ctypes.byref(kernel_time),
            ctypes.byref(user_time),
        ):
            error = int(ctypes.get_last_error())
            raise _Win32CallError(_win_error_text("GetProcessTimes", error), error)
        value = (int(creation.dwHighDateTime) << 32) | int(creation.dwLowDateTime)
        if value <= 0:
            raise OSError("GetProcessTimes returned invalid creation time")
        return value

    def _thread_suspend_count(thread: int) -> int:
        count = wintypes.ULONG(0)
        returned = wintypes.ULONG(0)
        status = int(
            _NTDLL.NtQueryInformationThread(
                thread,
                _THREAD_SUSPEND_COUNT,
                ctypes.byref(count),
                ctypes.sizeof(count),
                ctypes.byref(returned),
            )
        )
        if status != 0:
            raise OSError(
                f"NtQueryInformationThread(suspend count) failed (NTSTATUS 0x{status & 0xffffffff:08x})"
            )
        if int(returned.value) != ctypes.sizeof(count):
            raise OSError("NtQueryInformationThread(suspend count) returned a truncated value")
        return int(count.value)

    def _resume_thread(thread: int) -> int:
        previous = _K32.ResumeThread(thread)
        if previous == 0xFFFFFFFF:
            error = int(ctypes.get_last_error())
            raise _Win32CallError(_win_error_text("ResumeThread", error), error)
        return int(previous)

    def _open_process(pid: int) -> int:
        handle = _K32.OpenProcess(
            _PROCESS_QUERY_LIMITED_INFORMATION | _PROCESS_VM_READ | _SYNCHRONIZE,
            False,
            pid,
        )
        if not handle:
            error = int(ctypes.get_last_error())
            raise _Win32CallError(_win_error_text(f"OpenProcess({pid})", error), error)
        return int(handle)

    def _read_process_memory(process: int) -> tuple[int, int]:
        counters = _PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
        if not _K32.K32GetProcessMemoryInfo(
            process, ctypes.byref(counters), ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
        ):
            error = int(ctypes.get_last_error())
            raise _Win32CallError(_win_error_text("K32GetProcessMemoryInfo", error), error)
        working_set = int(counters.WorkingSetSize)
        private_bytes = int(counters.PrivateUsage)
        if working_set < 0 or private_bytes < 0:
            raise OSError("K32GetProcessMemoryInfo returned negative counters")
        return working_set, private_bytes
else:

    def _require_supported() -> None:
        raise OSError("Windows supervisor containment requires Windows")


@dataclass(frozen=True, slots=True)
class ProcessIdentity:
    """Immutable process identity: OS process id plus 100 ns FILETIME creation time."""

    pid: int
    creation_time: int


@dataclass(frozen=True, slots=True)
class MemberObservation:
    """One listed job member observed sequentially; status is 'ok' or 'disappeared'."""

    pid: int
    creation_time: int | None
    working_set_bytes: int | None
    private_bytes: int | None
    status: str
    diagnostic: str | None = None


@dataclass(frozen=True, slots=True)
class JobSample:
    """Bounded job sample.

    status: 'ok' (complete list matched active count, all listed members observed),
    'incomplete' (one or more listed members disappeared before observation; see
    dropped_observations), or 'unstable' (accounting active count differed from the complete
    process id list because membership changed between kernel queries). 'incomplete' takes
    precedence over 'unstable'; both active_member_count and listed_member_count are always
    reported separately.
    active_member_count is JobObjectBasicAccountingInformation.ActiveProcesses;
    total_processes is its ever-associated TotalProcesses; terminated_processes is its
    TotalTerminatedProcesses (Win32 counts limit-violation terminations, not ordinary exits).
    listed_member_count is NumberOfAssignedProcesses from a complete process id list.
    peak_job_commit_bytes is the kernel PeakJobMemoryUsed (commit, not RSS, including nested
    jobs as the kernel accounts them; never summed with inner job totals).
    """

    status: str
    dropped_observations: int
    members: tuple[MemberObservation, ...]
    active_member_count: int
    total_processes: int
    terminated_processes: int
    listed_member_count: int
    peak_job_commit_bytes: int
    job_memory_limit_bytes: int
    limit_flags: int


@dataclass(frozen=True, slots=True)
class _Accounting:
    total_processes: int
    active_processes: int
    terminated_processes: int


def _query_accounting(job: int) -> _Accounting:
    info = _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION()
    if not _K32.QueryInformationJobObject(
        job,
        _JobObjectBasicAccountingInformation,
        ctypes.cast(ctypes.byref(info), ctypes.c_void_p),
        ctypes.sizeof(info),
        None,
    ):
        error = int(ctypes.get_last_error())
        raise _Win32CallError(
            _win_error_text("QueryInformationJobObject(accounting)", error), error
        )
    return _Accounting(
        total_processes=int(info.TotalProcesses),
        active_processes=int(info.ActiveProcesses),
        terminated_processes=int(info.TotalTerminatedProcesses),
    )


def _query_process_ids(job: int) -> tuple[int, tuple[int, ...]]:
    capacity = _MAX_JOB_PROCESSES
    if type(capacity) is not int or capacity <= 0:
        raise OSError("invalid job process list capacity")
    header_size = ctypes.sizeof(_JOBOBJECT_BASIC_PROCESS_ID_LIST_HEADER)
    buffer_size = header_size + capacity * ctypes.sizeof(ctypes.c_size_t)
    buffer = ctypes.create_string_buffer(buffer_size)
    returned = wintypes.DWORD(0)
    ok = _K32.QueryInformationJobObject(
        job,
        _JobObjectBasicProcessIdList,
        ctypes.cast(buffer, ctypes.c_void_p),
        buffer_size,
        ctypes.byref(returned),
    )
    if not ok:
        error = int(ctypes.get_last_error())
        if error == _ERROR_MORE_DATA:
            raise _Win32CallError(
                "job process list truncated: more members than bounded capacity", error
            )
        raise _Win32CallError(
            _win_error_text("QueryInformationJobObject(process ids)", error), error
        )
    header = _JOBOBJECT_BASIC_PROCESS_ID_LIST_HEADER.from_buffer_copy(buffer, 0)
    assigned = int(header.NumberOfAssignedProcesses)
    listed = int(header.NumberOfProcessIdsInList)
    if assigned > capacity or listed != assigned:
        raise OSError(
            "job process list incomplete or truncated "
            f"(assigned={assigned}, listed={listed}, capacity={capacity})"
        )
    if listed == 0:
        return assigned, ()
    values = (ctypes.c_size_t * listed).from_buffer_copy(buffer, header_size)
    return assigned, tuple(int(value) for value in values)


def _add_note(exc: BaseException, text: str) -> None:
    try:
        exc.add_note(text)
    except Exception:
        pass


def _is_fatal_exception(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or not isinstance(exc, Exception)


def _close_member_handle(handle: int, label: str) -> None:
    _close_handle(handle, label)


class JobOwner:
    """Single-use context-managed owner of one outer Job Object and one suspended launch."""

    __slots__ = (
        "_commit_limit",
        "_job",
        "_entered",
        "_closed",
        "_abort_done",
        "_abort_exit_code",
        "_abort_error",
        "_launch_attempted",
        "_identity",
        "_process_handle",
        "_thread_handle",
        "_admission_deadline",
        "_resume_attempted",
        "_resumed",
        "_seen_identities",
    )

    def __init__(self, commit_limit_bytes: int) -> None:
        if sys.platform != "win32":
            raise OSError("Windows supervisor containment requires Windows")
        if type(commit_limit_bytes) is not int:
            raise TypeError("commit limit must be a built-in int")
        page = _page_size()
        if commit_limit_bytes <= 0 or commit_limit_bytes > _MAX_COMMIT_LIMIT_BYTES:
            raise ValueError("commit limit must be a positive finite byte count")
        if commit_limit_bytes % page != 0:
            raise ValueError("commit limit must be page-aligned")
        self._commit_limit = commit_limit_bytes
        self._job: int | None = None
        self._entered = False
        self._closed = False
        self._abort_done = False
        self._abort_exit_code: int | None = None
        self._abort_error: str | None = None
        self._launch_attempted = False
        self._identity: ProcessIdentity | None = None
        self._process_handle: int | None = None
        self._thread_handle: int | None = None
        self._admission_deadline: float | None = None
        self._resume_attempted = False
        self._resumed = False
        self._seen_identities: dict[int, int] = {}

    def __enter__(self) -> "JobOwner":
        if self._entered or self._closed:
            raise RuntimeError("job owner is single-use")
        _require_supported()
        job: int | None = None
        try:
            job = _create_job_object()
            if _handle_is_inheritable(job):
                raise OSError("outer job handle is inheritable")
            _configure_job(job, self._commit_limit)
        except BaseException as exc:
            if job is not None:
                try:
                    _close_handle(job, "job setup unwind")
                except BaseException as close_exc:
                    if _is_fatal_exception(exc):
                        _add_note(
                            exc,
                            f"cleanup failed: {type(close_exc).__name__}: {close_exc}",
                        )
                    elif _is_fatal_exception(close_exc):
                        raise close_exc from exc
                    else:
                        raise OSError(
                            f"job setup failed: {type(exc).__name__}: {exc}; "
                            f"cleanup failed: {type(close_exc).__name__}: {close_exc}"
                        ) from exc
            raise
        self._job = job
        self._entered = True
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        if not self._entered:
            return False
        if self._abort_done:
            return False
        exit_code, error, fatal = self._perform_abort()
        self._abort_done = True
        self._abort_exit_code = exit_code
        self._abort_error = error
        if fatal is not None:
            if error:
                _add_note(fatal, f"cleanup failed: {error}")
            if exc is not None and exc is not fatal:
                if _is_fatal_exception(exc):
                    _add_note(exc, f"cleanup raised {type(fatal).__name__}: {fatal}")
                    return False
                raise fatal from exc
            raise fatal
        if error:
            if exc is not None:
                if isinstance(exc, MemoryError) or not isinstance(exc, Exception):
                    _add_note(exc, f"cleanup failed: {error}")
                    return False
                raise OSError(f"job cleanup failed: {error}") from exc
            raise OSError(f"job cleanup failed: {error}")
        return False

    def _require_active(self) -> None:
        if not self._entered or self._closed:
            raise RuntimeError("job owner is not active")

    def _require_launched(self) -> None:
        self._require_active()
        if self._identity is None or self._process_handle is None:
            raise RuntimeError("no process has been launched in this owner")

    def launch_suspended(
        self,
        script: str,
        arguments: tuple[str, ...],
        *,
        deadline: float,
    ) -> ProcessIdentity:
        self._require_active()
        if self._launch_attempted:
            raise RuntimeError("launch already attempted for this owner")
        if type(script) is not str:
            raise TypeError("script must be a built-in str")
        if "\x00" in script:
            raise ValueError("script must not contain embedded NUL")
        if not os.path.isabs(script) or not Path(script).drive:
            raise ValueError("script must be a fully qualified absolute path string")
        if type(arguments) is not tuple or not all(type(item) is str for item in arguments):
            raise TypeError("arguments must be a tuple of built-in str")
        if any("\x00" in item for item in arguments):
            raise ValueError("arguments must not contain embedded NUL")
        if type(deadline) not in (int, float):
            raise TypeError("deadline must be a finite number")
        try:
            deadline_value = float(deadline)
        except OverflowError:
            raise ValueError("deadline must be finite") from None
        if not math.isfinite(deadline_value):
            raise ValueError("deadline must be finite")
        try:
            resolved_script = Path(script).resolve(strict=True)
        except OSError as exc:
            raise OSError("trusted script unavailable") from exc
        if not resolved_script.is_file():
            raise OSError("trusted script unavailable")
        if time.monotonic() >= deadline_value:
            raise TimeoutError("admission deadline expired before launch")
        _require_supported()
        executable = str(transport._resolve_interpreter())
        neutral_cwd = transport._NEUTRAL_CWD
        if not neutral_cwd.is_dir():
            raise OSError("neutral temporary directory unavailable")
        environment = transport._worker_environment()
        command_line = subprocess.list2cmdline(
            [executable, "-I", "-B", str(resolved_script), *arguments]
        )
        job = self._job
        if job is None:
            raise RuntimeError("job owner is not active")
        self._launch_attempted = True
        process_info = transport._PROCESS_INFORMATION()
        try:
            returned_info = _create_process_in_job(
                job,
                executable,
                command_line,
                environment,
                str(neutral_cwd),
                process_info=process_info,
                deadline=deadline_value,
            )
            if (
                returned_info is not None
                and returned_info is not process_info
                and not process_info.hProcess
                and not process_info.hThread
            ):
                process_info = returned_info
            process_handle = int(process_info.hProcess) if process_info.hProcess else 0
            thread_handle = int(process_info.hThread) if process_info.hThread else 0
            expected_pid = int(process_info.dwProcessId)
            if process_handle <= 0 or thread_handle <= 0 or expected_pid <= 0:
                if process_handle > 0:
                    self._process_handle = process_handle
                if thread_handle > 0:
                    self._thread_handle = thread_handle
                raise OSError("CreateProcessW returned incomplete process information")
            self._process_handle = process_handle
            self._thread_handle = thread_handle
            pid = _process_id_from_handle(process_handle)
            if pid != expected_pid:
                raise OSError("created process PID mismatch")
            creation_time = _process_creation_time(process_handle)
            identity = ProcessIdentity(pid=pid, creation_time=creation_time)
            if not _process_in_job(job, process_handle):
                raise OSError("containment verification failed: process is not in owned job")
            if _wait_for(process_handle, 0) != _WAIT_TIMEOUT:
                raise OSError("suspended launch exited before verification")
            suspend_count = _thread_suspend_count(thread_handle)
            if suspend_count != 1:
                raise OSError(
                    f"suspended launch verification failed: suspend count {suspend_count}, expected 1"
                )
            if time.monotonic() >= deadline_value:
                raise TimeoutError("admission deadline reached before launch completed")
            self._identity = identity
            self._admission_deadline = deadline_value
            return identity
        except BaseException as exc:
            if process_info is not None:
                adopted_process = int(process_info.hProcess) if process_info.hProcess else 0
                adopted_thread = int(process_info.hThread) if process_info.hThread else 0
                if self._process_handle is None and adopted_process > 0:
                    self._process_handle = adopted_process
                if self._thread_handle is None and adopted_thread > 0:
                    self._thread_handle = adopted_thread
            exit_code, error, fatal = self._perform_abort()
            self._abort_done = True
            self._abort_exit_code = exit_code
            self._abort_error = error
            if isinstance(exc, MemoryError) or not isinstance(exc, Exception):
                if error:
                    _add_note(exc, f"cleanup failed: {error}")
                if fatal is not None and fatal is not exc:
                    _add_note(exc, f"cleanup raised {type(fatal).__name__}: {fatal}")
                raise
            if fatal is not None:
                if error:
                    _add_note(fatal, f"cleanup failed: {error}")
                raise fatal from exc
            if error:
                raise OSError(
                    f"launch failed: {type(exc).__name__}: {exc}; cleanup failed: {error}"
                ) from exc
            raise

    def check_suspended_launch(self) -> ProcessIdentity:
        self._require_launched()
        if self._resume_attempted:
            raise RuntimeError("launch already released or resume already attempted")
        job = self._job
        process = self._process_handle
        thread = self._thread_handle
        identity = self._identity
        deadline = self._admission_deadline
        if job is None or process is None or thread is None or identity is None or deadline is None:
            raise RuntimeError("no suspended launch is held")
        if time.monotonic() >= deadline:
            raise TimeoutError("admission deadline expired before resume")
        pid = _process_id_from_handle(process)
        if pid != identity.pid:
            raise OSError("suspended launch PID mismatch")
        creation_time = _process_creation_time(process)
        if creation_time != identity.creation_time:
            raise OSError("suspended launch creation-time mismatch")
        if not _process_in_job(job, process):
            raise OSError("containment verification failed: process is not in owned job")
        if _wait_for(process, 0) != _WAIT_TIMEOUT:
            raise OSError("suspended launch exited before resume")
        suspend_count = _thread_suspend_count(thread)
        if suspend_count != 1:
            raise OSError(
                f"launch is not in initial suspended state: suspend count {suspend_count}, expected 1"
            )
        if time.monotonic() >= deadline:
            raise TimeoutError("admission deadline expired before resume")
        return identity

    def resume(self) -> None:
        self._require_launched()
        if self._resume_attempted:
            raise RuntimeError("resume already attempted; exactly one resume is allowed")
        job = self._job
        process = self._process_handle
        thread = self._thread_handle
        deadline = self._admission_deadline
        if job is None or process is None or thread is None or deadline is None:
            raise RuntimeError("no suspended launch is held")
        self.check_suspended_launch()
        if time.monotonic() >= deadline:
            raise TimeoutError("admission deadline expired before resume")
        self._resume_attempted = True
        previous = _resume_thread(thread)
        if previous != 1:
            raise OSError(
                f"ResumeThread previous suspend count was {previous}, expected 1"
            )
        self._resumed = True
        try:
            remaining = _thread_suspend_count(thread)
            if remaining != 0:
                raise OSError(
                    f"post-resume suspend count was {remaining}, expected 0"
                )
        except BaseException as exc:
            try:
                self._close_thread_handle()
            except BaseException as close_exc:
                if _is_fatal_exception(exc):
                    _add_note(
                        exc,
                        f"cleanup failed: {type(close_exc).__name__}: {close_exc}",
                    )
                elif _is_fatal_exception(close_exc):
                    raise close_exc from exc
                else:
                    raise OSError(
                        f"resume verification failed: {type(exc).__name__}: {exc}; "
                        f"cleanup failed: {type(close_exc).__name__}: {close_exc}"
                    ) from exc
            raise
        self._close_thread_handle()

    def _close_thread_handle(self) -> None:
        thread = self._thread_handle
        if thread is None:
            return
        self._thread_handle = None
        _close_handle(thread, "thread")

    def identity(self) -> ProcessIdentity:
        self._require_launched()
        job = self._job
        process = self._process_handle
        identity = self._identity
        if job is None or process is None or identity is None:
            raise RuntimeError("no process identity is held")
        pid = _process_id_from_handle(process)
        if pid != identity.pid:
            raise OSError("process identity PID mismatch")
        creation_time = _process_creation_time(process)
        if creation_time != identity.creation_time:
            raise OSError("process identity creation-time mismatch")
        if not _process_in_job(job, process):
            raise OSError("containment verification failed: process is not in owned job")
        return identity

    def _observe_member(self, pid: int) -> MemberObservation:
        job = self._job
        root_identity = self._identity
        root_handle = self._process_handle
        if job is None or root_identity is None:
            raise RuntimeError("job owner is not active")
        if pid <= 0:
            raise OSError(f"invalid process id in job list: {pid}")
        if pid == root_identity.pid:
            if root_handle is None:
                raise RuntimeError("root process handle unavailable")
            observed_pid = _process_id_from_handle(root_handle)
            if observed_pid != root_identity.pid:
                raise OSError("root process PID mismatch")
            creation_time = _process_creation_time(root_handle)
            if creation_time != root_identity.creation_time:
                raise OSError("root process identity changed")
            previous = self._seen_identities.get(pid)
            if previous is None:
                if len(self._seen_identities) >= _MAX_TRACKED_IDENTITIES:
                    raise OSError("job member identity tracking bound exceeded")
                self._seen_identities[pid] = creation_time
            elif previous != creation_time:
                raise OSError(f"root process identity changed for pid {pid}")
            if _wait_for(root_handle, 0) == _WAIT_OBJECT_0:
                return MemberObservation(
                    pid=pid,
                    creation_time=creation_time,
                    working_set_bytes=None,
                    private_bytes=None,
                    status="disappeared",
                    diagnostic="root process exited before observation",
                )
            if not _process_in_job(job, root_handle):
                raise OSError("containment verification failed: root process is not in owned job")
            try:
                working_set, private_bytes = _read_process_memory(root_handle)
            except BaseException as exc:
                if isinstance(exc, MemoryError) or not isinstance(exc, Exception):
                    raise
                if _wait_for(root_handle, 0) == _WAIT_OBJECT_0:
                    return MemberObservation(
                        pid=pid,
                        creation_time=creation_time,
                        working_set_bytes=None,
                        private_bytes=None,
                        status="disappeared",
                        diagnostic="root process exited during resource query",
                    )
                raise OSError(f"resource query failed for live root process: {exc}") from exc
            return MemberObservation(
                pid=pid,
                creation_time=creation_time,
                working_set_bytes=working_set,
                private_bytes=private_bytes,
                status="ok",
                diagnostic=None,
            )

        try:
            handle = _open_process(pid)
        except _Win32CallError as exc:
            if exc.winerror == _ERROR_INVALID_PARAMETER:
                return MemberObservation(
                    pid=pid,
                    creation_time=None,
                    working_set_bytes=None,
                    private_bytes=None,
                    status="disappeared",
                    diagnostic="process no longer exists",
                )
            if exc.winerror == _ERROR_ACCESS_DENIED:
                raise OSError(f"inaccessible live job member pid {pid}: {exc}") from exc
            raise OSError(f"failed to open job member pid {pid}: {exc}") from exc

        try:
            observation = self._observe_open_member(pid, handle)
        except BaseException as exc:
            try:
                _close_member_handle(handle, f"member {pid}")
            except BaseException as close_exc:
                if _is_fatal_exception(exc):
                    _add_note(
                        exc,
                        f"cleanup failed: {type(close_exc).__name__}: {close_exc}",
                    )
                elif _is_fatal_exception(close_exc):
                    raise close_exc from exc
                else:
                    raise OSError(
                        f"member observation failed: {type(exc).__name__}: {exc}; "
                        f"cleanup failed: {type(close_exc).__name__}: {close_exc}"
                    ) from exc
            raise
        try:
            _close_member_handle(handle, f"member {pid}")
        except BaseException as close_exc:
            if _is_fatal_exception(close_exc):
                raise
            raise OSError(
                f"member handle close failed for pid {pid}: {close_exc}"
            ) from close_exc
        return observation

    def _observe_open_member(self, pid: int, handle: int) -> MemberObservation:
        job = self._job
        if job is None:
            raise RuntimeError("job owner is not active")
        try:
            observed_pid = _process_id_from_handle(handle)
            if observed_pid != pid:
                raise OSError(f"job member PID mismatch: listed {pid}, handle {observed_pid}")
            creation_time = _process_creation_time(handle)
        except OSError as exc:
            if _wait_for(handle, 0) == _WAIT_OBJECT_0:
                return MemberObservation(
                    pid=pid,
                    creation_time=None,
                    working_set_bytes=None,
                    private_bytes=None,
                    status="disappeared",
                    diagnostic="process exited during identity query",
                )
            raise OSError(f"member identity query failed for live pid {pid}: {exc}") from exc
        previous = self._seen_identities.get(pid)
        if previous is None:
            if len(self._seen_identities) >= _MAX_TRACKED_IDENTITIES:
                raise OSError("job member identity tracking bound exceeded")
            self._seen_identities[pid] = creation_time
        elif previous != creation_time:
            raise OSError(
                f"PID reuse or member identity change detected for pid {pid}"
            )
        if _wait_for(handle, 0) == _WAIT_OBJECT_0:
            return MemberObservation(
                pid=pid,
                creation_time=creation_time,
                working_set_bytes=None,
                private_bytes=None,
                status="disappeared",
                diagnostic="process exited before observation",
            )
        if not _process_in_job(job, handle):
            raise OSError(
                f"containment verification failed: live member pid {pid} is not in owned job"
            )
        try:
            working_set, private_bytes = _read_process_memory(handle)
        except BaseException as exc:
            if isinstance(exc, MemoryError) or not isinstance(exc, Exception):
                raise
            if _wait_for(handle, 0) == _WAIT_OBJECT_0:
                return MemberObservation(
                    pid=pid,
                    creation_time=creation_time,
                    working_set_bytes=None,
                    private_bytes=None,
                    status="disappeared",
                    diagnostic="process exited during resource query",
                )
            raise OSError(
                f"resource query failed for live job member pid {pid}: {exc}"
            ) from exc
        return MemberObservation(
            pid=pid,
            creation_time=creation_time,
            working_set_bytes=working_set,
            private_bytes=private_bytes,
            status="ok",
            diagnostic=None,
        )

    def sample(self) -> JobSample:
        self._require_active()
        job = self._job
        if job is None:
            raise RuntimeError("job owner is not active")
        flags, limit, peak_commit = _verify_job_limits(job, self._commit_limit)
        accounting = _query_accounting(job)
        assigned, pids = _query_process_ids(job)
        if len(set(pids)) != len(pids):
            raise OSError("job process list contains duplicate process ids")
        members: list[MemberObservation] = []
        dropped = 0
        for pid in pids:
            observation = self._observe_member(pid)
            if observation.status == "disappeared":
                dropped += 1
            members.append(observation)
        if dropped > 0:
            status = "incomplete"
        elif accounting.active_processes != assigned:
            status = "unstable"
        else:
            status = "ok"
        return JobSample(
            status=status,
            dropped_observations=dropped,
            members=tuple(members),
            active_member_count=accounting.active_processes,
            total_processes=accounting.total_processes,
            terminated_processes=accounting.terminated_processes,
            listed_member_count=assigned,
            peak_job_commit_bytes=peak_commit,
            job_memory_limit_bytes=limit,
            limit_flags=flags,
        )

    def wait_exit(self, timeout_s: float) -> int | None:
        self._require_launched()
        if type(timeout_s) not in (int, float):
            raise TypeError("timeout_s must be a finite number")
        try:
            timeout_value = float(timeout_s)
        except OverflowError:
            raise ValueError("timeout_s must be finite") from None
        if not math.isfinite(timeout_value) or timeout_value < 0.0:
            raise ValueError("timeout_s must be finite and nonnegative")
        process = self._process_handle
        if process is None:
            raise RuntimeError("no process handle is held")
        timeout_ms = min(int(timeout_value * 1000.0), 0x7FFFFFFF)
        result = _wait_for(process, timeout_ms)
        if result == _WAIT_TIMEOUT:
            return None
        if result != _WAIT_OBJECT_0:
            raise OSError(f"unexpected WaitForSingleObject result {result}")
        return _exit_code(process)

    def abort(self) -> int | None:
        if self._abort_done:
            if self._abort_error:
                raise OSError(f"job cleanup failed: {self._abort_error}")
            return self._abort_exit_code
        self._require_active()
        exit_code, error, fatal = self._perform_abort()
        self._abort_done = True
        self._abort_exit_code = exit_code
        self._abort_error = error
        if fatal is not None:
            if error:
                _add_note(fatal, f"cleanup failed: {error}")
            raise fatal
        if error:
            raise OSError(f"job cleanup failed: {error}")
        return exit_code

    def _perform_abort(self) -> tuple[int | None, str | None, BaseException | None]:
        errors: list[str] = []
        fatal: BaseException | None = None
        job = self._job
        process_handle = self._process_handle
        exit_code: int | None = None

        def record(exc: BaseException, what: str) -> None:
            nonlocal fatal
            if _is_fatal_exception(exc):
                if fatal is None:
                    fatal = exc
            else:
                errors.append(f"{what}: {type(exc).__name__}: {exc}")

        def attempt(what: str, action: Callable[[], Any]) -> tuple[bool, Any]:
            try:
                return True, action()
            except BaseException as exc:
                record(exc, what)
                return False, None

        deadline: float | None = None
        try:
            deadline = time.monotonic() + MAX_CLEANUP_S
        except BaseException as exc:
            record(exc, "cleanup clock")

        def remaining_ms() -> int:
            if deadline is None:
                return 0
            remaining = deadline - time.monotonic()
            return 0 if remaining <= 0.0 else max(1, int(remaining * 1000.0))

        try:
            if job is not None:
                attempt("TerminateJobObject", lambda: _terminate_job(job, _TERMINATED_EXIT_CODE))
                if process_handle is not None:
                    ok_wait, waited = attempt(
                        "WaitForSingleObject(root)",
                        lambda: _wait_for(process_handle, remaining_ms()),
                    )
                    if ok_wait and waited != _WAIT_OBJECT_0:
                        if waited == _WAIT_TIMEOUT:
                            errors.append("root process did not terminate within cleanup budget")
                        else:
                            errors.append(f"root process wait returned {waited}")
                    elif ok_wait:
                        ok_code, code = attempt(
                            "GetExitCodeProcess",
                            lambda: _exit_code(process_handle),
                        )
                        if ok_code:
                            exit_code = int(code)
                drained = False
                detail = "drain not checked"
                time_exceeded = False
                while True:
                    try:
                        accounting = _query_accounting(job)
                        assigned, pids = _query_process_ids(job)
                        now = time.monotonic()
                    except BaseException as exc:
                        record(exc, "drain query")
                        break
                    detail = (
                        f"ActiveProcesses={accounting.active_processes}, "
                        f"assigned={assigned}, listed={len(pids)}"
                    )
                    if deadline is None:
                        break
                    if now >= deadline:
                        time_exceeded = True
                        break
                    if (
                        accounting.active_processes == 0
                        and assigned == 0
                        and len(pids) == 0
                    ):
                        drained = True
                        break
                    try:
                        time.sleep(0.005)
                    except BaseException as exc:
                        record(exc, "cleanup backoff")
                        break
                if not drained:
                    if time_exceeded:
                        errors.append(
                            f"cleanup budget exceeded; job drain not proven ({detail})"
                        )
                    else:
                        errors.append(
                            f"job drain not proven within cleanup budget ({detail})"
                        )
        except BaseException as exc:
            record(exc, "cleanup")
        finally:
            thread = self._thread_handle
            if thread is not None:
                self._thread_handle = None
                attempt(
                    "CloseHandle(thread)",
                    lambda handle=thread: _close_handle(handle, "thread"),
                )
            process = self._process_handle
            if process is not None:
                self._process_handle = None
                attempt(
                    "CloseHandle(process)",
                    lambda handle=process: _close_handle(handle, "process"),
                )
            job_handle = self._job
            if job_handle is not None:
                self._job = None
                attempt(
                    "CloseHandle(job)",
                    lambda handle=job_handle: _close_handle(handle, "job"),
                )
            self._closed = True
            self._entered = False
        if deadline is not None:
            try:
                final_now = time.monotonic()
            except BaseException as exc:
                record(exc, "cleanup clock")
            else:
                if final_now >= deadline:
                    errors.append(
                        "cleanup exceeded cleanup budget during final handle close"
                    )
        return exit_code, ("; ".join(errors) if errors else None), fatal
