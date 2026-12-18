"""PRISM-TASK-0039 tests: Windows creation-time containment and job accounting primitive.

Disposable, finite, self-terminating synthetic scripts and temp outputs only. No archived
inputs, no simulator, no detector model, no real stage, no experiment and no memory-pressure
allocation. Launcher and observer use independent process handles holding fixture identities
and parent-side cleanup on failure; no unrelated processes are touched.
"""

from __future__ import annotations

import ast
import ctypes
import ctypes.wintypes as wintypes
import gc
import json
import msvcrt
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from prism import attribution_job as jobs
from prism import attribution_transport as transport

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
CAP = 4 * 1024 ** 3
WAIT_TIMEOUT = 0x102
WAIT_OBJECT_0 = 0
PROCESS_TERMINATE = 0x0001
SYNCHRONIZE = 0x00100000
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
STILL_ACTIVE = 259

_K = ctypes.WinDLL("kernel32", use_last_error=True)
_K.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_K.OpenProcess.restype = wintypes.HANDLE
_K.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
_K.WaitForSingleObject.restype = wintypes.DWORD
_K.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
_K.TerminateProcess.restype = wintypes.BOOL
_K.GetProcessTimes.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(wintypes.FILETIME),
    ctypes.POINTER(wintypes.FILETIME),
    ctypes.POINTER(wintypes.FILETIME),
    ctypes.POINTER(wintypes.FILETIME),
]
_K.GetProcessTimes.restype = wintypes.BOOL
_K.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
_K.GetExitCodeProcess.restype = wintypes.BOOL
_K.CloseHandle.argtypes = [wintypes.HANDLE]
_K.CloseHandle.restype = wintypes.BOOL
_K.GetCurrentProcess.restype = wintypes.HANDLE
_K.GetProcessHandleCount.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
_K.GetProcessHandleCount.restype = wintypes.BOOL
_K.GetHandleInformation.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
_K.GetHandleInformation.restype = wintypes.BOOL
_K.ResumeThread.argtypes = [wintypes.HANDLE]
_K.ResumeThread.restype = wintypes.DWORD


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


@pytest.fixture(autouse=True)
def _headroom_fixture() -> None:
    _assert_headroom()


def _win_error(operation: str, code: int | None = None) -> tuple[int, str]:
    error = int(ctypes.get_last_error()) if code is None else code
    return error, f"{operation} failed (winerror {error})"


def _open_process_handle(pid: int, access: int) -> int:
    handle = _K.OpenProcess(access, False, pid)
    if not handle:
        error, message = _win_error(f"OpenProcess({pid})")
        exc = OSError(message)
        exc.winerror = error  # type: ignore[attr-defined]
        raise exc
    return int(handle)


def _handle_creation_time(handle: int) -> int:
    creation = wintypes.FILETIME()
    exit_time = wintypes.FILETIME()
    kernel_time = wintypes.FILETIME()
    user_time = wintypes.FILETIME()
    if not _K.GetProcessTimes(
        handle,
        ctypes.byref(creation),
        ctypes.byref(exit_time),
        ctypes.byref(kernel_time),
        ctypes.byref(user_time),
    ):
        raise OSError(f"GetProcessTimes failed (winerror {ctypes.get_last_error()})")
    return (int(creation.dwHighDateTime) << 32) | int(creation.dwLowDateTime)


def _wait_handle(handle: int, timeout_ms: int) -> int:
    result = _K.WaitForSingleObject(handle, timeout_ms)
    if result == 0xFFFFFFFF:
        raise OSError(f"WaitForSingleObject failed (winerror {ctypes.get_last_error()})")
    return int(result)


def _is_alive(handle: int) -> bool:
    return _wait_handle(handle, 0) == WAIT_TIMEOUT


def _assert_alive(handle: int, label: str) -> None:
    assert _wait_handle(handle, 0) == WAIT_TIMEOUT, f"{label} was not alive"


def _assert_signaled(handle: int, label: str, timeout_s: float = 5.0) -> None:
    remaining = max(1, int(timeout_s * 1000.0))
    waited = _wait_handle(handle, remaining)
    assert waited == WAIT_OBJECT_0, f"{label} was not signaled within {timeout_s}s (wait={waited})"


def _terminate_handle(handle: int, code: int = 1) -> None:
    if _wait_handle(handle, 0) == WAIT_TIMEOUT:
        _K.TerminateProcess(handle, code)
        _wait_handle(handle, 5000)


def _handle_count() -> int:
    count = wintypes.DWORD(0)
    assert _K.GetProcessHandleCount(_K.GetCurrentProcess(), ctypes.byref(count))
    return int(count.value)


def _handle_is_inheritable_test(handle: int) -> bool:
    flags = wintypes.DWORD(0)
    if not _K.GetHandleInformation(handle, ctypes.byref(flags)):
        raise OSError(f"GetHandleInformation failed (winerror {ctypes.get_last_error()})")
    return bool(flags.value & 1)


class _Handles:
    def __init__(self) -> None:
        self._handles: list[tuple[str, int]] = []

    def open(self, label: str, pid: int, *, access: int | None = None) -> int:
        if access is None:
            access = SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE
        handle = _open_process_handle(pid, access)
        self._handles.append((label, handle))
        return handle

    def close_all(self, *, terminate_alive: bool = True) -> None:
        errors: list[str] = []
        handles = list(reversed(self._handles))
        self._handles.clear()
        for label, handle in handles:
            try:
                if terminate_alive:
                    _terminate_handle(handle)
                if not _K.CloseHandle(handle):
                    errors.append(f"CloseHandle({label}) failed")
            except BaseException as exc:  # pragma: no cover - safety cleanup
                errors.append(f"{label}: {exc}")
        if errors:
            raise AssertionError("; ".join(errors))


@pytest.fixture(scope="session", autouse=True)
def _warm_first_process_creation(tmp_path_factory: pytest.TempPathFactory) -> None:
    _assert_headroom()
    directory = tmp_path_factory.mktemp("warm")
    out_path = directory / "warm.json"
    script = directory / "warm.py"
    script.write_text(
        "import json, os, sys, time\n"
        "with open(sys.argv[1], 'w', encoding='utf-8') as handle:\n"
        "    json.dump({'pid': os.getpid()}, handle)\n"
        "time.sleep(0.15)\n",
        encoding="utf-8",
    )
    with jobs.JobOwner(CAP) as owner:
        owner.launch_suspended(str(script), (str(out_path),), deadline=time.monotonic() + 30.0)
        owner.resume()
        deadline = time.monotonic() + 15.0
        while not out_path.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert out_path.exists()
        owner.sample()
        assert owner.wait_exit(10.0) == 0


def _fixture_threads() -> list[str]:
    return [thread.name for thread in threading.enumerate() if thread.name.startswith("prism-")]


_OPEN_OWNERS: list[jobs.JobOwner] = []


def _quiet_owner_exit(owner: jobs.JobOwner) -> None:
    if getattr(owner, "_closed", False):
        return
    try:
        owner.__exit__(None, None, None)
    except BaseException:
        pass


def _enter_owner() -> jobs.JobOwner:
    owner = jobs.JobOwner(CAP)
    owner.__enter__()
    _OPEN_OWNERS.append(owner)
    return owner


@pytest.fixture(autouse=True)
def _cleanup_open_owners() -> Any:
    yield
    while _OPEN_OWNERS:
        _quiet_owner_exit(_OPEN_OWNERS.pop())


def _write_script(directory: Path, name: str, source: str) -> Path:
    path = directory / name
    path.write_text(source, encoding="utf-8")
    return path


def _wait_exists(path: Path, timeout_s: float, what: str) -> None:
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        if time.monotonic() >= deadline:
            pytest.fail(f"timed out waiting for {what}")
        time.sleep(0.01)


def _wait_file_gone(path: Path, timeout_s: float = 1.0) -> None:
    deadline = time.monotonic() + timeout_s
    while path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)


_SLEEP_CHILD = """import json, os, sys, time
out_path = sys.argv[1]
delay = float(sys.argv[2])
exit_code = int(sys.argv[3])
data = {
    "pid": os.getpid(),
    "ppid": os.getppid(),
    "argv": sys.argv,
    "cwd": os.getcwd(),
    "executable": sys.executable,
    "base_executable": sys._base_executable,
    "prefix": sys.prefix,
    "base_prefix": sys.base_prefix,
    "flags": {
        "isolated": int(sys.flags.isolated),
        "ignore_environment": int(sys.flags.ignore_environment),
        "no_user_site": int(sys.flags.no_user_site),
        "dont_write_bytecode": int(sys.flags.dont_write_bytecode),
    },
    "env": sorted(os.environ.keys()),
}
tmp = out_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump(data, handle, sort_keys=True)
os.replace(tmp, out_path)
time.sleep(delay)
raise SystemExit(exit_code)
"""

_CANARY_CHILD = """import json, os, sys, time
marker = sys.argv[1]
with open(marker, "a", encoding="utf-8") as handle:
    handle.write(json.dumps({"pid": os.getpid(), "ppid": os.getppid()}) + "\\n")
    handle.flush()
time.sleep(30)
"""

_INSPECT_CHILD = """import ctypes, ctypes.wintypes, json, os, sys, time
out_path = sys.argv[1]
handle_values = [int(item) for item in sys.argv[2].split(",") if item]
explicit_args = sys.argv[3:]
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.GetFinalPathNameByHandleW.argtypes = [
    ctypes.wintypes.HANDLE,
    ctypes.wintypes.LPWSTR,
    ctypes.wintypes.DWORD,
    ctypes.wintypes.DWORD,
]
kernel32.GetFinalPathNameByHandleW.restype = ctypes.wintypes.DWORD
leaked_paths = []
for value in handle_values:
    path_buffer = ctypes.create_unicode_buffer(32768)
    length = kernel32.GetFinalPathNameByHandleW(value, path_buffer, len(path_buffer), 0)
    if 0 < length < len(path_buffer):
        leaked_paths.append(path_buffer.value)
data = {
    "pid": os.getpid(),
    "ppid": os.getppid(),
    "argv": sys.argv,
    "explicit_args": explicit_args,
    "cwd": os.getcwd(),
    "executable": sys.executable,
    "base_executable": sys._base_executable,
    "prefix": sys.prefix,
    "base_prefix": sys.base_prefix,
    "flags": {
        "isolated": int(sys.flags.isolated),
        "ignore_environment": int(sys.flags.ignore_environment),
        "no_user_site": int(sys.flags.no_user_site),
        "dont_write_bytecode": int(sys.flags.dont_write_bytecode),
    },
    "env": sorted(os.environ.keys()),
    "stdlib": [str(sys.stdin), str(sys.stdout), str(sys.stderr)],
    "leaked_paths": leaked_paths,
}
tmp = out_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump(data, handle, sort_keys=True)
os.replace(tmp, out_path)
time.sleep(0.8)
"""

_PIDS_CHILD = """import json, os, subprocess, sys, time
out_path = sys.argv[1]
delay = float(sys.argv[2])
exit_code = int(sys.argv[3])
grandchild = subprocess.Popen(
    [sys.executable, "-I", "-B", "-c", "import time; time.sleep(120)"],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
pids = {
    "launcher": os.getppid(),
    "interpreter": os.getpid(),
    "grandchild": grandchild.pid,
}
tmp = out_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump(pids, handle, sort_keys=True)
os.replace(tmp, out_path)
time.sleep(delay)
raise SystemExit(exit_code)
"""

_CHURN_CHILD = """import json, os, subprocess, sys, time
out_path = sys.argv[1]
persistent = [
    subprocess.Popen(
        [sys.executable, "-I", "-B", "-c", "import time; time.sleep(0.3)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(3)
]
tmp = out_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump({"interpreter": os.getpid(), "children": [item.pid for item in persistent]}, handle)
os.replace(tmp, out_path)
for _ in range(6):
    subprocess.Popen(
        [sys.executable, "-I", "-B", "-c", "import time; time.sleep(0.04)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.04)
time.sleep(0.35)
"""


# ---------------------------------------------------------------------------
# Source boundary, argument validation, state errors
# ---------------------------------------------------------------------------


def test_job_source_contract_and_import_boundary(tmp_path: Path) -> None:
    assert jobs.MAX_CLEANUP_S == 5.0
    assert jobs.__all__ == (
        "JobOwner",
        "JobSample",
        "MemberObservation",
        "ProcessIdentity",
        "MAX_CLEANUP_S",
    )
    assert 0 < jobs._MAX_JOB_PROCESSES <= 4096
    assert 0 < jobs._MAX_TRACKED_IDENTITIES <= 65536
    assert jobs.ProcessIdentity.__slots__
    identity = jobs.ProcessIdentity(pid=1, creation_time=2)
    with pytest.raises((AttributeError, TypeError)):
        identity.pid = 2  # type: ignore[misc]
    sample_fields = set(jobs.JobSample.__dataclass_fields__)
    assert {
        "status",
        "dropped_observations",
        "members",
        "active_member_count",
        "total_processes",
        "terminated_processes",
        "listed_member_count",
        "peak_job_commit_bytes",
        "job_memory_limit_bytes",
        "limit_flags",
    } <= sample_fields
    member_fields = set(jobs.MemberObservation.__dataclass_fields__)
    assert {"pid", "creation_time", "working_set_bytes", "private_bytes", "status"} <= member_fields

    source = (SRC_ROOT / "prism" / "attribution_job.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                module_name = node.module or ""
                if module_name == "prism":
                    imported.add(f"prism.{alias.name}")
                else:
                    imported.add(module_name)
    allowed = {
        "__future__",
        "ctypes",
        "ctypes.wintypes",
        "dataclasses",
        "math",
        "os",
        "pathlib",
        "subprocess",
        "sys",
        "time",
        "typing",
        "prism.attribution_transport",
    }
    assert imported <= allowed
    assert not any(
        item.startswith(
            ("prism.detector", "prism.controller", "prism.pilot", "prism.scenario", "prism.world", "prism.discovery", "research")
        )
        for item in imported
    )
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    for forbidden in (
        "AssignProcessToJobObject",
        "CreateToolhelp32Snapshot",
        "Process32First",
        "Process32Next",
        "Process32FirstW",
        "TerminateProcess",
        "ShellExecuteW",
        "system",
        "popen",
    ):
        assert forbidden not in attributes
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert "eval" not in names and "exec" not in names

    # Importing in a fresh isolated interpreter must not require the simulator or write
    # a file into an empty working directory.
    empty_cwd = tmp_path / "empty-import-cwd"
    empty_cwd.mkdir()
    probe = (
        "import sys; "
        f"sys.path.insert(0, {str(SRC_ROOT)!r}); "
        "import prism.attribution_job as module; "
        "print(module.MAX_CLEANUP_S); "
        "print(','.join(sorted(name for name in sys.modules if name.startswith('prism.'))))"
    )
    result = subprocess.run(
        [str(Path(sys.executable).resolve()), "-I", "-B", "-c", probe],
        cwd=str(empty_cwd),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert lines[0] == "5.0"
    imported_modules = set(lines[1].split(","))
    assert imported_modules <= {
        "prism.attribution_job",
        "prism.attribution_transport",
        "prism.observation",
    }
    assert list(empty_cwd.iterdir()) == []


def test_commit_limit_and_launch_argument_validation_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    for bad in (True, False, 0, -4096, CAP + 1, 4096.5, "4294967296", None, 1 << 64):
        with pytest.raises((TypeError, ValueError)):
            jobs.JobOwner(bad)  # type: ignore[arg-type]
    assert _handle_count() == before

    script = _write_script(tmp_path, "child.py", _SLEEP_CHILD)
    out_path = tmp_path / "out.json"
    launches: list[object] = []

    def must_not_create(*args: object, **kwargs: object) -> Any:
        launches.append((args, kwargs))
        raise AssertionError("launch reached process creation")

    with monkeypatch.context() as patch:
        patch.setattr(jobs, "_create_process_in_job", must_not_create)
        owner = jobs.JobOwner(CAP)
        with pytest.raises(RuntimeError):
            owner.launch_suspended(str(script), (), deadline=time.monotonic() + 5.0)
        with pytest.raises(RuntimeError):
            owner.sample()
        with pytest.raises(RuntimeError):
            owner.identity()
        with pytest.raises(RuntimeError):
            owner.wait_exit(1.0)
        with pytest.raises(RuntimeError):
            owner.check_suspended_launch()
        with pytest.raises(RuntimeError):
            owner.resume()
        with pytest.raises(RuntimeError):
            owner.abort()
        with owner:
            with pytest.raises(RuntimeError):
                owner.__enter__()
            future = time.monotonic() + 10.0
            for bad_script in (123, None, b"x", "relative.py", str(tmp_path / "missing.py"), str(tmp_path)):
                with pytest.raises((TypeError, ValueError, OSError)):
                    owner.launch_suspended(bad_script, (), deadline=future)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                owner.launch_suspended(str(script), ["a"], deadline=future)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                owner.launch_suspended(str(script), (1,), deadline=future)  # type: ignore[arg-type]
            for bad_deadline in (True, "10", None, float("nan"), float("inf"), float("-inf"), 10**400):
                with pytest.raises((TypeError, ValueError)):
                    owner.launch_suspended(str(script), (str(out_path), "0", "0"), deadline=bad_deadline)  # type: ignore[arg-type]
            with pytest.raises(TimeoutError):
                owner.launch_suspended(
                    str(script), (str(out_path), "0", "0"), deadline=time.monotonic() - 1.0
                )
            with pytest.raises(RuntimeError):
                owner.resume()
            with pytest.raises(RuntimeError):
                owner.check_suspended_launch()
        with pytest.raises(RuntimeError):
            owner.sample()
        assert owner.abort() is None
    assert launches == []
    assert not out_path.exists()
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_unavailable_api_and_setup_failure_close_job_without_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    script = _write_script(tmp_path, "canary.py", _CANARY_CHILD)
    marker = tmp_path / "canary.txt"
    created_jobs: list[int] = []
    original_create = jobs._create_job_object

    def spy_create_job() -> int:
        handle = original_create()
        created_jobs.append(handle)
        return handle

    launches: list[object] = []

    def forbidden_launch(*args: object, **kwargs: object) -> Any:
        launches.append((args, kwargs))
        raise AssertionError("launch reached process creation")

    with monkeypatch.context() as patch:
        patch.setattr(jobs, "_create_job_object", spy_create_job)
        patch.setattr(jobs, "_create_process_in_job", forbidden_launch)
        patch.setattr(
            jobs,
            "_require_supported",
            lambda: (_ for _ in ()).throw(OSError("fixture API unavailable")),
        )
        with pytest.raises(OSError, match="fixture API unavailable"):
            with jobs.JobOwner(CAP):
                pass
        assert created_jobs == []
        assert launches == []

    with monkeypatch.context() as patch:
        patch.setattr(jobs, "_create_job_object", spy_create_job)
        patch.setattr(jobs, "_create_process_in_job", forbidden_launch)
        patch.setattr(
            jobs,
            "_configure_job",
            lambda job, limit: (_ for _ in ()).throw(OSError("fixture job setup failure")),
        )
        with pytest.raises(OSError, match="fixture job setup failure"):
            with jobs.JobOwner(CAP):
                pass
        assert len(created_jobs) == 1
        flags = wintypes.DWORD(0)
        assert not _K.GetHandleInformation(created_jobs[0], ctypes.byref(flags))
        assert launches == []

    for injected in (
        (jobs._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, CAP, 0, 0),
        (jobs._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | jobs._JOB_OBJECT_LIMIT_JOB_MEMORY | jobs._JOB_OBJECT_LIMIT_BREAKAWAY_OK, CAP, 0, 0),
        (jobs._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | jobs._JOB_OBJECT_LIMIT_JOB_MEMORY | jobs._JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK, CAP, 0, 0),
        (jobs._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | jobs._JOB_OBJECT_LIMIT_JOB_MEMORY, CAP + 4096, 0, 0),
        (jobs._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, CAP, 0, 0),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(jobs, "_query_extended_limits", lambda job, value=injected: value)
            with pytest.raises(OSError, match="job verification failed"):
                with jobs.JobOwner(CAP):
                    pass
    assert not marker.exists()
    assert _handle_count() == before
    assert _fixture_threads() == []


# ---------------------------------------------------------------------------
# Normal launch, restrictions, membership, identity, exits, handle balance
# ---------------------------------------------------------------------------


def test_success_launch_membership_identity_restrictions_and_balance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    guard = _Handles()
    poison_dir = tmp_path / "poison"
    poison_dir.mkdir()
    monkeypatch.setenv("PYTHONPATH", str(poison_dir))
    monkeypatch.setenv("PRISM_PRIVATE_SEED", "3901")
    monkeypatch.setenv("__PYVENV_LAUNCHER__", str(poison_dir / "python.exe"))
    leak_path = tmp_path / "leak.txt"
    leak_path.write_bytes(b"leak")
    leak_fd = os.open(str(leak_path), os.O_RDWR)
    os.set_handle_inheritable(leak_fd, True)
    leak_handle = int(msvcrt.get_osfhandle(leak_fd))
    assert os.get_handle_inheritable(leak_fd)
    script = _write_script(tmp_path, "inspect.py", _INSPECT_CHILD)
    out_path = tmp_path / "inspect.json"
    explicit = ("a b", 'quote"here', "--flag=1", "")
    try:
        with jobs.JobOwner(CAP) as owner:
            job_handle = owner._job
            assert job_handle is not None
            assert not _handle_is_inheritable_test(job_handle)
            handle_list = f"{leak_handle},{job_handle}"
            identity = owner.launch_suspended(
                str(script), (str(out_path), handle_list, *explicit), deadline=time.monotonic() + 30.0
            )
            assert owner._job == job_handle
            assert owner._process_handle is not None
            assert not _handle_is_inheritable_test(owner._process_handle)
            assert identity == owner.check_suspended_launch()
            assert identity == owner.identity()
            assert owner.identity().creation_time > 0
            owner.resume()
            _wait_exists(out_path, 15.0, "inspect marker")
            info = json.loads(out_path.read_text(encoding="utf-8"))
            assert info["pid"] != identity.pid
            assert info["ppid"] == identity.pid
            interpreter_pid = int(info["pid"])
            launcher_handle = guard.open("launcher", identity.pid)
            interpreter_handle = guard.open("interpreter", interpreter_pid)
            assert _handle_creation_time(launcher_handle) == identity.creation_time
            interpreter_creation = _handle_creation_time(interpreter_handle)
            _assert_alive(launcher_handle, "launcher")
            _assert_alive(interpreter_handle, "interpreter")
            sample = owner.sample()
            assert sample.status == "ok", sample
            assert sample.dropped_observations == 0
            assert sample.active_member_count == sample.listed_member_count == len(sample.members)
            assert sample.active_member_count >= 2
            assert sample.total_processes >= 2
            assert sample.terminated_processes >= 0
            assert sample.job_memory_limit_bytes == CAP
            assert sample.peak_job_commit_bytes > 0 and sample.peak_job_commit_bytes <= CAP
            assert sample.limit_flags & jobs._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            assert sample.limit_flags & jobs._JOB_OBJECT_LIMIT_JOB_MEMORY
            assert not (sample.limit_flags & (jobs._JOB_OBJECT_LIMIT_BREAKAWAY_OK | jobs._JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK))
            by_pid = {member.pid: member for member in sample.members}
            assert set(by_pid) == {identity.pid, interpreter_pid}
            assert by_pid[identity.pid].status == "ok"
            assert by_pid[identity.pid].creation_time == identity.creation_time
            assert by_pid[interpreter_pid].status == "ok"
            assert by_pid[interpreter_pid].creation_time == interpreter_creation
            for member in sample.members:
                assert isinstance(member.working_set_bytes, int) and member.working_set_bytes > 0
                assert isinstance(member.private_bytes, int) and member.private_bytes > 0
            assert owner.wait_exit(10.0) == 0
            assert owner.identity() == identity
            after = owner.sample()
            assert after.status == "ok"
            assert after.active_member_count == 0
            assert after.listed_member_count == 0
            assert after.dropped_observations == 0
            assert after.members == ()
            assert after.total_processes >= 2
            assert after.peak_job_commit_bytes >= sample.peak_job_commit_bytes
            exit_code = owner.abort()
            assert exit_code == 0
            assert owner.abort() == 0
            with pytest.raises(RuntimeError):
                owner.sample()
        _assert_signaled(launcher_handle, "launcher after exit")
        _assert_signaled(interpreter_handle, "interpreter after exit")
        assert info["explicit_args"] == list(explicit)
        assert info["argv"][0] == str(script.resolve())
        assert info["argv"][1] == str(out_path)
        assert info["argv"][2] == handle_list
        assert info["argv"][3:] == list(explicit)
        assert info["flags"] == {
            "isolated": 1,
            "ignore_environment": 1,
            "no_user_site": 1,
            "dont_write_bytecode": 1,
        }
        assert Path(info["cwd"]).resolve() == transport._NEUTRAL_CWD
        assert Path(info["executable"]).resolve() == Path(sys.executable).resolve()
        assert Path(info["prefix"]).resolve() == Path(sys.prefix).resolve()
        assert Path(info["base_prefix"]).resolve() == Path(sys.base_prefix).resolve()
        assert Path(info["prefix"]).resolve() != Path(info["base_prefix"]).resolve()
        assert Path(info["base_executable"]).resolve() != Path(info["executable"]).resolve()
        env_upper = {item.upper() for item in info["env"]}
        allowed_upper = {item.upper() for item in transport._ENV_ALLOWLIST}
        assert env_upper <= allowed_upper
        assert env_upper == {item.upper() for item in transport._worker_environment()}
        assert "PYTHONPATH" not in env_upper
        assert "__PYVENV_LAUNCHER__" not in env_upper
        assert "PRISM_PRIVATE_SEED" not in env_upper
        assert info["stdlib"] == ["None", "None", "None"]
        leaked_paths = [
            os.path.normcase(os.path.realpath(item.removeprefix("\\?\\")))
            for item in info["leaked_paths"]
        ]
        assert os.path.normcase(os.path.realpath(leak_path)) not in leaked_paths
    finally:
        os.close(leak_fd)
        guard.close_all()
        _wait_file_gone(out_path.with_suffix(".tmp"))
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_nonzero_exit_identity_and_abort_returns_exit_code(tmp_path: Path) -> None:
    before = _handle_count()
    script = _write_script(tmp_path, "nonzero.py", _SLEEP_CHILD)
    out_path = tmp_path / "nonzero.json"
    marker = tmp_path / "nonzero.ready"
    with jobs.JobOwner(CAP) as owner:
        identity = owner.launch_suspended(
            str(script), (str(out_path), "0.0", "7"), deadline=time.monotonic() + 30.0
        )
        assert identity == owner.identity()
        owner.resume()
        _wait_exists(out_path, 15.0, "nonzero marker")
        assert owner.wait_exit(10.0) == 7
        info = json.loads(out_path.read_text(encoding="utf-8"))
        assert info["pid"] != identity.pid
        assert info["ppid"] == identity.pid
        assert owner.abort() == 7
    assert not marker.exists()
    assert _handle_count() == before
    assert _fixture_threads() == []


# ---------------------------------------------------------------------------
# Suspended canary, absent resume, resume once, suspend-count fixture canary
# ---------------------------------------------------------------------------


def test_suspended_canary_absent_resume_and_resume_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    guard = _Handles()
    script = _write_script(tmp_path, "canary.py", _CANARY_CHILD)
    try:
        # Absent resume: only the suspended launcher exists, then context exit kills it.
        marker_a = tmp_path / "canary_a.txt"
        owner = _enter_owner()
        try:
            identity_a = owner.launch_suspended(str(script), (str(marker_a),), deadline=time.monotonic() + 30.0)
            launcher_a = guard.open("suspended launcher", identity_a.pid)
            assert _handle_creation_time(launcher_a) == identity_a.creation_time
            time.sleep(0.15)
            assert not marker_a.exists()
            suspended_sample = owner.sample()
            assert suspended_sample.status == "ok", suspended_sample
            assert suspended_sample.active_member_count == suspended_sample.listed_member_count == 1
            assert [member.pid for member in suspended_sample.members] == [identity_a.pid]
            assert suspended_sample.total_processes == 1
            assert owner.check_suspended_launch() == identity_a
            owner.__exit__(None, None, None)
            _assert_signaled(launcher_a, "suspended launcher after early context close")
            assert not marker_a.exists()
            assert owner._abort_done and owner._closed
        finally:
            _quiet_owner_exit(owner)

        # Explicit resume exactly once.
        marker_b = tmp_path / "canary_b.txt"
        with jobs.JobOwner(CAP) as owner2:
            identity_b = owner2.launch_suspended(str(script), (str(marker_b),), deadline=time.monotonic() + 30.0)
            launcher_b = guard.open("launcher b", identity_b.pid)
            owner2.resume()
            _wait_exists(marker_b, 15.0, "canary marker")
            interpreter_pid = int(json.loads(marker_b.read_text(encoding="utf-8").splitlines()[0])["pid"])
            interpreter_b = guard.open("interpreter b", interpreter_pid)
            assert _handle_creation_time(launcher_b) == identity_b.creation_time
            resume_calls: list[int] = []
            original_resume = jobs._resume_thread

            def spy_resume(thread: int) -> int:
                resume_calls.append(thread)
                return original_resume(thread)

            with monkeypatch.context() as patch:
                patch.setattr(jobs, "_resume_thread", spy_resume)
                with pytest.raises(RuntimeError):
                    owner2.resume()
            assert resume_calls == []
            with pytest.raises(RuntimeError):
                owner2.check_suspended_launch()
            lines = [line for line in marker_b.read_text(encoding="utf-8").splitlines() if line]
            assert len(lines) == 1
            assert owner2.wait_exit(0.0) is None
            owner2.abort()
        _assert_signaled(launcher_b, "launcher b after abort")
        _assert_signaled(interpreter_b, "interpreter b after abort")
    finally:
        guard.close_all()
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_resume_suspend_count_checks_and_prior_resume_canary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    guard = _Handles()
    script = _write_script(tmp_path, "canary.py", _CANARY_CHILD)
    try:
        # Simulated suspend count != 1 at check time; never resumes.
        marker_a = tmp_path / "canary_count.txt"
        with jobs.JobOwner(CAP) as owner:
            identity = owner.launch_suspended(str(script), (str(marker_a),), deadline=time.monotonic() + 30.0)
            launcher = guard.open("launcher count", identity.pid)
            calls: list[int] = []
            original_resume = jobs._resume_thread

            def spy_resume(thread: int) -> int:
                calls.append(thread)
                return original_resume(thread)

            with monkeypatch.context() as patch:
                patch.setattr(jobs, "_thread_suspend_count", lambda thread: 0)
                patch.setattr(jobs, "_resume_thread", spy_resume)
                with pytest.raises(OSError, match="suspend count"):
                    owner.check_suspended_launch()
                with pytest.raises(OSError, match="suspend count"):
                    owner.resume()
            assert calls == []
            assert not marker_a.exists()
            owner.abort()
        _assert_signaled(launcher, "launcher count after abort")
        assert not marker_a.exists()

        # ResumeThread returning previous suspend count 0 is refused without running canary.
        marker_b = tmp_path / "canary_prev0.txt"
        with jobs.JobOwner(CAP) as owner:
            identity = owner.launch_suspended(str(script), (str(marker_b),), deadline=time.monotonic() + 30.0)
            launcher = guard.open("launcher prev0", identity.pid)
            with monkeypatch.context() as patch:
                patch.setattr(jobs, "_resume_thread", lambda thread: 0)
                with pytest.raises(OSError, match="previous suspend count"):
                    owner.resume()
            assert not marker_b.exists()
            owner.abort()
        _assert_signaled(launcher, "launcher prev0 after abort")
        assert not marker_b.exists()

        # PID and creation-time bindings are revalidated before resume.
        marker_bind = tmp_path / "canary_bind.txt"
        with jobs.JobOwner(CAP) as owner:
            identity = owner.launch_suspended(str(script), (str(marker_bind),), deadline=time.monotonic() + 30.0)
            launcher = guard.open("launcher bind", identity.pid)
            original_time = jobs._process_creation_time
            root_handle = owner._process_handle

            def shifted_time(handle: int) -> int:
                value = original_time(handle)
                return value + 1 if handle == root_handle else value

            with monkeypatch.context() as patch:
                patch.setattr(jobs, "_process_creation_time", shifted_time)
                with pytest.raises(OSError, match="creation-time mismatch"):
                    owner.check_suspended_launch()
                with pytest.raises(OSError, match="creation-time mismatch"):
                    owner.resume()
            original_pid = jobs._process_id_from_handle

            def shifted_pid(handle: int) -> int:
                value = original_pid(handle)
                return value + 1 if handle == root_handle else value

            with monkeypatch.context() as patch:
                patch.setattr(jobs, "_process_id_from_handle", shifted_pid)
                with pytest.raises(OSError, match="PID mismatch"):
                    owner.check_suspended_launch()
                with pytest.raises(OSError, match="PID mismatch"):
                    owner.resume()
            assert not marker_bind.exists()
            owner.abort()
        _assert_signaled(launcher, "launcher bind after abort")
        assert not marker_bind.exists()

        # Real fixture canary resumed outside the owner: the owner must detect suspend
        # count 0, refuse a second resume and clean up the already-running canary.
        marker_c = tmp_path / "canary_prior.txt"
        with jobs.JobOwner(CAP) as owner:
            identity = owner.launch_suspended(str(script), (str(marker_c),), deadline=time.monotonic() + 30.0)
            launcher = guard.open("launcher prior", identity.pid)
            thread_handle = owner._thread_handle
            assert thread_handle is not None
            previous = int(_K.ResumeThread(thread_handle))
            assert previous == 1
            _wait_exists(marker_c, 15.0, "prior-resumed canary marker")
            first_line = json.loads(marker_c.read_text(encoding="utf-8").splitlines()[0])
            interpreter = guard.open("interpreter prior", int(first_line["pid"]))
            assert _handle_creation_time(launcher) == identity.creation_time
            _assert_alive(interpreter, "prior-resumed interpreter")
            resume_called: list[int] = []
            with monkeypatch.context() as patch:
                patch.setattr(jobs, "_resume_thread", lambda thread: resume_called.append(thread) or 1)
                with pytest.raises(OSError, match="not in initial suspended state|suspend count"):
                    owner.resume()
            assert resume_called == []
            owner.abort()
        _assert_signaled(launcher, "launcher prior after abort")
        _assert_signaled(interpreter, "interpreter prior after abort")
        lines = [line for line in marker_c.read_text(encoding="utf-8").splitlines() if line]
        assert len(lines) == 1
    finally:
        guard.close_all()
    assert _handle_count() == before
    assert _fixture_threads() == []


# ---------------------------------------------------------------------------
# Deadline edges and admission deadline does not extend into live stage
# ---------------------------------------------------------------------------


def test_deadline_edges_and_live_stage_independence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    guard = _Handles()
    canary = _write_script(tmp_path, "canary.py", _CANARY_CHILD)
    sleeper = _write_script(tmp_path, "sleep.py", _SLEEP_CHILD)
    try:
        # Expiry before launch reaches no process creation.
        marker = tmp_path / "expired.txt"
        launches: list[object] = []
        with monkeypatch.context() as patch:
            patch.setattr(
                jobs,
                "_create_process_in_job",
                lambda *args, **kwargs: launches.append((args, kwargs)),
            )
            with jobs.JobOwner(CAP) as owner:
                with pytest.raises(TimeoutError):
                    owner.launch_suspended(str(canary), (str(marker),), deadline=time.monotonic() - 0.5)
        assert launches == []
        assert not marker.exists()

        # Delayed resume: admission deadline expires before check/resume.
        with jobs.JobOwner(CAP) as owner:
            identity = owner.launch_suspended(str(canary), (str(marker),), deadline=time.monotonic() + 0.25)
            launcher = guard.open("deadline launcher", identity.pid)
            time.sleep(0.35)
            resume_calls: list[int] = []
            with monkeypatch.context() as patch:
                patch.setattr(jobs, "_resume_thread", lambda thread: resume_calls.append(thread) or 1)
                with pytest.raises(TimeoutError, match="deadline"):
                    owner.check_suspended_launch()
                with pytest.raises(TimeoutError, match="deadline"):
                    owner.resume()
            assert resume_calls == []
            assert not marker.exists()
            owner.abort()
        _assert_signaled(launcher, "deadline launcher after abort")
        assert not marker.exists()

        # Deadline expires after creation during validation: launch fails closed, no run.
        marker_late = tmp_path / "late.txt"
        created_handles: list[int] = []
        original_create_in_job = jobs._create_process_in_job

        def create_and_bind(*args: Any, **kwargs: Any) -> Any:
            info = original_create_in_job(*args, **kwargs)
            pid = int(info.dwProcessId)
            handle = _open_process_handle(
                pid, SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE
            )
            guard._handles.append((f"late launcher {pid}", handle))
            created_handles.append(pid)
            return info

        original_membership = jobs._process_in_job

        def slow_membership(job: int, process: int) -> bool:
            result = original_membership(job, process)
            time.sleep(0.25)
            return result

        owner = _enter_owner()
        try:
            with monkeypatch.context() as patch:
                patch.setattr(jobs, "_create_process_in_job", create_and_bind)
                patch.setattr(jobs, "_process_in_job", slow_membership)
                with pytest.raises(TimeoutError, match="deadline"):
                    owner.launch_suspended(
                        str(canary), (str(marker_late),), deadline=time.monotonic() + 0.12
                    )
        finally:
            _quiet_owner_exit(owner)
        assert len(created_handles) == 1
        assert owner._abort_done and owner._closed
        _assert_signaled(guard._handles[-1][1], "late launcher after failed launch")
        assert not marker_late.exists()

        # Admission deadline does not extend through the live stage; wait_exit has its
        # own bounded timeout and the admission deadline may pass while the child runs.
        out_path = tmp_path / "live.json"
        with jobs.JobOwner(CAP) as owner:
            identity = owner.launch_suspended(
                str(sleeper),
                (str(out_path), "1.2", "0"),
                deadline=time.monotonic() + 0.8,
            )
            launcher = guard.open("live launcher", identity.pid)
            owner.resume()
            _wait_exists(out_path, 15.0, "live marker")
            interpreter = guard.open("live interpreter", int(json.loads(out_path.read_text(encoding="utf-8"))["pid"]))
            for bad_timeout in (True, "1", None, float("nan"), float("inf"), -0.1, 10**400):
                with pytest.raises((TypeError, ValueError)):
                    owner.wait_exit(bad_timeout)  # type: ignore[arg-type]
            assert owner.wait_exit(0.0) is None
            assert owner.wait_exit(5.0) == 0
            owner.abort()
        _assert_signaled(launcher, "live launcher")
        _assert_signaled(interpreter, "live interpreter")
    finally:
        guard.close_all()
    assert _handle_count() == before
    assert _fixture_threads() == []


# ---------------------------------------------------------------------------
# Injected launch/membership failures, memory/cancellation, unwinding
# ---------------------------------------------------------------------------


def test_injected_launch_and_membership_failures_do_not_run_or_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    guard = _Handles()
    canary = _write_script(tmp_path, "canary.py", _CANARY_CHILD)
    marker = tmp_path / "canary.txt"
    try:
        # Process creation failure after attribute list initialization still deletes list.
        deleted: list[object] = []
        original_delete = jobs._delete_job_attribute_list

        def spy_delete(pointer: Any) -> None:
            deleted.append(pointer)
            original_delete(pointer)

        with monkeypatch.context() as patch:
            patch.setattr(jobs, "_delete_job_attribute_list", spy_delete)
            patch.setattr(
                jobs,
                "_create_process_w",
                lambda *args, **kwargs: (_ for _ in ()).throw(OSError("fixture launch failure")),
            )
            with jobs.JobOwner(CAP) as owner:
                with pytest.raises(OSError, match="fixture launch failure"):
                    owner.launch_suspended(str(canary), (str(marker),), deadline=time.monotonic() + 10.0)
        assert len(deleted) == 1
        assert not marker.exists()

        # MemoryError in attribute update unwinds attribute list and propagates unchanged.
        deleted.clear()
        with monkeypatch.context() as patch:
            patch.setattr(jobs, "_delete_job_attribute_list", spy_delete)
            patch.setattr(
                jobs,
                "_update_job_list_attribute",
                lambda pointer, storage: (_ for _ in ()).throw(MemoryError("fixture update")),
            )
            owner = _enter_owner()
            try:
                with pytest.raises(MemoryError, match="fixture update"):
                    owner.launch_suspended(str(canary), (str(marker),), deadline=time.monotonic() + 10.0)
            finally:
                _quiet_owner_exit(owner)
        assert len(deleted) == 1
        assert owner._closed
        assert not marker.exists()

        # Membership verification failure kills already-created suspended process.
        original_create_in_job = jobs._create_process_in_job

        def create_and_bind(*args: Any, **kwargs: Any) -> Any:
            info = original_create_in_job(*args, **kwargs)
            pid = int(info.dwProcessId)
            handle = _open_process_handle(
                pid, SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE
            )
            guard._handles.append((f"membership launcher {pid}", handle))
            return info

        with monkeypatch.context() as patch:
            patch.setattr(jobs, "_create_process_in_job", create_and_bind)
            patch.setattr(jobs, "_process_in_job", lambda job, process: False)
            owner = _enter_owner()
            try:
                with pytest.raises(OSError, match="containment verification failed"):
                    owner.launch_suspended(str(canary), (str(marker),), deadline=time.monotonic() + 10.0)
            finally:
                _quiet_owner_exit(owner)
        assert owner._abort_done and owner._closed
        _assert_signaled(guard._handles[-1][1], "membership launcher after failed launch")
        assert not marker.exists()

        # Wrong initial suspend count fails closed and kills suspended process.
        def create_and_bind_count(*args: Any, **kwargs: Any) -> Any:
            info = original_create_in_job(*args, **kwargs)
            pid = int(info.dwProcessId)
            handle = _open_process_handle(
                pid, SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE
            )
            guard._handles.append((f"count launcher {pid}", handle))
            return info

        with monkeypatch.context() as patch:
            patch.setattr(jobs, "_create_process_in_job", create_and_bind_count)
            patch.setattr(jobs, "_thread_suspend_count", lambda thread: 2)
            owner = _enter_owner()
            try:
                with pytest.raises(OSError, match="suspend count"):
                    owner.launch_suspended(str(canary), (str(marker),), deadline=time.monotonic() + 10.0)
            finally:
                _quiet_owner_exit(owner)
        assert owner._closed
        _assert_signaled(guard._handles[-1][1], "count launcher after failed launch")
        assert not marker.exists()
    finally:
        guard.close_all()
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_memory_cancellation_propagation_and_exception_unwinding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    guard = _Handles()
    sleeper = _write_script(tmp_path, "sleep.py", _SLEEP_CHILD)
    canary = _write_script(tmp_path, "canary.py", _CANARY_CHILD)
    try:
        # __enter__ cancellation unwinds the job handle and closes it.
        created_jobs: list[int] = []
        original_create_job = jobs._create_job_object

        def spy_job() -> int:
            handle = original_create_job()
            created_jobs.append(handle)
            return handle

        with monkeypatch.context() as patch:
            patch.setattr(jobs, "_create_job_object", spy_job)
            patch.setattr(
                jobs,
                "_configure_job",
                lambda job, limit: (_ for _ in ()).throw(KeyboardInterrupt("fixture enter cancel")),
            )
            with pytest.raises(KeyboardInterrupt, match="fixture enter cancel"):
                with jobs.JobOwner(CAP):
                    pass
        assert len(created_jobs) == 1
        flags = wintypes.DWORD(0)
        assert not _K.GetHandleInformation(created_jobs[0], ctypes.byref(flags))

        # Launch validation MemoryError propagates unchanged after killing created child.
        marker = tmp_path / "mem_canary.txt"
        original_create_in_job = jobs._create_process_in_job

        def create_and_bind(*args: Any, **kwargs: Any) -> Any:
            info = original_create_in_job(*args, **kwargs)
            pid = int(info.dwProcessId)
            handle = _open_process_handle(
                pid, SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE
            )
            guard._handles.append((f"mem launcher {pid}", handle))
            return info

        original_membership = jobs._process_in_job

        def membership_then_memory_error(job: int, process: int) -> bool:
            original_membership(job, process)
            raise MemoryError("fixture launch memory")

        owner = _enter_owner()
        with monkeypatch.context() as patch:
            patch.setattr(jobs, "_create_process_in_job", create_and_bind)
            patch.setattr(jobs, "_process_in_job", membership_then_memory_error)
            with pytest.raises(MemoryError, match="fixture launch memory"):
                owner.launch_suspended(str(canary), (str(marker),), deadline=time.monotonic() + 10.0)
        assert owner._closed
        _assert_signaled(guard._handles[-1][1], "launch-memory launcher")
        assert not marker.exists()

        # Cancellation during context exit closes thread handles and kills the child.
        out_path = tmp_path / "cancel_body.json"
        owner = _enter_owner()
        identity = owner.launch_suspended(
            str(sleeper), (str(out_path), "60", "0"), deadline=time.monotonic() + 30.0
        )
        launcher = guard.open("cancel launcher", identity.pid)
        owner.resume()
        _wait_exists(out_path, 15.0, "cancel marker")
        interpreter = guard.open("cancel interpreter", int(json.loads(out_path.read_text(encoding="utf-8"))["pid"]))
        try:
            raise KeyboardInterrupt("fixture body cancel")
        except KeyboardInterrupt as original:
            result = owner.__exit__(type(original), original, original.__traceback__)
            assert result is False
        _assert_signaled(launcher, "cancel launcher after context exit")
        _assert_signaled(interpreter, "cancel interpreter after context exit")

        # MemoryError in body propagates unchanged while exit kills residual child.
        out_path2 = tmp_path / "mem_body.json"
        with pytest.raises(MemoryError, match="fixture body memory"):
            with jobs.JobOwner(CAP) as owner2:
                identity2 = owner2.launch_suspended(
                    str(sleeper), (str(out_path2), "60", "0"), deadline=time.monotonic() + 30.0
                )
                launcher2 = guard.open("mem body launcher", identity2.pid)
                owner2.resume()
                _wait_exists(out_path2, 15.0, "mem body marker")
                interpreter2 = guard.open(
                    "mem body interpreter",
                    int(json.loads(out_path2.read_text(encoding="utf-8"))["pid"]),
                )
                raise MemoryError("fixture body memory")
        _assert_signaled(launcher2, "mem body launcher")
        _assert_signaled(interpreter2, "mem body interpreter")

        # MemoryError raised by sample propagates unchanged; owner still cleans on exit.
        out_path3 = tmp_path / "mem_sample.json"
        with jobs.JobOwner(CAP) as owner3:
            identity3 = owner3.launch_suspended(
                str(sleeper), (str(out_path3), "60", "0"), deadline=time.monotonic() + 30.0
            )
            launcher3 = guard.open("mem sample launcher", identity3.pid)
            owner3.resume()
            _wait_exists(out_path3, 15.0, "mem sample marker")
            interpreter3 = guard.open(
                "mem sample interpreter",
                int(json.loads(out_path3.read_text(encoding="utf-8"))["pid"]),
            )
            with monkeypatch.context() as patch:
                patch.setattr(
                    jobs,
                    "_query_accounting",
                    lambda job: (_ for _ in ()).throw(MemoryError("fixture sample memory")),
                )
                with pytest.raises(MemoryError, match="fixture sample memory"):
                    owner3.sample()
        _assert_signaled(launcher3, "mem sample launcher")
        _assert_signaled(interpreter3, "mem sample interpreter")

        # Post-resume suspend-count cancellation propagates; thread handle unwinds.
        marker2 = tmp_path / "post_resume_cancel.txt"
        owner4 = _enter_owner()
        try:
            identity4 = owner4.launch_suspended(
                str(canary), (str(marker2),), deadline=time.monotonic() + 30.0
            )
            launcher4 = guard.open("post-resume launcher", identity4.pid)
            original_count = jobs._thread_suspend_count
            calls = {"count": 0}

            def count_then_cancel(thread: int) -> int:
                calls["count"] += 1
                value = original_count(thread)
                if calls["count"] == 2:
                    raise KeyboardInterrupt("fixture resume cancel")
                return value

            with monkeypatch.context() as patch:
                patch.setattr(jobs, "_thread_suspend_count", count_then_cancel)
                with pytest.raises(KeyboardInterrupt, match="fixture resume cancel"):
                    owner4.resume()
            assert owner4._thread_handle is None
            owner4.__exit__(None, None, None)
        finally:
            _quiet_owner_exit(owner4)
        _assert_signaled(launcher4, "post-resume launcher")
        if marker2.exists():
            lines = [line for line in marker2.read_text(encoding="utf-8").splitlines() if line]
            assert len(lines) == 1
            interpreter4 = guard.open("post-resume interpreter", int(json.loads(lines[0])["pid"]))
            _assert_signaled(interpreter4, "post-resume interpreter")
    finally:
        guard.close_all()
    assert _handle_count() == before
    assert _fixture_threads() == []


# ---------------------------------------------------------------------------
# Nested 0026 exchange, churn sampling, remaining children, timeouts
# ---------------------------------------------------------------------------


def test_nested_0026_exchange_containment_and_accounting(tmp_path: Path) -> None:
    before = _handle_count()
    go_packet = b'{"boxes":[],"labels":[],"scores":[]}'
    hold_packet = b'{"boxes":[[130.0,130.0,190.0,190.0]],"labels":[37],"scores":[0.5]}'
    source = f"""import json, os, sys, time
sys.path.insert(0, {str(SRC_ROOT)!r})
from prism import attribution_transport as transport
out_path = sys.argv[1]
results = {{}}
for name, payload in (("go", {go_packet!r}), ("hold", {hold_packet!r})):
    exchange = transport.exchange("action", payload, deadline=time.monotonic() + 40.0)
    parsed = None
    if exchange.status == "ok":
        try:
            parsed = json.loads(exchange.stdout.decode("utf-8"))
        except Exception as exc:
            parsed = {{"parse_error": str(exc)}}
    results[name] = {{
        "status": exchange.status,
        "exit_code": exchange.exit_code,
        "input_bytes_sent": exchange.input_bytes_sent,
        "stderr_len": len(exchange.stderr),
        "stdout_len": len(exchange.stdout),
        "diagnostic": exchange.diagnostic,
        "decision": parsed.get("decision") if isinstance(parsed, dict) else None,
        "accepted_candidate_count": parsed.get("accepted_candidate_count") if isinstance(parsed, dict) else None,
        "native_top": parsed.get("native_top") if isinstance(parsed, dict) else None,
        "candidates": parsed.get("candidates") if isinstance(parsed, dict) else None,
    }}
tmp = out_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump(results, handle, sort_keys=True)
os.replace(tmp, out_path)
"""
    script = _write_script(tmp_path, "nested_exchange.py", source)
    out_path = tmp_path / "nested_results.json"
    max_active = 0
    observed_pids: set[int] = set()
    with jobs.JobOwner(CAP) as owner:
        owner.launch_suspended(str(script), (str(out_path),), deadline=time.monotonic() + 30.0)
        owner.resume()
        deadline = time.monotonic() + 90.0
        exit_code: int | None = None
        while time.monotonic() < deadline:
            exit_code = owner.wait_exit(0.0)
            sample = owner.sample()
            assert sample.status in ("ok", "incomplete", "unstable"), sample
            assert sample.peak_job_commit_bytes > 0 and sample.peak_job_commit_bytes <= CAP
            assert sample.job_memory_limit_bytes == CAP
            max_active = max(max_active, sample.active_member_count)
            observed_pids.update(member.pid for member in sample.members)
            if exit_code is not None:
                break
            if out_path.exists() and not sample.members:
                break
            time.sleep(0.005)
        assert exit_code == 0, f"nested exchange fixture exit={exit_code}"
        results = json.loads(out_path.read_text(encoding="utf-8"))
        assert results["go"]["status"] == "ok", results["go"]
        assert results["go"]["exit_code"] == 0
        assert results["go"]["stderr_len"] == 0
        assert results["go"]["input_bytes_sent"] == len(go_packet)
        assert results["go"]["decision"] == "GO"
        assert results["go"]["native_top"] is None
        assert results["go"]["accepted_candidate_count"] == 0
        assert results["hold"]["status"] == "ok", results["hold"]
        assert results["hold"]["exit_code"] == 0
        assert results["hold"]["stderr_len"] == 0
        assert results["hold"]["input_bytes_sent"] == len(hold_packet)
        assert results["hold"]["decision"] == "HOLD"
        assert results["hold"]["accepted_candidate_count"] == 1
        assert results["hold"]["candidates"][0]["box_xyxy_px"] == [130.0, 130.0, 190.0, 190.0]
        final = owner.sample()
        assert final.status in ("ok", "unstable"), final
        assert final.active_member_count == 0
        assert final.listed_member_count == 0
        assert final.total_processes >= 6, f"nested processes not accounted: {final}"
        assert final.peak_job_commit_bytes > 0 and final.peak_job_commit_bytes <= CAP
        assert max_active >= 2, f"never sampled live nested tree: max_active={max_active}"
        assert owner.abort() == 0
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_remaining_child_early_exit_forced_timeout_and_early_close(tmp_path: Path) -> None:
    before = _handle_count()
    guard = _Handles()
    script = _write_script(tmp_path, "pids_child.py", _PIDS_CHILD)
    try:
        # Root exits 0 while a grandchild remains: sample shows active member, abort kills.
        out_early = tmp_path / "early_pids.json"
        owner = _enter_owner()
        identity = owner.launch_suspended(
            str(script), (str(out_early), "0.35", "0"), deadline=time.monotonic() + 30.0
        )
        launcher = guard.open("early launcher", identity.pid)
        owner.resume()
        _wait_exists(out_early, 15.0, "early pids marker")
        pids = json.loads(out_early.read_text(encoding="utf-8"))
        interpreter = guard.open("early interpreter", int(pids["interpreter"]))
        grandchild = guard.open("early grandchild", int(pids["grandchild"]))
        assert _handle_creation_time(launcher) == identity.creation_time
        assert owner.wait_exit(10.0) == 0
        assert not _is_alive(launcher)
        assert not _is_alive(interpreter)
        _assert_alive(grandchild, "grandchild after root exit")
        leaking = owner.sample()
        assert leaking.active_member_count >= 1
        assert leaking.dropped_observations == 0
        assert leaking.total_processes >= 4
        assert int(pids["grandchild"]) in {member.pid for member in leaking.members}
        started = time.monotonic()
        assert owner.abort() == 0
        elapsed = time.monotonic() - started
        assert elapsed <= jobs.MAX_CLEANUP_S + 0.25, f"abort took {elapsed}"
        _assert_signaled(grandchild, "early grandchild after abort")

        # Bounded wait timeout returns None, then abort kills live tree within budget.
        out_timeout = tmp_path / "timeout_pids.json"
        owner2 = _enter_owner()
        identity2 = owner2.launch_suspended(
            str(script), (str(out_timeout), "60", "0"), deadline=time.monotonic() + 30.0
        )
        launcher2 = guard.open("timeout launcher", identity2.pid)
        owner2.resume()
        _wait_exists(out_timeout, 15.0, "timeout pids marker")
        pids2 = json.loads(out_timeout.read_text(encoding="utf-8"))
        interpreter2 = guard.open("timeout interpreter", int(pids2["interpreter"]))
        grandchild2 = guard.open("timeout grandchild", int(pids2["grandchild"]))
        assert owner2.wait_exit(0.2) is None
        live = owner2.sample()
        assert live.active_member_count >= 2
        assert live.listed_member_count >= 2
        for handle, label in (
            (launcher2, "timeout launcher"),
            (interpreter2, "timeout interpreter"),
            (grandchild2, "timeout grandchild"),
        ):
            _assert_alive(handle, label)
        started = time.monotonic()
        assert owner2.abort() == 1
        elapsed = time.monotonic() - started
        assert elapsed <= jobs.MAX_CLEANUP_S + 0.25, f"forced timeout abort took {elapsed}"
        for handle, label in (
            (launcher2, "timeout launcher"),
            (interpreter2, "timeout interpreter"),
            (grandchild2, "timeout grandchild"),
        ):
            _assert_signaled(handle, label)

        # Early context close while root is still running kills the tree.
        out_close = tmp_path / "close_pids.json"
        started = time.monotonic()
        with jobs.JobOwner(CAP) as owner3:
            identity3 = owner3.launch_suspended(
                str(script), (str(out_close), "60", "0"), deadline=time.monotonic() + 30.0
            )
            launcher3 = guard.open("close launcher", identity3.pid)
            owner3.resume()
            _wait_exists(out_close, 15.0, "close pids marker")
            pids3 = json.loads(out_close.read_text(encoding="utf-8"))
            interpreter3 = guard.open("close interpreter", int(pids3["interpreter"]))
            grandchild3 = guard.open("close grandchild", int(pids3["grandchild"]))
        elapsed = time.monotonic() - started
        assert elapsed <= jobs.MAX_CLEANUP_S + 1.0, f"early close took {elapsed}"
        for handle, label in (
            (launcher3, "close launcher"),
            (interpreter3, "close interpreter"),
            (grandchild3, "close grandchild"),
        ):
            _assert_signaled(handle, label)
    finally:
        guard.close_all()
    assert _handle_count() == before
    assert _fixture_threads() == []


# ---------------------------------------------------------------------------
# Sampling semantics: churn, disappeared vs failure, truncation, injection
# ---------------------------------------------------------------------------


def test_churn_sampling_accounting_and_disappeared_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    churn = _write_script(tmp_path, "churn.py", _CHURN_CHILD)
    churn_out = tmp_path / "churn.json"
    sleeper = _write_script(tmp_path, "sleep.py", _SLEEP_CHILD)
    sleep_out = tmp_path / "sleep.json"
    with jobs.JobOwner(CAP) as owner:
        identity = owner.launch_suspended(
            str(churn), (str(churn_out),), deadline=time.monotonic() + 30.0
        )
        owner.resume()
        samples = []
        deadline = time.monotonic() + 30.0
        exit_code: int | None = None
        while time.monotonic() < deadline:
            exit_code = owner.wait_exit(0.0)
            sample = owner.sample()
            samples.append(sample)
            assert sample.status in ("ok", "incomplete", "unstable"), sample
            assert sample.dropped_observations >= 0
            assert sample.active_member_count >= 0
            assert sample.total_processes >= sample.active_member_count
            assert sample.listed_member_count == len(sample.members)
            assert sample.status != "ok" or sample.dropped_observations == 0
            assert sample.status != "incomplete" or sample.dropped_observations >= 1
            assert sample.status != "unstable" or sample.active_member_count != sample.listed_member_count
            assert sample.peak_job_commit_bytes > 0 and sample.peak_job_commit_bytes <= CAP
            assert sample.job_memory_limit_bytes == CAP
            disappeared = sum(1 for member in sample.members if member.status == "disappeared")
            assert disappeared == sample.dropped_observations
            for member in sample.members:
                if member.status == "ok":
                    assert isinstance(member.creation_time, int) and member.creation_time > 0
                    assert isinstance(member.working_set_bytes, int) and member.working_set_bytes > 0
                    assert isinstance(member.private_bytes, int) and member.private_bytes > 0
                else:
                    assert member.status == "disappeared"
                    assert member.working_set_bytes is None and member.private_bytes is None
            if exit_code is not None:
                break
            time.sleep(0.01)
        assert exit_code == 0
        assert len(samples) >= 3
        assert max(item.active_member_count for item in samples) >= 3
        assert max(item.total_processes for item in samples) > min(item.total_processes for item in samples)
        final = owner.sample()
        assert final.status in ("ok", "unstable")
        assert final.active_member_count == 0
        assert final.listed_member_count == 0
        assert final.total_processes >= 6
        assert owner.abort() == 0

    # Deterministic disappeared member: mock the complete id list to include an exited
    # disposable pid alongside the live job members.
    dead = subprocess.Popen(
        [str(Path(sys.executable).resolve()), "-I", "-B", "-c", "pass"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    dead_pid = int(dead.pid)
    dead.wait(timeout=10)
    handle_attr = getattr(dead, "_handle", None)
    if handle_attr is not None and hasattr(handle_attr, "Close"):
        handle_attr.Close()
    del dead
    gc.collect()
    check_handle = None
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        try:
            check_handle = _open_process_handle(dead_pid, SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 87:
                break
            raise
        else:
            _terminate_handle(check_handle)
            _K.CloseHandle(check_handle)
            check_handle = None
            time.sleep(0.02)
    assert check_handle is None
    owner2 = _enter_owner()
    identity2 = owner2.launch_suspended(
        str(sleeper), (str(sleep_out), "60", "0"), deadline=time.monotonic() + 30.0
    )
    owner2.resume()
    _wait_exists(sleep_out, 15.0, "sleep marker")
    original_ids = jobs._query_process_ids

    def ids_with_dead_pid(job: int) -> tuple[int, tuple[int, ...]]:
        assigned, pids = original_ids(job)
        return assigned + 1, (*pids, dead_pid)

    with monkeypatch.context() as patch:
        patch.setattr(jobs, "_query_process_ids", ids_with_dead_pid)
        sample = owner2.sample()
    assert sample.status == "incomplete", sample
    assert sample.dropped_observations == 1
    assert sample.listed_member_count == sample.active_member_count + 1
    dead_member = [item for item in sample.members if item.pid == dead_pid]
    assert len(dead_member) == 1
    assert dead_member[0].status == "disappeared"
    assert dead_member[0].creation_time is None
    assert dead_member[0].working_set_bytes is None
    assert "no longer exists" in (dead_member[0].diagnostic or "")
    live_members = [item for item in sample.members if item.pid != dead_pid]
    assert live_members and all(item.status == "ok" for item in live_members)
    assert owner2.abort() == 1
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_sample_live_failures_truncation_and_identity_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    guard = _Handles()
    sleeper = _write_script(tmp_path, "sleep.py", _SLEEP_CHILD)
    out_path = tmp_path / "sleep.json"
    try:
        with jobs.JobOwner(CAP) as owner:
            identity = owner.launch_suspended(
                str(sleeper), (str(out_path), "60", "0"), deadline=time.monotonic() + 30.0
            )
            launcher = guard.open("sample launcher", identity.pid)
            owner.resume()
            _wait_exists(out_path, 15.0, "sleep marker")
            interpreter_pid = int(json.loads(out_path.read_text(encoding="utf-8"))["pid"])
            interpreter = guard.open("sample interpreter", interpreter_pid)
            assert owner.sample().status == "ok"

            original_open = jobs._open_process

            def denied(pid: int) -> int:
                if pid in (identity.pid, interpreter_pid):
                    raise jobs._Win32CallError("fixture access denied", 5)
                return original_open(pid)

            with monkeypatch.context() as patch:
                patch.setattr(jobs, "_open_process", denied)
                with pytest.raises(OSError, match="inaccessible live job member"):
                    owner.sample()
            _assert_alive(launcher, "launcher after access denied sample")
            _assert_alive(interpreter, "interpreter after access denied sample")

            original_memory = jobs._read_process_memory
            root_handle = owner._process_handle

            def fail_member_memory(handle: int) -> tuple[int, int]:
                if handle != root_handle:
                    raise OSError("fixture member memory failure")
                return original_memory(handle)

            with monkeypatch.context() as patch:
                patch.setattr(jobs, "_read_process_memory", fail_member_memory)
                with pytest.raises(OSError, match="resource query failed for live job member"):
                    owner.sample()
            _assert_alive(interpreter, "interpreter after memory failure")

            with monkeypatch.context() as patch:
                patch.setattr(jobs, "_MAX_JOB_PROCESSES", 1)
                with pytest.raises(OSError, match="truncated|incomplete"):
                    owner.sample()
            assert owner.sample().status == "ok"

            original_time = jobs._process_creation_time

            def changed_root_time(handle: int) -> int:
                value = original_time(handle)
                if handle == root_handle:
                    return value + 1
                return value

            with monkeypatch.context() as patch:
                patch.setattr(jobs, "_process_creation_time", changed_root_time)
                with pytest.raises(OSError, match="root process identity changed"):
                    owner.sample()

            def changed_member_time(handle: int) -> int:
                value = original_time(handle)
                if handle != root_handle:
                    return value + 1
                return value

            with monkeypatch.context() as patch:
                patch.setattr(jobs, "_process_creation_time", changed_member_time)
                with pytest.raises(OSError, match="PID reuse|identity change"):
                    owner.sample()
            assert owner.sample().status == "ok"
            owner.abort()
    finally:
        guard.close_all()
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_sample_query_injections_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    guard = _Handles()
    sleeper = _write_script(tmp_path, "sleep.py", _SLEEP_CHILD)
    out_path = tmp_path / "sleep.json"
    try:
        with jobs.JobOwner(CAP) as owner:
            identity = owner.launch_suspended(
                str(sleeper), (str(out_path), "60", "0"), deadline=time.monotonic() + 30.0
            )
            guard.open("query launcher", identity.pid)
            owner.resume()
            _wait_exists(out_path, 15.0, "sleep marker")
            guard.open("query interpreter", int(json.loads(out_path.read_text(encoding="utf-8"))["pid"]))
            for attribute in ("_query_accounting", "_query_process_ids", "_query_extended_limits"):
                with monkeypatch.context() as patch:
                    patch.setattr(
                        jobs,
                        attribute,
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            OSError(f"fixture {attribute} failure")
                        ),
                    )
                    with pytest.raises(OSError, match=f"fixture {attribute} failure"):
                        owner.sample()
            with monkeypatch.context() as patch:
                patch.setattr(
                    jobs,
                    "_query_process_ids",
                    lambda job: (2, (identity.pid, identity.pid)),
                )
                with pytest.raises(OSError, match="duplicate"):
                    owner.sample()
            assert owner.sample().status == "ok"
            owner.abort()
    finally:
        guard.close_all()
    assert _handle_count() == before
    assert _fixture_threads() == []


# ---------------------------------------------------------------------------
# Cleanup error injection and drain proof
# ---------------------------------------------------------------------------


def test_abort_cleanup_query_and_terminate_error_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    guard = _Handles()
    sleeper = _write_script(tmp_path, "sleep.py", _SLEEP_CHILD)
    try:
        # Cleanup drain query failure is fatal but handles unwind and job close kills.
        out_path = tmp_path / "q.json"
        owner = _enter_owner()
        identity = owner.launch_suspended(
            str(sleeper), (str(out_path), "60", "0"), deadline=time.monotonic() + 30.0
        )
        launcher = guard.open("cleanup query launcher", identity.pid)
        owner.resume()
        _wait_exists(out_path, 15.0, "cleanup query marker")
        interpreter = guard.open(
            "cleanup query interpreter", int(json.loads(out_path.read_text(encoding="utf-8"))["pid"])
        )
        with monkeypatch.context() as patch:
            patch.setattr(
                jobs,
                "_query_accounting",
                lambda job: (_ for _ in ()).throw(OSError("fixture cleanup query failure")),
            )
            with pytest.raises(OSError, match="cleanup failed") as excinfo:
                owner.abort()
        assert "fixture cleanup query failure" in str(excinfo.value)
        _assert_signaled(launcher, "cleanup query launcher")
        _assert_signaled(interpreter, "cleanup query interpreter")
        with pytest.raises(OSError, match="cleanup failed"):
            owner.abort()
        owner.__exit__(None, None, None)

        # TerminateJobObject failure surfaces as fatal; job close still kills residuals.
        out_path2 = tmp_path / "t.json"
        owner2 = _enter_owner()
        identity2 = owner2.launch_suspended(
            str(sleeper), (str(out_path2), "60", "0"), deadline=time.monotonic() + 30.0
        )
        launcher2 = guard.open("cleanup terminate launcher", identity2.pid)
        owner2.resume()
        _wait_exists(out_path2, 15.0, "cleanup terminate marker")
        interpreter2 = guard.open(
            "cleanup terminate interpreter",
            int(json.loads(out_path2.read_text(encoding="utf-8"))["pid"]),
        )
        with monkeypatch.context() as patch:
            patch.setattr(jobs, "MAX_CLEANUP_S", 0.3)
            patch.setattr(
                jobs,
                "_terminate_job",
                lambda job, code: (_ for _ in ()).throw(OSError("fixture cleanup terminate failure")),
            )
            with pytest.raises(OSError, match="cleanup failed") as excinfo2:
                owner2.abort()
        assert "fixture cleanup terminate failure" in str(excinfo2.value)
        _assert_signaled(launcher2, "cleanup terminate launcher")
        _assert_signaled(interpreter2, "cleanup terminate interpreter")
        owner2.__exit__(None, None, None)

        # Persistent non-drain inventory fails closed after the bounded cleanup budget.
        out_path3 = tmp_path / "d.json"
        owner3 = _enter_owner()
        identity3 = owner3.launch_suspended(
            str(sleeper), (str(out_path3), "60", "0"), deadline=time.monotonic() + 30.0
        )
        launcher3 = guard.open("cleanup drain launcher", identity3.pid)
        owner3.resume()
        _wait_exists(out_path3, 15.0, "cleanup drain marker")
        interpreter3 = guard.open(
            "cleanup drain interpreter", int(json.loads(out_path3.read_text(encoding="utf-8"))["pid"])
        )
        with monkeypatch.context() as patch:
            patch.setattr(jobs, "MAX_CLEANUP_S", 0.25)
            patch.setattr(
                jobs,
                "_query_accounting",
                lambda job: jobs._Accounting(total_processes=1, active_processes=1, terminated_processes=0),
            )
            started = time.monotonic()
            with pytest.raises(OSError, match="drain not proven"):
                owner3.abort()
            elapsed = time.monotonic() - started
        assert elapsed < 2.0
        _assert_signaled(launcher3, "cleanup drain launcher")
        _assert_signaled(interpreter3, "cleanup drain interpreter")
        owner3.__exit__(None, None, None)

        # Body exception plus cleanup error surfaces cleanup failure with original chained.
        out_path4 = tmp_path / "b.json"
        owner4 = _enter_owner()
        identity4 = owner4.launch_suspended(
            str(sleeper), (str(out_path4), "60", "0"), deadline=time.monotonic() + 30.0
        )
        launcher4 = guard.open("body cleanup launcher", identity4.pid)
        owner4.resume()
        _wait_exists(out_path4, 15.0, "body cleanup marker")
        interpreter4 = guard.open(
            "body cleanup interpreter", int(json.loads(out_path4.read_text(encoding="utf-8"))["pid"])
        )
        original_query = jobs._query_accounting

        def query_then_fail(job: int) -> jobs._Accounting:
            value = original_query(job)
            if value.active_processes == 0:
                raise OSError("fixture cleanup query failure")
            return value

        with monkeypatch.context() as patch:
            patch.setattr(jobs, "_query_accounting", query_then_fail)
            with pytest.raises(OSError, match="cleanup failed") as excinfo4:
                owner4.__exit__(ValueError, ValueError("fixture body failure"), None)
        assert isinstance(excinfo4.value.__cause__, ValueError)
        _assert_signaled(launcher4, "body cleanup launcher")
        _assert_signaled(interpreter4, "body cleanup interpreter")

        # Cleanup cancellation propagates unchanged while handles still unwind.
        out_path5 = tmp_path / "c.json"
        owner5 = _enter_owner()
        identity5 = owner5.launch_suspended(
            str(sleeper), (str(out_path5), "60", "0"), deadline=time.monotonic() + 30.0
        )
        launcher5 = guard.open("cancel cleanup launcher", identity5.pid)
        owner5.resume()
        _wait_exists(out_path5, 15.0, "cancel cleanup marker")
        interpreter5 = guard.open(
            "cancel cleanup interpreter", int(json.loads(out_path5.read_text(encoding="utf-8"))["pid"])
        )
        with monkeypatch.context() as patch:
            patch.setattr(jobs, "MAX_CLEANUP_S", 0.3)
            patch.setattr(
                jobs,
                "_terminate_job",
                lambda job, code: (_ for _ in ()).throw(MemoryError("fixture cleanup memory")),
            )
            with pytest.raises(MemoryError, match="fixture cleanup memory"):
                owner5.abort()
        _assert_signaled(launcher5, "cancel cleanup launcher")
        _assert_signaled(interpreter5, "cancel cleanup interpreter")
        owner5.__exit__(None, None, None)
    finally:
        guard.close_all()
    assert _handle_count() == before
    assert _fixture_threads() == []


# ---------------------------------------------------------------------------
# Abrupt monitor death: before resume and during live nested 0026 worker
# ---------------------------------------------------------------------------


_OWNER_BEFORE_RESUME = """import json, os, sys, time
start_path, handshake_path, sentinel_path, canary_path, release_path, cap_text = sys.argv[1:7]
tmp = start_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump({"interpreter": os.getpid(), "launcher": os.getppid()}, handle)
os.replace(tmp, start_path)
sys.path.insert(0, SRC_ROOT_LITERAL)
from prism.attribution_job import JobOwner
with JobOwner(int(cap_text)) as owner:
    identity = owner.launch_suspended(canary_path, (), deadline=time.monotonic() + 30.0)
    checked = owner.check_suspended_launch()
    sample = owner.sample()
    data = {
        "owner_interpreter": os.getpid(),
        "owner_launcher": os.getppid(),
        "launch_identity": {"pid": identity.pid, "creation_time": identity.creation_time},
        "checked_pid": checked.pid,
        "sample": {
            "status": sample.status,
            "dropped_observations": sample.dropped_observations,
            "active_member_count": sample.active_member_count,
            "listed_member_count": sample.listed_member_count,
            "total_processes": sample.total_processes,
            "terminated_processes": sample.terminated_processes,
            "peak_job_commit_bytes": sample.peak_job_commit_bytes,
            "job_memory_limit_bytes": sample.job_memory_limit_bytes,
            "limit_flags": sample.limit_flags,
            "members": [
                [member.pid, member.creation_time, member.status]
                for member in sample.members
            ],
        },
    }
    tmp = handshake_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, sort_keys=True)
    os.replace(tmp, handshake_path)
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if os.path.exists(release_path):
            owner.resume()
            owner.wait_exit(5.0)
            break
        time.sleep(0.02)
with open(sentinel_path, "w", encoding="utf-8") as handle:
    handle.write("normal-exit")
"""

_INNER_FIXTURE = """import json, os, subprocess, sys, time
pids_path, gc_script, gc_pid_path = sys.argv[1:4]
grandchild = subprocess.Popen(
    [sys.executable, "-I", "-B", gc_script, gc_pid_path],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
deadline = time.monotonic() + 10.0
while not os.path.exists(gc_pid_path):
    if time.monotonic() >= deadline:
        raise RuntimeError("grandchild did not report pid")
    time.sleep(0.01)
with open(gc_pid_path, encoding="utf-8") as handle:
    gc_pid = int(handle.read().strip())
data = {
    "inner_launcher": os.getppid(),
    "inner_interpreter": os.getpid(),
    "grandchild_launcher": grandchild.pid,
    "grandchild_interpreter": gc_pid,
}
tmp = pids_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump(data, handle, sort_keys=True)
os.replace(tmp, pids_path)
time.sleep(120)
"""

_GC_FIXTURE = """import json, os, sys, time
path = sys.argv[1]
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    handle.write(str(os.getpid()))
os.replace(tmp, path)
time.sleep(120)
"""

_OUTER_FIXTURE = """import json, os, sys, time
from pathlib import Path
sys.path.insert(0, SRC_ROOT_LITERAL)
from prism import attribution_transport as transport
identity_path, inner_script, pids_path, gc_script, gc_pid_path = sys.argv[1:6]
tmp = identity_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump({"launcher": os.getppid(), "interpreter": os.getpid()}, handle)
os.replace(tmp, identity_path)
exchange = transport._run_process(
    str(Path(sys.executable).resolve()),
    ("-I", "-B", inner_script, pids_path, gc_script, gc_pid_path),
    b"",
    deadline=time.monotonic() + 180.0,
    stdout_cap=65536,
    stderr_cap=65536,
    environment=transport._worker_environment(),
    cwd=str(transport._NEUTRAL_CWD),
)
with open(identity_path + ".finished", "w", encoding="utf-8") as handle:
    handle.write(exchange.status)
"""

_OWNER_NESTED = """import json, os, sys, time
start_path, handshake_path, sentinel_path, outer_script, outer_identity, inner_script, pids_path, gc_script, gc_pid_path, cap_text = sys.argv[1:11]
tmp = start_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump({"interpreter": os.getpid(), "launcher": os.getppid()}, handle)
os.replace(tmp, start_path)
sys.path.insert(0, SRC_ROOT_LITERAL)
from prism.attribution_job import JobOwner
with JobOwner(int(cap_text)) as owner:
    identity = owner.launch_suspended(
        outer_script,
        (outer_identity, inner_script, pids_path, gc_script, gc_pid_path),
        deadline=time.monotonic() + 40.0,
    )
    owner.check_suspended_launch()
    owner.resume()
    deadline = time.monotonic() + 40.0
    while time.monotonic() < deadline:
        if os.path.exists(outer_identity) and os.path.exists(pids_path):
            break
        time.sleep(0.02)
    with open(outer_identity, encoding="utf-8") as handle:
        outer = json.load(handle)
    with open(pids_path, encoding="utf-8") as handle:
        inner = json.load(handle)
    sample = owner.sample()
    layers = {
        "outer_launcher": identity.pid,
        "outer_interpreter": outer["interpreter"],
        "inner_launcher": inner["inner_launcher"],
        "inner_interpreter": inner["inner_interpreter"],
        "grandchild_launcher": inner["grandchild_launcher"],
        "grandchild_interpreter": inner["grandchild_interpreter"],
    }
    members_by_pid = {
        member.pid: {
            "creation_time": member.creation_time,
            "status": member.status,
            "working_set_bytes": member.working_set_bytes,
            "private_bytes": member.private_bytes,
        }
        for member in sample.members
    }
    missing = sorted(
        pid
        for pid in layers.values()
        if pid not in members_by_pid or members_by_pid[pid]["status"] != "ok"
    )
    data = {
        "owner_interpreter": os.getpid(),
        "owner_launcher": os.getppid(),
        "launch_identity": {"pid": identity.pid, "creation_time": identity.creation_time},
        "outer_identity_launcher": outer["launcher"],
        "outer_identity_interpreter": outer["interpreter"],
        "layers": layers,
        "missing_layers": missing,
        "membership_ok": not missing,
        "sample": {
            "status": sample.status,
            "dropped_observations": sample.dropped_observations,
            "active_member_count": sample.active_member_count,
            "listed_member_count": sample.listed_member_count,
            "total_processes": sample.total_processes,
            "terminated_processes": sample.terminated_processes,
            "peak_job_commit_bytes": sample.peak_job_commit_bytes,
            "job_memory_limit_bytes": sample.job_memory_limit_bytes,
            "limit_flags": sample.limit_flags,
            "members": [
                [member.pid, member.creation_time, member.status, member.working_set_bytes, member.private_bytes]
                for member in sample.members
            ],
        },
    }
    tmp = handshake_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, sort_keys=True)
    os.replace(tmp, handshake_path)
    time.sleep(120)
with open(sentinel_path, "w", encoding="utf-8") as handle:
    handle.write("normal-exit")
"""


def _stop_owner_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.kill()
        try:
            process.wait(timeout=5.0)
        except Exception:  # pragma: no cover - safety cleanup
            pass
    else:
        try:
            process.wait(timeout=0.1)
        except Exception:
            pass
    handle = getattr(process, "_handle", None)
    if handle is not None:
        try:
            if not getattr(handle, "closed", False):
                handle.Close()
        except Exception:  # pragma: no cover - safety cleanup
            pass
    process.__dict__.pop("_waitpid_lock", None)
    gc.collect()


def test_monitor_death_before_resume_kills_suspended_launcher(tmp_path: Path) -> None:
    before = _handle_count()
    guard = _Handles()
    canary = _write_script(tmp_path, "canary.py", _CANARY_CHILD)
    marker = tmp_path / "canary.txt"
    sentinel = tmp_path / "owner_sentinel.txt"
    handshake = tmp_path / "handshake.json"
    start = tmp_path / "start.json"
    release = tmp_path / "release.txt"
    owner_source = _OWNER_BEFORE_RESUME.replace("SRC_ROOT_LITERAL", repr(str(SRC_ROOT)))
    owner_script = _write_script(tmp_path, "owner_before_resume.py", owner_source)
    process = subprocess.Popen(
        [
            str(Path(sys.executable).resolve()),
            "-I",
            "-B",
            str(owner_script),
            str(start),
            str(handshake),
            str(sentinel),
            str(canary),
            str(release),
            str(CAP),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_exists(start, 20.0, "owner start handshake")
        start_data = json.loads(start.read_text(encoding="utf-8"))
        owner_launcher_pid = int(start_data["launcher"])
        owner_interpreter_pid = int(start_data["interpreter"])
        assert owner_launcher_pid == int(process.pid)
        assert owner_launcher_pid != owner_interpreter_pid
        owner_launcher = guard.open("owner monitor launcher", owner_launcher_pid)
        owner_interpreter = guard.open("owner interpreter", owner_interpreter_pid)
        _assert_alive(owner_interpreter, "owner interpreter")
        _assert_alive(owner_launcher, "owner monitor launcher")
        _wait_exists(handshake, 25.0, "owner suspended handshake")
        data = json.loads(handshake.read_text(encoding="utf-8"))
        assert data["owner_interpreter"] == owner_interpreter_pid
        assert data["owner_launcher"] == owner_launcher_pid
        launch = data["launch_identity"]
        suspended_pid = int(launch["pid"])
        assert suspended_pid not in (owner_interpreter_pid, owner_launcher_pid)
        suspended = guard.open("suspended contained launcher", suspended_pid)
        assert _handle_creation_time(owner_interpreter) == _handle_creation_time(owner_interpreter)
        assert _handle_creation_time(suspended) == int(launch["creation_time"])
        sample = data["sample"]
        assert sample["status"] == "ok", sample
        assert sample["active_member_count"] == sample["listed_member_count"] == 1
        assert sample["total_processes"] == 1
        assert sample["members"] == [[suspended_pid, int(launch["creation_time"]), "ok"]]
        assert sample["job_memory_limit_bytes"] == CAP
        assert sample["peak_job_commit_bytes"] > 0
        assert sample["limit_flags"] & jobs._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        assert data["checked_pid"] == suspended_pid
        for handle, label in (
            (owner_interpreter, "owner interpreter"),
            (owner_launcher, "owner monitor launcher"),
            (suspended, "suspended contained launcher"),
        ):
            _assert_alive(handle, label)
        assert not marker.exists()
        assert not sentinel.exists()

        # Kill only the disposable owner interpreter directly; no job handle is held by
        # the observer. Kill-on-last-close alone must terminate the suspended launcher.
        assert _K.TerminateProcess(owner_interpreter, 1)
        started = time.monotonic()
        _assert_signaled(owner_interpreter, "owner interpreter after direct kill", timeout_s=5.0)
        _assert_signaled(owner_launcher, "owner monitor launcher after direct kill", timeout_s=5.0)
        _assert_signaled(suspended, "suspended contained launcher after monitor death", timeout_s=5.0)
        elapsed = time.monotonic() - started
        assert elapsed <= 5.0, f"kill-on-close death cleanup took {elapsed}"
        assert not marker.exists()
        assert not sentinel.exists()
    finally:
        guard.close_all()
        _stop_owner_process(process)
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_monitor_death_during_live_nested_worker_kills_all_layers(tmp_path: Path) -> None:
    before = _handle_count()
    guard = _Handles()
    inner_script = _write_script(tmp_path, "inner_fixture.py", _INNER_FIXTURE)
    gc_script = _write_script(tmp_path, "gc_fixture.py", _GC_FIXTURE)
    outer_source = _OUTER_FIXTURE.replace("SRC_ROOT_LITERAL", repr(str(SRC_ROOT)))
    outer_script = _write_script(tmp_path, "outer_fixture.py", outer_source)
    owner_source = _OWNER_NESTED.replace("SRC_ROOT_LITERAL", repr(str(SRC_ROOT)))
    owner_script = _write_script(tmp_path, "owner_nested.py", owner_source)
    start = tmp_path / "owner_start.json"
    handshake = tmp_path / "owner_handshake.json"
    sentinel = tmp_path / "owner_sentinel.txt"
    outer_identity = tmp_path / "outer_identity.json"
    pids_path = tmp_path / "inner_pids.json"
    gc_pid_path = tmp_path / "gc_pid.txt"
    process = subprocess.Popen(
        [
            str(Path(sys.executable).resolve()),
            "-I",
            "-B",
            str(owner_script),
            str(start),
            str(handshake),
            str(sentinel),
            str(outer_script),
            str(outer_identity),
            str(inner_script),
            str(pids_path),
            str(gc_script),
            str(gc_pid_path),
            str(CAP),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_exists(start, 20.0, "nested owner start handshake")
        start_data = json.loads(start.read_text(encoding="utf-8"))
        owner_launcher_pid = int(start_data["launcher"])
        owner_interpreter_pid = int(start_data["interpreter"])
        assert owner_launcher_pid == int(process.pid)
        assert owner_launcher_pid != owner_interpreter_pid
        owner_launcher = guard.open("nested owner monitor launcher", owner_launcher_pid)
        owner_interpreter = guard.open("nested owner interpreter", owner_interpreter_pid)
        _assert_alive(owner_interpreter, "nested owner interpreter")
        _assert_alive(owner_launcher, "nested owner monitor launcher")
        _wait_exists(handshake, 60.0, "nested owner handshake")
        data = json.loads(handshake.read_text(encoding="utf-8"))
        assert data["membership_ok"] is True, data.get("missing_layers")
        assert data["missing_layers"] == []
        layers = data["layers"]
        assert int(layers["outer_launcher"]) == int(data["launch_identity"]["pid"])
        assert int(data["outer_identity_launcher"]) == int(layers["outer_launcher"])
        assert int(data["outer_identity_interpreter"]) == int(layers["outer_interpreter"])
        assert data["owner_interpreter"] == owner_interpreter_pid
        assert data["owner_launcher"] == owner_launcher_pid
        layer_pids = [int(value) for value in layers.values()]
        assert len(set(layer_pids)) == 6
        assert set(layer_pids).isdisjoint({owner_launcher_pid, owner_interpreter_pid})
        sample = data["sample"]
        assert sample["status"] == "ok", sample
        assert sample["dropped_observations"] == 0
        assert sample["active_member_count"] == sample["listed_member_count"] >= 6
        assert sample["total_processes"] >= sample["active_member_count"]
        assert sample["peak_job_commit_bytes"] > 0 and sample["peak_job_commit_bytes"] <= CAP
        assert sample["job_memory_limit_bytes"] == CAP
        assert sample["limit_flags"] & jobs._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        assert not (sample["limit_flags"] & (jobs._JOB_OBJECT_LIMIT_BREAKAWAY_OK | jobs._JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK))
        sample_members = {int(item[0]): item for item in sample["members"]}
        handles: dict[str, int] = {}
        creations: dict[str, int] = {}
        for name, pid_value in layers.items():
            pid = int(pid_value)
            assert pid in sample_members, f"{name} pid {pid} missing from sample"
            assert sample_members[pid][2] == "ok"
            handle = guard.open(f"nested layer {name}", pid)
            creation = _handle_creation_time(handle)
            assert creation == int(sample_members[pid][1]), f"{name} creation mismatch"
            handles[name] = handle
            creations[name] = creation
        assert creations["outer_launcher"] == int(data["launch_identity"]["creation_time"])
        for name, handle in handles.items():
            _assert_alive(handle, name)
        _assert_alive(owner_interpreter, "nested owner interpreter")
        _assert_alive(owner_launcher, "nested owner monitor launcher")
        assert not sentinel.exists()
        assert not (outer_identity.parent / (outer_identity.name + ".finished")).exists()

        # Kill the disposable owner interpreter directly; the monitor-owned outer job
        # handle is closed by the OS and KILL_ON_JOB_CLOSE must kill every layer including
        # the nested 0026 worker tree and grandchild.
        assert _K.TerminateProcess(owner_interpreter, 1)
        started = time.monotonic()
        _assert_signaled(owner_interpreter, "nested owner interpreter", timeout_s=5.0)
        _assert_signaled(owner_launcher, "nested owner monitor launcher", timeout_s=5.0)
        for name, handle in handles.items():
            _assert_signaled(handle, f"nested layer {name}", timeout_s=8.0)
        elapsed = time.monotonic() - started
        assert elapsed <= 8.0, f"nested monitor death cleanup took {elapsed}"
        assert not sentinel.exists()
        assert not (outer_identity.parent / (outer_identity.name + ".finished")).exists()
    finally:
        guard.close_all()
        _stop_owner_process(process)
    assert _handle_count() == before
    assert _fixture_threads() == []


# ---------------------------------------------------------------------------
# Revision 1 red-before-green regressions for independent review findings
# ---------------------------------------------------------------------------


def test_r1_launch_rejects_embedded_nul_argument(tmp_path: Path) -> None:
    before = _handle_count()
    script = _write_script(
        tmp_path,
        "nul_args.py",
        "import json, pathlib, sys\npathlib.Path(sys.argv[1]).write_text(json.dumps(sys.argv[2:]), encoding='utf-8')\n",
    )
    output = tmp_path / "nul_out.json"
    with jobs.JobOwner(CAP) as owner:
        with pytest.raises((ValueError, TypeError)):
            owner.launch_suspended(
                str(script),
                (str(output), "before\x00after", "required"),
                deadline=time.monotonic() + 15.0,
            )
            owner.resume()
            assert owner.wait_exit(6.0) == 0
    assert not output.exists()
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_r1_launch_rejects_drive_relative_script(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = _handle_count()
    existing = (SRC_ROOT / "prism" / "attribution_job.py").resolve()
    drive = Path.cwd().drive
    assert drive
    rooted = str(existing)[len(drive) :]
    assert rooted.startswith(("\\", "/"))
    created: list[object] = []
    original_create_in_job = jobs._create_process_in_job

    def spy_create(*args: object, **kwargs: object) -> Any:
        created.append((args, kwargs))
        return original_create_in_job(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(jobs, "_create_process_in_job", spy_create)
        with jobs.JobOwner(CAP) as owner:
            with pytest.raises((ValueError, TypeError, OSError)):
                owner.launch_suspended(rooted, (), deadline=time.monotonic() + 3.0)
    assert created == []
    assert _handle_count() == before
    assert _fixture_threads() == []


def _r1_fault_script(tmp_path: Path) -> Path:
    return _write_script(tmp_path, "r1_child.py", "import time\ntime.sleep(5)\n")


def test_r1_cancellation_after_real_create_unwinds_process_and_thread_handles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    script = _r1_fault_script(tmp_path)
    opened: dict[str, int] = {}
    fault = KeyboardInterrupt("r1-synthetic-create")
    real_create = jobs._create_process_w

    def interrupted_create(*args: Any, **kwargs: Any) -> bool:
        ok = real_create(*args, **kwargs)
        assert ok
        info = args[-1] if args else kwargs["process_info"]
        opened.update(process=int(info.hProcess), thread=int(info.hThread))
        raise fault

    try:
        with monkeypatch.context() as patch:
            patch.setattr(jobs, "_create_process_w", interrupted_create)
            try:
                with jobs.JobOwner(CAP) as owner:
                    owner.launch_suspended(str(script), (), deadline=time.monotonic() + 15.0)
            except KeyboardInterrupt as exc:
                assert exc is fault
            else:
                raise AssertionError("expected injected cancellation")
        delta = _handle_count() - before
        assert delta == 0, f"leaked {delta} handles after post-create cancellation: {opened}"
    finally:
        if _handle_count() > before:
            for handle in opened.values():
                flags = wintypes.DWORD(0)
                if _K.GetHandleInformation(handle, ctypes.byref(flags)):
                    _K.CloseHandle(handle)
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_r1_cancellation_after_attribute_delete_unwinds_process_and_thread_handles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    script = _r1_fault_script(tmp_path)
    opened: dict[str, int] = {}
    fault = KeyboardInterrupt("r1-synthetic-delete")
    real_create = jobs._create_process_w
    real_delete = jobs._delete_job_attribute_list

    def capture_create(*args: Any, **kwargs: Any) -> bool:
        ok = real_create(*args, **kwargs)
        assert ok
        info = args[-1] if args else kwargs["process_info"]
        opened.update(process=int(info.hProcess), thread=int(info.hThread))
        return ok

    def interrupted_delete(*args: Any) -> None:
        real_delete(*args)
        raise fault

    try:
        with monkeypatch.context() as patch:
            patch.setattr(jobs, "_create_process_w", capture_create)
            patch.setattr(jobs, "_delete_job_attribute_list", interrupted_delete)
            try:
                with jobs.JobOwner(CAP) as owner:
                    owner.launch_suspended(str(script), (), deadline=time.monotonic() + 15.0)
            except KeyboardInterrupt as exc:
                assert exc is fault
            else:
                raise AssertionError("expected injected cancellation")
        delta = _handle_count() - before
        assert delta == 0, f"leaked {delta} handles after attribute-delete cancellation: {opened}"
    finally:
        if _handle_count() > before:
            for handle in opened.values():
                flags = wintypes.DWORD(0)
                if _K.GetHandleInformation(handle, ctypes.byref(flags)):
                    _K.CloseHandle(handle)
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_r1_interrupted_drain_releases_job_and_keeps_cancellation_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = _handle_count()
    owner = jobs.JobOwner(CAP)
    fault = KeyboardInterrupt("r1-cancel-drain")

    def cancel(seconds: float) -> None:
        raise fault

    try:
        with monkeypatch.context() as patch:
            patch.setattr(
                jobs,
                "_query_accounting",
                lambda job: jobs._Accounting(1, 1, 0),
            )
            patch.setattr(jobs.time, "sleep", cancel)
            with pytest.raises(KeyboardInterrupt) as excinfo:
                with owner:
                    pass
            assert excinfo.value is fault
        assert owner._job is None, "job handle remained held after interrupted drain"
        assert _handle_count() == before
    finally:
        if getattr(owner, "_job", None) is not None:
            try:
                owner.abort()
            except BaseException:
                pass
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_r1_member_close_cancellation_identity_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    script = _write_script(tmp_path, "sleep.py", _SLEEP_CHILD)
    output = tmp_path / "sleep.json"
    injection = KeyboardInterrupt("r1-member-close")
    with jobs.JobOwner(CAP) as owner:
        owner.launch_suspended(
            str(script), (str(output), "5", "0"), deadline=time.monotonic() + 15.0
        )
        real_close = jobs._close_member_handle

        def close_then_interrupt(*args: Any) -> None:
            real_close(*args)
            raise injection

        with monkeypatch.context() as patch:
            patch.setattr(jobs, "_close_member_handle", close_then_interrupt)
            patch.setattr(
                jobs.JobOwner,
                "_observe_open_member",
                lambda self, pid, handle: object(),
            )
            with pytest.raises(KeyboardInterrupt) as excinfo:
                owner._observe_member(os.getpid())
        assert excinfo.value is injection
    assert not output.exists()
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_r1_deadline_checked_before_create_after_slow_attribute_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    script = _write_script(tmp_path, "canary.py", _CANARY_CHILD)
    marker = tmp_path / "canary.txt"

    class Clock:
        def __init__(self) -> None:
            self.elapsed = 0.0

        def monotonic(self) -> float:
            return time.monotonic() + self.elapsed

        sleep = staticmethod(time.sleep)

    clock = Clock()
    real_update = jobs._update_job_list_attribute
    real_create = jobs._create_process_w
    create_calls: list[object] = []

    def slow_update(*args: Any) -> None:
        real_update(*args)
        clock.elapsed += 18.0

    def spy_create(*args: Any, **kwargs: Any) -> bool:
        create_calls.append((args, kwargs))
        return real_create(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(jobs, "time", clock)
        patch.setattr(jobs, "_update_job_list_attribute", slow_update)
        patch.setattr(jobs, "_create_process_w", spy_create)
        deadline = time.monotonic() + 15.0
        with pytest.raises(TimeoutError):
            with jobs.JobOwner(CAP) as owner:
                owner.launch_suspended(str(script), (str(marker),), deadline=deadline)
        assert create_calls == [], f"CreateProcessW called {len(create_calls)} time(s) after deadline"
    assert not marker.exists()
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_r1_late_drain_or_final_close_does_not_report_clean_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = _handle_count()

    class Clock:
        def __init__(self) -> None:
            self.elapsed = 0.0

        def monotonic(self) -> float:
            return time.monotonic() + self.elapsed

        sleep = staticmethod(time.sleep)

    clock = Clock()
    real_ids = jobs._query_process_ids

    def late_ids(job: int) -> tuple[int, tuple[int, ...]]:
        result = real_ids(job)
        clock.elapsed += jobs.MAX_CLEANUP_S + 1.0
        return result

    with monkeypatch.context() as patch:
        patch.setattr(jobs, "time", clock)
        patch.setattr(jobs, "_query_process_ids", late_ids)
        with pytest.raises(OSError, match="cleanup"):
            with jobs.JobOwner(CAP) as owner:
                pass
    assert _handle_count() == before

    clock2 = Clock()
    real_close = jobs._close_handle

    def slow_close(handle: int, what: str) -> None:
        real_close(handle, what)
        if what == "job":
            clock2.elapsed += jobs.MAX_CLEANUP_S + 1.0

    with monkeypatch.context() as patch:
        patch.setattr(jobs, "time", clock2)
        patch.setattr(jobs, "_close_handle", slow_close)
        with pytest.raises(OSError, match="cleanup"):
            with jobs.JobOwner(CAP) as owner:
                pass
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_r1_nearby_cleanup_handlers_preserve_fatal_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _handle_count()
    setup_fault = OSError("r1-setup")
    enter_cancel = KeyboardInterrupt("r1-enter-close")
    real_configure = jobs._configure_job
    real_close_handle = jobs._close_handle

    def failed_configure(job: int, limit: int) -> None:
        raise setup_fault

    def close_then_cancel_enter(handle: int, what: str) -> None:
        real_close_handle(handle, what)
        if what == "job setup unwind":
            raise enter_cancel

    with monkeypatch.context() as patch:
        patch.setattr(jobs, "_configure_job", failed_configure)
        patch.setattr(jobs, "_close_handle", close_then_cancel_enter)
        with pytest.raises(KeyboardInterrupt) as excinfo:
            with jobs.JobOwner(CAP):
                pass
        assert excinfo.value is enter_cancel
    assert _handle_count() == before

    script = _write_script(tmp_path, "sleep.py", _SLEEP_CHILD)
    output = tmp_path / "sleep.json"
    observe_fault = OSError("r1-observe")
    close_cancel = KeyboardInterrupt("r1-member-close-prior")
    real_member_close = jobs._close_member_handle

    def close_then_cancel_prior(*args: Any) -> None:
        real_member_close(*args)
        raise close_cancel

    def fail_observe(pid: int, handle: int) -> Any:
        raise observe_fault

    with jobs.JobOwner(CAP) as owner:
        owner.launch_suspended(
            str(script), (str(output), "5", "0"), deadline=time.monotonic() + 15.0
        )
        with monkeypatch.context() as patch:
            patch.setattr(jobs.JobOwner, "_observe_open_member", fail_observe)
            patch.setattr(jobs, "_close_member_handle", close_then_cancel_prior)
            with pytest.raises(KeyboardInterrupt) as excinfo:
                owner._observe_member(os.getpid())
            assert excinfo.value is close_cancel
    assert not output.exists()
    assert _handle_count() == before

    guard = _Handles()
    marker = tmp_path / "canary.txt"
    canary = _write_script(tmp_path, "canary.py", _CANARY_CHILD)
    verify_fault = OSError("r1-verify")
    resume_close_cancel = KeyboardInterrupt("r1-resume-close")
    real_count = jobs._thread_suspend_count
    calls = {"count": 0}

    def count_twice(thread: int) -> int:
        calls["count"] += 1
        value = real_count(thread)
        if calls["count"] == 2:
            raise verify_fault
        return value

    try:
        with jobs.JobOwner(CAP) as owner:
            identity = owner.launch_suspended(
                str(canary), (str(marker),), deadline=time.monotonic() + 30.0
            )
            launcher = guard.open("r1 resume launcher", identity.pid)
            real_close_thread = jobs.JobOwner._close_thread_handle

            def close_thread_then_cancel(self: jobs.JobOwner) -> None:
                real_close_thread(self)
                raise resume_close_cancel

            with monkeypatch.context() as patch:
                patch.setattr(jobs, "_thread_suspend_count", count_twice)
                patch.setattr(jobs.JobOwner, "_close_thread_handle", close_thread_then_cancel)
                with pytest.raises(KeyboardInterrupt) as excinfo:
                    owner.resume()
                assert excinfo.value is resume_close_cancel
        _assert_signaled(launcher, "r1 resume launcher after cleanup")
    finally:
        guard.close_all()
    assert _handle_count() == before
    assert _fixture_threads() == []
