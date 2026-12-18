"""PRISM-TASK-0040 Part F tests: dual-job containment and owner process observation.

Disposable synthetic Windows fixtures only. Each child is a short-lived self-terminating
Python process owned by a JobOwner; independent process handles hold fixture identities and
the test kills/closes every resource on all paths with bounded waits. No production inputs,
ledger, simulator, model, experiment or unrelated process is touched.
"""

from __future__ import annotations

import ast
import ctypes
import ctypes.wintypes as wintypes
import gc
import inspect
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from prism import attribution_job as jobs
from prism import attribution_supervisor as supervisor

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
CAP = 4 * 1024 ** 3
RESERVE = 1024 ** 3
APPLICATION_MEMORY_CEILING = 24_000_000_000
WAIT_TIMEOUT = 0x102
WAIT_OBJECT_0 = 0
PROCESS_TERMINATE = 0x0001
SYNCHRONIZE = 0x00100000
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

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
_K.GetProcessId.argtypes = [wintypes.HANDLE]
_K.GetProcessId.restype = wintypes.DWORD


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


def _open_process_handle(pid: int, access: int) -> int:
    handle = _K.OpenProcess(access, False, pid)
    if not handle:
        raise OSError(f"OpenProcess({pid}) failed (winerror {int(ctypes.get_last_error())})")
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
        raise OSError(f"GetProcessTimes failed (winerror {int(ctypes.get_last_error())})")
    return (int(creation.dwHighDateTime) << 32) | int(creation.dwLowDateTime)


def _handle_pid(handle: int) -> int:
    pid = int(_K.GetProcessId(handle))
    if pid == 0:
        raise OSError(f"GetProcessId failed (winerror {int(ctypes.get_last_error())})")
    return pid


def _wait_handle(handle: int, timeout_ms: int) -> int:
    result = _K.WaitForSingleObject(handle, timeout_ms)
    if result == 0xFFFFFFFF:
        raise OSError(f"WaitForSingleObject failed (winerror {int(ctypes.get_last_error())})")
    return int(result)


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


def _fixture_threads() -> list[str]:
    return [thread.name for thread in threading.enumerate() if thread.name.startswith("prism-")]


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


def _read_json(path: Path, timeout_s: float = 5.0) -> Any:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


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


def _measure(name: str, **fields: Any) -> None:
    print("MEASURE " + name + " " + json.dumps(fields, sort_keys=True))


class _Cancel(BaseException):
    pass


class _BrokenStr(OSError):
    def __str__(self) -> str:
        raise RuntimeError("format called")

    def __repr__(self) -> str:
        raise RuntimeError("repr called")

    def __format__(self, spec: str) -> str:
        raise RuntimeError("format spec called")

    def add_note(self, note: str) -> None:
        raise RuntimeError("add_note called")


class _BrokenFatal(KeyboardInterrupt):
    def __str__(self) -> str:
        raise RuntimeError("format called")

    def __repr__(self) -> str:
        raise RuntimeError("repr called")

    def __format__(self, spec: str) -> str:
        raise RuntimeError("format spec called")

    def add_note(self, note: str) -> None:
        raise RuntimeError("add_note called")


class _BrokenMemory(MemoryError):
    def __str__(self) -> str:
        raise RuntimeError("format called")

    def __repr__(self) -> str:
        raise RuntimeError("repr called")

    def __format__(self, spec: str) -> str:
        raise RuntimeError("format spec called")

    def add_note(self, note: str) -> None:
        raise RuntimeError("add_note called")


_SLEEP_CHILD = """import json, os, sys, time
out_path = sys.argv[1]
delay = float(sys.argv[2])
data = {"pid": os.getpid(), "ppid": os.getppid()}
tmp = out_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump(data, handle, sort_keys=True)
os.replace(tmp, out_path)
time.sleep(delay)
"""

_NESTED_CHILD = """import json, os, subprocess, sys, time
out_path = sys.argv[1]
base = getattr(sys, "_base_executable", sys.executable)
grandchild = subprocess.Popen(
    [base, "-I", "-B", "-c", "import time; time.sleep(60)"],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
data = {
    "nested_launcher": os.getppid(),
    "nested_interpreter": os.getpid(),
    "grandchild": grandchild.pid,
}
tmp = out_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump(data, handle, sort_keys=True)
os.replace(tmp, out_path)
time.sleep(60)
"""

_NESTED_PARENT = """import json, os, subprocess, sys, time
pids_path, child_script, child_pids_path = sys.argv[1:4]
child = subprocess.Popen(
    [sys.executable, "-I", "-B", child_script, child_pids_path],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
deadline = time.monotonic() + 20.0
while True:
    try:
        with open(child_pids_path, encoding="utf-8") as handle:
            child_data = json.load(handle)
        break
    except (FileNotFoundError, PermissionError):
        if time.monotonic() >= deadline:
            raise
        time.sleep(0.01)
data = {
    "worker_launcher": os.getppid(),
    "worker_interpreter": os.getpid(),
    "worker_child_process": child.pid,
}
data.update(child_data)
tmp = pids_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump(data, handle, sort_keys=True)
os.replace(tmp, pids_path)
time.sleep(60)
"""


_OWNER_SUSPENDED = """import json, os, sys, time
start_path, handshake_path, sentinel_path, observer_script, observer_out, invocation_script, cap_text, reserve_text = sys.argv[1:9]
tmp = start_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump({"launcher": os.getppid(), "interpreter": os.getpid()}, handle)
os.replace(tmp, start_path)
sys.path.insert(0, SRC_ROOT_LITERAL)
from prism.attribution_supervisor import DualJobOwner
cap = int(cap_text)
reserve = int(reserve_text)
with DualJobOwner(
    observer_commit_limit=cap,
    invocation_commit_limit=cap,
    owner_reserve=reserve,
) as dual:
    observer_identity = dual.observer.launch_suspended(
        observer_script, (observer_out, "60"), deadline=time.monotonic() + 30.0
    )
    dual.observer.resume()
    deadline = time.monotonic() + 20.0
    while True:
        try:
            with open(observer_out, encoding="utf-8") as handle:
                observer_info = json.load(handle)
            break
        except (FileNotFoundError, PermissionError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.01)
    invocation_identity = dual.invocation.launch_suspended(
        invocation_script,
        (observer_out + ".invocation", "60"),
        deadline=time.monotonic() + 30.0,
    )
    checked = dual.invocation.check_suspended_launch()
    observer_sample = dual.observer.sample()
    invocation_sample = dual.invocation.sample()
    own = dual.owner_observation()
    def sample_dict(sample):
        return {
            "status": sample.status,
            "dropped": sample.dropped_observations,
            "active": sample.active_member_count,
            "listed": sample.listed_member_count,
            "total": sample.total_processes,
            "terminated": sample.terminated_processes,
            "peak_commit": sample.peak_job_commit_bytes,
            "limit": sample.job_memory_limit_bytes,
            "flags": sample.limit_flags,
            "members": [
                [m.pid, m.creation_time, m.status, m.working_set_bytes, m.private_bytes]
                for m in sample.members
            ],
        }
    data = {
        "owner_interpreter": os.getpid(),
        "owner_launcher": os.getppid(),
        "observer_identity": {
            "pid": observer_identity.pid,
            "creation_time": observer_identity.creation_time,
        },
        "invocation_identity": {
            "pid": invocation_identity.pid,
            "creation_time": invocation_identity.creation_time,
        },
        "checked_pid": checked.pid,
        "observer_info": observer_info,
        "observer_sample": sample_dict(observer_sample),
        "invocation_sample": sample_dict(invocation_sample),
        "owner_observation": {
            "pid": own.pid,
            "creation_time": own.creation_time,
            "working_set_bytes": own.working_set_bytes,
            "private_bytes": own.private_bytes,
            "status": own.status,
            "diagnostic": own.diagnostic,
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

_OWNER_RUNNING = """import json, os, sys, time
start_path, handshake_path, sentinel_path, worker_script, child_script, observer_pids, invocation_pids, cap_text, reserve_text = sys.argv[1:10]
tmp = start_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump({"launcher": os.getppid(), "interpreter": os.getpid()}, handle)
os.replace(tmp, start_path)
sys.path.insert(0, SRC_ROOT_LITERAL)
from prism.attribution_supervisor import DualJobOwner
cap = int(cap_text)
reserve = int(reserve_text)
with DualJobOwner(
    observer_commit_limit=cap,
    invocation_commit_limit=cap,
    owner_reserve=reserve,
) as dual:
    observer_identity = dual.observer.launch_suspended(
        worker_script,
        (observer_pids, child_script, observer_pids + ".child"),
        deadline=time.monotonic() + 30.0,
    )
    dual.observer.resume()
    invocation_identity = dual.invocation.launch_suspended(
        worker_script,
        (invocation_pids, child_script, invocation_pids + ".child"),
        deadline=time.monotonic() + 30.0,
    )
    dual.invocation.resume()
    def read_json(path):
        deadline = time.monotonic() + 30.0
        while True:
            try:
                with open(path, encoding="utf-8") as handle:
                    return json.load(handle)
            except (FileNotFoundError, PermissionError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
    observer_pids_data = read_json(observer_pids)
    invocation_pids_data = read_json(invocation_pids)
    observer_sample = dual.observer.sample()
    invocation_sample = dual.invocation.sample()
    own = dual.owner_observation()
    def sample_dict(sample):
        return {
            "status": sample.status,
            "dropped": sample.dropped_observations,
            "active": sample.active_member_count,
            "listed": sample.listed_member_count,
            "total": sample.total_processes,
            "terminated": sample.terminated_processes,
            "peak_commit": sample.peak_job_commit_bytes,
            "limit": sample.job_memory_limit_bytes,
            "flags": sample.limit_flags,
            "members": [
                [m.pid, m.creation_time, m.status, m.working_set_bytes, m.private_bytes]
                for m in sample.members
            ],
        }
    data = {
        "owner_interpreter": os.getpid(),
        "owner_launcher": os.getppid(),
        "observer_identity": {
            "pid": observer_identity.pid,
            "creation_time": observer_identity.creation_time,
        },
        "invocation_identity": {
            "pid": invocation_identity.pid,
            "creation_time": invocation_identity.creation_time,
        },
        "observer_pids": observer_pids_data,
        "invocation_pids": invocation_pids_data,
        "observer_sample": sample_dict(observer_sample),
        "invocation_sample": sample_dict(invocation_sample),
        "owner_observation": {
            "pid": own.pid,
            "creation_time": own.creation_time,
            "working_set_bytes": own.working_set_bytes,
            "private_bytes": own.private_bytes,
            "status": own.status,
            "diagnostic": own.diagnostic,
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


# ---------------------------------------------------------------------------
# Source contract, validation, lifecycle and owner observation
# ---------------------------------------------------------------------------


def test_supervisor_source_contract_and_import_boundary(tmp_path: Path) -> None:
    assert supervisor.__all__ == ("DualJobOwner",)
    params = inspect.signature(supervisor.DualJobOwner.__init__).parameters
    for name in ("observer_commit_limit", "invocation_commit_limit", "owner_reserve"):
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert params[name].default is inspect.Parameter.empty
    assert list(inspect.signature(supervisor.DualJobOwner.owner_observation).parameters) == ["self"]
    public_names = {
        name for name in dir(supervisor.DualJobOwner) if not name.startswith("_")
    }
    assert public_names == {"invocation", "observer", "owner_observation"}

    source = (SRC_ROOT / "prism" / "attribution_supervisor.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module_name = node.module or ""
            if module_name == "prism":
                for alias in node.names:
                    imported.add(f"prism.{alias.name}")
            else:
                imported.add(module_name)
    assert imported <= {"__future__", "os", "sys", "typing", "prism.attribution_job"}
    attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    for forbidden in (
        "CreateProcessW",
        "CreateJobObjectW",
        "AssignProcessToJobObject",
        "TerminateProcess",
        "CreateToolhelp32Snapshot",
        "ShellExecuteW",
        "system",
        "popen",
        "Popen",
        "Thread",
        "ThreadPoolExecutor",
    ):
        assert forbidden not in attributes
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert "eval" not in names and "exec" not in names

    empty_cwd = tmp_path / "empty-import-cwd"
    empty_cwd.mkdir()
    probe = (
        "import sys; "
        f"sys.path.insert(0, {str(SRC_ROOT)!r}); "
        "import prism.attribution_supervisor as module; "
        "print(module.__all__[0]); "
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
    assert lines[0] == "DualJobOwner"
    imported_modules = set(lines[1].split(","))
    assert imported_modules <= {
        "prism.attribution_supervisor",
        "prism.attribution_job",
        "prism.attribution_transport",
        "prism.observation",
    }
    assert list(empty_cwd.iterdir()) == []


def test_dual_owner_validation_limits_and_no_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = _handle_count()
    with pytest.raises(TypeError):
        supervisor.DualJobOwner(CAP, CAP, RESERVE)  # type: ignore[misc]
    with pytest.raises(TypeError):
        supervisor.DualJobOwner(
            observer_commit_limit=CAP, invocation_commit_limit=CAP
        )  # type: ignore[call-arg]

    class _IntSubclass(int):
        pass

    for field_name in (
        "observer_commit_limit",
        "invocation_commit_limit",
        "owner_reserve",
    ):
        for bad in (True, False, CAP + 0.5, "1", None, _IntSubclass(CAP)):
            kwargs: dict[str, Any] = {
                "observer_commit_limit": CAP,
                "invocation_commit_limit": CAP,
                "owner_reserve": RESERVE,
            }
            kwargs[field_name] = bad
            with pytest.raises(TypeError):
                supervisor.DualJobOwner(**kwargs)

    page = jobs._page_size()
    for field_name in ("observer_commit_limit", "invocation_commit_limit"):
        for bad in (0, -page, page + 1, CAP + 1, 1 << 64):
            kwargs = {
                "observer_commit_limit": CAP,
                "invocation_commit_limit": CAP,
                "owner_reserve": RESERVE,
            }
            kwargs[field_name] = bad
            with pytest.raises(ValueError):
                supervisor.DualJobOwner(**kwargs)

    for bad_reserve in (0, -1, -RESERVE):
        with pytest.raises(ValueError):
            supervisor.DualJobOwner(
                observer_commit_limit=CAP,
                invocation_commit_limit=CAP,
                owner_reserve=bad_reserve,
            )

    exact_reserve = APPLICATION_MEMORY_CEILING - 2 * page
    assert exact_reserve > 0
    exact = supervisor.DualJobOwner(
        observer_commit_limit=page,
        invocation_commit_limit=page,
        owner_reserve=exact_reserve,
    )
    assert exact.__exit__(None, None, None) is False
    with pytest.raises(ValueError, match="combined commit reservation"):
        supervisor.DualJobOwner(
            observer_commit_limit=page,
            invocation_commit_limit=page,
            owner_reserve=exact_reserve + 1,
        )
    with pytest.raises(ValueError, match="combined commit reservation"):
        supervisor.DualJobOwner(
            observer_commit_limit=CAP,
            invocation_commit_limit=CAP,
            owner_reserve=APPLICATION_MEMORY_CEILING - 2 * CAP + 1,
        )

    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "linux")
        with pytest.raises(OSError, match="requires Windows"):
            supervisor.DualJobOwner(
                observer_commit_limit=CAP,
                invocation_commit_limit=CAP,
                owner_reserve=RESERVE,
            )

    observer_limit = 2 * 1024 ** 3
    invocation_limit = 3 * 1024 ** 3
    limits_before = _handle_count()
    with supervisor.DualJobOwner(
        observer_commit_limit=observer_limit,
        invocation_commit_limit=invocation_limit,
        owner_reserve=RESERVE,
    ) as dual:
        assert dual.observer._job is not None and dual.invocation._job is not None
        assert dual.observer._job != dual.invocation._job
        observer_sample = dual.observer.sample()
        invocation_sample = dual.invocation.sample()
        assert observer_sample.job_memory_limit_bytes == observer_limit
        assert invocation_sample.job_memory_limit_bytes == invocation_limit
        for sample in (observer_sample, invocation_sample):
            assert sample.limit_flags & jobs._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            assert sample.limit_flags & jobs._JOB_OBJECT_LIMIT_JOB_MEMORY
            assert not (
                sample.limit_flags
                & (
                    jobs._JOB_OBJECT_LIMIT_BREAKAWAY_OK
                    | jobs._JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK
                )
            )
    assert _handle_count() == limits_before
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_dual_owner_lifecycle_owner_observation_and_handle_balance(
    tmp_path: Path,
) -> None:
    before = _handle_count()
    guard = _Handles()
    sleep_script = _write_script(tmp_path, "sleep_child.py", _SLEEP_CHILD)
    observer_out = tmp_path / "observer.json"
    invocation_out = tmp_path / "invocation.json"
    dual = supervisor.DualJobOwner(
        observer_commit_limit=CAP,
        invocation_commit_limit=CAP,
        owner_reserve=RESERVE,
    )
    assert isinstance(dual.observer, jobs.JobOwner)
    assert isinstance(dual.invocation, jobs.JobOwner)
    assert dual.observer is not dual.invocation
    with pytest.raises(AttributeError):
        dual.observer = dual.invocation  # type: ignore[misc]
    with pytest.raises(RuntimeError):
        dual.owner_observation()
    assert dual.__exit__(None, None, None) is False
    try:
        with dual as active:
            assert active is dual
            assert dual.observer.sample().active_member_count == 0
            assert dual.invocation.sample().active_member_count == 0

            own_handle = _open_process_handle(
                os.getpid(), PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE
            )
            try:
                own_creation = _handle_creation_time(own_handle)
                own_pid = _handle_pid(own_handle)
            finally:
                assert _K.CloseHandle(own_handle)
            before_observation = _handle_count()
            observations = [dual.owner_observation() for _ in range(5)]
            assert _handle_count() == before_observation
            for observation in observations:
                assert isinstance(observation, jobs.MemberObservation)
                assert observation.pid == own_pid == os.getpid()
                assert observation.creation_time == own_creation
                assert isinstance(observation.working_set_bytes, int)
                assert observation.working_set_bytes > 0
                assert isinstance(observation.private_bytes, int)
                assert observation.private_bytes > 0
                assert observation.status == "ok"
                assert observation.diagnostic is None
            with pytest.raises(TypeError):
                dual.owner_observation(os.getpid())  # type: ignore[call-arg]
            with pytest.raises((AttributeError, TypeError)):
                observations[0].pid = 1  # type: ignore[misc]
            _measure(
                "owner_observation",
                pid=observations[-1].pid,
                working_set_bytes=observations[-1].working_set_bytes,
                private_bytes=observations[-1].private_bytes,
            )

            with pytest.raises(RuntimeError):
                dual.__enter__()

            observer_identity = dual.observer.launch_suspended(
                str(sleep_script),
                (str(observer_out), "60"),
                deadline=time.monotonic() + 30.0,
            )
            dual.observer.resume()
            _wait_exists(observer_out, 15.0, "observer marker")
            observer_info = _read_json(observer_out)
            assert observer_info["ppid"] == observer_identity.pid
            observer_launcher = guard.open("observer launcher", observer_identity.pid)
            observer_interpreter = guard.open(
                "observer interpreter", int(observer_info["pid"])
            )
            assert _handle_creation_time(observer_launcher) == observer_identity.creation_time

            invocation_identity = dual.invocation.launch_suspended(
                str(sleep_script),
                (str(invocation_out), "60"),
                deadline=time.monotonic() + 30.0,
            )
            dual.invocation.resume()
            _wait_exists(invocation_out, 15.0, "invocation marker")
            invocation_info = _read_json(invocation_out)
            assert invocation_info["ppid"] == invocation_identity.pid
            invocation_launcher = guard.open(
                "invocation launcher", invocation_identity.pid
            )
            invocation_interpreter = guard.open(
                "invocation interpreter", int(invocation_info["pid"])
            )
            assert (
                _handle_creation_time(invocation_launcher)
                == invocation_identity.creation_time
            )
            for handle, label in (
                (observer_launcher, "observer launcher"),
                (observer_interpreter, "observer interpreter"),
                (invocation_launcher, "invocation launcher"),
                (invocation_interpreter, "invocation interpreter"),
            ):
                _assert_alive(handle, label)
            observer_sample = dual.observer.sample()
            invocation_sample = dual.invocation.sample()
            assert observer_sample.status == "ok", observer_sample
            assert invocation_sample.status == "ok", invocation_sample
            assert observer_sample.active_member_count == observer_sample.listed_member_count >= 2
            assert invocation_sample.active_member_count == invocation_sample.listed_member_count >= 2
            assert observer_sample.job_memory_limit_bytes == CAP
            assert invocation_sample.job_memory_limit_bytes == CAP
            assert 0 < observer_sample.peak_job_commit_bytes <= CAP
            assert 0 < invocation_sample.peak_job_commit_bytes <= CAP
            _measure(
                "dual_lifecycle",
                observer_members=observer_sample.active_member_count,
                invocation_members=invocation_sample.active_member_count,
                observer_peak_commit=observer_sample.peak_job_commit_bytes,
                invocation_peak_commit=invocation_sample.peak_job_commit_bytes,
            )
        _assert_signaled(observer_launcher, "observer launcher after close")
        _assert_signaled(observer_interpreter, "observer interpreter after close")
        _assert_signaled(invocation_launcher, "invocation launcher after close")
        _assert_signaled(invocation_interpreter, "invocation interpreter after close")
        with pytest.raises(RuntimeError):
            dual.owner_observation()
        with pytest.raises(RuntimeError):
            dual.observer.sample()
        with pytest.raises(RuntimeError):
            dual.invocation.sample()
        with pytest.raises(RuntimeError):
            dual.__enter__()
        assert dual.__exit__(None, None, None) is False
    finally:
        try:
            dual.__exit__(None, None, None)
        except BaseException:
            pass
        guard.close_all()
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_dual_owner_observation_faults_invalid_fields_and_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = _handle_count()
    with supervisor.DualJobOwner(
        observer_commit_limit=CAP,
        invocation_commit_limit=CAP,
        owner_reserve=RESERVE,
    ) as dual:
        active_baseline = _handle_count()
        baseline = dual.owner_observation()
        assert baseline.status == "ok"

        with monkeypatch.context() as patch:
            patch.setattr(sys, "platform", "linux")
            with pytest.raises(OSError, match="requires Windows"):
                dual.owner_observation()
        assert _handle_count() == active_baseline  # only the two active job handles extra

        with monkeypatch.context() as patch:
            patch.setattr(
                jobs,
                "_require_supported",
                lambda: (_ for _ in ()).throw(OSError("fixture API unavailable")),
            )
            with pytest.raises(OSError, match="fixture API unavailable"):
                dual.owner_observation()

        with monkeypatch.context() as patch:
            patch.setattr(
                jobs,
                "_open_process",
                lambda pid: (_ for _ in ()).throw(OSError("fixture open failure")),
            )
            with pytest.raises(OSError, match="fixture open failure"):
                dual.owner_observation()

        own_pid = os.getpid()
        invalid_cases = (
            ("pid", "_process_id_from_handle", lambda pid: pid + 1, "PID mismatch"),
            ("creation", "_process_creation_time", lambda handle: 0, "creation time"),
            ("negative", "_read_process_memory", lambda handle: (-1, 0), "memory counters"),
            ("bool", "_read_process_memory", lambda handle: (True, 0), "memory counters"),
            ("none", "_read_process_memory", lambda handle: (None, 0), "memory counters"),
            ("nontuple", "_read_process_memory", lambda handle: None, "memory counters"),
        )
        for label, attribute, fake, message in invalid_cases:
            calls_before = _handle_count()
            with monkeypatch.context() as patch:
                patch.setattr(jobs, attribute, fake)
                with pytest.raises(OSError, match=message):
                    dual.owner_observation()
            assert _handle_count() == calls_before, label

        baseline_count = _handle_count()
        with monkeypatch.context() as patch:
            patch.setattr(
                jobs,
                "_read_process_memory",
                lambda handle: (_ for _ in ()).throw(MemoryError("fixture observation memory")),
            )
            with pytest.raises(MemoryError, match="fixture observation memory") as excinfo:
                dual.owner_observation()
            assert getattr(excinfo.value, "__notes__", []) == []
        assert _handle_count() == baseline_count

        original_close = jobs._close_handle
        with monkeypatch.context() as patch:
            def close_then_fail(handle: int, what: str) -> None:
                original_close(handle, what)
                raise OSError("fixture observation close failure")

            patch.setattr(jobs, "_close_handle", close_then_fail)
            with pytest.raises(OSError, match="handle close failed"):
                dual.owner_observation()
        assert _handle_count() == baseline_count

        with monkeypatch.context() as patch:
            def close_then_fatal(handle: int, what: str) -> None:
                original_close(handle, what)
                raise MemoryError("fixture observation close fatal")

            patch.setattr(jobs, "_close_handle", close_then_fatal)
            with pytest.raises(MemoryError, match="fixture observation close fatal"):
                dual.owner_observation()
        assert _handle_count() == baseline_count

        with monkeypatch.context() as patch:
            patch.setattr(
                jobs,
                "_read_process_memory",
                lambda handle: (_ for _ in ()).throw(MemoryError("fixture read fatal")),
            )
            def close_then_fatal_note(handle: int, what: str) -> None:
                original_close(handle, what)
                raise OSError("fixture secondary close failure")

            patch.setattr(jobs, "_close_handle", close_then_fatal_note)
            with pytest.raises(MemoryError, match="fixture read fatal") as excinfo:
                dual.owner_observation()
            assert any("cleanup failed" in note for note in excinfo.value.__notes__)
        assert _handle_count() == baseline_count

        with monkeypatch.context() as patch:
            patch.setattr(
                jobs,
                "_read_process_memory",
                lambda handle: (_ for _ in ()).throw(OSError("fixture read failure")),
            )
            def close_then_memory(handle: int, what: str) -> None:
                original_close(handle, what)
                raise MemoryError("fixture secondary close fatal")

            patch.setattr(jobs, "_close_handle", close_then_memory)
            with pytest.raises(MemoryError, match="fixture secondary close fatal") as excinfo:
                dual.owner_observation()
            assert isinstance(excinfo.value.__cause__, OSError)
        assert _handle_count() == baseline_count

        with monkeypatch.context() as patch:
            patch.setattr(
                jobs,
                "_read_process_memory",
                lambda handle: (_ for _ in ()).throw(OSError("fixture combined read failure")),
            )
            def close_then_error(handle: int, what: str) -> None:
                original_close(handle, what)
                raise OSError("fixture combined close failure")

            patch.setattr(jobs, "_close_handle", close_then_error)
            with pytest.raises(OSError, match="cleanup failed") as excinfo:
                dual.owner_observation()
            assert isinstance(excinfo.value.__cause__, OSError)

    assert _handle_count() == before
    assert _fixture_threads() == []


# ---------------------------------------------------------------------------
# Partial entry, reentry, exception and cleanup fault precedence
# ---------------------------------------------------------------------------


def test_dual_owner_partial_entry_reentry_and_cancellation_unwind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = _handle_count()

    # Invocation enter failure after observer entered unwinds observer exactly once.
    dual = supervisor.DualJobOwner(
        observer_commit_limit=CAP,
        invocation_commit_limit=CAP,
        owner_reserve=RESERVE,
    )
    original_enter = jobs.JobOwner.__enter__
    original_exit = jobs.JobOwner.__exit__
    exit_calls: list[str] = []

    def fail_invocation_enter(owner_self: jobs.JobOwner) -> jobs.JobOwner:
        if owner_self is dual.invocation:
            raise MemoryError("fixture invocation enter failure")
        return original_enter(owner_self)

    def spy_exit(
        owner_self: jobs.JobOwner,
        exc_type: Any,
        exc: BaseException | None,
        tb: Any,
    ) -> bool:
        exit_calls.append("invocation" if owner_self is dual.invocation else "observer")
        return original_exit(owner_self, exc_type, exc, tb)

    with monkeypatch.context() as patch:
        patch.setattr(jobs.JobOwner, "__enter__", fail_invocation_enter)
        patch.setattr(jobs.JobOwner, "__exit__", spy_exit)
        with pytest.raises(MemoryError, match="fixture invocation enter failure"):
            dual.__enter__()
    assert exit_calls == ["observer"]
    assert getattr(dual.observer, "_closed", False) is True
    assert getattr(dual.invocation, "_closed", False) is False
    with pytest.raises(RuntimeError):
        dual.observer.sample()
    with pytest.raises(RuntimeError):
        dual.__enter__()
    assert dual.__exit__(None, None, None) is False
    assert _handle_count() == before

    # Observer enter failure acquires nothing and closes the context.
    dual_observer_fail = supervisor.DualJobOwner(
        observer_commit_limit=CAP,
        invocation_commit_limit=CAP,
        owner_reserve=RESERVE,
    )

    def fail_observer_enter(owner_self: jobs.JobOwner) -> jobs.JobOwner:
        if owner_self is dual_observer_fail.observer:
            raise OSError("fixture observer enter failure")
        return original_enter(owner_self)

    with monkeypatch.context() as patch:
        patch.setattr(jobs.JobOwner, "__enter__", fail_observer_enter)
        with pytest.raises(OSError, match="fixture observer enter failure"):
            dual_observer_fail.__enter__()
    assert getattr(dual_observer_fail.observer, "_closed", False) is False
    assert getattr(dual_observer_fail.invocation, "_closed", False) is False
    with pytest.raises(RuntimeError):
        dual_observer_fail.__enter__()
    assert _handle_count() == before

    # Invocation setup failure after real job creation: 0039 unwinds invocation and the
    # dual owner unwinds the observer; no handles remain.
    dual_setup_fail = supervisor.DualJobOwner(
        observer_commit_limit=CAP,
        invocation_commit_limit=CAP,
        owner_reserve=RESERVE,
    )
    configure_calls: list[int] = []
    original_configure = jobs._configure_job

    def fail_second_configure(job: int, limit: int) -> None:
        configure_calls.append(job)
        if len(configure_calls) == 2:
            raise OSError("fixture invocation setup failure")
        original_configure(job, limit)

    with monkeypatch.context() as patch:
        patch.setattr(jobs, "_configure_job", fail_second_configure)
        with pytest.raises(OSError, match="fixture invocation setup failure"):
            dual_setup_fail.__enter__()
    assert len(configure_calls) == 2
    assert getattr(dual_setup_fail.observer, "_closed", False) is True
    assert getattr(dual_setup_fail.invocation, "_closed", False) is False
    assert _handle_count() == before

    # Cancellation raised after invocation acquisition still unwinds both in order.
    dual_cancel = supervisor.DualJobOwner(
        observer_commit_limit=CAP,
        invocation_commit_limit=CAP,
        owner_reserve=RESERVE,
    )
    handle_names: dict[int, str] = {}
    close_order: list[str] = []
    original_close = jobs._close_handle

    def track_close(handle: int, what: str) -> None:
        original_close(handle, what)
        if what == "job" and handle in handle_names:
            close_order.append(handle_names[handle])

    def cancel_after_invocation_enter(owner_self: jobs.JobOwner) -> jobs.JobOwner:
        entered = original_enter(owner_self)
        if owner_self is dual_cancel.invocation:
            job_handle = owner_self._job
            assert job_handle is not None
            handle_names[job_handle] = "invocation"
            observer_handle = dual_cancel.observer._job
            assert observer_handle is not None
            handle_names[observer_handle] = "observer"
            raise _Cancel("fixture cancel after invocation enter")
        return entered

    with monkeypatch.context() as patch:
        patch.setattr(jobs.JobOwner, "__enter__", cancel_after_invocation_enter)
        patch.setattr(jobs, "_close_handle", track_close)
        with pytest.raises(_Cancel, match="fixture cancel after invocation enter"):
            dual_cancel.__enter__()
    assert close_order == ["invocation", "observer"]
    assert getattr(dual_cancel.observer, "_closed", False) is True
    assert getattr(dual_cancel.invocation, "_closed", False) is True
    with pytest.raises(RuntimeError):
        dual_cancel.__enter__()
    assert _handle_count() == before
    assert _fixture_threads() == []

    # Partial observer cleanup failure is chained with the primary enter failure.
    dual_partial_cleanup = supervisor.DualJobOwner(
        observer_commit_limit=CAP,
        invocation_commit_limit=CAP,
        owner_reserve=RESERVE,
    )
    original_cleanup_close = jobs._close_handle

    def fail_job_close(handle: int, what: str) -> None:
        original_cleanup_close(handle, what)
        if what == "job":
            raise OSError("fixture partial cleanup failure")

    def fail_invocation_enter_value(owner_self: jobs.JobOwner) -> jobs.JobOwner:
        if owner_self is dual_partial_cleanup.invocation:
            raise ValueError("fixture invocation enter value failure")
        return original_enter(owner_self)

    with monkeypatch.context() as patch:
        patch.setattr(jobs.JobOwner, "__enter__", fail_invocation_enter_value)
        patch.setattr(jobs, "_close_handle", fail_job_close)
        with pytest.raises(OSError, match="dual job cleanup failed") as excinfo:
            dual_partial_cleanup.__enter__()
    assert isinstance(excinfo.value.__cause__, ValueError)
    assert getattr(dual_partial_cleanup.observer, "_closed", False) is True
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_dual_owner_exceptional_close_and_cleanup_fault_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = _handle_count()

    # Ordinary body exception is preserved; both owners unwind.
    body_error = ValueError("fixture body failure")
    with pytest.raises(ValueError) as excinfo:
        with supervisor.DualJobOwner(
            observer_commit_limit=CAP,
            invocation_commit_limit=CAP,
            owner_reserve=RESERVE,
        ):
            raise body_error
    assert excinfo.value is body_error
    assert _handle_count() == before

    # Fatal body exception (MemoryError and BaseException) preserved.
    for fatal_body in (MemoryError("fixture body memory"), _Cancel("fixture body cancel")):
        with pytest.raises(type(fatal_body)) as excinfo:
            with supervisor.DualJobOwner(
                observer_commit_limit=CAP,
                invocation_commit_limit=CAP,
                owner_reserve=RESERVE,
            ):
                raise fatal_body
        assert excinfo.value is fatal_body
    assert _handle_count() == before

    original_close = jobs._close_handle

    def run_with_fault(
        *,
        invocation_fault: BaseException | None,
        observer_fault: BaseException | None,
        body_exc: BaseException | None,
    ) -> tuple[list[str], BaseException | None]:
        close_order: list[str] = []
        handles: dict[int, str] = {}

        def faulting_close(handle: int, what: str) -> None:
            original_close(handle, what)
            if what != "job" or handle not in handles:
                return
            name = handles[handle]
            close_order.append(name)
            fault = invocation_fault if name == "invocation" else observer_fault
            if fault is not None:
                raise fault

        dual = supervisor.DualJobOwner(
            observer_commit_limit=CAP,
            invocation_commit_limit=CAP,
            owner_reserve=RESERVE,
        )
        caught: BaseException | None = None
        with monkeypatch.context() as patch:
            patch.setattr(jobs, "_close_handle", faulting_close)
            try:
                with dual:
                    invocation_handle = dual.invocation._job
                    observer_handle = dual.observer._job
                    assert invocation_handle is not None and observer_handle is not None
                    handles[invocation_handle] = "invocation"
                    handles[observer_handle] = "observer"
                    if body_exc is not None:
                        raise body_exc
            except BaseException as exc:
                caught = exc
        return close_order, caught

    # Nonfatal cleanup error without a body exception becomes OSError.
    order, caught = run_with_fault(
        invocation_fault=OSError("fixture close failure"),
        observer_fault=None,
        body_exc=None,
    )
    assert order == ["invocation", "observer"]
    assert isinstance(caught, OSError)
    assert "dual job cleanup failed" in str(caught)
    assert "invocation cleanup failed: OSError" in str(caught)
    assert "fixture close failure" not in str(caught)
    assert _handle_count() == before

    # Nonfatal cleanup error with a nonfatal body exception chains the body exception.
    body_error = ValueError("fixture body value")
    order, caught = run_with_fault(
        invocation_fault=OSError("fixture close failure"),
        observer_fault=None,
        body_exc=body_error,
    )
    assert order == ["invocation", "observer"]
    assert isinstance(caught, OSError)
    assert caught.__cause__ is body_error
    assert _handle_count() == before

    # Nonfatal cleanup error with a fatal body exception preserves the body identity
    # and records a bounded note.
    fatal_body = MemoryError("fixture fatal body")
    order, caught = run_with_fault(
        invocation_fault=OSError("fixture close failure"),
        observer_fault=None,
        body_exc=fatal_body,
    )
    assert order == ["invocation", "observer"]
    assert caught is fatal_body
    assert any("cleanup failed" in note for note in fatal_body.__notes__)
    assert _handle_count() == before

    # Fatal cleanup error without body raises that fatal cleanup exception.
    fatal_cleanup = MemoryError("fixture fatal cleanup")
    order, caught = run_with_fault(
        invocation_fault=fatal_cleanup,
        observer_fault=None,
        body_exc=None,
    )
    assert order == ["invocation", "observer"]
    assert caught is fatal_cleanup
    assert _handle_count() == before

    # Fatal cleanup error with nonfatal body chains the body exception.
    body_error2 = ValueError("fixture body value 2")
    order, caught = run_with_fault(
        invocation_fault=MemoryError("fixture fatal cleanup 2"),
        observer_fault=None,
        body_exc=body_error2,
    )
    assert order == ["invocation", "observer"]
    assert isinstance(caught, MemoryError)
    assert caught.__cause__ is body_error2
    assert _handle_count() == before

    # Fatal cleanup error and fatal body: body identity preserved with cleanup note.
    fatal_body2 = _Cancel("fixture fatal body 2")
    order, caught = run_with_fault(
        invocation_fault=MemoryError("fixture fatal cleanup 3"),
        observer_fault=None,
        body_exc=fatal_body2,
    )
    assert order == ["invocation", "observer"]
    assert caught is fatal_body2
    assert any("cleanup raised MemoryError" in note for note in fatal_body2.__notes__)
    assert _handle_count() == before

    # Both owners fail cleanup: both attempts occur in order and both errors surface.
    body_error3 = ValueError("fixture body value 3")
    order, caught = run_with_fault(
        invocation_fault=OSError("fixture invocation close failure"),
        observer_fault=OSError("fixture observer close failure"),
        body_exc=body_error3,
    )
    assert order == ["invocation", "observer"]
    assert isinstance(caught, OSError)
    assert caught.__cause__ is body_error3
    assert "invocation cleanup failed: OSError" in str(caught)
    assert "observer cleanup failed: OSError" in str(caught)
    assert "fixture invocation close failure" not in str(caught)
    assert "fixture observer close failure" not in str(caught)
    assert _handle_count() == before

    # Mixed fatal observer cleanup with ordinary invocation cleanup: both run, fatal wins.
    body_error4 = ValueError("fixture body value 4")
    order, caught = run_with_fault(
        invocation_fault=OSError("fixture invocation ordinary failure"),
        observer_fault=MemoryError("fixture observer fatal failure"),
        body_exc=body_error4,
    )
    assert order == ["invocation", "observer"]
    assert isinstance(caught, MemoryError)
    assert caught.__cause__ is body_error4
    assert any("cleanup failed" in note for note in caught.__notes__)
    assert _handle_count() == before
    assert _fixture_threads() == []


@pytest.mark.parametrize(
    "mode", ["ordinary", "fatal", "second_fatal", "observation"]
)
def test_r1_broken_cleanup_diagnostics_preserve_primary_and_unwind_both(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    before = _handle_count()
    primary = _BrokenMemory("retain me")
    order: list[str] = []
    ctx = supervisor.DualJobOwner(
        observer_commit_limit=2 ** 30,
        invocation_commit_limit=20 * 2 ** 30,
        owner_reserve=APPLICATION_MEMORY_CEILING - 21 * 2 ** 30,
    )
    original_exit = jobs.JobOwner.__exit__

    def leave(owner_self: jobs.JobOwner, *args: Any) -> bool:
        original_exit(owner_self, *args)
        order.append("invocation" if owner_self is ctx.invocation else "observer")
        if mode == "observation":
            return False
        if owner_self is ctx.invocation:
            if mode == "second_fatal":
                raise KeyboardInterrupt()
            if mode == "fatal":
                raise _BrokenFatal()
            raise _BrokenStr()
        if mode == "second_fatal":
            raise _BrokenFatal()
        return False

    def raise_primary(handle: int) -> int:
        raise primary

    def raise_broken_close(handle: int, what: str) -> None:
        raise _BrokenStr()

    caught: BaseException | None = None
    try:
        with monkeypatch.context() as patch:
            patch.setattr(jobs.JobOwner, "__exit__", leave)
            try:
                with ctx:
                    if mode == "observation":
                        with monkeypatch.context() as inner:
                            inner.setattr(jobs, "_open_process", lambda pid: 9)
                            inner.setattr(
                                jobs, "_process_id_from_handle", raise_primary
                            )
                            inner.setattr(jobs, "_close_handle", raise_broken_close)
                            ctx.owner_observation()
                    raise primary
            except BaseException as exc:
                caught = exc
    finally:
        if "observer" not in order:
            try:
                original_exit(ctx.observer, None, None, None)
            except BaseException:
                pass
        if "invocation" not in order:
            try:
                original_exit(ctx.invocation, None, None, None)
            except BaseException:
                pass

    assert order == ["invocation", "observer"], (mode, order)
    assert caught is primary, (mode, type(caught).__name__)
    notes = list(getattr(primary, "__notes__", []))
    assert notes, mode
    assert all(isinstance(note, str) and len(note) <= 128 for note in notes)
    assert all(
        any(
            label in note
            for label in (
                "MemoryError",
                "OSError",
                "KeyboardInterrupt",
                "SystemExit",
                "BaseException",
                "Exception",
            )
        )
        for note in notes
    )
    if mode == "ordinary":
        assert any("cleanup failed" in note and "OSError" in note for note in notes)
    if mode in ("fatal", "second_fatal"):
        assert any("cleanup raised KeyboardInterrupt" in note for note in notes)
        assert sum(
            "cleanup raised KeyboardInterrupt" in note for note in notes
        ) >= (2 if mode == "second_fatal" else 1)
    if mode == "observation":
        assert any("cleanup failed: OSError" in note for note in notes)
    assert _handle_count() == before
    assert _fixture_threads() == []


# ---------------------------------------------------------------------------
# Independent containment: hanging observer, observer abort, abrupt owner death
# ---------------------------------------------------------------------------


def test_hanging_observer_does_not_prevent_invocation_termination(
    tmp_path: Path,
) -> None:
    before = _handle_count()
    guard = _Handles()
    sleep_script = _write_script(tmp_path, "sleep_child.py", _SLEEP_CHILD)
    observer_out = tmp_path / "observer.json"
    invocation_out = tmp_path / "invocation.json"
    try:
        with supervisor.DualJobOwner(
            observer_commit_limit=CAP,
            invocation_commit_limit=CAP,
            owner_reserve=RESERVE,
        ) as dual:
            observer_identity = dual.observer.launch_suspended(
                str(sleep_script),
                (str(observer_out), "60"),
                deadline=time.monotonic() + 30.0,
            )
            dual.observer.resume()
            _wait_exists(observer_out, 15.0, "hanging observer marker")
            observer_info = _read_json(observer_out)
            observer_handles = (
                guard.open("observer launcher", observer_identity.pid),
                guard.open("observer interpreter", int(observer_info["pid"])),
            )

            invocation_identity = dual.invocation.launch_suspended(
                str(sleep_script),
                (str(invocation_out), "60"),
                deadline=time.monotonic() + 30.0,
            )
            dual.invocation.resume()
            _wait_exists(invocation_out, 15.0, "invocation marker")
            invocation_info = _read_json(invocation_out)
            invocation_handles = (
                guard.open("invocation launcher", invocation_identity.pid),
                guard.open("invocation interpreter", int(invocation_info["pid"])),
            )
            for handle, label in (
                *((h, f"observer {i}") for i, h in enumerate(observer_handles)),
                *((h, f"invocation {i}") for i, h in enumerate(invocation_handles)),
            ):
                _assert_alive(handle, label)
            observer_sample = dual.observer.sample()
            invocation_sample = dual.invocation.sample()
            assert observer_sample.status == "ok", observer_sample
            assert invocation_sample.status == "ok", invocation_sample
            _measure(
                "hanging_observer",
                observer_members=observer_sample.active_member_count,
                invocation_members=invocation_sample.active_member_count,
                observer_peak_commit=observer_sample.peak_job_commit_bytes,
                invocation_peak_commit=invocation_sample.peak_job_commit_bytes,
            )

            started = time.monotonic()
            exit_code = dual.invocation.abort()
            assert isinstance(exit_code, int)
            clock_abort = time.monotonic() - started
            _assert_signaled(invocation_handles[0], "invocation launcher", 5.0)
            _assert_signaled(invocation_handles[1], "invocation interpreter", 5.0)
            elapsed = time.monotonic() - started
            assert elapsed <= 5.0
            for handle in observer_handles:
                _assert_alive(handle, "hanging observer remains alive")
            observer_after = dual.observer.sample()
            assert observer_after.status == "ok", observer_after
            assert observer_after.active_member_count >= 2
            _measure(
                "hanging_observer_termination_lag",
                abort_call_s=round(clock_abort, 4),
                observed_signaled_s=round(elapsed, 4),
            )
        _assert_signaled(observer_handles[0], "observer launcher after close", 5.0)
        _assert_signaled(observer_handles[1], "observer interpreter after close", 5.0)
    finally:
        guard.close_all()
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_stopping_observer_alone_does_not_kill_invocation(tmp_path: Path) -> None:
    before = _handle_count()
    guard = _Handles()
    nested_parent = _write_script(tmp_path, "nested_parent.py", _NESTED_PARENT)
    nested_child = _write_script(tmp_path, "nested_child.py", _NESTED_CHILD)
    observer_out = tmp_path / "observer.json"
    invocation_pids = tmp_path / "invocation_pids.json"
    try:
        with supervisor.DualJobOwner(
            observer_commit_limit=CAP,
            invocation_commit_limit=CAP,
            owner_reserve=RESERVE,
        ) as dual:
            observer_identity = dual.observer.launch_suspended(
                str(_write_script(tmp_path, "observer_sleep.py", _SLEEP_CHILD)),
                (str(observer_out), "60"),
                deadline=time.monotonic() + 30.0,
            )
            dual.observer.resume()
            _wait_exists(observer_out, 15.0, "observer marker")
            observer_info = _read_json(observer_out)
            observer_handles = (
                guard.open("observer launcher", observer_identity.pid),
                guard.open("observer interpreter", int(observer_info["pid"])),
            )

            invocation_identity = dual.invocation.launch_suspended(
                str(nested_parent),
                (
                    str(invocation_pids),
                    str(nested_child),
                    str(tmp_path / "invocation_child_pids.json"),
                ),
                deadline=time.monotonic() + 30.0,
            )
            dual.invocation.resume()
            _wait_exists(invocation_pids, 20.0, "invocation nested pids")
            invocation_pid_data = _read_json(invocation_pids)
            invocation_sample = dual.invocation.sample()
            assert invocation_sample.status == "ok", invocation_sample
            assert invocation_sample.active_member_count == invocation_sample.listed_member_count >= 4
            member_by_pid = {member.pid: member for member in invocation_sample.members}
            reported_pids = {
                int(value)
                for key, value in invocation_pid_data.items()
                if key != "worker_launcher"
            }
            assert int(invocation_pid_data["worker_launcher"]) == invocation_identity.pid
            assert reported_pids <= set(member_by_pid)
            invocation_handles: list[int] = []
            for pid, member in sorted(member_by_pid.items()):
                assert member.status == "ok"
                handle = guard.open(f"invocation member {pid}", pid)
                assert _handle_pid(handle) == pid
                assert _handle_creation_time(handle) == member.creation_time
                invocation_handles.append(handle)
            observer_sample = dual.observer.sample()
            assert observer_sample.status == "ok", observer_sample
            _measure(
                "observer_alone",
                observer_members=observer_sample.active_member_count,
                invocation_members=invocation_sample.active_member_count,
                observer_peak_commit=observer_sample.peak_job_commit_bytes,
                invocation_peak_commit=invocation_sample.peak_job_commit_bytes,
            )

            started = time.monotonic()
            dual.observer.abort()
            _assert_signaled(observer_handles[0], "observer launcher", 5.0)
            _assert_signaled(observer_handles[1], "observer interpreter", 5.0)
            assert time.monotonic() - started <= 5.0
            for handle in invocation_handles:
                _assert_alive(handle, "invocation member after observer abort")
            invocation_after = dual.invocation.sample()
            assert invocation_after.status == "ok", invocation_after
            assert invocation_after.active_member_count == invocation_sample.active_member_count
        for handle in invocation_handles:
            _assert_signaled(handle, "invocation member after close", 8.0)
        _assert_signaled(observer_handles[0], "observer launcher after close", 5.0)
        _assert_signaled(observer_handles[1], "observer interpreter after close", 5.0)
    finally:
        guard.close_all()
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_abrupt_owner_death_suspended_invocation_observer_live(tmp_path: Path) -> None:
    before = _handle_count()
    guard = _Handles()
    sleep_script = _write_script(tmp_path, "sleep_child.py", _SLEEP_CHILD)
    owner_source = _OWNER_SUSPENDED.replace("SRC_ROOT_LITERAL", repr(str(SRC_ROOT)))
    owner_script = _write_script(tmp_path, "owner_suspended.py", owner_source)
    start = tmp_path / "start.json"
    handshake = tmp_path / "handshake.json"
    sentinel = tmp_path / "sentinel.txt"
    observer_out = tmp_path / "observer_out.json"
    invocation_out = tmp_path / "observer_out.json.invocation"
    process = subprocess.Popen(
        [
            str(Path(sys.executable).resolve()),
            "-I",
            "-B",
            str(owner_script),
            str(start),
            str(handshake),
            str(sentinel),
            str(sleep_script),
            str(observer_out),
            str(sleep_script),
            str(CAP),
            str(RESERVE),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_exists(start, 20.0, "owner start handshake")
        start_data = _read_json(start)
        owner_launcher_pid = int(start_data["launcher"])
        owner_interpreter_pid = int(start_data["interpreter"])
        assert owner_launcher_pid == int(process.pid)
        assert owner_launcher_pid != owner_interpreter_pid
        owner_launcher = guard.open("owner launcher", owner_launcher_pid)
        owner_interpreter = guard.open("owner interpreter", owner_interpreter_pid)
        _assert_alive(owner_launcher, "owner launcher")
        _assert_alive(owner_interpreter, "owner interpreter")

        _wait_exists(handshake, 30.0, "suspended dual handshake")
        data = _read_json(handshake)
        assert data["owner_interpreter"] == owner_interpreter_pid
        assert data["owner_launcher"] == owner_launcher_pid
        own = data["owner_observation"]
        assert own["pid"] == owner_interpreter_pid
        assert own["creation_time"] == _handle_creation_time(owner_interpreter)
        assert own["status"] == "ok" and own["diagnostic"] is None
        assert own["working_set_bytes"] > 0 and own["private_bytes"] > 0

        observer_identity = data["observer_identity"]
        assert int(observer_identity["pid"]) == data["observer_info"]["ppid"]
        observer_interpreter_pid = int(data["observer_info"]["pid"])
        observer_launcher = guard.open(
            "observer launcher", int(observer_identity["pid"])
        )
        observer_interpreter = guard.open(
            "observer interpreter", observer_interpreter_pid
        )
        assert _handle_creation_time(observer_launcher) == int(
            observer_identity["creation_time"]
        )
        observer_sample = data["observer_sample"]
        assert observer_sample["status"] == "ok", observer_sample
        assert observer_sample["dropped"] == 0
        assert observer_sample["active"] == observer_sample["listed"] >= 2
        assert observer_sample["limit"] == CAP
        assert jobs._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE <= observer_sample["flags"]
        assert not (
            observer_sample["flags"]
            & (
                jobs._JOB_OBJECT_LIMIT_BREAKAWAY_OK
                | jobs._JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK
            )
        )
        observer_members = {
            int(item[0]): item for item in observer_sample["members"]
        }
        assert set(observer_members) == {
            int(observer_identity["pid"]),
            observer_interpreter_pid,
        }
        for pid, member in observer_members.items():
            assert member[1] == _handle_creation_time(
                observer_launcher if pid == int(observer_identity["pid"]) else observer_interpreter
            )
            assert member[2] == "ok"

        invocation_identity = data["invocation_identity"]
        suspended_pid = int(invocation_identity["pid"])
        assert suspended_pid not in (
            owner_launcher_pid,
            owner_interpreter_pid,
            int(observer_identity["pid"]),
            observer_interpreter_pid,
        )
        assert data["checked_pid"] == suspended_pid
        invocation_sample = data["invocation_sample"]
        assert invocation_sample["status"] == "ok", invocation_sample
        assert invocation_sample["dropped"] == 0
        assert invocation_sample["active"] == invocation_sample["listed"] == 1
        assert invocation_sample["limit"] == CAP
        assert invocation_sample["members"] == [
            [
                suspended_pid,
                int(invocation_identity["creation_time"]),
                "ok",
                invocation_sample["members"][0][3],
                invocation_sample["members"][0][4],
            ]
        ]
        suspended = guard.open("suspended invocation launcher", suspended_pid)
        assert _handle_creation_time(suspended) == int(
            invocation_identity["creation_time"]
        )
        for handle, label in (
            (owner_launcher, "owner launcher"),
            (owner_interpreter, "owner interpreter"),
            (observer_launcher, "observer launcher"),
            (observer_interpreter, "observer interpreter"),
            (suspended, "suspended invocation launcher"),
        ):
            _assert_alive(handle, label)
        assert not sentinel.exists()
        assert not invocation_out.exists()
        _measure(
            "abrupt_death_suspended",
            owner_process_members=2,
            observer_members=observer_sample["active"],
            invocation_members=invocation_sample["active"],
            observer_peak_commit=observer_sample["peak_commit"],
            invocation_peak_commit=invocation_sample["peak_commit"],
            owner_working_set_bytes=own["working_set_bytes"],
            owner_private_bytes=own["private_bytes"],
        )

        assert _K.TerminateProcess(owner_interpreter, 1)
        started = time.monotonic()
        _assert_signaled(owner_interpreter, "owner interpreter after abrupt death", 5.0)
        _assert_signaled(owner_launcher, "owner launcher after abrupt death", 5.0)
        _assert_signaled(suspended, "suspended invocation launcher after owner death", 8.0)
        _assert_signaled(observer_launcher, "observer launcher after owner death", 8.0)
        _assert_signaled(observer_interpreter, "observer interpreter after owner death", 8.0)
        elapsed = time.monotonic() - started
        assert elapsed <= 8.0, f"abrupt owner death cleanup took {elapsed}"
        assert not sentinel.exists()
        assert not invocation_out.exists()
        _measure(
            "abrupt_death_suspended_lag",
            observed_cleanup_s=round(elapsed, 4),
        )
    finally:
        guard.close_all()
        _stop_owner_process(process)
    assert _handle_count() == before
    assert _fixture_threads() == []


def test_abrupt_owner_death_running_nested_worker_live_observer(
    tmp_path: Path,
) -> None:
    before = _handle_count()
    guard = _Handles()
    nested_parent = _write_script(tmp_path, "nested_parent.py", _NESTED_PARENT)
    nested_child = _write_script(tmp_path, "nested_child.py", _NESTED_CHILD)
    owner_source = _OWNER_RUNNING.replace("SRC_ROOT_LITERAL", repr(str(SRC_ROOT)))
    owner_script = _write_script(tmp_path, "owner_running.py", owner_source)
    start = tmp_path / "start.json"
    handshake = tmp_path / "handshake.json"
    sentinel = tmp_path / "sentinel.txt"
    observer_pids = tmp_path / "observer_pids.json"
    invocation_pids = tmp_path / "invocation_pids.json"
    process = subprocess.Popen(
        [
            str(Path(sys.executable).resolve()),
            "-I",
            "-B",
            str(owner_script),
            str(start),
            str(handshake),
            str(sentinel),
            str(nested_parent),
            str(nested_child),
            str(observer_pids),
            str(invocation_pids),
            str(CAP),
            str(RESERVE),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_exists(start, 20.0, "owner start handshake")
        start_data = _read_json(start)
        owner_launcher_pid = int(start_data["launcher"])
        owner_interpreter_pid = int(start_data["interpreter"])
        assert owner_launcher_pid == int(process.pid)
        assert owner_launcher_pid != owner_interpreter_pid
        owner_launcher = guard.open("owner launcher", owner_launcher_pid)
        owner_interpreter = guard.open("owner interpreter", owner_interpreter_pid)
        _assert_alive(owner_launcher, "owner launcher")
        _assert_alive(owner_interpreter, "owner interpreter")

        _wait_exists(handshake, 45.0, "running dual handshake")
        data = _read_json(handshake)
        assert data["owner_interpreter"] == owner_interpreter_pid
        assert data["owner_launcher"] == owner_launcher_pid
        own = data["owner_observation"]
        assert own["pid"] == owner_interpreter_pid
        assert own["creation_time"] == _handle_creation_time(owner_interpreter)
        assert own["status"] == "ok" and own["diagnostic"] is None
        assert own["working_set_bytes"] > 0 and own["private_bytes"] > 0

        _measure(
            "abrupt_death_running_owner",
            owner_process_members=2,
            owner_working_set_bytes=own["working_set_bytes"],
            owner_private_bytes=own["private_bytes"],
        )
        tree_handles: list[tuple[str, int]] = []
        total_members = 0
        for role in ("observer", "invocation"):
            identity = data[f"{role}_identity"]
            pid_data = data[f"{role}_pids"]
            sample = data[f"{role}_sample"]
            assert sample["status"] == "ok", sample
            assert sample["dropped"] == 0
            assert sample["active"] == sample["listed"] == len(sample["members"])
            assert sample["active"] >= 4, (role, sample)
            assert sample["limit"] == CAP
            assert jobs._JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE <= sample["flags"]
            assert not (
                sample["flags"]
                & (
                    jobs._JOB_OBJECT_LIMIT_BREAKAWAY_OK
                    | jobs._JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK
                )
            )
            members = {int(item[0]): item for item in sample["members"]}
            assert int(identity["pid"]) == int(pid_data["worker_launcher"])
            reported = {int(value) for value in pid_data.values()}
            assert reported <= set(members), (role, reported - set(members))
            assert len(reported) >= 4, (role, reported)
            for pid, member in sorted(members.items()):
                assert member[2] == "ok", (role, pid, member)
                assert member[3] is not None and member[3] > 0
                assert member[4] is not None and member[4] > 0
                handle = guard.open(f"{role} member {pid}", pid)
                assert _handle_pid(handle) == pid
                assert _handle_creation_time(handle) == int(member[1])
                if pid == int(identity["pid"]):
                    assert _handle_creation_time(handle) == int(identity["creation_time"])
                _assert_alive(handle, f"{role} member {pid}")
                tree_handles.append((f"{role} member {pid}", handle))
            total_members += int(sample["active"])
            _measure(
                f"abrupt_death_running_{role}",
                members=sample["active"],
                peak_commit=sample["peak_commit"],
                reported_pids=len(reported),
            )
        _measure("abrupt_death_running_total", members=total_members)
        assert not sentinel.exists()
        _assert_alive(owner_launcher, "owner launcher before death")
        _assert_alive(owner_interpreter, "owner interpreter before death")

        assert _K.TerminateProcess(owner_interpreter, 1)
        started = time.monotonic()
        _assert_signaled(owner_interpreter, "owner interpreter after abrupt death", 5.0)
        _assert_signaled(owner_launcher, "owner launcher after abrupt death", 5.0)
        for label, handle in tree_handles:
            _assert_signaled(handle, f"{label} after owner death", 8.0)
        elapsed = time.monotonic() - started
        assert elapsed <= 8.0, f"abrupt nested owner death cleanup took {elapsed}"
        assert not sentinel.exists()
        _measure(
            "abrupt_death_running_lag",
            observed_cleanup_s=round(elapsed, 4),
        )
    finally:
        guard.close_all()
        _stop_owner_process(process)
    assert _handle_count() == before
    assert _fixture_threads() == []
