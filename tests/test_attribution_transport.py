"""PRISM-TASK-0026 tests: bounded Windows transport for fixed attribution workers.

Synthetic local packets and disposable test children only. No real/archived frames,
simulator, detector model, intervention, acquisition or scientific evidence is read or
created. Fixed worker calls use synthetic canonical predictions and synthetic RGB.
"""

from __future__ import annotations

import ast
import ctypes
import ctypes.wintypes
import gc
import hashlib
import json
import math
import msvcrt
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from prism import attribution_transport as transport
from prism.observation import Observation

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
REFERENCE_PACKET = Observation.from_rgb(np.zeros((320, 320, 3), dtype=np.uint8)).to_bytes()


def _canonical(prediction: dict[str, Any]) -> bytes:
    return json.dumps(
        prediction, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


ACTION_GO_PACKET = _canonical({"boxes": [], "labels": [], "scores": []})
ACTION_HOLD_PACKET = _canonical(
    {"boxes": [[130.0, 130.0, 190.0, 190.0]], "labels": [37], "scores": [0.5]}
)


def _write_script(directory: Path, name: str, source: str) -> Path:
    path = directory / name
    path.write_text(source, encoding="utf-8")
    return path


def _run_private(
    script: Path,
    *,
    payload: bytes = b"",
    timeout_s: float = 10.0,
    extra_args: tuple[str, ...] = (),
    stdout_cap: int = 65_536,
    stderr_cap: int = 65_536,
    environment: dict[str, str] | None = None,
    cwd: str | None = None,
) -> transport.Exchange:
    executable = str(Path(sys.executable).resolve())
    arguments = ("-I", "-B", str(script), *extra_args)
    return transport._run_process(
        executable,
        arguments,
        payload,
        deadline=time.monotonic() + timeout_s,
        stdout_cap=stdout_cap,
        stderr_cap=stderr_cap,
        environment=transport._worker_environment() if environment is None else environment,
        cwd=str(transport._NEUTRAL_CWD) if cwd is None else cwd,
    )


def _read_pids(path: Path) -> dict[str, int]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert type(value) is dict and set(value) == {"launcher", "interpreter", "grandchild"}
    assert all(type(item) is int and item > 0 for item in value.values())
    assert len(set(value.values())) == 3
    return value


def _assert_pids_gone(pids: dict[str, int] | list[int], timeout_s: float = 5.0) -> None:
    values = list(pids.values()) if isinstance(pids, dict) else list(pids)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [
        ctypes.wintypes.DWORD,
        ctypes.wintypes.BOOL,
        ctypes.wintypes.DWORD,
    ]
    kernel32.OpenProcess.restype = ctypes.wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [ctypes.wintypes.HANDLE, ctypes.wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = ctypes.wintypes.DWORD
    kernel32.CloseHandle.argtypes = [ctypes.wintypes.HANDLE]
    kernel32.CloseHandle.restype = ctypes.wintypes.BOOL
    deadline = time.monotonic() + timeout_s
    for pid in values:
        while True:
            handle = kernel32.OpenProcess(0x00100000, False, pid)
            if not handle:
                error = ctypes.get_last_error()
                if error == 87:  # ERROR_INVALID_PARAMETER: no such process
                    break
                if time.monotonic() >= deadline:
                    pytest.fail(f"could not verify process {pid} gone: winerror {error}")
                time.sleep(0.02)
                continue
            try:
                remaining = max(0.0, deadline - time.monotonic())
                waited = kernel32.WaitForSingleObject(handle, int(remaining * 1000.0))
            finally:
                kernel32.CloseHandle(handle)
            if waited == 0:
                break
            if time.monotonic() >= deadline:
                pytest.fail(f"process {pid} still running after {timeout_s}s")
            time.sleep(0.02)


def _handle_count() -> int:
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


def _attribution_threads() -> list[threading.Thread]:
    return [item for item in threading.enumerate() if item.name.startswith("prism-attribution-")]


class _OffsetClock:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._real = time.monotonic
        self.offset = 0.0
        monkeypatch.setattr(time, "monotonic", self.now)

    def now(self) -> float:
        return self._real() + self.offset

    def advance(self, seconds: float) -> None:
        self.offset += seconds


class _FaultK32:
    def __init__(
        self,
        real: Any,
        attribute: str,
        exception_type: type[BaseException],
        message: str,
        pid_path: Path | None = None,
    ) -> None:
        self._real = real
        self._attribute = attribute
        self._exception_type = exception_type
        self._message = message
        self._pid_path = pid_path

    def __getattr__(self, name: str) -> Any:
        if name == self._attribute:
            return self._fault
        return getattr(self._real, name)

    def _fault(self, *args: Any, **kwargs: Any) -> Any:
        if self._pid_path is not None:
            deadline = time.monotonic() + 2.0
            while not self._pid_path.exists() and time.monotonic() < deadline:
                time.sleep(0.005)
        raise self._exception_type(self._message)


_THREAD_FAULT_CHILD = """import json, os, sys, time
pid_path = sys.argv[1]
tmp = pid_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump({"pid": os.getpid()}, handle)
os.replace(tmp, pid_path)
sys.stdin.buffer.read()
time.sleep(30)
"""


# ---------------------------------------------------------------------------
# Contract constants, argument validation, expiry, fixed launch identity
# ---------------------------------------------------------------------------


def test_transport_source_import_boundary() -> None:
    source = (SRC_ROOT / "prism" / "attribution_transport.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    allowed = {
        "__future__",
        "ctypes",
        "dataclasses",
        "math",
        "os",
        "pathlib",
        "subprocess",
        "sys",
        "tempfile",
        "threading",
        "time",
        "typing",
        "prism.observation",
    }
    assert imported <= allowed
    assert not any(
        item.startswith(("prism.detector", "prism.controller", "prism.pilot", "prism.scenario", "prism.world", "prism.discovery", "research"))
        for item in imported
    )


def test_contract_constants_and_exchange_record_shape() -> None:
    assert transport.MAX_EXCHANGE_S == 60.0
    assert transport.MAX_CLEANUP_S == 5.0
    assert transport._ACTION_INPUT_MAX == 1_048_576
    assert transport._STDOUT_CAPS == {"reference": 2_000_000, "action": 4_000_000}
    assert transport._STDERR_CAP == 65_536
    assert transport.__all__ == ("Exchange", "exchange")
    assert transport.Exchange.__slots__
    result = transport.Exchange(
        status="ok",
        stdout=b"out",
        stderr=b"err",
        stdout_overflow=False,
        stderr_overflow=False,
        input_bytes_sent=3,
        exit_code=0,
        elapsed=0.5,
        diagnostic=None,
    )
    with pytest.raises((AttributeError, TypeError)):
        result.status = "timeout"  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        result.stdout = b"changed"  # type: ignore[misc]


def test_venv_identity_validation_and_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert transport._resolve_interpreter() == Path(sys.executable).resolve()
    assert transport._resolve_worker("reference") == (SRC_ROOT / "prism" / "_reference_worker.py").resolve()
    assert transport._resolve_worker("action") == (SRC_ROOT / "prism" / "_action_worker.py").resolve()

    venv = tmp_path / "fakevenv"
    scripts = venv / "Scripts"
    scripts.mkdir(parents=True)
    executable = scripts / "python.exe"
    executable.write_bytes(b"")
    (venv / "pyvenv.cfg").write_text("home = nowhere\n", encoding="utf-8")
    base = tmp_path / "base"
    base.mkdir()
    assert transport._venv_launcher(str(executable), str(venv), str(base)) == executable.resolve()

    with pytest.raises(OSError):
        transport._venv_launcher(str(executable), str(venv), str(venv))
    (venv / "pyvenv.cfg").unlink()
    with pytest.raises(OSError):
        transport._venv_launcher(str(executable), str(venv), str(base))
    (venv / "pyvenv.cfg").write_text("home = nowhere\n", encoding="utf-8")
    other = scripts / "other.exe"
    other.write_bytes(b"")
    with pytest.raises(OSError):
        transport._venv_launcher(str(other), str(venv), str(base))
    with pytest.raises(OSError):
        transport._venv_launcher(str(scripts / "missing.exe"), str(venv), str(base))

    called: list[object] = []

    def fail_identity() -> Path:
        called.append(True)
        raise OSError("fixture venv identity failure")

    monkeypatch.setattr(transport, "_resolve_interpreter", fail_identity)
    with pytest.raises(OSError, match="fixture venv identity failure"):
        transport.exchange("action", ACTION_GO_PACKET, deadline=time.monotonic() + 30.0)
    assert called


def test_exchange_rejects_malformed_arguments_and_expired_deadline_before_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launches: list[object] = []

    def must_not_launch(*args: object, **kwargs: object) -> transport.Exchange:
        launches.append((args, kwargs))
        raise AssertionError("transport launched")

    monkeypatch.setattr(transport, "_run_process", must_not_launch)
    future = time.monotonic() + 30.0
    for bad_kind in (1, None, b"action", "Reference", "unknown", "action "):
        with pytest.raises((TypeError, ValueError)):
            transport.exchange(bad_kind, ACTION_GO_PACKET, deadline=future)  # type: ignore[arg-type]
    for bad_payload in (bytearray(ACTION_GO_PACKET), memoryview(ACTION_GO_PACKET), "{}", None):
        with pytest.raises(TypeError):
            transport.exchange("action", bad_payload, deadline=future)  # type: ignore[arg-type]
    for bad_deadline in (True, "30", None, float("nan"), float("inf"), float("-inf"), 10**400):
        with pytest.raises((TypeError, ValueError)):
            transport.exchange("action", ACTION_GO_PACKET, deadline=bad_deadline)  # type: ignore[arg-type]
    for bad_reference in (
        b"",
        REFERENCE_PACKET[:-1],
        REFERENCE_PACKET + b"\x00",
        b"PRISM-RGB2\n" + REFERENCE_PACKET[11:],
        b"PRISM-RGB1\r" + REFERENCE_PACKET[11:],
    ):
        with pytest.raises(ValueError):
            transport.exchange("reference", bad_reference, deadline=future)
    with pytest.raises(ValueError):
        transport.exchange("reference", b"x" * 307211, deadline=future)
    for bad_action in (b"", b"x" * 1_048_577):
        with pytest.raises(ValueError):
            transport.exchange("action", bad_action, deadline=future)

    for kind, payload in (("reference", REFERENCE_PACKET), ("action", ACTION_GO_PACKET)):
        for expired_deadline in (time.monotonic() - 0.5, time.monotonic()):
            result = transport.exchange(kind, payload, deadline=expired_deadline)
            assert result.status == "timeout"
            assert result.stdout == b"" and result.stderr == b""
            assert result.stdout_overflow is False and result.stderr_overflow is False
            assert result.input_bytes_sent == 0
            assert result.exit_code is None
            assert result.diagnostic == "deadline expired before launch"
            assert result.elapsed >= 0.0 and math.isfinite(result.elapsed)
    assert launches == []


def test_exchange_fixed_arguments_limits_and_boundaries_reach_private_primitive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def capture(
        executable: str,
        arguments: tuple[str, ...],
        payload: bytes,
        **kwargs: Any,
    ) -> transport.Exchange:
        calls.append(
            {
                "executable": executable,
                "arguments": arguments,
                "payload": payload,
                **kwargs,
            }
        )
        return transport.Exchange(
            status="ok",
            stdout=b"",
            stderr=b"",
            stdout_overflow=False,
            stderr_overflow=False,
            input_bytes_sent=len(payload),
            exit_code=0,
            elapsed=0.0,
            diagnostic=None,
        )

    monkeypatch.setattr(transport, "_run_process", capture)
    action_small = b"x"
    action_max = b"y" * 1_048_576
    future = time.monotonic() + 30.0
    for payload in (action_small, action_max):
        before = time.monotonic()
        result = transport.exchange("action", payload, deadline=future)
        assert result.status == "ok"
        assert result.input_bytes_sent == len(payload)
        assert calls[-1]["payload"] == payload
        assert calls[-1]["executable"] == str(Path(sys.executable).resolve())
        assert calls[-1]["arguments"] == (
            "-I",
            "-B",
            str((SRC_ROOT / "prism" / "_action_worker.py").resolve()),
        )
        assert calls[-1]["stdout_cap"] == 4_000_000
        assert calls[-1]["stderr_cap"] == 65_536
        assert calls[-1]["environment"] == transport._worker_environment()
        assert calls[-1]["cwd"] == str(transport._NEUTRAL_CWD)
        assert calls[-1]["deadline"] <= future
        assert calls[-1]["deadline"] <= before + 60.0
    assert transport.exchange("reference", REFERENCE_PACKET, deadline=future).status == "ok"
    assert calls[-1]["payload"] == REFERENCE_PACKET
    assert calls[-1]["arguments"] == (
        "-I",
        "-B",
        str((SRC_ROOT / "prism" / "_reference_worker.py").resolve()),
    )
    assert calls[-1]["stdout_cap"] == 2_000_000
    assert calls[-1]["stderr_cap"] == 65_536


# ---------------------------------------------------------------------------
# Actual fixed workers: raw transport only, synthetic packets
# ---------------------------------------------------------------------------


def test_success_cleanup_receives_no_already_closed_thread_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleanup_args: dict[str, Any] = {}
    original = transport._cleanup_process

    def spy(**kwargs: Any) -> str | None:
        cleanup_args.update(kwargs)
        return original(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(transport, "_cleanup_process", spy)
        result = transport.exchange("action", ACTION_GO_PACKET, deadline=time.monotonic() + 30.0)
    assert result.status == "ok", result.diagnostic
    assert cleanup_args["thread_handle"] is None
    assert cleanup_args["handles"]["stdin_r"] is None
    assert cleanup_args["handles"]["stdout_w"] is None
    assert cleanup_args["handles"]["stderr_w"] is None


def test_exchange_reference_worker_preserves_packet_and_returns_raw_bytes() -> None:
    before = time.monotonic()
    result = transport.exchange("reference", REFERENCE_PACKET, deadline=before + 30.0)
    assert result.status == "ok", result.diagnostic
    assert result.exit_code == 0
    assert result.stdout_overflow is False and result.stderr_overflow is False
    assert result.input_bytes_sent == len(REFERENCE_PACKET) == 307211
    assert result.stderr == b""
    assert result.stdout.endswith(b"\n") and result.stdout.count(b"\n") == 1
    parsed = json.loads(result.stdout.decode("utf-8"))
    assert parsed["schema"] == "prism-blind-reference-v1"
    assert parsed["observation_sha256"] == hashlib.sha256(REFERENCE_PACKET).hexdigest()
    assert parsed["state"] == "unsupported"
    assert parsed["box"] is None
    assert result.diagnostic is None
    assert math.isfinite(result.elapsed) and result.elapsed > 0.0


def test_exchange_action_worker_synthetic_canonical_predictions_raw_only() -> None:
    go = transport.exchange("action", ACTION_GO_PACKET, deadline=time.monotonic() + 30.0)
    assert go.status == "ok", go.diagnostic
    assert go.exit_code == 0 and go.stderr == b""
    assert go.input_bytes_sent == len(ACTION_GO_PACKET)
    go_parsed = json.loads(go.stdout.decode("utf-8"))
    assert go_parsed["decision"] == "GO"
    assert go_parsed["native_top"] is None
    assert go_parsed["accepted_candidate_count"] == 0
    assert go_parsed["hold_candidate_count"] == 0
    assert go_parsed["candidates"] == []

    hold = transport.exchange("action", ACTION_HOLD_PACKET, deadline=time.monotonic() + 30.0)
    assert hold.status == "ok", hold.diagnostic
    assert hold.exit_code == 0 and hold.stderr == b""
    assert hold.input_bytes_sent == len(ACTION_HOLD_PACKET)
    hold_parsed = json.loads(hold.stdout.decode("utf-8"))
    assert hold_parsed["decision"] == "HOLD"
    assert hold_parsed["accepted_candidate_count"] == 1
    assert hold_parsed["hold_candidate_count"] == 1
    assert hold_parsed["candidates"][0]["box_xyxy_px"] == [130.0, 130.0, 190.0, 190.0]
    assert hold_parsed["candidates"][0]["label"] == 37
    assert hold_parsed["candidates"][0]["score"] == 0.5


def test_exchange_action_invalid_raw_packet_returns_nonzero_exit_not_validity() -> None:
    bad = b"not json"
    result = transport.exchange("action", bad, deadline=time.monotonic() + 30.0)
    assert result.status == "nonzero_exit"
    assert result.exit_code not in (None, 0)
    assert result.stdout == b""
    assert result.stderr.startswith(b"action worker error:")
    assert result.input_bytes_sent == len(bad)
    assert result.diagnostic == f"child exited with code {result.exit_code}"


def test_private_transport_returns_raw_success_without_json_validation(tmp_path: Path) -> None:
    script = _write_script(
        tmp_path,
        "raw.py",
        'import sys\nsys.stdout.buffer.write(b"not-json-at-all")\nsys.stdout.buffer.flush()\n',
    )
    result = _run_private(script)
    assert result.status == "ok"
    assert result.exit_code == 0
    assert result.stdout == b"not-json-at-all"
    assert result.stderr == b""


# ---------------------------------------------------------------------------
# Restricted launch: env, cwd, argv, flags, identity, origins, handle inheritance
# ---------------------------------------------------------------------------


def _inspect_source(leak_handles: list[int]) -> str:
    return f"""import ctypes
import ctypes.wintypes
import hashlib
import json
import os
import sys
import numpy
path_before = list(sys.path)
sys.path.insert(0, {str(SRC_ROOT)!r})
import prism.observation
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.GetFinalPathNameByHandleW.argtypes = [
    ctypes.wintypes.HANDLE,
    ctypes.wintypes.LPWSTR,
    ctypes.wintypes.DWORD,
    ctypes.wintypes.DWORD,
]
kernel32.GetFinalPathNameByHandleW.restype = ctypes.wintypes.DWORD
kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
kernel32.IsProcessInJob.argtypes = [
    ctypes.wintypes.HANDLE,
    ctypes.wintypes.HANDLE,
    ctypes.POINTER(ctypes.wintypes.BOOL),
]
kernel32.IsProcessInJob.restype = ctypes.wintypes.BOOL
in_job = ctypes.wintypes.BOOL(0)
in_job_ok = kernel32.IsProcessInJob(kernel32.GetCurrentProcess(), None, ctypes.byref(in_job))
leaked_paths = []
for raw in {leak_handles!r}:
    path_buffer = ctypes.create_unicode_buffer(32768)
    length = kernel32.GetFinalPathNameByHandleW(raw, path_buffer, len(path_buffer), 0)
    if 0 < length < len(path_buffer):
        leaked_paths.append(path_buffer.value)
input_data = sys.stdin.buffer.read()
data = {{
    "executable": sys.executable,
    "base_executable": sys._base_executable,
    "prefix": sys.prefix,
    "base_prefix": sys.base_prefix,
    "flags": {{
        "isolated": int(sys.flags.isolated),
        "ignore_environment": int(sys.flags.ignore_environment),
        "no_user_site": int(sys.flags.no_user_site),
        "dont_write_bytecode": int(sys.flags.dont_write_bytecode),
    }},
    "cwd": os.getcwd(),
    "env": sorted(os.environ.keys()),
    "argv": sys.argv,
    "path": path_before,
    "numpy_origin": numpy.__file__,
    "prism_origin": prism.observation.__file__,
    "stdin_len": len(input_data),
    "stdin_sha256": hashlib.sha256(input_data).hexdigest(),
    "leaked_paths": leaked_paths,
    "in_job": bool(in_job_ok and in_job.value),
}}
sys.stdout.write(json.dumps(data, sort_keys=True, separators=(",", ":")))
"""


def test_private_launch_restrictions_origins_and_no_leaked_inheritable_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    poison_dir = tmp_path / "poison"
    poison_dir.mkdir()
    monkeypatch.setenv("PYTHONPATH", str(poison_dir))
    monkeypatch.setenv("PRISM_PRIVATE_SEED", "3001")
    monkeypatch.setenv("__PYVENV_LAUNCHER__", str(poison_dir / "python.exe"))
    leak_path = tmp_path / "leak.txt"
    leak_path.write_bytes(b"leak")
    leak_fd = os.open(str(leak_path), os.O_RDWR)
    os.set_handle_inheritable(leak_fd, True)
    leak_handle = msvcrt.get_osfhandle(leak_fd)
    assert os.get_handle_inheritable(leak_fd)
    script = _write_script(tmp_path, "inspect.py", _inspect_source([leak_handle]))
    payload = b"synthetic-probe-payload"
    try:
        result = _run_private(script, payload=payload, stdout_cap=131_072, stderr_cap=4096)
    finally:
        os.close(leak_fd)
    assert result.status == "ok", result.diagnostic
    assert result.exit_code == 0 and result.stderr == b""
    assert result.input_bytes_sent == len(payload)
    info = json.loads(result.stdout.decode("utf-8"))
    assert info["stdin_len"] == len(payload)
    assert info["stdin_sha256"] == hashlib.sha256(payload).hexdigest()
    assert info["in_job"] is True
    leaked_paths = [
        os.path.normcase(os.path.realpath(item.removeprefix("\\\\?\\")))
        for item in info["leaked_paths"]
    ]
    assert os.path.normcase(os.path.realpath(leak_path)) not in leaked_paths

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
    assert len(info["argv"]) == 1 and Path(info["argv"][0]).resolve() == script.resolve()

    env_upper = {item.upper() for item in info["env"]}
    allowed_upper = {item.upper() for item in transport._ENV_ALLOWLIST}
    assert env_upper <= allowed_upper
    assert env_upper == {item.upper() for item in transport._worker_environment()}
    assert "PYTHONPATH" not in env_upper
    assert "__PYVENV_LAUNCHER__" not in env_upper
    assert "PRISM_PRIVATE_SEED" not in env_upper
    assert "USERNAME" not in env_upper

    path_norm = [os.path.normcase(str(Path(item).resolve())) for item in info["path"] if item]
    assert os.path.normcase(str(poison_dir.resolve())) not in path_norm
    assert os.path.normcase(str(tmp_path.resolve())) not in path_norm
    assert os.path.normcase(str(transport._NEUTRAL_CWD.resolve())) not in path_norm
    assert Path(info["prism_origin"]).resolve() == (SRC_ROOT / "prism" / "observation.py").resolve()
    numpy_origin = Path(info["numpy_origin"]).resolve()
    assert not numpy_origin.is_relative_to(Path(info["base_prefix"]).resolve())
    assert numpy_origin.is_relative_to(Path(info["prefix"]).resolve())


# ---------------------------------------------------------------------------
# Bounded concurrent I/O, fragmented output, early closure, crash, timeout, caps
# ---------------------------------------------------------------------------


def test_private_fragmented_duplex_pressure_and_exact_large_input(tmp_path: Path) -> None:
    script = _write_script(
        tmp_path,
        "duplex.py",
        """import sys
stdin = sys.stdin.buffer
stdout = sys.stdout.buffer
stderr = sys.stderr.buffer
total = 0
while True:
    chunk = stdin.read(16384)
    if not chunk:
        break
    total += len(chunk)
    stdout.write(chunk)
    stdout.flush()
    if total % 262144 < 16384:
        stderr.write(b".")
        stderr.flush()
stdout.write(b"|END")
stdout.flush()
""",
    )
    payload = b"0123456789abcdef" * 65_536
    assert len(payload) == 1_048_576
    result = _run_private(
        script,
        payload=payload,
        timeout_s=30.0,
        stdout_cap=len(payload) + 1000,
        stderr_cap=4096,
    )
    assert result.status == "ok", result.diagnostic
    assert result.exit_code == 0
    assert result.stdout == payload + b"|END"
    assert result.stderr_overflow is False and result.stdout_overflow is False
    assert result.stderr and set(result.stderr) == {ord(".")}
    assert 0 < len(result.stderr) <= 20
    assert result.input_bytes_sent == len(payload)


def test_private_fragmented_exact_bytes_and_no_newline_loss(tmp_path: Path) -> None:
    script = _write_script(
        tmp_path,
        "fragment.py",
        r"""import sys, time
sys.stdin.buffer.read()
for piece in (b"a", b"bc", b"\n\r\x00", b"def"):
    sys.stdout.buffer.write(piece)
    sys.stdout.buffer.flush()
    sys.stderr.buffer.write(b"E" + piece)
    sys.stderr.buffer.flush()
""",
    )
    result = _run_private(script, payload=b"ignored")
    assert result.status == "ok" and result.exit_code == 0
    assert result.stdout == b"abc\n\r\x00def"
    assert result.stderr == b"EaEbcE\n\r\x00Edef"
    assert result.input_bytes_sent == len(b"ignored")


def test_private_early_stdin_closure_with_large_input(tmp_path: Path) -> None:
    script = _write_script(
        tmp_path,
        "early.py",
        """import sys
sys.stdout.buffer.write(b"early-out")
sys.stdout.buffer.flush()
sys.stderr.buffer.write(b"early-err")
sys.stderr.buffer.flush()
raise SystemExit(0)
""",
    )
    payload = b"Z" * 1_048_576
    result = _run_private(script, payload=payload, timeout_s=10.0)
    assert result.status == "input_pipe_closed"
    assert result.exit_code == 0
    assert result.input_bytes_sent < len(payload)
    assert result.stdout == b"early-out"
    assert result.stderr == b"early-err"
    assert "of 1048576 bytes" in (result.diagnostic or "")


def test_private_nonzero_exit_and_crash_retains_partial_raw_bytes(tmp_path: Path) -> None:
    script = _write_script(
        tmp_path,
        "crash.py",
        """import sys
data = sys.stdin.buffer.read()
sys.stdout.buffer.write(b"got:" + str(len(data)).encode("ascii"))
sys.stdout.buffer.flush()
sys.stderr.buffer.write(b"about-to-fail")
sys.stderr.buffer.flush()
raise RuntimeError("synthetic failure")
""",
    )
    result = _run_private(script, payload=b"abc")
    assert result.status == "nonzero_exit"
    assert result.exit_code == 1
    assert result.input_bytes_sent == 3
    assert result.stdout == b"got:3"
    assert result.stderr.startswith(b"about-to-fail")
    assert b"RuntimeError: synthetic failure" in result.stderr


def test_private_timeout_with_partial_stdout_and_stderr(tmp_path: Path) -> None:
    script = _write_script(
        tmp_path,
        "partial_timeout.py",
        """import sys, time
sys.stdout.buffer.write(b"partial-out")
sys.stdout.buffer.flush()
sys.stderr.buffer.write(b"partial-err")
sys.stderr.buffer.flush()
sys.stdin.buffer.read()
time.sleep(30)
""",
    )
    budget = 1.0
    result = _run_private(script, payload=b"input-ignored", timeout_s=budget)
    assert result.status == "timeout"
    assert result.stdout == b"partial-out"
    assert result.stderr == b"partial-err"
    assert result.input_bytes_sent == len(b"input-ignored")
    assert result.exit_code is not None
    assert result.stdout_overflow is False and result.stderr_overflow is False
    assert budget <= result.elapsed <= budget + transport.MAX_CLEANUP_S + 1.0
    assert result.diagnostic == "effective deadline reached"


def test_private_timeout_with_blocked_large_stdin_writer(tmp_path: Path) -> None:
    script = _write_script(
        tmp_path,
        "blocked_writer.py",
        """import json, os, sys, time
pid_path = sys.argv[1]
tmp = pid_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump({"pid": os.getpid()}, handle)
os.replace(tmp, pid_path)
time.sleep(30)
""",
    )
    pid_path = tmp_path / "blocked-pid.json"
    payload = b"W" * 1_048_576
    budget = 0.8
    result = _run_private(
        script,
        payload=payload,
        extra_args=(str(pid_path),),
        timeout_s=budget,
    )
    assert result.status == "timeout"
    assert result.stdout == b"" and result.stderr == b""
    assert 0 <= result.input_bytes_sent < len(payload)
    assert budget <= result.elapsed <= budget + transport.MAX_CLEANUP_S + 1.0
    assert result.exit_code is not None
    pid_info = json.loads(pid_path.read_text(encoding="utf-8"))
    assert type(pid_info) is dict and set(pid_info) == {"pid"}
    _assert_pids_gone([pid_info["pid"]])
    assert _attribution_threads() == []


@pytest.mark.parametrize(
    ("stdout_cap", "stream", "count", "expected_status", "overflow"),
    [
        (2_000_000, "stdout", 2_000_000, "ok", False),
        (2_000_000, "stdout", 2_000_001, "output_overflow", True),
        (4_000_000, "stdout", 4_000_000, "ok", False),
        (4_000_000, "stdout", 4_000_001, "output_overflow", True),
        (2_000_000, "stderr", 65_536, "ok", False),
        (2_000_000, "stderr", 65_537, "output_overflow", True),
    ],
)
def test_private_output_caps_exact_and_one_byte_excess(
    tmp_path: Path,
    stdout_cap: int,
    stream: str,
    count: int,
    expected_status: str,
    overflow: bool,
) -> None:
    script = _write_script(
        tmp_path,
        "emit.py",
        """import sys
stream = sys.argv[1]
count = int(sys.argv[2])
target = sys.stdout.buffer if stream == "stdout" else sys.stderr.buffer
block = b"x" * 8192
remaining = count
while remaining > 0:
    piece = block[: min(remaining, len(block))]
    target.write(piece)
    target.flush()
    remaining -= len(piece)
""",
    )
    result = _run_private(
        script,
        extra_args=(stream, str(count)),
        stdout_cap=stdout_cap,
        stderr_cap=transport._STDERR_CAP,
        timeout_s=20.0,
    )
    assert result.status == expected_status, result.diagnostic
    if stream == "stdout":
        assert len(result.stdout) == min(count, stdout_cap)
        assert result.stdout_overflow is overflow
        assert result.stderr_overflow is False
        assert result.stderr == b""
    else:
        assert len(result.stderr) == min(count, transport._STDERR_CAP)
        assert result.stderr_overflow is overflow
        assert result.stdout_overflow is False
        assert result.stdout == b""
    if expected_status == "ok":
        assert result.exit_code == 0
        assert result.input_bytes_sent == 0
    else:
        assert result.exit_code is not None
        assert "output cap exceeded" in (result.diagnostic or "")


# ---------------------------------------------------------------------------
# Contained descendant cleanup, pipe holders, controller death, bounded cycles
# ---------------------------------------------------------------------------


_PIPE_HOLDER = """import json, os, subprocess, sys
pid_path = sys.argv[1]
grandchild = subprocess.Popen(
    [sys.executable, "-I", "-B", "-c", "import time; time.sleep(60)"],
    close_fds=False,
)
pids = {"launcher": os.getppid(), "interpreter": os.getpid(), "grandchild": grandchild.pid}
tmp = pid_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump(pids, handle)
os.replace(tmp, pid_path)
sys.stdout.buffer.write(b"parent-exit")
sys.stdout.buffer.flush()
raise SystemExit(0)
"""


_DETACHED_GRANDCHILD = """import json, os, subprocess, sys
pid_path = sys.argv[1]
grandchild = subprocess.Popen(
    [sys.executable, "-I", "-B", "-c", "import time; time.sleep(60)"],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
pids = {"launcher": os.getppid(), "interpreter": os.getpid(), "grandchild": grandchild.pid}
tmp = pid_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump(pids, handle)
os.replace(tmp, pid_path)
sys.stdout.buffer.write(b"normal-done")
sys.stdout.buffer.flush()
"""


def test_pipe_holding_descendant_times_out_and_tree_is_gone(tmp_path: Path) -> None:
    script = _write_script(tmp_path, "holder.py", _PIPE_HOLDER)
    pid_path = tmp_path / "pids.json"
    budget = 1.0
    result = _run_private(script, extra_args=(str(pid_path),), timeout_s=budget, payload=b"")
    pids = _read_pids(pid_path)
    assert result.status == "timeout"
    assert result.exit_code == 0
    assert result.stdout == b"parent-exit"
    assert result.stderr == b""
    assert result.elapsed >= budget
    assert result.elapsed <= budget + transport.MAX_CLEANUP_S + 1.0
    _assert_pids_gone(pids)


def test_normal_exit_descendant_is_terminated_and_reaped(tmp_path: Path) -> None:
    script = _write_script(tmp_path, "detached.py", _DETACHED_GRANDCHILD)
    pid_path = tmp_path / "pids.json"
    result = _run_private(script, extra_args=(str(pid_path),), timeout_s=10.0, payload=b"")
    pids = _read_pids(pid_path)
    assert result.status == "ok", result.diagnostic
    assert result.exit_code == 0
    assert result.stdout == b"normal-done"
    assert result.stderr == b""
    _assert_pids_gone(pids)


_LONG_CHILD = """import json, os, subprocess, sys, time
pid_path = sys.argv[1]
grandchild = subprocess.Popen(
    [sys.executable, "-I", "-B", "-c", "import time; time.sleep(60)"],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
pids = {"launcher": os.getppid(), "interpreter": os.getpid(), "grandchild": grandchild.pid}
tmp = pid_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump(pids, handle)
os.replace(tmp, pid_path)
sys.stdout.buffer.write(b"long-running")
sys.stdout.buffer.flush()
time.sleep(60)
"""


def test_controller_parent_death_kills_contained_tree(tmp_path: Path) -> None:
    child = _write_script(tmp_path, "long_child.py", _LONG_CHILD)
    pid_path = tmp_path / "pids.json"
    controller = _write_script(
        tmp_path,
        "controller.py",
        f"""import sys, time
sys.path.insert(0, {str(SRC_ROOT)!r})
import prism.attribution_transport as transport
result = transport._run_process(
    {str(Path(sys.executable).resolve())!r},
    ("-I", "-B", {str(child)!r}, {str(pid_path)!r}),
    b"",
    deadline=time.monotonic() + 60.0,
    stdout_cap=65536,
    stderr_cap=65536,
    environment=transport._worker_environment(),
    cwd=str(transport._NEUTRAL_CWD),
)
""",
    )
    process = subprocess.Popen(
        [str(Path(sys.executable).resolve()), "-I", "-B", str(controller)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 20.0
        while not pid_path.exists():
            if process.poll() is not None:
                pytest.fail(f"controller exited early with {process.returncode}")
            if time.monotonic() >= deadline:
                pytest.fail("controller did not reach contained child launch")
            time.sleep(0.02)
        pids = _read_pids(pid_path)
        process.kill()
        process.wait(timeout=5.0)
        _assert_pids_gone(pids, timeout_s=5.0)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5.0)


def test_assignment_and_setup_failures_do_not_run_script_or_leak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker = tmp_path / "marker.txt"
    canary = _write_script(
        tmp_path,
        "canary.py",
        """import pathlib, sys, time
pathlib.Path(sys.argv[1]).write_text("ran", encoding="utf-8")
time.sleep(30)
""",
    )

    def denied(job: int, process: int) -> bool:
        return False

    with monkeypatch.context() as patch:
        patch.setattr(transport, "_assign_process_to_job", denied)
        with pytest.raises(OSError, match="AssignProcessToJobObject"):
            _run_private(canary, extra_args=(str(marker),), timeout_s=5.0)
    assert not marker.exists()
    assert _attribution_threads() == []

    def not_in_job(job: int, process: int) -> bool:
        return False

    with monkeypatch.context() as patch:
        patch.setattr(transport, "_process_in_job", not_in_job)
        with pytest.raises(OSError, match="containment verification failed"):
            _run_private(canary, extra_args=(str(marker),), timeout_s=5.0)
    assert not marker.exists()
    assert _attribution_threads() == []

    def bad_setup(job: int) -> None:
        raise OSError("fixture job setup failure")

    with monkeypatch.context() as patch:
        patch.setattr(transport, "_configure_job", bad_setup)
        with pytest.raises(OSError, match="fixture job setup failure"):
            _run_private(canary, extra_args=(str(marker),), timeout_s=5.0)
    assert not marker.exists()
    assert _attribution_threads() == []

    missing = tmp_path / "missing-executable.exe"
    with pytest.raises(OSError, match="CreateProcessW"):
        transport._run_process(
            str(missing),
            (),
            b"data",
            deadline=time.monotonic() + 5.0,
            stdout_cap=1024,
            stderr_cap=1024,
            environment=transport._worker_environment(),
            cwd=str(transport._NEUTRAL_CWD),
        )
    assert _attribution_threads() == []


def test_deadline_expiry_after_creation_before_resume_never_runs_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "marker.txt"
    script = _write_script(
        tmp_path,
        "resume_canary.py",
        """import pathlib, sys, time
pathlib.Path(sys.argv[1]).write_text("ran", encoding="utf-8")
time.sleep(30)
""",
    )

    def slow_verify(job: int, process: int) -> bool:
        time.sleep(0.15)
        return True

    with monkeypatch.context() as patch:
        patch.setattr(transport, "_process_in_job", slow_verify)
        result = _run_private(script, extra_args=(str(marker),), timeout_s=0.05)
    assert result.status == "timeout"
    assert result.diagnostic == "effective deadline reached before resume"
    assert not marker.exists()
    assert result.stdout == b"" and result.stderr == b""
    assert result.input_bytes_sent == 0
    assert result.exit_code is not None
    assert _attribution_threads() == []


def test_deadline_setup_expiry_before_create_never_creates_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "created.txt"
    canary = _write_script(
        tmp_path,
        "create_canary.py",
        """import pathlib, sys, time
pathlib.Path(sys.argv[1]).write_text("ran", encoding="utf-8")
time.sleep(30)
""",
    )
    clock = _OffsetClock(monkeypatch)
    original_env_block = transport._environment_block

    def env_block_then_expire(environment: dict[str, str]) -> Any:
        result = original_env_block(environment)
        clock.advance(4.0)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(transport, "_environment_block", env_block_then_expire)
        result = _run_private(canary, extra_args=(str(marker),), timeout_s=3.0)
    assert result.status == "timeout"
    assert result.diagnostic == "effective deadline reached before launch"
    assert result.exit_code is None
    assert result.stdout == b"" and result.stderr == b""
    assert result.input_bytes_sent == 0
    assert result.elapsed >= 4.0
    assert not marker.exists()
    assert _attribution_threads() == []


@pytest.mark.parametrize("hook", ["exit_code", "cleanup"])
def test_late_action_completion_is_refused_with_raw_evidence_preserved(
    monkeypatch: pytest.MonkeyPatch, hook: str
) -> None:
    clock = _OffsetClock(monkeypatch)
    if hook == "exit_code":
        original_exit_code = transport._exit_code

        def exit_code_then_expire(process: int) -> int:
            code = original_exit_code(process)
            clock.advance(4.0)
            return code

        monkeypatch.setattr(transport, "_exit_code", exit_code_then_expire)
    else:
        original_cleanup = transport._cleanup_process

        def cleanup_then_expire(**kwargs: Any) -> str | None:
            error = original_cleanup(**kwargs)
            clock.advance(4.0)
            return error

        monkeypatch.setattr(transport, "_cleanup_process", cleanup_then_expire)
    result = transport.exchange(
        "action", ACTION_GO_PACKET, deadline=time.monotonic() + 3.0
    )
    assert result.status == "timeout"
    assert result.diagnostic == "effective deadline reached before completion"
    assert result.exit_code == 0
    assert result.input_bytes_sent == len(ACTION_GO_PACKET) == 36
    assert result.stderr == b""
    assert result.stdout.endswith(b"\n")
    parsed = json.loads(result.stdout.decode("utf-8"))
    assert parsed["decision"] == "GO"
    assert result.stdout_overflow is False and result.stderr_overflow is False
    assert result.elapsed >= 4.0


@pytest.mark.parametrize(
    ("attribute", "exception_type"),
    [
        ("WriteFile", MemoryError),
        ("WriteFile", KeyboardInterrupt),
        ("ReadFile", MemoryError),
        ("ReadFile", KeyboardInterrupt),
    ],
)
def test_pipe_thread_resource_and_cancellation_faults_propagate_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attribute: str,
    exception_type: type[BaseException],
) -> None:
    script = _write_script(tmp_path, f"fault_{attribute}.py", _THREAD_FAULT_CHILD)
    pid_path = tmp_path / "thread-fault-pid.json"
    message = f"synthetic {attribute} fault"
    proxy = _FaultK32(transport._K32, attribute, exception_type, message, pid_path)
    records: list[object] = []
    with monkeypatch.context() as patch:
        patch.setattr(transport, "_K32", proxy)
        patch.setattr(threading, "excepthook", records.append)
        with pytest.raises(exception_type) as info:
            _run_private(
                script,
                payload=b"x" * 100,
                extra_args=(str(pid_path),),
                timeout_s=10.0,
            )
    assert type(info.value) is exception_type
    assert str(info.value) == message
    assert records == []
    assert _attribution_threads() == []
    pid_info = json.loads(pid_path.read_text(encoding="utf-8"))
    assert type(pid_info) is dict and set(pid_info) == {"pid"}
    _assert_pids_gone([pid_info["pid"]])


def test_unexpected_pipe_thread_failure_fails_closed_as_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _write_script(tmp_path, "unexpected_thread_fault.py", _THREAD_FAULT_CHILD)
    pid_path = tmp_path / "unexpected-thread-pid.json"
    message = "synthetic unexpected ReadFile failure"
    proxy = _FaultK32(transport._K32, "ReadFile", RuntimeError, message, pid_path)
    records: list[object] = []
    with monkeypatch.context() as patch:
        patch.setattr(transport, "_K32", proxy)
        patch.setattr(threading, "excepthook", records.append)
        with pytest.raises(OSError) as info:
            _run_private(
                script,
                payload=b"x" * 100,
                extra_args=(str(pid_path),),
                timeout_s=10.0,
            )
    assert message in str(info.value)
    assert records == []
    assert _attribution_threads() == []
    pid_info = json.loads(pid_path.read_text(encoding="utf-8"))
    assert type(pid_info) is dict and set(pid_info) == {"pid"}
    _assert_pids_gone([pid_info["pid"]])


def test_reader_allocation_memory_error_before_loop_propagates_after_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _write_script(tmp_path, "reader_alloc_fault.py", _THREAD_FAULT_CHILD)
    pid_path = tmp_path / "alloc-fault-pid.json"
    real_create = ctypes.create_string_buffer

    def failing_create(size: int, *args: Any, **kwargs: Any) -> Any:
        if size == transport._IO_CHUNK and threading.current_thread().name.startswith(
            "prism-attribution-"
        ):
            deadline = time.monotonic() + 2.0
            while not pid_path.exists() and time.monotonic() < deadline:
                time.sleep(0.005)
            raise MemoryError("synthetic reader allocation failure")
        return real_create(size, *args, **kwargs)

    records: list[object] = []
    with monkeypatch.context() as patch:
        patch.setattr(transport.ctypes, "create_string_buffer", failing_create)
        patch.setattr(threading, "excepthook", records.append)
        with pytest.raises(MemoryError) as info:
            _run_private(
                script,
                payload=b"x",
                extra_args=(str(pid_path),),
                timeout_s=1.0,
            )
    assert str(info.value) == "synthetic reader allocation failure"
    assert records == []
    assert _attribution_threads() == []
    pid_info = json.loads(pid_path.read_text(encoding="utf-8"))
    assert type(pid_info) is dict and set(pid_info) == {"pid"}
    _assert_pids_gone([pid_info["pid"]])


def test_prefix_conversion_failure_during_cleanup_propagates_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _write_script(
        tmp_path,
        "prefix_fault.py",
        """import json, os, sys, time
pid_path = sys.argv[1]
tmp = pid_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump({"pid": os.getpid()}, handle)
os.replace(tmp, pid_path)
sys.stdout.buffer.write(b"partial")
sys.stdout.buffer.flush()
time.sleep(30)
""",
    )
    pid_path = tmp_path / "prefix-fault-pid.json"
    real_bytearray = bytearray

    class _FailingByteArray(real_bytearray):
        def __bytes__(self) -> bytes:
            if threading.current_thread().name.startswith("prism-attribution-"):
                raise MemoryError("synthetic prefix conversion failure")
            return real_bytearray(self)

    records: list[object] = []
    with monkeypatch.context() as patch:
        patch.setattr(transport, "bytearray", _FailingByteArray, raising=False)
        patch.setattr(threading, "excepthook", records.append)
        with pytest.raises(MemoryError) as info:
            _run_private(script, extra_args=(str(pid_path),), timeout_s=0.5)
    assert str(info.value) == "synthetic prefix conversion failure"
    assert records == []
    assert _attribution_threads() == []
    pid_info = json.loads(pid_path.read_text(encoding="utf-8"))
    assert type(pid_info) is dict and set(pid_info) == {"pid"}
    _assert_pids_gone([pid_info["pid"]])


@pytest.mark.parametrize("exception_type", [KeyboardInterrupt, MemoryError])
def test_cancellation_and_memory_error_propagate_after_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exception_type: type[BaseException]
) -> None:
    script = _write_script(
        tmp_path,
        "cancel.py",
        """import json, os, sys
pid_path = sys.argv[1]
tmp = pid_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump({"pid": os.getpid()}, handle)
os.replace(tmp, pid_path)
sys.stdin.buffer.read()
sys.stdout.buffer.write(b"done")
sys.stdout.buffer.flush()
""",
    )
    pid_path = tmp_path / "cancel-pid.json"

    def interrupt(process: int) -> int:
        raise exception_type("synthetic cancellation")

    with monkeypatch.context() as patch:
        patch.setattr(transport, "_exit_code", interrupt)
        with pytest.raises(exception_type):
            _run_private(script, payload=b"payload", extra_args=(str(pid_path),))
    pid_info = json.loads(pid_path.read_text(encoding="utf-8"))
    assert type(pid_info) is dict and set(pid_info) == {"pid"}
    _assert_pids_gone([pid_info["pid"]])
    assert _attribution_threads() == []


def test_repeated_success_timeout_cycles_clean_threads_handles_and_pids(tmp_path: Path) -> None:
    partial = _write_script(
        tmp_path,
        "cycle_timeout.py",
        """import json, os, sys, time
pid_path = sys.argv[1]
tmp = pid_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump({"pid": os.getpid()}, handle)
os.replace(tmp, pid_path)
sys.stdout.buffer.write(b"cycle-partial")
sys.stdout.buffer.flush()
time.sleep(30)
""",
    )
    early = _write_script(tmp_path, "cycle_early.py", "raise SystemExit(0)\n")
    # Warm caches/imports before measuring stable baseline counts.
    warm = transport.exchange("reference", REFERENCE_PACKET, deadline=time.monotonic() + 30.0)
    assert warm.status == "ok", warm.diagnostic
    warm_timeout = _run_private(
        partial,
        extra_args=(str(tmp_path / "warm.json"),),
        timeout_s=0.5,
    )
    assert warm_timeout.status == "timeout"
    _assert_pids_gone(json.loads((tmp_path / "warm.json").read_text(encoding="utf-8")))
    warm_early = _run_private(early, payload=b"Z" * 1_048_576, timeout_s=10.0)
    assert warm_early.status == "input_pipe_closed"
    gc.collect()
    baseline_threads = threading.active_count()
    baseline_handles = _handle_count()

    for cycle in range(3):
        pid_path = tmp_path / f"cycle-{cycle}.json"
        success = transport.exchange("action", ACTION_HOLD_PACKET, deadline=time.monotonic() + 30.0)
        assert success.status == "ok", success.diagnostic
        assert success.exit_code == 0
        timeout = _run_private(partial, extra_args=(str(pid_path),), timeout_s=0.6)
        assert timeout.status == "timeout"
        assert timeout.stdout == b"cycle-partial"
        pid_info = json.loads(pid_path.read_text(encoding="utf-8"))
        assert type(pid_info) is dict and set(pid_info) == {"pid"}
        _assert_pids_gone([pid_info["pid"]])
        early_result = _run_private(early, payload=b"Z" * 1_048_576, timeout_s=10.0)
        assert early_result.status == "input_pipe_closed"

    gc.collect()
    assert _attribution_threads() == []
    assert threading.active_count() == baseline_threads
    final_handles = _handle_count()
    assert final_handles <= baseline_handles, (baseline_handles, final_handles)
