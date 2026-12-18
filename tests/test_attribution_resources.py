"""PRISM-TASK-0046 focused synthetic tests for the read-only host resource provider.

No local device, DLL or experiment dependence: provider replies are synthetic records and the
only native queries are in the separately invoked run_host_smoke() function. Real host smoke is
run with: python tests/test_attribution_resources.py --host-smoke
"""

from __future__ import annotations

import ast
import ctypes
import dataclasses
import math
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from prism import attribution_resources as resources

_SOURCE_PATH = Path(resources.__file__).resolve()


# ---------------------------------------------------------------------------
# Synthetic raw records and fake provider seam
# ---------------------------------------------------------------------------


def _valid_adapters_raw():
    # Deliberately unsorted provider order; software, Intel, then physical NVIDIA.
    return (
        resources._AdapterRecord(
            luid_low=0x300,
            luid_high=0,
            vendor_id=0x1414,
            device_id=0x008C,
            subsystem_id=0,
            revision=0,
            dedicated_video_bytes=0,
            dedicated_system_bytes=0,
            shared_system_bytes=0,
            flags=2,
        ),
        resources._AdapterRecord(
            luid_low=0x200,
            luid_high=0,
            vendor_id=0x8086,
            device_id=0xA7A0,
            subsystem_id=0x1234,
            revision=1,
            dedicated_video_bytes=0,
            dedicated_system_bytes=0,
            shared_system_bytes=128 * 1024 * 1024,
            flags=0,
        ),
        resources._AdapterRecord(
            luid_low=0x100,
            luid_high=0,
            vendor_id=0x10DE,
            device_id=0x2820,
            subsystem_id=0x13DA1462,
            revision=0,
            dedicated_video_bytes=8_589_740_288,
            dedicated_system_bytes=0,
            shared_system_bytes=4_000_000_000,
            flags=0,
        ),
    )


def _four_adapters_raw():
    return _valid_adapters_raw() + (
        resources._AdapterRecord(
            luid_low=0x400,
            luid_high=0,
            vendor_id=0x1414,
            device_id=0x1111,
            subsystem_id=1,
            revision=0,
            dedicated_video_bytes=0,
            dedicated_system_bytes=0,
            shared_system_bytes=0,
            flags=2,
        ),
    )


def _validated_adapters(raw=None):
    return resources._validate_adapters(raw if raw is not None else _valid_adapters_raw())


def _fmt_items(values, status=0):
    return tuple(
        resources._PdhItem(name=name, status=status, value=value)
        for name, value in values.items()
    )


def _raw_items(values, stamp, status=0):
    return tuple(
        resources._PdhRawItem(name=name, status=status, timestamp=stamp, value=value)
        for name, value in values.items()
    )


def _default_maps(adapters):
    dedicated = {
        adapter.pdh_instance: 10_000_000 + index * 100
        for index, adapter in enumerate(adapters)
    }
    shared = {
        adapter.pdh_instance: 2_000_000 + index * 100
        for index, adapter in enumerate(adapters)
    }
    committed = {
        adapter.pdh_instance: 30_000_000 + index * 100
        for index, adapter in enumerate(adapters)
    }
    return dedicated, shared, committed


def _make_snapshot(adapters, *, stamp=1000, dedicated=None, shared=None, committed=None, bracket=None):
    default_dedicated, default_shared, default_committed = _default_maps(adapters)
    dedicated = default_dedicated if dedicated is None else dedicated
    shared = default_shared if shared is None else shared
    committed = default_committed if committed is None else committed
    snapshot = resources._PdhSnapshot(
        timestamp=stamp,
        dedicated_formatted=_fmt_items(dedicated),
        shared_formatted=_fmt_items(shared),
        committed_formatted=_fmt_items(committed),
        dedicated_raw=_raw_items(dedicated, stamp),
        shared_raw=_raw_items(shared, stamp),
        committed_raw=_raw_items(committed, stamp),
    )
    if bracket is not None:
        snapshot = dataclasses.replace(snapshot, bracket=bracket)
    return snapshot


def _snapshot_with_raw(adapters, *, query, raw, bracket=None):
    snapshot = _make_snapshot(adapters, stamp=query, bracket=bracket)
    snapshot = dataclasses.replace(
        snapshot,
        dedicated_raw=tuple(
            resources._PdhRawItem(item.name, item.status, raw, item.value)
            for item in snapshot.dedicated_raw
        ),
        shared_raw=tuple(
            resources._PdhRawItem(item.name, item.status, raw, item.value)
            for item in snapshot.shared_raw
        ),
        committed_raw=tuple(
            resources._PdhRawItem(item.name, item.status, raw, item.value)
            for item in snapshot.committed_raw
        ),
    )
    return snapshot


def _zero_offset_bracket(local_before, local_after):
    return resources._PdhBracket(
        local_before=local_before,
        local_after=local_after,
        utc_before=local_before,
        utc_after=local_after,
    )


def _valid_nvml_record(adapters=None):
    adapters = adapters if adapters is not None else _validated_adapters()
    nvidia = [
        adapter
        for adapter in adapters
        if adapter.vendor_id == resources._NVIDIA_VENDOR_ID and adapter.flags == 0
    ][0]
    return resources._NvmlDeviceRecord(
        memory_version=resources._NVML_MEMORY_V2_VERSION,
        vendor_id=nvidia.vendor_id,
        device_id=nvidia.device_id,
        subsystem_id=nvidia.subsystem_id,
        pci_domain=0,
        pci_bus=1,
        pci_device=0,
        total_bytes=8_000_000_000,
        reserved_bytes=250_000_000,
        free_bytes=5_000_000_000,
        used_bytes=2_750_000_000,
    )


def _make_nvml_records(adapters):
    return tuple(
        resources._NvmlDeviceRecord(
            memory_version=resources._NVML_MEMORY_V2_VERSION,
            vendor_id=adapter.vendor_id,
            device_id=adapter.device_id,
            subsystem_id=adapter.subsystem_id,
            pci_domain=0,
            pci_bus=1,
            pci_device=0,
            total_bytes=8_000_000_000,
            reserved_bytes=250_000_000,
            free_bytes=5_000_000_000,
            used_bytes=2_750_000_000,
        )
        for adapter in adapters
        if adapter.vendor_id == resources._NVIDIA_VENDOR_ID and adapter.flags == 0
    )


class SteppingClock:
    def __init__(self, start=0.0, step=0.25):
        self.now = start
        self.step = step
        self.calls = 0

    def __call__(self):
        value = self.now
        self.calls += 1
        self.now += self.step
        return value


class Clock:
    def __init__(self, values):
        self.values = list(values)
        self.calls = 0

    def __call__(self):
        if self.calls >= len(self.values):
            raise AssertionError("unexpected clock call")
        value = self.values[self.calls]
        self.calls += 1
        return value


class FakePdhApi:
    def __init__(self, owner):
        self.owner = owner
        self._current = None
        self._counter_count = 0

    def open_query(self):
        self.owner.pdh_open_calls += 1
        if self.owner.pdh_open_error is not None:
            raise self.owner.pdh_open_error
        return 11

    def add_counter(self, query, path):
        self.owner.pdh_added.append(path)
        self._counter_count += 1
        if (
            self.owner.pdh_add_error is not None
            and self._counter_count == self.owner.pdh_add_error_at
        ):
            raise self.owner.pdh_add_error
        return 20 + self._counter_count

    def close_query(self, query):
        self.owner.pdh_close_calls += 1
        if self.owner.pdh_close_error is not None:
            raise self.owner.pdh_close_error

    def take_bracket(self):
        return getattr(self.owner, "pdh_bracket", None)

    def _snapshot(self):
        if self.owner.pdh_snapshot is not None:
            return self.owner.pdh_snapshot
        adapters = resources._validate_adapters(self.owner.current_adapters)
        return _make_snapshot(adapters)

    def collect_time(self, query):
        self.owner.pdh_collect_calls += 1
        if self.owner.pdh_collect_error is not None:
            raise self.owner.pdh_collect_error
        self._current = self._snapshot()
        return self._current.timestamp

    def formatted(self, handle):
        if self.owner.pdh_formatted_error is not None:
            raise self.owner.pdh_formatted_error
        snapshot = self._current
        return (
            snapshot.dedicated_formatted,
            snapshot.shared_formatted,
            snapshot.committed_formatted,
        )[handle - 21]

    def raw(self, handle):
        if self.owner.pdh_raw_error is not None:
            raise self.owner.pdh_raw_error
        snapshot = self._current
        return (
            snapshot.dedicated_raw,
            snapshot.shared_raw,
            snapshot.committed_raw,
        )[handle - 21]


class FakeNvmlApi:
    def __init__(self, owner):
        self.owner = owner

    def init(self):
        self.owner.nvml_init_calls += 1
        if self.owner.nvml_init_error is not None:
            raise self.owner.nvml_init_error

    def shutdown(self):
        self.owner.nvml_shutdown_calls += 1
        if self.owner.nvml_shutdown_error is not None:
            raise self.owner.nvml_shutdown_error

    def _check_query_error(self):
        if self.owner.nvml_query_error is not None:
            raise self.owner.nvml_query_error

    def _devices(self):
        if self.owner.nvml_devices is not None:
            return self.owner.nvml_devices
        adapters = resources._validate_adapters(self.owner.current_adapters)
        return _make_nvml_records(adapters)

    def count(self):
        self._check_query_error()
        self.owner.nvml_count_calls += 1
        return len(self._devices())

    def handle(self, index):
        self._check_query_error()
        self.owner.nvml_handle_calls += 1
        return 100 + index

    def pci(self, handle):
        self._check_query_error()
        if self.owner.nvml_pci_error is not None:
            raise self.owner.nvml_pci_error
        record = self._devices()[handle - 100]
        return (
            record.pci_domain,
            record.pci_bus,
            record.pci_device,
            (record.device_id << 16) | record.vendor_id,
            record.subsystem_id,
        )

    def memory(self, handle):
        self._check_query_error()
        if self.owner.nvml_memory_error is not None:
            raise self.owner.nvml_memory_error
        record = self._devices()[handle - 100]
        return (
            record.memory_version,
            record.total_bytes,
            record.reserved_bytes,
            record.free_bytes,
            record.used_bytes,
        )


class FakeNative:
    def __init__(self):
        self.host_memory_reply = (
            20_000_000_000,
            34_000_000_000,
            24_000_000_000,
            40_000_000_000,
        )
        self.volume_reply = (150_000_000_000, 2_048_000_000_000, 160_000_000_000)
        self.adapter_replies = [_valid_adapters_raw()]
        self.current_adapters = self.adapter_replies[0]
        self.pdh_snapshot = None
        self.pdh_bracket = None
        self.nvml_devices = None
        self.host_memory_error = None
        self.volume_error = None
        self.adapter_error = None
        self.pdh_session_error = None
        self.pdh_open_error = None
        self.pdh_add_error = None
        self.pdh_add_error_at = 1
        self.pdh_collect_error = None
        self.pdh_formatted_error = None
        self.pdh_raw_error = None
        self.pdh_close_error = None
        self.nvml_session_error = None
        self.nvml_init_error = None
        self.nvml_query_error = None
        self.nvml_pci_error = None
        self.nvml_memory_error = None
        self.nvml_shutdown_error = None
        self.host_memory_calls = 0
        self.volume_calls = 0
        self.adapter_calls = 0
        self.pdh_session_calls = 0
        self.pdh_open_calls = 0
        self.pdh_added = []
        self.pdh_collect_calls = 0
        self.pdh_close_calls = 0
        self.nvml_session_calls = 0
        self.nvml_init_calls = 0
        self.nvml_count_calls = 0
        self.nvml_handle_calls = 0
        self.nvml_shutdown_calls = 0

    def host_memory(self):
        self.host_memory_calls += 1
        if self.host_memory_error is not None:
            raise self.host_memory_error
        return self.host_memory_reply

    def volume_space(self):
        self.volume_calls += 1
        if self.volume_error is not None:
            raise self.volume_error
        return self.volume_reply

    def adapters(self):
        self.adapter_calls += 1
        if self.adapter_error is not None:
            raise self.adapter_error
        reply = (
            self.adapter_replies.pop(0)
            if len(self.adapter_replies) > 1
            else self.adapter_replies[0]
        )
        self.current_adapters = reply
        return reply

    def pdh_session(self):
        self.pdh_session_calls += 1
        if self.pdh_session_error is not None:
            raise self.pdh_session_error
        return resources._PdhSession(FakePdhApi(self))

    def nvml_session(self):
        self.nvml_session_calls += 1
        if self.nvml_session_error is not None:
            raise self.nvml_session_error
        return resources._NvmlSession(FakeNvmlApi(self))

    def call_vector(self):
        return (
            self.host_memory_calls,
            self.volume_calls,
            self.adapter_calls,
            self.pdh_session_calls,
            self.pdh_open_calls,
            len(self.pdh_added),
            self.pdh_collect_calls,
            self.pdh_close_calls,
            self.nvml_session_calls,
            self.nvml_init_calls,
            self.nvml_count_calls,
            self.nvml_handle_calls,
            self.nvml_shutdown_calls,
        )


def _probe(native=None, clock=None):
    return resources.HostProbe(
        _native=native if native is not None else FakeNative(),
        _clock=clock if clock is not None else SteppingClock(),
    )


def _base_nvml(record=None, raw_adapters=None):
    raw = raw_adapters if raw_adapters is not None else _valid_adapters_raw()
    adapters = _validated_adapters(raw)
    record = _valid_nvml_record(adapters) if record is None else record
    return adapters, (record,)


# ---------------------------------------------------------------------------
# Source contract, import surface and public API
# ---------------------------------------------------------------------------


def test_import_surface_in_fresh_isolated_interpreter():
    script = r"""
import sys
sys.path.insert(0, __SRC__)
assert sys.modules.get("torch") is None
assert sys.modules.get("mujoco") is None
import prism.attribution_resources
assert sys.modules.get("torch") is None
assert sys.modules.get("mujoco") is None
"""
    script = script.replace("__SRC__", repr(str(_ROOT / "src")))
    env = {
        key: os.environ[key]
        for key in ("SystemRoot", "windir", "TEMP", "TMP", "TMPDIR")
        if key in os.environ
    }
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        capture_output=True,
        timeout=60.0,
        cwd=tempfile.gettempdir(),
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", "replace")
    assert completed.stderr == b""


def test_import_surface_and_source_contract():
    assert resources.__all__ == (
        "GpuAdapter",
        "HostMemory",
        "HostObservation",
        "HostProbe",
        "NvidiaMemory",
        "VolumeSpace",
        "WddmReading",
    )
    assert resources._VOLUME_ROOT == "E:\\"
    assert resources._MAX_SEQUENCE == 49_152
    assert resources._PDH_COUNTER_PATHS == (
        r"\GPU Adapter Memory(*)\Dedicated Usage",
        r"\GPU Adapter Memory(*)\Shared Usage",
        r"\GPU Adapter Memory(*)\Total Committed",
    )
    if sys.platform == "win32":
        assert ctypes.sizeof(resources._NVML_MEMORY_V2) == 40
        assert resources._NVML_MEMORY_V2_VERSION == 40 | (2 << 24)
        assert ctypes.sizeof(resources._PDH_FMT_ITEM) == 24
        assert ctypes.sizeof(resources._PDH_RAW_ITEM) == 48
        assert ctypes.sizeof(resources._DXGI_ADAPTER_DESC1) == 312
        assert ctypes.sizeof(resources._MEMORYSTATUSEX) == 64
        assert ctypes.sizeof(resources._NVML_PCI_INFO) == 68

    tree = ast.parse(_SOURCE_PATH.read_text(encoding="utf-8"))
    forbidden_modules = {
        "subprocess",
        "socket",
        "shutil",
        "http",
        "urllib",
        "requests",
        "pathlib",
        "pickle",
        "multiprocessing",
    }
    imports = set()
    functions = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    assert not (imports & forbidden_modules)
    assert imports <= {
        "__future__",
        "ctypes",
        "wintypes",
        "math",
        "sys",
        "threading",
        "time",
        "uuid",
        "dataclasses",
        "typing",
    }

    class _Visitor(ast.NodeVisitor):
        def __init__(self):
            self.depth = 0
            self.windll_depths = []
            self.forbidden_calls = []

        def visit_FunctionDef(self, node):
            self.depth += 1
            self.generic_visit(node)
            self.depth -= 1

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Call(self, node):
            name = ""
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            if name == "WinDLL":
                self.windll_depths.append(self.depth)
            if name in {"open", "system", "popen", "remove", "unlink", "mkdir", "write", "write_bytes"}:
                self.forbidden_calls.append(name)
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == "time" and node.func.attr == "time":
                    self.forbidden_calls.append("time.time")
            self.generic_visit(node)

    visitor = _Visitor()
    visitor.visit(tree)
    assert visitor.windll_depths and all(depth >= 1 for depth in visitor.windll_depths)
    assert visitor.forbidden_calls == []
    source = _SOURCE_PATH.read_text(encoding="utf-8")
    assert "subprocess" not in source
    assert "shell=True" not in source
    assert "time.time(" not in source
    assert "open(" not in source


def test_frozen_observation_sorted_and_provider_scopes_separate():
    native = FakeNative()
    adapters = _validated_adapters()
    dedicated = {
        adapter.pdh_instance: 111_000 + index
        for index, adapter in enumerate(adapters)
    }
    shared = {
        adapter.pdh_instance: 222_000 + index
        for index, adapter in enumerate(adapters)
    }
    committed = {
        adapter.pdh_instance: 333_000 + index
        for index, adapter in enumerate(adapters)
    }
    # Different item order formatted vs raw must map by canonical name, not position.
    native.pdh_snapshot = dataclasses.replace(
        _make_snapshot(
            adapters,
            stamp=777,
            dedicated=dedicated,
            shared=shared,
            committed=committed,
        ),
        dedicated_formatted=tuple(
            reversed(_fmt_items(dedicated))
        ),
        dedicated_raw=_raw_items(dedicated, 777)[::-1],
    )
    clock = SteppingClock(start=10.0, step=0.5)
    with _probe(native, clock) as probe:
        observation = probe.sample(1)

    assert isinstance(observation, resources.HostObservation)
    assert dataclasses.is_dataclass(observation)
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        observation.sequence = 2  # type: ignore[misc]
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        observation.wddm[0].dedicated_usage_bytes = 0  # type: ignore[misc]
    assert observation.sequence == 1
    assert observation.collection_start == 10.0
    assert observation.collection_end == 10.5
    assert type(observation.collection_start) is float
    assert type(observation.collection_end) is float
    assert observation.pdh_query_timestamp == 777
    assert observation.host_memory == resources.HostMemory(
        20_000_000_000, 34_000_000_000, 24_000_000_000, 40_000_000_000
    )
    assert observation.volume == resources.VolumeSpace(
        150_000_000_000, 2_048_000_000_000, 160_000_000_000
    )
    assert isinstance(observation.wddm, tuple)
    assert isinstance(observation.nvidia, tuple)
    assert [reading.adapter.luid_low for reading in observation.wddm] == [0x100, 0x200, 0x300]
    assert [reading.adapter.pdh_instance for reading in observation.wddm] == [
        "luid_0x00000000_0x00000100_phys_0",
        "luid_0x00000000_0x00000200_phys_0",
        "luid_0x00000000_0x00000300_phys_0",
    ]
    nvidia_reading, intel_reading, software_reading = observation.wddm
    assert nvidia_reading.dedicated_usage_bytes == 111_000
    assert intel_reading.dedicated_usage_bytes == 111_001
    assert software_reading.dedicated_usage_bytes == 111_002
    assert (nvidia_reading.shared_usage_bytes, nvidia_reading.total_committed_bytes) == (
        222_000,
        333_000,
    )
    assert nvidia_reading.adapter.vendor_id == 0x10DE
    assert nvidia_reading.adapter.device_id == 0x2820
    assert nvidia_reading.adapter.subsystem_id == 0x13DA1462
    assert nvidia_reading.adapter.flags == 0
    assert nvidia_reading.adapter.dedicated_video_bytes == 8_589_740_288
    assert software_reading.adapter.flags == 2
    assert len(observation.nvidia) == 1
    nvidia = observation.nvidia[0]
    assert (nvidia.vendor_id, nvidia.device_id, nvidia.subsystem_id) == (
        0x10DE,
        0x2820,
        0x13DA1462,
    )
    assert (nvidia.luid_high, nvidia.luid_low) == (0, 0x100)
    assert (nvidia.total_bytes, nvidia.reserved_bytes, nvidia.free_bytes, nvidia.used_bytes) == (
        8_000_000_000,
        250_000_000,
        5_000_000_000,
        2_750_000_000,
    )
    # WDDM and NVIDIA scopes remain distinct fields; no combined total exists.
    assert not hasattr(observation, "total_gpu_bytes")
    assert not hasattr(observation, "combined_usage_bytes")


# ---------------------------------------------------------------------------
# Sequence, owner thread and context lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_sequence", [0, 2, -1, 49_153, True, False, 1.0, "1", None])
def test_sequence_rejects_noncontiguous_or_nonexact_without_provider_calls(bad_sequence):
    native = FakeNative()
    with _probe(native) as probe:
        before = native.call_vector()
        expected = (TypeError, ValueError)
        with pytest.raises(expected):
            probe.sample(bad_sequence)
        assert native.call_vector() == before
        with pytest.raises(RuntimeError):
            probe.sample(1)
        assert native.call_vector() == before


def test_sequence_contiguous_success_and_upper_bound():
    native = FakeNative()
    clock = SteppingClock()
    with _probe(native, clock) as probe:
        first = probe.sample(1)
        second = probe.sample(2)
        assert (first.sequence, second.sequence) == (1, 2)
        with pytest.raises(ValueError):
            probe.sample(4)
        with pytest.raises(RuntimeError):
            probe.sample(3)
    native = FakeNative()
    with _probe(native, SteppingClock()) as probe:
        probe._next_sequence = 49_152
        last = probe.sample(49_152)
        assert last.sequence == 49_152
        with pytest.raises(ValueError):
            probe.sample(49_153)


def test_owner_thread_only_and_failure_invalidates():
    native = FakeNative()
    with _probe(native) as probe:
        captured = []

        def worker():
            try:
                probe.sample(1)
            except BaseException as exc:  # pragma: no cover - captured for assertion
                captured.append(exc)

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join(5.0)
        assert not thread.is_alive()
        assert len(captured) == 1 and isinstance(captured[0], RuntimeError)
        assert native.call_vector() == FakeNative().call_vector()
        with pytest.raises(RuntimeError):
            probe.sample(1)
        assert native.call_vector() == FakeNative().call_vector()


def test_context_is_single_use_and_sample_requires_active_context():
    native = FakeNative()
    probe = _probe(native)
    with pytest.raises(RuntimeError):
        probe.sample(1)
    with probe as entered:
        assert entered is probe
        assert probe.sample(1).sequence == 1
    after_valid_sample = native.call_vector()
    with pytest.raises(RuntimeError):
        probe.sample(2)
    with pytest.raises(RuntimeError):
        probe.__enter__()
    with pytest.raises(RuntimeError):
        with probe:
            pass
    assert native.call_vector() == after_valid_sample


# ---------------------------------------------------------------------------
# Host memory and volume validation
# ---------------------------------------------------------------------------


def test_host_memory_validation_ranges():
    valid = resources._validate_host_memory((10, 20, 30, 40))
    assert valid == resources.HostMemory(10, 20, 30, 40)
    assert resources._validate_host_memory((20, 20, 40, 40)) == resources.HostMemory(
        20, 20, 40, 40
    )
    invalid = [
        None,
        [],
        (1, 2, 3),
        (1, 2, 3, 4, 5),
        (-1, 20, 30, 40),
        (10, 0, 30, 40),
        (10, 20, -1, 40),
        (10, 20, 30, 0),
        (21, 20, 30, 40),
        (10, 20, 41, 40),
        (True, 20, 30, 40),
        (10, 20, 30, 40.0),
        (10, 20, 30, 1 << 64),
        (10, 20, 30, "40"),
    ]
    for raw in invalid:
        with pytest.raises(OSError):
            resources._validate_host_memory(raw)


def test_volume_validation_ranges():
    valid = resources._validate_volume_space((10, 20, 15))
    assert valid == resources.VolumeSpace(10, 20, 15)
    assert resources._validate_volume_space((20, 20, 20)) == resources.VolumeSpace(
        20, 20, 20
    )
    # available-to-caller may be lower than free bytes under quotas; no ordering enforced.
    assert resources._validate_volume_space((5, 20, 15)) == resources.VolumeSpace(5, 20, 15)
    invalid = [
        None,
        [],
        (1, 2),
        (1, 2, 3, 4),
        (-1, 20, 10),
        (10, 0, 5),
        (21, 20, 5),
        (10, 20, 21),
        (True, 20, 10),
        (10, 20, 19.0),
        (10, 1 << 64, 10),
        (10, 20, "15"),
    ]
    for raw in invalid:
        with pytest.raises(OSError):
            resources._validate_volume_space(raw)


def test_invalid_memory_or_volume_reply_makes_probe_unusable():
    for field, value in [
        ("host_memory_reply", (-1, 20, 30, 40)),
        ("host_memory_reply", (10, 20, 30, 40, 5)),
        ("volume_reply", (10, 20)),
        ("volume_reply", (30, 20, 10)),
    ]:
        native = FakeNative()
        setattr(native, field, value)
        with _probe(native) as probe:
            with pytest.raises(OSError):
                probe.sample(1)
            before = native.call_vector()
            with pytest.raises(RuntimeError):
                probe.sample(2)
            assert native.call_vector() == before


# ---------------------------------------------------------------------------
# DXGI adapter inventory and sessions
# ---------------------------------------------------------------------------


def test_adapter_validation_malformed_missing_duplicate_excess_and_profile():
    valid = resources._validate_adapters(_valid_adapters_raw())
    assert len(valid) == 3
    assert [adapter.luid_low for adapter in valid] == [0x100, 0x200, 0x300]

    base = list(_valid_adapters_raw())
    nvidia_index = next(i for i, r in enumerate(base) if r.vendor_id == 0x10DE)
    cases = [
        None,
        [],
        tuple(base[:2]),
        tuple(_four_adapters_raw()) + (_four_adapters_raw()[-1],),
        tuple(base) + ("not-a-record",),
    ]
    # Malformed fields.
    for field, value in [
        ("luid_low", -1),
        ("luid_low", 1 << 32),
        ("luid_high", True),
        ("luid_high", 1.0),
        ("vendor_id", "10de"),
        ("device_id", 1 << 32),
        ("subsystem_id", -1),
        ("revision", 1 << 32),
        ("flags", 1),
        ("flags", 3),
        ("flags", True),
        ("dedicated_video_bytes", -1),
        ("dedicated_system_bytes", 1 << 64),
        ("shared_system_bytes", 1.5),
    ]:
        mutated = list(base)
        mutated[nvidia_index] = dataclasses.replace(mutated[nvidia_index], **{field: value})
        cases.append(tuple(mutated))
    # Duplicate LUID.
    dup = list(base)
    dup[0] = dataclasses.replace(dup[0], luid_low=base[1].luid_low)
    cases.append(tuple(dup))
    # Missing physical NVIDIA, second physical NVIDIA, nonphysical NVIDIA.
    no_nvidia = [r for r in base if r.vendor_id != 0x10DE]
    cases.append(tuple(no_nvidia))
    two_nvidia = list(base)
    two_nvidia.append(
        dataclasses.replace(two_nvidia[nvidia_index], luid_low=0x401)
    )
    cases.append(tuple(two_nvidia))
    nonphysical = list(base)
    nonphysical[nvidia_index] = dataclasses.replace(
        nonphysical[nvidia_index], flags=2
    )
    cases.append(tuple(nonphysical))

    for raw in cases:
        with pytest.raises(OSError):
            resources._validate_adapters(raw)

    # Four total adapters including software are supported.
    four = resources._validate_adapters(_four_adapters_raw())
    assert len(four) == 4


def test_changed_adapter_inventory_rejected_and_reorder_accepted():
    reordered = tuple(reversed(_valid_adapters_raw()))
    native = FakeNative()
    native.adapter_replies = [_valid_adapters_raw(), reordered]
    with _probe(native, SteppingClock()) as probe:
        first = probe.sample(1)
        second = probe.sample(2)
    assert [r.adapter.pdh_instance for r in first.wddm] == [
        r.adapter.pdh_instance for r in second.wddm
    ]
    assert [r.adapter for r in first.wddm] == [r.adapter for r in second.wddm]

    base = list(_valid_adapters_raw())
    nvidia_index = next(i for i, r in enumerate(base) if r.vendor_id == 0x10DE)
    changed_variants = []
    # Remove software adapter.
    changed_variants.append(tuple(base[:2]))
    # Add a fourth supported non-NVIDIA adapter.
    changed_variants.append(_four_adapters_raw())
    # Change NVIDIA LUID, capacity, subsystem, or software vendor.
    mutated = list(base)
    mutated[nvidia_index] = dataclasses.replace(
        mutated[nvidia_index], luid_low=0x999
    )
    changed_variants.append(tuple(mutated))
    mutated = list(base)
    mutated[nvidia_index] = dataclasses.replace(
        mutated[nvidia_index], dedicated_video_bytes=8_589_740_288 - 1
    )
    changed_variants.append(tuple(mutated))
    mutated = list(base)
    mutated[nvidia_index] = dataclasses.replace(
        mutated[nvidia_index], subsystem_id=0x13DA1463
    )
    changed_variants.append(tuple(mutated))
    mutated = list(base)
    software_index = next(i for i, r in enumerate(mutated) if r.vendor_id == 0x1414)
    mutated[software_index] = dataclasses.replace(
        mutated[software_index], vendor_id=0x1415
    )
    changed_variants.append(tuple(mutated))

    for changed in changed_variants:
        native = FakeNative()
        native.adapter_replies = [_valid_adapters_raw(), changed]
        with _probe(native, SteppingClock()) as probe:
            first = probe.sample(1)
            self_snapshot = dataclasses.astuple(first)
            calls_after_first = native.call_vector()
            with pytest.raises(OSError):
                probe.sample(2)
            # Rejected immediately after fresh DXGI validation; no PDH/NVML collection in sample 2.
            calls_after_failure = native.call_vector()
            assert calls_after_failure[:3] == tuple(
                value + 1 for value in calls_after_first[:3]
            )
            assert calls_after_failure[3:] == calls_after_first[3:]
            assert dataclasses.astuple(first) == self_snapshot
            with pytest.raises(RuntimeError):
                probe.sample(3)
            assert native.call_vector() == calls_after_failure


# ---------------------------------------------------------------------------
# PDH validation, timing and cleanup
# ---------------------------------------------------------------------------


def test_pdh_validation_reordered_and_faults():
    adapters = _validated_adapters()
    snapshot = _make_snapshot(adapters, stamp=5000)
    expected = resources._validate_pdh(snapshot, adapters)
    assert [r.dedicated_usage_bytes for r in expected] == [10_000_000, 10_000_100, 10_000_200]

    # Reordered formatted/raw items in different orders still map by canonical name.
    reordered = dataclasses.replace(
        snapshot,
        dedicated_formatted=tuple(reversed(snapshot.dedicated_formatted)),
        shared_formatted=tuple(reversed(snapshot.shared_formatted)),
        committed_raw=tuple(reversed(snapshot.committed_raw)),
    )
    assert resources._validate_pdh(reordered, adapters) == expected
    # Status 1 (new data) is accepted.
    status_one = dataclasses.replace(
        snapshot,
        dedicated_raw=tuple(
            resources._PdhRawItem(item.name, 1, item.timestamp, item.value)
            for item in snapshot.dedicated_raw
        ),
    )
    assert resources._validate_pdh(status_one, adapters) == expected

    names = [item.name for item in snapshot.dedicated_formatted]
    missing = dataclasses.replace(snapshot, dedicated_formatted=snapshot.dedicated_formatted[:-1])
    extra_name = resources._PdhItem("luid_0x00000000_0x00000999_phys_0", 0, 1)
    unknown = dataclasses.replace(
        snapshot, shared_formatted=snapshot.shared_formatted[:-1] + (extra_name,)
    )
    duplicate_fmt = dataclasses.replace(
        snapshot,
        dedicated_formatted=(
            snapshot.dedicated_formatted[0],
            snapshot.dedicated_formatted[0],
            snapshot.dedicated_formatted[2],
        ),
    )
    duplicate_raw = dataclasses.replace(
        snapshot,
        shared_raw=(
            snapshot.shared_raw[0],
            snapshot.shared_raw[0],
            snapshot.shared_raw[2],
        ),
    )
    wrong_mapping = dataclasses.replace(
        snapshot,
        dedicated_raw=(
            resources._PdhRawItem(
                names[0],
                0,
                5000,
                snapshot.dedicated_raw[1].value,
            ),
            resources._PdhRawItem(
                names[1],
                0,
                5000,
                snapshot.dedicated_raw[0].value,
            ),
            snapshot.dedicated_raw[2],
        ),
    )
    raw_timestamp_mismatch = dataclasses.replace(
        snapshot,
        dedicated_raw=(
            resources._PdhRawItem(names[0], 0, 5001, snapshot.dedicated_raw[0].value),
            *snapshot.dedicated_raw[1:],
        ),
    )
    negative_formatted = dataclasses.replace(
        snapshot,
        dedicated_formatted=(
            resources._PdhItem(names[0], 0, -1),
            *snapshot.dedicated_formatted[1:],
        ),
    )
    negative_raw = dataclasses.replace(
        snapshot,
        committed_raw=(
            resources._PdhRawItem(names[0], 0, 5000, -1),
            *snapshot.committed_raw[1:],
        ),
    )
    bad_formatted_status = dataclasses.replace(
        snapshot,
        shared_formatted=(
            resources._PdhItem(names[0], 2, snapshot.shared_formatted[0].value),
            *snapshot.shared_formatted[1:],
        ),
    )
    bad_raw_status = dataclasses.replace(
        snapshot,
        shared_raw=(
            resources._PdhRawItem(names[0], -1, 5000, snapshot.shared_raw[0].value),
            *snapshot.shared_raw[1:],
        ),
    )
    bad_name = dataclasses.replace(
        snapshot,
        dedicated_formatted=(
            resources._PdhItem(
                "luid_0x00000000_0x00000100_phys_1", 0, snapshot.dedicated_formatted[0].value
            ),
            *snapshot.dedicated_formatted[1:],
        ),
    )
    too_long_name = dataclasses.replace(
        snapshot,
        dedicated_formatted=(
            resources._PdhItem("x" * 65, 0, 1),
            *snapshot.dedicated_formatted[1:],
        ),
    )
    bad_types = [
        ("timestamp", 5000.0),
        ("timestamp", True),
        ("timestamp", -1),
        ("timestamp", 1 << 127),
    ]
    malformed_snapshots = [
        None,
        object(),
        missing,
        unknown,
        duplicate_fmt,
        duplicate_raw,
        wrong_mapping,
        raw_timestamp_mismatch,
        negative_formatted,
        negative_raw,
        bad_formatted_status,
        bad_raw_status,
        bad_name,
        too_long_name,
        dataclasses.replace(snapshot, dedicated_formatted=list(snapshot.dedicated_formatted)),
        dataclasses.replace(
            snapshot,
            shared_raw=tuple(
                resources._PdhRawItem(item.name, True, item.timestamp, item.value)
                for item in snapshot.shared_raw
            ),
        ),
    ]
    for field, value in bad_types:
        malformed_snapshots.append(dataclasses.replace(snapshot, **{field: value}))
    for bad in malformed_snapshots:
        with pytest.raises(OSError):
            resources._validate_pdh(bad, adapters)

    # Excess 5 items for 4 adapters is rejected without truncation.
    four = _validated_adapters(_four_adapters_raw())
    four_snapshot = _make_snapshot(four, stamp=5000)
    extra = four_snapshot.dedicated_formatted + (
        resources._PdhItem("luid_0x00000000_0x00000777_phys_0", 0, 1),
    )
    with pytest.raises(OSError):
        resources._validate_pdh(
            dataclasses.replace(four_snapshot, dedicated_formatted=extra), four
        )
    with pytest.raises(OSError):
        resources._validate_pdh(four_snapshot, ())


def test_pdh_timestamp_equal_allowed_and_regression_rejected():
    native = FakeNative()
    adapters = _validated_adapters()
    native.pdh_snapshot = _make_snapshot(adapters, stamp=1000)
    with _probe(native, SteppingClock()) as probe:
        first = probe.sample(1)
        second = probe.sample(2)
    assert first.pdh_query_timestamp == second.pdh_query_timestamp == 1000

    native = FakeNative()
    native.pdh_snapshot = _make_snapshot(adapters, stamp=2000)
    with _probe(native, SteppingClock()) as probe:
        first = probe.sample(1)
        native.pdh_snapshot = _make_snapshot(adapters, stamp=1999)
        with pytest.raises(OSError):
            probe.sample(2)
        before = native.call_vector()
        with pytest.raises(RuntimeError):
            probe.sample(3)
        assert native.call_vector() == before
        assert first.pdh_query_timestamp == 2000


def test_pdh_raw_mismatch_and_session_errors_fail_closed():
    adapters = _validated_adapters()
    good = _make_snapshot(adapters, stamp=1000)
    bad_raw_ts = dataclasses.replace(
        good,
        dedicated_raw=(
            resources._PdhRawItem(
                good.dedicated_raw[0].name,
                0,
                good.dedicated_raw[0].timestamp + 1,
                good.dedicated_raw[0].value,
            ),
            *good.dedicated_raw[1:],
        ),
    )
    for snapshot in (bad_raw_ts,):
        native = FakeNative()
        native.pdh_snapshot = snapshot
        with _probe(native) as probe:
            with pytest.raises(OSError):
                probe.sample(1)
            before = native.call_vector()
            with pytest.raises(RuntimeError):
                probe.sample(2)
            assert native.call_vector() == before

    error_cases = [
        ("pdh_session_error", OSError("pdh session failure")),
        ("pdh_open_error", OSError("pdh open failure")),
        ("pdh_collect_error", OSError("pdh collect failure")),
        ("pdh_formatted_error", OSError("pdh formatted failure")),
        ("pdh_raw_error", OSError("pdh raw failure")),
        ("pdh_close_error", OSError("pdh close failure")),
    ]
    for attribute, error in error_cases:
        native = FakeNative()
        setattr(native, attribute, error)
        with _probe(native) as probe:
            with pytest.raises(OSError):
                probe.sample(1)
            before = native.call_vector()
            with pytest.raises(RuntimeError):
                probe.sample(2)
            assert native.call_vector() == before
        if attribute == "pdh_open_error":
            assert native.pdh_close_calls == 0
        elif attribute in {"pdh_collect_error", "pdh_formatted_error", "pdh_raw_error", "pdh_close_error"}:
            assert native.pdh_open_calls == 1
            assert native.pdh_close_calls == 1

    # Partial initialization: second counter add fails and the opened query is closed.
    native = FakeNative()
    native.pdh_add_error = OSError("pdh add failure")
    native.pdh_add_error_at = 2
    with _probe(native) as probe:
        with pytest.raises(OSError):
            probe.sample(1)
    assert native.pdh_open_calls == 1
    assert len(native.pdh_added) == 2
    assert native.pdh_close_calls == 1


def test_pdh_cleanup_preserves_fatal_and_chains_ordinary_failures():
    # Direct session test: add failure with close failure combines and chains.
    native = FakeNative()
    native.pdh_add_error = OSError("add failed")
    native.pdh_add_error_at = 3
    native.pdh_close_error = OSError("close failed")
    api = FakePdhApi(native)
    with pytest.raises(OSError) as caught:
        with resources._PdhSession(api):
            pass
    assert isinstance(caught.value.__cause__, OSError)

    # Fatal primary add error keeps its identity and records cleanup failure note.
    native = FakeNative()
    fatal = MemoryError("primary memory failure")
    native.pdh_add_error = fatal
    native.pdh_add_error_at = 2
    native.pdh_close_error = OSError("close failed")
    api = FakePdhApi(native)
    with pytest.raises(MemoryError) as caught:
        with resources._PdhSession(api):
            pass
    assert caught.value is fatal
    assert any("cleanup failed" in note for note in getattr(caught.value, "__notes__", []))
    assert native.pdh_close_calls == 1

    # Fatal cleanup during ordinary primary failure is raised chained.
    native = FakeNative()
    native.pdh_add_error = OSError("add failed")
    native.pdh_add_error_at = 2
    cleanup_fatal = MemoryError("cleanup memory failure")
    native.pdh_close_error = cleanup_fatal
    api = FakePdhApi(native)
    with pytest.raises(MemoryError) as caught:
        with resources._PdhSession(api):
            pass
    assert caught.value is cleanup_fatal
    assert isinstance(caught.value.__cause__, OSError)

    # Fatal collect during HostProbe with failed close preserves primary identity.
    native = FakeNative()
    collect_fatal = MemoryError("collect memory failure")
    native.pdh_collect_error = collect_fatal
    native.pdh_close_error = OSError("close failed")
    with _probe(native) as probe:
        with pytest.raises(MemoryError) as caught:
            probe.sample(1)
        assert caught.value is collect_fatal
        with pytest.raises(RuntimeError):
            probe.sample(2)
    assert native.pdh_close_calls == 1

    # Cancellation (KeyboardInterrupt) is also preserved as primary identity.
    native = FakeNative()
    cancel = KeyboardInterrupt()
    native.pdh_collect_error = cancel
    native.pdh_close_error = OSError("close failed")
    with _probe(native) as probe:
        with pytest.raises(KeyboardInterrupt) as caught:
            probe.sample(1)
        assert caught.value is cancel


def test_pdh_ordinary_collect_failure_with_fatal_cleanup_raises_fatal_cleanup():
    native = FakeNative()
    native.pdh_collect_error = OSError("collect failed")
    cleanup_fatal = MemoryError("close memory failure")
    native.pdh_close_error = cleanup_fatal
    with _probe(native) as probe:
        with pytest.raises(MemoryError) as caught:
            probe.sample(1)
        assert caught.value is cleanup_fatal
        assert isinstance(caught.value.__cause__, OSError)


# ---------------------------------------------------------------------------
# NVML validation, accounting, mapping and cleanup
# ---------------------------------------------------------------------------


def test_nvml_validation_v2_reserved_and_mapping_faults():
    adapters, devices = _base_nvml()
    validated = resources._validate_nvml(devices, adapters)
    assert len(validated) == 1
    memory = validated[0]
    assert memory == resources.NvidiaMemory(
        vendor_id=0x10DE,
        device_id=0x2820,
        subsystem_id=0x13DA1462,
        pci_domain=0,
        pci_bus=1,
        pci_device=0,
        luid_high=0,
        luid_low=0x100,
        total_bytes=8_000_000_000,
        reserved_bytes=250_000_000,
        free_bytes=5_000_000_000,
        used_bytes=2_750_000_000,
    )
    assert dataclasses.is_dataclass(memory)

    record = devices[0]
    malformed = [
        None,
        [],
        (),
        (record,) * 5,
        (record, record),
        (record, record, record, record, record),
        ("bad-record",),
        (dataclasses.replace(record, memory_version=40 | (1 << 24)),),
        (dataclasses.replace(record, memory_version=0),),
        (dataclasses.replace(record, memory_version=True),),
        (dataclasses.replace(record, memory_version=1 << 32),),
        (dataclasses.replace(record, vendor_id=0x8086),),
        (dataclasses.replace(record, vendor_id=0x10DE, device_id=0xA7A0),),
        (dataclasses.replace(record, subsystem_id=0x13DA1463),),
        (dataclasses.replace(record, vendor_id=-1),),
        (dataclasses.replace(record, device_id=0x10000),),
        (dataclasses.replace(record, subsystem_id=1 << 32),),
        (dataclasses.replace(record, pci_domain=-1),),
        (dataclasses.replace(record, pci_bus=True),),
        (dataclasses.replace(record, pci_device=1 << 32),),
        (dataclasses.replace(record, total_bytes=0, reserved_bytes=0, free_bytes=0, used_bytes=0),),
        (dataclasses.replace(record, total_bytes=-1),),
        (dataclasses.replace(record, reserved_bytes=-1),),
        (dataclasses.replace(record, free_bytes=True),),
        (dataclasses.replace(record, used_bytes=1.0),),
        (dataclasses.replace(record, total_bytes=1 << 64),),
        # v1-style accounting where reserved is not separated from total.
        (
            dataclasses.replace(
                record,
                total_bytes=8_000_000_000,
                reserved_bytes=250_000_000,
                free_bytes=5_000_000_000,
                used_bytes=3_000_000_000,
            ),
        ),
        # Reserved dropped/added mismatch of one byte.
        (dataclasses.replace(record, free_bytes=5_000_000_001),),
        (dataclasses.replace(record, reserved_bytes=250_000_001),),
    ]
    for raw_devices in malformed:
        with pytest.raises(OSError):
            resources._validate_nvml(raw_devices, adapters)
    with pytest.raises(OSError):
        resources._validate_nvml(devices, ())


def test_nvml_session_malformed_and_duplicate_replies():
    class Api:
        def __init__(self, count, handles, pci, memory):
            self.count_value = count
            self.handles = handles
            self.pci_value = pci
            self.memory_value = memory
            self.shutdowns = 0

        def init(self):
            return None

        def shutdown(self):
            self.shutdowns += 1

        def count(self):
            return self.count_value

        def handle(self, index):
            return self.handles[index]

        def pci(self, handle):
            return self.pci_value

        def memory(self, handle):
            return self.memory_value

    good_pci = (0, 1, 0, 0x282010DE, 0x13DA1462)
    good_memory = (resources._NVML_MEMORY_V2_VERSION, 8000, 200, 5000, 2800)
    for api in (
        Api(0, [], good_pci, good_memory),
        Api(5, [1, 2, 3, 4, 5], good_pci, good_memory),
        Api(True, [1], good_pci, good_memory),
        Api(2, [7, 7], good_pci, good_memory),
        Api(1, [0], good_pci, good_memory),
        Api(1, [7], list(good_pci), good_memory),
        Api(1, [7], (0, 1, 0, "bad", 0x13DA1462), good_memory),
        Api(1, [7], (0, 1, 0, -1, 0x13DA1462), good_memory),
        Api(1, [7], good_pci, list(good_memory)),
        Api(1, [7], good_pci, (resources._NVML_MEMORY_V2_VERSION, 8000, 200, 5000)),
    ):
        with pytest.raises(OSError):
            with resources._NvmlSession(api) as session:
                session.query()
        assert api.shutdowns == 1


def test_nvml_session_errors_partial_cleanup_and_hostprobe_mapping():
    error_cases = [
        ("nvml_session_error", OSError("nvml session failure")),
        ("nvml_init_error", OSError("nvml init failure")),
        ("nvml_query_error", OSError("nvml query failure")),
        ("nvml_pci_error", OSError("nvml pci failure")),
        ("nvml_memory_error", OSError("nvml memory failure")),
        ("nvml_shutdown_error", OSError("nvml shutdown failure")),
    ]
    for attribute, error in error_cases:
        native = FakeNative()
        setattr(native, attribute, error)
        with _probe(native) as probe:
            with pytest.raises(OSError):
                probe.sample(1)
            before = native.call_vector()
            with pytest.raises(RuntimeError):
                probe.sample(2)
            assert native.call_vector() == before
        if attribute == "nvml_init_error":
            assert native.nvml_init_calls == 1
            assert native.nvml_shutdown_calls == 0
        elif attribute in {"nvml_query_error", "nvml_pci_error", "nvml_memory_error", "nvml_shutdown_error"}:
            assert native.nvml_init_calls == 1
            assert native.nvml_shutdown_calls == 1

    # HostProbe integration rejects v2 reserved accounting and wrong mapping failures.
    for bad_record in (
        dataclasses.replace(_valid_nvml_record(_validated_adapters()), used_bytes=3_000_000_000),
        dataclasses.replace(_valid_nvml_record(_validated_adapters()), subsystem_id=1),
        dataclasses.replace(
            _valid_nvml_record(_validated_adapters()),
            memory_version=resources._NVML_MEMORY_V2_VERSION - 1,
        ),
    ):
        native = FakeNative()
        native.nvml_devices = (bad_record,)
        with _probe(native) as probe:
            with pytest.raises(OSError):
                probe.sample(1)
            before = native.call_vector()
            with pytest.raises(RuntimeError):
                probe.sample(2)
            assert native.call_vector() == before

    # Fatal init preserves identity; no shutdown is attempted.
    native = FakeNative()
    init_fatal = MemoryError("nvml init memory failure")
    native.nvml_init_error = init_fatal
    with _probe(native) as probe:
        with pytest.raises(MemoryError) as caught:
            probe.sample(1)
        assert caught.value is init_fatal
    assert native.nvml_shutdown_calls == 0

    # Fatal query with failed shutdown preserves fatal query identity and attempts shutdown.
    native = FakeNative()
    query_fatal = MemoryError("nvml query memory failure")
    native.nvml_query_error = query_fatal
    native.nvml_shutdown_error = OSError("shutdown failed")
    with _probe(native) as probe:
        with pytest.raises(MemoryError) as caught:
            probe.sample(1)
        assert caught.value is query_fatal
        assert any("cleanup failed" in note for note in getattr(caught.value, "__notes__", []))
    assert native.nvml_shutdown_calls == 1

    # Ordinary query error with fatal shutdown raises the fatal cleanup chained.
    native = FakeNative()
    native.nvml_query_error = OSError("query failed")
    shutdown_fatal = MemoryError("shutdown memory failure")
    native.nvml_shutdown_error = shutdown_fatal
    with _probe(native) as probe:
        with pytest.raises(MemoryError) as caught:
            probe.sample(1)
        assert caught.value is shutdown_fatal
        assert isinstance(caught.value.__cause__, OSError)
    assert native.nvml_shutdown_calls == 1

    # Direct session partial initialization: query failure still calls shutdown once.
    native = FakeNative()
    native.nvml_query_error = OSError("query failed")
    api = FakeNvmlApi(native)
    with pytest.raises(OSError):
        with resources._NvmlSession(api) as session:
            session.query()
    assert native.nvml_init_calls == 1
    assert native.nvml_shutdown_calls == 1


# ---------------------------------------------------------------------------
# Timing, provider errors, no retry/fallback and repeated use
# ---------------------------------------------------------------------------


def test_monotonic_timing_validation_equal_and_regression():
    # Equal start/end and equal readings across samples are legal.
    native = FakeNative()
    clock = Clock([5.0, 5.0, 5.0, 5.0])
    with _probe(native, clock) as probe:
        first = probe.sample(1)
        second = probe.sample(2)
    assert (first.collection_start, first.collection_end) == (5.0, 5.0)
    assert (second.collection_start, second.collection_end) == (5.0, 5.0)
    assert clock.calls == 4

    # Integer clock readings become finite floats.
    native = FakeNative()
    with _probe(native, Clock([1, 2])) as probe:
        observation = probe.sample(1)
    assert observation.collection_start == 1.0 and type(observation.collection_start) is float
    assert observation.collection_end == 2.0 and type(observation.collection_end) is float

    # Invalid start readings fail before provider calls and preserve fatal identities.
    for bad in (math.nan, math.inf, -math.inf, True, "1", None, 10**400):
        native = FakeNative()
        with _probe(native, Clock([bad])) as probe:
            with pytest.raises(OSError):
                probe.sample(1)
            assert native.call_vector() == FakeNative().call_vector()
            with pytest.raises(RuntimeError):
                probe.sample(2)
    for error in (OSError("clock os error"), MemoryError("clock memory"), KeyboardInterrupt()):
        native = FakeNative()
        def raise_error(error=error):
            raise error
        with _probe(native, raise_error) as probe:
            with pytest.raises(type(error)) as caught:
                probe.sample(1)
            assert caught.value is error
            assert native.call_vector() == FakeNative().call_vector()
    # Clock raising ordinary non-OSError is wrapped into OSError.
    native = FakeNative()
    def bad_clock():
        raise RuntimeError("clock failure")
    with _probe(native, bad_clock) as probe:
        with pytest.raises(OSError) as caught:
            probe.sample(1)
        assert isinstance(caught.value.__cause__, RuntimeError)
        assert native.call_vector() == FakeNative().call_vector()

    # End before start is rejected.
    native = FakeNative()
    with _probe(native, Clock([2.0, 1.999])) as probe:
        with pytest.raises(OSError):
            probe.sample(1)
        with pytest.raises(RuntimeError):
            probe.sample(2)

    # Start regression across samples is rejected before provider calls in the second sample.
    native = FakeNative()
    clock = Clock([0.0, 1.0, 0.5, 2.0])
    with _probe(native, clock) as probe:
        first = probe.sample(1)
        snapshot_after_first = native.call_vector()
        with pytest.raises(OSError):
            probe.sample(2)
        assert native.call_vector() == snapshot_after_first
        with pytest.raises(RuntimeError):
            probe.sample(3)
        assert first.collection_end == 1.0


def test_provider_error_fail_closed_no_retry_or_fallback():
    base = _validated_adapters()
    native = FakeNative()
    native.pdh_snapshot = _make_snapshot(base, stamp=1000)
    with _probe(native, SteppingClock()) as probe:
        first = probe.sample(1)
        first_copy = dataclasses.astuple(first)
        native.host_memory_error = OSError("memory provider failed")
        with pytest.raises(OSError):
            probe.sample(2)
        failed_vector = native.call_vector()
        with pytest.raises(RuntimeError):
            probe.sample(3)
        assert native.call_vector() == failed_vector
        assert dataclasses.astuple(first) == first_copy
        # Provider failure must not have advanced _next_sequence.
        assert probe._next_sequence == 2
        assert probe._last_end == first.collection_end
        assert probe._last_pdh_stamp == 1000

    for attribute in (
        "host_memory_error",
        "volume_error",
        "adapter_error",
        "pdh_session_error",
        "nvml_session_error",
    ):
        native = FakeNative()
        setattr(native, attribute, OSError("provider failed"))
        with _probe(native) as probe:
            with pytest.raises(OSError):
                probe.sample(1)
            before = native.call_vector()
            with pytest.raises(RuntimeError):
                probe.sample(2)
            assert native.call_vector() == before


def test_repeated_use_balances_sessions_and_never_reuses_after_exit():
    native = FakeNative()
    adapters = _validated_adapters()
    native.pdh_snapshot = _make_snapshot(adapters, stamp=1000)
    clock = SteppingClock(start=0.0, step=0.1)
    with _probe(native, clock) as probe:
        observations = [probe.sample(index) for index in range(1, 6)]
    assert [observation.sequence for observation in observations] == [1, 2, 3, 4, 5]
    assert native.host_memory_calls == 5
    assert native.volume_calls == 5
    assert native.adapter_calls == 5
    assert native.pdh_session_calls == 5
    assert native.pdh_open_calls == 5
    assert native.pdh_close_calls == 5
    assert native.nvml_session_calls == 5
    assert native.nvml_init_calls == 5
    assert native.nvml_shutdown_calls == 5
    assert len(native.pdh_added) == 15
    before = native.call_vector()
    with pytest.raises(RuntimeError):
        probe.sample(6)
    assert native.call_vector() == before


# ---------------------------------------------------------------------------
# Unsupported host and explicit host smoke (not collected by pytest)
# ---------------------------------------------------------------------------


def test_unsupported_host_fails_closed_before_native(monkeypatch):
    native = FakeNative()
    probe = resources.HostProbe(_native=native, _clock=SteppingClock())
    monkeypatch.setattr(resources.sys, "platform", "linux")
    with pytest.raises(OSError):
        with probe:
            pass
    assert native.call_vector() == FakeNative().call_vector()
    with pytest.raises(RuntimeError):
        probe.__enter__()


def test_nvml_mapped_inventory_changes_rejected_usage_variation_allowed():
    adapters = _validated_adapters()
    record = _valid_nvml_record(adapters)
    changes = [
        dataclasses.replace(record, pci_bus=record.pci_bus + 1),
        dataclasses.replace(record, pci_domain=record.pci_domain + 1),
        dataclasses.replace(record, pci_device=record.pci_device + 1),
        dataclasses.replace(
            record, total_bytes=record.total_bytes + 1, free_bytes=record.free_bytes + 1
        ),
        dataclasses.replace(
            record, total_bytes=record.total_bytes - 1, free_bytes=record.free_bytes - 1
        ),
    ]
    for changed in changes:
        native = FakeNative()
        with _probe(native) as probe:
            first = probe.sample(1)
            first_state = dataclasses.astuple(first)
            native.nvml_devices = (changed,)
            with pytest.raises(OSError):
                probe.sample(2)
            with pytest.raises(RuntimeError):
                probe.sample(3)
            assert dataclasses.astuple(first) == first_state
            assert probe._next_sequence == 2

    native = FakeNative()
    changed_usage = dataclasses.replace(
        record,
        reserved_bytes=300_000_000,
        used_bytes=2_700_000_000,
        free_bytes=5_000_000_000,
    )
    with _probe(native) as probe:
        first = probe.sample(1)
        native.nvml_devices = (changed_usage,)
        second = probe.sample(2)
    assert first.nvidia[0].total_bytes == second.nvidia[0].total_bytes == 8_000_000_000
    assert (second.nvidia[0].reserved_bytes, second.nvidia[0].used_bytes, second.nvidia[0].free_bytes) == (
        300_000_000,
        2_700_000_000,
        5_000_000_000,
    )


def test_reentrant_nested_inactive_faulted_publication_rejected():
    # Direct recursive publication attempt while an outer sample is in progress.
    native = FakeNative()
    with _probe(native) as probe:
        probe.sample(1)
        original = native.host_memory
        captured = []

        def nested():
            native.host_memory = original
            try:
                probe.sample(2)
            except BaseException as exc:
                captured.append(exc)
            else:
                captured.append(None)
            return original()

        native.host_memory = nested
        state_end = probe._last_end
        with pytest.raises(RuntimeError):
            probe.sample(2)
        assert captured and isinstance(captured[0], RuntimeError)
        assert probe._next_sequence == 2
        assert probe._last_end == state_end
        with pytest.raises(RuntimeError):
            probe.sample(3)

    # Nested invalid sequence attempt must still poison the outer sample.
    native = FakeNative()
    with _probe(native) as probe:
        probe.sample(1)
        original = native.host_memory
        captured = []

        def nested_error():
            native.host_memory = original
            try:
                probe.sample(3)
            except BaseException as exc:
                captured.append(exc)
            else:
                captured.append(None)
            return original()

        native.host_memory = nested_error
        with pytest.raises((RuntimeError, OSError)):
            probe.sample(2)
        assert captured and captured[0] is not None
        assert probe._next_sequence == 2
        with pytest.raises(RuntimeError):
            probe.sample(3)

    # Closing the context during an ongoing collection rejects publication.
    native = FakeNative()
    with _probe(native) as probe:
        probe.sample(1)
        original = native.host_memory

        def nested_close():
            native.host_memory = original
            probe.__exit__(None, None, None)
            return original()

        native.host_memory = nested_close
        with pytest.raises((RuntimeError, OSError)):
            probe.sample(2)
        assert probe._next_sequence == 2
        with pytest.raises(RuntimeError):
            probe.sample(3)


def test_partial_native_acquisition_releases_once_and_preserves_fatal(monkeypatch):
    # Factory out-parameter written before fatal interruption: release exactly once.
    releases = []
    fatal = KeyboardInterrupt("synthetic-factory")

    def acquire(ptr, value):
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0] = value
        raise fatal

    dx = object.__new__(resources._WinDxgi)
    dx._iid = bytes(16)
    dx._release_proto = None
    dx._enum_proto = None
    dx._desc_proto = None
    dx._create = lambda *args: acquire(args[-1], 41)
    monkeypatch.setattr(resources, "_com_call", lambda *args: acquire(args[-1], 42))
    monkeypatch.setattr(resources, "_com_release", lambda value, proto: releases.append(value))
    with pytest.raises(KeyboardInterrupt) as caught:
        dx.enumerate()
    assert caught.value is fatal
    assert releases == [41]

    # Adapter out-parameter written before fatal interruption: release adapter then factory.
    releases = []
    adapter_fatal = KeyboardInterrupt("synthetic-adapter")

    def acquire_adapter(ptr, value):
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0] = value
        if value == 41:
            return 0
        raise adapter_fatal

    dx = object.__new__(resources._WinDxgi)
    dx._iid = bytes(16)
    dx._release_proto = None
    dx._enum_proto = None
    dx._desc_proto = None
    dx._create = lambda *args: acquire_adapter(args[-1], 41)
    monkeypatch.setattr(
        resources, "_com_call", lambda *args: acquire_adapter(args[-1], 42)
    )
    monkeypatch.setattr(resources, "_com_release", lambda value, proto: releases.append(value))
    with pytest.raises(KeyboardInterrupt) as caught:
        dx.enumerate()
    assert caught.value is adapter_fatal
    assert releases == [42, 41]

    # Query out-parameter written before fatal interruption: close exactly once.
    releases = []
    query_fatal = KeyboardInterrupt("synthetic-query")

    class Api:
        def PdhOpenQueryW(self, *args):
            ctypes.cast(args[-1], ctypes.POINTER(ctypes.c_void_p))[0] = 45
            raise query_fatal

        def PdhCloseQuery(self, handle):
            releases.append(handle.value)
            return 0

    pdh = object.__new__(resources._WinPdh)
    pdh._lib = Api()
    with pytest.raises(KeyboardInterrupt) as caught:
        pdh.open_query()
    assert caught.value is query_fatal
    assert releases == [45]

    # Cleanup failure during fatal acquisition preserves primary identity and never
    # formats the arbitrary cleanup exception while releasing exactly once.
    class HostileError(OSError):
        def __str__(self):
            raise AssertionError("arbitrary cleanup error was formatted")

    releases = []
    hostile_fatal = KeyboardInterrupt("synthetic-hostile")

    def hostile_release(value, proto):
        releases.append(value)
        raise HostileError("hostile")

    dx = object.__new__(resources._WinDxgi)
    dx._iid = bytes(16)
    dx._release_proto = None
    dx._enum_proto = None
    dx._desc_proto = None
    dx._create = lambda *args: acquire_factory_hostile(args[-1], 41, hostile_fatal)
    monkeypatch.setattr(resources, "_com_release", hostile_release)
    with pytest.raises(KeyboardInterrupt) as caught:
        dx.enumerate()
    assert caught.value is hostile_fatal
    assert releases == [41]
    assert any("cleanup failed" in note for note in getattr(caught.value, "__notes__", []))


def acquire_factory_hostile(ptr, value, fatal):
    ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0] = 41
    raise fatal


def test_pdh_bracket_timestamp_validation():
    adapters = _validated_adapters()

    # Without an explicit bracket, strict raw==query equality is required.
    assert resources._validate_pdh(
        _snapshot_with_raw(adapters, query=1000, raw=1000), adapters
    )
    for without_bracket in (
        _snapshot_with_raw(adapters, query=1000, raw=1001),
        _snapshot_with_raw(adapters, query=1000, raw=999),
    ):
        with pytest.raises(OSError):
            resources._validate_pdh(without_bracket, adapters)

    # Unstamped zero timestamps are rejected even when equal.
    with pytest.raises(OSError):
        resources._validate_pdh(_snapshot_with_raw(adapters, query=0, raw=0), adapters)

    # Positive ordered local/UTC bracket allows a unanimous raw stamp >= query.
    bracket = _zero_offset_bracket(1000, 2000)
    accepted = [
        _snapshot_with_raw(adapters, query=1100, raw=1500, bracket=bracket),
        _snapshot_with_raw(adapters, query=1000, raw=2000, bracket=bracket),
        _snapshot_with_raw(adapters, query=1500, raw=1500, bracket=_zero_offset_bracket(1400, 1600)),
        _snapshot_with_raw(adapters, query=1500, raw=1500, bracket=_zero_offset_bracket(1500, 1500)),
    ]
    for snapshot in accepted:
        reading = resources._validate_pdh(snapshot, adapters)
        assert len(reading) == 3

    offset_bracket = resources._PdhBracket(
        local_before=1_036_000_000,
        local_after=1_036_001_000,
        utc_before=1_000_000,
        utc_after=1_001_000,
    )
    resources._validate_pdh(
        _snapshot_with_raw(adapters, query=1_036_000_100, raw=1_036_000_900, bracket=offset_bracket),
        adapters,
    )

    # Single-counter differing raw timestamp is not unanimous.
    base = _snapshot_with_raw(adapters, query=1100, raw=1500, bracket=bracket)
    single_counter = dataclasses.replace(
        base,
        committed_raw=(
            resources._PdhRawItem(
                base.committed_raw[0].name,
                0,
                1501,
                base.committed_raw[0].value,
            ),
            *base.committed_raw[1:],
        ),
    )
    with pytest.raises(OSError):
        resources._validate_pdh(single_counter, adapters)

    invalid_brackets = [
        "not-a-bracket",
        object(),
        resources._PdhBracket(local_before=0, local_after=2000, utc_before=1000, utc_after=2000),
        resources._PdhBracket(local_before=2000, local_after=1000, utc_before=2000, utc_after=1000),
        resources._PdhBracket(local_before=1000, local_after=2000, utc_before=1000, utc_after=1000),
        resources._PdhBracket(local_before=1000, local_after=2000, utc_before=0, utc_after=1000),
        resources._PdhBracket(local_before=1000, local_after=2000, utc_before=1000, utc_after=2001),
        resources._PdhBracket(local_before=1000, local_after=2000, utc_before=1000, utc_after=3000),
        resources._PdhBracket(local_before=True, local_after=2000, utc_before=1000, utc_after=2000),
        resources._PdhBracket(local_before=1000, local_after=2000.0, utc_before=1000, utc_after=2000),
        resources._PdhBracket(local_before=1000, local_after=2000, utc_before=-1, utc_after=2000),
    ]
    for bad_bracket in invalid_brackets:
        snapshot = _snapshot_with_raw(
            adapters, query=1500, raw=1600, bracket=bad_bracket
        )
        with pytest.raises(OSError):
            resources._validate_pdh(snapshot, adapters)

    out_of_order = [
        _snapshot_with_raw(adapters, query=900, raw=1500, bracket=bracket),
        _snapshot_with_raw(adapters, query=1500, raw=2500, bracket=bracket),
        _snapshot_with_raw(adapters, query=1600, raw=1500, bracket=bracket),
        _snapshot_with_raw(adapters, query=2100, raw=2200, bracket=bracket),
    ]
    for snapshot in out_of_order:
        with pytest.raises(OSError):
            resources._validate_pdh(snapshot, adapters)


def test_pdh_hostprobe_bracket_retention_nonregression_and_stale():
    adapters = _validated_adapters()
    native = FakeNative()
    native.pdh_snapshot = _snapshot_with_raw(adapters, query=1100, raw=1500)
    native.pdh_bracket = _zero_offset_bracket(1000, 2000)
    with _probe(native, SteppingClock()) as probe:
        first = probe.sample(1)
        assert first.pdh_query_timestamp == 1100
        assert first.pdh_raw_timestamp == 1500
        assert probe._last_pdh_stamp == 1100
        assert probe._last_pdh_raw_stamp == 1500
        native.pdh_snapshot = _snapshot_with_raw(adapters, query=1100, raw=1500)
        native.pdh_bracket = _zero_offset_bracket(1000, 2000)
        second = probe.sample(2)
        assert second.pdh_query_timestamp == 1100
        assert second.pdh_raw_timestamp == 1500

    # Query stamp regression is rejected.
    native = FakeNative()
    native.pdh_snapshot = _snapshot_with_raw(adapters, query=1100, raw=1500)
    native.pdh_bracket = _zero_offset_bracket(1000, 2000)
    with _probe(native, SteppingClock()) as probe:
        probe.sample(1)
        native.pdh_snapshot = _snapshot_with_raw(adapters, query=1099, raw=1500)
        native.pdh_bracket = _zero_offset_bracket(1000, 2000)
        with pytest.raises(OSError):
            probe.sample(2)
        with pytest.raises(RuntimeError):
            probe.sample(3)

    # Unanimous raw stamp regression is rejected independently.
    native = FakeNative()
    native.pdh_snapshot = _snapshot_with_raw(adapters, query=1100, raw=1500)
    native.pdh_bracket = _zero_offset_bracket(1000, 2000)
    with _probe(native, SteppingClock()) as probe:
        probe.sample(1)
        native.pdh_snapshot = _snapshot_with_raw(adapters, query=1100, raw=1499)
        native.pdh_bracket = _zero_offset_bracket(1000, 2000)
        with pytest.raises(OSError):
            probe.sample(2)
        with pytest.raises(RuntimeError):
            probe.sample(3)

    # No-bracket fixture snapshots retain strict equality in HostProbe too.
    native = FakeNative()
    native.pdh_snapshot = _snapshot_with_raw(adapters, query=1100, raw=1500)
    with _probe(native, SteppingClock()) as probe:
        with pytest.raises(OSError):
            probe.sample(1)

    # Stale acquisition metadata is cleared before collection and never reused.
    class StaleApi:
        def __init__(self):
            self.pending = _zero_offset_bracket(1000, 2000)
            self.events = []
            self.base = _snapshot_with_raw(adapters, query=1100, raw=1500)
            self.counter = 0

        def open_query(self):
            return 11

        def add_counter(self, query, path):
            self.counter += 1
            return 20 + self.counter

        def close_query(self, query):
            return None

        def take_bracket(self):
            self.events.append("take")
            value = self.pending
            self.pending = None
            return value

        def collect_time(self, query):
            self.events.append("collect")
            return 1100

        def formatted(self, handle):
            return (
                self.base.dedicated_formatted,
                self.base.shared_formatted,
                self.base.committed_formatted,
            )[handle - 21]

        def raw(self, handle):
            return (
                self.base.dedicated_raw,
                self.base.shared_raw,
                self.base.committed_raw,
            )[handle - 21]

    api = StaleApi()
    with resources._PdhSession(api) as session:
        snapshot = session.collect()
    assert api.events == ["take", "collect", "take"]
    assert snapshot.bracket is None
    with pytest.raises(OSError):
        resources._validate_pdh(snapshot, adapters)

    pdh = object.__new__(resources._WinPdh)
    pending = _zero_offset_bracket(1000, 2000)
    pdh._pending_bracket = pending
    assert pdh.take_bracket() is pending
    assert pdh.take_bracket() is None


def test_winpdh_native_bracket_capture():
    class Collector:
        def __init__(self):
            self.calls = 0
            self.rc = 0
            self.stamp = 1500
            self.error = None

        def PdhCollectQueryDataWithTime(self, query, stamp_ptr):
            self.calls += 1
            if self.error is not None:
                raise self.error
            if self.rc == 0:
                ctypes.cast(stamp_ptr, ctypes.POINTER(ctypes.c_longlong))[0] = self.stamp
            return self.rc

    class FakeTime:
        def __init__(self, pairs):
            self.pairs = list(pairs)
            self.calls = 0
            self.error = None
            self.error_at = None

        def now(self):
            self.calls += 1
            if self.error_at == self.calls:
                raise self.error
            return self.pairs.pop(0)

    collector = Collector()
    fake_time = FakeTime([(1000, 1100), (2000, 2100)])
    pdh = object.__new__(resources._WinPdh)
    pdh._lib = collector
    pdh._time = fake_time
    pdh._pending_bracket = None
    assert pdh.collect_time(77) == 1500
    assert collector.calls == 1 and fake_time.calls == 2
    bracket = pdh.take_bracket()
    assert bracket == resources._PdhBracket(
        local_before=1100,
        local_after=2100,
        utc_before=1000,
        utc_after=2000,
    )
    assert pdh.take_bracket() is None
    adapters = _validated_adapters()
    resources._validate_pdh(
        _snapshot_with_raw(adapters, query=1500, raw=1600, bracket=bracket), adapters
    )

    # Clock failure before PDH collection prevents the native call.
    before_fatal = MemoryError("clock-before")
    time_before = FakeTime([])
    time_before.error = before_fatal
    time_before.error_at = 1
    collector_before = Collector()
    pdh = object.__new__(resources._WinPdh)
    pdh._lib = collector_before
    pdh._time = time_before
    pdh._pending_bracket = None
    with pytest.raises(MemoryError) as caught:
        pdh.collect_time(77)
    assert caught.value is before_fatal
    assert collector_before.calls == 0
    assert pdh.take_bracket() is None

    # PDH fatal error propagates unchanged and leaves no acquisition bracket.
    pdh_fatal = KeyboardInterrupt("pdh-call")
    collector_fatal = Collector()
    collector_fatal.error = pdh_fatal
    time_fatal = FakeTime([(1000, 1100)])
    pdh = object.__new__(resources._WinPdh)
    pdh._lib = collector_fatal
    pdh._time = time_fatal
    pdh._pending_bracket = None
    with pytest.raises(KeyboardInterrupt) as caught:
        pdh.collect_time(77)
    assert caught.value is pdh_fatal
    assert collector_fatal.calls == 1 and time_fatal.calls == 1
    assert pdh.take_bracket() is None

    # PDH status error rejects with no bracket.
    collector_rc = Collector()
    collector_rc.rc = -1
    time_rc = FakeTime([(1000, 1100)])
    pdh = object.__new__(resources._WinPdh)
    pdh._lib = collector_rc
    pdh._time = time_rc
    pdh._pending_bracket = None
    with pytest.raises(OSError):
        pdh.collect_time(77)
    assert pdh.take_bracket() is None

    # Clock failure after PDH collection rejects with no bracket.
    after_error = OSError("clock-after")
    time_after = FakeTime([(1000, 1100)])
    time_after.error = after_error
    time_after.error_at = 2
    collector_after = Collector()
    pdh = object.__new__(resources._WinPdh)
    pdh._lib = collector_after
    pdh._time = time_after
    pdh._pending_bracket = None
    with pytest.raises(OSError) as caught:
        pdh.collect_time(77)
    assert caught.value is after_error
    assert collector_after.calls == 1 and time_after.calls == 2
    assert pdh.take_bracket() is None


def test_pdh_name_and_array_bounds():
    name = "luid_0x00000000_0x00000100_phys_0"
    payload = name.encode("utf-16-le") + b"\x00\x00"
    region = ctypes.create_string_buffer(b"\x00\x00" + payload + b"\x00" * 8)
    base = ctypes.addressof(region)
    pointer = base + 2
    assert resources._bounded_pdh_name(pointer, base, 2 + len(payload)) == name
    with pytest.raises(OSError):
        resources._bounded_pdh_name(pointer, base, 2 + len(payload) - 2)
    with pytest.raises(OSError):
        resources._bounded_pdh_name(base + 1, base, 2 + len(payload))
    with pytest.raises(OSError):
        resources._bounded_pdh_name(pointer, base, 0)
    with pytest.raises(OSError):
        resources._bounded_pdh_name(0, base, ctypes.sizeof(region))
    with pytest.raises(OSError):
        resources._bounded_pdh_name(base + ctypes.sizeof(region), base, ctypes.sizeof(region))
    other = ctypes.create_unicode_buffer("x")
    with pytest.raises(OSError):
        resources._bounded_pdh_name(ctypes.addressof(other), base, ctypes.sizeof(region))
    long_name = ctypes.create_unicode_buffer("x" * 70)
    long_base = ctypes.addressof(long_name)
    with pytest.raises(OSError):
        resources._bounded_pdh_name(long_base, long_base, ctypes.sizeof(long_name))

    def build_formatted(pointer_override=None):
        item_size = ctypes.sizeof(resources._PDH_FMT_ITEM)
        local_payload = name.encode("utf-16-le") + b"\x00\x00"
        total = item_size + len(local_payload)
        buffer = ctypes.create_string_buffer(total)
        address = ctypes.addressof(buffer)
        item = ctypes.cast(buffer, ctypes.POINTER(resources._PDH_FMT_ITEM))
        item[0].name = address + item_size if pointer_override is None else pointer_override
        item[0].value.status = 0
        item[0].value.value = 123
        ctypes.memmove(address + item_size, local_payload, len(local_payload))
        return buffer, total

    buffer, total = build_formatted()
    assert resources._decode_formatted_items(buffer, total, 1) == (
        resources._PdhItem(name=name, status=0, value=123),
    )
    with pytest.raises(OSError):
        resources._decode_formatted_items(buffer, total - 2, 1)
    with pytest.raises(OSError):
        resources._decode_formatted_items(buffer, ctypes.sizeof(buffer) + 1, 1)
    with pytest.raises(OSError):
        resources._decode_formatted_items(buffer, total, 0)
    with pytest.raises(OSError):
        resources._decode_formatted_items(buffer, total, 5)
    with pytest.raises(OSError):
        resources._decode_formatted_items(buffer, ctypes.sizeof(resources._PDH_FMT_ITEM) - 1, 1)

    other_buffer = ctypes.create_string_buffer(16)
    outside_buffer, _ = build_formatted(ctypes.addressof(other_buffer))
    with pytest.raises(OSError):
        resources._decode_formatted_items(outside_buffer, total, 1)

    odd_buffer, _ = build_formatted(
        ctypes.addressof(ctypes.create_string_buffer(total)) + 1
    )
    with pytest.raises(OSError):
        resources._decode_formatted_items(odd_buffer, total, 1)

    def build_raw(pointer_override=None):
        item_size = ctypes.sizeof(resources._PDH_RAW_ITEM)
        local_payload = name.encode("utf-16-le") + b"\x00\x00"
        total = item_size + len(local_payload)
        buffer = ctypes.create_string_buffer(total)
        address = ctypes.addressof(buffer)
        item = ctypes.cast(buffer, ctypes.POINTER(resources._PDH_RAW_ITEM))
        item[0].name = address + item_size if pointer_override is None else pointer_override
        item[0].value.status = 0
        item[0].value.time_low = 0x55667788
        item[0].value.time_high = 0x11223344
        item[0].value.first = 456
        ctypes.memmove(address + item_size, local_payload, len(local_payload))
        return buffer, total

    raw_buffer, raw_total = build_raw()
    assert resources._decode_raw_items(raw_buffer, raw_total, 1) == (
        resources._PdhRawItem(
            name=name,
            status=0,
            timestamp=0x1122334455667788,
            value=456,
        ),
    )
    with pytest.raises(OSError):
        resources._decode_raw_items(raw_buffer, raw_total - 2, 1)
    with pytest.raises(OSError):
        resources._decode_raw_items(raw_buffer, ctypes.sizeof(raw_buffer) + 1, 1)
    raw_outside, _ = build_raw(ctypes.addressof(other_buffer))
    with pytest.raises(OSError):
        resources._decode_raw_items(raw_outside, raw_total, 1)


def test_winfiletime_conversions_validated():
    class FakeKernel:
        def __init__(self, utc, local, ok=True):
            self.utc = utc
            self.local = local
            self.ok = ok
            self.calls = []

        def GetSystemTimeAsFileTime(self, ptr):
            self.calls.append("get")
            if self.utc is not None:
                ctypes.cast(ptr, ctypes.POINTER(ctypes.c_ulonglong))[0] = self.utc

        def FileTimeToLocalFileTime(self, utc_ptr, local_ptr):
            self.calls.append("convert")
            if not self.ok:
                return 0
            if self.local is not None:
                ctypes.cast(local_ptr, ctypes.POINTER(ctypes.c_ulonglong))[0] = self.local
            return 1

    clock = object.__new__(resources._WinFileTime)
    clock._lib = FakeKernel(1000, 46000, ok=True)
    assert clock.now() == (1000, 46000)
    assert clock._lib.calls == ["get", "convert"]

    clock = object.__new__(resources._WinFileTime)
    clock._lib = FakeKernel(1000, 46000, ok=False)
    with pytest.raises(OSError):
        clock.now()

    clock = object.__new__(resources._WinFileTime)
    clock._lib = FakeKernel(0, 46000, ok=True)
    with pytest.raises(OSError):
        clock.now()

    clock = object.__new__(resources._WinFileTime)
    clock._lib = FakeKernel(1000, 0, ok=True)
    with pytest.raises(OSError):
        clock.now()


def _process_metrics():
    kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True, winmode=0x800)
    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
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

    kernel32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
        wintypes.DWORD,
    ]
    kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    kernel32.GetProcessHandleCount.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.GetProcessHandleCount.restype = wintypes.BOOL
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    counters = PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
    if not kernel32.K32GetProcessMemoryInfo(
        wintypes.HANDLE(-1), ctypes.byref(counters), counters.cb
    ):
        raise OSError("K32GetProcessMemoryInfo failed")
    handles = wintypes.DWORD(0)
    if not kernel32.GetProcessHandleCount(wintypes.HANDLE(-1), ctypes.byref(handles)):
        raise OSError("GetProcessHandleCount failed")
    return (
        int(counters.PeakWorkingSetSize),
        int(counters.PeakPagefileUsage),
        int(counters.PrivateUsage),
        int(handles.value),
    )


def run_host_smoke(rounds=12):
    """Explicit serial real-host read-only smoke; never collected by pytest."""
    if sys.platform != "win32":
        raise SystemExit("host smoke requires Windows")
    if rounds < 12:
        raise SystemExit("host smoke requires at least 12 collections")
    context_started = time.perf_counter()
    cold_with_enter_ms = None
    with resources.HostProbe() as probe:
        handles_before = _process_metrics()[3]
        handles_after_first = None
        durations_ms = []
        observations = []
        for sequence in range(1, rounds + 1):
            started = time.perf_counter()
            observation = probe.sample(sequence)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            durations_ms.append(elapsed_ms)
            observations.append(observation)
            if sequence == 1:
                cold_with_enter_ms = (time.perf_counter() - context_started) * 1000.0
                handles_after_first = _process_metrics()[3]
            assert observation.sequence == sequence
            assert 1 <= len(observation.wddm) <= 4
            assert len(observation.nvidia) == 1
            assert observation.collection_start <= observation.collection_end
            assert observation.pdh_query_timestamp > 0
            assert observation.pdh_raw_timestamp >= observation.pdh_query_timestamp
            assert all(
                reading.dedicated_usage_bytes >= 0
                and reading.shared_usage_bytes >= 0
                and reading.total_committed_bytes >= 0
                for reading in observation.wddm
            )
            nvidia = observation.nvidia[0]
            assert nvidia.total_bytes == (
                nvidia.free_bytes + nvidia.used_bytes + nvidia.reserved_bytes
            )
        handles_after_samples = _process_metrics()[3]
    handles_after_exit = _process_metrics()[3]
    peak_working_set, peak_commit, private_commit, _ = _process_metrics()
    warm = durations_ms[1:]
    stamps = [observation.pdh_query_timestamp for observation in observations]
    raw_stamps = [observation.pdh_raw_timestamp for observation in observations]
    print(
        "host smoke collections:", len(observations),
        "adapters:", len(observations[0].wddm),
        "nvidia:", len(observations[0].nvidia),
    )
    print(
        "cold QPC ms (first sample / context+first sample):",
        round(durations_ms[0], 4),
        round(cold_with_enter_ms, 4),
        "warm median/max QPC ms:",
        round(statistics.median(warm), 4),
        round(max(warm), 4),
    )
    print(
        "handles before/first/max/final:",
        handles_before,
        handles_after_first,
        max(handles_after_samples, handles_after_first, handles_before),
        handles_after_samples,
        "after exit:",
        handles_after_exit,
    )
    print(
        "peak working set bytes:", peak_working_set,
        "peak commit bytes:", peak_commit,
        "current private commit bytes:", private_commit,
    )
    print(
        "min available physical/commit/disk:",
        min(observation.host_memory.available_physical_bytes for observation in observations),
        min(observation.host_memory.available_commit_bytes for observation in observations),
        min(observation.volume.available_to_caller_bytes for observation in observations),
    )
    print(
        "distinct PDH query/raw stamps:", len(set(stamps)), len(set(raw_stamps)),
        "first/last geometry:",
        [
            (reading.adapter.vendor_id, reading.adapter.device_id, reading.adapter.luid_low)
            for reading in observations[-1].wddm
        ],
    )
    assert handles_after_first == handles_after_samples == handles_after_exit, (
        handles_after_first,
        handles_after_samples,
        handles_after_exit,
    )
    return {
        "cold_ms": durations_ms[0],
        "cold_with_enter_ms": cold_with_enter_ms,
        "warm_median_ms": statistics.median(warm),
        "warm_max_ms": max(warm),
        "handles": handles_after_samples,
        "distinct_query_stamps": len(set(stamps)),
        "distinct_raw_stamps": len(set(raw_stamps)),
    }


if __name__ == "__main__":
    if "--host-smoke" not in sys.argv:
        raise SystemExit("usage: python tests/test_attribution_resources.py --host-smoke")
    run_host_smoke()
