"""PRISM-TASK-0046 read-only Windows host resource provider for the separate observer.

Standard-library-only, read-only measurements: host physical/commit memory, the fixed E:
volume, fresh DXGI adapter inventory and WDDM GPU Adapter Memory counters, and NVML v2
memory for the unique physical NVIDIA adapter. Calls may block and must never run on the
watchdog path. There is no import-time provider work, no external command, no disk write and
no fallback to zero or a previous reading. Any collection or validation failure permanently
invalidates a HostProbe instance.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import math
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

__all__ = (
    "GpuAdapter",
    "HostMemory",
    "HostObservation",
    "HostProbe",
    "NvidiaMemory",
    "VolumeSpace",
    "WddmReading",
)

_VOLUME_ROOT = "E:\\"
_MAX_SEQUENCE = 49_152
_MAX_ADAPTERS = 4
_MAX_NAME_CHARS = 64
_PDH_BUFFER_BYTES = 16_384
_NVIDIA_VENDOR_ID = 0x10DE
_DXGI_FLAG_SOFTWARE = 0x2
_DXGI_ERROR_NOT_FOUND = 0x887A0002
_PDH_FMT_LARGE = 0x00000400
_MAX_U32 = 0xFFFFFFFF
_MAX_U64 = 0xFFFFFFFFFFFFFFFF
_MAX_I64 = 0x7FFFFFFFFFFFFFFF
_NVML_MEMORY_V2_VERSION = 40 | (2 << 24)  # sizeof(nvmlMemory_v2_t) | (2 << 24)
_FACTORY1_IID = "770aae78-f26f-4dba-a829-253c83d1b387"
_PDH_COUNTER_PATHS = (
    r"\GPU Adapter Memory(*)\Dedicated Usage",
    r"\GPU Adapter Memory(*)\Shared Usage",
    r"\GPU Adapter Memory(*)\Total Committed",
)


@dataclass(frozen=True, slots=True)
class HostMemory:
    available_physical_bytes: int
    total_physical_bytes: int
    available_commit_bytes: int
    total_commit_bytes: int


@dataclass(frozen=True, slots=True)
class VolumeSpace:
    available_to_caller_bytes: int
    total_bytes: int
    free_bytes: int


@dataclass(frozen=True, slots=True)
class GpuAdapter:
    luid_high: int
    luid_low: int
    pdh_instance: str
    vendor_id: int
    device_id: int
    subsystem_id: int
    revision: int
    flags: int
    dedicated_video_bytes: int
    dedicated_system_bytes: int
    shared_system_bytes: int


@dataclass(frozen=True, slots=True)
class WddmReading:
    adapter: GpuAdapter
    dedicated_usage_bytes: int
    shared_usage_bytes: int
    total_committed_bytes: int


@dataclass(frozen=True, slots=True)
class NvidiaMemory:
    vendor_id: int
    device_id: int
    subsystem_id: int
    pci_domain: int
    pci_bus: int
    pci_device: int
    luid_high: int
    luid_low: int
    total_bytes: int
    reserved_bytes: int
    free_bytes: int
    used_bytes: int


@dataclass(frozen=True, slots=True)
class HostObservation:
    sequence: int
    collection_start: float
    collection_end: float
    pdh_query_timestamp: int
    pdh_raw_timestamp: int
    host_memory: HostMemory
    volume: VolumeSpace
    wddm: tuple[WddmReading, ...]
    nvidia: tuple[NvidiaMemory, ...]


# Raw reply records returned by the Windows provider layer. Validation and HostProbe use
# these immutable records, so provider faults are tested through the same checks as live data.
@dataclass(frozen=True, slots=True)
class _AdapterRecord:
    luid_low: int
    luid_high: int
    vendor_id: int
    device_id: int
    subsystem_id: int
    revision: int
    dedicated_video_bytes: int
    dedicated_system_bytes: int
    shared_system_bytes: int
    flags: int


@dataclass(frozen=True, slots=True)
class _PdhItem:
    name: str
    status: int
    value: int


@dataclass(frozen=True, slots=True)
class _PdhRawItem:
    name: str
    status: int
    timestamp: int
    value: int


@dataclass(frozen=True, slots=True)
class _PdhBracket:
    local_before: int
    local_after: int
    utc_before: int
    utc_after: int


@dataclass(frozen=True, slots=True)
class _PdhSnapshot:
    timestamp: int
    dedicated_formatted: tuple[_PdhItem, ...]
    shared_formatted: tuple[_PdhItem, ...]
    committed_formatted: tuple[_PdhItem, ...]
    dedicated_raw: tuple[_PdhRawItem, ...]
    shared_raw: tuple[_PdhRawItem, ...]
    committed_raw: tuple[_PdhRawItem, ...]
    bracket: _PdhBracket | None = None


@dataclass(frozen=True, slots=True)
class _NvmlDeviceRecord:
    memory_version: int
    vendor_id: int
    device_id: int
    subsystem_id: int
    pci_domain: int
    pci_bus: int
    pci_device: int
    total_bytes: int
    reserved_bytes: int
    free_bytes: int
    used_bytes: int


def _require_exact_int(value: Any, label: str, low: int, high: int) -> int:
    if type(value) is not int or not (low <= value <= high):
        raise OSError(f"malformed or out-of-range {label}")
    return value


def _validate_host_memory(raw: Any) -> HostMemory:
    if type(raw) is not tuple or len(raw) != 4:
        raise OSError("malformed host memory reply")
    available_physical, total_physical, available_commit, total_commit = (
        _require_exact_int(raw[0], "available physical bytes", 0, _MAX_U64),
        _require_exact_int(raw[1], "total physical bytes", 0, _MAX_U64),
        _require_exact_int(raw[2], "available commit bytes", 0, _MAX_U64),
        _require_exact_int(raw[3], "total commit bytes", 0, _MAX_U64),
    )
    if total_physical <= 0 or total_commit <= 0:
        raise OSError("host memory total must be positive")
    if available_physical > total_physical or available_commit > total_commit:
        raise OSError("host memory availability exceeds total")
    return HostMemory(available_physical, total_physical, available_commit, total_commit)


def _validate_volume_space(raw: Any) -> VolumeSpace:
    if type(raw) is not tuple or len(raw) != 3:
        raise OSError("malformed volume reply")
    available, total, free = (
        _require_exact_int(raw[0], "volume available-to-caller bytes", 0, _MAX_U64),
        _require_exact_int(raw[1], "volume total bytes", 0, _MAX_U64),
        _require_exact_int(raw[2], "volume free bytes", 0, _MAX_U64),
    )
    if total <= 0:
        raise OSError("volume total must be positive")
    if available > total or free > total:
        raise OSError("volume availability exceeds total")
    return VolumeSpace(available, total, free)


def _validate_adapters(raw_adapters: Any) -> tuple[GpuAdapter, ...]:
    if type(raw_adapters) is not tuple:
        raise OSError("malformed adapter reply")
    if not 1 <= len(raw_adapters) <= _MAX_ADAPTERS:
        raise OSError("unsupported DXGI adapter count")
    adapters: list[GpuAdapter] = []
    seen_luids: set[tuple[int, int]] = set()
    for record in raw_adapters:
        if type(record) is not _AdapterRecord:
            raise OSError("malformed adapter record")
        luid_low = _require_exact_int(record.luid_low, "DXGI LUID low part", 0, _MAX_U32)
        luid_high = _require_exact_int(record.luid_high, "DXGI LUID high part", 0, _MAX_U32)
        vendor_id = _require_exact_int(record.vendor_id, "DXGI vendor id", 0, _MAX_U32)
        device_id = _require_exact_int(record.device_id, "DXGI device id", 0, _MAX_U32)
        subsystem_id = _require_exact_int(record.subsystem_id, "DXGI subsystem id", 0, _MAX_U32)
        revision = _require_exact_int(record.revision, "DXGI revision", 0, _MAX_U32)
        flags = _require_exact_int(record.flags, "DXGI adapter flags", 0, _MAX_U32)
        if flags not in (0, _DXGI_FLAG_SOFTWARE):
            raise OSError("unsupported DXGI adapter flags")
        dedicated_video = _require_exact_int(
            record.dedicated_video_bytes, "DXGI dedicated video bytes", 0, _MAX_U64
        )
        dedicated_system = _require_exact_int(
            record.dedicated_system_bytes, "DXGI dedicated system bytes", 0, _MAX_U64
        )
        shared_system = _require_exact_int(
            record.shared_system_bytes, "DXGI shared system bytes", 0, _MAX_U64
        )
        luid = (luid_high, luid_low)
        if luid in seen_luids:
            raise OSError("duplicate DXGI adapter LUID")
        seen_luids.add(luid)
        adapters.append(
            GpuAdapter(
                luid_high=luid_high,
                luid_low=luid_low,
                pdh_instance=f"luid_0x{luid_high:08X}_0x{luid_low:08X}_phys_0",
                vendor_id=vendor_id,
                device_id=device_id,
                subsystem_id=subsystem_id,
                revision=revision,
                flags=flags,
                dedicated_video_bytes=dedicated_video,
                dedicated_system_bytes=dedicated_system,
                shared_system_bytes=shared_system,
            )
        )
    physical_nvidia = [
        adapter
        for adapter in adapters
        if adapter.vendor_id == _NVIDIA_VENDOR_ID and adapter.flags == 0
    ]
    if len(physical_nvidia) != 1:
        raise OSError("host profile requires exactly one physical NVIDIA adapter")
    if any(
        adapter.vendor_id == _NVIDIA_VENDOR_ID and adapter.flags != 0 for adapter in adapters
    ):
        raise OSError("unsupported nonphysical NVIDIA adapter")
    adapters.sort(key=lambda adapter: (adapter.luid_high, adapter.luid_low))
    return tuple(adapters)


def _parse_formatted_items(items: Any, label: str, expected: set[str]) -> dict[str, int]:
    if type(items) is not tuple:
        raise OSError(f"malformed {label} formatted reply")
    if not 1 <= len(items) <= _MAX_ADAPTERS:
        raise OSError(f"{label} formatted instance count out of range")
    if len(items) != len(expected):
        raise OSError(f"{label} formatted instance count mismatch")
    values: dict[str, int] = {}
    for item in items:
        if type(item) is not _PdhItem:
            raise OSError(f"malformed {label} formatted item")
        name = item.name
        if type(name) is not str or not 1 <= len(name) <= _MAX_NAME_CHARS:
            raise OSError(f"malformed {label} instance name")
        if name in values:
            raise OSError(f"duplicate {label} formatted instance")
        _require_exact_int(item.status, f"{label} formatted status", 0, 1)
        values[name] = _require_exact_int(item.value, f"{label} formatted bytes", 0, _MAX_I64)
    if set(values) != expected:
        raise OSError(f"{label} formatted instance coverage mismatch")
    return values


def _parse_raw_items(
    items: Any, label: str, expected: set[str]
) -> tuple[dict[str, int], int]:
    if type(items) is not tuple:
        raise OSError(f"malformed {label} raw reply")
    if not 1 <= len(items) <= _MAX_ADAPTERS:
        raise OSError(f"{label} raw instance count out of range")
    if len(items) != len(expected):
        raise OSError(f"{label} raw instance count mismatch")
    values: dict[str, int] = {}
    first_timestamp: int | None = None
    for item in items:
        if type(item) is not _PdhRawItem:
            raise OSError(f"malformed {label} raw item")
        name = item.name
        if type(name) is not str or not 1 <= len(name) <= _MAX_NAME_CHARS:
            raise OSError(f"malformed {label} raw instance name")
        if name in values:
            raise OSError(f"duplicate {label} raw instance")
        _require_exact_int(item.status, f"{label} raw status", 0, 1)
        timestamp = _require_exact_int(item.timestamp, f"{label} raw timestamp", 1, _MAX_I64)
        if first_timestamp is None:
            first_timestamp = timestamp
        elif timestamp != first_timestamp:
            raise OSError(f"{label} raw timestamp mismatch")
        values[name] = _require_exact_int(item.value, f"{label} raw bytes", 0, _MAX_I64)
    if set(values) != expected:
        raise OSError(f"{label} raw instance coverage mismatch")
    if first_timestamp is None:
        raise OSError(f"{label} raw timestamp missing")
    return values, first_timestamp


def _validate_pdh_bracket(bracket: Any, query_stamp: int, raw_stamp: int) -> None:
    if type(bracket) is not _PdhBracket:
        raise OSError("malformed PDH acquisition bracket")
    local_before = _require_exact_int(
        bracket.local_before, "PDH bracket local before", 1, _MAX_U64
    )
    local_after = _require_exact_int(
        bracket.local_after, "PDH bracket local after", 1, _MAX_U64
    )
    utc_before = _require_exact_int(
        bracket.utc_before, "PDH bracket UTC before", 1, _MAX_U64
    )
    utc_after = _require_exact_int(bracket.utc_after, "PDH bracket UTC after", 1, _MAX_U64)
    if local_after < local_before:
        raise OSError("PDH acquisition bracket regressed")
    if utc_after < utc_before:
        raise OSError("PDH UTC acquisition bracket regressed")
    if local_before - utc_before != local_after - utc_after:
        raise OSError("UTC offset changed during PDH collection")
    if not (local_before <= query_stamp <= raw_stamp <= local_after):
        raise OSError("PDH timestamps outside acquisition bracket or out of order")


def _validate_pdh_full(
    snapshot: Any, adapters: Any
) -> tuple[tuple[WddmReading, ...], int, int]:
    if type(snapshot) is not _PdhSnapshot:
        raise OSError("malformed PDH snapshot")
    if type(adapters) is not tuple or not 1 <= len(adapters) <= _MAX_ADAPTERS:
        raise OSError("invalid adapter inventory for PDH validation")
    query_stamp = _require_exact_int(snapshot.timestamp, "PDH query timestamp", 1, _MAX_I64)
    expected = {adapter.pdh_instance for adapter in adapters}
    pairs = (
        ("dedicated", snapshot.dedicated_formatted, snapshot.dedicated_raw),
        ("shared", snapshot.shared_formatted, snapshot.shared_raw),
        ("committed", snapshot.committed_formatted, snapshot.committed_raw),
    )
    maps: list[dict[str, int]] = []
    raw_stamps: list[int] = []
    for label, formatted, raw in pairs:
        formatted_map = _parse_formatted_items(formatted, label, expected)
        raw_map, raw_stamp = _parse_raw_items(raw, label, expected)
        if formatted_map != raw_map:
            raise OSError(f"{label} raw and formatted bytes differ")
        maps.append(formatted_map)
        raw_stamps.append(raw_stamp)
    if len(set(raw_stamps)) != 1:
        raise OSError("PDH raw timestamps are not unanimous")
    unanimous_raw = raw_stamps[0]
    if snapshot.bracket is None:
        if unanimous_raw != query_stamp:
            raise OSError("PDH raw timestamp mismatch without acquisition bracket")
    else:
        _validate_pdh_bracket(snapshot.bracket, query_stamp, unanimous_raw)
    readings = []
    for adapter in adapters:
        readings.append(
            WddmReading(
                adapter=adapter,
                dedicated_usage_bytes=maps[0][adapter.pdh_instance],
                shared_usage_bytes=maps[1][adapter.pdh_instance],
                total_committed_bytes=maps[2][adapter.pdh_instance],
            )
        )
    return tuple(readings), query_stamp, unanimous_raw


def _validate_pdh(snapshot: Any, adapters: Any) -> tuple[WddmReading, ...]:
    return _validate_pdh_full(snapshot, adapters)[0]


def _validate_nvml(raw_devices: Any, adapters: Any) -> tuple[NvidiaMemory, ...]:
    if type(adapters) is not tuple or not 1 <= len(adapters) <= _MAX_ADAPTERS:
        raise OSError("invalid adapter inventory for NVML validation")
    nvidia_adapters = tuple(
        adapter
        for adapter in adapters
        if adapter.vendor_id == _NVIDIA_VENDOR_ID and adapter.flags == 0
    )
    if len(nvidia_adapters) != 1:
        raise OSError("host profile requires exactly one physical NVIDIA adapter")
    if type(raw_devices) is not tuple:
        raise OSError("malformed NVML reply")
    if not 1 <= len(raw_devices) <= _MAX_ADAPTERS:
        raise OSError("NVML device count missing or excess")
    if len(raw_devices) != len(nvidia_adapters):
        raise OSError("NVML device count does not match physical NVIDIA inventory")
    matched: set[tuple[int, int]] = set()
    devices: list[NvidiaMemory] = []
    for record in raw_devices:
        if type(record) is not _NvmlDeviceRecord:
            raise OSError("malformed NVML device record")
        version = _require_exact_int(record.memory_version, "NVML memory version", 0, _MAX_U32)
        if version != _NVML_MEMORY_V2_VERSION:
            raise OSError("unexpected NVML memory struct version")
        vendor_id = _require_exact_int(record.vendor_id, "NVML vendor id", 0, 0xFFFF)
        device_id = _require_exact_int(record.device_id, "NVML device id", 0, 0xFFFF)
        subsystem_id = _require_exact_int(
            record.subsystem_id, "NVML subsystem id", 0, _MAX_U32
        )
        domain = _require_exact_int(record.pci_domain, "NVML PCI domain", 0, _MAX_U32)
        bus = _require_exact_int(record.pci_bus, "NVML PCI bus", 0, _MAX_U32)
        pci_device = _require_exact_int(record.pci_device, "NVML PCI device", 0, _MAX_U32)
        total = _require_exact_int(record.total_bytes, "NVML total bytes", 0, _MAX_U64)
        reserved = _require_exact_int(record.reserved_bytes, "NVML reserved bytes", 0, _MAX_U64)
        free = _require_exact_int(record.free_bytes, "NVML free bytes", 0, _MAX_U64)
        used = _require_exact_int(record.used_bytes, "NVML used bytes", 0, _MAX_U64)
        if total <= 0:
            raise OSError("NVML total bytes must be positive")
        if total != free + used + reserved:
            raise OSError("NVML v2 memory accounting does not sum to total")
        matches = [
            adapter
            for adapter in nvidia_adapters
            if adapter.vendor_id == vendor_id
            and adapter.device_id == device_id
            and adapter.subsystem_id == subsystem_id
        ]
        if len(matches) != 1:
            raise OSError("NVML device does not uniquely match one physical NVIDIA adapter")
        adapter = matches[0]
        luid = (adapter.luid_high, adapter.luid_low)
        if luid in matched:
            raise OSError("duplicate NVML device mapping")
        matched.add(luid)
        devices.append(
            NvidiaMemory(
                vendor_id=vendor_id,
                device_id=device_id,
                subsystem_id=subsystem_id,
                pci_domain=domain,
                pci_bus=bus,
                pci_device=pci_device,
                luid_high=adapter.luid_high,
                luid_low=adapter.luid_low,
                total_bytes=total,
                reserved_bytes=reserved,
                free_bytes=free,
                used_bytes=used,
            )
        )
    if matched != {(adapter.luid_high, adapter.luid_low) for adapter in nvidia_adapters}:
        raise OSError("NVML device mapping incomplete")
    devices.sort(key=lambda device: (device.luid_high, device.luid_low))
    return tuple(devices)


def _is_fatal(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or not isinstance(exc, Exception)


def _add_note(exc: BaseException, text: str) -> None:
    try:
        exc.add_note(text)
    except Exception:
        pass


def _cleanup_during(primary: BaseException, cleanup: BaseException) -> None:
    """Merge a cleanup failure with an active primary exception, preserving fatal identity."""
    if _is_fatal(primary):
        _add_note(primary, f"cleanup failed: {type(cleanup).__name__}")
        return
    if _is_fatal(cleanup):
        raise cleanup from primary
    raise OSError(
        f"cleanup failed after {type(primary).__name__}"
    ) from primary


class _StateError(RuntimeError):
    """Internal sticky state/reentry/publication rejection; preserves RuntimeError identity."""


def _read_clock(clock: Any) -> float:
    value = clock()
    if type(value) not in (int, float):
        raise OSError("invalid monotonic clock reading")
    try:
        result = float(value)
    except OverflowError:
        raise OSError("invalid monotonic clock reading") from None
    if not math.isfinite(result):
        raise OSError("invalid monotonic clock reading")
    return result


if sys.platform == "win32":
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

    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    class _DXGI_ADAPTER_DESC1(ctypes.Structure):
        _fields_ = [
            ("Description", ctypes.c_wchar * 128),
            ("VendorId", wintypes.DWORD),
            ("DeviceId", wintypes.DWORD),
            ("SubSysId", wintypes.DWORD),
            ("Revision", wintypes.DWORD),
            ("DedicatedVideoMemory", ctypes.c_size_t),
            ("DedicatedSystemMemory", ctypes.c_size_t),
            ("SharedSystemMemory", ctypes.c_size_t),
            ("LowPart", wintypes.DWORD),
            ("HighPart", wintypes.DWORD),
            ("Flags", wintypes.UINT),
        ]

    class _PDH_FMT_VALUE(ctypes.Structure):
        _fields_ = [("status", wintypes.DWORD), ("value", ctypes.c_longlong)]

    class _PDH_FMT_ITEM(ctypes.Structure):
        _fields_ = [("name", ctypes.c_void_p), ("value", _PDH_FMT_VALUE)]

    class _PDH_RAW_COUNTER(ctypes.Structure):
        _fields_ = [
            ("status", wintypes.DWORD),
            ("time_low", wintypes.DWORD),
            ("time_high", wintypes.DWORD),
            ("first", ctypes.c_longlong),
            ("second", ctypes.c_longlong),
            ("multi", wintypes.DWORD),
        ]

    class _PDH_RAW_ITEM(ctypes.Structure):
        _fields_ = [("name", ctypes.c_void_p), ("value", _PDH_RAW_COUNTER)]

    class _NVML_PCI_INFO(ctypes.Structure):
        _fields_ = [
            ("bus_id_legacy", ctypes.c_char * 16),
            ("domain", wintypes.UINT),
            ("bus", wintypes.UINT),
            ("device", wintypes.UINT),
            ("pci_device_id", wintypes.UINT),
            ("pci_subsystem_id", wintypes.UINT),
            ("bus_id", ctypes.c_char * 32),
        ]

    class _NVML_MEMORY_V2(ctypes.Structure):
        _fields_ = [
            ("version", wintypes.UINT),
            ("total", ctypes.c_ulonglong),
            ("reserved", ctypes.c_ulonglong),
            ("free", ctypes.c_ulonglong),
            ("used", ctypes.c_ulonglong),
        ]

    def _com_call(obj: int, index: int, prototype: Any, *args: Any) -> Any:
        table = ctypes.cast(
            ctypes.c_void_p(obj),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)),
        )[0]
        return prototype(table[index])(ctypes.c_void_p(obj), *args)

    def _com_release(obj: int, prototype: Any) -> None:
        _com_call(obj, 2, prototype)

    def _hex32(value: int) -> str:
        return f"0x{int(value) & 0xFFFFFFFF:08X}"

    def _bounded_pdh_name(pointer: Any, base: int, size: int) -> str:
        if type(base) is not int or type(size) is not int or base <= 0 or size <= 0:
            raise OSError("malformed PDH name storage bounds")
        if type(pointer) is not int:
            raise OSError("PDH instance name pointer is not an allocated address")
        end = base + size
        wchar_size = ctypes.sizeof(ctypes.c_wchar)
        if pointer < base or pointer >= end:
            raise OSError("PDH instance name pointer outside returned storage")
        if pointer % wchar_size != 0 or (pointer - base) % wchar_size != 0:
            raise OSError("PDH instance name pointer is misaligned")
        max_chars = min(_MAX_NAME_CHARS, (end - pointer) // wchar_size)
        if max_chars <= 0:
            raise OSError("PDH instance name has no storage bound")
        chars = ctypes.cast(ctypes.c_void_p(pointer), ctypes.POINTER(ctypes.c_wchar))
        collected: list[str] = []
        for index in range(max_chars):
            char = chars[index]
            if char == "\x00":
                return "".join(collected)
            collected.append(char)
        raise OSError("PDH instance name exceeds bounded returned storage")

    def _decode_formatted_items(
        buffer: Any, size_value: Any, count: Any
    ) -> tuple[_PdhItem, ...]:
        if type(count) is not int or not 1 <= count <= _MAX_ADAPTERS:
            raise OSError("PDH formatted instance count out of range")
        if type(size_value) is not int:
            raise OSError("malformed PDH formatted buffer size")
        item_size = ctypes.sizeof(_PDH_FMT_ITEM)
        buffer_size = ctypes.sizeof(buffer)
        if not count * item_size <= size_value <= buffer_size:
            raise OSError("PDH formatted buffer size inconsistent")
        base = ctypes.addressof(buffer)
        items = (_PDH_FMT_ITEM * count).from_buffer(buffer)
        result: list[_PdhItem] = []
        for item in items:
            name = _bounded_pdh_name(item.name, base, size_value)
            result.append(
                _PdhItem(
                    name=name,
                    status=int(item.value.status),
                    value=int(item.value.value),
                )
            )
        return tuple(result)

    def _decode_raw_items(
        buffer: Any, size_value: Any, count: Any
    ) -> tuple[_PdhRawItem, ...]:
        if type(count) is not int or not 1 <= count <= _MAX_ADAPTERS:
            raise OSError("PDH raw instance count out of range")
        if type(size_value) is not int:
            raise OSError("malformed PDH raw buffer size")
        item_size = ctypes.sizeof(_PDH_RAW_ITEM)
        buffer_size = ctypes.sizeof(buffer)
        if not count * item_size <= size_value <= buffer_size:
            raise OSError("PDH raw buffer size inconsistent")
        base = ctypes.addressof(buffer)
        items = (_PDH_RAW_ITEM * count).from_buffer(buffer)
        result: list[_PdhRawItem] = []
        for item in items:
            name = _bounded_pdh_name(item.name, base, size_value)
            result.append(
                _PdhRawItem(
                    name=name,
                    status=int(item.value.status),
                    timestamp=(int(item.value.time_high) << 32)
                    | int(item.value.time_low),
                    value=int(item.value.first),
                )
            )
        return tuple(result)

    class _WinFileTime:
        def __init__(self) -> None:
            # winmode 0x800 is LOAD_LIBRARY_SEARCH_SYSTEM32; only System32 providers load.
            lib = ctypes.WinDLL("kernel32.dll", use_last_error=True, winmode=0x800)
            for name in ("GetSystemTimeAsFileTime", "FileTimeToLocalFileTime"):
                if not hasattr(lib, name):
                    raise OSError(f"required provider API unavailable: kernel32.{name}")
            lib.GetSystemTimeAsFileTime.argtypes = [ctypes.POINTER(_FILETIME)]
            lib.GetSystemTimeAsFileTime.restype = None
            lib.FileTimeToLocalFileTime.argtypes = [
                ctypes.POINTER(_FILETIME),
                ctypes.POINTER(_FILETIME),
            ]
            lib.FileTimeToLocalFileTime.restype = wintypes.BOOL
            self._lib = lib

        def now(self) -> tuple[int, int]:
            utc = _FILETIME()
            local = _FILETIME()
            self._lib.GetSystemTimeAsFileTime(ctypes.byref(utc))
            utc_value = (int(utc.dwHighDateTime) << 32) | int(utc.dwLowDateTime)
            if utc_value <= 0:
                raise OSError("invalid system FILETIME")
            if not self._lib.FileTimeToLocalFileTime(
                ctypes.byref(utc), ctypes.byref(local)
            ):
                raise OSError(
                    f"FileTimeToLocalFileTime failed (winerror {ctypes.get_last_error()})"
                )
            local_value = (int(local.dwHighDateTime) << 32) | int(local.dwLowDateTime)
            if local_value <= 0:
                raise OSError("invalid local FILETIME")
            return utc_value, local_value

    class _WinKernel32:
        def __init__(self) -> None:
            # winmode 0x800 is LOAD_LIBRARY_SEARCH_SYSTEM32; only System32 providers load.
            lib = ctypes.WinDLL("kernel32.dll", use_last_error=True, winmode=0x800)
            for name in ("GlobalMemoryStatusEx", "GetDiskFreeSpaceExW"):
                if not hasattr(lib, name):
                    raise OSError(f"required provider API unavailable: kernel32.{name}")
            lib.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
            lib.GlobalMemoryStatusEx.restype = wintypes.BOOL
            lib.GetDiskFreeSpaceExW.argtypes = [
                wintypes.LPCWSTR,
                ctypes.POINTER(ctypes.c_ulonglong),
                ctypes.POINTER(ctypes.c_ulonglong),
                ctypes.POINTER(ctypes.c_ulonglong),
            ]
            lib.GetDiskFreeSpaceExW.restype = wintypes.BOOL
            self._lib = lib

        def memory_status(self) -> tuple[int, int, int, int]:
            status = _MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if not self._lib.GlobalMemoryStatusEx(ctypes.byref(status)):
                raise OSError(
                    f"GlobalMemoryStatusEx failed (winerror {ctypes.get_last_error()})"
                )
            return (
                int(status.ullAvailPhys),
                int(status.ullTotalPhys),
                int(status.ullAvailPageFile),
                int(status.ullTotalPageFile),
            )

        def volume_space(self, root: str) -> tuple[int, int, int]:
            available = ctypes.c_ulonglong(0)
            total = ctypes.c_ulonglong(0)
            free = ctypes.c_ulonglong(0)
            if not self._lib.GetDiskFreeSpaceExW(
                root,
                ctypes.byref(available),
                ctypes.byref(total),
                ctypes.byref(free),
            ):
                raise OSError(
                    f"GetDiskFreeSpaceExW failed (winerror {ctypes.get_last_error()})"
                )
            return int(available.value), int(total.value), int(free.value)

    class _WinDxgi:
        def __init__(self, lib: Any) -> None:
            if not hasattr(lib, "CreateDXGIFactory1"):
                raise OSError("required provider API unavailable: dxgi.CreateDXGIFactory1")
            create = lib.CreateDXGIFactory1
            create.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            create.restype = ctypes.c_long
            self._create = create
            self._iid = uuid.UUID(_FACTORY1_IID).bytes_le
            self._release_proto = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)
            self._enum_proto = ctypes.WINFUNCTYPE(
                ctypes.c_long,
                ctypes.c_void_p,
                wintypes.UINT,
                ctypes.POINTER(ctypes.c_void_p),
            )
            self._desc_proto = ctypes.WINFUNCTYPE(
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.POINTER(_DXGI_ADAPTER_DESC1),
            )

        def enumerate(self) -> tuple[_AdapterRecord, ...]:
            iid = ctypes.create_string_buffer(self._iid, 16)
            factory = ctypes.c_void_p()
            try:
                hr = self._create(ctypes.cast(iid, ctypes.c_void_p), ctypes.byref(factory))
            except BaseException as exc:
                factory_value = int(factory.value or 0)
                if factory_value:
                    try:
                        _com_release(factory_value, self._release_proto)
                    except BaseException as cleanup:
                        _cleanup_during(exc, cleanup)
                raise
            factory_value = int(factory.value or 0)
            if hr != 0:
                primary = OSError(f"CreateDXGIFactory1 failed (HRESULT {_hex32(hr)})")
                if factory_value:
                    try:
                        _com_release(factory_value, self._release_proto)
                    except BaseException as cleanup:
                        _cleanup_during(primary, cleanup)
                raise primary
            if not factory_value:
                raise OSError("CreateDXGIFactory1 returned a null factory")
            records: list[_AdapterRecord] = []
            try:
                for index in range(_MAX_ADAPTERS + 1):
                    adapter = ctypes.c_void_p()
                    try:
                        hr = _com_call(
                            factory_value,
                            12,
                            self._enum_proto,
                            wintypes.UINT(index),
                            ctypes.byref(adapter),
                        )
                    except BaseException as exc:
                        adapter_value = int(adapter.value or 0)
                        if adapter_value:
                            try:
                                _com_release(adapter_value, self._release_proto)
                            except BaseException as cleanup:
                                _cleanup_during(exc, cleanup)
                        raise
                    adapter_value = int(adapter.value or 0)
                    if (hr & 0xFFFFFFFF) == _DXGI_ERROR_NOT_FOUND:
                        if adapter_value:
                            _com_release(adapter_value, self._release_proto)
                        break
                    if hr != 0:
                        primary = OSError(f"EnumAdapters1 failed (HRESULT {_hex32(hr)})")
                        if adapter_value:
                            try:
                                _com_release(adapter_value, self._release_proto)
                            except BaseException as cleanup:
                                _cleanup_during(primary, cleanup)
                        raise primary
                    if not adapter_value:
                        raise OSError("EnumAdapters1 returned a null adapter")
                    try:
                        if index >= _MAX_ADAPTERS:
                            raise OSError("DXGI adapter count exceeds supported bound")
                        desc = _DXGI_ADAPTER_DESC1()
                        hr = _com_call(
                            adapter_value, 10, self._desc_proto, ctypes.byref(desc)
                        )
                        if hr != 0:
                            raise OSError(f"GetDesc1 failed (HRESULT {_hex32(hr)})")
                        records.append(
                            _AdapterRecord(
                                luid_low=int(desc.LowPart),
                                luid_high=int(desc.HighPart),
                                vendor_id=int(desc.VendorId),
                                device_id=int(desc.DeviceId),
                                subsystem_id=int(desc.SubSysId),
                                revision=int(desc.Revision),
                                dedicated_video_bytes=int(desc.DedicatedVideoMemory),
                                dedicated_system_bytes=int(desc.DedicatedSystemMemory),
                                shared_system_bytes=int(desc.SharedSystemMemory),
                                flags=int(desc.Flags),
                            )
                        )
                    except BaseException as exc:
                        try:
                            _com_release(adapter_value, self._release_proto)
                        except BaseException as cleanup:
                            _cleanup_during(exc, cleanup)
                            raise
                        raise
                    _com_release(adapter_value, self._release_proto)
            except BaseException as exc:
                try:
                    _com_release(factory_value, self._release_proto)
                except BaseException as cleanup:
                    _cleanup_during(exc, cleanup)
                    raise
                raise
            _com_release(factory_value, self._release_proto)
            return tuple(records)

    class _WinPdh:
        def __init__(self) -> None:
            lib = ctypes.WinDLL("pdh.dll", winmode=0x800)
            required = (
                "PdhOpenQueryW",
                "PdhAddEnglishCounterW",
                "PdhCollectQueryDataWithTime",
                "PdhGetFormattedCounterArrayW",
                "PdhGetRawCounterArrayW",
                "PdhCloseQuery",
            )
            for name in required:
                if not hasattr(lib, name):
                    raise OSError(f"required provider API unavailable: pdh.{name}")
            lib.PdhOpenQueryW.argtypes = [
                wintypes.LPCWSTR,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            lib.PdhOpenQueryW.restype = wintypes.LONG
            lib.PdhAddEnglishCounterW.argtypes = [
                ctypes.c_void_p,
                wintypes.LPCWSTR,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            lib.PdhAddEnglishCounterW.restype = wintypes.LONG
            lib.PdhCollectQueryDataWithTime.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_longlong),
            ]
            lib.PdhCollectQueryDataWithTime.restype = wintypes.LONG
            lib.PdhGetFormattedCounterArrayW.argtypes = [
                ctypes.c_void_p,
                wintypes.DWORD,
                ctypes.POINTER(wintypes.DWORD),
                ctypes.POINTER(wintypes.DWORD),
                ctypes.c_void_p,
            ]
            lib.PdhGetFormattedCounterArrayW.restype = wintypes.LONG
            lib.PdhGetRawCounterArrayW.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(wintypes.DWORD),
                ctypes.POINTER(wintypes.DWORD),
                ctypes.c_void_p,
            ]
            lib.PdhGetRawCounterArrayW.restype = wintypes.LONG
            lib.PdhCloseQuery.argtypes = [ctypes.c_void_p]
            lib.PdhCloseQuery.restype = wintypes.LONG
            self._lib = lib
            self._time = _WinFileTime()
            self._pending_bracket: _PdhBracket | None = None

        def open_query(self) -> int:
            query = ctypes.c_void_p()
            try:
                rc = self._lib.PdhOpenQueryW(None, 0, ctypes.byref(query))
            except BaseException as exc:
                handle = int(query.value or 0)
                if handle > 0:
                    try:
                        self.close_query(handle)
                    except BaseException as cleanup:
                        _cleanup_during(exc, cleanup)
                raise
            value = int(query.value or 0)
            if rc != 0:
                primary = OSError(f"PdhOpenQueryW failed (PDH status {_hex32(rc)})")
                if value > 0:
                    try:
                        self.close_query(value)
                    except BaseException as cleanup:
                        _cleanup_during(primary, cleanup)
                raise primary
            if value <= 0:
                raise OSError("PdhOpenQueryW returned a null query handle")
            return value

        def add_counter(self, query: int, path: str) -> int:
            handle = ctypes.c_void_p()
            rc = self._lib.PdhAddEnglishCounterW(
                ctypes.c_void_p(query), path, 0, ctypes.byref(handle)
            )
            if rc != 0:
                raise OSError(f"PdhAddEnglishCounterW failed (PDH status {_hex32(rc)})")
            value = int(handle.value or 0)
            if value <= 0:
                raise OSError("PdhAddEnglishCounterW returned a null counter handle")
            return value

        def collect_time(self, query: int) -> int:
            self._pending_bracket = None
            try:
                utc_before, local_before = self._time.now()
                stamp = ctypes.c_longlong(0)
                rc = self._lib.PdhCollectQueryDataWithTime(
                    ctypes.c_void_p(query), ctypes.byref(stamp)
                )
                if rc != 0:
                    raise OSError(
                        f"PdhCollectQueryDataWithTime failed (PDH status {_hex32(rc)})"
                    )
                utc_after, local_after = self._time.now()
                self._pending_bracket = _PdhBracket(
                    local_before=local_before,
                    local_after=local_after,
                    utc_before=utc_before,
                    utc_after=utc_after,
                )
                return int(stamp.value)
            except BaseException:
                self._pending_bracket = None
                raise

        def take_bracket(self) -> _PdhBracket | None:
            pending = getattr(self, "_pending_bracket", None)
            self._pending_bracket = None
            return pending

        def close_query(self, query: int) -> None:
            rc = self._lib.PdhCloseQuery(ctypes.c_void_p(query))
            if rc != 0:
                raise OSError(f"PdhCloseQuery failed (PDH status {_hex32(rc)})")

        def formatted(self, handle: int) -> tuple[_PdhItem, ...]:
            buffer = ctypes.create_string_buffer(_PDH_BUFFER_BYTES)
            size = wintypes.DWORD(_PDH_BUFFER_BYTES)
            count = wintypes.DWORD(0)
            rc = self._lib.PdhGetFormattedCounterArrayW(
                ctypes.c_void_p(handle),
                _PDH_FMT_LARGE,
                ctypes.byref(size),
                ctypes.byref(count),
                ctypes.cast(buffer, ctypes.c_void_p),
            )
            if rc != 0:
                raise OSError(
                    f"PdhGetFormattedCounterArrayW failed (PDH status {_hex32(rc)})"
                )
            n = int(count.value)
            item_size = ctypes.sizeof(_PDH_FMT_ITEM)
            if not 1 <= n <= _MAX_ADAPTERS:
                raise OSError("PDH formatted instance count out of range")
            if not n * item_size <= size.value <= _PDH_BUFFER_BYTES:
                raise OSError("PDH formatted buffer size inconsistent")
            return _decode_formatted_items(buffer, int(size.value), n)

        def raw(self, handle: int) -> tuple[_PdhRawItem, ...]:
            buffer = ctypes.create_string_buffer(_PDH_BUFFER_BYTES)
            size = wintypes.DWORD(_PDH_BUFFER_BYTES)
            count = wintypes.DWORD(0)
            rc = self._lib.PdhGetRawCounterArrayW(
                ctypes.c_void_p(handle),
                ctypes.byref(size),
                ctypes.byref(count),
                ctypes.cast(buffer, ctypes.c_void_p),
            )
            if rc != 0:
                raise OSError(f"PdhGetRawCounterArrayW failed (PDH status {_hex32(rc)})")
            n = int(count.value)
            item_size = ctypes.sizeof(_PDH_RAW_ITEM)
            if not 1 <= n <= _MAX_ADAPTERS:
                raise OSError("PDH raw instance count out of range")
            if not n * item_size <= size.value <= _PDH_BUFFER_BYTES:
                raise OSError("PDH raw buffer size inconsistent")
            return _decode_raw_items(buffer, int(size.value), n)

    class _PdhSession:
        __slots__ = ("_api", "_query", "_counters")

        def __init__(self, api: Any) -> None:
            self._api = api
            self._query: int | None = None
            self._counters: tuple[int, ...] = ()

        def __enter__(self) -> "_PdhSession":
            if self._query is not None:
                raise RuntimeError("PDH session is already active")
            query = self._api.open_query()
            if type(query) is not int or query <= 0:
                raise OSError("malformed PDH query handle")
            self._query = query
            try:
                counters: list[int] = []
                for path in _PDH_COUNTER_PATHS:
                    handle = self._api.add_counter(query, path)
                    if type(handle) is not int or handle <= 0:
                        raise OSError("malformed PDH counter handle")
                    counters.append(handle)
                self._counters = tuple(counters)
            except BaseException as exc:
                self._query = None
                self._counters = ()
                try:
                    self._api.close_query(query)
                except BaseException as cleanup:
                    _cleanup_during(exc, cleanup)
                raise
            return self

        def collect(self) -> _PdhSnapshot:
            query = self._query
            if query is None:
                raise RuntimeError("PDH session is not active")
            take_bracket = getattr(self._api, "take_bracket", None)
            if callable(take_bracket):
                take_bracket()
            stamp = self._api.collect_time(query)
            if type(stamp) is not int:
                raise OSError("malformed PDH query timestamp")
            bracket = take_bracket() if callable(take_bracket) else None
            formatted: list[Any] = []
            raw: list[Any] = []
            for handle in self._counters:
                formatted.append(self._api.formatted(handle))
                raw.append(self._api.raw(handle))
            return _PdhSnapshot(
                timestamp=stamp,
                dedicated_formatted=formatted[0],
                shared_formatted=formatted[1],
                committed_formatted=formatted[2],
                dedicated_raw=raw[0],
                shared_raw=raw[1],
                committed_raw=raw[2],
                bracket=bracket,
            )

        def _close(self) -> None:
            query = self._query
            if query is None:
                return
            self._query = None
            self._counters = ()
            self._api.close_query(query)

        def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
            if exc is not None:
                try:
                    self._close()
                except BaseException as cleanup:
                    _cleanup_during(exc, cleanup)
                    return False
                return False
            self._close()
            return False

    class _WinNvml:
        def __init__(self) -> None:
            lib = ctypes.WinDLL("nvml.dll", winmode=0x800)
            required = (
                "nvmlInit_v2",
                "nvmlShutdown",
                "nvmlDeviceGetCount_v2",
                "nvmlDeviceGetHandleByIndex_v2",
                "nvmlDeviceGetPciInfo_v3",
                "nvmlDeviceGetMemoryInfo_v2",
            )
            for name in required:
                if not hasattr(lib, name):
                    raise OSError(f"required provider API unavailable: nvml.{name}")
            lib.nvmlInit_v2.argtypes = []
            lib.nvmlInit_v2.restype = wintypes.UINT
            lib.nvmlShutdown.argtypes = []
            lib.nvmlShutdown.restype = wintypes.UINT
            lib.nvmlDeviceGetCount_v2.argtypes = [ctypes.POINTER(wintypes.UINT)]
            lib.nvmlDeviceGetCount_v2.restype = wintypes.UINT
            lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [
                wintypes.UINT,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            lib.nvmlDeviceGetHandleByIndex_v2.restype = wintypes.UINT
            lib.nvmlDeviceGetPciInfo_v3.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_NVML_PCI_INFO),
            ]
            lib.nvmlDeviceGetPciInfo_v3.restype = wintypes.UINT
            lib.nvmlDeviceGetMemoryInfo_v2.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_NVML_MEMORY_V2),
            ]
            lib.nvmlDeviceGetMemoryInfo_v2.restype = wintypes.UINT
            self._lib = lib

        def init(self) -> None:
            rc = int(self._lib.nvmlInit_v2())
            if rc != 0:
                raise OSError(f"nvmlInit_v2 failed (NVML status {rc})")

        def shutdown(self) -> None:
            rc = int(self._lib.nvmlShutdown())
            if rc != 0:
                raise OSError(f"nvmlShutdown failed (NVML status {rc})")

        def count(self) -> int:
            number = wintypes.UINT(0)
            rc = int(self._lib.nvmlDeviceGetCount_v2(ctypes.byref(number)))
            if rc != 0:
                raise OSError(f"nvmlDeviceGetCount_v2 failed (NVML status {rc})")
            return int(number.value)

        def handle(self, index: int) -> int:
            handle = ctypes.c_void_p()
            rc = int(
                self._lib.nvmlDeviceGetHandleByIndex_v2(
                    wintypes.UINT(index), ctypes.byref(handle)
                )
            )
            if rc != 0:
                raise OSError(f"nvmlDeviceGetHandleByIndex_v2 failed (NVML status {rc})")
            value = int(handle.value or 0)
            if value <= 0:
                raise OSError("nvmlDeviceGetHandleByIndex_v2 returned a null handle")
            return value

        def pci(self, handle: int) -> tuple[int, int, int, int, int]:
            info = _NVML_PCI_INFO()
            rc = int(
                self._lib.nvmlDeviceGetPciInfo_v3(
                    ctypes.c_void_p(handle), ctypes.byref(info)
                )
            )
            if rc != 0:
                raise OSError(f"nvmlDeviceGetPciInfo_v3 failed (NVML status {rc})")
            return (
                int(info.domain),
                int(info.bus),
                int(info.device),
                int(info.pci_device_id),
                int(info.pci_subsystem_id),
            )

        def memory(self, handle: int) -> tuple[int, int, int, int, int]:
            info = _NVML_MEMORY_V2()
            info.version = _NVML_MEMORY_V2_VERSION
            rc = int(
                self._lib.nvmlDeviceGetMemoryInfo_v2(
                    ctypes.c_void_p(handle), ctypes.byref(info)
                )
            )
            if rc != 0:
                raise OSError(f"nvmlDeviceGetMemoryInfo_v2 failed (NVML status {rc})")
            return (
                int(info.version),
                int(info.total),
                int(info.reserved),
                int(info.free),
                int(info.used),
            )

    class _NvmlSession:
        __slots__ = ("_api", "_initialized")

        def __init__(self, api: Any) -> None:
            self._api = api
            self._initialized = False

        def __enter__(self) -> "_NvmlSession":
            self._api.init()
            self._initialized = True
            return self

        def query(self) -> tuple[_NvmlDeviceRecord, ...]:
            if not self._initialized:
                raise RuntimeError("NVML session is not active")
            count = self._api.count()
            if type(count) is not int or not 1 <= count <= _MAX_ADAPTERS:
                raise OSError("unsupported NVML device count")
            seen_handles: set[int] = set()
            records: list[_NvmlDeviceRecord] = []
            for index in range(count):
                handle = self._api.handle(index)
                if type(handle) is not int or handle <= 0:
                    raise OSError("malformed NVML device handle")
                if handle in seen_handles:
                    raise OSError("duplicate NVML device handle")
                seen_handles.add(handle)
                pci = self._api.pci(handle)
                if (
                    type(pci) is not tuple
                    or len(pci) != 5
                    or any(type(value) is not int for value in pci)
                ):
                    raise OSError("malformed NVML PCI reply")
                domain, bus, device, device_vendor, subsystem = pci
                if not 0 <= device_vendor <= _MAX_U32:
                    raise OSError("malformed NVML PCI device id")
                memory = self._api.memory(handle)
                if (
                    type(memory) is not tuple
                    or len(memory) != 5
                    or any(type(value) is not int for value in memory)
                ):
                    raise OSError("malformed NVML memory reply")
                version, total, reserved, free, used = memory
                records.append(
                    _NvmlDeviceRecord(
                        memory_version=version,
                        vendor_id=device_vendor & 0xFFFF,
                        device_id=(device_vendor >> 16) & 0xFFFF,
                        subsystem_id=subsystem,
                        pci_domain=domain,
                        pci_bus=bus,
                        pci_device=device,
                        total_bytes=total,
                        reserved_bytes=reserved,
                        free_bytes=free,
                        used_bytes=used,
                    )
                )
            return tuple(records)

        def _close(self) -> None:
            if not self._initialized:
                return
            self._initialized = False
            self._api.shutdown()

        def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
            if exc is not None:
                try:
                    self._close()
                except BaseException as cleanup:
                    _cleanup_during(exc, cleanup)
                    return False
                return False
            self._close()
            return False

    class _WindowsNative:
        __slots__ = ("_kernel32", "_dxgi", "_pdh", "_nvml")

        def __init__(self) -> None:
            self._kernel32 = _WinKernel32()
            self._dxgi = _WinDxgi(ctypes.WinDLL("dxgi.dll", winmode=0x800))
            self._pdh = _WinPdh()
            self._nvml = _WinNvml()

        def host_memory(self) -> tuple[int, int, int, int]:
            return self._kernel32.memory_status()

        def volume_space(self) -> tuple[int, int, int]:
            return self._kernel32.volume_space(_VOLUME_ROOT)

        def adapters(self) -> tuple[_AdapterRecord, ...]:
            return self._dxgi.enumerate()

        def pdh_session(self) -> _PdhSession:
            return _PdhSession(self._pdh)

        def nvml_session(self) -> _NvmlSession:
            return _NvmlSession(self._nvml)

else:

    class _WindowsNative:
        def __init__(self) -> None:
            raise OSError("host resource provider requires Windows")


class HostProbe:
    """Single-use context-managed host resource provider; call only on the owner thread."""

    __slots__ = (
        "_native",
        "_clock",
        "_entered",
        "_closed",
        "_failed",
        "_sampling",
        "_owner_thread",
        "_next_sequence",
        "_inventory",
        "_nvml_inventory",
        "_last_end",
        "_last_pdh_stamp",
        "_last_pdh_raw_stamp",
    )

    def __init__(self, *, _native: Any = None, _clock: Any = None) -> None:
        self._native = _native
        self._clock = time.monotonic if _clock is None else _clock
        self._entered = False
        self._closed = False
        self._failed = False
        self._sampling = False
        self._owner_thread: int | None = None
        self._next_sequence = 1
        self._inventory: tuple[GpuAdapter, ...] | None = None
        self._nvml_inventory: tuple[tuple[int, ...], ...] | None = None
        self._last_end: float | None = None
        self._last_pdh_stamp: int | None = None
        self._last_pdh_raw_stamp: int | None = None

    def __enter__(self) -> "HostProbe":
        if self._entered or self._closed or self._failed:
            raise RuntimeError("HostProbe context is single-use")
        try:
            if sys.platform != "win32":
                raise OSError("host resource provider requires Windows")
            if self._native is None:
                self._native = _WindowsNative()
            self._owner_thread = threading.get_ident()
            self._entered = True
            return self
        except BaseException:
            self._failed = True
            self._closed = True
            raise

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        self._closed = True
        return False

    def _require_active(self) -> None:
        if not self._entered or self._closed or self._failed:
            raise _StateError("HostProbe became inactive or faulted during collection")

    def sample(self, sequence: int) -> HostObservation:
        if not self._entered or self._closed:
            raise _StateError("HostProbe is not active")
        if self._failed:
            raise _StateError("HostProbe is unusable after a failure")
        if self._sampling:
            self._failed = True
            raise _StateError("HostProbe reentered during collection")
        if threading.get_ident() != self._owner_thread:
            self._failed = True
            raise _StateError("HostProbe must be used only from its owner thread")
        if type(sequence) is not int:
            self._failed = True
            raise TypeError("sequence must be a built-in int")
        if not 1 <= sequence <= _MAX_SEQUENCE or sequence != self._next_sequence:
            self._failed = True
            raise ValueError("sequence must start at 1 and increase contiguously up to 49152")
        self._sampling = True
        try:
            native = self._native
            self._require_active()
            start = _read_clock(self._clock)
            self._require_active()
            if self._last_end is not None and start < self._last_end:
                raise OSError("collection monotonic clock regressed")
            memory_raw = native.host_memory()
            self._require_active()
            memory = _validate_host_memory(memory_raw)
            self._require_active()
            volume_raw = native.volume_space()
            self._require_active()
            volume = _validate_volume_space(volume_raw)
            self._require_active()
            adapters_raw = native.adapters()
            self._require_active()
            adapters = _validate_adapters(adapters_raw)
            self._require_active()
            if self._inventory is not None and adapters != self._inventory:
                raise OSError("GPU adapter inventory changed during session")
            pdh_session = native.pdh_session()
            self._require_active()
            with pdh_session as pdh:
                self._require_active()
                snapshot = pdh.collect()
                self._require_active()
            self._require_active()
            wddm, query_stamp, raw_stamp = _validate_pdh_full(snapshot, adapters)
            self._require_active()
            if self._last_pdh_stamp is not None and query_stamp < self._last_pdh_stamp:
                raise OSError("PDH query timestamp regressed")
            if self._last_pdh_raw_stamp is not None and raw_stamp < self._last_pdh_raw_stamp:
                raise OSError("PDH raw timestamp regressed")
            nvml_session = native.nvml_session()
            self._require_active()
            with nvml_session as nvml:
                self._require_active()
                raw_nvml = nvml.query()
                self._require_active()
            self._require_active()
            nvidia = _validate_nvml(raw_nvml, adapters)
            self._require_active()
            nvml_inventory = tuple(
                (
                    item.luid_high,
                    item.luid_low,
                    item.vendor_id,
                    item.device_id,
                    item.subsystem_id,
                    item.pci_domain,
                    item.pci_bus,
                    item.pci_device,
                    item.total_bytes,
                )
                for item in nvidia
            )
            if self._nvml_inventory is not None and nvml_inventory != self._nvml_inventory:
                raise OSError("mapped NVIDIA inventory changed during session")
            self._require_active()
            end = _read_clock(self._clock)
            self._require_active()
            if end < start:
                raise OSError("collection monotonic clock regressed")
            self._require_active()
            observation = HostObservation(
                sequence=sequence,
                collection_start=start,
                collection_end=end,
                pdh_query_timestamp=query_stamp,
                pdh_raw_timestamp=raw_stamp,
                host_memory=memory,
                volume=volume,
                wddm=wddm,
                nvidia=nvidia,
            )
            self._require_active()
            self._inventory = adapters
            self._nvml_inventory = nvml_inventory
            self._last_end = end
            self._last_pdh_stamp = query_stamp
            self._last_pdh_raw_stamp = raw_stamp
            self._next_sequence += 1
            return observation
        except _StateError:
            self._failed = True
            raise
        except BaseException as exc:
            self._failed = True
            if isinstance(exc, OSError) or isinstance(exc, MemoryError) or not isinstance(exc, Exception):
                raise
            raise OSError(f"host probe failed: {type(exc).__name__}") from exc
        finally:
            self._sampling = False
