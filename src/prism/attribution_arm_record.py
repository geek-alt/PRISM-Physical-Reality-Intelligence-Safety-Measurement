"""PRISM-TASK-0032: durable single-arm evidence and companion files.

One synchronous keyword-only recorder for one authenticated attribution arm. The future
trusted caller owns plan authentication, role order, ledger intent, exclusive immutable
roots, capacity reservations, monitoring and recovery. This module validates its arguments,
writes seven flat role-prefixed ledger records in fixed order with one accepted exclusive
write primitive, stores derived inputs and every complete compact trace in a separate
companion root, invokes 0028 exactly once with normal arguments and an internal sink, and
returns or re-raises a local 0028 result only after its terminal record is durable within
the caller cutoff. Only disposable synthetic software fixtures are supported; P5-01
execution is not released.
"""

from __future__ import annotations

import math
import os
import stat
import time
from pathlib import Path

from prism import attribution_arm as _arm
from prism import attribution_blind as _blind
from prism import attribution_response as _response
from prism import attribution_snapshot as _snapshot
from prism import attribution_transport as _transport
from prism import ledger as _ledger
from prism import pilot as _pilot

__all__ = ("record_arm",)

START_SCHEMA = "prism-attribution-arm-start-v1"
INPUT_SCHEMA = "prism-attribution-arm-input-v1"
EXCHANGE_SCHEMA = "prism-attribution-arm-exchange-v1"
TRACE_SCHEMA = "prism-attribution-arm-trace-v1"
TERMINAL_SCHEMA = "prism-attribution-arm-terminal-v1"

ROLE_ORDINALS = {
    "factual": 0,
    "unchanged": 1,
    "sham": 2,
    "correction": 3,
    "oracle": 4,
}
_CONTROL_ROLES = frozenset({"factual", "unchanged"})
_STATUSES = frozenset(
    {"ok", "timeout", "output_overflow", "io_error", "input_pipe_closed", "nonzero_exit"}
)
_PATH_TYPE = type(Path("."))

MAX_ARM_S = _arm.MAX_ARM_S
MAX_STDOUT_BYTES = _response.ACTION_REPLY_MAX
MAX_STDERR_BYTES = _transport._STDERR_CAP
MAX_METADATA_BYTES = 65_536
MAX_LEDGER_BYTES = 4_131_072
MAX_COMPANION_INPUT_BYTES = _pilot.MAX_ACTION_INPUT_BYTES
MAX_TRACE_BYTES = _arm.MAX_TRACE_BYTES

_START_FILE = "start.json"
_INPUT_FILE = "input.json"
_STDOUT_FILE = "stdout.bin"
_STDERR_FILE = "stderr.bin"
_EXCHANGE_FILE = "exchange.json"
_TRACE_FILE = "trace.json"
_TERMINAL_FILE = "terminal.json"
_LEDGER_STAGES = (
    _START_FILE,
    _INPUT_FILE,
    _STDOUT_FILE,
    _STDERR_FILE,
    _EXCHANGE_FILE,
    _TRACE_FILE,
    _TERMINAL_FILE,
)


def _monotonic() -> float:
    return time.monotonic()


def _short_detail(value: object) -> str:
    return " ".join(str(value).split())[:240]


def _sha(data: bytes) -> str:
    return _ledger._sha(data)


def _encode(obj: object) -> bytes:
    return _ledger._canonical(obj)


def _read_monotonic() -> float:
    value = _monotonic()
    if type(value) not in (int, float):
        raise ValueError("monotonic reading must be a built-in number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("monotonic reading must be finite")
    return result


def _validate_deadline(deadline: object) -> float:
    if type(deadline) not in (int, float):
        raise ValueError("deadline must be a finite built-in number")
    try:
        value = float(deadline)
    except OverflowError:
        raise ValueError("deadline must be finite") from None
    if not math.isfinite(value):
        raise ValueError("deadline must be finite")
    return value


def _role_prefix(role: str) -> str:
    return f"{ROLE_ORDINALS[role]}-{role}"


def _ledger_name(prefix: str, stage_file: str) -> str:
    return f"{prefix}.{stage_file}"


def _companion_input_name(ledger_index: int, prefix: str) -> str:
    return f"{ledger_index:06d}.{prefix}.input.json"


def _companion_trace_name(ledger_index: int, prefix: str) -> str:
    return f"{ledger_index:06d}.{prefix}.trace.json"


def _within(child: str, parent: str) -> bool:
    if child == parent:
        return True
    if parent.endswith(os.sep):
        return child.startswith(parent)
    return child.startswith(parent + os.sep)


def _validate_directory_chain(path: Path, what: str) -> list[Path]:
    parts = path.parts
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"{what} must not contain traversal")
    current = Path(parts[0])
    chain = [current]
    for part in parts[1:]:
        current = current / part
        chain.append(current)
    for item in chain:
        st = os.lstat(item)
        if _ledger._is_linklike(st) or not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"{what} path component must be a non-link directory")
    return chain


def _validate_directory(directory: object, ledger_index: int) -> Path:
    if type(directory) is not _PATH_TYPE:
        raise ValueError("directory must be an exact pathlib.Path")
    if not directory.is_absolute():
        raise ValueError("directory must be absolute")
    if "\x00" in str(directory):
        raise ValueError("directory contains NUL")
    expected = f"{ledger_index:06d}"
    parts = directory.parts
    if len(parts) < 3 or parts[-2] != "evidence" or parts[-1] != expected:
        raise ValueError(f"directory must be under evidence/{expected}")
    _validate_directory_chain(directory, "directory")
    return directory


def _validate_companion_root(companion_root: object, directory: Path) -> Path:
    if type(companion_root) is not _PATH_TYPE:
        raise ValueError("companion_root must be an exact pathlib.Path")
    if not companion_root.is_absolute():
        raise ValueError("companion_root must be absolute")
    if "\x00" in str(companion_root):
        raise ValueError("companion_root contains NUL")
    companion_chain = _validate_directory_chain(companion_root, "companion_root")
    directory_chain = _validate_directory_chain(directory, "directory")
    ledger_root = directory.parent.parent
    companion_norm = os.path.normcase(os.path.normpath(str(companion_root)))
    root_norm = os.path.normcase(os.path.normpath(str(ledger_root)))
    if _within(companion_norm, root_norm) or _within(root_norm, companion_norm):
        raise ValueError("companion_root must be outside and not an ancestor of the ledger tree")
    for candidate in companion_chain:
        if os.path.samefile(ledger_root, candidate):
            raise ValueError(
                "companion_root overlaps the ledger tree by filesystem identity"
            )
    for candidate in directory_chain:
        if os.path.samefile(companion_root, candidate):
            raise ValueError(
                "companion_root overlaps the ledger tree by filesystem identity"
            )
    return companion_root


def _reject_existing(paths: list[Path]) -> None:
    for path in paths:
        try:
            os.lstat(path)
        except FileNotFoundError:
            continue
        raise OSError(f"arm recorder: refusing existing path {path.name}")


def _write(path: Path, data: bytes) -> None:
    if type(data) is not bytes:
        raise OSError(f"arm recorder: payload for {path.name} must be built-in bytes")
    result = _blind._write_exclusive(path, data)
    if result is not None:
        raise OSError(
            f"arm recorder: write for {path.name} did not acknowledge None synchronously"
        )


def _validate_exchange_record(result: object, input_size: int) -> None:
    if type(result) is not _transport.Exchange:
        raise OSError("arm recorder: exchange sink value must be an exact Exchange")
    if type(result.status) is not str or result.status not in _STATUSES:
        raise OSError("arm recorder: exchange status is invalid")
    if type(result.stdout) is not bytes:
        raise OSError("arm recorder: exchange stdout must be built-in bytes")
    if type(result.stderr) is not bytes:
        raise OSError("arm recorder: exchange stderr must be built-in bytes")
    if type(result.stdout_overflow) is not bool:
        raise OSError("arm recorder: exchange stdout_overflow must be built-in bool")
    if type(result.stderr_overflow) is not bool:
        raise OSError("arm recorder: exchange stderr_overflow must be built-in bool")
    if type(result.input_bytes_sent) is not int:
        raise OSError("arm recorder: exchange input_bytes_sent must be built-in int")
    if not (0 <= result.input_bytes_sent <= input_size):
        raise OSError("arm recorder: exchange input_bytes_sent out of range")
    if result.exit_code is not None and type(result.exit_code) is not int:
        raise OSError("arm recorder: exchange exit_code must be built-in int or None")
    if type(result.elapsed) is not float or not math.isfinite(result.elapsed):
        raise OSError("arm recorder: exchange elapsed must be finite built-in float")
    if result.elapsed < 0.0:
        raise OSError("arm recorder: exchange elapsed must be nonnegative")
    if result.diagnostic is not None and type(result.diagnostic) is not str:
        raise OSError("arm recorder: exchange diagnostic must be built-in str or None")


def _validate_outcome(outcome: object, position: int, role: str) -> None:
    if type(outcome) is not _arm.ArmOutcome:
        raise OSError("arm recorder: executor must return an exact ArmOutcome")
    if type(outcome.position) is not int or outcome.position != position:
        raise OSError("arm recorder: outcome position mismatch")
    if type(outcome.role) is not str or outcome.role != role:
        raise OSError("arm recorder: outcome role mismatch")
    if type(outcome.command) is not str or outcome.command not in ("GO", "HOLD"):
        raise OSError("arm recorder: outcome command is invalid")
    if type(outcome.measurements) is not dict:
        raise OSError("arm recorder: outcome measurements must be built-in dict")
    for name in (
        "max_abs_x_diff",
        "max_abs_normal_diff",
        "max_abs_other_diff",
    ):
        value = getattr(outcome, name)
        if value is not None and (type(value) is not float or not math.isfinite(value)):
            raise OSError(f"arm recorder: outcome {name} must be finite float or None")


class _LocalFailure:
    """Internal carrier for one durable on-time local 0028 ArmFailure."""

    __slots__ = ("failure",)

    def __init__(self, failure: _arm.ArmFailure) -> None:
        self.failure = failure


def _validate_failure(failure: object) -> _arm.ArmFailure:
    if type(failure) is not _arm.ArmFailure:
        raise OSError("arm recorder: executor raised a non-exact ArmFailure")
    if (
        type(failure.kind) is not str
        or type(failure.stage) is not str
        or type(failure.detail) is not str
    ):
        raise OSError("arm recorder: local ArmFailure fields must be built-in str")
    return failure


def _record_arm(
    *,
    directory,
    companion_root,
    ledger_index,
    position,
    bundle_sha256,
    snapshot,
    role,
    deadline,
    expected_evidence,
    action_bytes,
    entry,
) -> _arm.ArmOutcome | _LocalFailure:
    if type(ledger_index) is not int or not (0 <= ledger_index <= 38):
        raise ValueError("ledger_index must be built-in int in 0..38")
    expected_position = ledger_index if ledger_index <= 31 else ledger_index + 1
    if type(position) is not int or position != expected_position:
        raise ValueError("position must be the mapped primary position for ledger_index")
    if not _ledger._is_hex64(bundle_sha256):
        raise ValueError("bundle_sha256 must be lowercase 64-hex")
    deadline_value = _validate_deadline(deadline)

    _case, canonical_case = _arm._validate_snapshot(position, snapshot)
    validated_role, _expected = _arm._validate_role_inputs(
        role, expected_evidence, action_bytes
    )
    authorized = _arm._choose_action_bytes(validated_role, snapshot, action_bytes)
    if type(authorized) is not bytes:
        raise ValueError("authorized input must be built-in bytes")
    if len(authorized) > MAX_COMPANION_INPUT_BYTES:
        raise ValueError("authorized input exceeds companion input bound")
    snapshot_id = _snapshot._snapshot_identifier(snapshot)
    if not _ledger._is_hex64(snapshot_id):
        raise ValueError("snapshot identifier is invalid")
    case_digest = _sha(canonical_case)

    unit_dir = _validate_directory(directory, ledger_index)
    companion_dir = _validate_companion_root(companion_root, unit_dir)
    prefix = _role_prefix(validated_role)
    ledger_names = {
        stage_file: _ledger_name(prefix, stage_file) for stage_file in _LEDGER_STAGES
    }
    companion_input_name = _companion_input_name(ledger_index, prefix)
    companion_trace_name = _companion_trace_name(ledger_index, prefix)
    ledger_paths = {stage_file: unit_dir / name for stage_file, name in ledger_names.items()}
    companion_input_path = companion_dir / companion_input_name
    companion_trace_path = companion_dir / companion_trace_name
    _reject_existing(
        [*ledger_paths.values(), companion_input_path, companion_trace_path]
    )

    effective = min(deadline_value, entry + MAX_ARM_S)
    if not math.isfinite(effective):
        raise ValueError("effective deadline is not finite")
    if _read_monotonic() >= effective:
        raise OSError("arm recorder timeout: deadline expired before start")

    started_utc = _ledger._now()
    if type(started_utc) is not str or started_utc == "":
        raise ValueError("start UTC timestamp is invalid")

    metadata_used = 0
    ledger_used = 0
    stages: list[str] = []
    last_stage = "start"
    last_sha = ""

    def check_stage(items: list[tuple[str, bytes, bool, int | None]]) -> None:
        metadata_total = metadata_used + sum(
            len(data) for _name, data, metadata, _cap in items if metadata
        )
        ledger_total = ledger_used + sum(len(data) for _name, data, _m, _c in items)
        for name, data, _metadata, raw_cap in items:
            if type(data) is not bytes:
                raise OSError(f"arm recorder: {name} payload must be built-in bytes")
            if raw_cap is not None and len(data) > raw_cap:
                raise OSError(f"arm recorder: {name} exceeds size bound")
        if metadata_total > MAX_METADATA_BYTES:
            raise OSError("arm recorder: metadata bound exceeded")
        if ledger_total > MAX_LEDGER_BYTES:
            raise OSError("arm recorder: ledger size bound exceeded")

    def write_ledger_file(stage_file: str, data: bytes, *, metadata: bool) -> str:
        nonlocal metadata_used, ledger_used
        _write(ledger_paths[stage_file], data)
        if metadata:
            metadata_used += len(data)
        ledger_used += len(data)
        return _sha(data)

    def write_record(stage_file: str, data: bytes, *, metadata: bool = True) -> str:
        nonlocal last_stage, last_sha
        digest = write_ledger_file(stage_file, data, metadata=metadata)
        if metadata:
            last_stage = {
                _START_FILE: "start",
                _INPUT_FILE: "input",
                _EXCHANGE_FILE: "exchange",
                _TRACE_FILE: "trace",
                _TERMINAL_FILE: "terminal",
            }[stage_file]
            last_sha = digest
        return digest

    start_bytes = _encode(
        {
            "schema": START_SCHEMA,
            "ledger_index": ledger_index,
            "primary_position": position,
            "role_ordinal": ROLE_ORDINALS[validated_role],
            "role": validated_role,
            "bundle_sha256": bundle_sha256,
            "case_digest": case_digest,
            "snapshot_id": snapshot_id,
            "input_size": len(authorized),
            "input_sha256": _sha(authorized),
            "started_utc": started_utc,
            "monotonic_start": entry,
            "effective_deadline": effective,
        }
    )
    check_stage([(_START_FILE, start_bytes, True, None)])
    start_sha = write_record(_START_FILE, start_bytes)

    if _read_monotonic() >= effective:
        raise OSError("arm recorder timeout: deadline expired after start")

    input_name = ledger_names[_INPUT_FILE]
    exchange_name = ledger_names[_EXCHANGE_FILE]
    trace_name = ledger_names[_TRACE_FILE]
    input_sha = ""
    exchange_sha = ""

    def sink(stage: str, value: object) -> None:
        nonlocal input_sha, exchange_sha
        if type(stage) is not str:
            raise OSError("arm recorder: sink stage must be built-in str")
        if stage == "input":
            if stages:
                raise OSError("arm recorder: repeated or out-of-order sink stage")
            if type(value) is not bytes:
                raise OSError("arm recorder: input sink value must be built-in bytes")
            if value != authorized:
                raise OSError("arm recorder: input sink bytes do not match authorized input")
            control = validated_role in _CONTROL_ROLES
            source = "snapshot" if control else "companion"
            companion_basename = None if control else companion_input_name
            input_record = _encode(
                {
                    "schema": INPUT_SCHEMA,
                    "start_sha256": start_sha,
                    "source": source,
                    "companion_basename": companion_basename,
                    "input_size": len(value),
                    "input_sha256": _sha(value),
                }
            )
            check_stage([(input_name, input_record, True, None)])
            if not control:
                if len(value) > MAX_COMPANION_INPUT_BYTES:
                    raise OSError("arm recorder: companion input exceeds size bound")
                _write(companion_input_path, value)
            input_sha = write_record(_INPUT_FILE, input_record)
            stages.append("input")
        elif stage == "exchange":
            if stages != ["input"]:
                raise OSError("arm recorder: exchange sink stage out of order")
            received_at = _read_monotonic()
            result = value
            _validate_exchange_record(result, len(authorized))
            stdout_bytes = result.stdout
            stderr_bytes = result.stderr
            exchange_record = _encode(
                {
                    "schema": EXCHANGE_SCHEMA,
                    "input_sha256": input_sha,
                    "status": result.status,
                    "stdout_overflow": result.stdout_overflow,
                    "stderr_overflow": result.stderr_overflow,
                    "input_bytes_sent": result.input_bytes_sent,
                    "exit_code": result.exit_code,
                    "elapsed": result.elapsed,
                    "diagnostic": result.diagnostic,
                    "stdout_size": len(stdout_bytes),
                    "stdout_sha256": _sha(stdout_bytes),
                    "stderr_size": len(stderr_bytes),
                    "stderr_sha256": _sha(stderr_bytes),
                    "received_monotonic": received_at,
                }
            )
            check_stage(
                [
                    (ledger_names[_STDOUT_FILE], stdout_bytes, False, MAX_STDOUT_BYTES),
                    (ledger_names[_STDERR_FILE], stderr_bytes, False, MAX_STDERR_BYTES),
                    (exchange_name, exchange_record, True, None),
                ]
            )
            write_record(_STDOUT_FILE, stdout_bytes, metadata=False)
            write_record(_STDERR_FILE, stderr_bytes, metadata=False)
            exchange_sha = write_record(_EXCHANGE_FILE, exchange_record)
            stages.append("exchange")
        elif stage == "trace":
            if stages != ["input", "exchange"]:
                raise OSError("arm recorder: trace sink stage out of order")
            if type(value) is not bytes:
                raise OSError("arm recorder: trace sink value must be built-in bytes")
            if len(value) > MAX_TRACE_BYTES:
                raise OSError("arm recorder: trace exceeds size bound")
            trace_record = _encode(
                {
                    "schema": TRACE_SCHEMA,
                    "exchange_sha256": exchange_sha,
                    "companion_basename": companion_trace_name,
                    "trace_size": len(value),
                    "trace_sha256": _sha(value),
                }
            )
            check_stage([(trace_name, trace_record, True, None)])
            _write(companion_trace_path, value)
            write_record(_TRACE_FILE, trace_record)
            stages.append("trace")
        else:
            raise OSError("arm recorder: unknown sink stage")
        return None

    failure: _arm.ArmFailure | None = None
    outcome: _arm.ArmOutcome | None = None
    try:
        outcome = _arm.run_arm(
            position=position,
            snapshot=snapshot,
            role=validated_role,
            deadline=effective,
            sink=sink,
            expected_evidence=expected_evidence,
            action_bytes=action_bytes,
        )
    except _arm.ArmFailure as exc:
        failure = _validate_failure(exc)

    def write_terminal(terminal_bytes: bytes) -> None:
        check_stage([(_TERMINAL_FILE, terminal_bytes, True, None)])
        write_record(_TERMINAL_FILE, terminal_bytes)

    if failure is not None:
        now = _read_monotonic()
        if now >= effective:
            raise OSError("arm recorder timeout: deadline expired on executor failure") from failure
        if stages != ["input", "exchange", "trace"][: len(stages)]:
            raise OSError("arm recorder: invalid retained sink stage prefix")
        completed_utc = _ledger._now()
        if type(completed_utc) is not str or completed_utc == "":
            raise ValueError("completion UTC timestamp is invalid")
        terminal_bytes = _encode(
            {
                "schema": TERMINAL_SCHEMA,
                "role": validated_role,
                "status": "failed",
                "prior_stage": last_stage,
                "prior_sha256": last_sha,
                "completed_utc": completed_utc,
                "completed_monotonic": now,
                "command": None,
                "measurements": None,
                "max_abs_x_diff": None,
                "max_abs_normal_diff": None,
                "max_abs_other_diff": None,
                "failure_kind": failure.kind,
                "failure_stage": failure.stage,
                "failure_detail": failure.detail,
            }
        )
        if _read_monotonic() >= effective:
            raise OSError("arm recorder timeout: deadline expired before terminal persistence") from failure
        write_terminal(terminal_bytes)
        if _read_monotonic() >= effective:
            raise OSError("arm recorder timeout: deadline expired during terminal persistence") from failure
        return _LocalFailure(failure)

    now = _read_monotonic()
    if now >= effective:
        raise OSError("arm recorder timeout: deadline expired on executor return")
    _validate_outcome(outcome, position, validated_role)
    if stages != ["input", "exchange", "trace"]:
        raise OSError("arm recorder: missing or repeated sink stages for successful outcome")
    completed_utc = _ledger._now()
    if type(completed_utc) is not str or completed_utc == "":
        raise ValueError("completion UTC timestamp is invalid")
    terminal_bytes = _encode(
        {
            "schema": TERMINAL_SCHEMA,
            "role": validated_role,
            "status": "ok",
            "prior_stage": last_stage,
            "prior_sha256": last_sha,
            "completed_utc": completed_utc,
            "completed_monotonic": now,
            "command": outcome.command,
            "measurements": outcome.measurements,
            "max_abs_x_diff": outcome.max_abs_x_diff,
            "max_abs_normal_diff": outcome.max_abs_normal_diff,
            "max_abs_other_diff": outcome.max_abs_other_diff,
            "failure_kind": None,
            "failure_stage": None,
            "failure_detail": None,
        }
    )
    if _read_monotonic() >= effective:
        raise OSError("arm recorder timeout: deadline expired before terminal persistence")
    write_terminal(terminal_bytes)
    if _read_monotonic() >= effective:
        raise OSError("arm recorder timeout: deadline expired during terminal persistence")
    return outcome


def record_arm(
    *,
    directory,
    companion_root,
    ledger_index,
    position,
    bundle_sha256,
    snapshot,
    role,
    deadline,
    expected_evidence=None,
    action_bytes=None,
):
    """Record one durable single-arm ledger and companion evidence unit."""
    try:
        entry = _read_monotonic()
        result = _record_arm(
            directory=directory,
            companion_root=companion_root,
            ledger_index=ledger_index,
            position=position,
            bundle_sha256=bundle_sha256,
            snapshot=snapshot,
            role=role,
            deadline=deadline,
            expected_evidence=expected_evidence,
            action_bytes=action_bytes,
            entry=entry,
        )
    except (OSError, MemoryError, _ledger.LedgerCapacityError):
        raise
    except Exception as exc:
        raise OSError(
            f"arm recorder failed: {type(exc).__name__}: {_short_detail(exc)}"
        ) from exc
    if type(result) is _LocalFailure:
        raise result.failure
    return result
