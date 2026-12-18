"""PRISM-TASK-0040 Part F: dual-job supervision owner context and owner memory observation.

Minimal single-use context owning two independent verified 0039 JobOwner instances
(observer and invocation) with explicit independent page-aligned commit limits and a
positive owner reserve inside the RESOURCE_BUDGET application memory ceiling. No default
production thresholds, handle transfer, external job copies, background threads, callbacks
or launch machinery. Also exposes read-only observation of this owner process's creation
identity and memory counters as a 0039 MemberObservation. No admission policy.
"""

from __future__ import annotations

import os
import sys
from typing import Any

from prism import attribution_job as jobs

__all__ = ("DualJobOwner",)

# RESOURCE_BUDGET.md hard provisional application memory ceiling (decimal bytes).
_APPLICATION_MEMORY_CEILING_BYTES = 24_000_000_000


def _safe_label(exc: BaseException) -> str:
    """Bounded fixed diagnostic label; never invokes exception formatting."""
    try:
        if isinstance(exc, MemoryError):
            return "MemoryError"
        if isinstance(exc, OSError):
            return "OSError"
        if isinstance(exc, KeyboardInterrupt):
            return "KeyboardInterrupt"
        if isinstance(exc, SystemExit):
            return "SystemExit"
        if not isinstance(exc, Exception):
            return "BaseException"
        return "Exception"
    except BaseException:
        return "BaseException"


def _is_fatal(exc: BaseException) -> bool:
    try:
        return bool(jobs._is_fatal_exception(exc))
    except BaseException:
        return True


def _add_note_safe(exc: BaseException, text: str) -> None:
    """Attach a bounded note through the built-in method without subclass callbacks."""
    try:
        BaseException.add_note(exc, text)
    except BaseException:
        pass


def _observe_current_process() -> jobs.MemberObservation:
    if sys.platform != "win32":
        raise OSError("owner process observation requires Windows")
    jobs._require_supported()
    pid = os.getpid()
    if type(pid) is not int or pid <= 0:
        raise OSError("invalid owner process id")
    handle = jobs._open_process(pid)
    try:
        observed_pid = jobs._process_id_from_handle(handle)
        if type(observed_pid) is not int or observed_pid != pid:
            raise OSError("owner process PID mismatch")
        creation_time = jobs._process_creation_time(handle)
        if type(creation_time) is not int or creation_time <= 0:
            raise OSError("invalid owner process creation time")
        counters = jobs._read_process_memory(handle)
        if type(counters) is not tuple or len(counters) != 2:
            raise OSError("invalid owner process memory counters")
        working_set, private_bytes = counters
        if (
            type(working_set) is not int
            or type(private_bytes) is not int
            or working_set < 0
            or private_bytes < 0
        ):
            raise OSError("invalid owner process memory counters")
        observation = jobs.MemberObservation(
            pid=pid,
            creation_time=creation_time,
            working_set_bytes=working_set,
            private_bytes=private_bytes,
            status="ok",
            diagnostic=None,
        )
    except BaseException as exc:
        try:
            jobs._close_handle(handle, "owner observation process")
        except BaseException as close_exc:
            if _is_fatal(exc):
                try:
                    _add_note_safe(
                        exc, f"cleanup failed: {_safe_label(close_exc)}"
                    )
                except BaseException:
                    pass
            elif _is_fatal(close_exc):
                raise close_exc from exc
            else:
                raise OSError(
                    "owner observation failed: "
                    f"{_safe_label(exc)}; cleanup failed: {_safe_label(close_exc)}"
                ) from exc
        raise
    try:
        jobs._close_handle(handle, "owner observation process")
    except BaseException as close_exc:
        if _is_fatal(close_exc):
            raise
        raise OSError(
            f"owner observation handle close failed: {_safe_label(close_exc)}"
        ) from close_exc
    return observation


class DualJobOwner:
    """Single-use context owning independent observer and invocation JobOwners."""

    __slots__ = (
        "_observer",
        "_invocation",
        "_entered",
        "_closed",
        "_observer_entered",
        "_invocation_entered",
    )

    def __init__(
        self,
        *,
        observer_commit_limit: int,
        invocation_commit_limit: int,
        owner_reserve: int,
    ) -> None:
        if sys.platform != "win32":
            raise OSError("dual job containment requires Windows")
        for name, value in (
            ("observer_commit_limit", observer_commit_limit),
            ("invocation_commit_limit", invocation_commit_limit),
            ("owner_reserve", owner_reserve),
        ):
            if type(value) is not int:
                raise TypeError(f"{name} must be a built-in int")
        if owner_reserve <= 0:
            raise ValueError("owner reserve must be positive")
        if (
            observer_commit_limit + invocation_commit_limit + owner_reserve
            > _APPLICATION_MEMORY_CEILING_BYTES
        ):
            raise ValueError(
                "combined commit reservation exceeds application memory ceiling"
            )
        self._observer = jobs.JobOwner(observer_commit_limit)
        self._invocation = jobs.JobOwner(invocation_commit_limit)
        self._entered = False
        self._closed = False
        self._observer_entered = False
        self._invocation_entered = False

    @property
    def observer(self) -> jobs.JobOwner:
        return self._observer

    @property
    def invocation(self) -> jobs.JobOwner:
        return self._invocation

    def _require_active(self) -> None:
        if not self._entered or self._closed:
            raise RuntimeError("dual job owner is not active")

    def owner_observation(self) -> jobs.MemberObservation:
        self._require_active()
        return _observe_current_process()

    def __enter__(self) -> "DualJobOwner":
        if self._entered or self._closed:
            raise RuntimeError("dual job owner is single-use")
        try:
            try:
                self._observer.__enter__()
            finally:
                self._observer_entered = bool(
                    getattr(self._observer, "_entered", False)
                )
            try:
                self._invocation.__enter__()
            finally:
                self._invocation_entered = bool(
                    getattr(self._invocation, "_entered", False)
                )
        except BaseException as exc:
            self._closed = True
            self._entered = False
            errors, fatal_labels, fatal = self._close_entered()
            self._apply_cleanup(exc, errors, fatal_labels, fatal)
            raise
        self._entered = True
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        if not self._entered:
            return False
        self._entered = False
        self._closed = True
        errors, fatal_labels, fatal = self._close_entered()
        return self._apply_cleanup(exc, errors, fatal_labels, fatal)

    def _close_entered(
        self,
    ) -> tuple[list[str], list[str], BaseException | None]:
        errors: list[str] = []
        fatal_labels: list[str] = []
        fatal: BaseException | None = None
        for name, flag, owner in (
            ("invocation", "_invocation_entered", self._invocation),
            ("observer", "_observer_entered", self._observer),
        ):
            if not getattr(self, flag):
                continue
            setattr(self, flag, False)
            try:
                owner.__exit__(None, None, None)
            except BaseException as cleanup_exc:
                label = _safe_label(cleanup_exc)
                if _is_fatal(cleanup_exc):
                    if fatal is None:
                        fatal = cleanup_exc
                    try:
                        fatal_labels.append(label)
                    except BaseException:
                        pass
                else:
                    try:
                        errors.append(f"{name} cleanup failed: {label}")
                    except BaseException:
                        pass
        return errors, fatal_labels, fatal

    def _apply_cleanup(
        self,
        exc: BaseException | None,
        errors: list[str],
        fatal_labels: list[str],
        fatal: BaseException | None,
    ) -> bool:
        if exc is not None:
            if _is_fatal(exc):
                for message in errors:
                    try:
                        _add_note_safe(exc, f"cleanup failed: {message}")
                    except BaseException:
                        pass
                for label in fatal_labels:
                    try:
                        _add_note_safe(exc, f"cleanup raised {label}")
                    except BaseException:
                        pass
                return False
            if fatal is not None:
                if errors:
                    try:
                        _add_note_safe(
                            fatal, f"cleanup failed: {'; '.join(errors)}"
                        )
                    except BaseException:
                        pass
                for label in fatal_labels:
                    try:
                        _add_note_safe(fatal, f"cleanup raised {label}")
                    except BaseException:
                        pass
                raise fatal from exc
            if errors:
                raise OSError(
                    f"dual job cleanup failed: {'; '.join(errors)}"
                ) from exc
            return False
        if fatal is not None:
            if errors:
                try:
                    _add_note_safe(fatal, f"cleanup failed: {'; '.join(errors)}")
                except BaseException:
                    pass
            for label in fatal_labels:
                try:
                    _add_note_safe(fatal, f"cleanup raised {label}")
                except BaseException:
                    pass
            raise fatal
        if errors:
            raise OSError(f"dual job cleanup failed: {'; '.join(errors)}")
        return False
