"""PRISM-TASK-0040 Part H: local transport between owner and isolated observer job.

One authenticated, single-use, one-request-at-a-time Windows message pipe built on the
Part B channel primitives (a fixed 8192-byte opt-in pipe buffer carries one bounded
envelope). Only version, direction (request/reply/terminal receipt), operation
(sample/event/close), sequence, per-pipe binding, monotonic deadline and an opaque
payload of at most 4096 bytes cross the wire. No pickle, payload logging, process
identities, paths, commands or scientific schema are carried; callers own application
semantics, evidence, admission and deadline policy.
"""

from __future__ import annotations

import ctypes
import math
import struct
import sys
import threading
from dataclasses import dataclass, field
from typing import Any

from . import attribution_channel as _channel

__all__ = (
    "ENVELOPE_SIZE",
    "MAX_PAYLOAD",
    "ObserverChannelClient",
    "ObserverChannelServer",
    "ObserverReply",
    "ObserverRequest",
)

ENVELOPE_VERSION = 1
MAX_PAYLOAD = 4096
_HEADER = struct.Struct("!BBBQ16sdH")
ENVELOPE_SIZE = _HEADER.size
_MAX_MESSAGE = ENVELOPE_SIZE + MAX_PAYLOAD

_DIRECTION_REQUEST = 1
_DIRECTION_REPLY = 2
_DIRECTION_RECEIPT = 3
_OPERATIONS = ("sample", "event", "close")
_OPERATION_TO_CODE = {name: index + 1 for index, name in enumerate(_OPERATIONS)}
_CODE_TO_OPERATION = {index + 1: name for index, name in enumerate(_OPERATIONS)}

_EOF = object()

if sys.platform == "win32":
    from ctypes import wintypes
else:
    wintypes = None


@dataclass(frozen=True, slots=True)
class ObserverRequest:
    """Immutable validated owner request; payload is deliberately omitted from repr."""

    sequence: int
    operation: str
    deadline: float
    payload: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class ObserverReply:
    """Immutable observer reply tied to the exact outstanding request object."""

    request: ObserverRequest
    payload: bytes = field(repr=False)


def _validate_operation(operation: object) -> str:
    if type(operation) is not str or operation not in _OPERATION_TO_CODE:
        raise ValueError("invalid observer operation")
    return operation


def _validate_payload(payload: object) -> bytes:
    if type(payload) is not bytes:
        raise TypeError("observer payload must be bytes")
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("observer payload too large")
    return payload


def _validate_deadline(deadline: object) -> float:
    if type(deadline) not in (int, float):
        raise TypeError("observer deadline must be a finite number")
    try:
        value = float(deadline)
    except OverflowError:
        raise ValueError("observer deadline must be finite") from None
    if not math.isfinite(value) or not (value > 0.0):
        raise ValueError("observer deadline must be finite and positive")
    return value


def _encode_frame(
    *,
    direction: int,
    operation: str,
    sequence: int,
    binding: bytes,
    deadline: float,
    payload: bytes,
) -> bytes:
    if direction not in (_DIRECTION_REQUEST, _DIRECTION_REPLY, _DIRECTION_RECEIPT):
        raise OSError("invalid observer frame")
    if type(operation) is not str or operation not in _OPERATION_TO_CODE:
        raise OSError("invalid observer frame")
    if type(sequence) is not int or sequence < 1 or sequence > _channel._MAX_SEQUENCE:
        raise OSError("invalid observer frame")
    if type(binding) is not bytes or len(binding) != 16:
        raise OSError("invalid observer frame")
    if type(deadline) is not float or not math.isfinite(deadline) or not (deadline > 0.0):
        raise OSError("invalid observer frame")
    if type(payload) is not bytes or len(payload) > MAX_PAYLOAD:
        raise OSError("invalid observer frame")
    if direction == _DIRECTION_RECEIPT and (operation != "close" or payload != b""):
        raise OSError("invalid observer frame")
    return (
        _HEADER.pack(
            ENVELOPE_VERSION,
            direction,
            _OPERATION_TO_CODE[operation],
            sequence,
            binding,
            deadline,
            len(payload),
        )
        + payload
    )


def _decode_frame(raw: bytes) -> tuple[int, str, int, bytes, float, bytes]:
    if type(raw) is not bytes or len(raw) < ENVELOPE_SIZE or len(raw) > _MAX_MESSAGE:
        raise OSError("invalid observer frame length")
    version, direction, operation_code, sequence, binding, deadline, payload_length = (
        _HEADER.unpack_from(raw, 0)
    )
    if version != ENVELOPE_VERSION or direction not in (
        _DIRECTION_REQUEST,
        _DIRECTION_REPLY,
        _DIRECTION_RECEIPT,
    ):
        raise OSError("invalid observer frame")
    operation = _CODE_TO_OPERATION.get(operation_code)
    if operation is None:
        raise OSError("invalid observer frame")
    if sequence < 1 or sequence > _channel._MAX_SEQUENCE:
        raise OSError("invalid observer frame")
    if type(binding) is not bytes or len(binding) != 16:
        raise OSError("invalid observer frame")
    if not math.isfinite(deadline) or not (deadline > 0.0):
        raise OSError("invalid observer frame")
    if payload_length > MAX_PAYLOAD or len(raw) != ENVELOPE_SIZE + payload_length:
        raise OSError("invalid observer frame length")
    if direction == _DIRECTION_RECEIPT and (operation != "close" or payload_length != 0):
        raise OSError("invalid observer frame")
    return direction, operation, sequence, binding, deadline, raw[ENVELOPE_SIZE:]


def _read_message(handle: int) -> Any:
    _channel._require_windows()
    buffer = ctypes.create_string_buffer(_MAX_MESSAGE + 1)
    count = wintypes.DWORD(0)
    if not _channel._K32.ReadFile(
        handle,
        ctypes.cast(buffer, ctypes.c_void_p),
        _MAX_MESSAGE + 1,
        ctypes.byref(count),
        None,
    ):
        code = int(ctypes.get_last_error())
        if code == _channel._ERROR_NO_DATA:
            return None
        if code in (_channel._ERROR_BROKEN_PIPE, _channel._ERROR_PIPE_NOT_CONNECTED):
            return _EOF
        if code == _channel._ERROR_MORE_DATA:
            raise OSError("invalid observer frame length")
        raise OSError("observer channel read failed")
    length = int(count.value)
    if length < ENVELOPE_SIZE or length > _MAX_MESSAGE:
        raise OSError("invalid observer frame length")
    return buffer.raw[:length]


def _write_message(handle: int, data: bytes) -> None:
    if type(data) is not bytes or len(data) < ENVELOPE_SIZE or len(data) > _MAX_MESSAGE:
        raise OSError("invalid observer frame length")
    buffer = (ctypes.c_char * len(data)).from_buffer_copy(data)
    written = wintypes.DWORD(0)
    if not _channel._K32.WriteFile(
        handle,
        ctypes.cast(buffer, ctypes.c_void_p),
        len(data),
        ctypes.byref(written),
        None,
    ):
        raise OSError("observer channel write failed")
    if int(written.value) != len(data):
        raise OSError("observer channel write incomplete")


def _ensure_connected_no_data(handle: int) -> None:
    # A nonblocking read returns no data both for an empty pipe and some closing states;
    # PeekNamedPipe fails closed on a disconnected peer.
    _channel._peek_available(handle)


def _ensure_not_faulted(owner: Any) -> None:
    if owner._faulted:
        raise OSError("observer channel faulted")


class ObserverChannelServer(_channel.ChannelServer):
    """Single-use nonblocking owner side of one observer channel."""

    __slots__ = ("_thread_id", "_busy")

    def __init__(self, job: Any) -> None:
        super().__init__(job)
        self._thread_id: int | None = None
        self._busy = False

    def _new_pipe(self) -> tuple[int, str, bytes]:
        return _channel._create_named_pipe(_channel._OBSERVER_PIPE_BUFFER)

    def __enter__(self) -> "ObserverChannelServer":
        if self._entered or self._closed:
            raise RuntimeError("channel server is single-use")
        try:
            thread_id = threading.get_ident()
        except BaseException:
            self._closed = True
            raise
        super().__enter__()
        self._thread_id = thread_id
        return self

    def try_receive(self) -> Any:
        self._faulted = True
        raise OSError("observer channel does not accept supervision requests")

    def approve(self, *args: Any, **kwargs: Any) -> Any:
        self._faulted = True
        raise OSError("observer channel does not accept supervision approvals")

    def _check_active(self) -> None:
        self._require_active()
        if self._thread_id != threading.get_ident():
            self._faulted = True
            raise OSError("observer channel wrong thread")
        if self._busy:
            self._faulted = True
            raise OSError("observer channel reentrant call")

    def poll_accept(self) -> bool:
        self._check_active()
        self._busy = True
        try:
            result = super().poll_accept()
            _ensure_not_faulted(self)
            return result
        finally:
            self._busy = False

    def offer(self, operation: str, payload: bytes, deadline: float) -> ObserverRequest:
        operation_value = _validate_operation(operation)
        payload_value = _validate_payload(payload)
        deadline_value = _validate_deadline(deadline)
        try:
            self._check_active()
            self._busy = True
            try:
                if self._finished:
                    raise OSError("observer channel finished")
                if not self._authenticated or self._pipe is None:
                    raise OSError("observer channel not authenticated")
                if self._outstanding is not None:
                    raise OSError("observer request already outstanding")
                if not (_channel._now() < deadline_value):
                    raise OSError("observer request deadline expired")
                self._check_peer()
                _ensure_not_faulted(self)
                if not (_channel._now() < deadline_value):
                    raise OSError("observer request deadline expired")
                if _channel._peek_available(self._pipe) != 0:
                    raise OSError("unexpected queued observer data")
                _ensure_not_faulted(self)
                if not (_channel._now() < deadline_value):
                    raise OSError("observer request deadline expired")
                sequence = self._next_sequence
                frame = _encode_frame(
                    direction=_DIRECTION_REQUEST,
                    operation=operation_value,
                    sequence=sequence,
                    binding=self._binding,
                    deadline=deadline_value,
                    payload=payload_value,
                )
                _ensure_not_faulted(self)
                if not (_channel._now() < deadline_value):
                    raise OSError("observer request deadline expired")
                _write_message(self._pipe, frame)
                _ensure_not_faulted(self)
                if not (_channel._now() < deadline_value):
                    raise OSError("observer request deadline expired during send")
                request = ObserverRequest(
                    sequence=sequence,
                    operation=operation_value,
                    deadline=deadline_value,
                    payload=payload_value,
                )
                self._outstanding = request
                self._next_sequence = sequence + 1
                return request
            finally:
                self._busy = False
        except BaseException as exc:
            self._faulted = True
            if _channel._is_fatal_exception(exc) or isinstance(exc, OSError):
                raise
            raise OSError("observer request failed") from exc

    def poll_reply(self) -> ObserverReply | None:
        try:
            self._check_active()
            self._busy = True
            try:
                if self._finished:
                    raise OSError("observer channel finished")
                if not self._authenticated or self._pipe is None:
                    raise OSError("observer channel not authenticated")
                request = self._outstanding
                if request is None:
                    raise OSError("no outstanding observer request")
                deadline_value = request.deadline
                if not (_channel._now() < deadline_value):
                    raise OSError("observer reply deadline expired")
                message = _read_message(self._pipe)
                _ensure_not_faulted(self)
                if message is None:
                    _ensure_connected_no_data(self._pipe)
                    _ensure_not_faulted(self)
                    self._check_peer()
                    _ensure_not_faulted(self)
                    if not (_channel._now() < deadline_value):
                        raise OSError("observer reply deadline expired")
                    return None
                if message is _EOF:
                    raise OSError("observer channel peer closed before close")
                direction, operation, sequence, binding, reply_deadline, payload = (
                    _decode_frame(message)
                )
                if direction != _DIRECTION_REPLY or binding != self._binding:
                    raise OSError("invalid observer reply frame")
                if operation != request.operation or sequence != request.sequence:
                    raise OSError("invalid observer reply match")
                if struct.pack("!d", reply_deadline) != struct.pack("!d", request.deadline):
                    raise OSError("invalid observer reply deadline")
                if not (_channel._now() < deadline_value):
                    raise OSError("observer reply deadline expired")
                self._check_peer()
                _ensure_not_faulted(self)
                if not (_channel._now() < deadline_value):
                    raise OSError("observer reply deadline expired")
                if _channel._peek_available(self._pipe) != 0:
                    raise OSError("unexpected queued observer data")
                _ensure_not_faulted(self)
                if not (_channel._now() < deadline_value):
                    raise OSError("observer reply deadline expired")
                if request.operation == "close":
                    receipt = _encode_frame(
                        direction=_DIRECTION_RECEIPT,
                        operation="close",
                        sequence=request.sequence,
                        binding=self._binding,
                        deadline=request.deadline,
                        payload=b"",
                    )
                    _ensure_not_faulted(self)
                    if not (_channel._now() < deadline_value):
                        raise OSError("observer reply deadline expired")
                    _write_message(self._pipe, receipt)
                    _ensure_not_faulted(self)
                    if not (_channel._now() < deadline_value):
                        raise OSError("observer receipt deadline expired during send")
                reply = ObserverReply(request=request, payload=payload)
                self._outstanding = None
                if request.operation == "close":
                    self._finished = True
                return reply
            finally:
                self._busy = False
        except BaseException as exc:
            self._faulted = True
            if _channel._is_fatal_exception(exc) or isinstance(exc, OSError):
                raise
            raise OSError("observer poll failed") from exc


class ObserverChannelClient(_channel.ChannelClient):
    """Single-use nonblocking observer side of one observer channel."""

    __slots__ = (
        "_thread_id",
        "_outstanding",
        "_busy",
        "_terminal_request",
        "_receipt_confirmed",
    )

    def __init__(self, pipe_name: str) -> None:
        super().__init__(pipe_name)
        self._thread_id: int | None = None
        self._outstanding: ObserverRequest | None = None
        self._busy = False
        self._terminal_request: ObserverRequest | None = None
        self._receipt_confirmed = False

    def __enter__(self) -> "ObserverChannelClient":
        if self._entered or self._closed:
            raise RuntimeError("channel client is single-use")
        try:
            thread_id = threading.get_ident()
        except BaseException:
            self._closed = True
            raise
        super().__enter__()
        self._thread_id = thread_id
        return self

    @property
    def receipt_confirmed(self) -> bool:
        """True only after the bound terminal receipt was polled and verified."""
        return self._receipt_confirmed

    def callback(self, *args: Any, **kwargs: Any) -> Any:
        self._faulted = True
        raise OSError("observer channel does not accept supervision callbacks")

    def _check_active(self) -> None:
        if not self._entered or self._closed:
            raise OSError("observer channel client is not active")
        if self._thread_id != threading.get_ident():
            self._faulted = True
            raise OSError("observer channel wrong thread")
        if self._faulted:
            raise OSError("observer channel client faulted")
        if self._busy:
            self._faulted = True
            raise OSError("observer channel reentrant call")

    def try_receive(self) -> ObserverRequest | None:
        try:
            self._check_active()
            self._busy = True
            try:
                if self._finished:
                    raise OSError("observer channel finished")
                if self._outstanding is not None:
                    raise OSError("observer request already outstanding")
                if self._pipe is None:
                    raise OSError("observer channel client is not active")
                message = _read_message(self._pipe)
                _ensure_not_faulted(self)
                if message is None:
                    _ensure_connected_no_data(self._pipe)
                    _ensure_not_faulted(self)
                    self._check_server_peer()
                    _ensure_not_faulted(self)
                    return None
                if message is _EOF:
                    raise OSError("observer server closed before close")
                direction, operation, sequence, binding, deadline, payload = _decode_frame(
                    message
                )
                if direction != _DIRECTION_REQUEST or binding != self._binding:
                    raise OSError("invalid observer request frame")
                if sequence != self._next_sequence:
                    raise OSError("invalid observer request sequence")
                if not (_channel._now() < deadline):
                    raise OSError("observer request deadline expired")
                self._check_server_peer()
                _ensure_not_faulted(self)
                if not (_channel._now() < deadline):
                    raise OSError("observer request deadline expired")
                if _channel._peek_available(self._pipe) != 0:
                    raise OSError("unexpected queued observer data")
                _ensure_not_faulted(self)
                if not (_channel._now() < deadline):
                    raise OSError("observer request deadline expired")
                request = ObserverRequest(
                    sequence=sequence,
                    operation=operation,
                    deadline=deadline,
                    payload=payload,
                )
                self._next_sequence = sequence + 1
                self._outstanding = request
                return request
            finally:
                self._busy = False
        except BaseException as exc:
            self._faulted = True
            if _channel._is_fatal_exception(exc) or isinstance(exc, OSError):
                raise
            raise OSError("observer receive failed") from exc

    def reply(self, request: ObserverRequest, payload: bytes) -> None:
        if type(request) is not ObserverRequest:
            raise TypeError("invalid observer request")
        payload_value = _validate_payload(payload)
        try:
            self._check_active()
            self._busy = True
            try:
                if self._finished:
                    raise OSError("observer channel finished")
                outstanding = self._outstanding
                if outstanding is None or request is not outstanding:
                    raise OSError("no matching observer request")
                if self._pipe is None:
                    raise OSError("observer channel client is not active")
                deadline = outstanding.deadline
                if not (_channel._now() < deadline):
                    raise OSError("observer reply deadline expired")
                self._check_server_peer()
                _ensure_not_faulted(self)
                if not (_channel._now() < deadline):
                    raise OSError("observer reply deadline expired")
                if _channel._peek_available(self._pipe) != 0:
                    raise OSError("unexpected queued observer data")
                _ensure_not_faulted(self)
                if not (_channel._now() < deadline):
                    raise OSError("observer reply deadline expired")
                frame = _encode_frame(
                    direction=_DIRECTION_REPLY,
                    operation=outstanding.operation,
                    sequence=outstanding.sequence,
                    binding=self._binding,
                    deadline=deadline,
                    payload=payload_value,
                )
                _ensure_not_faulted(self)
                if not (_channel._now() < deadline):
                    raise OSError("observer reply deadline expired")
                _write_message(self._pipe, frame)
                _ensure_not_faulted(self)
                if not (_channel._now() < deadline):
                    raise OSError("observer reply deadline expired during send")
                self._check_server_peer()
                _ensure_not_faulted(self)
                if not (_channel._now() < deadline):
                    raise OSError("observer reply deadline expired")
                self._outstanding = None
                if outstanding.operation == "close":
                    self._terminal_request = outstanding
                    self._finished = True
                return None
            finally:
                self._busy = False
        except BaseException as exc:
            self._faulted = True
            if _channel._is_fatal_exception(exc) or isinstance(exc, OSError):
                raise
            raise OSError("observer reply failed") from exc

    def poll_receipt(self) -> bool | None:
        """Nonblocking terminal receipt poll: None pending, True once verified."""
        try:
            self._check_active()
            self._busy = True
            try:
                if not self._finished:
                    raise OSError("observer channel not finished")
                if self._receipt_confirmed:
                    raise OSError("observer receipt already confirmed")
                request = self._terminal_request
                if request is None or request.operation != "close":
                    raise OSError("no terminal close request")
                if self._pipe is None:
                    raise OSError("observer channel client is not active")
                deadline = request.deadline
                if not (_channel._now() < deadline):
                    raise OSError("observer receipt deadline expired")
                message = _read_message(self._pipe)
                _ensure_not_faulted(self)
                if message is None:
                    _ensure_connected_no_data(self._pipe)
                    _ensure_not_faulted(self)
                    self._check_server_peer()
                    _ensure_not_faulted(self)
                    if not (_channel._now() < deadline):
                        raise OSError("observer receipt deadline expired")
                    return None
                if message is _EOF:
                    raise OSError("observer server closed before receipt")
                direction, operation, sequence, binding, receipt_deadline, payload = (
                    _decode_frame(message)
                )
                if direction != _DIRECTION_RECEIPT or binding != self._binding:
                    raise OSError("invalid observer receipt frame")
                if operation != "close" or sequence != request.sequence:
                    raise OSError("invalid observer receipt match")
                if payload != b"":
                    raise OSError("invalid observer receipt payload")
                if struct.pack("!d", receipt_deadline) != struct.pack("!d", request.deadline):
                    raise OSError("invalid observer receipt deadline")
                if not (_channel._now() < deadline):
                    raise OSError("observer receipt deadline expired")
                self._check_server_peer()
                _ensure_not_faulted(self)
                if not (_channel._now() < deadline):
                    raise OSError("observer receipt deadline expired")
                if _channel._peek_available(self._pipe) != 0:
                    raise OSError("unexpected queued observer data")
                _ensure_not_faulted(self)
                if not (_channel._now() < deadline):
                    raise OSError("observer receipt deadline expired")
                self._receipt_confirmed = True
                return True
            finally:
                self._busy = False
        except BaseException as exc:
            self._faulted = True
            if _channel._is_fatal_exception(exc) or isinstance(exc, OSError):
                raise
            raise OSError("observer receipt failed") from exc
