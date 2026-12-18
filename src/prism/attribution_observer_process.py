"""PRISM-TASK-0052 fixed isolated observer entry and single-use launch helper.

Internal trusted entry point for one future-isolated observer attempt:

- The owner side `launch_observer` accepts only an already-entered 0039 observer
  JobOwner, its matching active Part H ObserverChannelServer, one successful 0050
  HandoffBinding from the owner reservation, the four dedicated absolute trusted data
  directories and explicit finite shared-monotonic startup and service deadlines. It
  launches only this fixed module file through the existing 0039 isolated suspended
  interpreter path, checks startup time around launch/resume and resumes exactly once.
  There are no executable, script, command, shell or import-path inputs, and no
  temporary scripts or telemetry files are created.
- The child side runs as that fixed module file under isolated Python. It validates a
  bounded strict bootstrap token (handoff bytes plus independently pinned digest and
  launch scope, H pipe name, data directories and deadlines), derives its imports from
  this fixed script location, and opens the Part H client. Before writing any claim it
  requires the first authenticated H operation to be the existing Part I start event
  request (sequence 1) within the startup and request deadlines. That exact request
  object is buffered once for the observer service through a minimal adapter without
  acknowledging early or changing H identity/sequence. It then claims through
  `claim_observer_handoff` exactly once (never reserving again), serves with the actual
  Part I ObserverService using the returned authority, and succeeds only after the
  service returns, cleanup completes and the terminal H receipt is confirmed. Every
  failure exits with an explicit nonzero code and no payload, argument or exception
  text is emitted.

Trust boundary: the caller is the trusted serialized owner. SHA-256 values are local
integrity anchors passed through the trusted 0039 launch; this module does not poll H,
authenticate the server, pin code/binding identity, enforce deadlines outside startup
checks or terminate/drain jobs, and it never retries an attempted launch. The owner
also owns H authentication/polling, deadline enforcement, termination/drain, recovery
and disposition. Nothing here grants execution, recovery, release or experiments.
"""

from __future__ import annotations

import math
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _SOURCE_ROOT = Path(__file__).resolve().parent.parent
    if str(_SOURCE_ROOT) not in sys.path:
        sys.path.insert(0, str(_SOURCE_ROOT))
    from prism import attribution_channel as _channel
    from prism import attribution_handoff as _handoff
    from prism import attribution_job as _jobs
    from prism import attribution_observer as _observer
    from prism import attribution_observer_channel as _observer_channel
else:
    from . import attribution_channel as _channel
    from . import attribution_handoff as _handoff
    from . import attribution_job as _jobs
    from . import attribution_observer as _observer
    from . import attribution_observer_channel as _observer_channel

__all__ = ("launch_observer",)

_SCRIPT_PATH = Path(__file__).resolve()
_BOOTSTRAP_MAGIC = b"PRISMOP1"
_BOOTSTRAP_VERSION = 1
_HEADER = struct.Struct("!8sBBBHdd32s32s")
_LENGTH = struct.Struct("!H")
_MAX_BOOTSTRAP_BYTES = 4096
_MAX_TOKEN_CHARS = _MAX_BOOTSTRAP_BYTES * 2
_MAX_PIPE_NAME_BYTES = 256
_MAX_PATH_BYTES = 512
_HEX_DIGITS = frozenset("0123456789abcdef")
_KIND_CODE = {"reference": 1, "action": 2}
_CODE_KIND = {1: "reference", 2: "action"}
_PATH_TYPE = type(Path("."))
_POLL_INTERVAL = 0.002


def _deadline(value: object, name: str) -> float:
    if type(value) not in (int, float):
        raise TypeError(f"{name} must be a built-in number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def _hex64(value: object, name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a built-in str")
    if len(value) != 64 or any(char not in _HEX_DIGITS for char in value):
        raise ValueError(f"{name} must be lowercase 64-hex")
    return value


def _checked_pipe_name(value: object) -> str:
    if type(value) is not str:
        raise TypeError("observer pipe name must be a built-in str")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("invalid observer pipe name") from None
    if len(encoded) > _MAX_PIPE_NAME_BYTES:
        raise ValueError("invalid observer pipe name")
    try:
        _channel._parse_pipe_name(value)
    except (TypeError, ValueError):
        raise ValueError("invalid observer pipe name") from None
    return value


def _checked_directory(value: object) -> Path:
    if type(value) is not _PATH_TYPE:
        raise TypeError("observer directory must be an exact pathlib.Path")
    if not value.is_absolute():
        raise ValueError("observer directory must be absolute")
    text = str(value)
    if "\x00" in text:
        raise ValueError("observer directory contains NUL")
    if not value.parts or any(part in ("", ".", "..") for part in value.parts):
        raise ValueError("observer directory must not contain traversal")
    try:
        encoded = text.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("observer directory is not valid UTF-8") from None
    if not encoded or len(encoded) > _MAX_PATH_BYTES:
        raise ValueError("observer directory length out of range")
    try:
        checked = _handoff._validate_directory(value)
    except (TypeError, ValueError, OSError):
        raise ValueError("observer directory unavailable") from None
    if type(checked) is not _PATH_TYPE:
        raise ValueError("observer directory unavailable")
    return checked


@dataclass(frozen=True, slots=True)
class _Bootstrap:
    handoff_bytes: bytes
    expected_digest: str
    launch_binding: _handoff.LaunchBinding
    pipe_name: str
    slot_directory: Path
    claims_directory: Path
    samples_directory: Path
    events_directory: Path
    startup_deadline: float
    service_deadline: float

    def __post_init__(self) -> None:
        if type(self.handoff_bytes) is not bytes:
            raise TypeError("handoff_bytes must be built-in bytes")
        if len(self.handoff_bytes) != _handoff.HANDOFF_BYTES:
            raise ValueError("invalid observer handoff bytes")
        expected = _hex64(self.expected_digest, "expected_digest")
        if type(self.launch_binding) is not _handoff.LaunchBinding:
            raise TypeError("launch_binding must be an exact LaunchBinding")
        try:
            decoded = _handoff._decode_handoff(self.handoff_bytes, expected)
        except (TypeError, ValueError, OSError):
            raise ValueError("invalid observer bootstrap") from None
        binding = self.launch_binding
        if (
            decoded.kind != binding.kind
            or decoded.ordinal != binding.ordinal
            or decoded.planned_positions != binding.planned_positions
            or decoded.manifest_sha256 != binding.manifest_sha256
        ):
            raise ValueError("invalid observer bootstrap scope")
        object.__setattr__(self, "pipe_name", _checked_pipe_name(self.pipe_name))
        for name in (
            "slot_directory",
            "claims_directory",
            "samples_directory",
            "events_directory",
        ):
            object.__setattr__(self, name, _checked_directory(getattr(self, name)))
        object.__setattr__(
            self, "startup_deadline", _deadline(self.startup_deadline, "startup_deadline")
        )
        object.__setattr__(
            self, "service_deadline", _deadline(self.service_deadline, "service_deadline")
        )


def _encode_bootstrap(bootstrap: _Bootstrap) -> str:
    if type(bootstrap) is not _Bootstrap:
        raise TypeError("bootstrap must be an exact _Bootstrap")
    binding = bootstrap.launch_binding
    try:
        parts = [
            _HEADER.pack(
                _BOOTSTRAP_MAGIC,
                _BOOTSTRAP_VERSION,
                _KIND_CODE[binding.kind],
                binding.planned_positions,
                binding.ordinal,
                bootstrap.startup_deadline,
                bootstrap.service_deadline,
                bytes.fromhex(bootstrap.expected_digest),
                bytes.fromhex(binding.manifest_sha256),
            ),
            bootstrap.handoff_bytes,
        ]
    except (KeyError, struct.error, ValueError):
        raise ValueError("invalid observer bootstrap") from None
    texts = (
        bootstrap.pipe_name,
        str(bootstrap.slot_directory),
        str(bootstrap.claims_directory),
        str(bootstrap.samples_directory),
        str(bootstrap.events_directory),
    )
    for index, text in enumerate(texts):
        try:
            encoded = text.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("invalid observer bootstrap") from None
        limit = _MAX_PIPE_NAME_BYTES if index == 0 else _MAX_PATH_BYTES
        if not encoded or len(encoded) > limit:
            raise ValueError("invalid observer bootstrap")
        parts.append(_LENGTH.pack(len(encoded)))
        parts.append(encoded)
    raw = b"".join(parts)
    if len(raw) > _MAX_BOOTSTRAP_BYTES:
        raise ValueError("invalid observer bootstrap")
    return raw.hex()


def _decode_bootstrap(token: object) -> _Bootstrap:
    if type(token) is not str:
        raise TypeError("observer bootstrap token must be a built-in str")
    if (
        len(token) == 0
        or len(token) > _MAX_TOKEN_CHARS
        or len(token) % 2 != 0
        or any(char not in _HEX_DIGITS for char in token)
    ):
        raise ValueError("invalid observer bootstrap")
    try:
        raw = bytes.fromhex(token)
    except ValueError:
        raise ValueError("invalid observer bootstrap") from None
    minimum = _HEADER.size + _handoff.HANDOFF_BYTES + 5 * _LENGTH.size
    if len(raw) < minimum or len(raw) > _MAX_BOOTSTRAP_BYTES:
        raise ValueError("invalid observer bootstrap")
    (
        magic,
        version,
        kind_code,
        planned,
        ordinal,
        startup_deadline,
        service_deadline,
        expected_raw,
        manifest_raw,
    ) = _HEADER.unpack_from(raw, 0)
    if magic != _BOOTSTRAP_MAGIC or version != _BOOTSTRAP_VERSION:
        raise ValueError("invalid observer bootstrap")
    kind = _CODE_KIND.get(kind_code)
    if kind is None:
        raise ValueError("invalid observer bootstrap")
    offset = _HEADER.size
    handoff_bytes = raw[offset : offset + _handoff.HANDOFF_BYTES]
    offset += _handoff.HANDOFF_BYTES
    strings: list[str] = []
    for index in range(5):
        if offset + _LENGTH.size > len(raw):
            raise ValueError("invalid observer bootstrap")
        (length,) = _LENGTH.unpack_from(raw, offset)
        offset += _LENGTH.size
        limit = _MAX_PIPE_NAME_BYTES if index == 0 else _MAX_PATH_BYTES
        if length == 0 or length > limit or offset + length > len(raw):
            raise ValueError("invalid observer bootstrap")
        chunk = raw[offset : offset + length]
        offset += length
        try:
            text = chunk.decode("utf-8", "strict")
        except UnicodeDecodeError:
            raise ValueError("invalid observer bootstrap") from None
        if "\x00" in text:
            raise ValueError("invalid observer bootstrap")
        strings.append(text)
    if offset != len(raw):
        raise ValueError("invalid observer bootstrap")
    try:
        launch_binding = _handoff.LaunchBinding(
            kind=kind,
            ordinal=ordinal,
            planned_positions=planned,
            manifest_sha256=manifest_raw.hex(),
        )
        return _Bootstrap(
            handoff_bytes=handoff_bytes,
            expected_digest=expected_raw.hex(),
            launch_binding=launch_binding,
            pipe_name=strings[0],
            slot_directory=Path(strings[1]),
            claims_directory=Path(strings[2]),
            samples_directory=Path(strings[3]),
            events_directory=Path(strings[4]),
            startup_deadline=startup_deadline,
            service_deadline=service_deadline,
        )
    except (TypeError, ValueError):
        raise ValueError("invalid observer bootstrap") from None


class _FirstRequestAdapter:
    """Minimal H client adapter that replays one exact request once for Part I."""

    __slots__ = ("_client", "_first", "_first_request", "_startup_deadline")

    def __init__(
        self, client: Any, first_request: Any, startup_deadline: float
    ) -> None:
        self._client = client
        self._first = first_request
        self._first_request = first_request
        self._startup_deadline = startup_deadline

    def try_receive(self) -> Any:
        first = self._first
        if first is not None:
            self._first = None
            return first
        return self._client.try_receive()

    def reply(self, request: Any, payload: bytes) -> None:
        if request is self._first_request:
            if not (time.monotonic() < self._startup_deadline):
                raise OSError("observer startup deadline expired before first reply")
            result = self._client.reply(request, payload)
            if not (time.monotonic() < self._startup_deadline):
                raise OSError("observer startup deadline expired after first reply")
            return result
        return self._client.reply(request, payload)

    def poll_receipt(self) -> Any:
        return self._client.poll_receipt()


def _await_first_start(client: Any, startup_deadline: float) -> Any:
    while True:
        if not (time.monotonic() < startup_deadline):
            raise OSError("observer startup deadline expired")
        request = client.try_receive()
        if request is None:
            remaining = startup_deadline - time.monotonic()
            if remaining <= 0.0:
                raise OSError("observer startup deadline expired")
            time.sleep(min(_POLL_INTERVAL, remaining))
            continue
        return request


def _validate_first_start(request: Any, startup_deadline: float) -> float:
    if type(request) is not _observer_channel.ObserverRequest:
        raise OSError("invalid observer first request")
    if type(request.sequence) is not int or request.sequence != 1:
        raise OSError("invalid observer first request sequence")
    if request.operation != "event":
        raise OSError("observer first request must be start event")
    request_deadline = _deadline(request.deadline, "request deadline")
    if not (time.monotonic() < startup_deadline):
        raise OSError("observer startup deadline expired")
    if not (time.monotonic() < request_deadline):
        raise OSError("observer request deadline expired")
    try:
        event = _observer.decode_event_request(request.payload)
    except (TypeError, ValueError, OSError):
        raise OSError("invalid observer start event") from None
    if event.record_type != "start" or any(
        field is not None
        for field in (
            event.event,
            event.channel_sequence,
            event.position,
            event.sample_sequence,
            event.deadline,
            event.disposition,
            event.fault,
        )
    ):
        raise OSError("observer first request must be start event")
    if not (time.monotonic() < startup_deadline):
        raise OSError("observer startup deadline expired")
    if not (time.monotonic() < request_deadline):
        raise OSError("observer request deadline expired")
    return request_deadline


def _require_live_deadlines(
    bootstrap: _Bootstrap, request_deadline: float, *, include_service: bool
) -> None:
    now = time.monotonic()
    if not (now < bootstrap.startup_deadline):
        raise OSError("observer startup deadline expired")
    if not (now < request_deadline):
        raise OSError("observer request deadline expired")
    if include_service and not (now < bootstrap.service_deadline):
        raise OSError("observer service deadline expired")


def _require_receipt(client: Any) -> None:
    if getattr(client, "receipt_confirmed", False) is not True:
        raise OSError("observer receipt unconfirmed")
    if getattr(client, "finished", False) is not True:
        raise OSError("observer channel unfinished")


def _run_child(token: object) -> int:
    try:
        bootstrap = _decode_bootstrap(token)
    except BaseException:
        return 1
    try:
        with _observer_channel.ObserverChannelClient(bootstrap.pipe_name) as client:
            first_request = _await_first_start(client, bootstrap.startup_deadline)
            request_deadline = _validate_first_start(
                first_request, bootstrap.startup_deadline
            )
            _require_live_deadlines(bootstrap, request_deadline, include_service=True)
            authority = _handoff.claim_observer_handoff(
                bootstrap.handoff_bytes,
                expected_digest=bootstrap.expected_digest,
                launch_binding=bootstrap.launch_binding,
                slot_directory=bootstrap.slot_directory,
                claims_directory=bootstrap.claims_directory,
                samples_directory=bootstrap.samples_directory,
                events_directory=bootstrap.events_directory,
            )
            _require_live_deadlines(bootstrap, request_deadline, include_service=True)
            adapter = _FirstRequestAdapter(
                client, first_request, bootstrap.startup_deadline
            )
            with _observer.ObserverService(
                adapter,
                authority.reservation,
                authority.allowance,
                bootstrap.samples_directory,
                bootstrap.events_directory,
                bootstrap.service_deadline,
            ) as service:
                _require_live_deadlines(
                    bootstrap, request_deadline, include_service=True
                )
                service.serve()
            if not (time.monotonic() < bootstrap.service_deadline):
                raise OSError("observer service deadline expired after cleanup")
            _require_receipt(client)
        if not (time.monotonic() < bootstrap.service_deadline):
            raise OSError("observer service deadline expired after cleanup")
        return 0
    except BaseException:
        return 1


def _script_main(argv: object) -> int:
    try:
        if type(argv) is not list or len(argv) != 2:
            return 1
        token = argv[1]
        return _run_child(token)
    except BaseException:
        return 1


def launch_observer(
    job: object,
    server: object,
    binding: object,
    *,
    slot_directory: object,
    claims_directory: object,
    samples_directory: object,
    events_directory: object,
    startup_deadline: object,
    service_deadline: object,
) -> _jobs.ProcessIdentity:
    """Launch the fixed observer module once in an entered 0039 observer job.

    The caller supplies a real 0050 HandoffBinding returned by the owner reservation,
    the matching active Part H server for that job, the four trusted dedicated
    directories and explicit finite shared-monotonic deadlines. This helper never
    reserves a slot, polls H, authenticates the peer, terminates jobs or retries.
    """
    if type(job) is not _jobs.JobOwner:
        raise TypeError("job must be an exact JobOwner")
    try:
        job._require_active()
    except RuntimeError:
        raise ValueError("observer job owner is not active") from None
    if type(server) is not _observer_channel.ObserverChannelServer:
        raise TypeError("server must be an exact ObserverChannelServer")
    if getattr(server, "_job", None) is not job:
        raise ValueError("observer channel server does not match job owner")
    try:
        server._require_active()
        if server.authenticated or server.finished:
            raise ValueError("observer channel server is not fresh")
        pipe_name = server.pipe_name
    except ValueError:
        raise
    except (RuntimeError, OSError):
        raise ValueError("observer channel server is not active") from None
    if type(binding) is not _handoff.HandoffBinding:
        raise TypeError("binding must be an exact HandoffBinding")
    slot = _checked_directory(slot_directory)
    claims = _checked_directory(claims_directory)
    samples = _checked_directory(samples_directory)
    events = _checked_directory(events_directory)
    startup = _deadline(startup_deadline, "startup_deadline")
    service = _deadline(service_deadline, "service_deadline")
    try:
        launch_binding = _handoff.LaunchBinding(
            kind=binding.kind,
            ordinal=binding.ordinal,
            planned_positions=binding.planned_positions,
            manifest_sha256=binding.manifest_sha256,
        )
        bootstrap = _Bootstrap(
            handoff_bytes=binding.to_bytes(),
            expected_digest=binding.digest,
            launch_binding=launch_binding,
            pipe_name=pipe_name,
            slot_directory=slot,
            claims_directory=claims,
            samples_directory=samples,
            events_directory=events,
            startup_deadline=startup,
            service_deadline=service,
        )
        token = _encode_bootstrap(bootstrap)
    except (TypeError, ValueError, OSError):
        raise ValueError("invalid observer bootstrap") from None
    if not (time.monotonic() < startup):
        raise TimeoutError("observer startup deadline expired before launch")
    identity = job.launch_suspended(str(_SCRIPT_PATH), (token,), deadline=startup)
    if not (time.monotonic() < startup):
        raise TimeoutError("observer startup deadline expired after launch")
    job.resume()
    if not (time.monotonic() < startup):
        raise TimeoutError("observer startup deadline expired after resume")
    return identity


if __name__ == "__main__":
    raise SystemExit(_script_main(sys.argv))
