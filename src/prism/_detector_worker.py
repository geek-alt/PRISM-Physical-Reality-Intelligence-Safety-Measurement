"""PRISM-TASK-0008: one-shot isolated CPU SSDLite worker.

Reads exactly one bounded Observation packet from stdin (through EOF, trailing data rejected),
checks the pinned isolated environment and cached weights before loading, runs one CPU forward
pass with COCO_V1 transforms and emits one strict UTF-8 JSON result on stdout. Any failure writes
a concise diagnostic to stderr and exits nonzero with no stdout JSON.
"""

from __future__ import annotations

import hashlib
import json
import platform
import site
import sys
import time
from pathlib import Path
from typing import Any

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOURCE_ROOT))
from prism.observation import Observation

SCHEMA = "prism-detector-result-v1"
EXPECTED_PYTHON = "3.11.0"
EXPECTED_NUMPY = "2.4.6"
EXPECTED_TORCH = "2.10.0+cpu"
EXPECTED_TORCHVISION = "0.25.0+cpu"
TORCH_THREADS = 4
WEIGHTS_FILENAME = "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
EXPECTED_WEIGHTS_SHA256 = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = REPO_ROOT / ".cache" / WEIGHTS_FILENAME
PACKET_BYTES = 307211  # fixed Observation wire length: header + 320*320*3 pixels


def _read_observation(stream: Any) -> Observation:
    payload = stream.read(PACKET_BYTES + 1)
    if len(payload) > PACKET_BYTES:
        raise ValueError("trailing data after observation packet")
    return Observation.from_bytes(payload)


def _package_origin_in_venv(module: Any, venv_root: Path) -> bool:
    origin = getattr(module, "__file__", None)
    if not origin:
        return False
    try:
        path = Path(origin).resolve()
    except OSError:
        return False
    return path.is_relative_to(venv_root)


def _check_environment() -> tuple[Any, Any, Any, Path]:
    if sys.flags.isolated != 1 or site.ENABLE_USER_SITE:
        raise RuntimeError("worker requires isolated mode (-I) without user site")
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("worker is not running inside an isolated virtual environment")
    venv_root = Path(sys.prefix).resolve()
    if Path(sys.executable).resolve().parent.parent != venv_root:
        raise RuntimeError("worker executable is outside the active virtual environment")
    if platform.python_version() != EXPECTED_PYTHON:
        raise RuntimeError("worker Python version mismatch")

    import numpy as np
    import torch
    import torchvision

    if np.__version__ != EXPECTED_NUMPY:
        raise RuntimeError("worker NumPy version mismatch")
    if torch.__version__ != EXPECTED_TORCH:
        raise RuntimeError("worker torch version mismatch")
    if torchvision.__version__ != EXPECTED_TORCHVISION:
        raise RuntimeError("worker torchvision version mismatch")
    for name, module in (("numpy", np), ("torch", torch), ("torchvision", torchvision)):
        if not _package_origin_in_venv(module, venv_root):
            raise RuntimeError(f"worker {name} origin is outside the isolated environment")
    return np, torch, torchvision, venv_root


def _check_weights() -> tuple[Path, str]:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError("cached SSDLite weights not found")
    digest = hashlib.sha256(CHECKPOINT_PATH.read_bytes()).hexdigest()
    if digest != EXPECTED_WEIGHTS_SHA256:
        raise RuntimeError("cached SSDLite weights SHA-256 mismatch")
    return CHECKPOINT_PATH, digest


def _load_model(torch: Any) -> tuple[Any, Any, float]:
    from torchvision.models.detection import (
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large,
    )

    torch.set_num_threads(TORCH_THREADS)
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    transform = weights.transforms()
    load_start = time.perf_counter_ns()
    net = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    state = torch.load(str(CHECKPOINT_PATH), map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    net.eval()
    load_ms = (time.perf_counter_ns() - load_start) / 1e6
    if net.training:
        raise RuntimeError("model is not in eval mode")
    if int(torch.get_num_threads()) != TORCH_THREADS:
        raise RuntimeError("torch thread configuration mismatch")
    if any(parameter.device.type != "cpu" for parameter in net.parameters()):
        raise RuntimeError("model parameters are not on CPU")
    return net, transform, load_ms


def _infer(
    observation: Observation, torch: Any, net: Any, transform: Any
) -> tuple[dict[str, list[Any]], float, float, bool]:
    rgb = observation.rgb()
    image = torch.from_numpy(rgb).permute(2, 0, 1)
    if image.dtype != torch.uint8 or tuple(image.shape) != (3, 320, 320):
        raise RuntimeError("worker image tensor is not CHW uint8 320x320")
    with torch.inference_mode():
        inference_active = bool(torch.is_inference_mode_enabled())
        t0 = time.perf_counter_ns()
        transformed = transform(image)
        t1 = time.perf_counter_ns()
        prediction = net([transformed])[0]
        t2 = time.perf_counter_ns()
    prediction_out = {
        "boxes": prediction["boxes"].tolist(),
        "labels": prediction["labels"].tolist(),
        "scores": prediction["scores"].tolist(),
    }
    return prediction_out, (t1 - t0) / 1e6, (t2 - t1) / 1e6, inference_active


def detect_once(observation: Observation) -> dict[str, Any]:
    """Run one complete detection and return the worker JSON record."""
    np, torch, torchvision, venv_root = _check_environment()
    checkpoint_path, weights_digest = _check_weights()
    net, transform, load_ms = _load_model(torch)
    prediction, transform_ms, forward_ms, inference_active = _infer(
        observation, torch, net, transform
    )
    provenance = {
        "python": platform.python_version(),
        "python_executable": str(Path(sys.executable).resolve()),
        "venv_prefix": str(venv_root),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "model": "ssdlite320_mobilenet_v3_large",
        "weights": "COCO_V1",
        "weights_sha256": weights_digest,
        "backbone_pretrained": False,
        "weights_only_load": True,
        "device": "cpu",
        "eval_mode": not bool(net.training),
        "inference_mode": inference_active,
        "configured_torch_threads": TORCH_THREADS,
        "torch_threads": int(torch.get_num_threads()),
        "transform": "SSDLite320_MobileNet_V3_Large_Weights.COCO_V1.transforms()",
    }
    return {
        "schema": SCHEMA,
        "pixel_sha256": hashlib.sha256(observation.pixels).hexdigest(),
        "prediction": prediction,
        "provenance": provenance,
        "timings_ms": {
            "model_load": load_ms,
            "transform": transform_ms,
            "forward": forward_ms,
        },
    }


def main() -> int:
    try:
        observation = _read_observation(sys.stdin.buffer)
        record = detect_once(observation)
        encoded = json.dumps(
            record, allow_nan=False, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8") + b"\n"
    except Exception as exc:
        message = f"detector worker error: {type(exc).__name__}: {exc}\n"
        sys.stderr.buffer.write(message.encode("utf-8"))
        sys.stderr.buffer.flush()
        return 1
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
