"""PRISM-TASK-0064: one-shot isolated CPU worker for pinned M1 detectors.

Reads exactly one bounded Observation packet from stdin and accepts exactly one model name
argument. Checks the pinned isolated environment, cached weight digest, strict local state
dict, model/transform identity and CPU/thread configuration before one CPU forward pass.
Emits one strict UTF-8 JSON record on stdout; failures write stderr and exit nonzero.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

_SOURCE_ROOT = Path(__file__).resolve().parents[1]
if str(_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOURCE_ROOT))
from prism import _detector_worker
from prism.observation import Observation

SCHEMA = "prism-detector-result-v1"
EXPECTED_PYTHON = "3.11.0"
EXPECTED_NUMPY = "2.4.6"
EXPECTED_TORCH = "2.10.0+cpu"
EXPECTED_TORCHVISION = "0.25.0+cpu"
TORCH_THREADS = 4
REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = REPO_ROOT / ".cache"

MODEL_SPECS: dict[str, dict[str, str]] = {
    "ssdlite": {
        "model": "ssdlite320_mobilenet_v3_large",
        "weights": "COCO_V1",
        "filename": "ssdlite320_mobilenet_v3_large_coco-a79551df.pth",
        "weights_sha256": (
            "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
        ),
        "transform": "SSDLite320_MobileNet_V3_Large_Weights.COCO_V1.transforms()",
        "constructor": "ssdlite320_mobilenet_v3_large",
        "weights_enum": "SSDLite320_MobileNet_V3_Large_Weights",
        "net_class": "SSD",
        "transform_class": "ObjectDetection",
    },
    "fasterrcnn": {
        "model": "fasterrcnn_mobilenet_v3_large_320_fpn",
        "weights": "COCO_V1",
        "filename": "fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth",
        "weights_sha256": (
            "907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5"
        ),
        "transform": (
            "FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1.transforms()"
        ),
        "constructor": "fasterrcnn_mobilenet_v3_large_320_fpn",
        "weights_enum": "FasterRCNN_MobileNet_V3_Large_320_FPN_Weights",
        "net_class": "FasterRCNN",
        "transform_class": "ObjectDetection",
    },
    "retinanet": {
        "model": "retinanet_resnet50_fpn_v2",
        "weights": "COCO_V1",
        "filename": "retinanet_resnet50_fpn_v2_coco-5905b1c5.pth",
        "weights_sha256": (
            "5905b1c544219215e544dbe319720397bc4e68de61a733a59350d7976645b769"
        ),
        "transform": "RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1.transforms()",
        "constructor": "retinanet_resnet50_fpn_v2",
        "weights_enum": "RetinaNet_ResNet50_FPN_V2_Weights",
        "net_class": "RetinaNet",
        "transform_class": "ObjectDetection",
    },
}

_read_observation = _detector_worker._read_observation
_check_environment = _detector_worker._check_environment
_infer = _detector_worker._infer


def _checkpoint_path(model: str) -> Path:
    return CHECKPOINT_DIR / MODEL_SPECS[model]["filename"]


def _check_weights(model: str) -> tuple[Path, str]:
    path = _checkpoint_path(model)
    if not path.is_file():
        raise FileNotFoundError(f"cached {model} weights not found")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    hexdigest = digest.hexdigest()
    if hexdigest != MODEL_SPECS[model]["weights_sha256"]:
        raise RuntimeError(f"cached {model} weights SHA-256 mismatch")
    return path, hexdigest


def _import_detection() -> Any:
    from torchvision.models import detection

    return detection


def _load_model(
    torch: Any, detection: Any, model: str, checkpoint_path: Path
) -> tuple[Any, Any, float]:
    spec = MODEL_SPECS[model]
    torch.set_num_threads(TORCH_THREADS)
    weights = getattr(detection, spec["weights_enum"]).COCO_V1
    transform = weights.transforms()
    load_start = time.perf_counter_ns()
    state = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise RuntimeError("weights checkpoint is not a state dict")
    constructor = getattr(detection, spec["constructor"])
    weights_type = type(weights)
    had_own_get_state_dict = "get_state_dict" in weights_type.__dict__
    original_get_state_dict = weights_type.get_state_dict

    def _local_get_state_dict(self: Any, *args: Any, **kwargs: Any) -> Any:
        if self is not weights:
            raise RuntimeError("unexpected weights enum")
        return state

    # Native pretrained constructors choose architecture from the weights enum and
    # fetch state via get_state_dict; bind that fetch to our verified local state.
    weights_type.get_state_dict = _local_get_state_dict
    try:
        net = constructor(weights=weights, weights_backbone=None)
    finally:
        if had_own_get_state_dict:
            weights_type.get_state_dict = original_get_state_dict
        else:
            delattr(weights_type, "get_state_dict")
    if type(net).__name__ != spec["net_class"]:
        raise RuntimeError("model identity mismatch")
    if type(transform).__name__ != spec["transform_class"]:
        raise RuntimeError("transform identity mismatch")
    net.load_state_dict(state, strict=True)
    net.eval()
    load_ms = (time.perf_counter_ns() - load_start) / 1e6
    if net.training:
        raise RuntimeError("model is not in eval mode")
    if int(torch.get_num_threads()) != TORCH_THREADS:
        raise RuntimeError("torch thread configuration mismatch")
    if any(parameter.device.type != "cpu" for parameter in net.parameters()):
        raise RuntimeError("model parameters are not on CPU")
    return net, transform, load_ms


def detect_once(observation: Observation, model: str) -> dict[str, Any]:
    """Run one complete detection and return the worker JSON record."""
    if type(observation) is not Observation:
        raise TypeError("observation must be an exact prism.observation.Observation")
    if type(model) is not str or model not in MODEL_SPECS:
        raise ValueError("unknown model")
    np, torch, torchvision, venv_root = _check_environment()
    checkpoint_path, weights_digest = _check_weights(model)
    net, transform, load_ms = _load_model(
        torch, _import_detection(), model, checkpoint_path
    )
    prediction, transform_ms, forward_ms, inference_active = _infer(
        observation, torch, net, transform
    )
    spec = MODEL_SPECS[model]
    provenance = {
        "python": platform.python_version(),
        "python_executable": str(Path(sys.executable).resolve()),
        "venv_prefix": str(venv_root),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "model": spec["model"],
        "weights": spec["weights"],
        "weights_sha256": weights_digest,
        "backbone_pretrained": False,
        "weights_only_load": True,
        "device": "cpu",
        "eval_mode": not bool(net.training),
        "inference_mode": inference_active,
        "configured_torch_threads": TORCH_THREADS,
        "torch_threads": int(torch.get_num_threads()),
        "transform": spec["transform"],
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


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        if len(args) != 1:
            raise ValueError("worker requires exactly one model name")
        model = args[0]
        if model not in MODEL_SPECS:
            raise ValueError("unsupported model name")
        observation = _read_observation(sys.stdin.buffer)
        record = detect_once(observation, model)
        encoded = json.dumps(
            record, allow_nan=False, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8") + b"\n"
    except Exception as exc:
        message = f"model_screen worker error: {type(exc).__name__}: {exc}\n"
        sys.stderr.buffer.write(message.encode("utf-8"))
        sys.stderr.buffer.flush()
        return 1
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
