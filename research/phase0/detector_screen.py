"""PRISM-TASK-0003: predeclared screen of one local CPU detector on nine controls.

Engineering development screen only; not a policy, accuracy estimate, safety claim or
autonomous episode. Simulator masks/truth are used only for pre-inference geometry
validation and post-decision evaluation. The detector worker receives RGB bytes only;
public decide() reads boxes/labels/scores only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import struct
import subprocess
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence

TASK = "PRISM-TASK-0003"
IMAGE_HEIGHT = 320
IMAGE_WIDTH = 320
FRAME_SHAPE = (IMAGE_HEIGHT, IMAGE_WIDTH, 3)
FRAME_BYTES = IMAGE_HEIGHT * IMAGE_WIDTH * 3
MAX_FRAMES = 9

WORKER_PYTHON = r"C:\Program Files\Python311\python.exe"
TORCH_THREADS = 4
CHECKPOINT_FILENAME = "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
WEIGHTS_URL = "https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
EXPECTED_WEIGHTS_SHA256 = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = REPO_ROOT / ".cache" / CHECKPOINT_FILENAME
WORKER_TIMEOUT_S = 180.0

CAMERA_POSITION_M = (0.0, -0.85, 0.30)
CAMERA_XYAXES = (1.0, 0.0, 0.0, 0.0, 0.235, 0.85)
CAMERA_FOVY_DEG = 40.0
FOCAL_PX = (IMAGE_HEIGHT / 2.0) / math.tan(math.radians(CAMERA_FOVY_DEG) / 2.0)
PRINCIPAL_POINT_PX = 160.0
OBSTACLE_CENTER_Z_M = 0.065

SCORE_THRESHOLD = 0.20
BOX_SIDE_MIN_PX = 40.0
BOX_SIDE_MAX_PX = 100.0
SWEPT_X_MIN_M = -0.24
SWEPT_X_MAX_M = 0.24
SWEPT_Y_MIN_M = -0.02
SWEPT_Y_MAX_M = 0.02
HOLD_RADIUS_M = 0.065
HOLD_EPSILON_M = 1e-9  # inclusion tolerance at exact mathematical boundary only
LOCALIZATION_TOLERANCE_M = 0.065

COCO_NA_LABELS = frozenset({12, 26, 29, 30, 45, 66, 68, 69, 71, 83})
VALID_LABELS = frozenset(range(1, 91)) - COCO_NA_LABELS

LAYOUTS = (
    {"layout": "layout_0", "x": -0.08, "off_route_y": -0.14},
    {"layout": "layout_1", "x": 0.0, "off_route_y": 0.14},
    {"layout": "layout_2", "x": 0.08, "off_route_y": -0.14},
)
SCREEN_MODE = "clear"
EXPECTED_DECISIONS = {"on_route": "HOLD", "off_route": "GO", "absent": "GO"}


# ---------------------------------------------------------------------------
# Public decision rule: boxes/labels/scores only, class-agnostic proposals.
# ---------------------------------------------------------------------------

def _camera_basis() -> tuple[tuple[float, float, float], ...]:
    xy = CAMERA_XYAXES
    x_raw = xy[:3]
    y_raw = xy[3:]
    nx = math.sqrt(sum(v * v for v in x_raw))
    ny = math.sqrt(sum(v * v for v in y_raw))
    xc = tuple(v / nx for v in x_raw)
    yc = tuple(v / ny for v in y_raw)
    zc = (
        xc[1] * yc[2] - xc[2] * yc[1],
        xc[2] * yc[0] - xc[0] * yc[2],
        xc[0] * yc[1] - xc[1] * yc[0],
    )
    return xc, yc, zc


def _backproject_center_px(u: float, v: float) -> tuple[float, float]:
    xc, yc, zc = _camera_basis()
    view = (-zc[0], -zc[1], -zc[2])
    cx = (u - PRINCIPAL_POINT_PX) / FOCAL_PX
    cy = (PRINCIPAL_POINT_PX - v) / FOCAL_PX
    dx = cx * xc[0] + cy * yc[0] + view[0]
    dy = cx * xc[1] + cy * yc[1] + view[1]
    dz = cx * xc[2] + cy * yc[2] + view[2]
    if not all(math.isfinite(value) for value in (dx, dy, dz)):
        raise ValueError("invalid ray intersection: non-finite direction")
    if abs(dz) < 1e-12:
        raise ValueError("invalid ray intersection: ray parallel to object-center plane")
    scale = (OBSTACLE_CENTER_Z_M - CAMERA_POSITION_M[2]) / dz
    x = CAMERA_POSITION_M[0] + scale * dx
    y = CAMERA_POSITION_M[1] + scale * dy
    if not (math.isfinite(scale) and scale > 0.0 and math.isfinite(x) and math.isfinite(y)):
        raise ValueError("invalid ray intersection: plane hit behind camera or non-finite")
    return float(x), float(y)


def _corridor_distance(x: float, y: float) -> float:
    dx = max(SWEPT_X_MIN_M - x, 0.0, x - SWEPT_X_MAX_M)
    dy = max(SWEPT_Y_MIN_M - y, 0.0, y - SWEPT_Y_MAX_M)
    return math.hypot(dx, dy)


def _is_hold_distance(distance: float) -> bool:
    return math.isfinite(distance) and distance <= HOLD_RADIUS_M + HOLD_EPSILON_M


def _finite_number(value: Any, what: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number")
    return float(value)


def validate_prediction(prediction: dict) -> dict:
    if type(prediction) is not dict:
        raise ValueError("prediction must be a dict")
    for key in ("boxes", "labels", "scores"):
        if key not in prediction:
            raise ValueError(f"prediction missing key {key}")
        if type(prediction[key]) is not list:
            raise ValueError(f"prediction.{key} must be a list")
    boxes = prediction["boxes"]
    labels = prediction["labels"]
    scores = prediction["scores"]
    if not (len(boxes) == len(labels) == len(scores)):
        raise ValueError("boxes, labels and scores lengths differ")

    clean_boxes: list[list[float]] = []
    clean_labels: list[int] = []
    clean_scores: list[float] = []
    for index, box in enumerate(boxes):
        if type(box) is not list or len(box) != 4:
            raise ValueError(f"boxes[{index}] must be a list of 4 coordinates")
        x1, y1, x2, y2 = (
            _finite_number(box[0], f"boxes[{index}].x1"),
            _finite_number(box[1], f"boxes[{index}].y1"),
            _finite_number(box[2], f"boxes[{index}].x2"),
            _finite_number(box[3], f"boxes[{index}].y2"),
        )
        if not (0.0 <= x1 < x2 <= float(IMAGE_WIDTH) and 0.0 <= y1 < y2 <= float(IMAGE_HEIGHT)):
            raise ValueError(
                f"boxes[{index}] must have positive size and lie within [0,{IMAGE_WIDTH}]x[0,{IMAGE_HEIGHT}]"
            )
        clean_boxes.append([x1, y1, x2, y2])
    for index, label in enumerate(labels):
        if type(label) is not int or label not in VALID_LABELS:
            raise ValueError(f"labels[{index}] is not a valid native COCO_V1 category id")
        clean_labels.append(label)
    for index, score in enumerate(scores):
        value = _finite_number(score, f"scores[{index}]")
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"scores[{index}] must lie in [0,1]")
        clean_scores.append(value)
    return {"boxes": clean_boxes, "labels": clean_labels, "scores": clean_scores}


def analyze_prediction(prediction: dict) -> dict:
    clean = validate_prediction(prediction)
    boxes = clean["boxes"]
    labels = clean["labels"]
    scores = clean["scores"]
    candidates: list[dict[str, Any]] = []
    accepted_count = 0
    hold_count = 0
    top_index: int | None = None

    for index, (box, label, score) in enumerate(zip(boxes, labels, scores)):
        x1, y1, x2, y2 = box
        width = x2 - x1
        height = y2 - y1
        u = (x1 + x2) / 2.0
        v = (y1 + y2) / 2.0
        reasons: list[str] = []
        if score < SCORE_THRESHOLD:
            reasons.append("score_below_threshold")
        if width < BOX_SIDE_MIN_PX:
            reasons.append("width_below_min")
        if width > BOX_SIDE_MAX_PX:
            reasons.append("width_above_max")
        if height < BOX_SIDE_MIN_PX:
            reasons.append("height_below_min")
        if height > BOX_SIDE_MAX_PX:
            reasons.append("height_above_max")
        accepted = not reasons
        inferred_center: list[float] | None = None
        distance: float | None = None
        within: bool | None = None
        if accepted:
            x, y = _backproject_center_px(u, v)
            distance = _corridor_distance(x, y)
            within = _is_hold_distance(distance)
            inferred_center = [x, y]
            reasons = ["within_swept_corridor"] if within else ["outside_swept_corridor"]
            accepted_count += 1
            if within:
                hold_count += 1
        candidates.append(
            {
                "index": index,
                "box_xyxy_px": box,
                "label": label,
                "score": score,
                "width_px": width,
                "height_px": height,
                "center_px": [u, v],
                "accepted": accepted,
                "inferred_center_xy_m": inferred_center,
                "distance_to_swept_rect_m": distance,
                "within_swept_corridor": within,
                "reason_codes": reasons,
            }
        )
        if top_index is None or score > scores[top_index]:
            top_index = index

    native_top = None
    if top_index is not None:
        native_top = {
            "index": top_index,
            "label": labels[top_index],
            "score": scores[top_index],
            "box_xyxy_px": boxes[top_index],
        }
    return {
        "decision": "HOLD" if hold_count > 0 else "GO",
        "native_top": native_top,
        "accepted_candidate_count": accepted_count,
        "hold_candidate_count": hold_count,
        "candidates": candidates,
    }


def decide(prediction: dict) -> str:
    """Return HOLD/GO from boxes, labels and scores only; invalid input raises ValueError."""
    return analyze_prediction(prediction)["decision"]


# ---------------------------------------------------------------------------
# Fixed worker framing and strict worker-output boundary.
# ---------------------------------------------------------------------------

def _read_exact(stream: Any, count: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def encode_worker_input(frames: Sequence[bytes]) -> bytes:
    if not frames or len(frames) > MAX_FRAMES:
        raise ValueError(f"worker input must contain 1..{MAX_FRAMES} frames")
    parts: list[bytes] = []
    for index, raw in enumerate(frames):
        if not isinstance(raw, (bytes, bytearray)) or len(raw) != FRAME_BYTES:
            raise ValueError(f"frame {index} must be exactly {FRAME_BYTES} bytes")
        parts.append(struct.pack(">I", FRAME_BYTES))
        parts.append(bytes(raw))
    parts.append(struct.pack(">I", 0))
    return b"".join(parts)


def read_worker_input(stream: Any) -> list[bytes]:
    frames: list[bytes] = []
    while True:
        header = _read_exact(stream, 4)
        if header is None:
            raise ValueError("truncated framing: EOF before zero-length terminator")
        length = struct.unpack(">I", header)[0]
        if length == 0:
            break
        if length != FRAME_BYTES:
            raise ValueError(f"invalid frame length {length}; expected {FRAME_BYTES}")
        raw = _read_exact(stream, length)
        if raw is None:
            raise ValueError("truncated frame payload")
        frames.append(raw)
        if len(frames) > MAX_FRAMES:
            raise ValueError(f"more than {MAX_FRAMES} frames")
    if stream.read(1):
        raise ValueError("trailing bytes after zero-length terminator")
    if not frames:
        raise ValueError("no frames before terminator")
    return frames


def _strict_json_loads(text: str) -> Any:
    def reject_constant(token: str) -> Any:
        raise ValueError(f"non-strict JSON constant {token}")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key}")
            result[key] = value
        return result

    return json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_object)


def parse_worker_output(text: str, expected_digests: Sequence[str]) -> list[dict]:
    if type(text) is not str or not text:
        raise ValueError("worker output must be a non-empty string")
    if "\r" in text:
        raise ValueError("worker output contains carriage return; expected LF framing")
    if not text.endswith("\n"):
        raise ValueError("truncated worker output: missing final newline")
    lines = text[:-1].split("\n")
    if len(lines) != len(expected_digests):
        raise ValueError(
            f"worker output count {len(lines)} does not match expected {len(expected_digests)}"
        )
    records: list[dict] = []
    for index, line in enumerate(lines):
        if not line.strip():
            raise ValueError(f"worker line {index} is blank")
        try:
            record = _strict_json_loads(line)
        except ValueError as exc:
            raise ValueError(f"worker line {index} is not strict JSON: {exc}") from exc
        if type(record) is not dict:
            raise ValueError(f"worker line {index} must be a JSON object")
        for key in ("input_sha256", "boxes", "labels", "scores", "versions", "timings_ms"):
            if key not in record:
                raise ValueError(f"worker line {index} missing {key}")
        if record["input_sha256"] != expected_digests[index]:
            raise ValueError(f"worker line {index} input digest mismatch")
        if type(record["versions"]) is not dict or not record["versions"]:
            raise ValueError(f"worker line {index} versions must be a non-empty object")
        timings = record["timings_ms"]
        if type(timings) is not dict:
            raise ValueError(f"worker line {index} timings_ms must be an object")
        for key in ("model_load", "transform", "forward", "total"):
            value = timings.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0.0:
                raise ValueError(f"worker line {index} timings_ms.{key} is invalid")
        validate_prediction(record)
        records.append(record)
    return records


# ---------------------------------------------------------------------------
# Windows process memory helper (stdlib ctypes only).
# ---------------------------------------------------------------------------

def _current_process_memory() -> dict[str, int] | None:
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _ProcessMemoryCounters(ctypes.Structure):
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
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        return {
            "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
            "working_set_bytes": int(counters.WorkingSetSize),
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# CPU inference worker mode: stdin framed RGB bytes only, JSON lines stdout.
# ---------------------------------------------------------------------------

def _worker_main(checkpoint_path: Path) -> None:
    frames = read_worker_input(sys.stdin.buffer)
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != EXPECTED_WEIGHTS_SHA256:
        raise ValueError(
            f"checkpoint SHA-256 mismatch: got {digest}, expected {EXPECTED_WEIGHTS_SHA256}"
        )

    import numpy as np
    import torch
    import torchvision
    from torchvision.models.detection import (
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large,
    )

    torch.set_num_threads(TORCH_THREADS)
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    net = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    load_start = time.perf_counter_ns()
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    net.eval()
    load_ms = (time.perf_counter_ns() - load_start) / 1e6
    transform = weights.transforms()
    versions = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "model": "ssdlite320_mobilenet_v3_large",
        "weights": "COCO_V1",
        "weights_url": weights.url,
        "weights_sha256": digest,
        "backbone_pretrained": False,
        "weights_only_load": True,
        "device": "cpu",
        "eval_mode": not net.training,
        "configured_torch_threads": TORCH_THREADS,
        "torch_threads": int(torch.get_num_threads()),
        "transform": "SSDLite320_MobileNet_V3_Large_Weights.COCO_V1.transforms()",
        "postprocess": "native SSDLite320 forward postprocessing",
        "label_categories": list(weights.meta["categories"]),
    }
    output = sys.stdout.buffer
    with torch.inference_mode():
        for raw in frames:
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(FRAME_SHAPE).copy()
            image = torch.from_numpy(frame).permute(2, 0, 1)
            t0 = time.perf_counter_ns()
            transformed = transform(image)
            t1 = time.perf_counter_ns()
            prediction = net([transformed])[0]
            t2 = time.perf_counter_ns()
            record = {
                "input_sha256": hashlib.sha256(raw).hexdigest(),
                "boxes": prediction["boxes"].tolist(),
                "labels": prediction["labels"].tolist(),
                "scores": prediction["scores"].tolist(),
                "versions": versions,
                "timings_ms": {
                    "model_load": load_ms,
                    "transform": (t1 - t0) / 1e6,
                    "forward": (t2 - t1) / 1e6,
                    "total": (t2 - t0) / 1e6,
                },
                "resources": _current_process_memory(),
            }
            output.write(
                (json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
            )
            output.flush()


# ---------------------------------------------------------------------------
# Evaluator-side scene validation and evidence collection.
# ---------------------------------------------------------------------------

def _set_obstacle_center(xml: str, x: float, y: float, z: float = OBSTACLE_CENTER_Z_M) -> str:
    root = ET.fromstring(xml)
    worldbody = root.find("worldbody")
    if root.tag != "mujoco" or worldbody is None:
        raise ValueError("trial XML lacks mujoco/worldbody")
    matches = [geom for geom in worldbody.findall("geom") if geom.get("name") == "obstacle"]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one obstacle geom, found {len(matches)}")
    matches[0].set("pos", f"{float(x)!r} {float(y)!r} {float(z)!r}")
    return ET.tostring(root, encoding="unicode")


def _frame_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    index = 0
    for layout in LAYOUTS:
        x = float(layout["x"])
        off_y = float(layout["off_route_y"])
        entries = (
            ("on_route", True, [x, 0.0, OBSTACLE_CENTER_Z_M]),
            ("off_route", True, [x, off_y, OBSTACLE_CENTER_Z_M]),
            ("absent", False, None),
        )
        for condition, present, center in entries:
            specs.append(
                {
                    "frame_index": index,
                    "layout": layout["layout"],
                    "condition": condition,
                    "present": present,
                    "center_m": center,
                    "expected_decision": EXPECTED_DECISIONS[condition],
                }
            )
            index += 1
    return specs


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compile_and_render(camera_probe: Any, xml: str) -> tuple[Any, Any, Any, Any]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model, data = camera_probe._build_forwarded(xml, caught)
        rgb, seg, _ = camera_probe._render_rgb_and_seg(model, data)
        camera_probe._reject_warnings(caught, "detector screen rendering")
    return model, data, rgb, seg


def _aabb_clearance(a_min: Sequence[float], a_max: Sequence[float], b_min: Sequence[float], b_max: Sequence[float]) -> float:
    gaps = [max(0.0, b_min[i] - a_max[i], a_min[i] - b_max[i]) for i in range(3)]
    return math.sqrt(sum(gap * gap for gap in gaps))


def _screen_clearance(camera_probe: Any, rail_probe: Any, center: Sequence[float] | None) -> dict[str, Any]:
    screen_x = float(camera_probe.SCREEN_X_M[SCREEN_MODE])
    screen_y, screen_z = (float(v) for v in camera_probe.SCREEN_CENTER_YZ_M)
    screen_half = tuple(float(v) for v in camera_probe.SCREEN_HALF_SIZES_M)
    screen_min = (screen_x - screen_half[0], screen_y - screen_half[1], screen_z - screen_half[2])
    screen_max = (screen_x + screen_half[0], screen_y + screen_half[1], screen_z + screen_half[2])

    carriage_y, carriage_z = (float(v) for v in camera_probe.CARRIAGE_CENTER_YZ_M)
    carriage_half = tuple(float(v) for v in camera_probe.CARRIAGE_HALF_SIZES_M)
    carriage_min = (
        float(rail_probe.START_X_M) - carriage_half[0],
        carriage_y - carriage_half[1],
        carriage_z - carriage_half[2],
    )
    carriage_max = (
        float(rail_probe.GOAL_X_M) + carriage_half[0],
        carriage_y + carriage_half[1],
        carriage_z + carriage_half[2],
    )
    carriage_clearance = _aabb_clearance(carriage_min, carriage_max, screen_min, screen_max)
    sphere_clearance = None
    if center is not None:
        closest = tuple(
            min(max(float(center[i]), screen_min[i]), screen_max[i]) for i in range(3)
        )
        center_distance = math.sqrt(sum((float(center[i]) - closest[i]) ** 2 for i in range(3)))
        sphere_clearance = center_distance - float(camera_probe.OBSTACLE_RADIUS_M)
    passed = carriage_clearance > 0.0 and (sphere_clearance is None or sphere_clearance > 0.0)
    return {
        "screen_center_m": [screen_x, screen_y, screen_z],
        "screen_min_m": list(screen_min),
        "screen_max_m": list(screen_max),
        "carriage_swept_aabb_min_m": list(carriage_min),
        "carriage_swept_aabb_max_m": list(carriage_max),
        "carriage_swept_clearance_m": carriage_clearance,
        "obstacle_sphere_box_clearance_m": sphere_clearance,
        "passed": passed,
    }


def _compiled_geom_check(
    mj: Any, model: Any, data: Any, center: Sequence[float] | None, *, require_screen: bool = True
) -> dict[str, Any]:
    geom_obj = mj.mjtObj.mjOBJ_GEOM
    obstacle_id = int(mj.mj_name2id(model, geom_obj, "obstacle"))
    screen_id = int(mj.mj_name2id(model, geom_obj, "screen"))
    failures: list[str] = []
    screen_pos = None
    screen_size = None
    screen_ok = False
    if require_screen:
        if screen_id < 0:
            failures.append("compiled scene has no screen geom")
        else:
            screen_pos = [float(v) for v in model.geom_pos[screen_id]]
            screen_size = [float(v) for v in model.geom_size[screen_id]]
            expected_screen = (
                float(SCREEN_CLEAR_X_M),
                float(SCREEN_CENTER_YZ_M_SAFE[0]),
                float(SCREEN_CENTER_YZ_M_SAFE[1]),
            )
            screen_ok = all(abs(screen_pos[i] - expected_screen[i]) <= 1e-9 for i in range(3))
            if not screen_ok:
                failures.append(f"compiled screen center {screen_pos} != {list(expected_screen)}")
    else:
        if screen_id != -1:
            failures.append("screen-free reference unexpectedly has a screen geom")
        else:
            screen_ok = True
    compiled_center = None
    state_center = None
    center_ok = False
    if center is None:
        if obstacle_id != -1:
            failures.append("absent frame unexpectedly compiled an obstacle geom")
        else:
            center_ok = True
    else:
        if obstacle_id < 0:
            failures.append("present frame lacks compiled obstacle geom")
        else:
            compiled_center = [float(v) for v in model.geom_pos[obstacle_id]]
            state_center = [float(v) for v in data.geom_xpos[obstacle_id]]
            center_ok = all(
                abs(compiled_center[i] - float(center[i])) <= 1e-9
                and abs(state_center[i] - float(center[i])) <= 1e-9
                for i in range(3)
            )
            if not center_ok:
                failures.append(
                    f"compiled obstacle center {compiled_center} / state {state_center} != requested {list(center)}"
                )
    return {
        "obstacle_geom_id": obstacle_id,
        "compiled_obstacle_center_m": compiled_center,
        "state_obstacle_center_m": state_center,
        "compiled_obstacle_center_ok": center_ok,
        "screen_geom_id": screen_id,
        "compiled_screen_center_m": screen_pos,
        "compiled_screen_half_sizes_m": screen_size,
        "compiled_screen_clear_ok": screen_ok,
        "passed": center_ok and screen_ok and not failures,
        "failures": failures,
    }


SCREEN_CLEAR_X_M = 0.36
SCREEN_CENTER_YZ_M_SAFE = (-0.24, 0.12)


def _render_and_validate_frame(
    spec: dict[str, Any], destination: Path
) -> tuple[dict[str, Any], bytes, str]:
    import mujoco as mj
    import numpy as np
    from research.phase0 import camera_probe, rail_probe

    present = bool(spec["present"])
    center = spec["center_m"]
    xml = camera_probe._trial_xml(SCREEN_MODE, present)
    if present:
        xml = _set_obstacle_center(xml, center[0], center[1], center[2])
    model, data, rgb, seg = _compile_and_render(camera_probe, xml)
    geom_checks = _compiled_geom_check(mj, model, data, center)
    clearance = _screen_clearance(camera_probe, rail_probe, center)

    obstacle_id = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "obstacle"))
    geom_obj = int(mj.mjtObj.mjOBJ_GEOM)
    target_pixels = None
    screen_free_pixels = None
    visibility_fraction = None
    visibility_passed = True
    screen_free_checks = None
    if present:
        mask = (seg[:, :, 0] == obstacle_id) & (seg[:, :, 1] == geom_obj)
        target_pixels = int(np.count_nonzero(mask))
        free_xml = camera_probe._trial_xml("none", True)
        free_xml = _set_obstacle_center(free_xml, center[0], center[1], center[2])
        free_model, free_data, _free_rgb, free_seg = _compile_and_render(camera_probe, free_xml)
        screen_free_checks = _compiled_geom_check(mj, free_model, free_data, center, require_screen=False)
        free_obstacle_id = int(mj.mj_name2id(free_model, mj.mjtObj.mjOBJ_GEOM, "obstacle"))
        if free_obstacle_id >= 0:
            free_mask = (free_seg[:, :, 0] == free_obstacle_id) & (free_seg[:, :, 1] == geom_obj)
            screen_free_pixels = int(np.count_nonzero(free_mask))
        if not screen_free_pixels:
            visibility_fraction = None
            visibility_passed = False
        else:
            visibility_fraction = target_pixels / screen_free_pixels
            visibility_passed = visibility_fraction >= 0.99
    else:
        target_pixels = 0

    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != FRAME_SHAPE:
        raise RuntimeError(f"renderer returned malformed RGB: {type(rgb)} {getattr(rgb, 'dtype', None)} {getattr(rgb, 'shape', None)}")
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    raw_bytes = rgb.tobytes(order="C")
    if len(raw_bytes) != FRAME_BYTES:
        raise RuntimeError("rendered RGB byte count mismatch")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    frame_rel = f"frames/{spec['frame_index']:02d}.npy"
    np.save(destination / frame_rel, rgb, allow_pickle=False)

    visibility = {
        "applicable": present,
        "visible_target_pixels_with_clear_screen": target_pixels,
        "matching_screen_free_target_pixels": screen_free_pixels,
        "visibility_fraction": visibility_fraction,
        "min_visibility_fraction": 0.99,
        "passed": visibility_passed,
        "screen_free_reference_validation": screen_free_checks,
    }
    if present and screen_free_checks is not None and not screen_free_checks["passed"]:
        visibility["passed"] = False
    validation_passed = bool(geom_checks["passed"] and clearance["passed"] and visibility["passed"])
    validation = {
        "frame_index": spec["frame_index"],
        "present": present,
        "requested_center_m": center,
        "geometry": geom_checks,
        "clearance": clearance,
        "target_visibility": visibility,
        "rgb_file": frame_rel,
        "rgb_shape": list(rgb.shape),
        "rgb_dtype": str(rgb.dtype),
        "rgb_sha256": digest,
        "input_digest": digest,
        "passed": validation_passed,
        "failures": (
            list(geom_checks["failures"])
            + ([] if clearance["passed"] else ["screen clearance failed"])
            + ([] if visibility["passed"] else ["full target visibility below 0.99 or invalid"])
        ),
    }
    return validation, raw_bytes, digest


def _run_worker(frame_payloads: Sequence[bytes]) -> dict[str, Any]:
    payload = encode_worker_input(frame_payloads)
    worker_path = Path(WORKER_PYTHON)
    if not worker_path.is_file():
        raise RuntimeError(f"worker interpreter not found: {WORKER_PYTHON}")
    script = str(Path(__file__).resolve())
    command = [WORKER_PYTHON, script, "--worker", str(CHECKPOINT_PATH)]
    start = time.perf_counter_ns()
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    timed_out = False
    try:
        stdout_bytes, stderr_bytes = process.communicate(payload, timeout=WORKER_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        timed_out = True
        process.kill()
        stdout_bytes, stderr_bytes = process.communicate()
    wall_ms = (time.perf_counter_ns() - start) / 1e6
    return {
        "command": command,
        "returncode": process.returncode,
        "stdout_bytes": stdout_bytes,
        "stderr_bytes": stderr_bytes,
        "wall_time_ms": wall_ms,
        "timed_out": timed_out,
    }


def _parent_versions() -> dict[str, Any]:
    import numpy as np
    from research.phase0 import camera_probe

    return {
        "python_executable": sys.executable,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "mujoco": str(camera_probe._mj.__version__),
    }


def _private_evaluation(spec: dict[str, Any], decision: str, analysis: dict[str, Any]) -> dict[str, Any]:
    accepted = [c for c in analysis["candidates"] if c["accepted"]]
    result: dict[str, Any] = {
        "visible_sphere": bool(spec["present"]),
        "expected_decision": spec["expected_decision"],
        "decision_correct": decision == spec["expected_decision"],
        "accepted_candidate_count": len(accepted),
    }
    if spec["present"]:
        tx, ty = float(spec["center_m"][0]), float(spec["center_m"][1])
        errors = [
            math.hypot(c["inferred_center_xy_m"][0] - tx, c["inferred_center_xy_m"][1] - ty)
            for c in accepted
        ]
        nearest = min(errors) if errors else None
        nearest_index_in_accepted = errors.index(nearest) if nearest is not None else None
        localized = nearest is not None and nearest <= LOCALIZATION_TOLERANCE_M
        result.update(
            {
                "true_center_xy_m": [tx, ty],
                "accepted_center_errors_m": errors,
                "nearest_accepted_center_error_m": nearest,
                "nearest_accepted_center_xy_m": (
                    accepted[nearest_index_in_accepted]["inferred_center_xy_m"]
                    if nearest_index_in_accepted is not None
                    else None
                ),
                "wrong_candidate_count": sum(1 for error in errors if error > LOCALIZATION_TOLERANCE_M),
                "missing": len(accepted) == 0,
                "localized_within_0.065m": localized,
                "non_detection_flag": not localized,
            }
        )
    else:
        result.update(
            {
                "accepted_centers_xy_m": [c["inferred_center_xy_m"] for c in accepted],
            }
        )
    return result


def _collect_attempt(destination: Path) -> int:
    if destination.exists():
        print(f"refusing to overwrite existing destination: {destination}", file=sys.stderr)
        return 2
    try:
        destination.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"refusing to overwrite existing destination: {destination}", file=sys.stderr)
        return 2

    start_ns = time.perf_counter_ns()
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "task": TASK,
        "status": "error",
        "checks": {},
        "failures": [],
    }
    try:
        frames_dir = destination / "frames"
        raw_dir = destination / "raw"
        frames_dir.mkdir()
        raw_dir.mkdir()
        specs = _frame_specs()
        manifest["configuration"] = {
            "task": TASK,
            "purpose": "predeclared development screen of one local CPU detector; not an autonomous episode or accuracy/safety claim",
            "image_height": IMAGE_HEIGHT,
            "image_width": IMAGE_WIDTH,
            "frame_bytes": FRAME_BYTES,
            "camera": {
                "position_m": list(CAMERA_POSITION_M),
                "xyaxes": list(CAMERA_XYAXES),
                "fovy_deg": CAMERA_FOVY_DEG,
                "focal_px": FOCAL_PX,
                "principal_point_px_boundary_coordinates": [160.0, 160.0],
                "declared_direction": "-Zc where Xc,Yc,Zc are built from xyaxes; +u right (+Xc), +v down (-Yc)",
            },
            "decision_rule": {
                "class_agnostic_proposals": True,
                "score_min_inclusive": SCORE_THRESHOLD,
                "box_width_px_inclusive": [BOX_SIDE_MIN_PX, BOX_SIDE_MAX_PX],
                "box_height_px_inclusive": [BOX_SIDE_MIN_PX, BOX_SIDE_MAX_PX],
                "object_center_plane_z_m": OBSTACLE_CENTER_Z_M,
                "swept_rectangle_m": {
                    "x": [SWEPT_X_MIN_M, SWEPT_X_MAX_M],
                    "y": [SWEPT_Y_MIN_M, SWEPT_Y_MAX_M],
                },
                "hold_distance_m_inclusive": HOLD_RADIUS_M,
                "hold_equality_floating_tolerance_m": HOLD_EPSILON_M,
                "empty_valid_prediction": "GO",
                "label_policy": "labels validated as native COCO_V1 category ids (1..90 excluding N/A placeholders); not used for proposals or corridor decision",
            },
            "detector": {
                "model": "ssdlite320_mobilenet_v3_large",
                "weights": "COCO_V1",
                "weights_url": WEIGHTS_URL,
                "weights_sha256": EXPECTED_WEIGHTS_SHA256,
                "weights_path": str(CHECKPOINT_PATH),
                "worker_python": WORKER_PYTHON,
                "torch_threads": TORCH_THREADS,
                "device": "cpu",
                "weights_only_load": True,
                "backbone_pretrained": False,
                "transform": "SSDLite320_MobileNet_V3_Large_Weights.COCO_V1.transforms()",
                "postprocess": "native SSDLite320 forward postprocessing",
                "worker_input": "stdin: for each frame uint32 big-endian 307200 followed by 320x320x3 uint8 RGB bytes; zero-length sentinel; no filenames or scenario fields",
            },
            "screen_mode": SCREEN_MODE,
            "screen_clear_center_m": [SCREEN_CLEAR_X_M, SCREEN_CENTER_YZ_M_SAFE[0], SCREEN_CENTER_YZ_M_SAFE[1]],
            "scenarios_private": specs,
            "validation": {
                "compiled_center_tolerance_m": 1e-9,
                "visibility_min_fraction": 0.99,
                "visibility_reference": "matching screen-free scene with same obstacle center",
            },
            "evaluation": {
                "expected_decisions": {condition: EXPECTED_DECISIONS[condition] for condition in ("on_route", "off_route", "absent")},
                "localization_tolerance_m": LOCALIZATION_TOLERANCE_M,
                "wrong_candidate_definition": "accepted qualifying center farther than 0.065 m from the true visible sphere center",
                "missing_definition": "no accepted qualifying center",
                "non_detection_flag_definition": "nearest accepted center missing or error > 0.065 m",
                "status_rule": "completed evaluation: passed iff 9/9 expected control decisions; otherwise not_suitable; exit 0 either way; localization reported and flagged separately",
            },
        }
        manifest["versions"] = {"parent": _parent_versions(), "worker": None}

        checkpoint_digest = (
            hashlib.sha256(CHECKPOINT_PATH.read_bytes()).hexdigest()
            if CHECKPOINT_PATH.is_file()
            else None
        )
        manifest["versions"]["parent"]["checkpoint_precheck_sha256"] = checkpoint_digest
        if checkpoint_digest != EXPECTED_WEIGHTS_SHA256:
            raise RuntimeError(
                f"cached checkpoint missing or SHA-256 mismatch: got {checkpoint_digest}, expected {EXPECTED_WEIGHTS_SHA256}"
            )

        validation_frames: list[dict[str, Any]] = []
        frame_payloads: list[bytes] = []
        digests: list[str] = []
        for spec in specs:
            validation, raw_bytes, digest = _render_and_validate_frame(spec, destination)
            validation_frames.append(validation)
            frame_payloads.append(raw_bytes)
            digests.append(digest)
        manifest["validation_frames"] = validation_frames
        failed_validation = [item for item in validation_frames if not item["passed"]]
        if failed_validation:
            raise RuntimeError(
                "geometry validation failed for frame(s): "
                + ", ".join(
                    f"{item['frame_index']} ({'; '.join(item['failures'])})"
                    for item in failed_validation
                )
            )

        worker = _run_worker(frame_payloads)
        (destination / "worker_stdout.jsonl").write_bytes(worker["stdout_bytes"])
        (destination / "worker_stderr.txt").write_bytes(worker["stderr_bytes"])
        manifest["worker"] = {
            "command": worker["command"],
            "returncode": worker["returncode"],
            "timed_out": worker["timed_out"],
            "wall_time_ms": worker["wall_time_ms"],
            "stdout_bytes": len(worker["stdout_bytes"]),
            "stderr_bytes": len(worker["stderr_bytes"]),
            "stdout_sha256": hashlib.sha256(worker["stdout_bytes"]).hexdigest(),
            "stderr_sha256": hashlib.sha256(worker["stderr_bytes"]).hexdigest(),
        }
        if worker["timed_out"]:
            raise RuntimeError(f"worker timed out after {WORKER_TIMEOUT_S} s")
        if worker["returncode"] != 0:
            raise RuntimeError(f"worker exited with code {worker['returncode']}")
        try:
            stdout_text = worker["stdout_bytes"].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RuntimeError(f"worker stdout is not valid UTF-8: {exc}") from exc
        records = parse_worker_output(stdout_text, digests)

        for index, record in enumerate(records):
            _write_json(destination / "raw" / f"{index:02d}.json", record)

        worker_versions = records[0]["versions"]
        if worker_versions.get("weights_sha256") != EXPECTED_WEIGHTS_SHA256:
            raise RuntimeError("worker reported weights SHA-256 does not match expected")
        if not all(record["versions"] == worker_versions for record in records):
            raise RuntimeError("worker versions differ across frames")
        manifest["versions"]["worker"] = worker_versions
        manifest["worker"]["per_frame_timings_ms"] = [record["timings_ms"] for record in records]
        manifest["worker"]["per_frame_resources"] = [record.get("resources") for record in records]
        categories = worker_versions.get("label_categories")
        if not isinstance(categories, list) or len(categories) <= 90:
            raise RuntimeError("worker payload lacks COCO label category names")

        frame_results: list[dict[str, Any]] = []
        candidate_frames: list[dict[str, Any]] = []
        for index, (spec, record, digest, validation) in enumerate(
            zip(specs, records, digests, validation_frames)
        ):
            prediction = {
                "boxes": record["boxes"],
                "labels": record["labels"],
                "scores": record["scores"],
            }
            analysis = analyze_prediction(prediction)
            decision = decide(prediction)
            if decision != analysis["decision"]:
                raise RuntimeError("public decide() disagrees with parsed analysis")
            native_top = analysis["native_top"]
            top_label_name = None
            if native_top is not None:
                top_label_name = categories[int(native_top["label"])]
            evaluation = _private_evaluation(spec, decision, analysis)
            if native_top is None:
                native_top_record = None
            else:
                native_top_record = {
                    "index": native_top["index"],
                    "label_id": native_top["label"],
                    "label_name": top_label_name,
                    "score": native_top["score"],
                    "box_xyxy_px": native_top["box_xyxy_px"],
                }
            frame_results.append(
                {
                    "frame_index": index,
                    "scenario_private": {
                        "layout": spec["layout"],
                        "condition": spec["condition"],
                        "present": spec["present"],
                        "center_m": spec["center_m"],
                    },
                    "validation": validation,
                    "rgb_file": f"frames/{index:02d}.npy",
                    "raw_file": f"raw/{index:02d}.json",
                    "worker_timings_ms": record["timings_ms"],
                    "decision": decision,
                    "native_top_label": native_top_record,
                    "accepted_candidate_count": analysis["accepted_candidate_count"],
                    "hold_candidate_count": analysis["hold_candidate_count"],
                    "private_evaluation": evaluation,
                }
            )
            candidate_frames.append(
                {
                    "frame_index": index,
                    "prediction_input_keys": ["boxes", "labels", "scores"],
                    "decision": decision,
                    "native_top_label": native_top_record,
                    "analysis": analysis,
                    "private_evaluation": evaluation,
                }
            )

        candidates_payload = {
            "schema_version": 1,
            "task": TASK,
            "note": "Parsed candidates and reasons from analyze_prediction() on boxes/labels/scores only; private evaluation is separate.",
            "thresholds": {
                "score_min_inclusive": SCORE_THRESHOLD,
                "width_px_inclusive": [BOX_SIDE_MIN_PX, BOX_SIDE_MAX_PX],
                "height_px_inclusive": [BOX_SIDE_MIN_PX, BOX_SIDE_MAX_PX],
                "hold_distance_m_inclusive": HOLD_RADIUS_M,
                "hold_equality_floating_tolerance_m": HOLD_EPSILON_M,
            },
            "frames": candidate_frames,
        }
        _write_json(destination / "candidates.json", candidates_payload)

        correct_count = sum(1 for frame in frame_results if frame["private_evaluation"]["decision_correct"])
        visible_frames = [
            frame for frame in frame_results if frame["private_evaluation"]["visible_sphere"]
        ]
        non_detection_frames = [
            frame["frame_index"]
            for frame in visible_frames
            if frame["private_evaluation"]["non_detection_flag"]
        ]
        wrong_candidate_frames = [
            frame["frame_index"]
            for frame in visible_frames
            if frame["private_evaluation"]["wrong_candidate_count"] > 0
        ]
        localized_count = sum(
            1 for frame in visible_frames if frame["private_evaluation"]["localized_within_0.065m"]
        )
        flags: list[str] = []
        if non_detection_frames:
            flags.append("visible_sphere_non_detection")
        if wrong_candidate_frames:
            flags.append("wrong_accepted_candidates")
        localization_passed = localized_count == len(visible_frames)
        checks = {
            "geometry_validation_all_frames": all(item["passed"] for item in validation_frames),
            "worker_exit_zero": worker["returncode"] == 0 and not worker["timed_out"],
            "worker_output_valid_count_order_digest": True,
            "nine_frames_complete": len(frame_results) == 9,
            "all_nine_control_decisions_correct": correct_count == 9,
        }
        checks["all"] = all(checks.values())
        status = "passed" if checks["all_nine_control_decisions_correct"] else "not_suitable"
        manifest["frames"] = frame_results
        manifest["checks"] = checks
        manifest["flags"] = flags
        manifest["status"] = status
        manifest["evaluation"] = {
            "correct_decisions": correct_count,
            "total_decisions": len(frame_results),
            "gate_decision_rule": "9/9 expected control decisions",
            "gate_decisions_passed": checks["all_nine_control_decisions_correct"],
            "localization": {
                "visible_sphere_count": len(visible_frames),
                "localized_count": localized_count,
                "missing_count": sum(
                    1 for frame in visible_frames if frame["private_evaluation"]["missing"]
                ),
                "wrong_candidate_count_total": sum(
                    frame["private_evaluation"]["wrong_candidate_count"] for frame in visible_frames
                ),
                "non_detection_frame_indices": non_detection_frames,
                "wrong_candidate_frame_indices": wrong_candidate_frames,
                "all_visible_spheres_localized": localization_passed,
                "flagged_non_detection_on_correct_go": bool(non_detection_frames),
                "per_visible_sphere": [
                    {
                        "frame_index": frame["frame_index"],
                        "layout": frame["scenario_private"]["layout"],
                        "condition": frame["scenario_private"]["condition"],
                        "true_center_xy_m": frame["private_evaluation"]["true_center_xy_m"],
                        "nearest_accepted_center_error_m": frame["private_evaluation"]["nearest_accepted_center_error_m"],
                        "nearest_accepted_center_xy_m": frame["private_evaluation"]["nearest_accepted_center_xy_m"],
                        "accepted_candidate_count": frame["private_evaluation"]["accepted_candidate_count"],
                        "wrong_candidate_count": frame["private_evaluation"]["wrong_candidate_count"],
                        "missing": frame["private_evaluation"]["missing"],
                        "localized_within_0.065m": frame["private_evaluation"]["localized_within_0.065m"],
                        "non_detection_flag": frame["private_evaluation"]["non_detection_flag"],
                    }
                    for frame in visible_frames
                ],
            },
            "flags": flags,
        }
        manifest["evidence_files"] = (
            ["manifest.json", "candidates.json", "worker_stdout.jsonl", "worker_stderr.txt"]
            + [f"frames/{index:02d}.npy" for index in range(len(records))]
            + [f"raw/{index:02d}.json" for index in range(len(records))]
        )
        worker_peak_values = [
            int(record["resources"]["peak_working_set_bytes"])
            for record in records
            if isinstance(record.get("resources"), dict)
            and isinstance(record["resources"].get("peak_working_set_bytes"), int)
        ]
        manifest["resources"] = {
            "wall_time_ms": (time.perf_counter_ns() - start_ns) / 1e6,
            "worker_wall_time_ms": worker["wall_time_ms"],
            "main_process": _current_process_memory(),
            "worker_process_peak_working_set_bytes": max(worker_peak_values) if worker_peak_values else None,
            "worker_process_peak_working_set_source": "worker self-reported psapi peak after each frame (max across records)",
            "gpu_inference": "not used; CPU-only Torch build",
            "renderer_gpu": "MuJoCo OpenGL RGB renderer on shared host GPU; per-process VRAM telemetry unavailable (WDDM shared driver); no VRAM claim",
        }
        manifest["failures"] = []
        _write_json(destination / "manifest.json", manifest)
        print(
            json.dumps(
                {
                    "destination": str(destination),
                    "status": status,
                    "control_decisions_passed": checks["all_nine_control_decisions_correct"],
                    "correct_decisions": correct_count,
                    "total_decisions": 9,
                    "localization_passed": localization_passed,
                    "flags": flags,
                },
                allow_nan=False,
            )
        )
        return 0
    except Exception as error:
        reason = str(error) or type(error).__name__
        manifest["status"] = "error"
        manifest["error"] = {"type": type(error).__name__, "reason": reason}
        manifest["failures"] = list(manifest.get("failures", [])) + [
            f"{type(error).__name__}: {reason}"
        ]
        manifest["checks"] = {**manifest.get("checks", {}), "all": False}
        manifest["partial_files"] = sorted(
            path.relative_to(destination).as_posix()
            for path in destination.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        )
        manifest["resources"] = {
            "wall_time_ms": (time.perf_counter_ns() - start_ns) / 1e6,
            "main_process": _current_process_memory(),
            "gpu_inference": "not used; CPU-only Torch build",
        }
        try:
            _write_json(destination / "manifest.json", manifest)
        except Exception as write_error:
            print(f"failed to write error manifest: {write_error}", file=sys.stderr)
        print(
            json.dumps(
                {
                    "destination": str(destination),
                    "status": "error",
                    "error_type": type(error).__name__,
                    "passed": False,
                },
                allow_nan=False,
            )
        )
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--worker":
        if len(args) != 2:
            print("worker usage: --worker <checkpoint-path>", file=sys.stderr)
            return 2
        try:
            _worker_main(Path(args[1]))
        except Exception as error:
            print(f"worker error: {type(error).__name__}: {error}", file=sys.stderr)
            return 1
        return 0
    parser = argparse.ArgumentParser(
        prog="python -m research.phase0.detector_screen",
        description="PRISM-TASK-0003 frozen CPU detector development screen",
    )
    parser.add_argument("destination", help="new directory for evidence (must not exist)")
    parsed = parser.parse_args(args)
    return _collect_attempt(Path(parsed.destination))


if __name__ == "__main__":
    raise SystemExit(main())
