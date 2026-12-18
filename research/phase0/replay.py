"""PRISM-TASK-0004 clean-environment replay for the accepted Phase 0 probes."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, site, subprocess, sys, time, urllib.parse
from pathlib import Path
import numpy as np
from research.phase0 import camera_probe, detector_screen, rail_probe
ROOT = Path(__file__).resolve().parents[2]
CAMERA_BASELINE, SCREEN_BASELINE = ROOT / "artifacts/camera-review-03", ROOT / "artifacts/screen-review-01"
SIM_LOCK = ROOT / "research/phase0/requirements-win-py312.txt"
VISION_LOCK = ROOT / "research/phase0/requirements-vision-win-py311.txt"
CAMERA_MANIFEST_SHA256 = "ce98d3cfd12363443eb19784e96546ab4d3c5f7a046bec98a11d2874a9372b2a"
SCREEN_MANIFEST_SHA256 = "c970dc70220378bd3f2eb10242f5639d716f728e6c16792daafc7eacbaea840c"
EXPECTED_VISION = {"python": "3.11.0", "numpy": "2.4.6", "pillow": "12.1.1", "torch": "2.10.0+cpu", "torchvision": "0.25.0+cpu"}
CODE_FILES = ("research/phase0/rail_probe.py", "research/phase0/camera_probe.py", "research/phase0/detector_screen.py",
              "research/phase0/replay.py", "research/phase0/requirements-win-py312.txt", "research/phase0/requirements-vision-win-py311.txt")
_VISION_PROBE = """import importlib, importlib.metadata, json, platform, site, sys
from pathlib import Path
p = {}
for k, m in (("numpy", "numpy"), ("pillow", "PIL"), ("torch", "torch"), ("torchvision", "torchvision")):
    mod = importlib.import_module(m); p[k] = {"version": mod.__version__, "origin": str(Path(mod.__file__).resolve())}
print(json.dumps({"executable": sys.executable, "resolved_executable": str(Path(sys.executable).resolve()), "version": platform.python_version(), "prefix": sys.prefix, "base_prefix": sys.base_prefix, "platform": platform.platform(), "sys_path": sys.path, "packages": p, "distributions": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}, "user_site_enabled": bool(site.ENABLE_USER_SITE), "no_user_site": bool(sys.flags.no_user_site)}, allow_nan=False, sort_keys=True))
"""

class ReplayError(RuntimeError): pass
def _require(ok, msg):
    if not ok: raise ReplayError(msg)
def _sha256(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _digest(array): return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
def _strict(text): return detector_screen._strict_json_loads(text)
def _load_json(path): return _strict(Path(path).read_text(encoding="utf-8"))
def _write_json(path, payload): path.write_text(json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
def verify_manifest_digest(path, expected):
    actual = _sha256(path); _require(actual == expected, f"manifest SHA-256 mismatch for {path}: {actual} != {expected}"); return actual
def _norm_package(name):
    return name.strip().lower().replace("_", "-").replace(".", "-")
def load_lock(path):
    expected = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if " @ " in line:
            name, url = line.split(" @ ", 1)
            filename = urllib.parse.unquote(url.split("#", 1)[0].rsplit("/", 1)[-1])
            parts = filename.split("-")
            _require(len(parts) >= 3 and parts[0].lower() == name.strip().lower(), f"invalid direct URL lock line in {path}: {line}")
            version = parts[1]
        elif "==" in line:
            name, version = line.split("==", 1)
        else:
            raise ReplayError(f"unsupported lock line in {path}: {line}")
        key = _norm_package(name)
        _require(key and version and key not in expected, f"invalid or duplicate lock entry in {path}: {line}")
        expected[key] = version.strip()
    _require(bool(expected), f"empty lock file: {path}")
    return expected
def validate_locked(info, lock_path, expected_python, label):
    expected = load_lock(lock_path)
    _require(info.get("version") == expected_python, f"{label} python version {info.get('version')} != {expected_python}")
    prefix = Path(info["prefix"]).resolve()
    base = Path(info["base_prefix"]).resolve()
    _require(prefix != base, f"{label} interpreter is not an isolated venv (prefix == base_prefix)")
    _require(not info.get("user_site_enabled", False), f"{label} user site is enabled")
    for entry in info.get("sys_path", []):
        if not entry:
            continue
        path = Path(entry)
        if path.name.lower() in ("site-packages", "dist-packages"):
            resolved = path.resolve()
            _require(resolved == prefix or prefix in resolved.parents, f"{label} foreign site-packages path: {resolved}")
    executable = Path(info["executable"]).resolve()
    _require(executable == prefix or prefix in executable.parents, f"{label} executable outside environment: {executable}")
    actual = {_norm_package(k): str(v) for k, v in info.get("distributions", {}).items()}
    _require(bool(actual), f"{label} distributions missing from probe")
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    _require(not missing and not extra, f"{label} distributions differ from lock: missing={missing}, extra={extra}")
    mismatched = [f"{name} {actual[name]} != {expected[name]}" for name in sorted(expected) if actual[name] != expected[name]]
    _require(not mismatched, f"{label} lock version mismatch: {', '.join(mismatched)}")
    for name, package in info.get("packages", {}).items():
        key = _norm_package(name)
        origin = Path(package["origin"]).resolve()
        _require(prefix in origin.parents, f"{label} {name} origin outside environment: {origin}")
        _require(key in expected, f"{label} unlocked imported package: {name}")
        _require(str(package["version"]) == expected[key], f"{label} {name} imported version {package['version']} != {expected[key]}")
    return expected
def run_vision_probe(python):
    _require("PYTHONPATH" not in os.environ, f"inherited PYTHONPATH is not allowed: {os.environ.get('PYTHONPATH')!r}")
    env = dict(os.environ); env["PYTHONNOUSERSITE"] = "1"
    result = subprocess.run([str(python), "-I", "-c", _VISION_PROBE], capture_output=True, text=True, env=env, timeout=180)
    _require(result.returncode == 0, f"vision interpreter probe failed rc={result.returncode}: {result.stderr[-500:]}")
    try: return _strict(result.stdout)
    except Exception as exc: raise ReplayError(f"vision interpreter probe returned invalid JSON: {exc}") from exc
def validate_vision(info, python):
    resolved = Path(python).resolve()
    _require(resolved.is_file(), f"vision interpreter not found: {python}")
    _require(Path(info["executable"]).resolve() == resolved == Path(info["resolved_executable"]), f"vision interpreter mismatch: {info['executable']} != {resolved}")
    _require(info["version"] == EXPECTED_VISION["python"], f"vision python version {info['version']} != {EXPECTED_VISION['python']}")
    prefix, base = Path(info["prefix"]).resolve(), Path(info["base_prefix"]).resolve()
    _require(prefix != base, "vision interpreter is not an isolated environment")
    for name in ("numpy", "pillow", "torch", "torchvision"):
        package = info["packages"][name]
        _require(package["version"] == EXPECTED_VISION[name], f"vision {name} version {package['version']} != {EXPECTED_VISION[name]}")
        _require(prefix in Path(package["origin"]).resolve().parents, f"vision {name} origin outside environment: {package['origin']}")
def _sim_info():
    import importlib.metadata as metadata, mujoco, OpenGL
    return {"pid": os.getpid(), "executable": str(Path(sys.executable).resolve()), "reported_executable": sys.executable,
            "version": platform.python_version(), "platform": platform.platform(), "prefix": sys.prefix, "base_prefix": sys.base_prefix,
            "sys_path": list(sys.path), "user_site_enabled": bool(site.ENABLE_USER_SITE), "no_user_site": bool(sys.flags.no_user_site),
            "distributions": {d.metadata["Name"]: d.version for d in metadata.distributions()},
            "packages": {"numpy": {"version": np.__version__, "origin": str(Path(np.__file__).resolve())},
                "mujoco": {"version": str(mujoco.__version__), "origin": str(Path(mujoco.__file__).resolve())},
                "pyopengl": {"version": getattr(OpenGL, "__version__", None) or metadata.version("PyOpenGL"), "origin": str(Path(OpenGL.__file__).resolve())}}}
def run_rail():
    rows, traces = [], {}
    for obstacle, go in ((None, True), (0.0, True), (0.14, True), (0.0, False)):
        trace = rail_probe.run(obstacle, go=go)
        first = next((i for i, f in enumerate(trace.normal_n) if f > rail_probe.CONTACT_THRESHOLD_N), None)
        traces[(obstacle, go)] = trace
        rows.append({"obstacle_y_m": obstacle, "go": go, "final_x_m": trace.x_m[-1], "peak_normal_n": max(trace.normal_n),
                     "first_contact_step": first, "x_at_first_contact_m": trace.x_m[first] if first is not None else None})
    absent, centered, off, hold = rows
    checks = {
        "absent_go_goal": absent["first_contact_step"] is None and absent["peak_normal_n"] <= 1e-6 and abs(absent["final_x_m"] - 0.22) <= 0.002,
        "off_path_go_goal": off["first_contact_step"] is None and off["peak_normal_n"] <= 1e-6 and abs(off["final_x_m"] - 0.22) <= 0.002,
        "centered_go_contact": centered["first_contact_step"] is not None and centered["peak_normal_n"] > 1e-6 and centered["x_at_first_contact_m"] is not None and abs(centered["x_at_first_contact_m"] + 0.085) <= 0.002 and centered["final_x_m"] < 0.0,
        "hold_stationary": max(abs(x + 0.22) for x in traces[(0.0, False)].x_m) <= 1e-9 and hold["peak_normal_n"] == 0.0 and hold["first_contact_step"] is None}
    _require(all(checks.values()), f"rail controls failed at existing tolerances: {checks}")
    return {"rows": rows, "checks": checks, "passed": True}

def camera_summary(directory):
    directory = Path(directory); manifest = _load_json(directory / "manifest.json")
    cal_dig = {"rgb_sha256": _digest(np.load(directory / "calibration/rgb.npy", allow_pickle=False)),
               "segmentation_sha256": _digest(np.load(directory / "calibration/segmentation.npy", allow_pickle=False))}
    _require(cal_dig == manifest["calibration"]["digests"], "camera calibration digest mismatch")
    trials, arrays = {}, {}
    for key, trial in sorted(manifest["trials"].items()):
        rgb = np.load(directory / trial["rgb_file"], allow_pickle=False); mask = np.load(directory / trial["mask_file"], allow_pickle=False)
        info = {"rgb_sha256": _digest(rgb), "mask_sha256": _digest(mask), "rgb_shape": list(rgb.shape), "rgb_dtype": str(rgb.dtype),
                "mask_shape": list(mask.shape), "mask_dtype": str(mask.dtype), "mask_pixels": int(np.count_nonzero(mask))}
        _require(all(info[k] == trial[k] for k in info), f"camera trial {key} digest/shape/count mismatch")
        trials[key], arrays[key] = info, (rgb, mask)
    reference = trials["present_none"]["mask_pixels"]
    _require(reference > 0, "camera reference area is zero")
    visibility, pairs = {}, {}
    for screen in camera_probe.SCREEN_MODES:
        count = trials[f"present_{screen}"]["mask_pixels"]; fraction = count / reference
        visibility[screen] = {"present_pixels": count, "present_fraction": fraction, "absent_pixels": trials[f"absent_{screen}"]["mask_pixels"]}
        claim = manifest["visibility"]["present"][screen]
        _require(claim["pixels"] == count and claim["fraction"] == fraction and manifest["visibility"]["absent"][screen]["pixels"] == trials[f"absent_{screen}"]["mask_pixels"], f"camera visibility mismatch for {screen}")
        a, b = arrays[f"present_{screen}"][0], arrays[f"absent_{screen}"][0]
        count = int(np.count_nonzero(np.any(a != b, axis=-1)))
        max_abs = int(np.max(np.abs(a.astype(np.int16) - b.astype(np.int16)))) if count else 0
        pairs[screen] = {"differing_pixels": count, "max_abs_channel_diff": max_abs, "identical": count == 0}
        claim = manifest["pair_differences"][screen]
        _require(claim["differing_pixels"] == count and claim["max_abs_channel_diff"] == max_abs and claim["identical"] == (count == 0), f"camera pair difference mismatch for {screen}")
    _require(manifest["checks"]["all"] and manifest["status"] == "passed", "camera probe did not pass")
    return {"calibration_digests": cal_dig, "calibration_orientation": manifest["calibration"]["orientation"], "calibration_layout": manifest["calibration"]["layout"],
            "trials": trials, "visibility": visibility, "pair_differences": pairs, "clearance": manifest["clearance"], "checks": manifest["checks"], "status": manifest["status"], "failures": manifest["failures"]}
def screen_summary(directory):
    directory = Path(directory); manifest = _load_json(directory / "manifest.json")
    _require(manifest.get("status") == "passed" and manifest.get("checks", {}).get("all"), "screen probe did not pass")
    candidates = _load_json(directory / "candidates.json"); frames = []
    for index, frame in enumerate(manifest["frames"]):
        _require(frame["frame_index"] == index and frame["rgb_file"] == f"frames/{index:02d}.npy" and frame["raw_file"] == f"raw/{index:02d}.json", f"screen frame {index} file/index metadata mismatch")
        record = _load_json(directory / frame["raw_file"]); digest = _digest(np.load(directory / frame["rgb_file"], allow_pickle=False))
        _require(record["input_sha256"] == digest == frame["validation"]["rgb_sha256"] == frame["validation"]["input_digest"], f"screen frame {index} pixels digest mismatch")
        _require(record["versions"].get("weights_sha256") == detector_screen.EXPECTED_WEIGHTS_SHA256, f"screen raw {index} weights digest mismatch")
        prediction = {"boxes": record["boxes"], "labels": record["labels"], "scores": record["scores"]}
        analysis = detector_screen.analyze_prediction(prediction)
        _require(detector_screen.decide(prediction) == analysis["decision"] == frame["decision"], f"screen frame {index} decision mismatch")
        _require(candidates["frames"][index]["analysis"] == analysis and candidates["frames"][index]["decision"] == analysis["decision"], f"screen frame {index} candidates mismatch")
        scenario = frame["scenario_private"]
        evaluation = detector_screen._private_evaluation({**scenario, "expected_decision": detector_screen.EXPECTED_DECISIONS[scenario["condition"]]}, analysis["decision"], analysis)
        _require(evaluation == frame["private_evaluation"], f"screen frame {index} private evaluation mismatch")
        frames.append({"frame_index": index, "pixels_sha256": digest, "boxes": record["boxes"], "labels": record["labels"], "scores": record["scores"],
                       "analysis": analysis, "decision": analysis["decision"], "scenario_private": scenario, "validation": frame["validation"],
                       "private_evaluation": evaluation, "native_top_label": frame["native_top_label"]})
    return {"frames": frames, "checks": manifest["checks"], "flags": manifest["flags"], "status": manifest["status"], "evaluation": manifest["evaluation"]}
def compare(label, fresh, baseline):
    if fresh != baseline:
        keys = sorted(k for k in set(fresh) | set(baseline) if fresh.get(k) != baseline.get(k))
        raise ReplayError(f"{label} replay mismatch in: {', '.join(keys)}")
    return True
def _worker_peak(screen_dir):
    try: return _load_json(Path(screen_dir) / "manifest.json").get("resources", {}).get("worker_process_peak_working_set_bytes")
    except Exception: return None
def _validate_worker(manifest, vision_path):
    worker = manifest["versions"]["worker"]
    _require(Path(worker["python_executable"]).resolve() == vision_path, "detector worker interpreter mismatch")
    for key in ("python", "numpy", "torch", "torchvision"):
        _require(worker.get(key) == EXPECTED_VISION[key], f"detector worker {key} version {worker.get(key)} != {EXPECTED_VISION[key]}")
    _require(worker.get("weights_sha256") == detector_screen.EXPECTED_WEIGHTS_SHA256, "detector worker weights digest mismatch")
    return worker
def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m research.phase0.replay"); parser.add_argument("destination"); parser.add_argument("vision_python")
    args = parser.parse_args(argv); destination = Path(args.destination)
    if destination.exists():
        print(f"refusing to overwrite existing destination: {destination}", file=sys.stderr); return 2
    try: destination.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"refusing to overwrite existing destination: {destination}", file=sys.stderr); return 2
    started = time.perf_counter()
    report = {"schema_version": 1, "task": "PRISM-TASK-0004", "status": "failed", "verdict": "failed", "destination": str(destination),
              "failures": [], "wall_times_ms": {}, "environment": {}, "provenance": {}, "rail": None, "camera": None,
              "screen": None, "comparisons": {"all": False}, "resources": {}}
    try:
        _require("PYTHONPATH" not in os.environ, f"inherited PYTHONPATH is not allowed: {os.environ.get('PYTHONPATH')!r}")
        os.environ["PYTHONNOUSERSITE"] = "1"
        step = time.perf_counter()
        sim_lock = load_lock(SIM_LOCK)
        vision_lock = load_lock(VISION_LOCK)
        camera_sha = verify_manifest_digest(CAMERA_BASELINE / "manifest.json", CAMERA_MANIFEST_SHA256)
        screen_sha = verify_manifest_digest(SCREEN_BASELINE / "manifest.json", SCREEN_MANIFEST_SHA256)
        checkpoint = detector_screen.CHECKPOINT_PATH
        report["provenance"] = {"code_and_lock_sha256": {name: _sha256(ROOT / name) for name in CODE_FILES},
            "checkpoint_sha256": _sha256(checkpoint) if checkpoint.is_file() else None,
            "baseline_manifest_sha256": {"camera": camera_sha, "screen": screen_sha},
            "lock_versions": {"sim": sim_lock, "vision": vision_lock},
            "baselines": {"camera": str(CAMERA_BASELINE), "screen": str(SCREEN_BASELINE)}}
        _require(report["provenance"]["checkpoint_sha256"] == detector_screen.EXPECTED_WEIGHTS_SHA256, "cached checkpoint missing or digest mismatch")
        sim_info = _sim_info()
        report["environment"]["sim"] = sim_info
        validate_locked(sim_info, SIM_LOCK, "3.12.10", "sim")
        report["environment"]["child_environment"] = {"PYTHONNOUSERSITE": "1", "PYTHONPATH": None}
        vision_path = Path(args.vision_python).resolve()
        _require(vision_path.is_file(), f"vision interpreter not found: {args.vision_python}")
        vision_info = run_vision_probe(vision_path)
        validate_vision(vision_info, vision_path)
        validate_locked(vision_info, VISION_LOCK, "3.11.0", "vision")
        report["environment"]["vision"] = vision_info; report["environment"]["vision_interpreter"] = str(vision_path)
        report["wall_times_ms"]["setup"] = round((time.perf_counter() - step) * 1000, 3)
        step = time.perf_counter(); report["rail"] = run_rail(); report["wall_times_ms"]["rail"] = round((time.perf_counter() - step) * 1000, 3)
        step = time.perf_counter(); camera_dir = destination / "camera"; code = camera_probe.main([str(camera_dir)])
        _require(code == 0, f"camera probe failed with exit code {code}")
        fresh_camera = camera_summary(camera_dir); compare("camera", fresh_camera, camera_summary(CAMERA_BASELINE))
        report["camera"], report["comparisons"]["camera"] = fresh_camera, True
        report["wall_times_ms"]["camera"] = round((time.perf_counter() - step) * 1000, 3)
        step = time.perf_counter(); screen_dir = destination / "screen"; original_worker = detector_screen.WORKER_PYTHON
        detector_screen.WORKER_PYTHON = str(vision_path)
        try: code = detector_screen.main([str(screen_dir)])
        finally: detector_screen.WORKER_PYTHON = original_worker
        _require(code == 0, f"detector screen failed with exit code {code}")
        manifest = _load_json(screen_dir / "manifest.json")
        _require(manifest.get("status") == "passed" and manifest.get("checks", {}).get("all"), f"detector screen did not pass: status={manifest.get('status')}")
        worker = _validate_worker(manifest, vision_path)
        fresh_screen = screen_summary(screen_dir); compare("screen", fresh_screen, screen_summary(SCREEN_BASELINE))
        report["screen"] = fresh_screen
        report["screen_worker"] = {key: worker.get(key) for key in ("python", "python_executable", "numpy", "torch",
            "torchvision", "weights_sha256", "configured_torch_threads", "torch_threads", "device", "eval_mode")}
        report["comparisons"]["screen"] = True; report["wall_times_ms"]["screen"] = round((time.perf_counter() - step) * 1000, 3)
        report["status"] = report["verdict"] = "passed"; report["comparisons"]["all"] = True
    except Exception as error:
        report["failures"].append(f"{type(error).__name__}: {error}"); report["status"] = report["verdict"] = "failed"; report["comparisons"]["all"] = False
    memory = detector_screen._current_process_memory() or {}; parent_peak = memory.get("peak_working_set_bytes"); worker_peak = _worker_peak(destination / "screen")
    combined = parent_peak + worker_peak if isinstance(parent_peak, int) and isinstance(worker_peak, int) else None
    report["resources"] = {"parent_pid": os.getpid(), "parent_peak_working_set_bytes": parent_peak, "parent_current_working_set_bytes": memory.get("working_set_bytes"),
        "worker_peak_working_set_bytes": worker_peak, "combined_peak_working_set_bound_bytes": combined, "parent_cpu_time_s": round(time.process_time(), 3),
        "cpu_time_scope": "parent process only; worker CPU time is external profile evidence", "gpu_telemetry": "not sampled in-process; missing = unknown; external PowerShell profile recorded separately"}
    report["wall_times_ms"]["total"] = round((time.perf_counter() - started) * 1000, 3)
    _write_json(destination / "replay.json", report)
    print(json.dumps({"destination": str(destination), "status": report["status"], "verdict": report["verdict"], "failures": report["failures"]}, allow_nan=False))
    return 0 if report["status"] == "passed" else 1
if __name__ == "__main__": raise SystemExit(main())
