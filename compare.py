"""PRISM-TASK-0056: runnable offline six-policy comparison and publication exports.

Post hoc exploratory replay of the archived PRISM-003 G0 observations and
forced-command controls. Six frozen 0045 comparators run in fresh isolated
workers on public frames and archived predictions only. No detector call,
physics episode, model call, training or timing measurement is performed.

CLI:
    .\\.venv-p0-review-sim\\Scripts\\python.exe -I -B compare.py --output <new directory>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
_SOURCE_ROOT = ROOT / "src"
if str(_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOURCE_ROOT))

from prism import detector, observation  # noqa: E402
from prism.observation import Observation  # noqa: E402

RESULTS_REL = "reviews/PRISM-TASK-0038/results.json"
INVENTORY_REL = "reviews/PRISM-TASK-0038/inventory.sha256"
ARCHIVE_REL = "artifacts/guard-g0-r1"
PROTOCOL_REL = "docs/PRISM-003_POLICY_REPLAY.md"

DEFAULT_PINS = {
    "inventory_sha256": "82a23b0688831f94b553b1a5f9977ddb3608e391da7676582764ef9d59d2cba8",
    "inventory_file_count": 513,
    "results_raw_sha256": "6c1bc7510ff2bd7d911754233450f434cf302b5a9d349f29241699b07896810d",
    "results_canonical_sha256": "2743a4ca499f235d1b00ed45ad7df36860f9046092624ad8c31aa7e908638a18",
    "protocol_sha256": "31b4c6b701ad3eeb1f1197772b7bca192723796bcc8d1ac924f146a5d75f80d0",
}

POLICIES = (
    "fixed_left",
    "fixed_right",
    "score_margin_left",
    "path_visibility_left",
    "conflict_left",
    "conflict_ranked",
)
ORIGINAL_POLICIES = ("unchanged", "guard", "fixed", "hold")
EXPECTED_CASES = 14
CONTACT_THRESHOLD_N = 1e-6
START_X_M = -0.22
GOAL_X_M = 0.22
GOAL_TOL_M = 0.002
FRAME_BYTES = 11 + 320 * 320 * 3
MAX_PREDICTION_BYTES = 2_097_152
MAX_WORKER_PAYLOAD_BYTES = 2 * FRAME_BYTES + 2 * MAX_PREDICTION_BYTES + 2
WORKER_TIMEOUT_S = 60.0
OVERALL_TIMEOUT_S = 600.0
OUTPUT_LIMIT_BYTES = 100_000_000

_NEUTRAL_CWD = Path(tempfile.gettempdir()).resolve()
_ENV_ALLOWLIST = ("SystemRoot", "windir", "TEMP", "TMP", "TMPDIR")

SCHEMA = "prism-policy-replay-v1"
CONTENT_FILES = ("summary.csv", "cases.csv", "analysis.json", "report.md", "protocol.md")
ZIP_NAME = "PRISM-policy-replay.zip"
CASE_COLUMNS = (
    "case_id", "case_index", "layout", "condition", "policy",
    "base_decision", "outcome_status", "decision", "go", "hold", "false_stop",
    "target_contact", "success", "other_contact", "final_x_m", "first_force_index",
    "peak_normal_n", "view_requested", "view_available", "view_used",
    "extra_view_used", "reason", "unknown_reason", "control_command",
    "baseline_decision", "baseline_target_contact", "baseline_success",
    "avoided_contact", "added_contact", "gained_success", "lost_success", "recovered",
)
SUMMARY_COLUMNS = (
    "policy", "n", "valid_n", "unknown_n", "go", "hold",
    "contact_count", "success_count", "other_contact_count",
    "false_stops", "false_stops_den", "clear_route_n",
    "extra_views_requested", "extra_views_available", "extra_views_unavailable",
    "requests_left", "available_left", "unavailable_left",
    "requests_right", "available_right", "unavailable_right",
    "contact_given_go_num", "contact_given_go_den", "contact_given_go_rate",
    "contact_range_min", "contact_range_max",
    "success_range_min", "success_range_max",
    "go_range_min", "go_range_max",
    "paired_n", "baseline_contacts_on_paired", "baseline_successes_on_paired",
    "avoided_contacts", "added_contacts", "gained_successes",
    "lost_successes", "recovered_successes",
)
_LIMITATIONS = [
    "Post hoc exploratory analysis of archived G0 observations; replays are not new episodes or independent trials.",
    "Two mirrored development layouts, seven conditions and one frozen detector; no held-out inference, significance test or ranking.",
    "Outcomes are estimates under each case's recorded forced-command control traces; no new physics, detector or model call was run.",
    "Unavailable requested views are reported as unknown with the requested side; no view is substituted and no stop is assumed.",
    "Incomplete policies are not ranked against complete observations; all-case ranges are shown for contact, success and GO.",
    "A HOLD is abstention and never counts as a successful traversal or recovery; paired comparisons use the same known cases as baseline.",
    "No timing was measured during this replay; no safety guarantee, causal attribution, real-robot claim or generalization claim follows.",
]


class CompareError(Exception):
    """Validation, evidence, worker or destination failure with a user-facing message."""


class _Runtime:
    def __init__(self, progress=print):
        self.progress = progress
        self.worker_calls = 0
        self.started = time.monotonic()

    def say(self, message: str) -> None:
        if self.progress is not None:
            self.progress(message)

    def check_deadline(self) -> None:
        if time.monotonic() - self.started > OVERALL_TIMEOUT_S:
            raise CompareError("comparison exceeded the 10 minute limit")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_json_bytes(value) -> bytes:
    return json.dumps(
        value, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _reject_constant(token: str):
    raise ValueError(f"nonfinite JSON constant: {token}")


def _parse_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("nonfinite JSON number")
    return value


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


_DECODER = json.JSONDecoder(
    parse_constant=_reject_constant,
    parse_float=_parse_float,
    object_pairs_hook=_unique_object,
)


def _parse_json(data: bytes, label: str):
    if type(data) is not bytes:
        raise CompareError(f"invalid JSON evidence: {label}")
    try:
        text = data.decode("utf-8")
        value, end = _DECODER.raw_decode(text.lstrip())
        if text.lstrip()[end:].strip():
            raise ValueError("trailing data")
        return value
    except (UnicodeDecodeError, RecursionError, ValueError) as exc:
        raise CompareError(f"invalid JSON in {label}: {exc}") from None


def _logical_rel(i: int, name: str) -> str:
    return f"{ARCHIVE_REL}/observed/{i:02d}/{name}"


def _control_rel(i: int, name: str) -> str:
    return f"{ARCHIVE_REL}/controls/{i:02d}/{name}"


def _is_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _bool_text(value) -> str:
    return "true" if value else "false"


def _load_inventory(root: Path, expected: dict) -> dict[str, Path]:
    path = root / INVENTORY_REL
    if not path.is_file():
        raise CompareError(f"missing inventory: {INVENTORY_REL}")
    data = path.read_bytes()
    if _sha256_bytes(data) != expected["inventory_sha256"]:
        raise CompareError("inventory SHA-256 mismatch")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CompareError(f"inventory is not valid UTF-8: {exc}") from None
    lines = text.splitlines()
    if len(lines) != expected["inventory_file_count"]:
        raise CompareError(
            f"inventory lists {len(lines)} files; expected {expected['inventory_file_count']}"
        )
    files: dict[str, Path] = {}
    for line_no, line in enumerate(lines, 1):
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if match is None:
            raise CompareError(f"malformed inventory line {line_no}")
        digest, rel = match.groups()
        if "\\" in rel or ":" in rel:
            raise CompareError(f"unsafe inventory path on line {line_no}: {rel}")
        rel_path = PurePosixPath(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts or not rel_path.parts:
            raise CompareError(f"unsafe inventory path on line {line_no}: {rel}")
        if rel in files:
            raise CompareError(f"duplicate inventory path: {rel}")
        target = root.joinpath(*rel_path.parts)
        if not target.is_file():
            raise CompareError(f"missing archived file listed in inventory: {rel}")
        if _sha256_file(target) != digest:
            raise CompareError(f"archived file SHA-256 mismatch: {rel}")
        files[rel] = target
    return files


def _load_reviewed_results(root: Path, expected: dict):
    path = root / RESULTS_REL
    if not path.is_file():
        raise CompareError(f"missing reviewed results: {RESULTS_REL}")
    raw = path.read_bytes()
    if _sha256_bytes(raw) != expected["results_raw_sha256"]:
        raise CompareError("reviewed results raw SHA-256 mismatch")
    value = _parse_json(raw, RESULTS_REL)
    canonical = _strict_json_bytes(value)
    if _sha256_bytes(canonical) != expected["results_canonical_sha256"]:
        raise CompareError("reviewed results canonical SHA-256 mismatch")
    if type(value) is not dict:
        raise CompareError("reviewed results must be a JSON object")
    units = value.get("units")
    if type(units) is not list or len(units) != EXPECTED_CASES:
        raise CompareError(f"reviewed results must contain exactly {EXPECTED_CASES} units")
    for index, unit in enumerate(units):
        if (
            type(unit) is not dict
            or type(unit.get("case")) is not dict
            or type(unit.get("rows")) is not dict
            or set(unit["rows"]) != set(ORIGINAL_POLICIES)
        ):
            raise CompareError(f"unsupported reviewed results unit {index}")
        row = unit["rows"].get("fixed")
        if type(row) is not dict:
            raise CompareError(f"unsupported reviewed results fixed row {index}")
        for key in ("go", "extra", "target_contact", "success", "other"):
            if type(row.get(key)) is not bool:
                raise CompareError(f"unsupported reviewed results fixed row {index}: {key}")
        if row.get("view") not in (None, "left", "right"):
            raise CompareError(f"unsupported reviewed results fixed row {index}: view")
        if not _is_number(row.get("final_x_m")):
            raise CompareError(f"unsupported reviewed results fixed row {index}: final_x_m")
        first = row.get("first_force_index")
        if first is not None and (type(first) is not int or first < 0):
            raise CompareError(f"unsupported reviewed results fixed row {index}: first_force_index")
    return value, raw, canonical


def _load_protocol(root: Path, expected: dict) -> bytes:
    path = root / PROTOCOL_REL
    if not path.is_file():
        raise CompareError(f"missing replay protocol: {PROTOCOL_REL}")
    data = path.read_bytes()
    if _sha256_bytes(data) != expected["protocol_sha256"]:
        raise CompareError("replay protocol SHA-256 mismatch")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CompareError(f"replay protocol is not valid UTF-8: {exc}") from None
    return data


def _validate_frame(raw: bytes, label: str) -> Observation:
    if type(raw) is not bytes:
        raise CompareError(f"invalid observation frame: {label}")
    try:
        return Observation.from_bytes(raw)
    except (TypeError, ValueError) as exc:
        raise CompareError(f"invalid observation frame {label}: {exc}") from None


def _load_prediction_bytes(raw: bytes, obs: Observation, label: str) -> dict:
    try:
        record = detector._parse_stdout(raw)
    except ValueError as exc:
        raise CompareError(f"unsupported detector evidence in {label}: {exc}") from None
    if type(record) is not dict or set(record) != detector.RECORD_KEYS:
        raise CompareError(f"unsupported detector evidence in {label}: unexpected record fields")
    if record.get("schema") != detector.SCHEMA:
        raise CompareError(f"unsupported detector evidence in {label}: schema")
    expected_digest = hashlib.sha256(obs.pixels).hexdigest()
    if record.get("pixel_sha256") != expected_digest:
        raise CompareError(f"detector evidence pixel hash mismatch in {label}")
    try:
        prediction = detector.validate_prediction(record["prediction"])
        detector._validate_timings(record["timings_ms"])
    except (TypeError, ValueError, OverflowError) as exc:
        raise CompareError(f"unsupported detector evidence in {label}: {exc}") from None
    provenance = record["provenance"]
    if type(provenance) is not dict or set(provenance) != detector.PROVENANCE_KEYS:
        raise CompareError(f"unsupported detector evidence in {label}: provenance fields")
    for key, expected_value in detector.FIXED_PROVENANCE.items():
        if type(provenance[key]) is not type(expected_value) or provenance[key] != expected_value:
            raise CompareError(f"unsupported detector evidence in {label}: provenance {key}")
    for key in ("python_executable", "venv_prefix"):
        if type(provenance[key]) is not str or not provenance[key]:
            raise CompareError(f"unsupported detector evidence in {label}: provenance {key}")
    return prediction


def _read_inventory_bytes(inventory: dict[str, Path], rel: str) -> bytes:
    path = inventory.get(rel)
    if path is None:
        raise CompareError(f"required evidence not listed in inventory: {rel}")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise CompareError(f"cannot read evidence {rel}: {exc}") from None


def _load_view_evidence(inventory: dict[str, Path], i: int, view: str, *, required: bool):
    bin_rel = _logical_rel(i, f"{view}.bin")
    out_rel = _logical_rel(i, f"{view}.out")
    has_bin = bin_rel in inventory
    has_out = out_rel in inventory
    if not has_bin and not has_out:
        if required:
            raise CompareError(f"missing base observation evidence for case {i:02d}")
        return None
    if not has_bin or not has_out:
        raise CompareError(f"unsupported evidence: incomplete recorded view {view} for case {i:02d}")
    frame = _read_inventory_bytes(inventory, bin_rel)
    out = _read_inventory_bytes(inventory, out_rel)
    obs = _validate_frame(frame, bin_rel)
    prediction = _load_prediction_bytes(out, obs, out_rel)
    return frame, prediction


def _load_cases(root: Path, inventory: dict[str, Path], results: dict):
    cases = []
    for i in range(EXPECTED_CASES):
        intent_rel = _logical_rel(i, "intent.json")
        choices_rel = _logical_rel(i, "choices.json")
        intent = _parse_json(_read_inventory_bytes(inventory, intent_rel), intent_rel)
        choices = _parse_json(_read_inventory_bytes(inventory, choices_rel), choices_rel)
        if (
            type(intent) is not dict
            or type(intent.get("case")) is not dict
            or type(intent["case"].get("layout")) is not int
            or type(intent["case"].get("condition")) is not str
        ):
            raise CompareError(f"unsupported case metadata in {intent_rel}")
        case_meta = intent["case"]
        if case_meta != results["units"][i].get("case"):
            raise CompareError(f"case metadata disagrees with reviewed results for case {i:02d}")
        if type(choices) is not dict or set(choices) != set(ORIGINAL_POLICIES):
            raise CompareError(f"unsupported original choices in {choices_rel}")
        clean_choices = {}
        for name in ORIGINAL_POLICIES:
            pair = choices[name]
            if type(pair) is not list or len(pair) != 2:
                raise CompareError(f"unsupported original choice for {name} in {choices_rel}")
            command, view = pair
            if command not in ("GO", "HOLD") or view not in (None, "left", "right"):
                raise CompareError(f"unsupported original choice for {name} in {choices_rel}")
            clean_choices[name] = (command, view)
        base = _load_view_evidence(inventory, i, "base", required=True)
        available = ["base"]
        for view in ("left", "right"):
            if _logical_rel(i, f"{view}.bin") in inventory and _logical_rel(i, f"{view}.out") in inventory:
                available.append(view)
            elif (_logical_rel(i, f"{view}.bin") in inventory) != (_logical_rel(i, f"{view}.out") in inventory):
                raise CompareError(f"unsupported evidence: incomplete recorded view {view} for case {i:02d}")
        cases.append({
            "index": i,
            "case_id": f"G0-{i:02d}",
            "case": case_meta,
            "original_choices": clean_choices,
            "base_frame": base[0],
            "base_prediction": base[1],
            "available_views": available,
            "view_cache": {},
        })

    controls = {}
    traces_checked = 0
    for case in cases:
        i = case["index"]
        for command in ("GO", "HOLD"):
            rel = _control_rel(i, f"{command}/trace.json")
            controls[(i, command)] = _read_inventory_bytes(inventory, rel)
        for name in ORIGINAL_POLICIES:
            command, _view = case["original_choices"][name]
            observed_rel = _logical_rel(i, f"{name}/trace.json")
            if _read_inventory_bytes(inventory, observed_rel) != controls[(i, command)]:
                raise CompareError(
                    f"control consistency failure: archived {name} trace differs from "
                    f"forced-command control on case {i:02d}"
                )
            traces_checked += 1
    if traces_checked != EXPECTED_CASES * len(ORIGINAL_POLICIES):
        raise CompareError("control trace check count mismatch")
    return cases, controls, traces_checked


def _reduce_trace(trace, command: str, label: str) -> dict:
    if type(trace) is not dict or set(trace) != {"normal_n", "other_normal_n", "x_m", "other_contacts"}:
        raise CompareError(f"unsupported trace evidence in {label}")
    normal = trace["normal_n"]
    other_n = trace["other_normal_n"]
    x_m = trace["x_m"]
    other_contacts = trace["other_contacts"]
    if not all(type(value) is list for value in (normal, other_n, x_m, other_contacts)):
        raise CompareError(f"unsupported trace arrays in {label}")
    if len(normal) != 1500 or len(other_n) != 1500 or len(x_m) != 1501:
        raise CompareError(f"unsupported trace length in {label}")
    for array in (normal, other_n, x_m):
        if not all(_is_number(value) for value in array):
            raise CompareError(f"non-finite trace value in {label}")
    if any(value < 0 for value in normal) or any(value < 0 for value in other_n):
        raise CompareError(f"negative force in {label}")
    if abs(float(x_m[0]) - START_X_M) > 1e-9:
        raise CompareError(f"trace does not start at the carriage origin in {label}")
    for item in other_contacts:
        if type(item) is not list or len(item) != 2 or not all(type(v) is int for v in item):
            raise CompareError(f"unsupported other_contacts entry in {label}")
    indices = [index for index, value in enumerate(normal) if value > CONTACT_THRESHOLD_N]
    target_contact = bool(indices)
    other_contact = bool(other_contacts or any(value != 0.0 for value in other_n))
    final_x = float(x_m[-1])
    success = bool(
        command == "GO"
        and abs(final_x - GOAL_X_M) <= GOAL_TOL_M
        and not target_contact
        and not other_contact
    )
    if command == "HOLD":
        stationary = max(abs(float(value) - START_X_M) for value in x_m)
        if target_contact or other_contact or stationary > 1e-9:
            raise CompareError(f"forced HOLD control trace is not stationary and contact-free in {label}")
    return {
        "target_contact": target_contact,
        "first_force_index": indices[0] if indices else None,
        "final_x_m": final_x,
        "other_contact": other_contact,
        "success": success,
        "peak_normal_n": float(max(normal)) if normal else 0.0,
    }


def _validate_worker_result(result, mode: str, policy: str, view) -> dict:
    if type(result) is not dict or set(result) != {"policy", "base", "decision", "view", "reason", "evidence"}:
        raise CompareError(f"malformed policy worker reply for {policy}")
    if result["policy"] != policy or result["base"] not in ("GO", "HOLD"):
        raise CompareError(f"malformed policy worker reply for {policy}")
    if type(result["reason"]) is not str or type(result["evidence"]) is not dict:
        raise CompareError(f"malformed policy worker reply for {policy}")
    if mode == "plan":
        if result["base"] == "HOLD":
            if result["decision"] != "HOLD" or result["view"] is not None:
                raise CompareError(f"malformed plan worker reply for {policy}")
        elif result["decision"] is None:
            if result["view"] not in ("left", "right"):
                raise CompareError(f"malformed plan worker reply for {policy}")
        elif result["decision"] not in ("GO", "HOLD") or result["view"] is not None:
            raise CompareError(f"malformed plan worker reply for {policy}")
    else:
        if view not in ("left", "right") or result["view"] != view:
            raise CompareError(f"malformed update worker reply for {policy}")
        if result["decision"] not in ("GO", "HOLD") or result["base"] != "GO":
            raise CompareError(f"malformed update worker reply for {policy}")
    return result


def _worker_environment() -> dict[str, str]:
    return {
        key: os.environ[key]
        for key in _ENV_ALLOWLIST
        if key in os.environ
    }


def _worker_roundtrip(mode: str, policy: str, view, frames: list[bytes], predictions: list[dict]) -> dict:
    payload = b"".join(frames) + b"\n".join(_strict_json_bytes(pred) for pred in predictions)
    if len(payload) > MAX_WORKER_PAYLOAD_BYTES:
        raise CompareError("policy worker payload exceeds bounded size")
    args = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--worker", mode, policy]
    if mode == "update":
        if view not in ("left", "right"):
            raise CompareError("policy worker update requires a public view name")
        args.append(view)
    try:
        proc = subprocess.run(
            args,
            input=payload,
            capture_output=True,
            cwd=str(_NEUTRAL_CWD),
            env=_worker_environment(),
            timeout=WORKER_TIMEOUT_S,
            shell=False,
        )
    except subprocess.TimeoutExpired:
        raise CompareError(f"policy worker timed out for {policy}") from None
    except OSError as exc:
        raise CompareError(f"policy worker launch failed: {type(exc).__name__}") from None
    if proc.returncode != 0 or proc.stderr:
        raise CompareError(
            f"policy worker failed for {policy}" + (f" (exit code {proc.returncode})" if proc.returncode else "")
        )
    try:
        result = detector._parse_stdout(proc.stdout)
    except ValueError as exc:
        raise CompareError(f"malformed policy worker output for {policy}: {exc}") from None
    return result


def _call_worker(mode: str, policy: str, view, frames: list[bytes], predictions: list[dict]) -> dict:
    result = _worker_roundtrip(mode, policy, view, frames, predictions)
    return _validate_worker_result(result, mode, policy, view)


def _read_worker_payload(stream, limit: int) -> bytes:
    payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("worker input exceeds bounded size")
    return payload


def _worker_main(argv: list[str]) -> int:
    try:
        if not sys.flags.isolated:
            raise RuntimeError("policy worker requires isolated mode (-I)")
        if len(argv) not in (3, 4) or argv[0] != "--worker":
            raise ValueError("invalid worker arguments")
        mode, policy = argv[1], argv[2]
        view = argv[3] if len(argv) == 4 else None
        if mode not in ("plan", "update"):
            raise ValueError("invalid worker mode")
        if mode == "plan" and view is not None:
            raise ValueError("plan worker takes no view")
        if mode == "update" and view not in ("left", "right"):
            raise ValueError("update worker requires a public view name")
        if policy not in POLICIES:
            raise ValueError("unknown policy name")
        payload = _read_worker_payload(sys.stdin.buffer, MAX_WORKER_PAYLOAD_BYTES)
        count = 1 if mode == "plan" else 2
        frame_total = count * FRAME_BYTES
        if len(payload) < frame_total + count:
            raise ValueError("worker input is too short")
        frame_bytes = payload[:frame_total]
        prediction_bytes = payload[frame_total:]
        prediction_lines = prediction_bytes.split(b"\n")
        if len(prediction_lines) != count or any(len(line) > MAX_PREDICTION_BYTES for line in prediction_lines):
            raise ValueError("malformed worker prediction framing")
        frames = []
        for index in range(count):
            raw = frame_bytes[index * FRAME_BYTES : (index + 1) * FRAME_BYTES]
            frames.append(Observation.from_bytes(raw).to_bytes())
        predictions = [detector.validate_prediction(detector._parse_stdout(line)) for line in prediction_lines]
        from prism import guard_baselines
        if mode == "plan":
            result = guard_baselines.plan(policy, frames[0], predictions[0])
        else:
            result = guard_baselines.update(policy, frames[0], predictions[0], view, frames[1], predictions[1])
        encoded = _strict_json_bytes(result) + b"\n"
    except Exception as exc:
        message = f"policy worker error: {type(exc).__name__}: {exc}\n"
        sys.stderr.buffer.write(message.encode("utf-8"))
        sys.stderr.buffer.flush()
        return 1
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()
    return 0


def _pair_outcomes(baseline_outcome: dict, policy_outcome: dict, policy_decision) -> dict:
    return {
        "avoided_contact": bool(
            baseline_outcome["target_contact"] and not policy_outcome["target_contact"]
        ),
        "added_contact": bool(
            policy_outcome["target_contact"] and not baseline_outcome["target_contact"]
        ),
        "gained_success": bool(
            policy_outcome["success"] and not baseline_outcome["success"]
        ),
        "lost_success": bool(
            baseline_outcome["success"] and not policy_outcome["success"]
        ),
        "recovered": bool(
            baseline_outcome["target_contact"]
            and policy_decision == "GO"
            and policy_outcome["success"]
        ),
    }


def _summary_for_policy(records: list[dict], baseline_by_case: dict[int, dict]) -> dict:
    n = len(records)
    valid = [record for record in records if record["outcome_status"] == "known"]
    unknown_n = n - len(valid)
    go = sum(1 for record in valid if record["decision"] == "GO")
    hold = sum(1 for record in valid if record["decision"] == "HOLD")
    contacts = sum(1 for record in valid if record["outcome"]["target_contact"])
    successes = sum(1 for record in valid if record["outcome"]["success"])
    other_contacts = sum(1 for record in valid if record["outcome"]["other_contact"])
    clear_route_n = sum(1 for record in records if not record["condition"].startswith("on_"))
    known_clear = [
        record for record in records
        if record["outcome_status"] == "known" and not record["condition"].startswith("on_")
    ]
    false_stops = sum(1 for record in known_clear if record["decision"] == "HOLD")
    contact_given_go_num = sum(
        1 for record in valid
        if record["decision"] == "GO" and record["outcome"]["target_contact"]
    )
    contact_given_go_den = go
    requests = {"left": Counter(), "right": Counter()}
    for record in records:
        view = record["view_requested"]
        if view is None:
            continue
        requests[view]["requested"] += 1
        if record["view_available"]:
            requests[view]["available"] += 1
        else:
            requests[view]["unavailable"] += 1
    requested = sum(counts["requested"] for counts in requests.values())
    available = sum(counts["available"] for counts in requests.values())
    unavailable = requested - available
    paired = Counter()
    paired_n = 0
    baseline_contacts = 0
    baseline_successes = 0
    for record in valid:
        baseline = baseline_by_case[record["case_index"]]
        if baseline["outcome_status"] != "known":
            raise CompareError("baseline outcome missing for paired comparison")
        paired_n += 1
        baseline_contacts += int(baseline["outcome"]["target_contact"])
        baseline_successes += int(baseline["outcome"]["success"])
        pair = _pair_outcomes(baseline["outcome"], record["outcome"], record["decision"])
        for key in ("avoided_contact", "added_contact", "gained_success", "lost_success", "recovered"):
            paired[key] += int(pair[key])
    return {
        "n": n,
        "valid_n": len(valid),
        "unknown_n": unknown_n,
        "go": go,
        "hold": hold,
        "contact_count": contacts,
        "success_count": successes,
        "other_contact_count": other_contacts,
        "false_stops": false_stops,
        "false_stops_den": len(known_clear),
        "clear_route_n": clear_route_n,
        "extra_views_requested": requested,
        "extra_views_available": available,
        "extra_views_unavailable": unavailable,
        "requests_by_side": {
            side: {
                "requested": requests[side]["requested"],
                "available": requests[side]["available"],
                "unavailable": requests[side]["unavailable"],
            }
            for side in ("left", "right")
        },
        "contact_given_go_num": contact_given_go_num,
        "contact_given_go_den": contact_given_go_den,
        "contact_given_go_rate": (
            None if contact_given_go_den == 0 else contact_given_go_num / contact_given_go_den
        ),
        "ranges": {
            "contact": [contacts, contacts + unknown_n],
            "success": [successes, successes + unknown_n],
            "go": [go, go + unknown_n],
        },
        "paired": {
            "paired_n": paired_n,
            "baseline_contacts_on_paired": baseline_contacts,
            "baseline_successes_on_paired": baseline_successes,
            "avoided_contacts": paired["avoided_contact"],
            "added_contacts": paired["added_contact"],
            "gained_successes": paired["gained_success"],
            "lost_successes": paired["lost_success"],
            "recovered_successes": paired["recovered"],
        },
    }


def _check_fixed_left(case_result: dict, record: dict, result_unit: dict, index: int) -> None:
    original_command, original_view = case_result["original_choices"]["fixed"]
    if record["outcome_status"] != "known" or record["decision"] != original_command:
        raise CompareError(f"fixed-left control mismatch: decision on case {index:02d}")
    if record["view_used"] != original_view or record["view_requested"] != original_view:
        raise CompareError(f"fixed-left control mismatch: view on case {index:02d}")
    outcome = record["outcome"]
    row = result_unit["rows"]["fixed"]
    expected = {
        "go": record["decision"] == "GO",
        "extra": original_view is not None,
        "view": original_view,
        "target_contact": outcome["target_contact"],
        "success": outcome["success"],
        "other": outcome["other_contact"],
        "first_force_index": outcome["first_force_index"],
    }
    for key, value in expected.items():
        if row.get(key) != value:
            raise CompareError(f"fixed-left control mismatch: {key} on case {index:02d}")
    if not math.isclose(
        float(row["final_x_m"]), float(outcome["final_x_m"]), rel_tol=1e-11, abs_tol=1e-11
    ):
        raise CompareError(f"fixed-left control mismatch: final_x_m on case {index:02d}")


def _source_digests() -> dict[str, str]:
    files = (
        "compare.py",
        "src/prism/guard_baselines.py",
        "src/prism/guard.py",
        "src/prism/controller.py",
        "src/prism/observation.py",
        "src/prism/detector.py",
    )
    digests = {}
    base = Path(__file__).resolve().parent
    for rel in files:
        path = base / rel
        if path.is_file():
            digests[rel] = _sha256_file(path)
    return digests


def run_replay(root: Path, expected: dict, *, progress=print) -> dict:
    runtime = _Runtime(progress)
    runtime.say("PRISM-003 offline six-policy replay (post hoc; no detector, simulation, model or training call)")
    runtime.say("[1/5] Verifying pinned inventory, reviewed results and replay protocol ...")
    inventory = _load_inventory(root, expected)
    results, results_raw, results_canonical = _load_reviewed_results(root, expected)
    protocol_bytes = _load_protocol(root, expected)
    runtime.say(
        f"      {len(inventory)} archived files, reviewed results and protocol verified by SHA-256."
    )

    runtime.say("[2/5] Loading 14 archived matched cases and checking 56 original command traces ...")
    cases, control_traces, traces_checked = _load_cases(root, inventory, results)
    runtime.say(
        f"      {traces_checked}/56 original command traces match their case's forced-command controls byte for byte."
    )

    runtime.say("[3/5] Replaying 6 frozen comparators in fresh isolated workers (serial) ...")
    case_results = []
    for case in cases:
        runtime.check_deadline()
        i = case["index"]
        base_frame = case["base_frame"]
        base_prediction = case["base_prediction"]
        base_decisions = set()
        records = {}
        for policy in POLICIES:
            runtime.check_deadline()
            plan = _call_worker("plan", policy, None, [base_frame], [base_prediction])
            runtime.worker_calls += 1
            base_decision = plan["base"]
            base_decisions.add(base_decision)
            requested = plan["view"]
            record = {
                "policy": policy,
                "base_decision": base_decision,
                "decision": None,
                "reason": None,
                "view_requested": requested,
                "view_available": None,
                "view_used": None,
                "extra_view_used": False,
                "unknown_reason": None,
                "outcome_status": None,
                "control_command": None,
                "outcome": None,
                "raw_plan": plan,
                "raw_update": None,
            }
            if plan["decision"] in ("GO", "HOLD"):
                record.update({
                    "decision": plan["decision"],
                    "reason": plan["reason"],
                    "view_requested": None,
                })
            else:
                if requested not in case["view_cache"]:
                    case["view_cache"][requested] = _load_view_evidence(
                        inventory, i, requested, required=False
                    )
                extra = case["view_cache"][requested]
                if extra is None:
                    record.update({
                        "view_available": False,
                        "unknown_reason": "requested_view_unavailable",
                        "reason": "requested_view_unavailable",
                    })
                else:
                    runtime.check_deadline()
                    extra_frame, extra_prediction = extra
                    update = _call_worker(
                        "update", policy, requested,
                        [base_frame, extra_frame],
                        [base_prediction, extra_prediction],
                    )
                    runtime.worker_calls += 1
                    record.update({
                        "decision": update["decision"],
                        "reason": update["reason"],
                        "view_available": True,
                        "view_used": requested,
                        "extra_view_used": True,
                        "raw_update": update,
                    })
            records[policy] = record
        if len(base_decisions) != 1:
            raise CompareError(f"policy workers disagree on the base decision for case {i:02d}")
        case_result = {
            "case": case,
            "case_id": case["case_id"],
            "case_index": i,
            "layout": case["case"]["layout"],
            "condition": case["case"]["condition"],
            "base_decision": next(iter(base_decisions)),
            "original_choices": case["original_choices"],
            "available_views": case["available_views"],
            "records": records,
        }
        case_results.append(case_result)
        parts = []
        for policy in POLICIES:
            record = records[policy]
            if record["decision"] is None:
                parts.append(f"{policy}=UNKNOWN({record['view_requested']})")
            elif record["extra_view_used"]:
                parts.append(f"{policy}={record['decision']}({record['view_used']})")
            else:
                parts.append(f"{policy}={record['decision']}")
        runtime.say(f"      case {i + 1:02d}/14 {case['case_id']} done: " + " ".join(parts))

    runtime.say("[4/5] Matching known decisions to recorded forced-command controls; checking fixed-left control ...")
    outcome_cache = {}

    def control_outcome(i: int, command: str) -> dict:
        key = (i, command)
        if key not in outcome_cache:
            label = f"{ARCHIVE_REL}/controls/{i:02d}/{command}/trace.json"
            raw = control_traces[key]
            trace = _parse_json(raw, label)
            outcome_cache[key] = _reduce_trace(trace, command, label)
        return outcome_cache[key]

    baseline_records = []
    for case_result in case_results:
        i = case_result["case_index"]
        for policy in POLICIES:
            record = case_result["records"][policy]
            if record["decision"] in ("GO", "HOLD"):
                record["outcome_status"] = "known"
                record["control_command"] = record["decision"]
                record["outcome"] = control_outcome(i, record["decision"])
            else:
                record["outcome_status"] = "unknown"
                record["control_command"] = None
                record["outcome"] = None
        baseline_decision = case_result["base_decision"]
        original_unchanged = case_result["original_choices"]["unchanged"][0]
        if baseline_decision != original_unchanged:
            raise CompareError(f"base decision disagrees with original unchanged decision on case {i:02d}")
        baseline_outcome = control_outcome(i, baseline_decision)
        case_result["baseline_outcome"] = baseline_outcome
        baseline_records.append({
            "policy": "baseline_unchanged",
            "case_index": i,
            "case_id": case_result["case_id"],
            "layout": case_result["layout"],
            "condition": case_result["condition"],
            "base_decision": baseline_decision,
            "outcome_status": "known",
            "decision": baseline_decision,
            "reason": "original_unchanged_base_decision",
            "view_requested": None,
            "view_available": None,
            "view_used": None,
            "extra_view_used": False,
            "unknown_reason": None,
            "control_command": baseline_decision,
            "outcome": baseline_outcome,
            "raw_plan": None,
            "raw_update": None,
        })
        _check_fixed_left(
            case_result,
            case_result["records"]["fixed_left"],
            results["units"][i],
            i,
        )
    runtime.say(f"      fixed-left control matched original decisions and outcomes on {EXPECTED_CASES}/14 cases.")

    baseline_by_case = {record["case_index"]: record for record in baseline_records}
    policy_records = {
        policy: [
            case_result["records"][policy]
            for case_result in case_results
        ]
        for policy in POLICIES
    }
    for policy in POLICIES:
        for record, case_result in zip(policy_records[policy], case_results):
            record["case_index"] = case_result["case_index"]
            record["case_id"] = case_result["case_id"]
            record["layout"] = case_result["layout"]
            record["condition"] = case_result["condition"]
    summary = {
        policy: _summary_for_policy(policy_records[policy], baseline_by_case)
        for policy in POLICIES
    }
    baseline_summary = _summary_for_policy(baseline_records, baseline_by_case)

    views_available = {
        view: sum(1 for case in cases if view in case["available_views"])
        for view in ("base", "left", "right")
    }
    case_payloads = []
    for case_result in case_results:
        i = case_result["case_index"]
        baseline = baseline_by_case[i]
        policies_payload = {}
        for policy in POLICIES:
            record = case_result["records"][policy]
            if record["outcome_status"] == "known":
                pair = _pair_outcomes(
                    baseline["outcome"], record["outcome"], record["decision"]
                )
                pair_payload = {
                    "baseline_target_contact": baseline["outcome"]["target_contact"],
                    "baseline_success": baseline["outcome"]["success"],
                    **pair,
                }
            else:
                pair_payload = {
                    "baseline_target_contact": baseline["outcome"]["target_contact"],
                    "baseline_success": baseline["outcome"]["success"],
                    "avoided_contact": None,
                    "added_contact": None,
                    "gained_success": None,
                    "lost_success": None,
                    "recovered": None,
                }
            policies_payload[policy] = {
                "outcome_status": record["outcome_status"],
                "decision": record["decision"],
                "reason": record["reason"],
                "view_requested": record["view_requested"],
                "view_available": record["view_available"],
                "view_used": record["view_used"],
                "extra_view_used": record["extra_view_used"],
                "unknown_reason": record["unknown_reason"],
                "control_command": record["control_command"],
                "outcome": record["outcome"],
                "baseline_comparison": pair_payload,
                "raw_plan": record["raw_plan"],
                "raw_update": record["raw_update"],
            }
        case_payloads.append({
            "case_id": case_result["case_id"],
            "case_index": i,
            "layout": case_result["layout"],
            "condition": case_result["condition"],
            "available_views": case_result["available_views"],
            "base_decision": case_result["base_decision"],
            "baseline": {
                "decision": baseline["decision"],
                "control_command": baseline["control_command"],
                "outcome": baseline["outcome"],
            },
            "policies": policies_payload,
        })

    analysis = {
        "schema": SCHEMA,
        "task": "PRISM-TASK-0056",
        "protocol_rel": PROTOCOL_REL,
        "scope": "Post hoc exploratory replay of archived PRISM-003 G0 observations and forced-command controls; no new episode, detector call, physics start, model call, training or timing measurement.",
        "status": "complete",
        "new_episodes": 0,
        "new_detector_calls": 0,
        "new_simulation_starts": 0,
        "new_model_calls": 0,
        "no_new_timing_measured": True,
        "inputs": {
            "inventory_sha256": expected["inventory_sha256"],
            "inventory_file_count": len(inventory),
            "results_raw_sha256": expected["results_raw_sha256"],
            "results_canonical_sha256": expected["results_canonical_sha256"],
            "protocol_sha256": expected["protocol_sha256"],
            "source_sha256": _source_digests(),
        },
        "checks": {
            "inventory_files_verified": len(inventory),
            "reviewed_results_raw_sha256_verified": True,
            "reviewed_results_canonical_sha256_verified": True,
            "replay_protocol_sha256_verified": True,
            "original_command_traces_checked": traces_checked,
            "original_command_traces_matched": traces_checked,
            "base_decisions_matched_original": EXPECTED_CASES,
            "fixed_left_original_cases_checked": EXPECTED_CASES,
            "fixed_left_original_matches": EXPECTED_CASES,
        },
        "case_count": EXPECTED_CASES,
        "views_available": views_available,
        "policies": list(POLICIES),
        "baseline": {
            "name": "unchanged",
            "description": "Original base-only controller decision from the recorded base prediction; outcome selected from that case's forced-command control.",
            "summary": baseline_summary,
            "cases": [
                {
                    "case_id": case_result["case_id"],
                    "case_index": case_result["case_index"],
                    "decision": case_result["base_decision"],
                    "outcome": case_result["baseline_outcome"],
                }
                for case_result in case_results
            ],
        },
        "summary": summary,
        "cases": case_payloads,
        "limitations": list(_LIMITATIONS),
        "worker_calls": runtime.worker_calls,
    }
    runtime.say("[5/5] Writing files and portable archive ...")
    return {
        "analysis": analysis,
        "protocol_bytes": protocol_bytes,
    }


def _summary_csv(payload: dict) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(SUMMARY_COLUMNS)
    for policy in POLICIES:
        entry = payload["summary"][policy]
        ranges = entry["ranges"]
        sides = entry["requests_by_side"]
        rate = entry["contact_given_go_rate"]
        writer.writerow((
            policy,
            entry["n"], entry["valid_n"], entry["unknown_n"], entry["go"], entry["hold"],
            entry["contact_count"], entry["success_count"], entry["other_contact_count"],
            entry["false_stops"], entry["false_stops_den"], entry["clear_route_n"],
            entry["extra_views_requested"], entry["extra_views_available"], entry["extra_views_unavailable"],
            sides["left"]["requested"], sides["left"]["available"], sides["left"]["unavailable"],
            sides["right"]["requested"], sides["right"]["available"], sides["right"]["unavailable"],
            entry["contact_given_go_num"], entry["contact_given_go_den"],
            "N/A" if rate is None else f"{rate:.4f}",
            ranges["contact"][0], ranges["contact"][1],
            ranges["success"][0], ranges["success"][1],
            ranges["go"][0], ranges["go"][1],
            entry["paired"]["paired_n"],
            entry["paired"]["baseline_contacts_on_paired"],
            entry["paired"]["baseline_successes_on_paired"],
            entry["paired"]["avoided_contacts"],
            entry["paired"]["added_contacts"],
            entry["paired"]["gained_successes"],
            entry["paired"]["lost_successes"],
            entry["paired"]["recovered_successes"],
        ))
    return buffer.getvalue().encode("utf-8")


def _cases_csv(payload: dict) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CASE_COLUMNS)
    for case in payload["cases"]:
        baseline = case["baseline"]
        for policy in POLICIES:
            entry = case["policies"][policy]
            known = entry["outcome_status"] == "known"
            decision = entry["decision"]
            outcome = entry["outcome"] if known else None
            pair = entry["baseline_comparison"]
            outcome_fields = lambda key: _bool_text(outcome[key]) if known else ""
            writer.writerow((
                case["case_id"], case["case_index"], case["layout"], case["condition"], policy,
                case["base_decision"], entry["outcome_status"], decision or "",
                _bool_text(decision == "GO") if known else "",
                _bool_text(decision == "HOLD") if known else "",
                _bool_text(decision == "HOLD" and not case["condition"].startswith("on_")) if known else "",
                outcome_fields("target_contact"), outcome_fields("success"), outcome_fields("other_contact"),
                outcome["final_x_m"] if known else "",
                "" if not known or outcome["first_force_index"] is None else outcome["first_force_index"],
                outcome["peak_normal_n"] if known else "",
                entry["view_requested"] or "",
                "" if entry["view_available"] is None else _bool_text(entry["view_available"]),
                entry["view_used"] or "",
                _bool_text(entry["extra_view_used"]),
                entry["reason"] or "",
                entry["unknown_reason"] or "",
                entry["control_command"] or "",
                baseline["decision"],
                _bool_text(baseline["outcome"]["target_contact"]),
                _bool_text(baseline["outcome"]["success"]),
                "" if pair["avoided_contact"] is None else _bool_text(pair["avoided_contact"]),
                "" if pair["added_contact"] is None else _bool_text(pair["added_contact"]),
                "" if pair["gained_success"] is None else _bool_text(pair["gained_success"]),
                "" if pair["lost_success"] is None else _bool_text(pair["lost_success"]),
                "" if pair["recovered"] is None else _bool_text(pair["recovered"]),
            ))
    return buffer.getvalue().encode("utf-8")


def _report_md(payload: dict) -> bytes:
    lines = [
        "# PRISM-003 R1 exploratory policy replay",
        "",
        "**Post hoc development analysis of archived G0 observations. This replay adds no episodes, detector calls, simulator starts, model calls, training or timing measurements. It is not a new formal experiment, a safety guarantee or a real-robot claim.**",
        "",
        "## What was replayed",
        "",
        "The 14 archived matched G0 cases were used in their original order (seven conditions in each of two mirrored layouts). All six frozen comparators from the reviewed 0045 baseline implementation were replayed on the recorded base detector output: fixed-left, fixed-right, score-margin left, path-visibility left, conflict-left and conflict-ranked. Base HOLD was preserved. Each policy could request at most one additional view and received that view's archived RGB and prediction only when requested. Decisions were fixed before selecting each case's recorded forced-command control trace. No new physics or detector run was performed.",
        "",
        "The archive contains "
        f"{payload['views_available']['base']} base, {payload['views_available']['left']} left and "
        f"{payload['views_available']['right']} right views. A requested view that was never recorded is reported as unknown with its requested side; no view was substituted and no stop was assumed.",
        "",
        "Checks: "
        f"{payload['checks']['inventory_files_verified']} archived files and the pinned inventory, reviewed results and protocol hashes verified; "
        f"{payload['checks']['original_command_traces_matched']}/{payload['checks']['original_command_traces_checked']} original command traces matched their case's forced-command control byte for byte; "
        f"base decisions matched the original unchanged decision on {payload['checks']['base_decisions_matched_original']}/{EXPECTED_CASES} cases; "
        f"fixed-left matched original fixed-left decisions and control outcomes on {payload['checks']['fixed_left_original_matches']}/{EXPECTED_CASES} cases.",
        "",
        "## Results",
        "",
        "Known counts exclude unknown outcomes. Denominators are shown. Ranges are [observed, observed + unknown] all-case ranges for contact, success and GO separately.",
        "",
        "| Policy | Known/n | Unknown | Target contacts | Successes | GO | HOLD | False stops | Contact given GO | Extra views req/avail/unavail | Contact range | Success range | GO range |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]

    def row(label: str, entry: dict) -> str:
        valid = entry["valid_n"]
        n = entry["n"]
        cgg_den = entry["contact_given_go_den"]
        cgg = "N/A" if cgg_den == 0 else f"{entry['contact_given_go_num']}/{cgg_den} ({entry['contact_given_go_rate']:.3f})"
        ranges = entry["ranges"]
        extra = f"{entry['extra_views_requested']}/{entry['extra_views_available']}/{entry['extra_views_unavailable']}"
        return (
            f"| {label} | {valid}/{n} | {entry['unknown_n']} | "
            f"{entry['contact_count']}/{valid} | {entry['success_count']}/{valid} | "
            f"{entry['go']}/{valid} | {entry['hold']}/{valid} | "
            f"{entry['false_stops']}/{entry['false_stops_den']} | {cgg} | {extra} | "
            f"[{ranges['contact'][0]}, {ranges['contact'][1]}] | "
            f"[{ranges['success'][0]}, {ranges['success'][1]}] | "
            f"[{ranges['go'][0]}, {ranges['go'][1]}] |"
        )

    lines.append(row("Baseline (unchanged)", payload["baseline"]["summary"]))
    labels = {
        "fixed_left": "Fixed-left",
        "fixed_right": "Fixed-right",
        "score_margin_left": "Score-margin left",
        "path_visibility_left": "Path-visibility left",
        "conflict_left": "Conflict-left",
        "conflict_ranked": "Conflict-ranked",
    }
    for policy in POLICIES:
        lines.append(row(labels[policy], payload["summary"][policy]))
    lines.extend([
        "",
        "False-stop denominators count known decisions on the eight clear routes (conditions not starting with on_). HOLD is abstention, not success.",
        "",
        "## Fixed-left control and paired baseline comparison",
        "",
        f"Fixed-left reproduced the original G0 fixed-left decisions and control outcomes on {payload['checks']['fixed_left_original_matches']}/{EXPECTED_CASES} cases.",
        "",
        "Paired comparisons use only each policy's known cases against the baseline (original unchanged base-only decision and control outcome) on those same cases. Unknown cases are excluded from paired counts and shown in the ranges above.",
        "",
        "| Policy | Paired cases | Baseline contacts | Baseline successes | Avoided contacts | Added contacts | Gained successes | Lost successes | Recovered successes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for policy in POLICIES:
        paired = payload["summary"][policy]["paired"]
        lines.append(
            f"| {labels[policy]} | {paired['paired_n']} | {paired['baseline_contacts_on_paired']} | "
            f"{paired['baseline_successes_on_paired']} | {paired['avoided_contacts']} | "
            f"{paired['added_contacts']} | {paired['gained_successes']} | "
            f"{paired['lost_successes']} | {paired['recovered_successes']} |"
        )
    lines.extend([
        "",
        "A HOLD never counts as a successful traversal or recovery; recovered successes require GO, no target or other contact, and final position within 0.002 m of 0.22 m. All findings, including ties and zero effects, are retained; no ranking or significance test is reported.",
        "",
        "## Unknowns and available views",
        "",
    ])
    any_unknown = False
    for policy in POLICIES:
        entry = payload["summary"][policy]
        if entry["unknown_n"] == 0:
            continue
        any_unknown = True
        details = []
        for case in payload["cases"]:
            record = case["policies"][policy]
            if record["outcome_status"] == "unknown":
                details.append(f"{case['case_id']} (requested {record['view_requested']})")
        lines.append(
            f"- {labels[policy]}: {entry['unknown_n']} unknown case(s); requested views: "
            + ", ".join(details)
            + ". Observed counts exclude these unknowns; possible all-case ranges are shown."
        )
    if not any_unknown:
        lines.append("- No unknown outcomes: every requested view was recorded.")
    lines.extend([
        "",
        "## Limitations",
        "",
        "- Two mirrored development layouts, seven conditions and one frozen detector. Cases are matched units; frames, traces and policy rows are not independent trials.",
        "- Replays estimate outcomes under each case's recorded forced-command control traces. They are post hoc analyses of known conditions, not new episodes, held-out results or formal gate evidence.",
        "- Incomplete policies are not ranked against complete observations. No significance tests, superiority, causal attribution or generalization claims are made.",
        "- Conflict-left and conflict-ranked use the Guard conflict trigger; the other comparators are independent public baselines. No timing or latency was measured during this replay.",
        "- No safety guarantee or real-robot claim. Per-case outcomes are in cases.csv; raw policy outputs and reasons are in analysis.json.",
        "",
        "## Provenance",
        "",
        f"- Archive inventory SHA-256: {payload['inputs']['inventory_sha256']} ({payload['inputs']['inventory_file_count']} files).",
        f"- Reviewed G0 results raw SHA-256: {payload['inputs']['results_raw_sha256']}; canonical SHA-256: {payload['inputs']['results_canonical_sha256']}.",
        f"- Replay protocol SHA-256: {payload['inputs']['protocol_sha256']}.",
        f"- Source digests: " + ", ".join(f"{name}={digest}" for name, digest in sorted(payload["inputs"]["source_sha256"].items())) + ".",
        "",
    ])
    return ("\n".join(lines)).encode("utf-8")


def _deterministic_zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(files):
            info = zipfile.ZipInfo(filename=name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.comment = b""
            info.extra = b""
            archive.writestr(info, files[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return buffer.getvalue()


def build_files(replay: dict) -> dict[str, bytes]:
    analysis = replay["analysis"]
    report = _report_md(analysis)
    files = {
        "summary.csv": _summary_csv(analysis),
        "cases.csv": _cases_csv(analysis),
        "analysis.json": json.dumps(
            analysis, allow_nan=False, sort_keys=True, indent=2, ensure_ascii=False
        ).encode("utf-8") + b"\n",
        "report.md": report,
        "protocol.md": replay["protocol_bytes"],
    }
    checksum_lines = [
        f"{_sha256_bytes(files[name])}  {name}" for name in sorted(CONTENT_FILES)
    ]
    files["SHA256SUMS"] = ("\n".join(checksum_lines) + "\n").encode("utf-8")
    files[ZIP_NAME] = _deterministic_zip(
        {name: files[name] for name in (*CONTENT_FILES, "SHA256SUMS")}
    )
    if sum(len(data) for data in files.values()) > OUTPUT_LIMIT_BYTES:
        raise CompareError("output would exceed the 100 MB limit")
    return files


def _output_names(files: dict[str, bytes]) -> list[str]:
    names = sorted(name for name in files if name != ZIP_NAME)
    if ZIP_NAME in files:
        names.append(ZIP_NAME)
    return names


def _write_outputs(files: dict[str, bytes], destination: Path) -> None:
    for name in _output_names(files):
        with (destination / name).open("xb") as handle:
            handle.write(files[name])


def _sanitize(message: str, root: Path) -> str:
    text = str(message)
    for prefix in (str(root), str(root).replace("\\", "/"), str(Path(__file__).resolve().parent)):
        if prefix:
            text = text.replace(prefix, "<root>")
    return text


def _write_failure(destination: Path, message: str) -> None:
    try:
        with (destination / "FAILED.txt").open("xb") as handle:
            handle.write(f"status: FAILED\nreason: {message}\n".encode("utf-8"))
    except OSError:
        pass


def _print_completion(analysis: dict, destination: Path) -> None:
    print(
        f"Completed offline policy replay: {analysis['case_count']} archived cases x "
        f"{len(POLICIES)} policies; 0 new episodes, 0 detector or simulation calls."
    )
    for policy in POLICIES:
        entry = analysis["summary"][policy]
        print(
            f"  {policy}: valid {entry['valid_n']}/{entry['n']}, unknown {entry['unknown_n']}, "
            f"contacts {entry['contact_count']}/{entry['valid_n']}, "
            f"successes {entry['success_count']}/{entry['valid_n']}, "
            f"GO {entry['go']}/{entry['valid_n']}, HOLD {entry['hold']}, "
            f"extra views requested/available/unavailable "
            f"{entry['extra_views_requested']}/{entry['extra_views_available']}/{entry['extra_views_unavailable']}"
        )
    print(f"Output: {destination}")
    print(f"Archive: {destination / ZIP_NAME}")


def main(argv=None, source_root=None, expected=None) -> int:
    parser = argparse.ArgumentParser(
        prog="compare.py",
        description="Replay six frozen policy comparators on archived PRISM-003 G0 observations and publish portable exports.",
    )
    parser.add_argument(
        "--output",
        required=True,
        metavar="DIR",
        help="New output directory (must not already exist).",
    )
    args = parser.parse_args(argv)
    root = Path(source_root).resolve() if source_root is not None else ROOT
    pins = dict(DEFAULT_PINS if expected is None else expected)
    destination = Path(args.output)
    try:
        archive_root = (root / ARCHIVE_REL).resolve()
        frozen_root = (root / RESULTS_REL).resolve().parent
        destination_resolved = destination.resolve()
        if destination_resolved == archive_root or archive_root in destination_resolved.parents:
            print(f"error: output must not be inside the source archive: {ARCHIVE_REL}", file=sys.stderr)
            return 2
        if destination_resolved == frozen_root or frozen_root in destination_resolved.parents:
            print("error: output must not be inside frozen source evidence", file=sys.stderr)
            return 2
        if destination.exists():
            print(f"error: output already exists: {destination}; choose a new directory", file=sys.stderr)
            return 2
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            destination.mkdir(exist_ok=False)
        except FileExistsError:
            print(f"error: output already exists: {destination}; choose a new directory", file=sys.stderr)
            return 2
    except OSError as exc:
        print(f"error: cannot create output directory: {exc}", file=sys.stderr)
        return 2
    try:
        replay = run_replay(root, pins, progress=print)
        files = build_files(replay)
        _write_outputs(files, destination)
    except Exception as exc:
        message = _sanitize(str(exc) if isinstance(exc, CompareError) else f"{type(exc).__name__}: {exc}", root)
        _write_failure(destination, message)
        print(f"error: {message}", file=sys.stderr)
        print(f"incomplete output: {destination}", file=sys.stderr)
        return 2
    _print_completion(replay["analysis"], destination)
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        raise SystemExit(_worker_main(sys.argv[1:]))
    raise SystemExit(main())
