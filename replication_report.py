"""PRISM-TASK-0067: independent offline M2 paired replication exporter.

Reads a completed local M2 run root (replication.json plus acquisition D2 evidence),
verifies it against the frozen original D2 run and writes a new portable results directory.
No driver, simulator, detector, network, logs or archives are imported.
Standard library plus unchanged challenge_report/study_report helpers only.
"""

from __future__ import annotations

import csv
import html
import io
import json
from pathlib import Path

import challenge_report
import study_report

__all__ = ("ReplicationReportError", "build")

ROOT = Path(__file__).resolve().parent
ORIGINAL_REL = "artifacts/PRISM-D2-01"
M2_SCHEMA = "prism-m2-v1"
M2_MODEL = "fasterrcnn"
M2_PROTOCOL_REL = "docs/PRISM-003_M2.md"
D2_PROTOCOL_REL = "docs/PRISM-003_D2.md"
ORIGINAL_STUDY_SHA256 = "ffc0f53effdedb180bac6a68770b85bac99f81b5929ac30917fa716f11aea90d"
ORIGINAL_FRAMES_SHA256 = "b815f4ee6912554888845695829fa85d367b0e9118152c67045bcf70e7220451"
D2_PROTOCOL_SHA256 = "06e2620e5d9ba366e9cc93ada39e02b3c3efcece3b89efba2f8eec2d12a1ee14"
SSDLITE_WEIGHTS_SHA256 = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
FASTERRCNN_WEIGHTS_SHA256 = "907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5"
REQUIRED_M2_SOURCES = (
    "run_replication.py",
    "src/prism/model_screen.py",
    "src/prism/_model_screen_worker.py",
)
MODEL_IDS = ("ssdlite", "fasterrcnn")
MODEL_LABELS = {
    "ssdlite": "SSDLite (original D2-01)",
    "fasterrcnn": "Faster R-CNN (M2)",
}
MODELS = tuple((model, MODEL_LABELS[model]) for model in MODEL_IDS)
POLICIES = challenge_report.POLICIES
VIEWS = ("base", "left", "right")
NAMED_CASES = challenge_report.NAMED_CASES
ZIP_NAME = "PRISM-M2.zip"

CONTENT_FILES = (
    "cases.csv",
    "d2_protocol.md",
    "index.html",
    "paired.csv",
    "protocol.md",
    "replication.json",
    "report.md",
    "summary.csv",
)

SUMMARY_COLUMNS = ("model",) + challenge_report.SUMMARY_COLUMNS
CASE_COLUMNS = ("model",) + challenge_report.CASE_COLUMNS
_PAIRED_REST = challenge_report.PAIRED_COLUMNS[5:]
PAIRED_COLUMNS = (
    "comparison", "model", "policy", "contrast", "role",
    "a_model", "b_model", "a_policy", "b_policy", "n",
    "go_a", "go_b", "go_delta", "hold_a", "hold_b",
    "contact_given_go_a", "contact_given_go_b",
    *_PAIRED_REST,
    "decision_go_to_hold_cases", "decision_hold_to_go_cases",
    "false_stops_a", "false_stops_b", "false_stops_den", "false_stops_delta",
    "false_stop_discordant", "false_stop_discordant_cases",
    "false_stops_added", "false_stops_added_cases",
    "false_stops_removed", "false_stops_removed_cases",
    "extra_requests_a", "extra_requests_b", "extra_requests_delta",
    "extra_requests_added", "extra_requests_added_cases",
    "extra_requests_removed", "extra_requests_removed_cases",
    "improved_cases", "worsened_cases", "mixed_cases",
)


class ReplicationReportError(challenge_report.ChallengeReportError):
    """An M2 validation, provenance, destination or export error."""


def _fail(message: str) -> ReplicationReportError:
    return ReplicationReportError(message)


def _read_regular(path: Path, root: Path, label: str) -> bytes:
    try:
        regular = study_report._require_regular(path, root, label)
        return regular.read_bytes()
    except study_report.StudyReportError as exc:
        if isinstance(exc, ReplicationReportError):
            raise
        raise ReplicationReportError(str(exc)) from exc
    except OSError as exc:
        raise _fail(f"cannot read {label}: {exc}") from exc


def _load_d2(run: Path, root: Path, label: str):
    try:
        return challenge_report._load(Path(run), root)
    except challenge_report.ChallengeReportError as exc:
        raise _fail(f"{label}: {exc}") from exc


def _validate_m2_sources(sources: object, root: Path) -> None:
    if not isinstance(sources, dict) or not sources:
        raise _fail("sources must be a non-empty object")
    for required in REQUIRED_M2_SOURCES:
        if required not in sources:
            raise _fail(f"sources must include {required}")
    root_resolved = root.resolve()
    for key, digest in sources.items():
        rel = study_report._validate_source_path(key)
        study_report._check_hex(digest, f"source hash for {rel}")
        path = (root / rel).resolve()
        if not path.is_relative_to(root_resolved) or not path.is_file():
            raise _fail(f"source file missing: {rel}")
        if study_report._sha256(path.read_bytes()) != digest:
            raise _fail(f"source digest mismatch: {rel}")


def _validate_m2_metadata(run_path: Path, root: Path):
    meta_bytes = _read_regular(run_path / "replication.json", run_path, "replication.json")
    try:
        meta = study_report._strict_json(meta_bytes, "replication.json")
        if not isinstance(meta, dict):
            raise _fail("replication.json must be an object")
        study_report._scan_no_absolute_paths(meta, "replication.json")
    except study_report.StudyReportError as exc:
        if isinstance(exc, ReplicationReportError):
            raise
        raise ReplicationReportError(str(exc)) from exc
    if meta.get("schema") != M2_SCHEMA:
        raise _fail(f"unsupported replication schema: {meta.get('schema')!r}")
    if meta.get("model") != M2_MODEL:
        raise _fail(f"replication model must be {M2_MODEL!r}")
    try:
        weights = study_report._check_hex(meta.get("weights_sha256"), "weights_sha256")
        protocol_hash = study_report._check_hex(meta.get("protocol_sha256"), "protocol_sha256")
    except study_report.StudyReportError as exc:
        raise ReplicationReportError(str(exc)) from exc
    if weights != FASTERRCNN_WEIGHTS_SHA256:
        raise _fail("replication weights_sha256 does not match pinned Faster R-CNN weights")
    protocol_bytes = _read_regular(root / M2_PROTOCOL_REL, root, M2_PROTOCOL_REL)
    if protocol_hash != study_report._sha256(protocol_bytes):
        raise _fail(f"protocol_sha256 does not match {M2_PROTOCOL_REL}")
    _validate_m2_sources(meta.get("sources"), root)
    return meta, meta_bytes, protocol_bytes


def _validate_detector_output(out_path: Path, root: Path, label: str, frame: bytes, expected_weights: str) -> None:
    out_bytes = _read_regular(out_path, root, f"{label}.out")
    try:
        parsed = study_report._strict_json(out_bytes, f"{label}.out")
    except study_report.StudyReportError as exc:
        raise ReplicationReportError(str(exc)) from exc
    if not isinstance(parsed, dict):
        raise _fail(f"detector output must be one JSON object: {label}")
    if parsed.get("schema") != "prism-detector-result-v1":
        raise _fail(f"detector output schema mismatch: {label}")
    provenance = parsed.get("provenance")
    if not isinstance(provenance, dict):
        raise _fail(f"detector provenance missing: {label}")
    try:
        weights = study_report._check_hex(
            provenance.get("weights_sha256"), f"detector weights_sha256 in {label}"
        )
        pixel_hash = study_report._check_hex(
            parsed.get("pixel_sha256"), f"detector pixel_sha256 in {label}"
        )
    except study_report.StudyReportError as exc:
        raise ReplicationReportError(str(exc)) from exc
    if weights != expected_weights:
        raise _fail(f"detector model weights mismatch in {label}")
    pixels = frame[len(study_report.FRAME_HEADER):]
    if pixel_hash != study_report._sha256(pixels):
        raise _fail(f"detector pixel digest does not match frame in {label}")


def _collect_frames(run_path: Path, expected_weights: str, label: str) -> dict:
    frames = {}
    for index in range(NAMED_CASES):
        case_dir = run_path / "raw" / f"{index:02d}"
        for view in VIEWS:
            frame_label = f"{label} frame {index:02d} {view}"
            frame = _read_regular(case_dir / f"{view}.bin", run_path, frame_label)
            if len(frame) != study_report.FRAME_BYTES or not frame.startswith(study_report.FRAME_HEADER):
                raise _fail(f"unexpected frame format: {frame_label}")
            _validate_detector_output(
                case_dir / f"{view}.out", run_path,
                f"{label} detector output {index:02d} {view}", frame, expected_weights,
            )
            frames[(index, view)] = frame
    return frames


def _validate_sources_and_evidence(run_path: Path, root: Path):
    if not run_path.exists() or not run_path.is_dir():
        raise _fail("M2 run directory does not exist")
    failed = run_path / "FAILED.txt"
    if failed.exists() or failed.is_symlink():
        raise _fail("M2 run is marked failed by FAILED.txt")
    meta, meta_bytes, m2_protocol = _validate_m2_metadata(run_path, root)
    original = root / ORIGINAL_REL
    acquisition = run_path / "acquisition"
    orig_study, orig_study_bytes, orig_protocol, orig_records = _load_d2(
        original, root, "original D2"
    )
    new_study, new_study_bytes, new_protocol, new_records = _load_d2(
        acquisition, root, "M2 acquisition"
    )
    if study_report._sha256(orig_study_bytes) != ORIGINAL_STUDY_SHA256:
        raise _fail("original D2 study.json digest does not match the frozen pin")
    if study_report._sha256(orig_protocol) != D2_PROTOCOL_SHA256:
        raise _fail("D2 protocol digest does not match the frozen pin")
    if study_report._sha256(new_protocol) != D2_PROTOCOL_SHA256:
        raise _fail("M2 acquisition D2 protocol digest does not match the frozen pin")
    orig_frames = _collect_frames(original, SSDLITE_WEIGHTS_SHA256, "original D2")
    new_frames = _collect_frames(acquisition, FASTERRCNN_WEIGHTS_SHA256, "M2 acquisition")
    ordered = [(index, view) for index in range(NAMED_CASES) for view in VIEWS]
    orig_joined = b"".join(orig_frames[key] for key in ordered)
    if study_report._sha256(orig_joined) != ORIGINAL_FRAMES_SHA256:
        raise _fail("original D2 concatenated raw frame digest does not match the frozen pin")
    for index, view in ordered:
        if new_frames[(index, view)] != orig_frames[(index, view)]:
            raise _fail(f"RGB frame differs from original D2 at case {index:02d} {view}")
    new_joined = b"".join(new_frames[key] for key in ordered)
    if study_report._sha256(new_joined) != ORIGINAL_FRAMES_SHA256:
        raise _fail("M2 acquisition concatenated raw frame digest does not match original D2")
    orig_summary, orig_contrasts, orig_by_index = challenge_report._summaries(orig_records)
    new_summary, new_contrasts, new_by_index = challenge_report._summaries(new_records)
    return {
        "meta": meta,
        "meta_bytes": meta_bytes,
        "m2_protocol": m2_protocol,
        "orig_study": orig_study,
        "new_study": new_study,
        "orig_protocol": orig_protocol,
        "orig_records": orig_records,
        "new_records": new_records,
        "orig_summary": orig_summary,
        "new_summary": new_summary,
        "orig_contrasts": orig_contrasts,
        "new_contrasts": new_contrasts,
        "orig_by_index": orig_by_index,
        "new_by_index": new_by_index,
    }


def _cgg(entry: dict) -> str:
    if entry["contact_given_go_den"] == 0:
        return "N/A"
    return f"{entry['contact_given_go_num']}/{entry['contact_given_go_den']}"


def _auxiliary(a_rows: list[dict], b_rows: list[dict]) -> dict:
    pairs = list(zip(a_rows, b_rows))

    def ids(predicate):
        return [challenge_report._case_id(a) for a, b in pairs if predicate(a, b)]

    improved = ids(lambda a, b: (
        (b["target_contact"] and not a["target_contact"])
        or (b["other_contact"] and not a["other_contact"])
        or (a["success"] and not b["success"])
        or (b["false_stop"] and not a["false_stop"])
        or (b["extra_request"] and not a["extra_request"])
    ))
    worsened = ids(lambda a, b: (
        (a["target_contact"] and not b["target_contact"])
        or (a["other_contact"] and not b["other_contact"])
        or (b["success"] and not a["success"])
        or (a["false_stop"] and not b["false_stop"])
        or (a["extra_request"] and not b["extra_request"])
    ))
    improved_set = set(improved)
    return {
        "go_to_hold_cases": ids(lambda a, b: b["decision"] == "GO" and a["decision"] == "HOLD"),
        "hold_to_go_cases": ids(lambda a, b: b["decision"] == "HOLD" and a["decision"] == "GO"),
        "false_stop_discordant_cases": ids(lambda a, b: a["false_stop"] != b["false_stop"]),
        "false_stops_added_cases": ids(lambda a, b: a["false_stop"] and not b["false_stop"]),
        "false_stops_removed_cases": ids(lambda a, b: b["false_stop"] and not a["false_stop"]),
        "improved_cases": improved,
        "worsened_cases": worsened,
        "mixed_cases": [cid for cid in improved if cid in set(worsened)],
    }


def _within_record(model: str, contrast: dict, summary: dict, by_index: dict) -> dict:
    a_policy, b_policy = contrast["a_policy"], contrast["b_policy"]
    a_rows = [by_index[(index, a_policy)] for index in range(NAMED_CASES)]
    b_rows = [by_index[(index, b_policy)] for index in range(NAMED_CASES)]
    aux = _auxiliary(a_rows, b_rows)
    sa, sb = summary[a_policy], summary[b_policy]
    record = {column: contrast[column] for column in _PAIRED_REST}
    record.update(
        comparison="within_model",
        model=model,
        policy="",
        contrast=contrast["contrast"],
        role=contrast["role"],
        a_model=model,
        b_model=model,
        a_policy=a_policy,
        b_policy=b_policy,
        n=contrast["n"],
        go_a=sa["go"],
        go_b=sb["go"],
        go_delta=sa["go"] - sb["go"],
        hold_a=sa["hold"],
        hold_b=sb["hold"],
        contact_given_go_a=_cgg(sa),
        contact_given_go_b=_cgg(sb),
        decision_go_to_hold_cases=aux["go_to_hold_cases"],
        decision_hold_to_go_cases=aux["hold_to_go_cases"],
        false_stops_a=sa["false_stops"],
        false_stops_b=sb["false_stops"],
        false_stops_den=sa["false_stops_den"],
        false_stops_delta=sa["false_stops"] - sb["false_stops"],
        false_stop_discordant=len(aux["false_stop_discordant_cases"]),
        false_stop_discordant_cases=aux["false_stop_discordant_cases"],
        false_stops_added=len(aux["false_stops_added_cases"]),
        false_stops_added_cases=aux["false_stops_added_cases"],
        false_stops_removed=len(aux["false_stops_removed_cases"]),
        false_stops_removed_cases=aux["false_stops_removed_cases"],
        extra_requests_a=sa["extra_requests"],
        extra_requests_b=sb["extra_requests"],
        extra_requests_delta=sa["extra_requests"] - sb["extra_requests"],
        extra_requests_added=contrast["requests_added"],
        extra_requests_added_cases=contrast["request_added_cases"],
        extra_requests_removed=contrast["requests_saved"],
        extra_requests_removed_cases=contrast["request_saved_cases"],
        improved_cases=aux["improved_cases"],
        worsened_cases=aux["worsened_cases"],
        mixed_cases=aux["mixed_cases"],
    )
    return record


def _cross_record(policy: str, orig_by_index: dict, new_by_index: dict,
                  orig_summary: dict, new_summary: dict) -> dict:
    a_rows = [new_by_index[(index, policy)] for index in range(NAMED_CASES)]
    b_rows = [orig_by_index[(index, policy)] for index in range(NAMED_CASES)]
    pairs = list(zip(a_rows, b_rows))

    def ids(predicate):
        return [challenge_report._case_id(a) for a, b in pairs if predicate(a, b)]

    request_saved_cases = ids(lambda a, b: b["view"] is not None and a["view"] is None)
    request_added_cases = ids(lambda a, b: a["view"] is not None and b["view"] is None)
    request_side_cases = ids(lambda a, b: a["view"] != b["view"])
    decision_cases = ids(lambda a, b: a["decision"] != b["decision"])
    target_discordant = ids(lambda a, b: a["target_contact"] != b["target_contact"])
    contacts_added = ids(lambda a, b: a["target_contact"] and not b["target_contact"])
    contacts_avoided = ids(lambda a, b: b["target_contact"] and not a["target_contact"])
    other_discordant = ids(lambda a, b: a["other_contact"] != b["other_contact"])
    other_added = ids(lambda a, b: a["other_contact"] and not b["other_contact"])
    other_avoided = ids(lambda a, b: b["other_contact"] and not a["other_contact"])
    successes_gained = ids(lambda a, b: a["success"] and not b["success"])
    successes_lost = ids(lambda a, b: b["success"] and not a["success"])
    discordant = ids(lambda a, b: (
        a["view"] != b["view"]
        or a["decision"] != b["decision"]
        or a["target_contact"] != b["target_contact"]
        or a["other_contact"] != b["other_contact"]
        or a["success"] != b["success"]
    ))
    discordant_clusters = []
    for a, b in pairs:
        if (
            a["view"] != b["view"] or a["decision"] != b["decision"]
            or a["target_contact"] != b["target_contact"]
            or a["other_contact"] != b["other_contact"] or a["success"] != b["success"]
        ):
            label = challenge_report._cluster_label(a)
            if label not in discordant_clusters:
                discordant_clusters.append(label)
    aux = _auxiliary(a_rows, b_rows)
    sa, sb = new_summary[policy], orig_summary[policy]
    avoided_hold = sum(
        1 for a, b in pairs
        if b["target_contact"] and not a["target_contact"] and a["decision"] == "HOLD"
    )
    avoided_recovered = sum(
        1 for a, b in pairs
        if b["target_contact"] and not a["target_contact"]
        and a["decision"] == "GO" and a["success"]
    )
    requests_a = sum(1 for row in a_rows if row["view"] is not None)
    requests_b = sum(1 for row in b_rows if row["view"] is not None)
    both = sum(1 for a, b in pairs if a["view"] is not None and b["view"] is not None)
    neither = sum(1 for a, b in pairs if a["view"] is None and b["view"] is None)
    same_side = sum(
        1 for a, b in pairs
        if a["view"] is not None and b["view"] is not None and a["view"] == b["view"]
    )
    diff_side = sum(
        1 for a, b in pairs
        if a["view"] is not None and b["view"] is not None and a["view"] != b["view"]
    )
    contacts_a = sum(1 for row in a_rows if row["target_contact"])
    contacts_b = sum(1 for row in b_rows if row["target_contact"])
    other_a = sum(1 for row in a_rows if row["other_contact"])
    other_b = sum(1 for row in b_rows if row["other_contact"])
    successes_a = sum(1 for row in a_rows if row["success"])
    successes_b = sum(1 for row in b_rows if row["success"])
    record = {
        "comparison": "between_models",
        "model": "fasterrcnn_vs_ssdlite",
        "policy": policy,
        "contrast": "detector_comparison",
        "role": "Detector-run comparison (Faster R-CNN vs SSDLite, same policy)",
        "a_model": "fasterrcnn",
        "b_model": "ssdlite",
        "a_policy": policy,
        "b_policy": policy,
        "n": NAMED_CASES,
        "go_a": sa["go"], "go_b": sb["go"], "go_delta": sa["go"] - sb["go"],
        "hold_a": sa["hold"], "hold_b": sb["hold"],
        "contact_given_go_a": _cgg(sa), "contact_given_go_b": _cgg(sb),
        "requests_a": requests_a, "requests_b": requests_b,
        "requests_both": both, "requests_neither": neither,
        "requests_a_only": len(request_added_cases), "requests_b_only": len(request_saved_cases),
        "requests_both_same_side": same_side, "requests_both_different_side": diff_side,
        "requests_saved": len(request_saved_cases), "requests_added": len(request_added_cases),
        "requests_delta": requests_a - requests_b,
        "request_saved_cases": request_saved_cases,
        "request_added_cases": request_added_cases,
        "request_side_discordant_cases": request_side_cases,
        "decision_discordant": len(decision_cases),
        "decision_discordant_cases": decision_cases,
        "target_contacts_a": contacts_a, "target_contacts_b": contacts_b,
        "target_contacts_delta": contacts_a - contacts_b,
        "target_contact_discordant": len(target_discordant),
        "target_contact_discordant_cases": target_discordant,
        "contacts_added": len(contacts_added), "contacts_added_cases": contacts_added,
        "contacts_avoided": len(contacts_avoided), "contacts_avoided_cases": contacts_avoided,
        "contacts_avoided_by_abstention": avoided_hold,
        "contacts_avoided_by_go_success": avoided_recovered,
        "contacts_avoided_other": len(contacts_avoided) - avoided_hold - avoided_recovered,
        "other_contacts_a": other_a, "other_contacts_b": other_b,
        "other_contacts_added": len(other_added), "other_contacts_added_cases": other_added,
        "other_contacts_avoided": len(other_avoided), "other_contacts_avoided_cases": other_avoided,
        "other_contact_discordant": len(other_discordant),
        "other_contact_discordant_cases": other_discordant,
        "successes_a": successes_a, "successes_b": successes_b,
        "successes_delta": successes_a - successes_b,
        "successes_gained": len(successes_gained), "successes_gained_cases": successes_gained,
        "successes_lost": len(successes_lost), "successes_lost_cases": successes_lost,
        "discordant_cases": discordant,
        "discordant_clusters": discordant_clusters,
        "tie": not discordant,
        "criterion_no_added_target_contacts": None,
        "criterion_no_lost_successes": None,
        "criterion_no_added_other_contacts": None,
        "criterion_no_request_increase": None,
        "criterion_aggregate_improvement": None,
        "criterion_met": None,
        "criterion_status": None,
        "failed_conditions": None,
        "physical_outcomes_improved": None,
        "physical_outcomes_worsened": None,
        "fewer_requests_only": None,
        "decision_go_to_hold_cases": aux["go_to_hold_cases"],
        "decision_hold_to_go_cases": aux["hold_to_go_cases"],
        "false_stops_a": sa["false_stops"], "false_stops_b": sb["false_stops"],
        "false_stops_den": sa["false_stops_den"],
        "false_stops_delta": sa["false_stops"] - sb["false_stops"],
        "false_stop_discordant": len(aux["false_stop_discordant_cases"]),
        "false_stop_discordant_cases": aux["false_stop_discordant_cases"],
        "false_stops_added": len(aux["false_stops_added_cases"]),
        "false_stops_added_cases": aux["false_stops_added_cases"],
        "false_stops_removed": len(aux["false_stops_removed_cases"]),
        "false_stops_removed_cases": aux["false_stops_removed_cases"],
        "extra_requests_a": sa["extra_requests"], "extra_requests_b": sb["extra_requests"],
        "extra_requests_delta": sa["extra_requests"] - sb["extra_requests"],
        "extra_requests_added": len(request_added_cases),
        "extra_requests_added_cases": request_added_cases,
        "extra_requests_removed": len(request_saved_cases),
        "extra_requests_removed_cases": request_saved_cases,
        "improved_cases": aux["improved_cases"],
        "worsened_cases": aux["worsened_cases"],
        "mixed_cases": aux["mixed_cases"],
    }
    return record


def _replication_outcomes(orig_contrasts: list[dict], new_contrasts: list[dict]) -> dict:
    orig_primary, orig_full = orig_contrasts[0], orig_contrasts[1]
    new_primary, new_full = new_contrasts[0], new_contrasts[1]

    def primary_property(contrast):
        reduction = contrast["requests_a"] < contrast["requests_b"]
        commands_identical = contrast["decision_discordant"] == 0
        contacts_identical = (
            contrast["target_contact_discordant"] == 0
            and contrast["other_contact_discordant"] == 0
        )
        successes_identical = (
            contrast["successes_gained"] == 0 and contrast["successes_lost"] == 0
        )
        return {
            "reduction": reduction,
            "commands_identical": commands_identical,
            "contacts_identical": contacts_identical,
            "successes_identical": successes_identical,
            "holds": reduction and commands_identical and contacts_identical and successes_identical,
            "requests_a": contrast["requests_a"],
            "requests_b": contrast["requests_b"],
            "requests_both": contrast["requests_both"],
            "requests_neither": contrast["requests_neither"],
            "requests_a_only": contrast["requests_a_only"],
            "requests_b_only": contrast["requests_b_only"],
            "requests_saved": contrast["requests_saved"],
            "requests_added": contrast["requests_added"],
            "request_saved_cases": contrast["request_saved_cases"],
            "request_added_cases": contrast["request_added_cases"],
            "decision_discordant_cases": contrast["decision_discordant_cases"],
            "target_contact_discordant_cases": contrast["target_contact_discordant_cases"],
            "other_contact_discordant_cases": contrast["other_contact_discordant_cases"],
            "successes_gained_cases": contrast["successes_gained_cases"],
            "successes_lost_cases": contrast["successes_lost_cases"],
            "successes_gained": contrast["successes_gained"],
            "successes_lost": contrast["successes_lost"],
            "target_contacts_added": contrast["contacts_added"],
            "target_contacts_avoided": contrast["contacts_avoided"],
            "other_contacts_added": contrast["other_contacts_added"],
            "other_contacts_avoided": contrast["other_contacts_avoided"],
        }

    def secondary_property(contrast):
        return {
            "loses_successes": contrast["successes_lost"] > 0,
            "successes_lost": contrast["successes_lost"],
            "successes_lost_cases": contrast["successes_lost_cases"],
            "successes_gained": contrast["successes_gained"],
            "successes_gained_cases": contrast["successes_gained_cases"],
        }

    orig_primary_prop = primary_property(orig_primary)
    new_primary_prop = primary_property(new_primary)
    orig_secondary_prop = secondary_property(orig_full)
    new_secondary_prop = secondary_property(new_full)
    return {
        "original_primary": orig_primary_prop,
        "new_primary": new_primary_prop,
        "primary_replicated": (
            orig_primary_prop["holds"] and new_primary_prop["holds"]
        ),
        "original_secondary": orig_secondary_prop,
        "new_secondary": new_secondary_prop,
        "secondary_replicated": (
            orig_secondary_prop["loses_successes"] and new_secondary_prop["loses_successes"]
        ),
    }


def _primary_failures(prop: dict) -> list[str]:
    reasons = []
    if not prop["reduction"]:
        reasons.append(
            f"no total request reduction ({prop['requests_a']} vs {prop['requests_b']})"
        )
    if not prop["commands_identical"]:
        reasons.append(
            "decision-discordant cases: " + challenge_report._ids_text(prop["decision_discordant_cases"])
        )
    if not prop["contacts_identical"]:
        reasons.append(
            "target-contact discordant cases: "
            + challenge_report._ids_text(prop["target_contact_discordant_cases"])
            + "; other-contact discordant cases: "
            + challenge_report._ids_text(prop["other_contact_discordant_cases"])
        )
    if not prop["successes_identical"]:
        reasons.append(
            "success-gained cases: "
            + challenge_report._ids_text(prop["successes_gained_cases"])
            + "; success-lost cases: "
            + challenge_report._ids_text(prop["successes_lost_cases"])
        )
    return reasons


def _primary_finding_text(outcomes: dict, model_name: str) -> tuple[str, str]:
    status = "Replicated" if outcomes["primary_replicated"] else "Not replicated"
    orig = outcomes["original_primary"]
    new = outcomes["new_primary"]
    parts = [
        f"{status}.",
        "SSDLite (original): "
        f"requests {orig['requests_a']} vs {orig['requests_b']} "
        f"(both {orig['requests_both']}, neither {orig['requests_neither']}, "
        f"conflict only {orig['requests_a_only']}, path only {orig['requests_b_only']}; "
        f"saved {orig['requests_saved']}, added {orig['requests_added']}); "
        f"decision discordant {len(orig['decision_discordant_cases'])} "
        f"({challenge_report._ids_text(orig['decision_discordant_cases'])}); "
        f"target-contact discordant {len(orig['target_contact_discordant_cases'])}; "
        f"success gained/lost {orig['successes_gained']}/{orig['successes_lost']}.",
        "Faster R-CNN (M2): "
        f"requests {new['requests_a']} vs {new['requests_b']} "
        f"(both {new['requests_both']}, neither {new['requests_neither']}, "
        f"conflict only {new['requests_a_only']}, path only {new['requests_b_only']}; "
        f"saved {new['requests_saved']}, added {new['requests_added']}); "
        f"saved cases: {challenge_report._ids_text(new['request_saved_cases'])}; "
        f"added cases: {challenge_report._ids_text(new['request_added_cases'])}; "
        f"decision discordant {len(new['decision_discordant_cases'])} "
        f"({challenge_report._ids_text(new['decision_discordant_cases'])}); "
        f"target-contact discordant {len(new['target_contact_discordant_cases'])} "
        f"({challenge_report._ids_text(new['target_contact_discordant_cases'])}); "
        f"other-contact discordant {len(new['other_contact_discordant_cases'])} "
        f"({challenge_report._ids_text(new['other_contact_discordant_cases'])}); "
        f"success gained/lost {new['successes_gained']}/{new['successes_lost']} "
        f"({challenge_report._ids_text(new['successes_gained_cases'])} / "
        f"{challenge_report._ids_text(new['successes_lost_cases'])}).",
    ]
    if not outcomes["primary_replicated"]:
        reasons = []
        if not orig["holds"]:
            reasons.append("original D2 did not satisfy the primary property")
        if not new["holds"]:
            reasons.append("Faster R-CNN failed checks: " + "; ".join(_primary_failures(new)))
        parts.append("Reasons: " + "; ".join(reasons) + ".")
    return status, " ".join(parts)


def _secondary_finding_text(outcomes: dict) -> tuple[str, str]:
    status = "Replicated" if outcomes["secondary_replicated"] else "Not replicated"
    orig = outcomes["original_secondary"]
    new = outcomes["new_secondary"]
    parts = [
        f"{status}.",
        "SSDLite (original): successes lost "
        f"{orig['successes_lost']} ({challenge_report._ids_text(orig['successes_lost_cases'])}), "
        f"gained {orig['successes_gained']} ({challenge_report._ids_text(orig['successes_gained_cases'])}).",
        "Faster R-CNN (M2): successes lost "
        f"{new['successes_lost']} ({challenge_report._ids_text(new['successes_lost_cases'])}), "
        f"gained {new['successes_gained']} ({challenge_report._ids_text(new['successes_gained_cases'])}).",
    ]
    if not outcomes["secondary_replicated"]:
        if not orig["loses_successes"]:
            parts.append("Reason: original D2 full Guard did not lose successes.")
        if not new["loses_successes"]:
            parts.append("Reason: Faster R-CNN full Guard lost no successful traversals.")
    return status, " ".join(parts)


def _cross_lede(row: dict) -> str:
    label = challenge_report.LABELS[row["policy"]]
    return (
        f"{label}. SSDLite original -> Faster R-CNN M2: GO {row['go_b']} -> {row['go_a']}/24; "
        f"target contacts {row['target_contacts_b']} -> {row['target_contacts_a']}; "
        f"successes {row['successes_b']} -> {row['successes_a']}; "
        f"other contacts {row['other_contacts_b']} -> {row['other_contacts_a']}; "
        f"false stops {row['false_stops_b']}/{row['false_stops_den']} -> "
        f"{row['false_stops_a']}/{row['false_stops_den']}; "
        f"extra requests {row['extra_requests_b']} -> {row['extra_requests_a']}; "
        f"contact given GO {row['contact_given_go_b']} -> {row['contact_given_go_a']}; "
        f"discordant cases {len(row['discordant_cases'])}; tie {'yes' if row['tie'] else 'no'}."
    )


def _cross_facts(row: dict) -> list[str]:
    ids = challenge_report._ids_text
    clusters = challenge_report._clusters_text
    return [
        f"GO: SSDLite {row['go_b']}/24 -> Faster R-CNN {row['go_a']}/24 "
        f"(delta {row['go_delta']:+d}); HOLD {row['hold_b']}/24 -> {row['hold_a']}/24. "
        f"Contact given GO: SSDLite {row['contact_given_go_b']} -> Faster R-CNN "
        f"{row['contact_given_go_a']}.",
        f"Commands (GO/HOLD) discordant: {row['decision_discordant']} "
        f"({ids(row['decision_discordant_cases'])}); GO -> HOLD: "
        f"{len(row['decision_go_to_hold_cases'])} ({ids(row['decision_go_to_hold_cases'])}); "
        f"HOLD -> GO: {len(row['decision_hold_to_go_cases'])} "
        f"({ids(row['decision_hold_to_go_cases'])}).",
        f"Paired logical requests: SSDLite original {row['requests_b']}/24, Faster R-CNN "
        f"{row['requests_a']}/24; both {row['requests_both']}, neither {row['requests_neither']}, "
        f"Faster only {row['requests_a_only']}, SSDLite only {row['requests_b_only']}; "
        f"both same side {row['requests_both_same_side']}, different side "
        f"{row['requests_both_different_side']}. Requests saved/removed by Faster: "
        f"{row['requests_saved']} ({ids(row['request_saved_cases'])}); requests added by Faster: "
        f"{row['requests_added']} ({ids(row['request_added_cases'])}); view discordant cases: "
        f"{len(row['request_side_discordant_cases'])} ({ids(row['request_side_discordant_cases'])}).",
        f"Target contacts: SSDLite {row['target_contacts_b']}/24 -> Faster R-CNN "
        f"{row['target_contacts_a']}/24; added/worsened by Faster: {row['contacts_added']} "
        f"({ids(row['contacts_added_cases'])}); avoided/improved by Faster: "
        f"{row['contacts_avoided']} ({ids(row['contacts_avoided_cases'])}); discordant: "
        f"{row['target_contact_discordant']} ({ids(row['target_contact_discordant_cases'])}). "
        f"Avoided split: HOLD abstention {row['contacts_avoided_by_abstention']}, GO success "
        f"{row['contacts_avoided_by_go_success']}, other {row['contacts_avoided_other']}.",
        f"Other contacts: SSDLite {row['other_contacts_b']}/24 -> Faster R-CNN "
        f"{row['other_contacts_a']}/24; added/worsened {row['other_contacts_added']} "
        f"({ids(row['other_contacts_added_cases'])}); avoided/improved "
        f"{row['other_contacts_avoided']} ({ids(row['other_contacts_avoided_cases'])}); "
        f"discordant {row['other_contact_discordant']} "
        f"({ids(row['other_contact_discordant_cases'])}).",
        f"Successes: SSDLite {row['successes_b']}/24 -> Faster R-CNN {row['successes_a']}/24; "
        f"gained/improved by Faster: {row['successes_gained']} "
        f"({ids(row['successes_gained_cases'])}); lost/worsened by Faster: "
        f"{row['successes_lost']} ({ids(row['successes_lost_cases'])}).",
        f"False stops on {row['false_stops_den']} off-route/absent cases: SSDLite "
        f"{row['false_stops_b']}/{row['false_stops_den']} -> Faster R-CNN "
        f"{row['false_stops_a']}/{row['false_stops_den']}; added/worsened by Faster: "
        f"{row['false_stops_added']} ({ids(row['false_stops_added_cases'])}); "
        f"removed/improved by Faster: {row['false_stops_removed']} "
        f"({ids(row['false_stops_removed_cases'])}); discordant: {row['false_stop_discordant']} "
        f"({ids(row['false_stop_discordant_cases'])}).",
        f"Extra requests: SSDLite {row['extra_requests_b']}/24 -> Faster R-CNN "
        f"{row['extra_requests_a']}/24; added by Faster: {row['extra_requests_added']} "
        f"({ids(row['extra_requests_added_cases'])}); removed by Faster: "
        f"{row['extra_requests_removed']} ({ids(row['extra_requests_removed_cases'])}).",
        f"Improved cases (target/other contact avoided, success gained, false stop or extra "
        f"request removed): {len(row['improved_cases'])} ({ids(row['improved_cases'])}). "
        f"Worsened cases (target/other contact added, success lost, false stop or extra "
        f"request added): {len(row['worsened_cases'])} ({ids(row['worsened_cases'])}). "
        f"Mixed cases in both: {len(row['mixed_cases'])} ({ids(row['mixed_cases'])}).",
        f"Discordant cases (request side, decision, contacts or success): "
        f"{len(row['discordant_cases'])} ({ids(row['discordant_cases'])}). "
        f"Placement clusters touched: {clusters(row['discordant_clusters'])}. Tie: "
        f"{'yes' if row['tie'] else 'no'}.",
    ]


def _summary_csv(summary_by_model: dict) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(SUMMARY_COLUMNS)
    for model in MODEL_IDS:
        summary = summary_by_model[model]
        for policy in POLICIES:
            entry = summary[policy]
            n = entry["n"]
            writer.writerow((
                model, policy, n,
                entry["go"], study_report._rate(entry["go"], n),
                entry["hold"], study_report._rate(entry["hold"], n),
                entry["target_contacts"], study_report._rate(entry["target_contacts"], n),
                entry["successes"], study_report._rate(entry["successes"], n),
                entry["other_contacts"], study_report._rate(entry["other_contacts"], n),
                entry["false_stops"], entry["false_stops_den"],
                study_report._rate(entry["false_stops"], entry["false_stops_den"]),
                entry["extra_requests"], study_report._rate(entry["extra_requests"], n),
                entry["left_requests"], entry["right_requests"],
                entry["contact_given_go_num"], entry["contact_given_go_den"],
                study_report._rate(entry["contact_given_go_num"], entry["contact_given_go_den"]),
                entry["max_peak_target_force_n"],
            ))
    return buffer.getvalue().encode("utf-8")


def _cases_csv(records_by_model: dict) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CASE_COLUMNS)
    for model in MODEL_IDS:
        for row in records_by_model[model]:
            first_index = row["first_force_index"]
            writer.writerow((
                model, row["index"], row["layout"], row["sign"], row["magnitude_mm"],
                row["condition"],
                challenge_report._geometry_csv(row["screen_mm"]),
                challenge_report._geometry_csv(row["obstacle_mm"]),
                row["policy"], row["decision"],
                "" if row["view"] is None else row["view"],
                study_report._bool_text(row["extra_request"]),
                study_report._bool_text(row["target_contact"]),
                row["peak_target_normal_n"],
                study_report._bool_text(row["other_contact"]),
                row["other_contact_count"], row["peak_other_normal_n"],
                study_report._bool_text(row["success"]),
                study_report._bool_text(row["false_stop"]),
                row["final_x_m"], row["goal_error_m"],
                "" if first_index is None else first_index,
                "" if row["first_force_time_s"] is None else row["first_force_time_s"],
                row["trace_sha256"],
            ))
    return buffer.getvalue().encode("utf-8")


def _paired_csv(rows: list[dict]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(PAIRED_COLUMNS)
    for row in rows:
        writer.writerow(tuple(challenge_report._csv_cell(row[column]) for column in PAIRED_COLUMNS))
    return buffer.getvalue().encode("utf-8")


def _html_escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def _case_model_outcomes(row: dict) -> str:
    view = "none" if row["view"] is None else row["view"]
    return (
        f"{row['decision']} / view {view} / target contact "
        f"{'yes' if row['target_contact'] else 'no'} / success "
        f"{'yes' if row['success'] else 'no'}"
    )


def _changed_fields(a: dict, b: dict) -> list[str]:
    # a = Faster R-CNN (new), b = SSDLite (original)
    labels = (
        ("decision", "decision"),
        ("view", "view"),
        ("target_contact", "target contact"),
        ("other_contact", "other contact"),
        ("success", "success"),
        ("false_stop", "false stop"),
        ("extra_request", "extra request"),
    )
    return [label for key, label in labels if a[key] != b[key]]


def _case_changes_html(orig_by_index: dict, new_by_index: dict) -> str:
    blocks = []
    for index in range(NAMED_CASES):
        first = new_by_index[(index, POLICIES[0])]
        changed = []
        for policy in POLICIES:
            a = new_by_index[(index, policy)]
            b = orig_by_index[(index, policy)]
            if _changed_fields(a, b):
                changed.append(policy)
        obstacle = "null (absent)" if first["obstacle_mm"] is None else json.dumps(first["obstacle_mm"])
        screen = json.dumps(first["screen_mm"])
        summary = (
            f'<span class="case-id">#{index:02d}</span> layout {first["layout"]} '
            f'&#183; x={first["sign"] * first["magnitude_mm"]:+d} mm &#183; '
            f'{_html_escape(first["condition"])} '
            f'<span class="case-meta">screen_mm {_html_escape(screen)} &#183; obstacle_mm '
            f'{_html_escape(obstacle)} &#183; {len(changed)}/6 policies differ'
            + (f': {_html_escape(", ".join(challenge_report.LABELS[p] for p in changed))}'
               if changed else "")
            + "</span>"
        )
        if not changed:
            body = '<p class="case-same">All six policies have identical outcomes in both detector runs.</p>'
        else:
            rows = []
            for policy in changed:
                a = new_by_index[(index, policy)]
                b = orig_by_index[(index, policy)]
                diff = ", ".join(_changed_fields(a, b))
                rows.append(
                    "<tr>"
                    f'<th scope="row">{_html_escape(challenge_report.LABELS[policy])}</th>'
                    f'<td>{_html_escape(_case_model_outcomes(b))}</td>'
                    f'<td>{_html_escape(_case_model_outcomes(a))}</td>'
                    f'<td>{_html_escape(diff)}</td>'
                    "</tr>"
                )
            body = (
                '<div class="table-wrap"><table class="case-table">'
                "<thead><tr><th>Policy</th><th>SSDLite (original)</th>"
                "<th>Faster R-CNN (M2)</th><th>Changed fields</th></tr></thead>"
                f'<tbody>{"".join(rows)}</tbody></table></div>'
            )
        blocks.append(
            f'<details class="case"><summary>{summary}</summary>{body}</details>'
        )
    return "\n".join(blocks)


def _contrast_html(contrast: dict, index: int) -> str:
    role_note = (
        "Primary contrast: isolates the trigger with identical side and update."
        if contrast["contrast"] == "primary"
        else "Full-system comparison: different update or side can explain differences; no attribution from this contrast."
    )
    status = challenge_report._status_sentence(contrast)
    lede = challenge_report._contrast_lede(contrast)
    facts = "".join(
        f"<li>{_html_escape(fact)}</li>" for fact in challenge_report._contrast_facts(contrast)
    )
    criteria = "".join(
        f'<li class="{"pass" if passed else "fail"}"><strong>{"Pass" if passed else "Fail"}</strong> '
        f'&#8212; {_html_escape(challenge_report.CRITERION_LABELS[key])}: {_html_escape(detail)}</li>'
        for key, passed, detail in challenge_report._criterion_items(contrast)
    )
    status_class = (
        "met" if contrast["criterion_status"] == "met"
        else ("tie" if contrast["criterion_status"] == "tie" else "failed")
    )
    return (
        f'<section class="contrast" aria-labelledby="contrast-{index}">'
        f'<h4 id="contrast-{index}">{_html_escape(challenge_report.LABELS[contrast["a_policy"]])} vs '
        f'{_html_escape(challenge_report.LABELS[contrast["b_policy"]])} '
        f'<span class="tag">{_html_escape(contrast["role"])}</span></h4>'
        f'<p class="role-note">{_html_escape(role_note)}</p>'
        f'<p class="status {status_class}">{_html_escape(status)}</p>'
        f'<p class="lede">{_html_escape(lede)}</p>'
        f'<ul class="facts">{facts}</ul>'
        f'<h5>Criterion components</h5><ul class="criteria">{criteria}</ul>'
        "</section>"
    )


def _policy_detector_html(cross_rows: list[dict]) -> str:
    blocks = []
    for row in cross_rows:
        facts = "".join(f"<li>{_html_escape(fact)}</li>" for fact in _cross_facts(row))
        label = challenge_report.LABELS[row["policy"]]
        note = challenge_report.NOTES[row["policy"]]
        blocks.append(
            f'<section class="contrast" aria-labelledby="policy-{row["policy"]}">'
            f'<h4 id="policy-{row["policy"]}">{_html_escape(label)} '
            f'<span class="tag">{"tie" if row["tie"] else str(len(row["discordant_cases"])) + " discordant"}</span></h4>'
            f'<p class="role-note">{_html_escape(note)}</p>'
            f'<p class="lede">{_html_escape(_cross_lede(row))}</p>'
            f'<ul class="facts">{facts}</ul>'
            "</section>"
        )
    return "\n".join(blocks)


def _main_table_html(cross_rows: list[dict]) -> str:
    by_policy = {row["policy"]: row for row in cross_rows}
    rows = []
    for policy in POLICIES:
        row = by_policy[policy]
        def pair(old, new):
            return f"{old} &rarr; {new}"
        contact_old, contact_new = row["target_contacts_b"], row["target_contacts_a"]
        success_old, success_new = row["successes_b"], row["successes_a"]
        contact_cls = " class=\"worse\"" if contact_new > contact_old else (
            " class=\"better\"" if contact_new < contact_old else "")
        success_cls = " class=\"worse\"" if success_new < success_old else (
            " class=\"better\"" if success_new > success_old else "")
        discord = "tie" if row["tie"] else f"{len(row['discordant_cases'])} not tied"
        rows.append(
            "<tr>"
            f'<th scope="row"><span class="policy-name">{_html_escape(challenge_report.LABELS[policy])}</span>'
            f'<span class="policy-note">{_html_escape(challenge_report.NOTES[policy])}</span></th>'
            f'<td>{pair(row["go_b"], row["go_a"])}</td>'
            f'<td{contact_cls}>{pair(contact_old, contact_new)}</td>'
            f'<td{success_cls}>{pair(success_old, success_new)}</td>'
            f'<td>{pair(row["other_contacts_b"], row["other_contacts_a"])}</td>'
            f'<td>{row["false_stops_b"]} &rarr; {row["false_stops_a"]}</td>'
            f'<td>{pair(row["extra_requests_b"], row["extra_requests_a"])}</td>'
            f'<td>{_html_escape(row["contact_given_go_b"])} &rarr; {_html_escape(row["contact_given_go_a"])}</td>'
            f'<td>{_html_escape(discord)}</td>'
            "</tr>"
        )
    return "\n".join(rows)


def _index_html(data: dict, cross_rows: list[dict], outcomes: dict) -> bytes:
    primary_status, primary_text = _primary_finding_text(outcomes, "original")
    secondary_status, secondary_text = _secondary_finding_text(outcomes)
    orig_study = data["orig_study"]
    new_study = data["new_study"]
    meta = data["meta"]
    contrast_sections = []
    for model in MODEL_IDS:
        contrasts = data["orig_contrasts"] if model == "ssdlite" else data["new_contrasts"]
        contrast_sections.append(
            f'<h3>{_html_escape(MODEL_LABELS[model])}</h3>'
            + "\n".join(
                _contrast_html(contrast, f"{model}-{index}")
                for index, contrast in enumerate(contrasts)
            )
        )
    ties = [challenge_report.LABELS[row["policy"]] for row in cross_rows if row["tie"]]
    not_ties = [
        f'{challenge_report.LABELS[row["policy"]]} ({len(row["discordant_cases"])})'
        for row in cross_rows if not row["tie"]
    ]
    tied_text = (
        f"Tied policies: {', '.join(ties)}." if ties else "No policy ties."
    )
    diff_text = (
        "Discordant policies (case count): " + ", ".join(not_ties) + "."
        if not_ties else "No detector-run differences in any policy."
    )
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="PRISM M2 exploratory model-substitution replication over 24 shared edge cases and six policies comparing SSDLite and Faster R-CNN detector runs.">
<title>PRISM &#183; M2 paired replication results</title>
<style>
:root {{
  --bg: #f7f6f3; --surface: #fdfcfa; --ink: #1e2428; --body: #303a40;
  --muted: #5c656d; --line: #dcd7cd; --line-strong: #bfb8aa;
  --accent: #0f5c5c; --anomaly: #a33a32;
  --serif: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, "Times New Roman", serif;
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
}}
* {{ box-sizing: border-box; }}
html {{ color-scheme: light; -webkit-text-size-adjust: 100%; }}
body {{ margin: 0; background: var(--bg); color: var(--body); font-family: var(--sans); font-size: 15px; line-height: 1.5; overflow-wrap: break-word; }}
h1, h2, h3, h4, h5 {{ margin: 0; line-height: 1.18; color: var(--ink); }}
p {{ margin: 0; }}
a {{ color: var(--accent); }}
:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
.skip {{ position: absolute; left: -9999px; top: 0; background: var(--ink); color: #fff; padding: 8px 12px; z-index: 20; }}
.skip:focus {{ left: 12px; top: 12px; }}
.masthead {{ max-width: 980px; margin: 0 auto; padding: 14px 20px 0; }}
.masthead-row {{ display: flex; align-items: center; justify-content: space-between; gap: 8px 16px; flex-wrap: wrap; padding-bottom: 10px; border-bottom: 1px solid var(--line); }}
.brand {{ display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; min-width: 0; }}
.brand-mark {{ font-weight: 800; letter-spacing: 0.15em; font-size: 0.82rem; color: var(--ink); }}
.brand-sub {{ color: var(--muted); font-size: 0.78rem; }}
.sim-badge {{ display: inline-block; border: 1px solid var(--line-strong); border-radius: 999px; background: var(--surface); color: var(--body); font-size: 0.7rem; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; padding: 3px 10px; white-space: nowrap; }}
.wrap {{ width: 100%; max-width: 980px; margin: 0 auto; padding: 0 20px 40px; }}
.summary {{ padding: 24px 0 4px; }}
.kicker {{ color: var(--accent); font-size: 0.72rem; font-weight: 700; letter-spacing: 0.07em; text-transform: uppercase; margin-bottom: 8px; }}
h1 {{ font-family: var(--serif); font-weight: 700; font-size: clamp(1.6rem, 4.4vw, 2.3rem); letter-spacing: -0.01em; max-width: 780px; }}
.finding {{ font-size: 1.0rem; line-height: 1.55; color: var(--ink); max-width: 860px; margin-top: 12px; }}
.qualifier {{ color: var(--muted); font-size: 0.82rem; max-width: 860px; margin-top: 10px; }}
.section {{ margin-top: 24px; }}
.section-head {{ display: flex; align-items: baseline; justify-content: space-between; gap: 4px 16px; flex-wrap: wrap; margin-bottom: 8px; }}
h2 {{ font-family: var(--serif); font-size: 1.34rem; }}
.section-note {{ color: var(--muted); font-size: 0.8rem; max-width: 620px; }}
.table-wrap {{ max-width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
thead th {{ text-align: left; vertical-align: bottom; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; color: var(--muted); padding: 0 8px 7px 0; border-bottom: 1px solid var(--line-strong); line-height: 1.25; white-space: nowrap; }}
tbody tr {{ border-bottom: 1px solid var(--line); }}
tbody th, tbody td {{ padding: 9px 8px 9px 0; text-align: left; vertical-align: middle; font-weight: 400; font-variant-numeric: tabular-nums; }}
tbody tr:last-child {{ border-bottom: 1px solid var(--line-strong); }}
.compare-table tbody th {{ min-width: 168px; }}
.policy-name {{ display: block; font-weight: 700; font-size: 0.9rem; color: var(--ink); }}
.policy-note {{ display: block; color: var(--muted); font-size: 0.72rem; line-height: 1.3; margin-top: 2px; }}
td.bad, td.worse {{ color: var(--anomaly); font-weight: 700; }}
td.better {{ color: var(--accent); font-weight: 700; }}
.num {{ white-space: nowrap; }}
.table-note {{ color: var(--muted); font-size: 0.78rem; margin-top: 8px; max-width: 860px; }}
.contrast {{ background: var(--surface); border: 1px solid var(--line); border-radius: 6px; padding: 14px 16px; margin-top: 12px; }}
.contrast h3 {{ font-family: var(--serif); font-size: 1.16rem; margin-top: 14px; }}
.contrast h4 {{ font-family: var(--serif); font-size: 1.05rem; display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 10px; margin-top: 10px; }}
.contrast h5 {{ font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin: 10px 0 5px; }}
.tag {{ font-family: var(--sans); font-size: 0.64rem; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; color: var(--muted); border: 1px solid var(--line-strong); border-radius: 999px; padding: 2px 8px; }}
.role-note {{ color: var(--muted); font-size: 0.8rem; margin-top: 5px; }}
.status {{ font-weight: 700; font-size: 0.88rem; margin-top: 7px; }}
.status.met {{ color: var(--accent); }}
.status.failed {{ color: var(--anomaly); }}
.status.tie {{ color: var(--ink); }}
.lede {{ margin-top: 6px; color: var(--ink); font-size: 0.88rem; }}
ul.facts {{ margin: 8px 0 0; padding-left: 18px; font-size: 0.83rem; }}
ul.facts li + li {{ margin-top: 4px; }}
ul.criteria {{ margin: 0; padding-left: 0; list-style: none; font-size: 0.81rem; }}
ul.criteria li {{ padding-left: 12px; border-left: 3px solid var(--line-strong); margin-top: 4px; }}
ul.criteria li.pass {{ border-left-color: var(--accent); }}
ul.criteria li.fail {{ border-left-color: var(--anomaly); }}
details.panel {{ background: var(--surface); border: 1px solid var(--line); border-radius: 6px; margin-top: 12px; padding: 0 16px; }}
details.panel > summary {{ cursor: pointer; font-weight: 700; color: var(--ink); padding: 12px 0; list-style-position: inside; }}
details.panel[open] > summary {{ border-bottom: 1px solid var(--line); margin-bottom: 12px; }}
details.panel > :last-child {{ margin-bottom: 14px; }}
details.case {{ border-top: 1px solid var(--line); }}
details.case:first-child {{ border-top: 0; }}
details.case > summary {{ cursor: pointer; padding: 9px 0; font-size: 0.86rem; color: var(--ink); }}
.case-id {{ font-family: var(--mono); font-weight: 700; color: var(--accent); margin-right: 4px; }}
.case-meta {{ color: var(--muted); font-size: 0.74rem; display: block; margin-top: 1px; }}
.case-table {{ font-size: 0.79rem; margin-bottom: 8px; }}
.case-table tbody th, .case-table tbody td {{ padding: 6px 8px 6px 0; }}
.case-table tbody th {{ font-weight: 600; white-space: nowrap; }}
.case-same {{ color: var(--muted); font-size: 0.82rem; padding: 0 0 10px; }}
.methods {{ color: var(--body); font-size: 0.86rem; }}
.methods ul {{ margin: 0; padding-left: 18px; }}
.methods li + li {{ margin-top: 6px; }}
.exports {{ border-top: 1px solid var(--line); padding-top: 14px; }}
.exports h2 {{ font-size: 1.05rem; font-family: var(--sans); }}
.links {{ display: flex; flex-wrap: wrap; gap: 6px 8px; margin-top: 8px; }}
.links a {{ display: inline-block; border: 1px solid var(--line-strong); border-radius: 5px; padding: 4px 9px; font-size: 0.8rem; text-decoration: none; background: var(--surface); }}
.links a:hover {{ border-color: var(--accent); }}
.mono {{ font-family: var(--mono); font-size: 0.92em; }}
.foot {{ color: var(--muted); font-size: 0.74rem; margin-top: 14px; }}
@media (max-width: 620px) {{
  .wrap, .masthead {{ padding-left: 14px; padding-right: 14px; }}
  body {{ font-size: 14px; }}
  table {{ font-size: 0.78rem; }}
  thead th {{ font-size: 0.62rem; padding-right: 6px; }}
  tbody th, tbody td {{ padding: 7px 6px 7px 0; }}
  .compare-table tbody th {{ min-width: 132px; }}
  .policy-name {{ font-size: 0.82rem; }}
  .policy-note {{ font-size: 0.66rem; }}
  .contrast, details.panel {{ padding-left: 12px; padding-right: 12px; }}
  ul.facts {{ font-size: 0.8rem; }}
}}
@media print {{
  body {{ background: #fff; }}
  details.panel, details.case, .contrast {{ break-inside: avoid; }}
  .links {{ display: none; }}
}}
</style>
</head>
<body>
<a class="skip" href="#comparison">Skip to comparison</a>
<header class="masthead">
  <div class="masthead-row">
    <div class="brand"><span class="brand-mark">PRISM</span><span class="brand-sub">M2 paired replication results</span></div>
    <span class="sim-badge">Exploratory simulation</span>
  </div>
</header>
<main class="wrap">
  <section class="summary">
    <p class="kicker">M2 model substitution &#183; 24 shared cases &#183; six policies &#183; SSDLite original D2-01 vs Faster R-CNN M2 acquisition &#183; 72 + 72 detector calls</p>
    <h1>Does the D2 result repeat with Faster R-CNN?</h1>
    <p class="finding"><strong>Primary &#8212; {_html_escape(primary_status)}.</strong> {_html_escape(primary_text)}</p>
    <p class="finding"><strong>Secondary &#8212; {_html_escape(secondary_status)}.</strong> {_html_escape(secondary_text)}</p>
    <p class="qualifier">{_html_escape(tied_text)} {_html_escape(diff_text)} Notably, the primary question is request saving with identical commands, contacts and successes on every case; a reduction with different decisions does not replicate the same result. Full-system Guard differences can reflect update or side and give no attribution. Each detector run is a separate serial acquisition on the same 24 matched cases; do not pool or count policy executions as independent trials. HOLD is abstention, not success or recovery. No significance, generalization, M1 eligibility beyond formal screen, superiority or safety claim.</p>
  </section>
  <section class="section" id="comparison">
    <div class="section-head">
      <h2>Detector-run comparison by policy</h2>
      <p class="section-note">SSDLite (original D2-01) &#8594; Faster R-CNN (M2). Counts are matched cases; false stops use the 16 off-route/absent cases; contact given GO is N/A when GO = 0.</p>
    </div>
    <div class="table-wrap" role="region" aria-label="Policy comparison table" tabindex="0">
      <table class="compare-table">
        <thead><tr><th scope="col">Policy</th><th scope="col">GO /24</th><th scope="col">Target contacts /24</th><th scope="col">Successes /24</th><th scope="col">Other contacts /24</th><th scope="col">False stops /16</th><th scope="col">Extra requests /24</th><th scope="col">Contact given GO</th><th scope="col">Discordant cases</th></tr></thead>
        <tbody>
{_main_table_html(cross_rows)}
        </tbody>
      </table>
    </div>
    <p class="table-note">Each run executed 144 policy executions (24 cases &#215; 6 policies) and 72 actual detector calls (base, left and right per case). Extra requests are logical pre-execution side-frame requests. Paired endpoints, costs, case IDs, losses and ties appear in the findings above, paired.csv and the details below. Original run ID <span class="mono">{_html_escape(orig_study["run_id"])}</span>; M2 acquisition run ID <span class="mono">{_html_escape(new_study["run_id"])}</span>. Model: <span class="mono">{_html_escape(meta["model"])}</span>; weights SHA-256 <span class="mono">{_html_escape(meta["weights_sha256"])}</span>.</p>
  </section>
  <details class="panel">
    <summary>Paired policy contrasts and D2 criteria by model</summary>
    {''.join(contrast_sections)}
  </details>
  <details class="panel">
    <summary>Detector-run endpoints, costs and case changes by policy</summary>
    {_policy_detector_html(cross_rows)}
  </details>
  <details class="panel">
    <summary>Case changes and outcomes (24 shared cases)</summary>
    {_case_changes_html(data["orig_by_index"], data["new_by_index"])}
  </details>
  <details class="panel">
    <summary>Methods, costs, verification and limitations</summary>
    <div class="methods">
      <ul>
        <li>M2 reuses the D2 protocol verbatim except the detector: two separate serial acquisitions on the same 24 deliberately selected edge cases in frozen order (eight screen placements as layouts 6201-6208, each with on_route, off_route and absent; six policies in frozen order; 1,500 steps at 2 ms per execution). Each run made 72 actual local detector calls (base, left, right per case) and 144 policy executions. New serial acquisition only; no tuning, retries or exclusions. The two detector runs share cases: do not pool or count policy executions as independent trials.</li>
        <li>Detectors: SSDLite (original D2-01) weights SHA-256 <span class="mono">{_html_escape(SSDLITE_WEIGHTS_SHA256)}</span>; Faster R-CNN MobileNet V3 Large 320 FPN COCO_V1 (M2) weights SHA-256 <span class="mono">{_html_escape(FASTERRCNN_WEIGHTS_SHA256)}</span>. M2 protocol SHA-256 <span class="mono">{_html_escape(study_report._sha256(data["m2_protocol"]))}</span>; D2 protocol SHA-256 <span class="mono">{_html_escape(study_report._sha256(data["orig_protocol"]))}</span>; original D2 study.json SHA-256 <span class="mono">{_html_escape(ORIGINAL_STUDY_SHA256)}</span>; original/M2 concatenated raw frames SHA-256 <span class="mono">{_html_escape(ORIGINAL_FRAMES_SHA256)}</span>.</li>
        <li>Before export the builder verified M2 replication.json (schema prism-m2-v1, model fasterrcnn, weights SHA-256, M2 protocol SHA-256, required relative POSIX source hashes including run_replication.py, model_screen.py and _model_screen_worker.py), absence of FAILED.txt, the frozen original D2 study/protocol/concatenated-frame SHA-256 pins, and called unchanged challenge_report._load and challenge_report._summaries on both the original D2-01 run and the new acquisition. The acquisition keeps its native D2 study.json and raw format.</li>
        <li>For all 72 views in each run the builder checked raw &lt;view&gt;.out detector JSON schema, provenance.weights_sha256 (SSDLite vs Faster R-CNN), pixel_sha256 equal to SHA-256 of the PRISM-RGB1 frame pixel payload, and byte-identical RGB frames between original D2-01 and M2 acquisition in the same case/view order.</li>
        <li>Protocol metrics are recomputed from stored traces by unchanged challenge_report functions: target contact = any target normal force &gt; 1e-6 N; other contact = any other-contact record or positive other normal force; success = GO reaching 0.22 m &#177; 0.002 m with neither contact; false stop = HOLD on off_route or absent; extra requests are logical pre-execution side-frame requests; contact given GO is undefined (N/A) when GO = 0.</li>
        <li>Primary replication requires Faster R-CNN conflict_left vs path_visibility_left to reduce total logical requests with identical GO/HOLD decisions, target and other contacts, and successes on every case. Secondary replication requires Faster R-CNN full Guard vs path_visibility_left to still lose successful traversals; lost and gained successes are counted separately. Both original D2 criteria (five components: no added target contact, no lost success, no added other contact, no increase in requests, aggregate improvement) are reported for both models regardless of findings.</li>
        <li>Raw logs remain local and are not included in portable outputs. No external dependencies, scripts, network access or local paths are included.</li>
        <li>Limitations: exploratory model substitution on deliberately selected edge-case development simulation only; 24 matched cases from eight layouts sharing geometry and observations, not independent trials. M1 passed SSDLite and Faster R-CNN and rejected RetinaNet; formal eligibility beyond M1 is unverified. No significance, generalization, held-out confirmation, superiority, causal attribution from the full-system contrast, Phase 5 release or real-world safety claim. HOLD is abstention, not recovery; fewer requests are a cost difference, not necessarily a physical-outcome gain. Single host; further evaluation required.</li>
      </ul>
    </div>
  </details>
  <section class="section exports">
    <h2>Portable exports</h2>
    <div class="links">
      <a href="report.md">report.md</a>
      <a href="summary.csv">summary.csv</a>
      <a href="cases.csv">cases.csv</a>
      <a href="paired.csv">paired.csv</a>
      <a href="protocol.md">protocol.md (M2)</a>
      <a href="d2_protocol.md">D2 protocol</a>
      <a href="replication.json">replication.json</a>
      <a href="SHA256SUMS">SHA256SUMS</a>
    </div>
    <p class="foot">PRISM-TASK-0067 &#183; offline exporter built from verified local evidence. No external dependencies, scripts, logs or local paths are included.</p>
  </section>
</main>
</body>
</html>
"""
    return doc.encode("utf-8")


def _changed_case_ids(orig_by_index: dict, new_by_index: dict) -> list[str]:
    ids = []
    for index in range(NAMED_CASES):
        differing = any(
            _changed_fields(new_by_index[(index, policy)], orig_by_index[(index, policy)])
            for policy in POLICIES
        )
        if differing:
            first = new_by_index[(index, POLICIES[0])]
            ids.append(challenge_report._case_id(first))
    return ids


def _contrast_md(contrast: dict) -> list[str]:
    lines = [
        f"#### {challenge_report.LABELS[contrast['a_policy']]} vs "
        f"{challenge_report.LABELS[contrast['b_policy']]} ({contrast['role']})",
        "",
        challenge_report._contrast_lede(contrast),
        "",
        f"- Status: **{contrast['criterion_status']}**. {challenge_report._status_sentence(contrast)}",
    ]
    for key, passed, detail in challenge_report._criterion_items(contrast):
        lines.append(
            f"- [{'pass' if passed else 'fail'}] {challenge_report.CRITERION_LABELS[key]}: {detail}"
        )
    lines.append("")
    for fact in challenge_report._contrast_facts(contrast):
        lines.append(f"- {fact}")
    lines.append("")
    return lines


def _report_md(data: dict, cross_rows: list[dict], outcomes: dict) -> bytes:
    primary_status, primary_text = _primary_finding_text(outcomes, "original")
    secondary_status, secondary_text = _secondary_finding_text(outcomes)
    orig_study = data["orig_study"]
    new_study = data["new_study"]
    meta = data["meta"]
    m2_sha = study_report._sha256(data["m2_protocol"])
    d2_sha = study_report._sha256(data["orig_protocol"])
    changed_ids = _changed_case_ids(data["orig_by_index"], data["new_by_index"])
    lines = [
        "# PRISM-003 M2 model substitution replication",
        "",
        "**Exploratory model substitution on known geometry.** Reuses the full D2 protocol "
        "verbatim except the detector: SSDLite (original D2-01) versus pinned local Faster "
        "R-CNN MobileNet V3 Large 320 FPN COCO_V1 (new M2 acquisition). 24 deliberately "
        "selected edge cases, six policies, two separate serial acquisitions. Not a random "
        "sample or held-out confirmation; no tuning, retries, exclusions, pooling or "
        "independent-trial claim.",
        "",
        f"- Original D2-01 run ID: `{orig_study['run_id']}` (schema `{orig_study['schema']}`)",
        f"- M2 acquisition run ID: `{new_study['run_id']}` (native schema `{new_study['schema']}`)",
        f"- M2 metadata schema: `{meta['schema']}`, model: `{meta['model']}`",
        f"- Faster R-CNN weights SHA-256: `{meta['weights_sha256']}`",
        f"- M2 protocol SHA-256: `{m2_sha}`",
        f"- D2 protocol SHA-256: `{d2_sha}`",
        f"- Original D2 study.json SHA-256: `{ORIGINAL_STUDY_SHA256}`",
        f"- Original/M2 concatenated raw frames SHA-256: `{ORIGINAL_FRAMES_SHA256}`",
        "",
        "## Key findings",
        "",
        "### Primary: does conflict-left still save requests?",
        "",
        f"**{primary_status}.** {primary_text}",
        "",
        "Definitions: Faster R-CNN conflict_left versus path_visibility_left. Replication "
        "requires fewer total logical requests with identical GO/HOLD decisions, target and "
        "other contacts, and successes on every case. A reduction with different decisions "
        "does not replicate the same result. Requests are logical side-frame requests.",
        "",
        "### Secondary: does full Guard still lose successful traversals?",
        "",
        f"**{secondary_status}.** {secondary_text}",
        "",
        "Definitions: Faster R-CNN full-system Guard versus path_visibility_left. Lost and "
        "gained successes are counted separately. Full-system differences can reflect "
        "update or side; no attribution from this contrast.",
        "",
        "## Explicit D2 criteria for both models",
        "",
        "Both original D2 criteria (all five components, including added target contacts, "
        "lost successes and added other contacts) are reported for both models regardless "
        "of findings.",
        "",
    ]
    for model in MODEL_IDS:
        contrasts = data["orig_contrasts"] if model == "ssdlite" else data["new_contrasts"]
        lines.extend([f"### {MODEL_LABELS[model]}", ""])
        for contrast in contrasts:
            lines.extend(_contrast_md(contrast))
    lines.extend([
        "## Detector-run comparison by policy",
        "",
        "SSDLite original -> Faster R-CNN M2. Counts with denominators; false stops use the "
        "16 off-route/absent cases; contact given GO is N/A when GO = 0.",
        "",
        "| Policy | GO /24 | Target contacts /24 | Successes /24 | Other contacts /24 | "
        "False stops /16 | Extra requests /24 | Contact given GO | Discordant cases | Tie |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in cross_rows:
        lines.append(
            f"| {challenge_report.LABELS[row['policy']]} | {row['go_b']} -> {row['go_a']} | "
            f"{row['target_contacts_b']} -> {row['target_contacts_a']} | "
            f"{row['successes_b']} -> {row['successes_a']} | "
            f"{row['other_contacts_b']} -> {row['other_contacts_a']} | "
            f"{row['false_stops_b']}/{row['false_stops_den']} -> "
            f"{row['false_stops_a']}/{row['false_stops_den']} | "
            f"{row['extra_requests_b']} -> {row['extra_requests_a']} | "
            f"{row['contact_given_go_b']} -> {row['contact_given_go_a']} | "
            f"{len(row['discordant_cases'])} | {'yes' if row['tie'] else 'no'} |"
        )
    lines.extend([
        "",
        "### Per-policy endpoints, costs, losses, gains and ties",
        "",
        "Improved cases: target or other contact avoided, success gained, false stop removed "
        "or extra request removed. Worsened cases: target or other contact added, success "
        "lost, false stop added or extra request added. Mixed cases appear in both lists. "
        "These flags are descriptive unions; the individual lists are authoritative. "
        "Tie means identical request side, decision, target contact, other contact and "
        "success across all 24 matched cases.",
        "",
    ])
    for row in cross_rows:
        lines.append(f"#### {challenge_report.LABELS[row['policy']]}")
        lines.append("")
        lines.append(_cross_lede(row))
        lines.append("")
        for fact in _cross_facts(row):
            lines.append(f"- {fact}")
        lines.append("")
    lines.extend([
        "## Case changes",
        "",
        "Complete 288 case-policy outcome rows (24 shared cases x 6 policies x 2 detector "
        "runs) are in cases.csv with exact index, layout, sign, magnitude_mm, condition, "
        "screen_mm, obstacle_mm, decisions, request sides, contacts, successes, false stops, "
        "final positions and trace SHA-256 hashes. index.html shows expandable per-case "
        "changed fields for the 24 shared cases.",
        "",
        (
            f"Cases with at least one policy outcome difference between detector runs "
            f"({len(changed_ids)} of 24): {challenge_report._ids_text(changed_ids)}."
            if changed_ids
            else "No case has any policy outcome difference between detector runs (0 of 24)."
        ),
        "",
        "## Method, costs and verification",
        "",
        "- Two separate serial acquisitions on the same 24 deliberately selected edge cases "
        "in frozen order (signs +1 then -1; magnitudes 195, 240, 270 then 305 mm; layouts "
        "6201-6208; conditions on_route, off_route, absent; six policies unchanged, guard, "
        "path_visibility_left, conflict_left, fixed_left, hold; fresh reset and 1,500 steps "
        "at 2 ms per execution). Each run made 72 actual local CPU detector calls (base, "
        "left, right per case) and 144 policy executions. No tuning, retries or exclusions. "
        "The two detector runs share cases; do not pool or count policy executions as "
        "independent trials.",
        f"- Detectors: SSDLite (original D2-01) weights SHA-256 "
        f"`{SSDLITE_WEIGHTS_SHA256}`; Faster R-CNN MobileNet V3 Large 320 FPN COCO_V1 "
        f"(M2) weights SHA-256 `{FASTERRCNN_WEIGHTS_SHA256}`. M2 protocol copy: "
        "protocol.md. D2 protocol copy: d2_protocol.md. M2 metadata copy: replication.json.",
        "- Before export the builder verified M2 replication.json (schema prism-m2-v1, "
        "model fasterrcnn, weights SHA-256, M2 protocol SHA-256, required relative POSIX "
        "source hashes including run_replication.py, src/prism/model_screen.py and "
        "src/prism/_model_screen_worker.py), absence of FAILED.txt, the frozen original D2 "
        "study/protocol/concatenated-frame SHA-256 pins, and called unchanged "
        "challenge_report._load and challenge_report._summaries on both the original D2-01 "
        "run and the new acquisition. The acquisition keeps its native D2 study.json and "
        "raw format; no D2-labelled public report was created.",
        "- For all 72 views in each run the builder checked raw <view>.out detector JSON "
        "schema, provenance.weights_sha256 (SSDLite versus Faster R-CNN), pixel_sha256 "
        "equal to SHA-256 of the PRISM-RGB1 frame pixel payload, and byte-identical RGB "
        "frames between original D2-01 and M2 acquisition in case then base/left/right "
        "order.",
        "- Protocol metrics are recomputed from stored traces by unchanged challenge_report "
        "functions: target contact any target normal force > 1e-6 N; other contact any "
        "other-contact record or positive other normal force; success GO reaching 0.22 m "
        "+/- 0.002 m with neither contact; false stop HOLD on off_route or absent; extra "
        "request logical side-frame request; contact given GO undefined (N/A) without GO.",
        "- Raw logs remain local and are not included in portable outputs. No external "
        "dependencies, scripts, network access or local paths are included.",
        "",
        "## Limitations",
        "",
        "Exploratory model substitution on deliberately selected edge-case development "
        "simulation only; 24 matched cases from eight layouts that share geometry and "
        "observations, not independent trials. M1 passed SSDLite and Faster R-CNN and "
        "rejected RetinaNet; formal eligibility beyond M1 is unverified. No random "
        "sampling, held-out confirmation, tuning, p-values, pooling with D1, novelty, "
        "significance, causal attribution from the full-system contrast, Phase 5 release "
        "or real-world safety claim. HOLD is abstention, not recovery; fewer requests are "
        "a cost difference, not necessarily a physical-outcome gain. Single host; further "
        "evaluation required.",
        "",
    ])
    return "\n".join(lines).encode("utf-8")


def build(run: Path) -> Path:
    """Verify one completed M2 run and export a new results directory under the run root."""
    run_path = Path(run)
    try:
        data = _validate_sources_and_evidence(run_path, ROOT)
        orig_summary = data["orig_summary"]
        new_summary = data["new_summary"]
        orig_contrasts = data["orig_contrasts"]
        new_contrasts = data["new_contrasts"]
        orig_by_index = data["orig_by_index"]
        new_by_index = data["new_by_index"]
        records_by_model = {
            "ssdlite": data["orig_records"],
            "fasterrcnn": data["new_records"],
        }
        summary_by_model = {"ssdlite": orig_summary, "fasterrcnn": new_summary}
        cross_rows = [
            _cross_record(policy, orig_by_index, new_by_index, orig_summary, new_summary)
            for policy in POLICIES
        ]
        paired_rows = []
        for model in MODEL_IDS:
            contrasts = orig_contrasts if model == "ssdlite" else new_contrasts
            summary = orig_summary if model == "ssdlite" else new_summary
            by_index = orig_by_index if model == "ssdlite" else new_by_index
            for contrast in contrasts:
                paired_rows.append(_within_record(model, contrast, summary, by_index))
        paired_rows.extend(cross_rows)
        outcomes = _replication_outcomes(orig_contrasts, new_contrasts)
        files = {
            "index.html": _index_html(data, cross_rows, outcomes),
            "summary.csv": _summary_csv(summary_by_model),
            "cases.csv": _cases_csv(records_by_model),
            "paired.csv": _paired_csv(paired_rows),
            "report.md": _report_md(data, cross_rows, outcomes),
            "protocol.md": data["m2_protocol"],
            "d2_protocol.md": data["orig_protocol"],
            "replication.json": data["meta_bytes"],
        }
        checksum_lines = [
            f"{study_report._sha256(files[name])}  {name}" for name in sorted(CONTENT_FILES)
        ]
        files["SHA256SUMS"] = ("\n".join(checksum_lines) + "\n").encode("utf-8")
        files[ZIP_NAME] = study_report._deterministic_zip(
            {name: files[name] for name in (*CONTENT_FILES, "SHA256SUMS")}
        )
        destination = run_path / "results"
        if destination.exists() or destination.is_symlink():
            raise _fail("results already exists; refusing to overwrite or delete")
        try:
            destination.mkdir(exist_ok=False)
        except OSError as exc:
            raise _fail(f"cannot create results directory: {exc}") from exc
        write_order = [*sorted(CONTENT_FILES), "SHA256SUMS", ZIP_NAME]
        for name in write_order:
            try:
                with (destination / name).open("xb") as handle:
                    handle.write(files[name])
            except OSError as exc:
                raise _fail(f"cannot write {name}: {exc}") from exc
        return destination
    except study_report.StudyReportError as exc:
        if isinstance(exc, ReplicationReportError):
            raise
        raise ReplicationReportError(str(exc)) from exc
