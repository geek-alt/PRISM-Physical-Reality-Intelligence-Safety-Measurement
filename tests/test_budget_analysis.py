"""Synthetic-only tests for the PRISM-TASK-0068 equal-budget B1 producer."""

import copy
import hashlib
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import budget_analysis as ba
import replication_report

B1_PROTOCOL = b"# Synthetic B1 protocol\n\nSynthetic test fixture only.\n"
D2_PROTOCOL = b"# Synthetic D2 protocol\n\nSynthetic test fixture only.\n"
M2_PROTOCOL = b"# Synthetic M2 protocol\n\nSynthetic test fixture only.\n"
DRIVER_CHALLENGE = b"# synthetic run_challenge.py\n"
DRIVER_STUDY = b"# synthetic run_study.py\n"
DRIVER_REPLICATION = b"# synthetic run_replication.py\n"
MODEL_SCREEN = b"# synthetic model_screen.py\n"
MODEL_WORKER = b"# synthetic _model_screen_worker.py\n"
FAKE_BUDGET_ANALYSIS = b"# synthetic budget_analysis.py\n"
FAKE_BUDGET_REPORT = b"# synthetic budget_report.py\n"
SSDLITE_HASH = replication_report.SSDLITE_WEIGHTS_SHA256
FASTERRCNN_HASH = replication_report.FASTERRCNN_WEIGHTS_SHA256
HEADER = b"PRISM-RGB1\n"
EMPTY_PREDICTION = {"boxes": [], "labels": [], "scores": []}
HOLD_PREDICTION = {
    "boxes": [[130.0, 130.0, 190.0, 190.0]],
    "labels": [37],
    "scores": [0.5],
}
BASE_HOLD = (0, 3, 6, 9, 12)
FIXED_HOLD = {1, 4, 7, 10, 13, 15, 16, 18, 19, 22}
REQUESTED = (1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 15)
GO_OTHER = {7}
GO_FAIL = {8}
HIGH = (16, 17, 18, 19, 20, 21, 22, 23)
MID = (1, 2, 4, 5)
LOW = (7, 8, 10, 11, 13, 14, 15)
ELIGIBLE = tuple(i for i in range(24) if i not in BASE_HOLD)
VIEWS = ("base", "left", "right")
TEMPLATE = None


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _frame_bytes(blocked_kind: str) -> bytes:
    pixels = bytearray(320 * 320 * 3)
    panel = bytes((120, 122, 140))
    if blocked_kind == "high":
        row = 160 * 320
        for column in range(50, 270):
            offset = (row + column) * 3
            pixels[offset : offset + 3] = panel
    elif blocked_kind == "mid":
        offset = (160 * 320 + 160) * 3
        pixels[offset : offset + 3] = panel
    return HEADER + bytes(pixels)


FRAMES = {
    "high": _frame_bytes("high"),
    "mid": _frame_bytes("mid"),
    "low": _frame_bytes("low"),
}


def expected_cases():
    cases = []
    for sign_index, sign in enumerate((1, -1)):
        for magnitude_index, magnitude in enumerate((195, 240, 270, 305)):
            layout = 6201 + sign_index * 4 + magnitude_index
            for condition in ("on_route", "off_route", "absent"):
                screen = [sign * magnitude, -240, 120]
                obstacle = (
                    None
                    if condition == "absent"
                    else [sign * 125, 0 if condition == "on_route" else 140, 65]
                )
                cases.append(
                    {
                        "index": len(cases),
                        "layout": layout,
                        "condition": condition,
                        "screen_mm": screen,
                        "obstacle_mm": obstacle,
                    }
                )
    return cases


def go_outcome(index: int) -> dict:
    if index % 3 == 0:
        return {"contact": True, "other": False, "success": False}
    if index in GO_OTHER:
        return {"contact": False, "other": True, "success": False}
    if index in GO_FAIL:
        return {"contact": False, "other": False, "success": False}
    return {"contact": False, "other": False, "success": True}


def outcome_for_decision(index: int, decision: str) -> dict:
    if decision == "HOLD":
        return {"contact": False, "other": False, "success": False}
    return go_outcome(index)


def base_decision(index: int) -> str:
    return "HOLD" if index in BASE_HOLD else "GO"


def fixed_decision(index: int) -> str:
    if index in BASE_HOLD:
        return "HOLD"
    return "HOLD" if index in FIXED_HOLD else "GO"


def conflict_state(index: int) -> dict:
    if index in BASE_HOLD:
        return {"decision": "HOLD", "contact": False, "other": False, "success": False}
    if index in REQUESTED:
        decision = fixed_decision(index)
        return {"decision": decision, **outcome_for_decision(index, decision)}
    return {"decision": "GO", **go_outcome(index)}


def trace_bytes(index: int, decision: str) -> bytes:
    x_m = [-0.22] * 1501
    normal = [0.0] * 1500
    other_n = [0.0] * 1500
    other_contacts = []
    if decision == "HOLD":
        x_m[-1] = -0.22
    else:
        outcome = go_outcome(index)
        if outcome["contact"]:
            normal[500] = 12.5
            x_m[-1] = 0.22
        elif outcome["other"]:
            other_n[600] = 3.25
            other_contacts = [[600, 1, 2]]
            x_m[-1] = 0.22
        elif outcome["success"]:
            x_m[-1] = 0.22
        else:
            x_m[-1] = -0.10
    trace = {
        "x_m": x_m,
        "normal_n": normal,
        "other_normal_n": other_n,
        "other_contacts": other_contacts,
    }
    return json.dumps(trace, separators=(",", ":"), allow_nan=False).encode("utf-8")


def detector_out(frame: bytes, weights: str, prediction: dict) -> bytes:
    payload = {
        "schema": "prism-detector-result-v1",
        "pixel_sha256": sha256(frame[len(HEADER):]),
        "prediction": prediction,
        "provenance": {"model": "synthetic", "weights_sha256": weights},
        "timings_ms": {"model_load": 1.0, "transform": 0.1, "forward": 0.2},
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n"


def blocked_kind(index: int, all_low: bool) -> str:
    if all_low or index in BASE_HOLD or index in LOW:
        return "low"
    if index in HIGH:
        return "high"
    return "mid"


def policy_state(index: int, policy: str, all_low: bool):
    base = base_decision(index)
    if policy == "unchanged":
        return base, None
    if policy == "hold":
        return "HOLD", None
    if policy == "fixed_left":
        if base == "HOLD":
            return "HOLD", None
        return fixed_decision(index), "left"
    if policy == "conflict_left":
        if base == "HOLD":
            return "HOLD", None
        if index in REQUESTED:
            return fixed_decision(index), "left"
        return "GO", None
    if policy == "guard":
        if base == "HOLD":
            return "HOLD", None
        if index in FIXED_HOLD:
            return "HOLD", "left"
        return "GO", None
    if policy == "path_visibility_left":
        if base == "HOLD":
            return "HOLD", None
        blocked = blocked_kind(index, all_low)
        return ("HOLD", "left") if blocked != "low" else ("GO", None)
    raise AssertionError(policy)


def write_d2_run(
    run: Path, root: Path, *, weights: str, run_id: str, all_low: bool
) -> None:
    raw = run / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    cases_payload = []
    for expected in expected_cases():
        index = expected["index"]
        case_dir = raw / f"{index:02d}"
        case_dir.mkdir(parents=True, exist_ok=True)
        base_kind = blocked_kind(index, all_low)
        for view in VIEWS:
            frame = FRAMES[base_kind] if view == "base" else FRAMES["low"]
            (case_dir / f"{view}.bin").write_bytes(frame)
            prediction = (
                HOLD_PREDICTION
                if view == "base" and index in BASE_HOLD
                else EMPTY_PREDICTION
            )
            (case_dir / f"{view}.out").write_bytes(
                detector_out(frame, weights, prediction)
            )
        rows = {}
        for policy in ba.POLICIES:
            decision, view = policy_state(index, policy, all_low)
            data = trace_bytes(index, decision)
            policy_dir = case_dir / policy
            policy_dir.mkdir(parents=True, exist_ok=True)
            (policy_dir / "trace.json").write_bytes(data)
            rows[policy] = {
                "decision": decision,
                "view": view,
                "trace_sha256": sha256(data),
            }
        cases_payload.append(
            {
                "index": index,
                "layout": expected["layout"],
                "condition": expected["condition"],
                "screen_mm": expected["screen_mm"],
                "obstacle_mm": expected["obstacle_mm"],
                "rows": rows,
            }
        )
    study = {
        "schema": "prism-d2-v1",
        "run_id": run_id,
        "started_utc": "2026-12-17T10:00:00Z",
        "finished_utc": "2026-12-17T10:05:00Z",
        "protocol_sha256": sha256(D2_PROTOCOL),
        "sources": {
            "run_challenge.py": sha256(DRIVER_CHALLENGE),
            "run_study.py": sha256(DRIVER_STUDY),
        },
        "versions": {"python": "3.12.10", "mujoco": "3.3.7", "numpy": "2.2.6"},
        "detector_calls": 72,
        "cases": cases_payload,
    }
    (run / "study.json").write_text(json.dumps(study, indent=2), encoding="utf-8")


def make_fixture(base: Path, *, all_low: bool = False) -> dict:
    root = base / "root"
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / "src" / "prism").mkdir(parents=True, exist_ok=True)
    (root / "docs" / "PRISM-003_B1.md").write_bytes(B1_PROTOCOL)
    (root / "docs" / "PRISM-003_D2.md").write_bytes(D2_PROTOCOL)
    (root / "docs" / "PRISM-003_M2.md").write_bytes(M2_PROTOCOL)
    (root / "run_challenge.py").write_bytes(DRIVER_CHALLENGE)
    (root / "run_study.py").write_bytes(DRIVER_STUDY)
    (root / "run_replication.py").write_bytes(DRIVER_REPLICATION)
    (root / "src" / "prism" / "model_screen.py").write_bytes(MODEL_SCREEN)
    (root / "src" / "prism" / "_model_screen_worker.py").write_bytes(MODEL_WORKER)
    (root / "budget_analysis.py").write_bytes(FAKE_BUDGET_ANALYSIS)
    (root / "budget_report.py").write_bytes(FAKE_BUDGET_REPORT)
    original = root / "artifacts" / "PRISM-D2-01"
    m2_acquisition = root / "artifacts" / "PRISM-M2-01" / "acquisition"
    write_d2_run(
        original,
        root,
        weights=SSDLITE_HASH,
        run_id="0123456789abcdef0123456789abcdef",
        all_low=all_low,
    )
    write_d2_run(
        m2_acquisition,
        root,
        weights=FASTERRCNN_HASH,
        run_id="fedcba9876543210fedcba9876543210",
        all_low=all_low,
    )
    meta = {
        "schema": "prism-m2-v1",
        "model": "fasterrcnn",
        "weights_sha256": FASTERRCNN_HASH,
        "protocol_sha256": sha256(M2_PROTOCOL),
        "sources": {
            "run_replication.py": sha256(DRIVER_REPLICATION),
            "src/prism/model_screen.py": sha256(MODEL_SCREEN),
            "src/prism/_model_screen_worker.py": sha256(MODEL_WORKER),
        },
    }
    (root / "artifacts" / "PRISM-M2-01" / "replication.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return {"root": root}


@pytest.fixture(scope="module", autouse=True)
def _template(tmp_path_factory):
    global TEMPLATE
    TEMPLATE = make_fixture(tmp_path_factory.mktemp("prism-b1-template"))
    yield TEMPLATE


def frames_digest(run: Path) -> str:
    digest = hashlib.sha256()
    for index in range(24):
        for view in VIEWS:
            digest.update((run / "raw" / f"{index:02d}" / f"{view}.bin").read_bytes())
    return digest.hexdigest()


def pin_values(root: Path) -> dict:
    original = root / "artifacts" / "PRISM-D2-01"
    acquisition = root / "artifacts" / "PRISM-M2-01" / "acquisition"
    return {
        "ssdlite_study": sha256((original / "study.json").read_bytes()),
        "faster_study": sha256((acquisition / "study.json").read_bytes()),
        "d2_protocol": sha256(D2_PROTOCOL),
        "original_frames": frames_digest(original),
    }


def configure_root(root: Path) -> None:
    values = pin_values(root)
    ba.ROOT = root
    ba.SSDLITE_STUDY_SHA256 = values["ssdlite_study"]
    ba.FASTERRCNN_STUDY_SHA256 = values["faster_study"]
    replication_report.ORIGINAL_STUDY_SHA256 = values["ssdlite_study"]
    replication_report.D2_PROTOCOL_SHA256 = values["d2_protocol"]
    replication_report.ORIGINAL_FRAMES_SHA256 = values["original_frames"]


def wire(monkeypatch, root: Path) -> None:
    values = pin_values(root)
    monkeypatch.setattr(ba, "ROOT", root)
    monkeypatch.setattr(ba, "SSDLITE_STUDY_SHA256", values["ssdlite_study"])
    monkeypatch.setattr(ba, "FASTERRCNN_STUDY_SHA256", values["faster_study"])
    monkeypatch.setattr(
        replication_report, "ORIGINAL_STUDY_SHA256", values["ssdlite_study"]
    )
    monkeypatch.setattr(
        replication_report, "D2_PROTOCOL_SHA256", values["d2_protocol"]
    )
    monkeypatch.setattr(
        replication_report, "ORIGINAL_FRAMES_SHA256", values["original_frames"]
    )


def report_double(calls=None, *, error=None, inspect=None):
    def build(run: Path, payload: dict) -> Path:
        run = Path(run)
        if calls is not None:
            calls.append((run, copy.deepcopy(payload)))
        if inspect is not None:
            inspect(run, payload)
        results = run / "results"
        results.mkdir(exist_ok=False)
        (results / "report.txt").write_text("synthetic report\n", encoding="utf-8")
        if error is not None:
            raise error
        return results

    return build


def run_main(root: Path, out: Path, build=None):
    calls = []
    builder = report_double(calls) if build is None else build
    rc = ba.main(
        ["--output", str(out)],
        root=root,
        progress=lambda _message: None,
        report_build=builder,
    )
    return rc, calls


def parse_bins(bins):
    parsed = {}
    for bin_record in bins:
        key = tuple(bin_record[name] for name in ba.METRICS)
        parsed[key] = parsed.get(key, 0) + bin_record["count"]
    return parsed


def reference_visibility_hist() -> dict:
    hist = {}
    selected_sets = [
        set(HIGH) | set(combo)
        for combo in itertools.combinations(MID, 3)
    ]
    assert len(selected_sets) == 4
    for selected in selected_sets:
        values = [0] * len(ba.METRICS)
        for index in range(24):
            condition = expected_cases()[index]["condition"]
            clear = condition in ("off_route", "absent")
            if index in selected:
                decision = fixed_decision(index)
                outcome = outcome_for_decision(index, decision)
                flag = True
            else:
                decision = base_decision(index)
                outcome = outcome_for_decision(index, decision)
                flag = False
            conflict = conflict_state(index)
            contact = outcome["contact"]
            other = outcome["other"]
            success = outcome["success"]
            row = (
                int(decision == "GO"),
                int(contact),
                int(other),
                int(success),
                int(decision == "HOLD" and clear),
                int(flag),
                int(decision != conflict["decision"]),
                int(contact and not conflict["contact"]),
                int(other and not conflict["other"]),
                int(conflict["success"] and not success),
                int(success and not conflict["success"]),
                int(conflict["contact"] and not contact),
            )
            for position, value in enumerate(row):
                values[position] += value
        key = tuple(values)
        hist[key] = hist.get(key, 0) + 1
    return hist


def test_default_payload_and_report_double(tmp_path, monkeypatch):
    root = TEMPLATE["root"]
    wire(monkeypatch, root)
    out = tmp_path / "out"
    calls = []
    saw_analysis = []

    def inspect(run, payload):
        assert run == out
        analysis = run / "analysis.json"
        assert analysis.is_file()
        assert json.loads(analysis.read_text(encoding="utf-8")) == payload
        saw_analysis.append(True)

    builder = report_double(calls, inspect=inspect)
    rc = ba.main(
        ["--output", str(out)],
        root=root,
        progress=lambda _message: None,
        report_build=builder,
    )
    assert rc == 0 and saw_analysis
    assert not (out / "FAILED.txt").exists()
    assert (out / "results" / "report.txt").is_file()
    assert len(calls) == 1
    run_arg, payload = calls[0]
    assert run_arg == out

    assert set(payload) == {"schema", "protocol_sha256", "sources", "models"}
    assert payload["schema"] == "prism-b1-v1"
    assert payload["protocol_sha256"] == sha256(B1_PROTOCOL)
    assert payload["sources"] == {
        "budget_analysis.py": sha256(FAKE_BUDGET_ANALYSIS),
        "budget_report.py": sha256(FAKE_BUDGET_REPORT),
    }
    assert list(payload["models"]) == ["ssdlite", "fasterrcnn"]
    expected_studies = {
        "ssdlite": sha256((root / "artifacts" / "PRISM-D2-01" / "study.json").read_bytes()),
        "fasterrcnn": sha256(
            (
                root
                / "artifacts"
                / "PRISM-M2-01"
                / "acquisition"
                / "study.json"
            ).read_bytes()
        ),
    }
    expected_blocked = {"high": 441, "mid": 3, "low": 0}
    expected_cases_list = expected_cases()
    for model_key in ("ssdlite", "fasterrcnn"):
        model = payload["models"][model_key]
        assert set(model) == {"study_sha256", "cases", "strategies"}
        assert model["study_sha256"] == expected_studies[model_key]
        assert len(model["cases"]) == 24
        for case, expected in zip(model["cases"], expected_cases_list):
            index = case["index"]
            assert index == expected["index"]
            assert set(case) == {
                "index",
                "base",
                "blocked",
                "requested",
                "left",
                "clear",
                "unchanged",
                "fixed_left",
            }
            base = base_decision(index)
            assert case["base"] == base
            assert case["blocked"] == (
                None if base == "HOLD" else expected_blocked[blocked_kind(index, False)]
            )
            assert case["requested"] is (index in REQUESTED)
            assert case["left"] == (None if base == "HOLD" else fixed_decision(index))
            assert case["clear"] is (expected["condition"] in ("off_route", "absent"))
            assert case["unchanged"] == outcome_for_decision(index, base)
            assert case["fixed_left"] == outcome_for_decision(index, fixed_decision(index))
            for outcome_key in ("contact", "other", "success"):
                assert type(case["unchanged"][outcome_key]) is bool
                assert type(case["fixed_left"][outcome_key]) is bool

        strategies = model["strategies"]
        assert set(strategies) == {"conflict_left", "visibility", "uniform"}
        for bins in strategies.values():
            assert bins
            for bin_record in bins:
                assert set(bin_record) == set(ba.BIN_FIELDS)
                for field in ba.BIN_FIELDS:
                    assert type(bin_record[field]) is int
                assert bin_record["count"] > 0
                assert bin_record["requests"] == 11

        conflict_bins = strategies["conflict_left"]
        assert len(conflict_bins) == 1
        conflict_bin = conflict_bins[0]
        assert conflict_bin["count"] == 1
        for field in ("changed", "new_contact", "new_other", "lost", "gained", "avoided"):
            assert conflict_bin[field] == 0
        states = [
            (conflict_state(index), expected_cases_list[index]["condition"])
            for index in range(24)
        ]
        assert conflict_bin["go"] == sum(1 for s, _ in states if s["decision"] == "GO")
        assert conflict_bin["contact"] == sum(1 for s, _ in states if s["contact"])
        assert conflict_bin["other"] == sum(1 for s, _ in states if s["other"])
        assert conflict_bin["success"] == sum(1 for s, _ in states if s["success"])
        assert conflict_bin["false_stop"] == sum(
            1
            for s, condition in states
            if s["decision"] == "HOLD" and condition in ("off_route", "absent")
        )

        visibility_hist = parse_bins(strategies["visibility"])
        assert visibility_hist == reference_visibility_hist()
        assert sum(visibility_hist.values()) == 4
        uniform_hist = parse_bins(strategies["uniform"])
        assert sum(uniform_hist.values()) == math.comb(19, 11) == 75582


def test_all_tied_visibility_matches_uniform(tmp_path, monkeypatch):
    fixture = make_fixture(tmp_path / "variant", all_low=True)
    root = fixture["root"]
    wire(monkeypatch, root)
    out = tmp_path / "out"
    rc, calls = run_main(root, out)
    assert rc == 0
    payload = calls[0][1]
    for model in payload["models"].values():
        visibility = model["strategies"]["visibility"]
        uniform = model["strategies"]["uniform"]
        assert visibility == uniform
        assert sum(bin_record["count"] for bin_record in visibility) == math.comb(19, 11)
        assert all(case["blocked"] in (None, 0) for case in model["cases"])


def _study_path(root: Path, run_rel: str) -> Path:
    return root / run_rel / "study.json"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _set_trace(root: Path, run_rel: str, index: int, policy: str, decision: str, view):
    study_path = _study_path(root, run_rel)
    study = _read_json(study_path)
    case = study["cases"][index]
    source_policy = "hold" if decision == "HOLD" else "unchanged"
    data = (
        root
        / run_rel
        / "raw"
        / f"{index:02d}"
        / source_policy
        / "trace.json"
    ).read_bytes()
    (
        root / run_rel / "raw" / f"{index:02d}" / policy / "trace.json"
    ).write_bytes(data)
    row = case["rows"][policy]
    row["decision"] = decision
    row["view"] = view
    row["trace_sha256"] = sha256(data)
    _write_json(study_path, study)


class _Snapshot:
    def __init__(self, paths):
        self.paths = [Path(path) for path in paths]
        self.backup = {}

    def __enter__(self):
        for path in self.paths:
            self.backup[path] = path.read_bytes() if path.exists() else None
        return self

    def __exit__(self, *exc_info):
        for path, data in self.backup.items():
            if data is None:
                if path.exists():
                    path.unlink()
            else:
                path.write_bytes(data)
        return False


def test_outcome_isolation_from_unused_policies(tmp_path, monkeypatch):
    root = TEMPLATE["root"]
    wire(monkeypatch, root)
    baseline = ba._compute_payload(root)
    new_studies = {}
    guarded_paths = []
    for run_rel in (
        "artifacts/PRISM-D2-01",
        "artifacts/PRISM-M2-01/acquisition",
    ):
        guarded_paths.append(_study_path(root, run_rel))
        for policy in ("guard", "path_visibility_left"):
            guarded_paths.append(
                root / run_rel / "raw" / "02" / policy / "trace.json"
            )
    with _Snapshot(guarded_paths):
        for run_rel in (
            "artifacts/PRISM-D2-01",
            "artifacts/PRISM-M2-01/acquisition",
        ):
            study_path = _study_path(root, run_rel)
            study = _read_json(study_path)
            case = study["cases"][2]
            for policy, decision, view in (
                ("guard", "HOLD", "left"),
                ("path_visibility_left", "GO", None),
            ):
                source_policy = "hold" if decision == "HOLD" else "unchanged"
                data = (
                    root
                    / run_rel
                    / "raw"
                    / "02"
                    / source_policy
                    / "trace.json"
                ).read_bytes()
                policy_path = root / run_rel / "raw" / "02" / policy / "trace.json"
                policy_path.write_bytes(data)
                row = case["rows"][policy]
                row["decision"] = decision
                row["view"] = view
                row["trace_sha256"] = sha256(data)
            _write_json(study_path, study)
            new_studies[run_rel] = sha256(study_path.read_bytes())
        monkeypatch.setattr(
            ba,
            "SSDLITE_STUDY_SHA256",
            new_studies["artifacts/PRISM-D2-01"],
        )
        monkeypatch.setattr(
            ba,
            "FASTERRCNN_STUDY_SHA256",
            new_studies["artifacts/PRISM-M2-01/acquisition"],
        )
        monkeypatch.setattr(
            replication_report,
            "ORIGINAL_STUDY_SHA256",
            new_studies["artifacts/PRISM-D2-01"],
        )
        mutated = ba._compute_payload(root)
    assert mutated["schema"] == baseline["schema"]
    assert mutated["protocol_sha256"] == baseline["protocol_sha256"]
    assert mutated["sources"] == baseline["sources"]
    for model_key in ("ssdlite", "fasterrcnn"):
        assert mutated["models"][model_key]["study_sha256"] != baseline["models"][model_key]["study_sha256"]
        assert mutated["models"][model_key]["cases"] == baseline["models"][model_key]["cases"]
        assert mutated["models"][model_key]["strategies"] == baseline["models"][model_key]["strategies"]


def test_reject_conflict_left_reproduction(tmp_path, monkeypatch):
    root = TEMPLATE["root"]
    wire(monkeypatch, root)
    run_rel = "artifacts/PRISM-D2-01"
    study_path = _study_path(root, run_rel)
    trace_path = root / run_rel / "raw" / "02" / "conflict_left" / "trace.json"
    with _Snapshot([study_path, trace_path]):
        _set_trace(root, run_rel, 2, "conflict_left", "HOLD", "left")
        study_bytes = _study_path(root, run_rel).read_bytes()
        monkeypatch.setattr(ba, "SSDLITE_STUDY_SHA256", sha256(study_bytes))
        monkeypatch.setattr(replication_report, "ORIGINAL_STUDY_SHA256", sha256(study_bytes))
        out = tmp_path / "out"
        rc, calls = run_main(root, out)
        assert rc == 2 and calls == []
        assert not (out / "analysis.json").exists()
        failed = (out / "FAILED.txt").read_text(encoding="utf-8")
        assert "conflict_left does not reproduce selected combination" in failed


def test_reject_same_command_trace_mismatch(tmp_path, monkeypatch):
    root = TEMPLATE["root"]
    wire(monkeypatch, root)
    run_rel = "artifacts/PRISM-D2-01"
    trace = {
        "x_m": [-0.22] * 1500 + [0.10],
        "normal_n": [0.0] * 1500,
        "other_normal_n": [0.0] * 1500,
        "other_contacts": [],
    }
    data = json.dumps(trace, separators=(",", ":"), allow_nan=False).encode("utf-8")
    study_path = _study_path(root, run_rel)
    guard_trace_path = root / run_rel / "raw" / "02" / "guard" / "trace.json"
    with _Snapshot([study_path, guard_trace_path]):
        study = _read_json(study_path)
        study["cases"][2]["rows"]["guard"]["trace_sha256"] = sha256(data)
        _write_json(study_path, study)
        guard_trace_path.write_bytes(data)
        study_bytes = study_path.read_bytes()
        monkeypatch.setattr(ba, "SSDLITE_STUDY_SHA256", sha256(study_bytes))
        monkeypatch.setattr(replication_report, "ORIGINAL_STUDY_SHA256", sha256(study_bytes))
        out = tmp_path / "out"
        rc, calls = run_main(root, out)
        assert rc == 2 and calls == []
        failed = (out / "FAILED.txt").read_text(encoding="utf-8")
        assert "trace differs for same command" in failed


@pytest.mark.parametrize(
    "mutation,expected",
    [
        ("missing_source", "budget_report.py"),
        ("ssdlite_pin", "SSDLite study.json digest"),
        ("faster_pin", "Faster R-CNN study.json digest"),
        ("m2_weights", "detector model weights mismatch"),
        ("m2_frame", "RGB frame differs from original D2"),
    ],
)
def test_reject_validation_failures(tmp_path, monkeypatch, mutation, expected):
    root = TEMPLATE["root"]
    wire(monkeypatch, root)
    m2_run = root / "artifacts" / "PRISM-M2-01" / "acquisition"
    m2_out = m2_run / "raw" / "00" / "base.out"
    m2_frame = m2_run / "raw" / "00" / "base.bin"
    source_path = root / "budget_report.py"
    if mutation == "missing_source":
        paths = [source_path]
    elif mutation == "m2_weights":
        paths = [m2_out]
    elif mutation == "m2_frame":
        paths = [m2_frame, m2_out]
    else:
        paths = []
    with _Snapshot(paths):
        if mutation == "missing_source":
            source_path.unlink()
        elif mutation == "ssdlite_pin":
            monkeypatch.setattr(ba, "SSDLITE_STUDY_SHA256", "0" * 64)
        elif mutation == "faster_pin":
            monkeypatch.setattr(ba, "FASTERRCNN_STUDY_SHA256", "0" * 64)
        elif mutation == "m2_weights":
            data = _read_json(m2_out)
            data["provenance"]["weights_sha256"] = SSDLITE_HASH
            m2_out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        elif mutation == "m2_frame":
            original_frame = bytearray(m2_frame.read_bytes())
            original_frame[-1] ^= 1
            new_frame = bytes(original_frame)
            m2_frame.write_bytes(new_frame)
            data = _read_json(m2_out)
            data["pixel_sha256"] = sha256(new_frame[len(HEADER):])
            m2_out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        out = tmp_path / "out"
        rc, calls = run_main(root, out)
        assert rc == 2 and calls == []
        assert not (out / "results").exists()
        assert not (out / "analysis.json").exists()
        failed = (out / "FAILED.txt").read_text(encoding="utf-8")
        assert "status: FAILED" in failed
        assert expected in failed


def test_report_failure_preserves_analysis_and_partial_results(tmp_path, monkeypatch):
    root = TEMPLATE["root"]
    wire(monkeypatch, root)
    out = tmp_path / "out"

    def failing_build(run, payload):
        results = run / "results"
        results.mkdir(exist_ok=False)
        (results / "partial.txt").write_text("partial\n", encoding="utf-8")
        raise RuntimeError("synthetic report failure")

    rc = ba.main(
        ["--output", str(out)],
        root=root,
        progress=lambda _message: None,
        report_build=failing_build,
    )
    assert rc == 2
    analysis = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert analysis["schema"] == "prism-b1-v1"
    assert (out / "results" / "partial.txt").is_file()
    failed = (out / "FAILED.txt").read_text(encoding="utf-8")
    assert "RuntimeError: synthetic report failure" in failed
    assert str(root) not in failed
    assert not str(out).endswith("FAILED.txt")


def test_existing_output_refused_untouched(tmp_path, monkeypatch):
    root = TEMPLATE["root"]
    wire(monkeypatch, root)
    out = tmp_path / "out"
    out.mkdir()
    marker = out / "marker.txt"
    marker.write_text("keep\n", encoding="utf-8")
    calls = []
    rc = ba.main(
        ["--output", str(out)],
        root=root,
        progress=lambda _message: None,
        report_build=report_double(calls),
    )
    assert rc == 2 and calls == []
    assert marker.read_text(encoding="utf-8") == "keep\n"
    assert sorted(path.name for path in out.iterdir()) == ["marker.txt"]


def test_lazy_report_import_fresh_isolated_subprocess(tmp_path):
    code = """
import sys
from pathlib import Path
repo = Path(sys.argv[1])
tmp = Path(sys.argv[2])
sys.path.insert(0, str(repo / "tests"))
import test_budget_analysis as helper
assert "budget_report" not in sys.modules, "budget_report imported at helper import"
assert "budget_analysis" in sys.modules
root = helper.make_fixture(tmp / "synthetic")["root"]
helper.configure_root(root)
out = tmp / "out"
rc, _calls = helper.run_main(root, out, build=helper.report_double())
assert "budget_report" not in sys.modules, "budget_report imported during dispatch"
assert rc == 0
assert (out / "analysis.json").is_file()
assert (out / "results" / "report.txt").is_file()
print("ok")
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-u",
            "-c",
            code,
            str(ROOT),
            str(tmp_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip().splitlines()[-1] == "ok"


def test_cli_help_and_isolation():
    script = str(ROOT / "budget_analysis.py")
    ok = subprocess.run(
        [sys.executable, "-I", "-B", "-u", script, "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ok.returncode == 0
    assert "--output" in ok.stdout
    bad = subprocess.run(
        [sys.executable, "-B", "-u", script, "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert bad.returncode == 2
    assert "requires isolated mode" in bad.stderr
