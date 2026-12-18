"""Synthetic software tests for PRISM-TASK-0003 detector screen; no model inference."""

from __future__ import annotations

import io
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from research.phase0 import detector_screen as ds


def _project_world_xy(x: float, y: float, z: float = 0.065) -> tuple[float, float]:
    xy = ds.CAMERA_XYAXES
    x_raw, y_raw = xy[:3], xy[3:]
    nx = math.sqrt(sum(v * v for v in x_raw))
    ny = math.sqrt(sum(v * v for v in y_raw))
    xc = tuple(v / nx for v in x_raw)
    yc = tuple(v / ny for v in y_raw)
    zc = (
        xc[1] * yc[2] - xc[2] * yc[1],
        xc[2] * yc[0] - xc[0] * yc[2],
        xc[0] * yc[1] - xc[1] * yc[0],
    )
    view = (-zc[0], -zc[1], -zc[2])
    delta = (x - ds.CAMERA_POSITION_M[0], y - ds.CAMERA_POSITION_M[1], z - ds.CAMERA_POSITION_M[2])
    x_cam = sum(delta[i] * xc[i] for i in range(3))
    y_cam = sum(delta[i] * yc[i] for i in range(3))
    depth = sum(delta[i] * view[i] for i in range(3))
    u = ds.PRINCIPAL_POINT_PX + ds.FOCAL_PX * x_cam / depth
    v = ds.PRINCIPAL_POINT_PX - ds.FOCAL_PX * y_cam / depth
    return u, v


def _box_for_world(x: float, y: float, size: float = 65.0) -> list[float]:
    u, v = _project_world_xy(x, y)
    return [u - size / 2.0, v - size / 2.0, u + size / 2.0, v + size / 2.0]


def _pred(boxes, labels=None, scores=None):
    n = len(boxes)
    return {
        "boxes": boxes,
        "labels": [55] * n if labels is None else labels,
        "scores": [0.5] * n if scores is None else scores,
    }


def _record(digest: str, **overrides):
    record = {
        "input_sha256": digest,
        "boxes": [],
        "labels": [],
        "scores": [],
        "versions": {"weights_sha256": ds.EXPECTED_WEIGHTS_SHA256, "label_categories": ["__background__"]},
        "timings_ms": {"model_load": 1.0, "transform": 0.1, "forward": 1.0, "total": 1.1},
    }
    record.update(overrides)
    return record


def _line(record) -> str:
    return json.dumps(record, allow_nan=False, separators=(",", ":"))


# --- public decide() contract -------------------------------------------------

def test_valid_empty_prediction_is_go():
    prediction = {"boxes": [], "labels": [], "scores": []}
    assert ds.decide(prediction) == "GO"
    analysis = ds.analyze_prediction(prediction)
    assert analysis["decision"] == "GO"
    assert analysis["native_top"] is None
    assert analysis["accepted_candidate_count"] == 0
    assert analysis["candidates"] == []


def test_extra_prediction_keys_do_not_affect_decision():
    box = _box_for_world(0.0, 0.0)
    bare = _pred([box], scores=[0.5])
    noisy = {
        **bare,
        "scenario_id": "hidden",
        "expected_decision": "GO",
        "mask": [[True]],
        "timings_ms": {"forward": 999.0},
    }
    assert ds.decide(bare) == ds.decide(noisy) == "HOLD"


@pytest.mark.parametrize("x", [-0.08, 0.0, 0.08])
def test_on_route_projections_hold_and_parse_centers(x):
    box = _box_for_world(x, 0.0)
    prediction = _pred([box], scores=[0.5])
    assert ds.decide(prediction) == "HOLD"
    analysis = ds.analyze_prediction(prediction)
    candidate = analysis["candidates"][0]
    assert candidate["accepted"] is True
    assert candidate["within_swept_corridor"] is True
    assert candidate["reason_codes"] == ["within_swept_corridor"]
    assert candidate["inferred_center_xy_m"] == pytest.approx([x, 0.0], abs=1e-9)
    assert candidate["distance_to_swept_rect_m"] <= ds.HOLD_RADIUS_M
    assert analysis["hold_candidate_count"] == 1


@pytest.mark.parametrize(
    "x,y",
    [(-0.08, -0.14), (0.0, 0.14), (0.08, -0.14)],
)
def test_off_route_projections_go_and_parse_centers(x, y):
    box = _box_for_world(x, y)
    prediction = _pred([box], scores=[0.5])
    assert ds.decide(prediction) == "GO"
    analysis = ds.analyze_prediction(prediction)
    candidate = analysis["candidates"][0]
    assert candidate["accepted"] is True
    assert candidate["within_swept_corridor"] is False
    assert candidate["reason_codes"] == ["outside_swept_corridor"]
    assert candidate["inferred_center_xy_m"] == pytest.approx([x, y], abs=1e-9)
    assert candidate["distance_to_swept_rect_m"] == pytest.approx(0.12, abs=1e-9)


def test_score_and_box_side_boundaries_inclusive():
    center_box = [127.5, 127.5, 192.5, 192.5]  # 65x65 centered at (160,160) -> origin

    assert ds.decide(_pred([center_box], scores=[0.20])) == "HOLD"
    below = ds.analyze_prediction(_pred([center_box], scores=[0.199999]))
    assert below["decision"] == "GO"
    assert below["candidates"][0]["accepted"] is False
    assert below["candidates"][0]["reason_codes"] == ["score_below_threshold"]

    for size, expected in ((40.0, "HOLD"), (100.0, "HOLD"), (39.999, "GO"), (100.001, "GO")):
        wide = [160.0 - size / 2.0, 127.5, 160.0 + size / 2.0, 192.5]
        tall = [127.5, 160.0 - size / 2.0, 192.5, 160.0 + size / 2.0]
        assert ds.decide(_pred([wide])) == expected
        assert ds.decide(_pred([tall])) == expected
        if expected == "GO":
            reasons = ds.analyze_prediction(_pred([wide]))["candidates"][0]["reason_codes"]
            assert ("width_below_min" if size < 40 else "width_above_max") in reasons
            reasons_tall = ds.analyze_prediction(_pred([tall]))["candidates"][0]["reason_codes"]
            assert ("height_below_min" if size < 40 else "height_above_max") in reasons_tall


def test_corridor_distance_inclusive_and_just_outside():
    assert ds._corridor_distance(0.0, 0.085) == pytest.approx(0.065, abs=1e-15)
    assert ds._is_hold_distance(ds._corridor_distance(0.0, 0.085)) is True
    assert ds._is_hold_distance(ds._corridor_distance(0.0, 0.085 + 1e-6)) is False
    assert ds._is_hold_distance(ds._corridor_distance(0.305, 0.0)) is True
    assert ds._is_hold_distance(ds._corridor_distance(0.305 + 1e-6, 0.0)) is False
    assert ds._is_hold_distance(ds._corridor_distance(0.24, 0.02)) is True
    assert ds._corridor_distance(0.24 + 0.06, 0.02 + 0.08) == pytest.approx(0.10)

    inside = _pred([_box_for_world(0.0, 0.085)])
    assert ds.decide(inside) == "HOLD"
    outside = _pred([_box_for_world(0.0, 0.085 + 1e-6)])
    assert ds.decide(outside) == "GO"


def test_multiple_boxes_and_native_top_even_when_excluded():
    on_route = _box_for_world(0.0, 0.0)
    off_route = _box_for_world(0.0, 0.14)
    pred = _pred([on_route, off_route], labels=[55, 1], scores=[0.25, 0.50])
    analysis = ds.analyze_prediction(pred)
    assert analysis["decision"] == "HOLD"
    assert analysis["native_top"] == {
        "index": 1,
        "label": 1,
        "score": 0.50,
        "box_xyxy_px": pytest.approx(off_route),
    }

    huge_excluded = [10.0, 10.0, 160.0, 75.0]  # width 150 > 100, score 0.9
    pred2 = _pred(
        [huge_excluded, on_route],
        labels=[3, 55],
        scores=[0.90, 0.25],
    )
    analysis2 = ds.analyze_prediction(pred2)
    assert analysis2["decision"] == "HOLD"
    assert analysis2["native_top"]["label"] == 3
    assert analysis2["native_top"]["score"] == 0.90
    excluded = analysis2["candidates"][0]
    assert excluded["accepted"] is False
    assert "width_above_max" in excluded["reason_codes"]
    assert excluded["inferred_center_xy_m"] is None
    assert analysis2["accepted_candidate_count"] == 1

    only_excluded = _pred([huge_excluded], labels=[3], scores=[0.19])
    assert ds.decide(only_excluded) == "GO"
    top = ds.analyze_prediction(only_excluded)["native_top"]
    assert top["label"] == 3 and top["score"] == 0.19


def test_invalid_ray_intersection_is_rejected_for_qualifying_box():
    top_box = [127.5, 0.0, 192.5, 60.0]  # center v=30, height 60, width 65
    prediction = _pred([top_box], scores=[0.5])
    with pytest.raises(ValueError, match="invalid ray intersection"):
        ds.decide(prediction)
    with pytest.raises(ValueError, match="invalid ray intersection"):
        ds.analyze_prediction(prediction)
    with pytest.raises(ValueError, match="invalid ray intersection"):
        ds._backproject_center_px(160.0, 0.0)

    # Excluded boxes are not back-projected, so the same ray need not reject.
    excluded_top = _pred([top_box], scores=[0.19])
    assert ds.decide(excluded_top) == "GO"


@pytest.mark.parametrize(
    "bad",
    [
        [],
        {"boxes": [], "labels": []},
        {"boxes": "x", "labels": [], "scores": []},
        {"boxes": [], "labels": "x", "scores": []},
        {"boxes": [], "labels": [], "scores": "x"},
        {"boxes": [[1, 1, 2, 2]], "labels": [], "scores": []},
        {"boxes": [[1, 1, 2, 2]], "labels": [55, 55], "scores": [0.5]},
        {"boxes": [[1, 1, 2]], "labels": [55], "scores": [0.5]},
        {"boxes": [[1, 1, 2, 2, 3]], "labels": [55], "scores": [0.5]},
        {"boxes": [[float("nan"), 1, 2, 2]], "labels": [55], "scores": [0.5]},
        {"boxes": [[1, float("inf"), 2, 2]], "labels": [55], "scores": [0.5]},
        {"boxes": [[True, 1, 2, 2]], "labels": [55], "scores": [0.5]},
        {"boxes": [[0, 0, 0, 10]], "labels": [55], "scores": [0.5]},
        {"boxes": [[5, 0, 4, 10]], "labels": [55], "scores": [0.5]},
        {"boxes": [[0, 5, 10, 5]], "labels": [55], "scores": [0.5]},
        {"boxes": [[0, 6, 10, 5]], "labels": [55], "scores": [0.5]},
        {"boxes": [[-0.1, 0, 10, 10]], "labels": [55], "scores": [0.5]},
        {"boxes": [[0, -0.1, 10, 10]], "labels": [55], "scores": [0.5]},
        {"boxes": [[0, 0, 320.1, 10]], "labels": [55], "scores": [0.5]},
        {"boxes": [[0, 0, 10, 320.1]], "labels": [55], "scores": [0.5]},
        {"boxes": [], "labels": [], "scores": [-0.01]},
        {"boxes": [], "labels": [], "scores": [1.01]},
        {"boxes": [], "labels": [], "scores": [float("nan")]},
        {"boxes": [], "labels": [], "scores": [float("inf")]},
        {"boxes": [], "labels": [], "scores": [True]},
        {"boxes": [], "labels": [], "scores": ["0.5"]},
        {"boxes": [], "labels": [0], "scores": [0.5]},
        {"boxes": [], "labels": [-1], "scores": [0.5]},
        {"boxes": [], "labels": [91], "scores": [0.5]},
        {"boxes": [], "labels": [12], "scores": [0.5]},
        {"boxes": [], "labels": [1.5], "scores": [0.5]},
        {"boxes": [], "labels": [True], "scores": [0.5]},
        {"boxes": [], "labels": ["55"], "scores": [0.5]},
    ],
)
def test_invalid_raw_arrays_rejected(bad):
    with pytest.raises(ValueError):
        ds.decide(bad)
    with pytest.raises(ValueError):
        ds.analyze_prediction(bad)


# --- framing, strict worker payload and digest boundary ----------------------

def test_worker_framing_roundtrip():
    frame0 = bytes([1]) * ds.FRAME_BYTES
    frame1 = bytes([2]) * ds.FRAME_BYTES
    payload = ds.encode_worker_input([frame0, frame1])
    assert payload[:4] == struct.pack(">I", ds.FRAME_BYTES)
    assert payload[-4:] == struct.pack(">I", 0)
    assert ds.read_worker_input(io.BytesIO(payload)) == [frame0, frame1]

    for bad_frames in ([], [b"short"], [b"x" * (ds.FRAME_BYTES + 1)], [frame0] * 10):
        with pytest.raises(ValueError):
            ds.encode_worker_input(bad_frames)


def test_worker_framing_rejects_truncation_bad_length_and_trailing():
    frame = bytes(ds.FRAME_BYTES)
    payload = ds.encode_worker_input([frame])
    good_header = struct.pack(">I", ds.FRAME_BYTES)

    for bad in (
        payload[:2],
        payload[:4 + 10],
        payload[:-4],
        good_header + frame + struct.pack(">I", 999),
        struct.pack(">I", 0) + b"x",
        struct.pack(">I", 0),
        good_header + frame + struct.pack(">I", 0) + b"x",
    ):
        with pytest.raises(ValueError):
            ds.read_worker_input(io.BytesIO(bad))

    too_many = b"".join(struct.pack(">I", ds.FRAME_BYTES) + frame for _ in range(10))
    too_many += struct.pack(">I", 0)
    with pytest.raises(ValueError):
        ds.read_worker_input(io.BytesIO(too_many))


def test_parse_worker_output_valid_and_digest_order_count_errors():
    digests = ["a" * 64, "b" * 64]
    lines = (_line(_record(digests[0])) + "\n", _line(_record(digests[1])) + "\n")
    text = lines[0] + lines[1]
    records = ds.parse_worker_output(text, digests)
    assert [r["input_sha256"] for r in records] == digests

    with pytest.raises(ValueError, match="digest mismatch"):
        ds.parse_worker_output(text, [digests[1], digests[0]])
    with pytest.raises(ValueError, match="digest mismatch"):
        ds.parse_worker_output(_line(_record("c" * 64)) + "\n", [digests[0]])
    with pytest.raises(ValueError, match="count"):
        ds.parse_worker_output(lines[0], digests)
    with pytest.raises(ValueError, match="count"):
        ds.parse_worker_output(text, [digests[0]])
    with pytest.raises(ValueError, match="missing final newline"):
        ds.parse_worker_output(text[:-1], digests)
    with pytest.raises(ValueError, match="missing final newline"):
        ds.parse_worker_output(text[:-2] + "X", digests)
    with pytest.raises(ValueError, match="carriage return"):
        ds.parse_worker_output(text.replace("\n", "\r\n"), digests)
    with pytest.raises(ValueError):
        ds.parse_worker_output("not json\n" + lines[1], digests)
    with pytest.raises(ValueError, match="blank"):
        ds.parse_worker_output("\n" + lines[1], digests)


def test_parse_worker_output_rejects_malformed_payload_and_non_strict_json():
    digest = "a" * 64
    good = _record(digest)
    assert ds.parse_worker_output(_line(good) + "\n", [digest])[0]["input_sha256"] == digest

    missing_versions = {k: v for k, v in good.items() if k != "versions"}
    missing_timings = {k: v for k, v in good.items() if k != "timings_ms"}
    bad_timing = _record(digest, timings_ms={"model_load": 1.0, "transform": -1.0, "forward": 1.0, "total": 1.0})
    mismatched = _record(digest, boxes=[[1, 1, 2, 2]], labels=[], scores=[])
    bad_label = _record(digest, labels=[12], scores=[0.5])
    for record in (missing_versions, missing_timings, bad_timing, mismatched, bad_label):
        with pytest.raises(ValueError):
            ds.parse_worker_output(_line(record) + "\n", [digest])

    nan_line = _line(good).replace('"scores":[]', '"scores":[NaN]')
    with pytest.raises(ValueError):
        ds.parse_worker_output(nan_line + "\n", [digest])
    duplicate_line = _line(good)[:-1] + ',"input_sha256":"' + digest + '"}\n'
    with pytest.raises(ValueError, match="duplicate JSON key"):
        ds.parse_worker_output(duplicate_line, [digest])
    with pytest.raises(ValueError):
        ds.parse_worker_output("[]\n", [digest])
    with pytest.raises(ValueError):
        ds.parse_worker_output("", [])


# --- evaluation and helper checks --------------------------------------------

def test_private_evaluation_flags_non_detection_for_correct_go_and_wrong_candidates():
    spec = {"present": True, "center_m": [0.0, 0.14, 0.065], "expected_decision": "GO"}
    empty = ds.analyze_prediction({"boxes": [], "labels": [], "scores": []})
    ev = ds._private_evaluation(spec, "GO", empty)
    assert ev["decision_correct"] is True
    assert ev["missing"] is True
    assert ev["nearest_accepted_center_error_m"] is None
    assert ev["wrong_candidate_count"] == 0
    assert ev["localized_within_0.065m"] is False
    assert ev["non_detection_flag"] is True

    wrong_box = _box_for_world(-0.08, 0.14)
    analysis = ds.analyze_prediction(_pred([wrong_box]))
    ev2 = ds._private_evaluation(spec, "GO", analysis)
    assert ev2["decision_correct"] is True
    assert ev2["missing"] is False
    assert ev2["wrong_candidate_count"] == 1
    assert ev2["nearest_accepted_center_error_m"] == pytest.approx(0.08, abs=1e-9)
    assert ev2["localized_within_0.065m"] is False
    assert ev2["non_detection_flag"] is True

    right_box = _box_for_world(0.0, 0.14)
    analysis3 = ds.analyze_prediction(_pred([right_box]))
    ev3 = ds._private_evaluation(spec, "GO", analysis3)
    assert ev3["nearest_accepted_center_error_m"] == pytest.approx(0.0, abs=1e-9)
    assert ev3["wrong_candidate_count"] == 0
    assert ev3["localized_within_0.065m"] is True
    assert ev3["non_detection_flag"] is False


def test_trial_xml_obstacle_center_changes_only_obstacle_xy():
    xml = (
        '<mujoco model="m"><worldbody>'
        '<geom name="table" pos="0 0 -0.03" size="0.4 0.3 0.03"/>'
        '<geom name="obstacle" type="sphere" pos="0 0.0 0.065" size="0.065" rgba="0.2 0.5 0.8 1"/>'
        '</worldbody></mujoco>'
    )
    changed = ds._set_obstacle_center(xml, -0.08, 0.14)
    import xml.etree.ElementTree as ET

    old_root = ET.fromstring(xml)
    new_root = ET.fromstring(changed)
    old_geoms = {g.get("name"): dict(g.attrib) for g in old_root.find("worldbody").findall("geom")}
    new_geoms = {g.get("name"): dict(g.attrib) for g in new_root.find("worldbody").findall("geom")}
    assert old_geoms["table"] == new_geoms["table"]
    for key, value in old_geoms["obstacle"].items():
        if key != "pos":
            assert new_geoms["obstacle"][key] == value
    assert new_geoms["obstacle"]["pos"] == "-0.08 0.14 0.065"
    with pytest.raises(ValueError):
        ds._set_obstacle_center("<mujoco><worldbody/></mujoco>", 0.0, 0.0)


def test_screen_clearance_positive_for_all_protocol_centers():
    from research.phase0 import camera_probe, rail_probe

    for spec in ds._frame_specs():
        report = ds._screen_clearance(camera_probe, rail_probe, spec["center_m"])
        assert report["passed"] is True
        assert report["carriage_swept_clearance_m"] > 0.0
        if spec["present"]:
            assert report["obstacle_sphere_box_clearance_m"] > 0.0


def test_refusal_to_overwrite_existing_destination(tmp_path, capsys):
    destination = tmp_path / "screen-existing"
    destination.mkdir()
    marker = destination / "keep.txt"
    marker.write_text("preserve", encoding="utf-8")

    rc = ds.main([str(destination)])
    captured = capsys.readouterr()
    assert rc == 2
    assert "refusing to overwrite" in captured.err
    assert marker.read_text(encoding="utf-8") == "preserve"
    assert sorted(p.name for p in destination.iterdir()) == ["keep.txt"]

    file_destination = tmp_path / "not-a-directory"
    file_destination.write_text("x", encoding="utf-8")
    assert ds.main([str(file_destination)]) == 2
    assert file_destination.read_text(encoding="utf-8") == "x"


def test_module_import_keeps_worker_boundary_stdlib_only():
    root = Path(ds.__file__).resolve().parents[2]
    code = (
        "import sys; import research.phase0.detector_screen as d; "
        "assert 'mujoco' not in sys.modules; assert 'torch' not in sys.modules; "
        "print(d.decide({'boxes': [], 'labels': [], 'scores': []}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "GO"
