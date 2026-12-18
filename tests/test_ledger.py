"""PRISM-TASK-0013 interruption-safe serial ledger controls (synthetic fixtures only)."""

from __future__ import annotations

import copy
import errno
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import prism.ledger as ledger
from prism.ledger import LedgerBusy, LedgerCapacityError, LedgerError, inspect_run, run

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _unit(label: str) -> str:
    return _sha(f"unit:{label}".encode())


def _digest(label: str) -> str:
    return _sha(f"digest:{label}".encode())


def _plan(units: int = 3, budget: int = 200_000, run_id: str = "synthetic-run") -> dict:
    return {
        "run_id": run_id,
        "split": "development",
        "config_sha256": _digest("config"),
        "code_sha256": _digest("code"),
        "environment_sha256": _digest("env"),
        "model_sha256": _digest("model"),
        "units": [_unit(f"u{i}") for i in range(units)],
        "budget_bytes": budget,
    }


def _canonical(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def _snapshot(root: Path) -> dict:
    out = {}
    if not root.exists():
        return out
    for path in sorted(root.rglob("*")):
        st = os.lstat(path)
        rel = path.relative_to(root).as_posix()
        if os.path.isdir(path):
            out[rel] = ("dir", None, None)
        else:
            out[rel] = ("file", path.read_bytes(), st.st_mtime_ns)
    return out


def _child_env() -> dict:
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONPATH", None)
    return env


def _child_prefix() -> str:
    return (
        "import errno, hashlib, json, os, sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(SRC)!r})\n"
        "import prism.ledger as L\n"
    )


def _child_script(body: str) -> str:
    return _child_prefix() + body


def test_normal_completion_evidence_invariants_and_repeated_noop(tmp_path: Path):
    plan = _plan(units=3)
    root = tmp_path / "ledger"
    calls = []
    seen = []

    def work(pos: int, directory: Path) -> None:
        calls.append(pos)
        assert directory.is_dir()
        assert directory.parent.name == "evidence"
        assert directory.name == f"{pos:06d}"
        assert list(directory.iterdir()) == []
        seen.append(pos)
        (directory / "a.txt").write_bytes(f"alpha-{pos}".encode())
        (directory / "b.bin").write_bytes(bytes([pos, 0, 255]) * 2)

    report = run(root, plan, work)
    assert calls == [0, 1, 2]
    assert seen == [0, 1, 2]
    assert report["schema"] == "prism-ledger-report-v1"
    assert report["run_id"] == plan["run_id"]
    assert report["split"] == "development"
    assert report["plan"]["units"] == plan["units"]
    assert report["plan"]["budget_bytes"] == 200_000
    assert report["plan_sha256"] == _sha(_canonical(plan))
    assert report["invocation_count"] == 1
    assert report["counts"] == {
        "planned": 3,
        "started": 3,
        "completed": 3,
        "failed": 0,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 0,
    }
    for pos, unit in enumerate(report["units"]):
        assert unit["position"] == pos
        assert unit["unit_sha256"] == plan["units"][pos]
        assert unit["status"] == "completed"
        assert unit["invocation"] == 1
        assert unit["diagnostic"] is None
        assert [e["path"] for e in unit["evidence"]] == [
            f"evidence/{pos:06d}/a.txt",
            f"evidence/{pos:06d}/b.bin",
        ]
        assert unit["evidence"][0]["bytes"] == len(f"alpha-{pos}".encode())
        assert unit["evidence"][0]["sha256"] == _sha(f"alpha-{pos}".encode())
        assert unit["evidence"][1]["bytes"] == 6
        assert unit["evidence"][1]["sha256"] == _sha(bytes([pos, 0, 255]) * 2)
    assert (root / ".lock").is_file()

    before = _snapshot(root)
    inspected = inspect_run(root, plan)
    assert inspected == report
    assert _snapshot(root) == before

    def forbidden(*_args):
        raise AssertionError("sealed ledger must not call work")

    again = run(root, plan, forbidden)
    assert again == report
    assert [p.name for p in (root / "invocations").iterdir()] == ["000001.json"]
    assert _snapshot(root) == before


def test_inspect_fresh_and_empty_root_is_read_only(tmp_path: Path):
    plan = _plan(units=2)
    missing = tmp_path / "missing"
    report = inspect_run(missing, plan)
    assert not missing.exists()
    assert report["invocation_count"] == 0
    assert report["counts"] == {
        "planned": 2,
        "started": 0,
        "completed": 0,
        "failed": 0,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 2,
    }
    assert [u["status"] for u in report["units"]] == ["unstarted", "unstarted"]
    empty = tmp_path / "empty"
    empty.mkdir()
    assert inspect_run(empty, plan) == report
    assert list(empty.iterdir()) == []


def test_ordinary_exception_with_partial_output_continues_and_no_retry(tmp_path: Path):
    plan = _plan(units=3)
    root = tmp_path / "ledger"
    calls = []

    def work(pos: int, directory: Path) -> None:
        calls.append(pos)
        if pos == 0:
            (directory / "partial.bin").write_bytes(b"half-written")
            raise ValueError("unit boom")
        if pos == 1:
            (directory / "ok.txt").write_text("good", encoding="utf-8")
            return
        raise LookupError("missing synthetic input")

    report = run(root, plan, work)
    assert calls == [0, 1, 2]
    assert report["counts"] == {
        "planned": 3,
        "started": 3,
        "completed": 1,
        "failed": 2,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 0,
    }
    first, second, third = report["units"]
    assert first["status"] == "failed"
    assert first["diagnostic"] == {"type": "ValueError", "reason": "unit boom"}
    assert first["evidence"] == [
        {
            "path": "evidence/000000/partial.bin",
            "bytes": len(b"half-written"),
            "sha256": _sha(b"half-written"),
        }
    ]
    assert (root / "evidence/000000/partial.bin").read_bytes() == b"half-written"
    assert second["status"] == "completed" and second["diagnostic"] is None
    assert third["status"] == "failed"
    assert third["diagnostic"]["type"] == "LookupError"
    assert third["evidence"] == []
    assert report["counts"]["completed"] < report["counts"]["planned"]

    def forbidden(*_args):
        raise AssertionError("failed units must not be retried")

    assert run(root, plan, forbidden) == report


def test_success_requires_at_least_one_evidence_file(tmp_path: Path):
    plan = _plan(units=2)
    root = tmp_path / "ledger"
    calls = []

    def work(pos: int, directory: Path) -> None:
        calls.append(pos)
        if pos == 1:
            (directory / "e.bin").write_bytes(b"e")

    report = run(root, plan, work)
    assert calls == [0, 1]
    assert report["counts"]["completed"] == 1
    assert report["counts"]["failed"] == 1
    assert report["units"][0]["status"] == "failed"
    assert report["units"][0]["diagnostic"] == {
        "type": "NoEvidence",
        "reason": "work returned without creating any evidence file",
    }
    assert report["units"][0]["evidence"] == []
    assert report["units"][1]["status"] == "completed"


@pytest.mark.parametrize("kind", ["enospc", "disk-full-win", "memory"])
def test_capacity_exception_from_work_stops_further_work_and_never_completes(tmp_path: Path, kind: str):
    plan = _plan(units=2)
    root = tmp_path / "ledger"
    calls = []

    def work(pos: int, directory: Path) -> None:
        calls.append(pos)
        (directory / "partial.bin").write_bytes(b"partial-capacity")
        if kind == "enospc":
            raise OSError(errno.ENOSPC, "synthetic disk full")
        if kind == "disk-full-win":
            exc = OSError("synthetic handle disk full")
            exc.winerror = 39
            raise exc
        raise MemoryError("synthetic memory exhausted")

    with pytest.raises((OSError, MemoryError)) as caught:
        run(root, plan, work)
    assert calls == [0]
    if kind == "enospc":
        assert caught.value.errno == errno.ENOSPC
    report = inspect_run(root, plan)
    assert report["counts"] == {
        "planned": 2,
        "started": 1,
        "completed": 0,
        "failed": 1,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 1,
    }
    unit = report["units"][0]
    assert unit["status"] == "failed"
    assert unit["diagnostic"]["type"] in {"OSError", "MemoryError"}
    assert unit["evidence"][0]["path"] == "evidence/000000/partial.bin"
    assert (root / "evidence/000000/partial.bin").read_bytes() == b"partial-capacity"


@pytest.mark.parametrize("err_no", [errno.EIO, errno.EROFS, errno.ENOENT])
def test_callback_os_io_failures_are_fatal_and_propagate(tmp_path: Path, err_no: int):
    plan = _plan(units=2)
    root = tmp_path / "ledger"
    calls = []

    def work(pos: int, directory: Path) -> None:
        calls.append(pos)
        (directory / "partial.bin").write_bytes(b"partial-io")
        raise OSError(err_no, "synthetic OS I/O failure")

    with pytest.raises(OSError) as caught:
        run(root, plan, work)
    assert caught.value.errno == err_no
    assert calls == [0]
    report = inspect_run(root, plan)
    assert report["counts"] == {
        "planned": 2,
        "started": 1,
        "completed": 0,
        "failed": 1,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 1,
    }
    assert report["units"][0]["status"] == "failed"
    assert report["units"][0]["diagnostic"] == {"type": type(caught.value).__name__, "reason": str(caught.value)}
    assert report["units"][0]["evidence"] == [
        {
            "path": "evidence/000000/partial.bin",
            "bytes": len(b"partial-io"),
            "sha256": _sha(b"partial-io"),
        }
    ]
    assert report["units"][1]["status"] == "unstarted"


def test_oversized_completed_metadata_leaves_pending_without_budget_growth(tmp_path: Path):
    plan = _plan(units=2, budget=8000)
    root = tmp_path / "ledger"
    calls = []

    def work(pos: int, directory: Path) -> None:
        calls.append(pos)
        if pos == 0:
            for index in range(70):
                (directory / f"f{index:02d}").write_bytes(b"")
            (directory / "last.bin").write_bytes(b"ab")
        else:
            raise AssertionError("second callback must not run")

    with pytest.raises(LedgerCapacityError) as caught:
        run(root, plan, work)
    assert "terminal metadata" in str(caught.value)
    assert calls == [0]
    assert not (root / "terminals/000000.json").exists()
    assert (root / "evidence/000000/last.bin").read_bytes() == b"ab"
    for index in range(70):
        assert (root / f"evidence/000000/f{index:02d}").read_bytes() == b""
    before = _snapshot(root)
    before_bytes = sum(len(blob) for kind, blob, _mtime in before.values() if kind == "file")
    assert before_bytes < 8000
    pending = inspect_run(root, plan)
    assert pending["units"][0]["status"] == "pending"
    assert pending["counts"] == {
        "planned": 2,
        "started": 1,
        "completed": 0,
        "failed": 0,
        "interrupted": 0,
        "pending": 1,
        "unstarted": 1,
    }
    assert _snapshot(root) == before

    resumed_calls = []

    def resume_work(pos: int, directory: Path) -> None:
        resumed_calls.append(pos)

    for _attempt in range(2):
        with pytest.raises(LedgerCapacityError):
            run(root, plan, resume_work)
        assert resumed_calls == []
        assert _snapshot(root) == before
        assert not (root / "invocations/000002.json").exists()
        assert not (root / "terminals/000000.json").exists()
    assert inspect_run(root, plan) == pending


def test_huge_ordinary_exception_reason_chained_when_failure_cannot_be_sealed(tmp_path: Path):
    plan = _plan(units=2, budget=8000)
    root = tmp_path / "ledger"
    calls = []
    reason = "E" * 10000

    def work(pos: int, directory: Path) -> None:
        calls.append(pos)
        if pos == 0:
            (directory / "two.bin").write_bytes(b"ab")
            raise RuntimeError(reason)
        raise AssertionError("second callback must not run")

    with pytest.raises(LedgerCapacityError) as caught:
        run(root, plan, work)
    assert calls == [0]
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert str(caught.value.__cause__) == reason
    assert not (root / "terminals/000000.json").exists()
    assert (root / "evidence/000000/two.bin").read_bytes() == b"ab"
    pending = inspect_run(root, plan)
    assert pending["units"][0]["status"] == "pending"
    assert pending["counts"]["pending"] == 1
    assert pending["counts"]["failed"] == 0
    assert pending["counts"]["completed"] == 0
    snapshot = _snapshot(root)
    size = sum(len(blob) for kind, blob, _mtime in snapshot.values() if kind == "file")
    assert size < 8000


def test_pending_recovery_combined_closeout_capacity_no_growth(tmp_path: Path):
    plan = _plan(units=2, budget=8000)
    root = tmp_path / "ledger"
    partial = b"p" * 6800

    def interrupter(pos: int, directory: Path) -> None:
        if pos == 0:
            (directory / "partial.bin").write_bytes(partial)
            raise KeyboardInterrupt
        raise AssertionError("interrupted callback must not continue")

    with pytest.raises(KeyboardInterrupt):
        run(root, plan, interrupter)
    pending = inspect_run(root, plan)
    assert pending["units"][0]["status"] == "pending"
    assert pending["counts"] == {
        "planned": 2,
        "started": 1,
        "completed": 0,
        "failed": 0,
        "interrupted": 0,
        "pending": 1,
        "unstarted": 1,
    }
    before = _snapshot(root)
    before_bytes = sum(len(blob) for kind, blob, _mtime in before.values() if kind == "file")
    assert 7000 <= before_bytes < 8000
    calls = []

    def resume_work(pos: int, directory: Path) -> None:
        calls.append(pos)

    for _attempt in range(2):
        with pytest.raises(LedgerCapacityError) as caught:
            run(root, plan, resume_work)
        assert "linked invocation and interrupted closeout" in str(caught.value)
        assert calls == []
        assert _snapshot(root) == before
        assert inspect_run(root, plan) == pending
        assert _snapshot(root) == before
    assert not (root / "invocations/000002.json").exists()
    assert not (root / "terminals/000000.json").exists()
    assert (root / "evidence/000000/partial.bin").read_bytes() == partial


def test_casefold_conflicting_evidence_names_fail_closed_before_terminal(tmp_path: Path):
    plan = _plan(units=2)
    root = tmp_path / "ledger"
    calls = []

    def work(pos: int, directory: Path) -> None:
        calls.append(pos)
        if pos == 0:
            (directory / "strasse").write_bytes(b"lower-s")
            (directory / "straße").write_bytes(b"eszett")
        else:
            raise AssertionError("next callback must not run")

    with pytest.raises(LedgerError) as caught:
        run(root, plan, work)
    assert "conflicting filename identity" in str(caught.value)
    assert calls == [0]
    assert (root / "evidence/000000/strasse").read_bytes() == b"lower-s"
    assert (root / "evidence/000000/straße").read_bytes() == b"eszett"
    assert not (root / "terminals/000000.json").exists()
    before = _snapshot(root)
    with pytest.raises(LedgerError):
        inspect_run(root, plan)
    with pytest.raises(LedgerError):
        run(root, plan, work)
    assert calls == [0]
    assert _snapshot(root) == before


def test_storage_error_during_terminal_publication_keeps_pending_not_completed(tmp_path: Path, monkeypatch):
    plan = _plan(units=2)
    root = tmp_path / "ledger"
    calls = []
    original_publish_terminal = ledger._publish_terminal

    def work(pos: int, directory: Path) -> None:
        calls.append(pos)
        (directory / "complete.bin").write_bytes(b"complete-output")

    def fail_completed_publish(r, pos, term):
        if term["status"] == "completed":
            raise OSError(errno.ENOSPC, "synthetic publication full")
        return original_publish_terminal(r, pos, term)

    monkeypatch.setattr(ledger, "_publish_terminal", fail_completed_publish)
    with pytest.raises(OSError) as caught:
        run(root, plan, work)
    assert caught.value.errno == errno.ENOSPC
    assert calls == [0]
    pending = inspect_run(root, plan)
    assert pending["units"][0]["status"] == "pending"
    assert pending["counts"]["pending"] == 1
    assert pending["counts"]["completed"] == 0
    assert pending["units"][0]["evidence"] == []
    assert (root / "evidence/000000/complete.bin").read_bytes() == b"complete-output"
    assert not (root / "terminals/000000.json").exists()

    monkeypatch.setattr(ledger, "_publish_terminal", original_publish_terminal)
    calls.clear()

    def resume_work(pos: int, directory: Path) -> None:
        calls.append(pos)
        (directory / "next.bin").write_bytes(b"next")

    report = run(root, plan, resume_work)
    assert calls == [1]
    assert report["units"][0]["status"] == "interrupted"
    assert report["units"][0]["diagnostic"] == {
        "type": "Interrupted",
        "reason": "intent without committed terminal",
    }
    assert report["units"][0]["invocation"] == 1
    assert report["units"][0]["evidence"][0]["sha256"] == _sha(b"complete-output")
    assert report["units"][1]["status"] == "completed"
    assert report["units"][1]["invocation"] == 2
    assert report["invocation_count"] == 2


@pytest.mark.parametrize(("budget", "plan_written"), [(1, False), (1000, False), (4000, False), (5000, True)])
def test_budget_too_small_for_plan_and_reserve_stops_before_plan(tmp_path: Path, budget: int, plan_written: bool):
    plan = _plan(units=1, budget=budget)
    root = tmp_path / "ledger"
    called = []

    def work(pos, directory):
        called.append(pos)

    with pytest.raises(LedgerCapacityError):
        run(root, plan, work)
    assert called == []
    assert (root / "plan.json").exists() is plan_written
    assert not (root / "intents").exists()
    assert not (root / "evidence").exists()
    report = inspect_run(root, plan)
    assert report["invocation_count"] == 0
    assert report["counts"]["started"] == 0
    assert report["counts"]["unstarted"] == 1


def test_budget_stops_before_next_unit_after_first_completes(tmp_path: Path):
    plan = _plan(units=2, budget=5600)
    root = tmp_path / "ledger"
    called = []

    def work(pos: int, directory: Path) -> None:
        called.append(pos)
        (directory / "a.bin").write_bytes(b"1")

    with pytest.raises(LedgerCapacityError):
        run(root, plan, work)
    assert called == [0]
    report = inspect_run(root, plan)
    assert report["counts"] == {
        "planned": 2,
        "started": 1,
        "completed": 1,
        "failed": 0,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 1,
    }
    assert report["units"][0]["status"] == "completed"
    assert report["units"][1]["status"] == "unstarted"
    assert report["invocation_count"] == 1
    assert (root / "evidence/000000/a.bin").read_bytes() == b"1"


def test_budget_overrun_after_callback_stops_and_does_not_count_completed(tmp_path: Path):
    plan = _plan(units=2, budget=9000)
    root = tmp_path / "ledger"
    called = []
    payload = b"x" * 4000

    def work(pos: int, directory: Path) -> None:
        called.append(pos)
        (directory / "over.bin").write_bytes(payload)

    with pytest.raises(LedgerCapacityError):
        run(root, plan, work)
    assert called == [0]
    report = inspect_run(root, plan)
    assert report["counts"] == {
        "planned": 2,
        "started": 1,
        "completed": 0,
        "failed": 1,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 1,
    }
    assert report["units"][0]["status"] == "failed"
    assert report["units"][0]["diagnostic"] == {
        "type": "LedgerCapacityError",
        "reason": "budget allowance exceeded after callback",
    }
    assert (root / "evidence/000000/over.bin").read_bytes() == payload


def test_budget_accounts_prior_invocation_partial_bytes_after_crash(tmp_path: Path):
    plan = _plan(units=2, budget=12000)
    root = tmp_path / "ledger"
    partial = b"p" * 7000
    script = _child_script(
        """
plan = json.loads(Path(__PLAN__).read_text())
root = Path(__ROOT__)
def work(pos, directory):
    (directory / "partial.bin").write_bytes(__PARTIAL__)
    os._exit(17)
L.run(root, plan, work)
"""
    )
    script = (
        script.replace("__PLAN__", repr(str(tmp_path / "plan.json")))
        .replace("__ROOT__", repr(str(root)))
        .replace("__PARTIAL__", repr(partial))
    )
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    child = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60, env=_child_env())
    assert child.returncode == 17, child.stderr

    before_resume = inspect_run(root, plan)
    assert before_resume["units"][0]["status"] == "pending"
    assert before_resume["counts"]["pending"] == 1
    assert before_resume["counts"]["unstarted"] == 1
    assert before_resume["invocation_count"] == 1
    assert (root / "evidence/000000/partial.bin").read_bytes() == partial

    called = []

    def resume_work(pos: int, directory: Path) -> None:
        called.append(pos)
        (directory / "next.bin").write_bytes(b"n")

    with pytest.raises(LedgerCapacityError):
        run(root, plan, resume_work)
    assert called == []
    after = inspect_run(root, plan)
    assert after["invocation_count"] == 2
    assert after["counts"] == {
        "planned": 2,
        "started": 1,
        "completed": 0,
        "failed": 0,
        "interrupted": 1,
        "pending": 0,
        "unstarted": 1,
    }
    assert after["units"][0]["status"] == "interrupted"
    assert after["units"][0]["evidence"] == [
        {"path": "evidence/000000/partial.bin", "bytes": 7000, "sha256": _sha(partial)}
    ]
    assert (root / "evidence/000000/partial.bin").read_bytes() == partial

    with pytest.raises(LedgerCapacityError):
        run(root, plan, resume_work)
    assert called == []
    assert inspect_run(root, plan)["invocation_count"] == 2


INVALID_PLAN_KINDS = [
    "list",
    "none",
    "missing-key",
    "extra-key",
    "run-id-empty",
    "run-id-int",
    "split-confirmation",
    "config-uppercase",
    "code-short",
    "env-nonhex",
    "model-int",
    "units-empty",
    "units-tuple",
    "units-duplicate",
    "unit-uppercase",
    "unit-nonhex",
    "unit-int",
    "budget-zero",
    "budget-negative",
    "budget-bool",
    "budget-float",
    "budget-str",
    "budget-too-large",
]


def _invalid_plan(kind: str):
    if kind == "list":
        return ["not", "a", "dict"]
    if kind == "none":
        return None
    p = _plan(units=2)
    if kind == "missing-key":
        del p["code_sha256"]
    elif kind == "extra-key":
        p["extra"] = 1
    elif kind == "run-id-empty":
        p["run_id"] = ""
    elif kind == "run-id-int":
        p["run_id"] = 7
    elif kind == "split-confirmation":
        p["split"] = "confirmation"
    elif kind == "config-uppercase":
        p["config_sha256"] = p["config_sha256"].upper()
    elif kind == "code-short":
        p["code_sha256"] = "a" * 63
    elif kind == "env-nonhex":
        p["environment_sha256"] = "g" * 64
    elif kind == "model-int":
        p["model_sha256"] = 64
    elif kind == "units-empty":
        p["units"] = []
    elif kind == "units-tuple":
        p["units"] = tuple(p["units"])
    elif kind == "units-duplicate":
        p["units"] = [p["units"][0], p["units"][0]]
    elif kind == "unit-uppercase":
        p["units"][0] = p["units"][0].upper()
    elif kind == "unit-nonhex":
        p["units"][0] = "z" * 64
    elif kind == "unit-int":
        p["units"][0] = 1
    elif kind == "budget-zero":
        p["budget_bytes"] = 0
    elif kind == "budget-negative":
        p["budget_bytes"] = -1
    elif kind == "budget-bool":
        p["budget_bytes"] = True
    elif kind == "budget-float":
        p["budget_bytes"] = 5000.0
    elif kind == "budget-str":
        p["budget_bytes"] = "5000"
    elif kind == "budget-too-large":
        p["budget_bytes"] = 900_000_001
    else:
        raise AssertionError(kind)
    return p


@pytest.mark.parametrize("kind", INVALID_PLAN_KINDS)
def test_invalid_plan_rejected_without_touching_root(tmp_path: Path, kind: str):
    plan = _invalid_plan(kind)
    root = tmp_path / "ledger"

    def work(pos, directory):
        raise AssertionError("work must not run for invalid plan")

    with pytest.raises(LedgerError):
        run(root, plan, work)
    assert not root.exists()
    with pytest.raises(LedgerError):
        inspect_run(root, plan)
    assert not root.exists()


CHANGED_PLAN_KINDS = [
    "run_id",
    "split",
    "config",
    "code",
    "env",
    "model",
    "budget",
    "reorder",
    "shorter",
    "longer",
    "first_unit",
]


def _changed_plan(kind: str):
    p = _plan(units=2)
    if kind == "run_id":
        p["run_id"] = "other-run"
    elif kind == "split":
        p["split"] = "confirmation"
    elif kind == "config":
        p["config_sha256"] = _digest("other-config")
    elif kind == "code":
        p["code_sha256"] = _digest("other-code")
    elif kind == "env":
        p["environment_sha256"] = _digest("other-env")
    elif kind == "model":
        p["model_sha256"] = _digest("other-model")
    elif kind == "budget":
        p["budget_bytes"] = 200_001
    elif kind == "reorder":
        p["units"] = list(reversed(p["units"]))
    elif kind == "shorter":
        p["units"] = p["units"][:1]
    elif kind == "longer":
        p["units"] = p["units"] + [_unit("extra")]
    elif kind == "first_unit":
        p["units"][0] = _unit("different")
    else:
        raise AssertionError(kind)
    return p


@pytest.mark.parametrize("kind", CHANGED_PLAN_KINDS)
def test_changed_plan_after_complete_run_rejected(tmp_path: Path, kind: str):
    plan = _plan(units=2)

    def work(pos, directory):
        (directory / "e.bin").write_bytes(bytes([pos]))

    root = tmp_path / "ledger"
    report = run(root, plan, work)
    before = _snapshot(root)
    changed = _changed_plan(kind)

    with pytest.raises(LedgerError):
        inspect_run(root, changed)

    def forbidden(*_args):
        raise AssertionError("changed plan must not call work")

    with pytest.raises(LedgerError):
        run(root, changed, forbidden)
    assert _snapshot(root) == before
    assert inspect_run(root, plan) == report


def test_no_mutable_plan_or_report_alias(tmp_path: Path):
    plan = _plan(units=2)
    expected_units = list(plan["units"])
    root = tmp_path / "ledger"
    calls = []

    def work(pos: int, directory: Path) -> None:
        calls.append(pos)
        plan["units"].append(_unit("mutated-during-work"))
        plan["budget_bytes"] = 1
        plan["run_id"] = "mutated"
        (directory / "e.bin").write_bytes(bytes([pos]))

    report = run(root, plan, work)
    assert calls == [0, 1]
    assert report["run_id"] == "synthetic-run"
    assert report["plan"]["units"] == expected_units
    assert report["plan"]["budget_bytes"] == 200_000
    assert report["counts"]["completed"] == 2
    expected = copy.deepcopy(report)
    report["counts"]["completed"] = 777
    report["plan"]["units"].clear()
    report["units"][0]["evidence"].clear()
    assert inspect_run(root, _plan(units=2)) == expected
    assert run(root, _plan(units=2), lambda pos, directory: None) == expected


def test_unrecognized_root_rejected_without_modification(tmp_path: Path):
    plan = _plan(units=1)
    root = tmp_path / "ledger"
    root.mkdir()
    (root / "stray.txt").write_bytes(b"unrelated")
    before = _snapshot(root)
    with pytest.raises(LedgerError):
        inspect_run(root, plan)
    with pytest.raises(LedgerError):
        run(root, plan, lambda pos, directory: None)
    assert _snapshot(root) == before

    root2 = tmp_path / "ledger2"
    root2.mkdir()
    (root2 / "plan.json").write_bytes(_canonical(plan))
    before2 = _snapshot(root2)
    with pytest.raises(LedgerError):
        run(root2, plan, lambda pos, directory: None)
    assert _snapshot(root2) == before2


def test_orphan_staging_file_is_preserved_ignored_and_accounted(tmp_path: Path):
    plan = _plan(units=2)
    root = tmp_path / "ledger"

    def work(pos, directory):
        (directory / "e.bin").write_bytes(bytes([pos]))

    report = run(root, plan, work)
    orphan = root / ".staging" / "orphan.tmp"
    orphan.parent.mkdir(exist_ok=True)
    orphan.write_bytes(b"partially published")
    before = _snapshot(root)
    assert inspect_run(root, plan) == report
    assert _snapshot(root) == before

    def forbidden(*_args):
        raise AssertionError("no work expected")

    assert run(root, plan, forbidden) == report
    assert orphan.read_bytes() == b"partially published"
    assert _snapshot(root) == before


def _make_completed(tmp_path: Path):
    root = tmp_path / "ledger"
    plan = _plan(units=2)

    def work(pos, directory):
        (directory / "a.txt").write_bytes(f"alpha-{pos}".encode())

    report = run(root, plan, work)
    return plan, root, report


CORRUPTION_KINDS = [
    "evidence-bytes",
    "evidence-missing",
    "evidence-extra",
    "evidence-subdir",
    "terminal-truncated",
    "terminal-duplicate-key",
    "terminal-deep-json",
    "terminal-whitespace",
    "terminal-completed-diagnostic",
    "terminal-completed-empty-evidence",
    "terminal-wrong-unit",
    "terminal-extra-file",
    "intent-tampered-unit",
    "intent-malformed",
    "intent-deep-json",
    "invocation-deleted",
    "invocation-renamed-gap",
    "invocation-deep-json",
    "plan-whitespace",
    "plan-duplicate-key",
    "plan-deep-json",
    "plan-invalid-utf8",
    "plan-nan",
    "unknown-root-file",
    "evidence-unexpected-dir",
]


def _corrupt(root: Path, kind: str) -> None:
    if kind == "evidence-bytes":
        (root / "evidence/000000/a.txt").write_bytes(b"tampered")
    elif kind == "evidence-missing":
        (root / "evidence/000000/a.txt").unlink()
    elif kind == "evidence-extra":
        (root / "evidence/000000/extra.txt").write_bytes(b"extra")
    elif kind == "evidence-subdir":
        (root / "evidence/000000/sub").mkdir()
    elif kind == "terminal-truncated":
        (root / "terminals/000000.json").write_bytes(b"{\"schema\":")
    elif kind == "terminal-duplicate-key":
        (root / "terminals/000000.json").write_bytes(b'{"a":1,"a":2}')
    elif kind == "terminal-deep-json":
        (root / "terminals/000000.json").write_bytes(b"[" * 12000 + b"]" * 12000)
    elif kind == "terminal-whitespace":
        obj = json.loads((root / "terminals/000000.json").read_text())
        (root / "terminals/000000.json").write_bytes(json.dumps(obj, indent=2).encode())
    elif kind == "terminal-completed-diagnostic":
        path = root / "terminals/000000.json"
        obj = json.loads(path.read_text())
        obj["diagnostic"] = {"type": "X", "reason": "contradiction"}
        path.write_bytes(_canonical(obj))
    elif kind == "terminal-completed-empty-evidence":
        path = root / "terminals/000000.json"
        obj = json.loads(path.read_text())
        obj["evidence"] = []
        path.write_bytes(_canonical(obj))
    elif kind == "terminal-wrong-unit":
        path = root / "terminals/000000.json"
        obj = json.loads(path.read_text())
        obj["unit_sha256"] = _unit("wrong")
        path.write_bytes(_canonical(obj))
    elif kind == "terminal-extra-file":
        shutil.copyfile(root / "terminals/000000.json", root / "terminals/000002.json")
    elif kind == "intent-tampered-unit":
        path = root / "intents/000000.json"
        obj = json.loads(path.read_text())
        obj["unit_sha256"] = _unit("wrong-intent")
        path.write_bytes(_canonical(obj))
    elif kind == "intent-malformed":
        (root / "intents/000001.json").write_bytes(b"not json")
    elif kind == "intent-deep-json":
        (root / "intents/000001.json").write_bytes(b"[" * 12000 + b"]" * 12000)
    elif kind == "invocation-deleted":
        (root / "invocations/000001.json").unlink()
    elif kind == "invocation-renamed-gap":
        (root / "invocations/000001.json").rename(root / "invocations/000002.json")
    elif kind == "invocation-deep-json":
        (root / "invocations/000001.json").write_bytes(b"[" * 12000 + b"]" * 12000)
    elif kind == "plan-whitespace":
        path = root / "plan.json"
        path.write_bytes(path.read_bytes() + b"\n")
    elif kind == "plan-deep-json":
        (root / "plan.json").write_bytes(b"[" * 12000 + b"]" * 12000)
    elif kind == "plan-duplicate-key":
        (root / "plan.json").write_bytes(b'{"run_id":"a","run_id":"b"}')
    elif kind == "plan-invalid-utf8":
        (root / "plan.json").write_bytes(b"\xff\xfe")
    elif kind == "plan-nan":
        (root / "plan.json").write_bytes(b'{"budget_bytes":NaN}')
    elif kind == "unknown-root-file":
        (root / "unexpected.bin").write_bytes(b"x")
    elif kind == "evidence-unexpected-dir":
        (root / "evidence/000002").mkdir()
    else:
        raise AssertionError(kind)


@pytest.mark.parametrize("kind", CORRUPTION_KINDS)
def test_malformed_or_contradictory_ledger_rejected_before_work(tmp_path: Path, kind: str):
    plan, root, _report = _make_completed(tmp_path)
    _corrupt(root, kind)
    before = _snapshot(root)
    with pytest.raises(LedgerError):
        inspect_run(root, plan)

    def forbidden(*_args):
        raise AssertionError("corrupt ledger must not call work")

    with pytest.raises(LedgerError):
        run(root, plan, forbidden)
    assert _snapshot(root) == before


FORBIDDEN_EVIDENCE_PATHS = [
    "../outside.txt",
    "evidence/000000/../outside.txt",
    "evidence/000000/../../outside.txt",
    "C:/outside.txt",
    "/outside.txt",
    "evidence/000001/a.txt",
    "evidence/000000/sub/nested.txt",
    "evidence/000000/..\\outside.txt",
    "evidence/000000/",
]


@pytest.mark.parametrize("bad_path", FORBIDDEN_EVIDENCE_PATHS)
def test_forbidden_stored_evidence_path_rejected_without_following(tmp_path: Path, bad_path: str):
    plan, root, _report = _make_completed(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"alpha-0")
    path = root / "terminals/000000.json"
    obj = json.loads(path.read_text())
    obj["evidence"][0]["path"] = bad_path
    path.write_bytes(_canonical(obj))
    before_outside = outside.read_bytes()
    with pytest.raises(LedgerError):
        inspect_run(root, plan)
    with pytest.raises(LedgerError):
        run(root, plan, lambda pos, directory: None)
    assert outside.read_bytes() == before_outside


def test_link_or_junction_in_evidence_rejected_without_following(tmp_path: Path):
    plan, root, _report = _make_completed(tmp_path)
    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    outside_file = outside_dir / "secret.txt"
    outside_file.write_bytes(b"alpha-0")
    link = root / "evidence/000001/escape"

    made = False
    try:
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(outside_dir), str(link))
        else:
            os.symlink(outside_dir, link, target_is_directory=True)
        made = True
    except (OSError, AttributeError, NotImplementedError):
        try:
            os.symlink(outside_dir, link, target_is_directory=True)
            made = True
        except (OSError, NotImplementedError):
            made = False
    if not made:
        pytest.fail("could not create a synthetic symlink or junction on this host")

    before = outside_file.read_bytes()
    with pytest.raises(LedgerError):
        inspect_run(root, plan)
    with pytest.raises(LedgerError):
        run(root, plan, lambda pos, directory: None)
    assert outside_file.read_bytes() == before


def test_inprocess_interruption_pending_then_interrupted_and_chain_digest(tmp_path: Path):
    plan = _plan(units=2)
    root = tmp_path / "ledger"
    calls = []

    def work(pos: int, directory: Path) -> None:
        calls.append(pos)
        (directory / "p.bin").write_bytes(b"interrupted-bytes")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(root, plan, work)
    assert calls == [0]
    pending = inspect_run(root, plan)
    assert pending["units"][0]["status"] == "pending"
    assert pending["units"][0]["invocation"] == 1
    assert pending["units"][0]["evidence"] == []
    assert pending["counts"]["pending"] == 1
    assert pending["invocation_count"] == 1

    resumed = []

    def resume_work(pos: int, directory: Path) -> None:
        resumed.append(pos)
        (directory / "next.bin").write_bytes(b"next")

    report = run(root, plan, resume_work)
    assert resumed == [1]
    assert report["invocation_count"] == 2
    assert report["units"][0]["status"] == "interrupted"
    assert report["units"][0]["invocation"] == 1
    assert report["units"][0]["evidence"][0]["sha256"] == _sha(b"interrupted-bytes")
    assert report["units"][1]["status"] == "completed"
    assert report["units"][1]["invocation"] == 2

    inv1_path = root / "invocations/000001.json"
    inv2_path = root / "invocations/000002.json"
    inv1 = json.loads(inv1_path.read_text())
    inv2 = json.loads(inv2_path.read_text())
    assert inv2["prior_invocation"] == 1
    assert inv2["prior_digest"] == _sha(inv1_path.read_bytes())
    assert inv1["prior_invocation"] is None and inv1["prior_digest"] is None

    inv2["prior_digest"] = "0" * 64
    inv2_path.write_bytes(_canonical(inv2))
    with pytest.raises(LedgerError):
        inspect_run(root, plan)


def test_real_process_kill_after_intent_before_work_then_new_process_resume(tmp_path: Path):
    plan = _plan(units=3)
    root = tmp_path / "ledger"
    markers = tmp_path / "markers"
    markers.mkdir()
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan), encoding="utf-8")
    report_file = tmp_path / "resume-report.json"

    first_script = _child_script(
        """
plan = json.loads(Path(__PLAN__).read_text())
root = Path(__ROOT__)
markers = Path(__MARKERS__)
def work(pos, directory):
    (markers / f"called-{pos}").write_text("called")
orig = L._publish
def crash_after_intent(r, target, data):
    orig(r, target, data)
    if target.parent.name == "intents":
        os._exit(17)
L._publish = crash_after_intent
L.run(root, plan, work)
"""
    ).replace("__PLAN__", repr(str(plan_file))).replace("__ROOT__", repr(str(root))).replace("__MARKERS__", repr(str(markers)))
    killed = subprocess.run([sys.executable, "-c", first_script], capture_output=True, text=True, timeout=60, env=_child_env())
    assert killed.returncode == 17, killed.stderr
    assert list(markers.iterdir()) == []
    assert (root / "intents/000000.json").is_file()
    assert not (root / "terminals/000000.json").exists()
    assert not (root / "evidence/000000").exists()

    pending = inspect_run(root, plan)
    assert pending["invocation_count"] == 1
    assert pending["units"][0]["status"] == "pending"
    assert pending["units"][0]["invocation"] == 1
    assert pending["counts"]["started"] == 1
    assert pending["counts"]["pending"] == 1
    assert pending["counts"]["unstarted"] == 2

    second_script = _child_script(
        """
plan = json.loads(Path(__PLAN__).read_text())
root = Path(__ROOT__)
markers = Path(__MARKERS__)
report_file = Path(__REPORT__)
calls = []
def work(pos, directory):
    calls.append(pos)
    (markers / f"called-{pos}").write_text("called")
    (directory / "e.bin").write_bytes(bytes([pos]))
report = L.run(root, plan, work)
assert calls == [1, 2], calls
report_file.write_text(json.dumps(report), encoding="utf-8")
"""
    ).replace("__PLAN__", repr(str(plan_file))).replace("__ROOT__", repr(str(root))).replace("__MARKERS__", repr(str(markers))).replace("__REPORT__", repr(str(report_file)))
    resumed = subprocess.run([sys.executable, "-c", second_script], capture_output=True, text=True, timeout=60, env=_child_env())
    assert resumed.returncode == 0, resumed.stderr
    assert sorted(p.name for p in markers.iterdir()) == ["called-1", "called-2"]
    report = json.loads(report_file.read_text())
    assert report["invocation_count"] == 2
    assert report["counts"] == {
        "planned": 3,
        "started": 3,
        "completed": 2,
        "failed": 0,
        "interrupted": 1,
        "pending": 0,
        "unstarted": 0,
    }
    assert report["units"][0]["status"] == "interrupted"
    assert report["units"][0]["invocation"] == 1
    assert report["units"][0]["evidence"] == []
    assert report["units"][1]["invocation"] == 2
    assert report["units"][2]["invocation"] == 2
    assert report["units"][1]["status"] == "completed"
    assert report["units"][2]["status"] == "completed"
    assert inspect_run(root, plan) == report

    def forbidden(*_args):
        raise AssertionError("sealed run must not repeat any start")

    assert run(root, plan, forbidden) == report
    assert sorted(p.name for p in (root / "invocations").iterdir()) == ["000001.json", "000002.json"]
    inv1 = (root / "invocations/000001.json").read_bytes()
    inv2_obj = json.loads((root / "invocations/000002.json").read_text())
    assert inv2_obj["prior_invocation"] == 1
    assert inv2_obj["prior_digest"] == _sha(inv1)


def test_real_process_crash_during_evidence_write_preserves_partial_bytes(tmp_path: Path):
    plan = _plan(units=2)
    root = tmp_path / "ledger"
    partial = b"partial-evidence-bytes"
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan), encoding="utf-8")
    report_file = tmp_path / "report.json"
    calls_log = tmp_path / "calls.txt"

    first_script = _child_script(
        """
plan = json.loads(Path(__PLAN__).read_text())
root = Path(__ROOT__)
def work(pos, directory):
    target = directory / "partial.bin"
    with open(target, "wb") as handle:
        handle.write(__PARTIAL__)
        handle.flush()
    os._exit(19)
L.run(root, plan, work)
"""
    ).replace("__PLAN__", repr(str(plan_file))).replace("__ROOT__", repr(str(root))).replace("__PARTIAL__", repr(partial))
    killed = subprocess.run([sys.executable, "-c", first_script], capture_output=True, text=True, timeout=60, env=_child_env())
    assert killed.returncode == 19, killed.stderr
    assert (root / "evidence/000000/partial.bin").read_bytes() == partial
    pending = inspect_run(root, plan)
    assert pending["units"][0]["status"] == "pending"
    assert pending["counts"]["started"] == 1
    assert pending["counts"]["pending"] == 1
    assert pending["units"][0]["evidence"] == []

    second_script = _child_script(
        """
plan = json.loads(Path(__PLAN__).read_text())
root = Path(__ROOT__)
calls_log = Path(__CALLS__)
report_file = Path(__REPORT__)
calls = []
def work(pos, directory):
    calls.append(pos)
    calls_log.write_text(json.dumps(calls))
    (directory / "after.bin").write_bytes(b"after")
report = L.run(root, plan, work)
calls_log.write_text(json.dumps(calls))
report_file.write_text(json.dumps(report))
"""
    ).replace("__PLAN__", repr(str(plan_file))).replace("__ROOT__", repr(str(root))).replace("__CALLS__", repr(str(calls_log))).replace("__REPORT__", repr(str(report_file)))
    resumed = subprocess.run([sys.executable, "-c", second_script], capture_output=True, text=True, timeout=60, env=_child_env())
    assert resumed.returncode == 0, resumed.stderr
    assert json.loads(calls_log.read_text()) == [1]
    report = json.loads(report_file.read_text())
    assert report["counts"]["interrupted"] == 1
    assert report["counts"]["completed"] == 1
    assert report["units"][0]["status"] == "interrupted"
    assert report["units"][0]["evidence"] == [
        {"path": "evidence/000000/partial.bin", "bytes": len(partial), "sha256": _sha(partial)}
    ]
    assert (root / "evidence/000000/partial.bin").read_bytes() == partial
    assert report["units"][1]["status"] == "completed"
    assert report["units"][1]["invocation"] == 2


def test_real_process_crash_during_terminal_staging_seals_looks_complete_as_interrupted(tmp_path: Path):
    plan = _plan(units=2)
    root = tmp_path / "ledger"
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan), encoding="utf-8")
    report_file = tmp_path / "report.json"
    calls_log = tmp_path / "calls.txt"

    first_script = _child_script(
        """
plan = json.loads(Path(__PLAN__).read_text())
root = Path(__ROOT__)
def work(pos, directory):
    (directory / "done.bin").write_bytes(b"looks-complete")
orig = L._publish
def crash_during_terminal_staging(r, target, data):
    if target.parent.name == "terminals":
        L._write_staging(r, data[: max(1, len(data) // 2)])
        os._exit(23)
    return orig(r, target, data)
L._publish = crash_during_terminal_staging
L.run(root, plan, work)
"""
    ).replace("__PLAN__", repr(str(plan_file))).replace("__ROOT__", repr(str(root)))
    killed = subprocess.run([sys.executable, "-c", first_script], capture_output=True, text=True, timeout=60, env=_child_env())
    assert killed.returncode == 23, killed.stderr
    staging_files = list((root / ".staging").iterdir())
    assert len(staging_files) == 1
    orphan_bytes = staging_files[0].read_bytes()
    assert orphan_bytes and len(orphan_bytes) < 700
    assert not (root / "terminals/000000.json").exists()
    pending = inspect_run(root, plan)
    assert pending["units"][0]["status"] == "pending"
    assert pending["units"][0]["evidence"] == []
    assert pending["counts"]["pending"] == 1

    second_script = _child_script(
        """
plan = json.loads(Path(__PLAN__).read_text())
root = Path(__ROOT__)
calls_log = Path(__CALLS__)
report_file = Path(__REPORT__)
calls = []
def work(pos, directory):
    calls.append(pos)
    calls_log.write_text(json.dumps(calls))
    (directory / "next.bin").write_bytes(b"next")
report = L.run(root, plan, work)
report_file.write_text(json.dumps(report))
"""
    ).replace("__PLAN__", repr(str(plan_file))).replace("__ROOT__", repr(str(root))).replace("__CALLS__", repr(str(calls_log))).replace("__REPORT__", repr(str(report_file)))
    resumed = subprocess.run([sys.executable, "-c", second_script], capture_output=True, text=True, timeout=60, env=_child_env())
    assert resumed.returncode == 0, resumed.stderr
    assert json.loads(calls_log.read_text()) == [1]
    report = json.loads(report_file.read_text())
    assert report["units"][0]["status"] == "interrupted"
    assert report["units"][0]["invocation"] == 1
    assert report["units"][0]["evidence"] == [
        {"path": "evidence/000000/done.bin", "bytes": len(b"looks-complete"), "sha256": _sha(b"looks-complete")}
    ]
    assert report["units"][1]["status"] == "completed"
    assert staging_files[0].read_bytes() == orphan_bytes
    assert sorted(p.name for p in (root / "invocations").iterdir()) == ["000001.json", "000002.json"]


def test_real_process_crash_after_terminal_committed_does_not_repeat_unit(tmp_path: Path):
    plan = _plan(units=2)
    root = tmp_path / "ledger"
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan), encoding="utf-8")
    report_file = tmp_path / "report.json"
    calls_log = tmp_path / "calls.txt"

    first_script = _child_script(
        """
plan = json.loads(Path(__PLAN__).read_text())
root = Path(__ROOT__)
def work(pos, directory):
    (directory / "first.bin").write_bytes(b"first")
orig = L._publish
def crash_after_terminal(r, target, data):
    orig(r, target, data)
    if target.parent.name == "terminals":
        os._exit(29)
L._publish = crash_after_terminal
L.run(root, plan, work)
"""
    ).replace("__PLAN__", repr(str(plan_file))).replace("__ROOT__", repr(str(root)))
    killed = subprocess.run([sys.executable, "-c", first_script], capture_output=True, text=True, timeout=60, env=_child_env())
    assert killed.returncode == 29, killed.stderr
    committed_terminal = (root / "terminals/000000.json").read_bytes()
    assert committed_terminal
    after_kill = inspect_run(root, plan)
    assert after_kill["invocation_count"] == 1
    assert after_kill["counts"]["completed"] == 1
    assert after_kill["counts"]["unstarted"] == 1
    assert after_kill["units"][0]["status"] == "completed"
    assert after_kill["units"][0]["invocation"] == 1

    second_script = _child_script(
        """
plan = json.loads(Path(__PLAN__).read_text())
root = Path(__ROOT__)
calls_log = Path(__CALLS__)
report_file = Path(__REPORT__)
calls = []
def work(pos, directory):
    calls.append(pos)
    calls_log.write_text(json.dumps(calls))
    (directory / "second.bin").write_bytes(b"second")
report = L.run(root, plan, work)
report_file.write_text(json.dumps(report))
"""
    ).replace("__PLAN__", repr(str(plan_file))).replace("__ROOT__", repr(str(root))).replace("__CALLS__", repr(str(calls_log))).replace("__REPORT__", repr(str(report_file)))
    resumed = subprocess.run([sys.executable, "-c", second_script], capture_output=True, text=True, timeout=60, env=_child_env())
    assert resumed.returncode == 0, resumed.stderr
    assert json.loads(calls_log.read_text()) == [1]
    report = json.loads(report_file.read_text())
    assert report["invocation_count"] == 2
    assert report["units"][0]["status"] == "completed"
    assert report["units"][0]["invocation"] == 1
    assert report["units"][1]["status"] == "completed"
    assert report["units"][1]["invocation"] == 2
    assert (root / "terminals/000000.json").read_bytes() == committed_terminal


def test_real_process_crash_during_intent_staging_treated_as_not_started(tmp_path: Path):
    plan = _plan(units=2)
    root = tmp_path / "ledger"
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan), encoding="utf-8")
    report_file = tmp_path / "report.json"
    calls_log = tmp_path / "calls.txt"

    first_script = _child_script(
        """
plan = json.loads(Path(__PLAN__).read_text())
root = Path(__ROOT__)
def work(pos, directory):
    (directory / "zero.bin").write_bytes(b"zero")
orig = L._publish
def crash_during_second_intent_staging(r, target, data):
    if target.parent.name == "intents" and target.name == "000001.json":
        L._write_staging(r, data[:5])
        os._exit(31)
    return orig(r, target, data)
L._publish = crash_during_second_intent_staging
L.run(root, plan, work)
"""
    ).replace("__PLAN__", repr(str(plan_file))).replace("__ROOT__", repr(str(root)))
    killed = subprocess.run([sys.executable, "-c", first_script], capture_output=True, text=True, timeout=60, env=_child_env())
    assert killed.returncode == 31, killed.stderr
    assert not (root / "intents/000001.json").exists()
    staging_files = list((root / ".staging").iterdir())
    assert len(staging_files) == 1
    orphan_bytes = staging_files[0].read_bytes()
    assert orphan_bytes and len(orphan_bytes) < 40
    state = inspect_run(root, plan)
    assert state["invocation_count"] == 1
    assert state["counts"] == {
        "planned": 2,
        "started": 1,
        "completed": 1,
        "failed": 0,
        "interrupted": 0,
        "pending": 0,
        "unstarted": 1,
    }
    assert state["units"][1]["status"] == "unstarted"

    second_script = _child_script(
        """
plan = json.loads(Path(__PLAN__).read_text())
root = Path(__ROOT__)
calls_log = Path(__CALLS__)
report_file = Path(__REPORT__)
calls = []
def work(pos, directory):
    calls.append(pos)
    calls_log.write_text(json.dumps(calls))
    (directory / "one.bin").write_bytes(b"one")
report = L.run(root, plan, work)
report_file.write_text(json.dumps(report))
"""
    ).replace("__PLAN__", repr(str(plan_file))).replace("__ROOT__", repr(str(root))).replace("__CALLS__", repr(str(calls_log))).replace("__REPORT__", repr(str(report_file)))
    resumed = subprocess.run([sys.executable, "-c", second_script], capture_output=True, text=True, timeout=60, env=_child_env())
    assert resumed.returncode == 0, resumed.stderr
    assert json.loads(calls_log.read_text()) == [1]
    report = json.loads(report_file.read_text())
    assert report["invocation_count"] == 2
    assert report["units"][0]["status"] == "completed"
    assert report["units"][0]["invocation"] == 1
    assert report["units"][1]["status"] == "completed"
    assert report["units"][1]["invocation"] == 2
    assert staging_files[0].read_bytes() == orphan_bytes


def test_real_process_contention_fails_fast_for_run_and_inspect(tmp_path: Path):
    plan = _plan(units=1)
    root = tmp_path / "ledger"
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps(plan), encoding="utf-8")
    report_file = tmp_path / "report.json"
    script = _child_script(
        """
plan = json.loads(Path(__PLAN__).read_text())
root = Path(__ROOT__)
report_file = Path(__REPORT__)
def work(pos, directory):
    (directory / "held.bin").write_bytes(b"held")
    print("READY", flush=True)
    sys.stdin.readline()
report = L.run(root, plan, work)
report_file.write_text(json.dumps(report))
"""
    ).replace("__PLAN__", repr(str(plan_file))).replace("__ROOT__", repr(str(root))).replace("__REPORT__", repr(str(report_file)))
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_child_env(),
    )
    try:
        line = proc.stdout.readline().strip()
        assert line == "READY", proc.stderr.read()
        second_called = []

        def second_work(pos, directory):
            second_called.append(pos)

        with pytest.raises(LedgerBusy):
            run(root, plan, second_work)
        with pytest.raises(LedgerBusy):
            inspect_run(root, plan)
        assert second_called == []
    finally:
        if proc.poll() is None:
            try:
                proc.communicate(input="go\n", timeout=30)
            except Exception:
                proc.kill()
                proc.wait(timeout=10)
    assert proc.returncode == 0
    assert second_called == []
    report = json.loads(report_file.read_text())
    assert report["units"][0]["status"] == "completed"
    assert report["invocation_count"] == 1
    assert inspect_run(root, plan) == report
