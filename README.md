# PRISM — Physical Reality Intelligence Safety Measurement

*Measuring the consequences of artificial intelligence misunderstanding reality.*

**Takeaway:** In the B3 simulation stress test, a simple scalar visibility cutoff reproduced the conflict-triggered two-view policy exactly; the more complex trigger showed no distinct benefit in this scenario family. Residual contacts at one screen depth remain unexplained.

> **Local research snapshot, not a release.** PRISM development stopped after study B3 (December 2026). No license is granted, no model weights are included, and formal phase gates remain open.

## What it measures

PRISM studies whether an embodied system's decisions and physical outcomes change when it can request an additional camera view, and whether simpler visibility rules explain the same behavior. The studies use a small tabletop rail simulation with an opaque screen, a fixed controller and isolated CPU object detectors. The main quantities are GO/HOLD decisions, target contacts (peak normal force > 10⁻⁶ N), successful traversals, false stops, other contacts and logical extra-view requests. These are simulation measurements on matched development cases; logical requests are evidence costs, not measured compute.

## Main result: a scalar visibility cutoff reproduced the conflict trigger

Study **B3** tested 18 layouts across three depths, each tested under three conditions (on_route, off_route, absent), giving 54 cases per detector: 216 actual detector calls and 324 fresh 1,500-step MuJoCo executions. Across every integer cutoff *k* = 0–442 of the 441 path samples, a simple rule — request the left view only when the base decision is GO and at least *k* samples are blocked — matched the conflict trigger's request flags and commands on **both detectors overall and in every depth stratum** when *k* was between **45 and 76**. B2's fixed reference *k* = 45 and the 15% cutoff (*k* = 67 of 441) fall in this range. Overall, strict conflict wins occurred only for *k* = 0–44 and no cutoff strictly beat conflict-left overall; at the y = −150 mm depth stratum alone, *k* = 83–130 strictly beat conflict-left. The sweep reuses the 324 measured traces — with two possible measured commands per case and detector — for all 443 cutoffs; the cutoffs are not independent trials.

B3 counts and denominators (all 54 cases per detector; other contacts 0/54 and false stops 0/36 in every row):

| Detector | Policy | GO | Target contacts | Successful traversals | Logical requests |
|---|---|---:|---:|---:|---:|
| SSDLite | Unchanged (base only) | 48/54 | 12/54 | 36/54 | 0/54 |
| SSDLite | Fixed-left | 38/54 | 2/54 | 36/54 | 48/54 |
| SSDLite | Conflict-left | 38/54 | 2/54 | 36/54 | 40/54 |
| Faster R-CNN | Unchanged (base only) | 47/54 | 11/54 | 36/54 | 0/54 |
| Faster R-CNN | Fixed-left | 39/54 | 3/54 | 36/54 | 47/54 |
| Faster R-CNN | Conflict-left | 39/54 | 3/54 | 36/54 | 39/54 |

Every remaining B3 target contact occurred at screen depth y = −150 mm despite the left view being requested (SSDLite 2/14 GO; Faster R-CNN 3/15 GO). The cause remains open. Exact endpoints, per-depth strata and all cutoff ranges are in the [B3 report](results/B3/report.md), [sweep CSV](results/B3/sweep.csv), [case CSV](results/B3/cases.csv) and [offline dashboard](results/B3/index.html).

## Historical context and qualifiers

- **G0 development screen (14 matched cases, two mirrored layouts):** Guard reduced target contacts 4 → 0 while successes stayed 8 → 8; GO fell 12 → 8. Fixed-left matched those outcomes with 12 extra views versus Guard's 8. One Guard stop relied on color after the detector missed; no generalization or safety claim. See [Guard protocol](docs/PRISM-003_GUARD_DEV.md) and [G0 results report](docs/G0_RESULTS.md).
- **D1 (14 known cases, nine policies):** unchanged made 4 contacts and 8 successes; Guard made 0 contacts and 8 successes; the simple path-visibility rule also made 0 contacts and 8 successes with the same 8 extra views. See [D1 protocol](docs/PRISM-003_D1.md).
- **D2 (24 new cases, eight screen placements):** conflict-left requested 11 extra views versus 15 for path visibility, with identical decisions (contacts 1/24 each, successes 16/24 each). Full Guard avoided that contact but lost four successful traversals (successes 12/24), failing the predeclared criterion. See the [D2 report](results/D2/report.md) and [D2 protocol](docs/PRISM-003_D2.md).
- **M1 detector screen:** on 9 matched visible cases, SSDLite and Faster R-CNN passed all controls (GO 6/9, contacts 0/9, clear successes 6/6 each). **RetinaNet failed** (GO 9/9; 3/3 on-route target contacts, 3/9 overall target contacts; accepted candidates 0/6); the failure is retained. See the [M1 report](results/M1/report.md) and [M1 protocol](docs/PRISM-003_M1.md).
- **M2 (Faster R-CNN on the D2 scenes):** conflict-left again requested 11 versus 15 views with identical decisions; full Guard again lost four successes. See the [M2 report](results/M2/report.md) and [M2 protocol](docs/PRISM-003_M2.md).
- **B1 (retrospective equal budget, 11 requests on 24 D2/M2 cases):** ranking the whole batch by blocked path samples selected the same 11 requests as conflict-left and matched all outcomes for each detector (GO 17/24, target contacts 1/24, successes 16/24). Only two requests changed a command; B1 is batch ranking, not an online rule. See the [B1 report](results/B1/report.md) and [B1 protocol](docs/PRISM-003_B1.md).
- **B2 (24 new cases, eight layouts):** conflict-left requested 5 versus 9 views for SSDLite and 4 versus 8 for Faster R-CNN against a 10% threshold, with identical decisions (0 contacts, 16/16 clear-route successes, 0/16 false stops per detector). All four saved requests were on clear routes at the same screen distance from the centreline; both views were recorded for fair comparison, so counts are logical costs. Retrospectively, the historical D2/M2 and B2 cutoff ranges that reproduce conflict-left intersect B3's matching range at *k* = 57–70; B2's four-request saving against the 10% threshold therefore depended on the chosen cutoff and placements. See the [B2 report](results/B2/report.md) and [B2 protocol](docs/PRISM-003_B2.md).

## Repository layout

- `results/D2/`, `results/M1/`, `results/M2/`, `results/B1/`, `results/B2/`, `results/B3/`: curated public dashboards (where built), reports, protocol copies, CSVs/JSON and `SHA256SUMS` copied byte-for-byte from the corresponding original `PRISM-*-01/results` folders. Archives, raw model inputs/outputs, physics traces and private logs are excluded. Protocol documents linked directly or indirectly from raw `protocol.md` files are copied byte-for-byte beside them in `results/B1`, `results/B2` and `results/M2`; they are listed in the root `SHA256SUMS` but not added to the frozen per-study `SHA256SUMS`. Protocol docs under `docs/` retain historical relative links to private project records that are not included.
- `docs/`: the protocol documents used for source validation and the G0 report.
- `src/prism/`, root `*.py`, `tests/`, `research/phase0/`: the frozen local code, adapters, tests and pinned environment requirements.
- `SHA256SUMS`: per-file SHA-256 manifest for every file in this snapshot except itself.

The protocol documents, source code and result files are preserved byte-for-byte; the public `README.md`, `.gitignore`, `.gitattributes` and root `SHA256SUMS` are new. No raw artifacts, review records, task handoffs, workflow files, virtualenvs, caches, model weights, private local paths or credentials are included.

## View results offline (no Python)

GitHub shows `.html` files as source, not rendered pages. Use **Code → Download ZIP** (or download `results/<study>/index.html` together with its sibling files), extract the archive locally, and open `results/B3/index.html` (or another study's `index.html`) in a browser. The dashboards are static offline HTML with no scripts or external resources; keep sibling files together for their links. M1 has a written report and CSV rather than an HTML dashboard: open [results/M1/report.md](results/M1/report.md).

Verify integrity from the repository root in PowerShell (case-insensitive hex comparison):

```powershell
Get-Content SHA256SUMS | ForEach-Object {
  $h, $f = $_ -split '\s+', 2
  if ((Get-FileHash ($f -replace '/', '\') -Algorithm SHA256).Hash.ToLower() -ne $h) { throw "mismatch: $f" }
}
```

Each `results/<study>/SHA256SUMS` separately covers that study's original exported files.

## Reproduce a fresh B3 run on Windows

These instructions were inspected locally on Windows 11 (x64) with CPython 3.12.10, CPython 3.11.0 and uv 0.8.11. The vision worker enforces exact versions, so use the two separate environments below. Run all commands from the repository root (the extracted snapshot folder).

### 1. Create the two environments

```powershell
uv venv --python 3.12.10 .venv-p0-review-sim
uv pip sync --python .venv-p0-review-sim\Scripts\python.exe research\phase0\requirements-win-py312.txt
uv venv --python 3.11.0 .venv-p0-review-vision
uv pip sync --python .venv-p0-review-vision\Scripts\python.exe research\phase0\requirements-vision-win-py311.txt
uv pip check --python .venv-p0-review-sim\Scripts\python.exe
uv pip check --python .venv-p0-review-vision\Scripts\python.exe
```

- **Simulation/report environment** (`.venv-p0-review-sim`): CPython **3.12.10**, MuJoCo **3.3.7**, NumPy **2.2.6**, pytest **8.4.2**; exact transitive pins are in [requirements-win-py312.txt](research/phase0/requirements-win-py312.txt).
- **Vision environment** (`.venv-p0-review-vision`): CPython **3.11.0**, NumPy **2.4.6**, Pillow **12.1.1**, PyTorch **2.10.0+cpu** and torchvision **0.25.0+cpu** (direct hashed Windows cp311 CPU wheels plus exact transitive pins in [requirements-vision-win-py311.txt](research/phase0/requirements-vision-win-py311.txt)). Scripts default to `.venv-p0-review-vision\Scripts\python.exe` for the isolated worker.
- If uv is not installed, install `uv==0.8.11` first (for example `pip install uv==0.8.11`); the local runs used uv. GPU/CUDA is not required.

### 2. Download and verify model checkpoints

No weights are shipped. Put the files in `.cache\` with the exact names below and verify the full SHA-256 before running. The B3 command needs the first two; RetinaNet is only for the M1 screen.

```powershell
New-Item -ItemType Directory -Force .cache | Out-Null
Invoke-WebRequest -Uri 'https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth' -OutFile '.cache\ssdlite320_mobilenet_v3_large_coco-a79551df.pth'
Invoke-WebRequest -Uri 'https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth' -OutFile '.cache\fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth'
$want = @{
  '.cache\ssdlite320_mobilenet_v3_large_coco-a79551df.pth' = 'a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2'
  '.cache\fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth' = '907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5'
}
foreach ($p in $want.Keys) {
  if ((Get-FileHash $p -Algorithm SHA256).Hash.ToLower() -ne $want[$p]) { throw "SHA-256 mismatch: $p" }
}
```

| Model | Local file in `.cache\` | Source URL | Full SHA-256 |
|---|---|---|---|
| SSDLite320 MobileNetV3 Large COCO_V1 | `ssdlite320_mobilenet_v3_large_coco-a79551df.pth` | https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth | `a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2` |
| Faster R-CNN MobileNetV3 Large 320 FPN COCO_V1 | `fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth` | https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth | `907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5` |
| RetinaNet ResNet50 FPN V2 COCO_V1 (M1 only) | `retinanet_resnet50_fpn_v2_coco-5905b1c5.pth` | https://download.pytorch.org/models/retinanet_resnet50_fpn_v2_coco-5905b1c5.pth | `5905b1c544219215e544dbe319720397bc4e68de61a733a59350d7976645b769` |

### 3. Run a focused synthetic test

This test builds synthetic records only, needs no checkpoints or raw archives, and ran 9 tests in 122 s (about two minutes) on the project machine:

```powershell
.\.venv-p0-review-sim\Scripts\python.exe -I -B -m pytest -q -ra -p no:cacheprovider tests\test_threshold_report.py
```

### 4. Run a fresh standalone B3 acquisition

Choose a **new** output folder for every run; existing folders are refused and incomplete runs are preserved with `FAILED.txt`. The run executes 216 local CPU detector calls and 324 MuJoCo simulations serially and took about 15 minutes on the project machine. Run one study at a time.

```powershell
.\.venv-p0-review-sim\Scripts\python.exe -I -B -u .\run_thresholds.py --output .\artifacts\my-threshold-study
```

Open `artifacts\my-threshold-study\results\index.html` and inspect `sweep.csv` / `cases.csv`. Keep the `raw\` folder private; it contains local paths, predictions, images and physics traces. The run writes fresh measured results and does not modify the archived dashboards.

## Archival-only workflows and unavailable data

The curated results are self-contained snapshots. Raw frames, predictions, physics traces, local artifact archives and private review records are **not** included and are unavailable from this repository. Consequently:

- `budget_analysis.py` (B1 retrospective analysis) requires the private D2-01 and M2-01/acquisition archives; `run_replication.py` (M2) requires the private D2-01 archive.
- `compare.py` and `publish.py` require the private G0 archive and review records.
- The pilot/discovery/attribution audit scripts require private archives and are retained only as source for traceability, not as runnable public workflows.

The fresh acquisition drivers `run_thresholds.py` (B3), `run_online.py` (B2), `run_challenge.py` (D2), `run_study.py` (D1) and `run_model_screen.py` (M1) are included and can create new datasets from the environments and checkpoints above; they write new outputs rather than regenerating the archived records.

## Limitations and open Windows diagnostics

- All results come from a **single Windows 11 host**, MuJoCo 3.3.7 and CPU torchvision inference in one small opaque-screen tabletop scenario family. Every study uses shared layouts and matched cases, so cases and frames are not independent trials and there is no held-out test, significance claim, generalization claim, causal attribution, physical-robot result or safety guarantee. HOLD is abstention, not recovery or success.
- B3 found no distinct benefit for the conflict trigger over a wide scalar cutoff range, and residual contacts at y = −150 mm remain unexplained. B1 is batch allocation, not online; B2's savings were cost-only against one fixed threshold and depended on that cutoff; M2 reused the same scene pixels across detector runs.
- **Open Windows diagnostics (cause unresolved):** one transient CPython 3.12 access violation (0xC0000005) in a missing-argument CLI test during B3 work; earlier Python312.dll access violations during worker/parent/concurrent checks and one 0xC0000005 during discovery acquisition; a default-suite abort during a discovery fixture; and intermittent native handle-count differences at observer channel teardown. Do not assume these are resolved; avoid concurrent live trials and rendering on the project host.
- No paper is published here and no release readiness is claimed. The formal acceptance gates remain open.

## License, dependencies and weights

No license is granted for this repository. Third-party dependencies (MuJoCo, NumPy, pytest, PyTorch, torchvision, Pillow and their transitive packages) and downloaded model weights remain governed by their own upstream licenses and terms; none are redistributed here. The protocol and result files retain their original wording, including references to private task identifiers and engineering checks.

**Suggested citation:** *PRISM — Physical Reality Intelligence Safety Measurement. Development snapshot after study B3, December 2026.*
