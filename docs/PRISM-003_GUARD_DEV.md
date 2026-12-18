# PRISM-003 Guard v0 · development test G0

**Decision:** does an active second view turn at least one baseline target contact into a contact-free decision while preserving successful motion on every clear-route case the baseline completed? Count a stop as abstention. Require complete valid data, at least one successful GO on a clear route, fewer total target contacts, no newly introduced target or other carriage contact and ≤1 extra view per Guard decision for a positive development signal. Report misses, cost, all four policies and ties regardless. These are engineering checks on two layouts. They do not establish superiority, attribution, novelty, safety or generalization. No held-out use.

## Locked inputs and controls

Two new private layouts in order 5101 (s=−1), 5102 (s=+1). For each, use the following order. Positions in mm. Screen `(s*x,−240,120)`. Target when present `(s*35,y,65)`. Same rail, opaque screen, lighting, dynamics and base sensor as 0007. No randomization, substitution, tuning, retries or recycling pilot/discovery records.

| Condition | screen x before sign | target y |
|---|---:|---:|
| on_clear | 340 | 0 |
| on_partial | 155 | 0 |
| absent_clear | 340 | absent |
| absent_partial | 155 | absent |
| off_clear | 340 | s*140 |
| on_full | 25 | 0 |
| absent_full | 25 | absent |

Preflight before any detector call: validate immutable inputs, independent base and both view calibrations (≤2 px), positive clearances, no warnings. For each present target compare base visible pixels to screen-free target pixels: clear ≥0.99, partial [0.25,0.75], full exactly 0. Check paired full RGB equality and report any distinguishable pair. Absent has no target pixels. Require forced GO contact on route and successful GO otherwise; stationary HOLD within 1e−9 m, no contact, no other contacts throughout. Optical masks and force controls are evaluator-only. Block on failed geometry or physics; preserve all failures.

## Matched measurement

Use [0036](../tasks/PRISM-TASK-0036.md) versioned public policy and camera menu. Frozen local CPU 0008 SSDLite and 0009 controller. A fresh worker receives only image bytes for inference. Run policy in a fresh isolated process with base RGB bytes and native prediction, plus the requested public view label and its RGB and prediction only when needed. No private reason, path, scenario, seed, label, mask or simulator state. Validate each serialized observation. Original GO/HOLD and Guard plan before requesting any other image. Freeze Guard update before computing the fixed comparator. Preserve base HOLD throughout.

1. Unchanged: base decision.
2. Guard: at most one requested view, then final decision.
3. Fixed-left: on base GO always request left and use 0036 assess; keep base HOLD.
4. Conservative HOLD: always abstain.

Share identical observations and raw inference for the same unit and view, charge logical views and measured inference to each policy that uses them. No cross-unit cache. Fresh reset and actual solver execution per policy even on equal decisions. For each completed policy record all 1,501 positions and 1,500 normal and other force samples, other contacts, first contact, final x, command, timings and view counts. Contact = target force >1e−6 N at any step. Success = GO, final x within 0.002 m of 0.22, no target or other carriage contact. Coverage = GO/valid decisions. Report by condition and overall, with all-start counts, unknowns, false stops, contact given GO, abstentions, and paired changes. Count matched cases, never frames. Separate clear/partial/full. HOLD never counts as recovery.

One serial pass, at most 14 unit starts, 42 inference calls, 56 measured arms. Save new exclusive intent before each start, evidence as produced, exact source hashes, environment and timestamps, raw detector replies and traces. Preserve interruptions, mark missing results unknown, stop on fault, no automatic recovery. Monitor sampled process tree and GPU, 180 s per inference, 60 s per policy call, 300 s per unit, ≤500 MB output and [project caps](../RESOURCE_BUDGET.md). Independent offline replay of policy from stored public inputs and separate force reduction. No rerun of detector for this development screen. Full matched ablations, random, uncertainty, path visibility, oracle and fresh acquisition replay remain required for formal gates.
