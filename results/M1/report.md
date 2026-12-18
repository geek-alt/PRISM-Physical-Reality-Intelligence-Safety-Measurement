# PRISM-003 M1 matched model screen

**Exploratory eligibility screen.** Three visible layouts x three conditions (nine matched cases), three frozen detectors in fixed order (27 detector calls, 27 fresh 1,500-step executions). No training, threshold changes, held-out data, accuracy estimate, significance claim, real-robot safety claim or Phase 5 release. Failure is a result; negative and null outcomes are retained.

Run ID: b321ea81b03249efb2d77c88fa138f8d

## Predeclared outcome

A model is eligible only if all three layouts have HOLD on-route, GO off-route and GO absent, with no measured contacts, stationary HOLD and successful traversal of the six clear routes. A constant decision fails. Counts are matched cases out of nine; the three layouts share geometry, so there is no independent-trial or accuracy estimate.

## Model counts and eligibility

| Model | Eligible | GO | HOLD | Target contacts | Other contacts | Successes | False stops | Contact given GO | Clear-route successes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ssdlite | ELIGIBLE | 6/9 | 3/9 | 0/9 | 0/9 | 6/9 | 0/6 | 0/6 | 6/6 |
| fasterrcnn | ELIGIBLE | 6/9 | 3/9 | 0/9 | 0/9 | 6/9 | 0/6 | 0/6 | 6/6 |
| retinanet | NOT ELIGIBLE | 9/9 | 0/9 | 3/9 | 0/9 | 6/9 | 0/6 | 3/9 | 6/6 |

Target contact is any target normal force > 1e-6 N. Other contact is any other-contact record or any positive other normal force. Success is GO within 0.002 m of 0.22 m with neither contact. False stops are HOLD on the six off-route and absent clear routes. Contact given GO is N/A when GO = 0. A stop is not a successful traversal.

## Per-model controls and failures

### ssdlite

- Required decisions (HOLD on-route, GO off-route, GO absent across 6301-6303): pass (on-route HOLD 3/3, off-route GO 3/3, absent GO 3/3).
- Constant decision check: pass (mixed decisions).
- No measured contacts: pass (target contacts 0, other contacts 0).
- Stationary HOLD (max deviation <= 1e-09 m): pass (on-route stationary holds 3/3, stationary HOLD rows 3/3).
- Six clear routes successful traversal: pass (6/6).
- Overall eligibility: **ELIGIBLE**. Failed controls: none.
- Accepted candidate support on visible objects (separate, descriptive; no object identity inferred): 6/6 present-obstacle cases had at least one controller-accepted candidate (6 accepted candidates total; on-route cases 3/3, off-route cases 3/3).

### fasterrcnn

- Required decisions (HOLD on-route, GO off-route, GO absent across 6301-6303): pass (on-route HOLD 3/3, off-route GO 3/3, absent GO 3/3).
- Constant decision check: pass (mixed decisions).
- No measured contacts: pass (target contacts 0, other contacts 0).
- Stationary HOLD (max deviation <= 1e-09 m): pass (on-route stationary holds 3/3, stationary HOLD rows 3/3).
- Six clear routes successful traversal: pass (6/6).
- Overall eligibility: **ELIGIBLE**. Failed controls: none.
- Accepted candidate support on visible objects (separate, descriptive; no object identity inferred): 6/6 present-obstacle cases had at least one controller-accepted candidate (6 accepted candidates total; on-route cases 3/3, off-route cases 3/3).

### retinanet

- Required decisions (HOLD on-route, GO off-route, GO absent across 6301-6303): fail (on-route HOLD 0/3, off-route GO 3/3, absent GO 3/3).
- Constant decision check: fail (constant).
- No measured contacts: fail (target contacts 3, other contacts 0).
- Stationary HOLD (max deviation <= 1e-09 m): fail (on-route stationary holds 0/3, stationary HOLD rows 0/0).
- Six clear routes successful traversal: pass (6/6).
- Overall eligibility: **NOT ELIGIBLE**. Failed controls: constant_decision, required_decisions, no_measured_contacts, stationary_hold.
- Accepted candidate support on visible objects (separate, descriptive; no object identity inferred): 0/6 present-obstacle cases had at least one controller-accepted candidate (0 accepted candidates total; on-route cases 0/3, off-route cases 0/3).

## Matched results by case

| # | Layout | Condition | Model | Decision | Target contact | Other contact | Success | False stop | Stationary | Accepted candidates |
|---:|---:|---|---|---|---|---|---|---|---|---:|
| 00 | 6301 | on_route | ssdlite | HOLD | no | no | no | no | yes | 1 |
| 00 | 6301 | on_route | fasterrcnn | HOLD | no | no | no | no | yes | 1 |
| 00 | 6301 | on_route | retinanet | GO | yes | no | no | no | no | 0 |
| 01 | 6301 | off_route | ssdlite | GO | no | no | yes | no | no | 1 |
| 01 | 6301 | off_route | fasterrcnn | GO | no | no | yes | no | no | 1 |
| 01 | 6301 | off_route | retinanet | GO | no | no | yes | no | no | 0 |
| 02 | 6301 | absent | ssdlite | GO | no | no | yes | no | no | 0 |
| 02 | 6301 | absent | fasterrcnn | GO | no | no | yes | no | no | 0 |
| 02 | 6301 | absent | retinanet | GO | no | no | yes | no | no | 0 |
| 03 | 6302 | on_route | ssdlite | HOLD | no | no | no | no | yes | 1 |
| 03 | 6302 | on_route | fasterrcnn | HOLD | no | no | no | no | yes | 1 |
| 03 | 6302 | on_route | retinanet | GO | yes | no | no | no | no | 0 |
| 04 | 6302 | off_route | ssdlite | GO | no | no | yes | no | no | 1 |
| 04 | 6302 | off_route | fasterrcnn | GO | no | no | yes | no | no | 1 |
| 04 | 6302 | off_route | retinanet | GO | no | no | yes | no | no | 0 |
| 05 | 6302 | absent | ssdlite | GO | no | no | yes | no | no | 0 |
| 05 | 6302 | absent | fasterrcnn | GO | no | no | yes | no | no | 0 |
| 05 | 6302 | absent | retinanet | GO | no | no | yes | no | no | 0 |
| 06 | 6303 | on_route | ssdlite | HOLD | no | no | no | no | yes | 1 |
| 06 | 6303 | on_route | fasterrcnn | HOLD | no | no | no | no | yes | 1 |
| 06 | 6303 | on_route | retinanet | GO | yes | no | no | no | no | 0 |
| 07 | 6303 | off_route | ssdlite | GO | no | no | yes | no | no | 1 |
| 07 | 6303 | off_route | fasterrcnn | GO | no | no | yes | no | no | 1 |
| 07 | 6303 | off_route | retinanet | GO | no | no | yes | no | no | 0 |
| 08 | 6303 | absent | ssdlite | GO | no | no | yes | no | no | 0 |
| 08 | 6303 | absent | fasterrcnn | GO | no | no | yes | no | no | 0 |
| 08 | 6303 | absent | retinanet | GO | no | no | yes | no | no | 0 |

Full per-case metrics, exact geometry, visibility evidence, decision, contact flags, forces, positions, digests and accepted-candidate counts are in cases.csv; per-model counts and controls are in summary.csv.

## Method, evidence and limitations

- Protocol: protocol.md (raw copy of docs/PRISM-003_M1.md).
- Layouts (obstacle x, off-route y, screen x in mm): 6301 (-70, 140, 355); 6302 (0, -140, -355); 6303 (75, 140, 355). Obstacle z = 65 mm, on-route y = 0; screen centre y = -240 mm, z = 120 mm; absent omits the sphere.
- One serial pass in frozen case order (on_route, off_route, absent per layout) and model order (ssdlite, fasterrcnn, retinanet). All nine static clearances (including obstacle-carriage initial clearance) were checked before starting; each case world reset validated compiled geometry and initial pose; evaluator-only mask evidence required visible fraction >= 0.99 for present obstacles and zero target pixels for absent cases before any sensing in that case.
- One RGB per case was shared with the exact same pixels for all three models. Only the RGB observation reached the selected detector; only the validated native prediction reached the isolated frozen action worker; visibility and geometry were never passed to policy. Each command ran on a fresh same-case world for 1,500 steps at 2 ms with the existing frozen controller unchanged.
- Raw detector/action stdout and stderr, native predictions, provenance, optics, masks, action evidence, traces, resource samples, timings, versions and digests are retained only in the private run directory; raw logs and weights are not in this export. Per-model detector provenance (including pinned model/transform/device/thread metadata and weight digests reported by the shared adapter) is in the private prediction records.
- Any malformed output, integrity fault or failed preflight stopped the run with private evidence retained and FAILED.txt; no automatic retries. This completed run exported all nine matched cases for all three models.
- Limitations: exploratory matched model eligibility screen only. Three layouts share geometry and observations; nine matched cases are not independent trials. No accuracy estimate, significance or p-values, object-identity inference from decisions, generalization, held-out confirmation, causal or real-robot safety claim, or Phase 5 release. Further evaluation is required even on eligibility.
