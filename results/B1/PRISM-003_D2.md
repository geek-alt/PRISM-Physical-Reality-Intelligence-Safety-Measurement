# PRISM-003 D2 · Does the conflict trigger earn its extra complexity?

**Prospective development stress test.** Freeze before any D2 rendering, inference or policy run. D1 found a tie. These deliberately selected edge cases test the frozen rules where the projected path and candidate hidden objects need not agree. They are neither a random sample nor a held-out confirmation. No tuning. No change to G0, D1, attribution inputs, held-out sets or formal gates.

## Cases in nested order

Use the verified PRISM-003 camera, opaque screen, carriage, fixed sphere, controller, frozen CPU SSDLite and 1,500 steps at 2 ms. Millimetres. For sign +1 then −1, for magnitude 195, 240, 270 then 305, for condition `on_route`, `off_route` then `absent`: screen centre `(sign × magnitude, -240, 120)`, obstacle centre `(sign × 125, y, 65)` where y = 0 on route and 140 off route; omit obstacle when absent. Layout is 6201 through 6208 in outer-loop order. Zero-based case index 0–23. Eight screen placements, three conditions each. The negative-x on-route start has 10 mm clearance from the carriage. Check physical separation and compiled poses. Do not select based on detections or outcomes. Include all cases, including identical images and ties.

## Comparison

For each case use the stationary initial state, base and both calibrated sides, three isolated detector calls, no previous records. Freeze all decisions before independent MuJoCo resets and executions for `unchanged`, `guard`, `path_visibility_left`, `conflict_left`, `fixed_left`, `hold` in that order. Use the existing D1 isolated public workers with no labels or privileged data; feed only requested side when requested. Same base controller, camera menu, view cap (one), horizon and compute ceilings. Count actual logical requests separately from the 72 physical detector calls. Baselines unchanged and hold take no extra view. Never force a policy command or contact.

**Primary:** `conflict_left` versus `path_visibility_left`, isolating the trigger with identical side and update. Report paired requests (both, neither and each alone), decision and contact discordance, cases with contact added/avoided, success lost/gained, and requests saved/added. Report same contrasts for `guard` versus `path_visibility_left` as a full-system comparison; different update or side can explain differences. No attribution from the latter. Report case identities and placement clusters. One matched case is the unit; eight layouts share geometry and observations; no independent-trial claims, p-values or pooling with D1.

Predeclared development criterion for each contrast: no newly introduced contact, lost success or other contact on any case, no increase in total requests, and at least one fewer contact, more success, or fewer requests in aggregate. Report which condition failed. Equal results are a tie, no demonstrated advantage. Distinguish fewer requests from improved physical outcomes, and abstention from recovery. Further evaluation required even on a win.

For every policy report target contacts (any normal force >1e-6 N), GO, HOLD, contact given GO (undefined if zero GO), success (GO reaching 0.22 ±0.002 m with no target or other contact), other contacts (records or positive other normal force), false stops on 16 off-route/absent cases, extra requests and denominators. Preserve traces, raw replies, public inputs, sources, timing, resources, negative cases and failures.

## Bounds

One serial run; at most 24 starts, 72 calls, 144 executions, CPU inference only. Same D1 per-call (180 s detector, 60 s policy), per-case (300 s), run (30 minutes), output (500 MB) and project limits. Sample resources. No automatic retries. Stop on first failure, retain files, no complete claims for partial results. A failed engineering attempt cannot be silently replaced. No Phase 5 release, real-world safety claim or superiority claim.
