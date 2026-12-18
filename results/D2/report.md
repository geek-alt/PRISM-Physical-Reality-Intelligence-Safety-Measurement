# PRISM-003 D2 paired development comparison

**Exploratory development simulation.** Deliberately selected edge cases from eight screen placements and three conditions (24 cases), six policies (144 policy executions), 72 actual detector calls. Not a random sample or held-out confirmation; no tuning, generalization, significance, p-values, pooling with D1, real-world safety claim or Phase 5 release.

Run ID: `d3619dd85c3d46c29c74ba47c06e0011`

## Key paired finding

**Primary (Conflict (left) vs Path visibility (left); isolates the trigger with identical side and update):**

Conflict (left) vs Path visibility (left). Target contacts Path visibility (left) 1/24 to Conflict (left) 1/24; successes 16/24 to 16/24; logical extra requests 15/24 to 11/24 (paired both 11, neither 9, Conflict (left) only 0, Path visibility (left) only 4). Target contacts added 0, avoided 0; successes lost 0, gained 0; requests saved 4, added 0.

Predeclared development criterion met; further evaluation is required even on a win.

**Full-system (Guard vs Path visibility (left); different update or side can explain differences; no attribution from this contrast):**

Guard vs Path visibility (left). Target contacts Path visibility (left) 1/24 to Guard 0/24; successes 16/24 to 12/24; logical extra requests 15/24 to 11/24 (paired both 11, neither 9, Guard only 0, Path visibility (left) only 4). Target contacts added 0, avoided 1; successes lost 4, gained 0; requests saved 4, added 0.

Predeclared development criterion not met; failed: no lost success.

## Explicit criterion components

### Conflict (left) vs Path visibility (left) (Primary trigger isolation)

- Status: **met**. Predeclared development criterion met; further evaluation is required even on a win.
- [pass] no added target contact: 0 added by Conflict (left)
- [pass] no lost success: 0 lost by Conflict (left)
- [pass] no added other contact: 0 added by Conflict (left)
- [pass] no increase in total logical requests: Conflict (left) 11 vs Path visibility (left) 15 total logical requests
- [pass] aggregate improvement (fewer target contacts, more successes, or fewer requests): target contacts 1 vs 1, successes 16 vs 16, requests 11 vs 15

### Guard vs Path visibility (left) (Full-system comparison (no attribution))

- Status: **failed**. Predeclared development criterion not met; failed: no lost success.
- [pass] no added target contact: 0 added by Guard
- [fail] no lost success: 4 lost by Guard
- [pass] no added other contact: 0 added by Guard
- [pass] no increase in total logical requests: Guard 11 vs Path visibility (left) 15 total logical requests
- [pass] aggregate improvement (fewer target contacts, more successes, or fewer requests): target contacts 0 vs 1, successes 12 vs 16, requests 11 vs 15

## Paired contrast details

### Conflict (left) vs Path visibility (left) (Primary trigger isolation)

Conflict (left) vs Path visibility (left). Target contacts Path visibility (left) 1/24 to Conflict (left) 1/24; successes 16/24 to 16/24; logical extra requests 15/24 to 11/24 (paired both 11, neither 9, Conflict (left) only 0, Path visibility (left) only 4). Target contacts added 0, avoided 0; successes lost 0, gained 0; requests saved 4, added 0.

- Paired logical requests: both requested 11, neither requested 9, Conflict (left) only 0, Path visibility (left) only 4; both requested with the same side 11, different side 0. Requests saved by Conflict (left): 4 (#07 6203 off_route, #08 6203 absent, #19 6207 off_route, #20 6207 absent); requests added by Conflict (left): 0 (none). Request-view discordant cases: 4 (#07 6203 off_route, #08 6203 absent, #19 6207 off_route, #20 6207 absent).
- Decision discordance: 0 case(s) (none).
- Target contact discordance: 0 case(s) (none); added by Conflict (left): 0 (none); avoided by Conflict (left): 0 (none).
- Successes: Path visibility (left) 16/24 vs Conflict (left) 16/24; gained by Conflict (left): 0 (none); lost by Conflict (left): 0 (none).
- Other contacts: Path visibility (left) 0/24 vs Conflict (left) 0/24; added by Conflict (left): 0 (none); avoided by Conflict (left): 0 (none).
- Discordant cases (request side, decision, contacts or success): 4 (#07 6203 off_route, #08 6203 absent, #19 6207 off_route, #20 6207 absent). Placement clusters touched: 6203 (x=+270 mm), 6207 (x=-270 mm).
- Target contacts avoided: 0 (HOLD abstention: 0; GO reaching goal without contact: 0; other: 0). HOLD is abstention, not recovery.
- Only logical request count changes; physical outcomes (target contacts, other contacts and successes) are unchanged. This is a cost difference, not a physical-outcome gain.

### Guard vs Path visibility (left) (Full-system comparison (no attribution))

Guard vs Path visibility (left). Target contacts Path visibility (left) 1/24 to Guard 0/24; successes 16/24 to 12/24; logical extra requests 15/24 to 11/24 (paired both 11, neither 9, Guard only 0, Path visibility (left) only 4). Target contacts added 0, avoided 1; successes lost 4, gained 0; requests saved 4, added 0.

- Paired logical requests: both requested 11, neither requested 9, Guard only 0, Path visibility (left) only 4; both requested with the same side 6, different side 5. Requests saved by Guard: 4 (#07 6203 off_route, #08 6203 absent, #19 6207 off_route, #20 6207 absent); requests added by Guard: 0 (none). Request-view discordant cases: 9 (#07 6203 off_route, #08 6203 absent, #12 6205 on_route, #13 6205 off_route, #14 6205 absent, #16 6206 off_route, #17 6206 absent, #19 6207 off_route, #20 6207 absent).
- Decision discordance: 5 case(s) (#01 6201 off_route, #04 6202 off_route, #12 6205 on_route, #13 6205 off_route, #16 6206 off_route).
- Target contact discordance: 1 case(s) (#12 6205 on_route); added by Guard: 0 (none); avoided by Guard: 1 (#12 6205 on_route).
- Successes: Path visibility (left) 16/24 vs Guard 12/24; gained by Guard: 0 (none); lost by Guard: 4 (#01 6201 off_route, #04 6202 off_route, #13 6205 off_route, #16 6206 off_route).
- Other contacts: Path visibility (left) 0/24 vs Guard 0/24; added by Guard: 0 (none); avoided by Guard: 0 (none).
- Discordant cases (request side, decision, contacts or success): 11 (#01 6201 off_route, #04 6202 off_route, #07 6203 off_route, #08 6203 absent, #12 6205 on_route, #13 6205 off_route, #14 6205 absent, #16 6206 off_route, #17 6206 absent, #19 6207 off_route, #20 6207 absent). Placement clusters touched: 6201 (x=+195 mm), 6202 (x=+240 mm), 6203 (x=+270 mm), 6205 (x=-195 mm), 6206 (x=-240 mm), 6207 (x=-270 mm).
- Target contacts avoided: 1 (HOLD abstention: 1; GO reaching goal without contact: 0; other: 0). HOLD is abstention, not recovery.
- Physical outcomes change in favor of Guard on aggregate target contacts or successes; request count is reported separately.

## Policy comparison

| Policy | GO | HOLD | Successes | Target contacts | Other contacts | False stops | Extra requests | Contact given GO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unchanged (base only) | 19/24 | 5/24 | 16/24 | 3/24 | 0/24 | 0/16 | 0/24 | 3/19 |
| Guard | 12/24 | 12/24 | 12/24 | 0/24 | 0/24 | 4/16 | 11/24 | 0/12 |
| Path visibility (left) | 17/24 | 7/24 | 16/24 | 1/24 | 0/24 | 0/16 | 15/24 | 1/17 |
| Conflict (left) | 17/24 | 7/24 | 16/24 | 1/24 | 0/24 | 0/16 | 11/24 | 1/17 |
| Fixed left | 17/24 | 7/24 | 16/24 | 1/24 | 0/24 | 0/16 | 19/24 | 1/17 |
| Always HOLD | 0/24 | 24/24 | 0/24 | 0/24 | 0/24 | 16/16 | 0/24 | N/A |

Counts are matched cases out of 24; false-stop denominator is the 16 off-route and absent cases. HOLD is abstention, not success or recovery. Contact given GO is N/A when GO = 0. Extra requests are logical side-frame requests, not extra detector calls (72 actual detector calls). All ties and worse results are retained; no single-metric ranking. Left/right request splits and max peak target force are in summary.csv; exact screen_mm and obstacle_mm (null for absent) appear in cases.csv.

## Case outcomes and placement clusters

All 144 case-policy rows are in cases.csv (decision, requested side, extra request, target contact, peak target force, other contact, success, false stop, final position, trace SHA-256) with exact index, layout, sign, magnitude_mm, condition, screen_mm and obstacle_mm. Placement clusters are layouts 6201-6208: 6201 (x=+195 mm), 6202 (x=+240 mm), 6203 (x=+270 mm), 6204 (x=+305 mm), 6205 (x=-195 mm), 6206 (x=-240 mm), 6207 (x=-270 mm), 6208 (x=-305 mm); each has on_route, off_route and absent cases at indices 3k, 3k+1, 3k+2. index.html shows the same outcomes grouped by case in expandable sections.

## Method, costs and verification

- Protocol: protocol.md (raw copy of docs/PRISM-003_D2.md).
- One serial prospective development run on 24 deliberately selected edge cases in frozen order: eight screen placements (sign +1 then -1; magnitude 195, 240, 270, 305 mm) as layouts 6201-6208, each with on_route, off_route and absent conditions; six policies per case in frozen order, each a fresh reset and 1,500 steps at 2 ms; 72 actual local CPU detector calls (base, left, right per case).
- Metrics recomputed from stored traces: target contact any target normal force > 1e-6 N; other contact any other-contact record or positive other normal force; success GO reaching 0.22 m +/- 0.002 m with neither contact; false stop HOLD on off_route or absent; extra request logical side-frame request (not an extra detector call or timing); contact given GO undefined (N/A) without GO.
- Primary contrast isolates the trigger with identical side and update. Full-system Guard vs path visibility can differ in update or side; no attribution from it.
- Verified before export: schema, protocol digest, source digests, versions, detector_calls = 72, exact 24-case order and screen/obstacle geometry, completeness of six policy rows per case, decisions and allowed requests, base/left/right PRISM-RGB1 frame sizes and headers, trace SHA-256 hashes, trace size/length/finite numerics. Raw logs remain local and are not included in portable outputs.

## Limitations

Deliberately selected edge-case development simulation only; 24 matched cases from eight layouts that share geometry and observations, not independent trials. No random sampling, held-out confirmation, tuning, p-values, pooling with D1, novelty, significance, causal attribution from the full-system contrast, Phase 5 release or real-robot safety claim. HOLD is abstention, not recovery; fewer requests are a cost difference, not a physical-outcome improvement. Further evaluation is required even on a met criterion. Single run on one host.
