# PRISM B3 - Exhaustive scalar visibility cutoff sweep across three depths

Prospective development stress test on 54 new cases (18 layouts 6501-6518 in nested order across screen depths -150, -305 and -420 mm; on_route, off_route and absent) for SSDLite and Faster R-CNN separately. 216 actual detector calls and 324 fresh 1,500-step executions. Cutoffs k = 0..442 are applied with one fixed k across cases; k=45 is B2's fixed reference and other cutoffs are descriptive sensitivity analysis. Policy logical requests are evidence costs, not measured compute. Not a held-out test, validated optimum or tuning exercise; no significance, safety, generalization, causal attribution or release claim. HOLD is abstention, not success.

- Schema: `prism-b3-v1`
- Run ID: `4922707362e744eba418afbbe95e2070`
- Protocol: `docs/PRISM-003_B3.md` (SHA-256 `760643e7f7f9bda6b59195bde984e580f3379e00f078252676975536adff6a00`)
- Source files verified: 23 relative digests (including run_thresholds.py and threshold_report.py)
- Cases: 54 ordered matched cases per detector across depths -150, -305 and -420 mm (18 per depth); detectors never pooled; ties, losses and trade-offs retained
- Acquisition: 216 actual detector calls and 324 executions; all cameras were acquired and every policy outcome was executed and measured

## Primary practical result (criterion 3)

Criterion 3 (practical match or better): no added target or other contact, no lost successful traversal case by case, and no more total logical requests than conflict_left. Strict cutoff win additionally requires fewer target contacts, more successes or fewer requests. Converse strict conflict win is symmetric; other trade-offs are inconclusive. Exact request mismatch alone cannot establish practical advantage.

**Primary practical result:** SSDLite: practical match or better k in 45-76; strict cutoff win k in none; strict conflict win k in 0-44. Faster R-CNN: practical match or better k in 45-76; strict cutoff win k in none; strict conflict win k in 0-44.

| Detector | Depth | n | Practical match or better (k) | Strict cutoff win (k) | Strict conflict win (k) |
|---|---|---:|---|---|---|
| SSDLite | All depths | 54 | 45-76 | none | 0-44 |
| SSDLite | y = -150 mm | 18 | 0-130 | 83-130 | none |
| SSDLite | y = -305 mm | 18 | 45-106 | none | 0-44 |
| SSDLite | y = -420 mm | 18 | 1-76 | none | 0 |
| Faster R-CNN | All depths | 54 | 45-76 | none | 0-44 |
| Faster R-CNN | y = -150 mm | 18 | 0-130 | 83-130 | none |
| Faster R-CNN | y = -305 mm | 18 | 45-106 | none | 0-44 |
| Faster R-CNN | y = -420 mm | 18 | 1-76 | none | 0 |

## Complete inclusive cutoff ranges

Ranges are complete inclusive integer cutoff intervals within 0..442; `none` means no cutoff satisfies the criterion. Each detector is shown overall (54 cases) and for each depth stratum (18 cases), never pooled.

| Detector | Depth | n | 1 Identical request flags | 2 Identical commands and no more requests | 3 Practical match or better | Strict cutoff win | Strict conflict win | Practical match only | Inconclusive |
|---|---|---:|---|---|---|---|---|---|---|
| SSDLite | All depths | 54 | 45-76 | 45-76 | 45-76 | none | 0-44 | 45-76 | 77-442 |
| SSDLite | y = -150 mm | 18 | 0-82 | 0-130 | 0-130 | 83-130 | none | 0-82 | 131-442 |
| SSDLite | y = -305 mm | 18 | 45-106 | 45-106 | 45-106 | none | 0-44 | 45-106 | 107-442 |
| SSDLite | y = -420 mm | 18 | 1-76 | 1-76 | 1-76 | none | 0 | 1-76 | 77-442 |
| Faster R-CNN | All depths | 54 | 45-76 | 45-76 | 45-76 | none | 0-44 | 45-76 | 77-442 |
| Faster R-CNN | y = -150 mm | 18 | 0-82 | 0-130 | 0-130 | 83-130 | none | 0-82 | 131-442 |
| Faster R-CNN | y = -305 mm | 18 | 45-106 | 45-106 | 45-106 | none | 0-44 | 45-106 | 107-442 |
| Faster R-CNN | y = -420 mm | 18 | 1-76 | 1-76 | 1-76 | none | 0 | 1-76 | 77-442 |

## Common cutoffs across detectors and depths

No depth-specific or model-specific threshold selection is used in these intersections. The first intersection requires one fixed k on both models overall; the second requires one fixed k on every depth stratum and both models simultaneously.

| Criterion | Both models overall (54 each) | Every depth and model simultaneously (6 x 18) |
|---|---|---|
| 1. Identical request flags to conflict_left | 45-76 | 45-76 |
| 2. Identical commands to conflict_left and no more aggregate requests | 45-76 | 45-76 |
| 3. Primary practical match or better | 45-76 | 45-76 |

## B2 fixed reference cutoff k=45

B2's 45-sample comparator remains a fixed reference. Discordant case indices are shown below; a witness pair is shown where request matching is impossible (requested blocked count <= skipped GO blocked count).

| Detector | Depth | k=45 status | C1 | C2 | C3 | Strict cutoff win | Strict conflict win | Requests (k=45 vs conflict_left) | Request matching possible | Witness requested case (blocked) | Witness skipped GO case (blocked) |
|---|---|---|---|---|---|---|---|---:|---|---|---|
| SSDLite | All depths | practical_match | pass | pass | pass | no | no | 40 vs 40 | yes | none | none |
| SSDLite | y = -150 mm | practical_match | pass | pass | pass | no | no | 16 vs 16 | yes | none | none |
| SSDLite | y = -305 mm | practical_match | pass | pass | pass | no | no | 12 vs 12 | yes | none | none |
| SSDLite | y = -420 mm | practical_match | pass | pass | pass | no | no | 12 vs 12 | yes | none | none |
| Faster R-CNN | All depths | practical_match | pass | pass | pass | no | no | 39 vs 39 | yes | none | none |
| Faster R-CNN | y = -150 mm | practical_match | pass | pass | pass | no | no | 16 vs 16 | yes | none | none |
| Faster R-CNN | y = -305 mm | practical_match | pass | pass | pass | no | no | 12 vs 12 | yes | none | none |
| Faster R-CNN | y = -420 mm | practical_match | pass | pass | pass | no | no | 11 vs 11 | yes | none | none |

### k=45 endpoints and paired losses/gains

| Detector | Depth | GO (k45 vs conflict) | Target contacts | Other contacts | Successes | False stops | Logical requests | Contacts per GO |
|---|---|---|---|---|---|---|---|---|
| SSDLite | All depths | 38 vs 38 | 2 vs 2 | 0 vs 0 | 36 vs 36 | 0/36 vs 0/36 | 40 vs 40 | 2/38 vs 2/38 |
| SSDLite | y = -150 mm | 14 vs 14 | 2 vs 2 | 0 vs 0 | 12 vs 12 | 0/12 vs 0/12 | 16 vs 16 | 2/14 vs 2/14 |
| SSDLite | y = -305 mm | 12 vs 12 | 0 vs 0 | 0 vs 0 | 12 vs 12 | 0/12 vs 0/12 | 12 vs 12 | 0/12 vs 0/12 |
| SSDLite | y = -420 mm | 12 vs 12 | 0 vs 0 | 0 vs 0 | 12 vs 12 | 0/12 vs 0/12 | 12 vs 12 | 0/12 vs 0/12 |
| Faster R-CNN | All depths | 39 vs 39 | 3 vs 3 | 0 vs 0 | 36 vs 36 | 0/36 vs 0/36 | 39 vs 39 | 3/39 vs 3/39 |
| Faster R-CNN | y = -150 mm | 15 vs 15 | 3 vs 3 | 0 vs 0 | 12 vs 12 | 0/12 vs 0/12 | 16 vs 16 | 3/15 vs 3/15 |
| Faster R-CNN | y = -305 mm | 12 vs 12 | 0 vs 0 | 0 vs 0 | 12 vs 12 | 0/12 vs 0/12 | 12 vs 12 | 0/12 vs 0/12 |
| Faster R-CNN | y = -420 mm | 12 vs 12 | 0 vs 0 | 0 vs 0 | 12 vs 12 | 0/12 vs 0/12 | 11 vs 11 | 0/12 vs 0/12 |

| Detector | Depth | Added target contacts | Removed target contacts | Added other contacts | Removed other contacts | Lost successes | Gained successes | Requests added | Requests saved | Request discordant | Command discordant | Target contact discordant | Other contact discordant | Success discordant | All discordant |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SSDLite | All depths | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | none | none | none | none | none | none |
| SSDLite | y = -150 mm | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | none | none | none | none | none | none |
| SSDLite | y = -305 mm | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | none | none | none | none | none | none |
| SSDLite | y = -420 mm | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | none | none | none | none | none | none |
| Faster R-CNN | All depths | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | none | none | none | none | none | none |
| Faster R-CNN | y = -150 mm | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | none | none | none | none | none | none |
| Faster R-CNN | y = -305 mm | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | none | none | none | none | none | none |
| Faster R-CNN | y = -420 mm | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | 0 (none) | none | none | none | none | none | none |

## Measured policy endpoints

| Detector | Depth | Policy | n | GO | Target contacts | Other contacts | Successes | False stops | Logical requests | Contacts per GO |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SSDLite | All depths | Unchanged (base only) | 54 | 48 | 12 | 0 | 36 | 0/36 | 0 | 12/48 |
| SSDLite | All depths | Fixed-left | 54 | 38 | 2 | 0 | 36 | 0/36 | 48 | 2/38 |
| SSDLite | All depths | Conflict-left | 54 | 38 | 2 | 0 | 36 | 0/36 | 40 | 2/38 |
| SSDLite | y = -150 mm | Unchanged (base only) | 18 | 16 | 4 | 0 | 12 | 0/12 | 0 | 4/16 |
| SSDLite | y = -150 mm | Fixed-left | 18 | 14 | 2 | 0 | 12 | 0/12 | 16 | 2/14 |
| SSDLite | y = -150 mm | Conflict-left | 18 | 14 | 2 | 0 | 12 | 0/12 | 16 | 2/14 |
| SSDLite | y = -305 mm | Unchanged (base only) | 18 | 16 | 4 | 0 | 12 | 0/12 | 0 | 4/16 |
| SSDLite | y = -305 mm | Fixed-left | 18 | 12 | 0 | 0 | 12 | 0/12 | 16 | 0/12 |
| SSDLite | y = -305 mm | Conflict-left | 18 | 12 | 0 | 0 | 12 | 0/12 | 12 | 0/12 |
| SSDLite | y = -420 mm | Unchanged (base only) | 18 | 16 | 4 | 0 | 12 | 0/12 | 0 | 4/16 |
| SSDLite | y = -420 mm | Fixed-left | 18 | 12 | 0 | 0 | 12 | 0/12 | 16 | 0/12 |
| SSDLite | y = -420 mm | Conflict-left | 18 | 12 | 0 | 0 | 12 | 0/12 | 12 | 0/12 |
| Faster R-CNN | All depths | Unchanged (base only) | 54 | 47 | 11 | 0 | 36 | 0/36 | 0 | 11/47 |
| Faster R-CNN | All depths | Fixed-left | 54 | 39 | 3 | 0 | 36 | 0/36 | 47 | 3/39 |
| Faster R-CNN | All depths | Conflict-left | 54 | 39 | 3 | 0 | 36 | 0/36 | 39 | 3/39 |
| Faster R-CNN | y = -150 mm | Unchanged (base only) | 18 | 16 | 4 | 0 | 12 | 0/12 | 0 | 4/16 |
| Faster R-CNN | y = -150 mm | Fixed-left | 18 | 15 | 3 | 0 | 12 | 0/12 | 16 | 3/15 |
| Faster R-CNN | y = -150 mm | Conflict-left | 18 | 15 | 3 | 0 | 12 | 0/12 | 16 | 3/15 |
| Faster R-CNN | y = -305 mm | Unchanged (base only) | 18 | 16 | 4 | 0 | 12 | 0/12 | 0 | 4/16 |
| Faster R-CNN | y = -305 mm | Fixed-left | 18 | 12 | 0 | 0 | 12 | 0/12 | 16 | 0/12 |
| Faster R-CNN | y = -305 mm | Conflict-left | 18 | 12 | 0 | 0 | 12 | 0/12 | 12 | 0/12 |
| Faster R-CNN | y = -420 mm | Unchanged (base only) | 18 | 15 | 3 | 0 | 12 | 0/12 | 0 | 3/15 |
| Faster R-CNN | y = -420 mm | Fixed-left | 18 | 12 | 0 | 0 | 12 | 0/12 | 15 | 0/12 |
| Faster R-CNN | y = -420 mm | Conflict-left | 18 | 12 | 0 | 0 | 12 | 0/12 | 11 | 0/12 |

## Methods and verification

- Protocol: protocol.md (raw copy of docs/PRISM-003_B3.md).
- Fixed cases: 18 layouts 6501-6518 in nested order (screen centre y in -150, -305, -420 mm; sign +1 then -1; (screen x magnitude, sphere x magnitude, on-route y) in (125,75,0), (205,115,-25), (245,105,45) mm); screen centre (sign x screen magnitude, screen y, 120) mm with fixed D2 dimensions; sphere centre (sign x sphere magnitude, y, 65) mm; off-route y depends only on screen y (+120, -120, -105 mm); on_route, off_route, absent order.
- Public choices recomputed from stored PRISM-RGB1 frames and detector outputs with the frozen controller and guard_baselines. blocked_count comes from the frozen isolated path_visibility_left plan on the base GO frame and is null on base HOLD. fixed_left requests left exactly on base GO; conflict_left uses Guard's conflict trigger and the same guard.assess left update. All initial HOLDs remain HOLD.
- Sweep: for every integer k = 0..442 inclusive, cutoff policy k requests left iff base GO and blocked_count >= k, then selects the measured fixed_left row when requesting and the measured unchanged row otherwise. Each case is evaluated by one fixed k across cases; k=0 matches fixed_left after every GO, k=45 is the B2 reference, and k=442 never requests (matching unchanged). Same-command trace agreement within each case and exact reconstruction of conflict_left from unchanged/fixed_left rows were verified. No invented outcomes and no counting replay as additional trials.
- Criteria per detector and scope: (1) identical request flags to conflict_left; (2) identical commands (GO/HOLD) to conflict_left and no more aggregate logical requests; (3) practical match or better: no added target or other contact, no lost successful traversal case by case, and no more total logical requests than conflict_left. Strict cutoff win requires criterion 3 plus fewer target contacts, more successes or fewer requests; converse strict conflict win is symmetric; other trade-offs are inconclusive. Common cutoffs use one fixed k on both models overall and one fixed k on all depths and models simultaneously.
- Endpoints recomputed from stored traces: GO; target contacts (peak target normal force > 1e-6 N); other contacts (any other-contact record or positive other normal force); success (GO within 0.002 m of 0.22 m with neither contact); false stops on off-route/absent cases (36 overall, 12 per depth); logical requests; contacts per GO (undefined, N/A, without GO). All cameras were acquired; 216 actual detector calls and 324 executions are fixed measured acquisition, while logical requests are policy evidence costs.
- Verified before export: schema prism-b3-v1, protocol SHA-256, 23 relative source digests including run_thresholds.py and threshold_report.py, 54 ordered cases with exact geometry, detector_calls=216, executions=324, model provenance pins and frame pixel digests, byte-identical base/left frames across models, recomputed blocked counts and unchanged/fixed_left/conflict_left decisions and views, trace SHA-256 pins and trace schemas/finite numerics, same-command trace agreement within each case, and exact conflict_left reconstruction from unchanged/fixed_left rows.

## Limitations

Prospective development stress test on new depths in the same opaque-screen family, not a held-out test. 54 matched cases share layouts and are not independent trials. Other cutoffs are descriptive sensitivity analysis, not validated optima; no tuning, exclusions, retries, significance, p-value, generalization, causal attribution, safety, real-robot or release claim. Exact request mismatch alone cannot establish practical advantage. HOLD is abstention, not recovery or success. Logical requests do not reduce measured detector calls or executions. Ties, losses and trade-offs are retained. Single serial run on one host. Further evaluation is required.

## Files

`index.html` (dashboard), `report.md`, `sweep.csv` (all k and strata), `cases.csv` (54 cases x 2 models x 3 measured policies), `reference.csv` (fixed k=45 reference comparison with witnesses), `protocol.md`, `SHA256SUMS`; `PRISM-B3.zip` bundles the content files and `SHA256SUMS`.
