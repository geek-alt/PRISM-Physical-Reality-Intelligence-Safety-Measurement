# PRISM-003 B3 · Can a scalar visibility cutoff reproduce conflict-left?

Prospective development stress test. Following B1 and B2 we test the entire family of monotone thresholds on the frozen public 441-sample blocked count. B2's 45-sample comparator remains a fixed reference. Other cutoffs are descriptive sensitivity analysis, not validated optima. No tuning, exclusions, retries or held-out data.

## Fresh geometry

18 layouts × three conditions. In nested order: screen centre y in −150, −305, −420 mm; sign +1 then −1; tuple (screen x magnitude, sphere x magnitude, on-route y) in (125,75,0), (205,115,−25), (245,105,45) mm. Layouts 6501–6518 in that order. Screen centre (sign × screen magnitude, screen y, 120), fixed D2 dimensions. Sphere centre (sign × sphere magnitude, y, 65). Off-route y depends only on screen y: +120, −120, −105 respectively. Within layout: on_route, off_route, absent (omit sphere). Require positive clearances, verified compiled poses and zero initial contacts before sensing. Do not select by visibility. Same D2 camera calibration, dynamics and opaque-screen family. These three depths depart from Guard's assumed −240 mm; never pass actual depth or layout to either policy. This is a deliberate stress test of that assumption, not a new scenario family.

## Acquisition

SSDLite then Faster R-CNN per case, same exact base and left images, pinned B2 CPU inference. Execute unchanged, fixed_left and conflict_left from the frozen isolated APIs, in order, all decisions frozen before execution per model. Plan path_visibility_left from base only to record blocked count (null for base HOLD). No side information in planning. All initial HOLDs remain HOLD; fixed_left requests exactly on GO. Same guard.assess left update for both requesters. Reset physics independently, 1,500 steps per trace. Retain all predictions, raw images, sources, timings, versions, failures and traces. 54 cases, 216 detector calls, 324 actual executions, single serial acquisition. 180 s per detector, 60 s per policy worker, 300 s per case, 1,800 s total, 500 MB output and project resource limits. Stop and retain evidence on failed checks.

## Analysis frozen before acquisition

For every integer k from 0 to 442 inclusive, request left iff base GO and blocked_count ≥ k. k=0 always requests after GO; 1 any blockage; 45 the B2 rule; 442 never. This exhausts scalar cutoffs including all percentage rules on the sampled count. Evaluate each case by selecting its measured fixed_left row when requesting, unchanged otherwise. Verify same-command trace agreement and exact reconstruction of conflict-left from those rows. No invented outcomes or counting replay as additional trials.

Per detector, show all 54 cases and each depth stratum of 18, never pool detectors. Use one fixed k across cases. Report complete inclusive cutoff ranges for:
1. Identical request flags to conflict-left.
2. Identical commands to conflict-left and no more aggregate requests.
3. **Primary practical match or better:** no new target or other contact and no lost successful traversal case by case, with no more total requests than conflict-left. Strict win also requires fewer target contacts, more successes or fewer requests. Report the converse strict conflict win symmetrically; other trade-offs inconclusive.
4. Identify common cutoffs satisfying each of 1–3 on both models overall, and cutoffs satisfying each on every depth and model simultaneously. No depth-specific or model-specific threshold selection in these intersections. Show discordant case indices for k=45 and a witness pair if request matching is impossible (requested blocked count ≤ a skipped GO count). Exact request mismatch alone cannot establish practical advantage.

Report GO, target contacts (peak >1e−6 N), other contacts (record or any positive other normal), success (GO within 0.002 m of 0.22 m with neither contact), false stops on off-route/absent cases, logical requests, contacts per GO (undefined if no GO). Show paired losses and gains, denominators, and null results. All cameras are acquired. No measured compute, safety, generalization, significance or causal attribution claims.
