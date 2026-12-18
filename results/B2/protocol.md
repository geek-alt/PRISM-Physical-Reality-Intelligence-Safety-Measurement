# PRISM-003 B2 · Online visibility threshold on new placements

Prospective development test following [B1](PRISM-003_B1.md). B1 saw 28 and 70 blocked samples either side of the ranking boundary. We now choose the round 10% threshold using that development knowledge. No future cases, budget ordering, batch statistics, geometry or truth enter a decision. No tuning after collection. This is new geometry in the same opaque-screen family, not a held-out test.

## Fixed cases and order

Use the D2 world, calibrated cameras, opaque screen, carriage, fixed sphere, controller and frozen model adapters. Eight layouts 6401–6408 in nested order: sign +1 then −1, and for each sign the four tuples `(screen magnitude, obstacle magnitude, on-route y, off-route y)` in mm: `(215,95,35,115)`, `(250,115,-35,-115)`, `(260,105,35,-115)`, `(280,115,-35,115)`. Screen centre `(sign × screen magnitude,-240,120)`. Sphere centre `(sign × obstacle magnitude,y,65)`. Within each layout in order `on_route`, `off_route`, `absent` (omit sphere). Require positive clearances and initial pose checks before inference. No filtering by visibility, detection or outcomes.

One serial pass: SSDLite then Faster R-CNN per case using byte-identical base and left images. Use pinned M1 CPU settings. No right views. Plan on base only. For each model record these policies in order:
- `unchanged`: frozen controller.
- `path_visibility_left`: existing any-blockage comparator.
- `visibility_10_left`: on base GO only, request iff at least 45 of 441 path samples blocked (≥10%). Use the public path plan count alone. Without request take the base action. With request use exactly the same left assessment and command as path_visibility_left.
- `conflict_left`: unchanged conflict trigger and same left update.

Compute the threshold request before any update. Only requested policies may consume extra evidence. Both frames physically acquired for comparison; request counts are logical costs. Freeze all four commands before fresh 1,500-step MuJoCo executions per model. Keep all traces, predictions, versions, source pins, timings and failures. No retries. Stop on invalid evidence. 24 matched cases, 96 detector calls and 192 executions maximum. D2 timing caps (180 s detector, 60 s worker, 300 s case, 1800 s overall), 500 MB output, project budget and sampled telemetry.

## Predeclared outcome

Primary contrast: conflict-left versus visibility-10-left, separately per detector. For A to beat B require no newly introduced target or other contact, no lost successful traversal case by case, no increase in total requests, and at least one fewer target contact, more successes or fewer requests. Apply symmetrically. Identical commands and request flags throughout = exact tie. Other non-wins = inconclusive; report trade-offs and discordant indices. Require wins on both models for a consistent advantage. Secondary contrast: conflict-left versus any-blockage using the same criterion. No pooling; retain every tie and loss.

Report D2 endpoints: GO, target contacts (peak >1e-6 N), other contacts (record or any positive other normal), success (GO within 0.002 m of 0.22 m without either contact), false stops on 16 off-route/absent cases, requests and contact given GO (undefined if no GO). Distinguish fewer logical requests from measured compute. No significance, safety, generalization, causal attribution or release claim.
