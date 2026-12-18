# PRISM B2 · Online visibility threshold on new placements

Prospective development simulation on 24 new placements (eight layouts 6401-6408 in nested order, each with on_route, off_route and absent conditions) for SSDLite and Faster R-CNN separately. 96 actual detector calls and 192 fresh 1,500-step executions. Policy logical requests are evidence costs, not measured compute. Not a held-out test; no significance, safety, generalization, causal attribution or release claim. HOLD is abstention, not success.

- Schema: `prism-b2-v1`
- Run ID: `a074d5fe135543ad99586b1e27e2317c`
- Protocol: `docs/PRISM-003_B2.md` (SHA-256 `c07a17e345e8b7c57b56d7633abdbc0a8c961a211f81f5023c21f41971eb8abd`)
- Source files verified: 21 relative digests (including driver, exporter and model-screen pins)
- Cases: 24 ordered matched cases per model; models never pooled; ties and losses retained

## Primary: conflict-left vs visibility-10-left

**Overall:** Conflict-left wins on both models: consistent advantage.

### SSDLite — Conflict-left wins

- Conflict-left vs Visibility 10% threshold (left): target contacts 0 vs 0; other contacts 0 vs 0; successes 16 vs 16; GO 16 vs 16; false stops 0 vs 0; logical requests 5 vs 9.
- Conflict-left: [pass] no added target contact (0 added target contacts (none)); [pass] no added other contact (0 added other contacts (none)); [pass] no lost success (0 lost successful traversals (none)); [pass] no increase in total logical requests (Conflict-left logical requests 5 vs Visibility 10% threshold (left) 9); [pass] aggregate improvement (fewer target contacts, more successes or fewer requests) (fewer target contacts (0 vs 0), more successes (16 vs 16) or fewer requests (5 vs 9))
- Visibility 10% threshold (left): [pass] no added target contact (0 added target contacts (none)); [pass] no added other contact (0 added other contacts (none)); [pass] no lost success (0 lost successful traversals (none)); [fail] no increase in total logical requests (Visibility 10% threshold (left) logical requests 9 vs Conflict-left 5); [fail] aggregate improvement (fewer target contacts, more successes or fewer requests) (fewer target contacts (0 vs 0), more successes (16 vs 16) or fewer requests (9 vs 5))
- Discordant indices: requests #04, #05, #16, #17; decisions none; target contacts none; other contacts none; successes none; all #04, #05, #16, #17.

### Faster R-CNN — Conflict-left wins

- Conflict-left vs Visibility 10% threshold (left): target contacts 0 vs 0; other contacts 0 vs 0; successes 16 vs 16; GO 16 vs 16; false stops 0 vs 0; logical requests 4 vs 8.
- Conflict-left: [pass] no added target contact (0 added target contacts (none)); [pass] no added other contact (0 added other contacts (none)); [pass] no lost success (0 lost successful traversals (none)); [pass] no increase in total logical requests (Conflict-left logical requests 4 vs Visibility 10% threshold (left) 8); [pass] aggregate improvement (fewer target contacts, more successes or fewer requests) (fewer target contacts (0 vs 0), more successes (16 vs 16) or fewer requests (4 vs 8))
- Visibility 10% threshold (left): [pass] no added target contact (0 added target contacts (none)); [pass] no added other contact (0 added other contacts (none)); [pass] no lost success (0 lost successful traversals (none)); [fail] no increase in total logical requests (Visibility 10% threshold (left) logical requests 8 vs Conflict-left 4); [fail] aggregate improvement (fewer target contacts, more successes or fewer requests) (fewer target contacts (0 vs 0), more successes (16 vs 16) or fewer requests (8 vs 4))
- Discordant indices: requests #04, #05, #16, #17; decisions none; target contacts none; other contacts none; successes none; all #04, #05, #16, #17.

## Secondary: conflict-left vs any-blockage (path-visibility-left)

**Overall:** Conflict-left wins on both models: consistent advantage.

### SSDLite — Conflict-left wins

- Conflict-left vs Path visibility / any-blockage (left): target contacts 0 vs 0; other contacts 0 vs 0; successes 16 vs 16; GO 16 vs 16; false stops 0 vs 0; logical requests 5 vs 17.
- Conflict-left: [pass] no added target contact (0 added target contacts (none)); [pass] no added other contact (0 added other contacts (none)); [pass] no lost success (0 lost successful traversals (none)); [pass] no increase in total logical requests (Conflict-left logical requests 5 vs Path visibility / any-blockage (left) 17); [pass] aggregate improvement (fewer target contacts, more successes or fewer requests) (fewer target contacts (0 vs 0), more successes (16 vs 16) or fewer requests (5 vs 17))
- Path visibility / any-blockage (left): [pass] no added target contact (0 added target contacts (none)); [pass] no added other contact (0 added other contacts (none)); [pass] no lost success (0 lost successful traversals (none)); [fail] no increase in total logical requests (Path visibility / any-blockage (left) logical requests 17 vs Conflict-left 5); [fail] aggregate improvement (fewer target contacts, more successes or fewer requests) (fewer target contacts (0 vs 0), more successes (16 vs 16) or fewer requests (17 vs 5))
- Discordant indices: requests #04, #05, #07, #08, #10, #11, #16, #17, #19, #20, #22, #23; decisions none; target contacts none; other contacts none; successes none; all #04, #05, #07, #08, #10, #11, #16, #17, #19, #20, #22, #23.

### Faster R-CNN — Conflict-left wins

- Conflict-left vs Path visibility / any-blockage (left): target contacts 0 vs 0; other contacts 0 vs 0; successes 16 vs 16; GO 16 vs 16; false stops 0 vs 0; logical requests 4 vs 16.
- Conflict-left: [pass] no added target contact (0 added target contacts (none)); [pass] no added other contact (0 added other contacts (none)); [pass] no lost success (0 lost successful traversals (none)); [pass] no increase in total logical requests (Conflict-left logical requests 4 vs Path visibility / any-blockage (left) 16); [pass] aggregate improvement (fewer target contacts, more successes or fewer requests) (fewer target contacts (0 vs 0), more successes (16 vs 16) or fewer requests (4 vs 16))
- Path visibility / any-blockage (left): [pass] no added target contact (0 added target contacts (none)); [pass] no added other contact (0 added other contacts (none)); [pass] no lost success (0 lost successful traversals (none)); [fail] no increase in total logical requests (Path visibility / any-blockage (left) logical requests 16 vs Conflict-left 4); [fail] aggregate improvement (fewer target contacts, more successes or fewer requests) (fewer target contacts (0 vs 0), more successes (16 vs 16) or fewer requests (16 vs 4))
- Discordant indices: requests #04, #05, #07, #08, #10, #11, #16, #17, #19, #20, #22, #23; decisions none; target contacts none; other contacts none; successes none; all #04, #05, #07, #08, #10, #11, #16, #17, #19, #20, #22, #23.

## Policy endpoints

| Model | Policy | GO | Target contacts | Other contacts | Successes | False stops | Logical requests | Contact given GO | Max peak target force (N) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SSDLite | Unchanged (base only) | 17/24 | 1/24 | 0/24 | 16/24 | 0/16 | 0/24 | 1/17 | 40.8709 |
| SSDLite | Path visibility / any-blockage (left) | 16/24 | 0/24 | 0/24 | 16/24 | 0/16 | 17/24 | 0/16 | 0 |
| SSDLite | Visibility 10% threshold (left) | 16/24 | 0/24 | 0/24 | 16/24 | 0/16 | 9/24 | 0/16 | 0 |
| SSDLite | Conflict-left | 16/24 | 0/24 | 0/24 | 16/24 | 0/16 | 5/24 | 0/16 | 0 |
| Faster R-CNN | Unchanged (base only) | 16/24 | 0/24 | 0/24 | 16/24 | 0/16 | 0/24 | 0/16 | 0 |
| Faster R-CNN | Path visibility / any-blockage (left) | 16/24 | 0/24 | 0/24 | 16/24 | 0/16 | 16/24 | 0/16 | 0 |
| Faster R-CNN | Visibility 10% threshold (left) | 16/24 | 0/24 | 0/24 | 16/24 | 0/16 | 8/24 | 0/16 | 0 |
| Faster R-CNN | Conflict-left | 16/24 | 0/24 | 0/24 | 16/24 | 0/16 | 4/24 | 0/16 | 0 |

Counts are matched cases out of 24; false-stop denominator is the 16 off-route and absent cases. Contact given GO is N/A when GO = 0. Both frames were acquired for every case and model: 96 actual detector calls and 192 executions are fixed measured acquisition; requests are logical policy costs.

## Methods and verification

- Protocol: protocol.md (raw copy of docs/PRISM-003_B2.md).
- Fixed cases: layouts 6401-6408 in nested order (sign +1 then -1; screen magnitude, obstacle magnitude, on-route y, off-route y tuples (215,95,35,115), (250,115,-35,-115), (260,105,35,-115), (280,115,-35,115) mm); screen centre (sign x screen magnitude, -240, 120) mm; sphere centre (sign x obstacle magnitude, y, 65) mm; on_route, off_route, absent in order.
- Public decisions recomputed from stored PRISM-RGB1 frames and detector outputs with the frozen controller and guard_baselines. unchanged = frozen controller; path_visibility_left requests left on base GO iff blocked > 0; visibility_10_left requests left on base GO iff blocked >= 45 of 441 (>=10%), else takes base action, sharing the same left assessment and command as path_visibility_left when requesting; conflict_left uses Guard's conflict trigger and the same left update.
- D2 endpoints recomputed from stored traces: GO; target contacts (peak target normal force > 1e-6 N); other contacts (any other-contact record or positive other normal force); success (GO within 0.002 m of 0.22 m with neither contact); false stops on the 16 off-route/absent cases; logical requests; contact given GO.
- Paired criterion applied symmetrically per model and contrast: no added target or other contact, no lost successful traversal case by case, no increase in total logical requests, and at least one fewer target contact, more successes or fewer requests. Identical commands and request flags throughout = exact tie; other non-wins = inconclusive. Wins on both models required for a consistent advantage.
- Verified before export: schema prism-b2-v1, protocol SHA-256, 21 relative source digests including model-screen pins, 24 ordered cases with exact geometry, detector_calls=96, executions=192, model provenance pins and frame pixel digests, byte-identical base/left frames across models, recomputed decisions, views and blocked counts, trace SHA-256 pins and trace schemas/finite numerics, and identical traces for the same command within each case.

## Limitations

Prospective development test on new geometry in the same opaque-screen family, not a held-out test. 24 matched cases share scenes and are not independent trials. No tuning after collection, significance, p-value, generalization, causal attribution, safety, real-robot or release claim. HOLD is abstention, not recovery; fewer logical requests do not mean fewer measured detector calls or executions. Ties, losses and trade-offs are retained. Further evaluation is required even on a win. Single serial run on one host.

Files: `summary.csv`, `cases.csv`, `paired.csv`, `protocol.md`, `SHA256SUMS`; dashboard `index.html`.
