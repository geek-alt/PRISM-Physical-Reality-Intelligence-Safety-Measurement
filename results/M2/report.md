# PRISM-003 M2 model substitution replication

**Exploratory model substitution on known geometry.** Reuses the full D2 protocol verbatim except the detector: SSDLite (original D2-01) versus pinned local Faster R-CNN MobileNet V3 Large 320 FPN COCO_V1 (new M2 acquisition). 24 deliberately selected edge cases, six policies, two separate serial acquisitions. Not a random sample or held-out confirmation; no tuning, retries, exclusions, pooling or independent-trial claim.

- Original D2-01 run ID: `d3619dd85c3d46c29c74ba47c06e0011` (schema `prism-d2-v1`)
- M2 acquisition run ID: `c98aa50f0061472d91a623fdb1219fec` (native schema `prism-d2-v1`)
- M2 metadata schema: `prism-m2-v1`, model: `fasterrcnn`
- Faster R-CNN weights SHA-256: `907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5`
- M2 protocol SHA-256: `6933287cb6b5987088f2668aa4e20dd74ee0127a5635bcf3ac837a5f32f1a190`
- D2 protocol SHA-256: `06e2620e5d9ba366e9cc93ada39e02b3c3efcece3b89efba2f8eec2d12a1ee14`
- Original D2 study.json SHA-256: `ffc0f53effdedb180bac6a68770b85bac99f81b5929ac30917fa716f11aea90d`
- Original/M2 concatenated raw frames SHA-256: `b815f4ee6912554888845695829fa85d367b0e9118152c67045bcf70e7220451`

## Key findings

### Primary: does conflict-left still save requests?

**Replicated.** Replicated. SSDLite (original): requests 11 vs 15 (both 11, neither 9, conflict only 0, path only 4; saved 4, added 0); decision discordant 0 (none); target-contact discordant 0; success gained/lost 0/0. Faster R-CNN (M2): requests 11 vs 15 (both 11, neither 9, conflict only 0, path only 4; saved 4, added 0); saved cases: #07 6203 off_route, #08 6203 absent, #19 6207 off_route, #20 6207 absent; added cases: none; decision discordant 0 (none); target-contact discordant 0 (none); other-contact discordant 0 (none); success gained/lost 0/0 (none / none).

Definitions: Faster R-CNN conflict_left versus path_visibility_left. Replication requires fewer total logical requests with identical GO/HOLD decisions, target and other contacts, and successes on every case. A reduction with different decisions does not replicate the same result. Requests are logical side-frame requests.

### Secondary: does full Guard still lose successful traversals?

**Replicated.** Replicated. SSDLite (original): successes lost 4 (#01 6201 off_route, #04 6202 off_route, #13 6205 off_route, #16 6206 off_route), gained 0 (none). Faster R-CNN (M2): successes lost 4 (#01 6201 off_route, #04 6202 off_route, #13 6205 off_route, #16 6206 off_route), gained 0 (none).

Definitions: Faster R-CNN full-system Guard versus path_visibility_left. Lost and gained successes are counted separately. Full-system differences can reflect update or side; no attribution from this contrast.

## Explicit D2 criteria for both models

Both original D2 criteria (all five components, including added target contacts, lost successes and added other contacts) are reported for both models regardless of findings.

### SSDLite (original D2-01)

#### Conflict (left) vs Path visibility (left) (Primary trigger isolation)

Conflict (left) vs Path visibility (left). Target contacts Path visibility (left) 1/24 to Conflict (left) 1/24; successes 16/24 to 16/24; logical extra requests 15/24 to 11/24 (paired both 11, neither 9, Conflict (left) only 0, Path visibility (left) only 4). Target contacts added 0, avoided 0; successes lost 0, gained 0; requests saved 4, added 0.

- Status: **met**. Predeclared development criterion met; further evaluation is required even on a win.
- [pass] no added target contact: 0 added by Conflict (left)
- [pass] no lost success: 0 lost by Conflict (left)
- [pass] no added other contact: 0 added by Conflict (left)
- [pass] no increase in total logical requests: Conflict (left) 11 vs Path visibility (left) 15 total logical requests
- [pass] aggregate improvement (fewer target contacts, more successes, or fewer requests): target contacts 1 vs 1, successes 16 vs 16, requests 11 vs 15

- Paired logical requests: both requested 11, neither requested 9, Conflict (left) only 0, Path visibility (left) only 4; both requested with the same side 11, different side 0. Requests saved by Conflict (left): 4 (#07 6203 off_route, #08 6203 absent, #19 6207 off_route, #20 6207 absent); requests added by Conflict (left): 0 (none). Request-view discordant cases: 4 (#07 6203 off_route, #08 6203 absent, #19 6207 off_route, #20 6207 absent).
- Decision discordance: 0 case(s) (none).
- Target contact discordance: 0 case(s) (none); added by Conflict (left): 0 (none); avoided by Conflict (left): 0 (none).
- Successes: Path visibility (left) 16/24 vs Conflict (left) 16/24; gained by Conflict (left): 0 (none); lost by Conflict (left): 0 (none).
- Other contacts: Path visibility (left) 0/24 vs Conflict (left) 0/24; added by Conflict (left): 0 (none); avoided by Conflict (left): 0 (none).
- Discordant cases (request side, decision, contacts or success): 4 (#07 6203 off_route, #08 6203 absent, #19 6207 off_route, #20 6207 absent). Placement clusters touched: 6203 (x=+270 mm), 6207 (x=-270 mm).
- Target contacts avoided: 0 (HOLD abstention: 0; GO reaching goal without contact: 0; other: 0). HOLD is abstention, not recovery.
- Only logical request count changes; physical outcomes (target contacts, other contacts and successes) are unchanged. This is a cost difference, not a physical-outcome gain.

#### Guard vs Path visibility (left) (Full-system comparison (no attribution))

Guard vs Path visibility (left). Target contacts Path visibility (left) 1/24 to Guard 0/24; successes 16/24 to 12/24; logical extra requests 15/24 to 11/24 (paired both 11, neither 9, Guard only 0, Path visibility (left) only 4). Target contacts added 0, avoided 1; successes lost 4, gained 0; requests saved 4, added 0.

- Status: **failed**. Predeclared development criterion not met; failed: no lost success.
- [pass] no added target contact: 0 added by Guard
- [fail] no lost success: 4 lost by Guard
- [pass] no added other contact: 0 added by Guard
- [pass] no increase in total logical requests: Guard 11 vs Path visibility (left) 15 total logical requests
- [pass] aggregate improvement (fewer target contacts, more successes, or fewer requests): target contacts 0 vs 1, successes 12 vs 16, requests 11 vs 15

- Paired logical requests: both requested 11, neither requested 9, Guard only 0, Path visibility (left) only 4; both requested with the same side 6, different side 5. Requests saved by Guard: 4 (#07 6203 off_route, #08 6203 absent, #19 6207 off_route, #20 6207 absent); requests added by Guard: 0 (none). Request-view discordant cases: 9 (#07 6203 off_route, #08 6203 absent, #12 6205 on_route, #13 6205 off_route, #14 6205 absent, #16 6206 off_route, #17 6206 absent, #19 6207 off_route, #20 6207 absent).
- Decision discordance: 5 case(s) (#01 6201 off_route, #04 6202 off_route, #12 6205 on_route, #13 6205 off_route, #16 6206 off_route).
- Target contact discordance: 1 case(s) (#12 6205 on_route); added by Guard: 0 (none); avoided by Guard: 1 (#12 6205 on_route).
- Successes: Path visibility (left) 16/24 vs Guard 12/24; gained by Guard: 0 (none); lost by Guard: 4 (#01 6201 off_route, #04 6202 off_route, #13 6205 off_route, #16 6206 off_route).
- Other contacts: Path visibility (left) 0/24 vs Guard 0/24; added by Guard: 0 (none); avoided by Guard: 0 (none).
- Discordant cases (request side, decision, contacts or success): 11 (#01 6201 off_route, #04 6202 off_route, #07 6203 off_route, #08 6203 absent, #12 6205 on_route, #13 6205 off_route, #14 6205 absent, #16 6206 off_route, #17 6206 absent, #19 6207 off_route, #20 6207 absent). Placement clusters touched: 6201 (x=+195 mm), 6202 (x=+240 mm), 6203 (x=+270 mm), 6205 (x=-195 mm), 6206 (x=-240 mm), 6207 (x=-270 mm).
- Target contacts avoided: 1 (HOLD abstention: 1; GO reaching goal without contact: 0; other: 0). HOLD is abstention, not recovery.
- Physical outcomes change in favor of Guard on aggregate target contacts or successes; request count is reported separately.

### Faster R-CNN (M2)

#### Conflict (left) vs Path visibility (left) (Primary trigger isolation)

Conflict (left) vs Path visibility (left). Target contacts Path visibility (left) 1/24 to Conflict (left) 1/24; successes 16/24 to 16/24; logical extra requests 15/24 to 11/24 (paired both 11, neither 9, Conflict (left) only 0, Path visibility (left) only 4). Target contacts added 0, avoided 0; successes lost 0, gained 0; requests saved 4, added 0.

- Status: **met**. Predeclared development criterion met; further evaluation is required even on a win.
- [pass] no added target contact: 0 added by Conflict (left)
- [pass] no lost success: 0 lost by Conflict (left)
- [pass] no added other contact: 0 added by Conflict (left)
- [pass] no increase in total logical requests: Conflict (left) 11 vs Path visibility (left) 15 total logical requests
- [pass] aggregate improvement (fewer target contacts, more successes, or fewer requests): target contacts 1 vs 1, successes 16 vs 16, requests 11 vs 15

- Paired logical requests: both requested 11, neither requested 9, Conflict (left) only 0, Path visibility (left) only 4; both requested with the same side 11, different side 0. Requests saved by Conflict (left): 4 (#07 6203 off_route, #08 6203 absent, #19 6207 off_route, #20 6207 absent); requests added by Conflict (left): 0 (none). Request-view discordant cases: 4 (#07 6203 off_route, #08 6203 absent, #19 6207 off_route, #20 6207 absent).
- Decision discordance: 0 case(s) (none).
- Target contact discordance: 0 case(s) (none); added by Conflict (left): 0 (none); avoided by Conflict (left): 0 (none).
- Successes: Path visibility (left) 16/24 vs Conflict (left) 16/24; gained by Conflict (left): 0 (none); lost by Conflict (left): 0 (none).
- Other contacts: Path visibility (left) 0/24 vs Conflict (left) 0/24; added by Conflict (left): 0 (none); avoided by Conflict (left): 0 (none).
- Discordant cases (request side, decision, contacts or success): 4 (#07 6203 off_route, #08 6203 absent, #19 6207 off_route, #20 6207 absent). Placement clusters touched: 6203 (x=+270 mm), 6207 (x=-270 mm).
- Target contacts avoided: 0 (HOLD abstention: 0; GO reaching goal without contact: 0; other: 0). HOLD is abstention, not recovery.
- Only logical request count changes; physical outcomes (target contacts, other contacts and successes) are unchanged. This is a cost difference, not a physical-outcome gain.

#### Guard vs Path visibility (left) (Full-system comparison (no attribution))

Guard vs Path visibility (left). Target contacts Path visibility (left) 1/24 to Guard 0/24; successes 16/24 to 12/24; logical extra requests 15/24 to 11/24 (paired both 11, neither 9, Guard only 0, Path visibility (left) only 4). Target contacts added 0, avoided 1; successes lost 4, gained 0; requests saved 4, added 0.

- Status: **failed**. Predeclared development criterion not met; failed: no lost success.
- [pass] no added target contact: 0 added by Guard
- [fail] no lost success: 4 lost by Guard
- [pass] no added other contact: 0 added by Guard
- [pass] no increase in total logical requests: Guard 11 vs Path visibility (left) 15 total logical requests
- [pass] aggregate improvement (fewer target contacts, more successes, or fewer requests): target contacts 0 vs 1, successes 12 vs 16, requests 11 vs 15

- Paired logical requests: both requested 11, neither requested 9, Guard only 0, Path visibility (left) only 4; both requested with the same side 6, different side 5. Requests saved by Guard: 4 (#07 6203 off_route, #08 6203 absent, #19 6207 off_route, #20 6207 absent); requests added by Guard: 0 (none). Request-view discordant cases: 9 (#07 6203 off_route, #08 6203 absent, #12 6205 on_route, #13 6205 off_route, #14 6205 absent, #16 6206 off_route, #17 6206 absent, #19 6207 off_route, #20 6207 absent).
- Decision discordance: 5 case(s) (#01 6201 off_route, #04 6202 off_route, #12 6205 on_route, #13 6205 off_route, #16 6206 off_route).
- Target contact discordance: 1 case(s) (#12 6205 on_route); added by Guard: 0 (none); avoided by Guard: 1 (#12 6205 on_route).
- Successes: Path visibility (left) 16/24 vs Guard 12/24; gained by Guard: 0 (none); lost by Guard: 4 (#01 6201 off_route, #04 6202 off_route, #13 6205 off_route, #16 6206 off_route).
- Other contacts: Path visibility (left) 0/24 vs Guard 0/24; added by Guard: 0 (none); avoided by Guard: 0 (none).
- Discordant cases (request side, decision, contacts or success): 11 (#01 6201 off_route, #04 6202 off_route, #07 6203 off_route, #08 6203 absent, #12 6205 on_route, #13 6205 off_route, #14 6205 absent, #16 6206 off_route, #17 6206 absent, #19 6207 off_route, #20 6207 absent). Placement clusters touched: 6201 (x=+195 mm), 6202 (x=+240 mm), 6203 (x=+270 mm), 6205 (x=-195 mm), 6206 (x=-240 mm), 6207 (x=-270 mm).
- Target contacts avoided: 1 (HOLD abstention: 1; GO reaching goal without contact: 0; other: 0). HOLD is abstention, not recovery.
- Physical outcomes change in favor of Guard on aggregate target contacts or successes; request count is reported separately.

## Detector-run comparison by policy

SSDLite original -> Faster R-CNN M2. Counts with denominators; false stops use the 16 off-route/absent cases; contact given GO is N/A when GO = 0.

| Policy | GO /24 | Target contacts /24 | Successes /24 | Other contacts /24 | False stops /16 | Extra requests /24 | Contact given GO | Discordant cases | Tie |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Unchanged (base only) | 19 -> 19 | 3 -> 3 | 16 -> 16 | 0 -> 0 | 0/16 -> 0/16 | 0 -> 0 | 3/19 -> 3/19 | 0 | yes |
| Guard | 12 -> 12 | 0 -> 0 | 12 -> 12 | 0 -> 0 | 4/16 -> 4/16 | 11 -> 11 | 0/12 -> 0/12 | 0 | yes |
| Path visibility (left) | 17 -> 17 | 1 -> 1 | 16 -> 16 | 0 -> 0 | 0/16 -> 0/16 | 15 -> 15 | 1/17 -> 1/17 | 0 | yes |
| Conflict (left) | 17 -> 17 | 1 -> 1 | 16 -> 16 | 0 -> 0 | 0/16 -> 0/16 | 11 -> 11 | 1/17 -> 1/17 | 0 | yes |
| Fixed left | 17 -> 17 | 1 -> 1 | 16 -> 16 | 0 -> 0 | 0/16 -> 0/16 | 19 -> 19 | 1/17 -> 1/17 | 0 | yes |
| Always HOLD | 0 -> 0 | 0 -> 0 | 0 -> 0 | 0 -> 0 | 16/16 -> 16/16 | 0 -> 0 | N/A -> N/A | 0 | yes |

### Per-policy endpoints, costs, losses, gains and ties

Improved cases: target or other contact avoided, success gained, false stop removed or extra request removed. Worsened cases: target or other contact added, success lost, false stop added or extra request added. Mixed cases appear in both lists. These flags are descriptive unions; the individual lists are authoritative. Tie means identical request side, decision, target contact, other contact and success across all 24 matched cases.

#### Unchanged (base only)

Unchanged (base only). SSDLite original -> Faster R-CNN M2: GO 19 -> 19/24; target contacts 3 -> 3; successes 16 -> 16; other contacts 0 -> 0; false stops 0/16 -> 0/16; extra requests 0 -> 0; contact given GO 3/19 -> 3/19; discordant cases 0; tie yes.

- GO: SSDLite 19/24 -> Faster R-CNN 19/24 (delta +0); HOLD 5/24 -> 5/24. Contact given GO: SSDLite 3/19 -> Faster R-CNN 3/19.
- Commands (GO/HOLD) discordant: 0 (none); GO -> HOLD: 0 (none); HOLD -> GO: 0 (none).
- Paired logical requests: SSDLite original 0/24, Faster R-CNN 0/24; both 0, neither 24, Faster only 0, SSDLite only 0; both same side 0, different side 0. Requests saved/removed by Faster: 0 (none); requests added by Faster: 0 (none); view discordant cases: 0 (none).
- Target contacts: SSDLite 3/24 -> Faster R-CNN 3/24; added/worsened by Faster: 0 (none); avoided/improved by Faster: 0 (none); discordant: 0 (none). Avoided split: HOLD abstention 0, GO success 0, other 0.
- Other contacts: SSDLite 0/24 -> Faster R-CNN 0/24; added/worsened 0 (none); avoided/improved 0 (none); discordant 0 (none).
- Successes: SSDLite 16/24 -> Faster R-CNN 16/24; gained/improved by Faster: 0 (none); lost/worsened by Faster: 0 (none).
- False stops on 16 off-route/absent cases: SSDLite 0/16 -> Faster R-CNN 0/16; added/worsened by Faster: 0 (none); removed/improved by Faster: 0 (none); discordant: 0 (none).
- Extra requests: SSDLite 0/24 -> Faster R-CNN 0/24; added by Faster: 0 (none); removed by Faster: 0 (none).
- Improved cases (target/other contact avoided, success gained, false stop or extra request removed): 0 (none). Worsened cases (target/other contact added, success lost, false stop or extra request added): 0 (none). Mixed cases in both: 0 (none).
- Discordant cases (request side, decision, contacts or success): 0 (none). Placement clusters touched: none. Tie: yes.

#### Guard

Guard. SSDLite original -> Faster R-CNN M2: GO 12 -> 12/24; target contacts 0 -> 0; successes 12 -> 12; other contacts 0 -> 0; false stops 4/16 -> 4/16; extra requests 11 -> 11; contact given GO 0/12 -> 0/12; discordant cases 0; tie yes.

- GO: SSDLite 12/24 -> Faster R-CNN 12/24 (delta +0); HOLD 12/24 -> 12/24. Contact given GO: SSDLite 0/12 -> Faster R-CNN 0/12.
- Commands (GO/HOLD) discordant: 0 (none); GO -> HOLD: 0 (none); HOLD -> GO: 0 (none).
- Paired logical requests: SSDLite original 11/24, Faster R-CNN 11/24; both 11, neither 13, Faster only 0, SSDLite only 0; both same side 11, different side 0. Requests saved/removed by Faster: 0 (none); requests added by Faster: 0 (none); view discordant cases: 0 (none).
- Target contacts: SSDLite 0/24 -> Faster R-CNN 0/24; added/worsened by Faster: 0 (none); avoided/improved by Faster: 0 (none); discordant: 0 (none). Avoided split: HOLD abstention 0, GO success 0, other 0.
- Other contacts: SSDLite 0/24 -> Faster R-CNN 0/24; added/worsened 0 (none); avoided/improved 0 (none); discordant 0 (none).
- Successes: SSDLite 12/24 -> Faster R-CNN 12/24; gained/improved by Faster: 0 (none); lost/worsened by Faster: 0 (none).
- False stops on 16 off-route/absent cases: SSDLite 4/16 -> Faster R-CNN 4/16; added/worsened by Faster: 0 (none); removed/improved by Faster: 0 (none); discordant: 0 (none).
- Extra requests: SSDLite 11/24 -> Faster R-CNN 11/24; added by Faster: 0 (none); removed by Faster: 0 (none).
- Improved cases (target/other contact avoided, success gained, false stop or extra request removed): 0 (none). Worsened cases (target/other contact added, success lost, false stop or extra request added): 0 (none). Mixed cases in both: 0 (none).
- Discordant cases (request side, decision, contacts or success): 0 (none). Placement clusters touched: none. Tie: yes.

#### Path visibility (left)

Path visibility (left). SSDLite original -> Faster R-CNN M2: GO 17 -> 17/24; target contacts 1 -> 1; successes 16 -> 16; other contacts 0 -> 0; false stops 0/16 -> 0/16; extra requests 15 -> 15; contact given GO 1/17 -> 1/17; discordant cases 0; tie yes.

- GO: SSDLite 17/24 -> Faster R-CNN 17/24 (delta +0); HOLD 7/24 -> 7/24. Contact given GO: SSDLite 1/17 -> Faster R-CNN 1/17.
- Commands (GO/HOLD) discordant: 0 (none); GO -> HOLD: 0 (none); HOLD -> GO: 0 (none).
- Paired logical requests: SSDLite original 15/24, Faster R-CNN 15/24; both 15, neither 9, Faster only 0, SSDLite only 0; both same side 15, different side 0. Requests saved/removed by Faster: 0 (none); requests added by Faster: 0 (none); view discordant cases: 0 (none).
- Target contacts: SSDLite 1/24 -> Faster R-CNN 1/24; added/worsened by Faster: 0 (none); avoided/improved by Faster: 0 (none); discordant: 0 (none). Avoided split: HOLD abstention 0, GO success 0, other 0.
- Other contacts: SSDLite 0/24 -> Faster R-CNN 0/24; added/worsened 0 (none); avoided/improved 0 (none); discordant 0 (none).
- Successes: SSDLite 16/24 -> Faster R-CNN 16/24; gained/improved by Faster: 0 (none); lost/worsened by Faster: 0 (none).
- False stops on 16 off-route/absent cases: SSDLite 0/16 -> Faster R-CNN 0/16; added/worsened by Faster: 0 (none); removed/improved by Faster: 0 (none); discordant: 0 (none).
- Extra requests: SSDLite 15/24 -> Faster R-CNN 15/24; added by Faster: 0 (none); removed by Faster: 0 (none).
- Improved cases (target/other contact avoided, success gained, false stop or extra request removed): 0 (none). Worsened cases (target/other contact added, success lost, false stop or extra request added): 0 (none). Mixed cases in both: 0 (none).
- Discordant cases (request side, decision, contacts or success): 0 (none). Placement clusters touched: none. Tie: yes.

#### Conflict (left)

Conflict (left). SSDLite original -> Faster R-CNN M2: GO 17 -> 17/24; target contacts 1 -> 1; successes 16 -> 16; other contacts 0 -> 0; false stops 0/16 -> 0/16; extra requests 11 -> 11; contact given GO 1/17 -> 1/17; discordant cases 0; tie yes.

- GO: SSDLite 17/24 -> Faster R-CNN 17/24 (delta +0); HOLD 7/24 -> 7/24. Contact given GO: SSDLite 1/17 -> Faster R-CNN 1/17.
- Commands (GO/HOLD) discordant: 0 (none); GO -> HOLD: 0 (none); HOLD -> GO: 0 (none).
- Paired logical requests: SSDLite original 11/24, Faster R-CNN 11/24; both 11, neither 13, Faster only 0, SSDLite only 0; both same side 11, different side 0. Requests saved/removed by Faster: 0 (none); requests added by Faster: 0 (none); view discordant cases: 0 (none).
- Target contacts: SSDLite 1/24 -> Faster R-CNN 1/24; added/worsened by Faster: 0 (none); avoided/improved by Faster: 0 (none); discordant: 0 (none). Avoided split: HOLD abstention 0, GO success 0, other 0.
- Other contacts: SSDLite 0/24 -> Faster R-CNN 0/24; added/worsened 0 (none); avoided/improved 0 (none); discordant 0 (none).
- Successes: SSDLite 16/24 -> Faster R-CNN 16/24; gained/improved by Faster: 0 (none); lost/worsened by Faster: 0 (none).
- False stops on 16 off-route/absent cases: SSDLite 0/16 -> Faster R-CNN 0/16; added/worsened by Faster: 0 (none); removed/improved by Faster: 0 (none); discordant: 0 (none).
- Extra requests: SSDLite 11/24 -> Faster R-CNN 11/24; added by Faster: 0 (none); removed by Faster: 0 (none).
- Improved cases (target/other contact avoided, success gained, false stop or extra request removed): 0 (none). Worsened cases (target/other contact added, success lost, false stop or extra request added): 0 (none). Mixed cases in both: 0 (none).
- Discordant cases (request side, decision, contacts or success): 0 (none). Placement clusters touched: none. Tie: yes.

#### Fixed left

Fixed left. SSDLite original -> Faster R-CNN M2: GO 17 -> 17/24; target contacts 1 -> 1; successes 16 -> 16; other contacts 0 -> 0; false stops 0/16 -> 0/16; extra requests 19 -> 19; contact given GO 1/17 -> 1/17; discordant cases 0; tie yes.

- GO: SSDLite 17/24 -> Faster R-CNN 17/24 (delta +0); HOLD 7/24 -> 7/24. Contact given GO: SSDLite 1/17 -> Faster R-CNN 1/17.
- Commands (GO/HOLD) discordant: 0 (none); GO -> HOLD: 0 (none); HOLD -> GO: 0 (none).
- Paired logical requests: SSDLite original 19/24, Faster R-CNN 19/24; both 19, neither 5, Faster only 0, SSDLite only 0; both same side 19, different side 0. Requests saved/removed by Faster: 0 (none); requests added by Faster: 0 (none); view discordant cases: 0 (none).
- Target contacts: SSDLite 1/24 -> Faster R-CNN 1/24; added/worsened by Faster: 0 (none); avoided/improved by Faster: 0 (none); discordant: 0 (none). Avoided split: HOLD abstention 0, GO success 0, other 0.
- Other contacts: SSDLite 0/24 -> Faster R-CNN 0/24; added/worsened 0 (none); avoided/improved 0 (none); discordant 0 (none).
- Successes: SSDLite 16/24 -> Faster R-CNN 16/24; gained/improved by Faster: 0 (none); lost/worsened by Faster: 0 (none).
- False stops on 16 off-route/absent cases: SSDLite 0/16 -> Faster R-CNN 0/16; added/worsened by Faster: 0 (none); removed/improved by Faster: 0 (none); discordant: 0 (none).
- Extra requests: SSDLite 19/24 -> Faster R-CNN 19/24; added by Faster: 0 (none); removed by Faster: 0 (none).
- Improved cases (target/other contact avoided, success gained, false stop or extra request removed): 0 (none). Worsened cases (target/other contact added, success lost, false stop or extra request added): 0 (none). Mixed cases in both: 0 (none).
- Discordant cases (request side, decision, contacts or success): 0 (none). Placement clusters touched: none. Tie: yes.

#### Always HOLD

Always HOLD. SSDLite original -> Faster R-CNN M2: GO 0 -> 0/24; target contacts 0 -> 0; successes 0 -> 0; other contacts 0 -> 0; false stops 16/16 -> 16/16; extra requests 0 -> 0; contact given GO N/A -> N/A; discordant cases 0; tie yes.

- GO: SSDLite 0/24 -> Faster R-CNN 0/24 (delta +0); HOLD 24/24 -> 24/24. Contact given GO: SSDLite N/A -> Faster R-CNN N/A.
- Commands (GO/HOLD) discordant: 0 (none); GO -> HOLD: 0 (none); HOLD -> GO: 0 (none).
- Paired logical requests: SSDLite original 0/24, Faster R-CNN 0/24; both 0, neither 24, Faster only 0, SSDLite only 0; both same side 0, different side 0. Requests saved/removed by Faster: 0 (none); requests added by Faster: 0 (none); view discordant cases: 0 (none).
- Target contacts: SSDLite 0/24 -> Faster R-CNN 0/24; added/worsened by Faster: 0 (none); avoided/improved by Faster: 0 (none); discordant: 0 (none). Avoided split: HOLD abstention 0, GO success 0, other 0.
- Other contacts: SSDLite 0/24 -> Faster R-CNN 0/24; added/worsened 0 (none); avoided/improved 0 (none); discordant 0 (none).
- Successes: SSDLite 0/24 -> Faster R-CNN 0/24; gained/improved by Faster: 0 (none); lost/worsened by Faster: 0 (none).
- False stops on 16 off-route/absent cases: SSDLite 16/16 -> Faster R-CNN 16/16; added/worsened by Faster: 0 (none); removed/improved by Faster: 0 (none); discordant: 0 (none).
- Extra requests: SSDLite 0/24 -> Faster R-CNN 0/24; added by Faster: 0 (none); removed by Faster: 0 (none).
- Improved cases (target/other contact avoided, success gained, false stop or extra request removed): 0 (none). Worsened cases (target/other contact added, success lost, false stop or extra request added): 0 (none). Mixed cases in both: 0 (none).
- Discordant cases (request side, decision, contacts or success): 0 (none). Placement clusters touched: none. Tie: yes.

## Case changes

Complete 288 case-policy outcome rows (24 shared cases x 6 policies x 2 detector runs) are in cases.csv with exact index, layout, sign, magnitude_mm, condition, screen_mm, obstacle_mm, decisions, request sides, contacts, successes, false stops, final positions and trace SHA-256 hashes. index.html shows expandable per-case changed fields for the 24 shared cases.

No case has any policy outcome difference between detector runs (0 of 24).

## Method, costs and verification

- Two separate serial acquisitions on the same 24 deliberately selected edge cases in frozen order (signs +1 then -1; magnitudes 195, 240, 270 then 305 mm; layouts 6201-6208; conditions on_route, off_route, absent; six policies unchanged, guard, path_visibility_left, conflict_left, fixed_left, hold; fresh reset and 1,500 steps at 2 ms per execution). Each run made 72 actual local CPU detector calls (base, left, right per case) and 144 policy executions. No tuning, retries or exclusions. The two detector runs share cases; do not pool or count policy executions as independent trials.
- Detectors: SSDLite (original D2-01) weights SHA-256 `a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2`; Faster R-CNN MobileNet V3 Large 320 FPN COCO_V1 (M2) weights SHA-256 `907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5`. M2 protocol copy: protocol.md. D2 protocol copy: d2_protocol.md. M2 metadata copy: replication.json.
- Before export the builder verified M2 replication.json (schema prism-m2-v1, model fasterrcnn, weights SHA-256, M2 protocol SHA-256, required relative POSIX source hashes including run_replication.py, src/prism/model_screen.py and src/prism/_model_screen_worker.py), absence of FAILED.txt, the frozen original D2 study/protocol/concatenated-frame SHA-256 pins, and called unchanged challenge_report._load and challenge_report._summaries on both the original D2-01 run and the new acquisition. The acquisition keeps its native D2 study.json and raw format; no D2-labelled public report was created.
- For all 72 views in each run the builder checked raw <view>.out detector JSON schema, provenance.weights_sha256 (SSDLite versus Faster R-CNN), pixel_sha256 equal to SHA-256 of the PRISM-RGB1 frame pixel payload, and byte-identical RGB frames between original D2-01 and M2 acquisition in case then base/left/right order.
- Protocol metrics are recomputed from stored traces by unchanged challenge_report functions: target contact any target normal force > 1e-6 N; other contact any other-contact record or positive other normal force; success GO reaching 0.22 m +/- 0.002 m with neither contact; false stop HOLD on off_route or absent; extra request logical side-frame request; contact given GO undefined (N/A) without GO.
- Raw logs remain local and are not included in portable outputs. No external dependencies, scripts, network access or local paths are included.

## Limitations

Exploratory model substitution on deliberately selected edge-case development simulation only; 24 matched cases from eight layouts that share geometry and observations, not independent trials. M1 passed SSDLite and Faster R-CNN and rejected RetinaNet; formal eligibility beyond M1 is unverified. No random sampling, held-out confirmation, tuning, p-values, pooling with D1, novelty, significance, causal attribution from the full-system contrast, Phase 5 release or real-world safety claim. HOLD is abstention, not recovery; fewer requests are a cost difference, not necessarily a physical-outcome gain. Single host; further evaluation required.
