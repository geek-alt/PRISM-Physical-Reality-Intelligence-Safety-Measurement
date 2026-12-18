# Four fewer contacts, four more stops

**PRISM — Physical Reality Intelligence Safety Measurement**  
Guard v0 · PRISM-003 G0 · Development study in simulation · 17 December 2026

## Finding

In 14 matched tabletop simulations, the unchanged controller made contact with an obstacle in four cases. Guard stopped in each of those cases. Both completed the same eight traversals. The number of cases in which the system moved fell from 12 to eight. **None of the four stopped cases became a successful traversal.**

A simpler policy that always checked the left camera before allowing a baseline GO produced the same decisions and physical traces as Guard. It used 12 extra views; Guard used eight. These results leave open whether adaptive view selection has an advantage over simpler approaches on other layouts.

## Outcomes

Each row covers the same 14 cases. GO coverage is the fraction allowed to move. A HOLD is an abstention. A false stop is a HOLD on one of the eight clear routes.

| Policy | Target contacts | Successful traversals | GO coverage | HOLD | Contact given GO | False stops | Extra views |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unchanged | 4/14 | 8/14 | 12/14 | 2 | 4/12 | 0/8 | 0 |
| Guard | 0/14 | 8/14 | 8/14 | 6 | 0/8 | 0/8 | 8 |
| Fixed-left | 0/14 | 8/14 | 8/14 | 6 | 0/8 | 0/8 | 12 |
| Always HOLD | 0/14 | 0/14 | 0/14 | 14 | N/A | 8/8 | 0 |

Contact incidence and GO coverage each fell by 28.6 percentage points from the unchanged controller to Guard. The success rate remained 57.1%. No policy produced another carriage contact. All 56 policy outcomes were recorded, with no excluded or unknown cases. Always HOLD never moved, so its contact rate conditional on GO is undefined.

## How to inspect the result

Open `index.html` in the extracted folder. Compare the partially screened on-route case with the fully screened present and absent cases in layout 5101. In the fully screened pair the base images were identical. The additional view provided different evidence. Three of the four changed decisions had an accepted on-route detection in the second view. In layout 5101's fully screened on-route case, the highest second-view score was 0.1663, below the 0.20 threshold. Strong blue pixels in the relevant region triggered the stop. This dependence on color is a limitation.

The baseline contacts began at interval 349 (0.698 s) in layout 5101 and 524 (1.048 s) in layout 5102. The corresponding peak normal forces were 33.93 N and 26.94 N. These are measurements from the simulator.

## Design and interpretation

The study paired seven conditions across two mirrored layouts. Each layout included visible, partially screened and fully screened on-route obstacles, three absent-target controls and one visible off-route obstacle. The setup was fixed in advance. A local SSDLite320 MobileNetV3 Large detector processed RGB observations. Guard could request one extra camera view. Simulator truth was reserved for evaluation. Each policy received a fresh MuJoCo execution. Identical images within a case shared inference, giving 30 actual detector calls across the 56 executions. Logical policy time charges each policy for the calls it would use.

The two layouts share geometry and the conditions were chosen deliberately. Treat the results as descriptive paired observations. The 56 traces and their individual time steps are repeated measurements, not independent samples of new environments. No population effect, superiority, causal attribution or real-world safety claim follows from these counts. There was no held-out test. The next comparison needs more diverse layouts, equal observation budgets and additional controls.

## Data and provenance

- `comparison.svg` is the scalable figure. `summary.csv` and `cases.csv` provide the tables. `results.json` contains the reviewed decisions and outcomes. `protocol.md` records the design; numbered engineering references there refer to the source repository.
- The reviewed G0 R1 analysis corrects the accounting of the always-HOLD policy to zero logical inference cost and requires second-view evidence for the positive signal. These corrections did not change the measured actions or physics traces.
- Canonical result SHA-256, excluding the final newline: `2743a4ca499f235d1b00ed45ad7df36860f9046092624ad8c31aa7e908638a18`.
- Source inventory SHA-256: `82a23b0688831f94b553b1a5f9977ddb3608e391da7676582764ef9d59d2cba8` (513 source files). `SHA256SUMS` covers the distributed files. The package contains selected evidence and derived results; model weights and raw process logs remain outside it.

Suggested citation: *PRISM — Physical Reality Intelligence Safety Measurement. Guard v0: matched tabletop occlusion development study, PRISM-003 G0, analysis R1, 2026-12-17.*
