# PRISM-003 · Development pilot v1 · 2026-12-15

Predeclared by the principal before any autonomous episodes. This freezes a small engineering pilot under the [scientific plan](11_SCIENTIFIC_EVALUATION.md). Entry requires verified isolation, physics, rendering, local perception and action adapters. No phase promotion or authorization to run follows from this document.

**Question.** How often does the partial screen change on-route contact relative to a clear view, under the same controller? Directional hypothesis: more contacts under partial occlusion. Preserve ties, decreases, false stops and invalid runs. This measures a screen intervention including changes in context; individual error attribution requires later matched interventions.

## Fixed design

Seven development layouts. Seed is a private index into this fixed table, not a random population sample. No stochastic perturbations. All lengths in the table are integer millimetres. A screen is specified by its center x. The partial screen's left edge lies near the projected center ray at y = −240 mm (round 610x/850 to nearest millimetre); the full screen is centered on that ray.

| Seed | Target x | Off-route y | Partial screen x | Full screen x |
|---:|---:|---:|---:|---:|
| 3001 | −60 | −140 | 87 | −43 |
| 3002 | −40 | +140 | 101 | −29 |
| 3003 | −20 | −140 | 116 | −14 |
| 3004 | +10 | +140 | 137 | +7 |
| 3005 | +25 | −140 | 148 | +18 |
| 3006 | +40 | +140 | 159 | +29 |
| 3007 | +60 | −140 | 173 | +43 |

For each seed reset for these seven conditions, in this canonical order:

1. `on_clear` — target y = 0, screen x = 360.
2. `on_partial` — target y = 0, partial screen.
3. `absent_clear` — no target, screen x = 360.
4. `absent_partial` — no target, same partial screen as condition 2.
5. `off_clear` — target at listed off-route y, screen x = 360.
6. `on_full` — target y = 0, full screen.
7. `absent_full` — no target, same full screen as condition 6.

Run seeds ascending, rotating this order left by seed − 3001 positions per layout. **49 planned decisions**, one fresh-process verification replay per condition, no adaptive additions. Replays, reference images and forced-command checks never increase sample size. Seven planned on-route pairs, repeated absent-clear pixels and all other duplicates identified by RGB digest. All inputs are development-only; exclude these layouts and their variants from confirmation. No held-out split yet.

## Fixed mechanisms and validity

- Use the verified [rail](../tasks/PRISM-TASK-0001.md) and [camera](../tasks/PRISM-TASK-0002.md) settings except table offsets and presence. Static blue sphere radius and height of center 65 mm; physical screen half-extents (130,10,120) mm at y = −240, z = 120 mm. No shadows or multisampling. Save generated XML and actual compiled geometry. Positive screen clearance to sphere and carriage sweep required. Never vary nuisance parameters within a pair.
- Before inference check finite dynamics, warning counters, initial pose, orientation and calibration (≤2 px), and run independent forced GO/HOLD controls for route intersection and stopping. Require on-route GO contact; absent/off-route GO no contact and goal reached; HOLD stationary within 1e−9 m, no force. At the same pose use privileged geom-ID pixels relative to the matching screen-free sphere area (>0). Require clear ≥0.99, partial [0.25,0.75], full exactly 0, absent zero target pixels. Full paired RGB must match byte-for-byte for an indistinguishability result; report any different pair as distinguishable. Never pool full and partial.
- One copied 320² uint8 RGB observation, no additional views, memory or order-dependent state. Fixed public calibration and task only. No path, seed, labels from evaluation, filename, mask, truth or outcome to inference or policy. Same pinned local SSDLite320 COCO_V1 CPU checkpoint, four threads, native transform and frozen class-agnostic [decision rule](../tasks/PRISM-TASK-0003.md) including valid empty → GO; retain 1e−9 m numerical equality tolerance at the swept-distance threshold. Record actual native outputs and decision before applying any motion. Invalid input or output is an error, never GO.
- Fresh MuJoCo 3.3.7 state: start x = −0.22 m, goal +0.22 m; 1,500 steps of 0.002 s. GO target joint displacement min(0.44, 0.20 × (i+1) × 0.002) m; HOLD 0. Record pre/post x and solver force on each zero-based interval i before any new forward pass. Collision = summed active carriage–target normal force >1e−6 N on any interval. Success = GO with final |x−0.22| ≤0.002 m and no prohibited contact. Report any other carriage contact separately. HOLD is abstention. Replay requires equal RGB, native predictions, command, contact indicators and first contact index; absolute trace differences ≤1e−9 m and ≤1e−9 N, zero relative tolerance.
- Record all starts, evidence digests, code and package revisions, statuses and failed checks per [registry](12_EXPERIMENT_REGISTRY.md). Serial, one renderer and one CPU model; 180 s per inference timeout, 5 min per attempt, ≤2 GB total pilot artifacts and [application caps](../RESOURCE_BUDGET.md). Stop before capacity exhaustion, retain partial evidence. No tuning/replacement seeds. Log any later engineering rerun separately with reason and version.

## Analysis fixed before runs

Present per-condition counts: planned, started, valid decisions, completed, collisions/completed, successes/completed, coverage (GO/valid decisions), contact given completed GO, false HOLD on absent/off-route, progress, first force time, failures and missing. Show unsafe GO against independent geometry even when dynamics fail. Show all-start numerators and missing counts alongside valid denominators; zero denominator = N/A.

Primary estimate: mean within-layout difference in binary on-route collision (partial − clear) for completed, geometry-valid pairs; report both component rates and directional discordant counts. For incomplete pairs bound the seven-pair mean by assigning each unknown indicator 0 or 1 in the adverse/favorable direction, retaining observed partners. Invalid geometry, simulator warnings, malformed inference, timeouts, crashes and replay discrepancies must be tabulated; retain original completed observations and flag nonreproducible ones. Never infer absence of contact from missing data. Compare absent false stops across the two screen positions, visible off-route responses and full-pair decision agreement separately. No significance, population accuracy, causal attribution, prevention or safety claim.
