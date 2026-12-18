# PRISM-003 · D1 full-view development comparison

**Question.** On the same two known layouts, what changes when both cameras are available for comparison? The archived replay had eight missing fixed-right requests. This prospective repeat on known geometry is exploratory. G0 stays closed. No held-out cases, tuning, generalization, novelty, significance, causal attribution or real-world safety claims.

## One run

Use `guard_world.cases()` in original order (14 cases, two mirrored layouts × seven conditions). For each stationary start render base, left and right once and run the frozen local CPU SSDLite detector on each in a fresh process. This costs 42 actual detector calls. Cache only within a case. Request counts below are logical policy costs. Each isolated policy sees the public base frame and native prediction and, only on request, one side frame and prediction. No case identity, ground truth, filenames, outcome or seeds. Do not select or substitute using the results.

In order: `unchanged` (frozen controller), `guard` (Guard v0 plan/update), `fixed_left`, `fixed_right`, `score_margin_left`, `path_visibility_left`, `conflict_left`, `conflict_ranked` (frozen 0045 plan/update), `hold` (always HOLD). Freeze all nine commands before scoring. Each gets an independent fresh MuJoCo world reset for the same case and a full 1,500-step execution at 2 ms. No outcome lookup, control trace reuse or additional intervention. Layout and condition are evaluation metadata only.

## Outcomes and comparison

Per case and policy: GO or HOLD, requested side, target contact (any target normal force >1e-6 N), peak target force, other contact (any other contact record or positive other normal force), and success (GO reaching 0.22 m ±0.002 m with neither contact). False stops are HOLD on `absent_*` or `off_clear`. Report contacts, successes, GO coverage, HOLD, false stops, extra views, other contacts and contact given GO (undefined without GO). Compare changes to unchanged on the same cases. Count stops separately from recovery. Check path visibility versus conflict-left per case for identical requests, decisions and outcomes. Compare the two fixed sides, and Guard versus conflict-ranked. Retain all ties and worse results. The 126 executions share 14 cases; neither policy rows nor frames are independent trials. No ranking by a single metric.

## Bounds and failures

One serial run; 14 starts, 42 detector calls, 126 policy executions. No automatic retries or exclusions. Stop at first fault, preserve raw partial files and error, leave unobserved results unknown, and suppress complete publication. An explicit new run uses a new directory and separate identity. Use the project resource envelope, 500 MB per run, 180 s per inference, 60 s per policy call, 300 s per case, 30 minutes per run. Sample host and GPU use. Record versions, source digests, raw evidence and command provenance. Keep raw local evidence separate from portable files. Validate before publication.
