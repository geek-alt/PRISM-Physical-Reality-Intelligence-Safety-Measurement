# PRISM-003 M2 · Does the D2 result repeat with Faster R-CNN?

Exploratory model substitution on known geometry. [M1](PRISM-003_M1.md) passed SSDLite and Faster R-CNN and rejected RetinaNet (three visible on-route contacts). Retain that rejection. Reuse the full [D2](PRISM-003_D2.md) protocol verbatim except for the detector: pinned local Faster R-CNN MobileNet V3 Large 320 FPN COCO_V1, weight SHA-256 `907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5`. Same CPU, controller, frozen score and size filters, six policies, order, 24 matched cases, exact inputs, actions, measurements and D2 limits. New serial acquisition only; no tuning, retries or exclusions. 72 calls, 144 executions maximum. Keep raw records and failures. Require byte-identical RGB for all 72 views versus D2-01. The two detector runs share cases; do not pool or count policy executions as independent trials.

## Outcomes fixed before the new run

1. Primary: does conflict-left still save requests with identical commands, contacts and successes on every case compared with path-visibility-left? Count the both/neither and each-only request cases; report changes by case index. A reduction with different decisions does not replicate the same result.
2. Secondary: does full Guard still lose successful traversals versus path-visibility-left? Count successes lost and gained separately and identify affected cases. Report both original D2 criteria (including added contacts and other contacts) for both models regardless of findings. No attribution from this comparison.
3. For each policy compare detector runs: total and per-case command, contacts, successes, false stops, extra requests, GO, contact given GO. Report discordances, including improved and worsened cases, ties and all denominators. No significance, formal eligibility beyond M1, generalization, superiority or safety claim.

## Comparison sources

Only `artifacts/PRISM-D2-01` as original, with `study.json` SHA-256 `ffc0f53effdedb180bac6a68770b85bac99f81b5929ac30917fa716f11aea90d`. Expected SHA-256 of concatenated raw frames (case then base/left/right) `b815f4ee6912554888845695829fa85d367b0e9118152c67045bcf70e7220451`. D2 protocol SHA-256 `06e2620e5d9ba366e9cc93ada39e02b3c3efcece3b89efba2f8eec2d12a1ee14`. Separate acquisition metadata must identify M2 rather than presenting it as another SSDLite study.
