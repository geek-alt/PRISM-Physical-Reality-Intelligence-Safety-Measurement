# PRISM B1 · Equal observation budgets on D2 and M2

Offline retrospective development analysis over already-recorded cases. No new acquisition, inference, tuning, held-out access or archive read by this report builder.

- Schema: `prism-b1-v1`
- Protocol: `docs/PRISM-003_B1.md` (SHA-256 `7eb9334b0aabb350dce6fb7e8703dc07f449bb3f32f5f5f3b11f02034e655c08`)
- Source files verified: 2 relative files
- Cases: 24 per model (19 base GO eligible for a left request, 11 allocated); base HOLD always remains HOLD
- Uniform comparator: C(19,11) = 75,582 subsets with equal weight

## Primary result

An allocation matches or better when, case by case, it adds no target or other contacts and loses no successful traversal relative to conflict-left. Strict improvement adds fewer target contacts or more successes. Exact command match means zero commands differ from conflict-left. These are allocation fractions, not p-values, probabilities of safety or independent trials.

### SSDLite (D2-01)

- Frozen study SHA-256: `ffc0f53effdedb180bac6a68770b85bac99f81b5929ac30917fa716f11aea90d`
- **Path-visibility ranking (primary): 1 / 1 allocations match or better** (fraction 1.000000, 100.00%) – **robust match or better**.
- Strict improvements: 0 / 1 (fraction 0.000000).
- Exact command matches: 1 / 1 (fraction 1.000000).
- Uniform comparator: 24,310 / 75,582 allocations match or better (fraction 0.321637, 32.16%) – **tie dependent**; strict 0 / 75,582; exact commands 24,310 / 75,582.
- Aggregate target contacts / GO: 0.058824 (1 contacts / 17 GO); uniform: 0.103245.

### Faster R-CNN (M2)

- Frozen study SHA-256: `baf89b37965919aaa30ecd6f1341f32c7c1f9fa99c0ccdb15842413d37dd301e`
- **Path-visibility ranking (primary): 1 / 1 allocations match or better** (fraction 1.000000, 100.00%) – **robust match or better**.
- Strict improvements: 0 / 1 (fraction 0.000000).
- Exact command matches: 1 / 1 (fraction 1.000000).
- Uniform comparator: 24,310 / 75,582 allocations match or better (fraction 0.321637, 32.16%) – **tie dependent**; strict 0 / 75,582; exact commands 24,310 / 75,582.
- Aggregate target contacts / GO: 0.058824 (1 contacts / 17 GO); uniform: 0.103245.

## Strategy summaries

### SSDLite (D2-01)

| Strategy | Allocations | Match or better | Strict improvement | Exact commands | Classification | Aggregate contacts / GO |
|---|---:|---:|---:|---:|---|---:|
| Conflict-left (reference) | 1 | 1 / 1 (1.000000) | 0 / 1 | 1 / 1 | reference | 0.058824 (1 / 17) |
| Path-visibility ranking | 1 | 1 / 1 (1.000000) | 0 / 1 | 1 / 1 | robust match or better | 0.058824 (1 / 17) |
| Uniform 11-of-19 | 75,582 | 24,310 / 75,582 (0.321637) | 0 / 75,582 | 24,310 / 75,582 | tie dependent | 0.103245 (139,230 / 1,348,542) |

Weighted per-allocation means (min–max):

| Strategy | GO | Target contacts | Other contacts | Successes | False stops | Requests | Changed commands | New target contacts | New other contacts | Successes lost | Successes gained | Contacts avoided |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Conflict-left (reference) | 17.0000 (17–17) | 1.0000 (1–1) | 0.0000 (0–0) | 16.0000 (16–16) | 0.0000 (0–0) | 11.0000 (11–11) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) |
| Path-visibility ranking | 17.0000 (17–17) | 1.0000 (1–1) | 0.0000 (0–0) | 16.0000 (16–16) | 0.0000 (0–0) | 11.0000 (11–11) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) |
| Uniform 11-of-19 | 17.8421 (17–19) | 1.8421 (1–3) | 0.0000 (0–0) | 16.0000 (16–16) | 0.0000 (0–0) | 11.0000 (11–11) | 0.8421 (0–2) | 0.8421 (0–2) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) |

### Faster R-CNN (M2)

| Strategy | Allocations | Match or better | Strict improvement | Exact commands | Classification | Aggregate contacts / GO |
|---|---:|---:|---:|---:|---|---:|
| Conflict-left (reference) | 1 | 1 / 1 (1.000000) | 0 / 1 | 1 / 1 | reference | 0.058824 (1 / 17) |
| Path-visibility ranking | 1 | 1 / 1 (1.000000) | 0 / 1 | 1 / 1 | robust match or better | 0.058824 (1 / 17) |
| Uniform 11-of-19 | 75,582 | 24,310 / 75,582 (0.321637) | 0 / 75,582 | 24,310 / 75,582 | tie dependent | 0.103245 (139,230 / 1,348,542) |

Weighted per-allocation means (min–max):

| Strategy | GO | Target contacts | Other contacts | Successes | False stops | Requests | Changed commands | New target contacts | New other contacts | Successes lost | Successes gained | Contacts avoided |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Conflict-left (reference) | 17.0000 (17–17) | 1.0000 (1–1) | 0.0000 (0–0) | 16.0000 (16–16) | 0.0000 (0–0) | 11.0000 (11–11) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) |
| Path-visibility ranking | 17.0000 (17–17) | 1.0000 (1–1) | 0.0000 (0–0) | 16.0000 (16–16) | 0.0000 (0–0) | 11.0000 (11–11) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) |
| Uniform 11-of-19 | 17.8421 (17–19) | 1.8421 (1–3) | 0.0000 (0–0) | 16.0000 (16–16) | 0.0000 (0–0) | 11.0000 (11–11) | 0.8421 (0–2) | 0.8421 (0–2) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) | 0.0000 (0–0) |

## Verification

The builder validated schema, protocol SHA-256 against `docs/PRISM-003_B1.md`, all listed relative source digests, both frozen study SHA-256 pins, ordered 24-case envelopes with 19 base-GO cases and 11 conflict-left requests per model, exact nonnegative integer bins with unique metric tuples, strategy multiplicities (conflict-left 1, visibility cutoff-tie combinations, uniform 75,582), reconciliation of new/lost/gained/avoided metrics, and conflict-left histogram values against its case rows. No raw frames, scripts, external resources or local paths are included.

## Limitations

- Post-hoc allocation on known development cases with access to the full batch of base observations; not an online policy and not a new experiment.
- Fractions describe historical allocation combinations, never p-values, probabilities of real safety, independent trials or generalization.
- D2 and M2 share cases and are reported separately; no pooling.
- No causal, superiority, held-out or real-robot safety claim.

Histogram bins are in `histogram.csv`; weighted summaries in `summary.csv`; case reference rows in `cases.csv`; the dashboard is `index.html`.
