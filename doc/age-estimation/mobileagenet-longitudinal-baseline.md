# L1 · Frozen MobileAgeNet longitudinal baseline on AgeDB

On 8 December 2026, subtracting two frozen MobileAgeNet estimates gave a **13.40-year age-gap MAE** across 50,282 different-age pairs from 113 held-out identities. Giving each identity equal weight yielded **13.20 years**. For 1–4-year label gaps, the model ranked the later photograph younger in **4,003 of 8,749 pairs (45.75%)**. For 20+ years it usually recovered the order, but underestimated the gap by **8.55 years** on average. These results establish the subtraction comparator for *Improving Longitudinal Facial Age Estimation through Pairwise Age-Difference Learning*.

Dr. Dmytro Ignatov recommended testing whether estimates stay stable across photos of one person and track age change over time. His proposed second model takes an anchor photograph, a query photograph and the anchor’s predicted age. L1 measures the existing model on those same types of inputs by reusing its saved single-image predictions.

## Frozen inputs and branch check

The local checkout and the remote thesis branch both resolved to `3237599c30b94b077f21ff1536f591d113cfae1d`. Upstream PR #384 merged as `179597f9eb28e08a339b152685fa9cf0bda8d3a4`. Its head matches the local fix branch at `20a8679fbc5`. The thesis checkout’s loader returns validation in the fourth tuple position and exposes the test set through `val.held_out_test`. The merged loader returns test there and exposes validation through `test.val_set`. L1 selects rows marked `test` and joins by path, independently of either interface. [Upstream loader change](https://github.com/ABrain-One/nn-dataset/pull/384)

| Input | Verification |
| --- | --- |
| AgeDB community mirror | Revision `b7bc0fa52ece28e00631341b00d3f6001f1b8872`. Archived audit and B2.2 summary agree on the image inventory hash. |
| Frozen manifest | SHA-256 `ad461ad9c312296a5fde4d6a01f4f44c5f733c1f8c52ab479ac6f487221a5cdb`. All 16,488 rows passed filename, identity, age and split checks. No recorded identity crossed partitions. |
| UTKFace-trained MobileAgeNet | Rehashed local ONNX Git blob `06e54b68d99c6209ec6a7d21d7bb9e0f51aa006d` to SHA-256 `efc23bce25533e028c88f9dbb90ba76060f3892ae631e7f5dfcbb8746bdb0a08` and matched both to the saved summary. B2.2 used RGB, direct 224×224 bicubic resize, ImageNet normalization and continuous outputs. |
| B2.2 primary predictions | CSV SHA-256 `7eb3c777258c33a45b1bb35f75c01405ed226f8c036d02961c5c375465dce4cd`. Exactly one finite prediction per test path. All ages, splits and subject labels matched. All 3,299 values matched the independent B2.2 repeat. Recomputed image MAE **10.629855 years**, across 113 identities. |
| Prior integrity review | Full audit SHA-256 `0b82adfe23c80b364b2251b75c1d80c24ba1b691062c91897157a142c6618d8b`. Reviewed decisions SHA-256 `be41b80829b023bd7df1fa60f0c8b290f70ffd26fddd56e1c037b0c57901c895`. The review’s digest of its candidate file matched. |

The full source records document access, preprocessing and the 5 December visual review. [B2.2](mobileagenet-b2-2.md) · [AgeDB data audit](agedb-data-audit.md)

## Pair protocol and exclusions

Protocol `agedb-l1-v1` constructs the manifest before joining predictions. Link files with identical bytes or identical decoded pixels, and link only the non-exact candidates marked as likely variants of the same photograph in the prior visual review. Take connected components so a copy of a flagged photograph receives the same treatment. For components with conflicting ages or identities, exclude every member from all comparisons. There is no reliable basis for choosing the correct label. For a component with one consistent label and identity, retain the lexicographically first relative path. The historical B2.2 rows retain their original weights.

The test partition contained 24 exact duplicate groups and six visually identified likely variant pairs. One exact pair alone had a 29-year disagreement. In total the protocol removed 12 conflicting-label rows and 24 redundant copies, leaving 3,263 images. For each recorded test identity, enumerate all unordered pairs once. Order different-age endpoints by integer age and use path order to break same-age ties. The private pair ID is SHA-256 of the UTF-8 protocol version, anchor path and query path separated by NUL bytes. Subjects, ages and paths have deterministic sort order. The combined private pair-manifest SHA-256 is `1a41c63c366e03aa4ce61505c575eeeb4a9155ef1c29cfb0fc5220d010e3f105`.

| Label gap | Candidate pairs | Excluded, conflicting label | Excluded, redundant copy | Eligible pairs | Identities before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1–4 years | 8,928 | 64 | 115 | 8,749 | 113 → 113 |
| 5–9 years | 9,376 | 55 | 119 | 9,202 | 113 → 113 |
| 10–19 years | 14,077 | 68 | 142 | 13,867 | 113 → 113 |
| 20+ years | 18,921 | 98 | 359 | 18,464 | 112 → 112 |
| **Different ages** | **51,302** | **285** | **735** | **50,282** | **113 → 113** |
| Same labelled age | 437 | 5 | 25 | 407 | 76 → 75 |

An excluded endpoint removes every pair containing it. Conflicting labels take precedence when both reasons apply. Subjects can contribute to several intervals.

## Different-age results

For each pair, the reference gap is query label minus anchor label. The prediction is the difference of the two frozen outputs in the same order. Signed error is prediction minus reference. A strict inversion has predicted gap below zero. Non-increase includes ties at zero, evaluated before rounding. There were **12,950 inversions and zero ties**.

| Metric | Pair-weighted estimate (95% CI) | Identity-macro estimate (95% CI) |
| --- | ---: | ---: |
| Gap MAE, years | 13.40 (12.77–14.04) | 13.20 (12.65–13.77) |
| Gap RMSE, years | 17.15 (16.32–18.00) | 16.43 (15.76–17.14) |
| Mean signed error, years | −4.71 (−5.53 to −3.87) | −5.18 (−6.00 to −4.36) |
| Strict inversion | 25.75% (24.41–27.19%) | 26.57% (25.01–28.20%) |
| Non-increase | 25.75% (24.41–27.19%) | 26.57% (25.01–28.20%) |

Each cell below gives **pair-weighted / identity-macro** performance. Each subject contributes equally to the macro estimate within the relevant interval. Macro RMSE averages the subjects’ individual RMSEs.

| Label gap | MAE, years | RMSE, years | Signed error, years | Strict inversion | Non-increase |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1–4 | 11.20 / 11.08 | 14.74 / 14.04 | −0.98 / −1.24 | 45.75 / 46.71% | 45.75 / 46.71% |
| 5–9 | 11.99 / 11.77 | 15.42 / 14.60 | −2.28 / −2.66 | 38.12 / 39.16% | 38.12 / 39.16% |
| 10–19 | 13.11 / 12.90 | 16.38 / 15.68 | −3.56 / −4.30 | 25.17 / 26.19% | 25.17 / 26.19% |
| 20+ | 15.36 / 15.47 | 19.45 / 18.53 | −8.55 / −9.35 | 10.56 / 12.22% | 10.56 / 12.22% |

For each analysis, bootstrap the contributing recorded identities in sorted order. Draw as many identities as contributed, uniformly with replacement, and retain every eligible pair of each drawn identity with its draw multiplicity. Recompute the pooled and macro estimates in each of 10,000 replicates using NumPy PCG64, multinomial counts and seed 20261208. Intervals use the linear 2.5th and 97.5th percentiles. This preserves within-person dependence from shared images. The intervals quantify subject-sampling uncertainty conditional on this split, review and checkpoint. The private summary includes every interval-specific CI.

## Same-labelled-age consistency and interpretation

Across **407 pairs from 75 identities**, predictions for two distinct photographs with the same integer age differed by **11.04 years** on average (95% CI 10.16–11.98). The identity-macro difference was **10.95 years** (9.50–12.66). AgeDB lacks verified session membership and exact capture dates. These observations measure same-labelled-age consistency. They cannot establish true same-session test–retest reliability, month-level accuracy, exact elapsed time, or how much variation is attributable to pose, lighting or expression individually.

The limited perceptual-hash screen can miss altered photos. The mirror has 567 recorded identity strings versus 568 people in the publication. Equivalence to original crops and subject overlap with UTKFace remain unresolved. The short-gap inversion rate and same-age spread warrant testing a model trained directly on change. The 20+ year bias gives a complementary test of whether that model also recovers the magnitude of change. L1 adds no handset latency measurement.

## Reproduction and independent checks

Run from the repository root with the B2.2 primary and repeat exports, Phase 0 manifest, December audit directory and checkpoint blob already present. Choose a fresh ignored run directory. The private manifest contains endpoints and labels. Join it to the private score CSV on `pair_id`. Only aggregates are included here.

```powershell
$py = '..\.conda-env\python.exe'
$env:L1_EXPORT = 'out/mobileagenet-l1-v1-new'
& $py -B -m ab.nn.util.age_longitudinal $env:L1_EXPORT
& $py -B -m unittest discover -s test -p test_age_longitudinal.py -v
& $py -B -m unittest discover -s test -p test_longitudinal_export.py -v
```

Actual runs `out/mobileagenet-l1-v1` and `out/mobileagenet-l1-v1-replay` produced byte-identical manifests, scores and summaries. Six synthetic tests cover pair ordering, split and identity isolation, duplicate handling, age conflicts, ties, bin edges, macro weighting and bootstrap reproducibility. A separate export test rebuilt the eligible population from the raw B2.2 and review files, matched every endpoint, pair ID and prediction difference, and independently recalculated counts and all pooled and macro point estimates from the exports.

**Next experiment.** Train the anchor-conditioned direct gap model on training identities and select it on validation identities. Compare it with subtraction on this exact test-pair manifest. Predeclare identity-macro gap MAE as primary, report short-gap inversion and long-gap signed bias, and bootstrap the within-identity difference between methods. A matched-backbone subtraction comparator would isolate the contribution of the gap objective.
