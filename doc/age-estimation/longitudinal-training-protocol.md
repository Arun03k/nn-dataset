# L2 · Signed longitudinal training protocol

*Improving Longitudinal Facial Age Estimation through Pairwise Age-Difference Learning*

Protocol `agedb-l2-v1` · 8 December 2026

**The first controlled comparison can use 170,947 different-age training pairs and 25,744 validation pairs.** Every underlying pair has two possible presentations. Both carry the same pair ID. The anchor can be younger or older. Dr. Dmytro Ignatov’s proposed input is the anchor image, the query image and an estimate of the anchor’s age derived from its pixels.

## Population and exclusions

The frozen split assigns each recorded identity to one partition. We checked the original manifest SHA-256, filename metadata, unique image numbers, presence of subject IDs and split disjointness. We applied the L1 exclusion function to the full metadata before making per-split pairs. Byte-identical, decoded-pixel-identical and previously reviewed likely variants connect photographs into groups. A group with conflicting ages or identities loses all members. A consistent group retains its lexicographically first path. This includes the previously reviewed variant spanning two training identities. No new visual decisions entered L2. [AgeDB audit](agedb-data-audit.md) · [L1 population and review digests](mobileagenet-longitudinal-baseline.md)

| Split | Frozen images / IDs | Removed images, conflict / copy | Candidate different / equal age | Eligible different / equal age | All eligible unordered pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 11,481 / 397 | 38 / 89 | 175,762 / 1,657 | 170,947 / 1,542 | 172,489 |
| Validation | 1,708 / 57 | 11 / 31 | 27,586 / 296 | 25,744 / 255 | 25,999 |
| Test | 3,299 / 113 | 12 / 24 | 51,302 / 437 | 50,282 / 407 | 50,689 |

Each cell below gives **eligible pairs / contributing identities**. A subject can contribute in several intervals. One training identity has only one photograph. It can contribute to single-image pretraining.

| Absolute label gap in years | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| 1–4 | 29,549 / 396 | 4,683 / 57 | 8,749 / 113 |
| 5–9 | 30,514 / 395 | 4,976 / 57 | 9,202 / 113 |
| 10–19 | 44,844 / 394 | 7,269 / 56 | 13,867 / 113 |
| 20+ | 66,040 / 391 | 8,816 / 54 | 18,464 / 112 |
| **All different ages** | **170,947 / 396** | **25,744 / 57** | **50,282 / 113** |
| Same labelled age | 1,542 / 278 | 255 / 40 | 407 / 75 |

## Signed orientation and L1 compatibility

For every eligible unordered pair within one subject and split, sort the two original numeric image IDs. Hash the UTF-8 protocol version and decimal IDs in ascending order with a NUL separator between fields. The SHA-256 digest is the pair ID. If the low bit of its first byte is set, the higher numeric ID becomes anchor, otherwise the lower does. This rule uses neither ages nor predictions, and avoids sorting the age-bearing filenames to choose a direction. The target is **δ = age(query) − age(anchor)** in whole labelled years. Swapping the images negates δ. Deterministic canonical orientation alone gives 85,568 positive and 85,379 negative training targets. Evaluation uses both directions for every eligible pair, including equal-age pairs in the separate consistency analysis.

Keep file paths, IDs, subject metadata, age labels, gap intervals, sampler order and L1 orientation out of the model inputs. The data loader uses paths solely to obtain RGB pixels. Targets and intervals are available to the loss, training sampler and offline scorer. At inference each presented anchor gets its own predicted age, including when swapping roles.

L1 deliberately used earlier-to-later order. Its pair builder connected reviewed duplicates, stratified by recorded subject and subtracted frozen outputs. Its bootstrap drew contributing subjects with replacement and retained all their pairs. The independent L1 export check reproduced the report’s population and point estimates, including **13.20-year identity-macro gap MAE** and **25.75% pair-weighted strict inversions**. L2 joins every test pair, including the 407 equal-age pairs, one-to-one to the checksum-pinned L1 manifest on its original endpoints and verifies identity, gap and interval. The private test CSV carries the original `l1_pair_id`. Archived predictions played no role in constructing the manifests. For a direct model, report an additional earlier-to-later slice if comparing exactly with the published L1 orientation. For subtraction, reversing flips the sign exactly, preserving absolute error and the sign-corrected ordering rate. [L1 baseline](mobileagenet-longitudinal-baseline.md)

## Training sampler

Use different-age pairs for the first training comparison. At each epoch, give every eligible **training** identity 16 unordered draws with replacement. Shuffle its available gap bins and cycle through them, reshuffling at each cycle. An incomplete final cycle uses a random subset. Within a chosen bin select a pair uniformly. The implementation sorts each subject’s photos by age, indexes contiguous ranges of partners and samples one integer rank over their combined lengths. This accounts for multiple photos at an age. The index takes space proportional to the number of images times four bins. It can be built once from the reviewed image rows without reading a pair CSV or enumerating all pairs each epoch.

Expand each draw into both directions and shuffle the epoch’s views. Epoch randomness comes from Python 3.12 `random.Random` seeded by the version, integer experiment seed and epoch, with stable subject and photo traversal. Replaying a seed and epoch reproduces the schedule. With seed 20261208, epoch 0 produced **12,672 views** from 6,336 draws, including 6,127 distinct unordered pairs. Every subject received 32 views, with 6,336 positive and 6,336 negative targets overall. The four gap bins received 3,186, 3,180, 3,172 and 3,134 views, respectively. Training deliberately changes subject and gap frequencies. Validation and test exhaust each eligible pair at its natural frequency and also report equal-identity metrics.

## First matched experiment

Static inspection confirms a differentiable PyTorch path. `Net.features` is a MobileNetV3-Large encoder, `avgpool` gives 960 features per image, and the MLP plus optional sigmoid emits a continuous age. The current single-image loop uses Smooth L1, backpropagation, AdamW, head warmup and backbone fine-tuning. Its target clamp and bounded absolute-age head are unsuitable for signed differences. A future pair trainer needs an unrestricted scalar output and an explicit optimizer parameter list. The frozen B2.2 ONNX remains a historical reference. Record the PyTorch initialization digest, including whether ImageNet initialization succeeded, before comparing arms. [MobileAgeNet](../../ab/nn/nn/MobileAgeNet.py)

1. **Shared initialization.** Train one single-image absolute-age checkpoint on the 11,354 retained training photos. Use the existing architecture, common 0–116-year output bounds and original integer age labels. For the first comparison use RGB, direct bicubic 224×224 resizing and ImageNet normalization throughout. Use deterministic evaluation transforms and the same training preprocessing in both arms. Select the common checkpoint on validation image MAE. Record seeds, training cost and checkpoint digest.
2. **A · Single-image subtraction.** Clone that checkpoint. Freeze the encoder and its batch-normalization statistics for the initial controlled comparison. Continue fitting the absolute-age head using mean endpoint Smooth L1 loss. At evaluation return the two predicted ages and their signed difference.
3. **B · Direct signed gap.** Clone the same checkpoint and freeze the encoder and absolute-age head in evaluation mode, including dropout. Train a small gap head on the ordered pooled anchor and query features plus the detached, continuous predicted anchor age. Use a linear scalar output and Smooth L1 on signed δ. In the reverse direction, recompute the conditioning value from the new anchor. The fixed chronological head preserves the common checkpoint’s absolute-age predictions. This first experiment measures the incremental value of a learned gap readout on fixed features.
4. **C · Optional joint follow-up.** From the same initialization fit both heads, optionally unfreezing the shared encoder in a matched ablation. Optimize the mean endpoint absolute-age loss plus λ times the signed-gap loss. Keep the conditioning scalar detached in the first joint run. Choose λ and any unfreezing schedule on validation only. Report absolute-age performance explicitly alongside gap accuracy.

For the first A/B run, predeclare seed 20261208, 10 epochs, 32 directed views per batch, AdamW at 0.001, weight decay 0.0001 and Smooth L1 β = 1 year. Feed A the two single images from **exactly the same scheduled views** used by B. Each arm gets 396 updates and 25,344 endpoint image presentations per epoch, with identical subject and gap exposure. Report common pretraining cost separately. Hold preprocessing, batch size, seed and validation cadence fixed. In each arm select the epoch with lowest validation identity-macro gap MAE, breaking ties by lower validation absolute-age MAE then earlier epoch. Any later tuning gets equal validation budgets per arm. Lock choices before opening test scores. If device limits force a smaller batch, record the change for both arms and match effective batch size and updates.

## Outcomes and uncertainty

- **Primary.** For an unordered different-age pair, compute the absolute signed-gap error in each direction and average the two errors. Average pair errors within identity, then average the identity means. Combining directional predictions before taking the absolute error would mask asymmetric failures.
- **Secondary.** Also pool per-pair errors directly for pair-weighted gap MAE. Compute strict inversions as `sign(δ) × predicted_gap < 0` and non-increases as `<= 0`. Use the same two-direction reduction, exclude zero-label gaps, and report both weightings and all four gap intervals. To diagnose magnitude bias without cancellation, report the signed error oriented to chronological order, `sign(δ) × (predicted_gap − δ)`.
- **Same-labelled-age consistency.** Average absolute predicted gap over both directions on the equal-age subset, then report pooled and macro means. Also report the absolute difference between the two single-image chronological outputs for each arm. These measure different outputs in a direct model. AgeDB cannot establish same-session test–retest reliability, exact elapsed time or which photographic condition caused variation.
- **Chronological accuracy and efficiency.** Score absolute-age MAE once per retained image in each evaluation split (1,666 validation and 3,263 test), with a separate full-frozen-row figure for historical comparison. Report the change from the common checkpoint and A. Report total and trainable parameters, model bytes, and measured batch-one latency and memory on the same device, runtime, precision and input size. Distinguish single-image, cold two-image and cached-anchor inference. No device performance was measured in L2.
- **Paired inference.** Within each analysis, use the same pairs and contributing identities for all arms. Compute a B-minus-A difference, then use 10,000 paired subject bootstrap replicates, fixed PCG64 seed 20261208 and 2.5/97.5 percentiles. In each replicate use identical identity multiplicities across arms, bringing along every image or pair and both presentations. Recompute the appropriate weighted metric and its difference. Count each unordered pair once. Report contributing subjects, pairs and exclusions alongside estimates. A single training seed leaves optimization variability unmeasured.

## Reproduction and checks

Run from the repository root with the archived local inputs. The export accepts a fresh Git-ignored directory below `out/`. It writes one canonical row per pair into separate train, validation and test CSVs, a deterministic training epoch sample and an aggregate summary with file digests. The sampler can be used without opening validation/test pair files. [Implementation](../../ab/nn/util/longitudinal_pairs.py) · [Focused tests](../../test/test_longitudinal_pairs.py)

```powershell
$py = '..\.conda-env\python.exe'
& $py -B -m ab.nn.util.longitudinal_pairs out/agedb-l2-replay
& $py -B -m unittest discover -s test -p test_longitudinal_pairs.py -v
$env:L1_EXPORT = 'out/mobileagenet-l1-v1'
& $py -B -m unittest discover -s test -p test_age_longitudinal.py -v
& $py -B -m unittest discover -s test -p test_longitudinal_export.py -v
```

```python
from ab.nn.util.longitudinal_pairs import TrainSampler, partition, reviewed_inputs

rows, removed = reviewed_inputs()
sampler = TrainSampler(partition(rows, removed))
views = sampler.epoch(1, seed=20261208, pairs_per_subject=16)
```

The measured run is `out/agedb-l2-v1/`. The train, validation and test CSV SHA-256 prefixes are `84e509f52a95`, `408c93ab61cc` and `d370cf28ec47`. Six new synthetic tests passed, as did six L1 synthetic tests and the independent L1 export audit. An additional exhaustive metadata check matched every L2 endpoint and target to the eligible within-subject combinations in its split, checked unique pair IDs, and verified every epoch-0 sample belonged to the training manifest.

**Limits.** The visual review covers candidates found by the archived near-duplicate screen. Residual duplicates, identity aliases and inaccurate labels can persist. Raw filenames encode age and identity, so future training code must keep metadata outside the tensor interface. The historical test baseline is already known; use validation for every new choice and reserve test for the locked comparison. Any claim of maintained absolute-age accuracy should report the measured difference and its uncertainty; a formal non-inferiority claim would require a justified margin agreed before training.
