# B3.2 · Subject-disjoint RAPL retraining on AgeDB

**Completed on 21 December 2026.** RAPL achieved **5.803 years image MAE** and **7.245 years pair-weighted gap MAE** on the held-out thesis split. Compared with frozen MobileAgeNet subtraction, the gap MAE fell by 6.153 years (paired 95% interval for the reduction 5.689–6.626). Ordering remained difficult for short gaps. RAPL reversed 39.74% of pairs with 1–4 years between labels.

## Training and selection

CVL Kubernetes Job `rapl-train-20261221180109-dee2af` completed all 30 epochs and 5,340 optimizer steps. Every epoch was acknowledged by the login-home checkpoint process. The 30 recorded training and validation intervals totalled **888.90 seconds**, excluding checkpoint serialization and staging. Peak allocated GPU memory was 4,757,736,448 bytes (4.43 GiB) and peak reserved memory was 6,798,966,784 bytes (6.33 GiB).

**Epoch 8** minimized validation batch-mean MAE at **5.636955 years** with training MAE 4.915336 and validation CS@5 of 54.28%. Epoch 13 was close at 5.638072. At epoch 30 training MAE had fallen to 3.765280 while validation MAE was 5.693824. The validation rule was fixed before training. No choice depended on test results.

![Training and validation curves for the complete 30-epoch run](relative-age-position-b3-2-curves.png)

The selected state dictionary is 122,237,005 bytes (116.57 MiB). Its SHA-256 is `ba56687cd4622af34e56095952078bd81e40b7fcebca91d38802649e89c9db91`. The login host and local evaluator verified the digest. The evaluator checked the training contract, 30 consecutive epochs, learning rates, validation minimum and strict model load before test inference. The sealed result archive, predictions, and per-pair outputs remain in the ignored `out/b32-rapl-01/job-01/` directory. The private CVL copy is under `~/age-thesis/jobs/rapl-train-20261221180109-dee2af/`.

## Held-out evaluation

One forward pass per image covered 3,299 original test images from 113 identities after selection. The existing [MobileAgeNet baseline](mobileagenet-longitudinal-baseline.md) used the same held-out population. The full split retains the historical image-level benchmark, including the 36 photos excluded from pair construction. The frozen L2 manifest uses the 3,263 reviewed photos and has SHA-256 `d370cf28ec470c3a29eaeca7e34864bedd772fa355a396b7a8917e590d3b1146`.

For each pair the predicted gap is the independent query estimate minus the anchor estimate, both unrounded. There is no pair head. The 50,282 different-age pairs cover all 113 identities. A strict inversion has predicted gap times labelled gap below zero. Non-increase includes ties. The two rates coincide for both models in every bin. RAPL had **7,149 inversions** and zero predicted ties on these pairs. The 407 equal-age pairs from 75 identities contribute only to the same-labelled-age mean absolute prediction difference. This measures consistency across photos with equal integer labels, without establishing same-session repeatability.

The table reports years except for percentages. Parentheses give 95% subject bootstrap intervals. Differences are RAPL minus MobileAgeNet, with rates subtracted in percentage points. Pooled scores weight each image or pair equally. Macro scores average the contributing identities' own metrics, including each identity's RMSE.

| Measure | Weighting | RAPL | MobileAgeNet | Paired difference |
| --- | --- | ---: | ---: | ---: |
| Image MAE | pooled | 5.80 (5.46 to 6.18) | 10.63 (10.05 to 11.27) | -4.83 (-5.30 to -4.36) |
| Image MAE | macro | 5.93 (5.56 to 6.34) | 10.63 (10.01 to 11.31) | -4.70 (-5.24 to -4.18) |
| Image RMSE | pooled | 7.61 (7.10 to 8.18) | 13.88 (13.02 to 14.79) | -6.27 (-6.87 to -5.66) |
| Image RMSE | macro | 7.38 (6.94 to 7.84) | 13.28 (12.55 to 14.07) | -5.91 (-6.52 to -5.31) |
| Gap MAE | pooled | 7.24 (6.87 to 7.64) | 13.40 (12.77 to 14.04) | -6.15 (-6.63 to -5.69) |
| Gap MAE | macro | 7.42 (7.04 to 7.83) | 13.20 (12.65 to 13.77) | -5.78 (-6.27 to -5.29) |
| Strict inversion (%) | pooled | 14.22 (13.28 to 15.24) | 25.75 (24.41 to 27.19) | -11.54 (-12.74 to -10.40) |
| Strict inversion (%) | macro | 15.95 (14.59 to 17.45) | 26.57 (25.01 to 28.20) | -10.61 (-11.99 to -9.29) |
| Same-age difference | pooled | 6.46 (5.73 to 7.21) | 11.04 (10.16 to 11.98) | -4.58 (-5.67 to -3.61) |
| Same-age difference | macro | 6.05 (5.32 to 6.85) | 10.95 (9.50 to 12.66) | -4.90 (-6.67 to -3.28) |

### Gap bands

Entries separated by a slash give RAPL then MobileAgeNet. Negative differences favor RAPL. Interval limits are for paired differences.

| Label gap | Pairs / IDs | Weighting | Gap MAE (years) | Difference (years) | Inversion (%) | Difference (points) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 1–4 | 8,749 / 113 | pooled | 5.71 / 11.20 | -5.49 (-6.07 to -4.90) | 39.74 / 45.75 | -6.01 (-7.44 to -4.59) |
| 1–4 | 8,749 / 113 | macro | 5.96 / 11.08 | -5.13 (-5.70 to -4.54) | 42.30 / 46.71 | -4.41 (-6.68 to -1.91) |
| 5–9 | 9,202 / 113 | pooled | 6.12 / 11.99 | -5.87 (-6.45 to -5.28) | 23.49 / 38.12 | -14.63 (-16.23 to -12.99) |
| 5–9 | 9,202 / 113 | macro | 6.31 / 11.77 | -5.46 (-6.03 to -4.89) | 24.67 / 39.16 | -14.48 (-17.10 to -12.05) |
| 10–19 | 13,867 / 113 | pooled | 6.93 / 13.11 | -6.17 (-6.72 to -5.65) | 9.17 / 25.17 | -16.00 (-17.65 to -14.37) |
| 10–19 | 13,867 / 113 | macro | 7.29 / 12.90 | -5.61 (-6.26 to -4.96) | 11.49 / 26.19 | -14.70 (-17.49 to -11.51) |
| 20+ | 18,464 / 112 | pooled | 8.76 / 15.36 | -6.59 (-7.30 to -5.90) | 1.29 / 10.56 | -9.26 (-10.99 to -7.65) |
| 20+ | 18,464 / 112 | macro | 9.02 / 15.47 | -6.46 (-7.26 to -5.69) | 2.81 / 12.22 | -9.40 (-11.54 to -7.53) |

The [scorer](../../ab/nn/util/rapl_l2.py) resampled contributing identities 10,000 times per analysis using NumPy PCG64 seed 20261208. Both models receive the same multiplicities and all of each sampled identity's observations. The limits are the 2.5th and 97.5th percentiles. Reversing both endpoints preserves absolute error and sign-corrected ordering, so each unordered pair counts once. An independent check reconstructed every signed gap from the archived predictions and matched 32 point estimates with their intervals per model using the existing earlier-to-later L1 scorer.

### Inference and interpretation

The local Windows evaluation used an RTX 4060 Laptop GPU, torch 2.14.1+cu126, CUDA 12.6, batch 64, zero loader workers and the original deterministic RGB resize and normalization. After three synthetic warm-ups, synchronized forward passes including expected-age reduction took 5.275 seconds, **625.44 images/s** or **1.599 ms per image amortized**. This excludes transfers, decoding and probability checks. The timed loop including those steps and CSV writing took 12.492 seconds. Peak allocated and reserved GPU memory were 1,015,919,104 and 1,193,279,488 bytes. These measurements do not measure single-request phone latency. Median absolute error was 4.615 years and 53.74% of image errors were at most five years. The raw prediction SHA-256 is `152dc7e874e0de3237f2403c7bcf51e0b05e0512f856ff26e3c067db017c62f6`.

RAPL has a larger backbone, different preprocessing and external pretraining, and received AgeDB fine-tuning. The historical MobileAgeNet export was trained on UTKFace and predicts 1–95 years. The comparison cannot isolate the effect of the RAPL loss or of pairwise learning. The intervals reflect uncertainty over held-out identities for these frozen models. They exclude training-seed variability. AgeDB labels are in whole years. B3.1 uses another split and cannot serve as a held-out thesis result.

## CVL execution and data provenance

- The personal namespace and Job rights were confirmed. Quota showed 0 of 16 GPU requests in use at preflight. The assigned shared SSD denied writes and no usable PVC was confirmed. The existing sparse checkout in the login home was at `5e6f1677d9b`. The inputs include the standalone training runner from thesis commit `de84519bcae`. No remote branch update was needed.
- The researcher confirmed private, noncommercial, single-site JMU use. The [pinned community mirror](https://huggingface.co/datasets/marcelohaps/agedb/tree/b7bc0fa52ece28e00631341b00d3f6001f1b8872) lists license `other`. [iBUG terms](https://ibug.doc.ic.ac.uk/resources/agedb/) restrict copying and redistribution. The confirmation concerns this internal research use only. The mirror's distribution rights have not been independently established. The existing audited copy supplied the images.
- A [synthetic CVL Job](../../k8s/cvl/rapl_smoke_job.py) reached 1/1 completion in 7 seconds. A 4 MiB random file matched after a round trip through the worker and login home. The 64-example training steps used 4,743,134,720 peak allocated and 6,798,966,784 peak reserved bytes on the RTX 3090. The shell returned 127 after printing the success marker. Kubernetes completion, the model output and the returned-file digest were independently visible in the log.
- The [real Job](../../k8s/cvl/rapl_train.sh) used one RTX 3090 (24,576 MiB, driver 580.82.07), four requested CPUs, 12 GiB requested RAM, 1 GiB shared memory and a private ephemeral work volume. Both Jobs used `abrainone/ai-linux@sha256:ceb872d267db2571b2d2e8c2704583f1c45872f4955de3490897a142f631e973`. The smoke runtime reported Python 3.13.5, torch 2.7.1, CUDA 12.6, cuDNN 90501, torchvision 0.22.1, Pillow 11.3.0, NumPy 2.2.5, pandas 2.3.2, tqdm 4.67.1 and einops 0.8.1. The real run confirmed torch, CUDA and GPU.
- The 245,647,671-byte [input archive](../../k8s/cvl/rapl_pack.py) passed SHA-256 verification on the login host and worker (`02ad710649b41295c2626df1e6413e4b98c741e6c570c79a920195295e0f6dc8`). The Job received only train and validation data. No test photos, test annotations or MobileAgeNet predictions were sent. The [launcher](../../k8s/cvl/rapl_submit.py) used a mode-700 directory in the personal login home. It copied checkpoints via Kubernetes exec, verifying hashes before publishing them. The login disk was 98% full, so the persistent copy keeps one rolling resume state plus every improved model, reference bank, error table, epoch history and the private training log. The worker keeps full per-epoch states during training. Recovery after a lost Pod requires restaging the last successful state, history and best bank. No automatic retraining is enabled.

## Verified preparation

The [upstream code](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/tree/768f63e64abd3791833bb2c2166ba43e6225c83f) was read by Git object ID. [B3.0](relative-age-position-b3-0.md) describes the [paper](https://doi.org/10.1109/ACCESS.2024.3445178). [B3.1](relative-age-position-b3-1.md) found 1,973 exact thesis test images across all 113 test identities in the authors' training fold. The authors' AgeDB-trained model was excluded from initialization and selection. External pretraining identity overlap is unknown.

| Frozen partition | Identities | Original images | Conflicts excluded | Copies excluded | L2 eligible |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 397 | 11,481 | 38 | 89 | 11,354 |
| Validation | 57 | 1,708 | 11 | 31 | 1,666 |
| Held out | 113 | 3,299 | 12 | 24 | 3,263 |

The frozen manifest, review decisions and full JPEG inventory passed local integrity checks. The [runner](../../ab/nn/util/rapl_retrain.py) keeps published row order, checks identities, ages and gender codes and replaces the published image folds using the [L2 protocol](longitudinal-training-protocol.md). The private training CSV contains only 13,020 train/validation rows. The 100 observed **training** labels are 1 and 3 through 101. No test predictions were produced or inspected during preparation or model selection.

| Artifact | SHA-256 |
| --- | --- |
| Frozen manifest | `ad461ad9c312296a5fde4d6a01f4f44c5f733c1f8c52ab479ac6f487221a5cdb` |
| All JPEGs, B3.1 inventory convention | `75c75012291a15e80d43cb3803c61129b561af45d4ffdd75390a5a6fec3b1c18` |
| Training and validation JPEG inventory | `dc3d6f1ba93b9c85503cfca066dd25425af728bbb05f3235a0d0747c90fb0216` |
| B3.2 training and validation CSV | `88e9ba9feee0a82ff2d101dfeb1f18b2b63083361efa4d0f56809c85e00737b3` |
| [IMDB-Clean IR50](https://drive.google.com/file/d/1eZjFixmDnXCucHVHtnRMRjOY0BuFO8Pn/view) | `39badb16140f45448368c82cba729625463b63c42b043262e2a887eb74385487` |

The downloaded backbone was 122,119,377 bytes. This is a local digest pin without an independent publisher checksum. ZIP CRC, weights-only CPU load, all 306 tensor shapes, dtypes and finiteness passed. Only the 95-way classifier was discarded. All 304 backbone entries loaded strictly. The new dataset heads retain their seeded initialization. All 100 otherwise uninitialized scales start at one. Total model size is **30,511,699 parameters**.

## Measured synthetic checks

On a Windows RTX 4060 Laptop GPU with torch 2.14.1+cu126, the pinned implementation completed a CPU forward check, two synthetic GPU warm-up batches (64 and 36), selection of 100 references, one batch of 64 with position loss and one validation batch of 64. All 100 scales updated. Peak GPU tensor allocation was **4,735,517,696 bytes** and peak reserved memory **6,538,919,936 bytes**. These measurements omit a full epoch's reference bank and real image loading. The smaller preliminary batch-10 check also passed. No weights from these checks are retained.

All 16 focused tests passed, including a simulated interruption after epoch 11 with a tiny CPU model, mocked training phases and CUDA counters. This checks resumption, reference provenance, milestones and selection lock. The real run completed uninterrupted. Full recovery on a replacement GPU Pod was not exercised.

## Training contract

Use upstream IR50 + EVR + RAPL + gender prediction with seed 123, float32, deterministic cuDNN, benchmarking off. Resize RGB to 112 × 112. For training only, use grayscale (0.1), horizontal flip (0.2), rotation up to 30°, random sharpness (factor 0.2) and vertical flip (0.2), in upstream order. Tensor conversion and ImageNet normalization apply to both folds. Use four workers and shuffle training only.

Use Adam with weight decay 0.01, learning rate 1e-5, tenfold drops after epochs 10 and 20, 30 epochs and batch 64. The training and validation loaders produced 178 and 27 batches per epoch respectively. Epoch 1 uses expected-age L1 plus gender cross-entropy. Subsequent epochs add age-position cross-entropy against minimum-error training features per label from the best validation epoch so far. Upstream selects ties between reference images using the seeded Python RNG. Checkpoint selection uses lowest unweighted mean of validation batch MAEs, earliest tie, matching upstream. This weights the short last validation batch equally with a full one.

The wrapper calls the original train, reference selection and validation functions. Its changes cover the split, explicit initialization, training-only support and persistence. Each completed epoch has a private resume state with optimizer, scheduler, RNG and history. Improvements also save weights and the corresponding training-only feature bank. The wrapper publishes complete epoch directories by rename. After epoch 30, `selected.json` records the validation winner and weight digest. The plot above uses the final `epoch-30/history.json`.

## Reproduction

From the repository root in PowerShell, use the existing private upstream checkout and dependencies. For a fresh preparation choose an unused bundle path. The current bundle already exists, so skip `prepare` when repeating just the checks.

```powershell
$py = (Resolve-Path '../.conda-env/python.exe').Path
$env:PYTHONPATH = (Resolve-Path 'out/b31-rapl-01/deps').Path
$env:PYTHONHASHSEED = '123'
$env:OMP_NUM_THREADS = '4'
$run = 'out/b32-rapl-01'
Get-FileHash "$run/ir50_imdb.pt"
& $py -B -u -m ab.nn.util.rapl_retrain prepare out/b31-rapl-01/source "$run/inputs"
& $py -B -u -m ab.nn.util.rapl_retrain check "$run/inputs" out/agedb-private/AgeDB "$run/ir50_imdb.pt" --synthetic-gpu
& $py -B -u -m unittest discover -s test -p 'test_rapl*.py' -v
```

The live preflight used the following checks on the login host plus a Python temporary-directory probe under each owned path. Local records are in the ignored run directory.

```bash
ns=$(id -un)
kubectl config current-context
kubectl config view --minify -o 'jsonpath={..namespace}'
kubectl -n "$ns" auth can-i create jobs.batch
kubectl -n "$ns" get resourcequotas
kubectl -n "$ns" auth can-i list persistentvolumeclaims --quiet && kubectl -n "$ns" get pvc
df -h "/shared/ssd/home/$ns" "$HOME"
```

For the synthetic CVL check, use a fresh login only if no previous submission is pending. The Job includes three pinned Python source files and [generated-input checks](../../k8s/cvl/rapl_smoke.py), random weights and no dataset. It uses the previously verified container digest and requests one GPU. Inspect the Job status and require `RAPL_SMOKE_OK`.

```powershell
$code = & $py -B k8s/cvl/rapl_smoke_job.py out/b31-rapl-01/source
if ($LASTEXITCODE) { throw 'Cannot prepare Job' }
$code -join "`n" | ssh -T -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ClearAllForwardings=yes "$env:CVL_USER@$env:CVL_HOST" 'bash -s'
```

**Real training.** The following commands reproduce the archive, submission and post-selection operations. Use a fresh directory for each submission. Only use the approved personal CVL destination. The submitter performs a server-side dry run followed by the real Job and waits for the selected checkpoint. The packer normalizes runner line endings to LF. Use the pinned upstream Git objects.

```powershell
$archive = "$run/private-inputs.tgz"
$job = "$run/job-01"
& $py -B -m k8s.cvl.rapl_pack $run out/agedb-private/AgeDB $archive
if ($LASTEXITCODE) { throw 'Packaging failed' }
$hash = (Get-FileHash $archive -Algorithm SHA256).Hash.ToLowerInvariant()
& $py -B -u k8s/cvl/rapl_submit.py "$env:CVL_USER@$env:CVL_HOST" $archive $hash $job
if ($LASTEXITCODE) { throw 'Inspect private CVL logs before continuing' }
& $py -B -m ab.nn.util.rapl_l2 plot $job
& $py -B -m ab.nn.util.rapl_l2 infer $job
if ($LASTEXITCODE) { throw 'Inspect inference artifacts before continuing' }
& $py -B -m ab.nn.util.rapl_l2 score $job
```

The Python training command inside the Pod was `python3 -B -u runner.py train inputs images ir50_imdb.pt result`. The new evaluation folder is created exclusively. The scorer works from cached unrounded estimates. If a scoring step fails, preserve the predictions and do not repeat inference.
