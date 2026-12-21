# B3.2 · Subject-disjoint RAPL retraining on AgeDB

**Blocked before training, 21 December 2026.** The CVL Kubernetes preflight and local model checks ran. No real training Job was submitted. Zero AgeDB epochs completed. There is no selected checkpoint, validation curve, held-out score, measured inference latency or paired model difference. No AgeDB image, annotation, prediction or checkpoint was transferred to CVL during this work.

## CVL status

- A live SSH check confirmed the personal Kubernetes context and namespace, Job creation rights and zero of 16 GPU requests in use against quota. Quota does not guarantee scheduling. The login host reported about 5.8 TiB free on the shared SSD. Both the assigned SSD home and its `age-thesis` subdirectory denied temporary-directory creation. A write in `~/age-thesis` succeeded on the login host only. No usable worker PVC was verified.
- A previous CVL Job completed on a GeForce RTX 3090 with 25,296,044,032 bytes visible. The recorded runtime was Python 3.13.5, torch 2.7.1, CUDA 12.6, cuDNN 90501, torchvision 0.22.1, Pillow 11.3.0, NumPy 2.2.5, pandas 2.3.2, tqdm 4.67.1 and einops 0.8.1. That Job checked CUDA arithmetic, imports and serialization. The new [synthetic RAPL Job](../../k8s/cvl/rapl_smoke_job.py) needs an interactive SSH login. No submission or completion was confirmed for it.
- Ask CVL for a private worker-writable persistent directory or bound PVC, its approved mount method and quota. Allow at least 20 GiB for this run with retained epoch states and backups separately. Check write, read and hash from distinct Pods before staging research inputs. Give the four loader workers enough shared memory, for example a 1 GiB memory-backed volume at `/dev/shm`. Keep inputs read-only and restrict outputs to the researcher.
- The [community mirror](https://huggingface.co/datasets/marcelohaps/agedb/tree/b7bc0fa52ece28e00631341b00d3f6001f1b8872) lists license `other`. [iBUG terms](https://ibug.doc.ic.ac.uk/resources/agedb/) limit use to noncommercial research and restrict copying, with an exception for internal use at a single site in one organization. The local provenance record does not establish that this mirror and CVL placement are covered. Obtain confirmation covering that source and JMU CVL storage or an authorized release with matching permissions. Reconcile any different bytes before proceeding.

## Verified preparation

The [upstream code](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/tree/768f63e64abd3791833bb2c2166ba43e6225c83f) was read by Git object ID. [B3.0](relative-age-position-b3-0.md) describes the [paper](https://doi.org/10.1109/ACCESS.2024.3445178). [B3.1](relative-age-position-b3-1.md) found 1,973 exact thesis test images across all 113 test identities in the authors' training fold. The authors' AgeDB-trained model was excluded from initialization and selection. External pretraining identity overlap is unknown.

| Frozen partition | Identities | Original images | Conflicts excluded | Copies excluded | L2 eligible |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 397 | 11,481 | 38 | 89 | 11,354 |
| Validation | 57 | 1,708 | 11 | 31 | 1,666 |
| Held out | 113 | 3,299 | 12 | 24 | 3,263 |

The frozen manifest, review decisions and full JPEG inventory passed local integrity checks. The [runner](../../ab/nn/util/rapl_retrain.py) keeps published row order, checks identities, ages and gender codes and replaces the published image folds using the [L2 protocol](longitudinal-training-protocol.md). The private training CSV contains only 13,020 train/validation rows. The 100 observed **training** labels are 1 and 3 through 101. No test predictions were produced or inspected.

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

All 12 focused tests passed, including a simulated interruption after epoch 11 with a tiny CPU model, mocked training phases and CUDA counters. This checks resumption, reference provenance, milestones and selection lock. GPU recovery on the actual volume still needs verification.

## Training contract

Use upstream IR50 + EVR + RAPL + gender prediction with seed 123, float32, deterministic cuDNN, benchmarking off. Resize RGB to 112 × 112. For training only, use grayscale (0.1), horizontal flip (0.2), rotation up to 30°, random sharpness (factor 0.2) and vertical flip (0.2), in upstream order. Tensor conversion and ImageNet normalization apply to both folds. Use four workers and shuffle training only.

Use Adam with weight decay 0.01, learning rate 1e-5, tenfold drops after epochs 10 and 20, 30 epochs and batch 64. The loaders produced 178 and 27 batches respectively, implying 5,340 planned updates. Epoch 1 uses expected-age L1 plus gender cross-entropy. Subsequent epochs add age-position cross-entropy against minimum-error training features per label from the best validation epoch so far. Upstream selects ties between reference images using the seeded Python RNG. Checkpoint selection uses lowest unweighted mean of validation batch MAEs, earliest tie, matching upstream. This weights the short last validation batch equally with a full one.

The wrapper calls the original train, reference selection and validation functions. Its changes cover the split, explicit initialization, training-only support and persistence. Each completed epoch has a private resume state with optimizer, scheduler, RNG and history. Improvements also save weights and the corresponding training-only feature bank. The wrapper publishes complete epoch directories by rename. After epoch 30, `selected.json` records the validation winner and weight digest. Plot the training and validation MAEs from `epoch-30/history.json` only when available.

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

**Pending worker command.** Only after authorization, volume checks and a successful CVL smoke test, stage the verified input bundle, the 13,020 corresponding JPEGs, the IR50 weights and the standalone runner in a private one-GPU Job. Set the paths below to approved worker mounts. The training command has not run. Use a fresh output directory and a separate log per attempt. Append `--resume` only for an interrupted run with the same contract.

```bash
set -euo pipefail
umask 077
export PYTHONHASHSEED=123 OMP_NUM_THREADS=4
python3 -B -u "$RUNNER" check "$INPUTS" "$IMAGES" "$IMDB" --synthetic-gpu
python3 -B -u "$RUNNER" train "$INPUTS" "$IMAGES" "$IMDB" "$OUTPUT" |& tee "$(mktemp "$LOGDIR/b32.XXXXXXXX")"
```

## Held-out evaluation remains sealed

After final selection verify the winning digest, then infer once on 3,299 original test images. Report image MAE and RMSE, latency, throughput and GPU memory. Subtract independent unrounded predictions in query-minus-anchor order. Use the fixed 50,282 different-age L2 pairs for pooled and identity-macro gap MAE, strict inversion and non-increase rates, overall and for 1–4, 5–9, 10–19 and 20+ years. Report absolute differences separately on the 407 same-labelled-age pairs. These are chronological labels in years.

The [archived MobileAgeNet comparator](mobileagenet-longitudinal-baseline.md) has pooled gap MAE 13.40 years (95% interval 12.77–14.04), identity-macro MAE 13.20 (12.65–13.77) and pooled strict inversions 25.75% (24.41–27.19%). Compute RAPL minus MobileAgeNet with 10,000 paired subject bootstrap replicates, PCG64 seed 20261208 and percentile limits 2.5 and 97.5. Count each pair once. There is no B3.2 estimate yet.
