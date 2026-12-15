# B3.1 · RAPL checkpoint evaluation on AgeDB

**Faithful checkpoint reproduction, with a small difference from the published table.** On 15 December 2026 the unmodified evaluator scored **5.2889 years MAE** on all 3,297 official test images. Independent scoring agreed at four decimals. Two fresh model loads gave byte-identical predictions. This establishes the published image-split baseline for chronological age. It cannot establish performance on unseen people or within-person age changes.

## Published and measured results

| Source and weighting | MAE (years) | CS@5 | Gender accuracy |
| --- | ---: | ---: | ---: |
| [Amirullaeva & Han, IEEE Access (2024), Table 3](https://ieeexplore.ieee.org/mediastore/IEEE/content/media/6287639/10380310/10646358/han.t3-3445178-large.gif) | 5.28 | 58.53% | 97.05% |
| Released `main.py`, printed batch means | 5.2889 | 58.5364% | 97.0571% |
| Independent CSV calculation, equal batch weights | 5.288852 | 58.536385% | 97.057110% |
| Independent CSV calculation, equal image weights | 5.285755 | 58.659387% | 97.057931% |

The batch result exceeds the paper by 0.008852 years, 0.006385 percentage points for CS@5 and 0.007110 points for gender. **Truncating** the three batch values to two decimals yields all three published numbers. **Rounding** gives 5.29, 58.54% and 97.06%. This is a plausible presentation difference. The paper does not establish how the table was formatted. The authors did not provide per-image predictions or JPEG checksums for an exact comparison. No scores or inputs were adjusted to force agreement.

[Equations 9–11](https://doi.org/10.1109/ACCESS.2024.3445178) give each image one vote. The [released scorer](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/phase.py) averages 52 batch means equally. The last 33 images each get 64/33 times the weight of an image in the first 51 full batches. Only 15/33 final images were within five years, compared with 1,919/3,264 earlier images. This explains the lower batch CS@5. Overall, **1,934/3,297** errors were at most five years and **3,200/3,297** predicted gender labels matched the CSV, including 32/33 in the last batch. MAE averages absolute errors in years without rounding predictions. Use the batch result when comparing with the released code and the image result for per-image comparisons.

## Provenance and checks

- **Code.** Thesis branch `thesis/paper-reproduction` based on `9353a490`. [Official source](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/tree/768f63e64abd3791833bb2c2166ba43e6225c83f) at `768f63e64abd3791833bb2c2166ba43e6225c83f`. The upstream Python files were unchanged. The AgeDB list was read from Git blob `0e72853a36a3e9000837a6898155c8aa31e0c496`, SHA-256 `d6ffb6004db2fff7fb8fa4b5e2d068807aaec582ec62cf6dce73f018edba90cf`.
- **Weights.** [Authors' trained folder](https://drive.google.com/drive/folders/1EvwO7UGlARqLyhWRYUlChw8-oL-0ifZT) · [agedb.pt](https://drive.google.com/file/d/1IFU1TAih8gZqSJsCntJzBYW3WxZMBpB9/view). The existing private copy was 122,219,353 bytes, matching the B3.0 remote size. Local SHA-256 `259c885409bb21b36668a2533213e489a0ecbf8be1c195802faa6a31d27e35db` pins this replay. There is no published digest to authenticate it independently. ZIP CRC checks passed. PyTorch loaded tensor weights only, with CPU storage remapping for inspection. All **313** entries matched the expected keys, shapes and dtypes, were finite and loaded with `strict=True` into `IR50_EVR_AgeRM_GP(100)` with **30,511,699 parameters**. The official process loaded the saved CUDA state with weights-only loading enforced. A forward check and the complete evaluation ran on CUDA device 0.
- **Images.** The [audited local mirror](mobileagenet-b2-2.md) reproduced the complete 16,488-JPEG inventory SHA-256 `75c75012291a15e80d43cb3803c61129b561af45d4ffdd75390a5a6fec3b1c18`. The frozen manifest SHA-256 was `ad461ad9c312296a5fde4d6a01f4f44c5f733c1f8c52ab479ac6f487221a5cdb`. It supplied local paths only. The official list determined train, validation and test membership (9,893 / 3,298 / 3,297). No exclusions, substitutions, reordering or thesis split changes were made.
- **Filename reconciliation.** Joined by unique leading numeric ID and checked age, gender suffix and a one-to-one mapping of 567 recorded identity keys. [B3.0](relative-age-position-b3-0.md) reported 131 differing names. In this replay 131 entries across five identities contained non-ASCII characters (73 train, 32 validation, 26 test), but **zero** names differed after UTF-8 comparison with the frozen manifest. The mapped CSV matched the Git blob byte for byte after CRLF normalization. The reason for the earlier difference is unresolved.
- **Input and output.** The [official loader](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/data_loader.py) converts PIL images to RGB, resizes directly to 112 × 112 with bilinear interpolation, converts to channel-first float values in [0,1] and normalizes by means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). No crop, augmentation or reference bank at test time. The [model](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/model/networks.py) uses a single image. Multiply the 100 softmax probabilities by the sorted observed ages **1, 3, 4, …, 101** and sum. There is no age-2 class. Gender is the larger of two logits (0 male, 1 female).
- **Coverage.** Each export had 3,297 unique rows in the prescribed order, with all labels matching, 559 recorded identities and no missing or extra predictions. Inputs, 256-dimensional features, probabilities, logits and predictions were finite. Probabilities were nonnegative and summed to one within floating-point tolerance. Predicted ages ranged from 5.379 to 92.789 years.

## Execution and independent verification

Windows 11 build 26300, NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB, driver 621.40), CUDA runtime 12.6, cuDNN 91002. Python 3.12.10, torch 2.14.1+cu126, torchvision 0.29.1+cu126, NumPy 2.5.4, pandas 3.1.1, Pillow 13.0.0, tqdm 4.70.1 and einops 0.8.1. The paper reports an RTX 3090 for training. Its precise evaluation software stack is unspecified. Seed 123, deterministic cuDNN, benchmarking off, float32, evaluation mode, gradients disabled.

The official four-worker command took **133.414 s** wall time including startup. The final two exports took **15.501 s** and **20.266 s** from model setup through CSV close, excluding imports, inventory verification and rescoring. Each loaded a fresh model and reused the upstream test dataset with zero loader workers and six PyTorch CPU threads. These timings have different boundaries and are not latency benchmarks.

The exporter rereads unrounded CSV fields and computes both reductions with Python arithmetic independently of the upstream metric functions. An additional pandas calculation grouped consecutive rows by integer batch index and agreed. Maximum absolute age difference between loads was **0 years**, with **0 gender-class differences**. Both CSVs had SHA-256 `faa41a642380e9aed6d805682938e1cdc8d5e4fc2257b0ea095933edf690dbde`. An earlier pair of exports had the same digest, but the comparison process read an incomplete official log. The utility now checks for one complete log before inference. The final verification exited successfully. The official script prints only aggregates, so row-level equality was tested between the exports.

## Reproduce

From the thesis repository root in PowerShell 7, use the existing audited Python environment and local images. The commands below start a fresh private replay using the verified B3.1 assets. For a first installation, follow [B3.0 private preparation](relative-age-position-b3-0.md#prepare-a-private-run) with `$experiment = 'b31'`, save the linked official file as `out/b31-rapl-01/agedb.pt` alongside the source checkout, and return to the thesis root. Only the mapped CSV and the original source are needed from that checkout. Do not copy upstream Python edits or use the IR50 initialization checkpoint.

```powershell
$py = (Resolve-Path '..\.conda-env\python.exe').Path
$base = (Resolve-Path 'out/b31-rapl-01').Path
$images = (Resolve-Path 'out/agedb-private/AgeDB').Path + '/'
$run = Join-Path (Get-Location).Path 'out/b31-rapl-replay-01'
if (Test-Path $run) { throw 'Choose a new private run directory' }
git check-ignore -q -- "$run/agedb.pt"
if ($LASTEXITCODE) { throw 'Expected an ignored directory' }
New-Item -ItemType Directory -Path $run | Out-Null
git clone --no-checkout --no-local "$base/source" "$run/source"
if ($LASTEXITCODE) { throw 'Source clone failed' }
git -C "$run/source" -c core.autocrlf=false checkout --detach 768f63e64abd3791833bb2c2166ba43e6225c83f
if ($LASTEXITCODE) { throw 'Source checkout failed' }
Copy-Item -LiteralPath "$base/source/datalists/agedb.csv" -Destination "$run/source/datalists/agedb.csv"
Copy-Item -LiteralPath "$base/agedb.pt" -Destination "$run/agedb.pt"
$env:PYTHONPATH = "$base/deps"
$env:PYTHONHASHSEED = '123'
$env:TORCH_FORCE_WEIGHTS_ONLY_LOAD = '1'
& $py -B -m ab.nn.util.rapl_agedb "$run" --device cuda:0 --verify-only
if ($LASTEXITCODE) { throw 'Input or checkpoint validation failed' }
Push-Location "$run/source"
try {
  $timer=[Diagnostics.Stopwatch]::StartNew()
  & $py -u -B main.py --phase test --data_name agedb --data_path "$images" --model_path "$run/agedb.pt" --batch 64 --seed 123 --device cuda:0 2> "$run/progress.log" | Tee-Object "$run/test64.log"
  $status=$LASTEXITCODE
  $timer.Stop()
  $timer.Elapsed.TotalSeconds | Tee-Object "$run/official-seconds.txt"
  if ($status) { Get-Content "$run/progress.log" -Tail 18; throw "Official run failed ($status)" }
} finally { Pop-Location }
& $py -u -B -m ab.nn.util.rapl_agedb "$run" --device cuda:0
if ($LASTEXITCODE) { throw 'Export or score comparison failed' }
Get-Content "$run/exports/summary.json"
& $py -B -m unittest discover -s test -p 'test_rapl_agedb.py' -v
```

[Verification utility](../../ab/nn/util/rapl_agedb.py) · [Regression tests](../../test/test_rapl_agedb.py). **Eight tests passed** covering strict state structure and finiteness, missing age 2, continuous expectations, invalid probabilities, coverage, order, metadata, complete logs, inclusive CS@5 and short final batches. The command creates a new `exports` directory and fails if it exists. Keep `predictions.csv`, `repeat.csv`, the summary, logs, images and weights under Git-ignored `out/`. The recorded run is `out/b31-rapl-01/`.

## Limits and B3.2 requirements

The official split partitions images. **All 559 test identities also appear among 566 training identities.** The [B3.0 audit](relative-age-position-b3-0.md#data-audit) found 29 byte-duplicate groups and five additional likely same-photograph variants spanning official training and test. They remain in the evaluation to preserve the published protocol. Repeated images and people make independent-image uncertainty estimates unreliable. Repeat inference measures numerical reproducibility on this machine. It provides no estimate of between-subject uncertainty, repeatability across sessions or accuracy of elapsed-time estimates.

The official training list also contains **1,973 exact thesis test images across all 113 thesis test identities**. A subject-disjoint comparison requires retraining from a separate initialization. Use the existing frozen 397/57/113-identity partitions and [L2 review rules](longitudinal-training-protocol.md). Verify the separate IMDB-pretrained IR50 backbone, remove only its pretraining classifier, explicitly initialize the learned scales and document any possible external pretraining overlap. Derive label support and references solely from training, select on validation and keep the thesis test set sealed until selection is complete. Compare chronological accuracy and L2 signed-gap results separately, with paired subject-level uncertainty. **B3.2 was not run.**
