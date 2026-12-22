# P0 · Common MobileAgeNet checkpoint on AgeDB

**Completed 22 December 2026.** The minimum validation MAE was **7.135167 years at epoch 43** over 1,666 images from 57 validation identities. The CVL worker reloaded the selected PyTorch weights, reevaluated the validation set and reproduced the same MAE and loss exactly. The held-out split was never evaluated.

## Results

| Epoch | Train Smooth L1 | Train MAE (years) | Validation Smooth L1 | Validation MAE (years) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 10.174613 | 10.663815 | 9.033944 | 9.522117 |
| 5 | 7.737592 | 8.223746 | 8.471653 | 8.957976 |
| 6 | 8.700468 | 9.188298 | 8.122219 | 8.607498 |
| 25 | 1.694061 | 2.142864 | 6.828064 | 7.314219 |
| **43** | **0.930267** | **1.351593** | **6.650348** | **7.135167** |
| 50 | 0.881125 | 1.299236 | 6.677635 | 7.164376 |

![Training and validation Smooth L1 loss and MAE over 50 epochs](mobileagenet-p0-curves.png)

The fixed rule chose the earliest epoch with minimum unrounded validation image MAE. Training error continued falling while validation improved only slightly late in the run. Epoch 43 beat epoch 36 by 0.000836 years and the final epoch by 0.029210 years. The large train–validation gap suggests overfitting. These small differences do not establish that one epoch generalizes better across seeds.

- **Selected file** `out/mobileage-p0-01/job-02/common/mobileagenet.pt` (13,143,563 bytes, 12.53 MiB). The state dictionary contains model parameters and buffers only.
- **SHA-256** `959d2f75618273257f4c36eb79a929cb15173e972b7058785e46bcab45db049c`. The worker, login host, local result verifier and PowerShell file hash agreed.
- **Initialization check** Two fresh, independently allocated models restored all 314 finite state entries with exact equality and distinct storage. Six [focused tests](../../test/test_mobileage_p0.py) passed, covering data isolation, metric weighting, selection, independent restoration, package isolation and submission routing.
- **CVL Job** `p0-train-20261222104951-a600a6` completed all 50 epochs (178 training batches and 27 validation batches each, 8,900 optimizer updates). The sum of measured training and validation intervals was 1,053.54 seconds (17 min 34 s), excluding staging, serialization, checkpoint transfers and final replay. Peak allocated GPU memory was 2,968,410,624 bytes (2.76 GiB), with 3,678,404,608 bytes reserved (3.43 GiB). Private records are under `~/age-thesis/jobs/p0-train-20261222104951-a600a6/` on the login host.

## Protocol and scope

P0 creates a shared single-image starting point for the [matched experiment](longitudinal-training-protocol.md). Only the reviewed training and validation photographs were staged. No held-out inputs, pair sampling or pairwise labels entered training, validation or selection. No model conversion or device benchmark was performed.

- The archived training/validation table contains **11,354 training images from 397 identities** and **1,666 validation images from 57 identities** after L2 exclusions. The runner verified the table and JPEG inventory by SHA-256, parsed original filenames, compared integer ages and rejected other folds, repeated numeric IDs and subject overlap.
- The [unchanged model](../../ab/nn/nn/MobileAgeNet.py) uses MobileNetV3-Large, global average pooling, a 960 → 256 → 64 → 1 head, Hardswish, dropout 0.2 and 0.1, and a sigmoid scaled to 0–116 years. The [runner](../../ab/nn/util/mobileage_p0.py) creates the model with the constructor's automatic download disabled, then strictly loads all verified [ImageNet-1K V2 feature weights](https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth). The regression head starts from the repository's seeded initialization. The configuration field `pretrained=0` disables the constructor's network fallback. The actual feature initialization is pinned by `pretrained_sha256`.
- Both partitions use [AgeImages](../../ab/nn/loader/agemanifest.py) and the [AgeDB transform](../../ab/nn/loader/agedb.py). Decode to PIL RGB, resize directly to 224 × 224 using bicubic interpolation, scale to float32 in [0, 1], then normalize by ImageNet means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). No stochastic augmentation, crop or alignment change. Only training order is shuffled.
- The L2 document specifies shared data, architecture, bounds, preprocessing and validation selection. The separate ten-epoch budget applies to later experiments. For unspecified P0 settings this run fixed 50 epochs using the model default, batch size 64, head learning rate 0.001, dropout 0.2 and seed 20261208 before submission. No hyperparameter search or early stopping. The model's existing `learn()` performs every update.
- Epochs 1–5 trained the 262,529 head parameters only, with feature batch normalization frozen. AdamW used weight decay 0.0001 and a five-epoch cosine schedule toward 0.0001. Epochs 6–50 trained all 3,234,481 parameters with a fresh AdamW optimizer, starting at 0.0001 for the encoder and 0.001 for the head, decay 0.00005 and cosine annealing toward 0.00001. Both stages use betas (0.9, 0.999), epsilon 1e-8, gradient norm clipping at 2 and Smooth L1 with β = 1 year.
- For every image with error magnitude `e`, Smooth L1 is `0.5 e²` below one year and `e − 0.5` otherwise. MAE averages `e` in years. A loss hook collects online training metrics before each update. Validation uses evaluation mode with gradients disabled after each epoch. Both reductions weight each image equally, including the final batches of 26 training images and two validation images. Training and validation MAE are measured in different model modes.

## Execution and provenance

The corrected Job used the CVL Kubernetes personal namespace and private login-home storage. The researcher had confirmed internal single-site JMU research use of the [pinned AgeDB copy](https://huggingface.co/datasets/marcelohaps/agedb/tree/b7bc0fa52ece28e00631341b00d3f6001f1b8872). No new face download was required. The [training transport](../../k8s/cvl/rapl_train.sh) verified the existing B3.2 input archive and streamed only its reviewed JPEGs into the P0 worker. No RAPL model weights entered P0.

The first submission failed before training because the installed LEMUR package took precedence over the sparse Python package. Its import initialized a temporary database inside the failed Pod. The existing project database was untouched. The [corrected package](../../k8s/cvl/mobileage_pack.py) supplies empty package markers. A worker import check confirmed the correct source path before staging images. Both submissions have separate records. Only the corrected run produced metrics.

| Verified input | SHA-256 |
| --- | --- |
| ImageNet V2 | `5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997` |
| Reviewed table | `88e9ba9feee0a82ff2d101dfeb1f18b2b63083361efa4d0f56809c85e00737b3` |
| Reviewed JPEG inventory | `dc3d6f1ba93b9c85503cfca066dd25425af728bbb05f3235a0d0747c90fb0216` |
| MobileAgeNet source (LF) | `3f18a998b242fddfd390234f7102bfa44a7bea36bf0157e3b8b49f178da41c33` |
| P0 training source (LF) | `cf4fb927b63a7f8f804c25afd51afd42cd0ab707ddd28d06e29f95bcb6855584` |
| Submitted P0 package | `b58f989ad598a817fe12d736310d57cf47f0c583c87cc3e1910a8b86a1c3ee9a` |

The container was `abrainone/ai-linux@sha256:ceb872d267db2571b2d2e8c2704583f1c45872f4955de3490897a142f631e973`. Kubernetes requested one GPU, four CPU cores, 12 GiB RAM and 17 GiB ephemeral storage. Limits were one GPU, six CPU cores, 16 GiB RAM and 22 GiB ephemeral storage. Shared memory was 1 GiB. The allocated device was a GeForce RTX 3090 with 24,576 MiB and driver 580.82.07. Python 3.13.5, torch 2.7.1, torchvision 0.22.1, CUDA 12.6, cuDNN 90501, NumPy 2.2.5 and Pillow 11.3.0 were recorded on the worker.

The job used FP32, deterministic PyTorch algorithms and deterministic cuDNN with benchmarking and TF32 disabled. The cuBLAS workspace setting was `:4096:8`. Python, NumPy, torch and the training loader used seed 20261208. The validation loader used seed 20261209 with fixed order. Each loader had four persistent workers. A single training run cannot quantify between-seed variability. Exact validation replay checks the saved state within the measured environment. It does not establish bitwise equality across independent retraining runs or different GPU and library versions.

## Reproduction and reuse

From the repository root in PowerShell, use the existing Conda environment. The following requires the reviewed training/validation table and the pinned image archive in the personal CVL storage used for B3.2. The package builder checks both the table and ImageNet weights. The cluster launcher checks the original archive digest and sends only the images to the worker. Use an unused run folder. The submission command starts a new GPU Job.

```powershell
$py = (Resolve-Path '../.conda-env/python.exe').Path
$run = 'out/mobileage-p0-replay'
$job = "$run/job-01"
$env:PYTHONHASHSEED = '20261208'
$env:OMP_NUM_THREADS = '4'
New-Item -ItemType Directory -Path $run -ErrorAction Stop
curl.exe --fail --location --proto '=https' --output "$run/mobilenet_v3_large-5c1a4163.pth" https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth
if ($LASTEXITCODE) { throw 'Weight download failed' }
& $py -B -m unittest discover -s test -p 'test_mobileage_p0.py' -v
if ($LASTEXITCODE) { throw 'P0 tests failed' }
& $py -B -m k8s.cvl.mobileage_pack $run out/b32-rapl-01/inputs/datalists/agedb.csv "$run/p0.tgz"
if ($LASTEXITCODE) { throw 'Packaging failed' }
$sha = (Get-FileHash "$run/p0.tgz" -Algorithm SHA256).Hash.ToLowerInvariant()
& $py -B -u k8s/cvl/rapl_submit.py --mobileage-p0 "$env:CVL_USER@$env:CVL_HOST" "$run/p0.tgz" $sha $job
if ($LASTEXITCODE) { throw 'Inspect private CVL logs before continuing' }
$env:MPLCONFIGDIR = "$job/matplotlib"
& $py -B -m ab.nn.util.mobileage_p0_result $job
```

The [result verifier](../../ab/nn/util/mobileage_p0_result.py) checks complete epoch coverage, source and initialization hashes, the frozen run configuration, trainable parameter counts, finite metrics, minimum validation MAE, replay and checkpoint SHA-256. It saves the selected state dictionary with `SHA256SUMS`, `config.json`, `history.json`, `selected.json` and `curves.png` under `common/`. The login host retains every improvement and a rolling optimizer snapshot. Future experiments must load the same **selected** model state with the P0 output bounds. Neither the final optimizer state nor the final epoch automatically defines the common checkpoint.

```python
from ab.nn.util.mobileage_p0 import load_common

path = "out/mobileage-p0-01/job-02/common/mobileagenet.pt"
expected = "959d2f75618273257f4c36eb79a929cb15173e972b7058785e46bcab45db049c"
first = load_common(path, expected)
second = load_common(path, expected)
```

The helper creates fresh model instances in evaluation mode and restores every state entry, including batch-normalization buffers. Both downstream optimizers and any subsequent training are outside P0.
