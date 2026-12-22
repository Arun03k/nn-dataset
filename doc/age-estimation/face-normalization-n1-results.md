# N1 · Facial normalization on frozen MobileAgeNet

**Keep direct resize as the reference.** No candidate reduced the primary identity-macro age-gap MAE. For a future matched retraining experiment, compare **D (original P0)** with **P (aspect-preserving padding only)**. This isolates geometry, preserves facial proportions and avoids an extra detector. P had the lowest image MAE and pooled gap MAE, but its estimated gains are small relative to uncertainty. No retraining was performed.

## Ranked validation results

All 12 arms used the same 1,666 reviewed images from 57 identities, 25,744 different-age pairs and 255 equal-label pairs from 40 identities. D = direct, P = padded, A = aligned. W adds gray-world white balance, G adds gamma, WG applies both. Rows are ordered by macro gap MAE. Errors and bias are in years. Image metrics weight images equally. Bias and inversion rates here use identity means. **Strict inversions and non-increases coincide in every arm and bin** because there were no exact predicted ties on different-age pairs.

| Arm | Image MAE | RMSE | Gap macro | Gap pooled | Bias | Inv % | 1–4 inv % | Equal macro | Equal pooled | Balance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | 7.1359 | 9.1641 | 8.8387 | 8.9310 | -4.4310 | 19.83 | 42.65 | 7.6123 | 7.4574 | 5.4 |
| P | 7.1130 | 9.1194 | 8.8524 | 8.9088 | -4.3725 | 19.84 | 43.10 | 7.5478 | 7.3937 | 4.0 |
| PG | 7.1271 | 9.1408 | 8.8544 | 8.9230 | -4.3765 | 19.75 | 42.51 | 7.5131 | 7.3764 | 3.4 |
| DG | 7.1633 | 9.1884 | 8.8549 | 8.9531 | -4.4302 | 19.79 | 42.11 | 7.5472 | 7.4284 | 3.4 |
| DW | 7.2045 | 9.2489 | 8.9227 | 9.0030 | -4.5015 | 19.93 | 42.08 | 7.5557 | 7.3897 | 4.8 |
| PW | 7.2109 | 9.2453 | 8.9229 | 9.0057 | -4.4815 | 19.98 | 42.94 | 7.4000 | 7.1873 | 5.6 |
| PWG | 7.2277 | 9.2677 | 8.9565 | 9.0352 | -4.4853 | 20.00 | 43.13 | 7.5035 | 7.2781 | 7.0 |
| DWG | 7.2384 | 9.2902 | 8.9699 | 9.0591 | -4.5177 | 19.95 | 42.18 | 7.5809 | 7.4120 | 7.2 |
| A | 7.2205 | 9.2367 | 9.0376 | 9.1153 | -4.6180 | 20.21 | 42.55 | 7.5561 | 7.4777 | 8.0 |
| AG | 7.2782 | 9.2983 | 9.0921 | 9.1872 | -4.6601 | 20.32 | 42.45 | 7.7278 | 7.5701 | 9.4 |
| AW | 7.4035 | 9.4121 | 9.2532 | 9.2626 | -4.7264 | 20.44 | 42.18 | 7.5890 | 7.5053 | 9.2 |
| AWG | 7.4420 | 9.4802 | 9.3323 | 9.3262 | -4.7522 | 20.63 | 42.44 | 7.8636 | 7.6572 | 10.6 |

- **Primary result.** D achieved 8.8387 years. P increased macro error by 0.0137 years while reducing pooled error by 0.0222 years (95% interval −0.1015 to +0.0626). People with more pairs receive greater weight in the pooled estimate.
- **Single-image accuracy.** P gave 7.1130 years MAE and 9.1194 RMSE. The image MAE difference from D was −0.0228 years.
- **Short intervals.** DW had the lowest 1–4 year inversion rate, 42.08% macro and 42.86% pooled. The macro change was −0.57 percentage points (−1.43 to +0.30). Ordering remains unreliable for small gaps.
- **Equal labels.** PW minimized absolute prediction difference at 7.4000 years macro and 7.1873 pooled. Its macro change was −0.2123 (−0.8231 to +0.4015). Integer ages cannot identify same-session captures. Reduced spread can also come from a compressed prediction range.
- **Balance.** DG and PG tied at mean rank 3.4. The descriptive score averages ascending ranks of macro gap MAE, image MAE, short-gap macro inversion, equal-label macro spread and absolute macro gap bias, weighting them equally. PG also had the lowest all-gap macro inversion rate. Ranks ignore effect sizes and sampling uncertainty. Neither gamma variant improved the primary endpoint over D, and PG added a second change without beating P on either MAE.

## Paired differences and cost

![Paired differences from original direct preprocessing](n1-effects.png)

Changes are candidate minus D. Negative MAE differences favor the candidate. Times are measured component sums for all 1,666 images per arm. Pipeline includes the forward column. Source decode, gains and geometry were reused within batches and charged to each arm that needed them. Forward includes transfers and synchronization. These are approximate single-pass costs under varying local load. Do not sum across rows or interpret as mobile latency.

| Arm | Δ macro gap MAE [95% CI] | Δ image MAE [95% CI] | Pipeline s | Forward s |
| --- | ---: | ---: | ---: | ---: |
| D | Reference | Reference | 12.12 | 1.72 |
| P | +0.0137 [-0.0895, +0.1303] | -0.0228 [-0.0863, +0.0469] | 12.38 | 2.12 |
| PG | +0.0157 [-0.0886, +0.1324] | -0.0087 [-0.0750, +0.0676] | 13.62 | 2.14 |
| DG | +0.0162 [-0.0322, +0.0657] | +0.0274 [-0.0057, +0.0638] | 12.49 | 2.11 |
| DW | +0.0840 [-0.0369, +0.2038] | +0.0687 [-0.0349, +0.1757] | 30.90 | 2.07 |
| PW | +0.0842 [-0.0726, +0.2427] | +0.0750 [-0.0448, +0.1996] | 31.95 | 2.12 |
| PWG | +0.1177 [-0.0391, +0.2797] | +0.0918 [-0.0414, +0.2307] | 32.09 | 2.13 |
| DWG | +0.1312 [-0.0024, +0.2635] | +0.1025 [-0.0179, +0.2250] | 30.94 | 2.11 |
| A | +0.1988 [-0.0645, +0.4641] | +0.0847 [-0.1916, +0.3484] | 79.63 | 5.65 |
| AG | +0.2533 [-0.0279, +0.5369] | +0.1423 [-0.1418, +0.4173] | 77.19 | 2.06 |
| AW | +0.4145 [+0.1087, +0.7338] | +0.2676 [-0.0712, +0.5910] | 96.10 | 2.56 |
| AWG | +0.4936 [+0.1864, +0.8221] | +0.3061 [-0.0437, +0.6425] | 95.58 | 1.96 |

The successful GPU run took 190.24 s including checks, warm-up, data processing and prediction export, excluding separate scoring. Peak allocated PyTorch GPU memory was 534.77 MiB. MediaPipe ran on the CPU. Alignment and resampling took 67.55 s across validation, shared by four arms. The reference NumPy gain calculation took 18.37 s. No speed optimization was attempted.

## Gap intervals and compression

Cells show macro gap MAE in years / macro strict inversion rate. Counts for 1–4, 5–9, 10–19 and 20+ are respectively 4,683/57, 4,976/57, 7,269/56 and 8,816/54 pairs/identities.

| Arm | 1–4 | 5–9 | 10–19 | 20+ |
| --- | ---: | ---: | ---: | ---: |
| D | 7.0974 / 42.65% | 7.3220 / 29.79% | 8.4259 / 14.93% | 11.1731 / 4.47% |
| P | 7.1027 / 43.10% | 7.3729 / 29.75% | 8.4061 / 14.96% | 11.0099 / 4.29% |
| PG | 7.0808 / 42.51% | 7.3784 / 29.53% | 8.4271 / 15.27% | 10.9912 / 4.26% |
| DG | 7.0903 / 42.11% | 7.3535 / 29.89% | 8.4476 / 14.91% | 11.1609 / 4.55% |
| DW | 7.1221 / 42.08% | 7.3417 / 29.75% | 8.4481 / 15.22% | 11.2787 / 4.62% |
| PW | 7.0965 / 42.94% | 7.3662 / 29.45% | 8.4226 / 15.20% | 11.1930 / 4.56% |
| PWG | 7.1311 / 43.13% | 7.4053 / 29.04% | 8.4672 / 15.18% | 11.1842 / 4.47% |
| DWG | 7.1602 / 42.18% | 7.3898 / 29.60% | 8.5007 / 15.11% | 11.3116 / 4.55% |
| A | 7.2698 / 42.55% | 7.4823 / 29.97% | 8.4152 / 15.79% | 11.4639 / 3.79% |
| AG | 7.2979 / 42.45% | 7.5288 / 30.33% | 8.4609 / 15.50% | 11.4804 / 3.96% |
| AW | 7.4169 / 42.18% | 7.5616 / 29.87% | 8.5629 / 16.24% | 11.7615 / 4.28% |
| AWG | 7.4957 / 42.44% | 7.6292 / 30.02% | 8.6409 / 16.32% | 11.7644 / 4.35% |

![Identity-macro signed bias by gap interval](n1-gaps.png)

D underestimated gaps on average by 0.61, 2.09, 3.81 and 8.86 years across the four intervals. Every arm showed negative bias in each interval. For 20+ years, P's bias was −8.77 years and AWG's was −9.46. Large gaps can be ordered correctly while their magnitude is substantially underestimated. AWG worsened overall macro bias relative to D by −0.3211 years (−0.6040 to −0.0266).

### Interactions and checks on geometry

WG had higher macro gap MAE than either W or G alone within each geometry. The interaction `WG − W − G + plain` was +0.0310 years for D (−0.0142 to +0.0756), +0.0315 for P (−0.0193 to +0.0801) and +0.0247 for A (−0.0228 to +0.0734). There is no clear evidence of a beneficial interaction. Adding WG to A increased macro error by 0.1636 years more than adding WG to D (+0.0303 to +0.3032). AWG was the weakest arm on both MAEs. This compares the whole alignment procedure, including resampling, borders and fallback.

**Exploratory subgroup.** On 5,608 pairs from 51 identities whose larger source width/height ratio exceeded the smaller by over 5%, P minus D was −0.124 years macro (−0.497 to +0.233) and +0.068 pooled (−0.191 to +0.328). On the remaining 20,136 pairs it was −0.003 macro (−0.082 to +0.079). A geometry-specific benefit remains uncertain. All 814 square photographs produced identical D and P predictions.

**Coverage.** A aligned 1,547 images (92.86%), reducing target eye span on 47. Median accepted padding was 10.84%. The remaining 119 used direct resize, comprising 11 missing detections, four multiple detections, 32 pose or scale rejections and 72 excessive-padding cases. No row was lost. All fallback predictions matched the corresponding direct lighting arm. W found usable pixels on every image and reached a gain bound on 944. The frequent cap and visible color shifts warrant caution about the gray-world assumption on face-dominated images.

### Scoring and uncertainty

The [scorer](../../ab/nn/util/face_n1_score.py) checks complete path coverage and every within-person edge against the reviewed labels and frozen validation pair file (SHA-256 `408c93ab61cc1d7e60d5894fe404f68cda5ab8afaec20077b9a62f5dd301b38e`). It subtracts unrounded independent ages, query minus anchor. For true signed gap δ and prediction p, absolute error is |p − δ|, chronological bias is sign(δ)(p − δ), and inversion and non-increase use sign(δ)p < 0 and ≤ 0 respectively. Reversing subtraction negates both gaps, leaving these statistics unchanged. Each unordered pair counts once. Equal labels use |p| separately.

Pooled metrics average over observations. Macro metrics average the within-person metrics of contributing identities. For each endpoint, 10,000 paired subject bootstrap samples used PCG64 seed 20261208 and the same subject multiplicities across arms. Each selected person contributes all their observations. We recomputed pooled ratios and RMSE in each draw. Intervals are the 2.5th and 97.5th percentiles of paired differences. [All 552 aggregate metric rows and differences](n1-metrics.csv) and [factor contrasts](n1-interactions.csv) include both weightings and all bins. Rates there are fractions.

**Limits.** Validation also selected the original checkpoint. Twelve configurations, correlated outcomes and subgroup comparisons increase selection risk. Intervals are pointwise, without multiplicity adjustment, and omit training-seed variability. The frozen model learned D. This screen measures sensitivity to changing inputs at inference. It cannot establish performance after matched training, prove that landmark alignment always hurts, or measure generalization on unseen test subjects.

If approved later, repeat the fixed P0 schedule for D and P with matched initializations and seeds, selecting each common checkpoint by earliest minimum validation image MAE. Evaluate the predeclared macro gap endpoint alongside image error and compression. Preserve the completed checkpoint. Any later A/B learning comparison must share the same selected transform and weights in both arms.

## Protocol and input checks

[Investigation](face-normalization-investigation.md) · [Common checkpoint](mobileagenet-p0.md) · [L2 protocol](longitudinal-training-protocol.md)

The [runner](../../ab/nn/util/face_n1.py) verified the reviewed train/validation table and JPEG inventory using P0's loader. It loaded epoch 43, SHA-256 `959d2f75618273257f4c36eb79a929cb15173e972b7058785e46bcab45db049c`. All 3,234,481 parameters were frozen. Evaluation mode disabled dropout and batch-normalization updates. All state entries matched their pre-inference copies at the end. No test manifest, test image, training step or pairwise readout entered N1.

**Replay qualification.** CVL measured 7.135166519 years. Two Windows control-only passes stopped at the initial 0.0001-year tolerance. Pillow 13.0.0 gave 7.136547990. Matching P0's Pillow 11.3.0 gave 7.135861279. The original CPU validation function gave 7.135861733, with a maximum CPU–GPU prediction difference of 0.000077 years. Before evaluating candidates we allowed a local replay within 0.001 years of CVL **only if** its full unrounded predictions matched the earlier local GPU CSV byte for byte. They did. The local control differs from CVL by +0.000695 years. The residual cause is unresolved across systems, builds and hardware. All differences below use the matched local control.

### Fixed preprocessing

The [training review](../../ab/nn/util/face_n1_review.py) took the first 160 reviewed training photos ordered by SHA-256 of the filename's numeric prefix as text. No age or model prediction informed the transforms. In the initial sample 159 returned one mesh. Median eye distance was 24.7% of the longer side, and median eye height 42.5% from the top. The 95th percentile chin-side extent was 2.31 eye distances. Median unconstrained RGB gains were 0.912, 1.011 and 1.069. Median channel-averaged brightness was 0.447. These motivated the rounded targets, limited gains and mild shadow lift. All choices were fixed before the first validation replay.

The [transform module](../../ab/nn/transform/face_n1.py) decodes to Pillow RGB and uses 224 × 224 outputs. D, P and A denote the following geometries.

- **D · Direct.** P0 bicubic resize of the entire rectangle. The control calls P0's dataset transform directly.
- **P · Pad.** Multiply both dimensions by `224 / max(W,H)`, round to nearest integer (minimum one pixel), resize bicubically and center. Extra odd pixels go right or bottom. Fill RGB (124,116,104), close to the ImageNet mean.
- **A · Align.** Use the [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) in independent IMAGE mode, up to two faces, minimum detection and presence 0.5. Average landmarks (33,133) and (362,263) separately in pixel coordinates. Translate their midpoint to (0.50,0.42) of the output and rotate the eye line to horizontal. In the rotated frame divide coordinates relative to the midpoint by eye distance. Choose the largest eye span fraction up to 0.24 keeping all 478 transformed points within [0.03,0.97] on both axes. Apply the inverse sampling map once with Pillow bicubic interpolation, using the same fill. No nonuniform scaling, frontalization or synthesis.
- **Fallback.** Use D with the assigned lighting if missing, multiple or invalid meshes, eye distance outside 16–35% of the longer side, absolute roll above 30°, required target span below 18%, or more than 30% of output pixels outside source support. A nearest-neighbor transformed support mask identifies padding. The initial 40% cap allowed visibly smaller faces with 37–40% padding. Tightening it to 30% on training examples left 150/160 accepted. No image was discarded.

Lighting is applied to valid output pixels only. Estimates are independent per source image and identical across geometries. W follows the [OpenCV saturation-screened gray-world definition](https://docs.opencv.org/4.x/d7/d71/classcv_1_1xphoto_1_1GrayworldWB.html) with explicitly bounded custom gains. For each original RGB pixel let M and m be its maximum and minimum. Keep M > 0 and (M − m)/M ≤ 0.90. For channel means μ over those pixels use `g_c = clip(mean(μ)/μ_c, 0.90, 1.10)`, or unity for an empty selection. G uses the [power-law gamma convention](https://docs.opencv.org/4.9.0/d3/dc1/tutorial_basic_linear_transform.html). For each channel x in [0,1] compute `round(255 × min(1, g_c × x)^γ)`. No W means unity gain, no G means γ = 1, G means γ = 0.90. WG applies both in that order with one final rounding. Restore padding, divide by 255 as float32 and standardize RGB by means (0.485,0.456,0.406) and standard deviations (0.229,0.224,0.225) in every arm.

### Visual review and information preservation

The private training grid contains eight rows including the most rectangular accepted example, maximum accepted padding and one case per rejection reason. Columns show the source at display scale, D, P, A, AW, AG and AWG. In the rectangular portrait, D visibly widened the face while P retained proportions. In a frontal close-up, forehead lines, eye creases and chin stayed visible after alignment. W cooled the skin visibly. G lifted shadows but could not remove side lighting. At roughly 30% padding a small, soft face occupied fewer pixels. Fine detail already missing stayed missing. Profile, multiple-face and excessive-padding examples fell back to D. These are qualitative checks, with no assurance of wrinkle preservation across the population. The grid and per-photo reasons remain private in `out/`.

## Reproduction and artifacts

Windows 11, NVIDIA GeForce RTX 4060 Laptop GPU, Python 3.12.10, torch 2.14.1+cu126, torchvision 0.29.1+cu126, CUDA 12.6, cuDNN 91002, NumPy 2.5.4, Pillow 11.3.0, MediaPipe 0.10.32 and Matplotlib 3.11.2. The existing OpenCV Python package was 5.1.0.95. The transform uses Pillow and NumPy directly. Deterministic PyTorch FP32 inference, TF32 disabled, seed 20261208, batch 64, fixed order, one warm-up batch. The last batch has two images.

The isolated folder below is outside the Conda package tree. Use it with the existing dependencies. For initial setup only, fetch the [versioned Google model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) and packages into an unused folder. The code checks the asset SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`.

```powershell
$py = '../.conda-env/python.exe'
if (Test-Path out/n1-deps) { throw 'Existing N1 environment. Skip initial setup.' }
& $py -m pip install --target out/n1-deps --only-binary=:all: --no-deps mediapipe==0.10.32 flatbuffers==25.12.19 sounddevice==0.5.5 Pillow==11.3.0
Invoke-WebRequest -UseBasicParsing -Uri 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -OutFile out/n1-deps/face_landmarker.task
```

From the repository root in a fresh PowerShell session with the existing private P0 inputs, use fresh output names on each replay. The hash below pins the prior Windows control. Omit the hash option on a different platform to require the default CVL tolerance. Investigate discrepancies before accepting a new control.

```powershell
$py = '../.conda-env/python.exe'
$env:PYTHONPATH = (Resolve-Path 'out/n1-deps').Path
$env:MPLCONFIGDIR = $env:PYTHONPATH
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '4'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
& $py -B -u -m unittest discover -s test -p 'test_face_n1.py' -v
if ($LASTEXITCODE) { throw 'Tests failed' }
& $py -B -u -m ab.nn.util.face_n1_review --output out/n1-review-03
if ($LASTEXITCODE) { throw 'Training review failed' }
& $py -B -u -m ab.nn.util.face_n1 --output out/n1-03 --local-control-sha256 98854e66f6f1dcc7c6fa9af4c235f441d476cc59bf81086e49324abbdc3ecb59
if ($LASTEXITCODE) { throw 'Validation screen failed' }
& $py -B -u -m ab.nn.util.face_n1_score --run out/n1-03 --output out/n1-03/scores
if ($LASTEXITCODE) { throw 'Scoring failed' }
& $py -B -u -m ab.nn.util.face_n1_plot out/n1-03/scores/metrics.csv out/n1-03/scores
```

The two stopped control runs remain in `out/n1-01` and `out/n1-02`. The final training-only inspection is in `out/n1-review-03`. Each arm has a lossless decimal prediction CSV in `out/n1-03`, alongside private per-image diagnostics, replay checks, configuration and timing. The [plotter](../../ab/nn/util/face_n1_plot.py) reads only aggregate metrics. Re-scoring with the exploratory stretch analysis in `out/n1-03/analysis` produced byte-identical aggregate CSVs. Only aggregate figures and tables accompany this report.

**Checks completed.** Eight [focused tests](../../test/test_face_n1.py) passed. Two detector instances processing the eight training examples in opposite orders returned identical diagnostics and 32 identical RGB outputs. All 504 pairwise point estimates agreed with [age_longitudinal](../../ab/nn/util/age_longitudinal.py) to 1e−10 after chronological orientation. Control, fallback and square-image checks used unrounded predictions. The P0 checkpoint hash remained unchanged.
