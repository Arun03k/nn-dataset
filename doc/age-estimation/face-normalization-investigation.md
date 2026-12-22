# Face normalization before P1

**Keep the completed P0 checkpoint and its input pipeline for the first matched comparison.** If we investigate preprocessing first, prioritize a validation-only check of facial geometry. The audit below found unequal stretching between photographs of the same person. Its effect on age predictions remains unknown.

## What the supervision discussion established

**Explicit goal.** Photographs taken at the same time should give similar ages despite changes in pose, lighting or expression. Across years, predictions should follow elapsed time. The method should handle uncontrolled capture. Both image correction (including frontalization or relighting) and learning age features insensitive to those conditions were left open.

**Concrete mobile suggestion.** Align and crop with MediaPipe, apply OpenCV gray-world white balance and gamma correction, predict each frame independently, then take the median of the age estimates. Combining pixels or reconstructing a face from disparate photographs risks obscuring skin texture or inventing detail. A short burst of the same scene is a different case. The suggestion combines components and leaves the exact transform unspecified.

**Our interpretation.** Aggregate only within an independently known capture session. Pooling the two longitudinal endpoints would erase the very difference we want to measure. AgeDB integer labels cannot identify bursts. Never use ground-truth age to group inputs for prediction. Defer aggregation on this dataset.

## What P0 actually sees

[Preparation](../../ab/nn/util/agedb_prepare.py) copies the supplied JPEG bytes. The [audit](agedb-data-audit.md) does not establish a uniform upstream landmark template. The [P0 runner](../../ab/nn/util/mobileage_p0.py) explicitly uses [AgeImages](../../ab/nn/loader/agemanifest.py) with [mobileage_eval](../../ab/nn/loader/agedb.py) for **both** partitions. Only training order is shuffled.

1. Decode with Pillow and convert to RGB. Resize the entire rectangle directly to 224 × 224 with bicubic interpolation. No additional face detection, landmark alignment, crop, padding, EXIF rotation or random augmentation occurs.
2. Convert to float32, divide by 255, then subtract RGB means (0.485, 0.456, 0.406) and divide by (0.229, 0.224, 0.225) channel by channel. The resulting batch is N × 3 × 224 × 224. These constants leave differences in illumination, cast, expression and pose between photographs.
3. [MobileAgeNet](../../ab/nn/nn/MobileAgeNet.py) uses a MobileNetV3-Large backbone and a bounded 0–116 year regression head. P0 strictly loads verified ImageNet-1K V2 feature weights. The [Torchvision 0.22 V2 inference preset](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.mobilenet_v3_large.html) shares the channel statistics but resizes the short edge to 232 with bilinear interpolation and center-crops to 224. Substituting that preset would change the inputs used to fit P0.

### Measured geometry after L2 exclusions

The reviewed table, combined JPEG inventory and checkpoint SHA-256 values matched the [P0 record](mobileagenet-p0.md). I read dimensions from the training and validation JPEG headers only. For width W and height H, the horizontal and vertical scale factors are 224/W and 224/H.

| Partition | Images / identities | Non-square | Larger scale > 1.05 × smaller | Short edge < 224 |
| --- | ---: | ---: | ---: | ---: |
| Training | 11,354 / 397 | 5,517 | 1,357 | 6,222 |
| Validation | 1,666 / 57 | 852 | 213 | 948 |

For each unordered validation pair, compare the two width-to-height ratios by dividing the larger by the smaller. **5,608 of 25,744 different-age pairs (21.8%) across 51 identities exceeded 1.05**, as did 50 of 255 equal-label pairs. This measures a difference in the applied stretch. It cannot establish how the original face was framed or how much the prediction changed. Enlarging small images cannot recover missing fine detail.

## Evidence and trade-offs

In an AgeDB experiment with an IMDB-WIKI-pretrained ResNet-50, crop alone yielded 5.93 years MAE, rotation 5.92 and rotation with translation and scaling 5.84. Facial coverage also mattered. These are single-image results under another protocol. They motivate a controlled comparison here. [Paplhám and Franc, CVPR 2024, Tables 1–2](https://openaccess.thecvf.com/content/CVPR2024/papers/Paplham_A_Call_to_Reflect_on_Evaluation_Practices_for_Age_Estimation_CVPR_2024_paper.pdf)

Facial proportions and wrinkles both carry age information in earlier age-group research. [Kwon and da Vitoria Lobo, 1999](https://www.sciencedirect.com/science/article/pii/S107731429790549X)

| Candidate | Potential benefit | Risk and cost |
| --- | --- | --- |
| Uniform resize and padding | Preserves the supplied rectangle's proportions with one resize. Cheap geometry control. | Borders may encode source differences. Face scale and roll still vary. |
| Landmark alignment | Use eye centers for a single rotation, translation and uniform scale into a fixed crop. Preserves relative proportions within the visible plane. | Detection adds a model and latency. Landmark errors, resampling and tight crops can lose forehead, chin or fine lines. Yaw, pitch and expression remain. |
| Gray-world white balance | Estimate global channel gains from eligible pixels to reduce color casts. Linear work in pixel count. | A skin-dominated crop need not average to gray. Gains may suppress pigmentation cues or vary with the background. |
| Gamma correction | For intensity x in [0,1], x^γ with 0 < γ < 1 lifts shadows. A lookup table is inexpensive. | Can amplify noise and compress highlight texture. A global curve cannot undo directional shadows. |
| Median of frame estimates | Reduces sensitivity to isolated bad frames without blending skin details. | Requires multiple passes per session and cannot correct shared bias. |

The original mobile mesh had 468 vertices. The current Face Landmarker provides 478 landmarks. The alignment rule above is our proposed use of those points. [Kartynnik et al., 2019](https://arxiv.org/abs/1907.06724) · [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)

For color constancy, see [Buchsbaum, 1980](https://www.sciencedirect.com/science/article/pii/0016003280900587). OpenCV specifies [saturation filtering for gray-world gains](https://docs.opencv.org/4.x/d7/d71/classcv_1_1xphoto_1_1GrayworldWB.html) and the [gamma convention](https://docs.opencv.org/4.9.0/d3/dc1/tutorial_basic_linear_transform.html). No mobile cost or longitudinal benefit has been measured here.

## Proposed validation experiment — pending review

1. **Freeze the design first.** Use training images only to specify landmark version, eye targets, margins retaining forehead and chin, padding and failure criteria. Resample once from the source. Fall back to P0 on ambiguous or missing faces, count failures and keep every row.
2. **Screen geometry.** Run the unchanged epoch-43 checkpoint in evaluation mode on the same 1,666 validation images with original P0, uniform resize plus padding, and landmark alignment. Keep RGB normalization fixed. Cache one prediction per image per condition. This tests sensitivity to distribution shift. A later color check could add white balance alone, then gamma, fixing region, saturation threshold, color space and exponent before validation.
3. **Score both objectives.** For subtraction, gap error equals query age error minus anchor age error. Shared bias can cancel. A constant predictor also appears perfectly stable at equal ages. Follow [L2](longitudinal-training-protocol.md) using identity-macro signed-gap MAE as primary, averaging absolute errors over directions once per pair. Report pooled MAE, inversions, non-increases and magnitude bias by 1–4, 5–9, 10–19 and 20+ years. Check image MAE against **7.135167 years** and report mean absolute prediction spread on the 255 equal-label pairs from 40 identities as a proxy for repeatability.
4. **Compare within identities.** Report candidate-minus-P0 differences with paired 95% percentile intervals from 10,000 subject resamples using PCG64 seed 20261208. Treat reused validation data and one seed as exploratory. Prefer lower macro gap MAE without worse absolute MAE or increased gap compression. Retain P0 if inconclusive.
5. **If adopting a change**, train a separate common checkpoint from the same ImageNet initialization on the reviewed training partition. Repeat P0's seed, batch size 64, 50 epochs and earliest minimum validation image MAE rule. Preserve the original. Give A and B independent copies of the same selected weights and identical preprocessing for both endpoints. Keep the held-out split sealed.

## Questions for supervision

- Is the first priority a reproducible alignment baseline or a demonstration of learned illumination and expression invariance?
- Is there a specific landmark template, white-balance region or gamma rule to reproduce?
- Should a gain in longitudinal accuracy ever justify worse absolute MAE, and by how much? Is separate same-session data available for the median experiment?
