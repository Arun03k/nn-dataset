# B2.2 — frozen MobileAgeNet on the AgeDB chronological-age test split

**Measured on 4 December 2026.** The frozen UTKFace-trained MobileAgeNet ONNX scored all **3,299** test images from **113 recorded identities** on the pinned AgeDB community mirror. The image-weighted **MAE was 10.629855 years**, median absolute error **8.349617 years**, and RMSE **13.879218 years**. The historical UTKFace best validation MAE was 4.7452 years on its own split. [Checkpoint and historical results](mobileagenet-b2-1.md)

## Data access

The live Hub metadata check resolved `main` to the pinned `b7bc0fa52ece28e00631341b00d3f6001f1b8872`. All 16,488 filenames, ages and identity strings matched the frozen manifest, as did the remote file inventory. The mirror labels its license `other` and refers readers to the original terms. iBUG provides a non-commercial research route, specifies restrictions on further distribution, and directs researchers to request the archive password. No inspected source links the mirror to an iBUG redistribution authorization. [Mirror](https://huggingface.co/datasets/marcelohaps/agedb/tree/b7bc0fa52ece28e00631341b00d3f6001f1b8872) · [iBUG terms and contact](https://ibug.doc.ic.ac.uk/resources/agedb/)

On 30 November 2026 the project requested access from iBUG through JMU. On 4 December the researcher reported that no reply or supervisor-held authorized copy was available and selected the public mirror for local thesis evaluation. The source record identifies the mirror and records that its redistribution permission is unverified.

## Metadata review and output range

The authors' paper reports 568 subjects for 16,488 images. The mirror and the frozen thesis manifest agree on the image count and yield 567 name IDs. An authoritative mapping would be needed to identify the cause. [AgeDB paper, §2](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w33/papers/Moschoglou_AgeDB_The_First_CVPR_2017_paper.pdf)

* The manifest digest remains `ad461ad9c312296a5fde4d6a01f4f44c5f733c1f8c52ab479ac6f487221a5cdb`. It has 567 recorded identity strings and zero shared name IDs across splits. Raw filename person fields also have 567 distinct values. Trimming 69 whitespace-affected filenames leaves the count unchanged. This rules out that normalization step as the explanation for the published count of 568. Authoritative identity mapping remains unresolved.
* Both similar-name candidate pairs lie entirely in training. In each of the five identities with varying filename gender codes, both codes have identical age-frequency distributions. Three of the five are in training, one in validation and one in test. This is a reason to compare the actual image bytes and decoded pixels; it does not establish duplicated images or the subjects' identities. No rows were removed or reassigned.
* The 3,299 test labels span **5–95 years** across 113 recorded IDs, including **593** images aged 65 or older and **three** aged exactly 95. All nine full-dataset labels above 95 are in training. Consequently, the model's 1–95-year output bounds impose **zero unavoidable absolute error from out-of-range targets on this split**. Older-subject underestimation can still occur within range. The runner reports MAE and signed prediction-minus-label bias for ages 65+ and separately counts ages above 95.

The metadata-only reports are `out/agedb-hf/b22-access-check-01.json` and `out/agedb-hf/b22-identity-review-01.json`. Equivalence of the mirror crops to the original archive remains unverified. [Preparation and audit procedure](agedb-hf-integration.md)

### Held-out chronological-age results

The Phase 0 scorer groups images by ground-truth age. Each image contributes to one row. An identity photographed at several ages can appear in more than one group.

| Age in years | Images | Identities | MAE (years) | Median absolute error (years) | RMSE (years) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–12 | 13 | 11 | 14.48 | 15.16 | 16.35 |
| 13–19 | 94 | 40 | 6.87 | 5.84 | 8.79 |
| 20–34 | 811 | 103 | 7.50 | 5.52 | 10.27 |
| 35–49 | 997 | 109 | 10.86 | 9.55 | 13.19 |
| 50–64 | 791 | 104 | 11.34 | 9.33 | 14.47 |
| 65 and older | 593 | 77 | 14.09 | 10.99 | 18.38 |
| **All ages** | 3,299 | 113 | 10.63 | 8.35 | 13.88 |

The smallest group contains 13 images. Across all ages, 220 predictions were within one year (6.67%), 651 within three (19.73%) and 1,063 within five (32.22%), inclusive. Average signed error (prediction minus label) was −3.13 years overall and −11.18 years for ages 65 and older. All test targets were within the model's output bounds. These data cannot quantify its performance above age 95.

The first scoring loop took 176.45 seconds on a Windows Intel Core Ultra 7 155H using OpenCV DNN 5.1.0, batch size one and one CPU thread after two warm-ups. Synchronous input submission and forward inference took a median 47.42 ms per image (mean 45.36 ms, p95 52.66 ms). The scoring loop also includes JPEG I/O and preprocessing. Both the frozen model and direct 224×224 bicubic/ImageNet preprocessing are described below.

The primary private outputs are `out/b22-mobileage-agedb-mirror-01/predictions.csv` and `summary.json` in the same directory. The CSV independently reproduces the aggregate and age-group errors, tolerance counts and median latency.

A second invocation from a fresh model load reproduced all 3,299 continuous predictions exactly in manifest order. Its scoring loop took 70.94 seconds, with median forward latency 16.23 ms/image. Timings varied between invocations on this workstation. The repeat outputs are in `out/b22-mobileage-agedb-mirror-02/`. The independent per-row and metric checks are recorded in `out/agedb-hf/b22-review-85ecd2b1/metrics-verification.json`.

### Duplicate evidence available before image access

We queried the pinned Hub file tree for LFS SHA-256 identifiers, matched each path to its frozen split, and grouped equal identifiers. All 16,488 paths had an identifier. The server lists 16,331 distinct objects. Across 156 repeated-object groups (313 paths), zero groups crossed split or recorded identity. Of these groups, 132 had different filename gender codes and 16 had conflicting age labels. The subsequent local audit found the same aggregate duplicate counts for both JPEG bytes and decoded RGB pixels. [Pinned mirror](https://huggingface.co/datasets/marcelohaps/agedb/tree/b7bc0fa52ece28e00631341b00d3f6001f1b8872)

The 3,299 test paths represent 3,275 distinct remote objects. One repeated test object has two ages 29 years apart. On these mirror bytes a deterministic predictor must incur at least 29 total absolute-error years across that pair, or 0.00879 years when averaged over the full test split. This is a label-based lower bound. No model predictions entered the calculation. Keep all frozen rows in the primary metric and record the conflict at review. Private group memberships are in `out/agedb-hf/b22-remote-object-review-01.json`.

### Full mirror audit and review, 4 December 2026

The local preparation and an independent repeat audit both decoded all 16,488 JPEGs. Both reported zero missing, invalid or unexpected image files. The SHA-256 inventory computed from all original paths and file digests matched the inventory reconstructed from Hugging Face's pinned LFS tree (`75c75012291a15e80d43cb3803c61129b561af45d4ffdd75390a5a6fec3b1c18`). The CSV digest was `6ab877e4d9d6f464e464b6577f6554c28507818181571e162c42e318ead5013a`.

The local audit found 156 duplicate groups by JPEG bytes and 156 by decoded RGB pixels, with zero groups crossing splits by either measure. The 64-bit difference-hash search at Hamming distance ≤2 flagged 12 cross-split image pairs. Nine linked test and training, two linked validation and training, and one linked test and validation. Side-by-side review found visibly different photographs in all 12 pairs. This search can miss heavily altered copies. The primary metric includes every frozen row and gives repeated photographs the weight of their original row counts. Overlap between the historical UTKFace training subjects and AgeDB subjects remains unknown.

The private audit, candidate review and remote checksum verification are under `out/agedb-hf/b22-review-85ecd2b1/`. The repeat audit file SHA-256 is `0b82adfe23c80b364b2251b75c1d80c24ba1b691062c91897157a142c6618d8b`.

## Executed software check

The runner loaded Git blob `06e54b68d99c6209ec6a7d21d7bb9e0f51aa006d` directly from the sparse repository and verified B2.1 SHA-256 `efc23bce25533e028c88f9dbb90ba76060f3892ae631e7f5dfcbb8746bdb0a08`. It uses the committed AgeDB RGB/direct bicubic 224×224/ImageNet transform and the Phase 0 path-keyed scorer. Predictions remain unrounded. On six generated nonsquare JPEG queries, two independent model loads produced identical per-image predictions. On the first run, median forward latency was **15.96 ms** (mean 15.65 ms, p95 17.10 ms). This measures the Windows CPU/OpenCV software fixture, batch one, one OpenCV thread, two warm-ups. It times synchronous setInput and forward, excluding JPEG decoding and preprocessing. The six-image scoring loop including loading and preprocessing took 0.121 seconds. These timings do not establish AgeDB or on-device performance. The fixture summary and CSV are under `out/b22-mobileage-synthetic-01/`.

The end-to-end fixture audited four generated JPEGs and scored only the two assigned to test. The test read the exported CSV and independently recalculated MAE, RMSE, median absolute error, older-group MAE and median forward latency. It also checked the test paths, group counts, checkpoint and audit digests, source permissions and review record. A separate run against the actual frozen manifest and the metadata-only inspection report stopped before inference and created no results directory.

All 15 focused tests passed in the existing Windows Conda environment. Run the three suites in separate Python processes. In a combined Windows test process, an environment mock in the earlier suites can leave Git unable to read the archived blob.

```powershell
$py = '..\.conda-env\python.exe'
$env:TEST_MOBILEAGE_ONNX = '1'
foreach ($suite in 'test_age_foundation.py', 'test_agedb_integration.py', 'test_mobileage_agedb.py') {
    & $py -B -m unittest discover -s test -p $suite -v
    if ($LASTEXITCODE -ne 0) { throw "Failed suite $suite" }
}
```

## Repeating the frozen evaluation

Use the prepared image root and frozen manifest for the selected release. Record the disposition of all cross-split review candidates before scoring. [Preparation procedure](agedb-hf-integration.md)

```powershell
$py = '..\.conda-env\python.exe'
$audit = 'out/agedb-hf/b22-review-85ecd2b1/audit.json'
$review = Read-Host 'Audit review outcome, including the disposition of cross-split candidates'
& $py -B -m ab.nn.util.mobileage_agedb --manifest $env:AGE_MANIFEST --image-root $env:AGE_IMAGE_ROOT --audit $audit --review $review --output out/b22-mobileage-agedb-01
```

The evaluator verifies the frozen manifest digest, the full reviewed JPEG inventory digest and the export digest before scoring. A fresh ignored output directory receives `predictions.csv` with per-image continuous predictions, errors and forward latency, and `summary.json` with metrics, source/audit digests, the review outcome, environment and timings.
