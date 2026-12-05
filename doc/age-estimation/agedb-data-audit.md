# AgeDB data integrity audit · 5 December 2026

**READY on data integrity for frozen, image-weighted B2.2 evaluation on the pinned mirror.** All 16,488 JPEGs decoded and matched the inventory. No recorded identity or confirmed duplicate photograph crossed a split in the checks below. Keep all frozen rows, including those with conflicting labels. This run performed no model inference.

## Source and split

The Windows Conda run used the prepared files under `out/agedb-private/AgeDB` and the existing Hub cache under `out/agedb-hf/cache`. It read the pinned snapshot's `train/metadata.csv`, reconciled every original filename, image ID, age and identity, and independently hashed all cached shard JPEGs. The resulting path-and-byte digest matched both the fresh audit of the prepared directory and the archived verification of the pinned Hub LFS tree. The image and metadata checks ran offline.

| Verified input | Value |
| --- | --- |
| Community mirror revision | `marcelohaps/agedb@b7bc0fa52ece28e00631341b00d3f6001f1b8872` |
| Mirror metadata SHA-256 | `6ab877e4d9d6f464e464b6577f6554c28507818181571e162c42e318ead5013a` |
| Frozen manifest SHA-256 | `ad461ad9c312296a5fde4d6a01f4f44c5f733c1f8c52ab479ac6f487221a5cdb` |
| Ordered canonical paths and JPEG SHA-256 inventory | `75c75012291a15e80d43cb3803c61129b561af45d4ffdd75390a5a6fec3b1c18` |
| Fresh full audit JSON SHA-256 | `0b82adfe23c80b364b2251b75c1d80c24ba1b691062c91897157a142c6618d8b` |

| Frozen split | Images | Recorded identities | Exact duplicate groups | Exact groups with conflicting ages |
| --- | ---: | ---: | ---: | ---: |
| Training | 11,481 | 397 | 97 | 11 |
| Validation | 1,708 | 57 | 35 | 4 |
| Test | 3,299 | 113 | 24 | 1 |
| **Total** | **16,488** | **567** | **156** | **16** |

The frozen manifest determines membership. The mirror packages all records under `train/`. Its `age` field records chronological age in whole years (1–101), and `label` indexes identities. All records had a subject ID. The three sets of recorded subject IDs were disjoint.

## Pixel and annotation findings

- **Decode and dimensions.** All 16,488 files were JPEGs and fully decoded to RGB. There were zero missing, extra, unreadable, wrong-format or invalid-size files. Across 4,767 distinct sizes, widths ranged from 26 to 2,239 pixels and heights from 27 to 2,232. These are independent extrema. Small crops remain relevant to the interpretation of model errors.
- **Exact duplicates.** SHA-256 of JPEG bytes and SHA-256 of dimensions plus decoded RGB bytes yielded identical group membership. The 156 repeated groups contained 313 rows, leaving 16,331 distinct JPEGs. No group crossed a split or recorded identity. Of the repeated groups, 132 had differing filename gender codes and 16 had conflicting ages across 33 rows. The single conflicting test pair has identical pixels and labels **29 years apart**. Any deterministic image-only predictor therefore incurs at least 29 total absolute-error years across those two rows, irrespective of its weights.
- **Near duplicates.** A 64-bit horizontal difference hash at Hamming distance ≤2 flagged 198 unordered image pairs (194 hash pairs). Removing 158 byte-identical pairs left **40 candidates**. All 40 were visually compared side by side in this run. **18 likely depict variants of the same photograph** (11 training, one validation, six test). Fourteen of the 18 had different ages. The 12 cross-split candidates (nine training/test, two training/validation, one validation/test) all appeared to be different photographs. Their path pairs also matched the checksum-bound 4 December visual review. This threshold can miss transformed or substantially recropped copies.
- **Identity review.** One likely photographic variant has **two different recorded identities and a five-year label gap**, both in training. The spelling-based screen missed this pair. It separately flagged two similar-name pairs, also within training. Five recorded IDs had mixed filename gender codes. Trimming outer whitespace in 69 filename identity fields did not explain the discrepancy between 567 recorded strings and the published count of 568 people. These observations warrant comparison with the official identity mapping and original annotations. They do not establish which name or age is correct.

The primary evaluation should retain the original per-image weighting. Consult the private review before using flagged pairs as evidence of elapsed aging. True identity overlap with historical UTKFace training subjects and equivalence to the original iBUG release's crops remain unknown.

## Usage conditions

The community mirror lists its license as `other`. iBUG specifies non-commercial research use, restricts copying and further distribution of annotations, allows internal copies at one site in the same organization, and provides an archive-password request route. The preparation record documents the user's selection of the mirror for the thesis. Mirror redistribution authority and a source-specific grant remain unverified. Report the benchmark as measured on this mirror and keep images, annotations and review memberships private. [Mirror dataset card](https://huggingface.co/datasets/marcelohaps/agedb) · [Pinned source tree](https://huggingface.co/datasets/marcelohaps/agedb/tree/b7bc0fa52ece28e00631341b00d3f6001f1b8872) · [iBUG terms and original paper](https://ibug.doc.ic.ac.uk/resources/agedb/)

## Commands and private evidence

The following audit commands ran from the sparse repository root with Python 3.12.10 and Pillow 13.0.0, using audit code at `5ef655dadd8`. The output directory was fresh. The supplementary scripts are saved beside their private inputs and outputs. To replay locally, copy the three scripts to a fresh ignored run directory and substitute that directory throughout. The scripts derive their output location from their own path and create result files exclusively.

```powershell
& '../.conda-env/python.exe' -B -m ab.nn.util.agedb_prepare audit --manifest out/age-phase0/subjects.csv --image-root out/agedb-private --provenance 'Existing community mirror copy; no new image download' --preparation-report out/agedb-hf/mirror-run-5_i17byq/preparation.json --report out/agedb-audit-20261205-01/audit.json
& '../.conda-env/python.exe' -B out/agedb-audit-20261205-01/verify.py
& '../.conda-env/python.exe' -B out/agedb-audit-20261205-01/pair_sheets.py
& '../.conda-env/python.exe' -B out/agedb-audit-20261205-01/record_review.py
```

`audit.json` contains the decode, dimensions, hashes grouped by duplicate membership, and identity checks. `verification.json` records aggregate cross-checks. `review-details.json` holds exact age conflicts and candidate pairs. Five numbered contact sheets support the decisions in `visual-review.json`. The final command records the visual decisions for this specific candidate ordering. All detailed artifacts are under the Git-ignored `out/agedb-audit-20261205-01/` directory.
