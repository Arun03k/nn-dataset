# B3.0 · Relative Age Position Learning reproduction audit

**B3.1 — CONDITIONAL GO.** The pinned evaluator, all 3,297 test images and a structurally matching public AgeDB checkpoint are available. The next step is a full checkpoint integrity and strict-load check, then an ordered evaluation with the filename mapping below. **5.28 years is the published single-image MAE.** B3.0 measured data coverage and checkpoint compatibility only. Equivalence of the local mirror to the authors’ actual JPEGs remains unverified.

**B3.2 requires retraining for an AgeDB subject-disjoint claim.** The official training list contains all 559 official test identities and all 113 thesis test identities. It even contains 1,973 exact thesis test paths after reconciliation. Changing the test list alone cannot remove prior exposure.

Audit date 15 December 2026. Working tree at `Arun03k/nn-dataset`, `thesis/paper-reproduction`, `9447e13415a`. External source pinned to `768f63e64abd3791833bb2c2166ba43e6225c83f`. [Amirullaeva & Han, IEEE Access 12, 118832–118841 (2024), DOI 10.1109/ACCESS.2024.3445178](https://doi.org/10.1109/ACCESS.2024.3445178) · [Official implementation](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/tree/SHA)

## What the paper measures

The full IR50 + expected value refinement (EVR) + relative age position learning (RAPL) + gender prediction (GP) result is **5.28 years MAE, 58.53% within ±5 years and 97.05% gender accuracy**. The AgeDB ablation gives 6.59 years for IR50 + scalar regression, 5.37 for EVR, 5.31 for EVR + GP and 5.33 for EVR + RAPL. The 0.03-year difference between EVR + GP and the full model is the relevant within-table RAPL contrast when retaining GP. The study reports point estimates for chronological age. It does not evaluate elapsed-time errors or within-person repeatability. [Table 1](https://ieeexplore.ieee.org/mediastore/IEEE/content/media/6287639/10380310/10646358/han.t1-3445178-large.gif) · [Table 3](https://ieeexplore.ieee.org/mediastore/IEEE/content/media/6287639/10380310/10646358/han.t3-3445178-large.gif)

Sections III and IV specify a modified IR50 pretrained on MS-Celeb-1M and further pretrained on IMDB-Clean, 112 × 112 inputs, a 60/20/20 AgeDB image split with all 100 labels represented in training, and validation MAE for checkpoint selection. The paper describes 30 epochs on a GeForce RTX 3090, batch 64, Adam, weight decay 0.01 and initial AgeDB learning rate 0.00001 with tenfold reductions every ten epochs. The code applies milestones at 10 and 20 and defaults to seed 123. The official CSV fixes membership and order. The seed alone cannot reconstruct that list. [Paper §§III–IV](https://ieeexplore.ieee.org/document/10646358) · [Options](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/opt.py) · [Entry point](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/main.py)

### Forward path, supervision and references

- **Feature extraction.** The modified IR50 executes the input layer and three stages with 3, 4 and 14 residual units. Its 256 × 14 × 14 feature map is globally averaged to 256 values. The unused registered output layer still appears in the state dictionary. Use the exact `IR50_EVR_AgeRM_GP(100)` class. [IR50](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/model/IR50.py) · [Heads](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/model/networks.py)
- **Chronological age.** The 100-way softmax is multiplied by the sorted observed integer ages and summed. The support is **1, 3, 4, …, 101**. Age 2 is absent. Position zero means age 1 and position one means age 3. Preserve the continuous expectation. Gender uses two logits, with male coded 0 and female 1. [Label selector](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/data_selector.py) · [Official list](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/datalists/agedb.csv)
- **Training.** Epoch 1 adds age L1 loss and gender cross-entropy. Subsequent epochs add equal-weight cross-entropy for the zero-based rank of the true age. For each training age, take a minimum absolute-error training example, breaking ties with seeded Python random choice. Its detached 256-vector comes from the cached training pass at the best validation epoch so far. The CSV and feature cache are replaced only on validation improvement. These are online features collected as the model updates. The reference bank can therefore stay fixed across several epochs. [Training loop](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/phase.py) · [Selection and metrics](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/utils.py)
- **Reweighting.** Transpose the 100 × 256 bank, scale each age column by a learned scalar and apply sigmoid. Multiply each query channel by its 100 gates. Project the age axis to one value per channel, then map 256 channels to 100 position logits. During validation and test, `re_weighting` defaults to false. The saved full model takes one face and returns the ordinary EVR prediction and gender logits. Test requires neither a reference cache nor a second photograph. [Network](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/model/networks.py) · [Evaluation](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/phase.py)

### Preprocessing and metric discrepancy

The README uses original AgeDB images. The loader concatenates the root string and filename, so supply a trailing slash. PIL converts to RGB. Torchvision directly resizes to 112 × 112 with the PIL bilinear default, converts to a channel-first float tensor in [0,1] and normalizes by ImageNet means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). There is no AgeDB face alignment, center crop, extra MTCNN stage or flip ensemble. Only training shuffles and applies grayscale (0.1), horizontal flip (0.2), rotation (±30°), sharpness factor 0.2 (default probability 0.5) and vertical flip (0.2), in that order. The code selects `val` despite the README’s `valid` wording. [Loader](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/data_loader.py) · [README](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/README.md)

Equations 9–11 use one vote per image. The released script averages the MAE, inclusive CS₅ and accuracy of each batch with equal batch weights. The test pass has **51 batches of 64 plus one of 33**. Each final-batch image gets 64/33 times the weight of an earlier image. Keep the published order and batch size. Report both reductions. As a cross-check, 1,930/3,297 rounds to 58.54% and 3,200/3,297 to 97.06%. Neither published percentage is obtainable by rounding an integer success count over 3,297 to two decimals. Batch weighting is a plausible explanation. The precise reduction behind the table needs a replay. [Paper §IV-B](https://ieeexplore.ieee.org/document/10646358) · [Released scorer](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/phase.py)

## Data audit

The pinned `datalists/agedb.csv` is 618,254 bytes, Git blob `0e72853a36a3e9000837a6898155c8aa31e0c496`, SHA-256 `d6ffb6004db2fff7fb8fa4b5e2d068807aaec582ec62cf6dce73f018edba90cf`. All 16,488 rows have distinct filenames and numeric image IDs. The identity key is the filename text after the leading image number and before the final age and gender fields, trimmed at the ends. The authoritative local join uses the unique numeric image ID and checks age, gender and identity correspondence.

| Official fold | Images | Recorded IDs | Age labels | Age range | Exact filename differences | In thesis train / val / test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 9,893 | 566 | 100 | 1–101 | 73 | 6,907 / 1,013 / 1,973 |
| val | 3,298 | 557 | 91 | 3–95 | 32 | 2,262 / 357 / 679 |
| test | 3,297 | 559 | 93 | 3–96 | 26 | 2,312 / 338 / 647 |

There are 567 recorded identities in the union. Training and validation share 556, training and test share 559, validation and test share 549, and 549 occur in all three. Every official test image belongs to a training identity. Applying the existing mirror integrity review to **official** folds found 29 byte-duplicate groups and five additional likely same-photograph variants spanning training and test. Preserve them in B3.1 for fidelity and disclose them. The 567 name keys differ from the original AgeDB publication’s 568 people. [Prior audit](agedb-data-audit.md)

**Local feasibility.** Direct lookup misses 131 filenames across five identities because the identity strings use different characters. The numeric join is bijective, preserves all ages and gender suffixes and produces a one-to-one mapping between the two sets of 567 identity strings. All 3,297 mapped test images decoded to RGB and resized successfully. Rehashing the full local inventory reproduced `75c75012291a15e80d43cb3803c61129b561af45d4ffdd75390a5a6fec3b1c18`. This binds the run to the audited community mirror. The official list has no image checksums. Original-crop equivalence and mirror redistribution rights remain unresolved. Keep names, images and row-level results private. [Mirror provenance](mobileagenet-b2-2.md) · [Original AgeDB](https://ibug.doc.ic.ac.uk/resources/agedb/)

## Checkpoint compatibility

Both official Drive folders were readable. Each file returned HTTP 206 for bytes 0–65,535. I inspected the archive’s serialized tensor metadata with storage references replaced by descriptors and checked names and shapes against the pinned constructors on PyTorch’s meta device. The structural check omitted the unused forward-only `einops` import. No full weights were retrieved or executed. Both archives record CUDA device 0.

| Official file | Total bytes | Verified structure and intended use |
| --- | ---: | --- |
| [agedb.pt](https://drive.google.com/file/d/1IFU1TAih8gZqSJsCntJzBYW3WxZMBpB9/view) | 122,219,353 | All 313 state entries match the 30,511,699-parameter full model. Includes 100 × 256 age and position weights, 2 × 256 gender weights, 1 × 100 projection and 100 learned scales. Required for B3.1. |
| [ir50_imdb.pt](https://drive.google.com/file/d/1eZjFixmDnXCucHVHtnRMRjOY0BuFO8Pn/view) | 122,119,377 | All 304 backbone entries match. Its two extra entries are the 95 × 256 pretraining classifier and 95-element bias. Remove only `fc.weight` and `fc.bias` before strict backbone loading for B3.2. |

The supplied training initialization line is commented out. The age scales also use uninitialized `torch.Tensor(age_num)`. Loading the full trained state replaces them. For retraining, explicitly load the pretrained backbone and initialize scales deterministically. Record this as an adaptation because the original training-time scale values are unknown. The source does not publish full file hashes. Record local SHA-256 values after acquisition and require strict loading, finite tensors and valid outputs. [Pretrained folder](https://drive.google.com/drive/folders/1NzBuqvcdvviyPXIgZ0kMitELGQaxvAlD) · [Trained folder](https://drive.google.com/drive/folders/1EvwO7UGlARqLyhWRYUlChw8-oL-0ifZT) · [Constructor](https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning/blob/768f63e64abd3791833bb2c2166ba43e6225c83f/model/networks.py)
## Reproduction commands for subsequent experiments

These are future PowerShell commands from the thesis repository root. Start in a fresh directory per experiment. B3.0 stopped before full checkpoint acquisition or inference. The commands reuse the local Python 3.12.10 environment with torch 2.14.1+cu126, torchvision 0.29.1+cu126, NumPy 2.5.4, pandas 3.1.1, Pillow 13.0.0 and tqdm 4.70.1. The source also imports einops, absent locally. Install it privately. These are replay versions, since the authors only specify Python 3 and PyTorch. The download helper is independent of model execution.

### Prepare a private run

Set `$experiment` to `b31` or `b32` before running this block. Use a separate source checkout for each. The private working CSV is derived from the exact Git blob to avoid Windows newline conversion. Only the local filename column changes for B3.1. For B3.2, substitute the frozen split column and use L2-reviewed training and validation rows. Retain the complete test split for image-level scoring and apply L2 eligibility at pair evaluation.

```powershell
$experiment = 'b31'
$root = (Get-Location).Path
$py = (Resolve-Path '..\.conda-env\python.exe').Path
$images = (Resolve-Path 'out/agedb-private/AgeDB').Path + '/'
$run = Join-Path $root "out/$experiment-rapl-01"
if (Test-Path $run) { throw 'Choose a fresh run directory' }
git check-ignore -q -- "$run/summary.json"
if ($LASTEXITCODE) { throw 'Expected an ignored run directory' }
New-Item -ItemType Directory -Path $run | Out-Null
$src = Join-Path $run 'source'
git clone --no-checkout https://github.com/SeoulTech-HCIRLab/Relative-Age-Position-Learning.git $src
git -C $src -c core.autocrlf=false checkout --detach 768f63e64abd3791833bb2c2166ba43e6225c83f
if ((git -C $src rev-parse HEAD) -ne '768f63e64abd3791833bb2c2166ba43e6225c83f') { throw 'Wrong source revision' }
& $py -m pip install --target "$run/deps" --no-deps einops==0.8.1
if ($LASTEXITCODE) { throw 'Missing einops' }
$env:PYTHONPATH = "$run/deps"
$env:PYTHONHASHSEED = '123'
& $py -m pip freeze | Out-File "$run/environment.txt" -Encoding utf8
@'
import csv, hashlib, io, subprocess, sys
from pathlib import Path
from collections import Counter, defaultdict
from ab.nn.util.longitudinal_pairs import reviewed_inputs

src, mode = Path(sys.argv[1]), sys.argv[2]
assert mode in ('b31', 'b32')
raw = subprocess.check_output(['git', '-C', str(src), 'show', 'HEAD:datalists/agedb.csv'])
assert hashlib.sha256(raw).hexdigest() == 'd6ffb6004db2fff7fb8fa4b5e2d068807aaec582ec62cf6dce73f018edba90cf'
official = list(csv.DictReader(io.StringIO(raw.decode('utf8'))))
frozen, excluded = reviewed_inputs()
def image_id(name):
    return int(Path(name).name.split('_', 1)[0])
local = {image_id(r['path']): r for r in frozen}
assert len(local) == len(official) == len({image_id(r['filename']) for r in official}) == 16488
aliases, folds, output = defaultdict(set), defaultdict(set), []
for r in official:
    name = r['filename']
    m = local[image_id(name)]
    file = m['path'].removeprefix('AgeDB/')
    assert (Path('out/agedb-private') / m['path']).is_file()
    assert file.rsplit('_', 2)[1:] == name.rsplit('_', 2)[1:]
    assert int(r['age']) == int(m['age_years']) == int(name.rsplit('_', 2)[1])
    assert r['gender'] == {'m':'0', 'f':'1'}[file[-5]]
    aliases[name.split('_', 1)[1].rsplit('_', 2)[0].strip()].add(m['subject_id'])
    folds[r['fold']].add(m['subject_id'])
    if mode == 'b32':
        r['fold'] = m['split']
        if r['fold'] != 'test' and m['path'] in excluded:
            continue
    output.append(dict(r, filename=file))
assert len(aliases) == len(set.union(*aliases.values())) == 567
assert all(len(v) == 1 for v in aliases.values())
assert len(folds['train'] & folds['test']) == 559
counts = Counter(r['fold'] for r in output)
assert counts == (dict(train=9893, val=3298, test=3297) if mode == 'b31'
                  else dict(train=11354, val=1666, test=3299))
assert {int(r['age']) for r in output if r['fold']=='train'} == set(range(1,102)) - {2}
with (src/'datalists/agedb.csv').open('w', encoding='utf8', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=output[0].keys())
    writer.writeheader()
    writer.writerows(output)
print(counts)
'@ | & $py -B - $src $experiment
if ($LASTEXITCODE) { throw 'List verification failed' }
Set-Location $src
& $py -c "import torch, torchvision, einops, pandas, numpy, PIL, tqdm; print(torch.cuda.is_available(), torch.__version__, einops.__version__)"
```

### B3.1 · Official checkpoint and image split

Place the linked full `agedb.pt` in the private checkout’s `trained_checkpoints` folder. Use CUDA 0 for the unmodified script because it deserializes without `map_location`. A CPU-only port must explicitly remap storage to CPU and document that change.

```powershell
if ($experiment -ne 'b31') { throw 'Use the official split' }
$weights = './trained_checkpoints/agedb.pt'
if ((Get-Item $weights).Length -ne 122219353) { throw 'Check the AgeDB download' }
Get-FileHash $weights | Format-List | Out-File "$run/checkpoint.txt"
@'
import torch
from model.networks import IR50_EVR_AgeRM_GP
state = torch.load('trained_checkpoints/agedb.pt', map_location='cpu', weights_only=True)
model = IR50_EVR_AgeRM_GP(100)
model.load_state_dict(state, strict=True)
assert all(torch.isfinite(t).all() for t in state.values())
assert torch.cuda.is_available()
'@ | & $py -B -
if ($LASTEXITCODE) { throw 'Checkpoint or CUDA check failed' }
& $py -B main.py --phase test --data_name agedb --data_path "$images" --model_path $weights --batch 64 --seed 123 --device cuda:0 2>&1 | Tee-Object "$run/test64.log"
if ($LASTEXITCODE) { throw 'Official evaluation failed' }
```

Expected output is 52 ordered batches followed by `AGE --- MAE`, `AGE --- CS` and `GENDER --- ACC`. The unmodified test script prints four-decimal aggregate results only. Use the independent export below to recompute both reductions on identical predictions. Verify all 3,297 paths and compare the logged values at four decimals. Compare both reductions with the published two-decimal targets, report deviations, and repeat from a fresh model load before attributing discrepancies to pixels, preprocessing, aggregation or the checkpoint.

### B3.2 · Retrain on the frozen thesis partition

Repeat the preparation block from the thesis root with `$experiment = 'b32'`. Place `ir50_imdb.pt` in `pretrained_model/`. The following future adaptation affects only that private checkout. It explicitly loads the backbone, preserves the dataset heads and initializes the scales to one. All 100 labels occur in the reviewed training partition. Derive label support from training alone. The paper’s training schedule and validation selection remain the reference, with selection by batch-mean validation MAE to match the code. Limit reference mining to training. Keep the official trained AgeDB weights out of initialization and selection.

```powershell
if ($experiment -ne 'b32') { throw 'Use the thesis split' }
if ((Get-Item './pretrained_model/ir50_imdb.pt').Length -ne 122119377) { throw 'Check the IR50 download' }
Get-FileHash './pretrained_model/ir50_imdb.pt' | Format-List | Out-File "$run/checkpoint.txt"
@'
from pathlib import Path
p = Path('main.py')
s = p.read_text(encoding='utf8')
marker = '    model = data_specs["model"](age_num)'
assert s.count(marker) == 1
init = """
    if args.phase == 'train':
        state = torch.load('pretrained_model/ir50_imdb.pt', map_location='cpu', weights_only=True)
        assert tuple(state.pop('fc.weight').shape) == (95, 256)
        assert tuple(state.pop('fc.bias').shape) == (95,)
        assert all(torch.isfinite(t).all() for t in state.values())
        model.backbone.load_state_dict(state, strict=True)
        torch.nn.init.ones_(model.parameter)
"""
p.write_text(s.replace(marker, marker + init), encoding='utf8')
p = Path('data_selector.py')
s = p.read_text(encoding='utf8')
old = 'pd.read_csv(f"./datalists/{data_name}.csv")["age"]'
assert s.count(old) == 1
p.write_text(s.replace(old, 'select_data(data_name, "train")["age"]'), encoding='utf8')
'@ | & $py -B -
if ($LASTEXITCODE) { throw 'Inspect the pinned code' }
git diff -- main.py data_selector.py | Out-File "$run/adaptation.diff" -Encoding utf8
$weights = './trained_checkpoints/agedb-thesis.pt'
& $py -B main.py --phase train --data_name agedb --data_path "$images" --model_path $weights --batch 64 --epoch 30 --lr 1e-5 --seed 123 --device cuda:0 2>&1 | Tee-Object "$run/train.log"
if ($LASTEXITCODE) { throw 'Training failed' }
```

Expect 178 training batches per epoch, 5,340 optimizer steps, 27 validation batches per epoch and 100 references after epoch 1. The private checkout receives `train_results.csv`, `train_features.pt` and the selected checkpoint. Lock selection before the test export. This controls AgeDB identity overlap within fine-tuning. Overlap with MS-Celeb-1M or IMDB-Clean remains unknown.

### Independent export for either arm

Run in the corresponding checkout with its selected weights. This secondary check uses zero loader workers to avoid Windows multiprocessing from standard input. It preserves the model, transforms, batch boundaries and row order.

```powershell
@'
import csv, sys, torch
from pathlib import Path
from torch.utils.data import DataLoader
from data_loader import get_loader
from data_selector import get_data_specs
from model.networks import IR50_EVR_AgeRM_GP
root, weights, run, mode = sys.argv[1:]
n, labels = get_data_specs('agedb')
model = IR50_EVR_AgeRM_GP(n)
model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
model.cuda().eval()
labels = labels.cuda()
ds = get_loader('test', 'agedb', 64, root, True).dataset
predictions, batches = [], []
with torch.no_grad():
    for paths, images, ages, genders in DataLoader(ds, batch_size=64, shuffle=False, num_workers=0):
        _, probs, logits = model(images.cuda())
        values = (probs * labels).sum(1)
        assert torch.isfinite(values).all() and torch.isfinite(logits).all()
        error = (values - ages.cuda()).abs()
        correct = logits.argmax(1).cpu() == genders
        batches.append([error.mean().item(), (error <= 5).sum().item()/len(paths), correct.sum().item()/len(paths)])
        predictions.extend(zip(paths, ages.tolist(), values.tolist(), correct.tolist()))
assert len(predictions) == len({r[0] for r in predictions}) == (3297 if mode=='b31' else 3299)
assert [r[0] for r in predictions] == list(ds.filenames)
with (Path(run)/'predictions.csv').open('x', newline='', encoding='utf8') as stream:
    writer = csv.writer(stream)
    writer.writerow(['filename','age_years','predicted_years','gender_correct'])
    writer.writerows(predictions)
errors = [abs(y-p) for _,y,p,_ in predictions]
print('Batch MAE, CS5 %, accuracy %', [sum(c)/len(c)*k for c,k in zip(zip(*batches),(1,100,100))])
print('Image MAE, CS5 %, accuracy %', sum(errors)/len(errors),
      100*sum(e<=5 for e in errors)/len(errors), 100*sum(r[3] for r in predictions)/len(errors))
'@ | & $py -B - "$images" $weights $run $experiment
if ($LASTEXITCODE) { throw 'Export failed' }
Set-Location $root
```

For B3.2, join `AgeDB/` plus each exported basename to the existing L2 manifest. Score absolute age over all 3,299 frozen test rows and separately over the 3,263 reviewed rows. Subtract continuous endpoint predictions on 50,282 different-age pairs from 113 identities. Report identity-macro and pooled gap MAE, strict inversion, non-increase, interval breakdown, and the 407 same-labelled-age comparisons. Collapse reverse views before paired subject bootstrapping. Use the fixed L2 protocol for comparisons. [L1 results](mobileagenet-longitudinal-baseline.md) · [L2 protocol](longitudinal-training-protocol.md)

## Interpretation and resources

MobileAgeNet subtraction and a longitudinal evaluation of RAPL both compute `f(query) − f(anchor)` from independent absolute-age predictions. RAPL adds a training-time rank task against population references. The thesis model instead learns a signed gap from two same-person representations and the current anchor’s predicted age. Only the thesis head conditions its prediction on both photographs at inference. The paper’s 5.28-year image MAE and L1’s 13.20-year identity-macro gap MAE have different targets and populations. B3.2 is an external baseline with different pretraining and capacity. The matched MobileAgeNet experiment remains necessary to isolate the effect of pairwise learning.

The workstation reports an RTX 4060 Laptop GPU with 8,188 MiB VRAM. A batch of 64 float32 inputs uses about 9.2 MiB and the full parameter set about 116 MiB, before intermediate activations and CUDA workspace. Budget one CUDA GPU, four loader workers and at least 1 GiB free scratch space per run beyond existing images and packages. Inference is plausible locally. Peak allocation and runtime require measurement. For B3.2, prefer a 3090-class 24 GB GPU to reproduce the training batch, measure a training step before committing to a full run, and log any batch or precision changes. Smaller microbatches change batch-normalization behavior even with gradient accumulation. Keep both runs isolated because the source uses fixed cache filenames.
