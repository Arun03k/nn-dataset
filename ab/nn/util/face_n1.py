"""Frozen P0 validation screen. Use the reviewed P0 table only, never the full manifest."""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import PIL
from PIL import Image
import torch
import torchvision
from torchvision.transforms import functional as TF

from ab.nn.transform import face_n1 as fx
from ab.nn.util import mobileage_p0 as p0
from ab.nn.util.age_evaluation import evaluate
from ab.nn.util.age_manifest import write_csv

CHECKPOINT = "959d2f75618273257f4c36eb79a929cb15173e972b7058785e46bcab45db049c"
PAIRS = "408c93ab61cc1d7e60d5894fe404f68cda5ab8afaec20077b9a62f5dd301b38e"
CONTROL = fx.CONFIGS[0]


def manifest(records):
    return [dict(path="AgeDB/" + r["path"], age_years=r["age_years"], split="val",
                 subject_id=p0.parse_name(r["path"])[1]) for r in records]


def save(target, name, data):
    with (target / name).open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)


def tensor(image):
    return TF.normalize(TF.to_tensor(image), *p0.NORM)


def prepare(images, geometry, detect, names, times, audit):
    start = perf_counter()
    views = [fx.geometry(image, geometry, detect) for image in images]
    elapsed = perf_counter() - start
    if geometry == "align":
        for name, (_, _, info) in zip(names, views):
            audit[name].update(info)
    for color in fx.COLORS:
        key = f"{geometry}_{color}"
        if key == CONTROL:
            continue
        start = perf_counter()
        batch = torch.stack([tensor(fx.lighting(im, mask, color, audit[name]["gain"]))
                             for (im, mask, _), name in zip(views, names)])
        times[key]["geometry"] += elapsed
        times[key]["lighting_tensor"] += perf_counter() - start
        yield key, batch


@torch.inference_mode()
def run(root, target, asset, device, local_control=None):
    import mediapipe as mp

    start = perf_counter()
    target.mkdir(parents=True, exist_ok=False)
    images = root / "agedb-private/AgeDB"
    table = root / "b32-rapl-01/inputs/datalists/agedb.csv"
    checkpoint = root / "mobileage-p0-01/job-02/common/mobileagenet.pt"
    p0.verify(root / "agedb-l2-v1/val.csv", PAIRS)
    p0.verify(asset, fx.MODEL_SHA)
    torch.manual_seed(p0.SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Reuse P0's digest, identity, population and label checks. No worker is started.
    _, validation = p0.loaders(table, images)
    rows = manifest(validation.dataset.rows)
    model = p0.load_common(checkpoint, CHECKPOINT, device).requires_grad_(False)
    p0.require(not any(m.training for m in model.modules()), "Model is not frozen")
    state = {k: v.clone() for k, v in model.state_dict().items()}
    save(target, "lock.json", dict(checkpoint=CHECKPOINT, pairs=PAIRS, table=p0.TABLE,
                                   inventory=p0.INVENTORY, asset=fx.MODEL_SHA, seed=p0.SEED,
                                   configurations=fx.CONFIGS, batch=p0.BATCH, tf32=False,
                                   transform=p0.digest(Path(fx.__file__).read_bytes()),
                                   runner=p0.digest(Path(__file__).read_bytes()),
                                   python=platform.python_version(), torch=torch.__version__,
                                   vision=torchvision.__version__, pillow=PIL.__version__,
                                   numpy=np.__version__, mediapipe=mp.__version__,
                                   cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                                   device=torch.cuda.get_device_name() if device == "cuda" else "cpu"))
    audit = {r["path"]: {} for r in rows}
    times = {key: Counter() for key in fx.CONFIGS}
    predictions = {key: [] for key in fx.CONFIGS}

    def forward(key, batch):
        t = perf_counter()
        values = model(batch.to(device)).flatten().cpu().tolist()
        times[key]["forward_transfer"] += perf_counter() - t
        p0.require(len(values) == len(batch) and all(0 <= v <= 116 for v in values), "Invalid ages")
        predictions[key].extend(values)

    def store(key):
        estimates = [dict(path=r["path"], predicted_years=y)
                     for r, y in zip(rows, predictions[key], strict=True)]
        _, metrics = evaluate(rows, "val", estimates)
        write_csv(target / (key + ".csv"), ("path", "predicted_years"), estimates)
        return metrics["mae_years"]

    # Warm up once before measuring. Baseline uses the original dataset transform.
    model(torch.zeros((p0.BATCH, 3, 224, 224), device=device)).cpu()
    for i in range(0, len(rows), p0.BATCH):
        t = perf_counter()
        batch = torch.stack([validation.dataset[j][0] for j in range(i, min(i + p0.BATCH, len(rows)))])
        times[CONTROL]["decode_geometry_tensor"] += perf_counter() - t
        forward(CONTROL, batch)
    baseline = store(CONTROL)
    print("P0 control", baseline, flush=True)
    difference = abs(baseline - 7.135166519114665)
    if local_control:
        # A different platform can replay slightly differently. Require an independent
        # saved local pass to match byte for byte before running any treatment.
        p0.verify(target / (CONTROL + ".csv"), local_control)
        p0.require(difference <= 0.001, "Large cross-platform discrepancy")
    else:
        p0.require(difference <= 0.0001, "Validation replay outside tolerance")
    save(target, "replay.json", dict(mae=baseline, absolute_delta=difference,
                                    local_control_sha256=local_control))

    with fx.landmarker(asset) as detect:
        for i in range(0, len(rows), p0.BATCH):
            names = [r["path"] for r in rows[i:i + p0.BATCH]]
            t = perf_counter()
            sources = []
            for name in names:
                with Image.open(images.parent / name) as src:
                    sources.append(src.convert("RGB"))
            decode = perf_counter() - t
            t = perf_counter()
            for im, name in zip(sources, names):
                gain, valid = fx.gains(im)
                audit[name].update(gain=gain.tolist(), wb_valid=valid)
            wb = perf_counter() - t
            for geo in fx.GEOMETRIES:
                for key, batch in prepare(sources, geo, detect, names, times, audit):
                    times[key]["decode"] += decode
                    if key.endswith(("_wb", "_both")):
                        times[key]["estimate_gains"] += wb
                    forward(key, batch)
            print("Processed", i + len(names), flush=True)
    for key in fx.CONFIGS[1:]:
        print(key, store(key))
    p0.require(all(torch.equal(v, state[k]) for k, v in model.state_dict().items()), "State changed")
    p0.verify(checkpoint, CHECKPOINT)
    save(target, "audit.json", audit)
    save(target, "timing.json", dict(seconds=times, wall=perf_counter() - start,
                                    peak_allocated=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
                                    status=Counter(v["status"] for v in audit.values()),
                                    wb_failures=sum(not v["wb_valid"] for v in audit.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("out"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset", type=Path, default=Path("out/n1-deps/face_landmarker.task"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--local-control-sha256", help="Require a matching prior local control CSV")
    args = parser.parse_args()
    run(args.root, args.output, args.asset, args.device, args.local_control_sha256)
