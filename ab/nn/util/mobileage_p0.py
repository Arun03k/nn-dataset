"""Common MobileAgeNet initialization. Only the pinned reviewed train and validation files enter P0."""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision
from torch.utils.data import DataLoader

from ab.nn.loader.agedb import mobileage_eval
from ab.nn.loader.agemanifest import AgeImages, NORM
from ab.nn.nn import MobileAgeNet
from ab.nn.util.age_manifest import read_csv
from ab.nn.util.agedb_prepare import digest, parse_name

SEED = 20261208
EPOCHS = 50
BATCH = 64
WEIGHTS = "mobilenet_v3_large-5c1a4163.pth"
IMAGENET = "5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997"
TABLE = "88e9ba9feee0a82ff2d101dfeb1f18b2b63083361efa4d0f56809c85e00737b3"
INVENTORY = "dc3d6f1ba93b9c85503cfca066dd25425af728bbb05f3235a0d0747c90fb0216"
# Disable the constructor's network/random fallback. Load the pinned features explicitly.
PARAMS = dict(pretrained=0, bounded_output=1, min_age=0., max_age=116., train_min_age=0.,
              train_max_age=116., epoch_max=EPOCHS, freeze_epochs=5, lr=0.001,
              backbone_lr_mult=0.1, dropout=0.2)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(path, expected):
    require(digest(path.read_bytes()) == expected, f"Unexpected digest for {path.name}")


def partitions(records):
    parts = {"train": [], "val": []}
    people = {split: set() for split in parts}
    seen = set()
    for r in records:
        name, split = r["filename"], r["fold"]
        number, person, age, _ = parse_name(name)
        require(split in parts and number not in seen and age == int(r["age"]) and 0 <= age <= 116,
                "Unexpected fold, repeated photo or wrong age")
        parts[split].append(dict(path=name, age_years=age))
        people[split].add(person)
        seen.add(number)
    require(people["train"].isdisjoint(people["val"]), "Identity leakage")
    return parts, people


def loaders(table, images):
    verify(table, TABLE)
    parts, people = partitions(read_csv(table))
    require([(len(parts[k]), len(people[k])) for k in ("train", "val")] == [(11354, 397), (1666, 57)],
            "Unexpected reviewed split")
    h = hashlib.sha256()
    for name in sorted(r["path"] for group in parts.values() for r in group):
        h.update(json.dumps(["AgeDB/" + name, digest((images / name).read_bytes())]).encode() + b"\n")
    require(h.hexdigest() == INVENTORY, "Different image inventory")
    return [DataLoader(AgeImages(parts[k], images, mobileage_eval(NORM)), batch_size=BATCH,
                       shuffle=k == "train", generator=torch.Generator().manual_seed(SEED + i),
                       num_workers=4, pin_memory=True, persistent_workers=True)
            for i, k in enumerate(("train", "val"))]


def new_model(device):
    return MobileAgeNet.Net((3, 224, 224), (1,), PARAMS.copy(), device)


def initialize(path, device):
    verify(path, IMAGENET)
    model = new_model(device)
    state = torch.load(path, weights_only=True, map_location="cpu")
    features = {k.removeprefix("features."): v for k, v in state.items() if k.startswith("features.")}
    model.features.load_state_dict(features, strict=True)
    require(all(torch.isfinite(p).all() for p in features.values()), "Invalid feature weights")
    return model


def load_common(path, expected_sha, device="cpu"):
    """Return an independent copy including all running statistics and no optimizer state."""
    path = Path(path)
    verify(path, expected_sha)
    model = new_model(torch.device(device))
    state = torch.load(path, weights_only=True, map_location="cpu")
    model.load_state_dict(state, strict=True)
    return model.eval()


class Meter:
    """Observe the existing loss, weighting partial batches by the number of images."""
    def __init__(self):
        self.total = 0
        self.loss = self.absolute = 0.

    def observe(self, criterion, args, loss):
        prediction, label = args
        require(prediction.shape == label.shape and label.numel() == len(label), "Invalid shape")
        self.total += len(label)
        self.loss += loss.detach().double() * len(label)
        self.absolute += (prediction.detach() - label).abs().double().sum()

    def values(self, expected):
        require(self.total == expected > 0, "Incomplete epoch")
        loss, mae = float(self.loss) / expected, float(self.absolute) / expected
        require(math.isfinite(loss) and math.isfinite(mae), "Nonfinite metric")
        return loss, mae


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    meter = Meter()
    loss = torch.nn.SmoothL1Loss(beta=1.)
    for x, y in loader:
        prediction = model(x.to(device))
        target = y.to(device)
        meter.observe(loss, (prediction, target), loss(prediction, target))
    return meter.values(len(loader.dataset))


def best(history):
    require(history and all(math.isfinite(row["val_mae"]) for row in history), "Invalid history")
    return min(history, key=lambda row: (row["val_mae"], row["epoch"]))


def train(root):
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected one GPU")
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "Set deterministic cuBLAS workspace")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    train_data, val_data = loaders(root / "trainval.csv", root / "images")
    net = initialize(root / WEIGHTS, device)
    net.train_setup(PARAMS)
    output = root / "result"
    output.mkdir(exist_ok=False)
    config = dict(model="MobileAgeNet", params=PARAMS, seed=SEED, batch=BATCH, epochs=EPOCHS,
                  pretrained_sha256=IMAGENET, table_sha256=TABLE, images_sha256=INVENTORY,
                  runner=digest(Path(__file__).read_bytes()), model_sha256=digest(Path(MobileAgeNet.__file__).read_bytes()),
                  train_images=len(train_data.dataset), val_images=len(val_data.dataset),
                  updates_per_epoch=len(train_data), total_params=sum(p.numel() for p in net.parameters()),
                  head_params=net.count_parameters(), torch=str(torch.__version__), torchvision=torchvision.__version__,
                  python=platform.python_version(), numpy=np.__version__, pillow=PIL.__version__,
                  gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                  vram=torch.cuda.get_device_properties(0).total_memory, precision="FP32", workers=4,
                  norm=NORM, resize="RGB bicubic 224x224", deterministic=True, loss="SmoothL1 beta=1")
    (output / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    history = []
    for epoch in range(1, EPOCHS + 1):
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        meter = Meter()
        hook = net.criteria[0].register_forward_hook(meter.observe)
        try:
            net.learn(train_data)
        finally:
            hook.remove()
        train_loss, train_mae = meter.values(len(train_data.dataset))
        val_loss, val_mae = validate(net, val_data, device)
        row = dict(epoch=epoch, train_loss=train_loss, train_mae=train_mae, val_loss=val_loss, val_mae=val_mae,
                   trainable=net.count_parameters(), next_lr=net.scheduler.get_last_lr(),
                   peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                   seconds=time.monotonic() - start)
        history.append(row)
        tmp = Path(tempfile.mkdtemp(dir=output, prefix=".partial-"))
        state = net.state_dict()
        if best(history)["epoch"] == epoch:
            torch.save(state, tmp / "weights.pt")
        torch.save(dict(model=state, optimizer=net.optimizer.state_dict(), scheduler=net.scheduler.state_dict(),
                        epoch=epoch, generator=train_data.generator.get_state(), cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state()), tmp / "resume.pt")
        (tmp / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False))
        tmp.rename(output / f"epoch-{epoch:02d}")
        print(json.dumps(row), flush=True)
    selected = best(history)
    path = output / f"epoch-{selected['epoch']:02d}" / "weights.pt"
    checksum = digest(path.read_bytes())
    reloaded = load_common(path, checksum, device)
    loss, mae = validate(reloaded, val_data, device)
    require((loss, mae) == (selected["val_loss"], selected["val_mae"]), "Validation replay mismatch")
    with (output / "selected.json").open("x") as stream:
        json.dump(dict(epoch=selected["epoch"], sha256=checksum, val_mae=mae, val_loss=loss,
                       replay_exact=True), stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    train(parser.parse_args().root)
