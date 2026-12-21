"""Private B3.2 input preparation and validation-only RAPL training on CVL."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

IMDB_SHA = "39badb16140f45448368c82cba729625463b63c42b043262e2a887eb74385487"
INPUT_SHA = "88e9ba9feee0a82ff2d101dfeb1f18b2b63083361efa4d0f56809c85e00737b3"
JPEG_SHA = "dc3d6f1ba93b9c85503cfca066dd25425af728bbb05f3235a0d0747c90fb0216"
CODE_SHA = "02e8e82b785d61757af1bb1f3fd63c117d58965afa60224aef29e6b8cbff2ab1"
MODULES = ("model/IR50.py", "model/networks.py", "utils.py", "phase.py", "data_loader.py", "data_selector.py")
LIST = "datalists/agedb.csv"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def training_csv(rows, removed, official):
    from ab.nn.util.agedb_prepare import parse_name

    eligible = {r["path"]: r for r in rows if r["split"] in ("train", "val") and r["path"] not in removed}
    stream = io.StringIO()
    writer = csv.DictWriter(stream, ("filename", "age", "gender", "fold"), lineterminator="\n")
    writer.writeheader()
    for entry in official:
        name = entry["filename"]
        row = eligible.pop("AgeDB/" + name, None)
        if row is None:
            continue
        _, person, age, gender = parse_name(name)
        require(person == row["subject_id"] and age == int(row["age_years"]) == int(entry["age"])
                and entry["gender"] == {"m": "0", "f": "1"}[gender], "Mismatched training annotation")
        writer.writerow(dict(entry, fold=row["split"]))
    require(not eligible, "Incomplete published filename mapping")
    return stream.getvalue().encode()


def prepare(source, bundle):
    from ab.nn.util.longitudinal_pairs import partition, reviewed_inputs
    from ab.nn.util.rapl_agedb import LIST_SHA, PIN

    def blob(name):
        return subprocess.check_output(["git", "-C", source, "show", f"{PIN}:{name}"])

    rows, removed = reviewed_inputs()
    parts = partition(rows, removed)
    counts = {k: (len(v), sum(map(len, v.values()))) for k, v in parts.items()}
    require(counts == dict(train=(397, 11354), val=(57, 1666), test=(113, 3263)), "Wrong L2 split")
    raw = blob(LIST)
    require(sha(raw) == LIST_SHA, "Wrong original CSV")
    table = training_csv(rows, removed, csv.DictReader(io.StringIO(raw.decode())))
    require(sha(table) == INPUT_SHA, "Wrong B3.2 CSV")
    files = {f: blob(f) for f in MODULES}
    require(sha(b"".join(files.values())) == CODE_SHA, "Wrong upstream sources")
    bundle.mkdir(parents=True, exist_ok=False)
    for name, data in {**files, LIST: table}.items():
        path = bundle / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    print(json.dumps(dict(commit=PIN, eligible=counts, csv=sha(table))))


def support(rows):
    require(all(r["fold"] in ("train", "val") for r in rows), "Unexpected fold")
    return sorted({int(r["age"]) for r in rows if r["fold"] == "train"})


def verify_bundle(bundle, images):
    require(sha(b"".join((bundle / f).read_bytes() for f in MODULES)) == CODE_SHA, "Changed upstream code")
    data = (bundle / LIST).read_bytes()
    require(sha(data) == INPUT_SHA, "Changed training CSV")
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    labels = support(rows)
    require(len(labels) == 100 and Counter(r["fold"] for r in rows) == {"train": 11354, "val": 1666},
            "Unexpected support or sample count")
    inventory = hashlib.sha256()
    for name in sorted(r["filename"] for r in rows):
        entry = ["AgeDB/" + name, sha((images / name).read_bytes())]
        inventory.update(json.dumps(entry, ensure_ascii=True).encode() + b"\n")
    require(inventory.hexdigest() == JPEG_SHA, "Training or validation JPEGs changed")
    return labels


def initialize(model, weights):
    require(weights.stat().st_size == 122119377 and sha(weights.read_bytes()) == IMDB_SHA,
            "Only the pinned IMDB-Clean IR50 checkpoint is accepted")
    import torch

    with zipfile.ZipFile(weights) as archive:
        require(archive.testzip() is None, "Bad IMDB-Clean checkpoint CRC")
    state = torch.load(weights, weights_only=True, map_location="cpu")
    expected = model.backbone.state_dict()
    require(set(state) == set(expected) | {"fc.weight", "fc.bias"}, "Unexpected keys")
    for name, tensor in state.items():
        ref = expected.get(name)
        shape = ref.shape if ref is not None else (95, 256) if name == "fc.weight" else (95,)
        dtype = ref.dtype if ref is not None else torch.float32
        require(isinstance(tensor, torch.Tensor) and tensor.shape == shape and tensor.dtype == dtype
                and torch.isfinite(tensor).all().item(), "Invalid tensor: " + name)
    model.backbone.load_state_dict({k: state[k] for k in expected}, strict=True)
    torch.nn.init.ones_(model.parameter)
    return len(expected)


def best_epoch(history):
    require(history and all(math.isfinite(r["val_mae"]) for r in history), "Invalid validation history")
    return min(history, key=lambda r: r["val_mae"])["epoch"]


def synthetic_steps(model, labels):
    """Local GPU integration test of the actual phase functions with generated examples."""
    import tempfile
    import torch
    import pandas as pd
    from phase import train, val
    from utils import select_refs

    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    model.to(device)
    labels = torch.tensor(labels, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=0.01)
    ce, l1 = torch.nn.CrossEntropyLoss(), torch.nn.L1Loss()

    def batch(i):
        ages = labels[i:i+64].float().cpu()
        names = [f"synthetic-{j}" for j in range(i, i + len(ages))]
        return names, torch.randn(len(ages), 3, 112, 112), ages, torch.randint(0, 2, (len(ages),))

    def step(data, refs):
        return train(data, model, refs, device, l1, ce, ce, labels, optimizer,
                     pd.DataFrame(columns=["filename", "age", "age_error"]),
                     torch.empty((0, 256), device=device), refs is not None, True)

    with tempfile.TemporaryDirectory() as tmp:
        paths = [Path(tmp) / "errors.csv", Path(tmp) / "features.pt"]
        _, _, _, errors, features = step([batch(0), batch(64)], None)
        errors.to_csv(paths[0], index=False)
        torch.save(features, paths[1])
        refs = select_refs(paths, device)
        require(refs.shape == (100, 256) and torch.isfinite(refs).all(), "Bad references")
        loss = step([batch(0)], refs)[0]
        metrics = val([batch(0)], model, device, l1, labels, True)
        changed = int((model.parameter != 1).sum())
        require(changed and torch.isfinite(model.parameter).all()
                and all(map(math.isfinite, (loss, *metrics))), "Synthetic GPU check failed")
        print(json.dumps(dict(synthetic=True, gpu=torch.cuda.get_device_name(), batch=64,
                              updated_scales=changed, peak_allocated=torch.cuda.max_memory_allocated(),
                              peak_reserved=torch.cuda.max_memory_reserved())))


def run(args):
    bundle, images, weights = args.bundle.resolve(), args.images.resolve(), args.weights.resolve()
    output = args.output.resolve() if args.command == "train" else None
    labels = verify_bundle(bundle, images)
    sys.path.insert(0, str(bundle))
    os.chdir(bundle)  # upstream data_selector uses a relative CSV
    os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    import torch
    from model.networks import IR50_EVR_AgeRM_GP
    from data_loader import get_loader
    from utils import set_seed

    set_seed(123)
    model = IR50_EVR_AgeRM_GP(len(labels))
    loaded = initialize(model, weights)
    loaders = [get_loader(fold, "agedb", 64, str(images) + "/", True) for fold in ("train", "val")]
    require([len(loader) for loader in loaders] == [178, 27], "Loader mismatch")
    print(json.dumps(dict(backbone_entries=loaded, parameters=sum(p.numel() for p in model.parameters()),
                          train_support=labels, train_batches=178, val_batches=27, torch=torch.__version__)))
    if output is None:
        model.eval()
        with torch.no_grad():
            example = torch.zeros(2, 3, 112, 112)
            features, probs, gender, pos = model(example, torch.ones(100, 256), True)
            require([tuple(x.shape) for x in (features, probs, gender, pos)] ==
                    [(2, 256), (2, 100), (2, 2), (2, 100)] and (model.parameter == 1).all()
                    and all(torch.isfinite(x).all() for x in (features, probs, gender, pos))
                    and torch.allclose(probs.sum(1), torch.ones(2)), "Synthetic forward failed")
        print("IMDB_INITIALIZATION_OK")
        if args.synthetic_gpu:
            synthetic_steps(model, labels)
        return
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected one CUDA GPU")
    fit(model.to("cuda:0"), loaders, torch.tensor(labels), output, args.resume)


def fit(model, loaders, labels, output, resume):
    """Run upstream train/val. Publish only completed epochs by renaming within one volume."""
    import tempfile
    import numpy as np
    import pandas as pd
    import torch
    from phase import train, val
    from utils import select_refs

    device = next(model.parameters()).device
    train_loader, val_loader = loaders
    labels = labels.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10, 20], gamma=0.1)
    age, gender, position = torch.nn.L1Loss(), torch.nn.CrossEntropyLoss(), torch.nn.CrossEntropyLoss()
    contract = dict(script=sha(Path(__file__).read_bytes()), source=CODE_SHA, csv=INPUT_SHA, images=JPEG_SHA,
                    pretrained=IMDB_SHA, torch=str(torch.__version__), cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(), seed=123, epochs=30, batch=64)
    lock = output / "selected.json"
    history = []

    def folder(epoch):
        return output / f"epoch-{epoch:02d}"

    if resume:
        require(not lock.exists() and json.loads((output / "run.json").read_text()) == contract,
                "Selection locked or run contract changed")
        complete = sorted(output.glob("epoch-*"))
        require(complete == [folder(i + 1) for i in range(len(complete))], "Noncontiguous checkpoints")
        if complete:
            state = torch.load(complete[-1] / "resume.pt", weights_only=True, map_location="cpu")
            history = state["history"]
            require(state["contract"] == contract and len(history) == len(complete), "Wrong resume state")
            model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            random.setstate(state["python"])
            np.random.set_state(tuple(state["numpy"]))
            torch.set_rng_state(state["cpu"])
            torch.cuda.set_rng_state(state["cuda"])
            del state
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "run.json").write_text(json.dumps(contract, indent=2))
    print(json.dumps(contract), flush=True)
    for epoch in range(len(history) + 1, 31):
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        refs = None
        if history:
            previous = folder(best_epoch(history))
            refs = select_refs([previous / "errors.csv", previous / "features.pt"], device)
            require(refs.shape == (len(labels), 256) and torch.isfinite(refs).all(), "Bad references")
        train_sum, _, _, errors, features = train(
            train_loader, model, refs, device, age, gender, position, labels, optimizer,
            pd.DataFrame(columns=["filename", "age", "age_error"]), torch.empty((0, 256), device=device),
            refs is not None, True)
        require(Counter(errors.filename) == Counter(train_loader.dataset.filenames)
                and sorted(errors.age.unique()) == labels.tolist()
                and features.shape == (len(errors), 256) and torch.isfinite(features).all()
                and math.isfinite(train_sum), "Invalid training bank")
        val_sum, cs, acc = val(val_loader, model, device, age, labels, True)
        record = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"], train_mae=train_sum / len(train_loader),
                      val_mae=val_sum / len(val_loader), val_cs5=cs / len(val_loader),
                      val_gender=acc / len(val_loader), peak_allocated=torch.cuda.max_memory_allocated(),
                      peak_reserved=torch.cuda.max_memory_reserved(), seconds=time.monotonic() - start)
        history.append(record)
        scheduler.step()
        tmp = Path(tempfile.mkdtemp(dir=output, prefix=".partial-"))
        if best_epoch(history) == epoch:
            errors.to_csv(tmp / "errors.csv", index=False)
            torch.save(features, tmp / "features.pt")
            torch.save(model.state_dict(), tmp / "weights.pt")
        rng = list(np.random.get_state())
        rng[1] = rng[1].tolist()
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), history=history, contract=contract,
                        python=random.getstate(), numpy=rng, cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state()), tmp / "resume.pt")
        (tmp / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False))
        tmp.rename(folder(epoch))
        print(json.dumps(record), flush=True)
    winner = best_epoch(history)
    selection = dict(epoch=winner, val_mae=history[winner - 1]["val_mae"],
                     sha256=sha((folder(winner) / "weights.pt").read_bytes()))
    with lock.open("x") as stream:
        json.dump(selection, stream, indent=2)
    print(json.dumps(selection), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("bundle", type=Path)
    for action in ("check", "train"):
        p = commands.add_parser(action)
        for field in ("bundle", "images", "weights"):
            p.add_argument(field, type=Path)
        if action == "train":
            p.add_argument("output", type=Path)
            p.add_argument("--resume", action="store_true")
        else:
            p.add_argument("--synthetic-gpu", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.bundle)
    else:
        run(args)


if __name__ == "__main__":
    main()
