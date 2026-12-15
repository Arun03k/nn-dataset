"""Independent, private AgeDB exports for the pinned RAPL checkpoint (B3.1)."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from ab.nn.util.agedb_prepare import digest, frozen_rows, parse_name

ROOT = Path(__file__).resolve().parents[3]
PIN = "768f63e64abd3791833bb2c2166ba43e6225c83f"
LIST_SHA = "d6ffb6004db2fff7fb8fa4b5e2d068807aaec582ec62cf6dce73f018edba90cf"
WEIGHTS_SHA = "259c885409bb21b36668a2533213e489a0ecbf8be1c195802faa6a31d27e35db"
INVENTORY_SHA = "75c75012291a15e80d43cb3803c61129b561af45d4ffdd75390a5a6fec3b1c18"
SUPPORT = [1, *range(3, 102)]
FIELDS = ("filename", "age", "gender", "predicted_years", "predicted_gender")
METRICS = ("mae", "cs5_pct", "gender_pct")
BATCH = 64


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_inputs(run):
    src = run / "source"

    def git(*args):
        return subprocess.check_output(["git", "-C", str(src), *args])

    check(git("rev-parse", "HEAD").decode().strip() == PIN, "Wrong upstream revision")
    check(not git("status", "--porcelain", "--untracked-files=all", "--", "*.py"),
          "Modified upstream code")
    raw = git("show", "HEAD:datalists/agedb.csv")
    check(digest(raw) == LIST_SHA, "Wrong official CSV")
    official = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    frozen = frozen_rows(ROOT / "out/age-phase0/subjects.csv")
    inventory = hashlib.sha256()
    for row in sorted(frozen, key=lambda r: r["path"]):
        image_sha = digest((ROOT / "out/agedb-private" / row["path"]).read_bytes())
        inventory.update(json.dumps([row["path"], image_sha], ensure_ascii=True).encode() + b"\n")
    check(inventory.hexdigest() == INVENTORY_SHA, "Local JPEG inventory mismatch")
    local = {parse_name(Path(r["path"]).name)[0]: r for r in frozen}
    check(len(local) == len(frozen) == len(official) == 16488, "Local ID collision or missing rows")
    folds = defaultdict(set)
    aliases = defaultdict(set)
    for row in official:
        number, person, age, gender = parse_name(row["filename"])
        mapped = local.pop(number, None)
        check(mapped is not None, "Duplicate or missing numeric image ID")
        filename = Path(mapped["path"]).name
        check(age == int(row["age"]) == int(mapped["age_years"])
              and parse_name(filename)[3] == gender
              and row["gender"] == {"m": "0", "f": "1"}[gender], "Annotation mismatch")
        aliases[person].add(mapped["subject_id"])
        folds[row["fold"]].add(mapped["subject_id"])
        row["filename"] = filename
    check(len(aliases) == len(set.union(*aliases.values())) == 567
          and all(len(v) == 1 for v in aliases.values()), "Identity mapping mismatch")
    check(Counter(r["fold"] for r in official) == dict(train=9893, val=3298, test=3297)
          and len(folds["train"] & folds["test"]) == len(folds["test"]) == 559, "Fold mismatch")
    with (src / "datalists/agedb.csv").open(encoding="utf-8", newline="") as stream:
        check(list(csv.DictReader(stream)) == official, "Working CSV differs from mapped rows")
    weights = run / "agedb.pt"
    check(weights.stat().st_size == 122219353 and digest(weights.read_bytes()) == WEIGHTS_SHA,
          "Incorrect checkpoint size or SHA-256")
    with zipfile.ZipFile(weights) as archive:
        check(archive.testzip() is None, "Bad checkpoint CRC")
    return [r for r in official if r["fold"] == "test"]


def load_checked(model, path):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = model.state_dict()
    check(state.keys() == expected.keys(), "Checkpoint keys differ")
    for name, value in state.items():
        check(isinstance(value, torch.Tensor) and value.shape == expected[name].shape
              and value.dtype == expected[name].dtype, "Wrong tensor structure: " + name)
        check(torch.isfinite(value).all().item(), "Nonfinite tensor: " + name)
    model.load_state_dict(state, strict=True)
    return model.eval()


def expected_age(probabilities, labels):
    import torch

    check(probabilities.ndim == 2 and probabilities.shape[1] == len(SUPPORT)
          and torch.isfinite(probabilities).all() and (probabilities >= 0).all()
          and torch.allclose(probabilities.sum(1), torch.ones_like(probabilities[:, 0])),
          "Invalid age probabilities")
    return (probabilities * labels).sum(1)


def score(expected, predictions, batch_size=BATCH):
    """Recompute both reductions from unrounded CSV fields, independently of torch."""
    check(len(expected) == len(predictions) > 0, "Incomplete coverage")
    check(len({r["filename"] for r in predictions}) == len(expected), "Repeated prediction")
    values = []
    for src, row in zip(expected, predictions):
        check(all(src[k] == row[k] for k in FIELDS[:3]), "Wrong order or labels")
        age = float(row["predicted_years"])
        check(math.isfinite(age) and 1 <= age <= 101 and row["predicted_gender"] in ("0", "1"),
              "Invalid prediction")
        error = abs(age - int(src["age"]))
        values.append((error, 100 * (error <= 5), 100 * (row["predicted_gender"] == src["gender"])))

    def means(rows):
        return tuple(map(fmean, zip(*rows)))

    batches = [means(values[i:i+batch_size]) for i in range(0, len(values), batch_size)]
    return dict(images=len(values), batches=len(batches),
                within5=sum(v[1] == 100 for v in values), correct_gender=sum(v[2] == 100 for v in values),
                image=dict(zip(METRICS, means(values))), batch=dict(zip(METRICS, means(batches))))


def export(run, device, destination):
    import torch
    from data_loader import get_loader
    from data_selector import get_data_specs
    from model.networks import IR50_EVR_AgeRM_GP
    from utils import set_seed

    start = time.perf_counter()
    set_seed(123)
    n, labels = get_data_specs("agedb")
    check(n == 100 and labels.tolist() == SUPPORT, "Wrong age support")
    labels = labels.to(device)
    model = load_checked(IR50_EVR_AgeRM_GP(n), run / "agedb.pt").to(device)
    check(next(model.parameters()).device == torch.device(device), "Device mismatch")
    root = str(ROOT / "out/agedb-private/AgeDB") + "/"
    dataset = get_loader("test", "agedb", BATCH, root, True).dataset
    loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH, shuffle=False, num_workers=0)
    with torch.no_grad(), destination.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for names, images, ages, genders in loader:
            check(tuple(images.shape[1:]) == (3, 112, 112) and torch.isfinite(images).all(),
                  "Invalid input")
            features, probabilities, logits = model(images.to(device))
            check(features.shape == (len(names), 256) and logits.shape == (len(names), 2)
                  and torch.isfinite(features).all() and torch.isfinite(logits).all(),
                  "Invalid model output")
            estimates = expected_age(probabilities, labels)
            writer.writerows(zip(names, ages.long().tolist(), genders.tolist(),
                                 estimates.tolist(), logits.argmax(1).tolist(), strict=True))
    return time.perf_counter() - start


def official_metrics(log, device):
    headers = (f"Device: {device}, random seed: 123",
               "Dataset: agedb, number of age labels: 100, gender labels: True",
               "Model: IR50_EVR_AgeRM_GP, batch size: 64, phase: test", "TESTING:")
    lines = log.splitlines()
    check(all(lines.count(line) == 1 for line in headers), "Wrong official evaluation setup")
    result = {}
    for key, prefix in zip(METRICS, ("AGE --- MAE: ", "AGE --- CS: ", "GENDER --- ACC: ")):
        values = [float(line[len(prefix):]) for line in lines if line.startswith(prefix)]
        check(len(values) == 1 and math.isfinite(values[0]), "Missing or ambiguous result: " + key)
        result[key] = values[0]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    parser.add_argument("--verify-only", action="store_true", help="Preflight before running main.py")
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    check(run.is_relative_to((ROOT / "out").resolve()), "Use a private run under out/")
    output = run / "exports"
    subprocess.run(["git", "check-ignore", "-q", "--", str(output / "predictions.csv")],
                   cwd=ROOT, check=True)
    expected = verify_inputs(run)
    if not args.verify_only:
        official = official_metrics((run / "test64.log").read_text(encoding="utf-8-sig"), args.device)
    sys.path.insert(0, str(run / "source"))
    os.chdir(run / "source")  # Pinned data_selector.py opens ./datalists/agedb.csv
    import torch

    torch.set_num_threads(6)
    if args.device == "cuda:0":
        check(torch.cuda.is_available(), "CUDA unavailable")
    if args.verify_only:
        from model.networks import IR50_EVR_AgeRM_GP

        model = load_checked(IR50_EVR_AgeRM_GP(len(SUPPORT)), run / "agedb.pt").to(args.device)
        print(len(expected), "images,", len(model.state_dict()), "entries,",
              sum(p.numel() for p in model.parameters()), "parameters on", next(model.parameters()).device)
        return
    output.mkdir()
    report = dict(device=args.device, checkpoint_sha256=WEIGHTS_SHA, inventory_sha256=INVENTORY_SHA,
                  source=PIN, list_sha256=LIST_SHA, official=official, passes=[])
    for filename in ("predictions.csv", "repeat.csv"):
        path = output / filename
        seconds = export(run, args.device, path)
        with path.open(encoding="utf-8", newline="") as stream:
            metrics = score(expected, list(csv.DictReader(stream)))
        result = dict(seconds=seconds, sha256=digest(path.read_bytes()), **metrics)
        print(result, flush=True)
        report["passes"].append(result)
    report["identical"] = report["passes"][0]["sha256"] == report["passes"][1]["sha256"]
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    check(report["identical"], "Exports differ, inspect both runs")
    check(all(round(metrics["batch"][k], 4) == v for k, v in report["official"].items()),
          "Independent metrics differ from printed values")


if __name__ == "__main__":
    main()
