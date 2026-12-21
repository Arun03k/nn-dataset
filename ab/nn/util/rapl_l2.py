"""B3.2 locked evaluation. Infer once, then score cached predictions on fixed L2 pairs."""
import argparse
import csv
import io
import json
import math
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ab.nn.util.age_evaluation import evaluate
from ab.nn.util.age_longitudinal import BINS, PRIVATE, load_inputs
from ab.nn.util.age_manifest import read_csv, write_csv
from ab.nn.util.longitudinal_pairs import reviewed_inputs
from ab.nn.util.rapl_agedb import INVENTORY_SHA, expected_age, load_checked
from ab.nn.util.rapl_retrain import (CODE_SHA, IMDB_SHA, INPUT_SHA, JPEG_SHA, best_epoch,
                                     require, sha, verify_bundle)

PAIRS_SHA = "d370cf28ec470c3a29eaeca7e34864bedd772fa355a396b7a8917e590d3b1146"
SEED = 20261208


def paired_stats(subjects, names, draws=10000):
    """Subject totals in matched order. Recompute both ratios in each bootstrap sample."""
    data = np.array([subjects[s] for s in sorted(subjects)], dtype=np.float64)
    counts, totals = data[:, 0], data[:, 1:]
    require((counts > 0).all() and totals.shape[1] == 2 * len(names), "Bad subject totals")
    n = len(data)
    rng = np.random.Generator(np.random.PCG64(SEED))
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=draws)])
    pooled = (weights @ totals) / (weights @ counts[:, None])
    individual = totals / counts[:, None]
    for i, name in enumerate(names):
        if name == "rmse":
            pooled[:, i::len(names)] = np.sqrt(pooled[:, i::len(names)])
            individual[:, i::len(names)] = np.sqrt(individual[:, i::len(names)])
    macro = (weights @ individual) / n
    result = dict(identities=n, n=int(counts.sum()))
    for reduction, matrix in (("pooled", pooled), ("macro", macro)):
        result[reduction] = {}
        rapl, mobile = np.split(matrix, 2, axis=1)
        for key, values in (("rapl", rapl), ("mobile", mobile), ("difference", rapl - mobile)):
            limits = np.quantile(values[1:], [0.025, 0.975], axis=0)
            result[reduction][key] = {name: [float(values[0, i]), *limits[:, i].tolist()]
                                      for i, name in enumerate(names)}
    return result


def compare(rows, pairs, rapl, mobile, draws=10000):
    truth = {r["path"]: (r["subject_id"], int(r["age_years"])) for r in rows if r["split"] == "test"}
    require(rapl.keys() == mobile.keys() == truth.keys(), "Wrong test coverage")
    images = defaultdict(lambda: np.zeros(5))
    groups = defaultdict(lambda: defaultdict(lambda: np.zeros(7)))
    equal = defaultdict(lambda: np.zeros(3))
    for path, (subject, age) in truth.items():
        errors = [p[path] - age for p in (rapl, mobile)]
        require(all(map(math.isfinite, errors)), "Invalid prediction")
        images[subject] += [1, *[x for e in errors for x in (abs(e), e * e)]]
    result = {"images": paired_stats(images, ("mae", "rmse"), draws)}
    details = []
    for row in pairs:
        subject, a, b = row["subject_id"], row["anchor"], row["query"]
        delta = int(row["delta_age"])
        require(a != b and truth[a][0] == truth[b][0] == subject and truth[b][1] - truth[a][1] == delta,
                "Invalid signed pair")
        gaps = [p[b] - p[a] for p in (rapl, mobile)]
        details.append(dict(pair_id=row["pair_id"], predicted_gap=gaps[0], error=gaps[0] - delta))
        if delta:
            values = [1, *[x for g in gaps for x in (abs(g - delta), g * delta < 0, g * delta <= 0)]]
            for label in ("all", row["interval"]):
                groups[label][subject] += values
        else:
            equal[subject] += [1, abs(gaps[0]), abs(gaps[1])]
    for label, totals in groups.items():
        result[label] = paired_stats(totals, ("mae", "strict_inversion", "non_increase"), draws)
    if equal:
        result[BINS[0]] = paired_stats(equal, ("mean_absolute_difference",), draws)
    return details, result


def selection(job):
    require((job / "ssh.exit").read_text().strip() == "0" and
            "B32_COMPLETE" in (job / "progress.log").read_text(), "Missing CVL completion")
    with tarfile.open(job / "result.tar") as archive:
        def read(name):
            item = archive.getmember(name)
            require(item.isfile() and item.size < 130000000, "Unexpected archive member")
            return archive.extractfile(item).read()

        contract = json.loads(read("run.json"))
        runner_sha = sha(Path(__file__).with_name("rapl_retrain.py").read_text(encoding="utf-8").encode())
        for key, value in dict(script=runner_sha, source=CODE_SHA, pretrained=IMDB_SHA, csv=INPUT_SHA, images=JPEG_SHA,
                               seed=123, epochs=30, batch=64).items():
            require(contract[key] == value, f"Unexpected configuration: {key}")
        history = json.loads(read("snapshots/epoch-30/history.json"))
        winner = json.loads(read("selected.json"))
        require([r["epoch"] for r in history] == list(range(1, 31)), "Incomplete history")
        require(all(math.isclose(r["lr"], 1e-5 * 0.1 ** (i // 10))
                    and math.isfinite(r["train_mae"]) for i, r in enumerate(history)), "Schedule mismatch")
        epoch = best_epoch(history)
        require(epoch == winner["epoch"] and history[epoch - 1]["val_mae"] == winner["val_mae"],
                "Validation selection mismatch")
        weights = read(f"snapshots/epoch-{epoch:02d}/weights.pt")
        require(sha(weights) == winner["sha256"], "Wrong winning weights")
    return contract, history, winner, weights


def plot(job):
    """Draw the recorded training and validation history without loading test predictions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, history, winner, _ = selection(job)
    epochs = [r["epoch"] for r in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.5), layout="constrained")
    fig.suptitle("AgeDB  /  Subject-disjoint RAPL", fontsize=16, fontweight="bold")
    for ax in (left, right):
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        ax.set_xlabel("Epoch")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        for boundary in (10.5, 20.5):
            ax.axvline(boundary, color="#8497a4", ls=":", lw=1.3)
    for key, name, color in (("train_mae", "Training", "#05766f"), ("val_mae", "Validation", "#af4920")):
        left.plot(epochs, [r[key] for r in history], color=color, label=name, lw=2.2)
    left.legend(frameon=False)
    left.set_title("Mean batch MAE (years)", loc="left")
    right.set_title("Validation predictions within 5 years (%)", loc="left")
    right.plot(epochs, [r["val_cs5"] * 100 for r in history], lw=2.2, color="#af4920")
    left.scatter(winner["epoch"], winner["val_mae"], color="#af4920", edgecolor="white", s=78, zorder=5)
    left.set_xlabel(f"Epoch   ·   Selected {winner['epoch']} ({winner['val_mae']:.3f} years)")
    right.set_xlabel("Epoch   ·   Dotted lines mark learning rate changes")
    with (job / "curves.png").open("xb") as stream:
        fig.savefig(stream, format="png", dpi=180)
    plt.close(fig)


def infer(job):
    import hashlib
    import pandas as pd
    import torch

    contract, history, winner, weights = selection(job)
    bundle = job.parent / "inputs"
    root = PRIVATE / "agedb-private"
    labels = verify_bundle(bundle, root / "AgeDB")
    rows, _ = reviewed_inputs()
    inventory = hashlib.sha256()
    for r in sorted(rows, key=lambda x: x["path"]):
        inventory.update(json.dumps([r["path"], sha((root / r["path"]).read_bytes())]).encode() + b"\n")
    require(inventory.hexdigest() == INVENTORY_SHA, "Test inventory changed")
    sys.path.insert(0, str(bundle))
    from data_loader import Loader, get_transforms
    from model.networks import IR50_EVR_AgeRM_GP
    from utils import set_seed

    set_seed(123)
    device = torch.device("cuda:0")
    model = load_checked(IR50_EVR_AgeRM_GP(len(labels)), io.BytesIO(weights)).to(device)
    support = torch.tensor(labels, device=device)
    frame = pd.DataFrame([dict(filename=r["path"], age=int(r["age_years"])) for r in rows if r["split"] == "test"])
    require(len(frame) == 3299, "Wrong test size")
    dataset = Loader(frame, str(root) + "/", False, get_transforms("test"))
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    output = job / "evaluation"
    with torch.inference_mode():
        for _ in range(3):
            model(torch.zeros((64, 3, 112, 112), device=device))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        output.mkdir(exist_ok=False)
        start = time.perf_counter()
        seconds = 0.0
        with (output / "raw.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["path", "predicted_years"])
            for names, x, _ in loader:
                x = x.to(device)
                torch.cuda.synchronize()
                t = time.perf_counter()
                _, probabilities, _ = model(x)
                prediction = (probabilities * support).sum(1)
                torch.cuda.synchronize()
                seconds += time.perf_counter() - t
                expected_age(probabilities, support)
                writer.writerows(zip(names, prediction.tolist()))
                stream.flush()
        elapsed = time.perf_counter() - start
    info = dict(training=contract, winner=winner, weight_bytes=len(weights), parameters=sum(
        p.numel() for p in model.parameters()), device=torch.cuda.get_device_name(), torch=str(torch.__version__),
        cuda=torch.version.cuda, batch=64, forward_seconds=seconds, images_per_second=len(frame) / seconds,
        amortized_ms_per_image=seconds * 1000 / len(frame), wall_seconds=elapsed,
        peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
        raw_sha256=sha((output / "raw.csv").read_bytes()))
    (output / "inference.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


def score(job):
    _, _, winner, _ = selection(job)
    output = job / "evaluation"
    info = json.loads((output / "inference.json").read_text())
    require(info["winner"] == winner and sha((output / "raw.csv").read_bytes()) == info["raw_sha256"],
            "Cached test predictions changed")
    rows, _ = reviewed_inputs()
    predictions, report = evaluate(rows, "test", read_csv(output / "raw.csv"))
    rapl = {r["path"]: r["predicted_years"] for r in predictions}
    pairs_path = PRIVATE / "agedb-l2-v1/test.csv"
    require(sha(pairs_path.read_bytes()) == PAIRS_SHA, "Incorrect L2 manifest")
    _, mobile, _ = load_inputs()
    details, metrics = compare(rows, read_csv(pairs_path), rapl, mobile)
    require(metrics["all"]["n"] == 50282 and metrics[BINS[0]]["n"] == 407
            and round(metrics["all"]["pooled"]["mobile"]["mae"][0], 2) == 13.40
            and math.isclose(metrics["images"]["pooled"]["rapl"]["mae"][0], report["mae_years"]),
            "Wrong comparison population or results")
    report.update(metrics=metrics, pairs_sha256=PAIRS_SHA, seed=SEED, replicates=10000, inference=info)
    write_csv(output / "predictions.csv", predictions[0].keys(), predictions)
    write_csv(output / "gaps.csv", details[0].keys(), details)
    with (output / "summary.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({key: vals["pooled"]["rapl"] for key, vals in metrics.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {"infer": infer, "score": score, "plot": plot}
    parser.add_argument("command", choices=commands)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    require(args.job.resolve().is_relative_to(PRIVATE.resolve()), "Use a private run under out/")
    commands[args.command](args.job.resolve())
