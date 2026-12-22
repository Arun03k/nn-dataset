"""Matched validation-only L2 scoring and paired contrasts for the N1 screen."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ab.nn.transform.face_n1 import CONFIGS
from ab.nn.util.age_evaluation import evaluate
from ab.nn.util.age_longitudinal import BINS, interval
from ab.nn.util.age_manifest import read_csv, write_csv
from ab.nn.util.face_n1 import CHECKPOINT, PAIRS, manifest, p0, save


def samples(subjects, values, draws=10000, rmse=False):
    """Rows are observations, columns are matched arms. Resample whole subjects."""
    _, index, counts = np.unique(subjects, return_inverse=True, return_counts=True)
    n = len(counts)
    p0.require(n and len(subjects) == len(values) and np.isfinite(values).all(), "Bad totals")
    totals = np.zeros((n, values.shape[1]))
    np.add.at(totals, index, values)
    rng = np.random.Generator(np.random.PCG64(p0.SEED))
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=draws)])
    pooled = (weights @ totals) / (weights @ counts[:, None])
    individual = totals / counts[:, None]
    if rmse:
        pooled, individual = np.sqrt(pooled), np.sqrt(individual)
    return dict(pooled=pooled, macro=(weights @ individual) / n)


def observations(rows, pairs, estimates):
    """Subtraction reverses exactly, so the two directional losses are identical."""
    idx = {r["path"]: i for i, r in enumerate(rows)}
    p0.require(len(idx) == len(rows) and all(r["split"] == "val" for r in rows), "Bad population")
    ages = np.array([int(r["age_years"]) for r in rows])
    subjects = np.array([r["subject_id"] for r in rows])
    predictions = []
    for arm in estimates:
        evaluate(rows, "val", arm)
        by_name = {r["path"]: float(r["predicted_years"]) for r in arm}
        predictions.append([by_name[path] for path in idx])
    predictions = np.asarray(predictions).T
    edges = set()
    a, b = [], []
    for pair in pairs:
        i, j = idx[pair["anchor"]], idx[pair["query"]]
        edge = tuple(sorted((i, j)))
        delta = ages[j] - ages[i]
        p0.require(i != j and edge not in edges and subjects[i] == subjects[j] == pair["subject_id"]
                   and delta == int(pair["delta_age"]) and interval(abs(delta)) == pair["interval"],
                   "Invalid signed pair")
        edges.add(edge)
        a.append(i)
        b.append(j)
    expected = sum(n * (n - 1) // 2 for n in Counter(subjects).values())
    p0.require(len(edges) == expected, "Incomplete within-person pairs")
    errors = predictions - ages[:, None]
    yield "image", subjects, dict(mae=np.abs(errors), rmse=errors ** 2)
    truth = ages[b] - ages[a]
    gap = predictions[b] - predictions[a]
    oriented = gap * np.sign(truth[:, None])
    labels = np.array([interval(abs(d)) for d in truth])
    for label in ("all", *BINS):
        mask = truth != 0 if label == "all" else labels == label
        if not mask.any():
            continue
        if label == BINS[0]:
            data = dict(spread=np.abs(gap))
        else:
            bias = oriented - np.abs(truth[:, None])
            data = dict(mae=np.abs(bias), bias=bias, inversion=oriented < 0, nonincrease=oriented <= 0)
        yield label, subjects[a][mask], {key: v[mask] for key, v in data.items()}


def contrast(values):
    return [float(values[0]), *np.quantile(values[1:], [0.025, 0.975]).tolist()]


def score(rows, pairs, arms):
    records, interactions = [], []
    for group, ids, metrics in observations(rows, pairs, arms):
        for metric, data in metrics.items():
            for reduction, matrix in samples(ids, data, rmse=metric == "rmse").items():
                label = f"{group}.{reduction}.{metric}"
                for i, config in enumerate(CONFIGS):
                    change, low, high = contrast(matrix[:, i] - matrix[:, 0])
                    records.append(dict(metric=label, config=config, n=len(ids), identities=len(set(ids)),
                                        value=float(matrix[0, i]), delta=change, low=low, high=high))
                # Columns per geometry are plain, white balance, gamma, then both.
                for i in (0, 4, 8):
                    basic, wb, gamma, both = matrix[:, i:i + 4].T
                    contrasts = dict(wb_gamma=both - wb - gamma + basic,
                                     both_vs_wb=both - wb, both_vs_gamma=both - gamma)
                    if i:
                        contrasts["geometry_color"] = both - basic - matrix[:, 3] + matrix[:, 0]
                    for name, vec in contrasts.items():
                        change, low, high = contrast(vec)
                        interactions.append(dict(metric=label, geometry=CONFIGS[i].split("_")[0],
                                                 comparison=name, delta=change, low=low, high=high))
    return records, interactions


def balance(records):
    metrics = ["all.macro.mae", "image.pooled.mae", "1-4.macro.inversion",
               BINS[0] + ".macro.spread", "all.macro.bias"]
    ranks = []
    for metric in metrics:
        values = np.abs([r["value"] for r in records if r["metric"] == metric])
        ranks.append([1 + (values < v).sum() + ((values == v).sum() - 1) / 2 for v in values])
    return dict(zip(CONFIGS, np.mean(ranks, axis=0).tolist(), strict=True))


def stretch_check(root, rows, pairs, arms):
    """Exploratory P minus D sensitivity for the investigation's 5% threshold."""
    from PIL import Image

    sizes = {}
    for row in rows:
        with Image.open(root / "agedb-private" / row["path"]) as image:
            sizes[row["path"]] = image.size
    flags = []
    for pair in pairs:
        if int(pair["delta_age"]):
            w, h = sizes[pair["anchor"]]
            x, y = sizes[pair["query"]]
            flags.append(100 * max(w * y, h * x) > 105 * min(w * y, h * x))
    selected = [arms[CONFIGS.index(k)] for k in ("direct_plain", "pad_plain")]
    ids, values = next((s, v) for k, s, v in observations(rows, pairs, selected) if k == "all")
    result = {}
    for flag in (True, False):
        mask = np.array(flags) == flag
        stats = samples(ids[mask], values["mae"][mask])
        result["above" if flag else "within"] = dict(
            n=int(mask.sum()), identities=len(set(ids[mask])),
            **{name: contrast(v[:, 1] - v[:, 0]) for name, v in stats.items()})
    return result


def main(root, run, output):
    table = root / "b32-rapl-01/inputs/datalists/agedb.csv"
    file = root / "agedb-l2-v1/val.csv"
    p0.verify(file, PAIRS)
    p0.verify(table, p0.TABLE)
    lock = json.loads((run / "lock.json").read_text())
    p0.require(lock["checkpoint"] == CHECKPOINT and lock["pairs"] == PAIRS and
               tuple(lock["configurations"]) == CONFIGS and (run / "timing.json").exists(), "Incomplete run")
    parts, _ = p0.partitions(read_csv(table))
    rows = manifest(parts["val"])
    pairs = read_csv(file)
    p0.require(len(rows) == 1666 and len(pairs) == 25999 and
               sum(int(r["delta_age"]) == 0 for r in pairs) == 255, "Unexpected validation counts")
    arms = [read_csv(run / (key + ".csv")) for key in CONFIGS]
    scores, interactions = score(rows, pairs, arms)
    output.mkdir(parents=True, exist_ok=False)
    for filename, records in (("metrics", scores), ("interactions", interactions)):
        write_csv(output / (filename + ".csv"), list(records[0]), records)
    save(output, "balance.json", balance(scores))
    save(output, "stretch.json", stretch_check(root, rows, pairs, arms))
    print("Validated", len(rows), "images,", len(pairs), "pairs,", len(scores), "metric rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("out"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.root, args.run, args.output)
